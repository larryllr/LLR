// src/kernels/cuda/gdn_tree_window.cu - see include/basalt/kernels/gdn_tree_window.hpp.
#include "basalt/kernels/gdn_tree_window.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int S = 128;
constexpr int RG = 4;
constexpr int RPG = S / RG;  // 32 rows per thread

// Exact 4-tap conv1d + SiLU over tree ancestor chain of node `t`:
// predecessors along the branch are (p3 -> p2 -> p1 -> t), falling back to `hist[0..2]` before root.
template <int MAXT>
__device__ __forceinline__ float conv_silu_tree(const float (&hist)[3], const float (&w)[4],
                                                const float (&xv)[MAXT], const int32_t (&parent)[kTreeMaxT], int t) {
    const int p1 = parent[t];
    const int p2 = p1 >= 0 ? parent[p1] : -1;
    const int p3 = p2 >= 0 ? parent[p2] : -1;
    float v0, v1, v2;
    if (p1 < 0) {
        v0 = hist[0];
        v1 = hist[1];
        v2 = hist[2];
    } else if (p2 < 0) {
        v0 = hist[1];
        v1 = hist[2];
        v2 = xv[p1];
    } else if (p3 < 0) {
        v0 = hist[2];
        v1 = xv[p2];
        v2 = xv[p1];
    } else {
        v0 = xv[p3];
        v1 = xv[p2];
        v2 = xv[p1];
    }
    const float x = xv[t];
    const float sum = v0 * w[0] + v1 * w[1] + v2 * w[2] + x * w[3];
    return sum / (1.0f + __expf(-sum));
}

template <int NJ>
__device__ __forceinline__ void ab_pair_tree(const DecRecArgs& a, const uint4 (&w_sm)[2][32 * NJ], int t, int lane,
                                             float dt, float sa, float& alpha, float& beta) {
    const float4* xt = reinterpret_cast<const float4*>(a.x + (size_t) t * a.n_embd);
    float u = 0.0f, v = 0.0f;
#pragma unroll
    for (int q = 0; q < NJ; ++q) {
        const int j = lane + 32 * q;
        const float4 xa = xt[2 * j], xb = xt[2 * j + 1];
        const uint4 w = w_sm[0][j], z = w_sm[1][j];
        u = fmaf(__uint_as_float(w.x << 16), xa.x, u); u = fmaf(__uint_as_float(w.x & 0xffff0000u), xa.y, u);
        u = fmaf(__uint_as_float(w.y << 16), xa.z, u); u = fmaf(__uint_as_float(w.y & 0xffff0000u), xa.w, u);
        u = fmaf(__uint_as_float(w.z << 16), xb.x, u); u = fmaf(__uint_as_float(w.z & 0xffff0000u), xb.y, u);
        u = fmaf(__uint_as_float(w.w << 16), xb.z, u); u = fmaf(__uint_as_float(w.w & 0xffff0000u), xb.w, u);
        v = fmaf(__uint_as_float(z.x << 16), xa.x, v); v = fmaf(__uint_as_float(z.x & 0xffff0000u), xa.y, v);
        v = fmaf(__uint_as_float(z.y << 16), xa.z, v); v = fmaf(__uint_as_float(z.y & 0xffff0000u), xa.w, v);
        v = fmaf(__uint_as_float(z.z << 16), xb.x, v); v = fmaf(__uint_as_float(z.z & 0xffff0000u), xb.y, v);
        v = fmaf(__uint_as_float(z.w << 16), xb.z, v); v = fmaf(__uint_as_float(z.w & 0xffff0000u), xb.w, v);
    }
    for (int o = 16; o > 0; o >>= 1) {
        u += __shfl_xor_sync(0xffffffffu, u, o);
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    beta = 1.0f / (1.0f + __expf(-v));
    const float g = u + dt;
    const float sp = g > 20.0f ? g : log1pf(__expf(g));
    alpha = sp * sa;
}

// Shared memory layout: unions `wab` (gate weights, dead before recurrence) with `fork_ckpt`
// (LIFO on-chip fork state snapshots, live only during recurrence).
// Launch passes exact dynamic SMEM for `topo.n_slots`:
//   - n_slots <= 1 (e.g. 4-branch fan-out tree): 39.6 KB = ZERO extra SMEM over linear `dec_gdn_rec_split`!
//   - n_slots == 2 (e.g. 5-branch, 3-fork nested tree): 51.6 KB!
//   - n_slots == 4 (max nested 16-node tree): 83.6 KB (< 99 KB SM120 opt-in limit).
template <int NJ, int MAXT>
struct RecTreeSmem {
    float qn[MAXT][S];
    float kn[MAXT][S];
    float v[MAXT][32];
    float red_kv[RG][32];
    float red_o[RG][32];
    float part[2][MAXT][RG];
    float g[MAXT];
    float b[MAXT];
    union {
        uint4 wab[2][32 * NJ];
        // Bank-conflict-free layout: lane (0..31) is fastest axis -> 32 distinct shared banks per warp!
        float fork_ckpt[kTreeMaxSlots][S][32];
    } u;
};

template <int MAXT, int NJ>
__global__ void __launch_bounds__(S) rec_tree_kernel(const DecRecArgs a, const TreeTopology topo) {
    extern __shared__ char smem_raw[];
    auto& sm = *reinterpret_cast<RecTreeSmem<NJ, MAXT>*>(smem_raw);

    const int head = blockIdx.x / 4;
    const int rank = blockIdx.x % 4;
    const int rg = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int tid = threadIdx.x;
    const int col = rank * 32 + lane;
    const int T = topo.n_nodes;

    const int qh = head % a.h_k;
    const int gh = head;
    const int qk = S * a.h_k;
    const int value_dim = S * a.h_v;
    const int C = a.C;

    // 1. Load untouched base recurrent state into registers s[RPG]
    float s[RPG];
    const float* base = a.state + ((size_t) (rg * RPG) * a.h_v + gh) * S + col;
    const size_t row_stride = (size_t) a.h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];

    const float* hist = a.state + (size_t) S * a.h_v * S;
    const int cq = qh * S + tid;
    const int ck = qk + qh * S + tid;
    const int cv = 2 * qk + gh * S + col;

    float wq[4], wk[4], wv[4], hq[3], hk[3], hv[3];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        wq[j] = a.conv_w[cq * 4 + j];
        wk[j] = a.conv_w[ck * 4 + j];
        wv[j] = a.conv_w[cv * 4 + j];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        hq[j] = hist[cq * 3 + j];
        hk[j] = hist[ck * 3 + j];
        hv[j] = hist[cv * 3 + j];
    }

    // 2. Async-stage alpha/beta weights into sm.u.wab (matching gdn_window.cu cp.async) & compute gates
    for (int i = tid; i < 2 * 32 * NJ; i += S) {
        const int r = i / (32 * NJ), k = i % (32 * NJ);
        const uint4* src = reinterpret_cast<const uint4*>((r ? a.w_beta : a.w_alpha) + (size_t) gh * a.n_embd) + k;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(
                         (uint32_t) __cvta_generic_to_shared(&sm.u.wab[r][k])),
                     "l"(src)
                     : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    const float dt = a.dt[gh], sa = a.ssm_a[gh];
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    for (int t = rg; t < T; t += RG) {
        float al, be;
        ab_pair_tree<NJ>(a, sm.u.wab, t, lane, dt, sa, al, be);
        if (lane == 0) {
            sm.g[t] = al;
            sm.b[t] = be;
        }
    }
    // Barrier ensures all warps finished reading sm.u.wab before recurrence reuses union as fork_ckpt!
    __syncthreads();

    // 3. Load raw QKV projections for all T tree nodes
    float xq[MAXT], xk[MAXT], xv[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        xq[t] = t < T ? a.qkv[(size_t) t * C + cq] : 0.0f;
        xk[t] = t < T ? a.qkv[(size_t) t * C + ck] : 0.0f;
        xv[t] = (t < T && rg == 1) ? a.qkv[(size_t) t * C + cv] : 0.0f;
    }

    // 4. Exact tree-ancestor conv1d + SiLU + q/k L2 norm
    float yq[MAXT], yk[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t >= T) break;
        yq[t] = conv_silu_tree<MAXT>(hq, wq, xq, topo.parent, t);
        yk[t] = conv_silu_tree<MAXT>(hk, wk, xk, topo.parent, t);
        float sq = yq[t] * yq[t], sk = yk[t] * yk[t];
        for (int o = 16; o > 0; o >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, o);
            sk += __shfl_xor_sync(0xffffffffu, sk, o);
        }
        if (lane == 0) {
            sm.part[0][t][rg] = sq;
            sm.part[1][t][rg] = sk;
        }
        if (rg == 1) {
            const float yv = conv_silu_tree<MAXT>(hv, wv, xv, topo.parent, t);
            sm.v[t][lane] = yv;
            if (a.h) a.h[(size_t) t * C + cv] = yv;
        }
    }
    __syncthreads();

    const bool write_qk = (rank == 0 && head < a.h_k);
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t >= T) break;
        const float ssq = sm.part[0][t][0] + sm.part[0][t][1] + sm.part[0][t][2] + sm.part[0][t][3];
        const float ssk = sm.part[1][t][0] + sm.part[1][t][1] + sm.part[1][t][2] + sm.part[1][t][3];
        yq[t] *= rsqrtf(ssq + a.eps);
        yk[t] *= rsqrtf(ssk + a.eps);
        sm.qn[t][tid] = yq[t];
        sm.kn[t][tid] = yk[t];
        if (write_qk && a.h) {
            a.h[(size_t) t * C + cq] = yq[t];
            a.h[(size_t) t * C + ck] = yk[t];
        }
    }
    if (tid < T) {
        if (rank == 0 && a.gate) a.gate[(size_t) tid * a.h_v + gh] = sm.g[tid];
        if (rank == 1 && a.beta) a.beta[(size_t) tid * a.h_v + gh] = sm.b[tid];
    }
    __syncthreads();

    // 5. On-Chip Shared-Memory LIFO Fork-Join Gated-DeltaNet Tree Recurrence (0 global checkpoint traffic!)
    int cur_node = -1;
    for (int t = 0; t < T; ++t) {
        const int par = topo.parent[t];
        if (t > 0 && par != cur_node) {
            const int slot = topo.fork_slot[par];
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                s[r] = sm.u.fork_ckpt[slot][rg * RPG + r][lane];
            }
        }
        const float g = __expf(sm.g[t]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sm.kn[t][rg * RPG + r], kv);
        sm.red_kv[rg][lane] = kv;
        __syncthreads();
        const float kv_col = sm.red_kv[0][lane] + sm.red_kv[1][lane] + sm.red_kv[2][lane] + sm.red_kv[3][lane];
        const float delta = (sm.v[t][lane] - g * kv_col) * sm.b[t];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sm.kn[t][rg * RPG + r] * delta);
            o = fmaf(s[r], sm.qn[t][rg * RPG + r], o);
        }
        sm.red_o[rg][lane] = o;
        __syncthreads();
        if (rg == 0) {
            const float oc = (sm.red_o[0][lane] + sm.red_o[1][lane] + sm.red_o[2][lane] + sm.red_o[3][lane]) *
                             rsqrtf((float) S);
            a.o[(size_t) t * value_dim + head * S + col] = oc;
        }
        cur_node = t;
        const int my_slot = topo.fork_slot[t];
        if (my_slot >= 0) {
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                sm.u.fork_ckpt[my_slot][rg * RPG + r][lane] = s[r];
            }
        }
    }
}

__global__ void __launch_bounds__(S) gdn_tree_state_commit_kernel(
    float* __restrict__ state, const float* __restrict__ h, const float* __restrict__ gate,
    const float* __restrict__ beta, int C, int h_k, int h_v, const TreeCommitPath path) {
    __shared__ float sk[S];
    __shared__ float red_kv[RG][32];
    const int head = blockIdx.x / 4;
    const int rank = blockIdx.x % 4;
    const int rg = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int tid = threadIdx.x;
    const int col = rank * 32 + lane;
    const int qh = head % h_k;
    const int qk = S * h_k;

    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];

    for (int step = 0; step < path.len; ++step) {
        const int t = path.nodes[step];
        sk[tid] = h[(size_t) t * C + qk + qh * S + tid];
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        const float b = beta[(size_t) t * h_v + head];
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red_kv[rg][lane] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][lane] + red_kv[1][lane] + red_kv[2][lane] + red_kv[3][lane];
        const float vt = h[(size_t) t * C + 2 * qk + head * S + col];
        const float delta = (vt - g * kv_col) * b;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
}

__global__ void gdn_tree_conv_commit_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int C,
                                            const TreeCommitPath path) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C || path.len <= 0) return;
    float h0 = hist[c * 3 + 0];
    float h1 = hist[c * 3 + 1];
    float h2 = hist[c * 3 + 2];
    for (int step = 0; step < path.len; ++step) {
        const int t = path.nodes[step];
        h0 = h1;
        h1 = h2;
        h2 = qkv[(size_t) t * C + c];
    }
    hist[c * 3 + 0] = h0;
    hist[c * 3 + 1] = h1;
    hist[c * 3 + 2] = h2;
}

template <int MAXT, int NJ>
size_t compute_smem_bytes(int n_slots) {
    using SmemT = RecTreeSmem<NJ, MAXT>;
    constexpr size_t header_bytes = offsetof(SmemT, u);
    constexpr size_t wab_bytes = (size_t) 2 * 32 * NJ * sizeof(uint4);
    const size_t ckpt_bytes = (size_t) n_slots * (size_t) S * 32u * sizeof(float);
    return header_bytes + (ckpt_bytes > wab_bytes ? ckpt_bytes : wab_bytes);
}

template <int MAXT, int NJ>
void launch_tree_impl(const DecRecArgs& a, const TreeTopology& topo, cudaStream_t stream) {
    using SmemT = RecTreeSmem<NJ, MAXT>;
    static bool configured = false;
    if (!configured) {
        const cudaError_t ae = cudaFuncSetAttribute(
            rec_tree_kernel<MAXT, NJ>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(SmemT));
        if (ae != cudaSuccess) {
            basalt::log::error("basalt", "dec_gdn_rec_tree: cudaFuncSetAttribute(%zu B) failed: %s",
                               sizeof(SmemT), cudaGetErrorString(ae));
            std::exit(1);
        }
        configured = true;
    }
    const size_t smem_bytes = compute_smem_bytes<MAXT, NJ>(topo.n_slots);
    const dim3 grid((unsigned) (a.h_v * 4));
    rec_tree_kernel<MAXT, NJ><<<grid, S, smem_bytes, stream>>>(a, topo);
}

}  // namespace

size_t dec_gdn_rec_tree_smem_bytes(int n_embd, int n_nodes, int n_slots) {
    if (n_embd == 5120) {
        return n_nodes <= 8 ? compute_smem_bytes<8, 20>(n_slots) : compute_smem_bytes<16, 20>(n_slots);
    }
    return n_nodes <= 8 ? compute_smem_bytes<8, 10>(n_slots) : compute_smem_bytes<16, 10>(n_slots);
}

void dec_gdn_rec_tree(const DecRecArgs& a, const TreeTopology& topo, void* stream) {
    if (topo.n_nodes < 1 || topo.n_nodes > kTreeMaxT || topo.n_slots < 0 || topo.n_slots > kTreeMaxSlots ||
        !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 || a.h_v % a.h_k != 0 || a.o == nullptr ||
        topo.parent[0] != -1) {
        basalt::log::error("basalt", "dec_gdn_rec_tree: invalid arguments (n_nodes=%d n_slots=%d n_embd=%d)",
                           topo.n_nodes, topo.n_slots, a.n_embd);
        std::exit(1);
    }
    int cur = 0;
    for (int t = 1; t < topo.n_nodes; ++t) {
        const int p = topo.parent[t];
        if (p < 0 || p >= t) {
            basalt::log::error("basalt", "dec_gdn_rec_tree: invalid parent[%d]=%d", t, p);
            std::exit(1);
        }
        if (p != cur && (topo.fork_slot[p] < 0 || topo.fork_slot[p] >= topo.n_slots)) {
            basalt::log::error("basalt", "dec_gdn_rec_tree: missing fork_slot for jump to parent=%d", p);
            std::exit(1);
        }
        cur = t;
    }
    const cudaStream_t s = (cudaStream_t) stream;
    if (a.n_embd == 5120) {
        if (topo.n_nodes <= 8) launch_tree_impl<8, 20>(a, topo, s);
        else launch_tree_impl<16, 20>(a, topo, s);
    } else {
        if (topo.n_nodes <= 8) launch_tree_impl<8, 10>(a, topo, s);
        else launch_tree_impl<16, 10>(a, topo, s);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "dec_gdn_rec_tree: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void gdn_tree_commit(float* state, const float* h, const float* qkv, const float* gate, const float* beta,
                     int C, int h_k, int h_v, const TreeCommitPath& path, void* stream) {
    if (path.len <= 0 || path.len > kTreeMaxT || !state || !h || !qkv || !gate || !beta) return;
    const cudaStream_t s = (cudaStream_t) stream;
    gdn_tree_state_commit_kernel<<<(unsigned) (h_v * 4), S, 0, s>>>(state, h, gate, beta, C, h_k, h_v, path);
    float* hist = state + (size_t) S * h_v * S;
    gdn_tree_conv_commit_kernel<<<(unsigned) ((C + 255) / 256), 256, 0, s>>>(hist, qkv, C, path);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "gdn_tree_commit: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
