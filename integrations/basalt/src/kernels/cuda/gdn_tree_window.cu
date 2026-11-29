// src/kernels/cuda/gdn_tree_window.cu - see include/basalt/kernels/gdn_tree_window.hpp.
#include "basalt/kernels/gdn_tree_window.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdlib>

namespace cg = cooperative_groups;

namespace basalt::kernels {
namespace {

constexpr int S = 128;
constexpr int RG = 4;
constexpr int RPG = S / RG;   // 32 rows per thread

// Exact 4-tap conv1d + SiLU over tree ancestor chain of node `t` from per-thread register cache (`MAXT <= 16`).
template <int MAXT>
__device__ __forceinline__ float conv_silu_tree_reg(const float (&hist)[3], const float (&w)[4],
                                                    const float (&x)[MAXT], const int32_t (&parent)[kTreeMaxT], int t) {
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
        v2 = x[p1];
    } else if (p3 < 0) {
        v0 = hist[2];
        v1 = x[p2];
        v2 = x[p1];
    } else {
        v0 = x[p3];
        v1 = x[p2];
        v2 = x[p1];
    }
    const float sum = v0 * w[0] + v1 * w[1] + v2 * w[2] + x[t] * w[3];
    return sum / (1.0f + __expf(-sum));
}

// Exact 4-tap conv1d + SiLU in-place over shared memory column (`MAXT == 32`): invoked in reverse DFS order
// (`t = T-1` down to `0`). Since DFS guarantees `p3 < p2 < p1 < t`, ancestor slots still hold raw inputs,
// eliminating 4x redundant global loads with zero register spills and zero extra SMEM.
__device__ __forceinline__ float conv_silu_tree_smem_col(const float (&hist)[3], const float (&w)[4],
                                                         const float* sm_col_base, int stride,
                                                         const int32_t (&parent)[kTreeMaxT], int t) {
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
        v2 = sm_col_base[p1 * stride];
    } else if (p3 < 0) {
        v0 = hist[2];
        v1 = sm_col_base[p2 * stride];
        v2 = sm_col_base[p1 * stride];
    } else {
        v0 = sm_col_base[p3 * stride];
        v1 = sm_col_base[p2 * stride];
        v2 = sm_col_base[p1 * stride];
    }
    const float x = sm_col_base[t * stride];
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
    int32_t parent[kTreeMaxT];
    int32_t fork_slot[kTreeMaxT];
    union {
        uint4 wab[2][32 * NJ];
        // Bank-conflict-free layout: lane (0..31) is fastest axis -> 32 distinct shared banks per warp.
        float fork_ckpt[kTreeMaxSlots][S][32];
    } u;
};

template <int MAXT, int NJ, bool USE_PDL>
__device__ __forceinline__ void rec_tree_body(const DecRecArgs& a, int T, RecTreeSmem<NJ, MAXT>& sm) {
    const int head = blockIdx.x / 4;
    const int rank = blockIdx.x % 4;
    const int rg = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int tid = threadIdx.x;
    const int col = rank * 32 + lane;

    const int qh = head % a.h_k;
    const int gh = head;
    const int qk = S * a.h_k;
    const int value_dim = S * a.h_v;
    const int C = a.C;

    // 1. Load untouched base recurrent state + constants (before pdl_wait: all read-only / earlier windows)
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

    // 2. Async-stage alpha/beta weights into sm.u.wab & compute gates (a.x is already complete before qkv/z product)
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
    // Wait for predecessor (qkv/z projection) before reading a.qkv.
    if constexpr (USE_PDL) pdl_wait();
    // Barrier ensures all warps finished reading sm.u.wab before recurrence reuses union as fork_ckpt.
    __syncthreads();

    // 3-4. Exact tree-ancestor conv1d + SiLU + q/k L2 norm:
    //   - MAXT <= 16: per-thread register cache + unrolled conv (matches linear dec_gdn_rec latency)
    //   - MAXT == 32: single coalesced load into SMEM + reverse DFS in-place conv (4x fewer global loads, 0 spills)
    if constexpr (MAXT <= 16) {
        float xq[MAXT], xk[MAXT], xv[MAXT];
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t < T) {
                xq[t] = a.qkv[(size_t) t * C + cq];
                xk[t] = a.qkv[(size_t) t * C + ck];
                if (rg == 1) xv[t] = a.qkv[(size_t) t * C + cv];
            } else {
                xq[t] = 0.0f;
                xk[t] = 0.0f;
                xv[t] = 0.0f;
            }
        }
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            const float yq = conv_silu_tree_reg<MAXT>(hq, wq, xq, sm.parent, t);
            const float yk = conv_silu_tree_reg<MAXT>(hk, wk, xk, sm.parent, t);
            sm.qn[t][tid] = yq;
            sm.kn[t][tid] = yk;
            float sq = yq * yq, sk = yk * yk;
            for (int o = 16; o > 0; o >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, o);
                sk += __shfl_xor_sync(0xffffffffu, sk, o);
            }
            if (lane == 0) {
                sm.part[0][t][rg] = sq;
                sm.part[1][t][rg] = sk;
            }
            if (rg == 1) {
                const float yv = conv_silu_tree_reg<MAXT>(hv, wv, xv, sm.parent, t);
                sm.v[t][lane] = yv;
                if (a.h) a.h[(size_t) t * C + cv] = yv;
            }
        }
    } else {
        for (int t = 0; t < T; ++t) {
            sm.qn[t][tid] = a.qkv[(size_t) t * C + cq];
            sm.kn[t][tid] = a.qkv[(size_t) t * C + ck];
            if (rg == 1) sm.v[t][lane] = a.qkv[(size_t) t * C + cv];
        }
        for (int t = T - 1; t >= 0; --t) {
            const float yq = conv_silu_tree_smem_col(hq, wq, &sm.qn[0][tid], S, sm.parent, t);
            const float yk = conv_silu_tree_smem_col(hk, wk, &sm.kn[0][tid], S, sm.parent, t);
            sm.qn[t][tid] = yq;
            sm.kn[t][tid] = yk;
            float sq = yq * yq, sk = yk * yk;
            for (int o = 16; o > 0; o >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, o);
                sk += __shfl_xor_sync(0xffffffffu, sk, o);
            }
            if (lane == 0) {
                sm.part[0][t][rg] = sq;
                sm.part[1][t][rg] = sk;
            }
            if (rg == 1) {
                const float yv = conv_silu_tree_smem_col(hv, wv, &sm.v[0][lane], 32, sm.parent, t);
                sm.v[t][lane] = yv;
                if (a.h) a.h[(size_t) t * C + cv] = yv;
            }
        }
    }
    __syncthreads();

    const bool write_qk = (rank == 0 && head < a.h_k);
    for (int t = 0; t < T; ++t) {
        const float ssq = sm.part[0][t][0] + sm.part[0][t][1] + sm.part[0][t][2] + sm.part[0][t][3];
        const float ssk = sm.part[1][t][0] + sm.part[1][t][1] + sm.part[1][t][2] + sm.part[1][t][3];
        const float yq = sm.qn[t][tid] * rsqrtf(ssq + a.eps);
        const float yk = sm.kn[t][tid] * rsqrtf(ssk + a.eps);
        sm.qn[t][tid] = yq;
        sm.kn[t][tid] = yk;
        if (write_qk && a.h) {
            a.h[(size_t) t * C + cq] = yq;
            a.h[(size_t) t * C + ck] = yk;
        }
    }
    if (tid < T) {
        if (rank == 0 && a.gate) a.gate[(size_t) tid * a.h_v + gh] = sm.g[tid];
        if (rank == 1 && a.beta) a.beta[(size_t) tid * a.h_v + gh] = sm.b[tid];
    }
    __syncthreads();

    // 5. On-Chip Shared-Memory LIFO Fork-Join Gated-DeltaNet Tree Recurrence (0 global checkpoint traffic)
    int cur_node = -1;
    for (int t = 0; t < T; ++t) {
        const int par = sm.parent[t];
        if (t > 0 && par != cur_node) {
            const int slot = sm.fork_slot[par];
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
        const int my_slot = sm.fork_slot[t];
        if (my_slot >= 0) {
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                sm.u.fork_ckpt[my_slot][rg * RPG + r][lane] = s[r];
            }
        }
    }
}

template <int MAXT, int NJ>
__global__ void __launch_bounds__(S) rec_tree_kernel(const DecRecArgs a, const TreeTopology topo) {
    extern __shared__ char smem_raw[];
    auto& sm = *reinterpret_cast<RecTreeSmem<NJ, MAXT>*>(smem_raw);
    if (threadIdx.x < kTreeMaxT) {
        sm.parent[threadIdx.x] = topo.parent[threadIdx.x];
        sm.fork_slot[threadIdx.x] = topo.fork_slot[threadIdx.x];
    }
    __syncthreads();
    rec_tree_body<MAXT, NJ, false>(a, topo.n_nodes, sm);
}

template <int MAXT, int NJ>
__global__ void __launch_bounds__(S) rec_tree_dev_kernel(const DecRecArgs a, int T,
                                                         const TreeTopology* __restrict__ topo_dev) {
    extern __shared__ char smem_raw[];
    auto& sm = *reinterpret_cast<RecTreeSmem<NJ, MAXT>*>(smem_raw);
    if (threadIdx.x < kTreeMaxT) {
        sm.parent[threadIdx.x] = topo_dev->parent[threadIdx.x];
        sm.fork_slot[threadIdx.x] = topo_dev->fork_slot[threadIdx.x];
    }
    __syncthreads();
    rec_tree_body<MAXT, NJ, true>(a, T, sm);
}

__device__ __forceinline__ float sq32_tree(float v) {
    float q = v * v;
    for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    return q;
}

template <int NJ, int MAXT>
struct RecTreeClusterSmem {
    float qn[MAXT][S];
    float kn[MAXT][S];
    float v[MAXT][32];
    float red_kv[RG][32];
    float red_o[RG][32];
    float part[2][MAXT][RG];
    float g[MAXT];
    float b[MAXT];
    float oc[MAXT][32];
    float wsum[MAXT][4];
    int32_t parent[kTreeMaxT];
    int32_t fork_slot[kTreeMaxT];
    union {
        uint4 wab[2][32 * NJ];
        float fork_ckpt[kTreeMaxSlots][S][32];
    } u;
};

template <int MAXT, int NJ>
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(S) rec_tree_cluster_dev_kernel(
    const DecRecArgs a, int T, const TreeTopology* __restrict__ topo_dev) {
    extern __shared__ char smem_raw[];
    auto& sm = *reinterpret_cast<RecTreeClusterSmem<NJ, MAXT>*>(smem_raw);
    cg::cluster_group cluster = cg::this_cluster();

    const int head = blockIdx.x / 4;
    const int rank = blockIdx.x % 4;
    const int rg = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int tid = threadIdx.x;
    const int col = rank * 32 + lane;

    if (tid < kTreeMaxT) {
        sm.parent[tid] = topo_dev->parent[tid];
        sm.fork_slot[tid] = topo_dev->fork_slot[tid];
    }

    const int qh = head % a.h_k;
    const int gh = head;
    const int qk = S * a.h_k;
    const int value_dim = S * a.h_v;
    const int C = a.C;

    // 1. Load untouched base recurrent state + conv constants + norm gamma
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

    for (int i = tid; i < 2 * 32 * NJ; i += S) {
        const int r = i / (32 * NJ), k = i % (32 * NJ);
        const uint4* src = reinterpret_cast<const uint4*>((r ? a.w_beta : a.w_alpha) + (size_t) gh * a.n_embd) + k;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(
                         (uint32_t) __cvta_generic_to_shared(&sm.u.wab[r][k])),
                     "l"(src)
                     : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    const float gam = a.gamma[col];
    if (a.early_trigger) pdl_launch_dependents();

    // 2. Distributed 4-rank gate projection (4x fewer dot products per block, matching linear rec_kernel)
    const float dt = a.dt[gh], sa = a.ssm_a[gh];
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    for (int t = rank * RG + rg; t < T; t += 4 * RG) {
        float al, be;
        ab_pair_tree<NJ>(a, sm.u.wab, t, lane, dt, sa, al, be);
        if (lane < 4) {
            *cluster.map_shared_rank(&sm.g[t], lane) = al;
            *cluster.map_shared_rank(&sm.b[t], lane) = be;
        }
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    pdl_wait();
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");

    // 3-4. Exact tree-ancestor conv1d + SiLU + q/k L2 norm (register-cached for MAXT<=16, reverse-SMEM for MAXT==32)
    if constexpr (MAXT <= 16) {
        float xq[MAXT], xk[MAXT], xv[MAXT];
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t < T) {
                xq[t] = a.qkv[(size_t) t * C + cq];
                xk[t] = a.qkv[(size_t) t * C + ck];
                if (rg == 1) xv[t] = a.qkv[(size_t) t * C + cv];
            } else {
                xq[t] = 0.0f;
                xk[t] = 0.0f;
                xv[t] = 0.0f;
            }
        }
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            const float yq = conv_silu_tree_reg<MAXT>(hq, wq, xq, sm.parent, t);
            const float yk = conv_silu_tree_reg<MAXT>(hk, wk, xk, sm.parent, t);
            sm.qn[t][tid] = yq;
            sm.kn[t][tid] = yk;
            float sq = yq * yq, sk = yk * yk;
            for (int o = 16; o > 0; o >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, o);
                sk += __shfl_xor_sync(0xffffffffu, sk, o);
            }
            if (lane == 0) {
                sm.part[0][t][rg] = sq;
                sm.part[1][t][rg] = sk;
            }
            if (rg == 1) {
                const float yv = conv_silu_tree_reg<MAXT>(hv, wv, xv, sm.parent, t);
                sm.v[t][lane] = yv;
                if (a.h) a.h[(size_t) t * C + cv] = yv;
            }
        }
    } else {
        for (int t = 0; t < T; ++t) {
            sm.qn[t][tid] = a.qkv[(size_t) t * C + cq];
            sm.kn[t][tid] = a.qkv[(size_t) t * C + ck];
            if (rg == 1) sm.v[t][lane] = a.qkv[(size_t) t * C + cv];
        }
        for (int t = T - 1; t >= 0; --t) {
            const float yq = conv_silu_tree_smem_col(hq, wq, &sm.qn[0][tid], S, sm.parent, t);
            const float yk = conv_silu_tree_smem_col(hk, wk, &sm.kn[0][tid], S, sm.parent, t);
            sm.qn[t][tid] = yq;
            sm.kn[t][tid] = yk;
            float sq = yq * yq, sk = yk * yk;
            for (int o = 16; o > 0; o >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, o);
                sk += __shfl_xor_sync(0xffffffffu, sk, o);
            }
            if (lane == 0) {
                sm.part[0][t][rg] = sq;
                sm.part[1][t][rg] = sk;
            }
            if (rg == 1) {
                const float yv = conv_silu_tree_smem_col(hv, wv, &sm.v[0][lane], 32, sm.parent, t);
                sm.v[t][lane] = yv;
                if (a.h) a.h[(size_t) t * C + cv] = yv;
            }
        }
    }
    __syncthreads();

    const bool write_qk = (rank == 0 && head < a.h_k);
    for (int t = 0; t < T; ++t) {
        const float ssq = sm.part[0][t][0] + sm.part[0][t][1] + sm.part[0][t][2] + sm.part[0][t][3];
        const float ssk = sm.part[1][t][0] + sm.part[1][t][1] + sm.part[1][t][2] + sm.part[1][t][3];
        const float yq = sm.qn[t][tid] * rsqrtf(ssq + a.eps);
        const float yk = sm.kn[t][tid] * rsqrtf(ssk + a.eps);
        sm.qn[t][tid] = yq;
        sm.kn[t][tid] = yk;
        if (write_qk && a.h) {
            a.h[(size_t) t * C + cq] = yq;
            a.h[(size_t) t * C + ck] = yk;
        }
    }
    if (tid < T) {
        if (rank == 0 && a.gate) a.gate[(size_t) tid * a.h_v + gh] = sm.g[tid];
        if (rank == 1 && a.beta) a.beta[(size_t) tid * a.h_v + gh] = sm.b[tid];
    }
    __syncthreads();

    // 5. On-Chip Shared-Memory LIFO Fork-Join Tree Recurrence
    float wsum_t = 0.0f;
    int cur_node = -1;
    for (int t = 0; t < T; ++t) {
        const int par = sm.parent[t];
        if (t > 0 && par != cur_node) {
            const int slot = sm.fork_slot[par];
#pragma unroll
            for (int r = 0; r < RPG; ++r) s[r] = sm.u.fork_ckpt[slot][rg * RPG + r][lane];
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
            const float sq_part = sq32_tree(oc);
            sm.oc[t][lane] = oc;
            if (lane == t) wsum_t = sq_part;
        }
        cur_node = t;
        const int my_slot = sm.fork_slot[t];
        if (my_slot >= 0) {
#pragma unroll
            for (int r = 0; r < RPG; ++r) sm.u.fork_ckpt[my_slot][rg * RPG + r][lane] = s[r];
        }
    }

    // 6. Distributed SMEM RMSNorm reduction + SiLU/Sigmoid gate + BF16/FP32 output (zero intermediate HBM!)
    if (rg == 0) {
#pragma unroll
        for (int t0 = 0; t0 < MAXT; t0 += 8) {
            const int t = t0 + lane / 4, r = lane % 4;
            const float v = __shfl_sync(0xffffffffu, wsum_t, t & 31);
            if (t < T) *cluster.map_shared_rank(&sm.wsum[t][rank], r) = v;
        }
    }
    cluster.sync();
    if (rg == 0) {
        for (int t = 0; t < T; ++t) {
            const float ss = sm.wsum[t][0] + sm.wsum[t][1] + sm.wsum[t][2] + sm.wsum[t][3];
            const float scale = rsqrtf(ss / (float) S + a.eps);
            const float z = a.z[(size_t) t * value_dim + head * S + col];
            const float act = a.gate_act == GdnGate::Silu ? z / (1.0f + __expf(-z)) : 1.0f / (1.0f + __expf(-z));
            const float yv = sm.oc[t][lane] * scale * gam * act;
            if (a.y) a.y[(size_t) t * value_dim + head * S + col] = yv;
            if (a.y16) a.y16[(size_t) t * value_dim + head * S + col] = __bfloat16_as_ushort(__float2bfloat16_rn(yv));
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
        for (int r = 0; r < RPG; ++r) s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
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

// Single-launch multi-layer non-contiguous path commit (mirrors gdn_commit.cuh).
template <int MAXT>
struct TreeCommitPre {
    float s[RPG];
    float k[MAXT], v[MAXT], g[MAXT], b[MAXT];
};

template <int MAXT>
__device__ __forceinline__ void tree_commit_pre_load(const GdnCommitLayers& a, int per_layer, int n,
                                                     const int32_t (&nodes)[kTreeMaxT], int i, TreeCommitPre<MAXT>& p) {
    const int l = i / per_layer, j = i - l * per_layer;
    const int head = j >> 2, cblk = j & 3;
    const float* hbuf = a.h + (size_t) l * a.h_stride;
    const float* gate = a.gate + (size_t) l * a.gb_stride;
    const float* beta = a.beta + (size_t) l * a.gb_stride;
    const int col = cblk * 32 + threadIdx.x;
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int qk = S * a.h_k;
    const int qh = head % a.h_k;
#pragma unroll
    for (int step = 0; step < MAXT; ++step) {
        if (step >= n) break;
        const int t = nodes[step];
        const float* ht = hbuf + (size_t) t * a.C;
        p.k[step] = ht[qk + qh * S + tid];
        p.v[step] = ht[2 * qk + head * S + col];
        p.g[step] = gate[(size_t) t * a.h_v + head];
        p.b[step] = beta[(size_t) t * a.h_v + head];
    }
    const float* base = a.state + (size_t) l * a.state_stride + ((size_t) (threadIdx.y * RPG) * a.h_v + head) * S + col;
    const size_t row_stride = (size_t) a.h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) p.s[r] = base[r * row_stride];
}

template <int MAXT>
__device__ __forceinline__ void tree_commit_pre_run(const GdnCommitLayers& a, int per_layer, int n, int i,
                                                    TreeCommitPre<MAXT>& p) {
    __shared__ float sk[MAXT][S];
    __shared__ float red[2][RG][32];
    const int l = i / per_layer, j = i - l * per_layer;
    const int head = j >> 2, cblk = j & 3;
    const int col_local = threadIdx.x, rg = threadIdx.y;
    const int col = cblk * 32 + col_local;
    const int tid = rg * 32 + col_local;
    __syncthreads();
#pragma unroll
    for (int step = 0; step < MAXT; ++step) {
        if (step >= n) break;
        sk[step][tid] = p.k[step];
    }
    __syncthreads();
#pragma unroll
    for (int step = 0; step < MAXT; ++step) {
        if (step >= n) break;
        const float gt = __expf(p.g[step]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(p.s[r], sk[step][rg * RPG + r], kv);
        red[step & 1][rg][col_local] = kv;
        __syncthreads();
        const float kv_col = red[step & 1][0][col_local] + red[step & 1][1][col_local] +
                             red[step & 1][2][col_local] + red[step & 1][3][col_local];
        const float delta = (p.v[step] - gt * kv_col) * p.b[step];
#pragma unroll
        for (int r = 0; r < RPG; ++r) p.s[r] = fmaf(gt, p.s[r], sk[step][rg * RPG + r] * delta);
    }
    float* base = a.state + (size_t) l * a.state_stride + ((size_t) (rg * RPG) * a.h_v + head) * S + col;
    const size_t row_stride = (size_t) a.h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = p.s[r];
}

template <int MAXT>
__global__ void __launch_bounds__(32 * RG) gdn_tree_commit_layers_kernel(
    GdnCommitLayers a, const TreeCommitPath* __restrict__ path_dev, int conv_blocks) {
    __shared__ int32_t nodes[kTreeMaxT];
    const int tid = threadIdx.y * 32 + threadIdx.x;
    if (tid < kTreeMaxT) nodes[tid] = path_dev->nodes[tid];
    const int n = min(path_dev->len, MAXT);
    __syncthreads();
    if (n <= 0) return;

    const int per_state = a.h_v * (S / 32), per_layer = per_state + conv_blocks, total = per_layer * a.n_layers;
    const int step = gridDim.x;
    TreeCommitPre<MAXT> cur, nxt;
    bool cur_state = (int) blockIdx.x < total && (int) blockIdx.x % per_layer < per_state;
    if (cur_state) tree_commit_pre_load<MAXT>(a, per_layer, n, nodes, blockIdx.x, cur);
    for (int i = blockIdx.x; i < total; i += step) {
        const int in = i + step;
        const bool next_state = in < total && in % per_layer < per_state;
        if (next_state) tree_commit_pre_load<MAXT>(a, per_layer, n, nodes, in, nxt);
        if (cur_state) {
            tree_commit_pre_run<MAXT>(a, per_layer, n, i, cur);
        } else {
            const int l = i / per_layer, j = i - l * per_layer;
            const int c = (j - per_state) * 32 * RG + tid;
            if (c < a.C) {
                float* hist = a.state + (size_t) l * a.state_stride + (size_t) S * a.h_v * S;
                const float* qkv = a.qkv + (size_t) l * a.h_stride;
                float h0 = hist[c * 3 + 0];
                float h1 = hist[c * 3 + 1];
                float h2 = hist[c * 3 + 2];
                for (int k = 0; k < n; ++k) {
                    h0 = h1;
                    h1 = h2;
                    h2 = qkv[(size_t) nodes[k] * a.C + c];
                }
                hist[c * 3 + 0] = h0;
                hist[c * 3 + 1] = h1;
                hist[c * 3 + 2] = h2;
            }
        }
        cur_state = next_state;
        if (next_state) cur = nxt;
    }
}

// Wide multi-layer non-contiguous path commit (max_n in 17..32): streams k/v/g/b per step so register pressure stays low.
__global__ void __launch_bounds__(32 * RG) gdn_tree_commit_layers_wide_kernel(
    GdnCommitLayers a, const TreeCommitPath* __restrict__ path_dev, int conv_blocks) {
    __shared__ int32_t nodes[kTreeMaxT];
    __shared__ float sk[S];
    __shared__ float red[RG][32];
    const int col_local = threadIdx.x, rg = threadIdx.y;
    const int tid = rg * 32 + col_local;
    if (tid < kTreeMaxT) nodes[tid] = path_dev->nodes[tid];
    const int n = min(path_dev->len, kTreeMaxT);
    __syncthreads();
    if (n <= 0) return;

    const int per_state = a.h_v * (S / 32), per_layer = per_state + conv_blocks, total = per_layer * a.n_layers;
    const int qk = S * a.h_k;
    for (int i = blockIdx.x; i < total; i += gridDim.x) {
        const int l = i / per_layer, j = i - l * per_layer;
        if (j < per_state) {
            const int head = j >> 2, cblk = j & 3;
            const int col = cblk * 32 + col_local;
            const int qh = head % a.h_k;
            const float* hbuf = a.h + (size_t) l * a.h_stride;
            const float* gate = a.gate + (size_t) l * a.gb_stride;
            const float* beta = a.beta + (size_t) l * a.gb_stride;
            float* base = a.state + (size_t) l * a.state_stride + ((size_t) (rg * RPG) * a.h_v + head) * S + col;
            const size_t row_stride = (size_t) a.h_v * S;
            float s[RPG];
#pragma unroll
            for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
            for (int step = 0; step < n; ++step) {
                const int t = nodes[step];
                const float* ht = hbuf + (size_t) t * a.C;
                sk[tid] = ht[qk + qh * S + tid];
                __syncthreads();
                const float gt = __expf(gate[(size_t) t * a.h_v + head]);
                const float bt = beta[(size_t) t * a.h_v + head];
                float kv = 0.0f;
#pragma unroll
                for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
                red[rg][col_local] = kv;
                __syncthreads();
                const float kv_col = red[0][col_local] + red[1][col_local] + red[2][col_local] + red[3][col_local];
                const float vt = ht[2 * qk + head * S + col];
                const float delta = (vt - gt * kv_col) * bt;
#pragma unroll
                for (int r = 0; r < RPG; ++r) s[r] = fmaf(gt, s[r], sk[rg * RPG + r] * delta);
                __syncthreads();
            }
#pragma unroll
            for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
        } else {
            const int c = (j - per_state) * 32 * RG + tid;
            if (c < a.C) {
                float* hist = a.state + (size_t) l * a.state_stride + (size_t) S * a.h_v * S;
                const float* qkv = a.qkv + (size_t) l * a.h_stride;
                float h0 = hist[c * 3 + 0];
                float h1 = hist[c * 3 + 1];
                float h2 = hist[c * 3 + 2];
                for (int k = 0; k < n; ++k) {
                    h0 = h1;
                    h1 = h2;
                    h2 = qkv[(size_t) nodes[k] * a.C + c];
                }
                hist[c * 3 + 0] = h0;
                hist[c * 3 + 1] = h1;
                hist[c * 3 + 2] = h2;
            }
        }
    }
}

__global__ void compact_rows_f32_kernel(float* __restrict__ buf, int width, TreeCommitPath path) {
    for (int i = 0; i < path.len; ++i) {
        const int src = path.nodes[i];
        if (src != i) {
            float* dst_p = buf + (size_t) i * width;
            const float* src_p = buf + (size_t) src * width;
            for (int c = threadIdx.x; c < width; c += blockDim.x) dst_p[c] = src_p[c];
        }
        __syncthreads();
    }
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
void ensure_smem_attr(const void* fn, size_t max_bytes) {
    static std::atomic<bool> configured{false};
    if (configured.load(std::memory_order_acquire)) return;
    const cudaError_t ae = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) max_bytes);
    if (ae != cudaSuccess) {
        basalt::log::error("basalt", "dec_gdn_rec_tree: cudaFuncSetAttribute(%zu B) failed: %s",
                           max_bytes, cudaGetErrorString(ae));
        std::exit(1);
    }
    configured.store(true, std::memory_order_release);
}

template <int MAXT, int NJ>
void launch_tree_impl(const DecRecArgs& a, const TreeTopology& topo, cudaStream_t stream) {
    constexpr int kMaxOptSlots = MAXT <= 16 ? kTreeMaxSlots : 3;
    ensure_smem_attr<MAXT, NJ>((const void*) rec_tree_kernel<MAXT, NJ>, compute_smem_bytes<MAXT, NJ>(kMaxOptSlots));
    const size_t smem_bytes = compute_smem_bytes<MAXT, NJ>(topo.n_slots);
    const dim3 grid((unsigned) (a.h_v * 4));
    rec_tree_kernel<MAXT, NJ><<<grid, S, smem_bytes, stream>>>(a, topo);
}

template <int MAXT, int NJ>
void launch_tree_dev_impl(const DecRecArgs& a, int n_tok, const TreeTopology* topo_dev, int max_slots,
                          cudaStream_t stream) {
    constexpr int kMaxOptSlots = MAXT <= 16 ? kTreeMaxSlots : 3;
    const size_t max_bytes = compute_smem_bytes<MAXT, NJ>(kMaxOptSlots);
    static std::atomic<bool> configured{false};
    if (!configured.load(std::memory_order_acquire)) {
        const cudaError_t ae = cudaFuncSetAttribute(
            rec_tree_dev_kernel<MAXT, NJ>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) max_bytes);
        if (ae != cudaSuccess) {
            basalt::log::error("basalt", "dec_gdn_rec_tree_dev: cudaFuncSetAttribute(%zu B) failed: %s",
                               max_bytes, cudaGetErrorString(ae));
            std::exit(1);
        }
        configured.store(true, std::memory_order_release);
    }
    const size_t smem_bytes = compute_smem_bytes<MAXT, NJ>(max_slots);
    const dim3 grid((unsigned) (a.h_v * 4));
    launch_pdl(rec_tree_dev_kernel<MAXT, NJ>, grid, dim3(S), smem_bytes, stream, a, n_tok, topo_dev);
}

template <int MAXT, int NJ>
size_t compute_cluster_smem_bytes(int n_slots) {
    using SmemT = RecTreeClusterSmem<NJ, MAXT>;
    constexpr size_t header_bytes = offsetof(SmemT, u);
    constexpr size_t wab_bytes = (size_t) 2 * 32 * NJ * sizeof(uint4);
    const size_t ckpt_bytes = (size_t) n_slots * (size_t) S * 32u * sizeof(float);
    return header_bytes + (ckpt_bytes > wab_bytes ? ckpt_bytes : wab_bytes);
}

template <int MAXT, int NJ>
void launch_tree_fused_dev_impl(const DecRecArgs& a, int n_tok, const TreeTopology* topo_dev, int max_slots,
                                cudaStream_t stream) {
    constexpr int kMaxOptSlots = MAXT <= 16 ? kTreeMaxSlots : 3;
    const size_t max_bytes = compute_cluster_smem_bytes<MAXT, NJ>(kMaxOptSlots);
    static std::atomic<bool> configured{false};
    if (!configured.load(std::memory_order_acquire)) {
        const cudaError_t ae = cudaFuncSetAttribute(
            rec_tree_cluster_dev_kernel<MAXT, NJ>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) max_bytes);
        if (ae != cudaSuccess) {
            basalt::log::error("basalt", "dec_gdn_rec_tree_fused_dev: cudaFuncSetAttribute(%zu B) failed: %s",
                               max_bytes, cudaGetErrorString(ae));
            std::exit(1);
        }
        configured.store(true, std::memory_order_release);
    }
    const size_t smem_bytes = compute_cluster_smem_bytes<MAXT, NJ>(max_slots);
    const dim3 grid((unsigned) (a.h_v * 4));
    launch_pdl(rec_tree_cluster_dev_kernel<MAXT, NJ>, grid, dim3(S), smem_bytes, stream, a, n_tok, topo_dev);
}

}  // namespace

size_t dec_gdn_rec_tree_smem_bytes(int n_embd, int n_nodes, int n_slots) {
    if (n_embd == 5120) {
        return n_nodes <= 8 ? compute_smem_bytes<8, 20>(n_slots)
                            : n_nodes <= 16 ? compute_smem_bytes<16, 20>(n_slots)
                                            : compute_smem_bytes<32, 20>(n_slots);
    }
    if (n_embd == 2048) {
        return n_nodes <= 8 ? compute_smem_bytes<8, 8>(n_slots)
                            : n_nodes <= 16 ? compute_smem_bytes<16, 8>(n_slots)
                                            : compute_smem_bytes<32, 8>(n_slots);
    }
    return n_nodes <= 8 ? compute_smem_bytes<8, 10>(n_slots)
                        : n_nodes <= 16 ? compute_smem_bytes<16, 10>(n_slots)
                                        : compute_smem_bytes<32, 10>(n_slots);
}

size_t dec_gdn_rec_tree_fused_smem_bytes(int n_embd, int n_nodes, int n_slots) {
    if (n_embd == 5120) {
        return n_nodes <= 8 ? compute_cluster_smem_bytes<8, 20>(n_slots)
                            : n_nodes <= 16 ? compute_cluster_smem_bytes<16, 20>(n_slots)
                                            : compute_cluster_smem_bytes<32, 20>(n_slots);
    }
    if (n_embd == 2048) {
        return n_nodes <= 8 ? compute_cluster_smem_bytes<8, 8>(n_slots)
                            : n_nodes <= 16 ? compute_cluster_smem_bytes<16, 8>(n_slots)
                                            : compute_cluster_smem_bytes<32, 8>(n_slots);
    }
    return n_nodes <= 8 ? compute_cluster_smem_bytes<8, 10>(n_slots)
                        : n_nodes <= 16 ? compute_cluster_smem_bytes<16, 10>(n_slots)
                                        : compute_cluster_smem_bytes<32, 10>(n_slots);
}

void dec_gdn_rec_tree(const DecRecArgs& a, const TreeTopology& topo, void* stream) {
    const int slot_cap = topo.n_nodes <= 16 ? kTreeMaxSlots : 3;
    if (topo.n_nodes < 1 || topo.n_nodes > kTreeMaxT || topo.n_slots < 0 || topo.n_slots > slot_cap ||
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
        else if (topo.n_nodes <= 16) launch_tree_impl<16, 20>(a, topo, s);
        else launch_tree_impl<32, 20>(a, topo, s);
    } else if (a.n_embd == 2048) {
        if (topo.n_nodes <= 8) launch_tree_impl<8, 8>(a, topo, s);
        else if (topo.n_nodes <= 16) launch_tree_impl<16, 8>(a, topo, s);
        else launch_tree_impl<32, 8>(a, topo, s);
    } else {
        if (topo.n_nodes <= 8) launch_tree_impl<8, 10>(a, topo, s);
        else if (topo.n_nodes <= 16) launch_tree_impl<16, 10>(a, topo, s);
        else launch_tree_impl<32, 10>(a, topo, s);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "dec_gdn_rec_tree: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void dec_gdn_rec_tree_dev(const DecRecArgs& a, int n_tok, const TreeTopology* topo_dev, int max_slots, void* stream) {
    const int slot_cap = n_tok <= 16 ? kTreeMaxSlots : 3;
    if (n_tok < 1 || n_tok > kTreeMaxT || max_slots < 0 || max_slots > slot_cap || !topo_dev ||
        !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 || a.h_v % a.h_k != 0 || a.o == nullptr) {
        basalt::log::error("basalt", "dec_gdn_rec_tree_dev: invalid arguments");
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    if (a.n_embd == 5120) {
        if (n_tok <= 8) launch_tree_dev_impl<8, 20>(a, n_tok, topo_dev, max_slots, s);
        else if (n_tok <= 16) launch_tree_dev_impl<16, 20>(a, n_tok, topo_dev, max_slots, s);
        else launch_tree_dev_impl<32, 20>(a, n_tok, topo_dev, max_slots, s);
    } else if (a.n_embd == 2048) {
        if (n_tok <= 8) launch_tree_dev_impl<8, 8>(a, n_tok, topo_dev, max_slots, s);
        else if (n_tok <= 16) launch_tree_dev_impl<16, 8>(a, n_tok, topo_dev, max_slots, s);
        else launch_tree_dev_impl<32, 8>(a, n_tok, topo_dev, max_slots, s);
    } else {
        if (n_tok <= 8) launch_tree_dev_impl<8, 10>(a, n_tok, topo_dev, max_slots, s);
        else if (n_tok <= 16) launch_tree_dev_impl<16, 10>(a, n_tok, topo_dev, max_slots, s);
        else launch_tree_dev_impl<32, 10>(a, n_tok, topo_dev, max_slots, s);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "dec_gdn_rec_tree_dev: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void dec_gdn_rec_tree_fused_dev(const DecRecArgs& a, int n_tok, const TreeTopology* topo_dev, int max_slots,
                                void* stream) {
    const int slot_cap = n_tok <= 16 ? kTreeMaxSlots : 3;
    if (n_tok < 1 || n_tok > kTreeMaxT || max_slots < 0 || max_slots > slot_cap || !topo_dev ||
        !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 || a.h_v % a.h_k != 0 || !a.z || !a.gamma) {
        basalt::log::error("basalt", "dec_gdn_rec_tree_fused_dev: invalid arguments");
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    if (a.n_embd == 5120) {
        if (n_tok <= 8) launch_tree_fused_dev_impl<8, 20>(a, n_tok, topo_dev, max_slots, s);
        else if (n_tok <= 16) launch_tree_fused_dev_impl<16, 20>(a, n_tok, topo_dev, max_slots, s);
        else launch_tree_fused_dev_impl<32, 20>(a, n_tok, topo_dev, max_slots, s);
    } else if (a.n_embd == 2048) {
        if (n_tok <= 8) launch_tree_fused_dev_impl<8, 8>(a, n_tok, topo_dev, max_slots, s);
        else if (n_tok <= 16) launch_tree_fused_dev_impl<16, 8>(a, n_tok, topo_dev, max_slots, s);
        else launch_tree_fused_dev_impl<32, 8>(a, n_tok, topo_dev, max_slots, s);
    } else {
        if (n_tok <= 8) launch_tree_fused_dev_impl<8, 10>(a, n_tok, topo_dev, max_slots, s);
        else if (n_tok <= 16) launch_tree_fused_dev_impl<16, 10>(a, n_tok, topo_dev, max_slots, s);
        else launch_tree_fused_dev_impl<32, 10>(a, n_tok, topo_dev, max_slots, s);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "dec_gdn_rec_tree_fused_dev: %s", cudaGetErrorString(e));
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

void gdn_tree_commit_layers(const GdnCommitLayers& a, const TreeCommitPath* path_dev, int max_n, void* stream,
                            int blocks) {
    if (a.n_layers <= 0 || !path_dev || max_n <= 0) return;
    const int conv_blocks = (a.C + 32 * RG - 1) / (32 * RG);
    const dim3 grid((unsigned) (blocks > 0 ? blocks : 1)), block(32, RG);
    if (max_n <= 8) gdn_tree_commit_layers_kernel<8><<<grid, block, 0, (cudaStream_t) stream>>>(a, path_dev, conv_blocks);
    else if (max_n <= 16) gdn_tree_commit_layers_kernel<16><<<grid, block, 0, (cudaStream_t) stream>>>(a, path_dev, conv_blocks);
    else gdn_tree_commit_layers_wide_kernel<<<grid, block, 0, (cudaStream_t) stream>>>(a, path_dev, conv_blocks);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "gdn_tree_commit_layers: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void compact_rows_f32(float* buf, int width, const TreeCommitPath& path, void* stream) {
    if (!buf || width <= 0 || path.len <= 1) return;
    bool need = false;
    for (int i = 0; i < path.len; ++i) {
        if (path.nodes[i] != i) {
            need = true;
            break;
        }
    }
    if (!need) return;
    compact_rows_f32_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(buf, width, path);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "compact_rows_f32: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
