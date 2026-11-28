// tests/kernels/gdn_tree_cuda_test.cu - Live Blackwell SM120 Bit-Exact Parity & Latency Benchmark
// for Fork-Join Gated-DeltaNet Tree Verification (`dec_gdn_rec_tree` vs Basalt's `dec_gdn_rec_split`).
#include "basalt/kernels/gdn_tree_window.hpp"
#include "basalt/kernels/gdn_window.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <vector>

using namespace basalt::kernels;

namespace {

void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA FAIL (%s): %s\n", msg, cudaGetErrorString(e));
        std::exit(1);
    }
}

float det_rand(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return ((float) (s >> 8) / 16777216.0f) * 2.0f - 1.0f;
}

float verify_topology_parity(const DecRecArgs& args, const TreeTopology& topo,
                             const std::vector<std::vector<int>>& branches,
                             const std::vector<float>& h_qkv, const std::vector<float>& h_x,
                             float* d_qkv_b, float* d_x_b, float* d_h_b, float* d_gate_b, float* d_beta_b,
                             float* d_o_tree, float* d_o_ref, int C, int N_EMBD, int VD) {
    const int N = topo.n_nodes;
    dec_gdn_rec_tree(args, topo, nullptr);
    ck(cudaDeviceSynchronize(), "sync tree");
    std::vector<float> h_o_tree((size_t) N * VD);
    ck(cudaMemcpy(h_o_tree.data(), d_o_tree, h_o_tree.size() * sizeof(float), cudaMemcpyDeviceToHost), "cp o_tree");

    float max_err = 0.0f;
    for (const auto& br : branches) {
        const int L = (int) br.size();
        std::vector<float> b_qkv((size_t) L * C), b_x((size_t) L * N_EMBD);
        for (int i = 0; i < L; ++i) {
            std::memcpy(&b_qkv[(size_t) i * C], &h_qkv[(size_t) br[i] * C], (size_t) C * sizeof(float));
            std::memcpy(&b_x[(size_t) i * N_EMBD], &h_x[(size_t) br[i] * N_EMBD], (size_t) N_EMBD * sizeof(float));
        }
        ck(cudaMemcpy(d_qkv_b, b_qkv.data(), b_qkv.size() * sizeof(float), cudaMemcpyHostToDevice), "cp b_qkv");
        ck(cudaMemcpy(d_x_b, b_x.data(), b_x.size() * sizeof(float), cudaMemcpyHostToDevice), "cp b_x");

        DecRecArgs ref_a = args;
        ref_a.qkv = d_qkv_b;
        ref_a.x = d_x_b;
        ref_a.h = d_h_b;
        ref_a.gate = d_gate_b;
        ref_a.beta = d_beta_b;
        ref_a.o = d_o_ref;
        dec_gdn_rec_split(ref_a, L, nullptr);
        ck(cudaDeviceSynchronize(), "sync ref");

        std::vector<float> h_ref((size_t) L * VD);
        ck(cudaMemcpy(h_ref.data(), d_o_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "cp ref");
        for (int i = 0; i < L; ++i) {
            const int node = br[i];
            for (int d = 0; d < VD; ++d) {
                const float diff = std::fabs(h_o_tree[(size_t) node * VD + d] - h_ref[(size_t) i * VD + d]);
                if (diff > max_err) max_err = diff;
            }
        }
    }
    return max_err;
}

}  // namespace

int main() {
    // Exact Qwen3.8-27B Gated-DeltaNet layer geometry on Blackwell G4!
    constexpr int S = 128;
    constexpr int N_EMBD = 5120;
    constexpr int H_K = 16;
    constexpr int H_V = 48;
    constexpr int C = (2 * H_K + H_V) * S;  // 10240 channels
    constexpr int VD = H_V * S;             // 6144 value dim
    constexpr int N = 16;                   // 16-node multi-branch LLR trees

    // Topology A (Star Fan-out, D_fork = 1 -> 1 slot = 39.6 KB SMEM = ZERO extra SMEM over linear!)
    //   Root 0 fans out into 4 parallel LLR sources: MTP (1..4), Sub (5..8), Ins/Del (9..11), Suffix/3-Gram (12..15)
    TreeTopology topo_star{};
    topo_star.n_nodes = N;
    topo_star.n_slots = 1;
    const int star_parents[N] = {-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 0, 12, 13, 14};
    const int star_slots[N]   = { 0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1, -1,-1, -1, -1, -1};
    for (int i = 0; i < N; ++i) {
        topo_star.parent[i] = star_parents[i];
        topo_star.fork_slot[i] = star_slots[i];
    }
    const std::vector<std::vector<int>> star_branches = {
        {0, 1, 2, 3, 4},
        {0, 5, 6, 7, 8},
        {0, 9, 10, 11},
        {0, 12, 13, 14, 15},
    };

    // Topology B (Nested 3-Fork, 5-Branch Tree, D_fork = 2 via LIFO slot reuse -> 2 slots = 51.6 KB SMEM!)
    //   0 (slot 0) -> 1 -> 2 (slot 1) -> 3 -> 4; 2 -> 5
    //   0 -> 6 -> 7 (reuses slot 1!) -> 8 -> 9; 7 -> 10
    //   0 -> 11 -> 12 -> 13 -> 14 -> 15
    TreeTopology topo_nested{};
    topo_nested.n_nodes = N;
    topo_nested.n_slots = 2;
    const int nested_parents[N] = {-1, 0, 1, 2, 3, 2, 0, 6, 7, 8, 7, 0, 11, 12, 13, 14};
    const int nested_slots[N]   = { 0,-1, 1,-1,-1,-1,-1, 1,-1,-1,-1,-1, -1, -1, -1, -1};
    for (int i = 0; i < N; ++i) {
        topo_nested.parent[i] = nested_parents[i];
        topo_nested.fork_slot[i] = nested_slots[i];
    }
    const std::vector<std::vector<int>> nested_branches = {
        {0, 1, 2, 3, 4},
        {0, 1, 2, 5},
        {0, 6, 7, 8, 9},
        {0, 6, 7, 10},
        {0, 11, 12, 13, 14, 15},
    };

    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "device prop");
    std::printf("GPU: %s (SM %d.%d, %d SMs, maxOptinSmem=%zu B)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.sharedMemPerBlockOptin);

    uint32_t seed = 20261128u;
    const size_t state_elems = (size_t) S * H_V * S + (size_t) C * 3;
    std::vector<float> h_state(state_elems);
    std::vector<float> h_qkv((size_t) N * C);
    std::vector<float> h_conv_w((size_t) C * 4);
    std::vector<float> h_x((size_t) N * N_EMBD);
    std::vector<uint16_t> h_wa((size_t) H_V * N_EMBD);
    std::vector<uint16_t> h_wb((size_t) H_V * N_EMBD);
    std::vector<float> h_dt(H_V), h_sa(H_V), h_gamma(S, 1.0f);

    for (float& v : h_state) v = 0.05f * det_rand(seed);
    for (float& v : h_qkv) v = 0.25f * det_rand(seed);
    for (float& v : h_conv_w) v = 0.20f * det_rand(seed);
    for (float& v : h_x) v = 0.15f * det_rand(seed);
    for (uint16_t& w : h_wa) w = __bfloat16_as_ushort(__float2bfloat16_rn(0.05f * det_rand(seed)));
    for (uint16_t& w : h_wb) w = __bfloat16_as_ushort(__float2bfloat16_rn(0.05f * det_rand(seed)));
    for (int i = 0; i < H_V; ++i) {
        h_dt[i] = -1.5f + 0.3f * det_rand(seed);
        h_sa[i] = -0.25f - 0.1f * std::fabs(det_rand(seed));
    }

    float *d_state, *d_qkv, *d_cw, *d_x, *d_dt, *d_sa, *d_gam;
    float *d_h, *d_gate, *d_beta, *d_o_tree, *d_o_ref;
    float *d_qkv_b, *d_x_b, *d_h_b, *d_gate_b, *d_beta_b;
    uint16_t *d_wa, *d_wb;
    ck(cudaMalloc(&d_state, state_elems * sizeof(float)), "malloc state");
    ck(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(float)), "malloc qkv");
    ck(cudaMalloc(&d_cw, h_conv_w.size() * sizeof(float)), "malloc cw");
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc x");
    ck(cudaMalloc(&d_wa, h_wa.size() * sizeof(uint16_t)), "malloc wa");
    ck(cudaMalloc(&d_wb, h_wb.size() * sizeof(uint16_t)), "malloc wb");
    ck(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)), "malloc dt");
    ck(cudaMalloc(&d_sa, h_sa.size() * sizeof(float)), "malloc sa");
    ck(cudaMalloc(&d_gam, h_gamma.size() * sizeof(float)), "malloc gam");
    ck(cudaMalloc(&d_h, (size_t) N * C * sizeof(float)), "malloc h");
    ck(cudaMalloc(&d_gate, (size_t) N * H_V * sizeof(float)), "malloc gate");
    ck(cudaMalloc(&d_beta, (size_t) N * H_V * sizeof(float)), "malloc beta");
    ck(cudaMalloc(&d_o_tree, (size_t) N * VD * sizeof(float)), "malloc o_tree");
    ck(cudaMalloc(&d_o_ref, (size_t) N * VD * sizeof(float)), "malloc o_ref");
    ck(cudaMalloc(&d_qkv_b, (size_t) N * C * sizeof(float)), "malloc qkv_b");
    ck(cudaMalloc(&d_x_b, (size_t) N * N_EMBD * sizeof(float)), "malloc x_b");
    ck(cudaMalloc(&d_h_b, (size_t) N * C * sizeof(float)), "malloc h_b");
    ck(cudaMalloc(&d_gate_b, (size_t) N * H_V * sizeof(float)), "malloc gate_b");
    ck(cudaMalloc(&d_beta_b, (size_t) N * H_V * sizeof(float)), "malloc beta_b");

    ck(cudaMemcpy(d_state, h_state.data(), state_elems * sizeof(float), cudaMemcpyHostToDevice), "cp state");
    ck(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice), "cp qkv");
    ck(cudaMemcpy(d_cw, h_conv_w.data(), h_conv_w.size() * sizeof(float), cudaMemcpyHostToDevice), "cp cw");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "cp x");
    ck(cudaMemcpy(d_wa, h_wa.data(), h_wa.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cp wa");
    ck(cudaMemcpy(d_wb, h_wb.data(), h_wb.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cp wb");
    ck(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice), "cp dt");
    ck(cudaMemcpy(d_sa, h_sa.data(), h_sa.size() * sizeof(float), cudaMemcpyHostToDevice), "cp sa");
    ck(cudaMemcpy(d_gam, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice), "cp gam");

    DecRecArgs args{};
    args.state = d_state;
    args.qkv = d_qkv;
    args.conv_w = d_cw;
    args.x = d_x;
    args.w_alpha = d_wa;
    args.w_beta = d_wb;
    args.dt = d_dt;
    args.ssm_a = d_sa;
    args.gamma = d_gam;
    args.h = d_h;
    args.gate = d_gate;
    args.beta = d_beta;
    args.o = d_o_tree;
    args.C = C;
    args.n_embd = N_EMBD;
    args.h_k = H_K;
    args.h_v = H_V;
    args.eps = 1e-6f;
    args.early_trigger = false;

    // 1. Parity on Topology A (Star 4-branch, D_fork=1, 39.6 KB SMEM)
    const float star_err = verify_topology_parity(args, topo_star, star_branches, h_qkv, h_x,
                                                  d_qkv_b, d_x_b, d_h_b, d_gate_b, d_beta_b,
                                                  d_o_tree, d_o_ref, C, N_EMBD, VD);

    // 2. Parity on Topology B (Nested 3-fork 5-branch, D_fork=2 LIFO slot reuse, 51.6 KB SMEM)
    const float nested_err = verify_topology_parity(args, topo_nested, nested_branches, h_qkv, h_x,
                                                    d_qkv_b, d_x_b, d_h_b, d_gate_b, d_beta_b,
                                                    d_o_tree, d_o_ref, C, N_EMBD, VD);

    // 3. Exact tree path commit (`0 -> 6 -> 7 -> 10` from Topology B buffers) vs packed linear commit!
    TreeCommitPath cpath{{0, 6, 7, 10}, 4};
    float *d_state_tree, *d_state_lin;
    ck(cudaMalloc(&d_state_tree, state_elems * sizeof(float)), "malloc st_tree");
    ck(cudaMalloc(&d_state_lin, state_elems * sizeof(float)), "malloc st_lin");
    ck(cudaMemcpy(d_state_tree, h_state.data(), state_elems * sizeof(float), cudaMemcpyHostToDevice), "cp st_t");
    ck(cudaMemcpy(d_state_lin, h_state.data(), state_elems * sizeof(float), cudaMemcpyHostToDevice), "cp st_l");

    dec_gdn_rec_tree(args, topo_nested, nullptr);
    gdn_tree_commit(d_state_tree, d_h, d_qkv, d_gate, d_beta, C, H_K, H_V, cpath, nullptr);

    std::vector<float> b_qkv4((size_t) 4 * C), b_x4((size_t) 4 * N_EMBD);
    for (int i = 0; i < 4; ++i) {
        std::memcpy(&b_qkv4[(size_t) i * C], &h_qkv[(size_t) cpath.nodes[i] * C], (size_t) C * sizeof(float));
        std::memcpy(&b_x4[(size_t) i * N_EMBD], &h_x[(size_t) cpath.nodes[i] * N_EMBD], (size_t) N_EMBD * sizeof(float));
    }
    ck(cudaMemcpy(d_qkv_b, b_qkv4.data(), b_qkv4.size() * sizeof(float), cudaMemcpyHostToDevice), "cp qkv4");
    ck(cudaMemcpy(d_x_b, b_x4.data(), b_x4.size() * sizeof(float), cudaMemcpyHostToDevice), "cp x4");
    DecRecArgs ref_c = args;
    ref_c.qkv = d_qkv_b;
    ref_c.x = d_x_b;
    ref_c.h = d_h_b;
    ref_c.gate = d_gate_b;
    ref_c.beta = d_beta_b;
    ref_c.o = d_o_ref;
    dec_gdn_rec_split(ref_c, 4, nullptr);
    TreeCommitPath lin_path{{0, 1, 2, 3}, 4};
    gdn_tree_commit(d_state_lin, d_h_b, d_qkv_b, d_gate_b, d_beta_b, C, H_K, H_V, lin_path, nullptr);
    ck(cudaDeviceSynchronize(), "sync commit");

    std::vector<float> h_st_t(state_elems), h_st_l(state_elems);
    ck(cudaMemcpy(h_st_t.data(), d_state_tree, state_elems * sizeof(float), cudaMemcpyDeviceToHost), "cp res_t");
    ck(cudaMemcpy(h_st_l.data(), d_state_lin, state_elems * sizeof(float), cudaMemcpyDeviceToHost), "cp res_l");
    float max_state_err = 0.0f;
    for (size_t i = 0; i < state_elems; ++i) {
        const float diff = std::fabs(h_st_t[i] - h_st_l[i]);
        if (diff > max_state_err) max_state_err = diff;
    }

    // 4. Live Blackwell SM120 Latency Benchmark (500 iterations each!)
    cudaEvent_t ev0, ev1;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");
    constexpr int ITERS = 500;

    for (int i = 0; i < 40; ++i) {
        dec_gdn_rec_split(args, N, nullptr);
        dec_gdn_rec_tree(args, topo_star, nullptr);
        dec_gdn_rec_tree(args, topo_nested, nullptr);
    }
    ck(cudaDeviceSynchronize(), "warmup");

    auto bench = [&](auto fn) -> double {
        ck(cudaEventRecord(ev0), "ev0");
        for (int i = 0; i < ITERS; ++i) fn();
        ck(cudaEventRecord(ev1), "ev1");
        ck(cudaEventSynchronize(ev1), "sync");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
        return (double) ms * 1000.0 / ITERS;
    };

    const double us_lin = bench([&]() { dec_gdn_rec_split(args, N, nullptr); });
    const double us_star = bench([&]() { dec_gdn_rec_tree(args, topo_star, nullptr); });
    const double us_nested = bench([&]() { dec_gdn_rec_tree(args, topo_nested, nullptr); });
    const double us_naive4 = bench([&]() {
        for (int len : {5, 5, 4, 5}) dec_gdn_rec_split(args, len, nullptr);
    });
    const double us_naive5 = bench([&]() {
        for (int len : {5, 4, 5, 4, 6}) dec_gdn_rec_split(args, len, nullptr);
    });
    const double us_commit4 = bench([&]() {
        gdn_tree_commit(d_state_tree, d_h, d_qkv, d_gate, d_beta, C, H_K, H_V, cpath, nullptr);
    });

    const size_t smem_star = dec_gdn_rec_tree_smem_bytes(N_EMBD, N, 1);
    const size_t smem_nested = dec_gdn_rec_tree_smem_bytes(N_EMBD, N, 2);

    std::printf(
        "BLACKWELL_SM120_GDN_TREE: star_err=%.2e nested_err=%.2e commit_err=%.2e | "
        "smem_star=%zu B smem_nested=%zu B | "
        "linear_16=%.2f us | star_16_4br=%.2f us (overhead=%+.2f us, vs_naive4=%.2fx from %.2f us) | "
        "nested_16_5br_3forks=%.2f us (overhead=%+.2f us, vs_naive5=%.2fx from %.2f us) | "
        "commit_4=%.2f us | 36L_star=%.3f ms 36L_nested=%.3f ms vs 36L_lin=%.3f ms\n",
        (double) star_err, (double) nested_err, (double) max_state_err,
        smem_star, smem_nested,
        us_lin, us_star, us_star - us_lin, us_naive4 / us_star, us_naive4,
        us_nested, us_nested - us_lin, us_naive5 / us_nested, us_naive5,
        us_commit4,
        us_star * 36.0 / 1000.0, us_nested * 36.0 / 1000.0, us_lin * 36.0 / 1000.0);

    if (star_err > 1e-5f || nested_err > 1e-5f || max_state_err > 1e-5f) {
        std::fprintf(stderr, "PARITY FAILED: star=%.3e nested=%.3e commit=%.3e\n",
                     (double) star_err, (double) nested_err, (double) max_state_err);
        return 1;
    }
    std::printf("ALL BLACKWELL SM120 GDN TREE CUDA CHECKS PASSED!\n");
    return 0;
}
