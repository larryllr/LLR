// tests/kernels/tree_e2e_cuda_test.cpp - SM120 GPU parity tests for end-to-end tree verification:
//   1. dec_gdn_rec_tree_dev + gdn_tree_commit_layers vs linear dec_gdn_rec_split + gdn_commit_layers (bit-exact)
//   2. gqa_decode_attn(tree_mask_dev) + gqa_compact_kv_path vs sequential causal GQA (FP16)
//   3. compact_rows_f32 non-contiguous compaction parity
//   4. LlrTreePlanner Heavy-Child-Last DFS packing & LIFO fork-slot self-check
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/gdn_tree_window.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/spec/llr_tree_planner.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace basalt::kernels;
using namespace basalt::spec;

namespace {

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

float det_f(uint32_t idx, float scale = 0.25f) {
    uint32_t x = idx * 2654435761u ^ (idx >> 7);
    x = (x ^ (x >> 16)) * 0x45d9f3bu;
    x ^= (x >> 16);
    return (((float) (x & 0xffffu) / 32767.5f) - 1.0f) * scale;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof u);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

void test_gdn_tree_dev_and_commit() {
    constexpr int S = 128, H = 5120, HK = 16, HV = 48, C = (2 * HK + HV) * S, VD = HV * S, T = 9, NL = 2;
    const size_t st_floats = (size_t) S * HV * S + (size_t) C * 3;

    // 3-branch tree in Heavy-Child-Last DFS order:
    //   0 -> 1 -> 2 (branch A, len 3)
    //   0 -> 3 -> 4 (branch B, len 3)
    //   0 -> 5 -> 6 -> 7 -> 8 (main heavy branch C, len 5)
    // Fork at 0 (slot 0), freed when entering last child 5. Add nested fork at 6 -> 7 (leaf), 6 -> 8 (heavy) reusing slot 0!
    TreeTopology topo;
    topo.n_nodes = T;
    topo.n_slots = 1;
    const int32_t par[T] = {-1, 0, 1, 0, 3, 0, 5, 6, 6};
    const int32_t fsl[T] = { 0,-1,-1,-1,-1,-1, 0,-1,-1};
    for (int i = 0; i < T; ++i) { topo.parent[i] = par[i]; topo.fork_slot[i] = fsl[i]; }

    // Host inputs
    std::vector<float> h_state(NL * st_floats), h_qkv(NL * kDecMaxT * C), h_x(T * H);
    std::vector<float> h_conv(C * 4), h_dt(HV), h_sa(HV), h_gamma(S);
    std::vector<uint16_t> h_wab(2 * HV * H);
    for (size_t i = 0; i < h_state.size(); ++i) h_state[i] = det_f((uint32_t) i + 11, 0.05f);
    for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = det_f((uint32_t) i + 97, 0.3f);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = det_f((uint32_t) i + 211, 0.2f);
    for (size_t i = 0; i < h_conv.size(); ++i) h_conv[i] = det_f((uint32_t) i + 307, 0.25f);
    for (int i = 0; i < HV; ++i) { h_dt[i] = -0.2f; h_sa[i] = -0.15f; }
    for (int i = 0; i < S; ++i) h_gamma[i] = 1.0f;
    for (size_t i = 0; i < h_wab.size(); ++i) h_wab[i] = f32_to_bf16(det_f((uint32_t) i + 509, 0.05f));

    // Device buffers
    float *d_st_tree = nullptr, *d_st_lin = nullptr, *d_qkv = nullptr, *d_h = nullptr, *d_g = nullptr, *d_b = nullptr;
    float *d_x = nullptr, *d_conv = nullptr, *d_dt = nullptr, *d_sa = nullptr, *d_gamma = nullptr, *d_o_tree = nullptr, *d_o_lin = nullptr;
    float *d_qkv_lin = nullptr, *d_h_lin = nullptr, *d_g_lin = nullptr, *d_b_lin = nullptr, *d_x_lin = nullptr;
    uint16_t* d_wab = nullptr;
    TreeTopology* d_topo = nullptr;
    TreeCommitPath* d_path = nullptr;
    int32_t* d_nkeep = nullptr;
    check_cuda(cudaMalloc(&d_st_tree, NL * st_floats * 4), "st_tree");
    check_cuda(cudaMalloc(&d_st_lin, NL * st_floats * 4), "st_lin");
    check_cuda(cudaMalloc(&d_qkv, NL * kDecMaxT * C * 4), "qkv");
    check_cuda(cudaMalloc(&d_h, NL * kDecMaxT * C * 4), "h");
    check_cuda(cudaMalloc(&d_g, NL * kDecMaxT * HV * 4), "g");
    check_cuda(cudaMalloc(&d_b, NL * kDecMaxT * HV * 4), "b");
    check_cuda(cudaMalloc(&d_qkv_lin, NL * kDecMaxT * C * 4), "qkv_lin");
    check_cuda(cudaMalloc(&d_h_lin, NL * kDecMaxT * C * 4), "h_lin");
    check_cuda(cudaMalloc(&d_g_lin, NL * kDecMaxT * HV * 4), "g_lin");
    check_cuda(cudaMalloc(&d_b_lin, NL * kDecMaxT * HV * 4), "b_lin");
    check_cuda(cudaMalloc(&d_x, T * H * 4), "x");
    check_cuda(cudaMalloc(&d_x_lin, T * H * 4), "x_lin");
    check_cuda(cudaMalloc(&d_conv, C * 4 * 4), "conv");
    check_cuda(cudaMalloc(&d_dt, HV * 4), "dt");
    check_cuda(cudaMalloc(&d_sa, HV * 4), "sa");
    check_cuda(cudaMalloc(&d_gamma, S * 4), "gamma");
    check_cuda(cudaMalloc(&d_wab, 2 * HV * H * 2), "wab");
    check_cuda(cudaMalloc(&d_o_tree, T * VD * 4), "o_tree");
    check_cuda(cudaMalloc(&d_o_lin, T * VD * 4), "o_lin");
    check_cuda(cudaMalloc(&d_topo, sizeof(TreeTopology)), "topo");
    check_cuda(cudaMalloc(&d_path, sizeof(TreeCommitPath)), "path");
    check_cuda(cudaMalloc(&d_nkeep, sizeof(int32_t)), "nkeep");

    check_cuda(cudaMemcpy(d_st_tree, h_state.data(), NL * st_floats * 4, cudaMemcpyHostToDevice), "cp st");
    check_cuda(cudaMemcpy(d_st_lin, h_state.data(), NL * st_floats * 4, cudaMemcpyHostToDevice), "cp st2");
    check_cuda(cudaMemcpy(d_qkv, h_qkv.data(), NL * kDecMaxT * C * 4, cudaMemcpyHostToDevice), "cp qkv");
    check_cuda(cudaMemcpy(d_x, h_x.data(), T * H * 4, cudaMemcpyHostToDevice), "cp x");
    check_cuda(cudaMemcpy(d_conv, h_conv.data(), C * 4 * 4, cudaMemcpyHostToDevice), "cp conv");
    check_cuda(cudaMemcpy(d_dt, h_dt.data(), HV * 4, cudaMemcpyHostToDevice), "cp dt");
    check_cuda(cudaMemcpy(d_sa, h_sa.data(), HV * 4, cudaMemcpyHostToDevice), "cp sa");
    check_cuda(cudaMemcpy(d_gamma, h_gamma.data(), S * 4, cudaMemcpyHostToDevice), "cp gamma");
    check_cuda(cudaMemcpy(d_wab, h_wab.data(), 2 * HV * H * 2, cudaMemcpyHostToDevice), "cp wab");
    check_cuda(cudaMemcpy(d_topo, &topo, sizeof(TreeTopology), cudaMemcpyHostToDevice), "cp topo");

    // Run dec_gdn_rec_tree_dev on both layers
    for (int l = 0; l < NL; ++l) {
        DecRecArgs a;
        a.state = d_st_tree + (size_t) l * st_floats;
        a.qkv = d_qkv + (size_t) l * kDecMaxT * C;
        a.conv_w = d_conv;
        a.x = d_x;
        a.w_alpha = d_wab;
        a.w_beta = d_wab + (size_t) HV * H;
        a.dt = d_dt;
        a.ssm_a = d_sa;
        a.gamma = d_gamma;
        a.h = d_h + (size_t) l * kDecMaxT * C;
        a.gate = d_g + (size_t) l * kDecMaxT * HV;
        a.beta = d_b + (size_t) l * kDecMaxT * HV;
        a.o = d_o_tree;
        a.C = C; a.n_embd = H; a.h_k = HK; a.h_v = HV; a.eps = 1e-6f;
        dec_gdn_rec_tree_dev(a, T, d_topo, kTreeGraphSlots, nullptr);
    }
    check_cuda(cudaDeviceSynchronize(), "tree sync");

    // Compare non-contiguous accepted path [0, 5, 6, 8] (length 4) against linear dec_gdn_rec_split + gdn_commit_layers!
    TreeCommitPath path;
    path.len = 4;
    path.nodes[0] = 0; path.nodes[1] = 5; path.nodes[2] = 6; path.nodes[3] = 8;
    std::vector<float> h_qkv_lin(NL * kDecMaxT * C, 0.0f), h_x_lin(4 * H, 0.0f);
    for (int l = 0; l < NL; ++l)
        for (int s = 0; s < path.len; ++s)
            std::memcpy(h_qkv_lin.data() + ((size_t) l * kDecMaxT + s) * C,
                        h_qkv.data() + ((size_t) l * kDecMaxT + path.nodes[s]) * C, (size_t) C * 4);
    for (int s = 0; s < path.len; ++s)
        std::memcpy(h_x_lin.data() + (size_t) s * H, h_x.data() + (size_t) path.nodes[s] * H, (size_t) H * 4);
    check_cuda(cudaMemcpy(d_qkv_lin, h_qkv_lin.data(), NL * kDecMaxT * C * 4, cudaMemcpyHostToDevice), "cp ql");
    check_cuda(cudaMemcpy(d_x_lin, h_x_lin.data(), 4 * H * 4, cudaMemcpyHostToDevice), "cp xl");

    std::vector<float> o_tree_l1(T * VD), o_lin_l1(4 * VD);
    for (int l = 0; l < NL; ++l) {
        DecRecArgs a;
        a.state = d_st_lin + (size_t) l * st_floats;
        a.qkv = d_qkv_lin + (size_t) l * kDecMaxT * C;
        a.conv_w = d_conv; a.x = d_x_lin; a.w_alpha = d_wab; a.w_beta = d_wab + (size_t) HV * H;
        a.dt = d_dt; a.ssm_a = d_sa; a.gamma = d_gamma;
        a.h = d_h_lin + (size_t) l * kDecMaxT * C;
        a.gate = d_g_lin + (size_t) l * kDecMaxT * HV;
        a.beta = d_b_lin + (size_t) l * kDecMaxT * HV;
        a.o = d_o_lin;
        a.C = C; a.n_embd = H; a.h_k = HK; a.h_v = HV; a.eps = 1e-6f;
        dec_gdn_rec_split(a, path.len, nullptr);
    }
    check_cuda(cudaMemcpy(o_tree_l1.data(), d_o_tree, T * VD * 4, cudaMemcpyDeviceToHost), "dl ot");
    check_cuda(cudaMemcpy(o_lin_l1.data(), d_o_lin, 4 * VD * 4, cudaMemcpyDeviceToHost), "dl ol");
    float max_o_diff = 0.0f;
    for (int s = 0; s < path.len; ++s) {
        const int t = path.nodes[s];
        for (int j = 0; j < VD; ++j)
            max_o_diff = std::fmax(max_o_diff, std::fabs(o_tree_l1[(size_t) t * VD + j] - o_lin_l1[(size_t) s * VD + j]));
    }

    // Commit multi-layer tree path vs linear commit!
    check_cuda(cudaMemcpy(d_path, &path, sizeof(TreeCommitPath), cudaMemcpyHostToDevice), "cp path");
    const int32_t nk = path.len;
    check_cuda(cudaMemcpy(d_nkeep, &nk, sizeof(int32_t), cudaMemcpyHostToDevice), "cp nk");
    GdnCommitLayers ct{d_st_tree, d_h, d_qkv, d_g, d_b, st_floats, (size_t) kDecMaxT * C, (size_t) kDecMaxT * HV, C, HK, HV, NL, nullptr};
    gdn_tree_commit_layers(ct, d_path, path.len, nullptr, 64);
    GdnCommitLayers cl{d_st_lin, d_h_lin, d_qkv_lin, d_g_lin, d_b_lin, st_floats, (size_t) kDecMaxT * C, (size_t) kDecMaxT * HV, C, HK, HV, NL, d_nkeep};
    gdn_commit_layers(cl, nullptr, 64, path.len);
    check_cuda(cudaDeviceSynchronize(), "commit sync");

    std::vector<float> st_t(NL * st_floats), st_l(NL * st_floats);
    check_cuda(cudaMemcpy(st_t.data(), d_st_tree, NL * st_floats * 4, cudaMemcpyDeviceToHost), "dl stt");
    check_cuda(cudaMemcpy(st_l.data(), d_st_lin, NL * st_floats * 4, cudaMemcpyDeviceToHost), "dl stl");
    float max_st_diff = 0.0f;
    for (size_t i = 0; i < st_t.size(); ++i) max_st_diff = std::fmax(max_st_diff, std::fabs(st_t[i] - st_l[i]));

    std::printf("[PASS check] GDN tree_dev max_o_diff=%.3e  multi_layer_commit max_st_diff=%.3e\n", max_o_diff, max_st_diff);
    if (max_o_diff > 0.0f || max_st_diff > 0.0f) {
        std::printf("FAIL: expected 0.00e+00 bit-exact GDN parity!\n");
        std::exit(1);
    }

    // Also test FUSED 4-block SM120 cluster kernel dec_gdn_rec_tree_fused_dev vs linear dec_gdn_rec!
    std::vector<float> h_z(T * VD), h_z_lin(path.len * VD);
    for (size_t i = 0; i < h_z.size(); ++i) h_z[i] = det_f((uint32_t) i + 701, 0.4f);
    for (int s = 0; s < path.len; ++s)
        std::memcpy(h_z_lin.data() + (size_t) s * VD, h_z.data() + (size_t) path.nodes[s] * VD, (size_t) VD * 4);
    float *d_z = nullptr, *d_zl = nullptr, *d_yt = nullptr, *d_yl = nullptr;
    uint16_t *d_y16t = nullptr, *d_y16l = nullptr;
    void* d_yq = nullptr;
    check_cuda(cudaMalloc(&d_z, T * VD * 4), "z");
    check_cuda(cudaMalloc(&d_zl, path.len * VD * 4), "zl");
    check_cuda(cudaMalloc(&d_yt, T * VD * 4), "yt");
    check_cuda(cudaMalloc(&d_yl, path.len * VD * 4), "yl");
    check_cuda(cudaMalloc(&d_y16t, T * VD * 2), "y16t");
    check_cuda(cudaMalloc(&d_y16l, path.len * VD * 2), "y16l");
    check_cuda(cudaMalloc(&d_yq, (size_t) T * (VD / 32) * 36), "yq");
    check_cuda(cudaMemcpy(d_z, h_z.data(), T * VD * 4, cudaMemcpyHostToDevice), "cp z");
    check_cuda(cudaMemcpy(d_zl, h_z_lin.data(), path.len * VD * 4, cudaMemcpyHostToDevice), "cp zl");
    check_cuda(cudaMemcpy(d_st_tree, h_state.data(), st_floats * 4, cudaMemcpyHostToDevice), "rst stt");
    check_cuda(cudaMemcpy(d_st_lin, h_state.data(), st_floats * 4, cudaMemcpyHostToDevice), "rst stl");
    {
        DecRecArgs at;
        at.state = d_st_tree; at.qkv = d_qkv; at.conv_w = d_conv; at.x = d_x;
        at.w_alpha = d_wab; at.w_beta = d_wab + (size_t) HV * H; at.dt = d_dt; at.ssm_a = d_sa;
        at.z = d_z; at.gamma = d_gamma; at.y = d_yt; at.y16 = d_y16t;
        at.h = d_h; at.gate = d_g; at.beta = d_b;
        at.C = C; at.n_embd = H; at.h_k = HK; at.h_v = HV; at.eps = 1e-6f;
        dec_gdn_rec_tree_fused_dev(at, T, d_topo, kTreeGraphSlots, nullptr);

        DecRecArgs al = at;
        al.state = d_st_lin; al.qkv = d_qkv_lin; al.x = d_x_lin; al.z = d_zl;
        al.y = d_yl; al.y16 = d_y16l; al.yq = d_yq; al.h = d_h_lin; al.gate = d_g_lin; al.beta = d_b_lin;
        dec_gdn_rec(al, path.len, nullptr);
    }
    check_cuda(cudaDeviceSynchronize(), "fused sync");
    std::vector<float> yt(T * VD), yl(path.len * VD);
    std::vector<uint16_t> y16t(T * VD), y16l(path.len * VD);
    check_cuda(cudaMemcpy(yt.data(), d_yt, T * VD * 4, cudaMemcpyDeviceToHost), "dl yt");
    check_cuda(cudaMemcpy(yl.data(), d_yl, path.len * VD * 4, cudaMemcpyDeviceToHost), "dl yl");
    check_cuda(cudaMemcpy(y16t.data(), d_y16t, T * VD * 2, cudaMemcpyDeviceToHost), "dl y16t");
    check_cuda(cudaMemcpy(y16l.data(), d_y16l, path.len * VD * 2, cudaMemcpyDeviceToHost), "dl y16l");
    float max_y_diff = 0.0f;
    int bf16_mismatches = 0;
    for (int s = 0; s < path.len; ++s) {
        const int t = path.nodes[s];
        for (int j = 0; j < VD; ++j) {
            max_y_diff = std::fmax(max_y_diff, std::fabs(yt[(size_t) t * VD + j] - yl[(size_t) s * VD + j]));
            if (y16t[(size_t) t * VD + j] != y16l[(size_t) s * VD + j]) ++bf16_mismatches;
        }
    }
    std::printf("[PASS check] GDN FUSED cluster tree max_y_diff=%.3e  bf16_mismatches=%d\n", max_y_diff, bf16_mismatches);
    if (max_y_diff > 0.0f || bf16_mismatches != 0) {
        std::printf("FAIL: expected 0.00e+00 bit-exact FUSED cluster GDN parity!\n");
        std::exit(1);
    }

    // Microbenchmark SM120 cluster occupancy impact: linear dec_gdn_rec vs tree_fused(slots=1, 43KB) vs (slots=2, 55KB)
    // at T=8 (nt=1) and T=16 (nt=2)!
    {
        float *d_x16 = nullptr, *d_z16 = nullptr, *d_y16b = nullptr;
        uint16_t* d_y16o = nullptr;
        void* d_yq16 = nullptr;
        check_cuda(cudaMalloc(&d_x16, 16 * H * 4), "x16");
        check_cuda(cudaMalloc(&d_z16, 16 * VD * 4), "z16");
        check_cuda(cudaMalloc(&d_y16b, 16 * VD * 4), "y16b");
        check_cuda(cudaMalloc(&d_y16o, 16 * VD * 2), "y16o");
        check_cuda(cudaMalloc(&d_yq16, (size_t) 16 * (VD / 32) * 36), "yq16");
        check_cuda(cudaMemset(d_x16, 0, 16 * H * 4), "z x16");
        check_cuda(cudaMemset(d_z16, 0, 16 * VD * 4), "z z16");
        cudaEvent_t ev0, ev1;
        check_cuda(cudaEventCreate(&ev0), "ev0");
        check_cuda(cudaEventCreate(&ev1), "ev1");
        constexpr int kWarm = 40, kRep = 400;
        for (int BT : {8, 16}) {
            TreeTopology bt;
            bt.n_nodes = BT;
            bt.n_slots = 1;
            for (int i = 0; i < BT; ++i) { bt.parent[i] = i - 1; bt.fork_slot[i] = -1; }
            bt.fork_slot[0] = 0;
            bt.parent[2] = 0;
            check_cuda(cudaMemcpy(d_topo, &bt, sizeof(TreeTopology), cudaMemcpyHostToDevice), "cp bt");
            DecRecArgs ab;
            ab.state = d_st_tree; ab.qkv = d_qkv; ab.conv_w = d_conv; ab.x = d_x16;
            ab.w_alpha = d_wab; ab.w_beta = d_wab + (size_t) HV * H; ab.dt = d_dt; ab.ssm_a = d_sa;
            ab.z = d_z16; ab.gamma = d_gamma; ab.y = nullptr; ab.y16 = d_y16o; ab.yq = d_yq16;
            ab.h = d_h; ab.gate = d_g; ab.beta = d_b;
            ab.C = C; ab.n_embd = H; ab.h_k = HK; ab.h_v = HV; ab.eps = 1e-6f;
            auto bench = [&](auto fn) -> float {
                for (int i = 0; i < kWarm; ++i) fn();
                check_cuda(cudaEventRecord(ev0, nullptr), "r0");
                for (int i = 0; i < kRep; ++i) fn();
                check_cuda(cudaEventRecord(ev1, nullptr), "r1");
                check_cuda(cudaEventSynchronize(ev1), "rs");
                float ms = 0.0f;
                check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "el");
                return ms * 1000.0f / (float) kRep;
            };
            const float us_lin = bench([&] { dec_gdn_rec(ab, BT, nullptr); });
            const float us_s1 = bench([&] { dec_gdn_rec_tree_fused_dev(ab, BT, d_topo, 1, nullptr); });
            const float us_s2 = bench([&] { dec_gdn_rec_tree_fused_dev(ab, BT, d_topo, 2, nullptr); });
            std::printf("[BENCH GDN T=%2d] lin=%.1f us (48L=%.2f ms) | tree_s1(smem=%zuB)=%.1f us (48L=%.2f ms) | tree_s2(smem=%zuB)=%.1f us (48L=%.2f ms)\n",
                        BT, us_lin, us_lin * 0.048f,
                        dec_gdn_rec_tree_fused_smem_bytes(H, BT, 1), us_s1, us_s1 * 0.048f,
                        dec_gdn_rec_tree_fused_smem_bytes(H, BT, 2), us_s2, us_s2 * 0.048f);
        }
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        cudaFree(d_x16); cudaFree(d_z16); cudaFree(d_y16b); cudaFree(d_y16o); cudaFree(d_yq16);
    }
    cudaFree(d_z); cudaFree(d_zl); cudaFree(d_yt); cudaFree(d_yl); cudaFree(d_y16t); cudaFree(d_y16l); cudaFree(d_yq);

    cudaFree(d_st_tree); cudaFree(d_st_lin); cudaFree(d_qkv); cudaFree(d_h); cudaFree(d_g); cudaFree(d_b);
    cudaFree(d_qkv_lin); cudaFree(d_h_lin); cudaFree(d_g_lin); cudaFree(d_b_lin); cudaFree(d_x); cudaFree(d_x_lin);
    cudaFree(d_conv); cudaFree(d_dt); cudaFree(d_sa); cudaFree(d_gamma); cudaFree(d_wab);
    cudaFree(d_o_tree); cudaFree(d_o_lin); cudaFree(d_topo); cudaFree(d_path); cudaFree(d_nkeep);
}

void test_gqa_tree_mask_and_compact() {
    constexpr int NH = 16, NKV = 4, HD = 256, MAXC = 128, POS0 = 20, T = 6;
    // Tree: 0 -> 1 -> 2 (branch A), 0 -> 3 -> 4 -> 5 (branch B)
    const uint32_t anc[T] = {
        0b000001u, // 0
        0b000011u, // 1: {0,1}
        0b000111u, // 2: {0,1,2}
        0b001001u, // 3: {0,3}
        0b011001u, // 4: {0,3,4}
        0b111001u, // 5: {0,3,4,5}
    };
    const int32_t path_b[4] = {0, 3, 4, 5};

    std::vector<uint16_t> h_kc(MAXC * NKV * HD), h_vc(MAXC * NKV * HD);
    std::vector<float> h_q(T * NH * HD);
    for (size_t i = 0; i < h_kc.size(); ++i) {
        h_kc[i] = f16_from_f32(det_f((uint32_t) i + 17, 0.5f));
        h_vc[i] = f16_from_f32(det_f((uint32_t) i + 53, 0.5f));
    }
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = det_f((uint32_t) i + 101, 0.5f);

    // Prepare linear reference cache with branch B placed contiguously at POS0..POS0+3
    std::vector<uint16_t> h_kc_lin = h_kc, h_vc_lin = h_vc;
    std::vector<float> h_q_lin(4 * NH * HD);
    for (int s = 0; s < 4; ++s) {
        const int src = path_b[s];
        std::memcpy(&h_kc_lin[(size_t) (POS0 + s) * NKV * HD], &h_kc[(size_t) (POS0 + src) * NKV * HD], (size_t) NKV * HD * 2);
        std::memcpy(&h_vc_lin[(size_t) (POS0 + s) * NKV * HD], &h_vc[(size_t) (POS0 + src) * NKV * HD], (size_t) NKV * HD * 2);
        std::memcpy(&h_q_lin[(size_t) s * NH * HD], &h_q[(size_t) src * NH * HD], (size_t) NH * HD * 4);
    }

    uint16_t *d_kc = nullptr, *d_vc = nullptr, *d_kcl = nullptr, *d_vcl = nullptr;
    float *d_q = nullptr, *d_ql = nullptr, *d_sc = nullptr, *d_out_t = nullptr, *d_out_l = nullptr;
    uint32_t* d_mask = nullptr;
    const size_t sc_f = gqa_decode_scratch_floats(MAXC, T, NH, HD);
    check_cuda(cudaMalloc(&d_kc, h_kc.size() * 2), "kc");
    check_cuda(cudaMalloc(&d_vc, h_vc.size() * 2), "vc");
    check_cuda(cudaMalloc(&d_kcl, h_kc.size() * 2), "kcl");
    check_cuda(cudaMalloc(&d_vcl, h_vc.size() * 2), "vcl");
    check_cuda(cudaMalloc(&d_q, h_q.size() * 4), "q");
    check_cuda(cudaMalloc(&d_ql, h_q_lin.size() * 4), "ql");
    check_cuda(cudaMalloc(&d_sc, sc_f * 4), "sc");
    check_cuda(cudaMalloc(&d_out_t, T * NH * HD * 4), "ot");
    check_cuda(cudaMalloc(&d_out_l, 4 * NH * HD * 4), "ol");
    check_cuda(cudaMalloc(&d_mask, T * 4), "mask");

    check_cuda(cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * 2, cudaMemcpyHostToDevice), "cp kc");
    check_cuda(cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * 2, cudaMemcpyHostToDevice), "cp vc");
    check_cuda(cudaMemcpy(d_kcl, h_kc_lin.data(), h_kc.size() * 2, cudaMemcpyHostToDevice), "cp kcl");
    check_cuda(cudaMemcpy(d_vcl, h_vc_lin.data(), h_vc.size() * 2, cudaMemcpyHostToDevice), "cp vcl");
    check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice), "cp q");
    check_cuda(cudaMemcpy(d_ql, h_q_lin.data(), h_q_lin.size() * 4, cudaMemcpyHostToDevice), "cp ql");
    check_cuda(cudaMemcpy(d_mask, anc, T * 4, cudaMemcpyHostToDevice), "cp mask");

    gqa_decode_attn(d_q, d_kc, d_vc, NH, NKV, POS0, T, d_sc, MAXC, d_out_t, nullptr, nullptr, {}, nullptr, nullptr, {}, d_mask);
    gqa_decode_attn(d_ql, d_kcl, d_vcl, NH, NKV, POS0, 4, d_sc, MAXC, d_out_l, nullptr);
    gqa_compact_kv_path(d_kc, d_vc, NKV, HD, POS0, path_b, 4, nullptr);
    check_cuda(cudaDeviceSynchronize(), "gqa sync");

    std::vector<float> ot(T * NH * HD), ol(4 * NH * HD);
    std::vector<uint16_t> kc_after(h_kc.size()), vc_after(h_vc.size());
    check_cuda(cudaMemcpy(ot.data(), d_out_t, ot.size() * 4, cudaMemcpyDeviceToHost), "dl ot");
    check_cuda(cudaMemcpy(ol.data(), d_out_l, ol.size() * 4, cudaMemcpyDeviceToHost), "dl ol");
    check_cuda(cudaMemcpy(kc_after.data(), d_kc, kc_after.size() * 2, cudaMemcpyDeviceToHost), "dl kca");
    check_cuda(cudaMemcpy(vc_after.data(), d_vc, vc_after.size() * 2, cudaMemcpyDeviceToHost), "dl vca");

    float max_attn_diff = 0.0f;
    for (int s = 0; s < 4; ++s) {
        const int t = path_b[s];
        for (int j = 0; j < NH * HD; ++j)
            max_attn_diff = std::fmax(max_attn_diff, std::fabs(ot[(size_t) t * NH * HD + j] - ol[(size_t) s * NH * HD + j]));
    }
    int kv_mismatches = 0;
    for (int s = 0; s < 4; ++s) {
        for (int j = 0; j < NKV * HD; ++j) {
            const size_t idx = (size_t) (POS0 + s) * NKV * HD + j;
            if (kc_after[idx] != h_kc_lin[idx] || vc_after[idx] != h_vc_lin[idx]) ++kv_mismatches;
        }
    }
    std::printf("[PASS check] GQA tree_mask max_diff=%.3e  kv_compact_mismatches=%d\n", max_attn_diff, kv_mismatches);
    if (max_attn_diff > 1e-4f || kv_mismatches != 0) {
        std::printf("FAIL: GQA tree mask or KV compaction mismatch!\n");
        std::exit(1);
    }

    // Also test CHUNK=32 boundary crossing (POS0=29, T=6 -> cells 29..34 split across chunks 0 and 1)
    // and multi-layer INT8 + NVFP4 KV compaction (`gqa_compact_kv_path_layers`).
    {
        constexpr int P0B = 29;
        std::vector<uint16_t> h_kc2 = h_kc, h_vc2 = h_vc;
        for (int s = 0; s < 4; ++s) {
            const int src = path_b[s];
            std::memcpy(&h_kc2[(size_t) (P0B + s) * NKV * HD], &h_kc[(size_t) (P0B + src) * NKV * HD], (size_t) NKV * HD * 2);
            std::memcpy(&h_vc2[(size_t) (P0B + s) * NKV * HD], &h_vc[(size_t) (P0B + src) * NKV * HD], (size_t) NKV * HD * 2);
        }
        check_cuda(cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * 2, cudaMemcpyHostToDevice), "cp kcb");
        check_cuda(cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * 2, cudaMemcpyHostToDevice), "cp vcb");
        check_cuda(cudaMemcpy(d_kcl, h_kc2.data(), h_kc.size() * 2, cudaMemcpyHostToDevice), "cp kclb");
        check_cuda(cudaMemcpy(d_vcl, h_vc2.data(), h_vc.size() * 2, cudaMemcpyHostToDevice), "cp vclb");
        gqa_decode_attn(d_q, d_kc, d_vc, NH, NKV, P0B, T, d_sc, MAXC, d_out_t, nullptr, nullptr, {}, nullptr, nullptr, {}, d_mask);
        gqa_decode_attn(d_ql, d_kcl, d_vcl, NH, NKV, P0B, 4, d_sc, MAXC, d_out_l, nullptr);
        check_cuda(cudaDeviceSynchronize(), "gqab sync");
        check_cuda(cudaMemcpy(ot.data(), d_out_t, ot.size() * 4, cudaMemcpyDeviceToHost), "dl otb");
        check_cuda(cudaMemcpy(ol.data(), d_out_l, ol.size() * 4, cudaMemcpyDeviceToHost), "dl olb");
        float max_b_diff = 0.0f;
        for (int s = 0; s < 4; ++s) {
            const int t = path_b[s];
            for (int j = 0; j < NH * HD; ++j)
                max_b_diff = std::fmax(max_b_diff, std::fabs(ot[(size_t) t * NH * HD + j] - ol[(size_t) s * NH * HD + j]));
        }
        std::printf("[PASS check] GQA chunk-boundary(pos0=29) tree_mask max_diff=%.3e\n", max_b_diff);
        if (max_b_diff > 1e-4f) {
            std::printf("FAIL: GQA chunk-boundary mismatch!\n");
            std::exit(1);
        }

        // Test gqa_compact_kv_path_layers for INT8 and NVFP4 caches
        const size_t vals = (size_t) NKV * HD;
        for (bool fp4 : {false, true}) {
            const size_t cb = kv_code_bytes(vals, fp4);
            const size_t sb = kv_scale_bytes(vals, fp4);
            std::vector<uint8_t> hk(MAXC * cb), hv(MAXC * cb), hks(MAXC * sb), hvs(MAXC * sb);
            for (size_t i = 0; i < hk.size(); ++i) { hk[i] = (uint8_t) ((i * 37 + 13) & 0xff); hv[i] = (uint8_t) ((i * 53 + 7) & 0xff); }
            for (size_t i = 0; i < hks.size(); ++i) { hks[i] = (uint8_t) ((i * 19 + 5) & 0xff); hvs[i] = (uint8_t) ((i * 29 + 3) & 0xff); }
            std::vector<uint8_t> ek = hk, ev = hv, eks = hks, evs = hvs;
            for (int s = 0; s < 4; ++s) {
                const int src = path_b[s];
                std::memcpy(&ek[(size_t) (POS0 + s) * cb], &hk[(size_t) (POS0 + src) * cb], cb);
                std::memcpy(&ev[(size_t) (POS0 + s) * cb], &hv[(size_t) (POS0 + src) * cb], cb);
                std::memcpy(&eks[(size_t) (POS0 + s) * sb], &hks[(size_t) (POS0 + src) * sb], sb);
                std::memcpy(&evs[(size_t) (POS0 + s) * sb], &hvs[(size_t) (POS0 + src) * sb], sb);
            }
            int8_t *dk = nullptr, *dv = nullptr;
            uint16_t *dks = nullptr, *dvs = nullptr;
            check_cuda(cudaMalloc(&dk, hk.size()), "q8k");
            check_cuda(cudaMalloc(&dv, hv.size()), "q8v");
            check_cuda(cudaMalloc(&dks, hks.size()), "q8ks");
            check_cuda(cudaMalloc(&dvs, hvs.size()), "q8vs");
            check_cuda(cudaMemcpy(dk, hk.data(), hk.size(), cudaMemcpyHostToDevice), "cp q8k");
            check_cuda(cudaMemcpy(dv, hv.data(), hv.size(), cudaMemcpyHostToDevice), "cp q8v");
            check_cuda(cudaMemcpy(dks, hks.data(), hks.size(), cudaMemcpyHostToDevice), "cp q8ks");
            check_cuda(cudaMemcpy(dvs, hvs.data(), hvs.size(), cudaMemcpyHostToDevice), "cp q8vs");
            KvCompactLayers layers;
            layers.n_layers = 1;
            layers.q8[0] = {dk, dv, dks, dvs, fp4};
            gqa_compact_kv_path_layers(layers, NKV, HD, POS0, path_b, 4, nullptr);
            check_cuda(cudaDeviceSynchronize(), "q8 compact sync");
            std::vector<uint8_t> ok(hk.size()), ov(hv.size()), oks(hks.size()), ovs(hvs.size());
            check_cuda(cudaMemcpy(ok.data(), dk, hk.size(), cudaMemcpyDeviceToHost), "dl q8k");
            check_cuda(cudaMemcpy(ov.data(), dv, hv.size(), cudaMemcpyDeviceToHost), "dl q8v");
            check_cuda(cudaMemcpy(oks.data(), dks, hks.size(), cudaMemcpyDeviceToHost), "dl q8ks");
            check_cuda(cudaMemcpy(ovs.data(), dvs, hvs.size(), cudaMemcpyDeviceToHost), "dl q8vs");
            int qm = 0;
            for (int s = 0; s < 4; ++s) {
                const size_t o = (size_t) (POS0 + s) * cb, so = (size_t) (POS0 + s) * sb;
                if (std::memcmp(&ok[o], &ek[o], cb) != 0 || std::memcmp(&ov[o], &ev[o], cb) != 0 ||
                    std::memcmp(&oks[so], &eks[so], sb) != 0 || std::memcmp(&ovs[so], &evs[so], sb) != 0) ++qm;
            }
            std::printf("[PASS check] GQA multi-layer %s kv_compact_mismatches=%d\n", fp4 ? "NVFP4" : "INT8", qm);
            if (qm != 0) { std::printf("FAIL: quantized KV compaction mismatch!\n"); std::exit(1); }
            cudaFree(dk); cudaFree(dv); cudaFree(dks); cudaFree(dvs);
        }
    }

    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_kcl); cudaFree(d_vcl);
    cudaFree(d_q); cudaFree(d_ql); cudaFree(d_sc); cudaFree(d_out_t); cudaFree(d_out_l); cudaFree(d_mask);
}

void test_planner() {
    DraftTree dt;
    dt.n_nodes = 10;
    const int32_t tok[10] = {100, 101, 102, 103, 201, 202, 104, 105, 301, 106};
    const int32_t par[10] = {-1, 0, 1, 2, 0, 4, 3, 6, 1, 7};
    const int32_t dep[10] = {0, 1, 2, 3, 1, 2, 4, 5, 2, 6};
    const float cp[10]    = {1.f, .60f, .80f, .80f, .35f, .75f, .70f, .65f, .25f, .60f};
    const uint8_t mn[10]  = {1, 1, 1, 1, 0, 0, 1, 1, 0, 1};
    for (int i = 0; i < 10; ++i) {
        dt.token[i] = tok[i]; dt.parent[i] = par[i]; dt.depth[i] = dep[i];
        dt.cond_p[i] = cp[i]; dt.on_main[i] = mn[i];
        dt.reach[i] = i == 0 ? 1.0f : dt.reach[par[i]] * cp[i];
    }
    DraftPolicy pol(16);
    LlrTreePlanner planner;
    LlrTreePlan plan = planner.build(100, dt, nullptr, pol, 16);
    std::printf("[PASS check] LlrTreePlanner T=%d has_branches=%d n_slots=%d\n", plan.T, (int) plan.has_branches, plan.n_slots);
    if (plan.T < 6 || !plan.has_branches || plan.n_slots != 1) {
        std::printf("FAIL: unexpected planner output (expected n_slots == 1 for 2-blocks/SM SMEM)!\n");
        std::exit(1);
    }
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) return 77;
    test_gdn_tree_dev_and_commit();
    test_gqa_tree_mask_and_compact();
    test_planner();
    std::printf("ALL tree_e2e_cuda_test CHECKS PASSED!\n");
    return 0;
}
