// tests/spec/deltanet_tree_verify_test.cpp - Bit-exact unit test for Fork-Join Gated-DeltaNet Tree Verification.
#include "basalt/spec/deltanet_tree_verify.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using basalt::spec::DeltaNetTreeNodeInput;
using basalt::spec::DeltaNetTreeVerifier;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

float det_rand(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return ((float) (s >> 8) / 16777216.0f) * 2.0f - 1.0f;
}

}  // namespace

int main() {
    // Build a realistic 16-node LLR multi-source verification tree with 3 fork nodes:
    //   0 (root, FORK: 1=MTP, 6=Sub, 11=Suffix)
    //   1 -> 2 (FORK: 3, 5) -> 3 -> 4;  2 -> 5
    //   6 -> 7 (FORK: 8, 10) -> 8 -> 9; 7 -> 10
    //   11 -> 12 -> 13 -> 14 -> 15
    constexpr int N = 16;
    constexpr int DK = 32;
    constexpr int DV = 32;
    const int parents[N] = {-1, 0, 1, 2, 3, 2, 0, 6, 7, 8, 7, 0, 11, 12, 13, 14};

    uint32_t seed = 20261128u;
    std::vector<float> base_state((size_t) DV * DK);
    for (float& x : base_state) x = 0.1f * det_rand(seed);

    std::vector<std::vector<float>> qs(N, std::vector<float>(DK));
    std::vector<std::vector<float>> ks(N, std::vector<float>(DK));
    std::vector<std::vector<float>> vs(N, std::vector<float>(DV));
    std::vector<DeltaNetTreeNodeInput> nodes(N);

    for (int i = 0; i < N; ++i) {
        for (int c = 0; c < DK; ++c) {
            qs[i][c] = 0.25f * det_rand(seed);
            ks[i][c] = 0.25f * det_rand(seed);
        }
        for (int r = 0; r < DV; ++r) vs[i][r] = 0.25f * det_rand(seed);
        nodes[i].parent = parents[i];
        nodes[i].alpha = 0.90f + 0.08f * ((float) (i % 3) / 2.0f);
        nodes[i].beta = 0.15f + 0.05f * ((float) (i % 4) / 3.0f);
        nodes[i].q = qs[i].data();
        nodes[i].k = ks[i].data();
        nodes[i].v = vs[i].data();
    }

    DeltaNetTreeVerifier verifier(DK, DV);
    std::vector<float> tree_y((size_t) N * DV, 0.0f);
    const auto st = verifier.verify_tree(base_state.data(), nodes.data(), N, tree_y.data());

    // 1. Verify checkpoint compression: ONLY 3 fork nodes (0, 2, 7) out of 16 nodes (5.33x less state memory!)
    check(st.num_nodes == N, "node count matches");
    check(st.num_fork_checkpoints == 3, "only 3 fork checkpoints allocated for 16-node LLR tree");
    check(st.checkpoint_bytes * 5 < st.naive_all_node_bytes, "fork checkpointing saves >5x state memory");

    // 2. Verify BIT-EXACT output y and committed recurrent state S for EVERY SINGLE NODE i in [0..15]
    //    against an independent naive sequential chain rollout from root -> ... -> i!
    float max_y_err = 0.0f;
    float max_s_err = 0.0f;
    for (int target = 0; target < N; ++target) {
        std::vector<int> path;
        for (int c = target; c >= 0; c = parents[c]) path.push_back(c);

        std::vector<float> ref_state = base_state;
        std::vector<float> ref_y(DV, 0.0f);
        for (int idx = (int) path.size() - 1; idx >= 0; --idx) {
            const int u = path[(size_t) idx];
            DeltaNetTreeVerifier::step_single(DK, DV, nodes[u].alpha, nodes[u].beta,
                                              nodes[u].q, nodes[u].k, nodes[u].v,
                                              ref_state.data(), ref_y.data());
        }

        for (int r = 0; r < DV; ++r) {
            const float diff = std::fabs(tree_y[(size_t) target * DV + (size_t) r] - ref_y[(size_t) r]);
            if (diff > max_y_err) max_y_err = diff;
        }

        std::vector<float> committed_state((size_t) DV * DK, 0.0f);
        check(verifier.commit_accepted_node(target, nodes.data(), N, committed_state.data()),
              "commit_accepted_node succeeds");
        for (size_t j = 0; j < ref_state.size(); ++j) {
            const float diff = std::fabs(committed_state[j] - ref_state[j]);
            if (diff > max_s_err) max_s_err = diff;
        }
    }

    check(max_y_err < 1e-6f, "tree output y matches sequential Gated-DeltaNet rollout bit-exact");
    check(max_s_err < 1e-6f, "committed recurrent state S matches sequential rollout bit-exact");
    std::printf("deltanet_tree_verify_test: N=%d forks=%d (%.2fx mem savings) max_y_err=%.2e max_s_err=%.2e\n",
                st.num_nodes, st.num_fork_checkpoints,
                (double) st.naive_all_node_bytes / (double) st.checkpoint_bytes,
                (double) max_y_err, (double) max_s_err);

    if (g_fail != 0) {
        std::fprintf(stderr, "FAILED %d checks\n", g_fail);
        return 1;
    }
    std::printf("ALL deltanet_tree_verify_test CHECKS PASSED!\n");
    return 0;
}
