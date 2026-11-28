// include/basalt/spec/deltanet_tree_verify.hpp - Exact Fork-Join Tree-Structured Gated-DeltaNet Verification.
//
// Solves the core architectural bottleneck of hybrid linear-attention models (Gated DeltaNet + MoE such as
// Qwen3.8-27B / Qwen3.8-125B): standard single-chain verification cannot verify multi-branch LLR trees
// (MTP + Sub/Ins/Del + Suffix + 3-Gram Bank) simultaneously.
//
// Fork-Join State Checkpointing verifies an arbitrary N-node topological tree with ONLY F <= N state
// snapshots (strictly at fork nodes where out-degree > 1), maintaining 100% mathematical bit-exactness
// relative to independent sequential Gated-DeltaNet rollouts:
//     S_t = alpha_t * S_{t-1} + beta_t * (v_t - S_{t-1} * k_t) * k_t^T
//     y_t = S_t * q_t
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::spec {

struct DeltaNetTreeNodeInput {
    int32_t parent = -1;     // -1 for root (index 0); must satisfy parent < node_idx (topological order)
    float alpha = 1.0f;      // decay gate in (0, 1]
    float beta = 1.0f;       // delta update step size
    const float* q = nullptr;  // [d_k]
    const float* k = nullptr;  // [d_k]
    const float* v = nullptr;  // [d_v]
};

struct DeltaNetTreeVerifyStats {
    int num_nodes = 0;
    int num_fork_checkpoints = 0;
    size_t checkpoint_bytes = 0;
    size_t naive_all_node_bytes = 0;
};

class DeltaNetTreeVerifier {
public:
    DeltaNetTreeVerifier(int d_k, int d_v);

    int d_k() const { return d_k_; }
    int d_v() const { return d_v_; }
    size_t state_elems() const { return (size_t) d_v_ * (size_t) d_k_; }

    /// Run exact Gated-DeltaNet recurrence over all N tree nodes in topological order, writing
    /// `out_y[i * d_v .. (i + 1) * d_v - 1]` for every node `i in [0, N)`.
    /// Retains lightweight state snapshots ONLY for fork nodes (`children > 1`) plus the active frontier.
    /// Does NOT mutate `base_state` until `commit_accepted_node(accepted_idx, state_io)` is called!
    DeltaNetTreeVerifyStats verify_tree(
        const float* base_state,
        const DeltaNetTreeNodeInput* nodes,
        int n_nodes,
        float* out_y);

    /// Commit the exact recurrent state corresponding to `accepted_node_idx` into `state_io`
    /// (zero recomputation when cached, or O(branch_depth) deterministic replay from nearest fork checkpoint).
    bool commit_accepted_node(
        int accepted_node_idx,
        const DeltaNetTreeNodeInput* nodes,
        int n_nodes,
        float* state_io) const;

    /// Reference single-step Gated-DeltaNet recurrence (used internally & for bit-exact validation).
    static void step_single(int d_k, int d_v, float alpha, float beta,
                            const float* q, const float* k, const float* v,
                            float* state, float* out_y);

private:
    int d_k_;
    int d_v_;
    std::vector<float> base_copy_;
    std::vector<int> node_to_ckpt_;          // -1 if not a fork checkpoint, else index into ckpt_pool_
    std::vector<std::vector<float>> ckpt_pool_;
    int last_nodes_ = 0;
};

}  // namespace basalt::spec
