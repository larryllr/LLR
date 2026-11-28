// src/spec/deltanet_tree_verify.cpp - see include/basalt/spec/deltanet_tree_verify.hpp.
#include "basalt/spec/deltanet_tree_verify.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::spec {

DeltaNetTreeVerifier::DeltaNetTreeVerifier(int d_k, int d_v) : d_k_(d_k), d_v_(d_v) {}

void DeltaNetTreeVerifier::step_single(int d_k, int d_v, float alpha, float beta,
                                       const float* q, const float* k, const float* v,
                                       float* state, float* out_y) {
    // S is stored row-major as [d_v, d_k].
    // For each row r in [0, d_v):
    //   pred_r = sum_c S[r, c] * k[c]
    //   delta_r = beta * (v[r] - pred_r)
    //   S'[r, c] = alpha * S[r, c] + delta_r * k[c]
    //   y[r] = sum_c S'[r, c] * q[c]
    for (int r = 0; r < d_v; ++r) {
        float* row = state + (size_t) r * (size_t) d_k;
        float pred = 0.0f;
        for (int c = 0; c < d_k; ++c) pred += row[c] * k[c];
        const float delta = beta * (v[r] - pred);
        float yr = 0.0f;
        for (int c = 0; c < d_k; ++c) {
            const float s_new = alpha * row[c] + delta * k[c];
            row[c] = s_new;
            yr += s_new * q[c];
        }
        if (out_y != nullptr) out_y[r] = yr;
    }
}

DeltaNetTreeVerifyStats DeltaNetTreeVerifier::verify_tree(
    const float* base_state,
    const DeltaNetTreeNodeInput* nodes,
    int n_nodes,
    float* out_y) {
    DeltaNetTreeVerifyStats st{};
    st.num_nodes = n_nodes;
    last_nodes_ = n_nodes;
    if (n_nodes <= 0 || base_state == nullptr || nodes == nullptr || out_y == nullptr) return st;

    const size_t nelem = state_elems();
    base_copy_.assign(base_state, base_state + nelem);

    // 1. Identify fork nodes (nodes with >1 children) AND build adjacency lists for DFS traversal.
    // DFS lets a linear chain reuse a single working state buffer in-place with ZERO copies;
    // checkpoints are allocated strictly for fork nodes (out-degree > 1)!
    std::vector<std::vector<int>> children((size_t) n_nodes);
    for (int i = 1; i < n_nodes; ++i) {
        const int p = nodes[i].parent;
        if (p >= 0 && p < i) children[(size_t) p].push_back(i);
    }

    node_to_ckpt_.assign((size_t) n_nodes, -1);
    ckpt_pool_.clear();
    int n_forks = 0;
    for (int i = 0; i < n_nodes; ++i) {
        if (children[(size_t) i].size() > 1) {
            node_to_ckpt_[(size_t) i] = n_forks++;
        }
    }
    ckpt_pool_.resize((size_t) n_forks);
    for (auto& buf : ckpt_pool_) buf.resize(nelem);

    // 2. Iterative DFS over the verification tree using 1 active working state buffer!
    // Each stack frame is (node_idx, next_child_pos).
    std::vector<float> work = base_copy_;
    struct Frame {
        int node;
        size_t next_child;
        bool entered;
    };
    std::vector<Frame> stack;
    stack.reserve((size_t) n_nodes);
    stack.push_back({0, 0, false});

    while (!stack.empty()) {
        Frame& fr = stack.back();
        const int u = fr.node;
        if (!fr.entered) {
            fr.entered = true;
            step_single(d_k_, d_v_, nodes[u].alpha, nodes[u].beta,
                        nodes[u].q, nodes[u].k, nodes[u].v,
                        work.data(), out_y + (size_t) u * (size_t) d_v_);
            const int cid = node_to_ckpt_[(size_t) u];
            if (cid >= 0) {
                std::memcpy(ckpt_pool_[(size_t) cid].data(), work.data(), nelem * sizeof(float));
            }
        }
        const auto& ch = children[(size_t) u];
        if (fr.next_child < ch.size()) {
            const int v = ch[fr.next_child];
            // Restore fork checkpoint before entering any sibling branch after the first child!
            if (fr.next_child > 0) {
                const int cid = node_to_ckpt_[(size_t) u];
                std::memcpy(work.data(), ckpt_pool_[(size_t) cid].data(), nelem * sizeof(float));
            }
            ++fr.next_child;
            stack.push_back({v, 0, false});
        } else {
            stack.pop_back();
        }
    }

    st.num_fork_checkpoints = n_forks;
    st.checkpoint_bytes = (size_t) n_forks * nelem * sizeof(float);
    st.naive_all_node_bytes = (size_t) n_nodes * nelem * sizeof(float);
    return st;
}

bool DeltaNetTreeVerifier::commit_accepted_node(
    int accepted_node_idx,
    const DeltaNetTreeNodeInput* nodes,
    int n_nodes,
    float* state_io) const {
    if (accepted_node_idx < 0 || accepted_node_idx >= n_nodes || nodes == nullptr || state_io == nullptr)
        return false;
    const size_t nelem = state_elems();
    if (base_copy_.size() != nelem) return false;

    // Walk ancestors up to nearest cached fork checkpoint (or root base_state)
    std::vector<int> replay_path;
    int cur = accepted_node_idx;
    int anchor_ckpt = -1;
    while (cur >= 0) {
        if (cur < (int) node_to_ckpt_.size() && node_to_ckpt_[(size_t) cur] >= 0) {
            anchor_ckpt = node_to_ckpt_[(size_t) cur];
            break;
        }
        replay_path.push_back(cur);
        cur = nodes[cur].parent;
    }

    if (anchor_ckpt >= 0) {
        std::memcpy(state_io, ckpt_pool_[(size_t) anchor_ckpt].data(), nelem * sizeof(float));
    } else {
        std::memcpy(state_io, base_copy_.data(), nelem * sizeof(float));
    }
    for (int i = (int) replay_path.size() - 1; i >= 0; --i) {
        const int u = replay_path[(size_t) i];
        step_single(d_k_, d_v_, nodes[u].alpha, nodes[u].beta,
                    nodes[u].q, nodes[u].k, nodes[u].v, state_io, nullptr);
    }
    return true;
}

}  // namespace basalt::spec
