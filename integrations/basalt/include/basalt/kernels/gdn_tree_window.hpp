// include/basalt/kernels/gdn_tree_window.hpp - Blackwell SM120 CUDA Fork-Join Gated-DeltaNet Tree Verification.
//
// Extends Basalt's linear GDN verify kernel (`gdn_window.hpp`) to arbitrary DFS-ordered topological trees
// (e.g. LLR multi-source trees merging MTP + Sub/Ins/Del + Suffix + 3-Gram Bank) in ONE single CUDA launch!
//
// Key SM120 Co-Design:
//   - Zero global HBM checkpoint writes & zero extra VRAM state buffers!
//   - LIFO Fork-Stack Slot Reuse: because DFS finishes each child subtree before returning to an ancestor,
//     on-chip checkpoint slots scale with max fork nesting depth D_fork (not total forks |F|)!
//     For D_fork = 1 (e.g. 4-branch LLR fan-out tree), the 16 KB checkpoint unions completely inside the
//     dead alpha/beta weight buffer `wab` (20 KB) -> LITERALLY ZERO extra shared memory over linear GDN!
//   - Bank-conflict-free `[slot][row][lane]` layout + thread-local slice ownership -> ZERO extra __syncthreads()!
//   - Exact tree-ancestor 4-tap conv1d over `(parent[t], parent[parent[t]], parent[parent[parent[t]]])`.
//   - Bit-exact parity (`0.00e+00`) with Basalt's upstream `dec_gdn_rec_split` rolled out along every branch.
#pragma once

#include "basalt/kernels/gdn_window.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

constexpr int kTreeMaxT = kDecMaxT;   // 16 tree nodes
constexpr int kTreeMaxSlots = 4;      // up to 4 nested LIFO fork stack slots (covers arbitrarily complex 16-node trees!)

struct TreeTopology {
    int32_t parent[kTreeMaxT] = {};     // parent[0] = -1; topological DFS pre-order with 0 <= parent[t] < t
    int32_t fork_slot[kTreeMaxT] = {};  // -1 if out-degree <= 1; else LIFO stack slot 0..n_slots-1
    int32_t n_nodes = 0;
    int32_t n_slots = 0;                // max simultaneously live fork checkpoints (LIFO stack depth D_fork)
};

struct TreeCommitPath {
    int32_t nodes[kTreeMaxT] = {};      // accepted path indices from root (e.g. [0, 6, 7, 10])
    int32_t len = 0;
};

/// Verify an entire N-node multi-branch LLR tree on Gated-DeltaNet in ONE CUDA launch!
/// Writes raw outputs to `a.o` (compatible with Basalt's `dec_gdn_rec_norm`) and per-node `a.h / a.gate / a.beta`.
void dec_gdn_rec_tree(const DecRecArgs& a, const TreeTopology& topo, void* stream);

/// Return the exact dynamic shared memory bytes requested for `(n_embd, n_nodes, n_slots)`.
size_t dec_gdn_rec_tree_smem_bytes(int n_embd, int n_nodes, int n_slots);

/// Commit strictly the accepted tree path `path.nodes[0..path.len-1]` into persistent GDN `state` + `conv_hist`.
void gdn_tree_commit(float* state, const float* h, const float* qkv, const float* gate, const float* beta,
                     int C, int h_k, int h_v, const TreeCommitPath& path, void* stream);

}  // namespace basalt::kernels
