// include/basalt/kernels/gdn_tree_window.hpp - SM120 CUDA Fork-Join Gated-DeltaNet Tree Verification & Commit.
//
// Extends linear GDN decode verification (`gdn_window.hpp`) to arbitrary DFS-ordered topological trees
// in ONE single CUDA launch, with CUDA-Graph-compatible device-side topology and single-launch multi-layer
// non-contiguous path commit.
//
// Key SM120 Co-Design:
//   - Zero global HBM checkpoint writes & zero extra VRAM state buffers.
//   - LIFO Fork-Stack Slot Reuse: on-chip checkpoint slots scale with max fork nesting depth D_fork.
//     For D_fork <= 1, the 16 KB checkpoint unions inside the dead 20.5 KB alpha/beta weight buffer -> 0 extra SMEM:
//     32.3 KB (T<=8) / 43.0 KB (T<=16) -> 2 blocks/SM on SM120, and 63.0 KB (T<=32, D_fork<=1) / 75.0 KB (T<=32, D_fork=2)
//     -> 1 block/SM (< 99 KB SM120 limit) with zero extra occupancy penalty for nested T<=32 trees.
//   - Bank-conflict-free [slot][row][lane] layout + thread-local slice ownership -> zero extra barriers.
//   - Exact tree-ancestor 4-tap conv1d over (parent[t], parent^2[t], parent^3[t]).
//   - Bit-exact parity (0.00e+00) with linear GDN rolled out along every branch.
#pragma once

#include "basalt/kernels/gdn_window.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

constexpr int kTreeMaxT = 32;               // up to 32 tree nodes (1D linear chain stays kDecMaxT = 16)
constexpr int kTreeMaxSlots = 4;          // up to 4 nested LIFO fork stack slots (<=3 at T>16 to fit 99 KB SM120 SMEM)
constexpr int kTreeGraphSlots = 2;        // fixed slot budget for tier-1 CUDA-Graph-captured dense tree windows

struct TreeTopology {
    int32_t parent[kTreeMaxT] = {};       // parent[0] = -1; topological DFS pre-order with 0 <= parent[t] < t
    int32_t fork_slot[kTreeMaxT] = {};    // -1 if out-degree <= 1; else LIFO stack slot 0..n_slots-1
    int32_t n_nodes = 0;
    int32_t n_slots = 0;                  // max simultaneously live fork checkpoints (LIFO stack depth D_fork)
};

struct TreeCommitPath {
    int32_t nodes[kTreeMaxT] = {};        // accepted path node indices from root (nodes[0] = 0, strictly increasing)
    int32_t len = 0;
};

/// Verify an entire N-node multi-branch tree on Gated-DeltaNet in ONE CUDA launch (host-passed topology).
/// Writes raw outputs to `a.o` (consumed by `dec_gdn_rec_norm`) and per-node `a.h / a.gate / a.beta`.
void dec_gdn_rec_tree(const DecRecArgs& a, const TreeTopology& topo, void* stream);

/// CUDA-Graph-capturable overload: reads `topo_dev` from device memory and allocates fixed SMEM for `max_slots`.
/// `n_tok` is the window row count (matching `topo_dev->n_nodes` at replay time).
void dec_gdn_rec_tree_dev(const DecRecArgs& a, int n_tok, const TreeTopology* topo_dev, int max_slots, void* stream);

/// Fused SM120 4-block cluster tree recurrence + gated RMSNorm + BF16/FP32 output (zero intermediate `a.o` HBM traffic,
/// 4x distributed gate projection, and full `early_trigger` PDL overlap with the following output projection).
void dec_gdn_rec_tree_fused_dev(const DecRecArgs& a, int n_tok, const TreeTopology* topo_dev, int max_slots, void* stream);

/// Return the exact dynamic shared memory bytes requested for `(n_embd, n_nodes, n_slots)`.
size_t dec_gdn_rec_tree_smem_bytes(int n_embd, int n_nodes, int n_slots);
/// Return the exact dynamic shared memory bytes requested by the fused 4-block cluster kernel.
size_t dec_gdn_rec_tree_fused_smem_bytes(int n_embd, int n_nodes, int n_slots);

/// Commit strictly the accepted tree path `path.nodes[0..path.len-1]` into one layer's persistent GDN `state` + `conv_hist`.
void gdn_tree_commit(float* state, const float* h, const float* qkv, const float* gate, const float* beta,
                     int C, int h_k, int h_v, const TreeCommitPath& path, void* stream);

/// Single-launch multi-layer commit across all `a.n_layers` GDN layers along `path_dev->nodes[0..path_dev->len-1]`.
void gdn_tree_commit_layers(const GdnCommitLayers& a, const TreeCommitPath* path_dev, int max_n, void* stream,
                            int blocks = 64);

/// In-place compaction of `[kTreeMaxT][width]` fp32 rows: row `path.nodes[i]` -> row `i` for `i = 0..path.len-1`.
/// Safe because `path.nodes` is strictly increasing (`path.nodes[i] >= i`). No-op if contiguous.
void compact_rows_f32(float* buf, int width, const TreeCommitPath& path, void* stream);

}  // namespace basalt::kernels
