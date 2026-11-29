// include/basalt/spec/llr_tree_planner.hpp - Multi-source Best-First Tree Planner & Heavy-Child-Last DFS Packer.
//
// Combines block-drafter Markov candidate trees (DFlash 2 selector), exact prompt/history suffix continuations,
// counterfactual sibling-to-suffix edit spines, and an online 3-gram transition bank into one optimal prefix-closed
// verification tree of at most 16 nodes, packed in Heavy-Child-Last DFS order for zero-extra-SMEM on-chip LIFO
// fork-slot reuse (n_slots <= 1 -> 32.3 KB for T<=8 / 43.0 KB for T<=16 -> full 2 blocks/SM occupancy on SM120).
//
// Hardware-Aware 2-Regime Tile Selection:
//   Matches Basalt's 8-row decode GEMM tiling (`window_gemm.cu`: nt=1 for T<=8, nt=2 for T=9..16) and GDN SMEM layout
//   (`MAXT=8` vs `MAXT=16`), comparing:
//     1) Pure 1D linear chain (`wg[t]`, zero tree overhead),
//     2) 1-Tile Fast Tree (`T=8`, `nt=1`, 32.3 KB SMEM, 2 blocks/SM),
//     3) 2-Tile Wide Tree (`T=16`, `nt=2`, 43.0 KB SMEM, 2 blocks/SM),
//   using online measured GPU round times for each regime so narrow steps never pay the 2-tile latency jump while
//   high-branching / high-acceptance steps unlock full 16-node multi-branch throughput with at most 2 tree graphs.
#pragma once

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gdn_tree_window.hpp"
#include "basalt/log.hpp"
#include "basalt/spec/draft_policy.hpp"
#include "basalt/spec/suffix_drafter.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace basalt::spec {

enum class TreeNodeSource : uint8_t {
    Root = 0,
    DFlashMain = 1,
    DFlashSibling = 2,
    Suffix = 3,
    Spine = 4,
    Ngram3 = 5,
};

struct LlrTreePlan {
    int T = 1;
    bool has_branches = false;
    int n_slots = 0;
    int32_t tokens[kernels::kTreeMaxT] = {};
    int32_t parent[kernels::kTreeMaxT] = {};
    int32_t depth[kernels::kTreeMaxT] = {};
    uint32_t anc_mask[kernels::kTreeMaxT] = {};
    int32_t fork_slot[kernels::kTreeMaxT] = {};
    float cond_p[kernels::kTreeMaxT] = {};
    float reach[kernels::kTreeMaxT] = {};
    TreeNodeSource source[kernels::kTreeMaxT] = {};
    uint8_t on_main[kernels::kTreeMaxT] = {};
};

struct LlrTreeStats {
    int64_t tree_windows = 0;
    int64_t chain_windows = 0;
    int64_t narrow_windows = 0;
    int64_t wide_windows = 0;
    int64_t total_nodes = 0;
    int64_t total_accepted = 0;
    int64_t sibling_hits = 0;
    int64_t suffix_hits = 0;
    int64_t spine_hits = 0;
    int64_t ngram_hits = 0;
    int64_t max_slots_seen = 0;
};

class LlrTreePlanner {
public:
    static constexpr int kMaxT = kernels::kTreeMaxT;
    static constexpr int kNarrowTile = 8;                        // window_gemm nt=1 / GDN MAXT=8 boundary
    static constexpr int kMaxSlots = 1;                          // 1 LIFO slot unions inside dead wab -> 0 extra SMEM (2 blocks/SM!)
    static constexpr size_t kBankMask = 16383;                   // 16K-entry lightweight 3-gram bank

    LlrTreePlanner() {
        reset_request();
        // Relative hardware cost priors (immediately scaled & replaced by measured GPU ms on first warm windows):
        // T<=8 (nt=1, 32.3 KB SMEM) vs T=9..16 (nt=2, 43.0 KB SMEM).
        cost_chain_narrow_ = 1.00;
        cost_chain_wide_ = 1.15;
        cost_tree_narrow_ = 1.02;
        cost_tree_wide_ = 1.17;
        cost_scale_ = 0.0;
    }

    static bool log_enabled() {
        static const bool on = [] {
            const char* v = std::getenv("BASALT_LLR_TREE_LOG");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        return on;
    }

    static int min_nodes_override() {
        static const int v = [] {
            const char* s = std::getenv("BASALT_LLR_TREE_MIN_T");
            return s != nullptr ? std::clamp(std::atoi(s), 0, kMaxT) : 0;
        }();
        return v;
    }

    static int max_nodes_override() {
        static const int v = [] {
            const char* s = std::getenv("BASALT_LLR_TREE_MAX_T");
            return s != nullptr ? std::clamp(std::atoi(s), 1, kMaxT) : kMaxT;
        }();
        return v;
    }

    void reset_request() {
        bank_.assign(kBankMask + 1, BankSlot{});
        prev2_ = -1;
        prev1_ = -1;
        last_rejected_ = false;
        stats_ = {};
    }

    void sync_prompt(const int32_t* ids, size_t n) {
        reset_request();
        for (size_t i = 0; i < n; ++i) observe_token(ids[i]);
    }

    void observe_token(int32_t tok) {
        if (prev2_ >= 0 && prev1_ >= 0) bank_insert(prev2_, prev1_, tok);
        prev2_ = prev1_;
        prev1_ = tok;
    }

    const LlrTreeStats& stats() const { return stats_; }

    void log_request_summary() const {
        if (!log_enabled()) return;
        const int64_t wins = stats_.tree_windows + stats_.chain_windows;
        if (wins <= 0) return;
        basalt::log::info("basalt llr_tree",
                          "windows=%lld (tree=%lld chain=%lld narrow=%lld wide=%lld) mean_T=%.2f mean_acc=%.2f "
                          "branch_hits(sib=%lld sfx=%lld spine=%lld ng3=%lld) max_slots=%lld offchain_alpha=%.3f "
                          "cost(c8=%.2f c16=%.2f t8=%.2f t16=%.2f)",
                          (long long) wins, (long long) stats_.tree_windows, (long long) stats_.chain_windows,
                          (long long) stats_.narrow_windows, (long long) stats_.wide_windows,
                          (double) stats_.total_nodes / (double) wins,
                          (double) stats_.total_accepted / (double) wins,
                          (long long) stats_.sibling_hits, (long long) stats_.suffix_hits,
                          (long long) stats_.spine_hits, (long long) stats_.ngram_hits,
                          (long long) stats_.max_slots_seen, offchain_alpha_,
                          cost_chain_narrow_, cost_chain_wide_, cost_tree_narrow_, cost_tree_wide_);
    }

    /// Build the optimal hardware-tile-aligned multi-source tree plan for `anchor` at the current context tail.
    LlrTreePlan build(int32_t anchor, const kernels::DraftTree& dtree, SuffixDrafter* sfx,
                      const DraftPolicy& policy, int max_T) const {
        max_T = std::clamp(max_T, 1, max_nodes_override());
        LlrTreePlan out;
        out.T = 1;
        out.tokens[0] = anchor;
        out.parent[0] = -1;
        out.depth[0] = 0;
        out.anc_mask[0] = 1u;
        out.fork_slot[0] = -1;
        out.cond_p[0] = 1.0f;
        out.reach[0] = 1.0f;
        out.source[0] = TreeNodeSource::Root;
        out.on_main[0] = 1;
        if (max_T <= 1) return out;

        struct PoolNode {
            int32_t token = 0;
            int32_t parent = -1;
            int32_t depth = 0;
            float cond_p = 0.0f;
            float reach = 0.0f;
            TreeNodeSource source = TreeNodeSource::Root;
            uint8_t on_main = 0;
        };

        std::vector<PoolNode> pool;
        pool.reserve(64);
        pool.push_back({anchor, -1, 0, 1.0f, 1.0f, TreeNodeSource::Root, 1});

        auto add_edge = [&](int par, int32_t tok, float cond_p, TreeNodeSource src, uint8_t is_main) -> int {
            if (par < 0 || par >= (int) pool.size() || pool[(size_t) par].depth >= max_T - 1) return -1;
            cond_p = std::clamp(cond_p, 0.001f, 0.995f);
            for (int i = 1; i < (int) pool.size(); ++i) {
                if (pool[(size_t) i].parent == par && pool[(size_t) i].token == tok) {
                    // Multi-source consensus: boost conditional probability when two independent sources agree.
                    if (pool[(size_t) i].source != src && src != TreeNodeSource::DFlashMain && src != TreeNodeSource::DFlashSibling) {
                        const float p_old = pool[(size_t) i].cond_p;
                        const float p_comb = std::min(0.995f, 1.0f - (1.0f - p_old) * (1.0f - 0.5f * cond_p));
                        if (p_comb > p_old) {
                            pool[(size_t) i].cond_p = p_comb;
                            pool[(size_t) i].reach = pool[(size_t) par].reach * p_comb;
                        }
                    } else if (cond_p > pool[(size_t) i].cond_p) {
                        pool[(size_t) i].cond_p = cond_p;
                        pool[(size_t) i].reach = pool[(size_t) par].reach * cond_p;
                        pool[(size_t) i].source = src;
                    }
                    if (is_main) pool[(size_t) i].on_main = 1;
                    return i;
                }
            }
            if (pool.size() >= 64) return -1;
            PoolNode n;
            n.token = tok;
            n.parent = par;
            n.depth = pool[(size_t) par].depth + 1;
            n.cond_p = cond_p;
            n.reach = pool[(size_t) par].reach * cond_p;
            n.source = src;
            n.on_main = is_main;
            pool.push_back(n);
            return (int) pool.size() - 1;
        };

        // 1. Insert DFlash2 Markov candidate tree nodes (calibrated by online DraftPolicy + offchain_alpha_).
        int dmap[kMaxT];
        for (int i = 0; i < kMaxT; ++i) dmap[i] = -1;
        dmap[0] = 0;
        float root_top1_p = 0.0f;
        int deepest_main_pool = 0;
        std::vector<int> root_siblings;
        std::vector<int> main_chain_pool;
        main_chain_pool.reserve((size_t) max_T);
        main_chain_pool.push_back(0);
        if (dtree.n_nodes > 1 && dtree.token[0] == anchor) {
            const int dn = std::min<int>(dtree.n_nodes, kMaxT);
            for (int i = 1; i < dn; ++i) {
                const int dp = dtree.parent[i];
                if (dp < 0 || dp >= i || dmap[dp] < 0) continue;
                const int par_pool = dmap[dp];
                const bool is_main = dtree.on_main[i] != 0;
                const bool par_main = pool[(size_t) par_pool].on_main != 0;
                float q = (float) policy.chance_rate(dtree.cond_p[i]);
                if (!par_main) q = std::clamp(q * (float) offchain_alpha_, 0.005f, 0.99f);
                const TreeNodeSource src = is_main ? TreeNodeSource::DFlashMain : TreeNodeSource::DFlashSibling;
                const int idx = add_edge(par_pool, dtree.token[i], q, src, is_main ? 1 : 0);
                dmap[i] = idx;
                if (idx > 0) {
                    if (is_main) {
                        if (pool[(size_t) idx].depth == 1) root_top1_p = q;
                        if (pool[(size_t) idx].depth > pool[(size_t) deepest_main_pool].depth) deepest_main_pool = idx;
                        if ((int) main_chain_pool.size() == pool[(size_t) idx].depth) main_chain_pool.push_back(idx);
                    }
                    if (!is_main && par_pool == 0 && pool[(size_t) idx].reach >= 0.06f) root_siblings.push_back(idx);
                }
            }
        }

        // 2. Tier-1 Exact Suffix Branch (merges/extends main chain OR attaches as parallel root sibling!).
        int32_t sbuf[kMaxT];
        std::vector<int> suffix_chain_pool;
        if (sfx != nullptr) {
            const int k = sfx->propose(max_T - 1, sbuf);
            const int match = sfx->last_match();
            if (k > 0 && match >= 3) {
                const float q_sfx = (float) std::clamp(policy.lookup_rate(match), 0.35, 0.98);
                int cur = 0;
                suffix_chain_pool.reserve((size_t) (k + 1));
                suffix_chain_pool.push_back(0);
                for (int j = 0; j < k; ++j) {
                    cur = add_edge(cur, sbuf[j], q_sfx, TreeNodeSource::Suffix, 0);
                    if (cur < 0) break;
                    suffix_chain_pool.push_back(cur);
                }
            }

            // 2b. Hybrid Main-Leaf -> Suffix Continuation (extends past DFlash2 block width when re-entering verbatim text).
            if (deepest_main_pool > 0 && pool[(size_t) deepest_main_pool].depth >= 3 &&
                pool[(size_t) deepest_main_pool].depth < max_T - 1 && pool[(size_t) deepest_main_pool].reach >= 0.20f) {
                int32_t chain[kMaxT];
                int d = 0;
                for (int u = deepest_main_pool; u > 0; u = pool[(size_t) u].parent) chain[d++] = pool[(size_t) u].token;
                std::reverse(chain, chain + d);
                int tail_match = 0;
                const int ext = sfx->propose_after(chain, (size_t) d, max_T - 1 - d, sbuf, &tail_match);
                if (ext > 0 && tail_match >= 5) {
                    const float q_ext = (float) std::clamp(policy.lookup_rate(tail_match), 0.50, 0.98);
                    int cur = deepest_main_pool;
                    for (int j = 0; j < ext; ++j) {
                        cur = add_edge(cur, sbuf[j], q_ext, TreeNodeSource::Suffix, 0);
                        if (cur < 0) break;
                        main_chain_pool.push_back(cur);
                    }
                }
            }

            // 3. Counterfactual Substitution Spines: if a root Top-2/Top-3 sibling re-enters prompt text, chain its suffix!
            for (int sib_idx : root_siblings) {
                const int32_t tok = pool[(size_t) sib_idx].token;
                int sm = 0;
                const int ext = sfx->propose_after(&tok, 1, std::min(6, max_T - 2), sbuf, &sm);
                if (ext > 0 && sm >= 4) {
                    const float q_sp = (float) std::clamp(policy.lookup_rate(sm) * 0.90, 0.35, 0.95);
                    int cur = sib_idx;
                    for (int j = 0; j < ext; ++j) {
                        cur = add_edge(cur, sbuf[j], q_sp, TreeNodeSource::Spine, 0);
                        if (cur < 0) break;
                    }
                }
            }
        }

        // 4. Tier-2 Online 3-Gram Transition Bank (parallel low-cost fallback at root on uncertain/rejected steps).
        if (prev2_ >= 0 && (last_rejected_ || root_top1_p < 0.85f)) {
            int32_t ng_tok = -1;
            float ng_q = 0.0f;
            if (bank_query(prev2_, anchor, ng_tok, ng_q) && ng_q >= 0.08f) {
                int cur = add_edge(0, ng_tok, ng_q, TreeNodeSource::Ngram3, 0);
                int32_t p2 = anchor, p1 = ng_tok;
                for (int step = 1; step < 3 && cur > 0; ++step) {
                    int32_t nxt = -1;
                    float nq = 0.0f;
                    if (!bank_query(p2, p1, nxt, nq) || nq < 0.20f) break;
                    cur = add_edge(cur, nxt, nq, TreeNodeSource::Ngram3, 0);
                    p2 = p1;
                    p1 = nxt;
                }
            }
        }

        // 5. Recompute exact reaches bottom-up (pool is topologically ordered: parent < i).
        for (size_t i = 1; i < pool.size(); ++i) {
            pool[i].reach = pool[(size_t) pool[i].parent].reach * pool[i].cond_p;
        }

        // 6. Best-First Global Tree Selection maximizing sum(reach) subject to |T| <= max_T and n_slots <= kMaxSlots (1).
        std::vector<int> sel;
        sel.reserve((size_t) max_T);
        sel.push_back(0);
        std::vector<uint8_t> in_sel(pool.size(), 0);
        in_sel[0] = 1;

        while ((int) sel.size() < max_T) {
            int best_i = -1;
            float best_r = -1.0f;
            for (int i = 1; i < (int) pool.size(); ++i) {
                if (in_sel[(size_t) i] || !in_sel[(size_t) pool[(size_t) i].parent]) continue;
                const float ri = pool[(size_t) i].reach;
                if (ri < 0.001f && (int) sel.size() >= kNarrowTile) continue;
                if (best_i < 0 || ri > best_r + 1e-7f ||
                    (std::fabs(ri - best_r) <= 1e-7f && pool[(size_t) i].on_main > pool[(size_t) best_i].on_main)) {
                    best_i = i;
                    best_r = ri;
                }
            }
            if (best_i < 0) break;
            sel.push_back(best_i);
            LlrTreePlan trial;
            if (!pack_dfs(pool, sel, trial, false) || trial.n_slots > kMaxSlots) {
                sel.pop_back();
                in_sel[(size_t) best_i] = 2;   // permanently excluded (would require 2 nested fork slots -> 55 KB SMEM)
                continue;
            }
            in_sel[(size_t) best_i] = 1;
        }

        // 7. Hardware-Aligned 2-Regime Selection maximizing E[tau(T)] / cost_ms(T):
        //    - Pure 1D Linear Chains (any t in [1..L], running on upstream linear wg[t], zero tree overhead)
        //    - 1-Tile Fast Tree (T = min(M, 8), running on wg_tree[buf][0][8], nt=1, 32.3 KB SMEM)
        //    - 2-Tile Wide Tree (T = min(M, 16), running on wg_tree[buf][0][16], nt=2, 43.0 KB SMEM)
        const int M = (int) sel.size();
        const int min_t = std::min(M, min_nodes_override());

        auto prefix_has_branches = [&](const std::vector<int>& nodes, int len) -> bool {
            // A prefix-closed set of `len` nodes is a pure 1D chain iff max depth == len - 1.
            int max_d = 0;
            for (int i = 1; i < len; ++i) max_d = std::max(max_d, pool[(size_t) nodes[(size_t) i]].depth);
            return max_d < len - 1;
        };

        auto eval_subset = [&](const std::vector<int>& nodes, int len, double& out_e, double& out_rate, bool& out_br) {
            out_e = 0.0;
            for (int i = 0; i < len; ++i) out_e += (double) pool[(size_t) nodes[(size_t) i]].reach;
            out_br = prefix_has_branches(nodes, len);
            out_rate = out_e / cost_for(len, out_br);
        };

        std::vector<int> best_nodes;
        double best_rate = -1.0;
        int best_T = 1;
        bool best_br = false;

        auto consider = [&](const std::vector<int>& nodes, int len) {
            if (len < std::max(1, min_t) || len > (int) nodes.size()) return;
            double e = 0.0, rate = 0.0;
            bool br = false;
            eval_subset(nodes, len, e, rate, br);
            if (rate > best_rate + 1e-9 || (std::fabs(rate - best_rate) <= 1e-9 && !br && best_br)) {
                best_rate = rate;
                best_T = len;
                best_br = br;
                best_nodes.assign(nodes.begin(), nodes.begin() + len);
            }
        };

        // 7a. Evaluate pure 1D linear chains (main chain + suffix chain) at every length t <= max_T.
        if (min_t == 0) {
            for (int t = 1; t <= (int) main_chain_pool.size() && t <= max_T; ++t) consider(main_chain_pool, t);
            for (int t = 2; t <= (int) suffix_chain_pool.size() && t <= max_T; ++t) consider(suffix_chain_pool, t);
        }

        // 7b. Evaluate tile-aligned Best-First trees: T_narrow = min(M, 8) and T_wide = min(M, 16).
        //     Snapping branching trees to {8, 16} matches window_gemm's 8-row tile boundary AND limits CUDA graph
        //     captures to at most 2 tree graphs (zero cold capture stalls during timed inference!).
        const int t_narrow = std::min(M, kNarrowTile);
        const int t_wide = M;
        if (t_narrow >= std::max(2, min_t)) consider(sel, t_narrow);
        if (t_wide > kNarrowTile && t_wide >= std::max(2, min_t)) consider(sel, t_wide);
        if (best_nodes.empty()) {
            best_T = std::max(1, min_t);
            best_nodes.assign(sel.begin(), sel.begin() + std::min(M, best_T));
            best_br = prefix_has_branches(best_nodes, (int) best_nodes.size());
        }

        // 7c. Warmup calibration probes: ensure BOTH T_narrow (nt=1) and T_wide (nt=2) are measured at least twice
        //     on real GPU hardware before trusting relative cost priors!
        if (min_t == 0 && M >= kNarrowTile) {
            const bool narrow_br = prefix_has_branches(sel, t_narrow);
            const bool wide_br = (t_wide > kNarrowTile) && prefix_has_branches(sel, t_wide);
            if (best_T > kNarrowTile && narrow_br && n_tree_narrow_ < 2) {
                best_T = t_narrow;
                best_nodes.assign(sel.begin(), sel.begin() + t_narrow);
            } else if (best_T <= kNarrowTile && t_wide > kNarrowTile && wide_br && n_tree_wide_ < 2) {
                double e_nar = 0.0, e_wid = 0.0, r_nar = 0.0, r_wid = 0.0;
                bool b1 = false, b2 = false;
                eval_subset(sel, t_narrow, e_nar, r_nar, b1);
                eval_subset(sel, t_wide, e_wid, r_wid, b2);
                if (e_wid >= e_nar * 1.08) {
                    best_T = t_wide;
                    best_nodes.assign(sel.begin(), sel.begin() + t_wide);
                }
            }
        }

        // Heavy-Child-Last DFS packing: guarantees n_slots <= 1 -> 32.3 KB (T<=8) / 43.0 KB (T<=16) SMEM (2 blocks/SM!).
        pack_dfs(pool, best_nodes, out, false);
        return out;
    }

    /// Observe round outcome: update regime latency EMAs, sibling continuation alpha, and telemetry.
    void observe_round(const LlrTreePlan& plan, const std::vector<int32_t>& accepted_path, int keep,
                       double round_ms, bool cold) {
        if (plan.has_branches) ++stats_.tree_windows;
        else ++stats_.chain_windows;
        if (plan.T <= kNarrowTile) ++stats_.narrow_windows;
        else ++stats_.wide_windows;
        stats_.total_nodes += plan.T;
        stats_.total_accepted += std::max(0, keep - 1);
        if (plan.n_slots > stats_.max_slots_seen) stats_.max_slots_seen = plan.n_slots;

        // Track which source won whenever the accepted path took a non-main branch.
        for (int i = 1; i < keep && i < (int) accepted_path.size(); ++i) {
            const int node = accepted_path[(size_t) i];
            if (node <= 0 || node >= plan.T) continue;
            switch (plan.source[node]) {
                case TreeNodeSource::DFlashSibling: ++stats_.sibling_hits; break;
                case TreeNodeSource::Suffix: if (!plan.on_main[node]) ++stats_.suffix_hits; break;
                case TreeNodeSource::Spine: ++stats_.spine_hits; break;
                case TreeNodeSource::Ngram3: ++stats_.ngram_hits; break;
                default: break;
            }
            // Calibrate off-main-chain continuation reliability online.
            const int par = plan.parent[node];
            if (par > 0 && !plan.on_main[par] && plan.source[node] == TreeNodeSource::DFlashSibling) {
                offchain_alpha_ = std::clamp(0.95 * offchain_alpha_ + 0.05 * 1.0, 0.35, 1.0);
            }
        }
        // Penalize offchain_alpha_ when an accepted off-main node had a DFlashSibling child that was rejected.
        if (keep >= 2 && keep - 1 < (int) accepted_path.size()) {
            const int term = accepted_path[(size_t) (keep - 1)];
            if (term > 0 && term < plan.T && !plan.on_main[term]) {
                for (int c = term + 1; c < plan.T; ++c) {
                    if (plan.parent[c] == term && plan.source[c] == TreeNodeSource::DFlashSibling) {
                        offchain_alpha_ = std::clamp(0.95 * offchain_alpha_ + 0.05 * 0.45, 0.35, 1.0);
                        break;
                    }
                }
            }
        }

        // Did acceptance stop before reaching a leaf?
        bool hit_leaf = true;
        if (keep >= 1 && keep - 1 < (int) accepted_path.size()) {
            const int term = accepted_path[(size_t) (keep - 1)];
            for (int c = term + 1; c < plan.T; ++c) {
                if (plan.parent[c] == term) { hit_leaf = false; break; }
            }
        }
        last_rejected_ = !hit_leaf;

        // Update warm 2-regime GPU cost curves (separate from upstream DraftPolicy so linear mode is untouched).
        if (!cold && round_ms > 0.0 && plan.T >= 1 && plan.T <= kMaxT) {
            const bool wide = plan.T > kNarrowTile;
            const bool br = plan.has_branches;
            if (cost_scale_ <= 0.0) {
                const double ref = cost_for(plan.T, br);
                cost_scale_ = round_ms / ref;
                cost_chain_narrow_ *= cost_scale_;
                cost_chain_wide_ *= cost_scale_;
                cost_tree_narrow_ *= cost_scale_;
                cost_tree_wide_ *= cost_scale_;
            }
            // Normalize round_ms back to the regime anchor (T=8 for narrow, T=16 for wide) so EMA stays clean.
            const double slope_adj = wide ? (1.0 + 0.004 * (double) (plan.T - kMaxT))
                                          : (1.0 + 0.008 * (double) (plan.T - kNarrowTile));
            const double norm_ms = round_ms / std::max(0.85, slope_adj);
            auto update_ema = [&](double& val, int& n) {
                const double alpha = n < 4 ? 0.40 : 0.14;
                val = (n == 0) ? norm_ms : ((1.0 - alpha) * val + alpha * norm_ms);
                ++n;
            };
            if (br) {
                if (wide) update_ema(cost_tree_wide_, n_tree_wide_);
                else update_ema(cost_tree_narrow_, n_tree_narrow_);
            } else {
                if (wide) update_ema(cost_chain_wide_, n_chain_wide_);
                else update_ema(cost_chain_narrow_, n_chain_narrow_);
                // Keep unmeasured tree regime anchored tightly to measured chain regime until probed.
                if (wide && n_tree_wide_ == 0) cost_tree_wide_ = cost_chain_wide_ * 1.02;
                if (!wide && n_tree_narrow_ == 0) cost_tree_narrow_ = cost_chain_narrow_ * 1.02;
            }
        }
    }

private:
    struct BankSlot {
        uint64_t key = 0;
        int32_t tok1 = -1, tok2 = -1;
        uint16_t cnt1 = 0, cnt2 = 0;
    };

    static uint64_t pack_key(int32_t a, int32_t b) {
        return (((uint64_t) (uint32_t) a) << 32) | (uint64_t) (uint32_t) b;
    }

    static size_t hash_key(uint64_t k) {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        return (size_t) (k & kBankMask);
    }

    void bank_insert(int32_t a, int32_t b, int32_t nxt) {
        const uint64_t key = pack_key(a, b) ^ 0x9e3779b97f4a7c15ULL;
        BankSlot& sl = bank_[hash_key(key)];
        if (sl.key != key) {
            sl = {key, nxt, -1, 1, 0};
            return;
        }
        if (sl.tok1 == nxt) {
            if (sl.cnt1 < 60000) ++sl.cnt1;
        } else if (sl.tok2 == nxt) {
            if (sl.cnt2 < 60000) ++sl.cnt2;
            if (sl.cnt2 > sl.cnt1) {
                std::swap(sl.tok1, sl.tok2);
                std::swap(sl.cnt1, sl.cnt2);
            }
        } else if (sl.tok2 < 0 || sl.cnt2 <= 1) {
            sl.tok2 = nxt;
            sl.cnt2 = 1;
        }
    }

    bool bank_query(int32_t a, int32_t b, int32_t& tok, float& q) const {
        const uint64_t key = pack_key(a, b) ^ 0x9e3779b97f4a7c15ULL;
        const BankSlot& sl = bank_[hash_key(key)];
        if (sl.key != key || sl.tok1 < 0 || sl.cnt1 < 2) return false;
        tok = sl.tok1;
        const float denom = (float) sl.cnt1 + (float) sl.cnt2 + 2.0f;
        q = std::min(0.45f, (float) sl.cnt1 / denom);
        return true;
    }

    double cost_for(int t, bool branched) const {
        t = std::clamp(t, 1, kMaxT);
        if (t <= kNarrowTile) {
            const double anchor = branched ? cost_tree_narrow_ : cost_chain_narrow_;
            const double mult = 1.0 + 0.008 * (double) (t - kNarrowTile);
            return std::max(1e-6, anchor * mult);
        }
        const double anchor = branched ? cost_tree_wide_ : cost_chain_wide_;
        const double mult = 1.0 + 0.004 * (double) (t - kMaxT);
        return std::max(1e-6, anchor * mult);
    }

    // Packs `sel` (indices into `pool`, with `sel[0] == 0`) in DFS order and assigns LIFO fork slots.
    // Default (`main_first = false`): Heavy-Child-Last DFS (minimizes LIFO fork stack depth D_fork -> n_slots <= 1!).
    template <class PoolVec>
    static bool pack_dfs(const PoolVec& pool, const std::vector<int>& sel, LlrTreePlan& out, bool main_first = false) {
        const int T = (int) sel.size();
        if (T <= 0 || T > kMaxT) return false;
        std::array<int, 64> p2l{};
        p2l.fill(-1);
        for (int i = 0; i < T; ++i) p2l[(size_t) sel[(size_t) i]] = i;

        std::array<std::vector<int>, kMaxT> kids;
        for (int i = 1; i < T; ++i) {
            const int par_p = pool[(size_t) sel[(size_t) i]].parent;
            const int par_l = p2l[(size_t) par_p];
            if (par_l < 0) return false;
            kids[(size_t) par_l].push_back(i);
        }

        int sub[kMaxT];
        for (int i = 0; i < T; ++i) sub[i] = 1;
        for (int i = T - 1; i >= 1; --i) {
            const int par_l = p2l[(size_t) pool[(size_t) sel[(size_t) i]].parent];
            sub[par_l] += sub[i];
        }

        for (int i = 0; i < T; ++i) {
            std::sort(kids[(size_t) i].begin(), kids[(size_t) i].end(), [&](int a, int b) {
                if (main_first) {
                    const uint8_t ma = pool[(size_t) sel[(size_t) a]].on_main;
                    const uint8_t mb = pool[(size_t) sel[(size_t) b]].on_main;
                    if (ma != mb) return ma > mb;
                }
                if (sub[a] != sub[b]) return sub[a] < sub[b];
                return pool[(size_t) sel[(size_t) a]].on_main < pool[(size_t) sel[(size_t) b]].on_main;
            });
        }

        int order[kMaxT];
        int l2dfs[kMaxT];
        int n_out = 0;
        struct Frame { int u; int ci; };
        Frame st[kMaxT];
        int sp = 0;
        st[sp++] = {0, 0};
        order[n_out] = 0;
        l2dfs[0] = n_out++;
        while (sp > 0) {
            Frame& top = st[sp - 1];
            if (top.ci < (int) kids[(size_t) top.u].size()) {
                const int c = kids[(size_t) top.u][(size_t) top.ci++];
                order[n_out] = c;
                l2dfs[c] = n_out++;
                st[sp++] = {c, 0};
            } else {
                --sp;
            }
        }
        if (n_out != T) return false;

        out.T = T;
        int n_children[kMaxT] = {};
        int last_child[kMaxT];
        for (int i = 0; i < T; ++i) last_child[i] = -1;

        for (int d = 0; d < T; ++d) {
            const int loc = order[d];
            const auto& pn = pool[(size_t) sel[(size_t) loc]];
            out.tokens[d] = pn.token;
            out.cond_p[d] = pn.cond_p;
            out.reach[d] = pn.reach;
            out.source[d] = pn.source;
            out.on_main[d] = pn.on_main;
            if (d == 0) {
                out.parent[0] = -1;
                out.depth[0] = 0;
                out.anc_mask[0] = 1u;
            } else {
                const int par_l = p2l[(size_t) pn.parent];
                const int par_d = l2dfs[par_l];
                out.parent[d] = par_d;
                out.depth[d] = out.depth[par_d] + 1;
                out.anc_mask[d] = out.anc_mask[par_d] | (1u << d);
                ++n_children[par_d];
                last_child[par_d] = d;
            }
            out.fork_slot[d] = -1;
        }

        // Exact LIFO fork-slot allocation + runtime self-verification.
        uint32_t used_mask = 0;
        int max_slots = 0;
        int slot_owner[kernels::kTreeMaxSlots];
        for (int s = 0; s < kernels::kTreeMaxSlots; ++s) slot_owner[s] = -1;

        for (int d = 0; d < T; ++d) {
            if (d > 0) {
                const int p = out.parent[d];
                if (p != d - 1) {
                    const int s = out.fork_slot[p];
                    if (s < 0 || s >= kernels::kTreeMaxSlots || slot_owner[s] != p) return false;
                }
                if (d == last_child[p] && out.fork_slot[p] >= 0) {
                    const int s = out.fork_slot[p];
                    used_mask &= ~(1u << s);
                    slot_owner[s] = -1;
                }
            }
            if (n_children[d] >= 2) {
                int free_s = -1;
                for (int s = 0; s < kernels::kTreeMaxSlots; ++s) {
                    if (((used_mask >> s) & 1u) == 0u) { free_s = s; break; }
                }
                if (free_s < 0) return false;
                used_mask |= (1u << free_s);
                out.fork_slot[d] = free_s;
                slot_owner[free_s] = d;
                if (free_s + 1 > max_slots) max_slots = free_s + 1;
            }
        }
        out.n_slots = max_slots;
        out.has_branches = max_slots > 0;
        return true;
    }

    std::vector<BankSlot> bank_;
    int32_t prev2_ = -1;
    int32_t prev1_ = -1;
    bool last_rejected_ = false;
    double offchain_alpha_ = 0.85;
    double cost_scale_ = 0.0;
    double cost_chain_narrow_ = 1.00;
    double cost_chain_wide_ = 1.15;
    double cost_tree_narrow_ = 1.02;
    double cost_tree_wide_ = 1.17;
    int n_chain_narrow_ = 0;
    int n_chain_wide_ = 0;
    int n_tree_narrow_ = 0;
    int n_tree_wide_ = 0;
    LlrTreeStats stats_{};
};

}  // namespace basalt::spec
