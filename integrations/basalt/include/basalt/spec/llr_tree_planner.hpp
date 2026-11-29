// include/basalt/spec/llr_tree_planner.hpp - Multi-source Best-First Tree Planner & Heavy-Child-Last DFS Packer.
//
// Combines block-drafter Markov candidate trees (DFlash 2 selector), exact prompt/history suffix continuations,
// real rejected-node `outv` 3-way counterfactual edit spines (Sub/Ins/Del), counterfactual sibling-to-suffix spines,
// and a target-harvested online 3-gram transition bank into one optimal prefix-closed verification tree of up to 32
// nodes, packed in Heavy-Child-Last DFS order for on-chip LIFO fork-slot reuse.
//
// Hardware-Aware 3-Regime Tile Selection (SM120 Co-Design):
//   Matches Basalt's 8-row decode GEMM tiling (`window_gemm.cu`: nt=1 for T<=8, nt=2 for T=9..16, nt=4 for T=17..32)
//   and GDN SMEM layout (`MAXT=8` / `MAXT=16` / `MAXT=32`), comparing:
//     1) Pure 1D linear chains (running on upstream linear wg[t] / fused linear T<=32, zero tree overhead),
//     2) 1-Tile Fast Tree  (T=8,  nt=1, 32.3 KB SMEM, n_slots<=1 -> 2 blocks/SM),
//     3) 2-Tile Wide Tree  (T=16, nt=2, 43.0 KB SMEM, n_slots<=1 -> 2 blocks/SM),
//     4) 4-Tile Super Tree (T=32, nt=4, 75.0 KB SMEM, n_slots<=2 -> 1 block/SM, <99 KB SM120 limit, zero extra
//        occupancy penalty for 2 nested fork slots while keeping full 16-tok DFlash main chain untruncated!),
//   using online measured GPU round times for each regime so narrow steps never pay wide-tile latency while
//   high-branching / high-acceptance / verbatim-edit steps unlock full 32-node multi-branch throughput with at most
//   3 tree CUDA graphs.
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
    int32_t root_prev = -1;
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
    int64_t super_windows = 0;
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
    static constexpr int kMaxT = kernels::kTreeMaxT;            // 32
    static constexpr int kNarrowTile = 8;                       // window_gemm nt=1 / GDN MAXT=8 boundary
    static constexpr int kWideTile = 16;                        // window_gemm nt=2 / GDN MAXT=16 boundary
    static constexpr int kSuperTile = 32;                       // window_gemm nt=4 / GDN MAXT=32 boundary
    static constexpr int kMaxSlotsWide = 1;                     // T<=16: 1 LIFO slot unions inside dead wab -> 2 blocks/SM!
    static constexpr int kMaxSlotsSuper = 2;                    // T>16: 2 LIFO slots (75 KB < 99 KB -> same 1 block/SM!)
    static constexpr int kPoolCap = 128;
    static constexpr size_t kBankMask = 16383;                  // 16K-entry lightweight target-harvested 3-gram bank

    LlrTreePlanner() {
        reset_request();
        // Relative hardware cost priors (immediately scaled & replaced by measured GPU ms on first warm windows):
        // T<=8 (nt=1, 32.3 KB), T=9..16 (nt=2, 43.0 KB), T=17..32 (nt=4, 64.5-76.8 KB).
        cost_chain_narrow_ = 1.00;
        cost_chain_wide_ = 1.15;
        cost_chain_super_ = 1.55;
        cost_tree_narrow_ = 1.02;
        cost_tree_wide_ = 1.17;
        cost_tree_super_ = 1.60;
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
        pending_spine_anchor_ = -1;
        pending_spines_.clear();
        stats_ = {};
    }

    void sync_prompt(const int32_t* ids, size_t n) {
        reset_request();
        for (size_t i = 0; i < n; ++i) observe_token(ids[i]);
    }

    void observe_token(int32_t tok) {
        if (prev2_ >= 0 && prev1_ >= 0) bank_insert(prev2_, prev1_, tok, 1);
        prev2_ = prev1_;
        prev1_ = tok;
    }

    const LlrTreeStats& stats() const { return stats_; }

    void log_request_summary() const {
        if (!log_enabled()) return;
        const int64_t wins = stats_.tree_windows + stats_.chain_windows;
        if (wins <= 0) return;
        basalt::log::info("basalt llr_tree",
                          "windows=%lld (tree=%lld chain=%lld t8=%lld t16=%lld t32=%lld) mean_T=%.2f mean_acc=%.2f "
                          "branch_hits(sib=%lld sfx=%lld spine=%lld ng3=%lld) max_slots=%lld "
                          "alpha(sib=%.3f sp=%.3f) cost(c8=%.2f c16=%.2f c32=%.2f t8=%.2f t16=%.2f t32=%.2f)",
                          (long long) wins, (long long) stats_.tree_windows, (long long) stats_.chain_windows,
                          (long long) stats_.narrow_windows, (long long) stats_.wide_windows,
                          (long long) stats_.super_windows,
                          (double) stats_.total_nodes / (double) wins,
                          (double) stats_.total_accepted / (double) wins,
                          (long long) stats_.sibling_hits, (long long) stats_.suffix_hits,
                          (long long) stats_.spine_hits, (long long) stats_.ngram_hits,
                          (long long) stats_.max_slots_seen, offchain_alpha_, spine_alpha_,
                          cost_chain_narrow_, cost_chain_wide_, cost_chain_super_,
                          cost_tree_narrow_, cost_tree_wide_, cost_tree_super_);
    }

    /// Build the optimal hardware-tile-aligned multi-source tree plan for `anchor` at the current context tail.
    LlrTreePlan build(int32_t anchor, const kernels::DraftTree& dtree, SuffixDrafter* sfx,
                      const DraftPolicy& policy, int max_T) const {
        max_T = std::clamp(max_T, 1, max_nodes_override());
        LlrTreePlan out;
        out.T = 1;
        out.root_prev = prev2_;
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
        pool.reserve(kPoolCap);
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
            if ((int) pool.size() >= kPoolCap) return -1;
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

        // 1. Insert DFlash2 Markov candidate tree nodes (up to 32 nodes from selector, calibrated online).
        int dmap[kernels::kDraftTreeMax];
        for (int i = 0; i < kernels::kDraftTreeMax; ++i) dmap[i] = -1;
        dmap[0] = 0;
        float root_top1_p = 0.0f;
        int deepest_main_pool = 0;
        std::vector<int> root_siblings;
        std::vector<int> main_chain_pool;
        main_chain_pool.reserve((size_t) max_T);
        main_chain_pool.push_back(0);
        if (dtree.n_nodes > 1 && dtree.token[0] == anchor) {
            const int dn = std::min<int>(dtree.n_nodes, kernels::kDraftTreeMax);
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
                    if (!is_main && par_pool == 0 && pool[(size_t) idx].reach >= 0.05f) root_siblings.push_back(idx);
                }
            }
        }

        // 2. Real Rejected-Node `outv` 3-Way Counterfactual Spines (Del / Sub / Ins + context-match regrafting!).
        int32_t sbuf[kMaxT];
        if (pending_spine_anchor_ == anchor && !pending_spines_.empty()) {
            for (const CounterfactualSpine& sp : pending_spines_) {
                if (sp.len <= 0) continue;
                int cur = 0;
                for (int j = 0; j < sp.len; ++j) {
                    const float base_q = (j == 0) ? sp.q0 : sp.q_rest;
                    const float q = std::clamp(base_q * (float) spine_alpha_, 0.02f, 0.95f);
                    cur = add_edge(cur, sp.tokens[j], q, TreeNodeSource::Spine, 0);
                    if (cur < 0) break;
                }
                // If a harvested counterfactual spine re-enters verbatim prompt text, chain its suffix!
                if (sfx != nullptr && cur > 0 && sp.len <= 4 && pool[(size_t) cur].depth < max_T - 1) {
                    int sm = 0;
                    const int ext = sfx->propose_after(sp.tokens, (size_t) sp.len,
                                                       std::min(8, max_T - 1 - pool[(size_t) cur].depth), sbuf, &sm);
                    if (ext > 0 && sm >= 4) {
                        const float q_sp = (float) std::clamp(policy.lookup_rate(sm) * 0.90, 0.35, 0.95);
                        for (int j = 0; j < ext; ++j) {
                            cur = add_edge(cur, sbuf[j], q_sp, TreeNodeSource::Spine, 0);
                            if (cur < 0) break;
                        }
                    }
                }
            }
        }

        // 3. Tier-1 Exact Suffix Branch (merges/extends main chain OR attaches as parallel root branch up to T=32!).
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

            // 3b. Hybrid Main-Leaf -> Suffix Continuation (extends past DFlash2 block width 16 all the way to T=32!).
            if (deepest_main_pool > 0 && pool[(size_t) deepest_main_pool].depth >= 3 &&
                pool[(size_t) deepest_main_pool].depth < max_T - 1 && pool[(size_t) deepest_main_pool].reach >= 0.15f) {
                int32_t chain[kMaxT];
                int d = 0;
                for (int u = deepest_main_pool; u > 0; u = pool[(size_t) u].parent) chain[d++] = pool[(size_t) u].token;
                std::reverse(chain, chain + d);
                int tail_match = 0;
                const int ext = sfx->propose_after(chain, (size_t) d, max_T - 1 - d, sbuf, &tail_match);
                if (ext > 0 && tail_match >= 4) {
                    const float q_ext = (float) std::clamp(policy.lookup_rate(tail_match), 0.50, 0.98);
                    int cur = deepest_main_pool;
                    for (int j = 0; j < ext; ++j) {
                        cur = add_edge(cur, sbuf[j], q_ext, TreeNodeSource::Suffix, 0);
                        if (cur < 0) break;
                        main_chain_pool.push_back(cur);
                    }
                }
            }

            // 3c. Counterfactual Sibling-to-Suffix Spines: if a root Top-2/Top-3 sibling re-enters prompt text, chain it!
            for (int sib_idx : root_siblings) {
                const int32_t tok = pool[(size_t) sib_idx].token;
                int sm = 0;
                const int ext = sfx->propose_after(&tok, 1, std::min(8, max_T - 2), sbuf, &sm);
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

        // 4. Tier-2 Target-Harvested Online 3-Gram Transition Bank (populated from BOTH accepted & rejected `outv` rows!).
        if (prev2_ >= 0 && (last_rejected_ || root_top1_p < 0.90f || max_T > kWideTile)) {
            int32_t ng_tok = -1;
            float ng_q = 0.0f;
            if (bank_query(prev2_, anchor, ng_tok, ng_q) && ng_q >= 0.08f) {
                int cur = add_edge(0, ng_tok, ng_q, TreeNodeSource::Ngram3, 0);
                int32_t p2 = anchor, p1 = ng_tok;
                for (int step = 1; step < 4 && cur > 0; ++step) {
                    int32_t nxt = -1;
                    float nq = 0.0f;
                    if (!bank_query(p2, p1, nxt, nq) || nq < 0.18f) break;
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

        // 6. Best-First Global Tree Selection maximizing sum(reach) subject to SM120 slot budget:
        //    - `sel16` (|T| <= min(max_T, 16), n_slots <= 1 -> 32.3/43.0 KB SMEM -> 2 blocks/SM)
        //    - `sel32` (|T| <= max_T <= 32,    n_slots <= 2 -> 75.0 KB SMEM < 99 KB -> same 1 block/SM, allows nested forks!)
        auto select_best = [&](int cap_t, int max_slots) -> std::vector<int> {
            std::vector<int> sel;
            sel.reserve((size_t) cap_t);
            sel.push_back(0);
            std::vector<uint8_t> in_sel(pool.size(), 0);
            in_sel[0] = 1;
            while ((int) sel.size() < cap_t) {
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
                if (!pack_dfs(pool, sel, trial, false) || trial.n_slots > max_slots) {
                    sel.pop_back();
                    in_sel[(size_t) best_i] = 2;
                    continue;
                }
                in_sel[(size_t) best_i] = 1;
            }
            return sel;
        };

        const int cap16 = std::min(max_T, kWideTile);
        const std::vector<int> sel16 = select_best(cap16, kMaxSlotsWide);
        const std::vector<int> sel32 = (max_T > kWideTile) ? select_best(max_T, kMaxSlotsSuper) : sel16;
        const int M16 = (int) sel16.size();
        const int M32 = (int) sel32.size();
        const int min_t = std::min(M32, min_nodes_override());

        auto prefix_has_branches = [&](const std::vector<int>& nodes, int len) -> bool {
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

        // 7a. Evaluate pure 1D linear chains (main chain + suffix chain).
        //     For t <= 16 evaluate every length; for t > 16 snap to {24, full} to avoid capturing 16 extra linear graphs.
        if (min_t == 0) {
            const int ml = std::min((int) main_chain_pool.size(), max_T);
            for (int t = 1; t <= std::min(ml, kWideTile); ++t) consider(main_chain_pool, t);
            if (ml > kWideTile) consider(main_chain_pool, ml);
            const int sl = std::min((int) suffix_chain_pool.size(), max_T);
            for (int t = 2; t <= std::min(sl, kWideTile); ++t) consider(suffix_chain_pool, t);
            if (sl > kWideTile) {
                if (sl > 24) consider(suffix_chain_pool, 24);
                consider(suffix_chain_pool, sl);
            }
        }

        // 7b. Evaluate SM120 tile-aligned Best-First trees: T_narrow (<=8), T_wide (<=16), and T_super (<=32).
        //     Snapping branching trees to {8, 16, 32} matches window_gemm nt={1, 2, 4} AND limits tree CUDA graphs to 3!
        const int t_narrow = std::min(M16, kNarrowTile);
        const int t_wide = M16;
        const int t_super = M32;
        if (t_narrow >= std::max(2, min_t)) consider(sel16, t_narrow);
        if (t_wide > kNarrowTile && t_wide >= std::max(2, min_t)) consider(sel16, t_wide);
        if (max_T > kWideTile && t_super > kWideTile && t_super >= std::max(2, min_t)) consider(sel32, t_super);

        if (best_nodes.empty()) {
            best_T = std::max(1, min_t);
            const auto& src_sel = best_T > kWideTile ? sel32 : sel16;
            const int take = std::min((int) src_sel.size(), best_T);
            best_nodes.assign(src_sel.begin(), src_sel.begin() + take);
            best_T = take;
            best_br = prefix_has_branches(best_nodes, take);
        }

        // 7c. Warmup calibration probes: ensure T_narrow (nt=1), T_wide (nt=2), and T_super (nt=4) are measured on GPU.
        if (min_t == 0 && M16 >= kNarrowTile) {
            const bool narrow_br = prefix_has_branches(sel16, t_narrow);
            const bool wide_br = (t_wide > kNarrowTile) && prefix_has_branches(sel16, t_wide);
            const bool super_br = (max_T > kWideTile && t_super > kWideTile) && prefix_has_branches(sel32, t_super);
            if (best_T > kNarrowTile && narrow_br && n_tree_narrow_ < 2) {
                best_T = t_narrow;
                best_nodes.assign(sel16.begin(), sel16.begin() + t_narrow);
            } else if (best_T <= kNarrowTile && wide_br && n_tree_wide_ < 2) {
                double e_nar = 0.0, e_wid = 0.0, r_nar = 0.0, r_wid = 0.0;
                bool b1 = false, b2 = false;
                eval_subset(sel16, t_narrow, e_nar, r_nar, b1);
                eval_subset(sel16, t_wide, e_wid, r_wid, b2);
                if (e_wid >= e_nar * 1.08) {
                    best_T = t_wide;
                    best_nodes.assign(sel16.begin(), sel16.begin() + t_wide);
                }
            } else if (best_T <= kWideTile && super_br && n_tree_super_ < 2) {
                double e_wid = 0.0, e_sup = 0.0, r_wid = 0.0, r_sup = 0.0;
                bool b1 = false, b2 = false;
                eval_subset(sel16, t_wide, e_wid, r_wid, b1);
                eval_subset(sel32, t_super, e_sup, r_sup, b2);
                if (e_sup >= e_wid * 1.28) {
                    best_T = t_super;
                    best_nodes.assign(sel32.begin(), sel32.begin() + t_super);
                }
            }
        }

        // Heavy-Child-Last DFS packing: guarantees n_slots <= 1 (T<=16) / <= 2 (T<=32) with exact anc_mask[0..T-1].
        pack_dfs(pool, best_nodes, out, false);
        out.root_prev = prev2_;
        return out;
    }

    /// Observe round outcome: harvest rejected-node `outv` 3-grams + 3-way counterfactual spines, update EMAs & telemetry.
    void observe_round(const LlrTreePlan& plan, const std::vector<int32_t>& accepted_path, int keep,
                       double round_ms, bool cold, const int32_t* raw_outv = nullptr) {
        if (plan.has_branches) ++stats_.tree_windows;
        else ++stats_.chain_windows;
        if (plan.T <= kNarrowTile) ++stats_.narrow_windows;
        else if (plan.T <= kWideTile) ++stats_.wide_windows;
        else ++stats_.super_windows;
        stats_.total_nodes += plan.T;
        stats_.total_accepted += std::max(0, keep - 1);
        if (plan.n_slots > stats_.max_slots_seen) stats_.max_slots_seen = plan.n_slots;

        // 1. Track which source won whenever the accepted path took a non-main branch & calibrate off-chain alphas.
        bool had_spine_hit = false;
        for (int i = 1; i < keep && i < (int) accepted_path.size(); ++i) {
            const int node = accepted_path[(size_t) i];
            if (node <= 0 || node >= plan.T) continue;
            switch (plan.source[node]) {
                case TreeNodeSource::DFlashSibling: ++stats_.sibling_hits; break;
                case TreeNodeSource::Suffix: if (!plan.on_main[node]) ++stats_.suffix_hits; break;
                case TreeNodeSource::Spine: ++stats_.spine_hits; had_spine_hit = true; break;
                case TreeNodeSource::Ngram3: ++stats_.ngram_hits; break;
                default: break;
            }
            const int par = plan.parent[node];
            if (par > 0 && !plan.on_main[par] && plan.source[node] == TreeNodeSource::DFlashSibling) {
                offchain_alpha_ = std::clamp(0.95 * offchain_alpha_ + 0.05 * 1.0, 0.35, 1.0);
            }
        }
        if (had_spine_hit) {
            spine_alpha_ = std::clamp(0.90 * spine_alpha_ + 0.10 * 1.25, 0.45, 1.35);
        } else {
            // If root had a Spine child that was rejected, gently nudge spine_alpha_ toward 0.70.
            for (int c = 1; c < plan.T; ++c) {
                if (plan.parent[c] == 0 && plan.source[c] == TreeNodeSource::Spine) {
                    spine_alpha_ = std::clamp(0.96 * spine_alpha_ + 0.04 * 0.65, 0.45, 1.35);
                    break;
                }
            }
        }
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

        // 2. Did acceptance stop before reaching a leaf?
        bool hit_leaf = true;
        int term = 0;
        if (keep >= 1 && keep - 1 < (int) accepted_path.size()) {
            term = accepted_path[(size_t) (keep - 1)];
            for (int c = term + 1; c < plan.T; ++c) {
                if (plan.parent[c] == term) { hit_leaf = false; break; }
            }
        }
        last_rejected_ = !hit_leaf;

        // 3. Real Rejected-Node `outv` Harvesting (zero GPU cost: all T target argmax rows are already on host!).
        pending_spine_anchor_ = -1;
        pending_spines_.clear();
        if (raw_outv != nullptr && plan.T >= 1) {
            // 3a. Harvest target-verified 3-gram transitions from EVERY verified & rejected node in the tree!
            for (int i = 0; i < plan.T; ++i) {
                const int32_t tok_i = plan.tokens[i];
                const int32_t tok_p = (i == 0) ? plan.root_prev : plan.tokens[plan.parent[i]];
                const int32_t tgt = raw_outv[i];
                if (tok_p >= 0 && tok_i >= 0 && tgt >= 0) {
                    bank_insert(tok_p, tok_i, tgt, 2);
                }
            }

            // 3b. Harvest 3-way counterfactual spines (Del / Sub / Ins + context-match) for the next round's anchor.
            if (!hit_leaf && term >= 0 && term < plan.T) {
                const int32_t new_anchor = raw_outv[term];
                pending_spine_anchor_ = new_anchor;

                auto push_spine = [&](const CounterfactualSpine& cand) {
                    if (cand.len <= 0 || (int) pending_spines_.size() >= 6) return;
                    for (const auto& ex : pending_spines_) {
                        if (ex.len == cand.len && std::equal(ex.tokens, ex.tokens + ex.len, cand.tokens)) return;
                    }
                    pending_spines_.push_back(cand);
                };

                // Helper: follow target-matched (or highest-reach) child chain from node `u` using `raw_outv`.
                auto extend_from_node = [&](int u, CounterfactualSpine& sp, bool emit_u_outv) {
                    int cur = u;
                    if (emit_u_outv && raw_outv[cur] >= 0 && sp.len < CounterfactualSpine::kMaxLen) {
                        const int32_t nxt_tok = raw_outv[cur];
                        sp.tokens[sp.len++] = nxt_tok;
                        // Advance into matching child if present so subsequent `raw_outv` predictions stay target-exact!
                        while (sp.len < CounterfactualSpine::kMaxLen) {
                            const int32_t want = sp.tokens[sp.len - 1];
                            int match_child = -1;
                            for (int ch = cur + 1; ch < plan.T; ++ch) {
                                if (plan.parent[ch] == cur && plan.tokens[ch] == want) { match_child = ch; break; }
                            }
                            if (match_child < 0 || raw_outv[match_child] < 0) break;
                            cur = match_child;
                            sp.tokens[sp.len++] = raw_outv[cur];
                        }
                    }
                };

                // Gather up to 2 highest-reach rejected children of `term`.
                std::vector<int> rej_children;
                for (int c = term + 1; c < plan.T; ++c) {
                    if (plan.parent[c] == term && plan.tokens[c] != new_anchor) rej_children.push_back(c);
                }
                std::sort(rej_children.begin(), rej_children.end(), [&](int a, int b) {
                    if (plan.on_main[a] != plan.on_main[b]) return plan.on_main[a] > plan.on_main[b];
                    return plan.reach[a] > plan.reach[b];
                });
                if (rej_children.size() > 2) rej_children.resize(2);

                for (int c : rej_children) {
                    // (i) Deletion (-1 shift): `new_anchor` skipped `c` and landed on a child `c1` of `c`!
                    for (int c1 = c + 1; c1 < plan.T; ++c1) {
                        if (plan.parent[c1] == c && plan.tokens[c1] == new_anchor) {
                            CounterfactualSpine sp;
                            sp.q0 = 0.65f;
                            sp.q_rest = 0.60f;
                            extend_from_node(c1, sp, true);
                            push_spine(sp);
                        }
                    }
                    // (ii) Substitution (0-shift): conservative prior so strong DFlash 2 siblings keep priority while consensus boosts!
                    if (raw_outv[c] >= 0) {
                        CounterfactualSpine sp;
                        sp.q0 = 0.14f;
                        sp.q_rest = 0.42f;
                        extend_from_node(c, sp, true);
                        push_spine(sp);
                    }
                    // (iii) Insertion (+1 shift): `new_anchor` was inserted BEFORE `plan.tokens[c]`; resume at `c` -> `raw_outv[c]`!
                    {
                        CounterfactualSpine sp;
                        sp.q0 = 0.11f;
                        sp.q_rest = 0.40f;
                        sp.tokens[sp.len++] = plan.tokens[c];
                        extend_from_node(c, sp, true);
                        push_spine(sp);
                    }
                }

                // (iv) Deep Context-Match Spine: any other rejected node `u` whose token equals `new_anchor` gives a fresh target continuation!
                for (int u = term + 1; u < plan.T && (int) pending_spines_.size() < 6; ++u) {
                    if (plan.tokens[u] == new_anchor && plan.parent[u] != term && raw_outv[u] >= 0) {
                        CounterfactualSpine sp;
                        sp.q0 = 0.32f;
                        sp.q_rest = 0.50f;
                        extend_from_node(u, sp, true);
                        push_spine(sp);
                    }
                }
            }
        }

        // 4. Update warm 3-regime GPU cost curves (separate from upstream DraftPolicy so linear mode is untouched).
        if (!cold && round_ms > 0.0 && plan.T >= 1 && plan.T <= kMaxT) {
            const int regime = plan.T <= kNarrowTile ? 0 : (plan.T <= kWideTile ? 1 : 2);
            const bool br = plan.has_branches;
            if (cost_scale_ <= 0.0) {
                const double ref = cost_for(plan.T, br);
                cost_scale_ = round_ms / ref;
                cost_chain_narrow_ *= cost_scale_;
                cost_chain_wide_ *= cost_scale_;
                cost_chain_super_ *= cost_scale_;
                cost_tree_narrow_ *= cost_scale_;
                cost_tree_wide_ *= cost_scale_;
                cost_tree_super_ *= cost_scale_;
            }
            const double slope_adj = (regime == 0) ? (1.0 + 0.008 * (double) (plan.T - kNarrowTile))
                                   : (regime == 1) ? (1.0 + 0.004 * (double) (plan.T - kWideTile))
                                                   : (1.0 + 0.003 * (double) (plan.T - kSuperTile));
            const double norm_ms = round_ms / std::max(0.85, slope_adj);
            auto update_ema = [&](double& val, int& n) {
                const double alpha = n < 4 ? 0.40 : 0.14;
                val = (n == 0) ? norm_ms : ((1.0 - alpha) * val + alpha * norm_ms);
                ++n;
            };
            if (br) {
                if (regime == 0) update_ema(cost_tree_narrow_, n_tree_narrow_);
                else if (regime == 1) update_ema(cost_tree_wide_, n_tree_wide_);
                else update_ema(cost_tree_super_, n_tree_super_);
            } else {
                if (regime == 0) {
                    update_ema(cost_chain_narrow_, n_chain_narrow_);
                    if (n_tree_narrow_ == 0) cost_tree_narrow_ = cost_chain_narrow_ * 1.02;
                } else if (regime == 1) {
                    update_ema(cost_chain_wide_, n_chain_wide_);
                    if (n_tree_wide_ == 0) cost_tree_wide_ = cost_chain_wide_ * 1.02;
                } else {
                    update_ema(cost_chain_super_, n_chain_super_);
                    if (n_tree_super_ == 0) cost_tree_super_ = cost_chain_super_ * 1.02;
                }
            }
        }
    }

private:
    struct CounterfactualSpine {
        static constexpr int kMaxLen = 8;
        int32_t tokens[kMaxLen] = {};
        int len = 0;
        float q0 = 0.30f;
        float q_rest = 0.55f;
    };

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

    void bank_insert(int32_t a, int32_t b, int32_t nxt, uint16_t weight) {
        const uint64_t key = pack_key(a, b) ^ 0x9e3779b97f4a7c15ULL;
        BankSlot& sl = bank_[hash_key(key)];
        if (sl.key != key) {
            sl = {key, nxt, -1, weight, 0};
            return;
        }
        if (sl.tok1 == nxt) {
            if (sl.cnt1 < 60000) sl.cnt1 = (uint16_t) std::min<int>(60000, (int) sl.cnt1 + (int) weight);
        } else if (sl.tok2 == nxt) {
            if (sl.cnt2 < 60000) sl.cnt2 = (uint16_t) std::min<int>(60000, (int) sl.cnt2 + (int) weight);
            if (sl.cnt2 > sl.cnt1) {
                std::swap(sl.tok1, sl.tok2);
                std::swap(sl.cnt1, sl.cnt2);
            }
        } else if (sl.tok2 < 0 || sl.cnt2 <= weight) {
            sl.tok2 = nxt;
            sl.cnt2 = weight;
        }
    }

    bool bank_query(int32_t a, int32_t b, int32_t& tok, float& q) const {
        const uint64_t key = pack_key(a, b) ^ 0x9e3779b97f4a7c15ULL;
        const BankSlot& sl = bank_[hash_key(key)];
        if (sl.key != key || sl.tok1 < 0 || sl.cnt1 < 2) return false;
        tok = sl.tok1;
        const float denom = (float) sl.cnt1 + (float) sl.cnt2 + 2.0f;
        q = std::min(0.48f, (float) sl.cnt1 / denom);
        return true;
    }

    double cost_for(int t, bool branched) const {
        t = std::clamp(t, 1, kMaxT);
        if (t <= kNarrowTile) {
            const double anchor = branched ? cost_tree_narrow_ : cost_chain_narrow_;
            const double mult = 1.0 + 0.008 * (double) (t - kNarrowTile);
            return std::max(1e-6, anchor * mult);
        }
        if (t <= kWideTile) {
            const double anchor = branched ? cost_tree_wide_ : cost_chain_wide_;
            const double mult = 1.0 + 0.004 * (double) (t - kWideTile);
            return std::max(1e-6, anchor * mult);
        }
        const double anchor = branched ? cost_tree_super_ : cost_chain_super_;
        const double mult = 1.0 + 0.003 * (double) (t - kSuperTile);
        return std::max(1e-6, anchor * mult);
    }

    // Packs `sel` (indices into `pool`, with `sel[0] == 0`) in DFS order and assigns LIFO fork slots.
    // Default (`main_first = false`): Heavy-Child-Last DFS (minimizes LIFO fork stack depth D_fork).
    template <class PoolVec>
    static bool pack_dfs(const PoolVec& pool, const std::vector<int>& sel, LlrTreePlan& out, bool main_first = false) {
        const int T = (int) sel.size();
        if (T <= 0 || T > kMaxT) return false;
        std::array<int, kPoolCap> p2l{};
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
    int32_t pending_spine_anchor_ = -1;
    std::vector<CounterfactualSpine> pending_spines_;
    double offchain_alpha_ = 0.85;
    double spine_alpha_ = 1.00;
    double cost_scale_ = 0.0;
    double cost_chain_narrow_ = 1.00;
    double cost_chain_wide_ = 1.15;
    double cost_chain_super_ = 1.55;
    double cost_tree_narrow_ = 1.02;
    double cost_tree_wide_ = 1.17;
    double cost_tree_super_ = 1.60;
    int n_chain_narrow_ = 0;
    int n_chain_wide_ = 0;
    int n_chain_super_ = 0;
    int n_tree_narrow_ = 0;
    int n_tree_wide_ = 0;
    int n_tree_super_ = 0;
    LlrTreeStats stats_{};
};

}  // namespace basalt::spec
