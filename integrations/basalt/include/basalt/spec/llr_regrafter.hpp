// include/basalt/spec/llr_regrafter.hpp - LLR (Lossless Logit Regrafting) for Basalt speculative decoding.
//
// 100% mathematically lossless enhancement gated by `--exp llr=1` (off by default => byte-for-byte upstream Basalt).
// Combines four orthogonal zero-retraining mechanisms inside Basalt's chain-window verification loop:
//   1. Counterfactual Spine Salvage & 3-Way Edit Regrafting (Del / Ins / Sub) from rejected verify rows `outv[a+1..T-1]`.
//   2. Online 3-Gram / 2-Gram Target Transition Bank harvested from ALL verify rows (both accepted and rejected).
//   3. Dual-Confirmed Zero-Draft Suffix Fast-Path (skips autoregressive MTP steps via single-pass prefill when Tier-1/Tier-2
//      suffix matches are long or confirmed by the 3-gram Target Bank).
//   4. Cost-Gated Multi-Source Tail Stitching (extends confident MTP/DFlash2 prefixes with Suffix, Corpus, Counterfactual
//      Spine, and 3-gram Bank tokens strictly when expected tokens/ms improves under Basalt's online DraftPolicy cost model).
#pragma once

#include "basalt/spec/draft_policy.hpp"
#include "basalt/spec/suffix_drafter.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::spec {

struct LLRStats {
    int64_t fast_path_hits = 0;
    int64_t fast_path_saved_mtp = 0;
    int64_t fast_path_accepted = 0;
    int64_t fast_path_offered = 0;
    int64_t spine_grafts = 0;
    int64_t spine_del = 0;
    int64_t spine_ins = 0;
    int64_t spine_sub = 0;
    int64_t hybrid_ext_windows = 0;
    int64_t hybrid_ext_tokens = 0;
    int64_t bank_confirms = 0;
    int64_t bank_ext_tokens = 0;
    int64_t suffix_overrides = 0;
    int64_t top_k_bank_updates = 0;
    int64_t corpus_prewarm_tokens = 0;
    int64_t prefetch_hints = 0;
};

class LLRRegrafter {
public:
    static constexpr int kMaxSpine = 16;
    static constexpr size_t kBankCap = 1u << 16;   // 65,536 open-addressed slots (~1.5 MB, L2/L3 resident)
    static constexpr size_t kBankMask = kBankCap - 1;

    explicit LLRRegrafter(size_t corpus_capacity = 1u << 18);

    /// Reset per-request transient state (keeps persistent Tier-2 corpus index & 3-gram target bank warm!).
    void begin_request(const int32_t* prompt_tokens, size_t n);

    /// Harvest ALL T rows of a completed verification window (both accepted 0..a and rejected a+1..T-1!)
    /// into the 3-gram/2-gram Target Transition Bank, and salvage Del/Ins/Sub counterfactual spines on rejection.
    /// `tail2` holds the 2 committed tokens immediately preceding `window[0]` (or -1 if unavailable).
    void observe_window(const int32_t* window, const int32_t* outv, int T, int accepted, int e0,
                        int32_t prev2, int32_t prev1);

    /// Pillar 3 (Route C v3): Zero-cost Top-K target candidate harvesting from Basalt `cv->top_ids()`.
    /// Populates runner-up transitions in the 3-gram/2-gram Target Bank without any extra GPU forward pass.
    void observe_window_topk(const int32_t* window, const int32_t* top_ids, int top_k,
                             int T, int e0, int32_t prev2, int32_t prev1);

    /// Pillar 3 (Route C v3): Pre-warm persistent Tier-2 CorpusSuffixIndex from an `llr-index-repo --basalt-out` file.
    size_t load_corpus_file(const char* path);

    /// Pillar 3 (Route C v3): Predict speculative lookahead tokens beyond current verify window for MoE prefetching.
    int preview_lookahead_tokens(const SuffixDrafter* session_sfx, const int32_t* window, int T,
                                 int max_n, int32_t* out_preview);

    /// Update online corpus index with newly committed token (cross-turn / cross-request reuse).
    void on_commit_token(int32_t tok);

    /// Check whether the 3-gram or high-count 2-gram Target Transition Bank confirms `cand` after `(ctx2, ctx1, cur)`.
    bool bank_confirms(int32_t ctx2, int32_t ctx1, int32_t cur, int32_t cand) const;

    /// Predict deterministic high-hit next token from 3-gram/2-gram Target Bank.
    bool bank_predict(int32_t ctx2, int32_t ctx1, int32_t cur, int32_t& out_tok, float& out_conf) const;

    struct FastPathDecision {
        bool trigger = false;
        int t = 1;                 // total verify window size (1 + drafts)
        int match_len = 0;         // suffix match length (for DraftPolicy observation)
        bool dual_confirmed = false;
    };

    /// Called BEFORE launching GPU MTP/DFlash2 drafting: checks Tier-1 session suffix + Tier-2 persistent corpus
    /// + 3-gram Target Bank dual confirmation to decide if we can bypass autoregressive GPU drafting completely!
    FastPathDecision try_zero_draft_fast_path(
        const SuffixDrafter* session_sfx,
        const int32_t* committed, size_t n_committed,
        int32_t tail_prev2, int32_t tail_prev1,
        int max_t, const DraftPolicy& policy,
        int32_t* out_drafts);

    /// Called AFTER GPU MTP/DFlash2 drafting (when fast path did not fire):
    /// Performs:
    ///  - Long/Bank-confirmed Suffix override (lifting upstream's strict `sbuf[0]==drafts[0]` gate when justified)
    ///  - Counterfactual Del/Ins/Sub spine agreement boost & tail regrafting
    ///  - Hybrid MTP -> Tier-1/Tier-2 Suffix & 3-gram Bank tail stitching up to `max_t - 1`
    /// Strictly gated by `policy.cost_ms(t)` so `E[tokens] / cost_ms(t)` improves!
    /// Modifies `T`, `from_sfx`, `sfx_match`, `drafts_buf`, and `sbuf` in place.
    void enhance_window(
        const SuffixDrafter* session_sfx,
        int32_t tail_prev2, int32_t tail_prev1, int32_t cur_tok,
        int max_t, const DraftPolicy& policy,
        int32_t* drafts_buf, float* dprob_buf, int n_draft_avail,
        int32_t* sbuf, int& T, bool& from_sfx, int& sfx_match);

    /// Observe verification outcome of a fast-path or spine-grafted window.
    void observe_outcome(bool was_fast_path, int T, int accepted);

    const LLRStats& stats() const { return stats_; }
    void reset_stats() { stats_ = LLRStats{}; }

    // Exposed for unit tests
    int del_spine_len() const { return del_len_; }
    int ins_spine_len() const { return ins_len_; }
    int sub_spine_len() const { return sub_len_; }
    const int32_t* del_spine() const { return del_spine_.data(); }
    const int32_t* ins_spine() const { return ins_spine_.data(); }
    const int32_t* sub_spine() const { return sub_spine_.data(); }

private:
    struct BankEntry {
        uint64_t key = 0;        // 0 = empty
        int32_t top1 = -1;
        int32_t top2 = -1;
        uint16_t hits1 = 0;
        uint16_t hits2 = 0;
    };

    static uint64_t hash3(int32_t a, int32_t b, int32_t c);
    static uint64_t hash2(int32_t a, int32_t b);
    void bank_record(std::vector<BankEntry>& tab, uint64_t key, int32_t target);
    const BankEntry* bank_find(const std::vector<BankEntry>& tab, uint64_t key) const;

    int propose_two_tier(const SuffixDrafter* session_sfx, const int32_t* extra, size_t extra_n,
                         int max_k, int32_t* out, int& best_match) const;

    static double expected_tokens_from_probs(const float* p, int k);

    std::vector<BankEntry> tri_bank_;
    std::vector<BankEntry> bi_bank_;
    SuffixDrafter corpus_sfx_;
    int32_t corpus_prev_[2] = {-1, -1};

    // Salvaged counterfactual spines from the most recent rejection
    std::array<int32_t, kMaxSpine> del_spine_{};
    std::array<int32_t, kMaxSpine> ins_spine_{};
    std::array<int32_t, kMaxSpine> sub_spine_{};
    int del_len_ = 0;
    int ins_len_ = 0;
    int sub_len_ = 0;
    int32_t spine_anchor_ = -1;

    // Online EMA acceptance tracking (Route C v2: zero-regression adaptive precision guards)
    double ema_del_ = 0.72;
    double ema_fp_acc_ = 0.85;     // Fast-path per-token acceptance rate EMA
    double ema_draft_acc_ = 0.72;  // Native drafter (MTP/DFlash2) per-token acceptance rate EMA
    int64_t fp_rounds_ = 0;
    int last_graft_kind_ = 0;      // 0=none, 1=del, 2=ins, 3=sub
    int last_graft_start_ = 0;     // draft index where graft began

    LLRStats stats_{};
};

}  // namespace basalt::spec
