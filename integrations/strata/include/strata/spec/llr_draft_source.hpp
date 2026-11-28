// include/strata/spec/llr_draft_source.hpp - Lossless Logit Regrafting (LLR) DraftSource plugin for Strata.
//
// Implements strata::spec::DraftSource for --lookup-chain without touching any model weights or GPU kernels.
// Because Strata verifies every proposed token through its standard verify window, this source can only change
// decoding speed, never the output distribution (100% mathematically lossless).
//
// Three orthogonal zero-retraining mechanisms combined behind one DraftSource:
//   1. Tier-2 Persistent Cross-Turn / Codebase Suffix Index (survives per-request reset() and can be pre-warmed
//      from a token-ID corpus file via STRATA_LLR_CORPUS_FILE).
//   2. 3-Way Counterfactual Spine Salvage (Del / Ins / Sub) harvested from rejected verify rows outv[a+1..T-1]
//      via observe_window(); extends MTP prefixes whenever MTP re-synchronizes with a salvaged edit spine.
//   3. Online 3-Gram / 2-Gram Target Transition Bank harvested from ALL verify rows (accepted and rejected) in a
//      fixed-size L2-resident open-addressed table (zero heap allocation during decode).
//
// Opt-in via STRATA_LLR=1 (off by default => zero behavior change to upstream Strata).
#pragma once

#include "strata/spec/draft_source.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::spec {

struct LLRSourceStats {
    int64_t proposals = 0;
    int64_t corpus_hits = 0;
    int64_t spine_hits = 0;
    int64_t spine_del_hits = 0;
    int64_t spine_ins_hits = 0;
    int64_t spine_sub_hits = 0;
    int64_t bank_hits = 0;
    int64_t bank_extensions = 0;
    int64_t windows_observed = 0;
    int64_t corpus_prewarm_tokens = 0;
};

class LLRDraftSource final : public DraftSource {
public:
    static constexpr int kMaxSpine = 16;
    static constexpr size_t kBankCap = 1u << 16;   // 65,536 open-addressed slots (~1.5 MB)
    static constexpr size_t kBankMask = kBankCap - 1;
    static constexpr int32_t kBoundaryToken = -1;

    explicit LLRDraftSource(size_t corpus_capacity = 1u << 18);

    const char* name() const override { return "llr-regrafter"; }

    /// New request: clears per-request transient spines while keeping persistent Tier-2 corpus & Target Bank warm.
    void reset() override;

    /// Committed context (prompt + accepted tokens): feeds persistent Tier-2 corpus index & rolling context.
    void append(const int32_t* tokens, size_t n) override;

    /// Harvest all T target predictions (accepted 0..accepted AND rejected accepted+1..T-1) into the online
    /// 3-gram/2-gram Target Bank and salvage Del/Ins/Sub counterfactual spines when accepted < T - 1.
    void observe_window(const int32_t* window, const int32_t* outv, int T, int accepted) override;

    /// Propose up to `max_k` tokens continuing `tail[0..n_tail-1]` (whose last `n_pending` tokens are unverified
    /// MTP/draft tokens). Writes `out`, sets `*match` to calibrated match confidence, and returns token count.
    int propose(const int32_t* tail, int n_tail, int n_pending, int max_k, int32_t* out, int* match) override;

    /// Pre-warm Tier-2 persistent corpus from a whitespace/comma-separated int32 token-ID file.
    size_t load_corpus_file(const char* path);

    /// Check whether the online 3-gram/2-gram Target Bank predicts a high-precision continuation.
    bool bank_predict(int32_t ctx2, int32_t ctx1, int32_t cur, int32_t& out_tok, int& out_match) const;

    const LLRSourceStats& stats() const { return stats_; }
    void reset_stats() { stats_ = LLRSourceStats{}; }

    // Exposed for unit tests
    size_t corpus_size() const { return corpus_.size(); }
    int del_spine_len() const { return del_len_; }
    int ins_spine_len() const { return ins_len_; }
    int sub_spine_len() const { return sub_len_; }
    int32_t spine_anchor() const { return spine_anchor_; }

private:
    struct BankEntry {
        uint64_t key = 0;   // 0 = empty
        int32_t top1 = -1;
        int32_t top2 = -1;
        uint16_t hits1 = 0;
        uint16_t hits2 = 0;
    };

    static uint64_t hash3(int32_t a, int32_t b, int32_t c);
    static uint64_t hash2(int32_t a, int32_t b);
    void bank_record(std::vector<BankEntry>& tab, uint64_t key, int32_t target);
    const BankEntry* bank_find(const std::vector<BankEntry>& tab, uint64_t key) const;
    bool corpus_ends_with(const int32_t* seq, int n) const;
    int extend_with_bank(const int32_t* tail, int n_tail, int32_t* out, int cur_k, int max_k) const;

    size_t corpus_capacity_;
    SuffixDrafter corpus_;
    std::vector<BankEntry> tri_bank_;
    std::vector<BankEntry> bi_bank_;

    int32_t prev2_ = -1;
    int32_t prev1_ = -1;

    // Salvaged counterfactual spines from the most recent rejection
    std::array<int32_t, kMaxSpine> del_spine_{};
    std::array<int32_t, kMaxSpine> ins_spine_{};
    std::array<int32_t, kMaxSpine> sub_spine_{};
    int del_len_ = 0;
    int ins_len_ = 0;
    int sub_len_ = 0;
    int32_t spine_anchor_ = -1;

    LLRSourceStats stats_{};
};

/// Opt-in startup registration: if STRATA_LLR=1, registers one LLRDraftSource into extra_draft_sources()
/// (idempotent) and optionally pre-warms it from STRATA_LLR_CORPUS_FILE. Returns true if registered/active.
bool register_llr_draft_source_from_env();

}  // namespace strata::spec
