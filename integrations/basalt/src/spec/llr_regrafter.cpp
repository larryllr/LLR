// src/spec/llr_regrafter.cpp - see include/basalt/spec/llr_regrafter.hpp.
#include "basalt/spec/llr_regrafter.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

namespace basalt::spec {

namespace {

inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

}  // namespace

LLRRegrafter::LLRRegrafter(size_t corpus_capacity)
    : tri_bank_(kBankCap),
      bi_bank_(kBankCap),
      corpus_sfx_(3, 64, corpus_capacity) {}

uint64_t LLRRegrafter::hash3(int32_t a, int32_t b, int32_t c) {
    const uint64_t ua = (uint32_t) a, ub = (uint32_t) b, uc = (uint32_t) c;
    return mix64(ua * 0x9E3779B97F4A7C15ull ^ mix64(ub + 0x632BE59BD9B4E019ull) ^ (uc << 1)) | 1ull;
}

uint64_t LLRRegrafter::hash2(int32_t a, int32_t b) {
    const uint64_t ua = (uint32_t) a, ub = (uint32_t) b;
    return mix64(ua * 0xBF58476D1CE4E5B9ull ^ (ub + 0x94D049BB133111EBull)) | 1ull;
}

void LLRRegrafter::bank_record(std::vector<BankEntry>& tab, uint64_t key, int32_t target) {
    if (target < 0) return;
    size_t idx = key & kBankMask;
    for (int probe = 0; probe < 8; ++probe) {
        BankEntry& e = tab[(idx + (size_t) probe) & kBankMask];
        if (e.key == 0 || e.key == key) {
            if (e.key == 0) {
                e.key = key;
                e.top1 = target;
                e.hits1 = 1;
                e.top2 = -1;
                e.hits2 = 0;
                return;
            }
            if (e.top1 == target) {
                if (e.hits1 < 65000) ++e.hits1;
            } else if (e.top2 == target) {
                if (e.hits2 < 65000) ++e.hits2;
                if (e.hits2 > e.hits1) {
                    std::swap(e.top1, e.top2);
                    std::swap(e.hits1, e.hits2);
                }
            } else if (e.hits2 == 0 || e.hits2 <= 1) {
                e.top2 = target;
                e.hits2 = 1;
            } else {
                // Decay runner-up slightly on third distinct target
                e.hits2 = (uint16_t) (e.hits2 - 1);
            }
            return;
        }
    }
    // Overwrite home slot on heavy collision (LRU-like recency preference)
    BankEntry& e = tab[idx];
    e.key = key;
    e.top1 = target;
    e.hits1 = 1;
    e.top2 = -1;
    e.hits2 = 0;
}

const LLRRegrafter::BankEntry* LLRRegrafter::bank_find(const std::vector<BankEntry>& tab, uint64_t key) const {
    const size_t idx = key & kBankMask;
    for (int probe = 0; probe < 8; ++probe) {
        const BankEntry& e = tab[(idx + (size_t) probe) & kBankMask];
        if (e.key == key) return &e;
        if (e.key == 0) return nullptr;
    }
    return nullptr;
}

void LLRRegrafter::begin_request(const int32_t* prompt_tokens, size_t n) {
    del_len_ = ins_len_ = sub_len_ = 0;
    spine_anchor_ = -1;
    last_graft_kind_ = 0;
    last_graft_start_ = 0;
    // Append prompt into persistent Tier-2 corpus index (guard capacity by resetting only if nearly full)
    if (prompt_tokens != nullptr && n > 0) {
        if (corpus_sfx_.size() + n + 4096 > (1u << 18)) corpus_sfx_.reset();
        corpus_sfx_.append(prompt_tokens, n);
        corpus_prev_[0] = n >= 2 ? prompt_tokens[n - 2] : -1;
        corpus_prev_[1] = prompt_tokens[n - 1];
    }
}

void LLRRegrafter::on_commit_token(int32_t tok) {
    if (corpus_sfx_.size() + 64 > (1u << 18)) corpus_sfx_.reset();
    corpus_sfx_.append(tok);
    corpus_prev_[0] = corpus_prev_[1];
    corpus_prev_[1] = tok;
}

void LLRRegrafter::observe_window(const int32_t* window, const int32_t* outv, int T, int accepted, int e0,
                                  int32_t prev2, int32_t prev1) {
    if (T <= 0 || window == nullptr || outv == nullptr) return;

    // 1. Harvest ALL T verify rows (accepted AND rejected!) into 3-gram & 2-gram Target Transition Bank
    // Row i predicts outv[i] conditioned on (ctx2, ctx1, window[i])
    int32_t c2 = prev2;
    int32_t c1 = prev1;
    for (int i = 0; i < T; ++i) {
        const int32_t cur = window[i];
        const int32_t tgt = outv[i];
        if (i >= e0 && tgt >= 0 && cur >= 0) {
            if (c1 >= 0) {
                bank_record(bi_bank_, hash2(c1, cur), tgt);
                if (c2 >= 0) bank_record(tri_bank_, hash3(c2, c1, cur), tgt);
            }
        }
        c2 = c1;
        c1 = cur;
    }

    // 2. Salvage 3-Way Counterfactual Spines (Del / Ins / Sub) when rejection happened inside verify window
    del_len_ = ins_len_ = sub_len_ = 0;
    spine_anchor_ = -1;
    if (e0 == 0 && accepted < T - 1) {
        const int32_t y_star = outv[accepted];
        spine_anchor_ = y_star;

        // (a) Deletion alignment: window[accepted + 1] was spurious, and Target jumped straight to window[accepted + 2]!
        if (accepted + 2 < T && y_star == window[accepted + 2]) {
            for (int j = accepted + 2; j < T && del_len_ < kMaxSpine; ++j) {
                if (outv[j] < 0) break;
                del_spine_[(size_t) del_len_++] = outv[j];
            }
        }

        // (b) Insertion alignment: Target inserted y_star right before window[accepted + 1].
        if (accepted + 1 < T && window[accepted + 1] >= 0) {
            ins_spine_[(size_t) ins_len_++] = window[accepted + 1];
            for (int j = accepted + 1; j < T && ins_len_ < kMaxSpine; ++j) {
                if (outv[j] < 0) break;
                ins_spine_[(size_t) ins_len_++] = outv[j];
            }
        }

        // (c) Substitution alignment: y_star replaced window[accepted + 1]; continuation is outv[accepted + 1 .. T-1].
        for (int j = accepted + 1; j < T && sub_len_ < kMaxSpine; ++j) {
            if (outv[j] < 0) break;
            sub_spine_[(size_t) sub_len_++] = outv[j];
        }
    }
}

bool LLRRegrafter::bank_confirms(int32_t ctx2, int32_t ctx1, int32_t cur, int32_t cand) const {
    if (cur < 0 || cand < 0) return false;
    if (ctx2 >= 0 && ctx1 >= 0) {
        if (const BankEntry* e = bank_find(tri_bank_, hash3(ctx2, ctx1, cur))) {
            if (e->top1 == cand && e->hits1 >= 1) return true;
        }
    }
    if (ctx1 >= 0) {
        if (const BankEntry* e = bank_find(bi_bank_, hash2(ctx1, cur))) {
            if (e->top1 == cand && e->hits1 >= 2 && e->hits1 >= 2 * e->hits2) return true;
        }
    }
    return false;
}

bool LLRRegrafter::bank_predict(int32_t ctx2, int32_t ctx1, int32_t cur, int32_t& out_tok, float& out_conf) const {
    if (cur < 0) return false;
    if (ctx2 >= 0 && ctx1 >= 0) {
        if (const BankEntry* e = bank_find(tri_bank_, hash3(ctx2, ctx1, cur))) {
            if (e->hits1 >= 2 && e->hits1 >= 2 * e->hits2) {
                out_tok = e->top1;
                const double total = (double) e->hits1 + (double) e->hits2;
                out_conf = (float) std::min(0.92, (double) e->hits1 / (total + 0.5));
                return true;
            }
        }
    }
    if (ctx1 >= 0) {
        if (const BankEntry* e = bank_find(bi_bank_, hash2(ctx1, cur))) {
            if (e->hits1 >= 4 && e->hits1 >= 3 * e->hits2) {
                out_tok = e->top1;
                const double total = (double) e->hits1 + (double) e->hits2;
                out_conf = (float) std::min(0.86, (double) e->hits1 / (total + 1.0));
                return true;
            }
        }
    }
    return false;
}

int LLRRegrafter::propose_two_tier(const SuffixDrafter* session_sfx, const int32_t* extra, size_t extra_n,
                                   int max_k, int32_t* out, int& best_match) const {
    best_match = 0;
    if (max_k <= 0) return 0;
    int32_t tmp1[DraftPolicy::kMaxT] = {};
    int32_t tmp2[DraftPolicy::kMaxT] = {};
    int m1 = 0, k1 = 0;
    int m2 = 0, k2 = 0;
    const int cap = std::min(max_k, DraftPolicy::kMaxT - 1);

    if (session_sfx != nullptr) {
        k1 = session_sfx->propose_after(extra, extra_n, cap, tmp1, &m1);
    }
    if (corpus_sfx_.size() >= 4) {
        k2 = corpus_sfx_.propose_after(extra, extra_n, cap, tmp2, &m2);
    }

    // Prefer Tier-1 session match on ties or when >= Tier-2; use Tier-2 persistent corpus when strictly longer (and >= 4)
    if (k1 > 0 && (k2 == 0 || m1 >= m2 || m2 < 4)) {
        std::memcpy(out, tmp1, (size_t) k1 * sizeof(int32_t));
        best_match = m1;
        return k1;
    }
    if (k2 > 0 && m2 >= 4) {
        std::memcpy(out, tmp2, (size_t) k2 * sizeof(int32_t));
        best_match = m2;
        return k2;
    }
    return 0;
}

double LLRRegrafter::expected_tokens_from_probs(const float* p, int k) {
    double e = 1.0, run = 1.0;
    for (int i = 0; i < k; ++i) {
        run *= std::clamp((double) p[i], 0.0, 1.0);
        e += run;
    }
    return e;
}

LLRRegrafter::FastPathDecision LLRRegrafter::try_zero_draft_fast_path(
    const SuffixDrafter* session_sfx,
    const int32_t* committed, size_t n_committed,
    int32_t tail_prev2, int32_t tail_prev1,
    int max_t, const DraftPolicy& policy,
    int32_t* out_drafts) {
    FastPathDecision dec;
    if (max_t < 4 || committed == nullptr || n_committed == 0 || out_drafts == nullptr) return dec;

    const int max_k = std::min(max_t - 1, DraftPolicy::kMaxT - 1);
    int match_len = 0;
    const int k = propose_two_tier(session_sfx, committed, n_committed, max_k, out_drafts, match_len);
    if (k < 4) return dec;

    // Context immediately before out_drafts[0]: last 3 tokens of (tail_prev2, tail_prev1, committed[0..n_committed-1])
    int32_t ctx2 = tail_prev2, ctx1 = tail_prev1, cur = committed[n_committed - 1];
    if (n_committed >= 3) {
        ctx2 = committed[n_committed - 3];
        ctx1 = committed[n_committed - 2];
    } else if (n_committed == 2) {
        ctx2 = tail_prev1;
        ctx1 = committed[0];
    }

    const bool confirmed = bank_confirms(ctx2, ctx1, cur, out_drafts[0]);
    if (confirmed) ++stats_.bank_confirms;

    const double q = policy.lookup_rate(match_len);
    // Route C v2 Zero-Regression Adaptive Precision Guard:
    // On strong native drafters (DFlash2/MTP at 75-93% acc), NEVER hijack with short 3-5-gram
    // suffix matches; only bypass GPU drafting on high-precision verbatim spans (match_len >= 8,
    // or match_len >= 6 confirmed by 3-gram Target Bank) AND while Fast-Path EMA >= native EMA!
    const bool ema_ok = (fp_rounds_ < 3) || (ema_fp_acc_ >= ema_draft_acc_ * 0.94);
    const bool strong_long = (match_len >= 8 && k >= 6 && q >= 0.85);
    const bool dual_ok = (match_len >= 6 && k >= 5 && confirmed && q >= 0.80);
    if (!ema_ok || (!strong_long && !dual_ok)) return dec;

    // Price window size strictly using Basalt's measured DraftPolicy cost curve
    const double eff_q = confirmed ? std::min(0.98, std::max(q, 0.90)) : q;
    double e = 1.0, run = 1.0, best_rate = 1.0 / policy.cost_ms(1);
    int best_t = 1;
    for (int d = 1; d <= k; ++d) {
        run *= eff_q;
        e += run;
        const double rate = e / policy.cost_ms(d + 1);
        if (rate > best_rate) {
            best_rate = rate;
            best_t = d + 1;
        }
    }
    if (best_t < 4) return dec;

    dec.trigger = true;
    dec.t = std::min(best_t, max_t);
    dec.match_len = match_len;
    dec.dual_confirmed = confirmed;
    ++stats_.fast_path_hits;
    ++stats_.fast_path_saved_mtp;
    return dec;
}

void LLRRegrafter::enhance_window(
    const SuffixDrafter* session_sfx,
    int32_t tail_prev2, int32_t tail_prev1, int32_t cur_tok,
    int max_t, const DraftPolicy& policy,
    int32_t* drafts_buf, float* dprob_buf, int n_draft_avail,
    int32_t* sbuf, int& T, bool& from_sfx, int& sfx_match) {
    last_graft_kind_ = 0;
    last_graft_start_ = 0;
    if (max_t < 2 || drafts_buf == nullptr || dprob_buf == nullptr || sbuf == nullptr) return;
    const int cap_k = std::min(max_t - 1, DraftPolicy::kMaxT - 1);

    // -------------------------------------------------------------------------
    // Step 1: Long or Bank-Confirmed Suffix Override (fixes qfn_decode deadlock
    // where upstream required `sbuf[0] == drafts[0]` even on long verbatim spans)
    // -------------------------------------------------------------------------
    if (!from_sfx && (session_sfx != nullptr || corpus_sfx_.size() >= 6)) {
        int m_sfx = 0;
        const int k_sfx = propose_two_tier(session_sfx, nullptr, 0, cap_k, sbuf, m_sfx);
        if (k_sfx >= 4) {
            const bool bank_ok = bank_confirms(tail_prev2, tail_prev1, cur_tok, sbuf[0]);
            if (bank_ok) ++stats_.bank_confirms;
            const bool agreed_first = (n_draft_avail > 0 && sbuf[0] == drafts_buf[0]);
            // Route C v2: Never displace a high-confidence native DFlash2/MTP window unless
            // we have a long verbatim match (e.g. Tier-2 cross-turn code edit, m_sfx >= 6)
            const bool allow_override = (agreed_first && m_sfx >= 5) ||
                                        (m_sfx >= 8 && (n_draft_avail == 0 || dprob_buf[0] < 0.80f)) ||
                                        (m_sfx >= 6 && bank_ok && (n_draft_avail == 0 || dprob_buf[0] < 0.72f));
            if (allow_override) {
                const double base_e = expected_tokens_from_probs(dprob_buf, std::max(0, T - 1));
                const double base_rate = base_e / policy.cost_ms(std::clamp(T, 1, max_t));
                const double q = bank_ok ? std::min(0.97, std::max(policy.lookup_rate(m_sfx), 0.90))
                                         : policy.lookup_rate(m_sfx);
                double e = 1.0, run = 1.0, best_r = 0.0;
                int best_t = 0;
                for (int d = 1; d <= k_sfx; ++d) {
                    run *= q;
                    e += run;
                    const double r = e / policy.cost_ms(d + 1);
                    if (r > best_r) { best_r = r; best_t = d + 1; }
                }
                if (best_t >= 4 && best_r > base_rate * 1.06) {
                    T = std::min(best_t, max_t);
                    from_sfx = true;
                    sfx_match = m_sfx;
                    if (!agreed_first) ++stats_.suffix_overrides;
                    return;
                }
            }
        }
    }

    if (from_sfx) return;

    // Working copy of draft chain & probabilities for clean cost-gated fusion
    int cur_k = std::clamp(T - 1, 0, cap_k);
    // Boost confidence on positions confirmed by the 3-gram Target Bank
    {
        int32_t c2 = tail_prev2, c1 = tail_prev1, c0 = cur_tok;
        for (int i = 0; i < cur_k; ++i) {
            if (bank_confirms(c2, c1, c0, drafts_buf[i])) {
                dprob_buf[i] = std::max(dprob_buf[i], 0.90f);
                ++stats_.bank_confirms;
            }
            c2 = c1; c1 = c0; c0 = drafts_buf[i];
        }
    }

    // -------------------------------------------------------------------------
    // Step 2: Counterfactual Spine Salvage & 3-Way Regrafting (Del / Ins / Sub)
    // -------------------------------------------------------------------------
    if (spine_anchor_ == cur_tok && cur_tok >= 0) {
        struct SpineCand { const int32_t* tok; int len; int kind; float conf; };
        const SpineCand cands[3] = {
            {del_spine_.data(), del_len_, 1, (float) std::clamp(ema_del_, 0.55, 0.92)},
            {ins_spine_.data(), ins_len_, 2, 0.72f},
            {sub_spine_.data(), sub_len_, 3, 0.70f},
        };

        // 2A. Exact Del override ONLY when native drafter is genuinely low-confidence after a deletion bounce
        if (del_len_ >= 3 && (cur_k == 0 || dprob_buf[0] < 0.42f)) {
            const double base_rate = expected_tokens_from_probs(dprob_buf, cur_k) / policy.cost_ms(cur_k + 1);
            const float p_del = (float) std::clamp(ema_del_, 0.60, 0.90);
            double e = 1.0, run = 1.0, best_r = base_rate;
            int best_k = 0;
            const int lim = std::min(del_len_, cap_k);
            for (int d = 1; d <= lim; ++d) {
                run *= p_del;
                e += run;
                const double r = e / policy.cost_ms(d + 1);
                if (r > best_r * 1.06) { best_r = r; best_k = d; }
            }
            if (best_k >= 2) {
                for (int i = 0; i < best_k; ++i) {
                    drafts_buf[i] = del_spine_[(size_t) i];
                    dprob_buf[i] = p_del;
                }
                cur_k = best_k;
                T = cur_k + 1;
                last_graft_kind_ = 1;
                last_graft_start_ = 0;
                ++stats_.spine_grafts;
                ++stats_.spine_del;
            }
        }

        // 2B. Agreement-Gated Counterfactual Spine Tail Regrafting:
        // Only extend when prefix agrees completely AND expected tokens/ms improves by >= 4%
        if (last_graft_kind_ == 0 && cur_k >= 2 && cur_k < cap_k) {
            for (const auto& sc : cands) {
                if (sc.len <= cur_k) continue;
                int match_cnt = 0;
                while (match_cnt < cur_k && match_cnt < sc.len && drafts_buf[match_cnt] == sc.tok[match_cnt]) {
                    ++match_cnt;
                }
                if (match_cnt == cur_k) {
                    double best_r = expected_tokens_from_probs(dprob_buf, cur_k) / policy.cost_ms(cur_k + 1);
                    int best_k = cur_k;
                    const int lim = std::min(sc.len, cap_k);
                    float tmp_p[DraftPolicy::kMaxT];
                    for (int i = 0; i < cur_k; ++i) tmp_p[i] = dprob_buf[i];
                    for (int d = cur_k + 1; d <= lim; ++d) {
                        tmp_p[d - 1] = sc.conf;
                        const double r = expected_tokens_from_probs(tmp_p, d) / policy.cost_ms(d + 1);
                        if (r > best_r * 1.04) {
                            best_r = r;
                            best_k = d;
                        }
                    }
                    if (best_k > cur_k) {
                        for (int i = cur_k; i < best_k; ++i) {
                            drafts_buf[i] = sc.tok[i];
                            dprob_buf[i] = sc.conf;
                        }
                        last_graft_kind_ = sc.kind;
                        last_graft_start_ = cur_k;
                        cur_k = best_k;
                        T = cur_k + 1;
                        ++stats_.spine_grafts;
                        if (sc.kind == 1) ++stats_.spine_del;
                        else if (sc.kind == 2) ++stats_.spine_ins;
                        else ++stats_.spine_sub;
                        break;
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Step 3: Route C v2 Strict Hybrid MTP -> Two-Tier Suffix Tail Stitching
    // Only stitch onto high-joint-prob prefixes with strong verbatim matches (tail_match >= 6)
    // so single-turn prompts pay ZERO window-bloat penalty!
    // -------------------------------------------------------------------------
    if (cur_k >= 3 && cur_k < cap_k && (session_sfx != nullptr || corpus_sfx_.size() >= 6)) {
        double joint = 1.0;
        for (int i = 0; i < cur_k; ++i) joint *= std::clamp((double) dprob_buf[i], 0.0, 1.0);
        if (joint >= 0.72) {
            int32_t ext_buf[DraftPolicy::kMaxT] = {};
            int tail_match = 0;
            const int ext = propose_two_tier(session_sfx, drafts_buf, (size_t) cur_k, cap_k - cur_k, ext_buf, tail_match);
            if (ext >= 2 && tail_match >= 6) {
                const int32_t e_c2 = drafts_buf[cur_k - 3];
                const int32_t e_c1 = drafts_buf[cur_k - 2];
                const int32_t e_c0 = drafts_buf[cur_k - 1];
                const bool bank_ok = bank_confirms(e_c2, e_c1, e_c0, ext_buf[0]);
                const float q = (float) (bank_ok ? std::min(0.97, std::max(policy.lookup_rate(tail_match), 0.90))
                                                 : policy.lookup_rate(tail_match));
                double best_r = expected_tokens_from_probs(dprob_buf, cur_k) / policy.cost_ms(cur_k + 1);
                int best_k = cur_k;
                float tmp_p[DraftPolicy::kMaxT];
                for (int i = 0; i < cur_k; ++i) tmp_p[i] = dprob_buf[i];
                for (int j = 0; j < ext && cur_k + j + 1 <= cap_k; ++j) {
                    tmp_p[cur_k + j] = q;
                    const int cand_k = cur_k + j + 1;
                    const double r = expected_tokens_from_probs(tmp_p, cand_k) / policy.cost_ms(cand_k + 1);
                    if (r > best_r * 1.03) {
                        best_r = r;
                        best_k = cand_k;
                    }
                }
                if (best_k > cur_k) {
                    for (int j = 0; j < best_k - cur_k; ++j) {
                        drafts_buf[cur_k + j] = ext_buf[j];
                        dprob_buf[cur_k + j] = q;
                    }
                    ++stats_.hybrid_ext_windows;
                    stats_.hybrid_ext_tokens += (best_k - cur_k);
                    cur_k = best_k;
                    T = cur_k + 1;
                }
            }
        }
    }
}

void LLRRegrafter::observe_outcome(bool was_fast_path, int T, int accepted) {
    if (T > 1) {
        const double rate = std::clamp((double) accepted / (double) (T - 1), 0.0, 1.0);
        if (was_fast_path) {
            stats_.fast_path_offered += (T - 1);
            stats_.fast_path_accepted += accepted;
            ema_fp_acc_ = (fp_rounds_ == 0) ? rate : (0.80 * ema_fp_acc_ + 0.20 * rate);
            ++fp_rounds_;
        } else {
            ema_draft_acc_ = 0.92 * ema_draft_acc_ + 0.08 * rate;
        }
    }
    if (last_graft_kind_ == 1 && T > 1 && last_graft_start_ < T - 1) {
        const double hit = (accepted > last_graft_start_) ? 1.0 : 0.0;
        ema_del_ = 0.85 * ema_del_ + 0.15 * hit;
    }
    last_graft_kind_ = 0;
    last_graft_start_ = 0;
}

void LLRRegrafter::observe_window_topk(const int32_t* window, const int32_t* top_ids, int top_k,
                                       int T, int e0, int32_t prev2, int32_t prev1) {
    if (window == nullptr || top_ids == nullptr || top_k <= 1 || T <= 0) return;
    const int lim_k = std::min(top_k, 4);
    int32_t c2 = prev2;
    int32_t c1 = prev1;
    for (int i = 0; i < T; ++i) {
        const int32_t cur = window[i];
        if (i >= e0 && cur >= 0 && c1 >= 0) {
            const int32_t* row = top_ids + (size_t) i * (size_t) top_k;
            // Record top-1 twice and runner-ups once so top-1 stays dominant while enriching top-2 memory
            for (int r = 0; r < lim_k; ++r) {
                const int32_t cand = row[r];
                if (cand < 0) continue;
                bank_record(bi_bank_, hash2(c1, cur), cand);
                if (c2 >= 0) bank_record(tri_bank_, hash3(c2, c1, cur), cand);
                if (r == 0) {
                    bank_record(bi_bank_, hash2(c1, cur), cand);
                    if (c2 >= 0) bank_record(tri_bank_, hash3(c2, c1, cur), cand);
                }
                ++stats_.top_k_bank_updates;
            }
        }
        c2 = c1;
        c1 = cur;
    }
}

size_t LLRRegrafter::load_corpus_file(const char* path) {
    if (path == nullptr || path[0] == '\0') return 0;
    std::ifstream ifs(path);
    if (!ifs.is_open()) return 0;
    size_t loaded = 0;
    std::string line;
    std::vector<int32_t> seq;
    while (std::getline(ifs, line)) {
        seq.clear();
        std::istringstream iss(line);
        int32_t tok = 0;
        while (iss >> tok) {
            if (tok >= 0) seq.push_back(tok);
        }
        if (seq.size() >= 4) {
            if (corpus_sfx_.size() + seq.size() + 4096 > (1u << 18)) break;
            corpus_sfx_.append(seq.data(), seq.size());
            loaded += seq.size();
        }
    }
    stats_.corpus_prewarm_tokens += (int64_t) loaded;
    return loaded;
}

int LLRRegrafter::preview_lookahead_tokens(const SuffixDrafter* session_sfx, const int32_t* window, int T,
                                           int max_n, int32_t* out_preview) {
    if (window == nullptr || T <= 0 || max_n <= 0 || out_preview == nullptr) return 0;
    int match_len = 0;
    const int k = propose_two_tier(session_sfx, window, (size_t) T, max_n, out_preview, match_len);
    if (k > 0 && match_len >= 4) {
        ++stats_.prefetch_hints;
        return k;
    }
    return 0;
}

}  // namespace basalt::spec
