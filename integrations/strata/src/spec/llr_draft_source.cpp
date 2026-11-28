// src/spec/llr_draft_source.cpp - see include/strata/spec/llr_draft_source.hpp.
#include "strata/spec/llr_draft_source.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

namespace strata::spec {

namespace {

inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

int sanitize_proposal(int32_t* out, int k) {
    for (int i = 0; i < k; ++i) {
        if (out[i] < 0) return i;   // stop cleanly at cross-turn boundary sentinel (-1)
    }
    return k;
}

}  // namespace

LLRDraftSource::LLRDraftSource(size_t corpus_capacity)
    : corpus_capacity_(std::max<size_t>(corpus_capacity, 4096)),
      corpus_(3, 64, std::max<size_t>(corpus_capacity, 4096)),
      tri_bank_(kBankCap),
      bi_bank_(kBankCap) {}

uint64_t LLRDraftSource::hash3(int32_t a, int32_t b, int32_t c) {
    const uint64_t ua = (uint32_t) a, ub = (uint32_t) b, uc = (uint32_t) c;
    return mix64(ua * 0x9E3779B97F4A7C15ull ^ mix64(ub + 0x632BE59BD9B4E019ull) ^ (uc << 1)) | 1ull;
}

uint64_t LLRDraftSource::hash2(int32_t a, int32_t b) {
    const uint64_t ua = (uint32_t) a, ub = (uint32_t) b;
    return mix64(ua * 0xBF58476D1CE4E5B9ull ^ (ub + 0x94D049BB133111EBull)) | 1ull;
}

void LLRDraftSource::bank_record(std::vector<BankEntry>& tab, uint64_t key, int32_t target) {
    if (target < 0) return;
    const size_t idx = key & kBankMask;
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
            } else if (e.hits2 <= 1) {
                e.top2 = target;
                e.hits2 = 1;
            } else {
                e.hits2 = (uint16_t) (e.hits2 - 1);
            }
            return;
        }
    }
    BankEntry& e = tab[idx];
    e.key = key;
    e.top1 = target;
    e.hits1 = 1;
    e.top2 = -1;
    e.hits2 = 0;
}

const LLRDraftSource::BankEntry* LLRDraftSource::bank_find(const std::vector<BankEntry>& tab, uint64_t key) const {
    const size_t idx = key & kBankMask;
    for (int probe = 0; probe < 8; ++probe) {
        const BankEntry& e = tab[(idx + (size_t) probe) & kBankMask];
        if (e.key == key) return &e;
        if (e.key == 0) return nullptr;
    }
    return nullptr;
}

void LLRDraftSource::reset() {
    del_len_ = ins_len_ = sub_len_ = 0;
    spine_anchor_ = -1;
    prev2_ = -1;
    prev1_ = -1;
    // Insert a boundary sentinel between turns so persistent corpus matches never bleed across unrelated turns.
    if (corpus_.size() > 0 && corpus_.history().back() != kBoundaryToken) {
        if (corpus_.size() + 64 >= corpus_capacity_) corpus_.reset();
        else corpus_.append(kBoundaryToken);
    }
}

void LLRDraftSource::append(const int32_t* tokens, size_t n) {
    if (tokens == nullptr || n == 0) return;
    if (corpus_.size() + n + 64 >= corpus_capacity_) {
        corpus_.reset();
    }
    const size_t take = std::min(n, corpus_capacity_ > 64 ? corpus_capacity_ - 64 : n);
    const size_t offset = n - take;
    corpus_.append(tokens + offset, take);
    if (n >= 2) {
        prev2_ = tokens[n - 2];
        prev1_ = tokens[n - 1];
    } else {
        prev2_ = prev1_;
        prev1_ = tokens[0];
    }
}

void LLRDraftSource::observe_window(const int32_t* window, const int32_t* outv, int T, int accepted) {
    if (T <= 0 || window == nullptr || outv == nullptr) return;
    ++stats_.windows_observed;

    // 1. Harvest ALL T verify rows (both accepted 0..accepted AND rejected accepted+1..T-1) into Target Bank.
    // Note: observe_window is called before the window's newly emitted outputs are appended, while prev2_/prev1_
    // hold the two committed tokens immediately preceding window[0] (or -1 at start of turn).
    int32_t c2 = prev2_;
    int32_t c1 = prev1_;
    if (c1 == window[0]) {
        // When window[0] was already appended as the previous round's final bonus token, shift back by one.
        c1 = prev2_;
        c2 = -1;
        const auto& h = corpus_.history();
        if (h.size() >= 3 && h[h.size() - 1] == window[0]) {
            c1 = h[h.size() - 2];
            c2 = h[h.size() - 3];
        }
    }
    for (int i = 0; i < T; ++i) {
        const int32_t cur = window[i];
        const int32_t tgt = outv[i];
        if (cur >= 0 && tgt >= 0) {
            if (c1 >= 0) {
                bank_record(bi_bank_, hash2(c1, cur), tgt);
                if (c2 >= 0) bank_record(tri_bank_, hash3(c2, c1, cur), tgt);
            }
        }
        c2 = c1;
        c1 = cur;
    }

    // 2. Salvage 3-Way Counterfactual Spines (Del / Ins / Sub) on rejection.
    del_len_ = ins_len_ = sub_len_ = 0;
    spine_anchor_ = -1;
    if (accepted >= 0 && accepted < T - 1) {
        const int32_t y_star = outv[accepted];
        if (y_star < 0) return;
        spine_anchor_ = y_star;

        // (a) Deletion alignment: target skipped spurious draft window[accepted+1] and jumped to window[accepted+2].
        if (accepted + 2 < T && y_star == window[accepted + 2]) {
            for (int j = accepted + 2; j < T && del_len_ < kMaxSpine; ++j) {
                if (outv[j] < 0) break;
                del_spine_[(size_t) del_len_++] = outv[j];
            }
        }

        // (b) Insertion alignment: target inserted y_star right before window[accepted+1].
        if (accepted + 1 < T && window[accepted + 1] >= 0) {
            ins_spine_[(size_t) ins_len_++] = window[accepted + 1];
            for (int j = accepted + 1; j < T && ins_len_ < kMaxSpine; ++j) {
                if (outv[j] < 0) break;
                ins_spine_[(size_t) ins_len_++] = outv[j];
            }
        }

        // (c) Substitution alignment: target replaced window[accepted+1] with y_star; continuation is outv[accepted+1..T-1].
        for (int j = accepted + 1; j < T && sub_len_ < kMaxSpine; ++j) {
            if (outv[j] < 0) break;
            sub_spine_[(size_t) sub_len_++] = outv[j];
        }
    }
}

bool LLRDraftSource::bank_predict(int32_t ctx2, int32_t ctx1, int32_t cur, int32_t& out_tok, int& out_match) const {
    if (cur < 0) return false;
    if (ctx2 >= 0 && ctx1 >= 0) {
        if (const BankEntry* e = bank_find(tri_bank_, hash3(ctx2, ctx1, cur))) {
            if (e->hits1 >= 2 && e->hits1 >= 2 * e->hits2) {
                out_tok = e->top1;
                out_match = e->hits1 >= 4 ? 4 : 3;
                return true;
            }
        }
    }
    if (ctx1 >= 0) {
        if (const BankEntry* e = bank_find(bi_bank_, hash2(ctx1, cur))) {
            if (e->hits1 >= 4 && e->hits1 >= 3 * e->hits2) {
                out_tok = e->top1;
                out_match = 3;
                return true;
            }
        }
    }
    return false;
}

bool LLRDraftSource::corpus_ends_with(const int32_t* seq, int n) const {
    if (n <= 0) return true;
    const auto& h = corpus_.history();
    if ((int) h.size() < n) return false;
    const size_t base = h.size() - (size_t) n;
    for (int i = 0; i < n; ++i) {
        if (h[base + (size_t) i] != seq[i]) return false;
    }
    return true;
}

int LLRDraftSource::extend_with_bank(const int32_t* tail, int n_tail, int32_t* out, int cur_k, int max_k) const {
    if (cur_k >= max_k || n_tail < 2) return cur_k;
    int32_t c2 = n_tail >= 3 ? tail[n_tail - 3] : -1;
    int32_t c1 = tail[n_tail - 2];
    int32_t c0 = tail[n_tail - 1];
    for (int i = 0; i < cur_k; ++i) {
        c2 = c1;
        c1 = c0;
        c0 = out[i];
    }
    int k = cur_k;
    while (k < max_k) {
        int32_t nxt = -1;
        int bm = 0;
        if (!bank_predict(c2, c1, c0, nxt, bm)) break;
        out[k++] = nxt;
        c2 = c1;
        c1 = c0;
        c0 = nxt;
    }
    return k;
}

int LLRDraftSource::propose(const int32_t* tail, int n_tail, int n_pending, int max_k, int32_t* out, int* match) {
    *match = 0;
    if (tail == nullptr || out == nullptr || n_tail <= 0 || max_k <= 0) return 0;
    n_pending = std::clamp(n_pending, 0, n_tail);

    int32_t best_buf[64] = {};
    const int cap = std::min(max_k, 64);
    int best_k = 0;
    int best_m = 0;
    int best_kind = 0;   // 1 = corpus, 2 = del, 3 = ins, 4 = sub, 5 = bank

    // Candidate 1: Persistent Tier-2 Cross-Turn / Codebase Corpus Suffix Match
    if (corpus_.size() >= 4) {
        int32_t tmp[64] = {};
        const int n_committed = n_tail - n_pending;
        int k = 0;
        if (n_committed > 0 && corpus_ends_with(tail, n_committed)) {
            k = corpus_.propose_after(tail + n_committed, n_pending, cap, tmp);
        } else {
            // Standalone query (e.g. pre-warmed repo corpus before turn context matched): isolate with sentinel -1.
            int32_t query[65];
            const int take = std::min(n_tail, 64);
            query[0] = kBoundaryToken;
            std::memcpy(query + 1, tail + (n_tail - take), (size_t) take * sizeof(int32_t));
            k = corpus_.propose_after(query, take + 1, cap, tmp);
        }
        k = sanitize_proposal(tmp, k);
        const int m = k > 0 ? corpus_.last_match() : 0;
        if (k > 0 && m > best_m) {
            std::memcpy(best_buf, tmp, (size_t) k * sizeof(int32_t));
            best_k = k;
            best_m = m;
            best_kind = 1;
        }
    }

    // Candidate 2: 3-Way Counterfactual Spine Salvage (Del / Ins / Sub)
    // Check if the committed token immediately before MTP's pending drafts is `spine_anchor_` AND
    // MTP's pending drafts match a prefix of any salvaged counterfactual spine (re-synchronization proof!).
    const int anchor_idx = n_tail - n_pending - 1;
    if (spine_anchor_ >= 0 && anchor_idx >= 0 && tail[anchor_idx] == spine_anchor_) {
        const int32_t* pending = tail + (n_tail - n_pending);
        auto try_spine = [&](const std::array<int32_t, kMaxSpine>& sp, int sp_len, int kind, int base_bonus) {
            if (sp_len <= n_pending) return;
            for (int i = 0; i < n_pending; ++i) {
                if (pending[i] != sp[(size_t) i]) return;
            }
            // Require either exact deletion alignment (kind == 2) or MTP prefix confirmation (n_pending >= 1)
            // so we never pollute DraftPolicy with unconfirmed speculative guesses.
            if (kind != 2 && n_pending == 0) return;
            const int rem = std::min(cap, sp_len - n_pending);
            const int m = std::min(8, 3 + n_pending + base_bonus);
            if (rem > 0 && m > best_m) {
                std::memcpy(best_buf, sp.data() + n_pending, (size_t) rem * sizeof(int32_t));
                best_k = rem;
                best_m = m;
                best_kind = kind;
            }
        };
        try_spine(del_spine_, del_len_, 2, 2);
        try_spine(ins_spine_, ins_len_, 3, 1);
        try_spine(sub_spine_, sub_len_, 4, 1);
    }

    // Candidate 3: Online 3-Gram / 2-Gram Target Transition Bank Rollout
    if (n_tail >= 2) {
        int32_t tmp[64] = {};
        int32_t c2 = n_tail >= 3 ? tail[n_tail - 3] : -1;
        int32_t c1 = tail[n_tail - 2];
        int32_t c0 = tail[n_tail - 1];
        int k = 0;
        int first_m = 0;
        while (k < cap) {
            int32_t nxt = -1;
            int bm = 0;
            if (!bank_predict(c2, c1, c0, nxt, bm)) break;
            if (k == 0) first_m = bm;
            tmp[k++] = nxt;
            c2 = c1;
            c1 = c0;
            c0 = nxt;
        }
        if (k > 0 && first_m > best_m) {
            std::memcpy(best_buf, tmp, (size_t) k * sizeof(int32_t));
            best_k = k;
            best_m = first_m;
            best_kind = 5;
        }
    }

    if (best_k <= 0) return 0;

    // Optional lossless tail stitching: if a corpus/spine proposal is shorter than cap, extend via high-precision Bank.
    if (best_kind != 5 && best_k < cap) {
        const int ext_k = extend_with_bank(tail, n_tail, best_buf, best_k, cap);
        if (ext_k > best_k) {
            stats_.bank_extensions += (ext_k - best_k);
            best_k = ext_k;
        }
    }

    std::memcpy(out, best_buf, (size_t) best_k * sizeof(int32_t));
    *match = best_m;
    ++stats_.proposals;
    if (best_kind == 1) ++stats_.corpus_hits;
    else if (best_kind == 2) { ++stats_.spine_hits; ++stats_.spine_del_hits; }
    else if (best_kind == 3) { ++stats_.spine_hits; ++stats_.spine_ins_hits; }
    else if (best_kind == 4) { ++stats_.spine_hits; ++stats_.spine_sub_hits; }
    else if (best_kind == 5) ++stats_.bank_hits;
    return best_k;
}

size_t LLRDraftSource::load_corpus_file(const char* path) {
    if (path == nullptr || path[0] == '\0') return 0;
    std::ifstream f(path);
    if (!f.is_open()) return 0;
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    for (char& c : text) {
        if (c == ',' || c == '\t' || c == '\r' || c == '\n') c = ' ';
    }
    std::istringstream in(text);
    std::vector<int32_t> ids;
    ids.reserve(text.size() / 4 + 16);
    for (int32_t tok; in >> tok;) {
        if (tok >= 0) ids.push_back(tok);
    }
    if (ids.empty()) return 0;
    const size_t max_keep = corpus_capacity_ > 128 ? corpus_capacity_ - 128 : ids.size();
    const size_t n = std::min(ids.size(), max_keep);
    corpus_.append(ids.data(), n);
    corpus_.append(kBoundaryToken);
    stats_.corpus_prewarm_tokens += (int64_t) n;
    return n;
}

bool register_llr_draft_source_from_env() {
    const char* env = std::getenv("STRATA_LLR");
    if (env == nullptr || env[0] != '1') return false;
    auto& sources = extra_draft_sources();
    for (const auto& s : sources) {
        if (s && std::strcmp(s->name(), "llr-regrafter") == 0) return true;
    }
    auto src = std::make_unique<LLRDraftSource>();
    if (const char* corpus = std::getenv("STRATA_LLR_CORPUS_FILE")) {
        if (corpus[0] != '\0') src->load_corpus_file(corpus);
    }
    sources.push_back(std::move(src));
    return true;
}

}  // namespace strata::spec
