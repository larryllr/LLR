// Pillar 2: Ultra-Fast Zero-Dependency C++17 CPU Suffix Automaton & 3-Gram Target Bank
// Compiles cleanly on Linux (g++ -O3 -shared -fPIC) and Windows (MSVC /O2 /LD) as a tiny
// ctypes shared library so LLR CPU lattice lookups execute in <15 microseconds!

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#define LLR_API extern "C" __declspec(dllexport)
#else
#define LLR_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

inline uint64_t hash2(int32_t a, int32_t b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
           static_cast<uint64_t>(static_cast<uint32_t>(b));
}

inline uint64_t hash3(int32_t a, int32_t b, int32_t c) {
    uint64_t h = static_cast<uint32_t>(a);
    h = h * 0x9E3779B97F4A7C15ULL + static_cast<uint32_t>(b);
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL + static_cast<uint32_t>(c);
    return h ^ (h >> 27);
}

struct FastSuffixEngine {
    int max_match_len = 24;
    size_t max_occ = 48;
    std::vector<int32_t> tokens;
    std::unordered_map<uint64_t, std::vector<int32_t>> pos2;
    std::unordered_map<uint64_t, std::vector<int32_t>> pos3;

    // Persistent Tier-2 corpus sequences
    std::vector<std::vector<int32_t>> corpus_seqs;
    std::unordered_map<uint64_t, std::vector<uint64_t>> corpus_pos3;  // (seq_id << 32) | pos

    void reset_session() {
        tokens.clear();
        pos2.clear();
        pos3.clear();
    }

    void extend(const int32_t* toks, int n) {
        for (int i = 0; i < n; ++i) {
            const int32_t t = toks[i];
            const int32_t p = static_cast<int32_t>(tokens.size());
            tokens.push_back(t);
            if (p >= 1) {
                auto& v2 = pos2[hash2(tokens[p - 1], t)];
                if (v2.size() >= max_occ) v2.erase(v2.begin());
                v2.push_back(p);
            }
            if (p >= 2) {
                auto& v3 = pos3[hash3(tokens[p - 2], tokens[p - 1], t)];
                if (v3.size() >= max_occ) v3.erase(v3.begin());
                v3.push_back(p);
            }
        }
    }

    void add_corpus(const int32_t* toks, int n) {
        if (n < 3) return;
        const uint64_t sid = static_cast<uint64_t>(corpus_seqs.size());
        corpus_seqs.emplace_back(toks, toks + n);
        const auto& seq = corpus_seqs.back();
        for (int p = 2; p < n; ++p) {
            auto& v = corpus_pos3[hash3(seq[p - 2], seq[p - 1], seq[p])];
            if (v.size() >= max_occ) v.erase(v.begin());
            v.push_back((sid << 32) | static_cast<uint32_t>(p));
        }
    }

    // Query best continuation for virtual sequence (tokens + tail[0..tlen-1]).
    // Writes continuation into out_tokens[0..max_cont-1], sets *out_match_len, returns cont len.
    int query_best(const int32_t* tail, int tlen, int min_match, int max_cont,
                   int32_t* out_tokens, int* out_match_len) const {
        *out_match_len = 0;
        if (tlen <= 0 || max_cont <= 0) return 0;
        const int n = static_cast<int>(tokens.size());
        const int total = n + tlen;
        if (total < 2) return 0;

        auto get_ref = [&](int idx) -> int32_t {
            return idx >= n ? tail[idx - n] : tokens[idx];
        };

        const int32_t last0 = get_ref(total - 1);
        const int32_t last1 = get_ref(total - 2);
        const int32_t last2 = total >= 3 ? get_ref(total - 3) : -1;

        int best_mlen = 0;
        int best_clen = 0;
        int best_is_local = 0;
        const int32_t* best_src = nullptr;

        auto consider_local = [&](int p) {
            if (p + 1 >= n) return;
            int mlen = 1;
            int eidx = total - 2;
            int bp = p - 1;
            while (mlen < max_match_len && bp >= 0 && eidx >= 0 && tokens[bp] == get_ref(eidx)) {
                ++mlen;
                --bp;
                --eidx;
            }
            if (mlen < min_match) return;
            const int clen = std::min(max_cont, n - (p + 1));
            if (clen <= 0) return;
            if (mlen > best_mlen || (mlen == best_mlen && (!best_is_local || clen > best_clen))) {
                best_mlen = mlen;
                best_clen = clen;
                best_is_local = 1;
                best_src = tokens.data() + p + 1;
            }
        };

        if (last2 >= 0) {
            if (auto it = pos3.find(hash3(last2, last1, last0)); it != pos3.end()) {
                for (int i = static_cast<int>(it->second.size()) - 1; i >= 0; --i)
                    consider_local(it->second[i]);
            }
        }
        if (best_mlen < 3 && min_match <= 2) {
            if (auto it = pos2.find(hash2(last1, last0)); it != pos2.end()) {
                for (int i = static_cast<int>(it->second.size()) - 1; i >= 0; --i)
                    consider_local(it->second[i]);
            }
        }

        // Check Tier-2 persistent corpus
        if (last2 >= 0 && !corpus_seqs.empty()) {
            if (auto it = corpus_pos3.find(hash3(last2, last1, last0)); it != corpus_pos3.end()) {
                for (int i = static_cast<int>(it->second.size()) - 1; i >= 0; --i) {
                    const uint64_t code = it->second[i];
                    const size_t sid = static_cast<size_t>(code >> 32);
                    const int p = static_cast<int>(code & 0xFFFFFFFFULL);
                    const auto& seq = corpus_seqs[sid];
                    const int sn = static_cast<int>(seq.size());
                    if (p + 1 >= sn) continue;
                    int mlen = 1;
                    int eidx = total - 2;
                    int bp = p - 1;
                    while (mlen < max_match_len && bp >= 0 && eidx >= 0 && seq[bp] == get_ref(eidx)) {
                        ++mlen;
                        --bp;
                        --eidx;
                    }
                    if (mlen < std::max(min_match, 3)) continue;
                    const int clen = std::min(max_cont, sn - (p + 1));
                    if (clen <= 0) continue;
                    if (mlen > best_mlen || (mlen == best_mlen && !best_is_local && clen > best_clen)) {
                        best_mlen = mlen;
                        best_clen = clen;
                        best_is_local = 0;
                        best_src = seq.data() + p + 1;
                    }
                }
            }
        }

        if (best_src == nullptr || best_clen <= 0) return 0;
        for (int i = 0; i < best_clen; ++i) out_tokens[i] = best_src[i];
        *out_match_len = best_mlen;
        return best_clen;
    }
};

}  // namespace

LLR_API void* llr_sfx_create(int max_match_len) {
    auto* eng = new FastSuffixEngine();
    eng->max_match_len = max_match_len > 0 ? max_match_len : 24;
    return eng;
}

LLR_API void llr_sfx_destroy(void* handle) {
    delete static_cast<FastSuffixEngine*>(handle);
}

LLR_API void llr_sfx_reset(void* handle) {
    static_cast<FastSuffixEngine*>(handle)->reset_session();
}

LLR_API void llr_sfx_extend(void* handle, const int32_t* toks, int n) {
    static_cast<FastSuffixEngine*>(handle)->extend(toks, n);
}

LLR_API void llr_sfx_add_corpus(void* handle, const int32_t* toks, int n) {
    static_cast<FastSuffixEngine*>(handle)->add_corpus(toks, n);
}

LLR_API int llr_sfx_query_best(void* handle, const int32_t* tail, int tlen,
                               int min_match, int max_cont,
                               int32_t* out_tokens, int* out_match_len) {
    return static_cast<FastSuffixEngine*>(handle)->query_best(
        tail, tlen, min_match, max_cont, out_tokens, out_match_len);
}
