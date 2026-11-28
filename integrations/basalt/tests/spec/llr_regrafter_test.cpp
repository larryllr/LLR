// tests/spec/llr_regrafter_test.cpp - CPU unit tests for Route C v2 Zero-Regression LLR in Basalt.
#include "basalt/spec/llr_regrafter.hpp"

#include <cstdio>
#include <vector>

using basalt::spec::DraftPolicy;
using basalt::spec::LLRRegrafter;
using basalt::spec::SuffixDrafter;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}
}  // namespace

int main() {
    // 1. Counterfactual Del / Ins / Sub spine salvage + 3-gram bank harvest from REJECTED rows
    {
        LLRRegrafter llr;
        const int32_t win[6]  = {10, 99, 20, 30, 40, 50};
        const int32_t outv[6] = {20, 30, 30, 40, 50, 60};
        llr.observe_window(win, outv, 6, /*accepted=*/0, /*e0=*/0, /*prev2=*/8, /*prev1=*/9);

        check(llr.del_spine_len() == 4, "Del spine salvaged 4 tokens");
        check(llr.del_spine()[0] == 30 && llr.del_spine()[3] == 60, "Del spine exact content");
        check(llr.ins_spine_len() == 6 && llr.ins_spine()[0] == 99 && llr.ins_spine()[1] == 30, "Ins spine exact content");
        check(llr.sub_spine_len() == 5 && llr.sub_spine()[0] == 30 && llr.sub_spine()[4] == 60, "Sub spine exact content");
        check(llr.bank_confirms(99, 20, 30, 40), "3-gram bank harvested rejected counterfactual row");
    }

    // 2. Zero-Regression Guard: noisy 3-gram match NEVER hijacks strong native MTP, while dual-confirmed 6-gram DOES!
    {
        LLRRegrafter llr;
        SuffixDrafter sfx(3, 32, 4096);
        DraftPolicy policy(16, 0.03, true);
        const std::vector<int32_t> doc = {100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 200, 201};
        sfx.append(doc.data(), doc.size());
        const int32_t w[1] = {105}, o[1] = {106};
        llr.observe_window(w, o, 1, 0, 0, 103, 104);

        // Short 3-gram must NOT trigger fast path (protects 90%+ native MTP/DFlash2!)
        const int32_t short_c[3] = {100, 101, 102};
        int32_t out_d[16] = {};
        auto dec_short = llr.try_zero_draft_fast_path(&sfx, short_c, 3, 200, 201, 16, policy, out_d);
        check(!dec_short.trigger, "Zero-regression guard blocks short 3-gram hijack");

        // Strong 6-gram dual-confirmed by 3-gram Target Bank triggers cleanly!
        const int32_t strong_c[6] = {100, 101, 102, 103, 104, 105};
        auto dec_strong = llr.try_zero_draft_fast_path(&sfx, strong_c, 6, 200, 201, 16, policy, out_d);
        check(dec_strong.trigger && dec_strong.dual_confirmed, "Dual-confirmed 6-gram fast path triggers cleanly");
        check(dec_strong.t >= 4 && out_d[0] == 106 && out_d[3] == 109, "Fast path proposes exact continuation");
    }

    // 3. Persistent Tier-2 CorpusSuffixIndex survives across requests (8-gram verbatim reuse)
    {
        LLRRegrafter llr;
        DraftPolicy policy(16, 0.03, true);
        const std::vector<int32_t> req1 = {500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511, 512, 513, 514};
        llr.begin_request(req1.data(), req1.size());
        SuffixDrafter empty_sfx(3, 32, 4096);
        const std::vector<int32_t> req2 = {500, 501, 502, 503, 504, 505, 506, 507};
        int32_t out_d[16] = {};
        auto dec = llr.try_zero_draft_fast_path(&empty_sfx, req2.data(), req2.size(), -1, -1, 16, policy, out_d);
        check(dec.trigger && out_d[0] == 508 && out_d[5] == 513, "Tier-2 persistent corpus 8-gram fast path works across requests");
    }

    // 4. Hybrid MTP -> Suffix tail stitching grows window cleanly on strong 6-gram verbatim match
    {
        LLRRegrafter llr;
        SuffixDrafter sfx(3, 32, 4096);
        DraftPolicy policy(16, 0.03, true);
        for (int t = 1; t <= 12; ++t) {
            for (int r = 0; r < 8; ++r) policy.observe(false, t, t - 1, 0, 10.0 + 0.8 * (t - 1));
        }
        const std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 99, 98};
        sfx.append(prompt.data(), prompt.size());
        int32_t drafts[16] = {1, 2, 3, 4, 5, 6, 0};
        float dprob[16] = {0.98f, 0.98f, 0.98f, 0.98f, 0.98f, 0.98f, 0.0f};
        int32_t sbuf[16] = {};
        int T = 7;
        bool from_sfx = false;
        int sfx_match = 0;
        llr.enhance_window(&sfx, 99, 98, 97, 16, policy, drafts, dprob, 6, sbuf, T, from_sfx, sfx_match);
        check(!from_sfx && T > 7 && drafts[6] == 7 && drafts[7] == 8, "Hybrid MTP->Suffix extended tail cleanly on 6-gram match");
    }

    // 5. Adaptive EMA guard automatically pauses Fast-Path if FP acceptance drops below native drafter
    {
        LLRRegrafter llr;
        SuffixDrafter sfx(3, 32, 4096);
        DraftPolicy policy(16, 0.03, true);
        const std::vector<int32_t> doc = {700, 701, 702, 703, 704, 705, 706, 707, 708, 709, 710, 711, 712, 713, 714};
        sfx.append(doc.data(), doc.size());
        // Simulate 4 bad fast-path rounds (0/6 accepted) while native drafter hits 90%
        for (int i = 0; i < 10; ++i) llr.observe_outcome(false, 8, 7);
        for (int i = 0; i < 4; ++i) llr.observe_outcome(true, 7, 0);
        const int32_t tail[8] = {700, 701, 702, 703, 704, 705, 706, 707};
        int32_t out_d[16] = {};
        auto dec = llr.try_zero_draft_fast_path(&sfx, tail, 8, -1, -1, 16, policy, out_d);
        check(!dec.trigger, "Adaptive EMA guard halts low-precision Fast-Path automatically");
    }

    if (g_fail == 0) {
        std::printf("ALL LLRRegrafter Route C v2 C++ unit tests PASSED!\n");
    }
    return g_fail == 0 ? 0 : 1;
}
