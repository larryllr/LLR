// src/spec/llr_draft_source_test.cpp - unit tests for LLRDraftSource and Strata DraftSource integration.
#include "strata/spec/llr_draft_source.hpp"
#include "strata/spec/draft_source.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <vector>

using strata::spec::LLRDraftSource;
using strata::spec::PromptLookupSource;
using strata::spec::SuffixDrafter;
using strata::spec::extra_draft_sources;
using strata::spec::propose_from_sources;

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

void test_tier2_cross_turn_persistence() {
    SuffixDrafter own_sfx(3, 32, 4096);
    PromptLookupSource own(own_sfx);
    auto llr = std::make_unique<LLRDraftSource>(4096);
    LLRDraftSource* llr_ptr = llr.get();

    // Turn 1: teaches a codebase/function snippet to both own and LLR.
    const std::vector<int32_t> turn1 = {100, 101, 102, 103, 104, 105, 106, 107, 108};
    own.reset();
    llr_ptr->reset();
    own.append(turn1.data(), turn1.size());
    llr_ptr->append(turn1.data(), turn1.size());

    // Turn 2: both reset(); PromptLookupSource forgets Turn 1, LLR keeps persistent Tier-2 corpus!
    own.reset();
    llr_ptr->reset();
    const std::vector<int32_t> turn2_prompt = {100, 101, 102};
    own.append(turn2_prompt.data(), turn2_prompt.size());
    llr_ptr->append(turn2_prompt.data(), turn2_prompt.size());

    // Register into Strata's official extra_draft_sources() registry.
    extra_draft_sources().clear();
    extra_draft_sources().push_back(std::move(llr));

    // MTP drafts token 103 (pending=1); tail = [100, 101, 102, 103].
    const int32_t tail[] = {100, 101, 102, 103};
    int32_t out[8] = {};
    int match = 0, source = -1;
    const int k = propose_from_sources(own, tail, 4, 1, 4, 3, out, &match, &source);
    check(source == 1, "propose_from_sources picks LLRDraftSource on cross-turn hit");
    check(match == 4, "Tier-2 persistent corpus match length == 4");
    check(k == 4 && out[0] == 104 && out[1] == 105 && out[2] == 106 && out[3] == 107,
          "Tier-2 corpus proposes exact cross-turn continuation [104..107]");
    check(llr_ptr->stats().corpus_hits == 1, "corpus_hits stat incremented");
    extra_draft_sources().clear();
}

void test_counterfactual_del_spine_salvage() {
    LLRDraftSource llr(4096);
    llr.reset();
    const int32_t prompt[] = {10, 11, 12};
    llr.append(prompt, 3);

    // Verify window: window[0]=12, draft window[1]=999 (spurious insertion!), window[2..4]=[20, 21, 22].
    // Target deleted 999: outv[0]=20 (== window[2]!), rejected rows outv[2..4]=[21, 22, 23]!
    const int32_t window[] = {12, 999, 20, 21, 22};
    const int32_t outv[] = {20, 888, 21, 22, 23};
    llr.observe_window(window, outv, 5, /*accepted=*/0);

    check(llr.spine_anchor() == 20, "Del spine anchored at y_star=20");
    check(llr.del_spine_len() == 3, "Del spine captured 3 continuation tokens [21,22,23]");

    // Next round: anchor=20 is committed, MTP drafts pending=[21] (confirming the Del spine!).
    llr.append(&outv[0], 1);
    const int32_t tail[] = {10, 11, 12, 20, 21};
    int32_t out[8] = {};
    int match = 0;
    const int k = llr.propose(tail, 5, /*n_pending=*/1, 4, out, &match);
    check(k == 2 && out[0] == 22 && out[1] == 23, "Del spine extends MTP prefix [21] with [22, 23]");
    check(match >= 5, "Del spine carries high calibrated confidence");
    check(llr.stats().spine_del_hits == 1, "spine_del_hits stat incremented");
}

void test_counterfactual_sub_and_ins_spine_salvage() {
    // Sub spine: target replaces window[1]=50 with y_star=60; rejected rows produce [61, 62, 63].
    {
        LLRDraftSource llr(4096);
        llr.reset();
        const int32_t window[] = {1, 50, 61, 62};
        const int32_t outv[] = {60, 61, 62, 63};
        llr.observe_window(window, outv, 4, /*accepted=*/0);
        check(llr.sub_spine_len() == 3, "Sub spine captured [61, 62, 63]");

        // MTP drafts pending=[61] after anchor 60 -> confirmed Sub spine proposes [62, 63]!
        const int32_t tail[] = {1, 60, 61};
        int32_t out[8] = {};
        int match = 0;
        const int k = llr.propose(tail, 3, /*n_pending=*/1, 4, out, &match);
        check(k == 2 && out[0] == 62 && out[1] == 63, "Sub spine extends MTP prefix [61] with [62, 63]");
        check(match >= 4, "Sub spine confidence >= 4");
    }

    // Ins spine: target inserts y_star=70 right before window[1]=71, and outv[1..3]=[72, 73, 74].
    {
        LLRDraftSource llr(4096);
        llr.reset();
        const int32_t window[] = {1, 71, 72, 73};
        const int32_t outv[] = {70, 72, 73, 74};
        llr.observe_window(window, outv, 4, /*accepted=*/0);
        check(llr.ins_spine_len() == 4, "Ins spine captured [71, 72, 73, 74]");

        // MTP drafts pending=[71] after anchor 70 -> confirmed Ins spine proposes [72, 73, 74]!
        const int32_t tail[] = {1, 70, 71};
        int32_t out[8] = {};
        int match = 0;
        const int k = llr.propose(tail, 3, /*n_pending=*/1, 4, out, &match);
        check(k == 3 && out[0] == 72 && out[1] == 73 && out[2] == 74,
              "Ins spine extends MTP prefix [71] with [72, 73, 74]");
        check(llr.stats().spine_ins_hits == 1, "spine_ins_hits stat incremented");
    }
}

void test_online_target_bank_and_corpus_file() {
    LLRDraftSource llr(4096);
    llr.reset();

    // Teach 3-gram chain (500, 501, 502) -> 503 -> 504 -> 505 across two verify windows (even from rejected rows!).
    const int32_t w1[] = {500, 501, 502, 503, 504};
    const int32_t o1[] = {501, 502, 503, 504, 505};
    llr.observe_window(w1, o1, 5, 0);
    llr.observe_window(w1, o1, 5, 0);
    llr.reset();   // clears spines, preserves Target Bank!

    const int32_t tail[] = {500, 501, 502};
    int32_t out[8] = {};
    int match = 0;
    const int k = llr.propose(tail, 3, 0, 4, out, &match);
    check(k == 3 && out[0] == 503 && out[1] == 504 && out[2] == 505,
          "Online 3-gram Target Bank rolls out multi-token chain [503, 504, 505]");
    check(match >= 3, "Target Bank confidence >= 3");

    // Pre-warm corpus file test
    const char* tmp_path = "llr_strata_corpus_tmp.ids";
    {
        std::ofstream f(tmp_path);
        f << "900, 901, 902, 903, 904, 905, 906\n";
    }
    const size_t loaded = llr.load_corpus_file(tmp_path);
    std::remove(tmp_path);
    check(loaded == 7, "load_corpus_file loads 7 token IDs");
    const int32_t q[] = {900, 901, 902, 903};
    int k2 = llr.propose(q, 4, 1, 4, out, &match);
    check(k2 == 3 && out[0] == 904 && out[1] == 905 && out[2] == 906,
          "Pre-warmed corpus file serves standalone query without bleed");
    check(match == 4, "Pre-warmed corpus match length == 4");
}

void test_own_source_wins_longer_match_and_off_default() {
    // When PromptLookupSource (own) has a longer match than LLR, Strata's arbitration keeps own (source == 0).
    SuffixDrafter own_sfx(3, 32, 4096);
    PromptLookupSource own(own_sfx);
    auto llr = std::make_unique<LLRDraftSource>(4096);

    const std::vector<int32_t> doc = {1, 2, 3, 4, 5, 6, 77, 78, 99, 1, 2, 3, 4, 5};
    own.append(doc.data(), doc.size());
    const int32_t short_corpus[] = {4, 5, 6, 88, 89};
    llr->append(short_corpus, 5);

    extra_draft_sources().clear();
    extra_draft_sources().push_back(std::move(llr));

    const int32_t tail[] = {1, 2, 3, 4, 5, 6};
    int32_t out[4] = {};
    int match = 0, source = -1;
    const int k = propose_from_sources(own, tail, 6, 1, 2, 3, out, &match, &source);
    check(source == 0 && match == 6 && k == 2 && out[0] == 77 && out[1] == 78,
          "PromptLookupSource wins when its match is strictly longer (non-regression)");
    extra_draft_sources().clear();
}

}  // namespace

int main() {
    test_tier2_cross_turn_persistence();
    test_counterfactual_del_spine_salvage();
    test_counterfactual_sub_and_ins_spine_salvage();
    test_online_target_bank_and_corpus_file();
    test_own_source_wins_longer_match_and_off_default();

    if (g_fail == 0) {
        std::printf("PASS: llr_draft_source_test (all 5 suites passed)\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL: llr_draft_source_test (%d failures)\n", g_fail);
    return 1;
}
