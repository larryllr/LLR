"""Idempotently patch a Basalt source tree with LLR (Lossless Logit Regrafting).

Usage:
    python apply_llr_patch.py /path/to/basalt

Activation at runtime:
    Pass `--exp llr=1` or set `BASALT_LLR=1`.
    When unset (or `--exp llr=0`), Basalt executes the exact upstream code path.
"""
from __future__ import annotations

import pathlib
import shutil
import sys


def patch_file(path: pathlib.Path, replacements: list[tuple[str, str]], sentinel: str) -> None:
    text = path.read_text(encoding="utf-8")
    if sentinel in text:
        print(f"  [skip] already patched: {path.name}")
        return
    # Preserve line endings
    crlf = "\r\n" in text
    norm = text.replace("\r\n", "\n")
    for old, new in replacements:
        if old not in norm:
            raise RuntimeError(f"Patch anchor not found in {path}:\n---\n{old}\n---")
        norm = norm.replace(old, new, 1)
    if crlf:
        norm = norm.replace("\n", "\r\n")
    path.write_text(norm, encoding="utf-8")
    print(f"  [ok] patched: {path}")


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python apply_llr_patch.py /path/to/basalt", file=sys.stderr)
        sys.exit(2)
    basalt_root = pathlib.Path(sys.argv[1]).resolve()
    here = pathlib.Path(__file__).resolve().parent

    # 1. Copy LLR C++20 + Blackwell SM120 CUDA sources & unit tests (Route C v3 + Fork-Join GDN Tree CUDA)
    copies = [
        ("include/basalt/spec/llr_regrafter.hpp", "include/basalt/spec/llr_regrafter.hpp"),
        ("src/spec/llr_regrafter.cpp", "src/spec/llr_regrafter.cpp"),
        ("tests/spec/llr_regrafter_test.cpp", "tests/spec/llr_regrafter_test.cpp"),
        ("include/basalt/spec/deltanet_tree_verify.hpp", "include/basalt/spec/deltanet_tree_verify.hpp"),
        ("src/spec/deltanet_tree_verify.cpp", "src/spec/deltanet_tree_verify.cpp"),
        ("tests/spec/deltanet_tree_verify_test.cpp", "tests/spec/deltanet_tree_verify_test.cpp"),
        ("include/basalt/kernels/gdn_tree_window.hpp", "include/basalt/kernels/gdn_tree_window.hpp"),
        ("src/kernels/cuda/gdn_tree_window.cu", "src/kernels/cuda/gdn_tree_window.cu"),
        ("tests/kernels/gdn_tree_cuda_test.cu", "tests/kernels/gdn_tree_cuda_test.cu"),
    ]
    for src_rel, dst_rel in copies:
        dst = basalt_root / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(here / src_rel, dst)
        print(f"  [copy] {dst_rel}")

    # 2. CMakeLists.txt
    patch_file(
        basalt_root / "CMakeLists.txt",
        [
            (
                "                        src/kernels/cuda/gdn_window.cu\n"
                "                        src/kernels/cuda/gdn_commit.cu",
                "                        src/kernels/cuda/gdn_window.cu\n"
                "                        src/kernels/cuda/gdn_tree_window.cu\n"
                "                        src/kernels/cuda/gdn_commit.cu",
            ),
            (
                "add_library(spec STATIC src/spec/suffix_drafter.cpp src/spec/controller.cpp src/spec/draft_policy.cpp)",
                "add_library(spec STATIC src/spec/suffix_drafter.cpp src/spec/controller.cpp src/spec/draft_policy.cpp src/spec/llr_regrafter.cpp src/spec/deltanet_tree_verify.cpp)",
            ),
            (
                "  add_executable(draft_policy_test tests/spec/draft_policy_test.cpp)\n"
                "  target_link_libraries(draft_policy_test PRIVATE spec)\n"
                "  basalt_cpu_test(NAME draft_policy_test COMMAND draft_policy_test)",
                "  add_executable(draft_policy_test tests/spec/draft_policy_test.cpp)\n"
                "  target_link_libraries(draft_policy_test PRIVATE spec)\n"
                "  basalt_cpu_test(NAME draft_policy_test COMMAND draft_policy_test)\n"
                "  add_executable(llr_regrafter_test tests/spec/llr_regrafter_test.cpp)\n"
                "  target_link_libraries(llr_regrafter_test PRIVATE spec)\n"
                "  basalt_cpu_test(NAME llr_regrafter_test COMMAND llr_regrafter_test)\n"
                "  add_executable(deltanet_tree_verify_test tests/spec/deltanet_tree_verify_test.cpp)\n"
                "  target_link_libraries(deltanet_tree_verify_test PRIVATE spec)\n"
                "  basalt_cpu_test(NAME deltanet_tree_verify_test COMMAND deltanet_tree_verify_test)\n"
                "  add_executable(gdn_tree_cuda_test tests/kernels/gdn_tree_cuda_test.cu)\n"
                "  target_include_directories(gdn_tree_cuda_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)\n"
                "  target_link_libraries(gdn_tree_cuda_test PRIVATE kernels core ${_gpu_runtime_target})\n"
                "  basalt_gpu_test(NAME gdn_tree_cuda_test COMMAND gdn_tree_cuda_test)",
            ),
        ],
        sentinel="gdn_tree_window.cu",
    )

    # 3. qfn_state.hpp (add persistent LLRRegrafter member to QfnRuntime)
    patch_file(
        basalt_root / "src/models/qwen4exp/serve/qfn_state.hpp",
        [
            (
                '#include "basalt/spec/suffix_drafter.hpp"',
                '#include "basalt/spec/suffix_drafter.hpp"\n#include "basalt/spec/llr_regrafter.hpp"',
            ),
            (
                "    std::optional<basalt::spec::DraftPolicy> policy;",
                "    std::optional<basalt::spec::DraftPolicy> policy;\n    std::optional<basalt::spec::LLRRegrafter> llr;",
            ),
        ],
        sentinel="llr_regrafter.hpp",
    )

    # 4. qfn_request.hpp (add LLR per-request state + on_token hook)
    patch_file(
        basalt_root / "src/models/qwen4exp/serve/qfn_request.hpp",
        [
            (
                "    void on_token(int32_t tok) { if (runtime_.o.suffix_draft > 0) runtime_.sfx->append(tok); }",
                "    void on_token(int32_t tok) {\n"
                "        if (runtime_.o.suffix_draft > 0) runtime_.sfx->append(tok);\n"
                "        if (llr_on && runtime_.llr) runtime_.llr->on_commit_token(tok);\n"
                "    }",
            ),
            (
                "    int64_t sfx_ok{};",
                "    int64_t sfx_ok{};\n"
                "    bool llr_on{};\n"
                "    bool llr_fp_active{};\n"
                "    int llr_fp_t{};\n"
                "    int llr_fp_match{};",
            ),
        ],
        sentinel="llr_fp_active",
    )

    # 5. qfn_decode.cpp (Qwen3.8-Flash-Next 125B serve loop!)
    patch_file(
        basalt_root / "src/models/qwen4exp/serve/qfn_decode.cpp",
        [
            (
                '#include "../../../program/serve/decode_loop.hpp"',
                '#include "../../../program/serve/decode_loop.hpp"\n#include <cstdlib>',
            ),
            (
                "    sfx_windows = 0;\n"
                "    sfx_drafts = 0;\n"
                "    sfx_ok = 0;",
                "    sfx_windows = 0;\n"
                "    sfx_drafts = 0;\n"
                "    sfx_ok = 0;\n"
                "    const char* llr_env = std::getenv(\"BASALT_LLR\");\n"
                "    llr_on = basalt::core::exp_flag(\"llr\", 0.0) > 0.5 || (llr_env != nullptr && std::atoi(llr_env) > 0);\n"
                "    llr_fp_active = false;\n"
                "    llr_fp_t = 0;\n"
                "    llr_fp_match = 0;\n"
                "    if (llr_on && (!in_slot || solo_req)) {\n"
                "        if (!runtime_.llr) {\n"
                "            runtime_.llr.emplace();\n"
                "            if (const char* cf = std::getenv(\"BASALT_LLR_CORPUS_FILE\"); cf != nullptr && cf[0] != '\\0')\n"
                "                runtime_.llr->load_corpus_file(cf);\n"
                "        }\n"
                "        runtime_.llr->begin_request(ids32.data(), ids32.size());\n"
                "    }",
            ),
            (
                "inline void QfnRequest::lookup_window(int& T, bool& from_sfx, int& sfx_match) {\n"
                "        if (runtime_.o.suffix_draft > 0 && !first_window && ppl == nullptr && !held.on) {\n"
                "            const int k = runtime_.sfx->propose(runtime_.S - 1, sbuf.data());\n"
                "            sfx_match = runtime_.sfx->last_match();\n"
                "            if (k > 0 && sbuf[0] == drafts[0]) {\n"
                "                const basalt::spec::DraftPolicy::Pick pk = runtime_.policy->choose(T, k, sfx_match);\n"
                "                if (pk.lookup) { T = pk.t; from_sfx = true; }\n"
                "            }\n"
                "        }\n"
                "}",
                "inline void QfnRequest::lookup_window(int& T, bool& from_sfx, int& sfx_match) {\n"
                "        if (llr_on && llr_fp_active && !first_window && ppl == nullptr && !held.on) {\n"
                "            T = std::min(llr_fp_t, runtime_.S);\n"
                "            from_sfx = true;\n"
                "            sfx_match = llr_fp_match;\n"
                "            llr_fp_active = false;\n"
                "            return;\n"
                "        }\n"
                "        llr_fp_active = false;\n"
                "        if (runtime_.o.suffix_draft > 0 && !first_window && ppl == nullptr && !held.on) {\n"
                "            const int k = runtime_.sfx->propose(runtime_.S - 1, sbuf.data());\n"
                "            sfx_match = runtime_.sfx->last_match();\n"
                "            if (k > 0 && sbuf[0] == drafts[0]) {\n"
                "                const basalt::spec::DraftPolicy::Pick pk = runtime_.policy->choose(T, k, sfx_match);\n"
                "                if (pk.lookup) { T = pk.t; from_sfx = true; }\n"
                "            }\n"
                "        }\n"
                "        if (llr_on && runtime_.llr && !first_window && ppl == nullptr && !held.on && runtime_.policy) {\n"
                "            const int32_t c2 = consumed.size() >= 2 ? consumed[consumed.size() - 2] : -1;\n"
                "            const int32_t c1 = !consumed.empty() ? consumed.back() : -1;\n"
                "            const basalt::spec::SuffixDrafter* sptr = runtime_.o.suffix_draft > 0 && runtime_.sfx ? &*runtime_.sfx : nullptr;\n"
                "            runtime_.llr->enhance_window(sptr, c2, c1, x, runtime_.S, *runtime_.policy,\n"
                "                                         drafts.data(), dprob.data(), n_chain, sbuf.data(), T, from_sfx, sfx_match);\n"
                "        }\n"
                "}",
            ),
            (
                "        if (from_sfx) { ++sfx_windows; sfx_drafts += T - 1; sfx_ok += a; }",
                "        if (from_sfx) { ++sfx_windows; sfx_drafts += T - 1; sfx_ok += a; }\n"
                "        if (llr_on && runtime_.llr && ppl == nullptr) {\n"
                "            const int32_t c2 = consumed.size() >= 2 ? consumed[consumed.size() - 2] : -1;\n"
                "            const int32_t c1 = !consumed.empty() ? consumed.back() : -1;\n"
                "            runtime_.llr->observe_window(window.data(), outv.data(), T, a, e0, c2, c1);\n"
                "            if (const int32_t* top = cv->top_ids())\n"
                "                runtime_.llr->observe_window_topk(window.data(), top, basalt::core::Verifier::kTopIds, T, e0, c2, c1);\n"
                "            runtime_.llr->observe_outcome(from_sfx, T, a);\n"
                "        }",
            ),
            (
                "        } else if (will_draft && runtime_.mtp_on) {",
                "        } else if (will_draft && runtime_.mtp_on) {\n"
                "            if (llr_on && runtime_.llr && !held.on && !try_pair && ppl == nullptr && a >= e0 && runtime_.policy) {\n"
                "                const int32_t c2 = consumed.size() >= 2 ? consumed[consumed.size() - 2] : -1;\n"
                "                const int32_t c1 = !consumed.empty() ? consumed.back() : -1;\n"
                "                const basalt::spec::SuffixDrafter* sptr = runtime_.o.suffix_draft > 0 && runtime_.sfx ? &*runtime_.sfx : nullptr;\n"
                "                const auto fp = runtime_.llr->try_zero_draft_fast_path(\n"
                "                    sptr, outv.data() + e0, (size_t) (a - e0 + 1), c2, c1, runtime_.S, *runtime_.policy, sbuf.data());\n"
                "                if (fp.trigger) {\n"
                "                    after_launch();\n"
                "                    if (const int32_t* top = cv->top_ids())\n"
                "                        runtime_.mtp.note_candidates(top, (a + 1) * basalt::core::Verifier::kTopIds);\n"
                "                    drafted = runtime_.mtp.prefill(cv->final_R_all(), outv.data(), a + 1, p, runtime_.err);\n"
                "                    if (drafted) {\n"
                "                        llr_fp_active = true;\n"
                "                        llr_fp_t = fp.t;\n"
                "                        llr_fp_match = fp.match_len;\n"
                "                        n_chain = 0;\n"
                "                        return true;\n"
                "                    }\n"
                "                }\n"
                "            }",
            ),
        ],
        sentinel="llr_fp_active = true",
    )

    # 6. qfn_finish.cpp (log LLR telemetry at request end)
    patch_file(
        basalt_root / "src/models/qwen4exp/serve/qfn_finish.cpp",
        [
            (
                "    if (sfx_windows > 0)\n"
                "        basalt::log::info(\"basalt serve\", \"suffix drafts: %lld windows, %lld of %lld drafts accepted\",\n"
                "                     (long long) sfx_windows, (long long) sfx_ok, (long long) sfx_drafts);",
                "    if (sfx_windows > 0)\n"
                "        basalt::log::info(\"basalt serve\", \"suffix drafts: %lld windows, %lld of %lld drafts accepted\",\n"
                "                     (long long) sfx_windows, (long long) sfx_ok, (long long) sfx_drafts);\n"
                "    if (llr_on && runtime_.llr) {\n"
                "        const auto& ls = runtime_.llr->stats();\n"
                "        basalt::log::info(\"basalt llr\", \"fast_path=%lld (saved_mtp=%lld acc=%lld/%lld) spine=%lld (del=%lld ins=%lld sub=%lld) hybrid=%lld (+%lld tok) bank_conf=%lld (+%lld tok) sfx_ovr=%lld\",\n"
                "                          (long long) ls.fast_path_hits, (long long) ls.fast_path_saved_mtp,\n"
                "                          (long long) ls.fast_path_accepted, (long long) ls.fast_path_offered,\n"
                "                          (long long) ls.spine_grafts, (long long) ls.spine_del, (long long) ls.spine_ins, (long long) ls.spine_sub,\n"
                "                          (long long) ls.hybrid_ext_windows, (long long) ls.hybrid_ext_tokens,\n"
                "                          (long long) ls.bank_confirms, (long long) ls.bank_ext_tokens, (long long) ls.suffix_overrides);\n"
                "    }",
            ),
        ],
        sentinel='"basalt llr"',
    )

    # 7. session_engine.cpp (Qwen3.8-27B DFlash2, DeepSeek-V4.1, Hy4-flash, Inkling2, ERNIE-5.5!)
    patch_file(
        basalt_root / "src/program/serve/session_engine.cpp",
        [
            (
                '#include "decode_loop.hpp"',
                '#include "decode_loop.hpp"\n#include "basalt/spec/llr_regrafter.hpp"\n#include <cstdlib>',
            ),
            (
                "    std::optional<basalt::spec::SuffixDrafter> sfx;",
                "    std::optional<basalt::spec::SuffixDrafter> sfx;\n    std::optional<basalt::spec::LLRRegrafter> llr;",
            ),
            (
                "        if (rt_.sfx && (!in_slot || solo_req))\n"
                "            rt_.sfx->sync(ids32.data(), ids32.size());",
                "        if (rt_.sfx && (!in_slot || solo_req))\n"
                "            rt_.sfx->sync(ids32.data(), ids32.size());\n"
                "        const char* llr_env = std::getenv(\"BASALT_LLR\");\n"
                "        llr_on_ = basalt::core::exp_flag(\"llr\", 0.0) > 0.5 || (llr_env != nullptr && std::atoi(llr_env) > 0);\n"
                "        llr_fp_active_ = false;\n"
                "        llr_fp_t_ = 0;\n"
                "        llr_fp_match_ = 0;\n"
                "        if (llr_on_ && (!in_slot || solo_req)) {\n"
                "            if (!rt_.llr) {\n"
                "                rt_.llr.emplace();\n"
                "                if (const char* cf = std::getenv(\"BASALT_LLR_CORPUS_FILE\"); cf != nullptr && cf[0] != '\\0')\n"
                "                    rt_.llr->load_corpus_file(cf);\n"
                "            }\n"
                "            rt_.llr->begin_request(ids32.data(), ids32.size());\n"
                "        }",
            ),
            (
                "    void lookup_window(int& T, bool& from_sfx, int& sfx_match) {\n"
                "        if (!rt_.sfx || first_window || ppl != nullptr) return;\n"
                "        const int most = (int) std::min<int64_t>(max_window(), most_rows());\n"
                "        if (most < 2) return;\n"
                "        const int k = rt_.sfx->propose(most - 1, sbuf_.data());\n"
                "        sfx_match = rt_.sfx->last_match();\n"
                "        const bool allow_override = sfx_match >= basalt::spec::SuffixDrafter::LONG_ORDER && (n_draft_ == 0 || conf_[0] < 0.85f);\n"
                "        if (k <= 0 || (n_draft_ > 0 && sbuf_[0] != drafts_[0] && !allow_override)) return;\n"
                "        const basalt::spec::DraftPolicy::Pick pk = rt_.policy->choose_window(conf_.data(), n_draft_, k, sfx_match);\n"
                "        if (pk.lookup) {\n"
                "            T = std::min(pk.t, most);\n"
                "            from_sfx = true;\n"
                "        }\n"
                "    }",
                "    void lookup_window(int& T, bool& from_sfx, int& sfx_match) {\n"
                "        if (first_window || ppl != nullptr) return;\n"
                "        const int most = (int) std::min<int64_t>(max_window(), most_rows());\n"
                "        if (most < 2) return;\n"
                "        if (llr_on_ && llr_fp_active_) {\n"
                "            T = std::min(llr_fp_t_, most);\n"
                "            from_sfx = true;\n"
                "            sfx_match = llr_fp_match_;\n"
                "            llr_fp_active_ = false;\n"
                "            return;\n"
                "        }\n"
                "        llr_fp_active_ = false;\n"
                "        if (rt_.sfx) {\n"
                "            const int k = rt_.sfx->propose(most - 1, sbuf_.data());\n"
                "            sfx_match = rt_.sfx->last_match();\n"
                "            const bool allow_override = sfx_match >= basalt::spec::SuffixDrafter::LONG_ORDER && (n_draft_ == 0 || conf_[0] < 0.85f);\n"
                "            if (k > 0 && (n_draft_ == 0 || sbuf_[0] == drafts_[0] || allow_override)) {\n"
                "                const basalt::spec::DraftPolicy::Pick pk = rt_.policy->choose_window(conf_.data(), n_draft_, k, sfx_match);\n"
                "                if (pk.lookup) {\n"
                "                    T = std::min(pk.t, most);\n"
                "                    from_sfx = true;\n"
                "                }\n"
                "            }\n"
                "        }\n"
                "        if (llr_on_ && rt_.llr && rt_.policy) {\n"
                "            const int old_T = T;\n"
                "            const int32_t old_d0 = n_draft_ > 0 ? drafts_[0] : -1;\n"
                "            const int32_t c2 = consumed.size() >= 2 ? consumed[consumed.size() - 2] : -1;\n"
                "            const int32_t c1 = !consumed.empty() ? consumed.back() : -1;\n"
                "            const basalt::spec::SuffixDrafter* sptr = rt_.sfx ? &*rt_.sfx : nullptr;\n"
                "            rt_.llr->enhance_window(sptr, c2, c1, x, most, *rt_.policy,\n"
                "                                    drafts_.data(), conf_.data(), n_draft_, sbuf_.data(), T, from_sfx, sfx_match);\n"
                "            if (!from_sfx && (T != old_T || (n_draft_ > 0 && drafts_[0] != old_d0))) {\n"
                "                hybrid_drafts_ = true;\n"
                "                n_draft_ = std::max(n_draft_, T - 1);\n"
                "            }\n"
                "        }\n"
                "    }",
            ),
            (
                "    bool after_accept(int, int&, int, bool, bool, bool, bool& hold) {\n"
                "        hold = false;\n"
                "        return true;\n"
                "    }",
                "    bool after_accept(int T, int& a, int e0, bool from_sfx, bool, bool, bool& hold) {\n"
                "        hold = false;\n"
                "        if (llr_on_ && rt_.llr && ppl == nullptr) {\n"
                "            const int32_t c2 = consumed.size() >= 2 ? consumed[consumed.size() - 2] : -1;\n"
                "            const int32_t c1 = !consumed.empty() ? consumed.back() : -1;\n"
                "            rt_.llr->observe_window(window.data(), outv.data(), T, a, e0, c2, c1);\n"
                "            rt_.llr->observe_outcome(from_sfx, T, a);\n"
                "        }\n"
                "        return true;\n"
                "    }",
            ),
            (
                "    void on_token(int32_t tok) {\n"
                "        if (rt_.sfx) rt_.sfx->append(tok);\n"
                "    }",
                "    void on_token(int32_t tok) {\n"
                "        if (rt_.sfx) rt_.sfx->append(tok);\n"
                "        if (llr_on_ && rt_.llr) rt_.llr->on_commit_token(tok);\n"
                "    }",
            ),
            (
                "        // Skip launching the GPU drafter when prompt lookup already has a long high-confidence exact match at the new tail.\n"
                "        if (rt_.sfx && ppl == nullptr && a >= e0) {",
                "        if (llr_on_ && rt_.llr && ppl == nullptr && a >= e0 && rt_.policy) {\n"
                "            const int32_t c2 = consumed.size() >= 2 ? consumed[consumed.size() - 2] : -1;\n"
                "            const int32_t c1 = !consumed.empty() ? consumed.back() : -1;\n"
                "            const basalt::spec::SuffixDrafter* sptr = rt_.sfx ? &*rt_.sfx : nullptr;\n"
                "            const auto fp = rt_.llr->try_zero_draft_fast_path(\n"
                "                sptr, outv.data() + e0, (size_t) (a - e0 + 1), c2, c1, max_window(), *rt_.policy, sbuf_.data());\n"
                "            if (fp.trigger) {\n"
                "                llr_fp_active_ = true;\n"
                "                llr_fp_t_ = fp.t;\n"
                "                llr_fp_match_ = fp.match_len;\n"
                "                after_launch();\n"
                "                return true;\n"
                "            }\n"
                "        }\n"
                "        // Skip launching the GPU drafter when prompt lookup already has a long high-confidence exact match at the new tail.\n"
                "        if (rt_.sfx && ppl == nullptr && a >= e0) {",
            ),
            (
                "    void report_request(const DoneCounts& dc) override { report_expert_counts(dc); }",
                "    void report_request(const DoneCounts& dc) override {\n"
                "        report_expert_counts(dc);\n"
                "        if (llr_on_ && rt_.llr) {\n"
                "            const auto& ls = rt_.llr->stats();\n"
                "            basalt::log::info(\"basalt llr\", \"fast_path=%lld (saved_draft=%lld acc=%lld/%lld) spine=%lld (del=%lld ins=%lld sub=%lld) hybrid=%lld (+%lld tok) bank_conf=%lld (+%lld tok) sfx_ovr=%lld\",\n"
                "                              (long long) ls.fast_path_hits, (long long) ls.fast_path_saved_mtp,\n"
                "                              (long long) ls.fast_path_accepted, (long long) ls.fast_path_offered,\n"
                "                              (long long) ls.spine_grafts, (long long) ls.spine_del, (long long) ls.spine_ins, (long long) ls.spine_sub,\n"
                "                              (long long) ls.hybrid_ext_windows, (long long) ls.hybrid_ext_tokens,\n"
                "                              (long long) ls.bank_confirms, (long long) ls.bank_ext_tokens, (long long) ls.suffix_overrides);\n"
                "        }\n"
                "    }",
            ),
            (
                "    int n_draft_ = 0;",
                "    int n_draft_ = 0;\n"
                "    bool llr_on_ = false;\n"
                "    bool llr_fp_active_ = false;\n"
                "    int llr_fp_t_ = 0;\n"
                "    int llr_fp_match_ = 0;",
            ),
        ],
        sentinel="llr_fp_active_",
    )

    print("Successfully applied LLR patch to:", basalt_root)


if __name__ == "__main__":
    main()
