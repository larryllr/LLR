#!/usr/bin/env python3
"""Apply Lossless Logit Regrafting (LLR) DraftSource plugin cleanly onto an upstream Niko1221/Strata checkout.

Usage:
    python integrations/strata/apply_llr_patch.py /path/to/Strata

Idempotent: safe to run multiple times. Strictly opt-in at runtime via `STRATA_LLR=1` with `--lookup-chain K`
(and optional `STRATA_LLR_CORPUS_FILE=/path/to/repo.ids`); when unset, upstream Strata behavior is 100% unchanged.
"""
from __future__ import annotations

import pathlib
import shutil
import sys


def copy_file(src: pathlib.Path, dst: pathlib.Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"  [copy] {dst}")


def patch_once(path: pathlib.Path, marker: str, old: str, new: str, label: str) -> None:
    if not path.exists():
        print(f"  [skip-missing] {label} ({path})")
        return
    raw = path.read_text(encoding="utf-8")
    crlf = "\r\n" in raw
    text = raw.replace("\r\n", "\n")
    if marker in text:
        print(f"  [ok-already] {label}")
        return
    if old not in text:
        raise RuntimeError(f"Patch anchor not found for '{label}' in {path}")
    updated = text.replace(old, new, 1)
    if crlf:
        updated = updated.replace("\n", "\r\n")
    path.write_text(updated, encoding="utf-8")
    print(f"  [patched] {label}")


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python apply_llr_patch.py /path/to/Strata")
        sys.exit(2)

    strata_root = pathlib.Path(sys.argv[1]).resolve()
    engine_dir = strata_root / "engine" if (strata_root / "engine" / "CMakeLists.txt").exists() else strata_root
    if not (engine_dir / "CMakeLists.txt").exists():
        raise SystemExit(f"Not a Strata repo/engine directory: {strata_root}")

    here = pathlib.Path(__file__).resolve().parent
    print(f"Applying LLR DraftSource plugin to Strata engine: {engine_dir}")

    # 1. Copy standalone C++20 LLRDraftSource files into strata_spec
    for rel in [
        "include/strata/spec/llr_draft_source.hpp",
        "src/spec/llr_draft_source.cpp",
        "src/spec/llr_draft_source_test.cpp",
    ]:
        copy_file(here / rel, engine_dir / rel)

    # 2. Add backward-compatible default observe_window(...) hook to DraftSource
    patch_once(
        engine_dir / "include/strata/spec/draft_source.hpp",
        "virtual void observe_window(",
        "    virtual int propose(const int32_t* tail, int n_tail, int n_pending, int max_k, int32_t* out, int* match) = 0;\n};",
        "    virtual int propose(const int32_t* tail, int n_tail, int n_pending, int max_k, int32_t* out, int* match) = 0;\n"
        "    /// Optional post-verify feedback (accepted rows 0..accepted, rejected rows accepted+1..T-1).\n"
        "    virtual void observe_window(const int32_t* window, const int32_t* outv, int T, int accepted) {\n"
        "        (void) window; (void) outv; (void) T; (void) accepted;\n"
        "    }\n};",
        "draft_source.hpp: virtual observe_window default hook",
    )

    # 3. Wire llr_draft_source.cpp + unit test into cpu.cmake (used by CPU, CUDA, and HIP builds)
    patch_once(
        engine_dir / "cmake/backends/cpu.cmake",
        "src/spec/llr_draft_source.cpp",
        "add_library(strata_spec STATIC src/spec/suffix_drafter.cpp src/spec/controller.cpp src/spec/draft_policy.cpp\n"
        "            src/spec/draft_source.cpp)",
        "add_library(strata_spec STATIC src/spec/suffix_drafter.cpp src/spec/controller.cpp src/spec/draft_policy.cpp\n"
        "            src/spec/draft_source.cpp src/spec/llr_draft_source.cpp)",
        "cpu.cmake: add llr_draft_source.cpp to strata_spec",
    )
    patch_once(
        engine_dir / "cmake/backends/cpu.cmake",
        "llr_draft_source_test",
        "  add_executable(suffix_drafter_test src/spec/suffix_drafter_test.cpp)\n"
        "  target_link_libraries(suffix_drafter_test PRIVATE strata_spec)\n"
        "  add_test(NAME suffix_drafter_test COMMAND suffix_drafter_test)",
        "  add_executable(suffix_drafter_test src/spec/suffix_drafter_test.cpp)\n"
        "  target_link_libraries(suffix_drafter_test PRIVATE strata_spec)\n"
        "  add_test(NAME suffix_drafter_test COMMAND suffix_drafter_test)\n"
        "  add_executable(llr_draft_source_test src/spec/llr_draft_source_test.cpp)\n"
        "  target_link_libraries(llr_draft_source_test PRIVATE strata_spec)\n"
        "  add_test(NAME llr_draft_source_test COMMAND llr_draft_source_test)",
        "cpu.cmake: register llr_draft_source_test",
    )

    # 4. Keep Metal & SYCL backend build lists in sync
    patch_once(
        engine_dir / "metal/CMakeLists.txt",
        "${S}/spec/llr_draft_source.cpp",
        "${S}/spec/suffix_drafter.cpp ${S}/spec/controller.cpp ${S}/spec/draft_policy.cpp ${S}/spec/draft_source.cpp",
        "${S}/spec/suffix_drafter.cpp ${S}/spec/controller.cpp ${S}/spec/draft_policy.cpp ${S}/spec/draft_source.cpp ${S}/spec/llr_draft_source.cpp",
        "metal/CMakeLists.txt: add llr_draft_source.cpp",
    )
    patch_once(
        engine_dir / "sycl/CMakeLists.txt",
        "src/spec/llr_draft_source.cpp",
        "strata_resolve(_spec src/spec/suffix_drafter.cpp src/spec/controller.cpp src/spec/draft_policy.cpp\n"
        "                    src/spec/draft_source.cpp)",
        "strata_resolve(_spec src/spec/suffix_drafter.cpp src/spec/controller.cpp src/spec/draft_policy.cpp\n"
        "                    src/spec/draft_source.cpp src/spec/llr_draft_source.cpp)",
        "sycl/CMakeLists.txt: add llr_draft_source.cpp",
    )

    # 5. Wire opt-in env registration & post-verify observation into generate.cpp (CUDA/HIP/Metal)
    gen_cpp = engine_dir / "src/program/generate.cpp"
    patch_once(
        gen_cpp,
        '#include "strata/spec/llr_draft_source.hpp"',
        '#include "strata/spec/draft_source.hpp"',
        '#include "strata/spec/draft_source.hpp"\n#include "strata/spec/llr_draft_source.hpp"',
        "generate.cpp: include llr_draft_source.hpp",
    )
    patch_once(
        gen_cpp,
        "void extra_sources_observe(",
        "void extra_sources_append(const int32_t* t, size_t n) {\n"
        "    for (auto& src : strata::spec::extra_draft_sources()) src->append(t, n);\n"
        "}",
        "void extra_sources_append(const int32_t* t, size_t n) {\n"
        "    for (auto& src : strata::spec::extra_draft_sources()) src->append(t, n);\n"
        "}\n"
        "void extra_sources_observe(const int32_t* w, const int32_t* outv, int T, int a) {\n"
        "    for (auto& src : strata::spec::extra_draft_sources()) src->observe_window(w, outv, T, a);\n"
        "}",
        "generate.cpp: add extra_sources_observe helper",
    )
    patch_once(
        gen_cpp,
        "register_llr_draft_source_from_env()",
        "    if (o.lookup_chain > 0 && o.spec >= 2) {\n"
        "        if (o.mtp_max_t == 0) o.mtp_max_t = o.spec;\n"
        "        const int chain_base = o.spec;\n"
        "        o.spec = std::max(chain_base, std::min(std::max(chain_base, o.mtp_max_t) + o.lookup_chain, 8));  // kVerifyNarrowT\n"
        "    }",
        "    if (o.lookup_chain > 0 && o.spec >= 2) {\n"
        "        if (o.mtp_max_t == 0) o.mtp_max_t = o.spec;\n"
        "        const int chain_base = o.spec;\n"
        "        o.spec = std::max(chain_base, std::min(std::max(chain_base, o.mtp_max_t) + o.lookup_chain, 8));  // kVerifyNarrowT\n"
        "    }\n"
        "    if (o.spec >= 2) strata::spec::register_llr_draft_source_from_env();",
        "generate.cpp: opt-in STRATA_LLR=1 DraftSource registration",
    )
    patch_once(
        gen_cpp,
        "const bool extra_src_on = o.lookup_chain > 0 || !strata::spec::extra_draft_sources().empty();",
        "            if (o.lookup_chain > 0) {\n"
        "                extra_sources_reset();\n"
        "                for (int64_t t : ids) { const int32_t t32 = (int32_t) t; extra_sources_append(&t32, 1); }\n"
        "            }",
        "            const bool extra_src_on = o.lookup_chain > 0 || !strata::spec::extra_draft_sources().empty();\n"
        "            if (extra_src_on) {\n"
        "                extra_sources_reset();\n"
        "                for (int64_t t : ids) { const int32_t t32 = (int32_t) t; extra_sources_append(&t32, 1); }\n"
        "            }",
        "generate.cpp: feed extra draft sources in serve loop when registered",
    )
    patch_once(
        gen_cpp,
        "int ssrc = -1;\n                            const int nt = chain_tail(sfx, sbuf.data(), 0, ctail);",
        "                    if (o.suffix_draft > 0 && !first_window) {\n"
        "                        const int k = sfx.propose(S_look - 1, sbuf.data());\n"
        "                        sfx_match = sfx.last_match();",
        "                    if (o.suffix_draft > 0 && !first_window) {\n"
        "                        int k = 0;\n"
        "                        if (extra_src_on) {\n"
        "                            int ssrc = -1;\n"
        "                            const int nt = chain_tail(sfx, sbuf.data(), 0, ctail);\n"
        "                            k = strata::spec::propose_from_sources(lookup_src, ctail.data(), nt, 0, S_look - 1,\n"
        "                                                                   std::max(1, o.suffix_draft), sbuf.data(), &sfx_match, &ssrc);\n"
        "                        } else {\n"
        "                            k = sfx.propose(S_look - 1, sbuf.data());\n"
        "                            sfx_match = sfx.last_match();\n"
        "                        }",
        "generate.cpp: consult extra draft sources in default suffix_draft lookup",
    )
    patch_once(
        gen_cpp,
        "if ((o.lookup_chain > 0 || extra_src_on) && !first_window && !from_sfx && T < S_look)",
        "                if (o.lookup_chain > 0 && !first_window && !from_sfx && T < S) {\n"
        "                    int csrc = -1;\n"
        "                    const int nt = chain_tail(sfx, drafts.data(), T - 1, ctail);\n"
        "                    chain_n = strata::spec::propose_from_sources(lookup_src, ctail.data(), nt, T - 1,\n"
        "                                                                 std::min(o.lookup_chain, S_look - T), o.lookup_chain_min,\n"
        "                                                                 cbuf.data(), &cm, &csrc);",
        "                if ((o.lookup_chain > 0 || extra_src_on) && !first_window && !from_sfx && T < S_look) {\n"
        "                    int csrc = -1;\n"
        "                    const int nt = chain_tail(sfx, drafts.data(), T - 1, ctail);\n"
        "                    const int max_ch = o.lookup_chain > 0 ? o.lookup_chain : (S_look - T);\n"
        "                    const int min_ch = o.lookup_chain > 0 ? o.lookup_chain_min : 3;\n"
        "                    chain_n = strata::spec::propose_from_sources(lookup_src, ctail.data(), nt, T - 1,\n"
        "                                                                 std::min(max_ch, S_look - T), min_ch,\n"
        "                                                                 cbuf.data(), &cm, &csrc);",
        "generate.cpp: allow extra draft sources to chain onto MTP windows",
    )
    patch_once(
        gen_cpp,
        "if (extra_src_on && !merged) extra_sources_observe(",
        "                // the window's first a + 1 tokens are in the session now (the last output is not: it is next x)\n"
        "                for (int i = 0; i <= a; ++i) consumed.push_back(window[(size_t) i]);",
        "                if (extra_src_on && !merged) extra_sources_observe(window.data(), outv.data(), T, a);\n"
        "                // the window's first a + 1 tokens are in the session now (the last output is not: it is next x)\n"
        "                for (int i = 0; i <= a; ++i) consumed.push_back(window[(size_t) i]);",
        "generate.cpp: observe_window hook in serve decode loop",
    )
    patch_once(
        gen_cpp,
        "if (extra_src_on) extra_sources_append(&outv[(size_t) i], 1);",
        "                    if (sfx_on) sfx.append(outv[(size_t) i]);\n"
        "                    if (o.lookup_chain > 0) extra_sources_append(&outv[(size_t) i], 1);",
        "                    if (sfx_on) sfx.append(outv[(size_t) i]);\n"
        "                    if (extra_src_on) extra_sources_append(&outv[(size_t) i], 1);",
        "generate.cpp: append committed tokens to extra sources in serve loop",
    )
    patch_once(
        gen_cpp,
        "if (o.lookup_chain > 0 || !strata::spec::extra_draft_sources().empty()) extra_sources_observe(",
        "            int a = 0;\n"
        "            while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;\n"
        "            const bool initial_round = first_window;   // a single-row window: no proposal to learn from",
        "            int a = 0;\n"
        "            while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;\n"
        "            if (o.lookup_chain > 0 || !strata::spec::extra_draft_sources().empty()) extra_sources_observe(window.data(), outv.data(), T, a);\n"
        "            const bool initial_round = first_window;   // a single-row window: no proposal to learn from",
        "generate.cpp: observe_window hook in solo generate loop",
    )

    print("\nDone! Build & test with:")
    print("  cd engine && cmake --preset cpu-check && cmake --build --preset cpu-check --target llr_draft_source_test suffix_drafter_test draft_policy_test controller_test")
    print("  ctest --preset cpu-check -R 'llr_draft_source_test|suffix_drafter_test|draft_policy_test|controller_test'")
    print("Run at inference time (opt-in):")
    print("  STRATA_LLR=1 STRATA_LLR_CORPUS_FILE=repo.ids strata ... --lookup-chain 4")


if __name__ == "__main__":
    main()
