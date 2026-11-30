"""One-Click Production SGLang + LLR 2D-Tree OpenAI Server CLI (``llr-sglang-serve``).

Usage::

    # 1. Cold-corpus 2D EAGLE-3 + LLR server (zero SGLang source patches):
    llr-sglang-serve \\
        --model-path Qwen/Qwen3-8B \\
        --speculative-draft-model-path Tengyunw/qwen3_8b_eagle3 \\
        --port 30000

    # 2. Workspace / repo-aware 2D LLR server (auto-indexes your repository on startup!):
    llr-sglang-serve \\
        --model-path Qwen/Qwen3-8B \\
        --speculative-draft-model-path Tengyunw/qwen3_8b_eagle3 \\
        --repo /path/to/my-repo \\
        --port 30000

All unknown arguments are forwarded verbatim to ``sglang.launch_server``.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
import tempfile

from .sglang_plugin import enable_sglang_llr_runtime


def build_sglang_launch_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """Parse LLR-specific flags and construct forwarded ``sglang.launch_server`` arguments."""
    parser = argparse.ArgumentParser(
        prog="llr-sglang-serve",
        description="One-click zero-patch SGLang OpenAI server with 2D-Tree LLR acceleration.",
        add_help=False,
    )
    parser.add_argument("--llr-help", action="store_true", help="Show llr-sglang-serve options and exit")
    parser.add_argument("--repo", default="", help="Optional repository/workspace dir to pre-index into LLR Tier-2 corpus")
    parser.add_argument("--llr-corpus", default="", help="Optional pre-built .llr.json corpus file (from llr-index-repo)")
    parser.add_argument("--llr-max-fp-depth", type=int, default=24, help="Max 2D Fast-Path tree depth (default: 24)")
    parser.add_argument("--llr-disable-fastpath", action="store_true", help="Disable Zero-Draft Suffix Fast-Path bypass")
    parser.add_argument("--llr-disable-graft", action="store_true", help="Disable 2D multi-source grafting alongside EAGLE-3")
    parser.add_argument("--llr-tenant-isolation", action="store_true", help="Enforce strict per-request corpus isolation")

    llr_args, forwarded = parser.parse_known_args(argv)
    if llr_args.llr_help:
        parser.print_help()
        raise SystemExit(0)

    def _has_flag(flag: str) -> bool:
        return any(a == flag or a.startswith(flag + "=") for a in forwarded)

    # Smart production defaults for 2D EAGLE-3 + LLR when not explicitly specified by user.
    defaults: list[str] = []
    if not _has_flag("--speculative-algorithm"):
        defaults += ["--speculative-algorithm", "EAGLE3"]
    if not _has_flag("--speculative-num-steps"):
        defaults += ["--speculative-num-steps", "5"]
    if not _has_flag("--speculative-eagle-topk"):
        defaults += ["--speculative-eagle-topk", "4"]
    if not _has_flag("--speculative-num-draft-tokens"):
        defaults += ["--speculative-num-draft-tokens", "32"]
    if not _has_flag("--disable-overlap-schedule"):
        # Required so SGLang instantiates EAGLEWorker (which exposes full 2D tree verify/harvest).
        defaults += ["--disable-overlap-schedule"]

    return llr_args, [*forwarded, *defaults]


def _extract_model_path(forwarded: list[str]) -> str:
    for i, tok in enumerate(forwarded):
        if tok in ("--model-path", "--model") and i + 1 < len(forwarded):
            return forwarded[i + 1]
        if tok.startswith("--model-path="):
            return tok.split("=", 1)[1]
        if tok.startswith("--model="):
            return tok.split("=", 1)[1]
    return ""


def cli_main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    llr_args, forwarded = build_sglang_launch_args(raw_argv)

    corpus_path = llr_args.llr_corpus.strip()
    if llr_args.repo.strip() and not corpus_path:
        repo_dir = pathlib.Path(llr_args.repo).resolve()
        model_path = _extract_model_path(forwarded)
        if not model_path:
            raise SystemExit("[llr-sglang-serve] --repo requires --model-path so we can tokenize with the target tokenizer.")
        from transformers import AutoTokenizer
        from .repo_indexer import RepoCorpusIndexer

        print(f"[llr-sglang-serve] Indexing workspace {repo_dir} with tokenizer {model_path} ...", flush=True)
        tok = AutoTokenizer.from_pretrained(model_path)
        indexer = RepoCorpusIndexer(lambda txt: tok.encode(txt, add_special_tokens=False))
        stats = indexer.index_directory(repo_dir, max_files=500)
        tmp_out = pathlib.Path(tempfile.gettempdir()) / f"llr_sglang_corpus_{os.getpid()}.llr.json"
        indexer.save(tmp_out)
        corpus_path = str(tmp_out)
        print(
            f"[llr-sglang-serve] Indexed {stats.files_indexed}/{stats.files_scanned} files "
            f"({stats.total_tokens:,} tokens) in {stats.elapsed_ms:.1f} ms -> {corpus_path}",
            flush=True,
        )

    enable_sglang_llr_runtime(
        corpus_path=corpus_path or None,
        enable_fast_path=not llr_args.llr_disable_fastpath,
        enable_graft=not llr_args.llr_disable_graft,
        max_fastpath_depth=llr_args.llr_max_fp_depth,
        tenant_isolation=llr_args.llr_tenant_isolation,
    )

    print(
        f"[llr-sglang-serve] Launching SGLang 2D-Tree LLR server (100% lossless, zero-patch): "
        f"{' '.join(forwarded)}",
        flush=True,
    )
    from sglang.launch_server import run_server
    from sglang.srt.server_args import prepare_server_args

    server_args = prepare_server_args(forwarded)
    run_server(server_args)
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
