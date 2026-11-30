#!/usr/bin/env python3
"""Head-to-Head SGLang Native 2D EAGLE-3 Tree vs One-Click SGLang + LLR 2D-Tree Benchmark.

Benchmarks unmodified stock SGLang (0.5.10+) across concurrency levels B in {1, 4, 8}
on the EXACT SAME 32 balanced cold-corpus prompts (and optional 16-prompt workspace
repo-corpus suite) used in ``scripts/run_vllm_concurrent_bench.py``:
  - sglang_ar             : stock SGLang autoregressive decoding
  - sglang_eagle3_overlap : stock SGLang native 2D EAGLE-3 Tree (overlap schedule ON, default)
  - sglang_eagle3         : stock SGLang native 2D EAGLE-3 Tree (disable_overlap_schedule=True)
  - sglang_llr_2d         : One-Click zero-patch SGLang + LLR 2D-Tree (llr-sglang-serve hook)

Runs each mode in an isolated subprocess so GPU memory, CUDA graphs, and spawned
SGLang Scheduler worker hooks are 100% clean and reproducible.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

# Reuse exact prompt suites, bootstrap CI, parity, and provenance helpers from vLLM bench
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_vllm_concurrent_bench import (  # type: ignore[import-not-found]
    _build_32_mixed_prompts,
    _build_workspace_repo_prompts,
    _compute_parity,
    _format_prompts,
    _git_provenance,
    _hf_model_revision,
    _paired_bootstrap_ratio_ci,
    _percentile,
)


def _run_single_mode_worker(args: argparse.Namespace) -> int:
    """Subprocess entrypoint running a single SGLang engine mode cleanly."""
    mode = args.single_mode
    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    items = (
        _build_workspace_repo_prompts(REPO_ROOT)
        if args.workspace_suite
        else _build_32_mixed_prompts()
    )
    formatted_prompts = _format_prompts(items, args.model, use_chat_template=not args.no_chat_template)

    stats_file = pathlib.Path(f"/tmp/sglang_llr_stats_{mode}_{os.getpid()}.json")
    if stats_file.exists():
        stats_file.unlink()

    if mode == "sglang_llr_2d":
        from llr.plugins.sglang_plugin import enable_sglang_llr_runtime

        os.environ["SGLANG_LLR_STATS_FILE"] = str(stats_file)
        enable_sglang_llr_runtime(
            corpus_path=args.corpus_path.strip() or None,
            enable_fast_path=True,
            enable_graft=True,
            max_fastpath_depth=args.max_fp_depth,
            tenant_isolation=False,
        )
    else:
        os.environ["SGLANG_LLR_ENABLE"] = "0"

    import sglang as sgl

    engine_kwargs: dict[str, Any] = {
        "model_path": args.model,
        "dtype": args.dtype,
        "mem_fraction_static": args.mem_fraction_static,
        "disable_radix_cache": True,  # Fair cold-corpus comparison across repeated B sweeps
        "context_length": args.max_model_len,
        "attention_backend": args.attention_backend,
    }
    if mode == "sglang_ar":
        engine_kwargs["disable_overlap_schedule"] = False
    elif mode == "sglang_eagle3_overlap":
        engine_kwargs.update(
            {
                "speculative_algorithm": "EAGLE3",
                "speculative_draft_model_path": args.eagle3_model,
                "speculative_num_steps": args.spec_steps,
                "speculative_eagle_topk": args.spec_topk,
                "speculative_num_draft_tokens": args.spec_draft_tokens,
                "disable_overlap_schedule": False,
            }
        )
    elif mode in ("sglang_eagle3", "sglang_llr_2d"):
        engine_kwargs.update(
            {
                "speculative_algorithm": "EAGLE3",
                "speculative_draft_model_path": args.eagle3_model,
                "speculative_num_steps": args.spec_steps,
                "speculative_eagle_topk": args.spec_topk,
                "speculative_num_draft_tokens": args.spec_draft_tokens,
                "disable_overlap_schedule": True,
            }
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    print(f"\n=== [{mode}] Initializing SGLang Engine ({engine_kwargs}) ===", flush=True)
    t_init0 = time.perf_counter()
    engine = sgl.Engine(**engine_kwargs)
    init_s = time.perf_counter() - t_init0

    sp = {"temperature": args.temperature, "max_new_tokens": args.max_tokens}
    warmup_sp = {"temperature": args.temperature, "max_new_tokens": 32}
    # Warm up ALL evaluated batch sizes (e.g. B=1,4,8) identically across every mode
    # so Triton/CUDA kernels and dynamic shapes are compiled before timed waves start.
    for b_warm in sorted(set(batch_sizes), reverse=True):
        engine.generate(formatted_prompts[: min(b_warm, len(formatted_prompts))], warmup_sp)
    engine.generate(formatted_prompts[: min(4, len(formatted_prompts))], warmup_sp)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)

    by_batch: dict[str, Any] = {}
    saved_tokens_b1: list[list[int]] = []
    saved_tokens_b4: list[list[int]] = []

    try:
        for B in batch_sizes:
            # Flush SGLang KV cache + reset LLR cold-corpus state cleanly between B sweeps!
            try:
                engine.flush_cache()
            except Exception as exc:
                print(f"  [warn] flush_cache skipped: {exc}", flush=True)
            if stats_file.exists():
                stats_file.unlink()

            waves = [formatted_prompts[i : i + B] for i in range(0, len(formatted_prompts), B)]
            meta_waves = [items[i : i + B] for i in range(0, len(items), B)]

            wave_records: list[dict[str, Any]] = []
            e2e_ms_all: list[float] = []
            domain_stats: dict[str, dict[str, float]] = {}
            total_tokens = 0
            total_wall_s = 0.0
            total_spec_verifies = 0.0
            total_spec_accepted = 0.0
            all_tok_seqs: list[list[int]] = []

            for w_idx, (w_prompts, w_meta) in enumerate(zip(waves, meta_waves)):
                t0 = time.perf_counter()
                outs = engine.generate(w_prompts, sp)
                dt = time.perf_counter() - t0
                if isinstance(outs, dict):
                    outs = [outs]
                w_toks = 0
                w_e2es: list[float] = []
                for o, m in zip(outs, w_meta):
                    meta = o.get("meta_info") or {}
                    text = o.get("text", "")
                    tids = o.get("output_ids")
                    if tids is None:
                        tids = tok.encode(text, add_special_tokens=False)
                    tids = [int(t) for t in tids]
                    n_tok = int(meta.get("completion_tokens") or len(tids))
                    w_toks += n_tok
                    all_tok_seqs.append(tids)

                    sv_ct = float(meta.get("spec_verify_ct") or 0.0)
                    if sv_ct > 0:
                        total_spec_verifies += sv_ct
                        # SGLang counts spec_verify_ct decode verification passes; completion_tokens - 1
                        # tokens are produced across spec_verify_ct steps (+1 prefill token).
                        total_spec_accepted += max(0.0, float(n_tok - 1))

                    e2e_ms = float(meta.get("e2e_latency") or dt) * 1000.0
                    e2e_ms_all.append(e2e_ms)
                    w_e2es.append(e2e_ms)

                    if B == 1:
                        dom = m["domain"]
                        ds = domain_stats.setdefault(dom, {"tokens": 0.0, "wall_s": 0.0, "n": 0.0})
                        ds["tokens"] += n_tok
                        ds["wall_s"] += dt
                        ds["n"] += 1.0

                total_tokens += w_toks
                total_wall_s += dt
                wave_records.append(
                    {
                        "wave_idx": w_idx,
                        "batch_size": len(w_prompts),
                        "tokens": w_toks,
                        "wall_s": round(dt, 5),
                        "tps": round(w_toks / max(dt, 1e-9), 2),
                        "p95_e2e_ms": round(_percentile(w_e2es, 95), 2),
                    }
                )

            # Trigger stats dump on flush after sweep
            llr_2d_stats = None
            if mode == "sglang_llr_2d":
                try:
                    engine.flush_cache()
                except Exception:
                    pass
                if stats_file.exists():
                    try:
                        llr_2d_stats = json.loads(stats_file.read_text(encoding="utf-8"))
                    except Exception:
                        pass

            if B == 1:
                saved_tokens_b1 = all_tok_seqs
            if B == 4:
                saved_tokens_b4 = all_tok_seqs

            agg_tps = total_tokens / max(total_wall_s, 1e-9)
            tau = (total_spec_accepted / total_spec_verifies) if total_spec_verifies > 0 else 1.0
            per_dom_summary = {
                d: {
                    "n": int(v["n"]),
                    "tokens": int(v["tokens"]),
                    "wall_s": round(v["wall_s"], 4),
                    "tps": round(v["tokens"] / max(v["wall_s"], 1e-9), 2),
                }
                for d, v in domain_stats.items()
            }
            by_batch[str(B)] = {
                "batch_size": B,
                "num_requests": len(formatted_prompts),
                "num_waves": len(waves),
                "total_tokens": total_tokens,
                "total_wall_s": round(total_wall_s, 4),
                "agg_tps": round(agg_tps, 2),
                "per_req_tps": round(agg_tps / B, 2),
                "e2e_mean_ms": round(float(np.mean(e2e_ms_all)), 2),
                "e2e_p50_ms": round(_percentile(e2e_ms_all, 50), 2),
                "e2e_p95_ms": round(_percentile(e2e_ms_all, 95), 2),
                "spec_metrics": {
                    "spec_verify_ct": total_spec_verifies,
                    "tau": round(tau, 4),
                },
                "llr_2d_stats": llr_2d_stats,
                "domain_breakdown_b1": per_dom_summary if B == 1 else None,
                "waves": wave_records,
            }
            print(
                f"  [{mode}] B={B:2d}: agg={agg_tps:7.1f} tok/s | tau={tau:.3f} | "
                f"E2E_p95={by_batch[str(B)]['e2e_p95_ms']:.1f}ms | wall={total_wall_s:.2f}s (toks={total_tokens})"
                + (f" | llr_2d={llr_2d_stats}" if llr_2d_stats else ""),
                flush=True,
            )
    finally:
        try:
            engine.shutdown()
        except Exception:
            pass

    out_payload = {
        "mode": mode,
        "engine_kwargs": engine_kwargs,
        "engine_init_s": round(init_s, 2),
        "by_batch": by_batch,
        "tokens_b1": saved_tokens_b1,
        "tokens_b4": saved_tokens_b4,
    }
    pathlib.Path(args.single_out).write_text(json.dumps(out_payload), encoding="utf-8")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SGLang 2D-Tree EAGLE-3 vs One-Click LLR 2D-Tree Benchmark.")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--eagle3-model", default="Tengyunw/qwen3_8b_eagle3")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--batch-sizes", default="1,4,8")
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--mem-fraction-static", type=float, default=0.82)
    parser.add_argument("--attention-backend", default="flashinfer")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--spec-steps", type=int, default=5)
    parser.add_argument("--spec-topk", type=int, default=4)
    parser.add_argument("--spec-draft-tokens", type=int, default=48)
    parser.add_argument("--max-fp-depth", type=int, default=24)
    parser.add_argument("--methods", default="sglang_ar,sglang_eagle3_overlap,sglang_eagle3,sglang_llr_2d")
    parser.add_argument("--corpus-path", default="")
    parser.add_argument("--workspace-suite", action="store_true")
    parser.add_argument("--no-chat-template", action="store_true")
    parser.add_argument("--out", default="results/sglang_2d_tree_bench.json")
    # Internal subprocess flags
    parser.add_argument("--single-mode", default="")
    parser.add_argument("--single-out", default="")
    args = parser.parse_args()

    if args.single_mode:
        return _run_single_mode_worker(args)

    corpus_path = args.corpus_path.strip()
    corpus_meta: dict[str, Any] | None = None
    if args.workspace_suite and not corpus_path:
        from transformers import AutoTokenizer
        from llr.plugins.repo_indexer import RepoCorpusIndexer

        tok = AutoTokenizer.from_pretrained(args.model)
        tmp_corpus = pathlib.Path("/tmp/llr_sglang_workspace_corpus.llr.json")
        indexer = RepoCorpusIndexer(lambda txt: tok.encode(txt, add_special_tokens=False))
        stats = indexer.index_directory(REPO_ROOT / "llr", max_files=64)
        indexer.save(tmp_corpus)
        corpus_path = str(tmp_corpus)
        corpus_meta = {
            "corpus_path": corpus_path,
            "indexed_dir": str(REPO_ROOT / "llr"),
            "files_scanned": stats.files_scanned,
            "files_indexed": stats.files_indexed,
            "total_tokens": stats.total_tokens,
            "elapsed_ms": stats.elapsed_ms,
        }
        print(f"[sglang-workspace] Pre-indexed LLR repo -> {corpus_meta}", flush=True)

    methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()]
    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]

    results: dict[str, Any] = {}
    tokens_b1: dict[str, list[list[int]]] = {}
    tokens_b4: dict[str, list[list[int]]] = {}

    for m in methods:
        tmp_out = pathlib.Path(f"/tmp/sglang_mode_{m}_{os.getpid()}.json")
        if tmp_out.exists():
            tmp_out.unlink()
        cmd = [
            sys.executable,
            "-u",
            str(pathlib.Path(__file__).resolve()),
            "--model", args.model,
            "--eagle3-model", args.eagle3_model,
            "--dtype", args.dtype,
            "--batch-sizes", args.batch_sizes,
            "--max-tokens", str(args.max_tokens),
            "--max-model-len", str(args.max_model_len),
            "--mem-fraction-static", str(args.mem_fraction_static),
            "--attention-backend", args.attention_backend,
            "--temperature", str(args.temperature),
            "--spec-steps", str(args.spec_steps),
            "--spec-topk", str(args.spec_topk),
            "--spec-draft-tokens", str(args.spec_draft_tokens),
            "--max-fp-depth", str(args.max_fp_depth),
            "--single-mode", m,
            "--single-out", str(tmp_out),
        ]
        if corpus_path:
            cmd += ["--corpus-path", corpus_path]
        if args.workspace_suite:
            cmd.append("--workspace-suite")
        if args.no_chat_template:
            cmd.append("--no-chat-template")

        r = subprocess.run(cmd, check=False)
        if r.returncode != 0 or not tmp_out.exists():
            raise RuntimeError(f"SGLang worker subprocess failed for mode={m} (rc={r.returncode})")
        data = json.loads(tmp_out.read_text(encoding="utf-8"))
        tokens_b1[m] = data.pop("tokens_b1", [])
        tokens_b4[m] = data.pop("tokens_b4", [])
        results[m] = data
        tmp_out.unlink(missing_ok=True)

    # Paired bootstrap speedups vs AR, vs sglang_eagle3, and vs sglang_eagle3_overlap
    comparisons: dict[str, Any] = {}
    for B in batch_sizes:
        bkey = str(B)
        comp_b: dict[str, Any] = {}
        refs = {
            rname: [w["wall_s"] for w in results[rname]["by_batch"][bkey]["waves"]]
            for rname in ("sglang_ar", "sglang_eagle3", "sglang_eagle3_overlap")
            if rname in results
        }
        for m in methods:
            m_waves = [w["wall_s"] for w in results[m]["by_batch"][bkey]["waves"]]
            entry: dict[str, Any] = {
                "agg_tps": results[m]["by_batch"][bkey]["agg_tps"],
                "tau": results[m]["by_batch"][bkey]["spec_metrics"]["tau"],
                "e2e_p95_ms": results[m]["by_batch"][bkey]["e2e_p95_ms"],
            }
            for rname, rwaves in refs.items():
                if m != rname:
                    entry[f"speedup_vs_{rname}"] = _paired_bootstrap_ratio_ci(rwaves, m_waves)
            comp_b[m] = entry
        comparisons[bkey] = comp_b

    parity: dict[str, Any] = {}
    for label, tdict in [("B1", tokens_b1), ("B4", tokens_b4)]:
        if not any(tdict.values()):
            continue
        p_grp: dict[str, Any] = {}
        for ref_k in ("sglang_ar", "sglang_eagle3", "sglang_eagle3_overlap"):
            if ref_k in tdict and tdict[ref_k]:
                for m in methods:
                    if m != ref_k and tdict.get(m):
                        p_grp[f"{m}_vs_{ref_k}"] = _compute_parity(tdict[ref_k], tdict[m])
        parity[label] = p_grp

    import sglang as sgl

    payload = {
        "provenance": {
            **_git_provenance(REPO_ROOT),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "gpu_vram_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            if torch.cuda.is_available()
            else 0.0,
            "sglang_version": getattr(sgl, "__version__", "unknown"),
            "torch_version": torch.__version__,
            "model_id": args.model,
            "hf_model_revision": _hf_model_revision(args.model),
            "eagle3_model": args.eagle3_model,
            "dtype": args.dtype,
            "spec_steps": args.spec_steps,
            "spec_topk": args.spec_topk,
            "spec_draft_tokens": args.spec_draft_tokens,
            "max_fp_depth": args.max_fp_depth,
            "attention_backend": args.attention_backend,
            "max_tokens": args.max_tokens,
            "max_model_len": args.max_model_len,
            "temperature": args.temperature,
            "suite": "workspace_repo_16" if args.workspace_suite else "mixed_32_cold",
            "corpus_meta": corpus_meta,
            "batch_sizes": batch_sizes,
            "disable_radix_cache": True,
        },
        "comparisons": comparisons,
        "parity": parity,
        "results": results,
    }

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n================ SGLANG 2D-TREE SUMMARY ================", flush=True)
    for B in batch_sizes:
        bkey = str(B)
        print(f"\n--- Concurrency B = {B} ---", flush=True)
        for m in methods:
            c = comparisons[bkey][m]
            vs_e3 = (
                f"{c['speedup_vs_sglang_eagle3']['ratio']:.3f}x [{c['speedup_vs_sglang_eagle3']['ci95_low']:.3f}, {c['speedup_vs_sglang_eagle3']['ci95_high']:.3f}]"
                if "speedup_vs_sglang_eagle3" in c
                else "-"
            )
            vs_ov = (
                f"{c['speedup_vs_sglang_eagle3_overlap']['ratio']:.3f}x [{c['speedup_vs_sglang_eagle3_overlap']['ci95_low']:.3f}, {c['speedup_vs_sglang_eagle3_overlap']['ci95_high']:.3f}]"
                if "speedup_vs_sglang_eagle3_overlap" in c
                else "-"
            )
            print(
                f"  {m:22s} | {c['agg_tps']:7.1f} tok/s | tau={c['tau']:.3f} | vs e3={vs_e3:24s} | vs e3_ov={vs_ov:24s} | E2E_p95={c['e2e_p95_ms']:.0f}ms",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
