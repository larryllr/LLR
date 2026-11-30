#!/usr/bin/env python3
"""Held-Out Third-Party Repository Benchmark with Same-Repo Suffix Control,
Controlled Attribution Ablation, and Automated AST Structural Verification.

Addresses repository-benchmark attribution cleanly:
  1. Uses a 100% held-out third-party open-source repository (`starlette`, installed via pip,
     never involved in LLR development) with pinned version & package path logged.
  2. Extracts all 16 self-contained functions/methods (10..22 lines each) dynamically via
     `ast.parse()` — zero hardcoded line numbers and zero mismatched slices.
  3. Uses `max_tokens=320` so outputs can finish below the generation length cap instead of
     truncating at 160.
  4. Verifies every generated completion via automated AST structural checks
     (`syntax_valid/16`, `patch_pass/16`, `<max_tokens` completion rate, and exact token parity);
     full upstream unit-test execution against patched repository files remains separate future work.
  5. Separates every attribution axis cleanly on the exact same held-out repo & model:
     - vLLM (`--engine vllm`):
         * `eagle3_k8`                  : stock vLLM EAGLE-3 (no repo index)
         * `suffix_repo_k16`            : strong same-repo GPU SuffixDecoding baseline
                                          (`enable_regraft=False, enable_ngram_bank=False` + repo)
         * `llr_repo_k16`               : zero-draft LLR (`regraft + 3-gram bank` + same repo)
         * `llr_eagle3_nocorpus_k16`    : `LLREagle3` v3 WITHOUT external repo (prompt-only)
         * `llr_eagle3_repo_nograft_k16`: `LLREagle3` v3 WITH repo, NO regraft/bank
         * `llr_eagle3_repo_k16`        : Full `LLREagle3` v3 WITH repo (FP8 + Fast-Path + Regraft + Bank)
     - SGLang (`--engine sglang`, `sglang==0.5.23` `EAGLEWorkerV2`, `D=32`):
         * `sglang_eagle3_overlap`      : stock SGLang 2D EAGLE-3 (overlap ON)
         * `sglang_llr_2d_nocorpus`     : SGLang 2D-Tree LLR WITHOUT external repo (prompt-only)
         * `sglang_llr_2d_repo_nograft` : SGLang 2D-Tree LLR WITH repo, graft OFF (pure 2D Fast-Path)
         * `sglang_llr_2d_repo`         : Full SGLang 2D-Tree LLR WITH repo (Fast-Path + 2D Grafting)
"""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import os
import pathlib
import re
import subprocess
import sys
import textwrap
import time
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_vllm_concurrent_bench import (  # type: ignore[import-not-found]
    _compute_parity,
    _format_prompts,
    _git_provenance,
    _hf_model_revision,
    _paired_bootstrap_ratio_ci,
    _percentile,
)


def build_heldout_repo_tasks(pkg_name: str = "starlette", max_tasks: int = 16) -> tuple[pathlib.Path, str, list[dict[str, Any]]]:
    """Dynamically extract `max_tasks` clean, AST-verifiable editing tasks from a third-party package."""
    mod = importlib.import_module(pkg_name)
    pkg_dir = pathlib.Path(mod.__file__).resolve().parent
    pkg_ver = str(getattr(mod, "__version__", "unknown"))

    raw_cands: list[dict[str, Any]] = []
    seen_funcs: set[str] = set()
    for f in sorted(pkg_dir.rglob("*.py")):
        src = f.read_text(encoding="utf-8", errors="ignore")
        lines = src.splitlines()
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name.startswith("__") or not hasattr(node, "end_lineno"):
                continue
            nlines = node.end_lineno - node.lineno + 1
            if not (10 <= nlines <= 22):
                continue
            key = f"{f.name}:{node.name}"
            if key in seen_funcs:
                continue
            arg_names = [a.arg for a in node.args.args if a.arg not in ("self", "cls")]
            kw_names = {a.arg for a in node.args.kwonlyargs}
            all_names: dict[str, int] = {}
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name):
                    all_names[sub.id] = all_names.get(sub.id, 0) + 1
            good_args = [a for a in arg_names if all_names.get(a, 0) >= 2 and len(a) >= 3]
            if not good_args:
                continue
            snippet = textwrap.dedent("\n".join(lines[node.lineno - 1 : node.end_lineno]))
            # Verify standalone dedented snippet parses cleanly!
            try:
                ast.parse(snippet)
            except SyntaxError:
                continue
            seen_funcs.add(key)
            raw_cands.append(
                {
                    "rel_file": f.relative_to(pkg_dir).as_posix(),
                    "func_name": node.name,
                    "nlines": nlines,
                    "snippet": snippet,
                    "target_arg": good_args[0],
                    "existing_kwargs": sorted(kw_names),
                    "stmt_count": len(node.body),
                }
            )

    if len(raw_cands) < max_tasks:
        raise RuntimeError(f"Only found {len(raw_cands)} clean AST candidates in {pkg_name} (need {max_tasks})")

    tasks: list[dict[str, Any]] = []
    for idx, c in enumerate(raw_cands[:max_tasks]):
        fn = c["func_name"]
        snippet = c["snippet"]
        if idx % 2 == 0:
            old_arg = c["target_arg"]
            new_arg = f"{old_arg}_val" if not old_arg.endswith("_val") else f"target_{old_arg}"
            prompt = (
                f"Refactor the Python function `{fn}` (from `{pkg_name}/{c['rel_file']}`) by renaming "
                f"parameter `{old_arg}` to `{new_arg}` everywhere in its signature and body while "
                f"keeping all logic and formatting identical. Output ONLY the updated Python function in a ```python block.\n"
                f"```python\n{snippet}\n```"
            )
            tasks.append(
                {
                    "id": f"ho_rename_{idx // 2}",
                    "domain": "heldout_rename",
                    "rel_file": c["rel_file"],
                    "func_name": fn,
                    "task_kind": "rename_param",
                    "old_name": old_arg,
                    "new_name": new_arg,
                    "orig_stmts": c["stmt_count"],
                    "orig_code": snippet,
                    "prompt": prompt,
                }
            )
        else:
            add_kw = "strict_mode" if "strict_mode" not in c["existing_kwargs"] else "validate_input"
            prompt = (
                f"Update the Python function `{fn}` (from `{pkg_name}/{c['rel_file']}`) by adding a "
                f"keyword-only parameter `{add_kw}: bool = False` to its signature while preserving "
                f"the entire function body unchanged. Output ONLY the updated Python function in a ```python block.\n"
                f"```python\n{snippet}\n```"
            )
            tasks.append(
                {
                    "id": f"ho_addkw_{idx // 2}",
                    "domain": "heldout_addkw",
                    "rel_file": c["rel_file"],
                    "func_name": fn,
                    "task_kind": "add_kwarg",
                    "added_kw": add_kw,
                    "added_kw_type": "bool",
                    "added_kw_default": False,
                    "orig_stmts": c["stmt_count"],
                    "orig_code": snippet,
                    "prompt": prompt,
                }
            )
    return pkg_dir, pkg_ver, tasks


def extract_code_block(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    code = m.group(1) if m else text
    return textwrap.dedent(code).strip()


def _parse_single_func(code: str, func_name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for nd in tree.body:
        if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef)) and nd.name == func_name:
            return nd
    return None


def _rename_name_nodes(stmts: list[ast.stmt], old_name: str, new_name: str) -> list[str]:
    class _Renamer(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if node.id == old_name:
                return ast.copy_location(ast.Name(id=new_name, ctx=node.ctx), node)
            return node

    import copy

    cloned = [copy.deepcopy(s) for s in stmts]
    transformed = [_Renamer().visit(s) for s in cloned]
    return [ast.dump(s) for s in transformed]


def _normalize_kwonly_pairs(args: ast.arguments, expected_type: str | None = None, added_kw: str | None = None) -> list[tuple[str, str, str]]:
    """Return canonical sorted (arg_name, arg_dump, default_dump) tuples for kwonlyargs."""
    import copy

    out: list[tuple[str, str, str]] = []
    for idx, kw in enumerate(args.kwonlyargs):
        kw_copy = copy.deepcopy(kw)
        if (
            added_kw is not None
            and expected_type is not None
            and kw_copy.arg == added_kw
            and isinstance(kw_copy.annotation, ast.Constant)
            and kw_copy.annotation.value == expected_type
        ):
            kw_copy.annotation = ast.Name(id=expected_type, ctx=ast.Load())
        default_node = args.kw_defaults[idx] if idx < len(args.kw_defaults) else None
        out.append((kw_copy.arg, ast.dump(kw_copy), ast.dump(default_node) if default_node is not None else "NONE"))
    out.sort(key=lambda t: t[0])
    return out


def _non_kwonly_sig_dump(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[str, list[str], list[str], str, str, list[str], str]:
    a = fn.args
    return (
        type(fn).__name__,
        [ast.dump(x) for x in a.posonlyargs],
        [ast.dump(x) for x in a.args],
        ast.dump(a.vararg) if a.vararg is not None else "NONE",
        ast.dump(a.kwarg) if a.kwarg is not None else "NONE",
        [ast.dump(x) for x in a.defaults],
        ast.dump(fn.returns) if fn.returns is not None else "NONE",
    )


def verify_patch_completion(text: str, task: dict[str, Any]) -> dict[str, bool]:
    """Automated AST structural check for held-out repository edit completions.

    Enforces exact task metadata contracts against the original function AST:
      - `rename_param`: applies ONLY `old_name -> new_name` to the original function's
        signature and body and checks exact full-signature and body AST equivalence.
      - `add_kwarg`: appends ONLY `added_kw: bool = False` (`task["added_kw_default"]`)
        to the original function's `kwonlyargs` and checks exact full-signature (no
        extra/dropped parameters) and body AST equivalence.
    """
    import copy

    code = extract_code_block(text)
    if not code:
        return {"syntax_valid": False, "func_found": False, "patch_pass": False}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"syntax_valid": False, "func_found": False, "patch_pass": False}

    target_fn = None
    for nd in tree.body:
        if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef)) and nd.name == task["func_name"]:
            target_fn = nd
            break
    if target_fn is None:
        return {"syntax_valid": True, "func_found": False, "patch_pass": False}

    orig_code = task.get("orig_code") or extract_code_block(task.get("prompt", ""))
    orig_fn = _parse_single_func(orig_code, task["func_name"]) if orig_code else None

    # Reject trivially stubbed bodies (e.g., repeated `pass` / `return None`)
    non_trivial_stmts = [
        s
        for s in target_fn.body
        if not isinstance(s, ast.Pass)
        and not (
            isinstance(s, ast.Return)
            and (s.value is None or (isinstance(s.value, ast.Constant) and s.value.value is None))
        )
    ]
    body_ok = (
        len(target_fn.body) >= max(1, int(task["orig_stmts"] * 0.6))
        and len(non_trivial_stmts) >= max(1, int(task["orig_stmts"] * 0.5))
    )
    if not body_ok:
        return {"syntax_valid": True, "func_found": True, "patch_pass": False}

    if task["task_kind"] == "rename_param":
        old_n = task["old_name"]
        new_n = task["new_name"]
        all_arg_names = (
            [a.arg for a in target_fn.args.posonlyargs]
            + [a.arg for a in target_fn.args.args]
            + [a.arg for a in target_fn.args.kwonlyargs]
        )
        body_names = [n.id for st in target_fn.body for n in ast.walk(st) if isinstance(n, ast.Name)]
        sig_ok = (new_n in all_arg_names) and (old_n not in all_arg_names)
        refs_ok = (old_n not in body_names) and (body_names.count(new_n) >= 2)
        if orig_fn is not None:
            exp_fn = copy.deepcopy(orig_fn)
            for a in exp_fn.args.posonlyargs + exp_fn.args.args + exp_fn.args.kwonlyargs:
                if a.arg == old_n:
                    a.arg = new_n
            if exp_fn.args.vararg is not None and exp_fn.args.vararg.arg == old_n:
                exp_fn.args.vararg.arg = new_n
            if exp_fn.args.kwarg is not None and exp_fn.args.kwarg.arg == old_n:
                exp_fn.args.kwarg.arg = new_n
            full_sig_match = (
                _non_kwonly_sig_dump(target_fn) == _non_kwonly_sig_dump(exp_fn)
                and _normalize_kwonly_pairs(target_fn.args) == _normalize_kwonly_pairs(exp_fn.args)
            )
            expected_body = _rename_name_nodes(orig_fn.body, old_n, new_n)
            actual_body = [ast.dump(s) for s in target_fn.body]
            body_match = actual_body == expected_body
        else:
            full_sig_match = True
            body_match = True
        passed = sig_ok and refs_ok and full_sig_match and body_match
        return {"syntax_valid": True, "func_found": True, "patch_pass": bool(passed)}

    if task["task_kind"] == "add_kwarg":
        add_kw = task["added_kw"]
        expected_default = task.get("added_kw_default", False)
        expected_type = task.get("added_kw_type", "bool")
        kw_args = target_fn.args.kwonlyargs
        kw_names = [a.arg for a in kw_args]
        if add_kw not in kw_names:
            return {"syntax_valid": True, "func_found": True, "patch_pass": False}
        kw_idx = kw_names.index(add_kw)
        kw_arg = kw_args[kw_idx]
        kw_default = (
            target_fn.args.kw_defaults[kw_idx]
            if kw_idx < len(target_fn.args.kw_defaults)
            else None
        )
        default_ok = (
            isinstance(kw_default, ast.Constant)
            and type(kw_default.value) is type(expected_default)
            and kw_default.value == expected_default
        )
        ann = kw_arg.annotation
        type_ok = (
            (isinstance(ann, ast.Name) and ann.id == expected_type)
            or (isinstance(ann, ast.Constant) and ann.value == expected_type)
        )
        if orig_fn is not None:
            exp_fn = copy.deepcopy(orig_fn)
            exp_fn.args.kwonlyargs.append(
                ast.arg(arg=add_kw, annotation=ast.Name(id=expected_type, ctx=ast.Load()))
            )
            exp_fn.args.kw_defaults.append(ast.Constant(value=expected_default))
            full_sig_match = (
                _non_kwonly_sig_dump(target_fn) == _non_kwonly_sig_dump(exp_fn)
                and _normalize_kwonly_pairs(target_fn.args, expected_type, add_kw)
                == _normalize_kwonly_pairs(exp_fn.args, expected_type, add_kw)
            )
            body_match = [ast.dump(s) for s in target_fn.body] == [ast.dump(s) for s in orig_fn.body]
        else:
            full_sig_match = True
            body_match = True
        passed = default_ok and type_ok and full_sig_match and body_match
        return {"syntax_valid": True, "func_found": True, "patch_pass": bool(passed)}

    return {"syntax_valid": True, "func_found": True, "patch_pass": False}


def _run_vllm_mode_worker(args: argparse.Namespace) -> int:
    import gc
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from llr.plugins.vllm_plugin import register_vllm_speculative_methods

    register_vllm_speculative_methods()
    pkg_dir, pkg_ver, tasks = build_heldout_repo_tasks(args.pkg, max_tasks=16)
    formatted_prompts = _format_prompts(tasks, args.model, use_chat_template=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    prompt_lens = [len(tok.encode(p, add_special_tokens=False)) for p in formatted_prompts]
    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    mode = args.single_mode
    corpus_path = args.corpus_path.strip()

    # Clear env vars cleanly first
    for k in ("VLLM_LLR_CORPUS_PATH", "VLLM_LLR_QUANTIZE_DRAFT_FP8", "VLLM_LLR_EAGLE_STEPS", "VLLM_LLR_ADAPTIVE_VERIF"):
        os.environ.pop(k, None)

    spec_cfg: dict[str, Any]
    if mode == "eagle3_k8":
        spec_cfg = {"method": "eagle3", "model": args.eagle3_model, "num_speculative_tokens": 8}
    elif mode == "suffix_repo_k16":
        os.environ["VLLM_LLR_CORPUS_PATH"] = corpus_path
        spec_cfg = {
            "method": "llr",
            "num_speculative_tokens": 16,
            "speculator_options": {
                "enable_regraft": False,
                "enable_ngram_bank": False,
                "corpus_path": corpus_path,
            },
        }
    elif mode == "llr_repo_k16":
        os.environ["VLLM_LLR_CORPUS_PATH"] = corpus_path
        spec_cfg = {
            "method": "llr",
            "num_speculative_tokens": 16,
            "speculator_options": {
                "enable_regraft": True,
                "enable_ngram_bank": True,
                "corpus_path": corpus_path,
            },
        }
    elif mode == "llr_eagle3_nocorpus_k16":
        os.environ["VLLM_LLR_QUANTIZE_DRAFT_FP8"] = "1"
        spec_cfg = {
            "method": "llr_eagle3",
            "model": args.eagle3_model,
            "num_speculative_tokens": 16,
            "speculator_options": {
                "eagle_steps": 4,
                "quantize_draft_fp8": True,
                "enable_regraft": True,
                "enable_ngram_bank": True,
            },
        }
    elif mode == "llr_eagle3_repo_nograft_k16":
        os.environ["VLLM_LLR_CORPUS_PATH"] = corpus_path
        os.environ["VLLM_LLR_QUANTIZE_DRAFT_FP8"] = "1"
        spec_cfg = {
            "method": "llr_eagle3",
            "model": args.eagle3_model,
            "num_speculative_tokens": 16,
            "speculator_options": {
                "eagle_steps": 4,
                "quantize_draft_fp8": True,
                "enable_regraft": False,
                "enable_ngram_bank": False,
                "corpus_path": corpus_path,
            },
        }
    elif mode == "llr_eagle3_repo_k16":
        os.environ["VLLM_LLR_CORPUS_PATH"] = corpus_path
        os.environ["VLLM_LLR_QUANTIZE_DRAFT_FP8"] = "1"
        spec_cfg = {
            "method": "llr_eagle3",
            "model": args.eagle3_model,
            "num_speculative_tokens": 16,
            "speculator_options": {
                "eagle_steps": 4,
                "quantize_draft_fp8": True,
                "enable_regraft": True,
                "enable_ngram_bank": True,
                "corpus_path": corpus_path,
            },
        }
    else:
        raise ValueError(f"Unknown vLLM mode: {mode}")

    print(f"\n=== [vLLM held-out: {mode}] spec_cfg={spec_cfg} ===", flush=True)
    llm = LLM(
        model=args.model,
        dtype=args.dtype,
        gpu_memory_utilization=args.gpu_mem_util,
        max_model_len=args.max_model_len,
        max_num_seqs=max(batch_sizes),
        enable_prefix_caching=False,
        disable_log_stats=False,
        speculative_config=spec_cfg,
    )

    from run_vllm_concurrent_bench import (
        _diff_spec_counters,
        _read_vllm_spec_counters,
        _worker_get_llr_stats,
        _worker_reset_speculator,
    )

    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    warm_sp = SamplingParams(temperature=0.0, max_tokens=24)
    for bw in sorted(set(batch_sizes), reverse=True):
        llm.generate(formatted_prompts[:bw], warm_sp, use_tqdm=False)

    by_batch: dict[str, Any] = {}
    saved_tokens_b1: list[list[int]] = []
    saved_tokens_b4: list[list[int]] = []
    try:
        for B in batch_sizes:
            try:
                llm.collective_rpc(_worker_reset_speculator)
            except Exception as e:
                print(f"  [warn] speculator reset_state RPC skipped: {e}", flush=True)
            llm.reset_prefix_cache()
            c_before = _read_vllm_spec_counters()

            waves = [formatted_prompts[i : i + B] for i in range(0, len(formatted_prompts), B)]
            task_waves = [tasks[i : i + B] for i in range(0, len(tasks), B)]
            wave_records = []
            ttft_ms_all: list[float] = []
            e2e_ms_all: list[float] = []
            total_tokens = 0
            total_wall_s = 0.0
            all_tok_seqs: list[list[int]] = []
            patch_checks: list[dict[str, Any]] = []

            for wi, (wp, wt) in enumerate(zip(waves, task_waves)):
                t0 = time.perf_counter()
                outs = llm.generate(wp, sp, use_tqdm=False)
                dt = time.perf_counter() - t0
                wtoks = 0
                for o, tk in zip(outs, wt):
                    comp = o.outputs[0]
                    tids = list(comp.token_ids)
                    wtoks += len(tids)
                    all_tok_seqs.append(tids)
                    chk = verify_patch_completion(comp.text, tk)
                    chk["id"] = tk["id"]
                    chk["tokens"] = len(tids)
                    chk["eos_complete"] = len(tids) < args.max_tokens
                    patch_checks.append(chk)
                    m = getattr(o, "metrics", None)
                    ttft_ms = None
                    e2e_ms = None
                    if m is not None:
                        ftl = getattr(m, "first_token_latency", None)
                        if ftl is not None and ftl > 0:
                            ttft_ms = float(ftl) * 1000.0
                        elif getattr(m, "first_token_ts", None) and getattr(m, "arrival_time", None):
                            diff = float(m.first_token_ts) - float(m.arrival_time)
                            if diff > 0:
                                ttft_ms = diff * 1000.0
                        if getattr(m, "last_token_ts", None) and getattr(m, "arrival_time", None):
                            diff = float(m.last_token_ts) - float(m.arrival_time)
                            if diff > 0:
                                e2e_ms = diff * 1000.0
                    if ttft_ms is not None:
                        ttft_ms_all.append(ttft_ms)
                    e2e_ms_all.append(e2e_ms if e2e_ms is not None else dt * 1000.0)
                total_tokens += wtoks
                total_wall_s += dt
                wave_records.append({"wave_idx": wi, "tokens": wtoks, "wall_s": round(dt, 5), "tps": round(wtoks / max(dt, 1e-9), 2)})

            c_after = _read_vllm_spec_counters()
            spec_diff = _diff_spec_counters(c_after, c_before)
            tau = float(spec_diff.get("tau", 1.0))
            llr_stats = None
            if "llr" in mode or "suffix_repo" in mode:
                try:
                    st_list = llm.collective_rpc(_worker_get_llr_stats)
                    llr_stats = next((x for x in (st_list or []) if isinstance(x, dict)), None)
                except Exception:
                    llr_stats = None

            if B == 1:
                saved_tokens_b1 = all_tok_seqs
            if B == 4:
                saved_tokens_b4 = all_tok_seqs

            agg_tps = total_tokens / max(total_wall_s, 1e-9)
            n_syn = sum(1 for c in patch_checks if c["syntax_valid"])
            n_pass = sum(1 for c in patch_checks if c["patch_pass"])
            n_eos = sum(1 for c in patch_checks if c["eos_complete"])
            by_batch[str(B)] = {
                "batch_size": B,
                "total_tokens": total_tokens,
                "total_wall_s": round(total_wall_s, 4),
                "agg_tps": round(agg_tps, 2),
                "tau": round(tau, 4),
                "ttft_p50_ms": round(_percentile(ttft_ms_all, 50), 2) if ttft_ms_all else 0.0,
                "e2e_p95_ms": round(_percentile(e2e_ms_all, 95), 2),
                "syntax_valid": f"{n_syn}/{len(patch_checks)}",
                "patch_pass": f"{n_pass}/{len(patch_checks)}",
                "eos_complete": f"{n_eos}/{len(patch_checks)}",
                "llr_gpu_stats": llr_stats,
                "waves": wave_records,
                "patch_checks": patch_checks if B == 1 else None,
            }
            print(
                f"  [{mode:28s}] B={B}: {agg_tps:6.1f} tok/s | tau={tau:.3f} | "
                f"TTFT_p50={by_batch[str(B)]['ttft_p50_ms']:.1f}ms | E2E_p95={by_batch[str(B)]['e2e_p95_ms']:.1f}ms | "
                f"syntax={n_syn}/16 patch={n_pass}/16 eos={n_eos}/16 | stats={llr_stats}",
                flush=True,
            )
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pathlib.Path(args.single_out).write_text(
        json.dumps(
            {
                "mode": mode,
                "prompt_len_mean": round(float(np.mean(prompt_lens)), 1),
                "prompt_len_max": int(max(prompt_lens)),
                "by_batch": by_batch,
                "tokens_b1": saved_tokens_b1,
                "tokens_b4": saved_tokens_b4,
            }
        ),
        encoding="utf-8",
    )
    return 0


def _run_sglang_mode_worker(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    pkg_dir, pkg_ver, tasks = build_heldout_repo_tasks(args.pkg, max_tasks=16)
    formatted_prompts = _format_prompts(tasks, args.model, use_chat_template=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    prompt_lens = [len(tok.encode(p, add_special_tokens=False)) for p in formatted_prompts]
    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    mode = args.single_mode
    corpus_path = args.corpus_path.strip()

    stats_file = pathlib.Path(f"/tmp/sglang_ho_stats_{mode}_{os.getpid()}.json")
    stats_file.unlink(missing_ok=True)

    if mode != "sglang_eagle3_overlap":
        from llr.plugins.sglang_plugin import enable_sglang_llr_runtime

        os.environ["SGLANG_LLR_STATS_FILE"] = str(stats_file)
        enable_sglang_llr_runtime(
            corpus_path=corpus_path if ("repo" in mode) else None,
            enable_fast_path=True,
            enable_graft=("nograft" not in mode),
            max_fastpath_depth=24,
            tenant_isolation=False,
        )
    else:
        os.environ["SGLANG_LLR_ENABLE"] = "0"

    import sglang as sgl

    ek: dict[str, Any] = {
        "model_path": args.model,
        "dtype": args.dtype,
        "mem_fraction_static": 0.81,
        "disable_radix_cache": True,
        "context_length": args.max_model_len,
        "attention_backend": "triton",
        "speculative_algorithm": "EAGLE3",
        "speculative_draft_model_path": args.eagle3_model,
        "speculative_num_steps": 5,
        "speculative_eagle_topk": 4,
        "speculative_num_draft_tokens": 32,
        "disable_overlap_schedule": (mode != "sglang_eagle3_overlap"),
    }
    print(f"\n=== [SGLang held-out: {mode}] ===", flush=True)
    engine = sgl.Engine(**ek)
    sp = {"temperature": 0.0, "max_new_tokens": args.max_tokens}
    warm_sp = {"temperature": 0.0, "max_new_tokens": 24}
    for bw in sorted(set(batch_sizes), reverse=True):
        engine.generate(formatted_prompts[:bw], warm_sp)

    by_batch: dict[str, Any] = {}
    saved_tokens_b1: list[list[int]] = []
    saved_tokens_b4: list[list[int]] = []
    try:
        for B in batch_sizes:
            try:
                engine.flush_cache()
            except Exception:
                pass
            stats_file.unlink(missing_ok=True)

            waves = [formatted_prompts[i : i + B] for i in range(0, len(formatted_prompts), B)]
            task_waves = [tasks[i : i + B] for i in range(0, len(tasks), B)]
            wave_records = []
            e2e_ms_all: list[float] = []
            total_tokens = 0
            total_wall_s = 0.0
            total_ver = 0.0
            total_acc = 0.0
            all_tok_seqs: list[list[int]] = []
            patch_checks: list[dict[str, Any]] = []

            for wi, (wp, wt) in enumerate(zip(waves, task_waves)):
                t0 = time.perf_counter()
                outs = engine.generate(wp, sp)
                dt = time.perf_counter() - t0
                if isinstance(outs, dict):
                    outs = [outs]
                wtoks = 0
                for o, tk in zip(outs, wt):
                    meta = o.get("meta_info") or {}
                    text = o.get("text", "")
                    tids = o.get("output_ids") or tok.encode(text, add_special_tokens=False)
                    tids = [int(t) for t in tids]
                    n_tok = int(meta.get("completion_tokens") or len(tids))
                    wtoks += n_tok
                    all_tok_seqs.append(tids)
                    chk = verify_patch_completion(text, tk)
                    chk["id"] = tk["id"]
                    chk["tokens"] = n_tok
                    chk["eos_complete"] = n_tok < args.max_tokens
                    patch_checks.append(chk)
                    sv = float(meta.get("spec_verify_ct") or 0.0)
                    if sv > 0:
                        total_ver += sv
                        total_acc += max(0.0, float(n_tok - 1))
                    e2e_ms_all.append(float(meta.get("e2e_latency") or dt) * 1000.0)
                total_tokens += wtoks
                total_wall_s += dt
                wave_records.append({"wave_idx": wi, "tokens": wtoks, "wall_s": round(dt, 5), "tps": round(wtoks / max(dt, 1e-9), 2)})

            llr_stats = None
            if mode != "sglang_eagle3_overlap":
                try:
                    engine.flush_cache()
                except Exception:
                    pass
                if stats_file.exists():
                    llr_stats = json.loads(stats_file.read_text(encoding="utf-8"))

            if B == 1:
                saved_tokens_b1 = all_tok_seqs
            if B == 4:
                saved_tokens_b4 = all_tok_seqs

            agg_tps = total_tokens / max(total_wall_s, 1e-9)
            tau = (total_acc / total_ver) if total_ver > 0 else 1.0
            n_syn = sum(1 for c in patch_checks if c["syntax_valid"])
            n_pass = sum(1 for c in patch_checks if c["patch_pass"])
            n_eos = sum(1 for c in patch_checks if c["eos_complete"])
            by_batch[str(B)] = {
                "batch_size": B,
                "total_tokens": total_tokens,
                "total_wall_s": round(total_wall_s, 4),
                "agg_tps": round(agg_tps, 2),
                "tau": round(tau, 4),
                "e2e_p95_ms": round(_percentile(e2e_ms_all, 95), 2),
                "syntax_valid": f"{n_syn}/{len(patch_checks)}",
                "patch_pass": f"{n_pass}/{len(patch_checks)}",
                "eos_complete": f"{n_eos}/{len(patch_checks)}",
                "llr_2d_stats": llr_stats,
                "waves": wave_records,
                "patch_checks": patch_checks if B == 1 else None,
            }
            print(
                f"  [{mode:28s}] B={B}: {agg_tps:6.1f} tok/s | tau={tau:.3f} | "
                f"E2E_p95={by_batch[str(B)]['e2e_p95_ms']:.1f}ms | "
                f"syntax={n_syn}/16 patch={n_pass}/16 eos={n_eos}/16 | stats={llr_stats}",
                flush=True,
            )
    finally:
        try:
            engine.shutdown()
        except Exception:
            pass

    pathlib.Path(args.single_out).write_text(
        json.dumps(
            {
                "mode": mode,
                "prompt_len_mean": round(float(np.mean(prompt_lens)), 1),
                "prompt_len_max": int(max(prompt_lens)),
                "by_batch": by_batch,
                "tokens_b1": saved_tokens_b1,
                "tokens_b4": saved_tokens_b4,
            }
        ),
        encoding="utf-8",
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Held-out third-party repository benchmark with attribution & AST patch verification.")
    parser.add_argument("--engine", choices=["vllm", "sglang"], default="vllm")
    parser.add_argument("--pkg", default="starlette")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--eagle3-model", default="Tengyunw/qwen3_8b_eagle3")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--batch-sizes", default="1,4")
    parser.add_argument("--max-tokens", type=int, default=320)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-mem-util", type=float, default=0.88)
    parser.add_argument("--methods", default="")
    parser.add_argument("--corpus-path", default="")
    parser.add_argument("--out", default="results/heldout_repo_bench.json")
    parser.add_argument("--single-mode", default="")
    parser.add_argument("--single-out", default="")
    args = parser.parse_args()

    if args.single_mode:
        return _run_vllm_mode_worker(args) if args.engine == "vllm" else _run_sglang_mode_worker(args)

    from transformers import AutoTokenizer
    from llr.plugins.repo_indexer import RepoCorpusIndexer

    pkg_dir, pkg_ver, tasks = build_heldout_repo_tasks(args.pkg, max_tasks=16)
    tok = AutoTokenizer.from_pretrained(args.model)
    corpus_file = pathlib.Path(f"/tmp/llr_heldout_{args.pkg}.llr.json")
    indexer = RepoCorpusIndexer(lambda txt: tok.encode(txt, add_special_tokens=False))
    idx_stats = indexer.index_directory(pkg_dir, max_files=64)
    indexer.save(corpus_file)

    if not args.methods:
        if args.engine == "vllm":
            methods = [
                "eagle3_k8",
                "suffix_repo_k16",
                "llr_repo_k16",
                "llr_eagle3_nocorpus_k16",
                "llr_eagle3_repo_nograft_k16",
                "llr_eagle3_repo_k16",
            ]
        else:
            methods = [
                "sglang_eagle3_overlap",
                "sglang_llr_2d_nocorpus",
                "sglang_llr_2d_repo_nograft",
                "sglang_llr_2d_repo",
            ]
    else:
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    results: dict[str, Any] = {}
    tokens_b1: dict[str, list[list[int]]] = {}
    tokens_b4: dict[str, list[list[int]]] = {}
    prompt_len_mean = 0.0
    prompt_len_max = 0

    for m in methods:
        tmp_out = pathlib.Path(f"/tmp/heldout_{args.engine}_{m}_{os.getpid()}.json")
        tmp_out.unlink(missing_ok=True)
        cmd = [
            sys.executable, "-u", str(pathlib.Path(__file__).resolve()),
            "--engine", args.engine,
            "--pkg", args.pkg,
            "--model", args.model,
            "--eagle3-model", args.eagle3_model,
            "--dtype", args.dtype,
            "--batch-sizes", args.batch_sizes,
            "--max-tokens", str(args.max_tokens),
            "--max-model-len", str(args.max_model_len),
            "--gpu-mem-util", str(args.gpu_mem_util),
            "--corpus-path", str(corpus_file),
            "--single-mode", m,
            "--single-out", str(tmp_out),
        ]
        r = subprocess.run(cmd)
        if r.returncode != 0 or not tmp_out.exists():
            raise RuntimeError(f"Worker failed for {m} (rc={r.returncode})")
        data = json.loads(tmp_out.read_text(encoding="utf-8"))
        tmp_out.unlink(missing_ok=True)
        results[m] = {"by_batch": data["by_batch"]}
        tokens_b1[m] = data.get("tokens_b1", [])
        tokens_b4[m] = data.get("tokens_b4", [])
        prompt_len_mean = data.get("prompt_len_mean", 0.0)
        prompt_len_max = data.get("prompt_len_max", 0)

    # Pairwise comparisons vs primary base + attribution baselines
    comparisons: dict[str, Any] = {}
    base_m = methods[0]
    for B in batch_sizes:
        bk = str(B)
        comparisons[bk] = {}
        for m in methods:
            cur = results[m]["by_batch"][bk]
            entry: dict[str, Any] = {
                "agg_tps": cur["agg_tps"],
                "tau": cur["tau"],
                "e2e_p95_ms": cur["e2e_p95_ms"],
                "syntax_valid": cur["syntax_valid"],
                "patch_pass": cur["patch_pass"],
                "eos_complete": cur["eos_complete"],
            }
            if "ttft_p50_ms" in cur:
                entry["ttft_p50_ms"] = cur["ttft_p50_ms"]
            for ref in methods:
                if ref == m:
                    continue
                if ref in (base_m, "suffix_repo_k16", "llr_eagle3_nocorpus_k16", "llr_eagle3_repo_nograft_k16", "sglang_llr_2d_nocorpus", "sglang_llr_2d_repo_nograft"):
                    rw = results[ref]["by_batch"][bk]["waves"]
                    cw = cur["waves"]
                    entry[f"vs_{ref}"] = _paired_bootstrap_ratio_ci(
                        [w["wall_s"] for w in rw],
                        [w["wall_s"] for w in cw],
                    )
            comparisons[bk][m] = entry

    parity: dict[str, Any] = {}
    for bname, tmap in [("B1", tokens_b1), ("B4", tokens_b4)]:
        if base_m in tmap and tmap[base_m]:
            parity[bname] = {
                f"{m}_vs_{base_m}": _compute_parity(tmap[base_m], tmap[m])
                for m in methods
                if m != base_m and m in tmap and tmap[m]
            }

    import torch
    payload = {
        "provenance": {
            **_git_provenance(REPO_ROOT),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "engine": args.engine,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "model_id": args.model,
            "hf_model_revision": _hf_model_revision(args.model),
            "eagle3_model": args.eagle3_model,
            "heldout_repo": args.pkg,
            "heldout_repo_version": pkg_ver,
            "heldout_repo_files_indexed": idx_stats.files_indexed,
            "corpus_indexed_tokens": idx_stats.total_tokens,
            "corpus_scan_and_tokenize_ms": round(idx_stats.elapsed_ms, 2),
            "mean_prompt_input_tokens": prompt_len_mean,
            "max_prompt_input_tokens": prompt_len_max,
            "max_tokens": args.max_tokens,
            "batch_sizes": batch_sizes,
        },
        "tasks": [{k: v for k, v in t.items() if k != "prompt"} for t in tasks],
        "comparisons": comparisons,
        "parity": parity,
        "results": results,
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved held-out repo benchmark -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
