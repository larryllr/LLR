#!/usr/bin/env python3
"""Stock vLLM V1 Continuous-Batching Benchmark: AR vs ngram vs suffix vs One-Click LLR.

Benchmarks unmodified stock vLLM (v0.34+) across concurrency levels B in {1, 4, 8, 16}
comparing:
  - AR      : standard autoregressive decoding (no speculator)
  - ngram   : vLLM built-in prompt-lookup n-gram speculator
  - suffix  : vLLM built-in GPU-resident SuffixDecoding speculator
  - llr     : one-click zero-patch LLR plugin (`method="llr"`, ~4 MiB extra VRAM)
  - (optional) eagle3 vs llr_eagle3 when --eagle3-model is provided

Measures:
  - Aggregate throughput (tok/s), speedup vs AR and vs vLLM suffix, 95% paired bootstrap CI
  - Per-request TTFT (mean, P50, P95 ms) and E2E latency (mean, P50, P95 ms)
  - Exact vLLM spec-decode acceptance length tau = 1 + accepted / drafts and per-position rates
  - Exact token-for-token parity (LLR vs suffix, LLR vs AR, suffix vs AR, ngram vs AR)
  - Full provenance (git commit/dirty, HF snapshot revision, GPU, torch/triton/vllm versions)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pathlib
import random
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch


def _git_provenance(repo_root: pathlib.Path) -> dict[str, Any]:
    def _run(args: list[str]) -> str:
        try:
            return subprocess.check_output(args, cwd=str(repo_root), stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return ""

    head = _run(["git", "rev-parse", "HEAD"])
    commit = head or os.environ.get("LLR_GIT_COMMIT", "unknown")
    dirty = bool(_run(["git", "status", "--porcelain"])) if head else (os.environ.get("LLR_GIT_DIRTY", "0") == "1")
    return {"git_commit": commit, "git_dirty": dirty}


def _hf_model_revision(model_id: str) -> str:
    try:
        from huggingface_hub import snapshot_download

        snap = snapshot_download(model_id, local_files_only=True)
        return pathlib.Path(snap).name
    except Exception:
        return "unknown"


def _build_32_mixed_prompts() -> list[dict[str, str]]:
    """32 realistic serving prompts across 4 domains (8 each):
    code_edit, structured_json, humaneval_codegen, gsm8k_reasoning.
    """
    code_edits = [
        (
            "code_edit_0",
            "Refactor the Python function by renaming `old_cache` to `lru_store` and keeping all logic identical. Output only the updated Python code.\n```python\n"
            "def fetch_or_compute(key, old_cache, compute_fn):\n"
            "    if key in old_cache:\n"
            "        entry = old_cache[key]\n"
            "        if entry is not None:\n"
            "            return entry\n"
            "    val = compute_fn(key)\n"
            "    old_cache[key] = val\n"
            "    return val\n```",
        ),
        (
            "code_edit_1",
            "Update the Python class below by renaming `raw_buffer` to `ring_queue` and adding type hints (`int`, `list[int]`). Keep logic identical. Output only code.\n```python\n"
            "class PacketCollector:\n"
            "    def __init__(self, limit):\n"
            "        self.limit = limit\n"
            "        self.raw_buffer = []\n"
            "    def push(self, item):\n"
            "        if len(self.raw_buffer) >= self.limit:\n"
            "            self.raw_buffer.pop(0)\n"
            "        self.raw_buffer.append(item)\n"
            "    def drain(self):\n"
            "        out = list(self.raw_buffer)\n"
            "        self.raw_buffer.clear()\n"
            "        return out\n```",
        ),
        (
            "code_edit_2",
            "Refactor the Python helper by renaming `user_map` to `account_registry` and returning `None` instead of raising `KeyError` when missing. Output only code.\n```python\n"
            "def resolve_profile(user_id, user_map, default_role='viewer'):\n"
            "    record = user_map[user_id]\n"
            "    role = record.get('role', default_role)\n"
            "    email = record.get('email', '')\n"
            "    active = bool(record.get('active', True))\n"
            "    return {'id': user_id, 'role': role, 'email': email, 'active': active}\n```",
        ),
        (
            "code_edit_3",
            "Rename `temp_scores` to `calibrated_logits` and `threshold_val` to `cutoff_margin` in the function below. Output only Python code.\n```python\n"
            "def select_candidates(temp_scores, threshold_val):\n"
            "    selected = []\n"
            "    for idx, score in enumerate(temp_scores):\n"
            "        if score >= threshold_val:\n"
            "            selected.append((idx, score))\n"
            "    selected.sort(key=lambda pair: pair[1], reverse=True)\n"
            "    return selected\n```",
        ),
        (
            "code_edit_4",
            "Refactor this TypeScript function by renaming `retryDelayMs` to `backoffIntervalMs` and `maxTries` to `maxAttempts`. Output only code.\n```ts\n"
            "export async function fetchWithRetry(url: string, maxTries: number, retryDelayMs: number): Promise<Response> {\n"
            "  let attempt = 0;\n"
            "  while (attempt < maxTries) {\n"
            "    const res = await fetch(url);\n"
            "    if (res.ok) return res;\n"
            "    attempt += 1;\n"
            "    await new Promise((r) => setTimeout(r, retryDelayMs * attempt));\n"
            "  }\n"
            "  throw new Error(`Failed after ${maxTries} tries`);\n"
            "}\n```",
        ),
        (
            "code_edit_5",
            "Refactor the Python retry decorator by renaming `base_wait` to `initial_delay` and `jitter_ratio` to `noise_scale`. Output only code.\n```python\n"
            "def compute_schedule(steps, base_wait, jitter_ratio):\n"
            "    delays = []\n"
            "    for step in range(steps):\n"
            "        wait = base_wait * (2 ** step)\n"
            "        adjusted = wait * (1.0 + jitter_ratio)\n"
            "        delays.append(round(adjusted, 4))\n"
            "    return delays\n```",
        ),
        (
            "code_edit_6",
            "Refactor the Python metrics aggregator by renaming `latency_list` to `sample_durations_ms` and keeping exact logic. Output only code.\n```python\n"
            "def summarize_latencies(latency_list):\n"
            "    if not latency_list:\n"
            "        return {'count': 0, 'mean': 0.0, 'p95': 0.0}\n"
            "    ordered = sorted(latency_list)\n"
            "    n = len(ordered)\n"
            "    p95_idx = min(n - 1, int(0.95 * (n - 1)))\n"
            "    return {'count': n, 'mean': sum(ordered) / n, 'p95': ordered[p95_idx]}\n```",
        ),
        (
            "code_edit_7",
            "Refactor the Python SQL query builder by renaming `filter_dict` to `where_clauses` and `table_str` to `target_table`. Output only code.\n```python\n"
            "def build_select(table_str, columns, filter_dict):\n"
            "    cols = ', '.join(columns)\n"
            "    sql = f'SELECT {cols} FROM {table_str}'\n"
            "    if filter_dict:\n"
            "        parts = [f'{k} = :{k}' for k in sorted(filter_dict.keys())]\n"
            "        sql += ' WHERE ' + ' AND '.join(parts)\n"
            "    return sql\n```",
        ),
    ]

    structured = [
        (
            "structured_0",
            "Update this JSON array by changing `status` from `\"pending\"` to `\"verified\"` and adding `\"checked\": true` to each item. Return only valid JSON.\n"
            '[{"id": 101, "name": "alpha_node", "status": "pending", "region": "us-west"}, '
            '{"id": 102, "name": "beta_node", "status": "pending", "region": "us-east"}, '
            '{"id": 103, "name": "gamma_node", "status": "pending", "region": "eu-central"}, '
            '{"id": 104, "name": "delta_node", "status": "pending", "region": "ap-east"}]',
        ),
        (
            "structured_1",
            "Update this JSON service config by incrementing `replicas` by 1 and changing `tier` from `\"staging\"` to `\"production\"`. Return only valid JSON.\n"
            '{"cluster": "core-v2", "tier": "staging", "services": ['
            '{"name": "auth-api", "port": 8081, "replicas": 2, "tier": "staging"}, '
            '{"name": "billing-api", "port": 8082, "replicas": 3, "tier": "staging"}, '
            '{"name": "search-api", "port": 8083, "replicas": 4, "tier": "staging"}]}',
        ),
        (
            "structured_2",
            "Rewrite this JSON inventory by doubling `stock` for every item and keeping all other fields identical. Return only valid JSON.\n"
            '{"warehouse": "WH-09", "currency": "USD", "items": ['
            '{"sku": "KB-001", "label": "Mechanical Keyboard", "stock": 15, "price": 89.5}, '
            '{"sku": "MS-002", "label": "Wireless Mouse", "stock": 22, "price": 45.0}, '
            '{"sku": "MN-003", "label": "4K Monitor", "stock": 8, "price": 320.0}]}',
        ),
        (
            "structured_3",
            "Convert this JSON list by changing `level` from `\"warn\"` to `\"error\"` and keeping timestamps and services exact. Return only valid JSON.\n"
            '[{"ts": "2026-11-29T10:00:01Z", "svc": "gateway", "level": "warn", "code": 502}, '
            '{"ts": "2026-11-29T10:00:04Z", "svc": "router", "level": "warn", "code": 504}, '
            '{"ts": "2026-11-29T10:00:09Z", "svc": "worker", "level": "warn", "code": 503}]',
        ),
        (
            "structured_4",
            "Update the YAML-like JSON deployment manifest by bumping `version` from `\"1.4.0\"` to `\"1.5.0\"` across every module. Return only valid JSON.\n"
            '{"release": "1.4.0", "modules": ['
            '{"module": "tokenizer", "version": "1.4.0", "enabled": true}, '
            '{"module": "scheduler", "version": "1.4.0", "enabled": true}, '
            '{"module": "speculator", "version": "1.4.0", "enabled": true}, '
            '{"module": "telemetry", "version": "1.4.0", "enabled": false}]}',
        ),
        (
            "structured_5",
            "Update this JSON user permissions payload by replacing `\"read_only\"` with `\"read_write\"` for all non-guest users. Return only valid JSON.\n"
            '{"org": "acme_labs", "users": ['
            '{"uid": "u_01", "role": "engineer", "perm": "read_only"}, '
            '{"uid": "u_02", "role": "researcher", "perm": "read_only"}, '
            '{"uid": "u_03", "role": "guest", "perm": "read_only"}, '
            '{"uid": "u_04", "role": "maintainer", "perm": "read_only"}]}',
        ),
        (
            "structured_6",
            "Update this JSON benchmark record by changing `quant` from `\"fp16\"` to `\"bf16\"` and keeping all numeric metrics exact. Return only valid JSON.\n"
            '[{"model": "qwen3-1.7b", "quant": "fp16", "batch": 1, "tps": 142.5}, '
            '{"model": "qwen3-1.7b", "quant": "fp16", "batch": 4, "tps": 488.2}, '
            '{"model": "qwen3-1.7b", "quant": "fp16", "batch": 8, "tps": 812.4}]',
        ),
        (
            "structured_7",
            "Update this JSON feature flags object by toggling `enabled` from `false` to `true` on every `llr_*` flag. Return only valid JSON.\n"
            '{"env": "prod", "flags": ['
            '{"key": "llr_suffix_fastpath", "enabled": false, "rollout": 100}, '
            '{"key": "llr_rejected_regraft", "enabled": false, "rollout": 100}, '
            '{"key": "llr_ngram_bank", "enabled": false, "rollout": 100}, '
            '{"key": "legacy_debug_trace", "enabled": false, "rollout": 0}]}',
        ),
    ]

    codegen = [
        ("codegen_0", "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges overlapping intervals and returns them sorted by start time."),
        ("codegen_1", "Write a Python function `longest_unique_substring(s: str) -> int` that returns the length of the longest substring without repeating characters."),
        ("codegen_2", "Write a Python class `LRUCache` with `get(key)` and `put(key, value)` operations running in O(1) average time."),
        ("codegen_3", "Write a Python function `topological_sort(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]` using Kahn's algorithm, returning an empty list if a cycle exists."),
        ("codegen_4", "Write a Python function `edit_distance(a: str, b: str) -> int` that computes the Levenshtein distance using O(min(len(a), len(b))) space."),
        ("codegen_5", "Write a Python function `k_most_frequent(nums: list[int], k: int) -> list[int]` returning the k most frequent integers in descending frequency order."),
        ("codegen_6", "Write a Python function `is_valid_parentheses(s: str) -> bool` supporting `()`, `[]`, and `{}` brackets."),
        ("codegen_7", "Write a Python function `binary_search_left(nums: list[int], target: int) -> int` returning the leftmost index where target could be inserted in sorted order."),
    ]

    gsm8k = [
        ("gsm8k_0", "Solve step by step and give the final integer answer: A store sells 14 boxes of pencils with 24 pencils each, and 9 boxes with 18 pencils each. How many pencils are sold in total?"),
        ("gsm8k_1", "Solve step by step and give the final integer answer: A train travels at 85 km/h for 3 hours and then at 110 km/h for 2 hours. What is the total distance traveled in kilometers?"),
        ("gsm8k_2", "Solve step by step and give the final integer answer: Maya has 360 stickers. She gives 1/4 of them to Liam and 45 stickers to Noah. How many stickers does Maya have left?"),
        ("gsm8k_3", "Solve step by step and give the final integer answer: A bakery makes 18 trays of muffins with 12 muffins per tray. If 7 trays are sold in the morning and 65 muffins in the afternoon, how many muffins remain?"),
        ("gsm8k_4", "Solve step by step and give the final integer answer: A rectangle has a perimeter of 94 cm. If its length is 29 cm, what is its area in square centimeters?"),
        ("gsm8k_5", "Solve step by step and give the final integer answer: Four friends split a restaurant bill of $156 equally and each also leaves a $7 tip. How much does each friend pay in total?"),
        ("gsm8k_6", "Solve step by step and give the final integer answer: A factory produces 420 widgets per hour for 6 hours, then 350 widgets per hour for 4 hours. If 185 widgets fail inspection, how many good widgets remain?"),
        ("gsm8k_7", "Solve step by step and give the final integer answer: A library buys 25 hardcover books at $18 each and 40 paperbacks at $9 each. If it receives a $75 discount on the total order, what is the final cost?"),
    ]

    items: list[dict[str, str]] = []
    # Interleave domains so every batch wave (B=4, 8, 16) contains a balanced mix of all 4 domains!
    for i in range(8):
        for dom, arr in [
            ("code_edit", code_edits),
            ("structured_json", structured),
            ("codegen", codegen),
            ("gsm8k", gsm8k),
        ]:
            pid, text = arr[i]
            items.append({"id": pid, "domain": dom, "prompt": text})
    return items


def _extract_ast_symbol(file_path: pathlib.Path, qualname: str) -> str:
    """Dynamically extract exact class/method/assignment source via ``ast.parse`` (never hardcoded lines)."""
    import ast
    import textwrap

    src = file_path.read_text(encoding="utf-8", errors="ignore")
    lines = src.splitlines()
    tree = ast.parse(src)
    parts = qualname.split(".")

    def _find(nodes: list[ast.stmt], idx: int) -> ast.AST | None:
        target = parts[idx]
        for nd in nodes:
            if isinstance(nd, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and nd.name == target:
                if idx == len(parts) - 1:
                    return nd
                return _find(nd.body, idx + 1)
            if idx == len(parts) - 1 and isinstance(nd, (ast.Assign, ast.AnnAssign)):
                targets = nd.targets if isinstance(nd, ast.Assign) else [nd.target]
                for t in targets:
                    if isinstance(t, ast.Name) and t.id == target:
                        return nd
        return None

    node = _find(tree.body, 0)
    if node is None:
        # Fallback: search nested classes/methods (e.g. conditional class definitions)
        for nd in ast.walk(tree):
            if isinstance(nd, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and nd.name == parts[0]:
                if len(parts) == 1:
                    node = nd
                    break
                sub = _find(nd.body, 1)
                if sub is not None:
                    node = sub
                    break
    if node is None or not hasattr(node, "lineno") or not hasattr(node, "end_lineno"):
        raise ValueError(f"Could not locate AST symbol {qualname!r} in {file_path}")
    start = getattr(node, "lineno", 1)
    if getattr(node, "decorator_list", None):
        start = min(start, min(d.lineno for d in node.decorator_list))
    end = getattr(node, "end_lineno", start)
    return textwrap.dedent("\n".join(lines[start - 1 : end]))


def _build_workspace_repo_prompts(repo_root: pathlib.Path) -> list[dict[str, str]]:
    """16 realistic IDE coding-agent prompts over the LLR repository (AST-exact symbol extraction)."""
    def _sym(rel: str, qualname: str) -> str:
        return _extract_ast_symbol(repo_root / rel, qualname)

    prompts = [
        (
            "ws_refactor_0",
            "repo_refactor",
            "Refactor `RepoCorpusIndexer.index_file` below to also skip empty 0-byte files and return `False` early. Output only the updated Python method.\n```python\n"
            + _sym("llr/plugins/repo_indexer.py", "RepoCorpusIndexer.index_file")
            + "\n```",
        ),
        (
            "ws_refactor_1",
            "repo_refactor",
            "Update `RepoCorpusIndexer.index_directory` below by renaming `scanned` to `total_scanned` and keeping all logic identical. Output only code.\n```python\n"
            + _sym("llr/plugins/repo_indexer.py", "RepoCorpusIndexer.index_directory")
            + "\n```",
        ),
        (
            "ws_refactor_2",
            "repo_refactor",
            "Update `RepoCorpusIndexer.save` below to include `'version': 2` in the JSON payload and keep all other keys exact. Output only code.\n```python\n"
            + _sym("llr/plugins/repo_indexer.py", "RepoCorpusIndexer.save")
            + "\n```",
        ),
        (
            "ws_refactor_3",
            "repo_refactor",
            "Update `LLRServingProposer.register_request` below by renaming `pids` to `prompt_tokens` and keeping exact logic. Output only code.\n```python\n"
            + _sym("llr/serving.py", "LLRServingProposer.register_request")
            + "\n```",
        ),
        (
            "ws_refactor_4",
            "repo_refactor",
            "Update `LLRServingProposer.should_bypass_neural_draft` below by renaming `props` to `candidates` and keeping exact logic. Output only code.\n```python\n"
            + _sym("llr/serving.py", "LLRServingProposer.should_bypass_neural_draft")
            + "\n```",
        ),
        (
            "ws_refactor_5",
            "repo_refactor",
            "Update `VLLMLLRProposer.filter_draft_batch` below by renaming `need_draft` to `neural_req_ids` and `bypass_ids` to `fastpath_req_ids`. Output only code.\n```python\n"
            + _sym("llr/serving.py", "VLLMLLRProposer.filter_draft_batch")
            + "\n```",
        ),
        (
            "ws_refactor_6",
            "repo_refactor",
            "Update `SGLangLLRAdapter.prepare_verify_tree` below to also return `'num_nodes': len(batch.token_ids)` in the output dict. Output only code.\n```python\n"
            + _sym("llr/serving.py", "SGLangLLRAdapter.prepare_verify_tree")
            + "\n```",
        ),
        (
            "ws_refactor_7",
            "repo_refactor",
            "Update `VLLMSpecDecodeLLRPlugin.prepare_step` below by renaming `neural_trees` to `draft_trees` and keeping exact logic. Output only code.\n```python\n"
            + _sym("llr/plugins/vllm_plugin.py", "VLLMSpecDecodeLLRPlugin.prepare_step")
            + "\n```",
        ),
        (
            "ws_edit_0",
            "repo_edit",
            "Update `_LLRGPUState.get_stats` below by adding `'total_fastpath': int(vals[3] + vals[4])` to the returned dict. Output only code.\n```python\n"
            + _sym("llr/plugins/vllm_llr_kernels.py", "_LLRGPUState.get_stats")
            + "\n```",
        ),
        (
            "ws_edit_1",
            "repo_edit",
            "Update `_LLRGPUState.bump_slot_gen` below to also reset `self.spine_anchor[req_index] = -1`. Output only code.\n```python\n"
            + _sym("llr/plugins/vllm_llr_kernels.py", "_LLRGPUState.bump_slot_gen")
            + "\n```",
        ),
        (
            "ws_edit_2",
            "repo_edit",
            "Update `_RequestContext` dataclass below by adding `step_count: int = 0`. Output only code.\n```python\n"
            + _sym("llr/serving.py", "_RequestContext")
            + "\n```",
        ),
        (
            "ws_edit_3",
            "repo_edit",
            "Update `DEFAULT_EXTENSIONS` below by adding `'.proto'` and `'.zig'`. Output only code.\n```python\n"
            + _sym("llr/plugins/repo_indexer.py", "DEFAULT_EXTENSIONS")
            + "\n```",
        ),
        (
            "ws_edit_4",
            "repo_edit",
            "Refactor `RepoCorpusIndexer.load_sequences` below by adding a `min_len: int = 2` parameter. Output only code.\n```python\n"
            + _sym("llr/plugins/repo_indexer.py", "RepoCorpusIndexer.load_sequences")
            + "\n```",
        ),
        (
            "ws_edit_5",
            "repo_edit",
            "Update `register_vllm_speculative_methods` below by renaming `existing` to `already_registered` and keeping exact behavior. Output only code.\n```python\n"
            + _sym("llr/plugins/vllm_plugin.py", "register_vllm_speculative_methods")
            + "\n```",
        ),
        (
            "ws_edit_6",
            "repo_edit",
            "Update `LLRServingProposer.finish_request` below to guard `len(ctx.committed_tokens) >= 12`. Output only code.\n```python\n"
            + _sym("llr/serving.py", "LLRServingProposer.finish_request")
            + "\n```",
        ),
        (
            "ws_edit_7",
            "repo_edit",
            "Update `LLRServingProposer.observe_verification` below by renaming `ctoks` to `committed_ids` and keeping exact logic. Output only code.\n```python\n"
            + _sym("llr/serving.py", "LLRServingProposer.observe_verification")
            + "\n```",
        ),
    ]
    return [{"id": pid, "domain": dom, "prompt": text} for pid, dom, text in prompts]


def _read_vllm_spec_counters() -> dict[str, Any]:
    """Read cumulative vLLM Prometheus spec-decode counters in the current process."""
    out: dict[str, Any] = {
        "num_drafts": 0.0,
        "num_draft_tokens": 0.0,
        "num_accepted_tokens": 0.0,
        "accepted_per_pos": {},
    }
    try:
        from prometheus_client import REGISTRY

        for metric in REGISTRY.collect():
            if "spec_decode" not in metric.name:
                continue
            for sample in metric.samples:
                if sample.name.endswith("spec_decode_num_drafts_total"):
                    out["num_drafts"] += float(sample.value)
                elif sample.name.endswith("spec_decode_num_draft_tokens_total"):
                    out["num_draft_tokens"] += float(sample.value)
                elif sample.name.endswith("spec_decode_num_accepted_tokens_total"):
                    out["num_accepted_tokens"] += float(sample.value)
                elif sample.name.endswith("spec_decode_num_accepted_tokens_per_pos_total"):
                    pos = str(sample.labels.get("position", ""))
                    if pos:
                        out["accepted_per_pos"][pos] = out["accepted_per_pos"].get(pos, 0.0) + float(sample.value)
    except Exception:
        pass
    return out


def _diff_spec_counters(after: dict[str, Any], before: dict[str, Any]) -> dict[str, Any]:
    d_drafts = max(0.0, after["num_drafts"] - before["num_drafts"])
    d_dtoks = max(0.0, after["num_draft_tokens"] - before["num_draft_tokens"])
    d_acc = max(0.0, after["num_accepted_tokens"] - before["num_accepted_tokens"])
    pos_diff: dict[str, float] = {}
    for k, v in after["accepted_per_pos"].items():
        pos_diff[k] = max(0.0, v - before["accepted_per_pos"].get(k, 0.0))
    tau = (1.0 + d_acc / d_drafts) if d_drafts > 0 else 1.0
    accept_rate = (d_acc / d_dtoks) if d_dtoks > 0 else 0.0
    return {
        "num_drafts": d_drafts,
        "num_draft_tokens": d_dtoks,
        "num_accepted_tokens": d_acc,
        "tau": round(tau, 4),
        "token_accept_rate": round(accept_rate, 4),
        "accepted_per_pos": pos_diff,
    }


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    return float(np.percentile(np.asarray(vals, dtype=np.float64), p))


def _paired_bootstrap_ratio_ci(
    num_vals: list[float], den_vals: list[float], n_boot: int = 2000, seed: int = 42
) -> dict[str, float]:
    """Paired bootstrap CI on sum(num_vals) / sum(den_vals) (e.g. speedup ratio of wave times)."""
    n = min(len(num_vals), len(den_vals))
    if n == 0:
        return {"ratio": 1.0, "ci95_low": 1.0, "ci95_high": 1.0}
    a = np.asarray(num_vals[:n], dtype=np.float64)
    b = np.asarray(den_vals[:n], dtype=np.float64)
    obs = float(a.sum() / max(b.sum(), 1e-12))
    if n == 1:
        return {"ratio": round(obs, 4), "ci95_low": round(obs, 4), "ci95_high": round(obs, 4)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    ratios = a[idx].sum(axis=1) / np.maximum(b[idx].sum(axis=1), 1e-12)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return {"ratio": round(obs, 4), "ci95_low": round(float(lo), 4), "ci95_high": round(float(hi), 4)}


def _format_prompts(items: list[dict[str, str]], model_id: str, use_chat_template: bool) -> list[str]:
    if not use_chat_template:
        return [it["prompt"] for it in items]
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    out: list[str] = []
    for it in items:
        msgs = [{"role": "user", "content": it["prompt"]}]
        try:
            s = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        out.append(s)
    return out


def _worker_reset_speculator(worker: Any) -> bool:
    mr = getattr(worker, "model_runner", None)
    spec = getattr(mr, "speculator", None) if mr is not None else None
    if spec is not None and hasattr(spec, "reset_state"):
        spec.reset_state()
        return True
    return False


def _worker_get_llr_stats(worker: Any) -> dict[str, int] | None:
    mr = getattr(worker, "model_runner", None)
    spec = getattr(mr, "speculator", None) if mr is not None else None
    if spec is not None and hasattr(spec, "get_llr_stats"):
        return spec.get_llr_stats()
    return None


def _run_engine_benchmark(
    *,
    mode_name: str,
    model_id: str,
    dtype: str,
    spec_cfg: dict[str, Any] | None,
    formatted_prompts: list[str],
    items: list[dict[str, str]],
    batch_sizes: list[int],
    max_tokens: int,
    max_model_len: int,
    gpu_mem_util: float,
    temperature: float,
) -> dict[str, Any]:
    from vllm import LLM, SamplingParams

    sp = SamplingParams(temperature=temperature, max_tokens=max_tokens)
    warmup_sp = SamplingParams(temperature=temperature, max_tokens=32)

    print(f"\n=== [{mode_name}] Initializing vLLM engine (spec={spec_cfg}) ===", flush=True)
    t_init0 = time.perf_counter()
    llm = LLM(
        model=model_id,
        dtype=dtype,
        max_model_len=max_model_len,
        max_num_seqs=max(32, max(batch_sizes)),
        gpu_memory_utilization=gpu_mem_util,
        enable_prefix_caching=False,  # Fair TTFT across repeated B sweeps
        disable_log_stats=False,
        enforce_eager=False,
        speculative_config=spec_cfg,
    )
    init_s = time.perf_counter() - t_init0

    # 2-round warmup to stabilize CUDA graphs, Triton JIT, and GPU boost clocks
    for _ in range(2):
        llm.generate(formatted_prompts[:4], warmup_sp, use_tqdm=False)

    by_batch: dict[str, Any] = {}
    saved_tokens_b1: list[list[int]] = []
    saved_tokens_b4: list[list[int]] = []

    for B in batch_sizes:
        # Reset speculator cross-request corpus/bank before EVERY B sweep so B=4,8,16
        # never memorize outputs from B=1 (100% clean cold-corpus continuous batching!).
        reset_ok = False
        if spec_cfg is not None:
            try:
                res_flags = llm.collective_rpc(_worker_reset_speculator)
                reset_ok = any(bool(x) for x in (res_flags or []))
            except Exception as e:
                print(f"  [warn] speculator reset_state RPC skipped: {e}", flush=True)

        # Build waves of size B covering all len(formatted_prompts) prompts
        waves = [
            formatted_prompts[i : i + B]
            for i in range(0, len(formatted_prompts), B)
        ]
        meta_waves = [
            items[i : i + B]
            for i in range(0, len(items), B)
        ]

        c_before = _read_vllm_spec_counters()
        wave_records: list[dict[str, Any]] = []
        ttft_ms_all: list[float] = []
        e2e_ms_all: list[float] = []
        domain_stats: dict[str, dict[str, float]] = {}
        total_tokens = 0
        total_wall_s = 0.0
        all_tok_seqs: list[list[int]] = []

        for w_idx, (w_prompts, w_meta) in enumerate(zip(waves, meta_waves)):
            t0 = time.perf_counter()
            outs = llm.generate(w_prompts, sp, use_tqdm=False)
            dt = time.perf_counter() - t0
            w_toks = 0
            w_ttfts: list[float] = []
            w_e2es: list[float] = []
            for o, m in zip(outs, w_meta):
                tids = list(o.outputs[0].token_ids)
                n_tok = len(tids)
                w_toks += n_tok
                all_tok_seqs.append(tids)

                # Extract per-request TTFT & E2E from RequestStateStats if populated
                st = getattr(o, "metrics", None)
                ttft_ms = None
                e2e_ms = None
                if st is not None:
                    ftl = getattr(st, "first_token_latency", None)
                    if ftl is not None and ftl > 0:
                        ttft_ms = float(ftl) * 1000.0
                    elif getattr(st, "first_token_ts", None) and getattr(st, "arrival_time", None):
                        diff = float(st.first_token_ts) - float(st.arrival_time)
                        if diff > 0:
                            ttft_ms = diff * 1000.0
                    if getattr(st, "last_token_ts", None) and getattr(st, "arrival_time", None):
                        diff = float(st.last_token_ts) - float(st.arrival_time)
                        if diff > 0:
                            e2e_ms = diff * 1000.0
                if e2e_ms is None:
                    e2e_ms = dt * 1000.0
                if ttft_ms is not None:
                    ttft_ms_all.append(ttft_ms)
                    w_ttfts.append(ttft_ms)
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
                    "mean_ttft_ms": round(float(np.mean(w_ttfts)), 2) if w_ttfts else None,
                    "p95_e2e_ms": round(_percentile(w_e2es, 95), 2),
                }
            )

        c_after = _read_vllm_spec_counters()
        spec_diff = _diff_spec_counters(c_after, c_before) if spec_cfg is not None else {
            "num_drafts": 0.0, "num_draft_tokens": 0.0, "num_accepted_tokens": 0.0,
            "tau": 1.0, "token_accept_rate": 0.0, "accepted_per_pos": {},
        }
        llr_gpu_stats = None
        if "llr" in mode_name:
            try:
                st_list = llm.collective_rpc(_worker_get_llr_stats)
                if st_list and isinstance(st_list[0], dict):
                    llr_gpu_stats = st_list[0]
            except Exception:
                pass

        if B == 1:
            saved_tokens_b1 = all_tok_seqs
        if B == 4:
            saved_tokens_b4 = all_tok_seqs

        agg_tps = total_tokens / max(total_wall_s, 1e-9)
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
            "cold_corpus_reset": reset_ok,
            "num_requests": len(formatted_prompts),
            "num_waves": len(waves),
            "total_tokens": total_tokens,
            "total_wall_s": round(total_wall_s, 4),
            "agg_tps": round(agg_tps, 2),
            "per_req_tps": round(agg_tps / B, 2),
            "ttft_mean_ms": round(float(np.mean(ttft_ms_all)), 2) if ttft_ms_all else None,
            "ttft_p50_ms": round(_percentile(ttft_ms_all, 50), 2) if ttft_ms_all else None,
            "ttft_p95_ms": round(_percentile(ttft_ms_all, 95), 2) if ttft_ms_all else None,
            "e2e_mean_ms": round(float(np.mean(e2e_ms_all)), 2),
            "e2e_p50_ms": round(_percentile(e2e_ms_all, 50), 2),
            "e2e_p95_ms": round(_percentile(e2e_ms_all, 95), 2),
            "spec_metrics": spec_diff,
            "llr_gpu_stats": llr_gpu_stats,
            "domain_breakdown_b1": per_dom_summary if B == 1 else None,
            "waves": wave_records,
        }
        print(
            f"  [{mode_name}] B={B:2d} (reset={reset_ok}): agg={agg_tps:7.1f} tok/s | tau={spec_diff['tau']:.3f} | "
            f"TTFT_p50={by_batch[str(B)]['ttft_p50_ms']}ms | E2E_p95={by_batch[str(B)]['e2e_p95_ms']:.1f}ms | "
            f"wall={total_wall_s:.2f}s (toks={total_tokens})"
            + (f" | llr={llr_gpu_stats}" if llr_gpu_stats else ""),
            flush=True,
        )

    del llm
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "mode": mode_name,
        "speculative_config": spec_cfg,
        "engine_init_s": round(init_s, 2),
        "by_batch": by_batch,
        "_tokens_b1": saved_tokens_b1,
        "_tokens_b4": saved_tokens_b4,
    }


def _compute_parity(ref: list[list[int]], cand: list[list[int]]) -> dict[str, Any]:
    if not ref or not cand:
        return {"exact": 0, "total": 0, "exact_rate": 0.0, "token_match_rate": 0.0}
    n = min(len(ref), len(cand))
    exact = 0
    matched_toks = 0
    total_toks = 0
    first_diffs: list[dict[str, Any]] = []
    for i in range(n):
        a, b = ref[i], cand[i]
        total_toks += max(len(a), len(b))
        if a == b:
            exact += 1
            matched_toks += len(a)
        else:
            pos = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
            matched_toks += pos
            first_diffs.append({"prompt_idx": i, "first_diff_pos": pos, "ref_len": len(a), "cand_len": len(b)})
    return {
        "exact": exact,
        "total": n,
        "exact_rate": round(exact / max(n, 1), 4),
        "prefix_token_match_rate": round(matched_toks / max(total_toks, 1), 4),
        "diffs": first_diffs[:10],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stock vLLM V1 Continuous-Batching Benchmark for LLR Plugin.")
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--k", type=int, default=8, help="num_speculative_tokens")
    parser.add_argument("--batch-sizes", default="1,4,8,16")
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--methods", default="ar,ngram,suffix,llr")
    parser.add_argument("--eagle3-model", default="", help="Optional EAGLE-3 draft model for eagle3 vs llr_eagle3")
    parser.add_argument("--eagle-steps", type=int, default=4, help="Decoupled EAGLE-3 steps inside llr_eagle3")
    parser.add_argument("--corpus-path", default="", help="Optional pre-indexed repo corpus (.llr.json) for LLR methods")
    parser.add_argument("--workspace-suite", action="store_true", help="Run 16-prompt workspace/repo-aware coding agent suite (auto-indexes LLR repo into corpus)")
    parser.add_argument("--no-chat-template", action="store_true")
    parser.add_argument("--out", default="results/vllm_concurrent_bench.json")
    args = parser.parse_args()

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    import vllm
    import triton
    from vllm.plugins import load_general_plugins
    from vllm.v1.worker.gpu.spec_decode.speculator_config import registered_speculative_methods

    load_general_plugins()
    reg = registered_speculative_methods()
    print(f"[vLLM {vllm.__version__}] Auto-registered custom speculative methods: {reg}", flush=True)

    repo_root = pathlib.Path(__file__).resolve().parents[1]
    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    methods = [m.strip().lower() for m in args.methods.split(",") if m.strip()]

    corpus_path = args.corpus_path.strip()
    corpus_meta: dict[str, Any] | None = None
    if args.workspace_suite:
        items = _build_workspace_repo_prompts(repo_root)
        if not corpus_path:
            from transformers import AutoTokenizer
            from llr.plugins.repo_indexer import RepoCorpusIndexer

            tok = AutoTokenizer.from_pretrained(args.model)
            tmp_corpus = pathlib.Path("/tmp/llr_workspace_repo_corpus.llr.json")
            indexer = RepoCorpusIndexer(lambda txt: tok.encode(txt, add_special_tokens=False))
            stats = indexer.index_directory(repo_root / "llr", max_files=64)
            indexer.save(tmp_corpus)
            corpus_path = str(tmp_corpus)
            corpus_meta = {
                "corpus_path": corpus_path,
                "indexed_dir": str(repo_root / "llr"),
                "files_scanned": stats.files_scanned,
                "files_indexed": stats.files_indexed,
                "total_tokens": stats.total_tokens,
                "elapsed_ms": stats.elapsed_ms,
            }
            print(f"[workspace-suite] Pre-indexed LLR repo -> {corpus_meta}", flush=True)
    else:
        items = _build_32_mixed_prompts()
    formatted_prompts = _format_prompts(items, args.model, use_chat_template=not args.no_chat_template)

    def _llr_opts(**extra: Any) -> dict[str, Any]:
        d: dict[str, Any] = dict(extra)
        if corpus_path:
            d["corpus_path"] = corpus_path
        return d

    spec_map: dict[str, dict[str, Any] | None] = {
        "ar": None,
        "ngram": {"method": "ngram", "num_speculative_tokens": args.k, "prompt_lookup_max": 5},
        "suffix": {"method": "suffix", "num_speculative_tokens": args.k},
        "llr": {"method": "llr", "num_speculative_tokens": args.k, "speculator_options": _llr_opts()},
        "llr_k16": {"method": "llr", "num_speculative_tokens": 16, "speculator_options": _llr_opts()},
        "llr_k16_av": {
            "method": "llr",
            "num_speculative_tokens": 16,
            "enable_adaptive_verification": True,
            "speculator_options": _llr_opts(),
        },
        "suffix_k16": {"method": "suffix", "num_speculative_tokens": 16},
    }
    if args.eagle3_model:
        spec_map["eagle3"] = {
            "method": "eagle3",
            "model": args.eagle3_model,
            "num_speculative_tokens": args.k,
        }
        spec_map["eagle3_k5"] = {
            "method": "eagle3",
            "model": args.eagle3_model,
            "num_speculative_tokens": 5,
        }
        spec_map["eagle3_k8"] = {
            "method": "eagle3",
            "model": args.eagle3_model,
            "num_speculative_tokens": 8,
        }
        spec_map["eagle3_k8_av"] = {
            "method": "eagle3",
            "model": args.eagle3_model,
            "num_speculative_tokens": 8,
            "enable_adaptive_verification": True,
        }
        spec_map["eagle3_k16"] = {
            "method": "eagle3",
            "model": args.eagle3_model,
            "num_speculative_tokens": 16,
        }
        spec_map["eagle3_k16_av"] = {
            "method": "eagle3",
            "model": args.eagle3_model,
            "num_speculative_tokens": 16,
            "enable_adaptive_verification": True,
        }
        spec_map["llr_universal_k8"] = {
            "method": "llr",
            "model": args.eagle3_model,
            "num_speculative_tokens": 8,
            "speculator_options": _llr_opts(),
        }
        spec_map["llr_universal_noav_k8"] = {
            "method": "llr",
            "model": args.eagle3_model,
            "num_speculative_tokens": 8,
            "speculator_options": _llr_opts(adaptive_verification=False),
        }
        spec_map["llr_eagle3"] = {
            "method": "llr_eagle3",
            "model": args.eagle3_model,
            "num_speculative_tokens": args.k,
            "speculator_options": _llr_opts(eagle_steps=args.eagle_steps, quantize_draft_fp8=True),
        }
        spec_map["llr_eagle3_bf16_k8"] = {
            "method": "llr_eagle3",
            "model": args.eagle3_model,
            "num_speculative_tokens": 8,
            "speculator_options": _llr_opts(eagle_steps=args.eagle_steps, quantize_draft_fp8=False),
        }
        spec_map["llr_eagle3_k8"] = {
            "method": "llr_eagle3",
            "model": args.eagle3_model,
            "num_speculative_tokens": 8,
            "speculator_options": _llr_opts(eagle_steps=args.eagle_steps, quantize_draft_fp8=True),
        }
        spec_map["llr_eagle3_k8_av"] = {
            "method": "llr_eagle3",
            "model": args.eagle3_model,
            "num_speculative_tokens": 8,
            "enable_adaptive_verification": True,
            "speculator_options": _llr_opts(eagle_steps=args.eagle_steps, quantize_draft_fp8=True),
        }
        spec_map["llr_eagle3_k16"] = {
            "method": "llr_eagle3",
            "model": args.eagle3_model,
            "num_speculative_tokens": 16,
            "speculator_options": _llr_opts(eagle_steps=args.eagle_steps, quantize_draft_fp8=True),
        }
        spec_map["llr_eagle3_k16_av"] = {
            "method": "llr_eagle3",
            "model": args.eagle3_model,
            "num_speculative_tokens": 16,
            "enable_adaptive_verification": True,
            "speculator_options": _llr_opts(eagle_steps=args.eagle_steps, quantize_draft_fp8=True),
        }

    results: dict[str, Any] = {}
    tokens_b1: dict[str, list[list[int]]] = {}
    tokens_b4: dict[str, list[list[int]]] = {}

    for m in methods:
        if m not in spec_map:
            raise ValueError(f"Unknown method {m!r}; available: {sorted(spec_map)}")
        res = _run_engine_benchmark(
            mode_name=m,
            model_id=args.model,
            dtype=args.dtype,
            spec_cfg=spec_map[m],
            formatted_prompts=formatted_prompts,
            items=items,
            batch_sizes=batch_sizes,
            max_tokens=args.max_tokens,
            max_model_len=args.max_model_len,
            gpu_mem_util=args.gpu_memory_utilization,
            temperature=args.temperature,
        )
        tokens_b1[m] = res.pop("_tokens_b1")
        tokens_b4[m] = res.pop("_tokens_b4")
        results[m] = res

    # Compute paired speedups + 95% bootstrap CIs vs AR, vs suffix, and vs eagle3
    comparisons: dict[str, Any] = {}
    e3_ref_key = "eagle3" if "eagle3" in results else ("eagle3_k8" if "eagle3_k8" in results else "")
    for B in batch_sizes:
        bkey = str(B)
        comp_b: dict[str, Any] = {}
        ar_waves = [w["wall_s"] for w in results["ar"]["by_batch"][bkey]["waves"]] if "ar" in results else []
        suf_waves = [w["wall_s"] for w in results["suffix"]["by_batch"][bkey]["waves"]] if "suffix" in results else []
        e3_waves = [w["wall_s"] for w in results[e3_ref_key]["by_batch"][bkey]["waves"]] if e3_ref_key else []
        for m in methods:
            m_waves = [w["wall_s"] for w in results[m]["by_batch"][bkey]["waves"]]
            entry: dict[str, Any] = {
                "agg_tps": results[m]["by_batch"][bkey]["agg_tps"],
                "tau": results[m]["by_batch"][bkey]["spec_metrics"]["tau"],
                "ttft_p50_ms": results[m]["by_batch"][bkey]["ttft_p50_ms"],
                "e2e_p95_ms": results[m]["by_batch"][bkey]["e2e_p95_ms"],
            }
            if ar_waves and m != "ar":
                entry["speedup_vs_ar"] = _paired_bootstrap_ratio_ci(ar_waves, m_waves)
            if suf_waves and m not in ("ar", "suffix"):
                entry["speedup_vs_suffix"] = _paired_bootstrap_ratio_ci(suf_waves, m_waves)
            if e3_waves and m != e3_ref_key:
                entry[f"speedup_vs_{e3_ref_key}"] = _paired_bootstrap_ratio_ci(e3_waves, m_waves)
            comp_b[m] = entry
        comparisons[bkey] = comp_b

    # Pairwise exact parity
    parity: dict[str, Any] = {}
    for label, tok_dict in [("B1", tokens_b1), ("B4", tokens_b4)]:
        if not any(tok_dict.values()):
            continue
        p_grp: dict[str, Any] = {}
        if "ar" in tok_dict and tok_dict["ar"]:
            for m in methods:
                if m != "ar" and tok_dict.get(m):
                    p_grp[f"{m}_vs_ar"] = _compute_parity(tok_dict["ar"], tok_dict[m])
        if "suffix" in tok_dict and tok_dict["suffix"] and "llr" in tok_dict and tok_dict["llr"]:
            p_grp["llr_vs_suffix"] = _compute_parity(tok_dict["suffix"], tok_dict["llr"])
        if e3_ref_key and tok_dict.get(e3_ref_key):
            for m in methods:
                if m != e3_ref_key and tok_dict.get(m):
                    p_grp[f"{m}_vs_{e3_ref_key}"] = _compute_parity(tok_dict[e3_ref_key], tok_dict[m])
        parity[label] = p_grp

    payload = {
        "provenance": {
            **_git_provenance(repo_root),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "gpu_vram_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            if torch.cuda.is_available()
            else 0.0,
            "vllm_version": vllm.__version__,
            "torch_version": torch.__version__,
            "triton_version": triton.__version__,
            "registered_custom_methods": reg,
            "model_id": args.model,
            "hf_model_revision": _hf_model_revision(args.model),
            "eagle3_model": args.eagle3_model or None,
            "dtype": args.dtype,
            "num_speculative_tokens": args.k,
            "max_tokens": args.max_tokens,
            "max_model_len": args.max_model_len,
            "temperature": args.temperature,
            "num_prompts": len(items),
            "suite": "workspace_repo_16" if args.workspace_suite else "mixed_32_cold",
            "corpus_meta": corpus_meta,
            "batch_sizes": batch_sizes,
            "chat_template": not args.no_chat_template,
            "enable_prefix_caching": False,
        },
        "comparisons": comparisons,
        "parity": parity,
        "results": results,
    }

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n================ SUMMARY TABLE ================", flush=True)
    for B in batch_sizes:
        bkey = str(B)
        print(f"\n--- Concurrency B = {B} ---", flush=True)
        for m in methods:
            c = comparisons[bkey][m]
            vs_ar = f"{c['speedup_vs_ar']['ratio']:.3f}x [{c['speedup_vs_ar']['ci95_low']:.3f}, {c['speedup_vs_ar']['ci95_high']:.3f}]" if "speedup_vs_ar" in c else "1.000x (ref)"
            vs_sf = f"{c['speedup_vs_suffix']['ratio']:.3f}x [{c['speedup_vs_suffix']['ci95_low']:.3f}, {c['speedup_vs_suffix']['ci95_high']:.3f}]" if "speedup_vs_suffix" in c else "-"
            print(
                f"  {m:11s} | {c['agg_tps']:7.1f} tok/s | tau={c['tau']:.3f} | vs AR={vs_ar:24s} | vs suffix={vs_sf} | E2E_p95={c['e2e_p95_ms']:.0f}ms",
                flush=True,
            )
    print(f"\nParity summary: {json.dumps(parity, indent=2)}", flush=True)
    print(f"Saved -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
