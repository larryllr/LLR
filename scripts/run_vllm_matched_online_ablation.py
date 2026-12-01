#!/usr/bin/env python3
"""Matched Multi-Seed Natural-EOS Online Poisson Ablation on Unmodified `vllm serve`.

Cleanly separates every factor inside universal `method="llr"` via a 6-arm 2x2 factorial
ablation over (BF16 vs. SM89 FP8 draft) x (regraft+bank OFF vs. ON), giving stock `eagle3`
the EXACT same vLLM native Dynamic-K schedule `[(1,8,8),(9,16,5),(17,1024,4)]` and matched
BF16 draft weights across Arms 2-4, across 3 independent Poisson arrival seeds (48 reqs/seed
= 144 reqs/arm/rate) with natural EOS stopping (`enable_thinking=False`, `max_tokens=384`):

  1. `e3_k8_bf16`          : Stock `eagle3`, static K=8, BF16 draft
  2. `e3_dyn_bf16`         : Stock `eagle3`, Dynamic K `[(1,8,8),(9,16,5),(17,1024,4)]`, BF16 draft
  3. `llr_dyn_bf16_nograft`: Unified `llr`, Dynamic K, BF16 draft, `enable_regraft=False, enable_ngram_bank=False`
  4. `llr_dyn_bf16_full`   : Unified `llr`, Dynamic K, BF16 draft, `enable_regraft=True, enable_ngram_bank=True`
  5. `llr_dyn_fp8_nograft` : Unified `llr`, Dynamic K, SM89 FP8 draft, `enable_regraft=False, enable_ngram_bank=False`
  6. `llr_dyn_fp8_full`    : Unified `llr`, Dynamic K, SM89 FP8 draft, `enable_regraft=True, enable_ngram_bank=True`

(Stock `vllm==0.34.0` rejects `"quantization"` in `Eagle3SpeculatorConfig` and raises
`ValueError` on `"draft_lm_head_quantization":"fp8"` for EAGLE-3's separate 32K `lm_head`,
so draft precision is isolated across Arms 3->5 and 4->6.) All LLR arms run strictly
request-scoped (`VLLM_LLR_TENANT_ISOLATION=1`, `--disable-prefix-caching`), with a fresh
`vllm serve` process restarted for every `(arm, rate)` pair, and full-text SHA-256 hashes +
natural EOS rates archived per request.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import pathlib
import random
import signal
import subprocess
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_vllm_concurrent_bench import (  # noqa: E402
    _build_32_mixed_prompts,
    _git_provenance,
    _hf_model_revision,
    _percentile,
)

DYN_K_SCHEDULE: list[list[int]] = [[1, 8, 8], [9, 16, 5], [17, 1024, 4]]


def _paired_bootstrap_ratio_ci(
    base_vals: list[float],
    cand_vals: list[float],
    *,
    n_boot: int = 10000,
    seed: int = 20261130,
) -> dict[str, Any]:
    b = np.asarray(base_vals, dtype=np.float64)
    c = np.asarray(cand_vals, dtype=np.float64)
    n = len(b)
    point = float(b.sum() / max(c.sum(), 1e-12))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    ratios = b[idx].sum(axis=1) / np.maximum(c[idx].sum(axis=1), 1e-12)
    return {
        "ratio": round(point, 4),
        "ci95_low": round(float(np.percentile(ratios, 2.5)), 4),
        "ci95_high": round(float(np.percentile(ratios, 97.5)), 4),
        "n": n,
    }


def _block_bootstrap_ratio_ci(
    base_vals: list[float],
    cand_vals: list[float],
    *,
    block_size: int = 4,
    n_boot: int = 10000,
    seed: int = 20261130,
) -> dict[str, Any]:
    n = len(base_vals)
    assert n == len(cand_vals) and n > 0
    blocks = [(i, min(i + block_size, n)) for i in range(0, n, block_size)]
    nb = len(blocks)
    point = sum(base_vals) / max(sum(cand_vals), 1e-12)
    rng = random.Random(seed)
    ratios: list[float] = []
    for _ in range(n_boot):
        sb = 0.0
        sc = 0.0
        for _ in range(nb):
            lo, hi = blocks[rng.randrange(nb)]
            sb += sum(base_vals[lo:hi])
            sc += sum(cand_vals[lo:hi])
        ratios.append(sb / max(sc, 1e-12))
    ratios.sort()
    return {
        "ratio": round(point, 4),
        "ci95_low": round(ratios[max(0, int(0.025 * n_boot))], 4),
        "ci95_high": round(ratios[min(n_boot - 1, int(0.975 * n_boot))], 4),
        "block_size": block_size,
        "n_blocks": nb,
        "n_boot": n_boot,
        "seed": seed,
    }


def _spec_config_for_arm(arm: str, eagle3_model: str) -> tuple[dict[str, Any], dict[str, str]]:
    if arm == "e3_k8_bf16":
        return (
            {
                "method": "eagle3",
                "model": eagle3_model,
                "num_speculative_tokens": 8,
            },
            {},
        )
    if arm == "e3_dyn_bf16":
        return (
            {
                "method": "eagle3",
                "model": eagle3_model,
                "num_speculative_tokens": 8,
                "num_speculative_tokens_per_batch_size": DYN_K_SCHEDULE,
            },
            {},
        )
    if arm == "e3_dyn_fp8head":
        return (
            {
                "method": "eagle3",
                "model": eagle3_model,
                "num_speculative_tokens": 8,
                "num_speculative_tokens_per_batch_size": DYN_K_SCHEDULE,
                "draft_lm_head_quantization": "fp8",
            },
            {},
        )
    if arm == "llr_dyn_bf16_nograft":
        return (
            {
                "method": "llr",
                "model": eagle3_model,
                "num_speculative_tokens": 8,
                "speculator_options": {
                    "quantize_draft_fp8": False,
                    "enable_regraft": False,
                    "enable_ngram_bank": False,
                    "tenant_isolation": True,
                },
            },
            {"VLLM_LLR_QUANTIZE_DRAFT_FP8": "0", "VLLM_LLR_TENANT_ISOLATION": "1"},
        )
    if arm == "llr_dyn_bf16_full":
        return (
            {
                "method": "llr",
                "model": eagle3_model,
                "num_speculative_tokens": 8,
                "speculator_options": {
                    "quantize_draft_fp8": False,
                    "enable_regraft": True,
                    "enable_ngram_bank": True,
                    "tenant_isolation": True,
                },
            },
            {"VLLM_LLR_QUANTIZE_DRAFT_FP8": "0", "VLLM_LLR_TENANT_ISOLATION": "1"},
        )
    if arm == "llr_dyn_fp8_nograft":
        return (
            {
                "method": "llr",
                "model": eagle3_model,
                "num_speculative_tokens": 8,
                "speculator_options": {
                    "quantize_draft_fp8": True,
                    "enable_regraft": False,
                    "enable_ngram_bank": False,
                    "tenant_isolation": True,
                },
            },
            {"VLLM_LLR_QUANTIZE_DRAFT_FP8": "1", "VLLM_LLR_TENANT_ISOLATION": "1"},
        )
    if arm == "llr_dyn_fp8_full":
        return (
            {
                "method": "llr",
                "model": eagle3_model,
                "num_speculative_tokens": 8,
                "speculator_options": {
                    "quantize_draft_fp8": True,
                    "enable_regraft": True,
                    "enable_ngram_bank": True,
                    "tenant_isolation": True,
                },
            },
            {"VLLM_LLR_QUANTIZE_DRAFT_FP8": "1", "VLLM_LLR_TENANT_ISOLATION": "1"},
        )
    raise ValueError(f"Unknown arm: {arm}")


async def _wait_server_ready(base_url: str, timeout_s: float = 360.0) -> None:
    import httpx

    t0 = time.perf_counter()
    async with httpx.AsyncClient(timeout=10.0) as client:
        while time.perf_counter() - t0 < timeout_s:
            try:
                r = await client.get(f"{base_url}/health")
                if r.status_code == 200:
                    return
            except Exception:
                pass
            await asyncio.sleep(1.5)
    raise TimeoutError(f"vllm serve did not become healthy within {timeout_s}s")


async def _send_one_req(
    client: Any,
    base_url: str,
    model: str,
    req_idx: int,
    item: dict[str, str],
    max_tokens: int,
    in_flight: list[int],
    peak_in_flight: list[int],
) -> dict[str, Any]:
    in_flight[0] += 1
    if in_flight[0] > peak_in_flight[0]:
        peak_in_flight[0] = in_flight[0]

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": item["prompt"]}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t_start = time.perf_counter()
    t_first: float | None = None
    t_prev: float | None = None
    itls_ms: list[float] = []
    comp_tokens = 0
    finish_reason = "unknown"
    text_parts: list[str] = []

    try:
        async with client.stream("POST", f"{base_url}/v1/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                body = line[6:].strip()
                if body == "[DONE]":
                    break
                try:
                    ev = json.loads(body)
                except Exception:
                    continue
                usage = ev.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens"):
                    comp_tokens = int(usage["completion_tokens"])
                choices = ev.get("choices") or []
                if choices:
                    ch0 = choices[0]
                    fr = ch0.get("finish_reason")
                    if fr:
                        finish_reason = str(fr)
                    delta = ch0.get("delta") or {}
                    piece = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if piece:
                        text_parts.append(piece)
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now
                        elif t_prev is not None:
                            itls_ms.append((now - t_prev) * 1000.0)
                        t_prev = now
        t_end = time.perf_counter()
        if t_first is None:
            t_first = t_end
        if comp_tokens <= 0:
            comp_tokens = max(1, len(itls_ms) + 1)
        ttft_ms = (t_first - t_start) * 1000.0
        e2e_ms = (t_end - t_start) * 1000.0
        tpot_ms = (e2e_ms - ttft_ms) / max(comp_tokens - 1, 1)
        full_text = "".join(text_parts)
        return {
            "req_idx": req_idx,
            "id": item["id"],
            "domain": item["domain"],
            "tokens": comp_tokens,
            "finish_reason": finish_reason,
            "hit_eos": finish_reason == "stop",
            "text_sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16],
            "ttft_ms": round(ttft_ms, 2),
            "tpot_ms": round(tpot_ms, 2),
            "e2e_ms": round(e2e_ms, 2),
            "itl_p95_ms": round(_percentile(itls_ms, 95.0), 2) if itls_ms else 0.0,
        }
    finally:
        in_flight[0] -= 1


async def _run_one_seed_trace(
    base_url: str,
    model: str,
    base_items: list[dict[str, str]],
    rate_rps: float,
    max_tokens: int,
    num_requests: int,
    seed: int,
    warmup: bool = False,
) -> dict[str, Any]:
    import httpx

    rng = random.Random(seed)
    # Build independent shuffled prompt order & independent Poisson inter-arrival times per seed
    pool = (base_items * ((num_requests + len(base_items) - 1) // len(base_items)))[:num_requests]
    order = list(range(num_requests))
    rng.shuffle(order)
    items = [pool[i] for i in order]

    arrivals: list[float] = []
    t_acc = 0.0
    for i in range(num_requests):
        if i > 0:
            u = max(1e-12, rng.random())
            t_acc += -math.log(u) / rate_rps
        arrivals.append(t_acc)

    limits = httpx.Limits(max_connections=128, max_keepalive_connections=64)
    async with httpx.AsyncClient(timeout=300.0, limits=limits) as client:
        if warmup:
            await _send_one_req(client, base_url, model, -1, base_items[0], 24, [0], [0])
            await asyncio.sleep(0.5)

        in_flight = [0]
        peak_in_flight = [0]
        tasks: list[asyncio.Task[dict[str, Any]]] = []
        t0 = time.perf_counter()

        async def _scheduled(idx: int, delay_s: float) -> dict[str, Any]:
            wait = delay_s - (time.perf_counter() - t0)
            if wait > 0:
                await asyncio.sleep(wait)
            return await _send_one_req(
                client, base_url, model, idx, items[idx], max_tokens, in_flight, peak_in_flight
            )

        for i in range(num_requests):
            tasks.append(asyncio.create_task(_scheduled(i, arrivals[i])))

        records = await asyncio.gather(*tasks)
        wall_s = time.perf_counter() - t0

    tot_tok = sum(r["tokens"] for r in records)
    eos_cnt = sum(1 for r in records if r["hit_eos"])
    ttfts = [r["ttft_ms"] for r in records]
    tpots = [r["tpot_ms"] for r in records]
    e2es = [r["e2e_ms"] for r in records]
    return {
        "seed": seed,
        "rate_rps": rate_rps,
        "num_requests": len(records),
        "peak_in_flight": peak_in_flight[0],
        "wall_s": round(wall_s, 3),
        "total_tokens": tot_tok,
        "mean_tokens": round(tot_tok / max(len(records), 1), 1),
        "eos_count": eos_cnt,
        "eos_rate": round(eos_cnt / max(len(records), 1), 4),
        "sustained_tps": round(tot_tok / max(wall_s, 1e-9), 2),
        "ttft_p50_ms": round(_percentile(ttfts, 50.0), 2),
        "ttft_p95_ms": round(_percentile(ttfts, 95.0), 2),
        "tpot_p50_ms": round(_percentile(tpots, 50.0), 2),
        "e2e_mean_ms": round(float(np.mean(e2es)), 2),
        "e2e_p50_ms": round(_percentile(e2es, 50.0), 2),
        "e2e_p95_ms": round(_percentile(e2es, 95.0), 2),
        "requests": records,
    }


def _summarize_pooled(seed_runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    all_reqs: list[dict[str, Any]] = []
    tot_tok = 0
    tot_wall = 0.0
    peak_max = 0
    for sk in sorted(seed_runs.keys()):
        sr = seed_runs[sk]
        all_reqs.extend(sr["requests"])
        tot_tok += sr["total_tokens"]
        tot_wall += sr["wall_s"]
        peak_max = max(peak_max, sr["peak_in_flight"])
    eos_cnt = sum(1 for r in all_reqs if r["hit_eos"])
    ttfts = [r["ttft_ms"] for r in all_reqs]
    tpots = [r["tpot_ms"] for r in all_reqs]
    e2es = [r["e2e_ms"] for r in all_reqs]
    return {
        "num_seeds": len(seed_runs),
        "num_requests": len(all_reqs),
        "peak_in_flight_max": peak_max,
        "total_tokens": tot_tok,
        "mean_tokens": round(tot_tok / max(len(all_reqs), 1), 1),
        "eos_count": eos_cnt,
        "eos_rate": round(eos_cnt / max(len(all_reqs), 1), 4),
        "sustained_tps": round(tot_tok / max(tot_wall, 1e-9), 2),
        "ttft_p50_ms": round(_percentile(ttfts, 50.0), 2),
        "ttft_p95_ms": round(_percentile(ttfts, 95.0), 2),
        "tpot_p50_ms": round(_percentile(tpots, 50.0), 2),
        "e2e_mean_ms": round(float(np.mean(e2es)), 2),
        "e2e_p50_ms": round(_percentile(e2es, 50.0), 2),
        "e2e_p95_ms": round(_percentile(e2es, 95.0), 2),
    }


def _compute_comparisons(
    results: dict[str, Any],
    rates: list[float],
    seeds: list[int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    pairs = [
        ("e3_dyn_bf16", "e3_k8_bf16"),
        ("llr_dyn_bf16_nograft", "e3_dyn_bf16"),
        ("llr_dyn_bf16_full", "llr_dyn_bf16_nograft"),
        ("llr_dyn_bf16_full", "e3_dyn_bf16"),
        ("llr_dyn_fp8_nograft", "llr_dyn_bf16_nograft"),
        ("llr_dyn_fp8_full", "llr_dyn_fp8_nograft"),
        ("llr_dyn_fp8_nograft", "e3_dyn_bf16"),
        ("llr_dyn_fp8_nograft", "e3_k8_bf16"),
        ("llr_dyn_fp8_full", "llr_dyn_bf16_full"),
        ("llr_dyn_fp8_full", "e3_dyn_bf16"),
        ("llr_dyn_fp8_full", "e3_k8_bf16"),
    ]
    comparisons: dict[str, Any] = {}
    parity: dict[str, Any] = {}

    for rate in rates:
        rk = f"{rate:.1f}"
        comparisons[rk] = {}
        parity[rk] = {}

        # Parity vs e3_k8_bf16 and vs e3_dyn_bf16 (exact output SHA-256 match across all 144 reqs)
        for ref_arm in ("e3_k8_bf16", "e3_dyn_bf16"):
            if ref_arm not in results or rk not in results[ref_arm]:
                continue
            ref_hashes = [
                r["text_sha256"]
                for s in seeds
                for r in results[ref_arm][rk]["by_seed"][str(s)]["requests"]
            ]
            for arm in results:
                if arm == ref_arm or rk not in results[arm]:
                    continue
                cand_hashes = [
                    r["text_sha256"]
                    for s in seeds
                    for r in results[arm][rk]["by_seed"][str(s)]["requests"]
                ]
                eq = sum(1 for a, b in zip(ref_hashes, cand_hashes) if a == b)
                parity[rk][f"{arm}_vs_{ref_arm}"] = f"{eq}/{len(ref_hashes)}"

        for cand, base in pairs:
            if cand not in results or base not in results:
                continue
            if rk not in results[cand] or rk not in results[base]:
                continue
            b_all: list[float] = []
            c_all: list[float] = []
            per_seed: dict[str, float] = {}
            for s in seeds:
                sk = str(s)
                b_s = [r["e2e_ms"] for r in results[base][rk]["by_seed"][sk]["requests"]]
                c_s = [r["e2e_ms"] for r in results[cand][rk]["by_seed"][sk]["requests"]]
                b_all.extend(b_s)
                c_all.extend(c_s)
                per_seed[sk] = round(sum(b_s) / max(sum(c_s), 1e-12), 4)
            comparisons[rk][f"{cand}_vs_{base}"] = {
                "pooled_point_ci": _paired_bootstrap_ratio_ci(b_all, c_all),
                "pooled_block4_ci": _block_bootstrap_ratio_ci(b_all, c_all, block_size=4),
                "per_seed_ratios": per_seed,
            }
    return comparisons, parity


def main() -> int:
    parser = argparse.ArgumentParser(description="Matched Multi-Seed Natural-EOS Online Poisson vLLM Ablation.")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--eagle3-model", default="Tengyunw/qwen3_8b_eagle3")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-mem-util", type=float, default=0.88)
    parser.add_argument("--rates", default="2.0,4.0")
    parser.add_argument("--seeds", default="101,202,303")
    parser.add_argument("--num-requests", type=int, default=48)
    parser.add_argument(
        "--arms",
        default="e3_k8_bf16,e3_dyn_bf16,llr_dyn_bf16_nograft,llr_dyn_bf16_full,llr_dyn_fp8_nograft,llr_dyn_fp8_full",
    )
    parser.add_argument("--port", type=int, default=8125)
    parser.add_argument("--out", default="/content/l4_vllm_matched_online_ablation.json")
    args = parser.parse_args()

    import torch
    import vllm

    base_items = _build_32_mixed_prompts()
    rates = [float(x.strip()) for x in args.rates.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    base_url = f"http://127.0.0.1:{args.port}"
    out_path = pathlib.Path(args.out)

    results: dict[str, Any] = {}
    # Resume cleanly if partial output already exists
    if out_path.is_file():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            results = prev.get("results", {})
        except Exception:
            results = {}

    def _save_snapshot() -> None:
        comparisons, parity = _compute_comparisons(results, rates, seeds)
        payload = {
            "benchmark": "vllm_matched_multiseed_natural_eos_online_ablation",
            "provenance": {
                **_git_provenance(REPO_ROOT),
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "vllm_version": vllm.__version__,
                "torch_version": torch.__version__,
                "model_id": args.model,
                "hf_model_revision": _hf_model_revision(args.model),
                "eagle3_model": args.eagle3_model,
                "dtype": args.dtype,
                "max_tokens": args.max_tokens,
                "enable_thinking": False,
                "max_model_len": args.max_model_len,
                "max_num_seqs": 32,
                "enable_prefix_caching": False,
                "dynamic_k_schedule": DYN_K_SCHEDULE,
                "rates": rates,
                "seeds": seeds,
                "num_requests_per_seed": args.num_requests,
                "total_requests_per_arm_rate": args.num_requests * len(seeds),
            },
            "parity": parity,
            "comparisons": comparisons,
            "results": results,
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    vllm_bin = pathlib.Path(sys.executable).parent / "vllm"

    for arm in arms:
        results.setdefault(arm, {})
        spec_cfg, env_extra = _spec_config_for_arm(arm, args.eagle3_model)
        env = os.environ.copy()
        for k in (
            "VLLM_LLR_CORPUS_PATH",
            "VLLM_LLR_QUANTIZE_DRAFT_FP8",
            "VLLM_LLR_TENANT_ISOLATION",
            "VLLM_LLR_ENABLE_REGRAFT",
            "VLLM_LLR_ENABLE_NGRAM_BANK",
        ):
            env.pop(k, None)
        env.update(env_extra)

        cmd = (
            [str(vllm_bin), "serve", args.model]
            if vllm_bin.is_file()
            else [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", args.model]
        ) + [
            "--dtype", args.dtype,
            "--gpu-memory-utilization", str(args.gpu_mem_util),
            "--max-model-len", str(args.max_model_len),
            "--max-num-seqs", "32",
            "--disable-prefix-caching",
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "--speculative-config", json.dumps(spec_cfg),
        ]

        for rate in rates:
            rk = f"{rate:.1f}"
            if rk in results[arm] and len(results[arm][rk].get("by_seed", {})) == len(seeds):
                print(f"[SKIP already completed] arm={arm} lambda={rk}", flush=True)
                continue

            print(f"\n=== [Matched Online] Launching fresh stock vllm serve ({arm}, lambda={rk}) ===", flush=True)
            log_path = f"/tmp/vllm_matched_{arm}_{rk}.log"
            log_f = open(log_path, "w")
            proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            try:
                asyncio.run(_wait_server_ready(base_url, timeout_s=360.0))
                by_seed: dict[str, Any] = {}
                for si, seed in enumerate(seeds):
                    sr = asyncio.run(
                        _run_one_seed_trace(
                            base_url,
                            args.model,
                            base_items,
                            rate,
                            args.max_tokens,
                            args.num_requests,
                            seed,
                            warmup=(si == 0),
                        )
                    )
                    by_seed[str(seed)] = sr
                    print(
                        f"  [{arm:20s} l={rk} s={seed}] peak={sr['peak_in_flight']:2d} | "
                        f"eos={sr['eos_count']}/{sr['num_requests']} (mean={sr['mean_tokens']:.0f}t) | "
                        f"sust={sr['sustained_tps']:6.1f} tok/s | TTFT={sr['ttft_p50_ms']:.0f}/{sr['ttft_p95_ms']:.0f}ms | "
                        f"E2E={sr['e2e_p50_ms']:.0f}/{sr['e2e_p95_ms']:.0f}ms (mean={sr['e2e_mean_ms']:.0f}ms)",
                        flush=True,
                    )
                    time.sleep(1.5)
                pooled = _summarize_pooled(by_seed)
                results[arm][rk] = {"spec_config": spec_cfg, "pooled": pooled, "by_seed": by_seed}
                print(
                    f"  ==> POOLED [{arm:20s} l={rk}] eos={pooled['eos_rate']*100:.1f}% (mean={pooled['mean_tokens']:.0f}t) | "
                    f"sust={pooled['sustained_tps']:6.1f} tok/s | TTFT={pooled['ttft_p50_ms']:.0f}/{pooled['ttft_p95_ms']:.0f}ms | "
                    f"E2E={pooled['e2e_p50_ms']:.0f}/{pooled['e2e_p95_ms']:.0f}ms (mean={pooled['e2e_mean_ms']:.0f}ms)",
                    flush=True,
                )
                _save_snapshot()
            finally:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    proc.wait(timeout=20)
                except Exception:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except Exception:
                        pass
                log_f.close()
                time.sleep(3)

    _save_snapshot()
    final = json.loads(out_path.read_text(encoding="utf-8"))
    print("\n================ MATCHED ONLINE ABLATION SUMMARY ================", flush=True)
    for rate in rates:
        rk = f"{rate:.1f}"
        print(f"\n--- lambda = {rk} req/s (3 seeds x {args.num_requests} = {3*args.num_requests} reqs) ---", flush=True)
        for ck, cv in final["comparisons"][rk].items():
            pt = cv["pooled_point_ci"]
            bk = cv["pooled_block4_ci"]
            print(
                f"  {ck:44s}: {pt['ratio']:.4f}x | blk4=[{bk['ci95_low']:.4f}, {bk['ci95_high']:.4f}] | seeds={cv['per_seed_ratios']}",
                flush=True,
            )
    print(f"\nParity: {json.dumps(final['parity'], indent=2)}", flush=True)
    print(f"Saved -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
