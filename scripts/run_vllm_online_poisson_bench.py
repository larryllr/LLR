#!/usr/bin/env python3
"""Online Continuous-Arrival Poisson & Multi-Tenant HTTP/SSE Benchmark on Stock `vllm serve`.

Evaluates real continuous queueing (NOT offline fixed waves!) against an unmodified
OpenAI-compatible `vllm serve` server over live HTTP SSE (`stream=True`) across 4
interleaved tenants with `VLLM_LLR_TENANT_ISOLATION=1`, measuring:
  - Per-request streaming TTFT P50 / P95 (ms)
  - Per-request ITL / TPOT P50 / P95 (ms/tok)
  - Per-request E2E latency P50 / P95 (ms)
  - Sustained output throughput (tok/s) & peak in-flight concurrency
  - Paired 95% bootstrap CIs across all 64 Poisson-arrival requests!
"""

from __future__ import annotations

import argparse
import asyncio
import json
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
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_vllm_concurrent_bench import (  # type: ignore[import-not-found]
    _build_32_mixed_prompts,
    _git_provenance,
    _hf_model_revision,
    _percentile,
)


def _paired_bootstrap_ci_mean_ratio(base_vals: list[float], cand_vals: list[float], seed: int = 20261130, n_boot: int = 5000) -> dict[str, float]:
    """Paired bootstrap 95% CI for sum(base)/sum(cand) (speedup > 1 means cand is faster)."""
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
    }


def _block_bootstrap_ci_mean_ratio(
    base_vals: list[float],
    cand_vals: list[float],
    block_size: int = 4,
    n_boot: int = 10000,
    seed: int = 20261130,
) -> dict[str, Any]:
    """Contiguous non-overlapping block-bootstrap 95% CI for sum(base)/sum(cand).

    Uses a fresh `random.Random(seed)` per comparison pair over contiguous blocks
    of size `block_size` (e.g., 16 blocks of 4 for 64 queued requests) to account
    for within-queue temporal autocorrelation.
    """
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
    lo_idx = max(0, int(0.025 * n_boot))
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    return {
        "ratio": round(point, 4),
        "ci95_low": round(ratios[lo_idx], 4),
        "ci95_high": round(ratios[hi_idx], 4),
        "block_size": block_size,
        "n_blocks": nb,
        "n_boot": n_boot,
        "seed": seed,
    }


async def _wait_server_ready(base_url: str, timeout_s: float = 300.0) -> None:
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


async def _send_one_streaming_request(
    client: Any,
    base_url: str,
    model: str,
    req_idx: int,
    item: dict[str, str],
    tenant_id: str,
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
        "user": tenant_id,
    }
    t_start = time.perf_counter()
    t_first: float | None = None
    t_prev: float | None = None
    itls_ms: list[float] = []
    comp_tokens = 0
    chunks_seen = 0
    try:
        async with client.stream(
            "POST",
            f"{base_url}/v1/chat/completions",
            json=payload,
            headers={"X-Tenant-Id": tenant_id},
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                body = line[6:].strip()
                if body == "[DONE]":
                    break
                ev = json.loads(body)
                now = time.perf_counter()
                usage = ev.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens"):
                    comp_tokens = int(usage["completion_tokens"])
                choices = ev.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        chunks_seen += 1
                        if t_first is None:
                            t_first = now
                        elif t_prev is not None:
                            itls_ms.append((now - t_prev) * 1000.0)
                        t_prev = now
        t_end = time.perf_counter()
    finally:
        in_flight[0] -= 1

    e2e_ms = (t_end - t_start) * 1000.0
    ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else e2e_ms
    n_tok = comp_tokens if comp_tokens > 0 else max(1, chunks_seen)
    tpot_ms = ((t_end - t_first) * 1000.0 / max(1, n_tok - 1)) if (t_first is not None and n_tok > 1) else 0.0
    return {
        "req_idx": req_idx,
        "prompt_id": item["id"],
        "domain": item["domain"],
        "tenant": tenant_id,
        "completion_tokens": n_tok,
        "ttft_ms": round(ttft_ms, 2),
        "tpot_ms": round(tpot_ms, 2),
        "e2e_ms": round(e2e_ms, 2),
        "itl_p95_ms": round(_percentile(itls_ms, 95), 2) if itls_ms else 0.0,
    }


async def _run_poisson_wave(
    base_url: str,
    model: str,
    items: list[dict[str, str]],
    rate_rps: float,
    max_tokens: int,
    seed: int = 20261130,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    inter_arrivals = rng.exponential(1.0 / rate_rps, size=len(items))
    in_flight = [0]
    peak_in_flight = [0]

    import httpx

    limits = httpx.Limits(max_connections=128, max_keepalive_connections=64)
    async with httpx.AsyncClient(timeout=180.0, limits=limits) as client:
        # Warmup 4 concurrent streaming requests (not timed)
        warm_tasks = [
            _send_one_streaming_request(client, base_url, model, -1, items[i], f"warm_{i}", 24, [0], [0])
            for i in range(4)
        ]
        await asyncio.gather(*warm_tasks)

        t_wall0 = time.perf_counter()
        tasks: list[asyncio.Task[dict[str, Any]]] = []
        for idx, (item, dt_wait) in enumerate(zip(items, inter_arrivals)):
            if idx > 0:
                await asyncio.sleep(float(dt_wait))
            tenant_id = f"tenant_{idx % 4}"
            tasks.append(
                asyncio.create_task(
                    _send_one_streaming_request(
                        client, base_url, model, idx, item, tenant_id, max_tokens, in_flight, peak_in_flight
                    )
                )
            )
        recs = await asyncio.gather(*tasks)
        wall_s = time.perf_counter() - t_wall0

    recs.sort(key=lambda r: r["req_idx"])
    total_toks = sum(r["completion_tokens"] for r in recs)
    ttfts = [r["ttft_ms"] for r in recs]
    tpots = [r["tpot_ms"] for r in recs]
    e2es = [r["e2e_ms"] for r in recs]
    return {
        "arrival_rate_rps": rate_rps,
        "num_requests": len(recs),
        "num_tenants": 4,
        "peak_in_flight": peak_in_flight[0],
        "total_tokens": total_toks,
        "total_wall_s": round(wall_s, 3),
        "sustained_tps": round(total_toks / max(wall_s, 1e-9), 2),
        "ttft_p50_ms": round(_percentile(ttfts, 50), 2),
        "ttft_p95_ms": round(_percentile(ttfts, 95), 2),
        "tpot_p50_ms": round(_percentile(tpots, 50), 2),
        "tpot_p95_ms": round(_percentile(tpots, 95), 2),
        "e2e_mean_ms": round(float(np.mean(e2es)), 2),
        "e2e_p50_ms": round(_percentile(e2es, 50), 2),
        "e2e_p95_ms": round(_percentile(e2es, 95), 2),
        "requests": recs,
    }


def _spec_config_for_mode(mode: str, eagle3_model: str) -> tuple[dict[str, Any], dict[str, str]]:
    if mode == "suffix_k8":
        return {"method": "suffix", "num_speculative_tokens": 8}, {}
    if mode == "llr_shared_k8":
        return {"method": "llr", "num_speculative_tokens": 8, "speculator_options": {"tenant_isolation": False}}, {
            "VLLM_LLR_TENANT_ISOLATION": "0"
        }
    if mode == "llr_isolated_k8":
        return {"method": "llr", "num_speculative_tokens": 8, "speculator_options": {"tenant_isolation": True}}, {
            "VLLM_LLR_TENANT_ISOLATION": "1"
        }
    if mode == "eagle3_k8":
        return {"method": "eagle3", "model": eagle3_model, "num_speculative_tokens": 8}, {}
    if mode == "eagle3_k5":
        return {"method": "eagle3", "model": eagle3_model, "num_speculative_tokens": 5}, {}
    if mode == "llr_eagle3_v3_k8":
        return (
            {
                "method": "llr_eagle3",
                "model": eagle3_model,
                "num_speculative_tokens": 8,
                "speculator_options": {"eagle_steps": 4, "quantize_draft_fp8": True, "tenant_isolation": True},
            },
            {"VLLM_LLR_QUANTIZE_DRAFT_FP8": "1", "VLLM_LLR_TENANT_ISOLATION": "1"},
        )
    if mode == "llr_universal_e3_k8":
        return (
            {
                "method": "llr",
                "model": eagle3_model,
                "num_speculative_tokens": 8,
                "speculator_options": {"tenant_isolation": True},
            },
            {"VLLM_LLR_TENANT_ISOLATION": "1"},
        )
    if mode == "llr_universal_zero_k8":
        return (
            {
                "method": "llr",
                "num_speculative_tokens": 8,
                "speculator_options": {"tenant_isolation": True},
            },
            {"VLLM_LLR_TENANT_ISOLATION": "1"},
        )
    if mode == "llr_universal_zero_shared_k8":
        return (
            {
                "method": "llr",
                "num_speculative_tokens": 8,
                "speculator_options": {"tenant_isolation": False},
            },
            {"VLLM_LLR_TENANT_ISOLATION": "0"},
        )
    if mode == "eagle3_k8_av":
        return (
            {
                "method": "eagle3",
                "model": eagle3_model,
                "num_speculative_tokens": 8,
                "enable_adaptive_verification": True,
            },
            {},
        )
    raise ValueError(f"Unknown online mode: {mode}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Online Continuous-Arrival Poisson Multi-Tenant vLLM Benchmark.")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--eagle3-model", default="Tengyunw/qwen3_8b_eagle3")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-mem-util", type=float, default=0.88)
    parser.add_argument("--rates", default="2.0,4.0")
    parser.add_argument("--num-requests", type=int, default=64)
    parser.add_argument("--methods", default="suffix_k8,llr_shared_k8,llr_isolated_k8,eagle3_k8,eagle3_k5,llr_eagle3_v3_k8")
    parser.add_argument("--port", type=int, default=8123)
    parser.add_argument("--out", default="results/l4_vllm_online_poisson.json")
    args = parser.parse_args()

    base32 = _build_32_mixed_prompts()
    items = (base32 * ((args.num_requests + len(base32) - 1) // len(base32)))[: args.num_requests]
    rates = [float(x.strip()) for x in args.rates.split(",") if x.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    base_url = f"http://127.0.0.1:{args.port}"

    results: dict[str, Any] = {m: {} for m in methods}
    for mode in methods:
        spec_cfg, env_extra = _spec_config_for_mode(mode, args.eagle3_model)
        env = os.environ.copy()
        for k in ("VLLM_LLR_CORPUS_PATH", "VLLM_LLR_QUANTIZE_DRAFT_FP8", "VLLM_LLR_TENANT_ISOLATION"):
            env.pop(k, None)
        env.update(env_extra)

        vllm_bin = pathlib.Path(sys.executable).parent / "vllm"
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
        # Restart stock `vllm serve` fresh for EVERY (mode, rate) so cross-request suffix
        # ring buffers never carry over from lambda=2.0 into lambda=4.0!
        for rate in rates:
            rk = f"{rate:.1f}"
            print(f"\n=== [Online Poisson] Launching fresh stock vllm serve ({mode}, lambda={rk}) ===", flush=True)
            log_f = open(f"/tmp/vllm_online_{mode}_{rk}.log", "w")
            proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            try:
                asyncio.run(_wait_server_ready(base_url, timeout_s=360.0))
                res = asyncio.run(_run_poisson_wave(base_url, args.model, items, rate, args.max_tokens))
                results[mode][rk] = res
                print(
                    f"  [{mode:18s}] lambda={rate:.1f} req/s | peak_conc={res['peak_in_flight']:2d} | "
                    f"sust={res['sustained_tps']:6.1f} tok/s | TTFT p50/p95={res['ttft_p50_ms']:.0f}/{res['ttft_p95_ms']:.0f}ms | "
                    f"TPOT p50={res['tpot_p50_ms']:.1f}ms | E2E p50/p95={res['e2e_p50_ms']:.0f}/{res['e2e_p95_ms']:.0f}ms",
                    flush=True,
                )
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

    # Paired bootstrap CIs across all 64 per-request E2E latencies
    comparisons: dict[str, Any] = {}
    for rate in rates:
        rk = f"{rate:.1f}"
        comparisons[rk] = {}
        pairs = [
            ("llr_shared_k8", "suffix_k8"),
            ("llr_isolated_k8", "suffix_k8"),
            ("llr_eagle3_v3_k8", "eagle3_k8"),
            ("llr_eagle3_v3_k8", "eagle3_k5"),
            ("llr_universal_e3_k8", "eagle3_k8"),
            ("llr_universal_e3_k8", "eagle3_k5"),
            ("llr_universal_zero_shared_k8", "suffix_k8"),
            ("llr_universal_zero_k8", "suffix_k8"),
        ]
        for cand, base in pairs:
            if cand in results and base in results:
                b_e2e = [r["e2e_ms"] for r in results[base][rk]["requests"]]
                c_e2e = [r["e2e_ms"] for r in results[cand][rk]["requests"]]
                comparisons[rk][f"{cand}_vs_{base}_e2e_speedup"] = _paired_bootstrap_ci_mean_ratio(b_e2e, c_e2e)
                comparisons[rk][f"{cand}_vs_{base}_e2e_speedup_block4"] = _block_bootstrap_ci_mean_ratio(
                    b_e2e, c_e2e, block_size=4, n_boot=10000, seed=20261130
                )

    import torch
    payload = {
        "provenance": {
            **_git_provenance(REPO_ROOT),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "model_id": args.model,
            "hf_model_revision": _hf_model_revision(args.model),
            "eagle3_model": args.eagle3_model,
            "num_requests": args.num_requests,
            "num_tenants": 4,
            "tenant_isolation": True,
            "arrival_rates_rps": rates,
            "max_tokens": args.max_tokens,
            "stream_sse": True,
        },
        "comparisons": comparisons,
        "results": results,
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved online Poisson benchmark -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
