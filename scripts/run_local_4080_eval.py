"""Real Consumer Laptop Benchmark on Local NVIDIA RTX 4080 Laptop GPU (12 GiB, SM 8.9).

Measures end-to-end local deployment metrics requested by reviewers:
  1. Peak GPU VRAM (allocated & reserved) and Peak Host RAM (RSS) under CPU-staged quantization
     (`llr-serve` streaming load path: CPU BF16 -> lossless fusion -> quantize layer-by-layer to CUDA).
  2. Cold load time (s) and Time-to-First-Token (TTFT, ms) at both short (~250 tok) and long (~4,096 tok)
     repo code-edit contexts (also verifying Rev4 EAGLE-3 `max_cache_len` propagation > 1,024 tokens).
  3. Interleaved ABBA decode throughput (tok/s), paired 10,000-resample 95% bootstrap CIs,
     and exact token parity vs Plain AR for:
       - Suite A: `Qwen/Qwen3-1.7B` BF16 (100% native BF16 exactness) + INT4/FP8 Windows fallback comparison
       - Suite B: `Qwen/Qwen3-8B` + `Tengyunw/qwen3_8b_eagle3` CPU-staged SM89 FP8 (`< 12 GiB` VRAM,
         native cuBLASLt `torch._scaled_mm`, zero Triton required on Windows!) + optional INT4 VRAM probe.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import pathlib
import platform
import random
import subprocess
import sys
import time
from typing import Any

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llr.config import LLRConfig, SamplingConfig
from llr.eagle3 import Eagle3DraftBackend, Eagle3DraftModel
from llr.engine import HFModelBackend, LLREngine, StandardARDecoder
from llr.quant import HAS_TRITON, quantize_target_fp8_sm89, quantize_target_int4_triton
from llr.target_opt import optimize_target_model_lossless


CODE_SNIPPET = """class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.store = {}
        self.order = []

    def get(self, key, default=None):
        if key not in self.store:
            return default
        self.order.remove(key)
        self.order.append(key)
        return self.store[key]

    def put(self, key, value):
        if key in self.store:
            self.order.remove(key)
        elif len(self.order) >= self.capacity:
            oldest = self.order.pop(0)
            del self.store[oldest]
        self.store[key] = value
        self.order.append(key)
"""

SHORT_PROMPTS: list[tuple[str, str, str]] = [
    (
        "code_edit_1",
        "code_edit",
        "Refactor the following Python class to add thread-safety via `threading.RLock` and a `stats()` method returning hits and misses. Keep every existing method signature and edge case verbatim and output the full updated class:\n\n```python\n"
        + CODE_SNIPPET
        + "```",
    ),
    (
        "code_edit_2",
        "code_edit",
        "Update the following Python dataclass to add a `validate()` method and `to_dict()` / `from_dict()` helpers, preserving every field name, type, and default verbatim:\n\n"
        "```python\n@dataclass\nclass EngineConfig:\n    max_context: int = 16384\n    spec_window: int = 16\n    mtp_max_t: int = 8\n    suffix_min_match: int = 3\n    enable_llr: bool = True\n    temperature: float = 0.0\n    top_p: float = 1.0\n```\nOutput the complete updated file.",
    ),
    (
        "structured_1",
        "structured",
        "Repeat this exact JSON deployment manifest verbatim, only changing `replicas` to `4` on `decode-worker` and adding `\"tls_enabled\": true` to `gateway`:\n\n"
        "```json\n{\n  \"services\": {\n    \"gateway\": {\"image\": \"llr/gateway:1.4\", \"replicas\": 2, \"port\": 8000, \"timeout_ms\": 30000, \"log_level\": \"info\"},\n"
        "    \"prefill-worker\": {\"image\": \"llr/worker:1.4\", \"replicas\": 2, \"port\": 8001, \"max_batch\": 32, \"quant\": \"fp8\"},\n"
        "    \"decode-worker\": {\"image\": \"llr/worker:1.4\", \"replicas\": 1, \"port\": 8002, \"max_batch\": 16, \"spec_window\": 32}\n  }\n}\n```",
    ),
    (
        "humaneval_1",
        "humaneval",
        "Write a clean Python function `longest_increasing_subsequence(nums: list[int]) -> list[int]` returning one actual longest strictly increasing subsequence in O(n log n) time, followed by 4 concise assert tests.",
    ),
    (
        "gsm8k_1",
        "gsm8k",
        "Solve step by step: A factory produces 240 widgets per hour on Line A and 180 widgets per hour on Line B. Line A runs for 6.5 hours, pauses 30 minutes, then runs 2 more hours at 80% speed. Line B runs continuously for 8 hours with 5% defective units discarded. How many non-defective widgets are produced in total?",
    ),
]


def build_long_context_prompt(tokenizer: Any, target_tokens: int = 4096) -> str:
    """Build a realistic ~4K-token repo-context code-edit prompt from real LLR source files."""
    files = [
        ROOT / "llr" / "config.py",
        ROOT / "llr" / "suffix_bank.py",
        ROOT / "llr" / "server.py",
    ]
    chunks: list[str] = ["Below is an excerpt of the repository source files for context:\n"]
    for fp in files:
        if fp.is_file():
            chunks.append(f"\n# File: {fp.name}\n```python\n{fp.read_text(encoding='utf-8')}\n```\n")
    repo_blob = "\n".join(chunks)
    # Trim repo_blob cleanly so total prompt is ~target_tokens
    ids = tokenizer.encode(repo_blob, add_special_tokens=False)
    keep = max(512, target_tokens - 260)
    trimmed = tokenizer.decode(ids[:keep], skip_special_tokens=True)
    return (
        trimmed
        + "\n\n---\nTask: Based on the repository style above, refactor the following `LRUCache` class to add "
        "`threading.RLock` thread-safety and a `stats()` method returning hits/misses while keeping every existing "
        "method verbatim. Output the complete updated class:\n\n```python\n"
        + CODE_SNIPPET
        + "```"
    )


def git_commit_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    except Exception:
        return "unknown"


def proc_rss_gib() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0**3)


def format_prompt(tokenizer: Any, text: str) -> list[int]:
    msgs = [{"role": "user", "content": text}]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            raw = tokenizer.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            raw = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        return [int(x) for x in (raw["input_ids"] if hasattr(raw, "input_ids") else raw)]
    return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]


def paired_bootstrap_ci(
    base_pairs: list[tuple[int, float]],
    cand_pairs: list[tuple[int, float]],
    n_resamples: int = 10000,
    seed: int = 20261129,
) -> dict[str, Any]:
    n = len(base_pairs)
    bt0 = sum(t for t, _ in base_pairs)
    bs0 = sum(s for _, s in base_pairs)
    ct0 = sum(t for t, _ in cand_pairs)
    cs0 = sum(s for _, s in cand_pairs)
    base_tps = bt0 / max(bs0, 1e-9)
    cand_tps = ct0 / max(cs0, 1e-9)
    ratio = cand_tps / max(base_tps, 1e-9)

    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_resamples):
        bt = 0
        bs = 0.0
        ct = 0
        cs = 0.0
        for _ in range(n):
            i = rng.randrange(n)
            bt += base_pairs[i][0]
            bs += base_pairs[i][1]
            ct += cand_pairs[i][0]
            cs += cand_pairs[i][1]
        if bs > 0 and cs > 0 and bt > 0:
            draws.append((ct / cs) / (bt / bs))
    draws.sort()
    lo = draws[int(0.025 * len(draws))]
    hi = draws[int(0.975 * len(draws))]
    return {
        "base_tps": round(base_tps, 2),
        "cand_tps": round(cand_tps, 2),
        "speedup_x": round(ratio, 3),
        "pct": round((ratio - 1.0) * 100.0, 2),
        "ci95_x": [round(lo, 3), round(hi, 3)],
        "resamples": n_resamples,
        "bootstrap_seed": seed,
    }


def measure_ar_and_ttft(
    target_be: HFModelBackend,
    prompt_ids: list[int],
    max_new_tokens: int,
    eos_id: int | None,
) -> dict[str, Any]:
    """Exact CUDA-Graph greedy AR baseline via StandardARDecoder with exact TTFT and decode-only TPS."""
    dec = StandardARDecoder(target_be)
    samp = SamplingConfig(temperature=0.0)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    res = dec.generate(
        prompt_ids,
        max_new_tokens=max_new_tokens,
        sampling=samp,
        eos_token_id=eos_id,
        sync_timing=True,
    )
    torch.cuda.synchronize()
    tot_s = time.perf_counter() - t0
    tel = res.telemetry
    ttft_s = tel.prefill_time_s
    dec_s = max(tot_s - ttft_s, 1e-6)
    gen = list(res.generated_ids)
    return {
        "generated_ids": gen,
        "prompt_tokens": len(prompt_ids),
        "tokens": len(gen),
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "decode_s": dec_s,
        "total_s": tot_s,
        "decode_tps": round(max(len(gen) - 1, 1) / dec_s, 2),
        "e2e_tps": round(len(gen) / max(tot_s, 1e-6), 2),
    }


def measure_engine(
    engine: LLREngine,
    prompt_ids: list[int],
    max_new_tokens: int,
    eos_id: int | None,
) -> dict[str, Any]:
    samp = SamplingConfig(temperature=0.0)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    res = engine.generate(prompt_ids, max_new_tokens=max_new_tokens, sampling=samp, eos_token_id=eos_id)
    torch.cuda.synchronize()
    tot_s = time.perf_counter() - t0
    tel = res.telemetry
    return {
        "generated_ids": list(res.generated_ids),
        "prompt_tokens": len(prompt_ids),
        "tokens": len(res.generated_ids),
        "total_s": tot_s,
        "e2e_tps": round(len(res.generated_ids) / max(tot_s, 1e-6), 2),
        "mean_acc_per_pass": round(tel.mean_accepted_per_pass, 3),
        "target_passes": int(tel.target_forward_passes),
        "graft_attempts": int(tel.graft_attempts),
        "graft_hits": int(tel.graft_hits),
        "fast_path_bypasses": int(tel.fast_path_bypasses),
    }


def parity_audit(ar_ids: list[int], cand_ids: list[int]) -> dict[str, Any]:
    exact = ar_ids == cand_ids
    first_diff = -1
    if not exact:
        for i in range(min(len(ar_ids), len(cand_ids))):
            if ar_ids[i] != cand_ids[i]:
                first_diff = i
                break
        if first_diff < 0:
            first_diff = min(len(ar_ids), len(cand_ids))
    return {"exact": exact, "first_diff_pos": first_diff, "ar_len": len(ar_ids), "cand_len": len(cand_ids)}


def run_suite_1_7b(max_new_tokens: int = 192) -> dict[str, Any]:
    print("\n=== Suite A: Qwen/Qwen3-1.7B BF16 (Native Exact on RTX 4080 Laptop 12 GiB) ===", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    rss_before = proc_rss_gib()
    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-1.7B", dtype=torch.bfloat16, device_map="cuda", low_cpu_mem_usage=True
    ).eval()
    opt_sum = optimize_target_model_lossless(model)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t_load0

    max_cache_len = 5120
    target_be = HFModelBackend(
        model,
        tok,
        use_cuda_graph=True,
        use_tree_cuda_graph=True,
        use_triton_tree_attn=HAS_TRITON,
        max_cache_len=max_cache_len,
    )
    eng_zd = LLREngine(target=target_be, draft=None, config=LLRConfig.zero_draft(temperature=0.0), mode="llr")
    eos_id = tok.eos_token_id

    # Prepare short + 4K long-context prompts
    prompts = [(pid, cat, format_prompt(tok, txt)) for pid, cat, txt in SHORT_PROMPTS]
    long_txt = build_long_context_prompt(tok, target_tokens=4096)
    long_ids = format_prompt(tok, long_txt)
    prompts.append(("long_4k_edit", "long_4k", long_ids))

    # Warmup both AR & LLR-ZD CUDA graphs
    w_ids = format_prompt(tok, "Write a 2-line Python function `add(a, b)`.")
    _ = measure_ar_and_ttft(target_be, w_ids, 32, eos_id)
    _ = measure_engine(eng_zd, w_ids, 32, eos_id)

    # Interleaved ABBA: AR1 -> ZD1 -> ZD2 -> AR2
    runs: dict[str, dict[str, Any]] = {"ar_1": {}, "zd_1": {}, "zd_2": {}, "ar_2": {}}
    for rname, is_ar in [("ar_1", True), ("zd_1", False), ("zd_2", False), ("ar_2", True)]:
        for pid, cat, pids in prompts:
            r = (
                measure_ar_and_ttft(target_be, pids, max_new_tokens, eos_id)
                if is_ar
                else measure_engine(eng_zd, pids, max_new_tokens, eos_id)
            )
            r["category"] = cat
            runs[rname][pid] = r
            print(
                f"  [1.7B-BF16][{rname}] {pid:13s} (ctx={len(pids):4d}): e2e={r['e2e_tps']:6.2f} tok/s "
                f"({r['tokens']} tok" + (f", ttft={r['ttft_ms']}ms" if is_ar else f", acc={r['mean_acc_per_pass']}") + ")",
                flush=True,
            )

    peak_vram_alloc = torch.cuda.max_memory_allocated() / (1024.0**3)
    peak_vram_res = torch.cuda.max_memory_reserved() / (1024.0**3)
    rss_peak = max(rss_before, proc_rss_gib())

    # Exact parity & ABBA bootstrap
    parity = {pid: parity_audit(runs["ar_1"][pid]["generated_ids"], runs["zd_1"][pid]["generated_ids"]) for pid, _, _ in prompts}
    short_pids = [pid for pid, cat, _ in prompts if cat != "long_4k"]
    edit_pids = [pid for pid, cat, _ in prompts if cat in ("code_edit", "structured")]

    def _pair(r1: str, r2: str, pids: list[str]) -> list[tuple[int, float]]:
        return [(runs[r1][p]["tokens"] + runs[r2][p]["tokens"], runs[r1][p]["total_s"] + runs[r2][p]["total_s"]) for p in pids]

    summary = {
        "model": "Qwen/Qwen3-1.7B",
        "quant": "bf16",
        "triton_enabled": HAS_TRITON,
        "fused_ops": {"rms_norms": opt_sum.rms_norms_fused, "mlps": opt_sum.mlps_fused},
        "max_cache_len": max_cache_len,
        "cold_load_s": round(load_s, 2),
        "peak_vram_alloc_gib": round(peak_vram_alloc, 2),
        "peak_vram_reserved_gib": round(peak_vram_res, 2),
        "host_rss_gib": round(rss_peak, 2),
        "exact_parity_all": f"{sum(1 for v in parity.values() if v['exact'])}/{len(parity)}",
        "short_all_zd_vs_ar": paired_bootstrap_ci(_pair("ar_1", "ar_2", short_pids), _pair("zd_1", "zd_2", short_pids)),
        "short_edit_struct_zd_vs_ar": paired_bootstrap_ci(_pair("ar_1", "ar_2", edit_pids), _pair("zd_1", "zd_2", edit_pids)),
        "long_4k": {
            "prompt_tokens": len(long_ids),
            "ar_ttft_ms": round(0.5 * (runs["ar_1"]["long_4k_edit"]["ttft_ms"] + runs["ar_2"]["long_4k_edit"]["ttft_ms"]), 1),
            "ar_e2e_tps": round(0.5 * (runs["ar_1"]["long_4k_edit"]["e2e_tps"] + runs["ar_2"]["long_4k_edit"]["e2e_tps"]), 2),
            "zd_e2e_tps": round(0.5 * (runs["zd_1"]["long_4k_edit"]["e2e_tps"] + runs["zd_2"]["long_4k_edit"]["e2e_tps"]), 2),
            "zd_vs_ar_x": round(
                (0.5 * (runs["zd_1"]["long_4k_edit"]["e2e_tps"] + runs["zd_2"]["long_4k_edit"]["e2e_tps"]))
                / (0.5 * (runs["ar_1"]["long_4k_edit"]["e2e_tps"] + runs["ar_2"]["long_4k_edit"]["e2e_tps"])),
                3,
            ),
            "zd_mean_acc": runs["zd_1"]["long_4k_edit"]["mean_acc_per_pass"],
            "exact_match": parity["long_4k_edit"]["exact"],
        },
        "parity": parity,
    }

    # Cleanup before next suite
    del eng_zd, target_be, model
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def run_suite_8b_fp8(max_new_tokens: int = 192, eagle3_id: str = "Tengyunw/qwen3_8b_eagle3") -> dict[str, Any]:
    print("\n=== Suite B: Qwen/Qwen3-8B + EAGLE-3 CPU-Staged SM89 FP8 on RTX 4080 Laptop 12 GiB ===", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    rss_start = proc_rss_gib()
    peak_rss = rss_start
    t_load0 = time.perf_counter()

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True
    ).eval()
    peak_rss = max(peak_rss, proc_rss_gib())

    opt_sum = optimize_target_model_lossless(model)
    q_sum = quantize_target_fp8_sm89(model, quantize_lm_head=True, rowwise=True, target_device="cuda")
    peak_rss = max(peak_rss, proc_rss_gib())
    model = model.to("cuda")
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    t_target_ready = time.perf_counter() - t_load0

    # 4,096+ context cache (max_cache_len=4608) proves Rev4 EAGLE-3 max_cache_len fix on a 12 GiB laptop!
    max_cache_len = 4608
    target_be = HFModelBackend(
        model,
        tok,
        use_cuda_graph=True,
        use_tree_cuda_graph=True,
        use_triton_tree_attn=HAS_TRITON,
        max_cache_len=max_cache_len,
    )
    target_be.enable_eagle3_aux_capture()

    t_e3 = time.perf_counter()
    e3 = Eagle3DraftModel.from_pretrained(
        eagle3_id,
        target_embed_weight=model.get_input_embeddings().weight,
        device="cuda",
        dtype=torch.bfloat16,
        max_cache_len=max_cache_len,
    )
    e3.quantize_fp8_sm89(quantize_lm_head=True, quantize_fc=True)
    draft_be = Eagle3DraftBackend(e3, use_cuda_graph=True)
    torch.cuda.synchronize()
    e3_load_s = time.perf_counter() - t_e3
    total_load_s = time.perf_counter() - t_load0
    peak_rss = max(peak_rss, proc_rss_gib())

    print(
        f"  [8B-FP8] Loaded target ({q_sum.scheme}, {q_sum.compression_ratio:.2f}x) in {t_target_ready:.1f}s, "
        f"EAGLE-3 in {e3_load_s:.1f}s | VRAM alloc={torch.cuda.memory_allocated()/1024**3:.2f} GiB, "
        f"reserved={torch.cuda.memory_reserved()/1024**3:.2f} GiB, RSS={peak_rss:.2f} GiB",
        flush=True,
    )

    eng_zd = LLREngine(target=target_be, draft=None, config=LLRConfig.zero_draft(temperature=0.0), mode="llr")
    cfg_v1 = LLRConfig.ultra(temperature=0.0)
    cfg_v1.enable_sub = False
    cfg_v1.enable_ins = False
    cfg_v1.enable_del = False
    cfg_v1.enable_suffix_tree = False
    cfg_v1.enable_target_bank = False
    cfg_v1.enable_fast_path = False
    eng_v1 = LLREngine(target=target_be, draft=draft_be, config=cfg_v1, mode="std_sd")
    eng_llr = LLREngine(target=target_be, draft=draft_be, config=LLRConfig.ultra(temperature=0.0), mode="llr")

    eos_id = tok.eos_token_id
    prompts = [(pid, cat, format_prompt(tok, txt)) for pid, cat, txt in SHORT_PROMPTS]
    long_txt = build_long_context_prompt(tok, target_tokens=4096)
    long_ids = format_prompt(tok, long_txt)
    prompts.append(("long_4k_edit", "long_4k", long_ids))

    # Warmup CUDA graphs
    w_ids = format_prompt(tok, "Write a 2-line Python function `add(a, b)`.")
    _ = measure_ar_and_ttft(target_be, w_ids, 24, eos_id)
    _ = measure_engine(eng_zd, w_ids, 24, eos_id)
    _ = measure_engine(eng_v1, w_ids, 24, eos_id)
    _ = measure_engine(eng_llr, w_ids, 24, eos_id)

    # Interleaved ABBA: AR -> V1 -> ZD -> LLR -> LLR -> ZD -> V1 -> AR
    schedule: list[tuple[str, str]] = [
        ("ar_1", "ar"),
        ("v1_1", "v1"),
        ("zd_1", "zd"),
        ("llr_1", "llr"),
        ("llr_2", "llr"),
        ("zd_2", "zd"),
        ("v1_2", "v1"),
        ("ar_2", "ar"),
    ]
    runs: dict[str, dict[str, Any]] = {k: {} for k, _ in schedule}
    for rname, kind in schedule:
        for pid, cat, pids in prompts:
            if kind == "ar":
                r = measure_ar_and_ttft(target_be, pids, max_new_tokens, eos_id)
            elif kind == "v1":
                r = measure_engine(eng_v1, pids, max_new_tokens, eos_id)
                assert r["graft_attempts"] == 0, f"V1 baseline must have 0 graft attempts, got {r['graft_attempts']}"
            elif kind == "zd":
                r = measure_engine(eng_zd, pids, max_new_tokens, eos_id)
            else:
                r = measure_engine(eng_llr, pids, max_new_tokens, eos_id)
            r["category"] = cat
            runs[rname][pid] = r
            extra = (
                f"ttft={r['ttft_ms']}ms"
                if kind == "ar"
                else f"acc={r['mean_acc_per_pass']}, fp={r['fast_path_bypasses']}, gr={r['graft_hits']}/{r['graft_attempts']}"
            )
            print(
                f"  [8B-FP8][{rname:5s}] {pid:13s} (ctx={len(pids):4d}): e2e={r['e2e_tps']:6.2f} tok/s ({r['tokens']} tok, {extra})",
                flush=True,
            )

    peak_vram_alloc = torch.cuda.max_memory_allocated() / (1024.0**3)
    peak_vram_res = torch.cuda.max_memory_reserved() / (1024.0**3)
    peak_rss = max(peak_rss, proc_rss_gib())

    short_pids = [pid for pid, cat, _ in prompts if cat != "long_4k"]
    edit_pids = [pid for pid, cat, _ in prompts if cat in ("code_edit", "structured")]

    def _pair(r1: str, r2: str, pids: list[str]) -> list[tuple[int, float]]:
        return [(runs[r1][p]["tokens"] + runs[r2][p]["tokens"], runs[r1][p]["total_s"] + runs[r2][p]["total_s"]) for p in pids]

    parity_zd = {pid: parity_audit(runs["ar_1"][pid]["generated_ids"], runs["zd_1"][pid]["generated_ids"]) for pid, _, _ in prompts}
    parity_v1 = {pid: parity_audit(runs["ar_1"][pid]["generated_ids"], runs["v1_1"][pid]["generated_ids"]) for pid, _, _ in prompts}
    parity_llr = {pid: parity_audit(runs["ar_1"][pid]["generated_ids"], runs["llr_1"][pid]["generated_ids"]) for pid, _, _ in prompts}

    def _avg_tps(r1: str, r2: str, pid: str) -> float:
        return round(0.5 * (runs[r1][pid]["e2e_tps"] + runs[r2][pid]["e2e_tps"]), 2)

    ar_4k = _avg_tps("ar_1", "ar_2", "long_4k_edit")
    v1_4k = _avg_tps("v1_1", "v1_2", "long_4k_edit")
    zd_4k = _avg_tps("zd_1", "zd_2", "long_4k_edit")
    llr_4k = _avg_tps("llr_1", "llr_2", "long_4k_edit")

    summary = {
        "model": "Qwen/Qwen3-8B",
        "draft_model": eagle3_id,
        "quant": q_sum.scheme,
        "compression_ratio": round(q_sum.compression_ratio, 2),
        "triton_enabled": HAS_TRITON,
        "fused_ops": {"rms_norms": opt_sum.rms_norms_fused, "mlps": opt_sum.mlps_fused},
        "max_cache_len": max_cache_len,
        "cold_target_load_s": round(t_target_ready, 2),
        "cold_eagle3_load_s": round(e3_load_s, 2),
        "cold_total_load_s": round(total_load_s, 2),
        "peak_vram_alloc_gib": round(peak_vram_alloc, 2),
        "peak_vram_reserved_gib": round(peak_vram_res, 2),
        "peak_host_rss_gib": round(peak_rss, 2),
        "v1_graft_attempts_total": sum(runs["v1_1"][p]["graft_attempts"] + runs["v1_2"][p]["graft_attempts"] for p, _, _ in prompts),
        "short_all": {
            "v1_vs_ar": paired_bootstrap_ci(_pair("ar_1", "ar_2", short_pids), _pair("v1_1", "v1_2", short_pids)),
            "zd_vs_ar": paired_bootstrap_ci(_pair("ar_1", "ar_2", short_pids), _pair("zd_1", "zd_2", short_pids)),
            "llr_vs_ar": paired_bootstrap_ci(_pair("ar_1", "ar_2", short_pids), _pair("llr_1", "llr_2", short_pids)),
            "llr_vs_v1": paired_bootstrap_ci(_pair("v1_1", "v1_2", short_pids), _pair("llr_1", "llr_2", short_pids)),
        },
        "short_edit_struct": {
            "v1_vs_ar": paired_bootstrap_ci(_pair("ar_1", "ar_2", edit_pids), _pair("v1_1", "v1_2", edit_pids)),
            "zd_vs_ar": paired_bootstrap_ci(_pair("ar_1", "ar_2", edit_pids), _pair("zd_1", "zd_2", edit_pids)),
            "llr_vs_ar": paired_bootstrap_ci(_pair("ar_1", "ar_2", edit_pids), _pair("llr_1", "llr_2", edit_pids)),
            "llr_vs_v1": paired_bootstrap_ci(_pair("v1_1", "v1_2", edit_pids), _pair("llr_1", "llr_2", edit_pids)),
        },
        "long_4k": {
            "prompt_tokens": len(long_ids),
            "ar_ttft_ms": round(0.5 * (runs["ar_1"]["long_4k_edit"]["ttft_ms"] + runs["ar_2"]["long_4k_edit"]["ttft_ms"]), 1),
            "ar_e2e_tps": ar_4k,
            "v1_e2e_tps": v1_4k,
            "zd_e2e_tps": zd_4k,
            "llr_e2e_tps": llr_4k,
            "llr_vs_ar_x": round(llr_4k / max(ar_4k, 1e-6), 3),
            "llr_vs_v1_x": round(llr_4k / max(v1_4k, 1e-6), 3),
            "llr_mean_acc": runs["llr_1"]["long_4k_edit"]["mean_acc_per_pass"],
            "v1_mean_acc": runs["v1_1"]["long_4k_edit"]["mean_acc_per_pass"],
        },
        "raw_exact_parity": {
            "zd_vs_ar": f"{sum(1 for v in parity_zd.values() if v['exact'])}/{len(parity_zd)}",
            "v1_vs_ar": f"{sum(1 for v in parity_v1.values() if v['exact'])}/{len(parity_v1)}",
            "llr_vs_ar": f"{sum(1 for v in parity_llr.values() if v['exact'])}/{len(parity_llr)}",
        },
        "per_prompt_e2e_tps": {
            p: {
                "cat": cat,
                "prompt_tok": len(pids),
                "ar_ttft_ms": round(0.5 * (runs["ar_1"][p]["ttft_ms"] + runs["ar_2"][p]["ttft_ms"]), 1),
                "ar": _avg_tps("ar_1", "ar_2", p),
                "v1": _avg_tps("v1_1", "v1_2", p),
                "zd": _avg_tps("zd_1", "zd_2", p),
                "llr": _avg_tps("llr_1", "llr_2", p),
                "llr_acc": runs["llr_1"][p]["mean_acc_per_pass"],
                "v1_acc": runs["v1_1"][p]["mean_acc_per_pass"],
            }
            for p, cat, pids in prompts
        },
    }

    del eng_llr, eng_v1, eng_zd, draft_be, e3, target_be, model
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def run_suite_8b_int4_probe() -> dict[str, Any]:
    """Measure exact CPU-staged W4A16 INT4 peak VRAM & Host RAM (plus honest Windows non-Triton fallback speed)."""
    print("\n=== Suite C: Qwen/Qwen3-8B CPU-Staged W4A16 INT4 Load & Fallback Probe on RTX 4080 Laptop 12 GiB ===", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    peak_rss = proc_rss_gib()
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True
    ).eval()
    peak_rss = max(peak_rss, proc_rss_gib())
    optimize_target_model_lossless(model)
    q_sum = quantize_target_int4_triton(model, group_size=128, quantize_lm_head_fp8=True, target_device="cuda")
    model = model.to("cuda")
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    peak_rss = max(peak_rss, proc_rss_gib())

    target_be = HFModelBackend(
        model, tok, use_cuda_graph=False, use_tree_cuda_graph=False, use_triton_tree_attn=HAS_TRITON, max_cache_len=2048
    )
    eng_zd = LLREngine(target=target_be, draft=None, config=LLRConfig.zero_draft(temperature=0.0), mode="llr")
    pids = format_prompt(tok, SHORT_PROMPTS[0][2])
    _ = measure_ar_and_ttft(target_be, pids, 16, tok.eos_token_id)
    r_ar = measure_ar_and_ttft(target_be, pids, 96, tok.eos_token_id)
    r_zd = measure_engine(eng_zd, pids, 96, tok.eos_token_id)

    peak_vram_alloc = torch.cuda.max_memory_allocated() / (1024.0**3)
    peak_vram_res = torch.cuda.max_memory_reserved() / (1024.0**3)
    out = {
        "model": "Qwen/Qwen3-8B",
        "quant": q_sum.scheme,
        "compression_ratio": round(q_sum.compression_ratio, 2),
        "triton_enabled": HAS_TRITON,
        "cold_load_s": round(load_s, 2),
        "peak_vram_alloc_gib": round(peak_vram_alloc, 2),
        "peak_vram_reserved_gib": round(peak_vram_res, 2),
        "peak_host_rss_gib": round(peak_rss, 2),
        "code_edit_1_ar_tps": r_ar["e2e_tps"],
        "code_edit_1_zd_tps": r_zd["e2e_tps"],
        "code_edit_1_zd_vs_ar_x": round(r_zd["e2e_tps"] / max(r_ar["e2e_tps"], 1e-6), 3),
        "code_edit_1_exact_parity": r_ar["generated_ids"] == r_zd["generated_ids"],
    }
    print(
        f"  [8B-INT4] VRAM alloc={out['peak_vram_alloc_gib']:.2f} GiB, reserved={out['peak_vram_reserved_gib']:.2f} GiB, "
        f"load={out['cold_load_s']:.1f}s, triton={HAS_TRITON}, AR={out['code_edit_1_ar_tps']} -> ZD={out['code_edit_1_zd_tps']} tok/s "
        f"({out['code_edit_1_zd_vs_ar_x']}x, exact={out['code_edit_1_exact_parity']})",
        flush=True,
    )
    del eng_zd, target_be, model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs_local_4080" / "rtx4080_12gb_eval_results.json"))
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--suite", choices=("a", "b", "c", "all"), default="all")
    ap.add_argument("--skip-8b", action="store_true")
    ap.add_argument("--skip-8b-int4", action="store_true")
    args = ap.parse_args()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vm = psutil.virtual_memory()
    props = torch.cuda.get_device_properties(0)
    res: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
    res.update(
        {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "git_commit": git_commit_sha(),
            "environment": {
                "os": platform.platform(),
                "python": platform.python_version(),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "gpu_name": props.name,
                "gpu_vram_gib": round(props.total_memory / (1024.0**3), 2),
                "gpu_sm": f"{props.major}.{props.minor}",
                "triton_available": HAS_TRITON,
                "host_ram_total_gib": round(vm.total / (1024.0**3), 2),
                "host_ram_avail_start_gib": round(vm.available / (1024.0**3), 2),
            },
            "seeds": {"decode_temperature": 0.0, "bootstrap_seed": 20261129, "bootstrap_resamples": 10000},
        }
    )

    if args.suite in ("a", "all"):
        res["suite_a_1_7b_bf16"] = run_suite_1_7b(max_new_tokens=args.max_new_tokens)
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.suite in ("b", "all") and not args.skip_8b:
        res["suite_b_8b_fp8_eagle3"] = run_suite_8b_fp8(max_new_tokens=args.max_new_tokens)
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.suite in ("c", "all") and not args.skip_8b and not args.skip_8b_int4:
        res["suite_c_8b_int4_probe"] = run_suite_8b_int4_probe()
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== LOCAL RTX 4080 12 GiB BENCHMARK COMPLETE ===", flush=True)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
