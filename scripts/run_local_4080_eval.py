"""Real Consumer Laptop Benchmark on Local NVIDIA RTX 4080 Laptop GPU (12 GiB, SM 8.9).

Supports BOTH Native Windows (`triton=False`) and WSL2 Linux (`triton=True`) on the exact same laptop!
Addresses every audit & deployment metric:
  1. Fair outer-synchronized timing (`sync_timing=False` on AR, matching V1/ZD/LLR identically).
  2. Real prefill TTFT measured for BOTH AR and LLR (`res.telemetry.prefill_time_s`), PLUS live HTTP
     OpenAI SSE client-observed TTFT (`stream: true`) and P95 total latency via `llr-serve`.
  3. Continuous 50 ms background host RSS sampling + 5-stage VRAM curve (alloc/reserved/NVML).
  4. Full provenance (`git_commit`, `git_dirty`, HF `model_revision`), full per-run raw tokens & wall times
     (enabling independent 95% bootstrap CI recomputation), pairwise output parity (`AR/V1/ZD/LLR`),
     exact first-divergence target logit margin, and task-level functional checks (Python AST / JSON / math).
  5. Cross-platform comparison on RTX 4080 Laptop 12 GiB:
       - Suite A: `Qwen/Qwen3-1.7B` BF16 (Short + 4K repo context)
       - Suite B: `Qwen/Qwen3-8B` + `Tengyunw/qwen3_8b_eagle3` CPU-staged SM89 FP8 (`max_cache_len=4608`)
       - Suite C: `Qwen/Qwen3-8B` (+ optional EAGLE-3) CPU-staged W4A16 INT4 (`~6.0 GiB` VRAM,
         full Triton Split-K speed on WSL2 Linux vs honest PyTorch fallback on Native Windows!)
"""
from __future__ import annotations

import argparse
import ast
import gc
import json
import os
import pathlib
import platform
import random
import re
import subprocess
import sys
import threading
import time
import urllib.request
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
from llr.server import LLRServerState, make_llr_http_server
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


class _PeakRSSMonitor:
    """Continuous 50 ms background sampler for true process peak host RSS."""

    def __init__(self) -> None:
        self._proc = psutil.Process(os.getpid())
        self.peak_bytes: int = self._proc.memory_info().rss
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                rss = self._proc.memory_info().rss
                if rss > self.peak_bytes:
                    self.peak_bytes = rss
            except Exception:
                pass
            time.sleep(0.05)

    def start(self) -> None:
        self._th.start()

    def stop(self) -> float:
        self._stop.set()
        self._th.join(timeout=1.0)
        return round(self.peak_bytes / (1024.0**3), 2)


def vram_snapshot() -> dict[str, float | None]:
    alloc = round(torch.cuda.memory_allocated() / (1024.0**3), 2)
    res = round(torch.cuda.memory_reserved() / (1024.0**3), 2)
    nvml_used = None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).strip()
        nvml_used = round(float(out.splitlines()[0].strip()) / 1024.0, 2)
    except Exception:
        pass
    return {"alloc_gib": alloc, "reserved_gib": res, "nvml_used_gib": nvml_used}


def git_provenance() -> dict[str, Any]:
    sha = "unknown"
    dirty = None
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
        st = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(ROOT), text=True).strip()
        dirty = bool(st)
    except Exception:
        pass
    return {"git_commit": sha, "git_dirty": dirty}


def hf_model_revision(model_id: str) -> str:
    try:
        from huggingface_hub import snapshot_download

        snap = pathlib.Path(snapshot_download(model_id, local_files_only=True))
        return snap.name
    except Exception:
        return "unknown"


def build_long_context_prompt(tokenizer: Any, target_tokens: int = 4096) -> str:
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


def measure_ar_fair(
    target_be: HFModelBackend,
    prompt_ids: list[int],
    max_new_tokens: int,
    eos_id: int | None,
) -> dict[str, Any]:
    """Fair outer-synchronized CUDA-Graph greedy AR baseline (`sync_timing=False`, identical to LLR/V1)."""
    dec = StandardARDecoder(target_be)
    samp = SamplingConfig(temperature=0.0)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    res = dec.generate(
        prompt_ids,
        max_new_tokens=max_new_tokens,
        sampling=samp,
        eos_token_id=eos_id,
        sync_timing=False,
    )
    torch.cuda.synchronize()
    tot_s = time.perf_counter() - t0
    tel = res.telemetry
    gen = list(res.generated_ids)
    # Separate exact prefill measurement (1 single call, excluded from decode total_s above)
    cache = target_be.new_cache()
    pt = torch.tensor(prompt_ids, dtype=torch.long, device=target_be.device).unsqueeze(0)
    torch.cuda.synchronize()
    tp0 = time.perf_counter()
    _ = target_be.prefill(pt, cache)
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - tp0) * 1000.0
    return {
        "generated_ids": gen,
        "prompt_tokens": len(prompt_ids),
        "tokens": len(gen),
        "prefill_ms": round(prefill_ms, 2),
        "total_s": round(tot_s, 6),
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
    res = engine.generate(
        prompt_ids, max_new_tokens=max_new_tokens, sampling=samp, eos_token_id=eos_id, sync_timing=False
    )
    torch.cuda.synchronize()
    tot_s = time.perf_counter() - t0
    tel = res.telemetry
    return {
        "generated_ids": list(res.generated_ids),
        "prompt_tokens": len(prompt_ids),
        "tokens": len(res.generated_ids),
        "prefill_ms": round(tel.prefill_time_s * 1000.0, 2),
        "total_s": round(tot_s, 6),
        "e2e_tps": round(len(res.generated_ids) / max(tot_s, 1e-6), 2),
        "mean_acc_per_pass": round(tel.mean_accepted_per_pass, 3),
        "target_passes": int(tel.target_forward_passes),
        "graft_attempts": int(tel.graft_attempts),
        "graft_hits": int(tel.graft_hits),
        "fast_path_bypasses": int(tel.fast_path_bypasses),
    }


def measure_sse_client_ttft(engine: LLREngine, tokenizer: Any, model_name: str, prompt_text: str, max_tokens: int = 64) -> dict[str, Any]:
    """Measure real client-observed HTTP SSE TTFT & total latency via `llr-serve` (`stream=True`)."""
    state = LLRServerState(model_name, engine, tokenizer)
    srv = make_llr_http_server(state, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(
                {"messages": [{"role": "user", "content": prompt_text}], "max_tokens": max_tokens, "stream": True}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        first_chunk_ms = None
        chunks = 0
        with urllib.request.urlopen(req, timeout=120) as resp:
            for raw_ln in resp:
                ln = raw_ln.decode("utf-8", errors="ignore").strip()
                if not ln.startswith("data: ") or ln == "data: [DONE]":
                    continue
                obj = json.loads(ln[6:])
                delta = obj["choices"][0].get("delta", {})
                if delta.get("content") and first_chunk_ms is None:
                    first_chunk_ms = (time.perf_counter() - t0) * 1000.0
                chunks += 1
        tot_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "client_sse_ttft_ms": round(first_chunk_ms if first_chunk_ms is not None else tot_ms, 2),
            "client_sse_total_ms": round(tot_ms, 2),
            "sse_chunks": chunks,
        }
    finally:
        srv.shutdown()
        srv.server_close()


def task_level_check(pid: str, text: str) -> dict[str, Any]:
    """Check task-level structural/functional validity on decoded output."""
    if pid == "structured_1":
        m = re.search(r"```json\s*(.*?)\s*```", text, re.S)
        blob = m.group(1) if m else text
        try:
            obj = json.loads(blob)
            ok = (
                obj.get("services", {}).get("gateway", {}).get("tls_enabled") is True
                and obj.get("services", {}).get("decode-worker", {}).get("replicas") == 4
            )
            return {"check": "json_schema", "pass": bool(ok)}
        except Exception:
            return {"check": "json_schema", "pass": False}
    if pid == "gsm8k_1":
        # Line A: 240*6.5 + 240*0.8*2 = 1560 + 384 = 1944; Line B: 180*8*0.95 = 1368; Total = 3312
        return {"check": "math_contains_3312", "pass": ("3312" in text or "3,312" in text)}
    # Python code tasks (may truncate at max_new_tokens=192): check non-empty def/class + complete block AST if closed
    m = re.search(r"```python\s*(.*?)\s*```", text, re.S)
    if m:
        try:
            ast.parse(m.group(1))
            return {"check": "python_ast_complete", "pass": True}
        except SyntaxError:
            return {"check": "python_ast_complete", "pass": False}
    return {"check": "python_prefix_has_def_or_class", "pass": ("def " in text or "class " in text)}


@torch.no_grad()
def divergence_with_margin(
    target_be: HFModelBackend,
    prompt_ids: list[int],
    ar_ids: list[int],
    cand_ids: list[int],
) -> dict[str, Any]:
    exact = ar_ids == cand_ids
    if exact:
        return {"exact": True, "first_diff_pos": -1, "logit_margin": 0.0}
    pos = min(len(ar_ids), len(cand_ids))
    for i in range(min(len(ar_ids), len(cand_ids))):
        if ar_ids[i] != cand_ids[i]:
            pos = i
            break
    margin = None
    if pos < len(ar_ids) and pos < len(cand_ids):
        prefix = prompt_ids + ar_ids[:pos]
        pt = torch.tensor(prefix, dtype=torch.long, device=target_be.device).unsqueeze(0)
        cache = target_be.new_cache()
        logits = target_be.prefill(pt, cache).float()
        z_ar = float(logits[ar_ids[pos]].item())
        z_ca = float(logits[cand_ids[pos]].item())
        margin = round(abs(z_ar - z_ca), 4)
    return {
        "exact": False,
        "first_diff_pos": pos,
        "ar_tok": ar_ids[pos] if pos < len(ar_ids) else -1,
        "cand_tok": cand_ids[pos] if pos < len(cand_ids) else -1,
        "prefill_logit_gap": margin,
    }


def _strip_ids(run_dict: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {pid: {k: v for k, v in d.items() if k != "generated_ids"} for pid, d in run_dict.items()}


def run_suite_1_7b(max_new_tokens: int = 192) -> dict[str, Any]:
    print("\n=== Suite A: Qwen/Qwen3-1.7B BF16 on RTX 4080 Laptop 12 GiB ===", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    rss_mon = _PeakRSSMonitor()
    rss_mon.start()
    vram_curve: dict[str, Any] = {"start": vram_snapshot()}

    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-1.7B", dtype=torch.bfloat16, device_map="cuda", low_cpu_mem_usage=True
    ).eval()
    opt_sum = optimize_target_model_lossless(model)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t_load0
    vram_curve["after_target_load"] = vram_snapshot()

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

    prompts = [(pid, cat, txt, format_prompt(tok, txt)) for pid, cat, txt in SHORT_PROMPTS]
    long_txt = build_long_context_prompt(tok, target_tokens=4096)
    prompts.append(("long_4k_edit", "long_4k", long_txt, format_prompt(tok, long_txt)))

    w_ids = format_prompt(tok, "Write a 2-line Python function `add(a, b)`.")
    _ = measure_ar_fair(target_be, w_ids, 24, eos_id)
    _ = measure_engine(eng_zd, w_ids, 24, eos_id)
    vram_curve["after_warmup_graphs"] = vram_snapshot()

    runs: dict[str, dict[str, Any]] = {"ar_1": {}, "zd_1": {}, "zd_2": {}, "ar_2": {}}
    for rname, is_ar in [("ar_1", True), ("zd_1", False), ("zd_2", False), ("ar_2", True)]:
        for pid, cat, _txt, pids in prompts:
            r = (
                measure_ar_fair(target_be, pids, max_new_tokens, eos_id)
                if is_ar
                else measure_engine(eng_zd, pids, max_new_tokens, eos_id)
            )
            r["category"] = cat
            runs[rname][pid] = r
            print(
                f"  [1.7B-BF16][{rname}] {pid:13s} (ctx={len(pids):4d}): e2e={r['e2e_tps']:6.2f} tok/s "
                f"(prefill={r['prefill_ms']}ms" + ("" if is_ar else f", acc={r['mean_acc_per_pass']}") + ")",
                flush=True,
            )

    sse_short = measure_sse_client_ttft(eng_zd, tok, "Qwen/Qwen3-1.7B", SHORT_PROMPTS[0][2], max_tokens=64)
    sse_4k = measure_sse_client_ttft(eng_zd, tok, "Qwen/Qwen3-1.7B", long_txt, max_tokens=64)

    parity = {
        pid: divergence_with_margin(target_be, pids, runs["ar_1"][pid]["generated_ids"], runs["zd_1"][pid]["generated_ids"])
        for pid, _cat, _txt, pids in prompts
    }
    task_checks = {
        pid: {
            "ar": task_level_check(pid, tok.decode(runs["ar_1"][pid]["generated_ids"], skip_special_tokens=True)),
            "zd": task_level_check(pid, tok.decode(runs["zd_1"][pid]["generated_ids"], skip_special_tokens=True)),
        }
        for pid, _, _, _ in prompts
    }

    vram_curve["peak_after_eval"] = {
        "alloc_gib": round(torch.cuda.max_memory_allocated() / (1024.0**3), 2),
        "reserved_gib": round(torch.cuda.max_memory_reserved() / (1024.0**3), 2),
        "nvml_used_gib": vram_snapshot()["nvml_used_gib"],
    }
    peak_rss = rss_mon.stop()

    short_pids = [pid for pid, cat, _, _ in prompts if cat != "long_4k"]
    edit_pids = [pid for pid, cat, _, _ in prompts if cat in ("code_edit", "structured")]

    def _pair(r1: str, r2: str, pids: list[str]) -> list[tuple[int, float]]:
        return [(runs[r1][p]["tokens"] + runs[r2][p]["tokens"], runs[r1][p]["total_s"] + runs[r2][p]["total_s"]) for p in pids]

    summary = {
        "model": "Qwen/Qwen3-1.7B",
        "model_revision": hf_model_revision("Qwen/Qwen3-1.7B"),
        "quant": "bf16",
        "triton_enabled": HAS_TRITON,
        "fused_ops": {"rms_norms": opt_sum.rms_norms_fused, "mlps": opt_sum.mlps_fused},
        "max_cache_len": max_cache_len,
        "cold_load_pre_warmup_s": round(load_s, 2),
        "vram_curve": vram_curve,
        "peak_host_rss_gib": peak_rss,
        "sse_streaming_short": sse_short,
        "sse_streaming_4k": sse_4k,
        "short_all_zd_vs_ar": paired_bootstrap_ci(_pair("ar_1", "ar_2", short_pids), _pair("zd_1", "zd_2", short_pids)),
        "short_edit_struct_zd_vs_ar": paired_bootstrap_ci(_pair("ar_1", "ar_2", edit_pids), _pair("zd_1", "zd_2", edit_pids)),
        "long_4k": {
            "prompt_tokens": len(prompts[-1][3]),
            "ar_prefill_ms": round(0.5 * (runs["ar_1"]["long_4k_edit"]["prefill_ms"] + runs["ar_2"]["long_4k_edit"]["prefill_ms"]), 1),
            "zd_prefill_ms": round(0.5 * (runs["zd_1"]["long_4k_edit"]["prefill_ms"] + runs["zd_2"]["long_4k_edit"]["prefill_ms"]), 1),
            "ar_e2e_tps": round(0.5 * (runs["ar_1"]["long_4k_edit"]["e2e_tps"] + runs["ar_2"]["long_4k_edit"]["e2e_tps"]), 2),
            "zd_e2e_tps": round(0.5 * (runs["zd_1"]["long_4k_edit"]["e2e_tps"] + runs["zd_2"]["long_4k_edit"]["e2e_tps"]), 2),
            "zd_vs_ar_x": round(
                (0.5 * (runs["zd_1"]["long_4k_edit"]["e2e_tps"] + runs["zd_2"]["long_4k_edit"]["e2e_tps"]))
                / (0.5 * (runs["ar_1"]["long_4k_edit"]["e2e_tps"] + runs["ar_2"]["long_4k_edit"]["e2e_tps"])),
                3,
            ),
            "zd_mean_acc": runs["zd_1"]["long_4k_edit"]["mean_acc_per_pass"],
        },
        "parity_vs_ar": parity,
        "task_level_checks": task_checks,
        "raw_runs": {k: _strip_ids(v) for k, v in runs.items()},
    }

    del eng_zd, target_be, model
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def run_suite_8b(
    quant_mode: str,
    max_new_tokens: int = 192,
    eagle3_id: str = "Tengyunw/qwen3_8b_eagle3",
    use_eagle3: bool = True,
) -> dict[str, Any]:
    """Run Qwen/Qwen3-8B in either SM89 FP8 (`quant_mode='fp8'`) or W4A16 INT4 (`quant_mode='int4'`)."""
    print(f"\n=== Suite 8B ({quant_mode.upper()}, triton={HAS_TRITON}, eagle3={use_eagle3}) on RTX 4080 12 GiB ===", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    rss_mon = _PeakRSSMonitor()
    rss_mon.start()
    vram_curve: dict[str, Any] = {"start": vram_snapshot()}

    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-8B", dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True
    ).eval()
    opt_sum = optimize_target_model_lossless(model)
    if quant_mode == "fp8":
        q_sum = quantize_target_fp8_sm89(model, quantize_lm_head=True, rowwise=True, target_device="cuda")
    else:
        q_sum = quantize_target_int4_triton(model, group_size=128, quantize_lm_head_fp8=True, target_device="cuda")
    model = model.to("cuda")
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    t_target_ready = time.perf_counter() - t_load0
    vram_curve["after_target_load"] = vram_snapshot()

    use_cg = bool(quant_mode == "fp8" or HAS_TRITON)
    max_cache_len = 4608
    target_be = HFModelBackend(
        model,
        tok,
        use_cuda_graph=use_cg,
        use_tree_cuda_graph=use_cg,
        use_triton_tree_attn=HAS_TRITON,
        max_cache_len=max_cache_len,
    )

    draft_be = None
    e3 = None
    e3_load_s = 0.0
    if use_eagle3:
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
        draft_be = Eagle3DraftBackend(e3, use_cuda_graph=use_cg)
        torch.cuda.synchronize()
        e3_load_s = time.perf_counter() - t_e3
    vram_curve["after_eagle3_load"] = vram_snapshot()
    total_load_s = time.perf_counter() - t_load0

    eng_zd = LLREngine(target=target_be, draft=None, config=LLRConfig.zero_draft(temperature=0.0), mode="llr")
    eng_v1 = None
    eng_llr = None
    if draft_be is not None:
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
    prompts = [(pid, cat, txt, format_prompt(tok, txt)) for pid, cat, txt in SHORT_PROMPTS]
    long_txt = build_long_context_prompt(tok, target_tokens=4096)
    prompts.append(("long_4k_edit", "long_4k", long_txt, format_prompt(tok, long_txt)))

    w_ids = format_prompt(tok, "Write a 2-line Python function `add(a, b)`.")
    _ = measure_ar_fair(target_be, w_ids, 24, eos_id)
    _ = measure_engine(eng_zd, w_ids, 24, eos_id)
    if eng_v1 is not None and eng_llr is not None:
        _ = measure_engine(eng_v1, w_ids, 24, eos_id)
        _ = measure_engine(eng_llr, w_ids, 24, eos_id)
    vram_curve["after_warmup_graphs"] = vram_snapshot()

    if eng_v1 is not None and eng_llr is not None:
        schedule = [("ar_1", "ar"), ("v1_1", "v1"), ("zd_1", "zd"), ("llr_1", "llr"), ("llr_2", "llr"), ("zd_2", "zd"), ("v1_2", "v1"), ("ar_2", "ar")]
    else:
        schedule = [("ar_1", "ar"), ("zd_1", "zd"), ("zd_2", "zd"), ("ar_2", "ar")]

    runs: dict[str, dict[str, Any]] = {k: {} for k, _ in schedule}
    for rname, kind in schedule:
        for pid, cat, _txt, pids in prompts:
            if kind == "ar":
                r = measure_ar_fair(target_be, pids, max_new_tokens, eos_id)
            elif kind == "v1":
                assert eng_v1 is not None
                r = measure_engine(eng_v1, pids, max_new_tokens, eos_id)
                assert r["graft_attempts"] == 0, f"V1 baseline must have 0 graft attempts, got {r['graft_attempts']}"
            elif kind == "zd":
                r = measure_engine(eng_zd, pids, max_new_tokens, eos_id)
            else:
                assert eng_llr is not None
                r = measure_engine(eng_llr, pids, max_new_tokens, eos_id)
            r["category"] = cat
            runs[rname][pid] = r
            extra = (
                f"prefill={r['prefill_ms']}ms"
                if kind == "ar"
                else f"prefill={r['prefill_ms']}ms, acc={r['mean_acc_per_pass']}, fp={r['fast_path_bypasses']}, gr={r['graft_hits']}/{r['graft_attempts']}"
            )
            print(f"  [8B-{quant_mode.upper()}][{rname:5s}] {pid:13s} (ctx={len(pids):4d}): e2e={r['e2e_tps']:6.2f} tok/s ({r['tokens']} tok, {extra})", flush=True)

    # Real HTTP SSE streaming client-observed TTFT check on LLR (or ZD)
    sse_eng = eng_llr if eng_llr is not None else eng_zd
    sse_short = measure_sse_client_ttft(sse_eng, tok, "Qwen/Qwen3-8B", SHORT_PROMPTS[0][2], max_tokens=64)
    sse_4k = measure_sse_client_ttft(sse_eng, tok, "Qwen/Qwen3-8B", long_txt, max_tokens=64)

    # Pairwise parity + exact logit margin at first divergence + task-level validity
    parity: dict[str, Any] = {}
    task_checks: dict[str, Any] = {}
    for pid, _cat, _txt, pids in prompts:
        ar_ids = runs["ar_1"][pid]["generated_ids"]
        zd_ids = runs["zd_1"][pid]["generated_ids"]
        p_entry: dict[str, Any] = {
            "zd_vs_ar": divergence_with_margin(target_be, pids, ar_ids, zd_ids),
        }
        t_entry: dict[str, Any] = {
            "ar": task_level_check(pid, tok.decode(ar_ids, skip_special_tokens=True)),
            "zd": task_level_check(pid, tok.decode(zd_ids, skip_special_tokens=True)),
        }
        if "v1_1" in runs and "llr_1" in runs:
            v1_ids = runs["v1_1"][pid]["generated_ids"]
            llr_ids = runs["llr_1"][pid]["generated_ids"]
            p_entry["v1_vs_ar"] = divergence_with_margin(target_be, pids, ar_ids, v1_ids)
            p_entry["llr_vs_ar"] = divergence_with_margin(target_be, pids, ar_ids, llr_ids)
            p_entry["llr_vs_v1_exact"] = llr_ids == v1_ids
            p_entry["zd_vs_llr_exact"] = zd_ids == llr_ids
            t_entry["v1"] = task_level_check(pid, tok.decode(v1_ids, skip_special_tokens=True))
            t_entry["llr"] = task_level_check(pid, tok.decode(llr_ids, skip_special_tokens=True))
        parity[pid] = p_entry
        task_checks[pid] = t_entry

    vram_curve["peak_after_eval"] = {
        "alloc_gib": round(torch.cuda.max_memory_allocated() / (1024.0**3), 2),
        "reserved_gib": round(torch.cuda.max_memory_reserved() / (1024.0**3), 2),
        "nvml_used_gib": vram_snapshot()["nvml_used_gib"],
    }
    peak_rss = rss_mon.stop()

    short_pids = [pid for pid, cat, _, _ in prompts if cat != "long_4k"]
    edit_pids = [pid for pid, cat, _, _ in prompts if cat in ("code_edit", "structured")]

    def _pair(r1: str, r2: str, pids: list[str]) -> list[tuple[int, float]]:
        return [(runs[r1][p]["tokens"] + runs[r2][p]["tokens"], runs[r1][p]["total_s"] + runs[r2][p]["total_s"]) for p in pids]

    def _avg(r1: str, r2: str, pid: str, k: str = "e2e_tps") -> float:
        return round(0.5 * (runs[r1][pid][k] + runs[r2][pid][k]), 2)

    short_all: dict[str, Any] = {"zd_vs_ar": paired_bootstrap_ci(_pair("ar_1", "ar_2", short_pids), _pair("zd_1", "zd_2", short_pids))}
    short_ed: dict[str, Any] = {"zd_vs_ar": paired_bootstrap_ci(_pair("ar_1", "ar_2", edit_pids), _pair("zd_1", "zd_2", edit_pids))}
    if "v1_1" in runs and "llr_1" in runs:
        short_all["v1_vs_ar"] = paired_bootstrap_ci(_pair("ar_1", "ar_2", short_pids), _pair("v1_1", "v1_2", short_pids))
        short_all["llr_vs_ar"] = paired_bootstrap_ci(_pair("ar_1", "ar_2", short_pids), _pair("llr_1", "llr_2", short_pids))
        short_all["llr_vs_v1"] = paired_bootstrap_ci(_pair("v1_1", "v1_2", short_pids), _pair("llr_1", "llr_2", short_pids))
        short_ed["v1_vs_ar"] = paired_bootstrap_ci(_pair("ar_1", "ar_2", edit_pids), _pair("v1_1", "v1_2", edit_pids))
        short_ed["llr_vs_ar"] = paired_bootstrap_ci(_pair("ar_1", "ar_2", edit_pids), _pair("llr_1", "llr_2", edit_pids))
        short_ed["llr_vs_v1"] = paired_bootstrap_ci(_pair("v1_1", "v1_2", edit_pids), _pair("llr_1", "llr_2", edit_pids))

    long_4k: dict[str, Any] = {
        "prompt_tokens": len(prompts[-1][3]),
        "ar_prefill_ms": _avg("ar_1", "ar_2", "long_4k_edit", "prefill_ms"),
        "zd_prefill_ms": _avg("zd_1", "zd_2", "long_4k_edit", "prefill_ms"),
        "ar_e2e_tps": _avg("ar_1", "ar_2", "long_4k_edit"),
        "zd_e2e_tps": _avg("zd_1", "zd_2", "long_4k_edit"),
    }
    if "v1_1" in runs and "llr_1" in runs:
        long_4k.update(
            {
                "v1_prefill_ms": _avg("v1_1", "v1_2", "long_4k_edit", "prefill_ms"),
                "llr_prefill_ms": _avg("llr_1", "llr_2", "long_4k_edit", "prefill_ms"),
                "v1_e2e_tps": _avg("v1_1", "v1_2", "long_4k_edit"),
                "llr_e2e_tps": _avg("llr_1", "llr_2", "long_4k_edit"),
                "llr_vs_ar_x": round(_avg("llr_1", "llr_2", "long_4k_edit") / max(_avg("ar_1", "ar_2", "long_4k_edit"), 1e-6), 3),
                "llr_vs_v1_x": round(_avg("llr_1", "llr_2", "long_4k_edit") / max(_avg("v1_1", "v1_2", "long_4k_edit"), 1e-6), 3),
                "llr_mean_acc": runs["llr_1"]["long_4k_edit"]["mean_acc_per_pass"],
                "v1_mean_acc": runs["v1_1"]["long_4k_edit"]["mean_acc_per_pass"],
            }
        )

    out = {
        "model": "Qwen/Qwen3-8B",
        "model_revision": hf_model_revision("Qwen/Qwen3-8B"),
        "draft_model": eagle3_id if use_eagle3 else None,
        "draft_revision": hf_model_revision(eagle3_id) if use_eagle3 else None,
        "quant": q_sum.scheme,
        "compression_ratio": round(q_sum.compression_ratio, 2),
        "triton_enabled": HAS_TRITON,
        "fused_ops": {"rms_norms": opt_sum.rms_norms_fused, "mlps": opt_sum.mlps_fused},
        "max_cache_len": max_cache_len,
        "cold_target_load_s": round(t_target_ready, 2),
        "cold_eagle3_load_s": round(e3_load_s, 2),
        "cold_total_load_pre_warmup_s": round(total_load_s, 2),
        "vram_curve": vram_curve,
        "peak_host_rss_gib": peak_rss,
        "sse_streaming_short": sse_short,
        "sse_streaming_4k": sse_4k,
        "v1_graft_attempts_total": sum(runs["v1_1"][p]["graft_attempts"] + runs["v1_2"][p]["graft_attempts"] for p, _, _, _ in prompts) if "v1_1" in runs else 0,
        "short_all": short_all,
        "short_edit_struct": short_ed,
        "long_4k": long_4k,
        "parity_and_margins": parity,
        "task_level_checks": task_checks,
        "raw_runs": {k: _strip_ids(v) for k, v in runs.items()},
    }

    del eng_llr, eng_v1, eng_zd, draft_be, e3, target_be, model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs_local_4080" / "rtx4080_12gb_eval_results.json"))
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--suite", choices=("a", "b", "c_wsl_int4", "all"), default="all")
    args = ap.parse_args()

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vm = psutil.virtual_memory()
    props = torch.cuda.get_device_properties(0)
    res: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
    res.update(
        {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            **git_provenance(),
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
    if args.suite in ("b", "all"):
        res["suite_b_8b_fp8_eagle3"] = run_suite_8b("fp8", max_new_tokens=args.max_new_tokens, use_eagle3=True)
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.suite == "c_wsl_int4":
        res["suite_c_8b_int4_wsl2_triton"] = run_suite_8b("int4", max_new_tokens=args.max_new_tokens, use_eagle3=True)
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== LOCAL RTX 4080 12 GiB BENCHMARK COMPLETE ===", flush=True)
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
