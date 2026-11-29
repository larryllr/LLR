"""Self-contained reproducible driver for Table 4 (Three-Regime Paired Attribution) &
Cross-Round Filtration-Exact Temperature Sweep (Figure 3C).

Reproduces `outputs_l4_paper/l4_rev2_value_proof_results.json` from repo root:
  Stage 1 (`Qwen/Qwen3-8B` BF16 + `Tengyunw/qwen3_8b_eagle3` FP8, Triton Dynamic-KV GQA):
    - V1: Cross-round filtration-exact stochastic sweep (T in {0.0, 0.6, 0.8, 1.0}, top_p=0.9, N=12 mixed)
    - V2: Paired 1D Chain Attribution (EAGLE-3 head, beam=1, N=32: 16 Code-Edit + 16 HumanEval/MT-Bench):
          M0 (1D Chain, B=16) -> M1 (+3-Way Regraft, B=16) -> M2 (+3-Gram Bank, B=16, no Suffix)
          -> M3 (1D Chain + Full LLR) -> M4 (Full LLR Multi-Source Tree)
  Stage 2 (isolated subprocess — `meta-llama/Llama-3.1-8B-Instruct` or mirror BF16, 0 GB draft VRAM):
    - V3: Cross-Family Zero-Draft 3-Way Regrafting Proof (N=24: 12 Code-Edit + 6 HumanEval + 6 MT-Bench)

Usage:
    python scripts/run_three_regime_eval.py --out outputs_l4_paper/l4_rev2_value_proof_results.json
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import gc
import json
import pathlib
import platform
import random
import subprocess
import sys
import time
from typing import Any

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def collect_env_metadata() -> dict[str, Any]:
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        smi = "unknown"
    try:
        import triton
        triton_ver = triton.__version__
    except Exception:
        triton_ver = "none"
    try:
        import transformers
        tf_ver = transformers.__version__
    except Exception:
        tf_ver = "unknown"
    return {
        "gpu_and_driver": smi,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton_ver,
        "transformers": tf_ver,
    }


def format_chat(tok: Any, text: str, is_qwen3: bool = True) -> list[int]:
    kw: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
    if is_qwen3:
        kw["enable_thinking"] = False
    ids = tok.apply_chat_template([{"role": "user", "content": text}], **kw)
    return [int(x) for x in (ids["input_ids"] if hasattr(ids, "input_ids") else ids)]


def build_code_edit_prompts(n: int = 16) -> list[tuple[str, str]]:
    snippets = [
        ("LRUCache",
         "class LRUCache:\n    def __init__(self, capacity: int):\n        self.capacity = capacity\n        self.store = {}\n        self.order = []\n\n    def get(self, key, default=None):\n        if key not in self.store:\n            return default\n        self.order.remove(key)\n        self.order.append(key)\n        return self.store[key]\n\n    def put(self, key, value):\n        if key in self.store:\n            self.order.remove(key)\n        elif len(self.order) >= self.capacity:\n            oldest = self.order.pop(0)\n            del self.store[oldest]\n        self.store[key] = value\n        self.order.append(key)\n",
         "Add thread-safety with threading.RLock and a hits/misses stats() method while preserving every method signature and behavior."),
        ("TokenBucket",
         "class TokenBucket:\n    def __init__(self, rate: float, capacity: float):\n        self.rate = float(rate)\n        self.capacity = float(capacity)\n        self.tokens = float(capacity)\n        self.last_ts = time.monotonic()\n\n    def allow(self, cost: float = 1.0) -> bool:\n        now = time.monotonic()\n        elapsed = max(0.0, now - self.last_ts)\n        self.last_ts = now\n        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)\n        if self.tokens >= cost:\n            self.tokens -= cost\n            return True\n        return False\n",
         "Add wait_time(cost) and reset() methods with full type annotations, keeping the existing allow() logic verbatim."),
        ("TrieNode",
         "class Trie:\n    def __init__(self):\n        self.root = {}\n        self.end_key = '*'\n\n    def insert(self, word: str) -> None:\n        node = self.root\n        for ch in word:\n            node = node.setdefault(ch, {})\n        node[self.end_key] = True\n\n    def search(self, word: str) -> bool:\n        node = self.root\n        for ch in word:\n            if ch not in node:\n                return False\n            node = node[ch]\n        return self.end_key in node\n",
         "Add starts_with(prefix) and delete(word) methods cleanly while preserving insert() and search() verbatim."),
        ("RingBuffer",
         "class RingBuffer:\n    def __init__(self, size: int):\n        self.size = size\n        self.buf = [None] * size\n        self.head = 0\n        self.count = 0\n\n    def push(self, item):\n        idx = (self.head + self.count) % self.size\n        self.buf[idx] = item\n        if self.count < self.size:\n            self.count += 1\n        else:\n            self.head = (self.head + 1) % self.size\n\n    def pop(self):\n        if self.count == 0:\n            raise IndexError('empty')\n        item = self.buf[self.head]\n        self.buf[self.head] = None\n        self.head = (self.head + 1) % self.size\n        self.count -= 1\n        return item\n",
         "Add peek(), is_full(), and __len__() methods with docstrings while keeping push() and pop() intact."),
        ("CircuitBreaker",
         "class CircuitBreaker:\n    def __init__(self, failure_threshold: int = 5, recovery_timeout: float = 30.0):\n        self.failure_threshold = failure_threshold\n        self.recovery_timeout = recovery_timeout\n        self.failures = 0\n        self.state = 'closed'\n        self.opened_at = 0.0\n\n    def record_success(self):\n        self.failures = 0\n        self.state = 'closed'\n\n    def record_failure(self, now: float):\n        self.failures += 1\n        if self.failures >= self.failure_threshold:\n            self.state = 'open'\n            self.opened_at = now\n",
         "Add half-open recovery transitions via can_execute(now: float) -> bool while preserving existing fields and methods."),
        ("TaskScheduler",
         "class TaskScheduler:\n    def __init__(self):\n        self.heap = []\n        self.seq = 0\n\n    def schedule(self, run_at: float, fn, *args):\n        self.seq += 1\n        heapq.heappush(self.heap, (run_at, self.seq, fn, args))\n\n    def run_due(self, now: float) -> int:\n        ran = 0\n        while self.heap and self.heap[0][0] <= now:\n            _, _, fn, args = heapq.heappop(self.heap)\n            fn(*args)\n            ran += 1\n        return ran\n",
         "Add cancel(task_id) support using a lazy-deletion set and return task_id from schedule() while keeping run_due() fast."),
        ("MinStack",
         "class MinStack:\n    def __init__(self):\n        self.data = []\n        self.mins = []\n\n    def push(self, val: int) -> None:\n        self.data.append(val)\n        if not self.mins or val <= self.mins[-1]:\n            self.mins.append(val)\n\n    def pop(self) -> int:\n        val = self.data.pop()\n        if val == self.mins[-1]:\n            self.mins.pop()\n        return val\n\n    def get_min(self) -> int:\n        return self.mins[-1]\n",
         "Add top(), is_empty(), and max tracking (get_max()) in O(1) time, preserving push/pop/get_min verbatim."),
        ("EventEmitter",
         "class EventEmitter:\n    def __init__(self):\n        self.listeners = {}\n\n    def on(self, event: str, callback):\n        self.listeners.setdefault(event, []).append(callback)\n\n    def off(self, event: str, callback):\n        if event in self.listeners:\n            self.listeners[event] = [cb for cb in self.listeners[event] if cb != callback]\n\n    def emit(self, event: str, *args, **kwargs):\n        for cb in list(self.listeners.get(event, [])):\n            cb(*args, **kwargs)\n",
         "Add once(event, callback) and listener_count(event) -> int while keeping on/off/emit unchanged."),
    ]
    out: list[tuple[str, str]] = []
    for i in range(n):
        name, code, req = snippets[i % len(snippets)]
        variant = "" if i < len(snippets) else " Also include concise unit test assertions at the bottom."
        prompt = (
            f"Refactor the following Python class `{name}`: {req}{variant}\n"
            f"Output the complete updated Python code:\n\n```python\n{code}```"
        )
        out.append((f"CodeEdit/{name}_{i}", prompt))
    return out


def build_temp_sweep_prompts(tok: Any) -> list[tuple[str, list[int]]]:
    from llr.benchmarks.datasets import load_benchmark_prompts

    prompts: list[tuple[str, list[int]]] = []
    snippets = [
        ("LRUCache", "class LRUCache:\n    def __init__(self, capacity: int):\n        self.capacity = capacity\n        self.store = {}\n        self.order = []\n    def get(self, key, default=None):\n        if key not in self.store:\n            return default\n        self.order.remove(key)\n        self.order.append(key)\n        return self.store[key]\n    def put(self, key, value):\n        if key in self.store:\n            self.order.remove(key)\n        elif len(self.order) >= self.capacity:\n            oldest = self.order.pop(0)\n            del self.store[oldest]\n        self.store[key] = value\n        self.order.append(key)\n", "Add thread-safety with threading.RLock and a stats() method while keeping all signatures verbatim."),
        ("TokenBucket", "class TokenBucket:\n    def __init__(self, rate: float, capacity: float):\n        self.rate = float(rate)\n        self.capacity = float(capacity)\n        self.tokens = float(capacity)\n        self.last_ts = time.monotonic()\n    def allow(self, cost: float = 1.0) -> bool:\n        now = time.monotonic()\n        self.tokens = min(self.capacity, self.tokens + max(0.0, now - self.last_ts) * self.rate)\n        self.last_ts = now\n        if self.tokens >= cost:\n            self.tokens -= cost\n            return True\n        return False\n", "Add wait_time(cost) and reset() methods keeping allow() verbatim."),
        ("Trie", "class Trie:\n    def __init__(self):\n        self.root = {}\n        self.end_key = '*'\n    def insert(self, word: str) -> None:\n        node = self.root\n        for ch in word:\n            node = node.setdefault(ch, {})\n        node[self.end_key] = True\n    def search(self, word: str) -> bool:\n        node = self.root\n        for ch in word:\n            if ch not in node:\n                return False\n            node = node[ch]\n        return self.end_key in node\n", "Add starts_with(prefix) and delete(word) preserving insert() and search() verbatim."),
        ("RingBuffer", "class RingBuffer:\n    def __init__(self, size: int):\n        self.size = size\n        self.buf = [None] * size\n        self.head = 0\n        self.count = 0\n    def push(self, item):\n        idx = (self.head + self.count) % self.size\n        self.buf[idx] = item\n        if self.count < self.size: self.count += 1\n        else: self.head = (self.head + 1) % self.size\n    def pop(self):\n        if self.count == 0: raise IndexError('empty')\n        item = self.buf[self.head]; self.buf[self.head] = None\n        self.head = (self.head + 1) % self.size; self.count -= 1\n        return item\n", "Add peek(), is_full(), and __len__() preserving push() and pop() verbatim."),
    ]
    for n, code, req in snippets:
        prompts.append((f"CodeEdit/{n}", format_chat(tok, f"Refactor `{n}`: {req}\nOutput the complete updated code:\n\n```python\n{code}```", is_qwen3=True)))
    for bp in load_benchmark_prompts("humaneval", limit=4, prefer_hf=True):
        prompts.append((bp.task_id, format_chat(tok, bp.prompt, is_qwen3=True)))
    for bp in load_benchmark_prompts("mtbench", limit=4, prefer_hf=True):
        prompts.append((bp.task_id, format_chat(tok, bp.prompt, is_qwen3=True)))
    return prompts


def paired_bootstrap_ci(
    a_items: list[dict[str, Any]],
    b_items: list[dict[str, Any]],
    n_boot: int = 10_000,
    seed: int = 20261129,
) -> dict[str, Any]:
    assert len(a_items) == len(b_items)
    n = len(a_items)
    rng = random.Random(seed)
    ak = [x["tokens"] for x in a_items]
    at = [x["time_s"] for x in a_items]
    ap = [x["passes"] for x in a_items]
    bk = [x["tokens"] for x in b_items]
    bt = [x["time_s"] for x in b_items]
    bp = [x["passes"] for x in b_items]

    tps_a0 = sum(ak) / max(sum(at), 1e-9)
    tps_b0 = sum(bk) / max(sum(bt), 1e-9)
    pt_rel = (tps_a0 / max(tps_b0, 1e-9) - 1.0) * 100.0
    pt_dtau = (sum(ak) / max(sum(ap), 1)) - (sum(bk) / max(sum(bp), 1))
    wins = sum(1 for i in range(n) if (ak[i] / max(at[i], 1e-9)) > (bk[i] / max(bt[i], 1e-9)))

    rels: list[float] = []
    dtaus: list[float] = []
    for _ in range(n_boot):
        ix = [rng.randrange(n) for _ in range(n)]
        sa = sum(ak[i] for i in ix) / max(sum(at[i] for i in ix), 1e-9)
        sb = sum(bk[i] for i in ix) / max(sum(bt[i] for i in ix), 1e-9)
        rels.append((sa / max(sb, 1e-9) - 1.0) * 100.0)
        dtaus.append(
            (sum(ak[i] for i in ix) / max(sum(ap[i] for i in ix), 1))
            - (sum(bk[i] for i in ix) / max(sum(bp[i] for i in ix), 1))
        )
    rels.sort()
    dtaus.sort()
    lo, hi = int(0.025 * n_boot), int(0.975 * n_boot)
    return {
        "rel_pct": round(pt_rel, 2),
        "ci95_lo": round(rels[lo], 2),
        "ci95_hi": round(rels[hi], 2),
        "diff_tau": round(pt_dtau, 3),
        "dtau_ci95_lo": round(dtaus[lo], 3),
        "dtau_ci95_hi": round(dtaus[hi], 3),
        "wins": wins,
        "n": n,
    }


def eval_prompts_detailed(
    label: str,
    runner: Any,
    prompts: list[tuple[str, str, list[int]]],
    sampling: Any,
    eos_id: int | None,
    max_new: int = 256,
    base_seed: int = 1234,
) -> dict[str, Any]:
    _ = runner.generate(prompts[0][2], max_new_tokens=8, sampling=sampling, eos_token_id=eos_id, seed=base_seed)
    torch.cuda.synchronize()

    per_prompt: list[dict[str, Any]] = []
    salvaged_tot = {"sub": 0, "ins": 0, "del": 0, "suffix": 0, "bank": 0, "draft": 0}
    fp_bypasses = 0
    fp_hits = 0
    graft_attempts = 0
    graft_hits = 0

    for idx, (tid, split, pids) in enumerate(prompts):
        torch.manual_seed(base_seed + idx)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = runner.generate(
            pids, max_new_tokens=max_new, sampling=sampling, eos_token_id=eos_id, seed=base_seed + idx
        )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        ntok = len(res.generated_ids)
        tel = res.telemetry
        passes = int(getattr(tel, "target_forward_passes", 0) or 1)
        sbl = getattr(tel, "salvaged_by_lineage", {}) or {}
        for k in salvaged_tot:
            salvaged_tot[k] += int(sbl.get(k, 0))
        fp_bypasses += int(getattr(tel, "fast_path_bypasses", 0) or 0)
        fp_hits += int(getattr(tel, "fast_path_hits", 0) or 0)
        graft_attempts += int(getattr(tel, "graft_attempts", 0) or 0)
        graft_hits += int(getattr(tel, "graft_hits", 0) or 0)

        per_prompt.append(
            {
                "task_id": tid,
                "split": split,
                "tokens": ntok,
                "time_s": round(dt, 4),
                "passes": passes,
                "tps": round(ntok / max(dt, 1e-6), 2),
                "tau": round(ntok / max(passes, 1), 3),
                "salvaged": {k: int(sbl.get(k, 0)) for k in ("sub", "ins", "del", "suffix", "bank")},
            }
        )

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        ttok = sum(r["tokens"] for r in rows)
        tt = sum(r["time_s"] for r in rows)
        tp = sum(r["passes"] for r in rows)
        return {
            "n": len(rows),
            "tokens": ttok,
            "time_s": round(tt, 3),
            "passes": tp,
            "tps": round(ttok / max(tt, 1e-6), 2),
            "tau": round(ttok / max(tp, 1), 3),
        }

    overall = _agg(per_prompt)
    by_split = {sp: _agg([r for r in per_prompt if r["split"] == sp]) for sp in sorted({r["split"] for r in per_prompt})}
    log(
        f"  [{label:26s}] ALL={overall['tps']:6.2f} tok/s (tau={overall['tau']:.2f}) | "
        + " | ".join(f"{k}={v['tps']:.2f}(tau={v['tau']:.2f})" for k, v in by_split.items())
    )
    return {
        "label": label,
        "overall": overall,
        "by_split": by_split,
        "salvaged": salvaged_tot,
        "fp_bypasses": fp_bypasses,
        "fp_hits": fp_hits,
        "graft_attempts": graft_attempts,
        "graft_hits": graft_hits,
        "per_prompt": per_prompt,
    }


def run_stage1_qwen3(out_json: pathlib.Path, qwen_id: str, eagle3_id: str, llama_id: str) -> None:
    from llr import Eagle3DraftBackend, Eagle3DraftModel, HFModelBackend, LLRConfig, LLREngine, SamplingConfig, StandardARDecoder
    from llr.benchmarks.datasets import load_benchmark_prompts
    from transformers import AutoModelForCausalLM, AutoTokenizer

    env = collect_env_metadata()
    log(f"=== Stage 1 ({qwen_id} BF16 + {eagle3_id}) | {env} ===")
    tok = AutoTokenizer.from_pretrained(qwen_id)
    model = AutoModelForCausalLM.from_pretrained(qwen_id, dtype=torch.bfloat16, device_map="cuda").eval()

    target_triton = HFModelBackend(
        model, tok, use_cuda_graph=True, use_tree_cuda_graph=True,
        graph_buckets=(16, 32, 48), max_cache_len=1536, use_triton_tree_attn=True,
    )
    target_triton.enable_eagle3_aux_capture()

    e3_model = Eagle3DraftModel.from_pretrained(
        eagle3_id,
        target_embed_weight=model.get_input_embeddings().weight,
        device="cuda", dtype=torch.bfloat16, max_cache_len=1536, share_target_embed=True,
    )
    e3_model.quantize_fp8_sm89(quantize_lm_head=True, quantize_fc=True)
    draft_e3 = Eagle3DraftBackend(e3_model, use_cuda_graph=True, graph_buckets=(1, 4, 8))

    try:
        git_sha = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        git_sha = "unknown"
    out: dict[str, Any] = {
        "git_commit": git_sha,
        "env": env,
        "seeds": {"sampling_base_seed": 1234, "bootstrap_seed": 20261129},
        "models": {"qwen3": qwen_id, "eagle3": eagle3_id, "llama31": llama_id},
        "configs": {},
    }

    # V1: Cross-Round Filtration-Exact T>0 Sweep (N=12 mixed)
    raw_t = build_temp_sweep_prompts(tok)
    t_prompts = [(tid, tid.split("/")[0], pids) for tid, pids in raw_t]
    eos_id = tok.eos_token_id

    cfg_tree = LLRConfig(
        draft_len=5, draft_branching=2, draft_top_k_tree=2, draft_beam_width=4,
        draft_min_depth=3, draft_max_depth=6, draft_stop_prob=0.05,
        draft_max_nodes=32, max_tree_nodes=48,
        enable_sub=False, enable_ins=False, enable_del=False,
        enable_fast_path=False, enable_tree_overlay=False,
        enable_suffix_tree=False, enable_target_bank=False, enable_adaptive_controller=False,
    )
    out["configs"]["vanilla_e3_tree"] = dataclasses.asdict(cfg_tree)
    out["configs"]["llr_recommended"] = dataclasses.asdict(LLRConfig.recommended())

    ar_t = eval_prompts_detailed("V1_AR_T0.0", StandardARDecoder(target_triton), t_prompts, SamplingConfig(temperature=0.0), eos_id)
    v1: dict[str, Any] = {"n_prompts": len(t_prompts), "ar_baseline": ar_t, "temperatures": {}}
    for temp in (0.0, 0.6, 0.8, 1.0):
        samp = SamplingConfig(temperature=temp, top_p=0.9 if temp > 0 else 1.0)
        cfg_llr = LLRConfig.recommended(temperature=temp, top_p=0.9 if temp > 0 else 1.0)
        r_tr = eval_prompts_detailed(
            f"V1_E3Tree_T{temp:.1f}", LLREngine(target_triton, draft_e3, cfg_tree, mode="std_sd"), t_prompts, samp, eos_id
        )
        assert r_tr["graft_attempts"] == 0, f"Vanilla baseline must have 0 graft_attempts, got {r_tr['graft_attempts']}"
        r_ll = eval_prompts_detailed(f"V1_LLR_Exact_T{temp:.1f}", LLREngine(target_triton, draft_e3, cfg_llr), t_prompts, samp, eos_id)
        ci = paired_bootstrap_ci(r_ll["per_prompt"], r_tr["per_prompt"])
        v1["temperatures"][f"{temp:.1f}"] = {
            "vanilla_e3_tree": r_tr,
            "llr_exact": r_ll,
            "paired_ci": ci,
            "speedup_vs_ar": round(r_ll["overall"]["tps"] / max(ar_t["overall"]["tps"], 1e-6), 2),
        }
    out["v1_temp_sweep_exact"] = v1

    # V2: Paired 1D Chain Attribution (EAGLE-3 head, beam=1, N=32)
    prompts32: list[tuple[str, str, list[int]]] = []
    for tid, text in build_code_edit_prompts(16):
        prompts32.append((tid, "high_repeat_code_edit", format_chat(tok, text, is_qwen3=True)))
    for bp in load_benchmark_prompts("humaneval", limit=8, prefer_hf=True):
        prompts32.append((bp.task_id, "low_repeat_he_mt", format_chat(tok, bp.prompt, is_qwen3=True)))
    for bp in load_benchmark_prompts("mtbench", limit=8, prefer_hf=True):
        prompts32.append((bp.task_id, "low_repeat_he_mt", format_chat(tok, bp.prompt, is_qwen3=True)))

    samp0 = SamplingConfig(temperature=0.0)
    cfg_m0 = LLRConfig(
        draft_len=5, draft_branching=1, draft_beam_width=1, draft_max_depth=5, draft_min_depth=5,
        draft_max_nodes=16, max_tree_nodes=16,
        enable_sub=False, enable_ins=False, enable_del=False,
        enable_fast_path=False, enable_suffix_fast_path=False, enable_graft_fast_path=False,
        enable_tree_overlay=False, enable_suffix_tree=False, enable_target_bank=False,
        enable_adaptive_controller=False, sampling=samp0,
    )
    cfg_m1 = copy.deepcopy(cfg_m0)
    cfg_m1.enable_sub = cfg_m1.enable_ins = cfg_m1.enable_del = cfg_m1.enable_tree_overlay = True
    cfg_m1.max_spine_len = 8

    cfg_m2 = copy.deepcopy(cfg_m1)
    cfg_m2.enable_target_bank = True

    cfg_m3 = copy.deepcopy(cfg_m2)
    cfg_m3.max_tree_nodes = 48
    cfg_m3.max_spine_len = 12
    cfg_m3.enable_suffix_tree = cfg_m3.enable_fast_path = cfg_m3.enable_suffix_fast_path = True
    cfg_m3.enable_dual_confirmed_suffix_fp = cfg_m3.bucket_aligned_leaf_stitching = True

    cfg_m4 = LLRConfig.recommended(temperature=0.0)

    runs_v2: dict[str, Any] = {}
    for name, cfg, run_mode in [
        ("M0_vanilla_mtp_chain", cfg_m0, "std_sd"),
        ("M1_mtp_plus_regraft_b16", cfg_m1, "llr"),
        ("M2_mtp_plus_regraft_bank_b16", cfg_m2, "llr"),
        ("M3_mtp_plus_full_llr", cfg_m3, "llr"),
        ("M4_full_llr_tree", cfg_m4, "llr"),
    ]:
        out["configs"][name] = dataclasses.asdict(cfg)
        runs_v2[name] = eval_prompts_detailed(
            name, LLREngine(target_triton, draft_e3, cfg, mode=run_mode), prompts32, samp0, eos_id
        )
    assert runs_v2["M0_vanilla_mtp_chain"]["graft_attempts"] == 0, "M0 must have 0 graft_attempts!"

    def _pair_splits(a_key: str, b_key: str) -> dict[str, Any]:
        pa, pb = runs_v2[a_key]["per_prompt"], runs_v2[b_key]["per_prompt"]
        res_p = {"overall": paired_bootstrap_ci(pa, pb)}
        for sp in ("high_repeat_code_edit", "low_repeat_he_mt"):
            res_p[sp] = paired_bootstrap_ci([x for x in pa if x["split"] == sp], [x for x in pb if x["split"] == sp])
        return res_p

    out["v2_mtp_1d_attribution"] = {
        "runs": runs_v2,
        "paired_comparisons": {
            "M1_regraft_vs_M0_mtp": _pair_splits("M1_mtp_plus_regraft_b16", "M0_vanilla_mtp_chain"),
            "M2_regraft_bank_vs_M0_mtp": _pair_splits("M2_mtp_plus_regraft_bank_b16", "M0_vanilla_mtp_chain"),
            "M2_vs_M1_bank_delta": _pair_splits("M2_mtp_plus_regraft_bank_b16", "M1_mtp_plus_regraft_b16"),
            "M3_mtp_full_vs_M0_mtp": _pair_splits("M3_mtp_plus_full_llr", "M0_vanilla_mtp_chain"),
            "M4_tree_full_vs_M0_mtp": _pair_splits("M4_full_llr_tree", "M0_vanilla_mtp_chain"),
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")

    del target_triton, draft_e3, e3_model, model
    gc.collect()
    torch.cuda.empty_cache()
    subprocess.run(
        [sys.executable, "-u", __file__, "--stage2-llama", "--out", str(out_json), "--llama-model", llama_id],
        check=True,
    )


def run_stage2_llama(out_json: pathlib.Path, llama_id: str) -> None:
    from llr import HFModelBackend, LLRConfig, LLREngine, SamplingConfig, StandardARDecoder
    from llr.benchmarks.datasets import load_benchmark_prompts
    from transformers import AutoModelForCausalLM, AutoTokenizer

    log(f"=== Stage 2 ({llama_id} BF16): Cross-Family Zero-Draft 3-Way Regrafting Proof (N=24) ===")
    tok = AutoTokenizer.from_pretrained(llama_id)
    model = AutoModelForCausalLM.from_pretrained(llama_id, dtype=torch.bfloat16, device_map="cuda").eval()
    target_triton = HFModelBackend(
        model, tok, use_cuda_graph=True, use_tree_cuda_graph=True,
        graph_buckets=(16, 32, 48), max_cache_len=1536, use_triton_tree_attn=True,
    )

    prompts24: list[tuple[str, str, list[int]]] = []
    for tid, text in build_code_edit_prompts(12):
        prompts24.append((tid, "high_repeat_code_edit", format_chat(tok, text, is_qwen3=False)))
    for bp in load_benchmark_prompts("humaneval", limit=6, prefer_hf=True):
        prompts24.append((bp.task_id, "low_repeat_he_mt", format_chat(tok, bp.prompt, is_qwen3=False)))
    for bp in load_benchmark_prompts("mtbench", limit=6, prefer_hf=True):
        prompts24.append((bp.task_id, "low_repeat_he_mt", format_chat(tok, bp.prompt, is_qwen3=False)))

    eos_id = tok.eos_token_id
    samp0 = SamplingConfig(temperature=0.0)
    cfg_zd_full = LLRConfig.zero_draft(temperature=0.0)
    cfg_zd_no_reg = copy.deepcopy(cfg_zd_full)
    cfg_zd_no_reg.enable_sub = cfg_zd_no_reg.enable_ins = cfg_zd_no_reg.enable_del = cfg_zd_no_reg.enable_graft_fast_path = False

    r_ar = eval_prompts_detailed("L_AR_Triton", StandardARDecoder(target_triton), prompts24, samp0, eos_id)
    r_no = eval_prompts_detailed("L_ZD_wo_regraft", LLREngine(target_triton, None, cfg_zd_no_reg), prompts24, samp0, eos_id)
    assert r_no["graft_attempts"] == 0, f"ZD_wo_regraft must have 0 graft_attempts, got {r_no['graft_attempts']}"
    r_fu = eval_prompts_detailed("L_ZD_full", LLREngine(target_triton, None, cfg_zd_full), prompts24, samp0, eos_id)

    pa, pb, par = r_fu["per_prompt"], r_no["per_prompt"], r_ar["per_prompt"]
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    payload["v3_llama31_zero_draft"] = {
        "model": llama_id,
        "runs": {"AR": r_ar, "ZD_wo_regraft": r_no, "ZD_full": r_fu},
        "paired_regraft_delta": {
            "overall": paired_bootstrap_ci(pa, pb),
            "high_repeat_code_edit": paired_bootstrap_ci([x for x in pa if x["split"] == "high_repeat_code_edit"], [x for x in pb if x["split"] == "high_repeat_code_edit"]),
            "low_repeat_he_mt": paired_bootstrap_ci([x for x in pa if x["split"] == "low_repeat_he_mt"], [x for x in pb if x["split"] == "low_repeat_he_mt"]),
        },
        "paired_vs_ar": {
            "overall": paired_bootstrap_ci(pa, par),
            "high_repeat_code_edit": paired_bootstrap_ci([x for x in pa if x["split"] == "high_repeat_code_edit"], [x for x in par if x["split"] == "high_repeat_code_edit"]),
            "low_repeat_he_mt": paired_bootstrap_ci([x for x in pa if x["split"] == "low_repeat_he_mt"], [x for x in par if x["split"] == "low_repeat_he_mt"]),
        },
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"THREE-REGIME EVALUATION COMPLETE -> {out_json}")


def main() -> None:
    p = argparse.ArgumentParser(description="Reproduce LLR Table 4 (Three-Regime Paired Attribution) & Fig. 3C Sweep")
    p.add_argument("--out", default=str(REPO_ROOT / "outputs_l4_paper" / "l4_rev2_value_proof_results.json"))
    p.add_argument("--qwen-model", default="Qwen/Qwen3-8B")
    p.add_argument("--eagle3-model", default="Tengyunw/qwen3_8b_eagle3")
    p.add_argument("--llama-model", default="unsloth/Meta-Llama-3.1-8B-Instruct")
    p.add_argument("--stage2-llama", action="store_true")
    args = p.parse_args()
    out_path = pathlib.Path(args.out)
    if args.stage2_llama:
        run_stage2_llama(out_path, args.llama_model)
    else:
        run_stage1_qwen3(out_path, args.qwen_model, args.eagle3_model, args.llama_model)


if __name__ == "__main__":
    main()
