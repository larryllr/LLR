#!/usr/bin/env python3
"""Controlled Head-to-Head Evaluation: 3-Way Regrafting vs. Token Recycling (ACL 2025) & 3-Gram Bank.

Runs inside ONE identical engine (LLREngine + Triton Dynamic-KV GQA CUDA Graphs),
ONE fixed verification budget (single CUDA-graph bucket), and IDENTICAL suffix settings:

  Suite 1 — Zero-Draft (0 GB draft VRAM, Qwen/Qwen3-8B BF16, single bucket B_max=32, N=32):
    1A. Matched Suffix ON (6 arms + AR):
        - ZD_Base_SuffixOnly : Suffix only (assert graft_attempts == 0)
        - ZD_TokenRecycling  : Suffix + faithful ACL 2025 Token Recycling (|V| x 8, priority-BFS)
        - ZD_BankOnly        : Suffix + 3-Gram Target Bank only (assert graft_attempts == 0)
        - ZD_RegraftOnly     : Suffix + 3-Way Edit-Aligned Regrafting only
        - ZD_Regraft_Bank    : Suffix + 3-Way Regrafting + 3-Gram Bank (LLR Zero-Draft)
        - ZD_TR_Regraft      : Suffix + Token Recycling + 3-Way Regrafting (orthogonality proof)
    1B. Matched Suffix OFF (2 arms, pure recycling without any prompt/history suffix):
        - Pure_TR            : Token Recycling (ACL 2025) only (assert graft_attempts == 0)
        - Pure_TR_Regraft    : Token Recycling + 3-Way Regrafting (orthogonality without suffix)

  Suite 2 — 1D Neural Chain (Qwen/Qwen3-8B BF16 + 1-layer EAGLE-3 FP8 beam=1, Suffix OFF,
            single bucket B_max=16, N=32):
        - 1D_Base            : Vanilla 1D EAGLE-3 chain (draft_len=5, assert graft_attempts == 0)
        - 1D_TokenRecycling  : 1D Chain + faithful ACL 2025 Token Recycling (k=8)
        - 1D_BankOnly        : 1D Chain + 3-Gram Target Bank only
        - 1D_RegraftOnly     : 1D Chain + 3-Way Regrafting only
        - 1D_Regraft_Bank    : 1D Chain + 3-Way Regrafting + 3-Gram Bank
        - 1D_TR_Regraft      : 1D Chain + Token Recycling + 3-Way Regrafting

  Suite 3 — Cross-Family Zero-Draft Replication (unsloth/Meta-Llama-3.1-8B-Instruct BF16,
            single bucket B_max=32, N=24, isolated subprocess):
        Exact replication of Suite 1A (6 arms + AR) and Suite 1B (Pure_TR vs Pure_TR_Regraft).

Every arm logs exact greedy parity counts against both StandardARDecoder (`exact_parity_vs_ar`)
and the matched same-bucket baseline (`exact_parity_vs_base`)—with BF16 Q=1 vs. Q=B tiling near-ties
reported transparently rather than aborting—asserts `graft_attempts == 0` on every non-regrafting
baseline, and computes 10,000-resample paired bootstrap 95% CIs (seed=20261130) across Overall,
Code-Edit, and Low-Repeat. Note that `TokenRecyclingAdjacencyMatrix` is a same-engine Python
re-implementation (sparse dict + dynamic Zipfian priority-BFS heap) of Luo et al. (ACL 2025), whose
upstream implementation uses a fixed static tree template and a GPU-resident adjacency tensor.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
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

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _git_info() -> dict[str, Any]:
    def _run(args: list[str]) -> str:
        try:
            return subprocess.check_output(
                args, cwd=str(REPO_ROOT), stderr=subprocess.DEVNULL
            ).decode().strip()
        except Exception:
            return ""

    commit = _run(["git", "rev-parse", "HEAD"]) or os.environ.get("LLR_GIT_COMMIT", "unknown")
    dirty_raw = _run(["git", "status", "--porcelain"])
    dirty = bool(dirty_raw) if _run(["git", "rev-parse", "HEAD"]) else (
        os.environ.get("LLR_GIT_DIRTY", "0") == "1"
    )
    return {"git_commit": commit, "git_dirty": dirty}


def _hf_rev(model_id: str) -> str:
    try:
        from huggingface_hub import try_to_load_from_cache

        p = try_to_load_from_cache(model_id, "config.json")
        if isinstance(p, str):
            return pathlib.Path(p).parent.name
    except Exception:
        pass
    try:
        from huggingface_hub import snapshot_download

        return pathlib.Path(snapshot_download(model_id, local_files_only=True)).name
    except Exception:
        return "unknown"


def _env_meta() -> dict[str, Any]:
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        smi = "unknown"
    try:
        import triton
        t_ver = triton.__version__
    except Exception:
        t_ver = "none"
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
        "triton": t_ver,
        "transformers": tf_ver,
    }


def paired_bootstrap_ci(
    a_items: list[dict[str, Any]],
    b_items: list[dict[str, Any]],
    n_boot: int = 10000,
    seed: int = 20261130,
) -> dict[str, Any]:
    assert len(a_items) == len(b_items) and len(a_items) > 0
    n = len(a_items)
    rng = random.Random(seed)
    a_tok = [x["tokens"] for x in a_items]
    a_t = [x["wall_s"] for x in a_items]
    b_tok = [x["tokens"] for x in b_items]
    b_t = [x["wall_s"] for x in b_items]

    tps_a = sum(a_tok) / max(sum(a_t), 1e-9)
    tps_b = sum(b_tok) / max(sum(b_t), 1e-9)
    rel_pct = (tps_a / max(tps_b, 1e-9) - 1.0) * 100.0
    diff_tps = tps_a - tps_b
    wins = sum(
        1
        for i in range(n)
        if (a_tok[i] / max(a_t[i], 1e-9)) > (b_tok[i] / max(b_t[i], 1e-9))
    )

    boot_rel: list[float] = []
    boot_diff: list[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        ta = sum(a_tok[i] for i in idxs) / max(sum(a_t[i] for i in idxs), 1e-9)
        tb = sum(b_tok[i] for i in idxs) / max(sum(b_t[i] for i in idxs), 1e-9)
        boot_rel.append((ta / max(tb, 1e-9) - 1.0) * 100.0)
        boot_diff.append(ta - tb)
    boot_rel.sort()
    boot_diff.sort()
    lo_idx = max(0, int(0.025 * n_boot))
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    return {
        "n": n,
        "wins": wins,
        "tps_a": round(tps_a, 2),
        "tps_b": round(tps_b, 2),
        "diff_tps": round(diff_tps, 2),
        "diff_tps_ci95_lo": round(boot_diff[lo_idx], 2),
        "diff_tps_ci95_hi": round(boot_diff[hi_idx], 2),
        "rel_pct": round(rel_pct, 2),
        "rel_pct_ci95_lo": round(boot_rel[lo_idx], 2),
        "rel_pct_ci95_hi": round(boot_rel[hi_idx], 2),
    }


def eval_arm(
    name: str,
    runner: Any,
    prompts: list[tuple[str, str, list[int]]],
    sampling: Any,
    eos_id: int | None,
    *,
    max_new_tokens: int = 256,
    assert_zero_graft: bool = False,
    ar_outputs: dict[str, list[int]] | None = None,
    base_outputs: dict[str, list[int]] | None = None,
    return_outputs: bool = False,
) -> dict[str, Any]:
    _ = runner.generate(prompts[0][2], max_new_tokens=32, sampling=sampling, eos_token_id=eos_id)
    torch.cuda.synchronize()

    per_prompt: list[dict[str, Any]] = []
    outputs: dict[str, list[int]] = {}
    parity_vs_ar = 0
    parity_vs_base = 0
    for idx_p, (tid, split, pids) in enumerate(prompts, 1):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = runner.generate(pids, max_new_tokens=max_new_tokens, sampling=sampling, eos_token_id=eos_id)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        ntok = len(res.generated_ids)
        outputs[tid] = list(res.generated_ids)
        if ar_outputs is not None and outputs[tid] == ar_outputs[tid]:
            parity_vs_ar += 1
        if base_outputs is not None and outputs[tid] == base_outputs[tid]:
            parity_vs_base += 1
        if idx_p % 8 == 0 and idx_p < len(prompts):
            so_far_tok = sum(x["tokens"] for x in per_prompt) + ntok
            so_far_t = sum(x["wall_s"] for x in per_prompt) + dt
            log(f"    ... [{name}] {idx_p}/{len(prompts)} prompts ({so_far_tok / max(so_far_t, 1e-9):.2f} tok/s)")

        rec: dict[str, Any] = {
            "task_id": tid,
            "split": split,
            "tokens": ntok,
            "wall_s": round(dt, 5),
            "tps": round(ntok / max(dt, 1e-9), 2),
        }
        tel = getattr(res, "telemetry", None)
        if tel is not None:
            passes = int(getattr(tel, "target_forward_passes", 0) or ntok)
            sbl = getattr(tel, "salvaged_by_lineage", {}) or {}
            gr_att = int(getattr(tel, "graft_attempts", 0) or 0)
            gr_hit = int(getattr(tel, "graft_hits", 0) or 0)
            rec["steps"] = passes
            rec["tau"] = round(ntok / max(passes, 1), 3)
            rec["graft_attempts"] = gr_att
            rec["graft_hits"] = gr_hit
            rec["graft_tokens"] = int(sbl.get("sub", 0)) + int(sbl.get("ins", 0)) + int(sbl.get("del", 0))
            rec["sfx_tokens"] = int(sbl.get("suffix", 0))
            rec["bank_tokens"] = int(sbl.get("bank", 0))
            rec["recycle_tokens"] = int(sbl.get("recycle", 0))
            rec["draft_tokens"] = int(sbl.get("draft", 0))
            rec["sub_tokens"] = int(sbl.get("sub", 0))
            rec["ins_tokens"] = int(sbl.get("ins", 0))
            rec["del_tokens"] = int(sbl.get("del", 0))
            if assert_zero_graft and gr_att != 0:
                raise AssertionError(f"[{name}] Expected graft_attempts == 0 on {tid}, got {gr_att}")
        per_prompt.append(rec)

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        tot_tok = sum(x["tokens"] for x in sub)
        tot_t = sum(x["wall_s"] for x in sub)
        tot_steps = sum(x.get("steps", x["tokens"]) for x in sub)
        return {
            "n": len(sub),
            "tokens": tot_tok,
            "wall_s": round(tot_t, 4),
            "tps": round(tot_tok / max(tot_t, 1e-9), 2),
            "tau": round(tot_tok / max(tot_steps, 1), 3),
            "graft_attempts": sum(x.get("graft_attempts", 0) for x in sub),
            "graft_hits": sum(x.get("graft_hits", 0) for x in sub),
            "graft_tokens": sum(x.get("graft_tokens", 0) for x in sub),
            "sfx_tokens": sum(x.get("sfx_tokens", 0) for x in sub),
            "bank_tokens": sum(x.get("bank_tokens", 0) for x in sub),
            "recycle_tokens": sum(x.get("recycle_tokens", 0) for x in sub),
            "draft_tokens": sum(x.get("draft_tokens", 0) for x in sub),
            "sub_tokens": sum(x.get("sub_tokens", 0) for x in sub),
            "ins_tokens": sum(x.get("ins_tokens", 0) for x in sub),
            "del_tokens": sum(x.get("del_tokens", 0) for x in sub),
        }

    overall = _agg(per_prompt)
    by_split = {
        sp: _agg([x for x in per_prompt if x["split"] == sp])
        for sp in ("high_repeat_code_edit", "low_repeat_he_mt")
    }
    par_str = ""
    if ar_outputs is not None:
        par_str += f" par_ar={parity_vs_ar}/{len(prompts)}"
    if base_outputs is not None:
        par_str += f" par_base={parity_vs_base}/{len(prompts)}"
    log(
        f"  [{name:22s}] ALL={overall['tps']:6.2f} tok/s (tau={overall['tau']:.2f}) | "
        f"CE={by_split['high_repeat_code_edit']['tps']:6.2f} (tau={by_split['high_repeat_code_edit']['tau']:.2f}) | "
        f"LowRep={by_split['low_repeat_he_mt']['tps']:6.2f} (tau={by_split['low_repeat_he_mt']['tau']:.2f}) | "
        f"gtok={overall['graft_tokens']} bank={overall['bank_tokens']} "
        f"rec={overall['recycle_tokens']} sfx={overall['sfx_tokens']}{par_str}"
    )
    out_dict: dict[str, Any] = {
        "overall": overall,
        "by_split": by_split,
        "per_prompt": per_prompt,
        "exact_parity_vs_ar": parity_vs_ar if ar_outputs is not None else len(prompts),
        "exact_parity_vs_base": parity_vs_base if base_outputs is not None else len(prompts),
    }
    if return_outputs or ar_outputs is None:
        out_dict["outputs"] = outputs
    return out_dict


def _pair_splits(runs: dict[str, Any], a_key: str, b_key: str) -> dict[str, Any]:
    pa = runs[a_key]["per_prompt"]
    pb = runs[b_key]["per_prompt"]
    res: dict[str, Any] = {"overall": paired_bootstrap_ci(pa, pb)}
    for sp in ("high_repeat_code_edit", "low_repeat_he_mt"):
        res[sp] = paired_bootstrap_ci(
            [x for x in pa if x["split"] == sp],
            [x for x in pb if x["split"] == sp],
        )
    return res


def _build_zero_draft_arms(samp: Any, max_tree_nodes: int = 32) -> list[tuple[str, Any, bool]]:
    """Build exact matched-budget (B_max=32) Zero-Draft arms (Suffix ON + Pure Suffix OFF)."""
    from llr import LLRConfig

    def _mk(
        *,
        suffix: bool,
        tr: bool,
        bank: bool,
        regraft: bool,
    ) -> LLRConfig:
        return LLRConfig(
            draft_len=0,
            draft_branching=1,
            draft_beam_width=1,
            draft_max_nodes=0,
            max_tree_nodes=max_tree_nodes,
            max_spine_len=12,
            enable_sub=regraft,
            enable_ins=regraft,
            enable_del=regraft,
            enable_fast_path=suffix,
            enable_suffix_fast_path=suffix,
            enable_graft_fast_path=False,
            enable_tree_overlay=True,
            use_cf_probs_sampling=True,
            enable_suffix_tree=suffix,
            enable_dual_confirmed_suffix_fp=False,
            enable_target_bank=bank,
            target_bank_top_k=4,
            target_bank_max_depth=4,
            target_bank_max_branches=1,
            enable_token_recycling=tr,
            token_recycling_top_k=8,
            token_recycling_max_depth=10,
            bucket_aligned_leaf_stitching=False,
            enable_adaptive_controller=False,
            sampling=samp,
        )

    return [
        # Suite A: Identical Suffix ON, fixed single bucket B_max=32
        ("ZD_Base_SuffixOnly", _mk(suffix=True, tr=False, bank=False, regraft=False), True),
        ("ZD_TokenRecycling", _mk(suffix=True, tr=True, bank=False, regraft=False), True),
        ("ZD_BankOnly", _mk(suffix=True, tr=False, bank=True, regraft=False), True),
        ("ZD_RegraftOnly", _mk(suffix=True, tr=False, bank=False, regraft=True), False),
        ("ZD_Regraft_Bank", _mk(suffix=True, tr=False, bank=True, regraft=True), False),
        ("ZD_TR_Regraft", _mk(suffix=True, tr=True, bank=False, regraft=True), False),
        # Suite B: Identical Suffix OFF (pure recycling sanity + orthogonality)
        ("Pure_TR", _mk(suffix=False, tr=True, bank=False, regraft=False), True),
        ("Pure_TR_Regraft", _mk(suffix=False, tr=True, bank=False, regraft=True), False),
    ]


def _build_1d_chain_arms(samp: Any, max_tree_nodes: int = 16) -> list[tuple[str, Any, bool]]:
    """Build exact matched-budget (B_max=16) 1D EAGLE-3 Chain arms with Suffix OFF."""
    from llr import LLRConfig

    def _mk(*, tr: bool, bank: bool, regraft: bool) -> LLRConfig:
        return LLRConfig(
            draft_len=5,
            draft_branching=1,
            draft_beam_width=1,
            draft_max_depth=None,
            draft_max_nodes=6,
            max_tree_nodes=max_tree_nodes,
            max_spine_len=12,
            enable_sub=regraft,
            enable_ins=regraft,
            enable_del=regraft,
            enable_fast_path=False,
            enable_suffix_fast_path=False,
            enable_graft_fast_path=False,
            enable_tree_overlay=True,
            use_cf_probs_sampling=True,
            enable_suffix_tree=False,
            enable_dual_confirmed_suffix_fp=False,
            enable_target_bank=bank,
            target_bank_top_k=4,
            target_bank_max_depth=4,
            target_bank_max_branches=1,
            enable_token_recycling=tr,
            token_recycling_top_k=8,
            token_recycling_max_depth=10,
            bucket_aligned_leaf_stitching=False,
            enable_adaptive_controller=False,
            sampling=samp,
        )

    return [
        ("1D_Base", _mk(tr=False, bank=False, regraft=False), True),
        ("1D_TokenRecycling", _mk(tr=True, bank=False, regraft=False), True),
        ("1D_BankOnly", _mk(tr=False, bank=True, regraft=False), True),
        ("1D_RegraftOnly", _mk(tr=False, bank=False, regraft=True), False),
        ("1D_Regraft_Bank", _mk(tr=False, bank=True, regraft=True), False),
        ("1D_TR_Regraft", _mk(tr=True, bank=False, regraft=True), False),
    ]


def _zero_draft_comparisons(runs: dict[str, Any]) -> dict[str, Any]:
    pairs = [
        ("RegraftOnly_vs_Base", "ZD_RegraftOnly", "ZD_Base_SuffixOnly"),
        ("TokenRecycling_vs_Base", "ZD_TokenRecycling", "ZD_Base_SuffixOnly"),
        ("BankOnly_vs_Base", "ZD_BankOnly", "ZD_Base_SuffixOnly"),
        ("RegraftOnly_vs_TokenRecycling", "ZD_RegraftOnly", "ZD_TokenRecycling"),
        ("RegraftOnly_vs_BankOnly", "ZD_RegraftOnly", "ZD_BankOnly"),
        ("RegraftBank_vs_TokenRecycling", "ZD_Regraft_Bank", "ZD_TokenRecycling"),
        ("RegraftBank_vs_BankOnly", "ZD_Regraft_Bank", "ZD_BankOnly"),
        ("RegraftBank_vs_RegraftOnly", "ZD_Regraft_Bank", "ZD_RegraftOnly"),
        ("TR_Regraft_vs_TokenRecycling", "ZD_TR_Regraft", "ZD_TokenRecycling"),
        ("Pure_TR_Regraft_vs_Pure_TR", "Pure_TR_Regraft", "Pure_TR"),
        ("RegraftBank_vs_AR", "ZD_Regraft_Bank", "AR"),
        ("TokenRecycling_vs_AR", "ZD_TokenRecycling", "AR"),
    ]
    return {label: _pair_splits(runs, a, b) for label, a, b in pairs}


def _chain1d_comparisons(runs: dict[str, Any]) -> dict[str, Any]:
    pairs = [
        ("RegraftOnly_vs_Base", "1D_RegraftOnly", "1D_Base"),
        ("TokenRecycling_vs_Base", "1D_TokenRecycling", "1D_Base"),
        ("BankOnly_vs_Base", "1D_BankOnly", "1D_Base"),
        ("RegraftOnly_vs_TokenRecycling", "1D_RegraftOnly", "1D_TokenRecycling"),
        ("RegraftOnly_vs_BankOnly", "1D_RegraftOnly", "1D_BankOnly"),
        ("RegraftBank_vs_TokenRecycling", "1D_Regraft_Bank", "1D_TokenRecycling"),
        ("RegraftBank_vs_BankOnly", "1D_Regraft_Bank", "1D_BankOnly"),
        ("RegraftBank_vs_RegraftOnly", "1D_Regraft_Bank", "1D_RegraftOnly"),
        ("TR_Regraft_vs_TokenRecycling", "1D_TR_Regraft", "1D_TokenRecycling"),
        ("RegraftBank_vs_AR", "1D_Regraft_Bank", "AR"),
    ]
    return {label: _pair_splits(runs, a, b) for label, a, b in pairs}


def run_stage1_qwen3(
    out_path: pathlib.Path,
    qwen_id: str,
    eagle3_id: str,
    llama_id: str,
    max_new_tokens: int,
    skip_llama: bool,
) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from llr import (
        Eagle3DraftBackend,
        Eagle3DraftModel,
        HFModelBackend,
        LLREngine,
        SamplingConfig,
        StandardARDecoder,
    )
    from llr.benchmarks.datasets import load_benchmark_prompts
    from scripts.run_three_regime_eval import build_code_edit_prompts, format_chat

    log(f"Loading {qwen_id} BF16 + {eagle3_id} FP8 SM89...")
    tok = AutoTokenizer.from_pretrained(qwen_id)
    model = AutoModelForCausalLM.from_pretrained(qwen_id, dtype=torch.bfloat16, device_map="cuda").eval()

    prompts32: list[tuple[str, str, list[int]]] = []
    for tid, text in build_code_edit_prompts(16):
        prompts32.append((tid, "high_repeat_code_edit", format_chat(tok, text, is_qwen3=True)))
    for bp in load_benchmark_prompts("humaneval", limit=8, prefer_hf=True):
        prompts32.append((bp.task_id, "low_repeat_he_mt", format_chat(tok, bp.prompt, is_qwen3=True)))
    for bp in load_benchmark_prompts("mtbench", limit=8, prefer_hf=True):
        prompts32.append((bp.task_id, "low_repeat_he_mt", format_chat(tok, bp.prompt, is_qwen3=True)))

    eos_id = tok.eos_token_id
    samp = SamplingConfig(temperature=0.0)

    # --- Suite 1: Zero-Draft (single fixed bucket (32,), 0 GB draft VRAM) ---
    log("=== Suite 1: Qwen3-8B Zero-Draft Head-to-Head (single bucket B_max=32, N=32) ===")
    target_b32 = HFModelBackend(
        model,
        tok,
        use_cuda_graph=True,
        use_tree_cuda_graph=True,
        graph_buckets=(32,),
        max_cache_len=1536,
        use_triton_tree_attn=True,
    )
    ar_r = eval_arm("AR", StandardARDecoder(target_b32), prompts32, samp, eos_id, max_new_tokens=max_new_tokens)
    ar_outputs = ar_r.pop("outputs")

    s1_runs: dict[str, Any] = {"AR": ar_r}
    s1_cfgs: dict[str, Any] = {}
    s1_base_outputs: dict[str, list[int]] | None = None
    for idx_a, (name, cfg, zero_graft) in enumerate(_build_zero_draft_arms(samp, max_tree_nodes=32)):
        s1_cfgs[name] = dataclasses.asdict(cfg)
        arm_r = eval_arm(
            name,
            LLREngine(target_b32, None, cfg, mode="llr"),
            prompts32,
            samp,
            eos_id,
            max_new_tokens=max_new_tokens,
            assert_zero_graft=zero_graft,
            ar_outputs=ar_outputs,
            base_outputs=s1_base_outputs,
            return_outputs=(idx_a == 0),
        )
        if idx_a == 0:
            s1_base_outputs = arm_r.pop("outputs")
        s1_runs[name] = arm_r

    del target_b32
    gc.collect()
    torch.cuda.empty_cache()

    # --- Suite 2: 1D Neural Chain (single fixed bucket (16,), Suffix OFF, N=32) ---
    log("=== Suite 2: Qwen3-8B 1D EAGLE-3 Chain Head-to-Head (Suffix OFF, single bucket B_max=16, N=32) ===")
    target_b16 = HFModelBackend(
        model,
        tok,
        use_cuda_graph=True,
        use_tree_cuda_graph=True,
        graph_buckets=(16,),
        max_cache_len=1536,
        use_triton_tree_attn=True,
    )
    target_b16.enable_eagle3_aux_capture()

    e3_model = Eagle3DraftModel.from_pretrained(
        eagle3_id,
        target_embed_weight=model.get_input_embeddings().weight,
        device="cuda",
        dtype=torch.bfloat16,
        max_cache_len=1536,
        share_target_embed=True,
    )
    e3_model.quantize_fp8_sm89(quantize_lm_head=True, quantize_fc=True)
    draft_e3 = Eagle3DraftBackend(e3_model, use_cuda_graph=True, graph_buckets=(1, 4, 8))

    s2_runs: dict[str, Any] = {"AR": copy.deepcopy(ar_r)}
    s2_cfgs: dict[str, Any] = {}
    s2_base_outputs: dict[str, list[int]] | None = None
    for idx_a, (name, cfg, zero_graft) in enumerate(_build_1d_chain_arms(samp, max_tree_nodes=16)):
        s2_cfgs[name] = dataclasses.asdict(cfg)
        arm_r = eval_arm(
            name,
            LLREngine(target_b16, draft_e3, cfg, mode="llr"),
            prompts32,
            samp,
            eos_id,
            max_new_tokens=max_new_tokens,
            assert_zero_graft=zero_graft,
            ar_outputs=ar_outputs,
            base_outputs=s2_base_outputs,
            return_outputs=(idx_a == 0),
        )
        if idx_a == 0:
            s2_base_outputs = arm_r.pop("outputs")
        s2_runs[name] = arm_r

    payload: dict[str, Any] = {
        "benchmark": "llr_vs_token_recycling_head2head",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git": _git_info(),
        "env": _env_meta(),
        "bootstrap": {"n_resamples": 10000, "seed": 20261130},
        "models": {
            "qwen_target": qwen_id,
            "qwen_target_hf_rev": _hf_rev(qwen_id),
            "qwen_eagle3": eagle3_id,
            "qwen_eagle3_hf_rev": _hf_rev(eagle3_id),
            "llama_target": llama_id,
        },
        "suite1_qwen3_zero_draft_b32": {
            "model": qwen_id,
            "bucket": 32,
            "n_prompts": len(prompts32),
            "max_new_tokens": max_new_tokens,
            "configs": s1_cfgs,
            "runs": s1_runs,
            "paired_comparisons": _zero_draft_comparisons(s1_runs),
        },
        "suite2_qwen3_1d_chain_b16_nosuffix": {
            "model": qwen_id,
            "draft_model": eagle3_id,
            "bucket": 16,
            "n_prompts": len(prompts32),
            "max_new_tokens": max_new_tokens,
            "configs": s2_cfgs,
            "runs": s2_runs,
            "paired_comparisons": _chain1d_comparisons(s2_runs),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"Stage 1 (Qwen3-8B Zero-Draft + 1D Chain) saved -> {out_path}")

    if not skip_llama:
        del target_b16, draft_e3, e3_model, model
        gc.collect()
        torch.cuda.empty_cache()
        subprocess.run(
            [
                sys.executable,
                "-u",
                __file__,
                "--stage2-llama",
                "--out",
                str(out_path),
                "--llama-model",
                llama_id,
                "--max-new-tokens",
                str(max_new_tokens),
            ],
            check=True,
        )


def run_stage2_llama(out_path: pathlib.Path, llama_id: str, max_new_tokens: int) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from llr import HFModelBackend, LLREngine, SamplingConfig, StandardARDecoder
    from llr.benchmarks.datasets import load_benchmark_prompts
    from scripts.run_three_regime_eval import build_code_edit_prompts, format_chat

    log(f"=== Suite 3: {llama_id} BF16 Zero-Draft Head-to-Head (single bucket B_max=32, N=24) ===")
    tok = AutoTokenizer.from_pretrained(llama_id)
    model = AutoModelForCausalLM.from_pretrained(llama_id, dtype=torch.bfloat16, device_map="cuda").eval()
    target_b32 = HFModelBackend(
        model,
        tok,
        use_cuda_graph=True,
        use_tree_cuda_graph=True,
        graph_buckets=(32,),
        max_cache_len=1536,
        use_triton_tree_attn=True,
    )

    prompts24: list[tuple[str, str, list[int]]] = []
    for tid, text in build_code_edit_prompts(12):
        prompts24.append((tid, "high_repeat_code_edit", format_chat(tok, text, is_qwen3=False)))
    for bp in load_benchmark_prompts("humaneval", limit=6, prefer_hf=True):
        prompts24.append((bp.task_id, "low_repeat_he_mt", format_chat(tok, bp.prompt, is_qwen3=False)))
    for bp in load_benchmark_prompts("mtbench", limit=6, prefer_hf=True):
        prompts24.append((bp.task_id, "low_repeat_he_mt", format_chat(tok, bp.prompt, is_qwen3=False)))

    eos_id = tok.eos_token_id
    samp = SamplingConfig(temperature=0.0)
    ar_r = eval_arm("L_AR", StandardARDecoder(target_b32), prompts24, samp, eos_id, max_new_tokens=max_new_tokens)
    ar_outputs = ar_r.pop("outputs")

    s3_runs: dict[str, Any] = {"AR": ar_r}
    s3_cfgs: dict[str, Any] = {}
    s3_base_outputs: dict[str, list[int]] | None = None
    for idx_a, (name, cfg, zero_graft) in enumerate(_build_zero_draft_arms(samp, max_tree_nodes=32)):
        s3_cfgs[name] = dataclasses.asdict(cfg)
        arm_r = eval_arm(
            f"L_{name}",
            LLREngine(target_b32, None, cfg, mode="llr"),
            prompts24,
            samp,
            eos_id,
            max_new_tokens=max_new_tokens,
            assert_zero_graft=zero_graft,
            ar_outputs=ar_outputs,
            base_outputs=s3_base_outputs,
            return_outputs=(idx_a == 0),
        )
        if idx_a == 0:
            s3_base_outputs = arm_r.pop("outputs")
        s3_runs[name] = arm_r

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    payload["models"]["llama_target_hf_rev"] = _hf_rev(llama_id)
    payload["suite3_llama31_zero_draft_b32"] = {
        "model": llama_id,
        "bucket": 32,
        "n_prompts": len(prompts24),
        "max_new_tokens": max_new_tokens,
        "configs": s3_cfgs,
        "runs": s3_runs,
        "paired_comparisons": _zero_draft_comparisons(s3_runs),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"ALL THREE TOKEN-RECYCLING HEAD-TO-HEAD SUITES COMPLETE -> {out_path}")


def main() -> int:
    p = argparse.ArgumentParser(description="Controlled Head-to-Head vs Token Recycling (ACL 2025)")
    p.add_argument("--out", default=str(REPO_ROOT / "outputs_l4_paper" / "l4_token_recycling_head2head.json"))
    p.add_argument("--qwen-model", default="Qwen/Qwen3-8B")
    p.add_argument("--eagle3-model", default="Tengyunw/qwen3_8b_eagle3")
    p.add_argument("--llama-model", default="unsloth/Meta-Llama-3.1-8B-Instruct")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--skip-llama", action="store_true")
    p.add_argument("--stage2-llama", action="store_true")
    args = p.parse_args()
    out_path = pathlib.Path(args.out)
    if args.stage2_llama:
        run_stage2_llama(out_path, args.llama_model, args.max_new_tokens)
    else:
        run_stage1_qwen3(
            out_path,
            args.qwen_model,
            args.eagle3_model,
            args.llama_model,
            args.max_new_tokens,
            args.skip_llama,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
