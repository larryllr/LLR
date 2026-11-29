#!/usr/bin/env python3
"""Clean Post-CE4 Table 3 Paired Attribution Re-Run (NVIDIA L4 24 GiB, Qwen/Qwen3-8B BF16).

Closes Rev5 Point 1 & Point 3:
  - Runs the full N=32 Table 3 suite (16 Code-Edit + 8 HumanEval + 8 MT-Bench) across:
      AR, C0 (Vanilla E3 Tree), C1 (Full LLR), C1b (Passive Regraft, graft_fp=False),
      C2 (w/o Regrafting), C3 (w/o Suffix), C4 (w/o 3-Gram Bank),
      C5 (Suffix-Only REST/SuffixDecoding-style), C6 (Zero-Draft Full LLR),
      C7 (Zero-Draft w/o Regrafting).
  - Hard-asserts `graft_attempts == 0` on ALL regraft-disabled baselines (C0, C2, C5, C7).
  - Records exact git commit, HF target & draft snapshot revisions, per-prompt raw timings,
    exact parity vs AR, and paired 95% bootstrap CIs across Overall / High-Repeat / Low-Repeat.
"""

from __future__ import annotations

import argparse
import copy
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

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _git_info() -> dict[str, Any]:
    import os

    def _run(args: list[str]) -> str:
        try:
            return subprocess.check_output(args, cwd=str(REPO_ROOT), stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return ""

    commit = _run(["git", "rev-parse", "HEAD"]) or os.environ.get("LLR_GIT_COMMIT", "unknown")
    dirty_raw = _run(["git", "status", "--porcelain"])
    dirty = bool(dirty_raw) if _run(["git", "rev-parse", "HEAD"]) else (os.environ.get("LLR_GIT_DIRTY", "0") == "1")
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
    a_items: list[dict[str, Any]], b_items: list[dict[str, Any]], n_boot: int = 2000, seed: int = 42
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
        "tps_a": round(tps_a, 2),
        "tps_b": round(tps_b, 2),
        "diff_tps": round(diff_tps, 2),
        "diff_tps_ci95_lo": round(boot_diff[lo_idx], 2),
        "diff_tps_ci95_hi": round(boot_diff[hi_idx], 2),
        "rel_pct": round(rel_pct, 2),
        "rel_pct_ci95_lo": round(boot_rel[lo_idx], 2),
        "rel_pct_ci95_hi": round(boot_rel[hi_idx], 2),
    }


def eval_prompts_detailed(
    name: str,
    runner: Any,
    prompts: list[tuple[str, str, list[int]]],
    sampling: Any,
    eos_id: int | None,
    max_new_tokens: int = 256,
    assert_zero_graft: bool = False,
) -> dict[str, Any]:
    # 1-prompt warmup
    _ = runner.generate(prompts[0][2], max_new_tokens=32, sampling=sampling, eos_token_id=eos_id)
    torch.cuda.synchronize()

    per_prompt: list[dict[str, Any]] = []
    outputs: dict[str, list[int]] = {}
    for tid, split, pids in prompts:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = runner.generate(pids, max_new_tokens=max_new_tokens, sampling=sampling, eos_token_id=eos_id)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        ntok = len(res.generated_ids)
        outputs[tid] = list(res.generated_ids)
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
            rec["fp_hits"] = int(getattr(tel, "fast_path_hits", 0) or 0)
            rec["fp_bypasses"] = int(getattr(tel, "fast_path_bypasses", 0) or 0)
            rec["sfx_tokens"] = int(sbl.get("suffix", 0))
            rec["bank_tokens"] = int(sbl.get("bank", 0))
            rec["sub_tokens"] = int(sbl.get("sub", 0))
            rec["ins_tokens"] = int(sbl.get("ins", 0))
            rec["del_tokens"] = int(sbl.get("del", 0))
            if assert_zero_graft and gr_att != 0:
                raise AssertionError(
                    f"[{name}] Expected graft_attempts == 0 on {tid}, got {gr_att}"
                )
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
            "fp_hits": sum(x.get("fp_hits", 0) for x in sub),
            "fp_bypasses": sum(x.get("fp_bypasses", 0) for x in sub),
            "sfx_tokens": sum(x.get("sfx_tokens", 0) for x in sub),
            "bank_tokens": sum(x.get("bank_tokens", 0) for x in sub),
            "sub_tokens": sum(x.get("sub_tokens", 0) for x in sub),
            "ins_tokens": sum(x.get("ins_tokens", 0) for x in sub),
            "del_tokens": sum(x.get("del_tokens", 0) for x in sub),
        }

    overall = _agg(per_prompt)
    by_split = {
        sp: _agg([x for x in per_prompt if x["split"] == sp])
        for sp in ("high_repeat_code_edit", "low_repeat_he_mt")
    }
    log(
        f"  [{name:28s}] ALL={overall['tps']:6.2f} tok/s (tau={overall['tau']:.2f}) | "
        f"CE={by_split['high_repeat_code_edit']['tps']:6.2f} | "
        f"LowRep={by_split['low_repeat_he_mt']['tps']:6.2f} | "
        f"gr={overall['graft_hits']}/{overall['graft_attempts']} (gtok={overall['graft_tokens']}) "
        f"fp={overall['fp_hits']}/{overall['fp_bypasses']} sfx={overall['sfx_tokens']} bank={overall['bank_tokens']}"
    )
    return {"overall": overall, "by_split": by_split, "per_prompt": per_prompt, "outputs": outputs}


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean Post-CE4 Table 3 Paired Attribution Benchmark on L4.")
    parser.add_argument("--out", default="/content/l4_rev5_table3_clean.json")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from llr import Eagle3DraftBackend, Eagle3DraftModel, HFModelBackend, LLRConfig, LLREngine, SamplingConfig, StandardARDecoder
    from llr.benchmarks.datasets import load_benchmark_prompts
    from scripts.run_three_regime_eval import build_code_edit_prompts, format_chat

    target_id = "Qwen/Qwen3-8B"
    draft_id = "Tengyunw/qwen3_8b_eagle3"
    log(f"Loading {target_id} BF16 + {draft_id} FP8 SM89...")
    tok = AutoTokenizer.from_pretrained(target_id)
    model = AutoModelForCausalLM.from_pretrained(target_id, dtype=torch.bfloat16, device_map="cuda").eval()
    target_be = HFModelBackend(
        model, tok, use_cuda_graph=True, use_tree_cuda_graph=True,
        graph_buckets=(16, 32, 48), max_cache_len=1536, use_triton_tree_attn=True,
    )
    target_be.enable_eagle3_aux_capture()

    e3_model = Eagle3DraftModel.from_pretrained(
        draft_id,
        target_embed_weight=model.get_input_embeddings().weight,
        device="cuda", dtype=torch.bfloat16, max_cache_len=1536, share_target_embed=True,
    )
    e3_model.quantize_fp8_sm89(quantize_lm_head=True, quantize_fc=True)
    draft_e3 = Eagle3DraftBackend(e3_model, use_cuda_graph=True, graph_buckets=(1, 4, 8))

    prompts: list[tuple[str, str, list[int]]] = []
    for tid, text in build_code_edit_prompts(16):
        prompts.append((tid, "high_repeat_code_edit", format_chat(tok, text, is_qwen3=True)))
    for bp in load_benchmark_prompts("humaneval", limit=8, prefer_hf=True):
        prompts.append((bp.task_id, "low_repeat_he_mt", format_chat(tok, bp.prompt, is_qwen3=True)))
    for bp in load_benchmark_prompts("mtbench", limit=8, prefer_hf=True):
        prompts.append((bp.task_id, "low_repeat_he_mt", format_chat(tok, bp.prompt, is_qwen3=True)))

    eos_id = tok.eos_token_id
    samp = SamplingConfig(temperature=0.0)

    log("=== Running Clean Post-CE4 Table 3 (N=32, assert graft_attempts==0 on C0/C2/C5/C7) ===")
    ar_r = eval_prompts_detailed("AR_Triton", StandardARDecoder(target_be), prompts, samp, eos_id, args.max_new_tokens)
    ar_outputs = ar_r.pop("outputs")

    cfg_c0 = LLRConfig(
        draft_len=5, draft_branching=2, draft_top_k_tree=2, draft_beam_width=4,
        draft_min_depth=3, draft_max_depth=6, draft_stop_prob=0.05,
        draft_max_nodes=32, max_tree_nodes=48,
        enable_sub=False, enable_ins=False, enable_del=False,
        enable_fast_path=False, enable_tree_overlay=False,
        enable_suffix_tree=False, enable_target_bank=False, enable_adaptive_controller=False,
        sampling=samp,
    )
    cfg_c1b = LLRConfig.recommended(temperature=0.0)
    cfg_c1b.enable_graft_fast_path = False
    cfg_c1 = copy.deepcopy(cfg_c1b)
    cfg_c1.enable_graft_fast_path = True

    cfg_c2 = copy.deepcopy(cfg_c1)
    cfg_c2.enable_sub = False
    cfg_c2.enable_ins = False
    cfg_c2.enable_del = False
    cfg_c2.enable_graft_fast_path = False

    cfg_c3 = copy.deepcopy(cfg_c1)
    cfg_c3.enable_suffix_tree = False
    cfg_c3.enable_suffix_fast_path = False
    cfg_c3.enable_dual_confirmed_suffix_fp = False

    cfg_c4 = copy.deepcopy(cfg_c1)
    cfg_c4.enable_target_bank = False

    cfg_c5 = copy.deepcopy(cfg_c1)
    cfg_c5.enable_sub = False
    cfg_c5.enable_ins = False
    cfg_c5.enable_del = False
    cfg_c5.enable_graft_fast_path = False
    cfg_c5.enable_target_bank = False

    cfg_c6_zd = LLRConfig.zero_draft(temperature=0.0)
    cfg_c7_zd_no_reg = copy.deepcopy(cfg_c6_zd)
    cfg_c7_zd_no_reg.enable_sub = False
    cfg_c7_zd_no_reg.enable_ins = False
    cfg_c7_zd_no_reg.enable_del = False
    cfg_c7_zd_no_reg.enable_graft_fast_path = False

    specs = [
        ("C0_vanilla_e3_tree", draft_e3, cfg_c0, True),
        ("C1_full_llr", draft_e3, cfg_c1, False),
        ("C1b_passive_regraft", draft_e3, cfg_c1b, False),
        ("C2_wo_regrafting", draft_e3, cfg_c2, True),
        ("C3_wo_suffix", draft_e3, cfg_c3, False),
        ("C4_wo_3gram_bank", draft_e3, cfg_c4, False),
        ("C5_suffix_only_rest_style", draft_e3, cfg_c5, True),
        ("C6_zerodraft_full", None, cfg_c6_zd, False),
        ("C7_zerodraft_wo_regrafting", None, cfg_c7_zd_no_reg, True),
    ]

    runs: dict[str, Any] = {"AR": ar_r}
    for name, dr, cfg, zero_gr in specs:
        res = eval_prompts_detailed(
            name, LLREngine(target_be, dr, cfg), prompts, samp, eos_id, args.max_new_tokens,
            assert_zero_graft=zero_gr,
        )
        outs = res.pop("outputs")
        exact = sum(1 for tid, _, _ in prompts if outs[tid] == ar_outputs[tid])
        res["exact_vs_ar"] = exact
        runs[name] = res

    def _pair(a_key: str, b_key: str) -> dict[str, Any]:
        pa = runs[a_key]["per_prompt"]
        pb = runs[b_key]["per_prompt"]
        out_p = {"overall": paired_bootstrap_ci(pa, pb)}
        for sp in ("high_repeat_code_edit", "low_repeat_he_mt"):
            out_p[sp] = paired_bootstrap_ci(
                [x for x in pa if x["split"] == sp],
                [x for x in pb if x["split"] == sp],
            )
        return out_p

    comparisons = {
        "C1_full_vs_C0_tree": _pair("C1_full_llr", "C0_vanilla_e3_tree"),
        "C1_full_vs_C2_wo_regraft": _pair("C1_full_llr", "C2_wo_regrafting"),
        "C1b_passive_vs_C2_wo_regraft": _pair("C1b_passive_regraft", "C2_wo_regrafting"),
        "C1_full_vs_C3_wo_suffix": _pair("C1_full_llr", "C3_wo_suffix"),
        "C1_full_vs_C4_wo_bank": _pair("C1_full_llr", "C4_wo_3gram_bank"),
        "C1_full_vs_C5_suffix_only": _pair("C1_full_llr", "C5_suffix_only_rest_style"),
        "C6_zd_full_vs_C7_zd_wo_regraft": _pair("C6_zerodraft_full", "C7_zerodraft_wo_regrafting"),
    }
    for cname, cdata in comparisons.items():
        log(
            f"  PAIRED {cname:32s}: ALL={cdata['overall']['rel_pct']:+.2f}% "
            f"[{cdata['overall']['rel_pct_ci95_lo']:+.2f}%, {cdata['overall']['rel_pct_ci95_hi']:+.2f}%] | "
            f"CE={cdata['high_repeat_code_edit']['rel_pct']:+.2f}% | "
            f"LowRep={cdata['low_repeat_he_mt']['rel_pct']:+.2f}%"
        )

    payload = {
        "provenance": {
            **_git_info(),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "target_model": target_id,
            "target_revision": _hf_rev(target_id),
            "draft_model": draft_id,
            "draft_revision": _hf_rev(draft_id),
            "max_new_tokens": args.max_new_tokens,
            "zero_graft_asserted_on": ["C0_vanilla_e3_tree", "C2_wo_regrafting", "C5_suffix_only_rest_style", "C7_zerodraft_wo_regrafting"],
            "env": _env_meta(),
        },
        "runs": runs,
        "paired_comparisons": comparisons,
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"CLEAN TABLE 3 COMPLETE -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
