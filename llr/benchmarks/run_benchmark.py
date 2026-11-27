"""CLI and programmatic benchmark runner comparing AR, Std-SD, Tree-SD, and LLR."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from ..config import EditGateConfig, LLRConfig, SamplingConfig
from ..engine import (
    DecodeTelemetry,
    LLREngine,
    HFModelBackend,
    ModelBackend,
    StandardARDecoder,
)
from .datasets import BenchmarkPrompt, load_benchmark_prompts


@dataclass
class MethodSummary:
    """Aggregated benchmark metrics across a prompt set for one decoding method."""

    method: str
    dataset: str
    num_prompts: int
    total_tokens: int
    total_wall_time_s: float
    tokens_per_sec: float
    speedup_vs_ar: float
    mean_accepted_per_pass: float
    draft_overhead_pct: float
    graft_hit_rate: float
    salvaged_per_rejection: float
    fast_path_bypasses: int
    fast_path_hits: int
    salvaged_sub: int
    salvaged_ins: int
    salvaged_del: int
    greedy_exact_match_rate: float | None = None


def build_method_configs(
    draft_len: int = 5,
    sampling: SamplingConfig | None = None,
) -> dict[str, tuple[str, LLRConfig]]:
    """Return standard benchmark methods and ablation presets."""
    sampling = sampling or SamplingConfig()
    return {
        "standard_ar": ("ar", LLRConfig(sampling=sampling)),
        "std_sd": (
            "std_sd",
            LLRConfig(draft_len=draft_len, draft_branching=1, sampling=sampling),
        ),
        "tree_sd": (
            "tree_sd",
            LLRConfig(
                draft_len=draft_len,
                draft_branching=2,
                max_tree_nodes=36,
                sampling=sampling,
            ),
        ),
        "llr_sub_only": (
            "llr",
            LLRConfig(
                draft_len=draft_len,
                draft_branching=1,
                enable_sub=True,
                enable_ins=False,
                enable_del=False,
                enable_fast_path=False,
                sampling=sampling,
            ),
        ),
        "llr_no_fastpath": (
            "llr",
            LLRConfig(
                draft_len=draft_len,
                draft_branching=1,
                enable_sub=True,
                enable_ins=True,
                enable_del=True,
                enable_fast_path=False,
                sampling=sampling,
            ),
        ),
        "llr": (
            "llr",
            LLRConfig(
                draft_len=draft_len,
                draft_branching=1,
                enable_sub=True,
                enable_ins=True,
                enable_del=True,
                enable_fast_path=True,
                sampling=sampling,
            ),
        ),
        "llr_tree": (
            "llr",
            LLRConfig(
                draft_len=draft_len,
                draft_branching=2,
                enable_sub=True,
                enable_ins=True,
                enable_del=True,
                enable_fast_path=True,
                sampling=sampling,
            ),
        ),
        "llr_full": (
            "llr",
            LLRConfig(
                draft_len=draft_len,
                draft_beam_width=4,
                draft_max_depth=10,
                draft_min_depth=3,
                draft_stop_prob=0.10,
                draft_max_nodes=28,
                max_tree_nodes=48,
                max_spine_len=12,
                enable_sub=True,
                enable_ins=True,
                enable_del=True,
                enable_fast_path=True,
                enable_suffix_tree=True,
                suffix_fast_path_min_match=5,
                suffix_fast_path_min_cont=4,
                enable_target_bank=True,
                enable_hybrid_half_draft=False,
                edit_gate=EditGateConfig(
                    min_spine_len=4,
                    min_matched_len=3,
                    max_mean_entropy=0.35,
                    high_conf_spine_len=5,
                    high_conf_max_entropy=0.25,
                    min_cosine_sim=0.55,
                ),
                sampling=sampling,
            ),
        ),
    }


def _aggregate_telemetry(
    method_name: str,
    dataset: str,
    tels: list[DecodeTelemetry],
    ar_tok_s: float,
    exact_matches: list[bool] | None = None,
) -> MethodSummary:
    total_tok = sum(t.tokens_generated for t in tels)
    total_wall = sum(t.wall_time_s for t in tels)
    total_target_passes = sum(t.target_forward_passes for t in tels)
    total_draft_time = sum(t.draft_time_s for t in tels)
    total_rej = sum(t.total_rejections for t in tels)
    total_attempts = sum(t.graft_attempts for t in tels)
    total_hits = sum(t.graft_hits for t in tels)
    total_salvaged = sum(t.salvaged_tokens_total for t in tels)
    tok_s = total_tok / max(total_wall, 1e-9)

    return MethodSummary(
        method=method_name,
        dataset=dataset,
        num_prompts=len(tels),
        total_tokens=total_tok,
        total_wall_time_s=round(total_wall, 4),
        tokens_per_sec=round(tok_s, 2),
        speedup_vs_ar=round(tok_s / max(ar_tok_s, 1e-9), 3),
        mean_accepted_per_pass=round(total_tok / max(total_target_passes, 1), 3),
        draft_overhead_pct=round(100.0 * total_draft_time / max(total_wall, 1e-9), 2),
        graft_hit_rate=round(total_hits / max(total_attempts, 1), 3),
        salvaged_per_rejection=round(total_salvaged / max(total_rej, 1), 3),
        fast_path_bypasses=sum(t.fast_path_bypasses for t in tels),
        fast_path_hits=sum(t.fast_path_hits for t in tels),
        salvaged_sub=sum(t.salvaged_by_lineage.get("sub", 0) for t in tels),
        salvaged_ins=sum(t.salvaged_by_lineage.get("ins", 0) for t in tels),
        salvaged_del=sum(t.salvaged_by_lineage.get("del", 0) for t in tels),
        greedy_exact_match_rate=(
            round(sum(1 for m in exact_matches if m) / len(exact_matches), 4)
            if exact_matches
            else None
        ),
    )


def run_benchmark_suite(
    target_backend: ModelBackend,
    draft_backend: ModelBackend,
    tokenizer: Any,
    dataset_name: str = "specbench",
    limit: int = 12,
    max_new_tokens: int = 128,
    draft_len: int = 5,
    sampling: SamplingConfig | None = None,
    methods: list[str] | None = None,
    seed: int = 42,
    warmup_runs: int = 1,
    verify_greedy_lossless: bool = True,
) -> list[MethodSummary]:
    """Run all selected decoding methods over a dataset and return aggregated summaries."""
    sampling = sampling or SamplingConfig(temperature=0.0)
    prompts: list[BenchmarkPrompt] = load_benchmark_prompts(dataset_name, limit=limit)
    method_map = build_method_configs(draft_len=draft_len, sampling=sampling)
    selected = methods or ["standard_ar", "std_sd", "tree_sd", "llr_sub_only", "llr"]

    encoded_prompts: list[list[int]] = []
    for item in prompts:
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            try:
                text = tokenizer.apply_chat_template(
                    [{"role": "user", "content": item.prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                text = tokenizer.apply_chat_template(
                    [{"role": "user", "content": item.prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            ids = tokenizer.encode(text, add_special_tokens=False)
        else:
            ids = tokenizer.encode(item.prompt, add_special_tokens=True)
        encoded_prompts.append(ids)

    eos_id = getattr(tokenizer, "eos_token_id", None)
    sync_timing = target_backend.device.type == "cuda"

    # Optional GPU warmup
    if warmup_runs > 0 and encoded_prompts:
        ar_warm = StandardARDecoder(target_backend)
        for _ in range(warmup_runs):
            ar_warm.generate(encoded_prompts[0], max_new_tokens=16, sampling=sampling, eos_token_id=eos_id)

    ar_refs: list[list[int]] = []
    ar_tok_s = 1.0
    summaries: list[MethodSummary] = []

    for m_name in selected:
        if m_name not in method_map:
            raise ValueError(f"Unknown method: {m_name}")
        engine_mode, cfg = method_map[m_name]
        tels: list[DecodeTelemetry] = []
        matches: list[bool] = []

        if engine_mode == "ar":
            decoder = StandardARDecoder(target_backend)
            for idx, p_ids in enumerate(encoded_prompts):
                res = decoder.generate(
                    p_ids,
                    max_new_tokens=max_new_tokens,
                    sampling=sampling,
                    eos_token_id=eos_id,
                    seed=seed + idx,
                    sync_timing=sync_timing,
                )
                tels.append(res.telemetry)
                ar_refs.append(res.generated_ids)
                matches.append(True)
            ar_tok_s = sum(t.tokens_generated for t in tels) / max(sum(t.wall_time_s for t in tels), 1e-9)
        else:
            engine = LLREngine(target_backend, draft_backend, config=cfg, mode=engine_mode)
            for idx, p_ids in enumerate(encoded_prompts):
                res = engine.generate(
                    p_ids,
                    max_new_tokens=max_new_tokens,
                    sampling=sampling,
                    eos_token_id=eos_id,
                    seed=seed + idx,
                    sync_timing=sync_timing,
                )
                tels.append(res.telemetry)
                if sampling.is_greedy and verify_greedy_lossless and idx < len(ar_refs):
                    is_eq = res.generated_ids == ar_refs[idx]
                    matches.append(is_eq)
                    if not is_eq:
                        raise AssertionError(
                            f"Lossless mismatch on {m_name} prompt #{idx}: "
                            f"got {res.generated_ids[:20]} vs AR {ar_refs[idx][:20]}"
                        )

        summaries.append(
            _aggregate_telemetry(
                method_name=m_name,
                dataset=dataset_name,
                tels=tels,
                ar_tok_s=ar_tok_s,
                exact_matches=matches if (sampling.is_greedy and verify_greedy_lossless and matches) else None,
            )
        )

    return summaries


def format_markdown_table(summaries: list[MethodSummary]) -> str:
    header = (
        "| Method | Dataset | tok/s | Speedup | tau (tok/pass) | Draft OH% | "
        "Graft Hit% | Salvaged/Rej | Sub/Ins/Del | FP Bypass (Hits) | Lossless |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    rows = [header, sep]
    for s in summaries:
        lossless_str = (
            f"{100.0 * s.greedy_exact_match_rate:.1f}%"
            if s.greedy_exact_match_rate is not None
            else "dist-exact"
        )
        rows.append(
            f"| `{s.method}` | {s.dataset} | {s.tokens_per_sec:.2f} | {s.speedup_vs_ar:.2f}x | "
            f"{s.mean_accepted_per_pass:.2f} | {s.draft_overhead_pct:.1f}% | "
            f"{100.0 * s.graft_hit_rate:.1f}% | {s.salvaged_per_rejection:.2f} | "
            f"{s.salvaged_sub}/{s.salvaged_ins}/{s.salvaged_del} | "
            f"{s.fast_path_bypasses} ({s.fast_path_hits}) | {lossless_str} |"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark LLR on HuggingFace causal LMs.")
    parser.add_argument("--target-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--draft-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--dataset", type=str, default="specbench")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--draft-len", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument(
        "--methods",
        type=str,
        nargs="+",
        default=["standard_ar", "std_sd", "tree_sd", "llr_sub_only", "llr"],
    )
    parser.add_argument("--output-json", type=str, default="")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ..model_cache import ensure_model_in_drive

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    torch_dtype = dtype_map[args.dtype]
    device_map = "auto" if torch.cuda.is_available() else None

    target_path, target_local_only = ensure_model_in_drive(args.target_model)
    draft_path, draft_local_only = ensure_model_in_drive(args.draft_model)

    tokenizer = AutoTokenizer.from_pretrained(target_path, local_files_only=target_local_only)
    target_model = AutoModelForCausalLM.from_pretrained(
        target_path,
        torch_dtype=torch_dtype,
        device_map=device_map,
        attn_implementation="sdpa",
        local_files_only=target_local_only,
    )
    draft_model = AutoModelForCausalLM.from_pretrained(
        draft_path,
        torch_dtype=torch_dtype,
        device_map=device_map,
        attn_implementation="sdpa",
        local_files_only=draft_local_only,
    )

    target_backend = HFModelBackend(target_model, tokenizer=tokenizer)
    draft_backend = HFModelBackend(draft_model, tokenizer=tokenizer)
    sampling = SamplingConfig(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k)

    summaries = run_benchmark_suite(
        target_backend=target_backend,
        draft_backend=draft_backend,
        tokenizer=tokenizer,
        dataset_name=args.dataset,
        limit=args.limit,
        max_new_tokens=args.max_new_tokens,
        draft_len=args.draft_len,
        sampling=sampling,
        methods=args.methods,
    )
    print("\n" + format_markdown_table(summaries))

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps([asdict(s) for s in summaries], indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
