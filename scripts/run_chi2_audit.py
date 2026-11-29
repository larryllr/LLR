"""Reproducible 30,000-trial statistical losslessness audit (Appendix Table 7 + Counterexamples).

Usage:
    python scripts/run_chi2_audit.py [--trials 5000] [--seed 20261129] [--max-nodes 6]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from scipy.stats import chisquare

from llr.config import LLRConfig, SamplingConfig
from llr.graft import ThreeWayGraftTrie
from llr.sampling import sample_from_probs
from llr.spine import CounterfactualSpineExtractor
from llr.tree import DraftTree
from llr.verifier import TreeVerifier
from tests.test_sampling_exactness import run_six_regime_chi2_audit


def run_counterexamples(n_trials: int = 10_000, seed: int = 20261129) -> dict[str, object]:
    """Run exact verification of both saturated-budget counterexamples."""
    sampling = SamplingConfig(temperature=1.0)
    out: dict[str, object] = {}

    # Counterexample 1: budget=2 (and control budget=3), P=(0.25, 0.75), p_cf=(0.5, 0.5)
    ce1: dict[str, object] = {}
    target_probs = torch.tensor([0.25, 0.75], dtype=torch.float32)
    target_logits = torch.log(target_probs)
    cf_probs = torch.tensor([0.5, 0.5], dtype=torch.float32)
    cf_logits = torch.log(cf_probs)
    for max_nodes in (2, 3):
        rng = torch.Generator().manual_seed(seed)
        cfg = LLRConfig(
            max_tree_nodes=max_nodes,
            enable_sub=True,
            enable_ins=True,
            enable_del=False,
            use_cf_probs_sampling=True,
            sampling=sampling,
        )
        counts = np.zeros(2, dtype=np.int64)
        for _ in range(n_trials):
            prev_tree = DraftTree(root_token=1)
            v_idx = prev_tree.add_child(0, 0, lineage="draft", q_probs=cf_probs)
            assert v_idx == 1
            prev_logits = torch.zeros((2, 2), dtype=torch.float32)
            prev_logits[v_idx] = cf_logits
            spine = CounterfactualSpineExtractor.extract(
                tree=prev_tree,
                target_logits=prev_logits,
                last_accepted_idx=0,
                accepted_token=1,
                rejected_child_indices=[v_idx],
                rejected_child_lineages=["draft"],
                sampling=sampling,
                max_spine_len=4,
                use_cf_probs_sampling=True,
                generator=rng,
            )
            merged = ThreeWayGraftTrie.build(
                root_token=1, spine=spine, regular_draft_tree=None, config=cfg, is_greedy=False
            )
            merged_logits = torch.zeros((len(merged), 2), dtype=torch.float32)
            merged_logits[0] = target_logits
            res = TreeVerifier.verify(merged, merged_logits, sampling=sampling, generator=rng)
            counts[res.emitted_tokens[0]] += 1
        exp = np.asarray(target_probs.numpy(), dtype=np.float64)
        exp = (exp / exp.sum()) * float(n_trials)
        stat, pval = chisquare(counts, exp)
        ce1[f"budget_{max_nodes}"] = {
            "observed": [int(x) for x in counts.tolist()],
            "expected": [round(float(x), 1) for x in exp.tolist()],
            "chi2": round(float(stat), 4),
            "p_value": round(float(pval), 4),
        }
    out["counterexample_1_budget2_ins_sub"] = ce1

    # Counterexample 2: budget=16 filled by 15-tok suffix chain (and control budget=32), P=(1/3,1/3,1/3)
    ce2: dict[str, object] = {}
    t3 = torch.tensor([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=torch.float32)
    t3_logits = torch.log(t3)
    q3 = torch.tensor([0.5, 0.5, 0.0], dtype=torch.float32)
    suffix_chain = [0] + [2] * 14
    for max_nodes in (16, 32):
        rng = torch.Generator().manual_seed(seed)
        cfg = LLRConfig(
            max_tree_nodes=max_nodes,
            enable_sub=False,
            enable_ins=False,
            enable_del=False,
            enable_suffix_tree=True,
            sampling=sampling,
        )
        counts = np.zeros(3, dtype=np.int64)
        for _ in range(n_trials):
            reg = DraftTree(root_token=2)
            reg.add_child(0, sample_from_probs(q3, generator=rng), lineage="draft", q_probs=q3)
            merged = ThreeWayGraftTrie.build(
                root_token=2,
                spine=None,
                regular_draft_tree=reg,
                config=cfg,
                is_greedy=False,
                suffix_chains=[suffix_chain],
                prioritize_draft_slots=False,
            )
            merged_logits = torch.zeros((len(merged), 3), dtype=torch.float32)
            merged_logits[0] = t3_logits
            res = TreeVerifier.verify(merged, merged_logits, sampling=sampling, generator=rng)
            counts[res.emitted_tokens[0]] += 1
        exp = np.asarray(t3.numpy(), dtype=np.float64)
        exp = (exp / exp.sum()) * float(n_trials)
        stat, pval = chisquare(counts, exp)
        ce2[f"budget_{max_nodes}"] = {
            "observed": [int(x) for x in counts.tolist()],
            "expected": [round(float(x), 1) for x in exp.tolist()],
            "chi2": round(float(stat), 4),
            "p_value": round(float(pval), 4),
        }
    out["counterexample_2_budget16_suffix_full"] = ce2
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--max-nodes", type=int, default=6)
    ap.add_argument("--out", type=str, default=str(ROOT / "outputs_l4_paper" / "appendix_chi2_repro.json"))
    args = ap.parse_args()

    ce = run_counterexamples(n_trials=10_000, seed=args.seed)
    rows = run_six_regime_chi2_audit(n_trials=args.trials, seed=args.seed, max_tree_nodes=args.max_nodes)
    payload = {
        "seed": args.seed,
        "max_tree_nodes": args.max_nodes,
        "counterexamples": ce,
        "six_regimes": rows,
    }
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
