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

    # Counterexample 3: End-to-end 3-round cross-turn LLREngine.generate vs StandardARDecoder
    from llr import CallableModelBackend, CorpusSuffixIndex, LLREngine, StandardARDecoder

    a, b, c, d = range(4)
    only_b = torch.tensor([0.0, 1.0, 0.0, 0.0]).log()
    only_c = torch.tensor([0.0, 0.0, 1.0, 0.0]).log()
    only_d = torch.tensor([0.0, 0.0, 0.0, 1.0]).log()
    uniform_ab = torch.tensor([0.5, 0.5, 0.0, 0.0]).log()
    uniform_abc = torch.tensor([1.0, 1.0, 1.0, 0.0]).log()
    lookup = {
        (a, a): only_d,
        (a, a, d): only_b,
        (a, a, d, a): uniform_ab,
        (a, a, d, b): only_c,
        (a, a, d, b, a): uniform_ab,
        (a, a, d, b, b): only_b,
        (a, a, d, b, c): uniform_abc,
    }
    ce3: dict[str, object] = {}
    for mode_name, finite_logits in (("unfiltered", False), ("finite_top_p_099", True)):
        def target_logits_fn(prefix: list[int], _fin: bool = finite_logits) -> torch.Tensor:
            lg = lookup.get(tuple(prefix), only_b)
            return lg.clamp_min(-20.0) if _fin else lg

        target_be = CallableModelBackend(vocab_size=4, logits_fn=target_logits_fn)
        cfg_zd = LLRConfig.zero_draft(
            temperature=1.0, max_tree_nodes=16, top_p=0.99 if finite_logits else 1.0
        )
        corpus = CorpusSuffixIndex()
        corpus.add_sequence([a, a, d, a])
        llr_eng = LLREngine(target_be, draft=None, config=cfg_zd, mode="llr")
        ar_dec = StandardARDecoder(target_be)
        c_llr = np.zeros(4, dtype=np.int64)
        c_ar = np.zeros(4, dtype=np.int64)
        graft_attempts_tot = 0
        sub_salv_tot = 0
        ins_salv_tot = 0
        for run in range(n_trials):
            r_l = llr_eng.generate([a, a], max_new_tokens=5, sampling=cfg_zd.sampling, seed=seed + run, corpus_index=corpus)
            assert r_l.generated_ids[:3] == [d, b, c]
            c_llr[r_l.generated_ids[3]] += 1
            graft_attempts_tot += r_l.telemetry.graft_attempts
            sub_salv_tot += r_l.telemetry.salvaged_by_lineage.get("sub", 0)
            ins_salv_tot += r_l.telemetry.salvaged_by_lineage.get("ins", 0)
            r_a = ar_dec.generate([a, a], max_new_tokens=5, sampling=cfg_zd.sampling, seed=seed + run)
            c_ar[r_a.generated_ids[3]] += 1
        exp3 = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64) * float(n_trials)
        stat_l, p_l = chisquare(c_llr[:3], exp3)
        stat_a, p_a = chisquare(c_ar[:3], exp3)
        ce3[mode_name] = {
            "llr_observed": [int(x) for x in c_llr.tolist()],
            "ar_observed": [int(x) for x in c_ar.tolist()],
            "expected": [round(float(x), 1) for x in exp3.tolist()] + [0.0],
            "llr_chi2": round(float(stat_l), 4),
            "llr_p_value": round(float(p_l), 4),
            "ar_chi2": round(float(stat_a), 4),
            "ar_p_value": round(float(p_a), 4),
            "graft_attempts": graft_attempts_tot,
            "sub_accepted": sub_salv_tot,
            "ins_accepted": ins_salv_tot,
        }
    out["counterexample_3_multiround_end_to_end"] = ce3

    # Counterexample 4: End-to-end best-first beam draft + competing deterministic suffix (chronological overlay)
    rare, strong, high, low_first, low_second, suffix, p1, p2, root, eos = range(10)
    prompt4 = [p1, p2]

    def _lp4(masses: dict[int, float]) -> torch.Tensor:
        probs = torch.zeros(10, dtype=torch.float32)
        for tid, m in masses.items():
            probs[tid] = m
        return probs.log()

    target_table4 = {
        tuple(prompt4): _lp4({root: 1.0}),
        (*prompt4, root): _lp4({strong: 1.0}),
        (*prompt4, root, strong): _lp4({high: 0.5, low_first: 0.25, low_second: 0.25}),
    }
    draft_table4 = {
        (*prompt4, root): _lp4({rare: 0.03, strong: 0.97}),
        (*prompt4, root, strong): _lp4({high: 0.56, low_first: 0.22, low_second: 0.22}),
    }
    default4 = _lp4({eos: 1.0})

    class _RecTarget4(CallableModelBackend):
        def forward_tree(self, tree, cache, kv_len):  # type: ignore[override]
            if kv_len == len(prompt4):
                self.verified_children_s = [
                    tree.nodes[p.child_idx].token_id
                    for nd in tree.nodes
                    if nd.depth == 1 and nd.token_id == strong
                    for p in nd.proposals
                ]
            return super().forward_tree(tree, cache, kv_len)

    class _RecLLR4(LLREngine):
        def _draft_parallel_beam_tree(self, **kwargs):  # type: ignore[override]
            tree, hist = super()._draft_parallel_beam_tree(**kwargs)
            if len(kwargs["committed_prefix"]) == len(prompt4):
                self.root_order = [tree.nodes[p.child_idx].token_id for p in tree.nodes[0].proposals]
                self.draft_children_s = [
                    tree.nodes[p.child_idx].token_id
                    for nd in tree.nodes
                    if nd.depth == 1 and nd.token_id == strong
                    for p in nd.proposals
                ]
            return tree, hist

    target4 = _RecTarget4(10, lambda pref: target_table4.get(tuple(pref), default4))
    draft4 = CallableModelBackend(10, lambda pref: draft_table4.get(tuple(pref), default4))
    cfg4 = LLRConfig.recommended(
        temperature=1.0, max_tree_nodes=16, draft_max_nodes=16, draft_beam_width=3
    )
    cfg4.draft_max_depth = 3
    cfg4.enable_adaptive_controller = False
    cfg4.enable_target_bank = False
    cfg4.enable_suffix_fast_path = False
    cfg4.suffix_max_continuation = 12
    corpus4 = CorpusSuffixIndex()
    corpus4.add_sequence([*prompt4, root] + [suffix] * 12)
    eng4 = _RecLLR4(target4, draft4, config=cfg4)
    c4 = np.zeros(3, dtype=np.int64)
    rs_events = 0
    admission_drops = 0
    for run in range(n_trials):
        r4 = eng4.generate(prompt4, max_new_tokens=20, eos_token_id=eos, seed=seed + run, corpus_index=corpus4)
        assert r4.generated_ids[:2] == [root, strong]
        c4[r4.generated_ids[2] - high] += 1
        if eng4.root_order == [rare, strong] and len(eng4.draft_children_s) == 2:
            rs_events += 1
            if target4.verified_children_s != [eng4.draft_children_s[0]]:
                admission_drops += 1
    exp4 = np.array([0.5, 0.25, 0.25], dtype=np.float64) * float(n_trials)
    stat4, p4 = chisquare(c4, exp4)
    out["counterexample_4_beam_overlay_chronological"] = {
        "observed": [int(x) for x in c4.tolist()],
        "expected": [round(float(x), 1) for x in exp4.tolist()],
        "chi2": round(float(stat4), 4),
        "p_value": round(float(p4), 4),
        "rs_events": rs_events,
        "admission_drops": admission_drops,
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--max-nodes", type=int, default=10)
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
