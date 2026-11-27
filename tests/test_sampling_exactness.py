"""Statistical exactness tests (chi-square & TVD) for LLR stochastic sampling."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.stats import chisquare

from llr.config import LLRConfig, SamplingConfig
from llr.graft import ThreeWayGraftTrie
from llr.sampling import (
    compute_entropy,
    logits_to_probs,
    sample_from_probs,
    sequential_rejection_step,
)
from llr.spine import CounterfactualSpine, CounterfactualSpineExtractor, CounterfactualStep
from llr.tree import DraftTree
from llr.verifier import TreeVerifier


def _assert_chi2_match(counts: np.ndarray, expected_probs: np.ndarray, alpha: float = 0.001) -> None:
    """Assert empirical sample counts match ``expected_probs`` via Pearson chi-square test."""
    # Filter tiny bins (<5 expected counts) into a tail bin if any
    n = counts.sum()
    expected = expected_probs * n
    mask = expected >= 5.0
    if not mask.all():
        obs_main = counts[mask]
        exp_main = expected[mask]
        obs_tail = counts[~mask].sum()
        exp_tail = expected[~mask].sum()
        if exp_tail >= 5.0:
            obs_final = np.append(obs_main, obs_tail)
            exp_final = np.append(exp_main, exp_tail)
        else:
            obs_final = obs_main
            exp_final = exp_main * (obs_main.sum() / exp_main.sum())
    else:
        obs_final = counts
        exp_final = expected

    stat, p_val = chisquare(f_obs=obs_final, f_exp=exp_final)
    assert p_val > alpha, f"Chi-square mismatch: stat={stat:.3f}, p={p_val:.6g}, obs={obs_final}, exp={exp_final}"


def test_logits_to_probs_filters_and_entropy() -> None:
    logits = torch.tensor([3.0, 2.0, 1.0, 0.0, -2.0], dtype=torch.float32)

    greedy = logits_to_probs(logits, SamplingConfig(temperature=0.0))
    assert torch.equal(greedy, torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0]))

    topk = logits_to_probs(logits, SamplingConfig(temperature=1.0, top_k=2))
    assert topk[2:].sum().item() == 0.0
    assert abs(topk.sum().item() - 1.0) < 1e-6

    topp = logits_to_probs(logits, SamplingConfig(temperature=1.0, top_p=0.7))
    assert topp[0].item() > 0.6
    assert abs(topp.sum().item() - 1.0) < 1e-6

    minp = logits_to_probs(logits, SamplingConfig(temperature=1.0, min_p=0.5))
    assert minp[2:].sum().item() == 0.0
    assert abs(minp.sum().item() - 1.0) < 1e-6

    # Entropy with -inf masked logits must never return NaN
    masked = torch.tensor([2.0, float("-inf"), 0.5, float("-inf")])
    ent = compute_entropy(masked, temperature=1.0)
    assert np.isfinite(ent) and ent > 0.0


def test_sequential_multi_proposal_exactness_chi2() -> None:
    """Verify exact target distribution preservation across 4 chained proposals + collisions."""
    rng = torch.Generator().manual_seed(12345)
    p_target = torch.tensor([0.32, 0.28, 0.18, 0.12, 0.07, 0.03], dtype=torch.float32)

    # Proposal 1: deterministic delta on token 4 (like Insertion)
    # Proposal 2: counterfactual distribution q2
    q2 = torch.tensor([0.10, 0.40, 0.25, 0.10, 0.05, 0.10], dtype=torch.float32)
    # Proposal 3: another independent distribution q3 (e.g. draft)
    q3 = torch.tensor([0.45, 0.15, 0.10, 0.20, 0.05, 0.05], dtype=torch.float32)

    n_samples = 40000
    counts = np.zeros(len(p_target), dtype=np.int64)

    for _ in range(n_samples):
        p_res = p_target.clone()
        # Step 1: deterministic token 4 (delta)
        acc, p_res = sequential_rejection_step(p_res, 4, None, generator=rng)
        if acc:
            counts[4] += 1
            continue

        # Step 2: x2 ~ q2
        x2 = sample_from_probs(q2, generator=rng)
        acc, p_res = sequential_rejection_step(p_res, x2, q2, generator=rng)
        if acc:
            counts[x2] += 1
            continue

        # Step 3: x3 ~ q3
        x3 = sample_from_probs(q3, generator=rng)
        acc, p_res = sequential_rejection_step(p_res, x3, q3, generator=rng)
        if acc:
            counts[x3] += 1
            continue

        # Residual fallback
        counts[sample_from_probs(p_res, generator=rng)] += 1

    _assert_chi2_match(counts, p_target.numpy(), alpha=0.001)


def test_three_way_graft_tree_verifier_exact_distribution_chi2() -> None:
    """Test TreeVerifier + ThreeWayGraftTrie + CounterfactualSpineExtractor exactness at T>0.

    Simulates the adversarial counterexample where p(v | x*) = 0.70, p_cf(A) != p_cf(B),
    plus Deletion trigger w_1 == x* and overlapping regular draft branches.
    """
    rng = torch.Generator().manual_seed(2026)
    V = 6
    sampling = SamplingConfig(temperature=1.0)
    cfg = LLRConfig(
        enable_sub=True,
        enable_ins=True,
        enable_del=True,
        use_cf_probs_sampling=True,
        sampling=sampling,
    )

    root_tok = 0  # x*
    rej_tok = 1   # v != x*

    # Adversarial target logits at root x*: high mass on v (1), skewed on A (2) vs B (3)
    target_probs_root = torch.tensor([0.08, 0.62, 0.14, 0.01, 0.10, 0.05], dtype=torch.float32)
    target_logits_root = torch.log(target_probs_root + 1e-12)

    # Counterfactual logits under rejected node v and its child
    cf_probs_1 = torch.tensor([0.25, 0.00, 0.35, 0.35, 0.03, 0.02], dtype=torch.float32)
    cf_probs_2 = torch.tensor([0.10, 0.10, 0.50, 0.10, 0.15, 0.05], dtype=torch.float32)
    draft_probs_1 = torch.tensor([0.20, 0.10, 0.25, 0.25, 0.15, 0.05], dtype=torch.float32)
    reg_draft_probs = torch.tensor([0.15, 0.20, 0.25, 0.10, 0.20, 0.10], dtype=torch.float32)

    n_trials = 30000
    first_emitted_counts = np.zeros(V, dtype=np.int64)

    for _ in range(n_trials):
        # Build step-t rejected subtree rooted at v (node 0=u, node 1=v, node 2=d1~draft_probs_1)
        prev_tree = DraftTree(root_token=4)
        v_idx = prev_tree.add_child(0, rej_tok, lineage="draft", q_probs=draft_probs_1)
        d1 = sample_from_probs(draft_probs_1, generator=rng)
        prev_tree.add_child(v_idx, d1, lineage="draft", q_probs=draft_probs_1)

        prev_logits = torch.zeros((len(prev_tree), V), dtype=torch.float32)
        prev_logits[v_idx] = torch.log(cf_probs_1 + 1e-12)
        prev_logits[2] = torch.log(cf_probs_2 + 1e-12)

        spine = CounterfactualSpineExtractor.extract(
            tree=prev_tree,
            target_logits=prev_logits,
            last_accepted_idx=0,
            accepted_token=root_tok,
            rejected_child_indices=[v_idx],
            rejected_child_lineages=["draft"],
            sampling=sampling,
            max_spine_len=4,
            use_cf_probs_sampling=True,
            generator=rng,
        )

        # Build independent regular draft tree at x*
        reg_tree = DraftTree(root_token=root_tok)
        rd1 = sample_from_probs(reg_draft_probs, generator=rng)
        reg_tree.add_child(0, rd1, lineage="draft", q_probs=reg_draft_probs)

        merged = ThreeWayGraftTrie.build(
            root_token=root_tok,
            spine=spine,
            regular_draft_tree=reg_tree,
            config=cfg,
            is_greedy=False,
        )

        merged_logits = torch.zeros((len(merged), V), dtype=torch.float32)
        merged_logits[0] = target_logits_root

        res = TreeVerifier.verify(merged, merged_logits, sampling=sampling, generator=rng)
        first_emitted_counts[res.emitted_tokens[0]] += 1

    _assert_chi2_match(first_emitted_counts, target_probs_root.numpy(), alpha=0.001)
