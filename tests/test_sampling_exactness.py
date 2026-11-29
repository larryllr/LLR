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
from llr.tree_dp import HardwareDPTreeOptimizer, HardwareLatencyProfile
from llr.verifier import TreeVerifier


def _target_first_reference_verify(
    tree: DraftTree,
    target_logits: torch.Tensor,
    sampling: SamplingConfig,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Trivially exact Target-First reference tree verifier (samples p directly, follows child)."""
    emitted: list[int] = []
    curr_idx = 0
    while True:
        p = logits_to_probs(target_logits[curr_idx], sampling)
        tok = sample_from_probs(p, generator=generator)
        emitted.append(tok)
        nxt = tree.nodes[curr_idx].children_by_token.get(tok)
        if nxt is None:
            return emitted
        curr_idx = nxt


def _assert_chi2_match(counts: np.ndarray, expected_probs: np.ndarray, alpha: float = 0.001) -> None:
    """Assert empirical sample counts match ``expected_probs`` via Pearson chi-square test."""
    # Filter tiny bins (<5 expected counts) into a tail bin if any
    n = float(counts.sum())
    probs64 = np.asarray(expected_probs, dtype=np.float64)
    probs64 = probs64 / probs64.sum()
    expected = probs64 * n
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
            exp_final = exp_main
    else:
        obs_final = counts
        exp_final = expected

    exp_final = exp_final * (float(obs_final.sum()) / float(exp_final.sum()))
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


def test_gpt_counterexample_1_budget2_ins_sub_exact() -> None:
    """Counterexample 1: budget=2 with rejected a=0, accepted b=1, p_cf=(0.5,0.5), P=(0.25,0.75).

    Prior buggy build overlaid SUB before INS and dropped INS(a) iff W=b, biasing P(a) -> 1/8.
    With Phase-1 Deterministic Overlay + unconditional virtual-slot reservation, P(a) == 1/4
    exactly for both max_nodes=2 and control max_nodes=3.
    """
    sampling = SamplingConfig(temperature=1.0)
    target_probs = torch.tensor([0.25, 0.75], dtype=torch.float32)
    target_logits = torch.log(target_probs)
    cf_probs = torch.tensor([0.5, 0.5], dtype=torch.float32)
    cf_logits = torch.log(cf_probs)

    for max_nodes in (2, 3):
        rng = torch.Generator().manual_seed(20261129)
        cfg = LLRConfig(
            max_tree_nodes=max_nodes,
            enable_sub=True,
            enable_ins=True,
            enable_del=False,
            use_cf_probs_sampling=True,
            sampling=sampling,
        )
        counts = np.zeros(2, dtype=np.int64)
        n_trials = 10_000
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
                root_token=1,
                spine=spine,
                regular_draft_tree=None,
                config=cfg,
                is_greedy=False,
            )
            merged_logits = torch.zeros((len(merged), 2), dtype=torch.float32)
            merged_logits[0] = target_logits
            res = TreeVerifier.verify(merged, merged_logits, sampling=sampling, generator=rng)
            counts[res.emitted_tokens[0]] += 1

        _assert_chi2_match(counts, target_probs.numpy(), alpha=0.01)


def test_gpt_counterexample_2_budget16_suffix_full_exact() -> None:
    """Counterexample 2: budget=16 filled by a 15-token suffix chain starting at A=0.

    Target P=(1/3,1/3,1/3), stochastic draft q=(1/2,1/2,0). Prior buggy add_child attached
    colliding proposal A when len(tree)==max_nodes while dropping B, biasing P -> (1/3,1/6,1/2).
    With unconditional virtual-slot checks, both max_nodes=16 and control max_nodes=32 match
    (1/3, 1/3, 1/3) exactly.
    """
    sampling = SamplingConfig(temperature=1.0)
    target_probs = torch.tensor([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=torch.float32)
    target_logits = torch.log(target_probs)
    draft_q = torch.tensor([0.5, 0.5, 0.0], dtype=torch.float32)
    suffix_chain = [0] + [2] * 14  # root + 15 suffix nodes == 16 nodes total

    for max_nodes in (16, 32):
        rng = torch.Generator().manual_seed(20261129)
        cfg = LLRConfig(
            max_tree_nodes=max_nodes,
            enable_sub=False,
            enable_ins=False,
            enable_del=False,
            enable_suffix_tree=True,
            sampling=sampling,
        )
        counts = np.zeros(3, dtype=np.int64)
        n_trials = 10_000
        for _ in range(n_trials):
            reg = DraftTree(root_token=2)
            d_tok = sample_from_probs(draft_q, generator=rng)
            reg.add_child(0, d_tok, lineage="draft", q_probs=draft_q)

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
            merged_logits[0] = target_logits
            res = TreeVerifier.verify(merged, merged_logits, sampling=sampling, generator=rng)
            counts[res.emitted_tokens[0]] += 1

        _assert_chi2_match(counts, target_probs.numpy(), alpha=0.01)


def test_multi_step_tight_budget_sub_ins_del_draft_dp_exact() -> None:
    """Multi-step joint (y1, y2) exactness under tight saturated budgets with ALL sources + DP.

    Tests random spine length (1 vs 2 vs 3 depending on w1/w2 matching prev_tree), duplicate
    collisions across suffix+bank+ins+sub+del+draft, both prioritize_draft_slots settings,
    and HardwareDPTreeOptimizer(is_greedy=False) against exact analytical P(y1, y2) and the
    Target-First reference verifier.
    """
    V = 3
    sampling = SamplingConfig(temperature=1.0)
    # Exact 2-step target transition probabilities:
    # Step 1 at root=1: P(y1)
    p1 = torch.tensor([0.35, 0.25, 0.40], dtype=torch.float32)
    # Step 2 conditioned on y1 in {0, 1, 2}: P(y2 | y1)
    p2_table = torch.tensor(
        [
            [0.20, 0.55, 0.25],  # after y1 = 0 (also the INS rejected token v=0!)
            [0.45, 0.15, 0.40],  # after y1 = 1 (root_token -> triggers DEL!)
            [0.30, 0.30, 0.40],  # after y1 = 2
        ],
        dtype=torch.float32,
    )
    expected_joint = (p1.unsqueeze(1) * p2_table).reshape(-1).numpy()

    # Adversarial counterfactual distributions where w1=1 (root) or w1=0 (matches prev child)
    # produce different spine lengths (1, 2, or 3)!
    cf_p1 = torch.tensor([0.45, 0.45, 0.10], dtype=torch.float32)
    cf_p2 = torch.tensor([0.50, 0.30, 0.20], dtype=torch.float32)
    cf_p3 = torch.tensor([0.20, 0.50, 0.30], dtype=torch.float32)
    draft_q1 = torch.tensor([0.40, 0.35, 0.25], dtype=torch.float32)
    draft_q2 = torch.tensor([0.25, 0.50, 0.25], dtype=torch.float32)

    dp_opt = HardwareDPTreeOptimizer(HardwareLatencyProfile(bucket_ms={4: 10.0, 8: 25.0}))

    for max_nodes, prio_draft in ((6, False), (12, True)):
        rng = torch.Generator().manual_seed(777 + max_nodes)
        ref_rng = torch.Generator().manual_seed(999 + max_nodes)
        cfg = LLRConfig(
            max_tree_nodes=max_nodes,
            enable_sub=True,
            enable_ins=True,
            enable_del=True,
            enable_suffix_tree=True,
            enable_target_bank=True,
            use_cf_probs_sampling=True,
            sampling=sampling,
        )
        counts = np.zeros(V * V, dtype=np.int64)
        ref_counts = np.zeros(V * V, dtype=np.int64)
        entered: dict[str, int] = {"suffix": 0, "bank": 0, "ins": 0, "sub": 0, "del": 0, "draft": 0}
        truncated_trials = 0
        n_trials = 12_000

        for _ in range(n_trials):
            # Previous rejected tree under v=0 has child 1 (so w1==1 gives len>=2 AND DEL!)
            # and grandchild 0 (so w2==0 gives len==3 -> random spine length 1, 2, or 3!)
            prev_tree = DraftTree(root_token=2)
            v_idx = prev_tree.add_child(0, 0, lineage="draft", q_probs=draft_q1)
            c1 = prev_tree.add_child(v_idx, 1, lineage="draft", q_probs=draft_q1)
            c2 = prev_tree.add_child(c1, 0, lineage="draft", q_probs=draft_q2)
            assert v_idx is not None and c1 is not None and c2 is not None
            prev_logits = torch.zeros((len(prev_tree), V), dtype=torch.float32)
            prev_logits[v_idx] = torch.log(cf_p1)
            prev_logits[c1] = torch.log(cf_p2)
            prev_logits[c2] = torch.log(cf_p3)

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
            reg = DraftTree(root_token=1)
            d1 = sample_from_probs(draft_q1, generator=rng)
            n1 = reg.add_child(0, d1, lineage="draft", q_probs=draft_q1)
            assert n1 is not None
            d2 = sample_from_probs(draft_q2, generator=rng)
            reg.add_child(n1, d2, lineage="draft", q_probs=draft_q2)

            merged = ThreeWayGraftTrie.build(
                root_token=1,
                spine=spine,
                regular_draft_tree=reg,
                config=cfg,
                is_greedy=False,
                suffix_chains=[[2]],
                bank_chains=[[1]],
                prioritize_draft_slots=prio_draft,
            )
            if merged.virtual_nodes >= max_nodes:
                truncated_trials += 1
            for lin in merged.lineages_present():
                entered[lin] += 1
            merged, _ = dp_opt.optimize_tree(merged, tau_ema=2.0, is_greedy=False)

            # Build exact node-wise target logits consistent with (p1, p2_table)
            merged_logits = torch.zeros((len(merged), V), dtype=torch.float32)
            merged_logits[0] = torch.log(p1)
            for nd in merged.nodes[1:]:
                if nd.depth == 1:
                    merged_logits[nd.idx] = torch.log(p2_table[nd.token_id])
                else:
                    merged_logits[nd.idx] = torch.log(p2_table[0])

            res = TreeVerifier.verify(merged, merged_logits, sampling=sampling, generator=rng)
            y1 = res.emitted_tokens[0]
            if len(res.emitted_tokens) >= 2:
                y2 = res.emitted_tokens[1]
            else:
                y2 = sample_from_probs(p2_table[y1], generator=rng)
            counts[y1 * V + y2] += 1

            # Also verify against Target-First reference on the exact same tree
            ref_toks = _target_first_reference_verify(merged, merged_logits, sampling, generator=ref_rng)
            ry1 = ref_toks[0]
            ry2 = ref_toks[1] if len(ref_toks) >= 2 else sample_from_probs(p2_table[ry1], generator=ref_rng)
            ref_counts[ry1 * V + ry2] += 1

        # Guarantee every enabled branch actually entered the final verified tree!
        assert entered["suffix"] > 0 and entered["bank"] > 0
        assert entered["ins"] > 0 and entered["sub"] > 0
        if max_nodes >= 12:
            assert entered["del"] > 0 and entered["draft"] > 0
        else:
            assert truncated_trials > 0 and entered["sub"] > 0
        _assert_chi2_match(counts, expected_joint, alpha=0.005)
        _assert_chi2_match(ref_counts, expected_joint, alpha=0.005)


def test_gpt_multiround_end_to_end_exact() -> None:
    """Multi-round end-to-end LLREngine.generate vs StandardARDecoder.generate (cross-round CE3).

    Reproduces the exact 4-token, 3-round zero_draft counterexample (both exact -inf logits and
    finite -20 logits with top_p=0.99) where reusing an already-exposed W from Round 1 in Round 2's
    INS/SUB collision previously biased token 4 to (1/3, 1/6, 1/2). Verifies exact (1/3, 1/3, 1/3)
    with positive cross-round graft reuse AND matches an end-to-end Target-First reference verifier.
    """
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
    expected = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)

    for finite_logits in (False, True):
        def target_logits(prefix: list[int], _fin: bool = finite_logits) -> torch.Tensor:
            lg = lookup.get(tuple(prefix), only_b)
            return lg.clamp_min(-20.0) if _fin else lg

        target = CallableModelBackend(vocab_size=4, logits_fn=target_logits)
        cfg = LLRConfig.zero_draft(
            temperature=1.0, max_tree_nodes=16, top_p=0.99 if finite_logits else 1.0
        )
        corpus = CorpusSuffixIndex()
        corpus.add_sequence([a, a, d, a])
        llr = LLREngine(target, draft=None, config=cfg, mode="llr")
        ar = StandardARDecoder(target)

        counts_llr = np.zeros(4, dtype=np.int64)
        counts_ar = np.zeros(4, dtype=np.int64)
        graft_attempts_tot = 0
        sub_salv_tot = 0
        ins_salv_tot = 0
        n_trials = 6000
        for run in range(n_trials):
            res = llr.generate([a, a], max_new_tokens=5, sampling=cfg.sampling, seed=20261129 + run, corpus_index=corpus)
            assert res.generated_ids[:3] == [d, b, c]
            counts_llr[res.generated_ids[3]] += 1
            graft_attempts_tot += res.telemetry.graft_attempts
            sub_salv_tot += res.telemetry.salvaged_by_lineage.get("sub", 0)
            ins_salv_tot += res.telemetry.salvaged_by_lineage.get("ins", 0)

            res_ar = ar.generate([a, a], max_new_tokens=5, sampling=cfg.sampling, seed=20261129 + run)
            assert res_ar.generated_ids[:3] == [d, b, c]
            counts_ar[res_ar.generated_ids[3]] += 1

        assert counts_llr[d] == 0 and counts_ar[d] == 0
        assert graft_attempts_tot > n_trials  # multi-round grafting genuinely executed
        assert ins_salv_tot > 0 and sub_salv_tot > 0  # both INS and SUB actually accepted
        _assert_chi2_match(counts_llr[:3], expected, alpha=0.01)
        _assert_chi2_match(counts_ar[:3], expected, alpha=0.01)


def run_six_regime_chi2_audit(
    n_trials: int = 5000,
    seed: int = 20261129,
    max_tree_nodes: int = 10,
) -> list[dict[str, object]]:
    """Run the reproducible 6-regime x N-trial full-pipeline chi-square audit (Appendix Table 8).

    Tracks exact per-source entry & acceptance counts so every proposal source (suffix, bank,
    ins, sub, del, draft) is provably exercised inside the verified trees.
    """
    V = 10
    base_target_logits = torch.tensor(
        [0.6, 1.5, 1.2, 0.9, 1.9, 1.3, 0.3, 0.0, -0.3, -0.6], dtype=torch.float32
    )
    cf_logits_1 = torch.tensor(
        [2.0, 0.8, 0.5, 0.4, 0.6, 0.3, 0.1, -0.1, -0.3, -0.5], dtype=torch.float32
    )
    cf_logits_2 = torch.tensor(
        [0.3, 0.4, 0.5, 0.4, 2.0, 0.6, 0.2, 0.0, -0.2, -0.4], dtype=torch.float32
    )
    draft_logits = torch.tensor(
        [0.4, 0.9, 0.6, 0.7, 0.8, 1.8, 0.2, 0.0, -0.2, -0.5], dtype=torch.float32
    )
    regimes: list[tuple[str, SamplingConfig]] = [
        ("T=0.6 (unfiltered)", SamplingConfig(temperature=0.6)),
        ("T=0.7 + min_p=0.05", SamplingConfig(temperature=0.7, min_p=0.05)),
        ("T=0.8 + top_p=0.90", SamplingConfig(temperature=0.8, top_p=0.90)),
        ("T=0.9 + top_p=0.85", SamplingConfig(temperature=0.9, top_p=0.85)),
        ("T=1.0 + top_k=6", SamplingConfig(temperature=1.0, top_k=6)),
        ("T=1.0 (full vocab)", SamplingConfig(temperature=1.0)),
    ]

    dp_opt = HardwareDPTreeOptimizer(HardwareLatencyProfile(bucket_ms={4: 10.0, 8: 25.0}))
    rows: list[dict[str, object]] = []
    for r_idx, (label, sampling) in enumerate(regimes):
        rng = torch.Generator().manual_seed(seed + r_idx * 1009)
        expected_probs = logits_to_probs(base_target_logits, sampling).numpy()
        draft_q = logits_to_probs(draft_logits, sampling)
        cfg = LLRConfig(
            max_tree_nodes=max_tree_nodes,
            enable_sub=True,
            enable_ins=True,
            enable_del=True,
            enable_suffix_tree=True,
            enable_target_bank=True,
            use_cf_probs_sampling=True,
            sampling=sampling,
        )
        counts = np.zeros(V, dtype=np.int64)
        entered = {"suffix": 0, "bank": 0, "ins": 0, "sub": 0, "del": 0, "draft": 0}
        accepted_by_lin = {"suffix": 0, "bank": 0, "ins": 0, "sub": 0, "del": 0, "draft": 0}
        for _ in range(n_trials):
            prev_tree = DraftTree(root_token=4)
            v_idx = prev_tree.add_child(0, 1, lineage="draft", q_probs=draft_q)
            assert v_idx is not None
            prev_tree.add_child(v_idx, 0, lineage="draft", q_probs=draft_q)
            prev_logits = torch.zeros((len(prev_tree), V), dtype=torch.float32)
            prev_logits[v_idx] = cf_logits_1
            prev_logits[2] = cf_logits_2

            spine = CounterfactualSpineExtractor.extract(
                tree=prev_tree,
                target_logits=prev_logits,
                last_accepted_idx=0,
                accepted_token=0,
                rejected_child_indices=[v_idx],
                rejected_child_lineages=["draft"],
                sampling=sampling,
                max_spine_len=4,
                use_cf_probs_sampling=True,
                generator=rng,
            )
            reg = DraftTree(root_token=0)
            d1 = sample_from_probs(draft_q, generator=rng)
            reg.add_child(0, d1, lineage="draft", q_probs=draft_q)

            merged = ThreeWayGraftTrie.build(
                root_token=0,
                spine=spine,
                regular_draft_tree=reg,
                config=cfg,
                is_greedy=False,
                suffix_chains=[[2]],
                bank_chains=[[3]],
                prioritize_draft_slots=True,
            )
            for lin in merged.lineages_present():
                entered[lin] += 1
            merged, _ = dp_opt.optimize_tree(merged, tau_ema=2.0, is_greedy=False)
            merged_logits = torch.zeros((len(merged), V), dtype=torch.float32)
            merged_logits[0] = base_target_logits
            res = TreeVerifier.verify(merged, merged_logits, sampling=sampling, generator=rng)
            counts[res.emitted_tokens[0]] += 1
            if res.accepted_lineages:
                accepted_by_lin[res.accepted_lineages[0]] += 1

        exp_probs64 = np.asarray(expected_probs, dtype=np.float64)
        exp_probs64 = exp_probs64 / exp_probs64.sum()
        exp_counts = exp_probs64 * float(n_trials)
        active_mask = exp_probs64 > 0.0
        obs_active = counts[active_mask]
        exp_active = exp_counts[active_mask]
        # Merge tiny bins (<5 expected) if any
        mask5 = exp_active >= 5.0
        if not mask5.all():
            obs_final = np.append(obs_active[mask5], obs_active[~mask5].sum())
            exp_final = np.append(exp_active[mask5], exp_active[~mask5].sum())
        else:
            obs_final = obs_active
            exp_final = exp_active
        exp_final = exp_final * (float(obs_final.sum()) / float(exp_final.sum()))
        stat, p_val = chisquare(f_obs=obs_final, f_exp=exp_final)
        emp_probs = counts / float(n_trials)
        tvd = float(0.5 * np.abs(emp_probs - exp_probs64).sum())
        rows.append(
            {
                "regime": label,
                "n_trials": n_trials,
                "df": int(len(obs_final) - 1),
                "chi2": float(stat),
                "p_value": float(p_val),
                "tvd": tvd,
                "observed": [int(x) for x in obs_final.tolist()],
                "expected": [round(float(x), 1) for x in exp_final.tolist()],
                "entered_by_lineage": entered,
                "accepted_by_lineage": accepted_by_lin,
            }
        )
    return rows


def test_six_regime_full_pipeline_chi2_audit() -> None:
    """Verify all 6 sampling regimes x 5,000 trials (30,000 total) with ALL 6 sources active."""
    rows = run_six_regime_chi2_audit(n_trials=5000, seed=20261129, max_tree_nodes=10)
    assert len(rows) == 6
    for row in rows:
        ent = row["entered_by_lineage"]
        acc = row["accepted_by_lineage"]
        assert isinstance(ent, dict) and isinstance(acc, dict)
        for lin in ("suffix", "bank", "ins", "sub", "del", "draft"):
            assert int(ent[lin]) > 0, f"Lineage {lin} never entered tree in {row['regime']}: {ent}"
            assert int(acc[lin]) > 0, f"Lineage {lin} never accepted in {row['regime']}: {acc}"
        assert float(row["p_value"]) > 0.01, f"Regime {row['regime']} failed: {row}"
        assert float(row["tvd"]) < 0.035, f"Regime {row['regime']} high TVD: {row}"


def test_gpt_beam_overlay_chronological_exact() -> None:
    """End-to-end LLREngine.generate regression for best-first draft + competing suffix (CE4).

    When a competing deterministic suffix leaves tight residual budget, replaying regular
    draft proposals in exact chronological generation order (``DraftTree.proposal_order``)
    guarantees that admitting S's first child never depends on whether S's second draw is
    high- or low-probability (previously biased when BFS merged R's later child ahead of S).
    """
    from llr import CallableModelBackend, CorpusSuffixIndex, LLREngine

    rare, strong, high, low_first, low_second, suffix, p1, p2, root, eos = range(10)
    prompt = [p1, p2]

    def log_probs(masses: dict[int, float]) -> torch.Tensor:
        probs = torch.zeros(10, dtype=torch.float32)
        for tid, m in masses.items():
            probs[tid] = m
        return probs.log()

    target_table = {
        tuple(prompt): log_probs({root: 1.0}),
        (*prompt, root): log_probs({strong: 1.0}),
        (*prompt, root, strong): log_probs({high: 0.5, low_first: 0.25, low_second: 0.25}),
    }
    draft_table = {
        (*prompt, root): log_probs({rare: 0.03, strong: 0.97}),
        (*prompt, root, strong): log_probs({high: 0.56, low_first: 0.22, low_second: 0.22}),
    }
    default = log_probs({eos: 1.0})

    class _RecTarget(CallableModelBackend):
        def forward_tree(self, tree, cache, kv_len):  # type: ignore[override]
            if kv_len == len(prompt):
                self.verified_children_s = [
                    tree.nodes[p.child_idx].token_id
                    for nd in tree.nodes
                    if nd.depth == 1 and nd.token_id == strong
                    for p in nd.proposals
                ]
            return super().forward_tree(tree, cache, kv_len)

    class _RecLLR(LLREngine):
        def _draft_parallel_beam_tree(self, **kwargs):  # type: ignore[override]
            tree, hist = super()._draft_parallel_beam_tree(**kwargs)
            if len(kwargs["committed_prefix"]) == len(prompt):
                self.root_order = [tree.nodes[p.child_idx].token_id for p in tree.nodes[0].proposals]
                self.draft_children_s = [
                    tree.nodes[p.child_idx].token_id
                    for nd in tree.nodes
                    if nd.depth == 1 and nd.token_id == strong
                    for p in nd.proposals
                ]
            return tree, hist

    target = _RecTarget(10, lambda pref: target_table.get(tuple(pref), default))
    draft = CallableModelBackend(10, lambda pref: draft_table.get(tuple(pref), default))
    cfg = LLRConfig.recommended(
        temperature=1.0, max_tree_nodes=16, draft_max_nodes=16, draft_beam_width=3
    )
    cfg.draft_max_depth = 3
    cfg.enable_adaptive_controller = False
    cfg.enable_target_bank = False
    cfg.enable_suffix_fast_path = False
    cfg.suffix_max_continuation = 12
    corpus = CorpusSuffixIndex()
    corpus.add_sequence([*prompt, root] + [suffix] * 12)
    engine = _RecLLR(target, draft, config=cfg)

    rs_checked = 0
    counts = np.zeros(3, dtype=np.int64)
    for seed in range(2500):
        res = engine.generate(prompt, max_new_tokens=20, eos_token_id=eos, seed=seed, corpus_index=corpus)
        assert res.generated_ids[:2] == [root, strong]
        tok3 = res.generated_ids[2]
        assert tok3 in (high, low_first, low_second)
        counts[tok3 - high] += 1
        if engine.root_order == [rare, strong] and len(engine.draft_children_s) == 2:
            rs_checked += 1
            # First sampled child under S must ALWAYS be retained regardless of 2nd child!
            assert target.verified_children_s == [engine.draft_children_s[0]]

    assert rs_checked >= 20
    _assert_chi2_match(counts, np.array([0.5, 0.25, 0.25], dtype=np.float64), alpha=0.005)
