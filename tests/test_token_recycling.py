"""Unit tests for faithful ACL 2025 Token Recycling baseline & head-to-head engine integration."""

from __future__ import annotations

import torch

from llr import (
    CallableModelBackend,
    DraftTree,
    LLRConfig,
    LLREngine,
    SamplingConfig,
    StandardARDecoder,
    TokenRecyclingAdjacencyMatrix,
)


def _make_structured_target(vocab_size: int = 48) -> CallableModelBackend:
    """Deterministic sequence model with repeated multi-token idioms and local branching."""

    def logits_fn(prefix: list[int]) -> torch.Tensor:
        t = torch.full((vocab_size,), -6.0, dtype=torch.float32)
        last = prefix[-1]
        prev = prefix[-2] if len(prefix) >= 2 else -1
        # Repeating 5-token motif: 4 -> 5 -> 6 -> 7 -> 8 -> 4, perturbed periodically by length
        if last == 4:
            nxt = 5 if (len(prefix) % 7 != 0) else 9
        elif last == 5:
            nxt = 6
        elif last == 6:
            nxt = 7
        elif last == 7:
            nxt = 8
        elif last == 8:
            nxt = 4
        elif last == 9:
            nxt = 6  # local substitution (9 instead of 5) then rejoins 6 -> 7 -> 8!
        else:
            nxt = (last * 3 + (prev if prev >= 0 else 1) + 5) % vocab_size
            if nxt < 4:
                nxt = 4
        t[nxt] = 8.0
        t[(nxt + 1) % vocab_size] = 4.0
        t[(nxt + 2) % vocab_size] = 2.0
        t[(nxt + 3) % vocab_size] = 1.0
        return t

    return CallableModelBackend(vocab_size=vocab_size, logits_fn=logits_fn)


def _make_imperfect_draft(vocab_size: int = 48) -> CallableModelBackend:
    """Draft model that always predicts 4->5->6->7->8 (suffering local substitutions when target picks 9)."""

    def logits_fn(prefix: list[int]) -> torch.Tensor:
        t = torch.full((vocab_size,), -6.0, dtype=torch.float32)
        last = prefix[-1]
        cycle = {4: 5, 5: 6, 6: 7, 7: 8, 8: 4, 9: 6}
        nxt = cycle.get(last, 4)
        t[nxt] = 8.0
        t[(nxt + 1) % vocab_size] = 3.0
        return t

    return CallableModelBackend(vocab_size=vocab_size, logits_fn=logits_fn)


def test_adjacency_matrix_updates_all_nodes_and_fills_budget() -> None:
    tr = TokenRecyclingAdjacencyMatrix(top_k=4, max_depth=6)
    tree = DraftTree(root_token=10)
    c1 = tree.add_child(0, 11, lineage="draft")
    c2 = tree.add_child(0, 12, lineage="draft")
    assert c1 is not None and c2 is not None
    c3 = tree.add_child(c1, 13, lineage="draft")
    assert c3 is not None

    logits = torch.full((len(tree), 32), -5.0)
    # Root (tok=10) -> top-4 = [11, 12, 14, 15]
    for rank, tid in enumerate([11, 12, 14, 15]):
        logits[0, tid] = 10.0 - rank
    # Rejected branch node c2 (tok=12) -> top-4 = [20, 21, 22, 23]
    for rank, tid in enumerate([20, 21, 22, 23]):
        logits[c2, tid] = 10.0 - rank
    # Accepted node c1 (tok=11) -> top-4 = [13, 16, 17, 18]
    for rank, tid in enumerate([13, 16, 17, 18]):
        logits[c1, tid] = 10.0 - rank
    # Node c3 (tok=13) -> top-4 = [10, 11, 12, 19]
    for rank, tid in enumerate([10, 11, 12, 19]):
        logits[c3, tid] = 10.0 - rank

    tr.update_from_tree(tree, logits, committed_node_indices=[0, c1])
    # Both accepted (10, 11) and rejected (12, 13) nodes must populate M!
    assert tr.get_row(10) == [11, 12, 14, 15]
    assert tr.get_row(12) == [20, 21, 22, 23]
    assert tr.get_row(13) == [10, 11, 12, 19]

    next_tree = DraftTree(root_token=10)
    added = tr.expand_tree(next_tree, max_tree_nodes=12, max_step_depth=6)
    assert added == 11
    assert len(next_tree) == 12
    assert all(
        p.lineage == "recycle" and p.q_probs is None
        for node in next_tree.nodes
        for p in node.proposals
    )
    # Depth-1 children under root must include rank-0 (11) and rank-1 (12)
    assert 11 in next_tree.nodes[0].children_by_token
    assert 12 in next_tree.nodes[0].children_by_token


def test_engine_greedy_parity_and_zero_graft_for_token_recycling() -> None:
    target = _make_structured_target()
    draft = _make_imperfect_draft()
    prompt = [1, 2, 3, 4]
    samp = SamplingConfig(temperature=0.0)

    ar = StandardARDecoder(target).generate(prompt, max_new_tokens=48, sampling=samp)

    # 1. Pure Token Recycling (Zero-Draft, Suffix OFF, Regraft OFF)
    cfg_tr = LLRConfig(
        draft_len=0,
        draft_max_nodes=0,
        max_tree_nodes=16,
        enable_sub=False,
        enable_ins=False,
        enable_del=False,
        enable_fast_path=False,
        enable_suffix_tree=False,
        enable_target_bank=False,
        enable_token_recycling=True,
        token_recycling_top_k=8,
        bucket_aligned_leaf_stitching=False,
        sampling=samp,
    )
    res_tr = LLREngine(target, None, cfg_tr, mode="llr").generate(prompt, max_new_tokens=48, sampling=samp)
    assert res_tr.generated_ids == ar.generated_ids
    assert res_tr.telemetry.graft_attempts == 0
    assert res_tr.telemetry.salvaged_by_lineage["recycle"] > 0
    assert res_tr.telemetry.mean_accepted_per_pass > 1.5

    # 2. Token Recycling + 3-Way Regraft (Zero-Draft, Suffix OFF)
    cfg_tr_reg = LLRConfig(
        draft_len=0,
        draft_max_nodes=0,
        max_tree_nodes=16,
        enable_sub=True,
        enable_ins=True,
        enable_del=True,
        enable_fast_path=False,
        enable_suffix_tree=False,
        enable_target_bank=False,
        enable_token_recycling=True,
        token_recycling_top_k=8,
        bucket_aligned_leaf_stitching=False,
        sampling=samp,
    )
    res_tr_reg = LLREngine(target, None, cfg_tr_reg, mode="llr").generate(prompt, max_new_tokens=48, sampling=samp)
    assert res_tr_reg.generated_ids == ar.generated_ids

    # 3. 1D Neural Chain + Token Recycling (Suffix OFF, Regraft OFF)
    cfg_1d_tr = LLRConfig(
        draft_len=5,
        draft_branching=1,
        draft_beam_width=1,
        draft_max_nodes=6,
        max_tree_nodes=16,
        enable_sub=False,
        enable_ins=False,
        enable_del=False,
        enable_fast_path=False,
        enable_suffix_tree=False,
        enable_target_bank=False,
        enable_token_recycling=True,
        token_recycling_top_k=8,
        bucket_aligned_leaf_stitching=False,
        sampling=samp,
    )
    res_1d_tr = LLREngine(target, draft, cfg_1d_tr, mode="llr").generate(prompt, max_new_tokens=48, sampling=samp)
    assert res_1d_tr.generated_ids == ar.generated_ids
    assert res_1d_tr.telemetry.graft_attempts == 0


def test_engine_stochastic_token_recycling_is_lossless_and_stable() -> None:
    target = _make_structured_target(vocab_size=24)
    prompt = [1, 2, 3, 4]
    samp = SamplingConfig(temperature=0.8, top_p=0.9)
    cfg_tr = LLRConfig(
        draft_len=0,
        draft_max_nodes=0,
        max_tree_nodes=16,
        enable_sub=True,
        enable_ins=True,
        enable_del=True,
        enable_fast_path=False,
        enable_suffix_tree=False,
        enable_target_bank=False,
        enable_token_recycling=True,
        token_recycling_top_k=8,
        bucket_aligned_leaf_stitching=False,
        sampling=samp,
    )
    res = LLREngine(target, None, cfg_tr, mode="llr").generate(
        prompt, max_new_tokens=24, sampling=samp, seed=123
    )
    assert len(res.generated_ids) == 24
    assert all(0 <= t < 24 for t in res.generated_ids)
