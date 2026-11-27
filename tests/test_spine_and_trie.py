"""Unit tests for counterfactual spine extraction, 3-way edit grafting, and attention masks."""

from __future__ import annotations

import torch

from llr.config import EditGateConfig, LLRConfig, SamplingConfig
from llr.graft import EditGate, ThreeWayGraftTrie
from llr.spine import CounterfactualSpineExtractor
from llr.tree import DraftTree
from llr.verifier import TreeVerifier


def test_draft_tree_attention_mask_and_positions() -> None:
    tree = DraftTree(root_token=10)
    n1 = tree.add_child(0, 11, lineage="sub")
    n2 = tree.add_child(n1, 12, lineage="sub")
    n3 = tree.add_child(0, 13, lineage="ins")
    assert (n1, n2, n3) == (1, 2, 3)

    pos = tree.position_ids_tensor(kv_len=5)
    assert pos.tolist() == [[5, 6, 7, 6]]

    mask = tree.build_attention_mask(kv_len=3, dtype=torch.float32)
    assert mask.shape == (1, 1, 4, 7)
    neg = torch.finfo(torch.float32).min
    # All nodes attend to committed KV cache [0, 1, 2]
    assert torch.all(mask[0, 0, :, :3] == 0.0)
    # Node 2 (grandchild of 0 via 1) attends to nodes {0, 1, 2}, NOT node 3
    assert mask[0, 0, 2, 3 + 0].item() == 0.0
    assert mask[0, 0, 2, 3 + 1].item() == 0.0
    assert mask[0, 0, 2, 3 + 2].item() == 0.0
    assert mask[0, 0, 2, 3 + 3].item() == neg
    # Node 3 attends to {0, 3}, NOT {1, 2}
    assert mask[0, 0, 3, 3 + 0].item() == 0.0
    assert mask[0, 0, 3, 3 + 1].item() == neg
    assert mask[0, 0, 3, 3 + 2].item() == neg
    assert mask[0, 0, 3, 3 + 3].item() == 0.0


def test_greedy_counterfactual_spine_with_free_correction_token() -> None:
    V = 10
    prev = DraftTree(root_token=0)
    v = prev.add_child(0, 1, lineage="draft")
    c1 = prev.add_child(v, 2, lineage="draft")
    c2 = prev.add_child(c1, 3, lineage="draft")
    prev.add_child(c2, 9, lineage="draft")  # draft wrong at last token (9 instead of 4)

    logits = torch.full((len(prev), V), -10.0)
    logits[v, 2] = 10.0   # matches c1
    logits[c1, 3] = 10.0  # matches c2
    logits[c2, 4] = 10.0  # corrects 9 -> 4!

    spine = CounterfactualSpineExtractor.extract(
        tree=prev,
        target_logits=logits,
        last_accepted_idx=0,
        accepted_token=5,
        rejected_child_indices=[v],
        rejected_child_lineages=["draft"],
        sampling=SamplingConfig(temperature=0.0),
        max_spine_len=8,
    )
    assert spine is not None
    assert spine.tokens() == [2, 3, 4]
    assert spine.matched_len == 2
    assert spine.total_len == 3
    assert [s.matched_draft for s in spine.steps] == [True, True, False]


def test_three_way_graft_trie_sub_ins_del_merge() -> None:
    V = 10
    # Construct spine where w_1 == x* (triggers Deletion)
    prev = DraftTree(root_token=0)
    v = prev.add_child(0, 7, lineage="draft")
    c1 = prev.add_child(v, 5, lineage="draft")  # w_1 == 5 == x*
    c2 = prev.add_child(c1, 8, lineage="draft")  # w_2 == 8
    logits = torch.full((len(prev), V), -10.0)
    logits[v, 5] = 10.0
    logits[c1, 8] = 10.0
    logits[c2, 9] = 10.0

    spine = CounterfactualSpineExtractor.extract(
        tree=prev,
        target_logits=logits,
        last_accepted_idx=0,
        accepted_token=5,
        rejected_child_indices=[v],
        rejected_child_lineages=["draft"],
        sampling=SamplingConfig(temperature=0.0),
    )
    assert spine is not None
    assert spine.tokens() == [5, 8, 9]

    cfg = LLRConfig()
    trie = ThreeWayGraftTrie.build(
        root_token=5,
        spine=spine,
        regular_draft_tree=None,
        config=cfg,
        is_greedy=True,
    )

    root_children = trie.nodes[0].children_by_token
    # Should have: Sub (5), Del (8), Ins (7)
    assert set(root_children.keys()) == {5, 7, 8}
    # Root proposal order: ins -> sub -> del
    assert [p.lineage for p in trie.nodes[0].proposals] == ["ins", "sub", "del"]

    # Verify greedy acceptance on Deletion branch: 5 -> 8 -> 9
    ver_logits = torch.full((len(trie), V), -10.0)
    ver_logits[0, 8] = 10.0
    n8 = root_children[8]
    ver_logits[n8, 9] = 10.0
    n9 = trie.nodes[n8].children_by_token[9]
    ver_logits[n9, 1] = 10.0  # bonus token 1

    res = TreeVerifier.verify(trie, ver_logits, SamplingConfig(temperature=0.0))
    assert res.accepted_draft_tokens == [8, 9]
    assert res.bonus_token == 1
    assert res.accepted_lineages == ["del", "del"]


def test_edit_gate_decisions() -> None:
    prev = DraftTree(root_token=0)
    v = prev.add_child(0, 1, lineage="draft")
    c1 = prev.add_child(v, 2, lineage="draft")
    c2 = prev.add_child(c1, 3, lineage="draft")
    c3 = prev.add_child(c2, 4, lineage="draft")
    logits = torch.full((len(prev), 10), -10.0)
    logits[v, 2] = 10.0
    logits[c1, 3] = 10.0
    logits[c2, 4] = 10.0
    logits[c3, 5] = 10.0

    spine = CounterfactualSpineExtractor.extract(
        tree=prev,
        target_logits=logits,
        last_accepted_idx=0,
        accepted_token=6,
        rejected_child_indices=[v],
        rejected_child_lineages=["draft"],
        sampling=SamplingConfig(temperature=0.0),
    )

    # Identical embeddings -> high cosine sim -> Fast-Path triggers
    emb = torch.randn((10, 16))
    emb[1] = emb[6].clone()
    gate = EditGate(EditGateConfig(min_spine_len=4, max_mean_entropy=1.0), embed_weight=emb)
    dec = gate.evaluate(spine)
    assert dec.bypass_draft

    # Short spine -> Fast-Path does not trigger
    gate_strict = EditGate(EditGateConfig(min_spine_len=6), embed_weight=emb)
    dec_short = gate_strict.evaluate(spine)
    assert not dec_short.bypass_draft
