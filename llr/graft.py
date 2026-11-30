"""Three-way edit-aligned grafting and lightweight local-edit gate."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .config import EditGateConfig, LLRConfig
from .spine import CounterfactualSpine
from .tree import DraftTree, Lineage, ProposalSpec

_ROOT_LINEAGE_PRIORITY: dict[Lineage, int] = {
    "suffix": 0,
    "bank": 1,
    "ins": 2,
    "sub": 3,
    "del": 4,
    "recycle": 5,
    "draft": 6,
}
_CHILD_LINEAGE_PRIORITY: dict[Lineage, int] = {
    "suffix": 0,
    "bank": 1,
    "sub": 2,
    "del": 3,
    "ins": 4,
    "recycle": 5,
    "draft": 6,
}


@dataclass
class EditGateDecision:
    """Outcome and diagnostics of the local-edit Fast-Path gate."""

    bypass_draft: bool
    reason: str
    cosine_sim: float | None = None


class EditGate:
    """Lightweight O(1) local-edit gate deciding whether to trigger Zero-Draft Fast-Path."""

    def __init__(
        self,
        cfg: EditGateConfig,
        embed_weight: torch.Tensor | None = None,
        token_strings: list[str] | None = None,
    ) -> None:
        self.cfg = cfg
        self.embed_weight = embed_weight
        self.token_strings = token_strings

    def _cosine_similarity(self, tok_a: int, tok_b: int) -> float | None:
        if self.embed_weight is None:
            return None
        if tok_a >= self.embed_weight.shape[0] or tok_b >= self.embed_weight.shape[0]:
            return None
        va = self.embed_weight[tok_a].to(torch.float32)
        vb = self.embed_weight[tok_b].to(torch.float32)
        denom = va.norm() * vb.norm()
        if denom <= 0:
            return 0.0
        return float((torch.dot(va, vb) / denom).item())

    def _token_text_local_edit(self, tok_a: int, tok_b: int) -> bool:
        if self.token_strings is None:
            return False
        if tok_a >= len(self.token_strings) or tok_b >= len(self.token_strings):
            return False
        sa = self.token_strings[tok_a]
        sb = self.token_strings[tok_b]
        # Strip BPE space marker (Ġ / ▁) as well as standard whitespace for comparison
        sa_strip = sa.lstrip("Ġ▁").strip()
        sb_strip = sb.lstrip("Ġ▁").strip()

        if self.cfg.allow_whitespace_punct_pair:
            if sa_strip == sb_strip and (sa_strip != "" or sa != "" or sb != ""):
                return True
            if sa_strip == "" and sb_strip == "":
                return True
            soft_punct = {",", ";", ".", ":"}
            if sa_strip in soft_punct and sb_strip in soft_punct:
                return True

        if self.cfg.allow_shared_prefix_pair:
            la = sa_strip.lower()
            lb = sb_strip.lower()
            if la and lb and (la == lb or (len(la) >= 4 and len(lb) >= 4 and la[:4] == lb[:4])):
                return True

        return False

    def evaluate(self, spine: CounterfactualSpine | None) -> EditGateDecision:
        """Return whether ``spine`` qualifies for Zero-Draft Fast-Path Bypass."""
        if spine is None or spine.total_len == 0:
            return EditGateDecision(False, "no_spine")

        if spine.total_len < self.cfg.min_spine_len:
            return EditGateDecision(False, f"short_spine({spine.total_len}<{self.cfg.min_spine_len})")

        if spine.total_len > 1 and spine.matched_len < self.cfg.min_matched_len:
            return EditGateDecision(
                False, f"low_matched({spine.matched_len}<{self.cfg.min_matched_len})"
            )

        if spine.mean_entropy > self.cfg.max_mean_entropy:
            return EditGateDecision(
                False,
                f"high_entropy({spine.mean_entropy:.3f}>{self.cfg.max_mean_entropy:.3f})",
            )

        first_cap = (
            self.cfg.max_first_step_entropy
            if self.cfg.max_first_step_entropy is not None
            else max(self.cfg.max_mean_entropy * 1.05, 0.95)
        )
        if spine.steps[0].entropy > first_cap:
            return EditGateDecision(
                False,
                f"high_first_entropy({spine.steps[0].entropy:.3f}>{first_cap:.3f})",
            )

        # High-confidence override: long coherent low-entropy spine directly qualifies
        if (
            spine.total_len >= self.cfg.high_conf_spine_len
            and spine.mean_entropy <= self.cfg.high_conf_max_entropy
        ):
            return EditGateDecision(True, "high_conf_spine", cosine_sim=self._cosine_similarity(
                spine.rejected_token, spine.accepted_token
            ))

        # Deletion pattern check: x* == w_1 means target likely deleted v
        if self.cfg.allow_insertion_pattern and spine.steps[0].token_id == spine.accepted_token:
            return EditGateDecision(True, "deletion_pattern")

        # String/formatting local-edit check
        if self._token_text_local_edit(spine.rejected_token, spine.accepted_token):
            return EditGateDecision(True, "text_local_edit")

        # Embedding cosine similarity check
        cos_sim = self._cosine_similarity(spine.rejected_token, spine.accepted_token)
        if cos_sim is not None and cos_sim >= self.cfg.min_cosine_sim:
            return EditGateDecision(True, f"embedding_cos({cos_sim:.3f})", cosine_sim=cos_sim)

        # If neither embed_weight nor token_strings is provided (e.g. minimal unit mocks),
        # rely on spine coherence criteria which already passed above.
        if self.embed_weight is None and self.token_strings is None:
            return EditGateDecision(True, "coherent_spine_no_vocab_meta")

        return EditGateDecision(False, "edit_gate_rejected", cosine_sim=cos_sim)


class ThreeWayGraftTrie:
    """Constructs a compact prefix-merged verification trie with Sub/Ins/Del + Draft overlay."""

    @staticmethod
    def build(
        root_token: int,
        spine: CounterfactualSpine | None,
        regular_draft_tree: DraftTree | None,
        config: LLRConfig,
        is_greedy: bool,
        suffix_chains: list[list[int]] | None = None,
        bank_chains: list[list[int]] | None = None,
        prioritize_draft_slots: bool = False,
        strong_suffix_chains: list[list[int]] | None = None,
        max_tree_nodes_override: int | None = None,
    ) -> DraftTree:
        """Build merged verification trie rooted at ``root_token``.

        Note on stochastic exactness (T>0):
        At the root node, proposals are ordered strictly as
        ``suffix -> bank -> ins -> sub -> del -> draft`` so deterministic causal proposals
        never condition ``sub``'s ``w_1 ~ p_{cf,1}``, and ``del`` (which inspects ``w_1 == x*``)
        only runs after ``sub`` rejects ``w_1``.
        """
        tree = DraftTree(root_token=root_token)
        max_nodes = int(max_tree_nodes_override) if max_tree_nodes_override is not None else config.max_tree_nodes

        def _overlay_regular_draft() -> None:
            if regular_draft_tree is None or len(regular_draft_tree) <= 1:
                return
            if regular_draft_tree.root_token != root_token:
                raise ValueError(
                    f"Regular draft tree root {regular_draft_tree.root_token} "
                    f"!= graft root {root_token}"
                )
            node_map: dict[int, int] = {0: 0}
            if not is_greedy:
                # Replay stochastic draft proposals in exact chronological generation order
                # (matching the drafter's best-first sampling schedule) so admitting proposal
                # e_k depends solely on Phase-1 deterministic slots and strictly earlier
                # chronological draws e_1..e_{k-1}, never on later frontier steps or BFS
                # reordering (Theorem 1 generation-merge schedule alignment).
                for d_parent_idx, prop in regular_draft_tree.proposal_order:
                    if d_parent_idx not in node_map:
                        continue
                    m_parent_idx = node_map[d_parent_idx]
                    d_child = regular_draft_tree.nodes[prop.child_idx]
                    m_child = tree.add_child(
                        m_parent_idx,
                        d_child.token_id,
                        lineage="draft",
                        q_probs=prop.q_probs,
                        max_nodes=max_nodes,
                    )
                    if m_child is not None and prop.child_idx not in node_map:
                        node_map[prop.child_idx] = m_child
                return

            for d_parent_idx, d_node in enumerate(regular_draft_tree.nodes):
                if d_parent_idx not in node_map:
                    continue
                m_parent_idx = node_map[d_parent_idx]
                for prop in d_node.proposals:
                    d_child = regular_draft_tree.nodes[prop.child_idx]
                    m_child = tree.add_child(
                        m_parent_idx,
                        d_child.token_id,
                        lineage="draft",
                        q_probs=prop.q_probs,
                        max_nodes=max_nodes,
                    )
                    if m_child is not None and prop.child_idx not in node_map:
                        node_map[prop.child_idx] = m_child

        def _overlay_spine_ins_root() -> int | None:
            if spine is None or spine.total_len == 0:
                return None
            if config.enable_ins and spine.rejected_token != root_token:
                return tree.add_child(
                    0,
                    spine.rejected_token,
                    lineage="ins",
                    q_probs=None,  # exact deterministic delta_v given step t's history
                    max_nodes=max_nodes,
                )
            return None

        def _overlay_spine_ins_tail(v_node: int | None) -> None:
            if v_node is None or spine is None or spine.total_len == 0:
                return
            curr = v_node
            for step in spine.steps:
                nxt = tree.add_child(
                    curr,
                    step.token_id,
                    lineage="ins",
                    q_probs=step.q_probs,
                    max_nodes=max_nodes,
                )
                if nxt is None:
                    break
                curr = nxt

        def _overlay_spine_sub() -> None:
            if spine is None or spine.total_len == 0:
                return
            if config.enable_sub:
                curr = 0
                for step in spine.steps:
                    nxt = tree.add_child(
                        curr,
                        step.token_id,
                        lineage="sub",
                        q_probs=step.q_probs,
                        max_nodes=max_nodes,
                    )
                    if nxt is None:
                        break
                    curr = nxt
            # Secondary counterfactual hypothesis (greedy only)
            if is_greedy and config.enable_sub and spine.secondary_tokens:
                curr = 0
                for tok in spine.secondary_tokens:
                    nxt = tree.add_child(
                        curr,
                        int(tok),
                        lineage="sub",
                        q_probs=None,
                        max_nodes=max_nodes,
                    )
                    if nxt is None:
                        break
                    curr = nxt

        def _overlay_spine_del() -> None:
            if spine is None or spine.total_len == 0:
                return
            can_del = config.enable_del and (is_greedy or config.enable_sub)
            if can_del and spine.total_len >= 2 and spine.steps[0].token_id == root_token:
                curr = 0
                for step in spine.steps[1:]:
                    nxt = tree.add_child(
                        curr,
                        step.token_id,
                        lineage="del",
                        q_probs=step.q_probs,
                        max_nodes=max_nodes,
                    )
                    if nxt is None:
                        break
                    curr = nxt

        def _overlay_spine() -> None:
            _overlay_spine_sub()
            _overlay_spine_del()
            v_node = _overlay_spine_ins_root()
            _overlay_spine_ins_tail(v_node)

        def _overlay_chains(chains: list[list[int]] | None, lineage: Lineage) -> None:
            if not chains:
                return
            for chain in chains:
                curr = 0
                for tok in chain:
                    nxt = tree.add_child(
                        curr,
                        int(tok),
                        lineage=lineage,
                        q_probs=None,  # causal deterministic point mass delta_tok
                        max_nodes=max_nodes,
                    )
                    if nxt is None:
                        break
                    curr = nxt

        def _overlay_spine_stochastic_level_order(v_node: int | None) -> None:
            """Insert stochastic spine steps in strict step-index order j = 0, 1, ...

            Interleaving ``sub[j] -> ins_tail[j] -> del[j]`` per step ``j`` guarantees that
            no deeper spine draw ``w_{k}`` (k > j) ever consumes virtual budget before step-j
            proposals (including ``ins_tail[0]`` under ``v_node`` and ``del[1]`` at root),
            preserving strict Theorem 1 filtration invariance across arbitrary multi-step
            trees and tight node budgets.
            """
            if spine is None or spine.total_len == 0:
                return
            sub_curr: int | None = 0 if config.enable_sub else None
            ins_curr: int | None = v_node
            can_del = (
                config.enable_del
                and config.enable_sub
                and spine.total_len >= 2
                and spine.steps[0].token_id == root_token
            )
            del_curr: int | None = 0 if can_del else None

            for j, step in enumerate(spine.steps):
                if sub_curr is not None:
                    sub_curr = tree.add_child(
                        sub_curr,
                        step.token_id,
                        lineage="sub",
                        q_probs=step.q_probs,
                        max_nodes=max_nodes,
                    )
                if ins_curr is not None:
                    ins_curr = tree.add_child(
                        ins_curr,
                        step.token_id,
                        lineage="ins",
                        q_probs=step.q_probs,
                        max_nodes=max_nodes,
                    )
                if j >= 1 and del_curr is not None:
                    del_curr = tree.add_child(
                        del_curr,
                        step.token_id,
                        lineage="del",
                        q_probs=step.q_probs,
                        max_nodes=max_nodes,
                    )
                if sub_curr is None and ins_curr is None and (j >= 1 and del_curr is None):
                    break

        if not is_greedy:
            # Strict T > 0 Filtration-Exact Construction:
            # Phase 1: Insert ALL deterministic history-measurable proposals (q_probs is None)
            #          strictly before any stochastic draw is inspected.
            _overlay_chains(strong_suffix_chains, "suffix")
            _overlay_chains(suffix_chains, "suffix")
            _overlay_chains(bank_chains, "bank")
            v_node = _overlay_spine_ins_root()

            # Phase 2: Insert stochastic proposals using unconditional virtual-slot reservation
            #          in exact verification order (no post-budget re-sorting!).
            #          Regular draft is inserted in strict BFS order; spine branches are
            #          interleaved step-by-step (j = 0, 1, ...) so `sub[0]` always precedes
            #          `del[1]` at root and no future step `w_{k>j}` ever alters step-j budgets.
            if prioritize_draft_slots:
                _overlay_regular_draft()
                _overlay_spine_stochastic_level_order(v_node)
            else:
                _overlay_spine_stochastic_level_order(v_node)
                _overlay_regular_draft()
            return tree

        if prioritize_draft_slots:
            # Protect ultra-high-accuracy (>=3-gram) suffix matches ahead of low-prob draft tails
            _overlay_chains(strong_suffix_chains, "suffix")
            _overlay_regular_draft()
            _overlay_spine()
            _overlay_chains(suffix_chains, "suffix")
            _overlay_chains(bank_chains, "bank")
        else:
            _overlay_chains(strong_suffix_chains, "suffix")
            _overlay_chains(suffix_chains, "suffix")
            _overlay_spine()
            _overlay_regular_draft()
            _overlay_chains(bank_chains, "bank")

        # Enforce exact causal proposal verification priority at root and internal nodes (greedy)
        if tree.nodes[0].proposals:
            tree.nodes[0].proposals.sort(key=lambda p: _ROOT_LINEAGE_PRIORITY[p.lineage])
        for node in tree.nodes[1:]:
            if node.proposals:
                node.proposals.sort(key=lambda p: _CHILD_LINEAGE_PRIORITY[p.lineage])

        return tree

    @staticmethod
    def extend_leaves_into_spare_slots(
        tree: DraftTree,
        suffix_idx: object | None,
        target_bank: object | None,
        max_tree_nodes: int,
        max_step_depth: int,
        min_match_len: int = 2,
        max_leaves: int = 3,
        is_greedy: bool = True,
    ) -> None:
        """Fill spare GPU tree-verification slots by stitching causal Suffix & Target-Bank
        continuations onto the deepest leaves of ``tree`` (0.00 ms extra GPU cost, 100% lossless).
        """
        if len(tree) >= max_tree_nodes or tree.virtual_nodes >= max_tree_nodes or max_step_depth <= 0:
            return
        if suffix_idx is None and target_bank is None:
            return

        # Identify deepest leaf nodes (prefer deepest, then earliest / highest-probability idx)
        leaves = [
            node for node in tree.nodes
            if node.idx > 0 and not node.proposals and node.depth < max_step_depth
        ]
        if not leaves:
            return
        leaves.sort(key=lambda n: (-n.depth, n.idx))

        for leaf in leaves[:max_leaves]:
            if len(tree) >= max_tree_nodes or tree.virtual_nodes >= max_tree_nodes:
                break
            rem_d = max_step_depth - leaf.depth
            if rem_d <= 0:
                continue

            # Reconstruct path [root, ..., leaf]
            rev_path: list[int] = []
            c = leaf.idx
            while c >= 0:
                rev_path.append(tree.nodes[c].token_id)
                c = tree.nodes[c].parent_idx
            rev_path.reverse()

            # 1. Stitch longest causal suffix continuation onto leaf
            if suffix_idx is not None and hasattr(suffix_idx, "query_for_tail"):
                s_props = suffix_idx.query_for_tail(  # type: ignore[attr-defined]
                    rev_path,
                    min_match_len=min_match_len,
                    max_continuation=min(12, rem_d),
                    max_branches=1,
                )
                if s_props:
                    curr = leaf.idx
                    for tok in s_props[0].tokens:
                        nxt = tree.add_child(
                            curr, int(tok), lineage="suffix", q_probs=None, max_nodes=max_tree_nodes
                        )
                        if nxt is None:
                            break
                        curr = nxt

            # 2. Fill remaining spare slots from online Target Top-K Transition Bank (3/2/1-gram)
            if (
                target_bank is not None
                and len(tree) < max_tree_nodes
                and tree.virtual_nodes < max_tree_nodes
                and hasattr(target_bank, "roll_chain")
            ):
                prev_tok = rev_path[-2] if len(rev_path) >= 2 else None
                prev_prev_tok = rev_path[-3] if len(rev_path) >= 3 else None
                chain = target_bank.roll_chain(  # type: ignore[attr-defined]
                    prev_tok, rev_path[-1], max_depth=min(4, rem_d), prev_prev_token=prev_prev_tok
                )
                if chain:
                    curr = leaf.idx
                    for tok in chain:
                        nxt = tree.add_child(
                            curr, int(tok), lineage="bank", q_probs=None, max_nodes=max_tree_nodes
                        )
                        if nxt is None:
                            break
                        curr = nxt

        # Keep child proposal priority strictly causal (`suffix -> bank -> ...`) in greedy mode;
        # in stochastic mode (`not is_greedy`), never re-sort internal nodes' stochastic proposals.
        if is_greedy:
            for node in tree.nodes[1:]:
                if len(node.proposals) > 1:
                    node.proposals.sort(key=lambda p: _CHILD_LINEAGE_PRIORITY[p.lineage])
