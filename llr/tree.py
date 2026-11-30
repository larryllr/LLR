"""Tree data structures and 4D causal tree-attention mask builder."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import torch

Lineage = Literal["ins", "sub", "del", "suffix", "bank", "recycle", "draft"]


@dataclass
class ProposalSpec:
    """A single candidate verification proposal attached to a parent node's child edge.

    Attributes:
        child_idx: Index of the target child node in ``DraftTree.nodes``.
        lineage: Branch origin (``"ins"``, ``"sub"``, ``"del"``, or ``"draft"``).
        q_probs: Exact 1D proposal distribution over vocabulary (dense Tensor or
            ``SparseMappedProbs``), or ``None`` for a deterministic point mass ``delta_{child_token}``.
    """

    child_idx: int
    lineage: Lineage
    q_probs: Any = None


@dataclass
class DraftNode:
    """Single node inside a topological verification tree."""

    idx: int
    token_id: int
    parent_idx: int  # -1 for root (idx == 0)
    depth: int       # 0 for root
    proposals: list[ProposalSpec] = field(default_factory=list)
    children_by_token: dict[int, int] = field(default_factory=dict)


class DraftTree:
    """Prefix-merged verification trie in topological order (root at index 0)."""

    def __init__(self, root_token: int) -> None:
        self.nodes: list[DraftNode] = [
            DraftNode(idx=0, token_id=int(root_token), parent_idx=-1, depth=0)
        ]
        # Unconditional virtual-slot counter: deterministic nodes consume physical slots;
        # stochastic proposals (q_probs is not None) always reserve 1 virtual slot even on
        # token collision so proposal survival & downstream budgets never condition on the
        # realized random draw (strict filtration exactness for T > 0).
        self._virtual_nodes: int = 1
        # Exact chronological insertion log ``(parent_idx, ProposalSpec)`` so stochastic
        # tree overlays replay proposals in generation order (Theorem 1 filtration invariance).
        self.proposal_order: list[tuple[int, ProposalSpec]] = []

    def __len__(self) -> int:
        return len(self.nodes)

    @property
    def virtual_nodes(self) -> int:
        return self._virtual_nodes

    @property
    def root_token(self) -> int:
        return self.nodes[0].token_id

    def add_child(
        self,
        parent_idx: int,
        token_id: int,
        lineage: Lineage,
        q_probs: Any = None,
        max_nodes: int | None = None,
    ) -> int | None:
        """Merge or insert ``token_id`` under ``parent_idx`` and attach ``ProposalSpec``.

        For stochastic proposals (``q_probs is not None``), ``max_nodes`` is enforced
        unconditionally via ``_virtual_nodes`` *before* inspecting ``token_id``, and
        ``_virtual_nodes`` is incremented regardless of token collision. This guarantees
        that neither proposal survival nor subsequent budget availability depends on the
        realized stochastic token value (Theorem 1 filtration invariance).
        """
        parent = self.nodes[parent_idx]
        token_id = int(token_id)

        if q_probs is not None:
            if max_nodes is not None and self._virtual_nodes >= max_nodes:
                return None
            if token_id in parent.children_by_token:
                child_idx = parent.children_by_token[token_id]
            else:
                if max_nodes is not None and len(self.nodes) >= max_nodes:
                    return None
                child_idx = len(self.nodes)
                child = DraftNode(
                    idx=child_idx,
                    token_id=token_id,
                    parent_idx=parent_idx,
                    depth=parent.depth + 1,
                )
                self.nodes.append(child)
                parent.children_by_token[token_id] = child_idx
            self._virtual_nodes = max(self._virtual_nodes + 1, len(self.nodes))
            prop = ProposalSpec(child_idx=child_idx, lineage=lineage, q_probs=q_probs)
            parent.proposals.append(prop)
            self.proposal_order.append((parent_idx, prop))
            return child_idx

        if token_id in parent.children_by_token:
            child_idx = parent.children_by_token[token_id]
        else:
            if max_nodes is not None and (len(self.nodes) >= max_nodes or self._virtual_nodes >= max_nodes):
                return None
            child_idx = len(self.nodes)
            child = DraftNode(
                idx=child_idx,
                token_id=token_id,
                parent_idx=parent_idx,
                depth=parent.depth + 1,
            )
            self.nodes.append(child)
            parent.children_by_token[token_id] = child_idx
            self._virtual_nodes = max(self._virtual_nodes, len(self.nodes))

        prop = ProposalSpec(child_idx=child_idx, lineage=lineage, q_probs=None)
        parent.proposals.append(prop)
        self.proposal_order.append((parent_idx, prop))
        return child_idx

    def token_ids_tensor(self, device: torch.device | str = "cpu") -> torch.Tensor:
        """Return ``(1, N)`` int64 tensor of node token IDs."""
        ids = [n.token_id for n in self.nodes]
        return torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)

    def position_ids_tensor(self, kv_len: int, device: torch.device | str = "cpu") -> torch.Tensor:
        """Return ``(1, N)`` int64 tensor of RoPE positions ``kv_len + depth``."""
        pos = [kv_len + n.depth for n in self.nodes]
        return torch.tensor(pos, dtype=torch.long, device=device).unsqueeze(0)

    def ancestor_mask(self, device: torch.device | str = "cpu") -> torch.Tensor:
        """Return ``(N, N)`` boolean ancestor mask where ``mask[i, j]`` iff ``j`` is ancestor of ``i``."""
        n = len(self.nodes)
        # Build small (N, N) bool table on CPU first to avoid N per-node CUDA kernel launches.
        rows: list[list[bool]] = [[False] * n for _ in range(n)]
        rows[0][0] = True
        for i in range(1, n):
            p = self.nodes[i].parent_idx
            row = rows[p].copy()
            row[i] = True
            rows[i] = row
        return torch.tensor(rows, dtype=torch.bool, device=device)

    def build_attention_mask(
        self,
        kv_len: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """Build 4D additive causal tree-attention mask of shape ``(1, 1, N, kv_len + N)``.

        Attendable entries are ``0.0`` and masked entries are ``torch.finfo(dtype).min``.
        """
        n = len(self.nodes)
        tree_bool = self.ancestor_mask(device=device)
        neg_inf = torch.finfo(dtype).min
        mask = torch.zeros((1, 1, n, kv_len + n), dtype=dtype, device=device)
        mask[:, :, :, kv_len:].masked_fill_(~tree_bool.unsqueeze(0).unsqueeze(0), neg_inf)
        return mask

    def lineages_present(self) -> set[Lineage]:
        present: set[Lineage] = set()
        for node in self.nodes:
            for p in node.proposals:
                present.add(p.lineage)
        return present
