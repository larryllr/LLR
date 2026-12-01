"""Same-engine Token Recycling (Luo et al., ACL 2025) re-implementation inside LLREngine.

Re-implements the online adjacency-matrix top-k recycling mechanism from:
    X. Luo, W. Wang, F. Wei, et al., "Turning Trash into Treasure: Accelerating
    Inference of Large Language Models with Token Recycling", ACL 2025.

Implementation note vs. upstream Luo et al.:
- Upstream Token Recycling uses a fixed static tree template paired with a
  GPU-resident adjacency tensor.
- To compare algorithms under identical GPU target forward kernels and fixed
  verification budgets inside LLREngine, this same-engine re-implementation
  stores the exact ``|V| x k`` adjacency map in a sparse Python dict and expands
  candidate nodes via a dynamic Zipfian priority-BFS heap up to ``B_max``.

Design guarantees for controlled head-to-head ablations:
- Adjacency map ``M[tok] -> top_k`` (default ``k = 8``) updated from **all**
  target verification tree nodes (both verified and rejected nodes), plus the
  initial prompt prefill logits.
- Dynamic Zipfian priority-BFS tree construction matching Token Recycling's
  tapered geometry (wide depth-1 coverage, deep rank-0 chains) while skipping
  unpopulated entries and duplicates so 100% of ``B_max`` is utilized without
  strawman slot waste.
- Strictly causal (depends solely on past target forward passes), deterministic
  point-mass proposals (``q_probs=None``), and lossless whenever per-prefix
  target logits match.
"""

from __future__ import annotations

import heapq
import math

import torch

from .tree import DraftTree


class TokenRecyclingAdjacencyMatrix:
    """Sparse exact representation of Token Recycling's ``|V| x k`` adjacency matrix."""

    def __init__(self, top_k: int = 8, max_depth: int = 10) -> None:
        self.top_k = max(1, int(top_k))
        self.max_depth = max(1, int(max_depth))
        # Sparse exact map: token_id -> ordered list of top_k target next-token IDs.
        # Semantics are identical to a dense (|V|, top_k) matrix initialized to -1.
        self._adj: dict[int, list[int]] = {}
        # Precomputed Zipfian rank edge costs reproducing Token Recycling's tapered
        # static BFS tree (wide at depth 1, progressively deeper along rank-0 spines).
        self._rank_costs: tuple[float, ...] = tuple(
            0.55 + math.log(1.0 + 2.0 * r) for r in range(self.top_k)
        )

    def clear(self) -> None:
        self._adj.clear()

    def __len__(self) -> int:
        return len(self._adj)

    def get_row(self, token_id: int) -> list[int] | None:
        return self._adj.get(int(token_id))

    def update_from_logits(self, token_id: int, logits_1d: torch.Tensor) -> None:
        """Populate ``M[token_id]`` with top-k target token IDs from a 1D logit vector."""
        k = min(self.top_k, int(logits_1d.shape[-1]))
        if k <= 0:
            return
        top_ids = torch.topk(logits_1d, k=k, dim=-1).indices.tolist()
        self._adj[int(token_id)] = [int(t) for t in top_ids]

    def update_from_tree(
        self,
        tree: DraftTree,
        target_logits: torch.Tensor,
        *,
        committed_node_indices: list[int] | None = None,
        precomputed_top_ids: list[list[int]] | None = None,
    ) -> None:
        """Update adjacency matrix ``M`` from ALL verified and rejected tree nodes.

        Nodes are applied in topological order; if ``committed_node_indices`` is
        provided, committed nodes are refreshed last so the verified path's
        freshest target predictions are never overwritten by a stale rejected
        sibling sharing the same token ID.
        """
        n = min(len(tree.nodes), int(target_logits.shape[0]))
        if n <= 0:
            return

        if precomputed_top_ids is not None and len(precomputed_top_ids) >= n:
            rows = precomputed_top_ids
        else:
            k = min(self.top_k, int(target_logits.shape[-1]))
            if k <= 0:
                return
            rows = torch.topk(target_logits[:n], k=k, dim=-1).indices.tolist()

        adj = self._adj
        k_cap = self.top_k
        nodes = tree.nodes
        for i in range(n):
            row = rows[i]
            adj[nodes[i].token_id] = [int(t) for t in row[:k_cap]]

        if committed_node_indices:
            for idx in committed_node_indices:
                if 0 <= idx < n:
                    row = rows[idx]
                    adj[nodes[idx].token_id] = [int(t) for t in row[:k_cap]]

    def expand_tree(
        self,
        tree: DraftTree,
        max_tree_nodes: int,
        max_step_depth: int,
        *,
        seed_existing_nodes: bool = True,
    ) -> int:
        """Expand ``tree`` up to ``max_tree_nodes`` using priority-BFS over ``M``.

        Returns the number of newly inserted ``lineage="recycle"`` nodes.
        """
        if (
            not self._adj
            or max_step_depth <= 0
            or len(tree) >= max_tree_nodes
            or tree.virtual_nodes >= max_tree_nodes
        ):
            return 0

        eff_max_depth = min(self.max_depth, int(max_step_depth))
        adj = self._adj
        rank_costs = self._rank_costs

        # Heap entries: (priority_cost, depth, tie_breaker, parent_idx, token_id)
        heap: list[tuple[float, int, int, int, int]] = []
        seq_id = 0

        def _push_children(parent_idx: int, base_cost: float) -> None:
            nonlocal seq_id
            parent = tree.nodes[parent_idx]
            if parent.depth >= eff_max_depth:
                return
            cand_row = adj.get(parent.token_id)
            if not cand_row:
                return
            existing = parent.children_by_token
            for rank, tok in enumerate(cand_row):
                if tok in existing:
                    continue
                edge_cost = rank_costs[rank] if rank < len(rank_costs) else (0.55 + math.log(1.0 + 2.0 * rank))
                heapq.heappush(
                    heap,
                    (base_cost + edge_cost, parent.depth + 1, seq_id, parent_idx, tok),
                )
                seq_id += 1

        # Always seed from root (cost 0.0). When composing with Suffix or a 1D neural
        # chain, also seed existing nodes at mild depth discount so Token Recycling
        # both branches near the root AND extends existing chain leaves.
        if seed_existing_nodes and len(tree.nodes) > 1:
            for node in tree.nodes:
                if node.depth < eff_max_depth:
                    _push_children(node.idx, 0.25 * float(node.depth))
        else:
            _push_children(0, 0.0)

        added = 0
        while heap and len(tree) < max_tree_nodes and tree.virtual_nodes < max_tree_nodes:
            cost, _depth, _tid, parent_idx, tok = heapq.heappop(heap)
            parent = tree.nodes[parent_idx]
            if tok in parent.children_by_token:
                continue
            child_idx = tree.add_child(
                parent_idx,
                tok,
                lineage="recycle",
                q_probs=None,
                max_nodes=max_tree_nodes,
            )
            if child_idx is None:
                break
            added += 1
            if tree.nodes[child_idx].depth < eff_max_depth:
                _push_children(child_idx, cost)

        return added
