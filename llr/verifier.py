"""100% lossless tree verification for greedy (T=0) and stochastic (T>0) decoding."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .config import SamplingConfig
from .sampling import logits_to_probs, sample_from_probs, sequential_rejection_step
from .tree import DraftTree, Lineage


@dataclass
class VerifyResult:
    """Result of verifying a DraftTree against target model logits."""

    committed_node_indices: list[int]
    committed_tokens: list[int]
    accepted_draft_tokens: list[int]
    bonus_token: int
    accepted_lineages: list[Lineage] = field(default_factory=list)
    last_accepted_idx: int = 0
    rejected_child_indices: list[int] = field(default_factory=list)
    rejected_child_lineages: list[Lineage] = field(default_factory=list)

    @property
    def emitted_tokens(self) -> list[int]:
        """All newly generated tokens from this verify step (accepted drafts + bonus)."""
        return self.accepted_draft_tokens + [self.bonus_token]

    @property
    def num_draft_accepted(self) -> int:
        return len(self.accepted_draft_tokens)


class TreeVerifier:
    """Verifies candidate trees with bit-exact greedy or exact counterfactual sampling."""

    @staticmethod
    def verify(
        tree: DraftTree,
        target_logits: torch.Tensor,
        sampling: SamplingConfig,
        generator: torch.Generator | None = None,
        precomputed_argmax: list[int] | None = None,
        probs_cache: dict[int, torch.Tensor] | None = None,
    ) -> VerifyResult:
        """Verify ``tree`` against ``target_logits`` of shape ``(len(tree), V)``."""
        if target_logits.shape[0] != len(tree):
            raise ValueError(
                f"Expected target_logits rows == len(tree) ({len(tree)}), "
                f"got {target_logits.shape[0]}"
            )

        if sampling.is_greedy:
            return TreeVerifier._verify_greedy(tree, target_logits, precomputed_argmax=precomputed_argmax)
        return TreeVerifier._verify_stochastic(
            tree, target_logits, sampling, generator, probs_cache=probs_cache
        )

    @staticmethod
    def _verify_greedy(
        tree: DraftTree,
        target_logits: torch.Tensor,
        precomputed_argmax: list[int] | None = None,
    ) -> VerifyResult:
        committed_nodes = [0]
        committed_tokens = [tree.root_token]
        accepted_draft: list[int] = []
        accepted_lineages: list[Lineage] = []

        # Single batched GPU argmax -> 1 tiny CPU transfer instead of per-depth GPU syncs!
        argmax_ids = (
            precomputed_argmax
            if precomputed_argmax is not None
            else target_logits[: len(tree)].argmax(dim=-1).tolist()
        )

        curr_idx = 0
        while True:
            x_star = int(argmax_ids[curr_idx])
            node = tree.nodes[curr_idx]
            matched_child = node.children_by_token.get(x_star)

            if matched_child is not None:
                # Find first matching proposal lineage for telemetry
                lin: Lineage = "draft"
                for p in node.proposals:
                    if p.child_idx == matched_child:
                        lin = p.lineage
                        break
                committed_nodes.append(matched_child)
                committed_tokens.append(x_star)
                accepted_draft.append(x_star)
                accepted_lineages.append(lin)
                curr_idx = matched_child
            else:
                rejected_indices: list[int] = []
                rejected_lineages: list[Lineage] = []
                seen: set[int] = set()
                for p in node.proposals:
                    if p.child_idx not in seen:
                        seen.add(p.child_idx)
                        rejected_indices.append(p.child_idx)
                        rejected_lineages.append(p.lineage)
                return VerifyResult(
                    committed_node_indices=committed_nodes,
                    committed_tokens=committed_tokens,
                    accepted_draft_tokens=accepted_draft,
                    bonus_token=x_star,
                    accepted_lineages=accepted_lineages,
                    last_accepted_idx=curr_idx,
                    rejected_child_indices=rejected_indices,
                    rejected_child_lineages=rejected_lineages,
                )

    @staticmethod
    def _verify_stochastic(
        tree: DraftTree,
        target_logits: torch.Tensor,
        sampling: SamplingConfig,
        generator: torch.Generator | None,
        probs_cache: dict[int, torch.Tensor] | None = None,
    ) -> VerifyResult:
        committed_nodes = [0]
        committed_tokens = [tree.root_token]
        accepted_draft: list[int] = []
        accepted_lineages: list[Lineage] = []

        curr_idx = 0
        active_lineage: Lineage | None = None

        while True:
            if probs_cache is not None and curr_idx in probs_cache:
                p_res = probs_cache[curr_idx]
            else:
                p_res = logits_to_probs(target_logits[curr_idx], sampling)
                if probs_cache is not None:
                    probs_cache[curr_idx] = p_res
            node = tree.nodes[curr_idx]

            if active_lineage is None:
                allowed = {"suffix", "bank", "ins", "sub", "del", "draft"}
            elif active_lineage in ("draft", "suffix", "bank"):
                allowed = {"suffix", "bank", "draft"}
            else:
                allowed = {"suffix", "bank", active_lineage, "draft"}

            accepted_child: int | None = None
            accepted_lin: Lineage | None = None
            rejected_indices: list[int] = []
            rejected_lineages: list[Lineage] = []
            seen_rejected: set[int] = set()

            for prop in node.proposals:
                if prop.lineage not in allowed:
                    continue
                cand_tok = tree.nodes[prop.child_idx].token_id
                accepted, p_res = sequential_rejection_step(
                    p_res, cand_tok, prop.q_probs, generator=generator
                )
                if accepted:
                    accepted_child = prop.child_idx
                    accepted_lin = prop.lineage
                    break
                if prop.child_idx not in seen_rejected:
                    seen_rejected.add(prop.child_idx)
                    rejected_indices.append(prop.child_idx)
                    rejected_lineages.append(prop.lineage)

            if accepted_child is not None and accepted_lin is not None:
                tok = tree.nodes[accepted_child].token_id
                committed_nodes.append(accepted_child)
                committed_tokens.append(tok)
                accepted_draft.append(tok)
                accepted_lineages.append(accepted_lin)
                curr_idx = accepted_child
                active_lineage = accepted_lin
            else:
                bonus_tok = sample_from_probs(p_res, generator=generator)
                return VerifyResult(
                    committed_node_indices=committed_nodes,
                    committed_tokens=committed_tokens,
                    accepted_draft_tokens=accepted_draft,
                    bonus_token=bonus_tok,
                    accepted_lineages=accepted_lineages,
                    last_accepted_idx=curr_idx,
                    rejected_child_indices=rejected_indices,
                    rejected_child_lineages=rejected_lineages,
                )
