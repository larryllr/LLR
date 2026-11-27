"""Counterfactual spine extraction from target logits on rejected draft subtrees."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .config import SamplingConfig
from .sampling import (
    compute_fast_entropy,
    logits_to_probs,
    sample_from_probs,
    sequential_rejection_step,
)
from .tree import DraftTree, Lineage


@dataclass
class CounterfactualStep:
    """Single token step along a target-validated counterfactual spine."""

    token_id: int
    q_probs: torch.Tensor | None  # None => deterministic delta (for T=0 or delta ablation)
    entropy: float
    matched_draft: bool


@dataclass
class CounterfactualSpine:
    """Target-validated counterfactual continuation extracted under a rejected node."""

    parent_token: int        # u's token (last accepted before rejection)
    rejected_token: int      # v's token (root of rejected subtree)
    accepted_token: int      # x* (newly emitted target token at u)
    steps: list[CounterfactualStep] = field(default_factory=list)
    matched_len: int = 0
    # Round 9 (v5.0): Free secondary hypothesis extracted from a distinct rejected sibling subtree
    secondary_tokens: list[int] = field(default_factory=list)

    @property
    def total_len(self) -> int:
        return len(self.steps)

    @property
    def mean_entropy(self) -> float:
        if not self.steps:
            return float("inf")
        return sum(s.entropy for s in self.steps) / len(self.steps)

    def tokens(self) -> list[int]:
        return [s.token_id for s in self.steps]


class CounterfactualSpineExtractor:
    """Extracts target-validated counterfactual spines from already-computed target logits."""

    @staticmethod
    def extract(
        tree: DraftTree,
        target_logits: torch.Tensor,
        last_accepted_idx: int,
        accepted_token: int,
        rejected_child_indices: list[int],
        rejected_child_lineages: list[Lineage],
        sampling: SamplingConfig,
        max_spine_len: int = 12,
        use_cf_probs_sampling: bool = True,
        generator: torch.Generator | None = None,
        precomputed_argmax: list[int] | None = None,
        compute_entropies: bool = True,
        probs_cache: dict[int, torch.Tensor] | None = None,
    ) -> CounterfactualSpine | None:
        """Extract a CounterfactualSpine from rejected subtree(s) under ``last_accepted_idx``.

        For greedy decoding (``T=0``), evaluates all rejected children and picks the spine
        maximizing ``(total_len, matched_len, -mean_entropy)``.
        For stochastic sampling (``T>0``), selects the rejected child deterministically by
        prior proposal lineage (preferring ``sub``/``draft`` over ``ins``) without peeking at
        subtree outcomes, preserving exact unbiasedness of ``w_j ~ p_{cf,j}``.
        """
        if not rejected_child_indices or max_spine_len <= 0:
            return None

        parent_token = tree.nodes[last_accepted_idx].token_id

        if sampling.is_greedy:
            ranked: list[tuple[tuple[int, int, float], CounterfactualSpine]] = []
            for child_idx, lin in zip(rejected_child_indices, rejected_child_lineages):
                cand = CounterfactualSpineExtractor._extract_from_node(
                    tree=tree,
                    target_logits=target_logits,
                    parent_token=parent_token,
                    accepted_token=accepted_token,
                    v_idx=child_idx,
                    v_lineage=lin,
                    sampling=sampling,
                    max_spine_len=max_spine_len,
                    use_cf_probs_sampling=use_cf_probs_sampling,
                    generator=generator,
                    precomputed_argmax=precomputed_argmax,
                    compute_entropies=compute_entropies,
                    probs_cache=probs_cache,
                )
                key = (cand.total_len, cand.matched_len, -cand.mean_entropy)
                ranked.append((key, cand))
            if not ranked:
                return None
            ranked.sort(key=lambda x: x[0], reverse=True)
            best = ranked[0][1]
            # Round 9 (v5.0): Attach distinct secondary hypothesis from 2nd rejected sibling (0ms GPU!)
            if len(ranked) >= 2 and best.steps:
                primary_first = best.steps[0].token_id
                for _k, alt in ranked[1:]:
                    if alt.total_len >= 2 and alt.steps[0].token_id != primary_first:
                        best.secondary_tokens = alt.tokens()
                        break
            return best

        # Stochastic (T>0): choose rejected child solely from prior edge lineage (causal)
        chosen_pos = 0
        for idx, lin in enumerate(rejected_child_lineages):
            if lin != "ins":
                chosen_pos = idx
                break
        return CounterfactualSpineExtractor._extract_from_node(
            tree=tree,
            target_logits=target_logits,
            parent_token=parent_token,
            accepted_token=accepted_token,
            v_idx=rejected_child_indices[chosen_pos],
            v_lineage=rejected_child_lineages[chosen_pos],
            sampling=sampling,
            max_spine_len=max_spine_len,
            use_cf_probs_sampling=use_cf_probs_sampling,
            generator=generator,
            precomputed_argmax=precomputed_argmax,
            compute_entropies=compute_entropies,
            probs_cache=probs_cache,
        )

    @staticmethod
    def _extract_from_node(
        tree: DraftTree,
        target_logits: torch.Tensor,
        parent_token: int,
        accepted_token: int,
        v_idx: int,
        v_lineage: Lineage,
        sampling: SamplingConfig,
        max_spine_len: int,
        use_cf_probs_sampling: bool,
        generator: torch.Generator | None,
        precomputed_argmax: list[int] | None = None,
        compute_entropies: bool = True,
        probs_cache: dict[int, torch.Tensor] | None = None,
    ) -> CounterfactualSpine:
        rejected_token = tree.nodes[v_idx].token_id
        steps: list[CounterfactualStep] = []
        matched_len = 0
        curr_idx = v_idx
        active_lineage: Lineage = v_lineage

        while len(steps) < max_spine_len:
            logits = target_logits[curr_idx]
            ent_temp = (
                sampling.entropy_temperature if sampling.is_greedy else sampling.temperature
            )
            entropy = compute_fast_entropy(logits, temperature=ent_temp) if compute_entropies else 0.0

            if sampling.is_greedy or not use_cf_probs_sampling:
                cf_tok = (
                    int(precomputed_argmax[curr_idx])
                    if precomputed_argmax is not None
                    else int(torch.argmax(logits).item())
                )
                child_idx = tree.nodes[curr_idx].children_by_token.get(cf_tok)
                if child_idx is not None:
                    steps.append(
                        CounterfactualStep(
                            token_id=cf_tok,
                            q_probs=None,
                            entropy=entropy,
                            matched_draft=True,
                        )
                    )
                    matched_len += 1
                    curr_idx = child_idx
                else:
                    # Free corrected token from target's own top-1 at the end of the spine
                    steps.append(
                        CounterfactualStep(
                            token_id=cf_tok,
                            q_probs=None,
                            entropy=entropy,
                            matched_draft=False,
                        )
                    )
                    break
            else:
                if probs_cache is not None and curr_idx in probs_cache:
                    cf_probs = probs_cache[curr_idx]
                else:
                    cf_probs = logits_to_probs(logits, sampling)
                    if probs_cache is not None:
                        probs_cache[curr_idx] = cf_probs
                p_res = cf_probs
                matched_child: int | None = None
                next_lineage: Lineage = active_lineage

                if active_lineage in ("draft", "suffix", "bank"):
                    allowed = {"suffix", "bank", "draft"}
                else:
                    allowed = {"suffix", "bank", active_lineage, "draft"}
                for prop in tree.nodes[curr_idx].proposals:
                    if prop.lineage not in allowed:
                        continue
                    cand_tok = tree.nodes[prop.child_idx].token_id
                    accepted, p_res = sequential_rejection_step(
                        p_res, cand_tok, prop.q_probs, generator=generator
                    )
                    if accepted:
                        matched_child = prop.child_idx
                        next_lineage = prop.lineage
                        steps.append(
                            CounterfactualStep(
                                token_id=cand_tok,
                                q_probs=cf_probs,
                                entropy=entropy,
                                matched_draft=True,
                            )
                        )
                        matched_len += 1
                        break

                if matched_child is not None:
                    curr_idx = matched_child
                    active_lineage = next_lineage
                else:
                    # Free exact sample w* ~ p_res (overall exact draw from cf_probs)
                    w_star = sample_from_probs(p_res, generator=generator)
                    steps.append(
                        CounterfactualStep(
                            token_id=w_star,
                            q_probs=cf_probs,
                            entropy=entropy,
                            matched_draft=False,
                        )
                    )
                    break

        return CounterfactualSpine(
            parent_token=parent_token,
            rejected_token=rejected_token,
            accepted_token=accepted_token,
            steps=steps,
            matched_len=matched_len,
        )
