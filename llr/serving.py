"""Route B: Production Serving-Engine Adapters for vLLM V1 & SGLang (100% Lossless LLR).

Decouples LLR's multi-source proposal lattice from PyTorch/HuggingFace execution so high-throughput
C++/CUDA serving engines (vLLM V1 SpecDecodeWorker, SGLang EAGLEWorker / FlashInfer + FP8/NVFP4)
can stack LLR directly on top of their native neural drafters with zero extra GPU memory and
100% mathematical distribution preservation.

Architecture:
    - ``LLRServingProposer``: Engine-agnostic multi-request stateful proposer owning:
        * Shared persistent Tier-2 ``CorpusSuffixIndex`` (codebase / RAG / multi-turn reuse)
        * Per-request Tier-1 ``PromptHistorySuffixIndex`` & 3-gram ``TargetTransitionBank``
        * Counterfactual 3-Way Spine Salvage (``Sub`` / ``Ins`` / ``Del``) from rejected verify rows
        * Dual-Confirmed Zero-Draft Fast-Path & Online Causal EMA Budget Controller
    - ``VLLMLLRProposer``: Drop-in adapter aligned with vLLM V1 ``SpecDecodeProposer`` lifecycle
    - ``SGLangLLRAdapter``: Drop-in hook aligned with SGLang ``EAGLEWorker`` verify/draft lifecycle
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from .adaptive import AdaptiveBudgetController
from .config import LLRConfig, SamplingConfig
from .graft import EditGate, ThreeWayGraftTrie
from .spine import CounterfactualSpine, CounterfactualSpineExtractor
from .suffix_bank import CorpusSuffixIndex, PromptHistorySuffixIndex, TargetTransitionBank
from .tree import DraftTree


@dataclass
class LLRProposalBatch:
    """Flattened verification lattice ready for FlashInfer / vLLM / SGLang tree attention."""

    request_id: str
    tree: DraftTree
    token_ids: list[int]
    parent_indices: list[int]
    depths: list[int]
    bypassed_neural_draft: bool
    source_summary: dict[str, int] = field(default_factory=dict)


@dataclass
class _RequestContext:
    suffix_idx: PromptHistorySuffixIndex
    target_bank: TargetTransitionBank
    controller: AdaptiveBudgetController | None
    committed_tokens: list[int]
    tenant_id: str = "default"
    pending_spine: CounterfactualSpine | None = None
    pending_graft_fp: bool = False
    fast_path_bypasses: int = 0
    graft_salvages: int = 0


class LLRServingProposer:
    """Engine-agnostic multi-request LLR proposer for continuous-batching LLM servers."""

    def __init__(
        self,
        config: LLRConfig | None = None,
        *,
        corpus_index: CorpusSuffixIndex | None = None,
        embed_weight: torch.Tensor | None = None,
        token_strings: list[str] | None = None,
        max_corpus_sequences: int = 512,
        max_corpus_tokens: int = 2_000_000,
    ) -> None:
        self.config = config or LLRConfig.recommended()
        self.max_corpus_sequences = max(1, int(max_corpus_sequences))
        self.max_corpus_tokens = max(16, int(max_corpus_tokens))
        self.corpus_index = (
            corpus_index
            if corpus_index is not None
            else CorpusSuffixIndex(
                max_sequences=self.max_corpus_sequences,
                max_total_tokens=self.max_corpus_tokens,
            )
        )
        self._corpora: dict[str, CorpusSuffixIndex] = {"default": self.corpus_index}
        self.edit_gate = EditGate(
            self.config.edit_gate,
            embed_weight=embed_weight,
            token_strings=token_strings,
        )
        self._requests: dict[str, _RequestContext] = {}

    def get_tenant_corpus(self, tenant_id: str = "default") -> CorpusSuffixIndex:
        tid = (tenant_id or "default").strip() or "default"
        c = self._corpora.get(tid)
        if c is None:
            c = CorpusSuffixIndex(
                max_sequences=self.max_corpus_sequences,
                max_total_tokens=self.max_corpus_tokens,
            )
            self._corpora[tid] = c
        return c

    def index_corpus_tokens(self, tokens: list[int], *, tenant_id: str = "default") -> None:
        """Pre-index an external document/file/turn into a tenant's bounded Tier-2 corpus."""
        self.get_tenant_corpus(tenant_id).add_sequence(tokens)

    def register_request(
        self,
        request_id: str,
        prompt_ids: list[int],
        share_to_corpus: bool = True,
        *,
        tenant_id: str = "default",
    ) -> None:
        """Initialize per-request LLR state at prompt arrival."""
        pids = [int(t) for t in prompt_ids]
        tid = (tenant_id or "default").strip() or "default"
        corpus = self.get_tenant_corpus(tid)
        sfx = PromptHistorySuffixIndex(
            max_match_len=self.config.suffix_max_continuation,
            corpus_index=corpus,
        )
        sfx.extend(pids)
        if share_to_corpus and len(pids) >= 8:
            corpus.add_sequence(pids)
        ctrl = (
            AdaptiveBudgetController(self.config, self.config.sampling)
            if self.config.enable_adaptive_controller
            else None
        )
        self._requests[request_id] = _RequestContext(
            suffix_idx=sfx,
            target_bank=TargetTransitionBank(top_k=self.config.target_bank_top_k),
            controller=ctrl,
            committed_tokens=list(pids),
            tenant_id=tid,
        )

    def finish_request(self, request_id: str, share_output_to_corpus: bool = True) -> None:
        """Release per-request state (optionally retaining committed output in this tenant's Tier-2 corpus)."""
        ctx = self._requests.pop(request_id, None)
        if ctx is not None and share_output_to_corpus and len(ctx.committed_tokens) >= 8:
            self.get_tenant_corpus(ctx.tenant_id).add_sequence(ctx.committed_tokens)

    def should_bypass_neural_draft(
        self,
        request_id: str,
        root_token: int,
        sampling: SamplingConfig | None = None,
    ) -> tuple[bool, list[list[int]]]:
        """Pre-draft Zero-Draft Fast-Path check (call BEFORE invoking EAGLE-3 / Draft Worker).

        Returns ``(bypass, strong_suffix_chains)`` so the serving engine can skip GPU drafting
        entirely when Tier-1/Tier-2 suffix + 3-gram Target Bank dual-confirm a verbatim span.
        """
        ctx = self._requests.get(request_id)
        if ctx is None:
            return False, []
        samp = sampling or self.config.sampling
        if not samp.is_greedy:
            return False, []

        props = ctx.suffix_idx.query(
            int(root_token),
            min_match_len=max(2, self.config.suffix_min_match_len),
            max_continuation=self.config.suffix_max_continuation,
            max_branches=self.config.suffix_max_branches,
        )
        if not props:
            return bool(ctx.pending_graft_fp), []

        best = props[0]
        prev1 = ctx.committed_tokens[-1] if ctx.committed_tokens else None
        prev2 = ctx.committed_tokens[-2] if len(ctx.committed_tokens) >= 2 else None
        bank_ok = False
        if best.tokens:
            bank_ok = ctx.target_bank.confirms_top1(prev2, prev1, int(root_token), best.tokens[0])

        strong_long = (
            best.match_len >= self.config.suffix_fast_path_min_match
            and len(best.tokens) >= self.config.suffix_fast_path_min_cont
        )
        dual_ok = (
            self.config.enable_dual_confirmed_suffix_fp
            and (
                (best.match_len >= 4 and len(best.tokens) >= 6)
                or (best.match_len >= 3 and len(best.tokens) >= 4 and bank_ok)
            )
        )
        if strong_long or dual_ok:
            chains = [p.tokens for p in props[: self.config.suffix_max_branches]]
            return True, chains
        return bool(ctx.pending_graft_fp), []

    def propose(
        self,
        request_id: str,
        root_token: int,
        *,
        neural_draft_tree: DraftTree | None = None,
        sampling: SamplingConfig | None = None,
        max_tree_nodes: int | None = None,
    ) -> LLRProposalBatch:
        """Build the unified LLR verification lattice merging Neural Draft + 3-Way Spine + Suffix + 3-Gram Bank."""
        ctx = self._requests.get(request_id)
        if ctx is None:
            raise KeyError(f"Unknown request_id={request_id!r}; call register_request() first.")
        samp = sampling or self.config.sampling
        bypass, strong_chains = self.should_bypass_neural_draft(request_id, root_token, sampling=samp)

        # Query Tier-1/Tier-2 suffix & 3-gram Target Bank
        suffix_chains: list[list[int]] = []
        if self.config.enable_suffix_tree and not strong_chains:
            s_props = ctx.suffix_idx.query(
                int(root_token),
                min_match_len=self.config.suffix_min_match_len,
                max_continuation=self.config.suffix_max_continuation,
                max_branches=self.config.suffix_max_branches,
            )
            suffix_chains = [p.tokens for p in s_props]

        bank_chains: list[list[int]] = []
        if self.config.enable_target_bank:
            prev1 = ctx.committed_tokens[-1] if ctx.committed_tokens else None
            prev2 = ctx.committed_tokens[-2] if len(ctx.committed_tokens) >= 2 else None
            bank_chains = ctx.target_bank.roll_chains(
                prev2,
                prev1,
                int(root_token),
                max_depth=self.config.target_bank_max_depth,
                max_branches=max(1, self.config.target_bank_max_branches),
            )

        budget = (
            ctx.controller.next_budget(max(16, int(self.config.draft_max_depth or self.config.draft_len)))
            if ctx.controller is not None
            else None
        )
        cap_nodes = max_tree_nodes or (budget.max_tree_nodes if budget is not None else self.config.max_tree_nodes)
        reg_tree = None if (bypass and strong_chains) else neural_draft_tree
        if bypass:
            ctx.fast_path_bypasses += 1

        tree = ThreeWayGraftTrie.build(
            root_token=int(root_token),
            spine=ctx.pending_spine,
            regular_draft_tree=reg_tree,
            config=self.config,
            is_greedy=samp.is_greedy,
            suffix_chains=suffix_chains,
            bank_chains=bank_chains,
            prioritize_draft_slots=(reg_tree is not None),
            strong_suffix_chains=strong_chains,
            max_tree_nodes_override=cap_nodes,
        )
        if len(tree) < cap_nodes:
            ThreeWayGraftTrie.extend_leaves_into_spare_slots(
                tree=tree,
                suffix_idx=ctx.suffix_idx,
                target_bank=ctx.target_bank,
                max_tree_nodes=cap_nodes,
                max_step_depth=max(8, self.config.suffix_max_continuation),
                min_match_len=self.config.suffix_min_match_len,
            )

        counts: dict[str, int] = {}
        for nd in tree.nodes:
            for prop in nd.proposals:
                counts[prop.lineage] = counts.get(prop.lineage, 0) + 1

        return LLRProposalBatch(
            request_id=request_id,
            tree=tree,
            token_ids=[nd.token_id for nd in tree.nodes],
            parent_indices=[nd.parent_idx for nd in tree.nodes],
            depths=[nd.depth for nd in tree.nodes],
            bypassed_neural_draft=bool(reg_tree is None and bypass),
            source_summary=counts,
        )

    def observe_verification(
        self,
        request_id: str,
        tree: DraftTree,
        *,
        committed_tokens: list[int],
        last_accepted_idx: int,
        bonus_token: int,
        rejected_child_indices: list[int],
        target_logits: torch.Tensor | None = None,
        precomputed_top_ids: list[list[int]] | None = None,
        sampling: SamplingConfig | None = None,
    ) -> None:
        """Harvest ALL verified & rejected tree nodes into 3-gram bank + extract counterfactual spines."""
        ctx = self._requests.get(request_id)
        if ctx is None:
            return
        samp = sampling or self.config.sampling
        prev_c = ctx.committed_tokens[-1] if ctx.committed_tokens else None
        prev_prev_c = ctx.committed_tokens[-2] if len(ctx.committed_tokens) >= 2 else None

        # 1. Harvest 3/2/1-gram target transitions from ALL tree rows (accepted & rejected!)
        if target_logits is not None or precomputed_top_ids is not None:
            ctx.target_bank.update_from_tree(
                tree,
                target_logits if target_logits is not None else torch.empty((len(tree), 1)),
                prev_committed_token=prev_c,
                prev_prev_committed_token=prev_prev_c,
                precomputed_top_ids=precomputed_top_ids,
            )

        # 2. Commit accepted tokens into Tier-1 suffix index & history
        ctoks = [int(t) for t in committed_tokens]
        ctx.committed_tokens.extend(ctoks)
        ctx.suffix_idx.extend(ctoks)

        # 3. Extract counterfactual spine when any child was rejected
        ctx.pending_spine = None
        ctx.pending_graft_fp = False
        if rejected_child_indices and (target_logits is not None or precomputed_top_ids is not None):
            pre_arg = [int(row[0]) for row in precomputed_top_ids] if precomputed_top_ids is not None else None
            child_to_lin = {p.child_idx: p.lineage for p in tree.nodes[last_accepted_idx].proposals}
            rej_lins = [child_to_lin.get(idx, "draft") for idx in rejected_child_indices]
            dummy_logits = target_logits if target_logits is not None else torch.zeros((len(tree), 1))
            spine = CounterfactualSpineExtractor.extract(
                tree=tree,
                target_logits=dummy_logits,
                last_accepted_idx=last_accepted_idx,
                accepted_token=int(bonus_token),
                rejected_child_indices=rejected_child_indices,
                rejected_child_lineages=rej_lins,
                sampling=samp if target_logits is not None else SamplingConfig(temperature=0.0),
                max_spine_len=self.config.max_spine_len,
                use_cf_probs_sampling=(target_logits is not None and self.config.use_cf_probs_sampling),
                precomputed_argmax=pre_arg,
                compute_entropies=(target_logits is not None),
            )
            ctx.pending_spine = spine
            if spine is not None:
                ctx.graft_salvages += 1
                ctx.pending_graft_fp = self.edit_gate.evaluate(spine).bypass_draft

        if ctx.controller is not None:
            ctx.controller.observe(len(ctoks), bool(rejected_child_indices))


class VLLMLLRProposer:
    """Drop-in vLLM V1 SpecDecode Proposer wrapping ``LLRServingProposer``.

    Designed to sit in front of vLLM V1's ``EagleProposer`` / ``DraftModelProposer`` inside
    ``SpecDecodeWorker``: returns per-request flattened verification trees (or chains for
    non-tree backends) while maintaining zero-copy compatibility with vLLM's rejection sampler.
    """

    def __init__(self, config: LLRConfig | None = None, corpus_index: CorpusSuffixIndex | None = None) -> None:
        self.core = LLRServingProposer(config=config, corpus_index=corpus_index)

    def index_corpus(self, sequences: list[list[int]]) -> None:
        for seq in sequences:
            self.core.index_corpus_tokens(seq)

    def on_new_request(self, req_id: str, prompt_token_ids: list[int]) -> None:
        self.core.register_request(req_id, prompt_token_ids)

    def on_finish_request(self, req_id: str) -> None:
        self.core.finish_request(req_id)

    def filter_draft_batch(self, req_ids: list[str], last_tokens: list[int]) -> tuple[list[str], list[str]]:
        """Partition active batch into ``(need_neural_draft_ids, fast_path_bypass_ids)``."""
        need_draft: list[str] = []
        bypass_ids: list[str] = []
        for rid, tok in zip(req_ids, last_tokens):
            bypass, _ = self.core.should_bypass_neural_draft(rid, tok)
            if bypass:
                bypass_ids.append(rid)
            else:
                need_draft.append(rid)
        return need_draft, bypass_ids

    def propose(
        self,
        req_ids: list[str],
        last_tokens: list[int],
        neural_draft_trees: dict[str, DraftTree | None] | None = None,
        max_tree_nodes: int | None = None,
    ) -> dict[str, LLRProposalBatch]:
        """Build LLR verification lattices for a continuous batch of vLLM requests."""
        trees = neural_draft_trees or {}
        return {
            rid: self.core.propose(
                rid,
                tok,
                neural_draft_tree=trees.get(rid),
                max_tree_nodes=max_tree_nodes,
            )
            for rid, tok in zip(req_ids, last_tokens)
        }

    def update_from_verify_outputs(
        self,
        req_id: str,
        batch: LLRProposalBatch,
        committed_tokens: list[int],
        last_accepted_idx: int,
        bonus_token: int,
        rejected_child_indices: list[int],
        *,
        target_logits: torch.Tensor | None = None,
        precomputed_top_ids: list[list[int]] | None = None,
    ) -> None:
        self.core.observe_verification(
            req_id,
            batch.tree,
            committed_tokens=committed_tokens,
            last_accepted_idx=last_accepted_idx,
            bonus_token=bonus_token,
            rejected_child_indices=rejected_child_indices,
            target_logits=target_logits,
            precomputed_top_ids=precomputed_top_ids,
        )


class SGLangLLRAdapter:
    """Drop-in SGLang ``EAGLEWorker`` / ``FlashInfer`` tree-attention hook for LLR.

    Exposes explicit ``draft_mask_and_tokens`` output compatible with SGLang's custom tree mask
    verification kernel and harvests rejected rows right after ``verify_tree_greedy`` /
    ``tree_speculative_sampling_target_only``.
    """

    def __init__(self, config: LLRConfig | None = None, corpus_index: CorpusSuffixIndex | None = None) -> None:
        self.core = LLRServingProposer(config=config, corpus_index=corpus_index)

    def add_repo_context(self, token_sequences: list[list[int]]) -> None:
        for seq in token_sequences:
            self.core.index_corpus_tokens(seq)

    def begin_req(self, rid: str, origin_input_ids: list[int]) -> None:
        self.core.register_request(rid, origin_input_ids)

    def end_req(self, rid: str) -> None:
        self.core.finish_request(rid)

    def prepare_verify_tree(
        self,
        rid: str,
        root_token: int,
        eagle_tree: DraftTree | None = None,
        device: torch.device | str = "cpu",
    ) -> dict[str, Any]:
        """Return flattened tokens, parent indices, and boolean ancestor mask for FlashInfer."""
        batch = self.core.propose(rid, root_token, neural_draft_tree=eagle_tree)
        dev = torch.device(device)
        return {
            "batch": batch,
            "draft_tokens": torch.tensor(batch.token_ids, dtype=torch.long, device=dev),
            "retrieve_parent": torch.tensor(batch.parent_indices, dtype=torch.long, device=dev),
            "custom_mask": batch.tree.ancestor_mask(device=dev),
            "bypassed_eagle": batch.bypassed_neural_draft,
            "sources": batch.source_summary,
        }

    def harvest_rejected_logits(
        self,
        rid: str,
        verify_pkg: dict[str, Any],
        committed_tokens: list[int],
        last_accepted_idx: int,
        bonus_token: int,
        rejected_child_indices: list[int],
        *,
        target_logits: torch.Tensor | None = None,
        target_top_ids: list[list[int]] | None = None,
    ) -> None:
        batch: LLRProposalBatch = verify_pkg["batch"]
        self.core.observe_verification(
            rid,
            batch.tree,
            committed_tokens=committed_tokens,
            last_accepted_idx=last_accepted_idx,
            bonus_token=bonus_token,
            rejected_child_indices=rejected_child_indices,
            target_logits=target_logits,
            precomputed_top_ids=target_top_ids,
        )
