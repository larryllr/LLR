"""Official Zero-Patch vLLM V1 General Plugin for LLR (Lossless Logit Regrafting).

Registered automatically via ``pyproject.toml`` entry point::

    [project.entry-points."vllm.general_plugins"]
    llr = "llr.plugins.vllm_plugin:register"

One-Click Usage (no vLLM source patches, no extra env vars required)::

    pip install llr-spec

    # 1. Zero-Extra-VRAM GPU LLR (works on ANY model: Qwen3, Llama-3, DeepSeek, Gemma, ...):
    vllm serve Qwen/Qwen3-8B \\
        --speculative-config '{"method": "llr", "num_speculative_tokens": 8}'

    # 2. Neural EAGLE-3 + LLR GPU Hybrid:
    vllm serve Qwen/Qwen3-8B \\
        --speculative-config '{"method": "llr_eagle3", "model": "Tengyunw/qwen3_8b_eagle3", "num_speculative_tokens": 8}'

    # Optional environment controls:
    #   VLLM_LLR_CORPUS_PATH=/path/to/repo.llr.json   (pre-warm GPU suffix + 3-gram bank)
    #   VLLM_LLR_TENANT_ISOLATION=1                   (strict per-request bank/corpus isolation)
    #   VLLM_LLR_ENABLE=1                             (also activates companion Python proposer)

Important: this config/registration module stays lightweight and NEVER imports
Triton kernels at module import time; vLLM resolves ``speculator_class`` lazily
only inside GPU worker processes when ``method="llr"`` or ``"llr_eagle3"`` is
requested.
"""

from __future__ import annotations

import logging
import os
import pathlib
from typing import Any

import torch

from ..config import LLRConfig
from ..serving import LLRProposalBatch, VLLMLLRProposer
from ..suffix_bank import CorpusSuffixIndex
from ..tree import DraftTree

logger = logging.getLogger("llr.plugins.vllm")

# ==============================================================================
# Native vLLM V1 SpeculatorConfig Registration (One-Click `method="llr"`)
# ==============================================================================

_VLLM_METHODS_REGISTERED: bool = False


def _build_vllm_speculator_configs() -> tuple[type[Any], type[Any]] | None:
    """Lazily define ``LLRSpeculatorConfig`` & ``LLREagle3SpeculatorConfig`` when vLLM is installed."""
    try:
        from vllm.v1.worker.gpu.spec_decode.eagle.config import Eagle3SpeculatorConfig
        from vllm.v1.worker.gpu.spec_decode.suffix.config import SuffixSpeculatorConfig
    except Exception:
        return None

    class LLRSpeculatorConfig(SuffixSpeculatorConfig):
        """Zero-extra-VRAM GPU Triton LLR speculator (Suffix + Rejected-Logit Regraft + 3-Gram Bank)."""

        base_method = "suffix"
        speculator_class = "llr.plugins.vllm_llr_kernels.LLRSpeculator"
        supported_options = frozenset({"speculator_options"})

    class LLREagle3SpeculatorConfig(Eagle3SpeculatorConfig):
        """Neural EAGLE-3 + GPU Triton LLR v3 (FP8 Draft + Fast-Path + Adaptive Verification)."""

        base_method = "eagle3"
        speculator_class = "llr.plugins.vllm_llr_kernels.LLREagle3Speculator"
        prefer_dense_token_history = True
        adaptive_verification_uses_draft_logits = False
        supported_options = frozenset(
            {"draft_lm_head_quantization", "quantization", "speculator_options"}
        )

        @classmethod
        def configure(cls, spec: Any) -> None:
            opts = dict(getattr(spec, "speculator_options", None) or {})
            env_fp8 = os.environ.get("VLLM_LLR_QUANTIZE_DRAFT_FP8", "").strip().lower()
            if env_fp8 in ("0", "false", "no", "off"):
                want_fp8 = False
            elif env_fp8 in ("1", "true", "yes", "on"):
                want_fp8 = True
            else:
                want_fp8 = bool(opts.get("quantize_draft_fp8", True))
            if want_fp8 and getattr(spec, "quantization", None) is None and torch.cuda.is_available():
                try:
                    major, minor = torch.cuda.get_device_capability()
                    if major * 10 + minor >= 89:
                        spec.quantization = "fp8_per_channel"
                except Exception:
                    pass
            super().configure(spec)

    return LLRSpeculatorConfig, LLREagle3SpeculatorConfig


_CACHED_CONFIGS = _build_vllm_speculator_configs()
if _CACHED_CONFIGS is not None:
    LLRSpeculatorConfig, LLREagle3SpeculatorConfig = _CACHED_CONFIGS
else:
    LLRSpeculatorConfig = None  # type: ignore[assignment,misc]
    LLREagle3SpeculatorConfig = None  # type: ignore[assignment,misc]


def register_vllm_speculative_methods() -> list[str]:
    """Register ``method='llr'`` and ``method='llr_eagle3'`` with vLLM V1 (idempotent)."""
    global _VLLM_METHODS_REGISTERED
    registered: list[str] = []
    try:
        from vllm.v1.worker.gpu.spec_decode.speculator_config import (
            register_speculative_method,
            registered_speculative_methods,
        )
    except Exception:
        return registered

    if LLRSpeculatorConfig is not None:
        existing = set(registered_speculative_methods())
        if "llr" not in existing:
            register_speculative_method("llr", "llr.plugins.vllm_plugin.LLRSpeculatorConfig")
        registered.append("llr")
    if LLREagle3SpeculatorConfig is not None:
        existing = set(registered_speculative_methods())
        if "llr_eagle3" not in existing:
            register_speculative_method(
                "llr_eagle3", "llr.plugins.vllm_plugin.LLREagle3SpeculatorConfig"
            )
        registered.append("llr_eagle3")

    if registered and not _VLLM_METHODS_REGISTERED:
        _VLLM_METHODS_REGISTERED = True
        logger.info(
            "Registered LLR native vLLM V1 speculative methods: %s (100%% lossless, zero-patch).",
            ", ".join(registered),
        )
    return registered


# ==============================================================================
# Stateful Python Companion Proposer (Backwards-Compatible API)
# ==============================================================================


class VLLMSpecDecodeLLRPlugin:
    """Stateful vLLM V1 SpecDecodeWorker companion managing multi-request LLR lattices."""

    def __init__(
        self,
        config: LLRConfig | None = None,
        corpus_index: CorpusSuffixIndex | None = None,
    ) -> None:
        self.corpus = corpus_index if corpus_index is not None else CorpusSuffixIndex()
        self.proposer = VLLMLLRProposer(
            config=config or LLRConfig.recommended(temperature=0.0),
            corpus_index=self.corpus,
        )
        self.active_batches: dict[str, LLRProposalBatch] = {}
        self.total_bypasses: int = 0
        self.total_requests: int = 0

    def load_corpus_file(self, path: str | pathlib.Path) -> int:
        """Load pre-indexed repository token sequences from ``llr-index-repo`` output."""
        from .repo_indexer import RepoCorpusIndexer

        loaded = RepoCorpusIndexer.load_into_corpus(path, self.corpus)
        logger.info("LLR vLLM plugin loaded %d sequences from %s", loaded, path)
        return loaded

    def on_request_added(self, req_id: str, prompt_token_ids: list[int]) -> None:
        self.total_requests += 1
        self.proposer.on_new_request(req_id, prompt_token_ids)

    def on_request_finished(self, req_id: str) -> None:
        self.active_batches.pop(req_id, None)
        self.proposer.on_finish_request(req_id)

    def prepare_step(
        self,
        req_ids: list[str],
        last_tokens: list[int],
        *,
        neural_draft_fn: Any = None,
        max_tree_nodes: int | None = None,
    ) -> dict[str, LLRProposalBatch]:
        """Run Zero-Draft Fast-Path filtering, invoke ``neural_draft_fn`` only for remaining reqs, and merge."""
        need_neural, bypass_ids = self.proposer.filter_draft_batch(req_ids, last_tokens)
        self.total_bypasses += len(bypass_ids)

        neural_trees: dict[str, DraftTree | None] = {}
        if need_neural and neural_draft_fn is not None:
            idx_map = {rid: tok for rid, tok in zip(req_ids, last_tokens)}
            res = neural_draft_fn(need_neural, [idx_map[r] for r in need_neural])
            if isinstance(res, dict):
                neural_trees.update(res)
            elif isinstance(res, list):
                for rid, tree in zip(need_neural, res):
                    neural_trees[rid] = tree

        batches = self.proposer.propose(
            req_ids,
            last_tokens,
            neural_draft_trees=neural_trees,
            max_tree_nodes=max_tree_nodes,
        )
        self.active_batches.update(batches)
        return batches

    def on_verify_complete(
        self,
        req_id: str,
        committed_tokens: list[int],
        last_accepted_idx: int,
        bonus_token: int,
        rejected_child_indices: list[int],
        *,
        target_logits: torch.Tensor | None = None,
        precomputed_top_ids: list[list[int]] | None = None,
    ) -> None:
        batch = self.active_batches.get(req_id)
        if batch is None:
            return
        self.proposer.update_from_verify_outputs(
            req_id=req_id,
            batch=batch,
            committed_tokens=committed_tokens,
            last_accepted_idx=last_accepted_idx,
            bonus_token=bonus_token,
            rejected_child_indices=rejected_child_indices,
            target_logits=target_logits,
            precomputed_top_ids=precomputed_top_ids,
        )


_GLOBAL_VLLM_PLUGIN: VLLMSpecDecodeLLRPlugin | None = None


def get_global_vllm_plugin() -> VLLMSpecDecodeLLRPlugin:
    global _GLOBAL_VLLM_PLUGIN
    if _GLOBAL_VLLM_PLUGIN is None:
        _GLOBAL_VLLM_PLUGIN = VLLMSpecDecodeLLRPlugin()
        corpus_path = os.environ.get("VLLM_LLR_CORPUS_PATH", "").strip()
        if corpus_path and pathlib.Path(corpus_path).is_file():
            _GLOBAL_VLLM_PLUGIN.load_corpus_file(corpus_path)
    return _GLOBAL_VLLM_PLUGIN


def register() -> VLLMSpecDecodeLLRPlugin | None:
    """Entry point invoked automatically by vLLM's ``load_general_plugins()``.

    Always registers ``method="llr"`` and ``method="llr_eagle3"`` in vLLM V1
    with zero runtime overhead unless explicitly selected via
    ``--speculative-config '{"method": "llr", ...}'``.
    """
    register_vllm_speculative_methods()
    if os.environ.get("VLLM_LLR_ENABLE", "0").strip().lower() not in ("1", "true", "yes", "on"):
        return None
    plugin = get_global_vllm_plugin()
    logger.info(
        "LLR vLLM V1 companion plugin activated (Tier-2 corpus sequences=%d, 100%% lossless).",
        plugin.corpus.num_sequences,
    )
    return plugin
