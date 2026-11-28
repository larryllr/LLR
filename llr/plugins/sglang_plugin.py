"""Drop-in SGLang EAGLEWorker / FlashInfer Tree-Attention Plugin for LLR."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch

from ..config import LLRConfig
from ..serving import SGLangLLRAdapter
from ..suffix_bank import CorpusSuffixIndex
from ..tree import DraftTree


@dataclass
class SGLangLLRHookResult:
    """Handle returned by ``install_sglang_llr_hook`` for inspection & clean unhook."""

    adapter: SGLangLLRAdapter
    attached_target: Any
    uninstall: Callable[[], None]


def install_sglang_llr_hook(
    eagle_worker: Any,
    *,
    config: LLRConfig | None = None,
    corpus_index: CorpusSuffixIndex | None = None,
) -> SGLangLLRHookResult:
    """Attach LLR non-invasively onto an SGLang ``EAGLEWorker`` (or compatible duck-typed worker).

    Exposes ``eagle_worker.llr_adapter`` and wraps ``draft_tree`` (if present) so SGLang
    receives LLR-enhanced FlashInfer ``(draft_tokens, retrieve_parent, custom_mask)`` while
    bypassing EAGLE forward passes whenever Zero-Draft Fast-Path dual-confirms a verbatim span.
    """
    adapter = SGLangLLRAdapter(config=config or LLRConfig.recommended(temperature=0.0), corpus_index=corpus_index)
    orig_draft_tree = getattr(eagle_worker, "draft_tree", None)

    def _wrapped_draft_tree(rid: str, root_token: int, device: torch.device | str = "cpu", *args: Any, **kwargs: Any) -> dict[str, Any]:
        bypass, _ = adapter.core.should_bypass_neural_draft(rid, int(root_token))
        eagle_tree: DraftTree | None = None
        if not bypass and callable(orig_draft_tree):
            raw = orig_draft_tree(rid, root_token, device=device, *args, **kwargs)
            if isinstance(raw, DraftTree):
                eagle_tree = raw
            elif isinstance(raw, dict) and isinstance(raw.get("tree"), DraftTree):
                eagle_tree = raw["tree"]
        return adapter.prepare_verify_tree(rid, int(root_token), eagle_tree=eagle_tree, device=device)

    setattr(eagle_worker, "llr_adapter", adapter)
    if orig_draft_tree is not None:
        setattr(eagle_worker, "draft_tree", _wrapped_draft_tree)

    def _uninstall() -> None:
        if orig_draft_tree is not None:
            setattr(eagle_worker, "draft_tree", orig_draft_tree)
        if hasattr(eagle_worker, "llr_adapter"):
            delattr(eagle_worker, "llr_adapter")

    return SGLangLLRHookResult(adapter=adapter, attached_target=eagle_worker, uninstall=_uninstall)
