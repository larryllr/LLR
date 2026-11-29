"""Production Serving & IDE Ecosystem Plugins for LLR (Lossless Logit Regrafting)."""

from .repo_indexer import RepoCorpusIndexer, RepoIndexStats
from .sglang_plugin import (
    SGLang2DTreeLLRController,
    SGLangLLRHookResult,
    enable_sglang_llr_runtime,
    install_sglang_llr_class_hooks,
    install_sglang_llr_hook,
)
from .vllm_plugin import VLLMSpecDecodeLLRPlugin, register as register_vllm_plugin

__all__ = [
    "RepoCorpusIndexer",
    "RepoIndexStats",
    "SGLang2DTreeLLRController",
    "SGLangLLRHookResult",
    "VLLMSpecDecodeLLRPlugin",
    "enable_sglang_llr_runtime",
    "install_sglang_llr_class_hooks",
    "install_sglang_llr_hook",
    "register_vllm_plugin",
]
