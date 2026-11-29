"""Unit tests for the zero-patch vLLM V1 General Plugin (`method="llr"` & `"llr_eagle3"`)."""

from __future__ import annotations

import json
import pathlib

import pytest

from llr.plugins.repo_indexer import RepoCorpusIndexer
from llr.plugins.vllm_plugin import (
    VLLMSpecDecodeLLRPlugin,
    register,
    register_vllm_speculative_methods,
)


def test_repo_indexer_load_sequences_roundtrip(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "repo.llr.json"
    payload = {
        "format": "llr_corpus_v1",
        "num_files": 2,
        "total_tokens": 7,
        "files": [
            {"path": "a.py", "sha256": "aaa", "tokens": [10, 20, 30, 40]},
            {"path": "b.py", "sha256": "bbb", "tokens": [50, 60, 70]},
            {"path": "c.py", "sha256": "ccc", "tokens": [99]},  # <2 skipped
        ],
    }
    p.write_text(json.dumps(payload), encoding="utf-8")
    seqs = RepoCorpusIndexer.load_sequences(p)
    assert seqs == [[10, 20, 30, 40], [50, 60, 70]]


def test_vllm_plugin_register_graceful_without_or_with_vllm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_LLR_ENABLE", raising=False)
    # Must never crash whether or not vllm is installed in this Python env.
    res = register()
    assert res is None
    methods = register_vllm_speculative_methods()
    try:
        import vllm  # noqa: F401
        from vllm.v1.worker.gpu.spec_decode.speculator_config import (
            get_custom_speculator_config_class,
            registered_speculative_methods,
        )

        assert "llr" in methods
        assert "llr_eagle3" in methods
        assert "llr" in registered_speculative_methods()
        cfg_cls = get_custom_speculator_config_class("llr")
        assert cfg_cls is not None
        assert cfg_cls.base_method == "suffix"
        assert cfg_cls.speculator_class == "llr.plugins.vllm_llr_kernels.LLRSpeculator"
    except ImportError:
        assert methods == []


def test_vllm_companion_plugin_backwards_compat(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_LLR_ENABLE", "1")
    plugin = register()
    assert isinstance(plugin, VLLMSpecDecodeLLRPlugin)
    plugin.on_request_added("req-test-1", [1, 2, 3, 4, 5, 1, 2, 3])
    batches = plugin.prepare_step(["req-test-1"], [3])
    assert "req-test-1" in batches
    plugin.on_request_finished("req-test-1")
