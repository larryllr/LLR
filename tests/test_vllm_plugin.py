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


def test_ast_repo_prompt_builders_and_executable_patch_verifier() -> None:
    """Verify AST-extracted repo prompts never drift (exact symbol match) and AST patch verifier works."""
    import ast
    import sys

    repo_root = pathlib.Path(__file__).resolve().parents[1]
    scripts_dir = str(repo_root / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    import run_heldout_repo_bench as rh
    import run_vllm_concurrent_bench as rv

    ws = rv._build_workspace_repo_prompts(repo_root)
    assert len(ws) == 16
    by_id = {p["id"]: p["prompt"] for p in ws}
    assert "def get_stats(" in by_id["ws_edit_0"]
    assert "def bump_slot_gen(" in by_id["ws_edit_1"]
    assert "def index_file(" in by_id["ws_refactor_0"]
    for p in ws:
        code = rh.extract_code_block(p["prompt"])
        ast.parse(code)  # every extracted snippet must be syntactically valid Python

    # Held-out third-party starlette repo tasks + executable AST verifier
    try:
        import starlette  # noqa: F401
    except ImportError:
        return

    _pkg_dir, _pkg_ver, tasks = rh.build_heldout_repo_tasks("starlette", max_tasks=16)
    assert len(tasks) == 16
    for t in tasks:
        chk_unmod = rh.verify_patch_completion(t["prompt"], t)
        assert chk_unmod["syntax_valid"] and chk_unmod["func_found"] and not chk_unmod["patch_pass"]
    # Verify a real applied rename passes executable AST check
    import re

    t0 = tasks[0]
    assert t0["task_kind"] == "rename_param"
    orig_code = rh.extract_code_block(t0["prompt"])
    patched_code = re.sub(rf"\b{re.escape(t0['old_name'])}\b", t0["new_name"], orig_code)
    chk_ok = rh.verify_patch_completion(f"```python\n{patched_code}\n```", t0)
    assert chk_ok["syntax_valid"] and chk_ok["func_found"] and chk_ok["patch_pass"]

    # Adversarial check: stubbed body and positional (non-kwonly) add_kwarg must fail
    t1 = tasks[1]
    assert t1["task_kind"] == "add_kwarg"
    stub_bad = (
        f"```python\ndef {t1['func_name']}({t1['added_kw']}):\n"
        + "    pass\n" * max(4, t1["orig_stmts"])
        + "    return None\n```"
    )
    chk_bad = rh.verify_patch_completion(stub_bad, t1)
    assert chk_bad["syntax_valid"] and chk_bad["func_found"] and not chk_bad["patch_pass"]
