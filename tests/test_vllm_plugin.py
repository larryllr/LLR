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
    resolve_llr_bool_option,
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
        assert "llr_dflash" in methods
        assert "llr_dspark" in methods
        assert "llr_mtp" in methods
        assert "llr_draft_model" in methods
        assert "llr" in registered_speculative_methods()
        cfg_cls = get_custom_speculator_config_class("llr")
        assert cfg_cls is not None
        assert cfg_cls.base_method == "suffix"
        assert cfg_cls.speculator_class == "llr.plugins.vllm_llr_kernels.LLRSpeculator"

        # Verify all specialized speculator classes import cleanly and inherit from vLLM BaseSpeculator
        from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator
        from llr.plugins.vllm_llr_kernels import (
            LLRDFlashSpeculator,
            LLRDSparkSpeculator,
            LLRDraftModelSpeculator,
            LLREagle3Speculator,
            LLREagleSpeculator,
            LLRMTPSpeculator,
            LLRMultiModuleMTPSpeculator,
            LLRSpeculator,
        )

        for cls in (
            LLRSpeculator,
            LLREagle3Speculator,
            LLREagleSpeculator,
            LLRDraftModelSpeculator,
            LLRMTPSpeculator,
            LLRMultiModuleMTPSpeculator,
            LLRDFlashSpeculator,
            LLRDSparkSpeculator,
        ):
            assert issubclass(cls, BaseSpeculator), f"{cls.__name__} must subclass BaseSpeculator"
    except ImportError:
        assert methods == []


def test_vllm_universal_llr_auto_dispatch_matrix() -> None:
    """Verify universal method='llr' routes cleanly to Zero-Draft, EAGLE-3, DFlash, DSpark, MTP, and Draft LLM."""
    try:
        from types import SimpleNamespace
        from vllm.v1.worker.gpu.spec_decode.speculator_config import (
            DraftModelSpeculatorConfig,
            get_speculator_config_class,
        )
    except ImportError:
        pytest.skip("vllm not installed in this Python environment")

    register_vllm_speculative_methods()
    from llr.plugins.vllm_plugin import (
        LLRDFlashSpeculatorConfig,
        LLRDSparkSpeculatorConfig,
        LLRDraftModelSpeculatorConfig,
        LLREagle3SpeculatorConfig,
        LLRMTPSpeculatorConfig,
        LLRSuffixSpeculatorConfig,
        LLRUniversalSpeculatorConfig,
    )

    def _dummy_target():
        return SimpleNamespace(enforce_eager=True, model="Qwen/Qwen3-8B", model_weights=None)

    # 1. Zero-draft: model=None -> default_model()="suffix" -> LLRSuffixSpeculatorConfig
    sp_zero = SimpleNamespace(
        model="suffix",
        method="suffix",
        custom_method="llr",
        num_speculative_tokens=8,
        speculator_options=None,
        suffix_decoding_max_tree_depth=24,
        suffix_decoding_corpus_tokens=262144,
        suffix_decoding_max_cached_requests=1000,
        suffix_decoding_max_spec_factor=1.0,
        suffix_decoding_min_token_prob=0.1,
        enable_adaptive_verification=False,
        use_local_argmax_reduction=False,
        target_model_config=_dummy_target(),
    )
    LLRUniversalSpeculatorConfig.configure(sp_zero)
    assert sp_zero.custom_method == "llr_suffix"
    assert get_speculator_config_class(sp_zero) is LLRSuffixSpeculatorConfig

    # 2. Auto-detect matrix via mocked DraftModelSpeculatorConfig.configure
    orig_cfg = DraftModelSpeculatorConfig.configure
    try:
        for model_name, det_method, exp_custom, exp_cls in [
            ("Tengyunw/qwen3_8b_eagle3", "eagle3", "llr_eagle3", LLREagle3SpeculatorConfig),
            ("z-lab/Qwen3-8B-DFlash-b16", "dflash", "llr_dflash", LLRDFlashSpeculatorConfig),
            ("org/Qwen3-DSpark", "dspark", "llr_dspark", LLRDSparkSpeculatorConfig),
            ("deepseek-ai/DeepSeek-V3", "mtp", "llr_mtp", LLRMTPSpeculatorConfig),
            ("Qwen/Qwen2.5-0.5B-Instruct", "draft_model", "llr_draft_model", LLRDraftModelSpeculatorConfig),
        ]:
            def _fake_configure(cls, spec, _det=det_method):
                spec.method = _det
                if spec.num_speculative_tokens is None:
                    spec.num_speculative_tokens = 15

            DraftModelSpeculatorConfig.configure = classmethod(_fake_configure)  # type: ignore[assignment]
            sp = SimpleNamespace(
                model=model_name,
                method="suffix",
                custom_method="llr",
                num_speculative_tokens=None,
                quantization=None,
                speculator_options={"quantize_draft_fp8": False, "adaptive_verification": False},
                enable_adaptive_verification=False,
                use_local_argmax_reduction=False,
                target_model_config=_dummy_target(),
                use_multi_module_mtp=lambda: False,
            )
            LLRUniversalSpeculatorConfig.configure(sp)
            assert sp.custom_method == exp_custom, f"{model_name} -> {sp.custom_method}"
            assert get_speculator_config_class(sp) is exp_cls
            assert sp.num_speculative_tokens is not None
    finally:
        DraftModelSpeculatorConfig.configure = orig_cfg  # type: ignore[assignment]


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

    # 1. Verify ALL 8 compliant rename_param patches pass, while stale old_name in body fails
    rename_tasks = [t for t in tasks if t["task_kind"] == "rename_param"]
    addkw_tasks = [t for t in tasks if t["task_kind"] == "add_kwarg"]
    assert len(rename_tasks) == 8 and len(addkw_tasks) == 8

    for t in rename_tasks:
        orig_tree = ast.parse(t["orig_code"])
        fn = orig_tree.body[0]
        assert isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
        for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs:
            if a.arg == t["old_name"]:
                a.arg = t["new_name"]
        for nd in ast.walk(fn):
            if isinstance(nd, ast.Name) and nd.id == t["old_name"]:
                nd.id = t["new_name"]
        ok_code = ast.unparse(orig_tree)
        chk_ok = rh.verify_patch_completion(f"```python\n{ok_code}\n```", t)
        assert chk_ok["syntax_valid"] and chk_ok["func_found"] and chk_ok["patch_pass"], t["id"]

    # Adversarial rename: signature renamed, body still references old_name -> must FAIL
    t0 = rename_tasks[0]
    t0_tree = ast.parse(t0["orig_code"])
    t0_fn = t0_tree.body[0]
    for a in t0_fn.args.args:
        if a.arg == t0["old_name"]:
            a.arg = t0["new_name"]
    t0_fn.body.insert(0, ast.parse(f"_ = {t0['new_name']}; __ = {t0['new_name']}").body[0])
    chk_stale = rh.verify_patch_completion(f"```python\n{ast.unparse(t0_tree)}\n```", t0)
    assert chk_stale["syntax_valid"] and chk_stale["func_found"] and not chk_stale["patch_pass"]

    # Adversarial rename: compliant rename + unrequested extra required positional arg -> must FAIL
    t0_extra = ast.parse(t0["orig_code"])
    for a in t0_extra.body[0].args.posonlyargs + t0_extra.body[0].args.args + t0_extra.body[0].args.kwonlyargs:
        if a.arg == t0["old_name"]:
            a.arg = t0["new_name"]
    for nd in ast.walk(t0_extra.body[0]):
        if isinstance(nd, ast.Name) and nd.id == t0["old_name"]:
            nd.id = t0["new_name"]
    t0_extra.body[0].args.args.insert(0, ast.arg(arg="unrequested_req_arg"))
    chk_extra_pos = rh.verify_patch_completion(f"```python\n{ast.unparse(t0_extra)}\n```", t0)
    assert chk_extra_pos["syntax_valid"] and chk_extra_pos["func_found"] and not chk_extra_pos["patch_pass"]

    # 2. Verify ALL 8 compliant add_kwarg (`*, <kw>: bool = False`, unchanged body) patches pass
    for t in addkw_tasks:
        orig_tree = ast.parse(t["orig_code"])
        fn = orig_tree.body[0]
        assert isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
        fn.args.kwonlyargs.append(ast.arg(arg=t["added_kw"], annotation=ast.Name(id="bool", ctx=ast.Load())))
        fn.args.kw_defaults.append(ast.Constant(value=False))
        ok_code = ast.unparse(orig_tree)
        chk_ok = rh.verify_patch_completion(f"```python\n{ok_code}\n```", t)
        assert chk_ok["syntax_valid"] and chk_ok["func_found"] and chk_ok["patch_pass"], t["id"]

    # Adversarial add_kwarg: wrong default (`= None`), extra unrequested kwonly arg, positional arg/stub -> ALL FAIL
    t1 = addkw_tasks[0]
    t1_none = ast.parse(t1["orig_code"])
    t1_none.body[0].args.kwonlyargs.append(ast.arg(arg=t1["added_kw"], annotation=ast.Name(id="bool", ctx=ast.Load())))
    t1_none.body[0].args.kw_defaults.append(ast.Constant(value=None))
    chk_none = rh.verify_patch_completion(f"```python\n{ast.unparse(t1_none)}\n```", t1)
    assert chk_none["syntax_valid"] and chk_none["func_found"] and not chk_none["patch_pass"]

    t1_extra_kw = ast.parse(t1["orig_code"])
    t1_extra_kw.body[0].args.kwonlyargs.append(ast.arg(arg=t1["added_kw"], annotation=ast.Name(id="bool", ctx=ast.Load())))
    t1_extra_kw.body[0].args.kw_defaults.append(ast.Constant(value=False))
    t1_extra_kw.body[0].args.kwonlyargs.append(ast.arg(arg="unrequested_kw"))
    t1_extra_kw.body[0].args.kw_defaults.append(None)
    chk_extra_kw = rh.verify_patch_completion(f"```python\n{ast.unparse(t1_extra_kw)}\n```", t1)
    assert chk_extra_kw["syntax_valid"] and chk_extra_kw["func_found"] and not chk_extra_kw["patch_pass"]

    stub_bad = (
        f"```python\ndef {t1['func_name']}({t1['added_kw']}):\n"
        + "    pass\n" * max(4, t1["orig_stmts"])
        + "    return None\n```"
    )
    chk_bad = rh.verify_patch_completion(stub_bad, t1)
    assert chk_bad["syntax_valid"] and chk_bad["func_found"] and not chk_bad["patch_pass"]

    # 3. Verify reproducible 4-request block bootstrap on archived online Poisson JSON (no httpx import needed)
    poisson_json = repo_root / "outputs_l4_paper" / "l4_vllm_online_poisson.json"
    if poisson_json.exists():
        import run_vllm_online_poisson_bench as rp

        assert "httpx" not in sys.modules or not hasattr(rp, "httpx")
        po = json.loads(poisson_json.read_text(encoding="utf-8-sig"))
        b2 = [r["e2e_ms"] for r in po["results"]["suffix_k8"]["2.0"]["requests"]]
        c2 = [r["e2e_ms"] for r in po["results"]["llr_shared_k8"]["2.0"]["requests"]]
        ci2 = rp._block_bootstrap_ci_mean_ratio(b2, c2, block_size=4, n_boot=10000, seed=20261130)
        assert ci2["ratio"] == 1.1162 and ci2["ci95_low"] == 0.98 and ci2["ci95_high"] == 1.2071
        b4 = [r["e2e_ms"] for r in po["results"]["suffix_k8"]["4.0"]["requests"]]
        c4 = [r["e2e_ms"] for r in po["results"]["llr_shared_k8"]["4.0"]["requests"]]
        ci4 = rp._block_bootstrap_ci_mean_ratio(b4, c4, block_size=4, n_boot=10000, seed=20261130)
        assert ci4["ratio"] == 1.1864 and ci4["ci95_low"] == 1.1587 and ci4["ci95_high"] == 1.2225


def test_vllm_bool_option_env_and_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify VLLM_LLR_ENABLE_REGRAFT / NGRAM_BANK / TENANT_ISOLATION env vars and speculator_options precedence."""
    for env_k in ("VLLM_LLR_ENABLE_REGRAFT", "VLLM_LLR_ENABLE_NGRAM_BANK", "VLLM_LLR_TENANT_ISOLATION"):
        monkeypatch.delenv(env_k, raising=False)

    # Defaults when neither opts nor env set
    assert resolve_llr_bool_option({}, "enable_regraft", "VLLM_LLR_ENABLE_REGRAFT", True) is True
    assert resolve_llr_bool_option({}, "enable_ngram_bank", "VLLM_LLR_ENABLE_NGRAM_BANK", True) is True
    assert resolve_llr_bool_option({}, "tenant_isolation", "VLLM_LLR_TENANT_ISOLATION", False) is False

    # Env vars take effect when speculator_options omits the key
    monkeypatch.setenv("VLLM_LLR_ENABLE_REGRAFT", "0")
    monkeypatch.setenv("VLLM_LLR_ENABLE_NGRAM_BANK", "false")
    monkeypatch.setenv("VLLM_LLR_TENANT_ISOLATION", "1")
    assert resolve_llr_bool_option({}, "enable_regraft", "VLLM_LLR_ENABLE_REGRAFT", True) is False
    assert resolve_llr_bool_option({}, "enable_ngram_bank", "VLLM_LLR_ENABLE_NGRAM_BANK", True) is False
    assert resolve_llr_bool_option({}, "tenant_isolation", "VLLM_LLR_TENANT_ISOLATION", False) is True

    # Explicit speculator_options overrides env var cleanly
    assert resolve_llr_bool_option({"enable_regraft": True}, "enable_regraft", "VLLM_LLR_ENABLE_REGRAFT", True) is True
    assert resolve_llr_bool_option({"enable_ngram_bank": True}, "enable_ngram_bank", "VLLM_LLR_ENABLE_NGRAM_BANK", True) is True
    assert resolve_llr_bool_option({"tenant_isolation": False}, "tenant_isolation", "VLLM_LLR_TENANT_ISOLATION", False) is False

    # None in opts falls back to env var
    assert resolve_llr_bool_option({"enable_regraft": None}, "enable_regraft", "VLLM_LLR_ENABLE_REGRAFT", True) is False
