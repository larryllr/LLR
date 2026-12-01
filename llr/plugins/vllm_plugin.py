"""Official Zero-Patch Universal vLLM V1 General Plugin for LLR (Lossless Logit Regrafting).

Registered automatically via ``pyproject.toml`` entry point::

    [project.entry-points."vllm.general_plugins"]
    llr = "llr.plugins.vllm_plugin:register"

One Single Universal Method Name (``method="llr"``) — Zero Source Patches:

    pip install llr-spec

    # 1. Zero-Extra-VRAM GPU LLR (works on ANY model: Qwen3, Llama-3, DeepSeek, Gemma, ...):
    vllm serve Qwen/Qwen3-8B \\
        --speculative-config '{"method": "llr", "num_speculative_tokens": 8}'

    # 2. EAGLE-3 / EAGLE + GPU LLR (auto-detected from checkpoint):
    vllm serve Qwen/Qwen3-8B \\
        --speculative-config '{"method": "llr", "model": "Tengyunw/qwen3_8b_eagle3", "num_speculative_tokens": 8}'

    # 3. DFlash / DSpark Parallel Block-Diffusion + GPU LLR (auto-detected):
    vllm serve Qwen/Qwen3-8B \\
        --speculative-config '{"method": "llr", "model": "z-lab/Qwen3-8B-DFlash-b16"}'

    # 4. Built-in MTP (DeepSeek-V3 / Qwen3-Next / GLM) + GPU LLR:
    vllm serve <mtp-model> \\
        --speculative-config '{"method": "llr", "model": "mtp", "num_speculative_tokens": 3}'

    # 5. Any Standalone Small Draft LLM + GPU LLR (auto-detected):
    vllm serve Qwen/Qwen2.5-7B-Instruct \\
        --speculative-config '{"method": "llr", "model": "Qwen/Qwen2.5-0.5B-Instruct", "num_speculative_tokens": 8}'

    # Optional environment controls:
    #   VLLM_LLR_CORPUS_PATH=/path/to/repo.llr.json   (pre-warm GPU suffix + 3-gram bank)
    #   VLLM_LLR_TENANT_ISOLATION=1                   (strict per-request bank/corpus isolation)
    #   VLLM_LLR_ADAPTIVE_VERIFICATION=0|1            (override auto adaptive verification)
    #   VLLM_LLR_QUANTIZE_DRAFT_FP8=0|1               (override SM89 FP8 draft quantization)
    #   VLLM_LLR_EAGLE_STEPS=5                        (override AR neural draft step cap)
    #   VLLM_LLR_ENABLE=1                             (also activates companion Python proposer)

Backwards compatibility: ``method="llr_eagle3"`` remains registered as an alias.

Important: this config/registration module stays lightweight and NEVER imports
Triton kernels at module import time; vLLM resolves ``speculator_class`` lazily
only inside GPU worker processes when ``method="llr"`` is requested.
"""

from __future__ import annotations

import logging
import os
import pathlib
import re
from typing import Any

import torch

from ..config import LLRConfig
from ..serving import LLRProposalBatch, VLLMLLRProposer
from ..suffix_bank import CorpusSuffixIndex
from ..tree import DraftTree

logger = logging.getLogger("llr.plugins.vllm")

# ==============================================================================
# Native vLLM V1 SpeculatorConfig Registration (Universal `method="llr"`)
# ==============================================================================

_VLLM_METHODS_REGISTERED: bool = False


def _parse_bool_env(name: str) -> bool | None:
    raw = os.environ.get(name, "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    return None


def resolve_llr_bool_option(
    opts: dict[str, Any],
    key: str,
    env_name: str,
    default: bool,
) -> bool:
    """Resolve a boolean LLR speculator option: ``speculator_options[key]`` > env var > default."""
    if key in opts and opts[key] is not None:
        return bool(opts[key])
    env_val = _parse_bool_env(env_name)
    if env_val is not None:
        return env_val
    return default


def _infer_parallel_num_spec_tokens(model_str: str) -> int | None:
    """Infer default num_speculative_tokens for DFlash/DSpark checkpoints when omitted."""
    low = model_str.lower()
    m = re.search(r"[-_]b(\d+)(?:$|[-_/])", low)
    if m:
        bs = int(m.group(1))
        if bs >= 2:
            # DFlash uses 1 anchor + (block_size - 1) mask tokens; DSpark predicts full block.
            return bs if "dspark" in low else (bs - 1)
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(model_str, trust_remote_code=False)
        dcfg = getattr(cfg, "dflash_config", None) or {}
        bs = dcfg.get("block_size", getattr(cfg, "block_size", None))
        if bs is not None and int(bs) >= 2:
            return int(bs) if "dspark" in low else (int(bs) - 1)
    except Exception:
        pass
    if "dflash" in low:
        return 15
    if "dspark" in low:
        return 16
    return None


def _maybe_enable_fp8_draft(spec: Any, opts: dict[str, Any], *, default_on: bool) -> bool:
    """Enable SM89+ online FP8 quantization on eligible draft models; returns True if modified."""
    env_fp8 = _parse_bool_env("VLLM_LLR_QUANTIZE_DRAFT_FP8")
    want_fp8 = env_fp8 if env_fp8 is not None else bool(opts.get("quantize_draft_fp8", default_on))
    if not want_fp8 or getattr(spec, "quantization", None) is not None or not torch.cuda.is_available():
        return False
    try:
        major, minor = torch.cuda.get_device_capability()
        if major * 10 + minor >= 89:
            spec.quantization = "fp8_per_channel"
            return True
    except Exception:
        pass
    return False


def _maybe_enable_dynamic_batch_schedule(
    spec: Any,
    opts: dict[str, Any],
    *,
    is_zero_draft: bool = False,
) -> None:
    """Auto-configure uniform-batch dynamic K scaling (`num_speculative_tokens_per_batch_size`).

    Works natively with FlashAttentionBackend (UNIFORM_BATCH FULL CUDA graphs) on EVERY GPU
    (L4, RTX 4080, A100, H100, B200): keeps full K (e.g. 8..16) at low/medium concurrency
    (B=1..8) for peak interactive & repo/JSON burst speed, while stepping K down at heavy
    saturation (B>=9 -> 5, B>=17 -> 4) so ONE universal `method="llr"` wins across both
    interactive and saturated online Poisson loads without manual K tuning.
    """
    env_ds = _parse_bool_env("VLLM_LLR_DYNAMIC_SCHEDULE")
    if env_ds is not None:
        want_ds = env_ds
    elif "dynamic_batch_schedule" in opts:
        want_ds = bool(opts["dynamic_batch_schedule"])
    else:
        # Zero-draft has zero neural draft cost and benefits from full-K corpus bursts even at B>=17;
        # neural AR drafters (EAGLE-3 / EAGLE / MTP / Draft LLM) gain strongly from stepping K down at saturation.
        want_ds = not is_zero_draft

    if not want_ds:
        return
    if getattr(spec, "num_speculative_tokens_per_batch_size", None) is not None:
        return
    if getattr(spec, "enable_adaptive_verification", False):
        return
    k = getattr(spec, "num_speculative_tokens", None)
    if k is None or int(k) < 6:
        return
    k_int = int(k)
    mid_k = min(k_int, 5)
    high_k = min(k_int, 4 if not is_zero_draft else 4)
    if high_k >= k_int:
        return
    spec.num_speculative_tokens_per_batch_size = [
        (1, 8, k_int),
        (9, 16, mid_k),
        (17, 1024, high_k),
    ]


def _maybe_enable_adaptive_verification(
    spec: Any,
    opts: dict[str, Any],
    *,
    default_on: bool = False,
) -> None:
    """Enable vLLM V1 native GPU AdaptiveVerificationManager when explicitly requested or on SM90+/TRITON_ATTN.

    Note: FlashAttentionBackend on SM < 90 (FA2 on Ada/Ampere) supports UNIFORM_BATCH CUDA graphs
    only and rejects varlen decode graphs required by AdaptiveVerificationManager, so we default
    to uniform dynamic batch-size K scaling there and activate AdaptiveVerificationManager only
    when requested or when the backend supports varlen decode CUDA graphs.
    """
    env_av = _parse_bool_env("VLLM_LLR_ADAPTIVE_VERIFICATION")
    if env_av is not None:
        want_av = env_av
    elif "adaptive_verification" in opts:
        want_av = bool(opts["adaptive_verification"])
    else:
        want_av = default_on

    if not want_av:
        return
    if getattr(spec, "enable_adaptive_verification", False):
        return
    if getattr(spec, "use_local_argmax_reduction", False):
        return
    target_cfg = getattr(spec, "target_model_config", None)
    if target_cfg is not None and getattr(target_cfg, "enforce_eager", False):
        return
    if not torch.cuda.is_available():
        return
    spec.enable_adaptive_verification = True


def _build_vllm_speculator_configs() -> dict[str, type[Any]] | None:
    """Lazily define all universal LLR SpeculatorConfig subclasses when vLLM is installed."""
    try:
        from vllm.v1.worker.gpu.spec_decode.eagle.config import (
            Eagle3SpeculatorConfig,
            EagleSpeculatorConfig,
        )
        from vllm.v1.worker.gpu.spec_decode.speculator_config import DraftModelSpeculatorConfig
        from vllm.v1.worker.gpu.spec_decode.suffix.config import SuffixSpeculatorConfig
    except Exception:
        return None

    # Optional vLLM 0.34+ built-in speculator configs (gracefully guarded for older vLLM versions).
    try:
        from vllm.v1.worker.gpu.spec_decode.standalone_ar.config import StandaloneARSpeculatorConfig
    except Exception:
        StandaloneARSpeculatorConfig = None  # type: ignore[assignment,misc]

    try:
        from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
    except Exception:
        DFlashSpeculatorConfig = None  # type: ignore[assignment,misc]

    try:
        from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig
    except Exception:
        DSparkSpeculatorConfig = None  # type: ignore[assignment,misc]

    try:
        from vllm.v1.worker.gpu.spec_decode.mtp.config import MTPSpeculatorConfig
    except Exception:
        MTPSpeculatorConfig = None  # type: ignore[assignment,misc]

    try:
        from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.config import (
            MultiModuleMTPSpeculatorConfig,
        )
    except Exception:
        MultiModuleMTPSpeculatorConfig = None  # type: ignore[assignment,misc]

    configs: dict[str, type[Any]] = {}

    # 1. Zero-Draft GPU LLR (Suffix + 3-Way Regraft + Rolling Tail + GPU 3-Gram Bank)
    class LLRSuffixSpeculatorConfig(SuffixSpeculatorConfig):
        """Zero-extra-VRAM GPU Triton LLR speculator (works on ANY LLM)."""

        base_method = "suffix"
        speculator_class = "llr.plugins.vllm_llr_kernels.LLRSpeculator"
        prefer_dense_token_history = True
        adaptive_verification_uses_draft_logits = False
        supported_options = frozenset({"speculator_options"})

        @classmethod
        def configure(cls, spec: Any) -> None:
            opts = dict(getattr(spec, "speculator_options", None) or {})
            super().configure(spec)
            _maybe_enable_adaptive_verification(spec, opts, default_on=False)
            _maybe_enable_dynamic_batch_schedule(spec, opts, is_zero_draft=True)

    configs["llr_suffix"] = LLRSuffixSpeculatorConfig

    # 2. EAGLE-3 + GPU LLR
    class LLREagle3SpeculatorConfig(Eagle3SpeculatorConfig):
        """Neural EAGLE-3 + Ultimate GPU Triton LLR (FP8 Draft + Zero-Sync + Adaptive Verify)."""

        base_method = "eagle3"
        speculator_class = "llr.plugins.vllm_llr_kernels.LLREagle3Speculator"
        prefer_dense_token_history = True
        adaptive_verification_uses_draft_logits = True
        supported_options = Eagle3SpeculatorConfig.supported_options | frozenset(
            {"quantization", "speculator_options"}
        )

        @classmethod
        def configure(cls, spec: Any) -> None:
            opts = dict(getattr(spec, "speculator_options", None) or {})
            if getattr(spec, "num_speculative_tokens", None) is None:
                spec.num_speculative_tokens = 8
            _maybe_enable_fp8_draft(spec, opts, default_on=True)
            super().configure(spec)
            _maybe_enable_adaptive_verification(spec, opts, default_on=False)
            _maybe_enable_dynamic_batch_schedule(spec, opts, is_zero_draft=False)

    configs["llr_eagle3"] = LLREagle3SpeculatorConfig

    # 3. EAGLE (v1/v2) + GPU LLR
    class LLREagleSpeculatorConfig(EagleSpeculatorConfig):
        """Neural EAGLE + Ultimate GPU Triton LLR."""

        base_method = "eagle"
        speculator_class = "llr.plugins.vllm_llr_kernels.LLREagleSpeculator"
        prefer_dense_token_history = True
        adaptive_verification_uses_draft_logits = True
        supported_options = EagleSpeculatorConfig.supported_options | frozenset(
            {"quantization", "speculator_options"}
        )

        @classmethod
        def configure(cls, spec: Any) -> None:
            opts = dict(getattr(spec, "speculator_options", None) or {})
            if getattr(spec, "num_speculative_tokens", None) is None:
                spec.num_speculative_tokens = 8
            _maybe_enable_fp8_draft(spec, opts, default_on=True)
            super().configure(spec)
            _maybe_enable_adaptive_verification(spec, opts, default_on=False)
            _maybe_enable_dynamic_batch_schedule(spec, opts, is_zero_draft=False)

    configs["llr_eagle"] = LLREagleSpeculatorConfig

    # 4. Standalone Small Draft LLM + GPU LLR
    if StandaloneARSpeculatorConfig is not None:

        class LLRDraftModelSpeculatorConfig(StandaloneARSpeculatorConfig):  # type: ignore[misc,valid-type]
            """Any Standalone Small Draft LLM (e.g. Qwen2.5-0.5B, Llama-3.2-1B) + GPU LLR."""

            base_method = "draft_model"
            speculator_class = "llr.plugins.vllm_llr_kernels.LLRDraftModelSpeculator"
            prefer_dense_token_history = True
            adaptive_verification_uses_draft_logits = True
            supported_options = StandaloneARSpeculatorConfig.supported_options | frozenset(
                {"quantization", "speculator_options"}
            )

            @classmethod
            def configure(cls, spec: Any) -> None:
                opts = dict(getattr(spec, "speculator_options", None) or {})
                if getattr(spec, "num_speculative_tokens", None) is None:
                    spec.num_speculative_tokens = 8
                _maybe_enable_fp8_draft(spec, opts, default_on=False)
                super().configure(spec)
                _maybe_enable_adaptive_verification(spec, opts, default_on=False)
                _maybe_enable_dynamic_batch_schedule(spec, opts, is_zero_draft=False)

        configs["llr_draft_model"] = LLRDraftModelSpeculatorConfig

    # 5. DFlash Parallel Block-Diffusion + GPU LLR
    if DFlashSpeculatorConfig is not None:

        class LLRDFlashSpeculatorConfig(DFlashSpeculatorConfig):  # type: ignore[misc,valid-type]
            """DFlash Parallel Block-Diffusion Speculator + Zero-Sync GPU LLR Overlay."""

            base_method = "dflash"
            speculator_class = "llr.plugins.vllm_llr_kernels.LLRDFlashSpeculator"
            prefer_dense_token_history = True
            adaptive_verification_uses_draft_logits = True
            supported_options = DFlashSpeculatorConfig.supported_options | frozenset(
                {"quantization", "speculator_options"}
            )

            @classmethod
            def configure(cls, spec: Any) -> None:
                opts = dict(getattr(spec, "speculator_options", None) or {})
                if getattr(spec, "num_speculative_tokens", None) is None and getattr(spec, "model", None):
                    inferred = _infer_parallel_num_spec_tokens(str(spec.model))
                    if inferred is not None:
                        spec.num_speculative_tokens = inferred
                _maybe_enable_fp8_draft(spec, opts, default_on=False)
                super().configure(spec)
                _maybe_enable_adaptive_verification(spec, opts, default_on=False)

        configs["llr_dflash"] = LLRDFlashSpeculatorConfig

    # 6. DSpark Parallel Block Speculator + GPU LLR
    if DSparkSpeculatorConfig is not None:

        class LLRDSparkSpeculatorConfig(DSparkSpeculatorConfig):  # type: ignore[misc,valid-type]
            """DSpark Parallel Speculator + Zero-Sync GPU LLR Overlay."""

            base_method = "dspark"
            speculator_class = "llr.plugins.vllm_llr_kernels.LLRDSparkSpeculator"
            prefer_dense_token_history = True
            adaptive_verification_uses_draft_logits = False
            supported_options = DSparkSpeculatorConfig.supported_options | frozenset(
                {"quantization", "speculator_options"}
            )

            @classmethod
            def configure(cls, spec: Any) -> None:
                opts = dict(getattr(spec, "speculator_options", None) or {})
                if getattr(spec, "num_speculative_tokens", None) is None and getattr(spec, "model", None):
                    inferred = _infer_parallel_num_spec_tokens(str(spec.model))
                    if inferred is not None:
                        spec.num_speculative_tokens = inferred
                _maybe_enable_fp8_draft(spec, opts, default_on=False)
                super().configure(spec)
                _maybe_enable_adaptive_verification(spec, opts, default_on=False)

        configs["llr_dspark"] = LLRDSparkSpeculatorConfig

    # 7. Built-in MTP (DeepSeek-V3 / Qwen3-Next / GLM / MiMo) + GPU LLR
    if MTPSpeculatorConfig is not None:

        class LLRMTPSpeculatorConfig(MTPSpeculatorConfig):  # type: ignore[misc,valid-type]
            """Built-in Multi-Token Prediction (MTP) + GPU LLR."""

            base_method = "mtp"
            speculator_class = "llr.plugins.vllm_llr_kernels.LLRMTPSpeculator"
            prefer_dense_token_history = True
            adaptive_verification_uses_draft_logits = True
            supported_options = MTPSpeculatorConfig.supported_options | frozenset(
                {"quantization", "speculator_options"}
            )

            @classmethod
            def configure(cls, spec: Any) -> None:
                opts = dict(getattr(spec, "speculator_options", None) or {})
                if getattr(spec, "num_speculative_tokens", None) is None:
                    spec.num_speculative_tokens = 3
                super().configure(spec)
                _maybe_enable_adaptive_verification(spec, opts, default_on=False)
                _maybe_enable_dynamic_batch_schedule(spec, opts, is_zero_draft=False)

        configs["llr_mtp"] = LLRMTPSpeculatorConfig

    if MultiModuleMTPSpeculatorConfig is not None:

        class LLRMultiModuleMTPSpeculatorConfig(MultiModuleMTPSpeculatorConfig):  # type: ignore[misc,valid-type]
            """Multi-Module MTP + Zero-Sync GPU LLR Overlay."""

            base_method = "mtp"
            speculator_class = "llr.plugins.vllm_llr_kernels.LLRMultiModuleMTPSpeculator"
            prefer_dense_token_history = True
            adaptive_verification_uses_draft_logits = True
            supported_options = MultiModuleMTPSpeculatorConfig.supported_options | frozenset(
                {"quantization", "speculator_options"}
            )

            @classmethod
            def configure(cls, spec: Any) -> None:
                opts = dict(getattr(spec, "speculator_options", None) or {})
                if getattr(spec, "num_speculative_tokens", None) is None:
                    spec.num_speculative_tokens = 3
                super().configure(spec)
                _maybe_enable_adaptive_verification(spec, opts, default_on=False)
                _maybe_enable_dynamic_batch_schedule(spec, opts, is_zero_draft=False)

        configs["llr_multi_module_mtp"] = LLRMultiModuleMTPSpeculatorConfig

    # 8. ONE SINGLE UNIVERSAL ENTRY POINT: `method="llr"`
    all_supported: set[str] = {"draft_lm_head_quantization", "quantization", "speculator_options"}
    for c in configs.values():
        all_supported.update(getattr(c, "supported_options", ()))

    class LLRUniversalSpeculatorConfig(SuffixSpeculatorConfig):
        """Universal auto-dispatching LLR config for ``method="llr"``.

        Automatically routes to the optimal LLR GPU speculator based on ``spec.model``:
        - No ``model`` (or ``"suffix"``) -> Zero-Extra-VRAM ``LLRSpeculator``
        - EAGLE-3 / EAGLE checkpoint     -> ``LLREagle3Speculator`` / ``LLREagleSpeculator``
        - DFlash / DSpark checkpoint     -> ``LLRDFlashSpeculator`` / ``LLRDSparkSpeculator``
        - MTP checkpoint / ``"mtp"``     -> ``LLRMTPSpeculator`` / ``LLRMultiModuleMTPSpeculator``
        - Any standalone small draft LLM -> ``LLRDraftModelSpeculator``
        """

        base_method = "suffix"
        speculator_class = "llr.plugins.vllm_llr_kernels.LLRSpeculator"
        prefer_dense_token_history = True
        adaptive_verification_uses_draft_logits = False
        supported_options = frozenset(all_supported)

        @classmethod
        def default_model(cls, spec: Any) -> str | None:
            # Invoked by vLLM ONLY when spec.model is None.
            opts = dict(getattr(spec, "speculator_options", None) or {})
            if str(opts.get("backend", "")).strip().lower() == "mtp" and MTPSpeculatorConfig is not None:
                return MTPSpeculatorConfig.default_model(spec)
            return "suffix"

        @classmethod
        def configure(cls, spec: Any) -> None:
            opts = dict(getattr(spec, "speculator_options", None) or {})
            backend_hint = str(opts.get("backend", "") or "").strip().lower()
            raw_model = getattr(spec, "model", None)
            model_str = str(raw_model).strip() if raw_model is not None else ""
            model_lower = model_str.lower()

            # Case 1: Explicit or shorthand built-in MTP
            if (backend_hint == "mtp" or model_lower == "mtp") and "llr_mtp" in configs:
                if model_lower in ("", "suffix", "llr", "mtp") and MTPSpeculatorConfig is not None:
                    spec.model = MTPSpeculatorConfig.default_model(spec)
                spec.method = "mtp"
                spec.custom_method = "llr_mtp"
                configs["llr_mtp"].configure(spec)
                if (
                    "llr_multi_module_mtp" in configs
                    and hasattr(spec, "use_multi_module_mtp")
                    and spec.use_multi_module_mtp()
                ):
                    spec.custom_method = "llr_multi_module_mtp"
                return

            # Case 2: Zero-Draft GPU LLR (no draft model provided)
            if backend_hint == "suffix" or model_lower in ("", "suffix", "llr"):
                spec.model = "suffix"
                spec.method = "suffix"
                spec.custom_method = "llr_suffix"
                configs["llr_suffix"].configure(spec)
                return

            # Case 3: Explicit backend override for a provided draft checkpoint
            explicit_map = {
                "eagle3": "llr_eagle3",
                "eagle": "llr_eagle",
                "dflash": "llr_dflash",
                "dspark": "llr_dspark",
                "draft_model": "llr_draft_model",
            }
            if backend_hint in explicit_map and explicit_map[backend_hint] in configs:
                target_name = explicit_map[backend_hint]
                target_cls = configs[target_name]
                spec.method = target_cls.base_method
                spec.custom_method = target_name
                target_cls.configure(spec)
                return

            # Case 4: Auto-detect draft checkpoint family via vLLM's native detector!
            # DFlash/DSpark infer num_speculative_tokens from their checkpoint block size;
            # EAGLE/MTP/standalone draft models default to K=8 if the user omitted it.
            likely_parallel = ("dflash" in model_lower) or ("dspark" in model_lower)
            if getattr(spec, "num_speculative_tokens", None) is None:
                if likely_parallel:
                    inferred_k = _infer_parallel_num_spec_tokens(model_str)
                    if inferred_k is not None:
                        spec.num_speculative_tokens = inferred_k
                else:
                    spec.num_speculative_tokens = 8

            # Pre-enable SM89 FP8 when checkpoint name indicates EAGLE/EAGLE-3 so
            # DraftModelSpeculatorConfig builds the draft ModelConfig once with FP8.
            pre_eagle = ("eagle" in model_lower) and not likely_parallel
            if pre_eagle:
                _maybe_enable_fp8_draft(spec, opts, default_on=True)

            spec.method = None
            spec.custom_method = None
            DraftModelSpeculatorConfig.configure(spec)
            detected = getattr(spec, "method", None) or "draft_model"

            if detected == "eagle3":
                spec.method = "eagle3"
                spec.custom_method = "llr_eagle3"
                if _maybe_enable_fp8_draft(spec, opts, default_on=True):
                    configs["llr_eagle3"].configure(spec)
                else:
                    _maybe_enable_adaptive_verification(spec, opts, default_on=False)
                    _maybe_enable_dynamic_batch_schedule(spec, opts, is_zero_draft=False)
            elif detected == "eagle":
                spec.method = "eagle"
                spec.custom_method = "llr_eagle"
                if _maybe_enable_fp8_draft(spec, opts, default_on=True):
                    configs["llr_eagle"].configure(spec)
                else:
                    _maybe_enable_adaptive_verification(spec, opts, default_on=False)
                    _maybe_enable_dynamic_batch_schedule(spec, opts, is_zero_draft=False)
            elif detected == "dflash" and "llr_dflash" in configs:
                spec.method = "dflash"
                spec.custom_method = "llr_dflash"
                _maybe_enable_adaptive_verification(spec, opts, default_on=False)
            elif detected == "dspark" and "llr_dspark" in configs:
                spec.method = "dspark"
                spec.custom_method = "llr_dspark"
                _maybe_enable_adaptive_verification(spec, opts, default_on=False)
            elif detected == "mtp" and "llr_mtp" in configs:
                spec.method = "mtp"
                if (
                    "llr_multi_module_mtp" in configs
                    and hasattr(spec, "use_multi_module_mtp")
                    and spec.use_multi_module_mtp()
                ):
                    spec.custom_method = "llr_multi_module_mtp"
                else:
                    spec.custom_method = "llr_mtp"
                    _maybe_enable_dynamic_batch_schedule(spec, opts, is_zero_draft=False)
                _maybe_enable_adaptive_verification(spec, opts, default_on=False)
            elif "llr_draft_model" in configs:
                spec.method = "draft_model"
                spec.custom_method = "llr_draft_model"
                _maybe_enable_adaptive_verification(spec, opts, default_on=False)
                _maybe_enable_dynamic_batch_schedule(spec, opts, is_zero_draft=False)
            else:
                # Fallback if StandaloneARSpeculatorConfig unavailable on older vLLM
                spec.method = detected
                spec.custom_method = None

            logger.info(
                "LLR universal method='llr' auto-dispatched model=%r -> backend=%s (K=%s, fp8=%s, adaptive=%s).",
                spec.model,
                spec.custom_method or spec.method,
                getattr(spec, "num_speculative_tokens", None),
                getattr(spec, "quantization", None),
                getattr(spec, "enable_adaptive_verification", False),
            )

    configs["llr"] = LLRUniversalSpeculatorConfig
    return configs


_CACHED_CONFIGS = _build_vllm_speculator_configs()
if _CACHED_CONFIGS is not None:
    LLRUniversalSpeculatorConfig = _CACHED_CONFIGS["llr"]
    LLRSuffixSpeculatorConfig = _CACHED_CONFIGS["llr_suffix"]
    LLRSpeculatorConfig = LLRSuffixSpeculatorConfig  # backwards-compatible alias
    LLREagle3SpeculatorConfig = _CACHED_CONFIGS["llr_eagle3"]
    LLREagleSpeculatorConfig = _CACHED_CONFIGS["llr_eagle"]
    LLRDraftModelSpeculatorConfig = _CACHED_CONFIGS.get("llr_draft_model")
    LLRDFlashSpeculatorConfig = _CACHED_CONFIGS.get("llr_dflash")
    LLRDSparkSpeculatorConfig = _CACHED_CONFIGS.get("llr_dspark")
    LLRMTPSpeculatorConfig = _CACHED_CONFIGS.get("llr_mtp")
    LLRMultiModuleMTPSpeculatorConfig = _CACHED_CONFIGS.get("llr_multi_module_mtp")
else:
    LLRUniversalSpeculatorConfig = None  # type: ignore[assignment,misc]
    LLRSuffixSpeculatorConfig = None  # type: ignore[assignment,misc]
    LLRSpeculatorConfig = None  # type: ignore[assignment,misc]
    LLREagle3SpeculatorConfig = None  # type: ignore[assignment,misc]
    LLREagleSpeculatorConfig = None  # type: ignore[assignment,misc]
    LLRDraftModelSpeculatorConfig = None  # type: ignore[assignment,misc]
    LLRDFlashSpeculatorConfig = None  # type: ignore[assignment,misc]
    LLRDSparkSpeculatorConfig = None  # type: ignore[assignment,misc]
    LLRMTPSpeculatorConfig = None  # type: ignore[assignment,misc]
    LLRMultiModuleMTPSpeculatorConfig = None  # type: ignore[assignment,misc]

_CONFIG_EXPORT_NAMES: dict[str, str] = {
    "llr": "llr.plugins.vllm_plugin.LLRUniversalSpeculatorConfig",
    "llr_suffix": "llr.plugins.vllm_plugin.LLRSuffixSpeculatorConfig",
    "llr_eagle3": "llr.plugins.vllm_plugin.LLREagle3SpeculatorConfig",
    "llr_eagle": "llr.plugins.vllm_plugin.LLREagleSpeculatorConfig",
    "llr_draft_model": "llr.plugins.vllm_plugin.LLRDraftModelSpeculatorConfig",
    "llr_dflash": "llr.plugins.vllm_plugin.LLRDFlashSpeculatorConfig",
    "llr_dspark": "llr.plugins.vllm_plugin.LLRDSparkSpeculatorConfig",
    "llr_mtp": "llr.plugins.vllm_plugin.LLRMTPSpeculatorConfig",
    "llr_multi_module_mtp": "llr.plugins.vllm_plugin.LLRMultiModuleMTPSpeculatorConfig",
}


def register_vllm_speculative_methods() -> list[str]:
    """Register universal ``method='llr'`` (plus specialized backends & legacy aliases) with vLLM V1."""
    global _VLLM_METHODS_REGISTERED
    registered: list[str] = []
    if _CACHED_CONFIGS is None:
        return registered
    try:
        from vllm.v1.worker.gpu.spec_decode.speculator_config import (
            register_speculative_method,
            registered_speculative_methods,
        )
    except Exception:
        return registered

    existing = set(registered_speculative_methods())
    for method_name, qualname in _CONFIG_EXPORT_NAMES.items():
        if method_name not in _CACHED_CONFIGS or _CACHED_CONFIGS[method_name] is None:
            continue
        if method_name not in existing:
            register_speculative_method(method_name, qualname)
            existing.add(method_name)
        registered.append(method_name)

    if registered and not _VLLM_METHODS_REGISTERED:
        _VLLM_METHODS_REGISTERED = True
        logger.info(
            "Registered universal LLR vLLM V1 speculative method 'llr' (auto-dispatching backends: %s; 100%% lossless, zero-patch).",
            ", ".join(m for m in registered if m != "llr"),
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

    Always registers universal ``method="llr"`` (auto-dispatching across Zero-Draft,
    EAGLE-3, EAGLE, DFlash, DSpark, MTP, and Standalone Draft LLMs) with zero runtime
    overhead unless explicitly selected via ``--speculative-config '{"method": "llr", ...}'``.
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
