"""Lossless draft-model acceleration utilities (Target model stays untouched BF16/FP16).

Because speculative verification is always performed by the exact full-precision Target model,
quantizing or compressing ONLY the Draft model preserves 100.0% mathematical losslessness
while cutting draft HBM bandwidth by 2x-3x.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn


def quantize_draft_model_lossless(
    model: nn.Module,
    mode: Literal["int4", "int8", "none"] = "int4",
    group_size: int = 128,
    quantize_lm_head: bool = True,
) -> tuple[nn.Module, str]:
    """Apply lossless weight-only quantization to a Draft model via ``torchao`` if available.

    Returns ``(model, applied_mode_description)``. Falls back gracefully to untouched BF16
    if ``torchao`` is unavailable or unsupported on the current platform/GPU.
    """
    if mode == "none":
        return model, "bf16"

    try:
        from torchao.quantization import (  # type: ignore
            Int4WeightOnlyConfig,
            Int8WeightOnlyConfig,
            quantize_,
        )

        # Untie lm_head before quantizing linear layers so embed_tokens stays exact BF16
        if quantize_lm_head and hasattr(model, "lm_head") and hasattr(model, "get_input_embeddings"):
            emb = model.get_input_embeddings()
            lm_head = getattr(model, "lm_head")
            if (
                isinstance(lm_head, nn.Linear)
                and emb is not None
                and hasattr(emb, "weight")
                and lm_head.weight.data_ptr() == emb.weight.data_ptr()
            ):
                lm_head.weight = nn.Parameter(lm_head.weight.detach().clone())

        if mode == "int4":
            cfg_body = Int4WeightOnlyConfig(group_size=group_size)
            quantize_(
                model,
                cfg_body,
                filter_fn=lambda m, fqn: isinstance(m, nn.Linear)
                and ("lm_head" not in fqn)
                and (m.in_features % group_size == 0),
            )
            if quantize_lm_head and hasattr(model, "lm_head"):
                quantize_(
                    model,
                    Int8WeightOnlyConfig(),
                    filter_fn=lambda m, fqn: isinstance(m, nn.Linear) and ("lm_head" in fqn),
                )
            return model, f"torchao_int4_g{group_size}+lm8"

        if mode == "int8":
            quantize_(
                model,
                Int8WeightOnlyConfig(),
                filter_fn=lambda m, fqn: isinstance(m, nn.Linear)
                and (quantize_lm_head or "lm_head" not in fqn),
            )
            return model, "torchao_int8"
    except Exception:
        # Fallback for older torchao API (`int4_weight_only` / `int8_weight_only` functions)
        try:
            from torchao.quantization import (  # type: ignore
                int4_weight_only,
                int8_weight_only,
                quantize_,
            )

            if quantize_lm_head and hasattr(model, "lm_head") and hasattr(model, "get_input_embeddings"):
                emb = model.get_input_embeddings()
                lm_head = getattr(model, "lm_head")
                if (
                    isinstance(lm_head, nn.Linear)
                    and emb is not None
                    and hasattr(emb, "weight")
                    and lm_head.weight.data_ptr() == emb.weight.data_ptr()
                ):
                    lm_head.weight = nn.Parameter(lm_head.weight.detach().clone())

            if mode == "int4":
                quantize_(
                    model,
                    int4_weight_only(group_size=group_size),
                    filter_fn=lambda m, fqn: isinstance(m, nn.Linear)
                    and ("lm_head" not in fqn)
                    and (m.in_features % group_size == 0),
                )
                if quantize_lm_head and hasattr(model, "lm_head"):
                    quantize_(
                        model,
                        int8_weight_only(),
                        filter_fn=lambda m, fqn: isinstance(m, nn.Linear) and ("lm_head" in fqn),
                    )
                return model, f"torchao_int4_g{group_size}+lm8"

            if mode == "int8":
                quantize_(
                    model,
                    int8_weight_only(),
                    filter_fn=lambda m, fqn: isinstance(m, nn.Linear)
                    and (quantize_lm_head or "lm_head" not in fqn),
                )
                return model, "torchao_int8"
        except Exception:
            pass

    return model, "bf16_fallback"
