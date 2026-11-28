"""Target Model Lossless Operator Fusion (RMSNorm + Fused GateUp MLP + Triton SwiGLU).

Applies zero-retraining, 100% CUDA-Graph-safe operator fusions directly to any HuggingFace
Qwen3 / Qwen2.5 / Llama / Mistral CausalLM Target model *before* optional FP8/W4A16
quantization:
  1. **Native ``F.rms_norm`` Replacement**: Replaces every Python-level multi-op RMSNorm
     (``input_layernorm``, ``post_attention_layernorm``, ``q_norm``, ``k_norm``, ``model.norm`` —
     145 modules on Qwen3-8B!) with PyTorch's single fused CUDA ``F.rms_norm`` kernel.
  2. **Fused ``gate_proj + up_proj`` MLP**: Merges ``mlp.gate_proj`` & ``mlp.up_proj`` into
     a single ``nn.Linear(H, 2 * I)``, cutting MLP projection launches in half AND halving
     redundant FP8 activation quantization passes on the identical MLP input tensor.
  3. **Fused Triton SwiGLU Activation**: Reads ``(M, 2 * I)`` once from HBM and writes
     ``silu(gate) * up`` ``(M, I)`` in a single memory pass (zero intermediate HBM buffers),
     with an exact PyTorch fallback on CPU/Windows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


@dataclass
class TargetOptSummary:
    rms_norms_fused: int
    mlps_fused: int
    qkv_fused: int
    triton_swiglu_enabled: bool


if HAS_TRITON:

    @triton.jit
    def _fused_swiglu_kernel(
        GU_ptr,
        Out_ptr,
        M,
        I,
        stride_gum,
        stride_gun,
        stride_om,
        stride_on,
        BLOCK_I: tl.constexpr,
    ):
        """Single-pass HBM SwiGLU: Out[m, i] = silu(GU[m, i]) * GU[m, I + i]."""
        pid_i = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        mask = offs_i < I

        row_gu = GU_ptr + pid_m * stride_gum
        gate = tl.load(row_gu + offs_i * stride_gun, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(row_gu + (I + offs_i) * stride_gun, mask=mask, other=0.0).to(tl.float32)
        silu_gate = gate * tl.sigmoid(gate)
        out = (silu_gate * up).to(Out_ptr.dtype.element_ty)
        tl.store(Out_ptr + pid_m * stride_om + offs_i * stride_on, out, mask=mask)


def fused_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    """Compute ``F.silu(gate) * up`` from concatenated ``(..., 2 * I)`` tensor in one Triton pass."""
    orig_shape = gate_up.shape
    inter = orig_shape[-1] // 2
    if HAS_TRITON and gate_up.device.type == "cuda":
        gu2d = gate_up.reshape(-1, 2 * inter)
        if not gu2d.is_contiguous():
            gu2d = gu2d.contiguous()
        m = gu2d.shape[0]
        out = torch.empty((m, inter), dtype=gate_up.dtype, device=gate_up.device)
        block_i = 1024
        grid = (triton.cdiv(inter, block_i), m)
        _fused_swiglu_kernel[grid](
            gu2d,
            out,
            m,
            inter,
            gu2d.stride(0),
            gu2d.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_I=block_i,
            num_warps=4,
        )
        return out.reshape(*orig_shape[:-1], inter)
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


class FusedRMSNorm(nn.Module):
    """Drop-in single-kernel PyTorch ``F.rms_norm`` replacement for HF RMSNorm modules."""

    def __init__(self, weight: torch.Tensor, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight.detach().clone(), requires_grad=False)
        self.variance_epsilon = float(eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(
            hidden_states,
            (hidden_states.shape[-1],),
            self.weight,
            self.variance_epsilon,
        )


class FusedSwiGLUMLP(nn.Module):
    """Drop-in fused ``gate_up_proj + Triton SwiGLU + down_proj`` MLP module.

    Exposes ``gate_up_proj`` and ``down_proj`` as standard ``nn.Linear`` submodules so
    subsequent calls to ``quantize_target_fp8_sm89`` or ``quantize_target_int4_triton``
    automatically quantize the fused projection into a single quantized GEMM!
    """

    def __init__(self, orig_mlp: nn.Module) -> None:
        super().__init__()
        gate: nn.Linear = getattr(orig_mlp, "gate_proj")
        up: nn.Linear = getattr(orig_mlp, "up_proj")
        down: nn.Linear = getattr(orig_mlp, "down_proj")

        has_bias = (gate.bias is not None) or (up.bias is not None)
        dev = gate.weight.device
        dt = gate.weight.dtype
        in_f = int(gate.in_features)
        inter = int(gate.out_features)

        gu = nn.Linear(in_f, 2 * inter, bias=has_bias, device=dev, dtype=dt)
        with torch.no_grad():
            gu.weight[:inter].copy_(gate.weight)
            gu.weight[inter:].copy_(up.weight)
            if has_bias and gu.bias is not None:
                if gate.bias is not None:
                    gu.bias[:inter].copy_(gate.bias)
                else:
                    gu.bias[:inter].zero_()
                if up.bias is not None:
                    gu.bias[inter:].copy_(up.bias)
                else:
                    gu.bias[inter:].zero_()

        self.gate_up_proj = gu
        self.down_proj = down

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(fused_swiglu(self.gate_up_proj(x)))


def _is_hf_rmsnorm(mod: nn.Module) -> bool:
    cls_name = mod.__class__.__name__
    if "RMSNorm" not in cls_name or isinstance(mod, FusedRMSNorm):
        return False
    w = getattr(mod, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim != 1:
        return False
    return hasattr(mod, "variance_epsilon") or hasattr(mod, "eps")


def _is_standard_swiglu_mlp(mod: nn.Module) -> bool:
    if isinstance(mod, FusedSwiGLUMLP):
        return False
    if not (hasattr(mod, "gate_proj") and hasattr(mod, "up_proj") and hasattr(mod, "down_proj")):
        return False
    g = getattr(mod, "gate_proj")
    u = getattr(mod, "up_proj")
    d = getattr(mod, "down_proj")
    if not (isinstance(g, nn.Linear) and isinstance(u, nn.Linear) and isinstance(d, nn.Linear)):
        return False
    if g.in_features != u.in_features or g.out_features != u.out_features:
        return False
    act_fn = getattr(mod, "act_fn", None)
    if act_fn is not None:
        aname = act_fn.__class__.__name__.lower()
        if "silu" not in aname:
            return False
    return True


class _FusedQKVShared(nn.Module):
    """Owns the single fused ``qkv_proj = nn.Linear(H, q_dim + k_dim + v_dim)`` & slices Q/K/V."""

    def __init__(self, q_proj: nn.Linear, k_proj: nn.Linear, v_proj: nn.Linear) -> None:
        super().__init__()
        self.q_dim = int(q_proj.out_features)
        self.k_dim = int(k_proj.out_features)
        self.v_dim = int(v_proj.out_features)
        has_bias = (q_proj.bias is not None) or (k_proj.bias is not None) or (v_proj.bias is not None)
        dev = q_proj.weight.device
        dt = q_proj.weight.dtype
        in_f = int(q_proj.in_features)
        fused = nn.Linear(in_f, self.q_dim + self.k_dim + self.v_dim, bias=has_bias, device=dev, dtype=dt)
        with torch.no_grad():
            fused.weight[: self.q_dim].copy_(q_proj.weight)
            fused.weight[self.q_dim : self.q_dim + self.k_dim].copy_(k_proj.weight)
            fused.weight[self.q_dim + self.k_dim :].copy_(v_proj.weight)
            if has_bias and fused.bias is not None:
                fused.bias.zero_()
                if q_proj.bias is not None:
                    fused.bias[: self.q_dim].copy_(q_proj.bias)
                if k_proj.bias is not None:
                    fused.bias[self.q_dim : self.q_dim + self.k_dim].copy_(k_proj.bias)
                if v_proj.bias is not None:
                    fused.bias[self.q_dim + self.k_dim :].copy_(v_proj.bias)
        self.qkv_proj: nn.Module = fused
        self._last_x_id: int = -1
        self._last_qkv: torch.Tensor | None = None

    def project(self, x: torch.Tensor, role: str) -> torch.Tensor:
        if role == "q" or self._last_qkv is None or self._last_x_id != id(x):
            qkv = self.qkv_proj(x)
            self._last_x_id = id(x)
            self._last_qkv = qkv
        else:
            qkv = self._last_qkv
        if role == "q":
            return qkv[..., : self.q_dim]
        if role == "k":
            return qkv[..., self.q_dim : self.q_dim + self.k_dim]
        out = qkv[..., self.q_dim + self.k_dim :]
        # Drop cached tensor reference immediately after V so activation memory is freed!
        self._last_qkv = None
        self._last_x_id = -1
        return out


class _QKVSliceProxy(nn.Module):
    """Lightweight proxy replacing ``attn.{q,k,v}_proj`` without altering Attention.forward."""

    def __init__(self, shared: _FusedQKVShared, role: str, own_shared: bool = False) -> None:
        super().__init__()
        self._role = role
        # Register `shared` as a submodule ONLY on q_proj so quantizers see `qkv_proj` strictly once!
        if own_shared:
            self.shared = shared
        else:
            object.__setattr__(self, "_shared_ref", shared)

    def _get_shared(self) -> _FusedQKVShared:
        return self.shared if hasattr(self, "shared") else object.__getattribute__(self, "_shared_ref")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._get_shared().project(x, self._role)


def _is_standard_qkv_attn(mod: nn.Module) -> bool:
    if not (hasattr(mod, "q_proj") and hasattr(mod, "k_proj") and hasattr(mod, "v_proj")):
        return False
    q, k, v = getattr(mod, "q_proj"), getattr(mod, "k_proj"), getattr(mod, "v_proj")
    if not (isinstance(q, nn.Linear) and isinstance(k, nn.Linear) and isinstance(v, nn.Linear)):
        return False
    return q.in_features == k.in_features == v.in_features


def optimize_target_model_lossless(
    model: nn.Module,
    *,
    fuse_rmsnorm: bool = True,
    fuse_mlp: bool = True,
    fuse_qkv: bool = True,
) -> TargetOptSummary:
    """In-place fuse RMSNorm, SwiGLU Gate+Up MLP, and QKV projections with zero accuracy loss.

    Call this *before* ``quantize_target_fp8_sm89`` or ``quantize_target_int4_triton``
    so fused ``gate_up_proj`` and ``qkv_proj`` are quantized as single combined GEMMs!
    """
    rms_count = 0
    mlp_count = 0
    qkv_count = 0

    if fuse_rmsnorm and hasattr(F, "rms_norm"):
        rms_paths: list[tuple[str, str]] = []
        for full_name, mod in model.named_modules():
            if _is_hf_rmsnorm(mod):
                parent_name, leaf = full_name.rsplit(".", 1) if "." in full_name else ("", full_name)
                rms_paths.append((parent_name, leaf))
        for parent_name, leaf in rms_paths:
            parent = model.get_submodule(parent_name) if parent_name else model
            mod: Any = getattr(parent, leaf)
            eps = float(getattr(mod, "variance_epsilon", getattr(mod, "eps", 1e-6)))
            setattr(parent, leaf, FusedRMSNorm(mod.weight, eps))
            del mod
            rms_count += 1

    if fuse_qkv:
        attn_paths: list[str] = []
        for full_name, mod in model.named_modules():
            if _is_standard_qkv_attn(mod):
                attn_paths.append(full_name)
        for full_name in attn_paths:
            attn = model.get_submodule(full_name)
            shared = _FusedQKVShared(attn.q_proj, attn.k_proj, attn.v_proj)
            attn.q_proj = _QKVSliceProxy(shared, "q", own_shared=True)
            attn.k_proj = _QKVSliceProxy(shared, "k", own_shared=False)
            attn.v_proj = _QKVSliceProxy(shared, "v", own_shared=False)
            qkv_count += 1
            if qkv_count % 12 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

    if fuse_mlp:
        mlp_paths: list[tuple[str, str]] = []
        for full_name, mod in model.named_modules():
            if _is_standard_swiglu_mlp(mod):
                parent_name, leaf = full_name.rsplit(".", 1) if "." in full_name else ("", full_name)
                mlp_paths.append((parent_name, leaf))
        for parent_name, leaf in mlp_paths:
            parent = model.get_submodule(parent_name) if parent_name else model
            mod = getattr(parent, leaf)
            fused = FusedSwiGLUMLP(mod)
            setattr(parent, leaf, fused)
            del mod
            mlp_count += 1
            if mlp_count % 12 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return TargetOptSummary(
        rms_norms_fused=rms_count,
        mlps_fused=mlp_count,
        qkv_fused=qkv_count,
        triton_swiglu_enabled=HAS_TRITON,
    )
