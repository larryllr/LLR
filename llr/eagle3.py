"""EAGLE-3 1-layer fused draft model & CUDA-Graph backend (Route A + Route B stack).

Supports standard HuggingFace EAGLE-3 checkpoints for Qwen3 / Llama target models:
- RedHatAI Speculators format (`layers.0.*`, `model.safetensors`, `norm_before_residual=True`)
- SafeAILab / AngelSlim / Tengyunw format (`midlayer.*`, `pytorch_model.bin`, `norm_before_residual=False`)

Optimizations built in (100% lossless because Target verifies every token in full BF16):
- Fused `qkv_proj` (`q+k+v`) and fused `gate_up_proj` (`gate+up`) -> only 5 GEMMs per draft step!
- Native `F.scaled_dot_product_attention(..., enable_gqa=True)` with 1-layer Static KV (~4 MB VRAM)
- Precomputed RoPE cos/sin lookup tables (zero per-step trig compute)
- Pre-captured bucketed CUDA Graphs (`Q=1, 4, 8`) sharing a single memory pool
- Optional pure-PyTorch SM89 FP8 (`torch._scaled_mm`) weight quantization on the 5 fused linears
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sampling import SparseMappedProbs
from .triton_tree_attn import triton_gqa_tree_attention, zero_copy_gqa_sdpa


_HAS_FUSED_RMS_NORM = hasattr(F, "rms_norm")


class _RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)
        self._norm_shape = (int(hidden_size),)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _HAS_FUSED_RMS_NORM:
            return F.rms_norm(x, self._norm_shape, self.weight, self.eps)
        orig_dtype = x.dtype
        xf = x.to(torch.float32)
        var = xf.pow(2).mean(-1, keepdim=True)
        out = xf * torch.rsqrt(var + self.eps)
        return (out.to(orig_dtype)) * self.weight


class _FP8FusedLinear(nn.Module):
    """Pure-PyTorch SM89 FP8 linear via ``torch._scaled_mm`` (CUDAGraph-safe, zero deps).

    On our 1-layer fused EAGLE-3 head, there are only 5 huge linear layers, so FP8 weight
    compression halves HBM reads (696 MB -> 348 MB) with negligible activation-cast overhead.
    """

    def __init__(self, linear: nn.Linear, pad_to_16: bool = False) -> None:
        super().__init__()
        w = linear.weight.detach().to(torch.float32)
        w_max = w.abs().amax().clamp(min=1e-12)
        w_scale = (w_max / 448.0).to(torch.float32)
        w_fp8 = (w / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        self.register_buffer("w_fp8", w_fp8)  # (N, K) row-major -> w_fp8.t() is col-major
        self.register_buffer("w_scale", w_scale.reshape(1))
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.pad_to_16 = bool(pad_to_16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features)
        m = x2d.shape[0]
        pad_m = (16 - (m % 16)) % 16 if self.pad_to_16 else 0
        x_in = F.pad(x2d, (0, 0, 0, pad_m)) if pad_m else x2d
        x_scale = (x_in.abs().amax().to(torch.float32).clamp(min=1e-12) / 448.0).reshape(1)
        x_fp8 = (x_in.to(torch.float32) / x_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(
            x_fp8,
            self.w_fp8.t(),
            scale_a=x_scale,
            scale_b=self.w_scale,
            out_dtype=x.dtype,
            use_fast_accum=True,
        )
        if pad_m:
            out = out[:m]
        return out.reshape(*orig_shape[:-1], self.out_features)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q: (B, H, Q, D), k: (B, H_kv, Q, D), cos/sin: (B, 1, Q, D)
    q_out = (q * cos) + (_rotate_half(q) * sin)
    k_out = (k * cos) + (_rotate_half(k) * sin)
    return q_out, k_out


@dataclass
class Eagle3ModelConfig:
    """Normalized EAGLE-3 1-layer architecture config."""

    hidden_size: int = 4096
    target_hidden_size: int = 4096
    intermediate_size: int = 12288
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 151936
    draft_vocab_size: int = 32000
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    norm_before_residual: bool = True
    aux_layer_indices: tuple[int, int, int] | None = None  # 0-based target layer indices whose OUTPUTS are captured

    @classmethod
    def from_hf_dict(cls, raw: dict[str, Any]) -> "Eagle3ModelConfig":
        layer_cfg = raw.get("transformer_layer_config") or raw
        hidden_size = int(layer_cfg.get("hidden_size", raw.get("hidden_size", 4096)))
        target_hidden = int(raw.get("target_hidden_size") or hidden_size)
        num_heads = int(layer_cfg.get("num_attention_heads", 32))
        num_kv = int(layer_cfg.get("num_key_value_heads", 8))
        head_dim = int(layer_cfg.get("head_dim", hidden_size // num_heads))
        # RedHatAI sets norm_before_residual explicitly; AngelSlim/SafeAILab default False
        norm_before = bool(raw.get("norm_before_residual", False))
        return cls(
            hidden_size=hidden_size,
            target_hidden_size=target_hidden,
            intermediate_size=int(layer_cfg.get("intermediate_size", 12288)),
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv,
            head_dim=head_dim,
            vocab_size=int(layer_cfg.get("vocab_size", raw.get("vocab_size", 151936))),
            draft_vocab_size=int(raw.get("draft_vocab_size", layer_cfg.get("vocab_size", 32000))),
            rms_norm_eps=float(layer_cfg.get("rms_norm_eps", 1e-6)),
            rope_theta=float(layer_cfg.get("rope_theta", 1_000_000.0)),
            norm_before_residual=norm_before,
        )


class Eagle3DraftModel(nn.Module):
    """Fused 1-layer EAGLE-3 draft network with precomputed RoPE & static 1-layer KV cache."""

    def __init__(self, config: Eagle3ModelConfig, max_cache_len: int = 1024) -> None:
        super().__init__()
        self.config = config
        self.max_cache_len = int(max_cache_len)
        h = config.hidden_size
        self.hidden_size = h
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.inter_size = config.intermediate_size
        self.draft_vocab_size = config.draft_vocab_size
        self.target_vocab_size = config.vocab_size
        self.norm_before_residual = config.norm_before_residual

        self.embed_tokens = nn.Embedding(config.vocab_size, h)
        self.fc = nn.Linear(3 * config.target_hidden_size, h, bias=False)

        self.input_layernorm = _RMSNorm(h, eps=config.rms_norm_eps)
        self.hidden_norm = _RMSNorm(h, eps=config.rms_norm_eps)
        self.post_attention_layernorm = _RMSNorm(h, eps=config.rms_norm_eps)
        self.norm = _RMSNorm(h, eps=config.rms_norm_eps)

        # Fused QKV (2*H -> q_dim + 2*kv_dim) & fused GateUp (H -> 2*inter)
        self.qkv_proj: nn.Module = nn.Linear(2 * h, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj: nn.Module = nn.Linear(self.q_dim, h, bias=False)
        self.gate_up_proj: nn.Module = nn.Linear(h, 2 * self.inter_size, bias=False)
        self.down_proj: nn.Module = nn.Linear(self.inter_size, h, bias=False)
        self.lm_head: nn.Module = nn.Linear(h, config.draft_vocab_size, bias=False)

        self.register_buffer("d2t", torch.zeros(config.draft_vocab_size, dtype=torch.long))
        self.register_buffer("d2t_target_ids", torch.arange(config.draft_vocab_size, dtype=torch.long))
        self.d2t_is_injective: bool = True

        # Precompute RoPE tables for positions [0 .. max_cache_len - 1]
        inv_freq = 1.0 / (
            config.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        pos = torch.arange(max_cache_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("rope_cos", emb.cos(), persistent=False)
        self.register_buffer("rope_sin", emb.sin(), persistent=False)

    def refresh_d2t_target_ids(self) -> None:
        self.d2t_target_ids.copy_(
            torch.arange(self.draft_vocab_size, device=self.d2t.device, dtype=torch.long) + self.d2t
        )
        # Verify d2t maps draft IDs injectively into valid target vocab IDs (once at load time)
        valid_bounds = bool(
            (self.d2t_target_ids >= 0).all().item()
            and (self.d2t_target_ids < self.target_vocab_size).all().item()
        )
        self.d2t_is_injective = bool(
            valid_bounds and (int(torch.unique(self.d2t_target_ids).numel()) == self.draft_vocab_size)
        )

    def load_eagle3_state_dict(
        self,
        sd: dict[str, torch.Tensor],
        fallback_embed_weight: torch.Tensor | None = None,
        skip_embed: bool = False,
    ) -> None:
        """Load RedHatAI (`layers.0.*`) or SafeAILab/AngelSlim (`midlayer.*`) weights cleanly."""
        with torch.no_grad():
            # Detect layer prefix
            if "layers.0.self_attn.q_proj.weight" in sd:
                lp = "layers.0."
            elif "midlayer.self_attn.q_proj.weight" in sd:
                lp = "midlayer."
            else:
                raise KeyError(f"Unrecognized EAGLE-3 state_dict keys: {list(sd.keys())[:10]}")

            if not skip_embed:
                if "embed_tokens.weight" in sd:
                    self.embed_tokens.weight.copy_(sd["embed_tokens.weight"])
                elif fallback_embed_weight is not None:
                    self.embed_tokens.weight.copy_(fallback_embed_weight)
                else:
                    raise KeyError("Missing embed_tokens.weight in checkpoint and no fallback provided")

            self.fc.weight.copy_(sd["fc.weight"])
            self.input_layernorm.weight.copy_(sd[f"{lp}input_layernorm.weight"])
            self.hidden_norm.weight.copy_(sd[f"{lp}hidden_norm.weight"])
            self.post_attention_layernorm.weight.copy_(sd[f"{lp}post_attention_layernorm.weight"])
            self.norm.weight.copy_(sd["norm.weight"])

            # Fuse Q, K, V weights
            qkv_w = torch.cat(
                [
                    sd[f"{lp}self_attn.q_proj.weight"],
                    sd[f"{lp}self_attn.k_proj.weight"],
                    sd[f"{lp}self_attn.v_proj.weight"],
                ],
                dim=0,
            )
            assert isinstance(self.qkv_proj, nn.Linear)
            self.qkv_proj.weight.copy_(qkv_w)

            assert isinstance(self.o_proj, nn.Linear)
            self.o_proj.weight.copy_(sd[f"{lp}self_attn.o_proj.weight"])

            # Fuse Gate, Up weights
            gu_w = torch.cat(
                [
                    sd[f"{lp}mlp.gate_proj.weight"],
                    sd[f"{lp}mlp.up_proj.weight"],
                ],
                dim=0,
            )
            assert isinstance(self.gate_up_proj, nn.Linear)
            self.gate_up_proj.weight.copy_(gu_w)

            assert isinstance(self.down_proj, nn.Linear)
            self.down_proj.weight.copy_(sd[f"{lp}mlp.down_proj.weight"])

            assert isinstance(self.lm_head, nn.Linear)
            self.lm_head.weight.copy_(sd["lm_head.weight"])

            if "d2t" in sd:
                self.d2t.copy_(sd["d2t"].to(torch.long))
            else:
                self.d2t.zero_()
            self.refresh_d2t_target_ids()

    def quantize_fp8_sm89(self, quantize_lm_head: bool = True, quantize_fc: bool = False) -> bool:
        """Convert the 5 fused decoder linear layers to pure-PyTorch SM89 FP8 (`_scaled_mm`)."""
        if not torch.cuda.is_available():
            return False
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) < (8, 9):
            return False
        try:
            # Verify M=1 _scaled_mm works directly, else auto-enable pad_to_16
            dev = next(self.parameters()).device
            dt = next(self.parameters()).dtype
            b = torch.zeros((64, 64), device=dev, dtype=torch.float8_e4m3fn)
            s = torch.ones((1,), device=dev, dtype=torch.float32)
            pad_to_16 = False
            try:
                a1 = torch.zeros((1, 64), device=dev, dtype=torch.float8_e4m3fn)
                _ = torch._scaled_mm(a1, b.t(), scale_a=s, scale_b=s, out_dtype=dt)
            except Exception:
                a16 = torch.zeros((16, 64), device=dev, dtype=torch.float8_e4m3fn)
                _ = torch._scaled_mm(a16, b.t(), scale_a=s, scale_b=s, out_dtype=dt)
                pad_to_16 = True

            for attr in ("qkv_proj", "o_proj", "gate_up_proj", "down_proj"):
                mod = getattr(self, attr)
                if isinstance(mod, nn.Linear) and mod.in_features % 16 == 0 and mod.out_features % 16 == 0:
                    setattr(self, attr, _FP8FusedLinear(mod, pad_to_16=pad_to_16))
            if quantize_lm_head and isinstance(self.lm_head, nn.Linear):
                if self.lm_head.in_features % 16 == 0 and self.lm_head.out_features % 16 == 0:
                    self.lm_head = _FP8FusedLinear(self.lm_head, pad_to_16=pad_to_16)
            if quantize_fc and isinstance(self.fc, nn.Linear):
                if self.fc.in_features % 16 == 0 and self.fc.out_features % 16 == 0:
                    self.fc = _FP8FusedLinear(self.fc, pad_to_16=pad_to_16)
            return True
        except Exception:
            return False

    def forward_step(
        self,
        input_ids: torch.Tensor,          # (1, Q)
        hidden_states: torch.Tensor,      # (1, Q, H) — already fused via fc if from target!
        position_ids: torch.Tensor,       # (1, Q) RoPE positions
        cache_position: torch.Tensor,     # (Q,) KV write indices
        attn_mask: torch.Tensor,          # (1, 1, Q, max_cache_len) bool mask
        k_cache: torch.Tensor,            # (1, H_kv, max_cache_len, D)
        v_cache: torch.Tensor,            # (1, H_kv, max_cache_len, D)
        return_logits_last_only: bool = False,
        prefix_len_gpu: torch.Tensor | None = None,
        end_kv_gpu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single 1-layer fused EAGLE-3 step updating static KV in-place (CUDAGraph-safe)."""
        embeds = self.embed_tokens(input_ids)
        if self.norm_before_residual:
            h_normed = self.hidden_norm(hidden_states)
            residual = h_normed
        else:
            residual = hidden_states
            h_normed = self.hidden_norm(hidden_states)

        e_normed = self.input_layernorm(embeds)
        attn_in = torch.cat([e_normed, h_normed], dim=-1)

        qkv = self.qkv_proj(attn_in)
        q, k, v = torch.split(qkv, [self.q_dim, self.kv_dim, self.kv_dim], dim=-1)

        q_len = input_ids.shape[1]
        q = q.view(1, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(1, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(1, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos = self.rope_cos[position_ids].unsqueeze(1).to(q.dtype)
        sin = self.rope_sin[position_ids].unsqueeze(1).to(q.dtype)
        q, k = _apply_rope(q, k, cos, sin)

        # In-place static KV cache scatter (zero allocation, CUDAGraph-safe!)
        k_cache.index_copy_(2, cache_position, k)
        v_cache.index_copy_(2, cache_position, v)

        if prefix_len_gpu is not None and end_kv_gpu is not None and q.device.type == "cuda":
            attn_out = triton_gqa_tree_attention(
                q, k_cache, v_cache, attn_mask, prefix_len_gpu=prefix_len_gpu, end_kv_gpu=end_kv_gpu
            )
        else:
            attn_out = zero_copy_gqa_sdpa(q, k_cache, v_cache, attn_mask)
        attn_out = attn_out.transpose(1, 2).contiguous().view(1, q_len, self.q_dim)
        h = residual + self.o_proj(attn_out)

        res2 = h
        gu = self.gate_up_proj(self.post_attention_layernorm(h))
        gate, up = gu.chunk(2, dim=-1)
        h = res2 + self.down_proj(F.silu(gate) * up)

        if return_logits_last_only:
            logits = self.lm_head(self.norm(h[:, -1:, :]))[0, 0]  # (draft_V,)
            return h[0, -1], logits
        logits = self.lm_head(self.norm(h))[0]  # (Q, draft_V)
        return h[0], logits

    @classmethod
    def from_pretrained(
        cls,
        repo_or_path: str,
        target_embed_weight: torch.Tensor | None = None,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        max_cache_len: int = 1024,
        local_files_only: bool = False,
        share_target_embed: bool = True,
    ) -> "Eagle3DraftModel":
        """Download/load an EAGLE-3 checkpoint via CPU staging (zero GPU peak-VRAM spike).

        When ``share_target_embed=True`` and ``target_embed_weight`` matches the checkpoint's
        embedding table (or checkpoint omits embeddings), shares the GPU pointer directly
        (saving 1.24 GB VRAM on 151K-vocab Qwen3/Llama models!).
        """
        import gc

        p = Path(repo_or_path)
        if p.is_dir():
            cfg_path = p / "config.json"
            sf_path = p / "model.safetensors"
            bin_path = p / "pytorch_model.bin"
            weight_path = sf_path if sf_path.is_file() else bin_path
        else:
            from huggingface_hub import hf_hub_download

            cfg_path = Path(hf_hub_download(repo_or_path, "config.json", local_files_only=local_files_only))
            try:
                weight_path = Path(
                    hf_hub_download(repo_or_path, "model.safetensors", local_files_only=local_files_only)
                )
            except Exception:
                weight_path = Path(
                    hf_hub_download(repo_or_path, "pytorch_model.bin", local_files_only=local_files_only)
                )

        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg = Eagle3ModelConfig.from_hf_dict(raw_cfg)

        # Stage state_dict strictly on CPU to eliminate +2-4 GB GPU loading peak OOM!
        if weight_path.suffix == ".safetensors":
            from safetensors.torch import load_file

            sd = load_file(str(weight_path), device="cpu")
        else:
            sd = torch.load(str(weight_path), map_location="cpu", weights_only=True)

        # Check whether we can share target's GPU embed_tokens pointer (0 extra embedding VRAM!)
        can_share_embed = False
        if share_target_embed and target_embed_weight is not None:
            if "embed_tokens.weight" not in sd:
                can_share_embed = True
            else:
                ckpt_emb = sd["embed_tokens.weight"]
                if ckpt_emb.shape == target_embed_weight.shape:
                    t_head = target_embed_weight[:64].detach().to(device="cpu", dtype=torch.float32)
                    c_head = ckpt_emb[:64].to(dtype=torch.float32)
                    if torch.allclose(c_head, t_head, atol=1e-4):
                        can_share_embed = True

        # Build model on CPU, copy weights on CPU, free state_dict BEFORE touching GPU
        model = cls(cfg, max_cache_len=max_cache_len).to(device="cpu", dtype=dtype).eval()
        if can_share_embed and target_embed_weight is not None:
            # Avoid allocating/copying 1.24 GB embed_tokens onto GPU
            sd_no_emb = {k: v for k, v in sd.items() if k != "embed_tokens.weight"}
            model.embed_tokens = nn.Embedding(1, cfg.hidden_size)  # tiny placeholder while moving to GPU
            model.load_eagle3_state_dict(sd_no_emb, fallback_embed_weight=None, skip_embed=True)
            del sd, sd_no_emb
            gc.collect()
            model = model.to(device=device, dtype=dtype).eval()
            shared_emb = nn.Embedding(cfg.vocab_size, cfg.hidden_size, device="meta")
            shared_emb.weight = nn.Parameter(target_embed_weight.detach(), requires_grad=False)
            model.embed_tokens = shared_emb
        else:
            fb_cpu = target_embed_weight.detach().to("cpu") if target_embed_weight is not None else None
            model.load_eagle3_state_dict(sd, fallback_embed_weight=fb_cpu)
            del sd
            gc.collect()
            model = model.to(device=device, dtype=dtype).eval()
        return model


@dataclass
class _EagleBucketGraph:
    bucket_size: int
    graph: torch.cuda.CUDAGraph
    tok: torch.Tensor
    hid: torch.Tensor
    pos1d: torch.Tensor
    pos2d: torch.Tensor
    mask: torch.Tensor
    out_hid: torch.Tensor
    out_logits: torch.Tensor
    arange_b: torch.Tensor
    tril_b: torch.Tensor
    tok_cpu: torch.Tensor
    pos2d_cpu: torch.Tensor
    prefix_len_gpu: torch.Tensor
    end_kv_gpu: torch.Tensor


class Eagle3DraftBackend:
    """High-speed 1-layer EAGLE-3 CUDA-Graph backend pluggable directly into LLREngine."""

    is_eagle3_backend: bool = True

    def __init__(
        self,
        model: Eagle3DraftModel,
        use_cuda_graph: bool = True,
        graph_buckets: tuple[int, ...] = (1, 4, 8),
    ) -> None:
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.vocab_size = model.target_vocab_size
        self.draft_vocab_size = model.draft_vocab_size
        self.max_cache_len = model.max_cache_len
        self.embed_weight = model.embed_tokens.weight.detach()
        self.token_strings = None

        is_cuda = self.device.type == "cuda"
        self.use_cuda_graph = bool(use_cuda_graph and is_cuda)
        self.graph_buckets = tuple(sorted({int(b) for b in graph_buckets if int(b) >= 1})) if is_cuda else ()

        # 1-layer static KV cache (~4 MB VRAM for H_kv=8, L=1024, D=128)
        self.k_cache = torch.zeros(
            (1, model.num_kv_heads, self.max_cache_len, model.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self.v_cache = torch.zeros_like(self.k_cache)
        self.seq_len: int = 0
        self._graph_pool: Any | None = None
        self._graphs_ready: bool = False
        self._bucket_graphs: dict[int, _EagleBucketGraph] = {}

    def reset(self) -> None:
        self.seq_len = 0

    def set_seq_len(self, n: int) -> None:
        self.seq_len = max(0, int(n))

    def ensure_graphs(self) -> bool:
        if self._graphs_ready:
            return bool(self._bucket_graphs)
        if not self.use_cuda_graph:
            self._graphs_ready = True
            return False
        try:
            self._graph_pool = torch.cuda.graph_pool_handle()
            for b in self.graph_buckets:
                if b >= self.max_cache_len:
                    continue
                self._capture_bucket(b)
            self._graphs_ready = True
            return bool(self._bucket_graphs)
        except Exception:
            self._bucket_graphs.clear()
            self.use_cuda_graph = False
            self._graphs_ready = True
            return False

    def _capture_bucket(self, b: int) -> None:
        tok = torch.zeros((1, b), dtype=torch.long, device=self.device)
        hid = torch.zeros((1, b, self.model.hidden_size), dtype=self.dtype, device=self.device)
        arange_b = torch.arange(b, dtype=torch.long, device=self.device)
        pos1d = arange_b.clone()
        pos2d = arange_b.unsqueeze(0).clone()
        mask = torch.zeros((1, 1, b, self.max_cache_len), dtype=torch.bool, device=self.device)
        tril_b = torch.tril(torch.ones((b, b), dtype=torch.bool, device=self.device))
        mask[0, 0, :b, :b] = tril_b
        out_hid = torch.empty((b, self.model.hidden_size), dtype=self.dtype, device=self.device)
        out_logits = torch.empty((b, self.draft_vocab_size), dtype=self.dtype, device=self.device)
        prefix_len_gpu = torch.zeros((1,), dtype=torch.int32, device=self.device)
        end_kv_gpu = torch.full((1,), b, dtype=torch.int32, device=self.device)

        def _run() -> None:
            oh, ol = self.model.forward_step(
                input_ids=tok,
                hidden_states=hid,
                position_ids=pos2d,
                cache_position=pos1d,
                attn_mask=mask,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                return_logits_last_only=False,
                prefix_len_gpu=prefix_len_gpu,
                end_kv_gpu=end_kv_gpu,
            )
            out_hid.copy_(oh)
            out_logits.copy_(ol)

        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(3):
                _run()
        torch.cuda.current_stream(self.device).wait_stream(side)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self._graph_pool), torch.no_grad():
            _run()

        self._bucket_graphs[b] = _EagleBucketGraph(
            bucket_size=b,
            graph=g,
            tok=tok,
            hid=hid,
            pos1d=pos1d,
            pos2d=pos2d,
            mask=mask,
            out_hid=out_hid,
            out_logits=out_logits,
            arange_b=arange_b,
            tril_b=tril_b,
            tok_cpu=torch.zeros(b, dtype=torch.long, pin_memory=True),
            pos2d_cpu=torch.zeros(b, dtype=torch.long, pin_memory=True),
            prefix_len_gpu=prefix_len_gpu,
            end_kv_gpu=end_kv_gpu,
        )

    def _select_bucket(self, k: int, write_start: int) -> _EagleBucketGraph | None:
        for b in self.graph_buckets:
            if b >= k and write_start + b <= self.max_cache_len:
                bg = self._bucket_graphs.get(b)
                if bg is not None:
                    return bg
        return None

    @torch.no_grad()
    def step_catchup(
        self,
        tokens: list[int],
        aux_hidden_3h: torch.Tensor,
        start_pos: int,
        clone_logits: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Feed ``m`` shifted tokens + target 3-layer aux hidden states -> ``(last_h, last_draft_logits)``."""
        m = len(tokens)
        assert m >= 1 and aux_hidden_3h.shape[0] == m
        fused = self.model.fc(aux_hidden_3h.to(device=self.device, dtype=self.dtype))  # (m, H)

        bg = self._select_bucket(m, start_pos)
        if bg is not None:
            b = bg.bucket_size
            for i in range(m):
                bg.tok_cpu[i] = tokens[i]
            if m < b:
                bg.tok_cpu[m:b].zero_()
            bg.tok[0].copy_(bg.tok_cpu, non_blocking=True)
            bg.hid[0, :m].copy_(fused)
            if m < b:
                bg.hid[0, m:b].zero_()
            bg.pos1d.copy_(bg.arange_b + start_pos)
            bg.pos2d[0, :m].copy_(bg.arange_b[:m] + start_pos)
            if m < b:
                bg.pos2d[0, m:b].zero_()
            bg.mask.fill_(False)
            if start_pos > 0:
                bg.mask[0, 0, :m, :start_pos] = True
            bg.mask[0, 0, :m, start_pos : start_pos + m] = bg.tril_b[:m, :m]
            if m < b:
                bg.mask[0, 0, m:b, 0] = True
            bg.prefix_len_gpu.fill_(start_pos)
            bg.end_kv_gpu.fill_(start_pos + m)
            bg.graph.replay()
            self.seq_len = start_pos + m
            out_l = bg.out_logits[m - 1].clone() if clone_logits else bg.out_logits[m - 1]
            return bg.out_hid[m - 1].clone(), out_l

        # Eager fallback (e.g. prompt prefill with m > max_bucket)
        if start_pos + m > self.max_cache_len:
            raise ValueError(f"EAGLE-3 length {start_pos + m} exceeds max_cache_len={self.max_cache_len}")
        tok_t = torch.tensor(tokens, dtype=torch.long, device=self.device).unsqueeze(0)
        pos1d = torch.arange(start_pos, start_pos + m, dtype=torch.long, device=self.device)
        mask = torch.zeros((1, 1, m, self.max_cache_len), dtype=torch.bool, device=self.device)
        if start_pos > 0:
            mask[0, 0, :, :start_pos] = True
        mask[0, 0, :, start_pos : start_pos + m] = torch.tril(
            torch.ones((m, m), dtype=torch.bool, device=self.device)
        )
        last_h, last_logits = self.model.forward_step(
            input_ids=tok_t,
            hidden_states=fused.unsqueeze(0),
            position_ids=pos1d.unsqueeze(0),
            cache_position=pos1d,
            attn_mask=mask,
            k_cache=self.k_cache,
            v_cache=self.v_cache,
            return_logits_last_only=True,
        )
        self.seq_len = start_pos + m
        return last_h, last_logits

    @torch.no_grad()
    def step_beam(
        self,
        token_ids: list[int],
        parent_hiddens: torch.Tensor,     # (k, H)
        rope_positions: list[int],
        ancestor_slots_list: list[list[int]],
        base_len: int,
        write_start: int,
        clone_logits: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Expand ``k`` frontier nodes simultaneously in ONE 1-layer EAGLE-3 pass (no fc!).

        Returns ``(out_hiddens_(k, H), draft_logits_(k, draft_V), slots_used)``.
        """
        k = len(token_ids)
        assert k >= 1 and parent_hiddens.shape[0] == k
        bg = self._select_bucket(k, write_start)
        if bg is not None:
            b = bg.bucket_size
            for i in range(k):
                bg.tok_cpu[i] = token_ids[i]
                bg.pos2d_cpu[i] = rope_positions[i]
            if k < b:
                bg.tok_cpu[k:b].zero_()
                bg.pos2d_cpu[k:b].zero_()
            bg.tok[0].copy_(bg.tok_cpu, non_blocking=True)
            bg.pos2d[0].copy_(bg.pos2d_cpu, non_blocking=True)
            bg.hid[0, :k].copy_(parent_hiddens)
            if k < b:
                bg.hid[0, k:b].zero_()
            bg.pos1d.copy_(bg.arange_b + write_start)
            bg.mask.fill_(False)
            if base_len > 0:
                bg.mask[0, 0, :k, :base_len] = True
            span = (write_start + k) - base_len
            sub_bool = [[False] * span for _ in range(k)]
            for i in range(k):
                for s in ancestor_slots_list[i]:
                    sub_bool[i][s - base_len] = True
                sub_bool[i][write_start + i - base_len] = True
            bg.mask[0, 0, :k, base_len : write_start + k] = torch.tensor(
                sub_bool, dtype=torch.bool, device=self.device
            )
            if k < b:
                bg.mask[0, 0, k:b, 0] = True
            bg.prefix_len_gpu.fill_(base_len)
            bg.end_kv_gpu.fill_(write_start + k)
            bg.graph.replay()
            self.seq_len = write_start + b
            out_l = bg.out_logits[:k].clone() if clone_logits else bg.out_logits[:k]
            return bg.out_hid[:k].clone(), out_l, b

        # Eager fallback
        tok_t = torch.tensor(token_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        pos2d = torch.tensor(rope_positions, dtype=torch.long, device=self.device).unsqueeze(0)
        pos1d = torch.arange(write_start, write_start + k, dtype=torch.long, device=self.device)
        mask = torch.zeros((1, 1, k, self.max_cache_len), dtype=torch.bool, device=self.device)
        if base_len > 0:
            mask[0, 0, :k, :base_len] = True
        span = (write_start + k) - base_len
        sub_bool = [[False] * span for _ in range(k)]
        for i in range(k):
            for s in ancestor_slots_list[i]:
                sub_bool[i][s - base_len] = True
            sub_bool[i][write_start + i - base_len] = True
        mask[0, 0, :k, base_len : write_start + k] = torch.tensor(
            sub_bool, dtype=torch.bool, device=self.device
        )
        oh, ol = self.model.forward_step(
            input_ids=tok_t,
            hidden_states=parent_hiddens.unsqueeze(0),
            position_ids=pos2d,
            cache_position=pos1d,
            attn_mask=mask,
            k_cache=self.k_cache,
            v_cache=self.v_cache,
            return_logits_last_only=False,
        )
        self.seq_len = write_start + k
        return oh, ol, k

    def map_draft_ids(self, draft_ids: torch.Tensor) -> torch.Tensor:
        return self.model.d2t_target_ids[draft_ids]

    def make_mapped_probs(
        self,
        draft_probs: torch.Tensor,
        cand_target_token: int,
        cand_prob: float,
    ) -> SparseMappedProbs | torch.Tensor:
        """Return zero-overhead exact ``SparseMappedProbs`` (100% lossless, zero 151K alloc)."""
        if self.model.d2t_is_injective:
            return SparseMappedProbs(
                draft_probs=draft_probs,
                d2t_target_ids=self.model.d2t_target_ids,
                cand_target_token=int(cand_target_token),
                cand_prob=float(cand_prob),
            )
        return self.expand_draft_probs_to_target(draft_probs)

    def expand_draft_probs_to_target(self, draft_probs: torch.Tensor) -> torch.Tensor:
        """Scatter 1D ``(draft_vocab_size,)`` probabilities into exact ``(target_vocab_size,)`` vector."""
        if self.draft_vocab_size == self.vocab_size and torch.equal(
            self.model.d2t, torch.zeros_like(self.model.d2t)
        ):
            return draft_probs
        full = torch.zeros(self.vocab_size, dtype=torch.float32, device=draft_probs.device)
        full.scatter_add_(0, self.model.d2t_target_ids, draft_probs.to(torch.float32))
        return full
