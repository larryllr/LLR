"""LLR speculative decoding engine, CUDA-Graph backends, baselines, and telemetry."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import torch
import torch.nn.functional as F

from .adaptive import AdaptiveBudgetController, StepBudget
from .config import LLRConfig, SamplingConfig
from .tree_dp import HardwareDPTreeOptimizer, HardwareLatencyProfile
from .graft import EditGate, ThreeWayGraftTrie
from .kv_cache import (
    StaticKVCache,
    TensorKVCache,
    compact_accepted_tree_kv,
    crop_kv_cache,
    get_cache_seq_length,
)
from .sampling import logits_to_probs, logits_to_probs_batch, sample_from_probs, sample_token
from .spine import CounterfactualSpine, CounterfactualSpineExtractor
from .suffix_bank import CorpusSuffixIndex, PromptHistorySuffixIndex, TargetTransitionBank
from .token_recycling import TokenRecyclingAdjacencyMatrix
from .tree import DraftTree
from .triton_tree_attn import register_llr_attention
from .verifier import TreeVerifier, VerifyResult


class ModelBackend(Protocol):
    """Unified inference backend for HuggingFace causal LMs and synthetic test models."""

    vocab_size: int
    device: torch.device
    dtype: torch.dtype
    embed_weight: torch.Tensor | None
    token_strings: list[str] | None

    def new_cache(self) -> Any: ...

    def prefill(self, input_ids: torch.Tensor, cache: Any) -> torch.Tensor: ...

    def forward_sequence(self, input_ids: torch.Tensor, cache: Any, start_pos: int) -> torch.Tensor: ...

    def forward_tree(self, tree: DraftTree, cache: Any, kv_len: int) -> torch.Tensor: ...


@dataclass
class _BucketGraph:
    """Pre-captured CUDA Graph and static I/O buffers for a fixed Q-token bucket."""

    bucket_size: int
    graph: torch.cuda.CUDAGraph
    tok: torch.Tensor
    pos1d: torch.Tensor
    pos2d: torch.Tensor
    mask: torch.Tensor
    out_logits: torch.Tensor
    arange_b: torch.Tensor
    tril_b: torch.Tensor
    out_aux: torch.Tensor | None = None
    out_top4: torch.Tensor | None = None
    out_argmax: torch.Tensor | None = None
    tok_cpu: torch.Tensor | None = None
    pos2d_cpu: torch.Tensor | None = None


class HFModelBackend:
    """Zero-retraining adapter around any HuggingFace ``AutoModelForCausalLM``.

    Supports:
    - 1-token CUDA Graph decode (`use_cuda_graph=True`)
    - Bucketed Q-token Tree & Batched-Catchup CUDA Graphs (`graph_buckets` / `use_tree_cuda_graph=True`)
    All graphs share a single ``StaticCache`` and a single CUDA Graph memory pool.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any | None = None,
        token_strings: list[str] | None = None,
        use_cuda_graph: bool = False,
        max_cache_len: int = 1024,
        use_tree_cuda_graph: bool = False,
        graph_buckets: tuple[int, ...] = (),
        use_triton_tree_attn: bool = False,
    ) -> None:
        self.model = model
        self.model.eval()
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.vocab_size = int(model.config.vocab_size)
        is_cuda = self.device.type == "cuda"
        self.use_tree_cuda_graph = bool(use_tree_cuda_graph and is_cuda)
        self.use_cuda_graph = bool((use_cuda_graph or use_tree_cuda_graph) and is_cuda)
        self.max_cache_len = int(max_cache_len)
        self.use_triton_tree_attn = False
        self._cg_prefix_len_gpu: torch.Tensor | None = None
        self._cg_end_kv_gpu: torch.Tensor | None = None

        if use_triton_tree_attn and is_cuda:
            if register_llr_attention():
                self.model.config._attn_implementation = "llr_tree"
                self.use_triton_tree_attn = True
                self._cg_prefix_len_gpu = torch.zeros((1,), dtype=torch.int32, device=self.device)
                self._cg_end_kv_gpu = torch.ones((1,), dtype=torch.int32, device=self.device)
                self.model.config._llr_attn_ctx = (
                    self._cg_prefix_len_gpu,
                    self._cg_end_kv_gpu,
                )

        if self.use_tree_cuda_graph and not graph_buckets:
            # SM89/TensorCore-aligned buckets (avoids B8/B24 tile-cliff overhead)
            buckets = (16, 32, 48)
        else:
            buckets = tuple(sorted({int(b) for b in graph_buckets if int(b) > 1}))
        self.graph_buckets: tuple[int, ...] = buckets if is_cuda else ()

        self._static_cache_obj: Any | None = None
        self._static_kv_wrapper: StaticKVCache | None = None
        self._graph_pool: Any | None = None
        self._graphs_ready: bool = False

        # 1-token CUDA Graph buffers
        self._cuda_graph: torch.cuda.CUDAGraph | None = None
        self._cg_tok: torch.Tensor | None = None
        self._cg_pos1d: torch.Tensor | None = None
        self._cg_pos2d: torch.Tensor | None = None
        self._cg_kv_idx: torch.Tensor | None = None
        self._cg_out_logits: torch.Tensor | None = None
        self._cg_out_argmax: torch.Tensor | None = None
        self._cg_zero: torch.Tensor | None = None
        self._cg_neg_inf: torch.Tensor | None = None
        attn_impl = getattr(model.config, "_attn_implementation", "sdpa")
        self._cg_is_sdpa: bool = attn_impl in ("sdpa", "llr_tree")

        # Multi-token bucketed CUDA Graphs (shared for tree verify, batched catchup & parallel beam)
        self._bucket_graphs: dict[int, _BucketGraph] = {}
        self.last_tree_top_ids: torch.Tensor | None = None
        self.last_tree_argmax: torch.Tensor | None = None

        # Optional EAGLE-3 3-layer auxiliary hidden-state capture hooks (zero overhead when off)
        self._aux_hooks_active: bool = False
        self._aux_hook_handles: list[Any] = []
        self._aux_slots: list[torch.Tensor | None] = [None, None, None]
        self.last_aux_hidden: torch.Tensor | None = None
        self.hidden_size: int = int(getattr(model.config, "hidden_size", 0))

        emb_layer = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
        self.embed_weight = emb_layer.weight.detach() if emb_layer is not None else None

        if token_strings is not None:
            self.token_strings = token_strings
        elif tokenizer is not None:
            vocab = tokenizer.get_vocab()
            arr = [""] * max(self.vocab_size, len(vocab))
            for tok_str, tid in vocab.items():
                if 0 <= tid < len(arr):
                    arr[tid] = tok_str
            self.token_strings = arr
        else:
            self.token_strings = None

    def enable_eagle3_aux_capture(
        self,
        output_layer_indices: tuple[int, int, int] | None = None,
    ) -> tuple[int, int, int]:
        """Attach 3 lightweight forward hooks capturing EAGLE-3 auxiliary target hidden states.

        Matches SafeAILab/vLLM/RedHatAI convention: captures inputs to layers ``(2, L//2, L-3)``,
        i.e. outputs of 0-based layers ``(1, L//2 - 1, L - 4)``. Re-captures CUDA graphs if needed.
        """
        if self._aux_hooks_active and output_layer_indices is None:
            return self._aux_layer_indices  # type: ignore[attr-defined]
        for h in self._aux_hook_handles:
            h.remove()
        self._aux_hook_handles.clear()

        base = getattr(self.model, "model", None)
        layers = getattr(base, "layers", None) if base is not None else None
        if layers is None or len(layers) == 0:
            raise RuntimeError("Target model does not expose model.layers for EAGLE-3 aux capture")
        n_layers = len(layers)
        if output_layer_indices is None:
            if n_layers >= 6:
                output_layer_indices = (1, n_layers // 2 - 1, n_layers - 4)
            else:
                output_layer_indices = (0, max(0, n_layers // 2 - 1), n_layers - 1)
        self._aux_layer_indices = tuple(int(i) for i in output_layer_indices)
        self._aux_slots = [None, None, None]

        for slot_idx, layer_idx in enumerate(self._aux_layer_indices):
            def _make_hook(s: int):
                def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                    hs = out[0] if isinstance(out, tuple) else out
                    self._aux_slots[s] = hs
                return _hook
            self._aux_hook_handles.append(layers[layer_idx].register_forward_hook(_make_hook(slot_idx)))

        self._aux_hooks_active = True
        # Force bucket graphs to re-capture with `out_aux` buffer included inside the CUDA Graph
        if self._graphs_ready and self._bucket_graphs:
            self._bucket_graphs.clear()
            self._graphs_ready = False
            self._cuda_graph = None
        return self._aux_layer_indices

    def new_cache(self) -> Any:
        from transformers.cache_utils import DynamicCache

        return DynamicCache()

    def new_sequence_cache(self) -> Any:
        """Return reusable StaticKVCache with pre-captured CUDA Graphs when enabled."""
        if not self.use_cuda_graph:
            return self.new_cache()
        if self._ensure_all_graphs():
            assert self._static_kv_wrapper is not None
            self._static_kv_wrapper.reset()
            return self._static_kv_wrapper
        return self.new_cache()

    def _build_static_mask(self, q_positions: torch.Tensor) -> torch.Tensor:
        """Build static-width causal mask ``(1, 1, Q, max_cache_len)`` masking slots ``> q_pos``."""
        assert self._cg_kv_idx is not None
        cond = self._cg_kv_idx <= q_positions.view(1, 1, -1, 1)
        if self._cg_is_sdpa:
            return cond
        assert self._cg_zero is not None and self._cg_neg_inf is not None
        return torch.where(cond, self._cg_zero, self._cg_neg_inf)

    def _make_empty_mask(self, b: int) -> torch.Tensor:
        if self._cg_is_sdpa:
            return torch.zeros((1, 1, b, self.max_cache_len), dtype=torch.bool, device=self.device)
        neg_inf = torch.finfo(self.dtype).min
        return torch.full((1, 1, b, self.max_cache_len), neg_inf, dtype=self.dtype, device=self.device)

    def _clear_mask(self, mask: torch.Tensor) -> None:
        if self._cg_is_sdpa:
            mask.fill_(False)
        else:
            mask.fill_(torch.finfo(self.dtype).min)

    def _mask_true_val(self) -> Any:
        return True if self._cg_is_sdpa else 0.0

    def _ensure_all_graphs(self) -> bool:
        """Allocate StaticCache and pre-capture 1-token + all configured bucket CUDA Graphs once."""
        if self._graphs_ready:
            return self._cuda_graph is not None
        if not self.use_cuda_graph:
            return False
        try:
            from transformers.cache_utils import StaticCache

            sc = StaticCache(config=self.model.config, max_cache_len=self.max_cache_len)
            self._static_cache_obj = sc
            self._static_kv_wrapper = StaticKVCache(sc, max_cache_len=self.max_cache_len)
            self._graph_pool = torch.cuda.graph_pool_handle()

            self._cg_tok = torch.zeros((1, 1), dtype=torch.long, device=self.device)
            self._cg_pos1d = torch.zeros((1,), dtype=torch.long, device=self.device)
            self._cg_pos2d = torch.zeros((1, 1), dtype=torch.long, device=self.device)
            self._cg_kv_idx = torch.arange(
                self.max_cache_len, dtype=torch.long, device=self.device
            ).view(1, 1, 1, self.max_cache_len)
            self._cg_zero = torch.zeros((), dtype=self.dtype, device=self.device)
            self._cg_neg_inf = torch.tensor(
                torch.finfo(self.dtype).min, dtype=self.dtype, device=self.device
            )
            self._cg_out_logits = torch.empty((self.vocab_size,), dtype=self.dtype, device=self.device)
            self._cg_out_argmax = torch.empty((), dtype=torch.long, device=self.device)

            def _step1() -> None:
                mask = self._build_static_mask(self._cg_pos1d)  # type: ignore[arg-type]
                out = self.model(
                    input_ids=self._cg_tok,
                    attention_mask=mask,
                    position_ids=self._cg_pos2d,
                    past_key_values=self._static_cache_obj,
                    use_cache=True,
                    cache_position=self._cg_pos1d,
                    logits_to_keep=1,
                )
                logits = out.logits[0, -1]
                self._cg_out_logits.copy_(logits)  # type: ignore[union-attr]
                self._cg_out_argmax.copy_(logits.argmax())  # type: ignore[union-attr]

            if self._cg_prefix_len_gpu is not None and self._cg_end_kv_gpu is not None:
                self._cg_prefix_len_gpu.fill_(0)
                self._cg_end_kv_gpu.fill_(1)
                self.model.config._llr_attn_ctx = (
                    self._cg_prefix_len_gpu,
                    self._cg_end_kv_gpu,
                )

            side = torch.cuda.Stream(device=self.device)
            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side), torch.no_grad():
                for _ in range(3):
                    self._static_kv_wrapper.reset()
                    self._cg_tok.zero_()
                    self._cg_pos1d.zero_()
                    self._cg_pos2d.zero_()
                    _step1()
            torch.cuda.current_stream(self.device).wait_stream(side)

            self._static_kv_wrapper.reset()
            g1 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g1, pool=self._graph_pool), torch.no_grad():
                _step1()
            self._static_kv_wrapper.reset()
            self._cuda_graph = g1

            # Capture each requested Q-token bucket sharing StaticCache and graph_pool
            for b in self.graph_buckets:
                if b >= self.max_cache_len:
                    continue
                self._capture_bucket_graph(b)

            self._static_kv_wrapper.reset()
            self._graphs_ready = True
            return True
        except Exception:
            self.use_cuda_graph = False
            self.use_tree_cuda_graph = False
            self._cuda_graph = None
            self._bucket_graphs.clear()
            self._graphs_ready = True
            return False

    def _capture_bucket_graph(self, b: int) -> None:
        assert self._static_kv_wrapper is not None and self._static_cache_obj is not None
        tok = torch.zeros((1, b), dtype=torch.long, device=self.device)
        arange_b = torch.arange(b, dtype=torch.long, device=self.device)
        pos1d = arange_b.clone()
        pos2d = arange_b.unsqueeze(0).clone()
        mask = self._make_empty_mask(b)
        tril_b = torch.tril(torch.ones((b, b), dtype=torch.bool, device=self.device))
        # Safe causal warmup mask on slots 0..b-1
        if self._cg_is_sdpa:
            mask[0, 0, :b, :b] = tril_b
        else:
            mask[0, 0, :b, :b] = torch.where(tril_b, self._cg_zero, self._cg_neg_inf)  # type: ignore[arg-type]
        out_logits = torch.empty((b, self.vocab_size), dtype=self.dtype, device=self.device)
        k_top = min(4, self.vocab_size)
        out_top4 = (
            torch.empty((b, k_top), dtype=torch.long, device=self.device)
            if self.use_tree_cuda_graph and k_top > 0
            else None
        )
        out_argmax = (
            torch.empty((b,), dtype=torch.long, device=self.device)
            if self.use_tree_cuda_graph and k_top > 0
            else None
        )
        out_aux = (
            torch.empty((b, 3 * self.hidden_size), dtype=self.dtype, device=self.device)
            if self._aux_hooks_active and self.hidden_size > 0
            else None
        )

        def _step_b() -> None:
            out = self.model(
                input_ids=tok,
                attention_mask=mask,
                position_ids=pos2d,
                past_key_values=self._static_cache_obj,
                use_cache=True,
                cache_position=pos1d,
            )
            logits_b = out.logits[0]
            out_logits.copy_(logits_b)
            if out_top4 is not None:
                out_top4.copy_(torch.topk(logits_b, k=k_top, dim=-1).indices)
            if out_argmax is not None:
                out_argmax.copy_(logits_b.argmax(dim=-1))
            if out_aux is not None:
                out_aux.copy_(torch.cat([self._aux_slots[0], self._aux_slots[1], self._aux_slots[2]], dim=-1)[0])  # type: ignore[list-item]

        if self._cg_prefix_len_gpu is not None and self._cg_end_kv_gpu is not None:
            self._cg_prefix_len_gpu.fill_(0)
            self._cg_end_kv_gpu.fill_(b)
            self.model.config._llr_attn_ctx = (
                self._cg_prefix_len_gpu,
                self._cg_end_kv_gpu,
            )

        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(2):
                self._static_kv_wrapper.reset()
                _step_b()
        torch.cuda.current_stream(self.device).wait_stream(side)

        self._static_kv_wrapper.reset()
        gb = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gb, pool=self._graph_pool), torch.no_grad():
            _step_b()
        self._static_kv_wrapper.reset()

        self._bucket_graphs[b] = _BucketGraph(
            bucket_size=b,
            graph=gb,
            tok=tok,
            pos1d=pos1d,
            pos2d=pos2d,
            mask=mask,
            out_logits=out_logits,
            arange_b=arange_b,
            tril_b=tril_b,
            out_aux=out_aux,
            out_top4=out_top4,
            out_argmax=out_argmax,
            tok_cpu=torch.zeros(b, dtype=torch.long, pin_memory=True),
            pos2d_cpu=torch.zeros(b, dtype=torch.long, pin_memory=True),
        )

    def next_bucket_size(self, n: int) -> int | None:
        """Return smallest captured bucket size >= ``n`` (used for zero-tax spare-slot stitching)."""
        for b in self.graph_buckets:
            if b >= n and b in self._bucket_graphs:
                return b
        return None

    def _select_bucket(self, n: int, kv_write_start: int, max_cache_len: int) -> _BucketGraph | None:
        for b in self.graph_buckets:
            if b >= n and kv_write_start + b <= max_cache_len:
                bg = self._bucket_graphs.get(b)
                if bg is not None:
                    return bg
        return None

    @torch.no_grad()
    def step_1tok_greedy(self, token_id: int, cache: StaticKVCache, pos: int) -> int:
        """Run captured 1-token CUDA-Graph decode step and return argmax token ID."""
        assert self._cuda_graph is not None and self._cg_tok is not None
        assert self._cg_pos1d is not None and self._cg_pos2d is not None and self._cg_out_argmax is not None
        if cache.seq_len != pos:
            cache._sync_cumulative_length(pos)
        self._cg_tok.fill_(token_id)
        self._cg_pos1d.fill_(pos)
        self._cg_pos2d.fill_(pos)
        if self._cg_prefix_len_gpu is not None and self._cg_end_kv_gpu is not None:
            self._cg_prefix_len_gpu.fill_(pos)
            self._cg_end_kv_gpu.fill_(pos + 1)
        self._cuda_graph.replay()
        cache.seq_len = pos + 1
        return int(self._cg_out_argmax.item())

    @torch.no_grad()
    def step_1tok_logits(self, token_id: int, cache: StaticKVCache, pos: int) -> torch.Tensor:
        """Run captured 1-token CUDA-Graph decode step and return cloned 1D logits."""
        assert self._cuda_graph is not None and self._cg_tok is not None
        assert self._cg_pos1d is not None and self._cg_pos2d is not None and self._cg_out_logits is not None
        if cache.seq_len != pos:
            cache._sync_cumulative_length(pos)
        self._cg_tok.fill_(token_id)
        self._cg_pos1d.fill_(pos)
        self._cg_pos2d.fill_(pos)
        if self._cg_prefix_len_gpu is not None and self._cg_end_kv_gpu is not None:
            self._cg_prefix_len_gpu.fill_(pos)
            self._cg_end_kv_gpu.fill_(pos + 1)
        self._cuda_graph.replay()
        cache.seq_len = pos + 1
        return self._cg_out_logits.clone()

    @torch.no_grad()
    def step_catchup_logits(
        self,
        tokens: list[int],
        cache: StaticKVCache,
        start_pos: int,
    ) -> torch.Tensor:
        """Feed ``len(tokens)`` contiguous tokens in ONE pass and return the last token's 1D logits."""
        m = len(tokens)
        if m == 1 and self._cuda_graph is not None:
            return self.step_1tok_logits(tokens[0], cache, start_pos)

        bg = self._select_bucket(m, start_pos, cache.max_cache_len)
        if bg is not None:
            b = bg.bucket_size
            tok_t = torch.tensor(tokens, dtype=torch.long, device=self.device)
            bg.tok[0, :m].copy_(tok_t)
            if m < b:
                bg.tok[0, m:b].zero_()
            bg.pos1d.copy_(bg.arange_b + start_pos)
            bg.pos2d[0, :m].copy_(bg.arange_b[:m] + start_pos)
            if m < b:
                bg.pos2d[0, m:b].zero_()

            self._clear_mask(bg.mask)
            tval = self._mask_true_val()
            if start_pos > 0:
                bg.mask[0, 0, :m, :start_pos] = tval
            if self._cg_is_sdpa:
                bg.mask[0, 0, :m, start_pos : start_pos + m] = bg.tril_b[:m, :m]
            else:
                bg.mask[0, 0, :m, start_pos : start_pos + m] = torch.where(
                    bg.tril_b[:m, :m], self._cg_zero, self._cg_neg_inf  # type: ignore[arg-type]
                )
            if m < b:
                bg.mask[0, 0, m:b, 0] = tval

            cache._sync_cumulative_length(start_pos)
            if self._cg_prefix_len_gpu is not None and self._cg_end_kv_gpu is not None:
                self._cg_prefix_len_gpu.fill_(start_pos)
                self._cg_end_kv_gpu.fill_(start_pos + m)
            bg.graph.replay()
            cache.set_seq_len(start_pos + m)
            return bg.out_logits[m - 1].clone()

        # Eager StaticCache sequence pass (e.g. initial prompt prefill or m > max_bucket)
        if start_pos + m > cache.max_cache_len:
            raise ValueError(
                f"Sequence length {start_pos + m} exceeds StaticKVCache max_cache_len={cache.max_cache_len}"
            )
        input_ids = torch.tensor(tokens, dtype=torch.long, device=self.device).unsqueeze(0)
        cache_position = torch.arange(start_pos, start_pos + m, dtype=torch.long, device=self.device)
        mask = self._build_static_mask(cache_position)
        cache._sync_cumulative_length(start_pos)
        out = self.model(
            input_ids=input_ids,
            attention_mask=mask,
            position_ids=cache_position.unsqueeze(0),
            past_key_values=cache.cache,
            use_cache=True,
            cache_position=cache_position,
            logits_to_keep=1,
        )
        cache.set_seq_len(start_pos + m)
        return out.logits[0, -1]

    @torch.no_grad()
    def step_parallel_beam(
        self,
        token_ids: list[int],
        rope_positions: list[int],
        ancestor_slots_list: list[list[int]],
        base_len: int,
        write_start: int,
        cache: StaticKVCache,
    ) -> tuple[torch.Tensor, int]:
        """Expand ``k`` frontier tree nodes simultaneously in ONE shared-KV pass.

        Returns ``(logits_of_shape_(k, V), slots_consumed)``.
        """
        k = len(token_ids)
        assert k >= 1
        # Fast contiguous 1-token path (e.g. single high-confidence branch with no skipped tree slots)
        if (
            k == 1
            and self._cuda_graph is not None
            and rope_positions[0] == write_start
            and len(ancestor_slots_list[0]) == write_start - base_len
        ):
            logits_1d = self.step_1tok_logits(token_ids[0], cache, write_start)
            return logits_1d.unsqueeze(0), 1

        bg = self._select_bucket(k, write_start, cache.max_cache_len)
        if bg is not None:
            b = bg.bucket_size
            bg.tok[0, :k].copy_(torch.tensor(token_ids, dtype=torch.long, device=self.device))
            if k < b:
                bg.tok[0, k:b].zero_()
            bg.pos2d[0, :k].copy_(torch.tensor(rope_positions, dtype=torch.long, device=self.device))
            if k < b:
                bg.pos2d[0, k:b].zero_()
            bg.pos1d.copy_(bg.arange_b + write_start)

            self._clear_mask(bg.mask)
            tval = self._mask_true_val()
            if base_len > 0:
                bg.mask[0, 0, :k, :base_len] = tval
            # Fill sparse ancestor + self slots for each of the k frontier nodes
            span = (write_start + k) - base_len
            sub_bool = [[False] * span for _ in range(k)]
            for i in range(k):
                for s in ancestor_slots_list[i]:
                    sub_bool[i][s - base_len] = True
                sub_bool[i][write_start + i - base_len] = True
            sub_t = torch.tensor(sub_bool, dtype=torch.bool, device=self.device)
            if self._cg_is_sdpa:
                bg.mask[0, 0, :k, base_len : write_start + k] = sub_t
            else:
                bg.mask[0, 0, :k, base_len : write_start + k] = torch.where(
                    sub_t, self._cg_zero, self._cg_neg_inf  # type: ignore[arg-type]
                )
            if k < b:
                bg.mask[0, 0, k:b, 0] = tval

            cache._sync_cumulative_length(write_start)
            if self._cg_prefix_len_gpu is not None and self._cg_end_kv_gpu is not None:
                self._cg_prefix_len_gpu.fill_(base_len)
                self._cg_end_kv_gpu.fill_(write_start + k)
            bg.graph.replay()
            cache.seq_len = write_start + b
            return bg.out_logits[:k].clone(), b

        # Eager StaticCache fallback if k > max_bucket or no bucket captured
        mask = self._make_empty_mask(k)
        tval = self._mask_true_val()
        if base_len > 0:
            mask[0, 0, :k, :base_len] = tval
        span = (write_start + k) - base_len
        sub_bool = [[False] * span for _ in range(k)]
        for i in range(k):
            for s in ancestor_slots_list[i]:
                sub_bool[i][s - base_len] = True
            sub_bool[i][write_start + i - base_len] = True
        sub_t = torch.tensor(sub_bool, dtype=torch.bool, device=self.device)
        if self._cg_is_sdpa:
            mask[0, 0, :k, base_len : write_start + k] = sub_t
        else:
            mask[0, 0, :k, base_len : write_start + k] = torch.where(
                sub_t, self._cg_zero, self._cg_neg_inf  # type: ignore[arg-type]
            )
        tok_t = torch.tensor(token_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        pos2d = torch.tensor(rope_positions, dtype=torch.long, device=self.device).unsqueeze(0)
        pos1d = torch.arange(write_start, write_start + k, dtype=torch.long, device=self.device)
        cache._sync_cumulative_length(write_start)
        out = self.model(
            input_ids=tok_t,
            attention_mask=mask,
            position_ids=pos2d,
            past_key_values=cache.cache,
            use_cache=True,
            cache_position=pos1d,
        )
        cache.seq_len = write_start + k
        return out.logits[0], k

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor, cache: Any) -> torch.Tensor:
        seq_len = input_ids.shape[1]
        cache_position = torch.arange(0, seq_len, dtype=torch.long, device=self.device)
        position_ids = cache_position.unsqueeze(0)
        if isinstance(cache, StaticKVCache):
            if seq_len > cache.max_cache_len:
                raise ValueError(
                    f"Prompt length {seq_len} exceeds StaticKVCache max_cache_len={cache.max_cache_len}"
                )
            mask = self._build_static_mask(cache_position)
            cache.reset()
            prev_ctx = getattr(self.model.config, "_llr_attn_ctx", None)
            if self.use_triton_tree_attn:
                self.model.config._llr_attn_ctx = None
            try:
                out = self.model(
                    input_ids=input_ids.to(self.device),
                    attention_mask=mask,
                    position_ids=position_ids,
                    past_key_values=cache.cache,
                    use_cache=True,
                    cache_position=cache_position,
                    logits_to_keep=1,
                )
            finally:
                if self.use_triton_tree_attn:
                    self.model.config._llr_attn_ctx = prev_ctx
            cache.set_seq_len(seq_len)
            if self._aux_hooks_active:
                self.last_aux_hidden = torch.cat(
                    [self._aux_slots[0], self._aux_slots[1], self._aux_slots[2]], dim=-1  # type: ignore[list-item]
                )[0].clone()
            return out.logits[0, -1]
        out = self.model(
            input_ids=input_ids.to(self.device),
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
            cache_position=cache_position,
            logits_to_keep=1,
        )
        if self._aux_hooks_active:
            self.last_aux_hidden = torch.cat(
                [self._aux_slots[0], self._aux_slots[1], self._aux_slots[2]], dim=-1  # type: ignore[list-item]
            )[0].clone()
        return out.logits[0, -1]

    @torch.no_grad()
    def forward_sequence(self, input_ids: torch.Tensor, cache: Any, start_pos: int) -> torch.Tensor:
        seq_len = input_ids.shape[1]
        if isinstance(cache, StaticKVCache):
            if start_pos + seq_len > cache.max_cache_len:
                raise ValueError(
                    f"Sequence length {start_pos + seq_len} exceeds StaticKVCache max_cache_len={cache.max_cache_len}"
                )
            if seq_len > 1 and (start_pos == 0 or seq_len > 4):
                cache_position = torch.arange(
                    start_pos, start_pos + seq_len, dtype=torch.long, device=self.device
                )
                mask = self._build_static_mask(cache_position)
                cache._sync_cumulative_length(start_pos)
                out = self.model(
                    input_ids=input_ids.to(self.device),
                    attention_mask=mask,
                    position_ids=cache_position.unsqueeze(0),
                    past_key_values=cache.cache,
                    use_cache=True,
                    cache_position=cache_position,
                )
                cache.set_seq_len(start_pos + seq_len)
                return out.logits[0]
            toks = input_ids[0].tolist()
            rows = [self.step_1tok_logits(int(t), cache, start_pos + i) for i, t in enumerate(toks)]
            return torch.stack(rows, dim=0)
        cache_position = torch.arange(start_pos, start_pos + seq_len, dtype=torch.long, device=self.device)
        position_ids = cache_position.unsqueeze(0)
        out = self.model(
            input_ids=input_ids.to(self.device),
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
            cache_position=cache_position,
        )
        return out.logits[0]

    @torch.no_grad()
    def forward_tree(self, tree: DraftTree, cache: Any, kv_len: int) -> torch.Tensor:
        n = len(tree)
        self.last_tree_top_ids = None
        self.last_tree_argmax = None
        if isinstance(cache, StaticKVCache):
            bg = self._select_bucket(n, kv_len, cache.max_cache_len)
            if bg is not None:
                b = bg.bucket_size
                if bg.tok_cpu is not None and bg.pos2d_cpu is not None:
                    nodes = tree.nodes
                    for i in range(n):
                        nd = nodes[i]
                        bg.tok_cpu[i] = nd.token_id
                        bg.pos2d_cpu[i] = kv_len + nd.depth
                    if n < b:
                        bg.tok_cpu[n:b].zero_()
                        bg.pos2d_cpu[n:b].zero_()
                    bg.tok[0].copy_(bg.tok_cpu, non_blocking=True)
                    bg.pos2d[0].copy_(bg.pos2d_cpu, non_blocking=True)
                else:
                    bg.tok[0, :n].copy_(tree.token_ids_tensor(device=self.device)[0])
                    if n < b:
                        bg.tok[0, n:b].zero_()
                    bg.pos2d[0, :n].copy_(tree.position_ids_tensor(kv_len=kv_len, device=self.device)[0])
                    if n < b:
                        bg.pos2d[0, n:b].zero_()
                bg.pos1d.copy_(bg.arange_b + kv_len)

                self._clear_mask(bg.mask)
                tval = self._mask_true_val()
                if kv_len > 0:
                    bg.mask[0, 0, :n, :kv_len] = tval
                tree_bool = tree.ancestor_mask(device=self.device)
                if self._cg_is_sdpa:
                    bg.mask[0, 0, :n, kv_len : kv_len + n] = tree_bool
                else:
                    bg.mask[0, 0, :n, kv_len : kv_len + n] = torch.where(
                        tree_bool, self._cg_zero, self._cg_neg_inf  # type: ignore[arg-type]
                    )
                if n < b:
                    bg.mask[0, 0, n:b, 0] = tval

                cache._sync_cumulative_length(kv_len)
                if self._cg_prefix_len_gpu is not None and self._cg_end_kv_gpu is not None:
                    self._cg_prefix_len_gpu.fill_(kv_len)
                    self._cg_end_kv_gpu.fill_(kv_len + n)
                bg.graph.replay()
                cache.seq_len = kv_len + b
                if bg.out_top4 is not None:
                    self.last_tree_top_ids = bg.out_top4[:n]
                if bg.out_argmax is not None:
                    self.last_tree_argmax = bg.out_argmax[:n]
                if self._aux_hooks_active and bg.out_aux is not None:
                    self.last_aux_hidden = bg.out_aux[:n]
                return bg.out_logits[:n]

            # Eager StaticCache tree fallback
            if kv_len + n > cache.max_cache_len:
                raise ValueError(
                    f"Tree length {kv_len + n} exceeds StaticKVCache max_cache_len={cache.max_cache_len}"
                )
            mask = self._make_empty_mask(n)
            tval = self._mask_true_val()
            if kv_len > 0:
                mask[0, 0, :n, :kv_len] = tval
            tree_bool = tree.ancestor_mask(device=self.device)
            if self._cg_is_sdpa:
                mask[0, 0, :n, kv_len : kv_len + n] = tree_bool
            else:
                mask[0, 0, :n, kv_len : kv_len + n] = torch.where(
                    tree_bool, self._cg_zero, self._cg_neg_inf  # type: ignore[arg-type]
                )
            input_ids = tree.token_ids_tensor(device=self.device)
            position_ids = tree.position_ids_tensor(kv_len=kv_len, device=self.device)
            cache_position = torch.arange(kv_len, kv_len + n, dtype=torch.long, device=self.device)
            cache._sync_cumulative_length(kv_len)
            out = self.model(
                input_ids=input_ids,
                attention_mask=mask,
                position_ids=position_ids,
                past_key_values=cache.cache,
                use_cache=True,
                cache_position=cache_position,
            )
            cache.seq_len = kv_len + n
            if self._aux_hooks_active:
                self.last_aux_hidden = torch.cat(
                    [self._aux_slots[0], self._aux_slots[1], self._aux_slots[2]], dim=-1  # type: ignore[list-item]
                )[0]
            return out.logits[0]

        input_ids = tree.token_ids_tensor(device=self.device)
        position_ids = tree.position_ids_tensor(kv_len=kv_len, device=self.device)
        cache_position = torch.arange(kv_len, kv_len + n, dtype=torch.long, device=self.device)
        attention_mask = tree.build_attention_mask(kv_len=kv_len, dtype=self.dtype, device=self.device)
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
            cache_position=cache_position,
        )
        if self._aux_hooks_active:
            self.last_aux_hidden = torch.cat(
                [self._aux_slots[0], self._aux_slots[1], self._aux_slots[2]], dim=-1  # type: ignore[list-item]
            )[0]
        return out.logits[0]


class CallableModelBackend:
    """Synthetic sequence-logits backend for exact mathematical & tree-cache unit testing.

    ``logits_fn(prefix_tokens)`` must return 1D tensor ``(vocab_size,)`` given full history.
    """

    def __init__(
        self,
        vocab_size: int,
        logits_fn: Callable[[list[int]], torch.Tensor],
        embed_weight: torch.Tensor | None = None,
        token_strings: list[str] | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.vocab_size = vocab_size
        self.logits_fn = logits_fn
        self.embed_weight = embed_weight
        self.token_strings = token_strings
        self.device = torch.device(device)
        self.dtype = dtype

    def new_cache(self) -> TensorKVCache:
        return TensorKVCache()

    def prefill(self, input_ids: torch.Tensor, cache: TensorKVCache) -> torch.Tensor:
        tokens = [int(x) for x in input_ids[0].tolist()]
        cache.append(tokens)
        return self.logits_fn(list(cache.token_history)).to(device=self.device, dtype=self.dtype)

    def forward_sequence(
        self, input_ids: torch.Tensor, cache: TensorKVCache, start_pos: int
    ) -> torch.Tensor:
        assert cache.get_seq_length() == start_pos, (
            f"KV cache desync: expected start_pos={start_pos}, got {cache.get_seq_length()}"
        )
        tokens = [int(x) for x in input_ids[0].tolist()]
        rows = []
        for tok in tokens:
            cache.append([tok])
            rows.append(self.logits_fn(list(cache.token_history)).to(device=self.device, dtype=self.dtype))
        return torch.stack(rows, dim=0)

    def forward_tree(self, tree: DraftTree, cache: TensorKVCache, kv_len: int) -> torch.Tensor:
        assert cache.get_seq_length() == kv_len, (
            f"KV cache desync: expected kv_len={kv_len}, got {cache.get_seq_length()}"
        )
        base_prefix = list(cache.token_history)
        node_prefixes: list[list[int]] = []
        rows = []
        for i, node in enumerate(tree.nodes):
            if node.parent_idx < 0:
                path = base_prefix + [node.token_id]
            else:
                path = node_prefixes[node.parent_idx] + [node.token_id]
            node_prefixes.append(path)
            rows.append(self.logits_fn(path).to(device=self.device, dtype=self.dtype))
        cache.append([n.token_id for n in tree.nodes])
        return torch.stack(rows, dim=0)

    def eval_paths(self, base_prefix: list[int], paths: list[list[int]]) -> torch.Tensor:
        """Evaluate multiple candidate token paths branching off ``base_prefix`` (for CPU beam tests)."""
        rows = [
            self.logits_fn(base_prefix + p).to(device=self.device, dtype=self.dtype)
            for p in paths
        ]
        return torch.stack(rows, dim=0)


@dataclass
class DecodeTelemetry:
    """Detailed execution telemetry for benchmarking and ablations."""

    method: str
    tokens_generated: int = 0
    target_forward_passes: int = 0
    draft_forward_passes: int = 0
    wall_time_s: float = 0.0
    prefill_time_s: float = 0.0
    target_time_s: float = 0.0
    draft_time_s: float = 0.0
    verify_overhead_time_s: float = 0.0
    total_rejections: int = 0
    graft_attempts: int = 0
    graft_hits: int = 0
    salvaged_tokens_total: int = 0
    salvaged_by_lineage: dict[str, int] = field(
        default_factory=lambda: {
            "sub": 0,
            "ins": 0,
            "del": 0,
            "suffix": 0,
            "bank": 0,
            "recycle": 0,
            "draft": 0,
        }
    )
    fast_path_bypasses: int = 0
    fast_path_hits: int = 0
    suffix_fast_path_bypasses: int = 0
    suffix_fast_path_hits: int = 0

    @property
    def tokens_per_sec(self) -> float:
        return self.tokens_generated / max(self.wall_time_s, 1e-9)

    @property
    def mean_accepted_per_pass(self) -> float:
        return self.tokens_generated / max(self.target_forward_passes, 1)

    @property
    def draft_overhead_pct(self) -> float:
        return 100.0 * self.draft_time_s / max(self.wall_time_s, 1e-9)

    @property
    def graft_hit_rate(self) -> float:
        return self.graft_hits / max(self.graft_attempts, 1)

    @property
    def salvaged_per_rejection(self) -> float:
        return self.salvaged_tokens_total / max(self.total_rejections, 1)


@dataclass
class GenerationResult:
    """Output sequence plus telemetry from a decoding run."""

    prompt_ids: list[int]
    generated_ids: list[int]
    telemetry: DecodeTelemetry


def _sync_cuda_if_needed(device: torch.device, sync_timing: bool) -> None:
    if sync_timing and device.type == "cuda":
        torch.cuda.synchronize(device)


class StandardARDecoder:
    """Exact baseline autoregressive decoder using ``ModelBackend``."""

    def __init__(self, target: ModelBackend) -> None:
        self.target = target

    def generate(
        self,
        prompt_ids: list[int] | torch.Tensor,
        max_new_tokens: int,
        sampling: SamplingConfig | None = None,
        eos_token_id: int | None = None,
        seed: int | None = None,
        sync_timing: bool = False,
    ) -> GenerationResult:
        sampling = sampling or SamplingConfig()
        rng = torch.Generator().manual_seed(seed) if seed is not None else None
        prompt_list = (
            [int(x) for x in prompt_ids.view(-1).tolist()]
            if isinstance(prompt_ids, torch.Tensor)
            else [int(x) for x in prompt_ids]
        )
        if not prompt_list:
            raise ValueError("prompt_ids must be non-empty")

        tel = DecodeTelemetry(method="standard_ar")
        use_seq_static = (
            hasattr(self.target, "new_sequence_cache")
            and getattr(self.target, "use_cuda_graph", False)
            and (len(prompt_list) + max_new_tokens <= getattr(self.target, "max_cache_len", 0))
        )
        cache = self.target.new_sequence_cache() if use_seq_static else self.target.new_cache()  # type: ignore[attr-defined]
        prompt_tensor = torch.tensor(prompt_list, dtype=torch.long, device=self.target.device).unsqueeze(0)

        t0 = time.perf_counter()
        _sync_cuda_if_needed(self.target.device, sync_timing)
        tp0 = time.perf_counter()
        logits = self.target.prefill(prompt_tensor, cache)
        _sync_cuda_if_needed(self.target.device, sync_timing)
        tel.prefill_time_s = time.perf_counter() - tp0
        tel.target_forward_passes += 1

        next_tok, _ = sample_token(logits, sampling, generator=rng)
        generated = [next_tok]
        pos = len(prompt_list)

        is_static = isinstance(cache, StaticKVCache) and hasattr(self.target, "step_1tok_greedy")
        while len(generated) < max_new_tokens and (eos_token_id is None or next_tok != eos_token_id):
            _sync_cuda_if_needed(self.target.device, sync_timing)
            tt0 = time.perf_counter()
            if is_static:
                if sampling.is_greedy:
                    next_tok = self.target.step_1tok_greedy(next_tok, cache, pos)  # type: ignore[attr-defined]
                else:
                    step_logits = self.target.step_1tok_logits(next_tok, cache, pos)  # type: ignore[attr-defined]
                    next_tok, _ = sample_token(step_logits, sampling, generator=rng)
            else:
                step_tensor = torch.tensor([[next_tok]], dtype=torch.long, device=self.target.device)
                seq_logits = self.target.forward_sequence(step_tensor, cache, start_pos=pos)
                next_tok, _ = sample_token(seq_logits[-1], sampling, generator=rng)
            _sync_cuda_if_needed(self.target.device, sync_timing)
            tel.target_time_s += time.perf_counter() - tt0
            tel.target_forward_passes += 1
            pos += 1
            generated.append(next_tok)

        _sync_cuda_if_needed(self.target.device, sync_timing)
        tel.wall_time_s = time.perf_counter() - t0
        tel.tokens_generated = len(generated)
        return GenerationResult(prompt_ids=prompt_list, generated_ids=generated, telemetry=tel)


class LLREngine:
    """Unified 100% lossless speculative engine supporting Std-SD, Tree-SD, LLR v1 & v2."""

    def __init__(
        self,
        target: ModelBackend,
        draft: ModelBackend | None,
        config: LLRConfig | None = None,
        mode: str = "llr",
        corpus_index: CorpusSuffixIndex | None = None,
    ) -> None:
        self.target = target
        self.draft = draft
        self.config = config or LLRConfig()
        self.mode = mode
        self.corpus_index = corpus_index
        self.edit_gate = EditGate(
            self.config.edit_gate,
            embed_weight=target.embed_weight,
            token_strings=target.token_strings,
        )

    def _sync_draft_prefix(
        self,
        committed_prefix: list[int],
        root_token: int,
        draft_cache: Any,
        draft_history: list[int],
        tel: DecodeTelemetry,
    ) -> tuple[torch.Tensor, list[int]]:
        """Sync draft KV cache with ``committed_prefix + [root_token]`` in a single batched pass."""
        assert self.draft is not None
        desired_prefix = committed_prefix + [root_token]
        lcp = 0
        max_lcp = min(len(draft_history), len(desired_prefix) - 1)
        while lcp < max_lcp and draft_history[lcp] == desired_prefix[lcp]:
            lcp += 1

        if lcp < len(draft_history):
            crop_kv_cache(draft_cache, lcp)
            draft_history = draft_history[:lcp]

        missing = desired_prefix[lcp:]
        if isinstance(draft_cache, StaticKVCache) and hasattr(self.draft, "step_catchup_logits"):
            root_logits = self.draft.step_catchup_logits(missing, draft_cache, start_pos=lcp)  # type: ignore[attr-defined]
            tel.draft_forward_passes += 1
        else:
            missing_tensor = torch.tensor(missing, dtype=torch.long, device=self.draft.device).unsqueeze(0)
            seq_logits = self.draft.forward_sequence(missing_tensor, draft_cache, start_pos=lcp)
            tel.draft_forward_passes += 1
            root_logits = seq_logits[-1]

        draft_history = list(desired_prefix)
        return root_logits, draft_history

    def _draft_tree(
        self,
        committed_prefix: list[int],
        root_token: int,
        draft_cache: Any,
        draft_history: list[int],
        sampling: SamplingConfig,
        rng: torch.Generator | None,
        tel: DecodeTelemetry,
        sync_timing: bool,
        depth_override: int | None = None,
        max_nodes: int | None = None,
    ) -> tuple[DraftTree, list[int]]:
        """Build standard chain (b=1) or shallow tree (b>1) DraftTree rooted at ``root_token``."""
        assert self.draft is not None
        gamma = self.config.draft_len if depth_override is None else max(0, int(depth_override))
        node_cap = (
            max(1, min(int(self.config.max_tree_nodes), int(self.config.draft_max_nodes)))
            if max_nodes is None
            else max(1, int(max_nodes))
        )
        if gamma <= 0 or node_cap <= 1:
            return DraftTree(root_token=root_token), draft_history

        _sync_cuda_if_needed(self.draft.device, sync_timing)
        td0 = time.perf_counter()
        root_logits, draft_history = self._sync_draft_prefix(
            committed_prefix=committed_prefix,
            root_token=root_token,
            draft_cache=draft_cache,
            draft_history=draft_history,
            tel=tel,
        )
        is_static = isinstance(draft_cache, StaticKVCache) and hasattr(self.draft, "step_1tok_logits")
        desired_len = len(draft_history)

        tree = DraftTree(root_token=root_token)
        branching = max(1, self.config.draft_branching)

        depth1_nodes: list[int] = []
        if sampling.is_greedy:
            if branching == 1:
                c_idx = tree.add_child(
                    0, int(torch.argmax(root_logits).item()), lineage="draft", q_probs=None, max_nodes=node_cap
                )
                if c_idx is not None:
                    depth1_nodes.append(c_idx)
            else:
                _top_vals, top_idx = torch.topk(root_logits, k=min(branching, root_logits.shape[0]))
                for tid in top_idx.tolist():
                    if len(tree) >= node_cap:
                        break
                    c_idx = tree.add_child(0, int(tid), lineage="draft", q_probs=None, max_nodes=node_cap)
                    if c_idx is not None:
                        depth1_nodes.append(c_idx)
        else:
            base_q = logits_to_probs(root_logits, sampling)
            cur_q = base_q.clone()
            for _ in range(branching):
                if tree.virtual_nodes >= node_cap or cur_q.sum().item() <= 1e-12:
                    break
                cur_q = cur_q / cur_q.sum()
                cand_tok = sample_from_probs(cur_q, generator=rng)
                c_idx = tree.add_child(0, cand_tok, lineage="draft", q_probs=cur_q.clone(), max_nodes=node_cap)
                if c_idx is not None:
                    depth1_nodes.append(c_idx)
                cur_q[cand_tok] = 0.0

        if not depth1_nodes or gamma == 1:
            _sync_cuda_if_needed(self.draft.device, sync_timing)
            tel.draft_time_s += time.perf_counter() - td0
            return tree, draft_history

        curr_idx = depth1_nodes[0]
        curr_tok = tree.nodes[curr_idx].token_id
        for _step in range(1, gamma):
            if tree.virtual_nodes >= node_cap:
                break
            pos = len(draft_history)
            if is_static:
                if sampling.is_greedy:
                    nxt_tok = self.draft.step_1tok_greedy(curr_tok, draft_cache, pos)  # type: ignore[attr-defined]
                    nxt_idx = tree.add_child(curr_idx, nxt_tok, lineage="draft", q_probs=None, max_nodes=node_cap)
                else:
                    d_logits = self.draft.step_1tok_logits(curr_tok, draft_cache, pos)  # type: ignore[attr-defined]
                    q_probs = logits_to_probs(d_logits, sampling)
                    nxt_tok = sample_from_probs(q_probs, generator=rng)
                    nxt_idx = tree.add_child(curr_idx, nxt_tok, lineage="draft", q_probs=q_probs, max_nodes=node_cap)
            else:
                step_tensor = torch.tensor([[curr_tok]], dtype=torch.long, device=self.draft.device)
                d_logits = self.draft.forward_sequence(step_tensor, draft_cache, start_pos=pos)[-1]
                if sampling.is_greedy:
                    nxt_tok = int(torch.argmax(d_logits).item())
                    nxt_idx = tree.add_child(curr_idx, nxt_tok, lineage="draft", q_probs=None, max_nodes=node_cap)
                else:
                    q_probs = logits_to_probs(d_logits, sampling)
                    nxt_tok = sample_from_probs(q_probs, generator=rng)
                    nxt_idx = tree.add_child(curr_idx, nxt_tok, lineage="draft", q_probs=q_probs, max_nodes=node_cap)
            tel.draft_forward_passes += 1
            draft_history.append(curr_tok)
            if nxt_idx is None:
                break
            curr_idx = nxt_idx
            curr_tok = nxt_tok

        if branching > 1 and len(depth1_nodes) > 1 and gamma >= 2:
            anchor_len = desired_len
            for sec_idx in depth1_nodes[1:]:
                if tree.virtual_nodes >= node_cap:
                    break
                sec_tok = tree.nodes[sec_idx].token_id
                crop_kv_cache(draft_cache, anchor_len)
                draft_history = draft_history[:anchor_len]
                if is_static:
                    if sampling.is_greedy:
                        nxt_tok = self.draft.step_1tok_greedy(sec_tok, draft_cache, anchor_len)  # type: ignore[attr-defined]
                        tree.add_child(sec_idx, nxt_tok, lineage="draft", q_probs=None, max_nodes=node_cap)
                    else:
                        d_logits = self.draft.step_1tok_logits(sec_tok, draft_cache, anchor_len)  # type: ignore[attr-defined]
                        q_probs = logits_to_probs(d_logits, sampling)
                        nxt_tok = sample_from_probs(q_probs, generator=rng)
                        tree.add_child(sec_idx, nxt_tok, lineage="draft", q_probs=q_probs, max_nodes=node_cap)
                else:
                    step_tensor = torch.tensor([[sec_tok]], dtype=torch.long, device=self.draft.device)
                    d_logits = self.draft.forward_sequence(step_tensor, draft_cache, start_pos=anchor_len)[-1]
                    if sampling.is_greedy:
                        nxt_tok = int(torch.argmax(d_logits).item())
                        tree.add_child(sec_idx, nxt_tok, lineage="draft", q_probs=None, max_nodes=node_cap)
                    else:
                        q_probs = logits_to_probs(d_logits, sampling)
                        nxt_tok = sample_from_probs(q_probs, generator=rng)
                        tree.add_child(sec_idx, nxt_tok, lineage="draft", q_probs=q_probs, max_nodes=node_cap)
                tel.draft_forward_passes += 1
                draft_history.append(sec_tok)

        _sync_cuda_if_needed(self.draft.device, sync_timing)
        tel.draft_time_s += time.perf_counter() - td0
        return tree, draft_history

    def _draft_parallel_beam_tree(
        self,
        committed_prefix: list[int],
        root_token: int,
        draft_cache: Any,
        draft_history: list[int],
        sampling: SamplingConfig,
        rng: torch.Generator | None,
        tel: DecodeTelemetry,
        sync_timing: bool,
        max_depth_override: int | None = None,
        step_budget: StepBudget | None = None,
    ) -> tuple[DraftTree, list[int]]:
        """Global-Priority Best-First Parallel Shared-KV Beam-Tree Drafter (100% lossless).

        Expands up to ``B = draft_beam_width`` highest-cumulative-probability frontier nodes
        simultaneously in ONE shared-KV CUDA-Graph pass, with confidence-adaptive early stop
        and deep extension past fixed ``gamma``.
        """
        assert self.draft is not None
        beam_w = max(1, int(self.config.draft_beam_width))
        max_depth = (
            int(max_depth_override)
            if max_depth_override is not None
            else (
                step_budget.draft_max_depth
                if step_budget is not None
                else int(self.config.draft_max_depth or self.config.draft_len)
            )
        )
        if max_depth <= 0:
            return DraftTree(root_token=root_token), draft_history

        min_depth = min(
            max(1, step_budget.draft_min_depth if step_budget is not None else int(self.config.draft_min_depth)),
            max_depth,
        )
        stop_prob = float(self.config.draft_stop_prob)
        min_frontier_gain = (
            step_budget.draft_min_frontier_gain
            if step_budget is not None
            else float(self.config.draft_min_frontier_gain)
        )
        cliff_guard = (
            step_budget.draft_bucket_cliff_guard
            if step_budget is not None
            else bool(self.config.draft_bucket_cliff_guard)
        )
        max_nodes = (
            min(step_budget.draft_max_nodes, step_budget.max_tree_nodes)
            if step_budget is not None
            else min(int(self.config.draft_max_nodes), int(self.config.max_tree_nodes))
        )

        _sync_cuda_if_needed(self.draft.device, sync_timing)
        td0 = time.perf_counter()

        root_logits, draft_history = self._sync_draft_prefix(
            committed_prefix=committed_prefix,
            root_token=root_token,
            draft_cache=draft_cache,
            draft_history=draft_history,
            tel=tel,
        )
        base_len = len(draft_history)
        use_static_beam = isinstance(draft_cache, StaticKVCache) and hasattr(
            self.draft, "step_parallel_beam"
        )
        use_callable_beam = hasattr(self.draft, "eval_paths")

        # Fallback to standard tree drafter on eager HF DynamicCache without StaticCache
        if not use_static_beam and not use_callable_beam:
            _sync_cuda_if_needed(self.draft.device, sync_timing)
            tel.draft_time_s += time.perf_counter() - td0
            return self._draft_tree(
                committed_prefix=committed_prefix,
                root_token=root_token,
                draft_cache=draft_cache,
                draft_history=draft_history,
                sampling=sampling,
                rng=rng,
                tel=tel,
                sync_timing=sync_timing,
                depth_override=min(max_depth, self.config.draft_len),
                max_nodes=max_nodes,
            )

        tree = DraftTree(root_token=root_token)
        # Map tree node_idx -> list of KV slots >= base_len of its ancestors (inclusive of self once expanded)
        ancestor_slots: dict[int, list[int]] = {0: []}
        # Map tree node_idx -> token path after root_token (used for CallableModelBackend tests)
        node_paths: dict[int, list[int]] = {0: []}
        unexpanded: list[tuple[float, int]] = []  # (cum_prob, node_idx)

        def _extract_greedy_batch(
            logits_2d: torch.Tensor,
            parent_cums: list[float],
            k_cap: int,
            min_rel: float,
        ) -> list[list[tuple[float, int, torch.Tensor | None]]]:
            """Single batched GPU top-k + 32-element softmax (eliminates 150k-vocab per-row syncs)."""
            v = logits_2d.shape[-1]
            k_soft = min(32, v)
            k_eff = min(k_cap, k_soft)
            top_v, top_id = torch.topk(logits_2d, k=k_soft, dim=-1)
            probs = F.softmax(top_v.to(torch.float32), dim=-1)[:, :k_eff]
            ids = top_id[:, :k_eff]
            # ONE single tiny GPU->CPU transfer for the entire frontier!
            p_rows = probs.tolist()
            id_rows = ids.tolist()
            results: list[list[tuple[float, int, torch.Tensor | None]]] = []
            for p_list, id_list, p_cum in zip(p_rows, id_rows, parent_cums):
                out: list[tuple[float, int, torch.Tensor | None]] = []
                best_local = p_list[0] if p_list else 0.0
                for j, (p_val, tid) in enumerate(zip(p_list, id_list)):
                    if j > 0 and (p_val < min_rel or p_val < best_local * 0.05):
                        break
                    out.append((p_cum * float(p_val), int(tid), None))
                results.append(out)
            return results

        def _extract_stoch_batch(
            logits_2d: torch.Tensor,
            parent_cums: list[float],
            k_caps: list[int],
            min_rel: float,
        ) -> list[list[tuple[float, int, Any]]]:
            """Batched strictly-causal stochastic without-replacement extraction (1 GPU->CPU sync/step)."""
            bsz, vocab = logits_2d.shape
            max_k = max(k_caps) if k_caps else 0
            if max_k <= 0 or bsz == 0:
                return [[] for _ in range(bsz)]

            cur_q = logits_to_probs_batch(logits_2d, sampling)  # (B, V) float32
            results: list[list[tuple[float, int, Any]]] = [[] for _ in range(bsz)]
            rem_mass = [1.0] * bsz
            active = [k_caps[i] > 0 for i in range(bsz)]

            for j in range(max_k):
                if not any(active):
                    break
                sums = cur_q.sum(dim=-1)  # (B,)
                norm_q = cur_q / sums.clamp(min=1e-12).unsqueeze(-1)
                cdf = torch.cumsum(norm_q, dim=-1)
                cdf[:, -1] = 1.0
                # Draw B uniforms from CPU rng for exact reproducibility
                u_vals = [float(torch.rand((), generator=rng).item()) for _ in range(bsz)]
                u_t = torch.tensor(u_vals, dtype=torch.float32, device=cur_q.device).unsqueeze(-1)
                idx = torch.searchsorted(cdf, u_t, right=True).clamp(max=vocab - 1)
                p_sel = norm_q.gather(1, idx).squeeze(-1)
                # ONE single tiny sync for all B rows at draw j!
                idx_list = idx.squeeze(-1).tolist()
                p_list = p_sel.tolist()
                s_list = sums.tolist()

                need_next = j + 1 < max_k
                if need_next:
                    next_q = cur_q.clone()
                for i in range(bsz):
                    if not active[i] or j >= k_caps[i]:
                        continue
                    if s_list[i] <= 1e-12 or (j > 0 and rem_mass[i] < min_rel):
                        active[i] = False
                        continue
                    cand_tok = int(idx_list[i])
                    tok_p = float(p_list[i]) * rem_mass[i]
                    results[i].append((parent_cums[i] * tok_p, cand_tok, norm_q[i]))
                    rem_mass[i] = max(0.0, rem_mass[i] - tok_p)
                    if need_next:
                        next_q[i, cand_tok] = 0.0
                if need_next:
                    cur_q = next_q
            return results

        # Depth 1 from root_logits
        if sampling.is_greedy:
            root_children = _extract_greedy_batch(
                root_logits.unsqueeze(0), [1.0], k_cap=beam_w, min_rel=0.04
            )[0]
        else:
            root_children = _extract_stoch_batch(
                root_logits.unsqueeze(0), [1.0], k_caps=[beam_w], min_rel=0.04
            )[0]
        for c_prob, c_tok, c_q in root_children:
            c_idx = tree.add_child(0, c_tok, lineage="draft", q_probs=c_q, max_nodes=max_nodes)
            if c_idx is not None:
                node_paths[c_idx] = [c_tok]
                if max_depth > 1:
                    unexpanded.append((c_prob, c_idx))

        write_start = base_len
        max_draft_cache = (
            draft_cache.max_cache_len if isinstance(draft_cache, StaticKVCache) else 10**9
        )

        # Iterative Global-Priority Best-First Parallel Expansion
        for step in range(1, max_depth):
            if not unexpanded or tree.virtual_nodes >= max_nodes:
                break
            unexpanded.sort(key=lambda item: item[0], reverse=True)
            best_prob = unexpanded[0][0]
            if step >= min_depth and stop_prob > 0.0 and best_prob < stop_prob:
                break

            # Pop up to beam_w highest-cum-prob frontier nodes
            frontier: list[tuple[float, int]] = []
            remaining_pool: list[tuple[float, int]] = []
            for item in unexpanded:
                c_prob, n_idx = item
                if (
                    len(frontier) < beam_w
                    and tree.nodes[n_idx].depth < max_depth
                    and (not frontier or c_prob >= max(0.02, best_prob * 0.06))
                ):
                    frontier.append(item)
                else:
                    remaining_pool.append(item)
            unexpanded = remaining_pool
            if not frontier:
                break
            if step >= min_depth:
                frontier_gain = sum(c_prob for c_prob, _ in frontier)
                if min_frontier_gain > 0.0 and frontier_gain < min_frontier_gain:
                    break
                if cliff_guard and len(tree) <= 16 and len(tree) + len(frontier) > 16 and frontier_gain < 0.30:
                    break

            k = len(frontier)
            if use_static_beam and write_start + max(beam_w, k) > max_draft_cache:
                break

            f_toks = [tree.nodes[n_idx].token_id for _, n_idx in frontier]
            f_rope = [base_len + tree.nodes[n_idx].depth - 1 for _, n_idx in frontier]

            if use_static_beam:
                f_anc = [ancestor_slots[tree.nodes[n_idx].parent_idx] for _, n_idx in frontier]
                batch_logits, slots_used = self.draft.step_parallel_beam(  # type: ignore[attr-defined]
                    token_ids=f_toks,
                    rope_positions=f_rope,
                    ancestor_slots_list=f_anc,
                    base_len=base_len,
                    write_start=write_start,
                    cache=draft_cache,
                )
                for i, (_, n_idx) in enumerate(frontier):
                    ancestor_slots[n_idx] = f_anc[i] + [write_start + i]
                write_start += slots_used
            else:
                f_paths = [node_paths[n_idx] for _, n_idx in frontier]
                batch_logits = self.draft.eval_paths(draft_history, f_paths)  # type: ignore[attr-defined]
            tel.draft_forward_passes += 1

            # Collect candidate children across all k expanded frontier nodes
            k_child = 2 if beam_w >= 2 else 1
            if sampling.is_greedy:
                cand_children: list[tuple[float, int, int, torch.Tensor | None]] = []
                batched_ch = _extract_greedy_batch(
                    batch_logits,
                    [f_prob for f_prob, _ in frontier],
                    k_cap=k_child,
                    min_rel=0.05,
                )
                for (_f_prob, n_idx), ch in zip(frontier, batched_ch):
                    for c_prob, c_tok, c_q in ch:
                        cand_children.append((c_prob, n_idx, c_tok, c_q))

                cand_children.sort(key=lambda x: x[0], reverse=True)
                for idx_c, (c_prob, p_idx, c_tok, c_q) in enumerate(cand_children):
                    if len(tree) >= max_nodes:
                        break
                    # Always accept top-1 child; prune tiny-probability tails (greedy only)
                    if idx_c > 0 and c_prob < 0.025:
                        continue
                    c_idx = tree.add_child(p_idx, c_tok, lineage="draft", q_probs=c_q, max_nodes=max_nodes)
                    if c_idx is not None:
                        node_paths[c_idx] = node_paths[p_idx] + [c_tok]
                        if tree.nodes[c_idx].depth < max_depth:
                            unexpanded.append((c_prob, c_idx))
            else:
                # Stochastic (T>0): strictly causal! Pre-allocate k_caps BEFORE sampling and
                # never sort or drop children based on realized sampled probabilities.
                rem_slots = max_nodes - tree.virtual_nodes
                k_caps: list[int] = []
                for _ in frontier:
                    alloc = min(k_child, max(0, rem_slots))
                    k_caps.append(alloc)
                    rem_slots -= alloc
                batched_ch = _extract_stoch_batch(
                    batch_logits,
                    [f_prob for f_prob, _ in frontier],
                    k_caps=k_caps,
                    min_rel=0.05,
                )
                for (_f_prob, n_idx), ch in zip(frontier, batched_ch):
                    for c_prob, c_tok, c_q in ch:
                        c_idx = tree.add_child(n_idx, c_tok, lineage="draft", q_probs=c_q, max_nodes=max_nodes)
                        if c_idx is not None:
                            node_paths[c_idx] = node_paths[n_idx] + [c_tok]
                            if tree.nodes[c_idx].depth < max_depth:
                                unexpanded.append((c_prob, c_idx))

        # O(1) reset draft_cache back to clean contiguous base_len
        if use_static_beam:
            draft_cache.set_seq_len(base_len)

        _sync_cuda_if_needed(self.draft.device, sync_timing)
        tel.draft_time_s += time.perf_counter() - td0
        return tree, draft_history

    def _draft_eagle3_tree(
        self,
        root_token: int,
        eagle_pending_toks: list[int],
        eagle_pending_aux: list[torch.Tensor],
        eagle_kv_len: int,
        sampling: SamplingConfig,
        rng: torch.Generator | None,
        tel: DecodeTelemetry,
        sync_timing: bool,
        max_depth_override: int | None = None,
        step_budget: StepBudget | None = None,
    ) -> tuple[DraftTree, int]:
        """1-layer EAGLE-3 drafter supporting both chain (vanilla MTP/EAGLE) & Q=4 parallel beam."""
        assert self.draft is not None and getattr(self.draft, "is_eagle3_backend", False)
        beam_w = max(1, int(self.config.draft_beam_width))
        max_depth = (
            int(max_depth_override)
            if max_depth_override is not None
            else (
                step_budget.draft_max_depth
                if step_budget is not None
                else int(self.config.draft_max_depth or self.config.draft_len)
            )
        )
        if max_depth <= 0:
            return DraftTree(root_token=root_token), eagle_kv_len

        min_depth = min(
            max(1, step_budget.draft_min_depth if step_budget is not None else int(self.config.draft_min_depth)),
            max_depth,
        )
        stop_prob = float(self.config.draft_stop_prob)
        min_frontier_gain = (
            step_budget.draft_min_frontier_gain
            if step_budget is not None
            else float(self.config.draft_min_frontier_gain)
        )
        cliff_guard = (
            step_budget.draft_bucket_cliff_guard
            if step_budget is not None
            else bool(self.config.draft_bucket_cliff_guard)
        )
        max_nodes = (
            min(step_budget.draft_max_nodes, step_budget.max_tree_nodes)
            if step_budget is not None
            else min(int(self.config.draft_max_nodes), int(self.config.max_tree_nodes))
        )

        _sync_cuda_if_needed(self.draft.device, sync_timing)
        td0 = time.perf_counter()

        # 1. Flush all pending shifted (tokens, target_aux_3h) in ONE batched EAGLE-3 catchup pass!
        assert eagle_pending_toks and eagle_pending_aux
        aux_all = (
            eagle_pending_aux[0]
            if len(eagle_pending_aux) == 1
            else torch.cat(eagle_pending_aux, dim=0)
        )
        root_hidden, root_logits_32k = self.draft.step_catchup(  # type: ignore[attr-defined]
            eagle_pending_toks, aux_all, start_pos=eagle_kv_len, clone_logits=False
        )
        tel.draft_forward_passes += 1
        base_len = eagle_kv_len + len(eagle_pending_toks)
        eagle_pending_toks.clear()
        eagle_pending_aux.clear()

        tree = DraftTree(root_token=root_token)
        ancestor_slots: dict[int, list[int]] = {0: []}
        node_parent_hidden: dict[int, torch.Tensor] = {}
        unexpanded: list[tuple[float, int]] = []  # (cum_prob, node_idx)

        def _extract_eagle_greedy_batch(
            logits_2d: torch.Tensor,
            parent_cums: list[float],
            k_cap: int,
            min_rel: float,
        ) -> list[list[tuple[float, int, Any]]]:
            v = logits_2d.shape[-1]
            k_soft = min(32, v)
            k_eff = min(k_cap, k_soft)
            top_v, top_d_id = torch.topk(logits_2d, k=k_soft, dim=-1)
            probs = F.softmax(top_v.to(torch.float32), dim=-1)[:, :k_eff]
            t_ids = self.draft.map_draft_ids(top_d_id[:, :k_eff])  # type: ignore[attr-defined]
            p_rows = probs.tolist()
            id_rows = t_ids.tolist()
            results: list[list[tuple[float, int, Any]]] = []
            for p_list, id_list, p_cum in zip(p_rows, id_rows, parent_cums):
                out: list[tuple[float, int, Any]] = []
                best_local = p_list[0] if p_list else 0.0
                for j, (p_val, tid) in enumerate(zip(p_list, id_list)):
                    if j > 0 and (p_val < min_rel or p_val < best_local * 0.05):
                        break
                    out.append((p_cum * float(p_val), int(tid), None))
                results.append(out)
            return results

        def _extract_eagle_stoch_batch(
            logits_2d_32k: torch.Tensor,
            parent_cums: list[float],
            k_caps: list[int],
            min_rel: float,
        ) -> list[list[tuple[float, int, Any]]]:
            """Batched 32K stochastic without-replacement extraction with exact SparseMappedProbs.

            Eliminates per-row GPU syncs AND eliminates 151K-vocab scatter allocations for
            all drafted tree nodes while remaining 100% mathematically lossless.
            """
            bsz, v_draft = logits_2d_32k.shape
            max_k = max(k_caps) if k_caps else 0
            if max_k <= 0 or bsz == 0:
                return [[] for _ in range(bsz)]

            cur_q = logits_to_probs_batch(logits_2d_32k, sampling)  # (B, 32K) float32
            results: list[list[tuple[float, int, Any]]] = [[] for _ in range(bsz)]
            rem_mass = [1.0] * bsz
            active = [k_caps[i] > 0 for i in range(bsz)]

            for j in range(max_k):
                if not any(active):
                    break
                sums = cur_q.sum(dim=-1)
                norm_q = cur_q / sums.clamp(min=1e-12).unsqueeze(-1)
                cdf = torch.cumsum(norm_q, dim=-1)
                cdf[:, -1] = 1.0
                u_vals = [float(torch.rand((), generator=rng).item()) for _ in range(bsz)]
                u_t = torch.tensor(u_vals, dtype=torch.float32, device=cur_q.device).unsqueeze(-1)
                d_idx = torch.searchsorted(cdf, u_t, right=True).clamp(max=v_draft - 1)
                p_sel = norm_q.gather(1, d_idx).squeeze(-1)
                t_ids = self.draft.map_draft_ids(d_idx.squeeze(-1))  # type: ignore[attr-defined]
                # ONE single tiny GPU->CPU sync for ALL B rows!
                d_list = d_idx.squeeze(-1).tolist()
                t_list = t_ids.tolist()
                p_list = p_sel.tolist()
                s_list = sums.tolist()

                need_next = j + 1 < max_k
                if need_next:
                    next_q = cur_q.clone()
                for i in range(bsz):
                    if not active[i] or j >= k_caps[i]:
                        continue
                    if s_list[i] <= 1e-12 or (j > 0 and rem_mass[i] < min_rel):
                        active[i] = False
                        continue
                    d_tok = int(d_list[i])
                    t_tok = int(t_list[i])
                    cand_p = float(p_list[i])
                    tok_p = cand_p * rem_mass[i]
                    mapped_q = self.draft.make_mapped_probs(norm_q[i], t_tok, cand_p)  # type: ignore[attr-defined]
                    results[i].append((parent_cums[i] * tok_p, t_tok, mapped_q))
                    rem_mass[i] = max(0.0, rem_mass[i] - tok_p)
                    if need_next:
                        next_q[i, d_tok] = 0.0
                if need_next:
                    cur_q = next_q
            return results

        # Depth 1 from root_logits_32k
        if sampling.is_greedy:
            root_children = _extract_eagle_greedy_batch(
                root_logits_32k.unsqueeze(0), [1.0], k_cap=beam_w, min_rel=0.04
            )[0]
        else:
            root_children = _extract_eagle_stoch_batch(
                root_logits_32k.unsqueeze(0), [1.0], k_caps=[beam_w], min_rel=0.04
            )[0]
        for c_prob, c_tok, c_q in root_children:
            c_idx = tree.add_child(0, c_tok, lineage="draft", q_probs=c_q, max_nodes=max_nodes)
            if c_idx is not None:
                node_parent_hidden[c_idx] = root_hidden
                if max_depth > 1:
                    unexpanded.append((c_prob, c_idx))

        write_start = base_len
        max_draft_cache = int(self.draft.max_cache_len)  # type: ignore[attr-defined]

        # Iterative Global-Priority Best-First Parallel Expansion in 1-layer EAGLE-3 (~1.8-2.3 ms/step!)
        for step in range(1, max_depth):
            if not unexpanded or tree.virtual_nodes >= max_nodes:
                break
            unexpanded.sort(key=lambda item: item[0], reverse=True)
            best_prob = unexpanded[0][0]
            if step >= min_depth and stop_prob > 0.0 and best_prob < stop_prob:
                break

            frontier: list[tuple[float, int]] = []
            remaining_pool: list[tuple[float, int]] = []
            for item in unexpanded:
                c_prob, n_idx = item
                if (
                    len(frontier) < beam_w
                    and tree.nodes[n_idx].depth < max_depth
                    and (not frontier or c_prob >= max(0.02, best_prob * 0.06))
                ):
                    frontier.append(item)
                else:
                    remaining_pool.append(item)
            unexpanded = remaining_pool
            if not frontier:
                break
            if step >= min_depth:
                frontier_gain = sum(c_prob for c_prob, _ in frontier)
                if min_frontier_gain > 0.0 and frontier_gain < min_frontier_gain:
                    break
                if cliff_guard and len(tree) <= 16 and len(tree) + len(frontier) > 16 and frontier_gain < 0.30:
                    break

            k = len(frontier)
            if write_start + max(beam_w, k) > max_draft_cache:
                break

            f_toks = [tree.nodes[n_idx].token_id for _, n_idx in frontier]
            f_hids = torch.stack([node_parent_hidden[n_idx] for _, n_idx in frontier], dim=0)
            f_rope = [base_len + tree.nodes[n_idx].depth - 1 for _, n_idx in frontier]
            f_anc = [ancestor_slots[tree.nodes[n_idx].parent_idx] for _, n_idx in frontier]

            out_hids, batch_logits_32k, slots_used = self.draft.step_beam(  # type: ignore[attr-defined]
                token_ids=f_toks,
                parent_hiddens=f_hids,
                rope_positions=f_rope,
                ancestor_slots_list=f_anc,
                base_len=base_len,
                write_start=write_start,
                clone_logits=False,
            )
            tel.draft_forward_passes += 1
            for i, (_, n_idx) in enumerate(frontier):
                ancestor_slots[n_idx] = f_anc[i] + [write_start + i]
            write_start += slots_used

            k_child = 2 if beam_w >= 2 else 1
            if sampling.is_greedy:
                cand_children: list[tuple[float, int, int, Any, torch.Tensor]] = []
                batched_ch = _extract_eagle_greedy_batch(
                    batch_logits_32k,
                    [f_prob for f_prob, _ in frontier],
                    k_cap=k_child,
                    min_rel=0.05,
                )
                for i, ((_f_prob, n_idx), ch) in enumerate(zip(frontier, batched_ch)):
                    oh_i = out_hids[i]
                    for c_prob, c_tok, c_q in ch:
                        cand_children.append((c_prob, n_idx, c_tok, c_q, oh_i))

                cand_children.sort(key=lambda x: x[0], reverse=True)
                for idx_c, (c_prob, p_idx, c_tok, c_q, oh_i) in enumerate(cand_children):
                    if len(tree) >= max_nodes:
                        break
                    if idx_c > 0 and c_prob < 0.025:
                        continue
                    c_idx = tree.add_child(p_idx, c_tok, lineage="draft", q_probs=c_q, max_nodes=max_nodes)
                    if c_idx is not None:
                        node_parent_hidden[c_idx] = oh_i
                        if tree.nodes[c_idx].depth < max_depth:
                            unexpanded.append((c_prob, c_idx))
            else:
                rem_slots = max_nodes - tree.virtual_nodes
                k_caps: list[int] = []
                for _ in frontier:
                    alloc = min(k_child, max(0, rem_slots))
                    k_caps.append(alloc)
                    rem_slots -= alloc
                batched_ch = _extract_eagle_stoch_batch(
                    batch_logits_32k,
                    [f_prob for f_prob, _ in frontier],
                    k_caps=k_caps,
                    min_rel=0.05,
                )
                for i, ((_f_prob, n_idx), ch) in enumerate(zip(frontier, batched_ch)):
                    oh_i = out_hids[i]
                    for c_prob, c_tok, c_q in ch:
                        c_idx = tree.add_child(n_idx, c_tok, lineage="draft", q_probs=c_q, max_nodes=max_nodes)
                        if c_idx is not None:
                            node_parent_hidden[c_idx] = oh_i
                            if tree.nodes[c_idx].depth < max_depth:
                                unexpanded.append((c_prob, c_idx))

        self.draft.set_seq_len(base_len)  # type: ignore[attr-defined]
        _sync_cuda_if_needed(self.draft.device, sync_timing)
        tel.draft_time_s += time.perf_counter() - td0
        return tree, base_len

    def generate(
        self,
        prompt_ids: list[int] | torch.Tensor,
        max_new_tokens: int,
        sampling: SamplingConfig | None = None,
        eos_token_id: int | None = None,
        seed: int | None = None,
        sync_timing: bool = False,
        corpus_index: CorpusSuffixIndex | None = None,
        on_tokens: Callable[[list[int]], None] | None = None,
    ) -> GenerationResult:
        sampling = sampling or self.config.sampling
        rng = torch.Generator().manual_seed(seed) if seed is not None else None
        prompt_list = (
            [int(x) for x in prompt_ids.view(-1).tolist()]
            if isinstance(prompt_ids, torch.Tensor)
            else [int(x) for x in prompt_ids]
        )
        if not prompt_list:
            raise ValueError("prompt_ids must be non-empty")

        use_graft = self.mode == "llr"
        is_eagle3 = bool(self.draft is not None and getattr(self.draft, "is_eagle3_backend", False))
        use_beam_drafter = (
            self.config.draft_beam_width > 1 or self.config.draft_max_depth is not None
        )
        tel = DecodeTelemetry(method=self.mode)

        if is_eagle3 and hasattr(self.target, "enable_eagle3_aux_capture"):
            if not getattr(self.target, "_aux_hooks_active", False):
                self.target.enable_eagle3_aux_capture()  # type: ignore[attr-defined]

        max_needed_len = len(prompt_list) + max_new_tokens + self.config.max_tree_nodes + 16
        use_target_static = (
            hasattr(self.target, "new_sequence_cache")
            and getattr(self.target, "use_tree_cuda_graph", False)
            and max_needed_len <= getattr(self.target, "max_cache_len", 0)
        )
        target_cache = self.target.new_sequence_cache() if use_target_static else self.target.new_cache()  # type: ignore[attr-defined]

        eagle_pending_toks: list[int] = []
        eagle_pending_aux: list[torch.Tensor] = []
        eagle_kv_len: int = 0
        if is_eagle3:
            self.draft.ensure_graphs()  # type: ignore[union-attr]
            self.draft.reset()  # type: ignore[union-attr]
            draft_cache = None
        elif self.draft is not None:
            draft_extra = max(
                self.config.draft_len,
                self.config.draft_max_depth or 0,
                self.config.draft_max_nodes,
            ) * max(1, self.config.draft_beam_width) + 16
            use_draft_static = (
                hasattr(self.draft, "new_sequence_cache")
                and getattr(self.draft, "use_cuda_graph", False)
                and (len(prompt_list) + max_new_tokens + draft_extra <= getattr(self.draft, "max_cache_len", 0))
            )
            draft_cache = self.draft.new_sequence_cache() if use_draft_static else self.draft.new_cache()  # type: ignore[attr-defined]
        else:
            draft_cache = None
        draft_history: list[int] = []

        t_start = time.perf_counter()
        prompt_tensor = torch.tensor(prompt_list, dtype=torch.long, device=self.target.device).unsqueeze(0)

        _sync_cuda_if_needed(self.target.device, sync_timing)
        tp0 = time.perf_counter()
        first_logits = self.target.prefill(prompt_tensor, target_cache)
        _sync_cuda_if_needed(self.target.device, sync_timing)
        tel.prefill_time_s = time.perf_counter() - tp0
        tel.target_forward_passes += 1

        pending_root, _ = sample_token(first_logits, sampling, generator=rng)
        committed_prefix = list(prompt_list)
        generated = [pending_root]
        if on_tokens is not None and max_new_tokens > 0:
            on_tokens([pending_root])

        if is_eagle3:
            aux0 = getattr(self.target, "last_aux_hidden", None)
            if aux0 is None:
                raise RuntimeError("Target backend did not capture aux hidden states for EAGLE-3")
            eagle_pending_toks.extend(prompt_list[1:] + [pending_root])
            eagle_pending_aux.append(aux0.clone())

        eff_corpus = corpus_index if corpus_index is not None else self.corpus_index
        suffix_idx: PromptHistorySuffixIndex | None = None
        if use_graft and self.config.enable_suffix_tree:
            suffix_idx = PromptHistorySuffixIndex(
                max_match_len=self.config.suffix_max_continuation,
                corpus_index=eff_corpus,
            )
            suffix_idx.extend(committed_prefix)

        target_bank: TargetTransitionBank | None = None
        if use_graft and self.config.enable_target_bank:
            target_bank = TargetTransitionBank(top_k=self.config.target_bank_top_k)

        token_recycler: TokenRecyclingAdjacencyMatrix | None = None
        if use_graft and self.config.enable_token_recycling:
            token_recycler = TokenRecyclingAdjacencyMatrix(
                top_k=self.config.token_recycling_top_k,
                max_depth=self.config.token_recycling_max_depth,
            )
            token_recycler.update_from_logits(prompt_list[-1], first_logits)

        use_regraft_spines = bool(
            use_graft and (self.config.enable_sub or self.config.enable_ins or self.config.enable_del)
        )
        use_suffix_fp = (
            self.config.enable_suffix_fast_path
            if self.config.enable_suffix_fast_path is not None
            else self.config.enable_fast_path
        )
        use_graft_fp = (
            self.config.enable_graft_fast_path
            if self.config.enable_graft_fast_path is not None
            else self.config.enable_fast_path
        )

        adaptive_ctrl = (
            AdaptiveBudgetController(self.config, sampling)
            if (use_graft and self.config.enable_adaptive_controller)
            else None
        )
        dp_optimizer = (
            HardwareDPTreeOptimizer(
                HardwareLatencyProfile(bucket_ms=dict(self.config.hardware_bucket_ms))
                if self.config.hardware_bucket_ms
                else HardwareLatencyProfile()
            )
            if (use_graft and self.config.enable_hardware_dp_tree)
            else None
        )

        pending_spine: CounterfactualSpine | None = None
        pending_fast_path = False

        while len(generated) < max_new_tokens and (
            eos_token_id is None or generated[-1] != eos_token_id
        ):
            remaining = max_new_tokens - len(generated)
            max_step_depth = max(0, remaining - 1)
            step_budget = adaptive_ctrl.next_budget(max_step_depth) if adaptive_ctrl is not None else None
            eff_max_tree_nodes = (
                step_budget.max_tree_nodes if step_budget is not None else self.config.max_tree_nodes
            )

            prev_tok = committed_prefix[-1] if committed_prefix else None
            prev_prev_tok = committed_prefix[-2] if len(committed_prefix) >= 2 else None

            bank_chains: list[list[int]] = []
            if target_bank is not None and max_step_depth > 0:
                max_b_depth = min(self.config.target_bank_max_depth, max_step_depth)
                if self.config.target_bank_max_branches > 1:
                    bank_chains = target_bank.roll_chains(
                        prev_prev_tok,
                        prev_tok,
                        pending_root,
                        max_depth=max_b_depth,
                        max_branches=self.config.target_bank_max_branches,
                    )
                else:
                    bc = target_bank.roll_chain(
                        prev_tok,
                        pending_root,
                        max_depth=max_b_depth,
                        prev_prev_token=prev_prev_tok,
                    )
                    if bc:
                        bank_chains.append(bc)

            strong_suffix_chains: list[list[int]] = []
            suffix_chains: list[list[int]] = []
            suffix_fast_path = False
            if suffix_idx is not None and max_step_depth > 0:
                s_props = suffix_idx.query(
                    pending_root,
                    min_match_len=self.config.suffix_min_match_len,
                    max_continuation=min(self.config.suffix_max_continuation, max_step_depth),
                    max_branches=self.config.suffix_max_branches,
                )
                for sp in s_props:
                    if sp.match_len >= 3:
                        strong_suffix_chains.append(sp.tokens)
                    else:
                        suffix_chains.append(sp.tokens)
                if use_suffix_fp and s_props:
                    sp0 = s_props[0]
                    if (
                        sp0.match_len >= self.config.suffix_fast_path_min_match
                        and len(sp0.tokens) >= self.config.suffix_fast_path_min_cont
                    ):
                        suffix_fast_path = True
                    elif self.config.enable_dual_confirmed_suffix_fp:
                        if sp0.match_len >= 4 and len(sp0.tokens) >= 6:
                            suffix_fast_path = True
                        elif (
                            sp0.match_len >= 3
                            and len(sp0.tokens) >= 4
                            and target_bank is not None
                            and target_bank.confirms_top1(prev_prev_tok, prev_tok, pending_root, sp0.tokens[0])
                        ):
                            suffix_fast_path = True

            has_aux_overlay = bool(
                use_graft and (pending_spine is not None or strong_suffix_chains or suffix_chains or bank_chains)
            )
            bypass_via_graft = bool(use_graft and pending_spine is not None and pending_fast_path)
            bypass_via_suffix = bool(use_graft and suffix_fast_path)
            skip_neural_draft = bypass_via_graft or bypass_via_suffix or self.draft is None

            if use_graft and pending_spine is not None:
                tel.graft_attempts += 1

            reg_tree: DraftTree | None = None
            if skip_neural_draft:
                if bypass_via_suffix:
                    tel.suffix_fast_path_bypasses += 1
                    tel.fast_path_bypasses += 1
                elif bypass_via_graft:
                    tel.fast_path_bypasses += 1
            else:
                depth_override: int | None = None
                if (
                    use_graft
                    and sampling.is_greedy
                    and self.config.enable_hybrid_half_draft
                    and pending_spine is not None
                    and pending_spine.total_len >= 3
                    and pending_spine.mean_entropy <= 0.70
                ):
                    depth_override = min(self.config.hybrid_half_draft_depth, max_step_depth)

                if eff_max_tree_nodes <= 1:
                    reg_tree = DraftTree(root_token=pending_root)
                elif is_eagle3:
                    eff_max_depth = (
                        depth_override
                        if depth_override is not None
                        else (
                            step_budget.draft_max_depth
                            if step_budget is not None
                            else min(int(self.config.draft_max_depth or self.config.draft_len), max_step_depth)
                        )
                    )
                    reg_tree, eagle_kv_len = self._draft_eagle3_tree(
                        root_token=pending_root,
                        eagle_pending_toks=eagle_pending_toks,
                        eagle_pending_aux=eagle_pending_aux,
                        eagle_kv_len=eagle_kv_len,
                        sampling=sampling,
                        rng=rng,
                        tel=tel,
                        sync_timing=sync_timing,
                        max_depth_override=eff_max_depth,
                        step_budget=step_budget,
                    )
                elif use_beam_drafter:
                    eff_max_depth = (
                        depth_override
                        if depth_override is not None
                        else (
                            step_budget.draft_max_depth
                            if step_budget is not None
                            else min(int(self.config.draft_max_depth or self.config.draft_len), max_step_depth)
                        )
                    )
                    reg_tree, draft_history = self._draft_parallel_beam_tree(
                        committed_prefix=committed_prefix,
                        root_token=pending_root,
                        draft_cache=draft_cache,
                        draft_history=draft_history,
                        sampling=sampling,
                        rng=rng,
                        tel=tel,
                        sync_timing=sync_timing,
                        max_depth_override=eff_max_depth,
                        step_budget=step_budget,
                    )
                else:
                    eff_gamma = (
                        depth_override
                        if depth_override is not None
                        else min(self.config.draft_len, max_step_depth)
                    )
                    reg_tree, draft_history = self._draft_tree(
                        committed_prefix=committed_prefix,
                        root_token=pending_root,
                        draft_cache=draft_cache,
                        draft_history=draft_history,
                        sampling=sampling,
                        rng=rng,
                        tel=tel,
                        sync_timing=sync_timing,
                        depth_override=eff_gamma,
                        max_nodes=min(eff_max_tree_nodes, int(self.config.draft_max_nodes)),
                    )

            if has_aux_overlay:
                if (
                    not self.config.enable_tree_overlay
                    and not skip_neural_draft
                    and not strong_suffix_chains
                    and not suffix_chains
                    and not bank_chains
                ):
                    tree = reg_tree if reg_tree is not None else DraftTree(root_token=pending_root)
                else:
                    tree = ThreeWayGraftTrie.build(
                        root_token=pending_root,
                        spine=pending_spine,
                        regular_draft_tree=reg_tree,
                        config=self.config,
                        is_greedy=sampling.is_greedy,
                        suffix_chains=suffix_chains,
                        bank_chains=bank_chains,
                        prioritize_draft_slots=(reg_tree is not None),
                        strong_suffix_chains=strong_suffix_chains,
                        max_tree_nodes_override=eff_max_tree_nodes,
                    )
            else:
                tree = reg_tree if reg_tree is not None else DraftTree(root_token=pending_root)

            # Free zero-GPU-cost leaf stitching: fill ONLY spare slots inside the CURRENT
            # Target CUDA-Graph bucket so stitching NEVER triggers a bucket upgrade!
            if use_graft and (suffix_idx is not None or target_bank is not None) and len(tree) < eff_max_tree_nodes:
                stitch_cap = eff_max_tree_nodes
                if self.config.bucket_aligned_leaf_stitching and hasattr(self.target, "next_bucket_size"):
                    nb = self.target.next_bucket_size(len(tree))  # type: ignore[attr-defined]
                    if nb is not None:
                        stitch_cap = min(stitch_cap, nb)
                if len(tree) < stitch_cap:
                    ThreeWayGraftTrie.extend_leaves_into_spare_slots(
                        tree=tree,
                        suffix_idx=suffix_idx,
                        target_bank=target_bank,
                        max_tree_nodes=stitch_cap,
                        max_step_depth=max_step_depth,
                        min_match_len=self.config.suffix_min_match_len,
                        is_greedy=sampling.is_greedy,
                    )

            # Faithful Token Recycling (ACL 2025) priority-BFS tree expansion into
            # remaining verification slots up to eff_max_tree_nodes (never handicapped
            # by bucket_aligned_leaf_stitching when acting as primary or co-drafter).
            if token_recycler is not None and len(tree) < eff_max_tree_nodes and max_step_depth > 0:
                token_recycler.expand_tree(
                    tree=tree,
                    max_tree_nodes=eff_max_tree_nodes,
                    max_step_depth=max_step_depth,
                    seed_existing_nodes=True,
                )

            # Pillar 2: Strictly-causal Hardware-Calibrated DP bucket & subtree optimization
            if dp_optimizer is not None and len(tree) > 1:
                tree, _ = dp_optimizer.optimize_tree(
                    tree,
                    tau_ema=adaptive_ctrl.tau_ema if adaptive_ctrl is not None else 4.0,
                    is_greedy=sampling.is_greedy,
                    draft_overhead_ms=0.0 if skip_neural_draft else 6.0,
                )

            # Target tree verification pass
            kv_len_before = get_cache_seq_length(target_cache)
            _sync_cuda_if_needed(self.target.device, sync_timing)
            tt0 = time.perf_counter()
            target_logits = self.target.forward_tree(tree, target_cache, kv_len=kv_len_before)
            _sync_cuda_if_needed(self.target.device, sync_timing)
            tel.target_time_s += time.perf_counter() - tt0
            tel.target_forward_passes += 1

            tv0 = time.perf_counter()
            precomputed_argmax: list[int] | None = None
            precomputed_top_ids: list[list[int]] | None = None
            n_tree = len(tree)
            cg_top = getattr(self.target, "last_tree_top_ids", None)
            cg_argmax = getattr(self.target, "last_tree_argmax", None)
            if target_bank is not None or token_recycler is not None:
                k_needed = max(
                    target_bank.top_k if target_bank is not None else 0,
                    token_recycler.top_k if token_recycler is not None else 0,
                )
                k_needed = min(k_needed, int(target_logits.shape[-1]))
                if k_needed > 0:
                    if cg_top is not None and cg_top.shape[0] >= n_tree and cg_top.shape[1] >= k_needed:
                        precomputed_top_ids = cg_top[:n_tree, :k_needed].tolist()
                    else:
                        precomputed_top_ids = torch.topk(
                            target_logits[:n_tree], k=k_needed, dim=-1
                        ).indices.tolist()
            if sampling.is_greedy:
                # Always match StandardARDecoder's exact torch.argmax tie-breaking rule
                # (smallest token index on equal logits) rather than unstable topk[:, 0].
                if cg_argmax is not None and cg_argmax.shape[0] >= n_tree:
                    precomputed_argmax = cg_argmax[:n_tree].tolist()
                else:
                    precomputed_argmax = target_logits[:n_tree].argmax(dim=-1).tolist()

            probs_cache: dict[int, torch.Tensor] | None = None if sampling.is_greedy else {}
            res: VerifyResult = TreeVerifier.verify(
                tree=tree,
                target_logits=target_logits,
                sampling=sampling,
                generator=rng,
                precomputed_argmax=precomputed_argmax,
                probs_cache=probs_cache,
            )

            # Harvest online target top-k transitions from all verified + rejected tree nodes (3/2/1-gram)
            if target_bank is not None:
                prev_c = committed_prefix[-1] if committed_prefix else None
                prev_prev_c = committed_prefix[-2] if len(committed_prefix) >= 2 else None
                target_bank.update_from_tree(
                    tree,
                    target_logits,
                    prev_committed_token=prev_c,
                    prev_prev_committed_token=prev_prev_c,
                    precomputed_top_ids=precomputed_top_ids,
                )

            # Update Token Recycling |V| x k adjacency matrix from all verified + rejected tree nodes
            if token_recycler is not None:
                token_recycler.update_from_tree(
                    tree,
                    target_logits,
                    committed_node_indices=res.committed_node_indices,
                    precomputed_top_ids=precomputed_top_ids,
                )

            # Compact KV cache to keep only accepted path
            compact_accepted_tree_kv(
                target_cache,
                kv_len_before=kv_len_before,
                accepted_node_indices=res.committed_node_indices,
            )
            committed_prefix.extend(res.committed_tokens)
            if suffix_idx is not None:
                suffix_idx.extend(res.committed_tokens)

            if is_eagle3:
                aux_step = getattr(self.target, "last_aux_hidden", None)
                if aux_step is not None and res.committed_node_indices:
                    idx_t = torch.tensor(res.committed_node_indices, dtype=torch.long, device=aux_step.device)
                    eagle_pending_aux.append(aux_step.index_select(0, idx_t).clone())
                    eagle_pending_toks.extend(res.committed_tokens[1:] + [res.bonus_token])

            # Telemetry accounting
            if use_graft and pending_spine is not None:
                graft_salvaged = sum(1 for lin in res.accepted_lineages if lin in ("sub", "ins", "del"))
                if graft_salvaged > 0:
                    tel.graft_hits += 1
                    tel.salvaged_tokens_total += graft_salvaged
                    if bypass_via_graft and not bypass_via_suffix:
                        tel.fast_path_hits += 1
            if bypass_via_suffix and len(res.accepted_draft_tokens) > 0:
                tel.suffix_fast_path_hits += 1
                tel.fast_path_hits += 1
            for lin in res.accepted_lineages:
                tel.salvaged_by_lineage[lin] = tel.salvaged_by_lineage.get(lin, 0) + 1

            emitted_this_round: list[int] = []
            for tok in res.emitted_tokens:
                if len(generated) >= max_new_tokens:
                    break
                generated.append(tok)
                emitted_this_round.append(tok)
                if eos_token_id is not None and tok == eos_token_id:
                    break
            if on_tokens is not None and emitted_this_round:
                on_tokens(emitted_this_round)

            if len(generated) >= max_new_tokens or (
                eos_token_id is not None and generated[-1] == eos_token_id
            ):
                tel.verify_overhead_time_s += time.perf_counter() - tv0
                break

            # Prepare next step's counterfactual spine if rejection occurred
            pending_spine = None
            pending_fast_path = False
            new_remaining = max_new_tokens - len(generated)
            if res.rejected_child_indices:
                tel.total_rejections += 1
                if use_regraft_spines and new_remaining > 1:
                    need_ent = bool(use_graft_fp or self.config.enable_hybrid_half_draft)
                    eff_spine_cap = (
                        self.config.max_spine_len
                        if (sampling.is_greedy or use_graft_fp)
                        else min(self.config.max_spine_len, 6)
                    )
                    pending_spine = CounterfactualSpineExtractor.extract(
                        tree=tree,
                        target_logits=target_logits,
                        last_accepted_idx=res.last_accepted_idx,
                        accepted_token=res.bonus_token,
                        rejected_child_indices=res.rejected_child_indices,
                        rejected_child_lineages=res.rejected_child_lineages,
                        sampling=sampling,
                        max_spine_len=min(eff_spine_cap, new_remaining - 1),
                        use_cf_probs_sampling=self.config.use_cf_probs_sampling,
                        generator=rng,
                        precomputed_argmax=precomputed_argmax,
                        compute_entropies=need_ent,
                        probs_cache=probs_cache,
                    )
                    if use_graft_fp and sampling.is_greedy and pending_spine is not None:
                        gate_dec = self.edit_gate.evaluate(pending_spine)
                        pending_fast_path = gate_dec.bypass_draft

            if adaptive_ctrl is not None:
                adaptive_ctrl.observe(len(res.emitted_tokens), bool(res.rejected_child_indices))

            pending_root = res.bonus_token
            tel.verify_overhead_time_s += time.perf_counter() - tv0

        _sync_cuda_if_needed(self.target.device, sync_timing)
        tel.wall_time_s = time.perf_counter() - t_start
        tel.tokens_generated = len(generated)
        return GenerationResult(prompt_ids=prompt_list, generated_ids=generated, telemetry=tel)
