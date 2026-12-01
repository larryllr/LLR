"""GPU-Resident Triton Kernels and Native vLLM V1 Speculators for LLR.

Provides two zero-patch, CUDA-graph-safe vLLM V1 speculators registered via
``vllm.general_plugins`` (``llr/plugins/vllm_plugin.py``):

1. ``LLRSpeculator`` (``method="llr"``):
   Zero-extra-VRAM (~4.0 MiB total), zero-host-sync GPU speculator subclassing
   vLLM's native ``SuffixSpeculator`` and adding:
   - Masked Rejected-Logit Harvester: Triton split-V argmax that reads HBM ONLY
     for rejected draft rows (instant early-exit on accepted rows, zero CPU sync).
   - 3-Way Counterfactual Edit Spines (Exact Del Shift-Left, Coherent Sub-LLR
     using target-model rejected logits, and Raw Sub-LLR fallback).
   - Rolling Rejected-Tail Re-Anchoring: retains the most recent coherent
     rejected draft + target-bonus tail across up to 6 decode steps so
     multi-token BPE renames/insertions/deletions immediately re-anchor onto
     the continuation tail once the edit boundary finishes.
   - Lock-Free Online GPU 3-Gram & 2-Gram Target Transition Bank updated every
     decode step from active prompts, committed decode tokens across concurrent
     requests, AND rejected target-model argmax predictions (with committed
     ground-truth priority protection and optional per-tenant slot-generation
     isolation).
   - Adaptive Weak-Suffix Override & Tail Completion: replaces vLLM Suffix's
     noisy 1-token matches and degenerate ``[last_tok, last_tok, ...]`` filler
     slots while preserving strong multi-token suffix matches intact.
   - Optional pre-loaded repository corpus via ``VLLM_LLR_CORPUS_PATH`` or
     ``speculator_options={"corpus_path": ...}``.

2. ``LLREagle3Speculator`` (``method="llr_eagle3"``):
   Subclasses vLLM's native ``EagleSpeculator`` (``Eagle3SpeculatorConfig``) and
   overlays zero-host-sync GPU high-confidence Suffix (``match_len >= 4``) +
   Exact Del-Spine Regrafting onto EAGLE-3's greedy draft proposals while
   preserving EAGLE-3's draft KV cache and CUDA graphs intact.

Mathematical Losslessness:
   Neither speculator ever modifies ``RejectionSampler`` acceptance math or
   target logits. All proposals are strictly ``H_t``-measurable deterministic
   functions of committed history and prior-step verified logits, so vLLM's
   built-in ``RejectionSampler`` guarantees 100% token-for-token exactness at
   ``T = 0`` and 100% exact target distribution at ``T > 0``.
"""

from __future__ import annotations

import os
import pathlib
import weakref
from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
from vllm.v1.worker.gpu.spec_decode.suffix.speculator import (
    SuffixSpeculator,
    _BUCKET_SLOTS,
    _HASH_MUL,
    _INGEST_BLOCK,
    _PROMPT_CONTEXT,
    _corpus_draft,
    _suffix_ingest_kernel,
    _suffix_local_scan_kernel,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm.v1.worker.gpu.states import RequestState

logger = init_logger(__name__)

# Constants for the lock-free 2-way associative GPU 3-Gram / 2-Gram Target Bank.
_BANK_BUCKETS = 65536  # 65536 * 2 slots = 131,072 entries per table (~1.7 MiB each).
_BANK_MASK = _BANK_BUCKETS - 1
_TOK_BITS = 22  # Supports vocab sizes up to 4,194,304 without collision.
_TOK_LIMIT = 1 << _TOK_BITS
_TOK_MASK = _TOK_LIMIT - 1
_ARGMAX_BLOCK = 4096
_MAX_PROMPT_BANK_WINDOW = 256
_MAX_ROLLING_TAIL_AGE = 6

# Active LLR speculators keyed by id(req_states) -> weakref(speculator).
_ACTIVE_LLR_SPECULATORS: dict[int, weakref.ReferenceType[Any]] = {}
_REJECTION_SAMPLER_HOOKED: bool = False
_ORIG_REJECTION_SAMPLER_CALL: Any = None


def _ensure_rejection_sampler_hook() -> None:
    """Idempotently install a zero-overhead post-hook on ``RejectionSampler.__call__``."""
    global _REJECTION_SAMPLER_HOOKED, _ORIG_REJECTION_SAMPLER_CALL
    if _REJECTION_SAMPLER_HOOKED:
        return
    orig_call = RejectionSampler.__call__

    def _llr_rejection_sampler_call(
        self: RejectionSampler,
        logits: torch.Tensor,
        input_batch: "InputBatch",
        draft_logits: Any = None,
    ) -> "SamplerOutput":
        out = orig_call(self, logits, input_batch, draft_logits)
        req_states = getattr(self.sampler, "req_states", None)
        if req_states is not None:
            ref = _ACTIVE_LLR_SPECULATORS.get(id(req_states))
            if ref is not None:
                spec = ref()
                if spec is None:
                    _ACTIVE_LLR_SPECULATORS.pop(id(req_states), None)
                else:
                    spec.harvest_rejected_logits(logits, input_batch, out)
        return out

    _ORIG_REJECTION_SAMPLER_CALL = orig_call
    RejectionSampler.__call__ = _llr_rejection_sampler_call  # type: ignore[method-assign]
    _REJECTION_SAMPLER_HOOKED = True


# ==============================================================================
# Triton Device Helpers & Kernels (Zero Host Sync, 100% GPU-Resident)
# ==============================================================================

if HAS_TRITON:

    @triton.jit
    def _bank_bucket(key, HASH_MUL: tl.constexpr, BANK_MASK: tl.constexpr):
        h = (key ^ (key >> 30)) * HASH_MUL
        return ((h >> 32) ^ h) & BANK_MASK

    @triton.jit
    def _bank_insert(
        key_ptr,
        val_ptr,
        prio_ptr,
        key,
        val,
        prio,
        HASH_MUL: tl.constexpr,
        BANK_MASK: tl.constexpr,
    ):
        bkt = _bank_bucket(key, HASH_MUL, BANK_MASK)
        i0 = bkt * 2
        i1 = i0 + 1
        k0 = tl.load(key_ptr + i0)
        p0 = tl.load(prio_ptr + i0)
        if k0 == key:
            if prio >= p0:
                tl.store(val_ptr + i0, val)
                tl.store(prio_ptr + i0, prio)
        else:
            k1 = tl.load(key_ptr + i1)
            p1 = tl.load(prio_ptr + i1)
            if k1 == key:
                if prio >= p1:
                    tl.store(val_ptr + i1, val)
                    tl.store(prio_ptr + i1, prio)
            elif k0 < 0:
                tl.store(key_ptr + i0, key)
                tl.store(val_ptr + i0, val)
                tl.store(prio_ptr + i0, prio)
            elif k1 < 0:
                tl.store(key_ptr + i1, key)
                tl.store(val_ptr + i1, val)
                tl.store(prio_ptr + i1, prio)
            elif prio >= p1:
                tl.store(key_ptr + i1, key)
                tl.store(val_ptr + i1, val)
                tl.store(prio_ptr + i1, prio)
            elif prio >= p0:
                tl.store(key_ptr + i0, key)
                tl.store(val_ptr + i0, val)
                tl.store(prio_ptr + i0, prio)

    @triton.jit
    def _bank_lookup(
        key_ptr,
        val_ptr,
        key,
        VOCAB_SIZE: tl.constexpr,
        HASH_MUL: tl.constexpr,
        BANK_MASK: tl.constexpr,
    ):
        bkt = _bank_bucket(key, HASH_MUL, BANK_MASK)
        i0 = bkt * 2
        i1 = i0 + 1
        k0 = tl.load(key_ptr + i0)
        v0 = tl.load(val_ptr + i0)
        k1 = tl.load(key_ptr + i1)
        v1 = tl.load(val_ptr + i1)
        out = tl.where(k0 == key, v0, tl.where(k1 == key, v1, -1))
        valid = (out >= 0) & (out < VOCAB_SIZE)
        return tl.where(valid, out.to(tl.int64), -1)

    @triton.jit
    def _pack_key3(scope, a, b, TOK_BITS: tl.constexpr, TOK_MASK: tl.constexpr):
        s = (scope & 0x7FFFF).to(tl.int64)
        a64 = (a & TOK_MASK).to(tl.int64)
        b64 = (b & TOK_MASK).to(tl.int64)
        return (s << (2 * TOK_BITS)) | (a64 << TOK_BITS) | b64

    @triton.jit
    def _pack_key2(scope, a, TOK_BITS: tl.constexpr, TOK_MASK: tl.constexpr):
        s = (scope & 0x7FFFF).to(tl.int64)
        a64 = (a & TOK_MASK).to(tl.int64)
        return (s << TOK_BITS) | a64

    @triton.jit
    def _llr_rej_argmax_partial_kernel(
        logits_ptr,
        logits_row_stride,
        cu_num_logits_ptr,
        num_sampled_ptr,
        num_rejected_ptr,
        pv_ptr,
        pi_ptr,
        vocab_size,
        num_logits,
        K: tl.constexpr,
        SPLITS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Masked split-V argmax: instant early-exit on accepted / non-rejected slots."""
        b = tl.program_id(0).to(tl.int64)
        k = tl.program_id(1).to(tl.int64)
        part = tl.program_id(2).to(tl.int64)

        s = tl.load(num_sampled_ptr + b).to(tl.int64)
        rej = tl.load(num_rejected_ptr + b).to(tl.int64)
        if (s <= 0) | (k >= rej):
            return

        start = tl.load(cu_num_logits_ptr + b).to(tl.int64)
        end = tl.load(cu_num_logits_ptr + b + 1).to(tl.int64)
        src_row = start + s + k
        if (src_row >= end) | (src_row >= num_logits):
            return

        col = part * BLOCK + tl.arange(0, BLOCK)
        mask = col < vocab_size
        vals = tl.load(
            logits_ptr + src_row * logits_row_stride + col,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        vals = tl.where(vals != vals, float("-inf"), vals)
        local_idx = tl.argmax(vals, axis=0)
        local_max = tl.max(vals, axis=0)

        out_off = (b * K + k) * SPLITS + part
        tl.store(pv_ptr + out_off, local_max)
        tl.store(pi_ptr + out_off, (part * BLOCK + local_idx).to(tl.int32))

    @triton.jit
    def _llr_harvest_and_bank_kernel(
        token_ids_ptr,
        token_ids_stride,
        idx_mapping_ptr,
        total_len_ptr,
        req_gen_ptr,
        banked_upto_ptr,
        input_ids_ptr,
        logits_indices_ptr,
        cu_num_logits_ptr,
        sampled_ptr,
        sampled_stride,
        num_sampled_ptr,
        num_rejected_ptr,
        num_logits,
        pv_ptr,
        pi_ptr,
        spine_toks_ptr,
        spine_len_ptr,
        spine_kind_ptr,
        spine_anchor_ptr,
        # Rolling rejected-tail re-anchor buffer: [max_num_reqs, K + 1]
        rtail_toks_ptr,
        rtail_len_ptr,
        rtail_age_ptr,
        # GPU 3-Gram & 2-Gram Banks
        bank3_key_ptr,
        bank3_val_ptr,
        bank3_prio_ptr,
        bank2_key_ptr,
        bank2_val_ptr,
        bank2_prio_ptr,
        stats_ptr,
        ENABLE_REGRAFT: tl.constexpr,
        ENABLE_BANK: tl.constexpr,
        TENANT_ISOLATION: tl.constexpr,
        VOCAB_SIZE: tl.constexpr,
        K: tl.constexpr,
        SPLITS: tl.constexpr,
        SPLITS_PO2: tl.constexpr,
        MAX_PROMPT_WINDOW: tl.constexpr,
        HASH_MUL: tl.constexpr,
        BANK_MASK: tl.constexpr,
        TOK_BITS: tl.constexpr,
        TOK_MASK: tl.constexpr,
        TOK_LIMIT: tl.constexpr,
    ):
        """Finish rejected-row argmax, seed prompt/decode bank, extract counterfactual + rolling spines."""
        b = tl.program_id(0).to(tl.int64)
        req = tl.load(idx_mapping_ptr + b).to(tl.int64)
        s = tl.load(num_sampled_ptr + b).to(tl.int64)
        rej = tl.load(num_rejected_ptr + b).to(tl.int64)
        if s <= 0:
            return

        seq_len = tl.load(total_len_ptr + req).to(tl.int64)
        row = token_ids_ptr + req * token_ids_stride
        scope = tl.zeros((), tl.int64)
        if TENANT_ISOLATION:
            gen = tl.load(req_gen_ptr + req).to(tl.int64)
            scope = ((gen & 0x3FF) << 9) | ((req + 1) & 0x1FF)

        # ------------------------------------------------------------------
        # 1a. One-time prompt seeding into online GPU bank (up to 256 tail
        #     prompt tokens per request on its first decode step).
        # ------------------------------------------------------------------
        if ENABLE_BANK:
            upto = tl.load(banked_upto_ptr + req).to(tl.int64)
            if (upto < seq_len) & (seq_len >= 2):
                p_start = tl.maximum(upto, tl.maximum(seq_len - MAX_PROMPT_WINDOW, 1))
                p_prev2 = tl.load(row + p_start - 2, mask=p_start >= 2, other=-1).to(tl.int64)
                p_prev1 = tl.load(row + p_start - 1, mask=p_start >= 1, other=-1).to(tl.int64)
                for p in range(p_start, seq_len):
                    ptok = tl.load(row + p).to(tl.int64)
                    if (ptok >= 0) & (ptok < VOCAB_SIZE) & (ptok < TOK_LIMIT):
                        if (p_prev1 >= 0) & (p_prev1 < TOK_LIMIT):
                            pk2 = _pack_key2(scope, p_prev1, TOK_BITS, TOK_MASK)
                            _bank_insert(
                                bank2_key_ptr, bank2_val_ptr, bank2_prio_ptr,
                                pk2, ptok.to(tl.int32), tl.full((), 2, tl.int8),
                                HASH_MUL, BANK_MASK,
                            )
                            if (p_prev2 >= 0) & (p_prev2 < TOK_LIMIT):
                                pk3 = _pack_key3(scope, p_prev2, p_prev1, TOK_BITS, TOK_MASK)
                                _bank_insert(
                                    bank3_key_ptr, bank3_val_ptr, bank3_prio_ptr,
                                    pk3, ptok.to(tl.int32), tl.full((), 2, tl.int8),
                                    HASH_MUL, BANK_MASK,
                                )
                    p_prev2 = p_prev1
                    p_prev1 = ptok
            tl.store(banked_upto_ptr + req, (seq_len + s).to(tl.int32))

        # ------------------------------------------------------------------
        # 1b. Update Online GPU 3-Gram & 2-Gram Bank with committed decode
        #     tokens (priority = 2: ground truth).
        # ------------------------------------------------------------------
        t_prev2 = tl.load(row + seq_len - 2, mask=seq_len >= 2, other=-1).to(tl.int64)
        t_prev1 = tl.load(row + seq_len - 1, mask=seq_len >= 1, other=-1).to(tl.int64)

        bonus = tl.zeros((), tl.int64) - 1
        prev_before_bonus = t_prev1
        for i in tl.static_range(K + 1):
            if i < s:
                tok = tl.load(sampled_ptr + b * sampled_stride + i).to(tl.int64)
                if ENABLE_BANK & (tok >= 0) & (tok < VOCAB_SIZE) & (tok < TOK_LIMIT):
                    if (t_prev1 >= 0) & (t_prev1 < TOK_LIMIT):
                        k2 = _pack_key2(scope, t_prev1, TOK_BITS, TOK_MASK)
                        _bank_insert(
                            bank2_key_ptr, bank2_val_ptr, bank2_prio_ptr,
                            k2, tok.to(tl.int32), tl.full((), 2, tl.int8),
                            HASH_MUL, BANK_MASK,
                        )
                        if (t_prev2 >= 0) & (t_prev2 < TOK_LIMIT):
                            k3 = _pack_key3(scope, t_prev2, t_prev1, TOK_BITS, TOK_MASK)
                            _bank_insert(
                                bank3_key_ptr, bank3_val_ptr, bank3_prio_ptr,
                                k3, tok.to(tl.int32), tl.full((), 2, tl.int8),
                                HASH_MUL, BANK_MASK,
                            )
                prev_before_bonus = t_prev1
                bonus = tok
                t_prev2 = t_prev1
                t_prev1 = tok

        # Age existing rolling tail by 1 step.
        old_age = tl.load(rtail_age_ptr + req)
        if old_age < 100:
            tl.store(rtail_age_ptr + req, old_age + 1)

        if (rej <= 0) | (not ENABLE_REGRAFT):
            tl.store(spine_kind_ptr + req, tl.full((), 0, tl.int8))
            tl.store(spine_len_ptr + req, tl.full((), 0, tl.int32))
            return

        # ------------------------------------------------------------------
        # 2. Harvest rejected draft tokens d_0..d_{n_rej-1} and target argmax
        #    predictions t_0..t_{n_rej-1} (ONLY on rejected rows!).
        # ------------------------------------------------------------------
        start = tl.load(cu_num_logits_ptr + b).to(tl.int64)
        end = tl.load(cu_num_logits_ptr + b + 1).to(tl.int64)
        avail = end - (start + s)
        n_rej = tl.minimum(tl.minimum(rej, avail), K)
        if n_rej <= 0:
            tl.store(spine_kind_ptr + req, tl.full((), 0, tl.int8))
            tl.store(spine_len_ptr + req, tl.full((), 0, tl.int32))
            return

        tl.atomic_add(stats_ptr + 0, n_rej)

        splits_col = tl.arange(0, SPLITS_PO2)
        splits_mask = splits_col < SPLITS

        d0 = tl.zeros((), tl.int64) - 1
        d1 = tl.zeros((), tl.int64) - 1
        d2 = tl.zeros((), tl.int64) - 1
        t0 = tl.zeros((), tl.int64) - 1
        t1 = tl.zeros((), tl.int64) - 1
        t_last = tl.zeros((), tl.int64) - 1

        r_prev = prev_before_bonus
        for k in tl.static_range(K):
            if k < n_rej:
                src_row = start + s + k
                tok_idx = tl.load(logits_indices_ptr + src_row).to(tl.int64)
                dk = tl.load(input_ids_ptr + tok_idx).to(tl.int64)

                p_off = (b * K + k) * SPLITS
                pvals = tl.load(
                    pv_ptr + p_off + splits_col,
                    mask=splits_mask,
                    other=float("-inf"),
                )
                best_part = tl.argmax(pvals, axis=0)
                tk = tl.load(pi_ptr + p_off + best_part).to(tl.int64)

                # Store tentative Sub-LLR token t_k into spine_toks[req, k].
                tl.store(spine_toks_ptr + req * K + k, tk)

                if k == 0:
                    d0 = dk
                    t0 = tk
                elif k == 1:
                    d1 = dk
                    t1 = tk
                elif k == 2:
                    d2 = dk
                t_last = tk

                # Insert rejected target-logit lookahead into GPU bank (priority=1).
                if ENABLE_BANK & (dk >= 0) & (dk < TOK_LIMIT) & (tk >= 0) & (tk < VOCAB_SIZE) & (tk < TOK_LIMIT):
                    k2 = _pack_key2(scope, dk, TOK_BITS, TOK_MASK)
                    _bank_insert(
                        bank2_key_ptr, bank2_val_ptr, bank2_prio_ptr,
                        k2, tk.to(tl.int32), tl.full((), 1, tl.int8),
                        HASH_MUL, BANK_MASK,
                    )
                    if (r_prev >= 0) & (r_prev < TOK_LIMIT):
                        k3 = _pack_key3(scope, r_prev, dk, TOK_BITS, TOK_MASK)
                        _bank_insert(
                            bank3_key_ptr, bank3_val_ptr, bank3_prio_ptr,
                            k3, tk.to(tl.int32), tl.full((), 1, tl.int8),
                            HASH_MUL, BANK_MASK,
                        )
                r_prev = dk

        # ------------------------------------------------------------------
        # 3. Update Rolling Rejected-Tail Buffer (survives multi-token BPE
        #    renames/insertions for up to 6 steps so continuation re-anchors).
        # ------------------------------------------------------------------
        coherent_tail = (
            (n_rej >= 2)
            & (d0 >= 0)
            & (d0 != d1)
            & (((t0 == d1) & (t0 >= 0)) | ((n_rej >= 3) & (t1 == d2) & (t1 >= 0)))
        )
        old_rlen = tl.load(rtail_len_ptr + req).to(tl.int64)
        save_rtail = coherent_tail & ((n_rej >= 3) | (old_age >= 3) | (old_rlen < 3))
        if save_rtail:
            rt_stride = K + 1
            for k in tl.static_range(K):
                if k < n_rej:
                    src_row = start + s + k
                    tok_idx = tl.load(logits_indices_ptr + src_row).to(tl.int64)
                    dk_r = tl.load(input_ids_ptr + tok_idx).to(tl.int64)
                    tl.store(rtail_toks_ptr + req * rt_stride + k, dk_r)
            tl.store(rtail_toks_ptr + req * rt_stride + n_rej, t_last)
            tl.store(rtail_len_ptr + req, (n_rej + 1).to(tl.int32))
            tl.store(rtail_age_ptr + req, tl.zeros((), tl.int32))

        # ------------------------------------------------------------------
        # 4. Classify Single-Step Counterfactual Spine: Del > Coherent Sub > Raw Sub
        # ------------------------------------------------------------------
        is_del = (n_rej >= 2) & (bonus >= 0) & (d1 == bonus) & (d0 != d1)
        is_sub_coh = (not is_del) & coherent_tail

        tl.store(spine_anchor_ptr + req, bonus)

        if is_del:
            for k in tl.static_range(K):
                if k + 2 < n_rej:
                    src_row = start + s + k + 2
                    tok_idx = tl.load(logits_indices_ptr + src_row).to(tl.int64)
                    dk2 = tl.load(input_ids_ptr + tok_idx).to(tl.int64)
                    tl.store(spine_toks_ptr + req * K + k, dk2)
                elif k + 2 == n_rej:
                    tl.store(spine_toks_ptr + req * K + k, t_last)
            tl.store(spine_kind_ptr + req, tl.full((), 1, tl.int8))
            tl.store(spine_len_ptr + req, (n_rej - 1).to(tl.int32))
            tl.atomic_add(stats_ptr + 1, 1)
        elif is_sub_coh:
            tl.store(spine_kind_ptr + req, tl.full((), 2, tl.int8))
            tl.store(spine_len_ptr + req, n_rej.to(tl.int32))
            tl.atomic_add(stats_ptr + 2, 1)
        else:
            if (t0 >= 0) & (t0 < VOCAB_SIZE) & (t0 != bonus):
                tl.store(spine_kind_ptr + req, tl.full((), 3, tl.int8))
                tl.store(spine_len_ptr + req, n_rej.to(tl.int32))
            else:
                tl.store(spine_kind_ptr + req, tl.full((), 0, tl.int8))
                tl.store(spine_len_ptr + req, tl.full((), 0, tl.int32))

    @triton.jit
    def _llr_merge_drafts_kernel(
        token_ids_ptr,
        token_ids_stride,
        idx_mapping_ptr,
        total_len_ptr,
        req_gen_ptr,
        num_sampled_ptr,
        last_sampled_ptr,
        scratch_ptr,
        scratch_stride,
        num_blocks,
        Lp1,
        drafts_ptr,
        num_valid_ptr,
        conf_ptr,
        spine_toks_ptr,
        spine_len_ptr,
        spine_kind_ptr,
        spine_anchor_ptr,
        rtail_toks_ptr,
        rtail_len_ptr,
        rtail_age_ptr,
        bank3_key_ptr,
        bank3_val_ptr,
        bank2_key_ptr,
        bank2_val_ptr,
        stats_ptr,
        HAS_CORPUS: tl.constexpr,
        ADAPTIVE: tl.constexpr,
        ENABLE_REGRAFT: tl.constexpr,
        ENABLE_BANK: tl.constexpr,
        TENANT_ISOLATION: tl.constexpr,
        VOCAB_SIZE: tl.constexpr,
        K: tl.constexpr,
        NB_PO2: tl.constexpr,
        MAX_RTAIL_AGE: tl.constexpr,
        HASH_MUL: tl.constexpr,
        BANK_MASK: tl.constexpr,
        TOK_BITS: tl.constexpr,
        TOK_MASK: tl.constexpr,
        TOK_LIMIT: tl.constexpr,
    ):
        """Merge Suffix drafts with Counterfactual Spines, Rolling Re-Anchor, & GPU Target Bank."""
        b = tl.program_id(0).to(tl.int64)
        num_sampled = tl.load(num_sampled_ptr + b)
        if num_sampled <= 0:
            return

        req = tl.load(idx_mapping_ptr + b).to(tl.int64)
        seq_len = tl.load(total_len_ptr + req).to(tl.int64)
        last_tok = tl.load(last_sampled_ptr + req).to(tl.int64)
        row = token_ids_ptr + req * token_ids_stride
        prev_tok = tl.load(row + seq_len - 2, mask=seq_len >= 2, other=-1).to(tl.int64)

        scope = tl.zeros((), tl.int64)
        if TENANT_ISOLATION:
            gen = tl.load(req_gen_ptr + req).to(tl.int64)
            scope = ((gen & 0x3FF) << 9) | ((req + 1) & 0x1FF)

        s_valid = tl.load(num_valid_ptr + b).to(tl.int64)

        # Recover local suffix match length l_len from SuffixSpeculator's scratch.
        nb = tl.arange(0, NB_PO2).to(tl.int64)
        l_score = tl.max(
            tl.load(scratch_ptr + b * scratch_stride + nb, mask=nb < num_blocks, other=0),
            axis=0,
        )
        l_len = l_score // Lp1
        l_pos = l_score - l_len * Lp1

        is_strong_suffix = (s_valid > 0) & (l_len >= 2)
        if HAS_CORPUS:
            local_mismatch = tl.zeros((), tl.int32)
            for k in tl.static_range(4):
                if (k < s_valid) & (l_len == 1) & (l_pos + k < seq_len):
                    dk_cur = tl.load(drafts_ptr + b * K + k)
                    lk = tl.load(row + l_pos + k).to(tl.int64)
                    if dk_cur != lk:
                        local_mismatch = tl.full((), 1, tl.int32)
            corpus_won = (s_valid > 0) & ((l_len == 0) | (local_mismatch != 0))
            is_strong_suffix = is_strong_suffix | corpus_won

        # Live single-step counterfactual spine check.
        s_kind = tl.load(spine_kind_ptr + req)
        s_len = tl.load(spine_len_ptr + req).to(tl.int64)
        s_anchor = tl.load(spine_anchor_ptr + req).to(tl.int64)
        spine_ok = ENABLE_REGRAFT & (s_kind > 0) & (s_len > 0) & (s_anchor == last_tok)

        # Rolling rejected-tail re-anchor check: require exact 2-token alignment
        # (prev_tok, last_tok) so common single punctuation tokens never false-fire.
        rt_hit_pos = tl.zeros((), tl.int64) - 1
        rt_len = tl.load(rtail_len_ptr + req).to(tl.int64)
        rt_age = tl.load(rtail_age_ptr + req)
        rt_stride = K + 1
        if ENABLE_REGRAFT & (not is_strong_suffix) & (rt_age <= MAX_RTAIL_AGE) & (rt_len >= 3) & (prev_tok >= 0):
            for m in tl.static_range(K - 1):
                if (m + 2 < rt_len) & (rt_hit_pos < 0):
                    r0 = tl.load(rtail_toks_ptr + req * rt_stride + m)
                    r1 = tl.load(rtail_toks_ptr + req * rt_stride + m + 1)
                    if (r0 == prev_tok) & (r1 == last_tok):
                        rt_hit_pos = tl.full((), m + 1, tl.int64)

        # Probe 3-Gram bank on (prev_tok, last_tok) (2-token match beats 1-token suffix).
        bank3_hit = tl.zeros((), tl.int64) - 1
        if ENABLE_BANK & (prev_tok >= 0) & (prev_tok < TOK_LIMIT) & (last_tok >= 0) & (last_tok < TOK_LIMIT):
            k3 = _pack_key3(scope, prev_tok, last_tok, TOK_BITS, TOK_MASK)
            bank3_hit = _bank_lookup(bank3_key_ptr, bank3_val_ptr, k3, VOCAB_SIZE, HASH_MUL, BANK_MASK)

        # ------------------------------------------------------------------
        # Decision Hierarchy:
        #   1. Strong Suffix (match_len >= 2 or corpus win)
        #   2. Exact Del Spine (kind == 1)
        #   3. Rolling Rejected-Tail 2-Token Re-Anchor (multi-token edit recovery)
        #   4. Online GPU 3-Gram Bank (2-token match beats 1-token suffix)
        #   5. Weak 1-token Suffix (never let 1-tok-anchored Sub clobber valid prompt copy!)
        #   6. Coherent Sub-LLR Spine (kind == 2, when suffix missed completely)
        #   7. Raw Sub-LLR Spine (kind == 3)
        #   + Tail Completion via GPU 3-Gram -> 2-Gram Bank for ALL slots [filled..K-1]
        # ------------------------------------------------------------------
        filled = tl.zeros((), tl.int64)
        used_llr = tl.zeros((), tl.int32)

        if is_strong_suffix:
            filled = s_valid
            tl.atomic_add(stats_ptr + 3, 1)
        elif spine_ok & (s_kind == 1):
            for k in tl.static_range(K):
                if k < s_len:
                    tok = tl.load(spine_toks_ptr + req * K + k)
                    if (tok >= 0) & (tok < VOCAB_SIZE):
                        tl.store(drafts_ptr + b * K + k, tok)
                        if ADAPTIVE:
                            tl.store(conf_ptr + b * K + k, 0.78)
                        filled = tl.full((), k + 1, tl.int64)
            used_llr = tl.full((), 1, tl.int32)
            tl.atomic_add(stats_ptr + 4, 1)
        elif rt_hit_pos >= 0:
            # Re-anchored directly onto saved rejected continuation tail!
            rem = rt_len - (rt_hit_pos + 1)
            for k in tl.static_range(K):
                if k < rem:
                    tok = tl.load(rtail_toks_ptr + req * rt_stride + rt_hit_pos + 1 + k)
                    if (tok >= 0) & (tok < VOCAB_SIZE):
                        tl.store(drafts_ptr + b * K + k, tok)
                        if ADAPTIVE:
                            tl.store(conf_ptr + b * K + k, 0.72)
                        filled = tl.full((), k + 1, tl.int64)
            used_llr = tl.full((), 1, tl.int32)
            tl.atomic_add(stats_ptr + 4, 1)
        elif bank3_hit >= 0:
            filled = tl.zeros((), tl.int64)
            used_llr = tl.full((), 1, tl.int32)
            tl.atomic_add(stats_ptr + 6, 1)
        elif s_valid > 0:
            filled = s_valid
            tl.atomic_add(stats_ptr + 3, 1)
        elif spine_ok & (s_kind == 2):
            for k in tl.static_range(K):
                if k < s_len:
                    tok = tl.load(spine_toks_ptr + req * K + k)
                    if (tok >= 0) & (tok < VOCAB_SIZE):
                        tl.store(drafts_ptr + b * K + k, tok)
                        if ADAPTIVE:
                            tl.store(conf_ptr + b * K + k, 0.65)
                        filled = tl.full((), k + 1, tl.int64)
            used_llr = tl.full((), 1, tl.int32)
            tl.atomic_add(stats_ptr + 5, 1)
        elif spine_ok & (s_kind == 3):
            for k in tl.static_range(K):
                if k < s_len:
                    tok = tl.load(spine_toks_ptr + req * K + k)
                    if (tok >= 0) & (tok < VOCAB_SIZE):
                        tl.store(drafts_ptr + b * K + k, tok)
                        if ADAPTIVE:
                            tl.store(conf_ptr + b * K + k, 0.35)
                        filled = tl.full((), k + 1, tl.int64)
            used_llr = tl.full((), 1, tl.int32)
            tl.atomic_add(stats_ptr + 5, 1)

        # Tail Completion: fill [filled .. K-1] via GPU 3-Gram -> 2-Gram Bank.
        if ENABLE_BANK & (filled < K):
            c_prev = prev_tok
            c_curr = last_tok
            if filled == 1:
                c_prev = last_tok
                c_curr = tl.load(drafts_ptr + b * K)
            elif filled >= 2:
                c_prev = tl.load(drafts_ptr + b * K + filled - 2)
                c_curr = tl.load(drafts_ptr + b * K + filled - 1)

            bank_added = tl.zeros((), tl.int64)
            alive = tl.full((), 1, tl.int32)
            for k in tl.static_range(K):
                if (k >= filled) & (alive != 0):
                    nxt = tl.zeros((), tl.int64) - 1
                    if (c_prev >= 0) & (c_prev < TOK_LIMIT) & (c_curr >= 0) & (c_curr < TOK_LIMIT):
                        k3 = _pack_key3(scope, c_prev, c_curr, TOK_BITS, TOK_MASK)
                        nxt = _bank_lookup(
                            bank3_key_ptr, bank3_val_ptr, k3, VOCAB_SIZE, HASH_MUL, BANK_MASK
                        )
                    if (nxt < 0) & (c_curr >= 0) & (c_curr < TOK_LIMIT):
                        k2 = _pack_key2(scope, c_curr, TOK_BITS, TOK_MASK)
                        nxt = _bank_lookup(
                            bank2_key_ptr, bank2_val_ptr, k2, VOCAB_SIZE, HASH_MUL, BANK_MASK
                        )
                    if nxt >= 0:
                        tl.store(drafts_ptr + b * K + k, nxt)
                        if ADAPTIVE:
                            tl.store(conf_ptr + b * K + k, 0.45)
                        c_prev = c_curr
                        c_curr = nxt
                        filled = tl.full((), k + 1, tl.int64)
                        bank_added += 1
                    else:
                        alive = tl.zeros((), tl.int32)
            if bank_added > 0:
                tl.atomic_add(stats_ptr + 7, bank_added)

        if (used_llr != 0) | (filled != s_valid):
            if ADAPTIVE:
                for k in tl.static_range(K):
                    if k >= filled:
                        tl.store(conf_ptr + b * K + k, 0.0)
            tl.store(num_valid_ptr + b, filled.to(tl.int32))

    @triton.jit
    def _corpus_midchain_lookup(
        e_m1,
        e_m2,
        e_m3,
        table_ptr,
        corpus_ptr,
        corpus_len,
        HASH_MUL: tl.constexpr,
        NUM_BUCKETS: tl.constexpr,
        SLOTS: tl.constexpr,
    ):
        """Fast 2-token bucket corpus probe on EAGLE-3's tail (e_m3, e_m2, e_m1).

        Returns ``(best_cpos, best_mlen)`` where ``corpus_ptr[best_cpos]`` is
        the first continuation token after ``e_m1``.
        """
        hv = (tl.zeros((), tl.int64) ^ e_m1) * HASH_MUL
        hv = (hv ^ e_m2) * HASH_MUL
        bkt2 = (((hv >> 32) ^ hv) & 0x7FFFFFFFFFFFFFFF) % NUM_BUCKETS
        base = (NUM_BUCKETS + bkt2) * SLOTS
        best_cpos = tl.zeros((), tl.int64) - 1
        best_mlen = tl.zeros((), tl.int64)
        for s in tl.static_range(SLOTS):
            val = tl.load(table_ptr + base + s)
            cpos = val & 0xFFFFFFFF
            if (val >= 0) & (cpos >= 2) & (cpos < corpus_len):
                c_m1 = tl.load(corpus_ptr + cpos - 1).to(tl.int64)
                c_m2 = tl.load(corpus_ptr + cpos - 2).to(tl.int64)
                nxt = tl.load(corpus_ptr + cpos).to(tl.int64)
                if (c_m1 == e_m1) & (c_m2 == e_m2) & (nxt >= 0):
                    mlen = tl.full((), 2, tl.int64)
                    if (e_m3 >= 0) & (cpos >= 3):
                        c_m3 = tl.load(corpus_ptr + cpos - 3).to(tl.int64)
                        if c_m3 == e_m3:
                            mlen = tl.full((), 3, tl.int64)
                    if (mlen > best_mlen) | ((mlen == best_mlen) & (cpos > best_cpos)):
                        best_mlen = mlen
                        best_cpos = cpos
        return best_cpos, best_mlen

    @triton.jit
    def _llr_eagle_v2_precheck_kernel(
        token_ids_ptr,
        token_ids_stride,
        idx_mapping_ptr,
        total_len_ptr,
        req_gen_ptr,
        num_sampled_ptr,
        last_sampled_ptr,
        temperature_ptr,
        eagle_d0_ptr,
        eagle_d0_stride,
        scratch_ptr,
        scratch_stride,
        num_blocks,
        Lp1,
        corpus_ptr,
        corpus_len,
        table_ptr,
        spine_toks_ptr,
        spine_len_ptr,
        spine_kind_ptr,
        spine_anchor_ptr,
        rtail_toks_ptr,
        rtail_len_ptr,
        rtail_age_ptr,
        bank3_key_ptr,
        bank3_val_ptr,
        bank2_key_ptr,
        bank2_val_ptr,
        fp_drafts_ptr,
        fp_conf_ptr,
        fp_mask_ptr,
        fp_valid_len_ptr,
        fp_count_ptr,
        stats_ptr,
        HAS_CORPUS: tl.constexpr,
        ADAPTIVE: tl.constexpr,
        ENABLE_REGRAFT: tl.constexpr,
        ENABLE_BANK: tl.constexpr,
        TENANT_ISOLATION: tl.constexpr,
        MIN_SUFFIX_LEN: tl.constexpr,
        VOCAB_SIZE: tl.constexpr,
        K: tl.constexpr,
        K_PO2: tl.constexpr,
        NB_PO2: tl.constexpr,
        NUM_BUCKETS: tl.constexpr,
        SLOTS: tl.constexpr,
        MAX_DEPTH: tl.constexpr,
        DEPTH_PO2: tl.constexpr,
        MAX_RTAIL_AGE: tl.constexpr,
        HASH_MUL: tl.constexpr,
        BANK_MASK: tl.constexpr,
        TOK_BITS: tl.constexpr,
        TOK_MASK: tl.constexpr,
        TOK_LIMIT: tl.constexpr,
    ):
        """Pre-decode Fast-Path check (runs right after EAGLE-3 1-pass prefill).

        Uses EAGLE-3's own 1-pass prefill token `eagle_d0` to dual-confirm
        2-token suffixes/corpus/Del/Rolling-Tail matches, writing full K-token
        drafts into `fp_drafts` so EAGLE-3's multi-step decode loop can be
        skipped completely when all active requests hit Fast-Path.
        """
        b = tl.program_id(0).to(tl.int64)
        tl.store(fp_mask_ptr + b, tl.zeros((), tl.int8))
        tl.store(fp_valid_len_ptr + b, tl.zeros((), tl.int32))
        num_sampled = tl.load(num_sampled_ptr + b)
        if num_sampled <= 0:
            return
        req = tl.load(idx_mapping_ptr + b).to(tl.int64)
        temp = tl.load(temperature_ptr + req)
        if temp > 0.0:
            return

        seq_len = tl.load(total_len_ptr + req).to(tl.int64)
        last_tok = tl.load(last_sampled_ptr + req).to(tl.int64)
        eagle_d0 = tl.load(eagle_d0_ptr + b * eagle_d0_stride).to(tl.int64)
        row = token_ids_ptr + req * token_ids_stride
        prev_tok = tl.load(row + seq_len - 2, mask=seq_len >= 2, other=-1).to(tl.int64)

        scope = tl.zeros((), tl.int64)
        if TENANT_ISOLATION:
            gen = tl.load(req_gen_ptr + req).to(tl.int64)
            scope = ((gen & 0x3FF) << 9) | ((req + 1) & 0x1FF)

        # 1. Local suffix scan best (l_len, l_pos).
        nb = tl.arange(0, NB_PO2).to(tl.int64)
        l_score = tl.max(
            tl.load(scratch_ptr + b * scratch_stride + nb, mask=nb < num_blocks, other=0),
            axis=0,
        )
        l_len = l_score // Lp1
        l_pos = l_score - l_len * Lp1

        k_iota = tl.arange(0, K_PO2).to(tl.int64)
        k_mask = k_iota < K
        idx = l_pos + k_iota
        l_avail = tl.maximum(tl.minimum(seq_len - l_pos, K), 0)
        draft_ok = k_mask & (idx < seq_len) & (l_len > 0)
        sfx_draft = tl.load(row + idx, mask=draft_ok, other=-1).to(tl.int64)
        best_len = l_len
        best_n = tl.where(l_len > 0, l_avail, 0)

        # 2. Cross-request GPU Corpus suffix lookup.
        if HAS_CORPUS:
            g_len, g_draft, g_n = _corpus_draft(
                row,
                seq_len,
                table_ptr,
                corpus_ptr,
                corpus_len,
                HASH_MUL,
                NUM_BUCKETS,
                SLOTS,
                MAX_DEPTH,
                DEPTH_PO2,
                K,
                K_PO2,
            )
            use_corpus = (g_len > l_len) & (g_n > 0)
            sfx_draft = tl.where(use_corpus, g_draft, sfx_draft)
            best_len = tl.where(use_corpus, g_len, best_len)
            best_n = tl.where(use_corpus, g_n, best_n)

        sfx_t0 = tl.sum(tl.where(k_iota == 0, sfx_draft, 0), axis=0)
        sfx_hit = (
            (best_n >= 2)
            & (sfx_t0 >= 0)
            & (sfx_t0 < VOCAB_SIZE)
            & (
                (best_len >= MIN_SUFFIX_LEN)
                | ((best_len >= 2) & (sfx_t0 == eagle_d0))
            )
        )

        # 3. Exact Del Spine (s_kind == 1) & Rolling Rejected-Tail 2-token Re-Anchor.
        s_kind = tl.load(spine_kind_ptr + req)
        s_len = tl.load(spine_len_ptr + req).to(tl.int64)
        s_anchor = tl.load(spine_anchor_ptr + req).to(tl.int64)
        del_t0 = tl.load(spine_toks_ptr + req * K)
        del_hit = (
            ENABLE_REGRAFT
            & (s_kind == 1)
            & (s_anchor == last_tok)
            & (del_t0 >= 0)
            & (del_t0 < VOCAB_SIZE)
            & ((s_len >= 3) | ((s_len >= 2) & (del_t0 == eagle_d0)))
        )

        rt_hit_pos = tl.zeros((), tl.int64) - 1
        rt_len = tl.load(rtail_len_ptr + req).to(tl.int64)
        rt_age = tl.load(rtail_age_ptr + req)
        rt_stride = K + 1
        if ENABLE_REGRAFT & (not sfx_hit) & (not del_hit) & (rt_age <= MAX_RTAIL_AGE) & (rt_len >= 4) & (prev_tok >= 0):
            for m in tl.static_range(K - 1):
                if (m + 2 < rt_len) & (rt_hit_pos < 0):
                    r0 = tl.load(rtail_toks_ptr + req * rt_stride + m)
                    r1 = tl.load(rtail_toks_ptr + req * rt_stride + m + 1)
                    if (r0 == prev_tok) & (r1 == last_tok):
                        rt_hit_pos = tl.full((), m + 1, tl.int64)
        rt_rem = tl.where(rt_hit_pos >= 0, rt_len - (rt_hit_pos + 1), 0)
        rt_t0 = tl.load(
            rtail_toks_ptr + req * rt_stride + tl.maximum(rt_hit_pos + 1, 0),
            mask=rt_hit_pos >= 0,
            other=-1,
        )
        rt_hit = (
            (rt_hit_pos >= 0)
            & (rt_t0 >= 0)
            & (rt_t0 < VOCAB_SIZE)
            & ((rt_rem >= 3) | ((rt_rem >= 2) & (rt_t0 == eagle_d0)))
        )

        filled = tl.zeros((), tl.int64)
        hit_any = tl.zeros((), tl.int32)

        if sfx_hit:
            out_valid = k_mask & (k_iota < best_n) & (sfx_draft >= 0) & (sfx_draft < VOCAB_SIZE)
            safe_out = tl.where(out_valid, sfx_draft, last_tok)
            tl.store(fp_drafts_ptr + b * K + k_iota, safe_out, mask=k_mask)
            if ADAPTIVE:
                base_c = tl.where(best_len >= MIN_SUFFIX_LEN, 0.95, 0.88).to(tl.float32)
                c_vec = tl.where(out_valid, base_c, 0.0).to(tl.float32)
                tl.store(fp_conf_ptr + b * K + k_iota, c_vec, mask=k_mask)
            filled = tl.minimum(best_n, K)
            hit_any = tl.full((), 1, tl.int32)
            tl.atomic_add(stats_ptr + 3, 1)
        elif del_hit:
            for k in tl.static_range(K):
                if k < s_len:
                    tok = tl.load(spine_toks_ptr + req * K + k)
                    if (tok >= 0) & (tok < VOCAB_SIZE):
                        tl.store(fp_drafts_ptr + b * K + k, tok)
                        if ADAPTIVE:
                            tl.store(fp_conf_ptr + b * K + k, tl.full((), 0.82, tl.float32))
                        filled = tl.full((), k + 1, tl.int64)
            hit_any = tl.full((), 1, tl.int32)
            tl.atomic_add(stats_ptr + 4, 1)
        elif rt_hit:
            for k in tl.static_range(K):
                if k < rt_rem:
                    tok = tl.load(rtail_toks_ptr + req * rt_stride + rt_hit_pos + 1 + k)
                    if (tok >= 0) & (tok < VOCAB_SIZE):
                        tl.store(fp_drafts_ptr + b * K + k, tok)
                        if ADAPTIVE:
                            tl.store(fp_conf_ptr + b * K + k, tl.full((), 0.78, tl.float32))
                        filled = tl.full((), k + 1, tl.int64)
            hit_any = tl.full((), 1, tl.int32)
            tl.atomic_add(stats_ptr + 4, 1)

        if hit_any == 0:
            return

        # Record true pure Suffix/Corpus/Del/Rolling-Tail length BEFORE noisy Bank rollout
        # so parallel block drafters (DFlash/DSpark) never mistake 2-gram Bank guesses for
        # exact verbatim continuations.
        tl.store(fp_valid_len_ptr + b, filled.to(tl.int32))

        # Complete any remaining Fast-Path slots [filled .. K-1] via GPU 3-Gram -> 2-Gram Bank.
        if ENABLE_BANK & (filled < K):
            c_prev = prev_tok
            c_curr = last_tok
            if filled == 1:
                c_prev = last_tok
                c_curr = tl.load(fp_drafts_ptr + b * K)
            elif filled >= 2:
                c_prev = tl.load(fp_drafts_ptr + b * K + filled - 2)
                c_curr = tl.load(fp_drafts_ptr + b * K + filled - 1)
            bank_added = tl.zeros((), tl.int64)
            alive = tl.full((), 1, tl.int32)
            for k in tl.static_range(K):
                if (k >= filled) & (alive != 0):
                    nxt = tl.zeros((), tl.int64) - 1
                    if (c_prev >= 0) & (c_prev < TOK_LIMIT) & (c_curr >= 0) & (c_curr < TOK_LIMIT):
                        k3 = _pack_key3(scope, c_prev, c_curr, TOK_BITS, TOK_MASK)
                        nxt = _bank_lookup(
                            bank3_key_ptr, bank3_val_ptr, k3, VOCAB_SIZE, HASH_MUL, BANK_MASK
                        )
                    if (nxt < 0) & (c_curr >= 0) & (c_curr < TOK_LIMIT):
                        k2 = _pack_key2(scope, c_curr, TOK_BITS, TOK_MASK)
                        nxt = _bank_lookup(
                            bank2_key_ptr, bank2_val_ptr, k2, VOCAB_SIZE, HASH_MUL, BANK_MASK
                        )
                    if nxt >= 0:
                        tl.store(fp_drafts_ptr + b * K + k, nxt)
                        if ADAPTIVE:
                            tl.store(fp_conf_ptr + b * K + k, tl.full((), 0.50, tl.float32))
                        c_prev = c_curr
                        c_curr = nxt
                        filled = tl.full((), k + 1, tl.int64)
                        bank_added += 1
                    else:
                        alive = tl.zeros((), tl.int32)
            if bank_added > 0:
                tl.atomic_add(stats_ptr + 7, bank_added)

        # Fill any trailing unfilled slots safely with the last valid token (confidence = 0.0).
        fallback_tok = tl.load(fp_drafts_ptr + b * K + tl.maximum(filled - 1, 0))
        for k in tl.static_range(K):
            if k >= filled:
                tl.store(fp_drafts_ptr + b * K + k, fallback_tok)
                if ADAPTIVE:
                    tl.store(fp_conf_ptr + b * K + k, tl.full((), 0.0, tl.float32))

        tl.store(fp_mask_ptr + b, tl.full((), 1, tl.int8))
        tl.atomic_add(fp_count_ptr, 1)

    @triton.jit
    def _llr_eagle_v2_postmerge_kernel(
        token_ids_ptr,
        token_ids_stride,
        idx_mapping_ptr,
        total_len_ptr,
        req_gen_ptr,
        num_sampled_ptr,
        last_sampled_ptr,
        temperature_ptr,
        drafts_ptr,
        drafts_stride,
        conf_ptr,
        conf_stride,
        fp_drafts_ptr,
        fp_conf_ptr,
        fp_mask_ptr,
        corpus_ptr,
        corpus_len,
        table_ptr,
        rtail_toks_ptr,
        rtail_len_ptr,
        rtail_age_ptr,
        bank3_key_ptr,
        bank3_val_ptr,
        bank2_key_ptr,
        bank2_val_ptr,
        stats_ptr,
        HAS_CORPUS: tl.constexpr,
        ADAPTIVE: tl.constexpr,
        KEEP_NEURAL_CONF: tl.constexpr,
        ENABLE_REGRAFT: tl.constexpr,
        ENABLE_BANK: tl.constexpr,
        TENANT_ISOLATION: tl.constexpr,
        VOCAB_SIZE: tl.constexpr,
        K: tl.constexpr,
        EAGLE_STEPS: tl.constexpr,
        NUM_BUCKETS: tl.constexpr,
        SLOTS: tl.constexpr,
        MAX_RTAIL_AGE: tl.constexpr,
        HASH_MUL: tl.constexpr,
        BANK_MASK: tl.constexpr,
        TOK_BITS: tl.constexpr,
        TOK_MASK: tl.constexpr,
        TOK_LIMIT: tl.constexpr,
        SCAN_BLOCK: tl.constexpr,
    ):
        """Post-decode merge, adaptive confidence calibration & Mid-Chain Suffix/Corpus/Bank extension."""
        b = tl.program_id(0).to(tl.int64)
        if tl.load(num_sampled_ptr + b) <= 0:
            if ADAPTIVE:
                for k in tl.static_range(K):
                    tl.store(conf_ptr + b * conf_stride + k, tl.full((), 0.0, tl.float32))
            return
        req = tl.load(idx_mapping_ptr + b).to(tl.int64)
        if tl.load(temperature_ptr + req) > 0.0:
            if ADAPTIVE:
                for k in tl.static_range(K):
                    if k < EAGLE_STEPS:
                        if not KEEP_NEURAL_CONF:
                            c_val = 0.84 - 0.10 * k
                            if c_val < 0.45:
                                c_val = 0.45
                            tl.store(conf_ptr + b * conf_stride + k, tl.full((), c_val, tl.float32))
                    else:
                        tl.store(conf_ptr + b * conf_stride + k, tl.full((), 0.0, tl.float32))
            return

        # 1. If this request hit Fast-Path in precheck (mixed batch), copy its full K-token draft & conf.
        if tl.load(fp_mask_ptr + b) != 0:
            for k in tl.static_range(K):
                tok = tl.load(fp_drafts_ptr + b * K + k)
                tl.store(drafts_ptr + b * drafts_stride + k, tok)
                if ADAPTIVE:
                    c_fp = tl.load(fp_conf_ptr + b * K + k)
                    tl.store(conf_ptr + b * conf_stride + k, c_fp)
            return

        # Populate calibrated confidences for [0 .. EAGLE_STEPS - 1] (preserving OnlineAcceptanceEstimator
        # real per-token logit probabilities when KEEP_NEURAL_CONF is enabled).
        if ADAPTIVE:
            for k in tl.static_range(K):
                if k < EAGLE_STEPS:
                    if not KEEP_NEURAL_CONF:
                        c_e = 0.84 - 0.10 * k
                        if c_e < 0.45:
                            c_e = 0.45
                        tl.store(conf_ptr + b * conf_stride + k, tl.full((), c_e, tl.float32))
                else:
                    tl.store(conf_ptr + b * conf_stride + k, tl.full((), 0.0, tl.float32))

        if EAGLE_STEPS >= K:
            return

        seq_len = tl.load(total_len_ptr + req).to(tl.int64)
        row = token_ids_ptr + req * token_ids_stride
        scope = tl.zeros((), tl.int64)
        if TENANT_ISOLATION:
            gen = tl.load(req_gen_ptr + req).to(tl.int64)
            scope = ((gen & 0x3FF) << 9) | ((req + 1) & 0x1FF)

        # Grab EAGLE-3's last 3 drafted tokens for Mid-Chain Suffix / Corpus Re-Anchor!
        e_m1 = tl.load(drafts_ptr + b * drafts_stride + EAGLE_STEPS - 1).to(tl.int64)
        e_m2 = tl.load(drafts_ptr + b * drafts_stride + EAGLE_STEPS - 2).to(tl.int64) if EAGLE_STEPS >= 2 else tl.load(last_sampled_ptr + req).to(tl.int64)
        e_m3 = tl.load(drafts_ptr + b * drafts_stride + EAGLE_STEPS - 3).to(tl.int64) if EAGLE_STEPS >= 3 else -1

        filled = tl.full((), EAGLE_STEPS, tl.int64)
        ext_added = tl.zeros((), tl.int64)

        # 2a. Mid-Chain Local Suffix Re-Anchor: find the latest 3-tok (preferred) or 2-tok match
        #     of EAGLE-3's tail inside the request's token history (up to last 2048 tokens).
        best_score = tl.zeros((), tl.int64)  # score = (match_len << 24) | next_pos
        scan_start = tl.maximum(seq_len - 2048, 2)
        offsets = tl.arange(0, SCAN_BLOCK).to(tl.int64)
        for base in range(scan_start, seq_len, SCAN_BLOCK):
            pos = base + offsets
            valid = (pos >= 2) & (pos < seq_len)
            t_m1 = tl.load(row + pos - 1, mask=valid, other=-2).to(tl.int64)
            t_m2 = tl.load(row + pos - 2, mask=valid, other=-2).to(tl.int64)
            m2 = valid & (t_m1 == e_m1) & (t_m2 == e_m2)
            t_m3 = tl.load(row + pos - 3, mask=m2 & (pos >= 3), other=-2).to(tl.int64)
            m3 = m2 & (pos >= 3) & (e_m3 >= 0) & (t_m3 == e_m3)
            mlen = tl.where(m3, 3, tl.where(m2, 2, 0)).to(tl.int64)
            sc = tl.where(mlen > 0, (mlen << 24) | pos, 0)
            blk_best = tl.max(sc, axis=0)
            best_score = tl.maximum(best_score, blk_best)

        mc_len = best_score >> 24
        mc_pos = best_score & 0xFFFFFF
        if mc_len >= 2:
            mc_conf = tl.where(mc_len >= 3, 0.86, 0.74).to(tl.float32)
            for k in tl.static_range(K):
                if k >= EAGLE_STEPS:
                    idx = mc_pos + (k - EAGLE_STEPS)
                    if idx < seq_len:
                        tok = tl.load(row + idx).to(tl.int64)
                        if (tok >= 0) & (tok < VOCAB_SIZE):
                            tl.store(drafts_ptr + b * drafts_stride + k, tok)
                            if ADAPTIVE:
                                tl.store(conf_ptr + b * conf_stride + k, mc_conf)
                            filled = tl.full((), k + 1, tl.int64)
                            ext_added += 1

        # 2b. Mid-Chain Tier-2 Repo / Cross-Request GPU Corpus Re-Anchor!
        if HAS_CORPUS & (filled == EAGLE_STEPS) & (e_m1 >= 0) & (e_m2 >= 0):
            c_pos, c_mlen = _corpus_midchain_lookup(
                e_m1,
                e_m2,
                e_m3,
                table_ptr,
                corpus_ptr,
                corpus_len,
                HASH_MUL,
                NUM_BUCKETS,
                SLOTS,
            )
            if (c_pos >= 0) & (c_mlen >= 2):
                cm_conf = tl.where(c_mlen >= 3, 0.86, 0.74).to(tl.float32)
                c_alive = tl.full((), 1, tl.int32)
                for k in tl.static_range(K):
                    if (k >= EAGLE_STEPS) & (c_alive != 0):
                        cidx = c_pos + (k - EAGLE_STEPS)
                        if cidx < corpus_len:
                            ctok = tl.load(corpus_ptr + cidx).to(tl.int64)
                            if (ctok >= 0) & (ctok < VOCAB_SIZE):
                                tl.store(drafts_ptr + b * drafts_stride + k, ctok)
                                if ADAPTIVE:
                                    tl.store(conf_ptr + b * conf_stride + k, cm_conf)
                                filled = tl.full((), k + 1, tl.int64)
                                ext_added += 1
                            else:
                                c_alive = tl.zeros((), tl.int32)
                        else:
                            c_alive = tl.zeros((), tl.int32)

        # 3. Mid-Chain Rolling Rejected-Tail Re-Anchor if local/corpus suffix didn't fill.
        if ENABLE_REGRAFT & (filled == EAGLE_STEPS):
            rt_len = tl.load(rtail_len_ptr + req).to(tl.int64)
            rt_age = tl.load(rtail_age_ptr + req)
            rt_stride = K + 1
            rt_hit = tl.zeros((), tl.int64) - 1
            if (rt_age <= MAX_RTAIL_AGE) & (rt_len >= 3):
                for m in tl.static_range(K - 1):
                    if (m + 2 < rt_len) & (rt_hit < 0):
                        r0 = tl.load(rtail_toks_ptr + req * rt_stride + m)
                        r1 = tl.load(rtail_toks_ptr + req * rt_stride + m + 1)
                        if (r0 == e_m2) & (r1 == e_m1):
                            rt_hit = tl.full((), m + 1, tl.int64)
            if rt_hit >= 0:
                rem = rt_len - (rt_hit + 1)
                for k in tl.static_range(K):
                    if (k >= EAGLE_STEPS) & (k - EAGLE_STEPS < rem):
                        tok = tl.load(rtail_toks_ptr + req * rt_stride + rt_hit + 1 + (k - EAGLE_STEPS))
                        if (tok >= 0) & (tok < VOCAB_SIZE):
                            tl.store(drafts_ptr + b * drafts_stride + k, tok)
                            if ADAPTIVE:
                                tl.store(conf_ptr + b * conf_stride + k, tl.full((), 0.70, tl.float32))
                            filled = tl.full((), k + 1, tl.int64)
                            ext_added += 1

        # 4. Online GPU 3-Gram -> 2-Gram Target Bank Tail Extension for [filled .. K-1].
        if ENABLE_BANK & (filled < K):
            c_prev = tl.load(drafts_ptr + b * drafts_stride + filled - 2).to(tl.int64) if EAGLE_STEPS >= 2 else e_m2
            c_curr = tl.load(drafts_ptr + b * drafts_stride + filled - 1).to(tl.int64)
            bank_added = tl.zeros((), tl.int64)
            alive = tl.full((), 1, tl.int32)
            for k in tl.static_range(K):
                if (k >= filled) & (alive != 0):
                    nxt = tl.zeros((), tl.int64) - 1
                    if (c_prev >= 0) & (c_prev < TOK_LIMIT) & (c_curr >= 0) & (c_curr < TOK_LIMIT):
                        k3 = _pack_key3(scope, c_prev, c_curr, TOK_BITS, TOK_MASK)
                        nxt = _bank_lookup(
                            bank3_key_ptr, bank3_val_ptr, k3, VOCAB_SIZE, HASH_MUL, BANK_MASK
                        )
                    if (nxt < 0) & (c_curr >= 0) & (c_curr < TOK_LIMIT):
                        k2 = _pack_key2(scope, c_curr, TOK_BITS, TOK_MASK)
                        nxt = _bank_lookup(
                            bank2_key_ptr, bank2_val_ptr, k2, VOCAB_SIZE, HASH_MUL, BANK_MASK
                        )
                    if nxt >= 0:
                        tl.store(drafts_ptr + b * drafts_stride + k, nxt)
                        if ADAPTIVE:
                            tl.store(conf_ptr + b * conf_stride + k, tl.full((), 0.45, tl.float32))
                        c_prev = c_curr
                        c_curr = nxt
                        filled = tl.full((), k + 1, tl.int64)
                        bank_added += 1
                    else:
                        alive = tl.zeros((), tl.int32)
            if bank_added > 0:
                tl.atomic_add(stats_ptr + 7, bank_added)

        if ext_added > 0:
            tl.atomic_add(stats_ptr + 9, ext_added)

        # 5. Safe fallback for any trailing slots (confidence = 0.0 so adaptive verification trims them!).
        fallback_tok = tl.load(drafts_ptr + b * drafts_stride + tl.maximum(filled - 1, 0))
        for k in tl.static_range(K):
            if k >= filled:
                tl.store(drafts_ptr + b * drafts_stride + k, fallback_tok)
                if ADAPTIVE:
                    tl.store(conf_ptr + b * conf_stride + k, tl.full((), 0.0, tl.float32))

    @triton.jit
    def _llr_parallel_merge_kernel(
        idx_mapping_ptr,
        num_sampled_ptr,
        temperature_ptr,
        drafts_ptr,
        drafts_stride,
        conf_ptr,
        conf_stride,
        fp_drafts_ptr,
        fp_conf_ptr,
        fp_mask_ptr,
        fp_valid_len_ptr,
        ADAPTIVE: tl.constexpr,
        K: tl.constexpr,
        MIN_OVERLAY_LEN: tl.constexpr,
    ):
        """Zero-sync GPU overlay for parallel block drafters (DFlash / DSpark / MultiModuleMTP).

        Zero-truncation guarantee: never shortens a strong parallel block with a short
        non-convergent match. Only overlays when either (a) a pure verbatim Suffix/Corpus/Del
        match fills the entire block (``vlen >= K``), or (b) a partial match of length
        ``>= MIN_OVERLAY_LEN`` re-converges seamlessly with the parallel drafter's trajectory
        at ``vlen - 1`` (preserving all trailing parallel tokens ``[vlen..K-1]`` intact).
        """
        b = tl.program_id(0).to(tl.int64)
        if tl.load(num_sampled_ptr + b) <= 0:
            return
        req = tl.load(idx_mapping_ptr + b).to(tl.int64)
        if tl.load(temperature_ptr + req) > 0.0:
            return
        if tl.load(fp_mask_ptr + b) == 0:
            return
        vlen = tl.load(fp_valid_len_ptr + b).to(tl.int64)
        if vlen < MIN_OVERLAY_LEN:
            return

        if vlen >= K:
            for k in tl.static_range(K):
                tok = tl.load(fp_drafts_ptr + b * K + k)
                tl.store(drafts_ptr + b * drafts_stride + k, tok)
                if ADAPTIVE:
                    c_fp = tl.load(fp_conf_ptr + b * K + k)
                    tl.store(conf_ptr + b * conf_stride + k, c_fp)
            return

        # Partial match: overlay ONLY when it re-converges with the parallel drafter at vlen - 1.
        fp_last = tl.load(fp_drafts_ptr + b * K + vlen - 1)
        orig_last = tl.load(drafts_ptr + b * drafts_stride + vlen - 1)
        if fp_last != orig_last:
            return

        for k in tl.static_range(K):
            if k < vlen:
                tok = tl.load(fp_drafts_ptr + b * K + k)
                tl.store(drafts_ptr + b * drafts_stride + k, tok)
                if ADAPTIVE:
                    c_fp = tl.load(fp_conf_ptr + b * K + k)
                    tl.store(conf_ptr + b * conf_stride + k, c_fp)


# ==============================================================================
# Shared GPU State for Harvesting, Rolling Re-Anchor & Online Bank
# ==============================================================================


class _LLRGPUState:
    """Compact (~4.0 MiB) GPU state for LLR rejected-logit harvesting & online bank."""

    def __init__(
        self,
        *,
        max_num_reqs: int,
        num_spec_steps: int,
        vocab_size: int,
        device: torch.device,
        enable_regraft: bool = True,
        enable_bank: bool = True,
        tenant_isolation: bool = False,
    ) -> None:
        self.max_num_reqs = max_num_reqs
        self.num_spec_steps = num_spec_steps
        self.vocab_size = vocab_size
        self.device = device
        self.enable_regraft = enable_regraft
        self.enable_bank = enable_bank
        self.tenant_isolation = tenant_isolation

        self.splits = triton.cdiv(vocab_size, _ARGMAX_BLOCK) if HAS_TRITON else 1
        self.splits_po2 = max(1, triton.next_power_of_2(self.splits)) if HAS_TRITON else 1

        self.pv = torch.empty(
            (max_num_reqs, num_spec_steps, self.splits),
            dtype=torch.float32,
            device=device,
        )
        self.pi = torch.empty(
            (max_num_reqs, num_spec_steps, self.splits),
            dtype=torch.int32,
            device=device,
        )

        self.spine_toks = torch.full(
            (max_num_reqs, num_spec_steps), -1, dtype=torch.int64, device=device
        )
        self.spine_len = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self.spine_kind = torch.zeros(max_num_reqs, dtype=torch.int8, device=device)
        self.spine_anchor = torch.full(
            (max_num_reqs,), -1, dtype=torch.int64, device=device
        )

        # Rolling rejected-tail re-anchor buffer
        self.rtail_toks = torch.full(
            (max_num_reqs, num_spec_steps + 1), -1, dtype=torch.int64, device=device
        )
        self.rtail_len = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self.rtail_age = torch.full(
            (max_num_reqs,), 100, dtype=torch.int32, device=device
        )

        # Per-slot generation counter & prompt-bank watermark
        self.req_gen = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self.banked_upto = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)

        # Lock-free 2-way associative GPU 3-Gram & 2-Gram Target Banks
        n_entries = _BANK_BUCKETS * 2
        self.bank3_key = torch.full((n_entries,), -1, dtype=torch.int64, device=device)
        self.bank3_val = torch.full((n_entries,), -1, dtype=torch.int32, device=device)
        self.bank3_prio = torch.zeros((n_entries,), dtype=torch.int8, device=device)

        self.bank2_key = torch.full((n_entries,), -1, dtype=torch.int64, device=device)
        self.bank2_val = torch.full((n_entries,), -1, dtype=torch.int32, device=device)
        self.bank2_prio = torch.zeros((n_entries,), dtype=torch.int8, device=device)

        # [0]=rej_rows_harvested, [1]=del_spines_built, [2]=coh_sub_spines_built,
        # [3]=suffix_kept, [4]=del_or_rtail_used, [5]=sub_used, [6]=bank3_override,
        # [7]=bank_tail_toks, [8]=eagle_decode_skipped, [9]=midchain_ext_toks
        self.stats = torch.zeros(10, dtype=torch.int64, device=device)

    def reset(self) -> None:
        self.spine_toks.fill_(-1)
        self.spine_len.zero_()
        self.spine_kind.zero_()
        self.spine_anchor.fill_(-1)
        self.rtail_toks.fill_(-1)
        self.rtail_len.zero_()
        self.rtail_age.fill_(100)
        self.req_gen.zero_()
        self.banked_upto.zero_()
        self.bank3_key.fill_(-1)
        self.bank3_val.fill_(-1)
        self.bank3_prio.zero_()
        self.bank2_key.fill_(-1)
        self.bank2_val.fill_(-1)
        self.bank2_prio.zero_()
        self.stats.zero_()

    def bump_slot_gen(self, req_index: int) -> None:
        if 0 <= req_index < self.max_num_reqs:
            self.spine_kind[req_index] = 0
            self.spine_len[req_index] = 0
            self.rtail_len[req_index] = 0
            self.rtail_age[req_index] = 100
            self.banked_upto[req_index] = 0
            if self.tenant_isolation:
                self.req_gen[req_index] += 1

    def preload_sequences_into_bank(self, sequences: list[list[int]]) -> int:
        if not self.enable_bank or self.tenant_isolation or not sequences:
            return 0
        import numpy as np

        b3_k = self.bank3_key.cpu().numpy()
        b3_v = self.bank3_val.cpu().numpy()
        b3_p = self.bank3_prio.cpu().numpy()
        b2_k = self.bank2_key.cpu().numpy()
        b2_v = self.bank2_val.cpu().numpy()
        b2_p = self.bank2_prio.cpu().numpy()

        hm = np.int64(_HASH_MUL)
        inserted = 0
        for seq in sequences:
            n = len(seq)
            for i in range(1, n):
                tok = int(seq[i])
                p1 = int(seq[i - 1])
                if not (0 <= tok < self.vocab_size and tok < _TOK_LIMIT and 0 <= p1 < _TOK_LIMIT):
                    continue
                k2 = np.int64(p1 & _TOK_MASK)
                h2 = (k2 ^ (k2 >> np.int64(30))) * hm
                bkt2 = int(((h2 >> np.int64(32)) ^ h2) & np.int64(_BANK_MASK))
                i0, i1 = bkt2 * 2, bkt2 * 2 + 1
                if b2_k[i0] == k2 or b2_k[i0] < 0:
                    b2_k[i0], b2_v[i0], b2_p[i0] = k2, tok, 2
                else:
                    b2_k[i1], b2_v[i1], b2_p[i1] = k2, tok, 2
                if i >= 2:
                    p2 = int(seq[i - 2])
                    if 0 <= p2 < _TOK_LIMIT:
                        k3 = np.int64(((p2 & _TOK_MASK) << _TOK_BITS) | (p1 & _TOK_MASK))
                        h3 = (k3 ^ (k3 >> np.int64(30))) * hm
                        bkt3 = int(((h3 >> np.int64(32)) ^ h3) & np.int64(_BANK_MASK))
                        j0, j1 = bkt3 * 2, bkt3 * 2 + 1
                        if b3_k[j0] == k3 or b3_k[j0] < 0:
                            b3_k[j0], b3_v[j0], b3_p[j0] = k3, tok, 2
                        else:
                            b3_k[j1], b3_v[j1], b3_p[j1] = k3, tok, 2
                        inserted += 1

        self.bank3_key.copy_(torch.from_numpy(b3_k).to(self.device))
        self.bank3_val.copy_(torch.from_numpy(b3_v).to(self.device))
        self.bank3_prio.copy_(torch.from_numpy(b3_p).to(self.device))
        self.bank2_key.copy_(torch.from_numpy(b2_k).to(self.device))
        self.bank2_val.copy_(torch.from_numpy(b2_v).to(self.device))
        self.bank2_prio.copy_(torch.from_numpy(b2_p).to(self.device))
        return inserted

    @torch.inference_mode()
    def harvest(
        self,
        logits: torch.Tensor,
        input_batch: "InputBatch",
        sampler_output: "SamplerOutput",
        req_states: "RequestState",
    ) -> None:
        if not HAS_TRITON or (not self.enable_regraft and not self.enable_bank):
            return
        num_reqs = input_batch.num_reqs
        num_logits = logits.shape[0]
        if num_reqs <= 0 or num_logits <= 0 or num_reqs > self.max_num_reqs:
            return
        vocab = logits.shape[1]
        if vocab != self.vocab_size:
            return
        if logits.stride(1) != 1:
            logits = logits.contiguous()

        K = self.num_spec_steps
        if self.enable_regraft:
            _llr_rej_argmax_partial_kernel[(num_reqs, K, self.splits)](
                logits,
                logits.stride(0),
                input_batch.cu_num_logits,
                sampler_output.num_sampled,
                sampler_output.num_rejected,
                self.pv,
                self.pi,
                vocab,
                num_logits,
                K=K,
                SPLITS=self.splits,
                BLOCK=_ARGMAX_BLOCK,
                num_warps=4,
            )

        token_ids = req_states.all_token_ids.gpu
        sampled = sampler_output.sampled_token_ids
        _llr_harvest_and_bank_kernel[(num_reqs,)](
            token_ids,
            token_ids.stride(0),
            input_batch.idx_mapping,
            req_states.total_len.gpu,
            self.req_gen,
            self.banked_upto,
            input_batch.input_ids,
            input_batch.logits_indices,
            input_batch.cu_num_logits,
            sampled,
            sampled.stride(0),
            sampler_output.num_sampled,
            sampler_output.num_rejected,
            num_logits,
            self.pv,
            self.pi,
            self.spine_toks,
            self.spine_len,
            self.spine_kind,
            self.spine_anchor,
            self.rtail_toks,
            self.rtail_len,
            self.rtail_age,
            self.bank3_key,
            self.bank3_val,
            self.bank3_prio,
            self.bank2_key,
            self.bank2_val,
            self.bank2_prio,
            self.stats,
            ENABLE_REGRAFT=self.enable_regraft,
            ENABLE_BANK=self.enable_bank,
            TENANT_ISOLATION=self.tenant_isolation,
            VOCAB_SIZE=vocab,
            K=K,
            SPLITS=self.splits,
            SPLITS_PO2=self.splits_po2,
            MAX_PROMPT_WINDOW=_MAX_PROMPT_BANK_WINDOW,
            HASH_MUL=_HASH_MUL,
            BANK_MASK=_BANK_MASK,
            TOK_BITS=_TOK_BITS,
            TOK_MASK=_TOK_MASK,
            TOK_LIMIT=_TOK_LIMIT,
            num_warps=2,
        )

    def get_stats(self) -> dict[str, int]:
        vals = self.stats.cpu().tolist()
        return {
            "rej_rows_harvested": int(vals[0]),
            "del_spines_built": int(vals[1]),
            "coh_sub_spines_built": int(vals[2]),
            "suffix_kept": int(vals[3]),
            "del_or_rtail_used": int(vals[4]),
            "sub_used": int(vals[5]),
            "bank3_override": int(vals[6]),
            "bank_tail_toks": int(vals[7]),
            "eagle_decode_skipped": int(vals[8]),
            "midchain_ext_toks": int(vals[9]),
        }


# ==============================================================================
# 1. LLRSpeculator (method="llr" — Zero-Extra-VRAM Production vLLM Speculator)
# ==============================================================================


class LLRSpeculator(SuffixSpeculator):
    """Production vLLM V1 Speculator: SuffixDecoding + LLR GPU Regrafting + Online Target Bank."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        device: torch.device,
        req_states: "RequestState",
    ):
        super().__init__(vllm_config, device, req_states=req_states)

        spec = vllm_config.speculative_config
        assert spec is not None
        opts = dict(getattr(spec, "speculator_options", None) or {})

        from .vllm_plugin import resolve_llr_bool_option

        tenant_isolation = resolve_llr_bool_option(
            opts, "tenant_isolation", "VLLM_LLR_TENANT_ISOLATION", False
        )
        if tenant_isolation:
            self.has_corpus = False

        enable_regraft = resolve_llr_bool_option(
            opts, "enable_regraft", "VLLM_LLR_ENABLE_REGRAFT", True
        )
        enable_bank = resolve_llr_bool_option(
            opts, "enable_ngram_bank", "VLLM_LLR_ENABLE_NGRAM_BANK", True
        )
        vocab_size = int(vllm_config.model_config.get_vocab_size())

        self.llr_state = _LLRGPUState(
            max_num_reqs=self.max_num_reqs,
            num_spec_steps=self.num_speculative_steps,
            vocab_size=vocab_size,
            device=device,
            enable_regraft=enable_regraft,
            enable_bank=enable_bank,
            tenant_isolation=tenant_isolation,
        )

        corpus_path = str(
            opts.get("corpus_path", "") or os.environ.get("VLLM_LLR_CORPUS_PATH", "")
        ).strip()
        self._preloaded_corpus_path: str = (
            corpus_path if (corpus_path and pathlib.Path(corpus_path).is_file()) else ""
        )
        if self._preloaded_corpus_path:
            self._preload_repo_corpus(self._preloaded_corpus_path)

        _ensure_rejection_sampler_hook()
        _ACTIVE_LLR_SPECULATORS[id(self.req_states)] = weakref.ref(self)
        logger.info(
            "Initialized LLRSpeculator (K=%d, regraft=%s, bank=%s, tenant_isolation=%s, corpus=%s).",
            self.num_speculative_steps,
            enable_regraft,
            enable_bank,
            tenant_isolation,
            self.has_corpus,
        )

    def _preload_repo_corpus(self, path: str) -> None:
        from .repo_indexer import RepoCorpusIndexer

        seqs = RepoCorpusIndexer.load_sequences(path)
        if not seqs:
            return
        n_bank = self.llr_state.preload_sequences_into_bank(seqs)
        if self.has_corpus:
            flat: list[int] = []
            max_cap = max(0, self.corpus_len - 1)
            for seq in seqs:
                if len(flat) + len(seq) + 1 > max_cap:
                    break
                flat.extend(int(t) for t in seq)
                flat.append(-1)
            if flat:
                doc_len = len(flat)
                tmp_ids = torch.tensor([flat], dtype=torch.int32, device=self.device)
                tmp_lens = torch.tensor([doc_len], dtype=torch.int32, device=self.device)
                docs_gpu = torch.tensor([0, 0], dtype=torch.int32, device=self.device)
                _suffix_ingest_kernel[(1, triton.cdiv(doc_len, _INGEST_BLOCK))](
                    tmp_ids,
                    tmp_ids.stride(0),
                    docs_gpu,
                    1,
                    tmp_lens,
                    self.corpus,
                    self.corpus_len,
                    self.corpus_head,
                    self.doc_seq,
                    self.ingest_out[0:1],
                    self.ingest_out[1:2],
                    self.table,
                    HASH_MUL=_HASH_MUL,
                    NUM_BUCKETS=self.num_buckets,
                    SLOTS=_BUCKET_SLOTS,
                    BLOCK=_INGEST_BLOCK,
                    num_warps=4,
                )
                self.corpus_head.copy_(self.ingest_out[0:1])
                self.doc_seq.copy_(self.ingest_out[1:2])
                self.num_docs += 1
        logger.info(
            "LLRSpeculator preloaded %d repo sequences (%d 3-grams into GPU bank) from %s.",
            len(seqs),
            n_bank,
            path,
        )

    def add_request(self, req_index: int) -> None:
        super().add_request(req_index)
        self.llr_state.bump_slot_gen(req_index)

    def reset_state(self) -> None:
        super().reset_state()
        self.llr_state.reset()
        if self._preloaded_corpus_path:
            self._preload_repo_corpus(self._preloaded_corpus_path)

    def harvest_rejected_logits(
        self,
        logits: torch.Tensor,
        input_batch: "InputBatch",
        sampler_output: "SamplerOutput",
    ) -> None:
        self.llr_state.harvest(logits, input_batch, sampler_output, self.req_states)

    def get_llr_stats(self) -> dict[str, int]:
        return self.llr_state.get_stats()

    @torch.inference_mode()
    def propose(
        self,
        input_batch: "InputBatch",
        attn_metadata: Any,
        slot_mappings: Any,
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: Any = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        drafts = super().propose(
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            dp_sync_state=dp_sync_state,
            dummy_run=dummy_run,
            skip_attn_for_dummy_run=skip_attn_for_dummy_run,
            mm_inputs=mm_inputs,
            is_profile=is_profile,
            num_speculative_tokens=num_speculative_tokens,
        )
        if dummy_run or input_batch.num_reqs <= 0:
            return drafts

        num_reqs = input_batch.num_reqs
        token_ids = self.req_states.all_token_ids.gpu
        st = self.llr_state
        _llr_merge_drafts_kernel[(num_reqs,)](
            token_ids,
            token_ids.stride(0),
            input_batch.idx_mapping,
            self.req_states.total_len.gpu,
            st.req_gen,
            num_sampled,
            last_sampled.view(-1),
            self.scratch,
            self.scratch.stride(0),
            self.n_blocks,
            self.max_model_len + 1,
            self.drafts,
            self.num_valid,
            self.draft_token_confidence_probs,
            st.spine_toks,
            st.spine_len,
            st.spine_kind,
            st.spine_anchor,
            st.rtail_toks,
            st.rtail_len,
            st.rtail_age,
            st.bank3_key,
            st.bank3_val,
            st.bank2_key,
            st.bank2_val,
            st.stats,
            HAS_CORPUS=self.has_corpus,
            ADAPTIVE=self.enable_adaptive_verification,
            ENABLE_REGRAFT=st.enable_regraft,
            ENABLE_BANK=st.enable_bank,
            TENANT_ISOLATION=st.tenant_isolation,
            VOCAB_SIZE=st.vocab_size,
            K=self.num_speculative_steps,
            NB_PO2=max(1, triton.next_power_of_2(self.n_blocks)),
            MAX_RTAIL_AGE=_MAX_ROLLING_TAIL_AGE,
            HASH_MUL=_HASH_MUL,
            BANK_MASK=_BANK_MASK,
            TOK_BITS=_TOK_BITS,
            TOK_MASK=_TOK_MASK,
            TOK_LIMIT=_TOK_LIMIT,
            num_warps=2,
        )
        return self.drafts[:num_reqs]


# ==============================================================================
# 2. Unified LLR Mixins & Speculators for ALL vLLM V1 Draft Backends
#    (EAGLE-3, EAGLE, MTP, MultiModuleMTP, DFlash, DSpark, Standalone Draft LLM)
# ==============================================================================


class _LLRSharedOverlayMixin:
    """Shared GPU Corpus Ring, Rejected-Logit Harvester, and Triton Precheck for all neural/parallel backends."""

    _llr_default_quantize_fp8: bool = False
    _llr_default_ar_steps: int = 5

    def _init_llr_overlay(
        self,
        vllm_config: "VllmConfig",
        device: torch.device,
        req_states: "RequestState",
    ) -> None:
        self.req_states = req_states
        spec = vllm_config.speculative_config
        assert spec is not None
        opts = dict(getattr(spec, "speculator_options", None) or {})
        self._llr_max_num_reqs = int(vllm_config.scheduler_config.max_num_seqs)
        self._llr_max_model_len = int(vllm_config.model_config.max_model_len)
        self._llr_num_spec_steps = int(spec.num_speculative_tokens)
        self.min_suffix_len = int(opts.get("min_suffix_len", 4))
        self.max_depth = int(opts.get("max_suffix_depth", 24))

        env_fp8 = os.environ.get("VLLM_LLR_QUANTIZE_DRAFT_FP8", "").strip().lower()
        if env_fp8 in ("0", "false", "no", "off"):
            want_fp8 = False
        elif env_fp8 in ("1", "true", "yes", "on"):
            want_fp8 = True
        else:
            want_fp8 = bool(opts.get("quantize_draft_fp8", self._llr_default_quantize_fp8))
        self._llr_quantize_draft_fp8 = want_fp8
        self._llr_lm_head_fp8 = False

        env_es = os.environ.get("VLLM_LLR_EAGLE_STEPS", "").strip()
        default_es = (
            min(self._llr_num_spec_steps, self._llr_default_ar_steps)
            if self._llr_num_spec_steps >= 6
            else self._llr_num_spec_steps
        )
        req_es = int(opts.get("eagle_steps", int(env_es) if env_es else default_es))
        self._llr_eagle_steps = max(1, min(self._llr_num_spec_steps, req_es))
        self._llr_enable_fast_path_skip = bool(opts.get("enable_fast_path_skip", True))
        self._llr_fp_skip_max_batch = max(0, int(opts.get("fast_path_skip_max_batch", 4)))
        self._llr_parallel_min_overlay = max(1, int(opts.get("parallel_min_overlay_len", 3)))

        from .vllm_plugin import resolve_llr_bool_option

        tenant_isolation = resolve_llr_bool_option(
            opts, "tenant_isolation", "VLLM_LLR_TENANT_ISOLATION", False
        )
        self._llr_has_corpus = bool(opts.get("enable_corpus", not tenant_isolation)) and (
            not tenant_isolation
        )

        L = self._llr_max_model_len
        self.block_l = (
            256 if L >= 1024 else (128 if L >= 256 else max(16, triton.next_power_of_2(max(L, 1))))
        )
        self.n_blocks = triton.cdiv(L, self.block_l)
        self.suffix_scratch = torch.zeros(
            (self._llr_max_num_reqs, self.n_blocks), dtype=torch.int64, device=device
        )

        # Fast-Path staging buffers (~28 KiB)
        self._llr_fp_drafts = torch.zeros(
            (self._llr_max_num_reqs, self._llr_num_spec_steps), dtype=torch.int64, device=device
        )
        self._llr_fp_conf = torch.zeros(
            (self._llr_max_num_reqs, self._llr_num_spec_steps), dtype=torch.float32, device=device
        )
        self._llr_fp_mask = torch.zeros(self._llr_max_num_reqs, dtype=torch.int8, device=device)
        self._llr_fp_valid_len = torch.zeros(
            self._llr_max_num_reqs, dtype=torch.int32, device=device
        )
        self._llr_fp_count = torch.zeros(1, dtype=torch.int32, device=device)
        self._llr_step_ctx: tuple[Any, ...] | None = None

        # Cross-request GPU Corpus Ring (~3.0 MiB)
        self._llr_corpus_len = int(opts.get("corpus_tokens", 262144))
        self._llr_num_buckets = 16384
        self._llr_corpus = torch.full(
            (self._llr_corpus_len,), -1, dtype=torch.int32, device=device
        )
        self._llr_table = torch.full(
            (2, self._llr_num_buckets, _BUCKET_SLOTS), -1, dtype=torch.int64, device=device
        )
        self._llr_corpus_head = torch.zeros(1, dtype=torch.int64, device=device)
        self._llr_doc_seq = torch.zeros(1, dtype=torch.int64, device=device)
        self._llr_ingest_out = torch.zeros(2, dtype=torch.int64, device=device)
        self._llr_num_docs = 0

        enable_regraft = resolve_llr_bool_option(
            opts, "enable_regraft", "VLLM_LLR_ENABLE_REGRAFT", True
        )
        enable_bank = resolve_llr_bool_option(
            opts, "enable_ngram_bank", "VLLM_LLR_ENABLE_NGRAM_BANK", True
        )
        self.llr_state = _LLRGPUState(
            max_num_reqs=self._llr_max_num_reqs,
            num_spec_steps=self._llr_num_spec_steps,
            vocab_size=int(vllm_config.model_config.get_vocab_size()),
            device=device,
            enable_regraft=enable_regraft,
            enable_bank=enable_bank,
            tenant_isolation=tenant_isolation,
        )

        corpus_path = str(
            opts.get("corpus_path", "") or os.environ.get("VLLM_LLR_CORPUS_PATH", "")
        ).strip()
        self._preloaded_corpus_path: str = (
            corpus_path if (corpus_path and pathlib.Path(corpus_path).is_file()) else ""
        )
        if self._preloaded_corpus_path:
            self._preload_repo_corpus(self._preloaded_corpus_path)

        _ensure_rejection_sampler_hook()
        _ACTIVE_LLR_SPECULATORS[id(self.req_states)] = weakref.ref(self)
        logger.info(
            "Initialized %s (K=%d, ar_steps=%d, min_suffix_len=%d, fp8_draft=%s, "
            "adaptive=%s, acceptance_est=%s, fast_path_skip_max_b=%d, regraft=%s, bank=%s, corpus=%s, tenant_isolation=%s).",
            type(self).__name__,
            self._llr_num_spec_steps,
            self._llr_eagle_steps,
            self.min_suffix_len,
            self._llr_quantize_draft_fp8,
            getattr(self, "enable_adaptive_verification", False),
            getattr(self, "use_acceptance_estimator", False),
            self._llr_fp_skip_max_batch if self._llr_enable_fast_path_skip else 0,
            self.llr_state.enable_regraft,
            self.llr_state.enable_bank,
            self._llr_has_corpus,
            tenant_isolation,
        )

    def _maybe_quantize_lm_head_fp8(self) -> None:
        if not self._llr_quantize_draft_fp8 or not torch.cuda.is_available():
            return
        try:
            major, minor = torch.cuda.get_device_capability(self.device)
            if major * 10 + minor < 89:
                return
            lm_head = getattr(self.model, "lm_head", None)
            if lm_head is None:
                return
            from vllm.model_executor.layers.linear import UnquantizedLinearMethod
            from vllm.model_executor.layers.quantization.online.lm_head import (
                quantized_lm_head_copy,
            )
            from vllm.model_executor.layers.vocab_parallel_embedding import (
                ParallelLMHead,
                UnquantizedEmbeddingMethod,
            )

            if (
                isinstance(lm_head, ParallelLMHead)
                and isinstance(
                    getattr(lm_head, "quant_method", None),
                    (UnquantizedEmbeddingMethod, UnquantizedLinearMethod),
                )
                and getattr(lm_head, "bias", None) is None
                and lm_head.weight.dtype in (torch.float16, torch.bfloat16)
            ):
                self.model.lm_head = quantized_lm_head_copy(lm_head, "fp8")
                self._llr_lm_head_fp8 = True
                logger.info(
                    "%s quantized draft lm_head to SM89 FP8 (%dx%d, 0%% target impact).",
                    type(self).__name__,
                    self.model.lm_head.output_size_per_partition,
                    self.model.lm_head.input_size_per_partition,
                )
        except Exception as exc:
            logger.warning(
                "%s skipped draft lm_head FP8 quantization (%s); keeping native lm_head.",
                type(self).__name__,
                exc,
            )

    def _preload_repo_corpus(self, path: str) -> None:
        from .repo_indexer import RepoCorpusIndexer

        seqs = RepoCorpusIndexer.load_sequences(path)
        if not seqs:
            return
        n_bank = self.llr_state.preload_sequences_into_bank(seqs)
        if self._llr_has_corpus and HAS_TRITON:
            flat: list[int] = []
            max_cap = max(0, self._llr_corpus_len - 1)
            for seq in seqs:
                if len(flat) + len(seq) + 1 > max_cap:
                    break
                flat.extend(int(t) for t in seq)
                flat.append(-1)
            if flat:
                doc_len = len(flat)
                tmp_ids = torch.tensor([flat], dtype=torch.int32, device=self.device)
                tmp_lens = torch.tensor([doc_len], dtype=torch.int32, device=self.device)
                docs_gpu = torch.tensor([0, 0], dtype=torch.int32, device=self.device)
                _suffix_ingest_kernel[(1, triton.cdiv(doc_len, _INGEST_BLOCK))](
                    tmp_ids,
                    tmp_ids.stride(0),
                    docs_gpu,
                    1,
                    tmp_lens,
                    self._llr_corpus,
                    self._llr_corpus_len,
                    self._llr_corpus_head,
                    self._llr_doc_seq,
                    self._llr_ingest_out[0:1],
                    self._llr_ingest_out[1:2],
                    self._llr_table,
                    HASH_MUL=_HASH_MUL,
                    NUM_BUCKETS=self._llr_num_buckets,
                    SLOTS=_BUCKET_SLOTS,
                    BLOCK=_INGEST_BLOCK,
                    num_warps=4,
                )
                self._llr_corpus_head.copy_(self._llr_ingest_out[0:1])
                self._llr_doc_seq.copy_(self._llr_ingest_out[1:2])
                self._llr_num_docs += 1
        logger.info(
            "%s preloaded %d repo sequences (%d 3-grams) from %s.",
            type(self).__name__,
            len(seqs),
            n_bank,
            path,
        )

    def harvest_rejected_logits(
        self,
        logits: torch.Tensor,
        input_batch: "InputBatch",
        sampler_output: "SamplerOutput",
    ) -> None:
        self.llr_state.harvest(logits, input_batch, sampler_output, self.req_states)

    def add_request(self, req_index: int) -> None:
        self.llr_state.bump_slot_gen(req_index)

    def on_requests_finished(self, finished_req_ids: Any) -> None:
        if not self._llr_has_corpus or not HAS_TRITON or not finished_req_ids:
            return
        from vllm.utils.torch_utils import async_tensor_h2d as _async_tensor_h2d

        req_states = self.req_states
        docs: list[int] = []
        for req_id in sorted(finished_req_ids):
            slot = req_states.req_id_to_index.get(req_id)
            if slot is None:
                continue
            start = max(int(req_states.prompt_len.np[slot]) - _PROMPT_CONTEXT, 0)
            docs += [slot, start]
        if not docs:
            return
        num_docs = len(docs) // 2
        if self._llr_num_docs + num_docs >= 1 << 31:
            self._llr_table.fill_(-1)
            self._llr_doc_seq.zero_()
            self._llr_num_docs = 0
        self._llr_num_docs += num_docs
        docs_gpu = _async_tensor_h2d(docs, self.device, torch.int32)
        token_ids = req_states.all_token_ids.gpu
        _suffix_ingest_kernel[
            (num_docs, triton.cdiv(self._llr_max_model_len, _INGEST_BLOCK))
        ](
            token_ids,
            token_ids.stride(0),
            docs_gpu,
            num_docs,
            req_states.total_len.gpu,
            self._llr_corpus,
            self._llr_corpus_len,
            self._llr_corpus_head,
            self._llr_doc_seq,
            self._llr_ingest_out[0:1],
            self._llr_ingest_out[1:2],
            self._llr_table,
            HASH_MUL=_HASH_MUL,
            NUM_BUCKETS=self._llr_num_buckets,
            SLOTS=_BUCKET_SLOTS,
            BLOCK=_INGEST_BLOCK,
            num_warps=4,
        )
        self._llr_corpus_head.copy_(self._llr_ingest_out[0:1])
        self._llr_doc_seq.copy_(self._llr_ingest_out[1:2])

    def reset_state(self) -> None:
        self.llr_state.reset()
        self._llr_corpus.fill_(-1)
        self._llr_table.fill_(-1)
        self._llr_corpus_head.zero_()
        self._llr_doc_seq.zero_()
        self._llr_num_docs = 0
        if self._preloaded_corpus_path:
            self._preload_repo_corpus(self._preloaded_corpus_path)

    def get_llr_stats(self) -> dict[str, int]:
        d = self.llr_state.get_stats()
        d["lm_head_fp8"] = int(self._llr_lm_head_fp8)
        d["adaptive_verification"] = int(bool(getattr(self, "enable_adaptive_verification", False)))
        return d

    def _run_llr_precheck(
        self,
        input_batch: "InputBatch",
        num_reqs: int,
        num_sampled: torch.Tensor,
        last_sampled: torch.Tensor,
        temperature: torch.Tensor,
        adaptive: bool,
    ) -> None:
        K = self._llr_num_spec_steps
        k_po2 = max(1, triton.next_power_of_2(K))
        token_ids = self.req_states.all_token_ids.gpu
        total_len = self.req_states.total_len.gpu
        st = self.llr_state

        _suffix_local_scan_kernel[(num_reqs, self.n_blocks)](
            token_ids,
            token_ids.stride(0),
            input_batch.idx_mapping,
            total_len,
            num_sampled,
            self.suffix_scratch,
            self.suffix_scratch.stride(0),
            self._llr_max_model_len + 1,
            MAX_DEPTH=self.max_depth,
            BLOCK=self.block_l,
            num_warps=4,
        )
        self._llr_fp_count.zero_()
        _llr_eagle_v2_precheck_kernel[(num_reqs,)](
            token_ids,
            token_ids.stride(0),
            input_batch.idx_mapping,
            total_len,
            st.req_gen,
            num_sampled,
            last_sampled.view(-1),
            temperature.view(-1),
            self.draft_tokens,
            self.draft_tokens.stride(0),
            self.suffix_scratch,
            self.suffix_scratch.stride(0),
            self.n_blocks,
            self._llr_max_model_len + 1,
            self._llr_corpus,
            self._llr_corpus_len,
            self._llr_table,
            st.spine_toks,
            st.spine_len,
            st.spine_kind,
            st.spine_anchor,
            st.rtail_toks,
            st.rtail_len,
            st.rtail_age,
            st.bank3_key,
            st.bank3_val,
            st.bank2_key,
            st.bank2_val,
            self._llr_fp_drafts,
            self._llr_fp_conf,
            self._llr_fp_mask,
            self._llr_fp_valid_len,
            self._llr_fp_count,
            st.stats,
            HAS_CORPUS=self._llr_has_corpus,
            ADAPTIVE=adaptive,
            ENABLE_REGRAFT=st.enable_regraft,
            ENABLE_BANK=st.enable_bank,
            TENANT_ISOLATION=st.tenant_isolation,
            MIN_SUFFIX_LEN=self.min_suffix_len,
            VOCAB_SIZE=st.vocab_size,
            K=K,
            K_PO2=k_po2,
            NB_PO2=max(1, triton.next_power_of_2(self.n_blocks)),
            NUM_BUCKETS=self._llr_num_buckets,
            SLOTS=_BUCKET_SLOTS,
            MAX_DEPTH=self.max_depth,
            DEPTH_PO2=max(1, triton.next_power_of_2(self.max_depth)),
            MAX_RTAIL_AGE=_MAX_ROLLING_TAIL_AGE,
            HASH_MUL=_HASH_MUL,
            BANK_MASK=_BANK_MASK,
            TOK_BITS=_TOK_BITS,
            TOK_MASK=_TOK_MASK,
            TOK_LIMIT=_TOK_LIMIT,
            num_warps=4,
        )


class _LLRAutoRegressiveMixin(_LLRSharedOverlayMixin):
    """Ultimate LLR GPU Mixin for ALL AutoRegressiveSpeculator backends (EAGLE-3, EAGLE, MTP, Draft LLM).

    Key production optimizations:
    1. Zero-Sync Prefill & Large-Batch Execution: never calls `.item()` on prefill waves
       (`max_query_len > K + 1`) or batches `num_reqs > fast_path_skip_max_batch` (eliminating
       the +52 ms prefill pipeline stall completely).
    2. Native AdaptiveVerificationManager + OnlineAcceptanceEstimator: preserves exact
       logit-derived per-token confidences on neural draft slots while assigning calibrated
       confidences to Fast-Path Suffix/Corpus/Del, Mid-Chain extensions, Bank tails, and
       0.0 to empty trailing slots so saturation dynamically trims uncertain slots.
    3. Batch Zero-Decode Fast-Path Bypass (on decode-only low-batch steps), Decoupled AR Steps,
       Mid-Chain Suffix/Corpus/Rolling-Tail Re-Anchor, and SM89 FP8 draft quantization.
    """

    def __init__(
        self,
        vllm_config: "VllmConfig",
        device: torch.device,
        req_states: "RequestState",
    ):
        super().__init__(vllm_config, device)  # type: ignore[misc]
        self._init_llr_overlay(vllm_config, device, req_states)

    def load_model(self, target_model: torch.nn.Module) -> None:
        super().load_model(target_model)  # type: ignore[misc]
        self._maybe_quantize_lm_head_fp8()

    def _effective_ar_steps(self, num_speculative_steps: int) -> int:
        if getattr(self, "draft_logits", None) is not None:
            return num_speculative_steps
        return min(num_speculative_steps, self._llr_eagle_steps)

    def _fused_multi_step_decode(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: Any,
        num_speculative_steps: int,
    ) -> None:
        eff_steps = self._effective_ar_steps(num_speculative_steps)
        super()._fused_multi_step_decode(  # type: ignore[misc]
            num_reqs,
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
            eff_steps,
        )

    def _multi_step_decode(
        self,
        num_reqs: int,
        skip_attn: bool,
        batch_desc: Any,
        num_tokens_across_dp: torch.Tensor | None,
        seq_lens_cpu_upper_bound: torch.Tensor,
        num_speculative_steps: int,
    ) -> None:
        eff_steps = self._effective_ar_steps(num_speculative_steps)
        super()._multi_step_decode(  # type: ignore[misc]
            num_reqs,
            skip_attn,
            batch_desc,
            num_tokens_across_dp,
            seq_lens_cpu_upper_bound,
            eff_steps,
        )

    def _run_multi_step_decode(
        self,
        input_batch: "InputBatch",
        num_rejected: torch.Tensor,
        num_reqs: int,
        skip_attn: bool,
        dp_sync_state: Any,
        seq_lens_cpu_upper_bound: torch.Tensor,
        is_profile: bool,
        num_speculative_steps: int,
    ) -> None:
        ctx = self._llr_step_ctx
        eff_steps = self._effective_ar_steps(num_speculative_steps)
        if (
            ctx is None
            or not HAS_TRITON
            or getattr(self, "draft_logits", None) is not None
            or num_reqs <= 0
            or is_profile
        ):
            super()._run_multi_step_decode(  # type: ignore[misc]
                input_batch,
                num_rejected,
                num_reqs,
                skip_attn,
                dp_sync_state,
                seq_lens_cpu_upper_bound,
                is_profile,
                num_speculative_steps,
            )
            return

        num_sampled, last_sampled, temperature, dummy_run, is_prefill_step = ctx
        if dummy_run:
            super()._run_multi_step_decode(  # type: ignore[misc]
                input_batch,
                num_rejected,
                num_reqs,
                skip_attn,
                dp_sync_state,
                seq_lens_cpu_upper_bound,
                is_profile,
                num_speculative_steps,
            )
            return

        K = self._llr_num_spec_steps
        token_ids = self.req_states.all_token_ids.gpu
        total_len = self.req_states.total_len.gpu
        st = self.llr_state
        adaptive = bool(getattr(self, "enable_adaptive_verification", False))
        keep_neural_conf = bool(adaptive and getattr(self, "acceptance_estimator", None) is not None)

        # 1. Local suffix scan + pre-decode Fast-Path check (dual-confirmed with step-0 neural draft).
        self._run_llr_precheck(input_batch, num_reqs, num_sampled, last_sampled, temperature, adaptive)

        # 2. Zero-Sync-Prefill Fast-Path Skip: ONLY synchronize `.item()` on pure-decode low-batch
        #    steps (`not is_prefill_step` and `num_reqs <= fast_path_skip_max_batch`). Prefill waves
        #    and high-concurrency batches stay 100% asynchronous with zero CPU-GPU pipeline stalls!
        if (
            self._llr_enable_fast_path_skip
            and not is_prefill_step
            and num_reqs <= self._llr_fp_skip_max_batch
            and self.dp_size == 1
            and int(self._llr_fp_count.item()) == num_reqs
        ):
            self.draft_tokens[:num_reqs, :K].copy_(self._llr_fp_drafts[:num_reqs, :K])
            if adaptive:
                self.draft_token_confidence_probs[:num_reqs, :K].copy_(
                    self._llr_fp_conf[:num_reqs, :K]
                )
            st.stats[8] += 1
            return

        # 3. Execute ONLY `eff_steps - 1` CUDA-graphed neural decode steps!
        if eff_steps > 1:
            super()._run_multi_step_decode(  # type: ignore[misc]
                input_batch,
                num_rejected,
                num_reqs,
                skip_attn,
                dp_sync_state,
                seq_lens_cpu_upper_bound,
                is_profile,
                num_speculative_steps,
            )

        # 4. Merge Fast-Path rows + extend neural rows [eff_steps .. K-1] via Mid-Chain
        #    Suffix / Tier-2 Corpus / Rolling-Tail Re-Anchor & GPU 3-Gram Bank!
        _llr_eagle_v2_postmerge_kernel[(num_reqs,)](
            token_ids,
            token_ids.stride(0),
            input_batch.idx_mapping,
            total_len,
            st.req_gen,
            num_sampled,
            last_sampled.view(-1),
            temperature.view(-1),
            self.draft_tokens,
            self.draft_tokens.stride(0),
            self.draft_token_confidence_probs,
            self.draft_token_confidence_probs.stride(0),
            self._llr_fp_drafts,
            self._llr_fp_conf,
            self._llr_fp_mask,
            self._llr_corpus,
            self._llr_corpus_len,
            self._llr_table,
            st.rtail_toks,
            st.rtail_len,
            st.rtail_age,
            st.bank3_key,
            st.bank3_val,
            st.bank2_key,
            st.bank2_val,
            st.stats,
            HAS_CORPUS=self._llr_has_corpus,
            ADAPTIVE=adaptive,
            KEEP_NEURAL_CONF=keep_neural_conf,
            ENABLE_REGRAFT=st.enable_regraft,
            ENABLE_BANK=st.enable_bank,
            TENANT_ISOLATION=st.tenant_isolation,
            VOCAB_SIZE=st.vocab_size,
            K=K,
            EAGLE_STEPS=eff_steps,
            NUM_BUCKETS=self._llr_num_buckets,
            SLOTS=_BUCKET_SLOTS,
            MAX_RTAIL_AGE=_MAX_ROLLING_TAIL_AGE,
            HASH_MUL=_HASH_MUL,
            BANK_MASK=_BANK_MASK,
            TOK_BITS=_TOK_BITS,
            TOK_MASK=_TOK_MASK,
            TOK_LIMIT=_TOK_LIMIT,
            SCAN_BLOCK=256,
            num_warps=4,
        )

    @torch.inference_mode()
    def propose(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        dummy_run = bool(kwargs.get("dummy_run", False))
        input_batch = args[0] if len(args) > 0 else kwargs.get("input_batch")
        num_sampled = args[5] if len(args) > 5 else kwargs.get("num_sampled")
        last_sampled = args[7] if len(args) > 7 else kwargs.get("last_sampled")
        temperature = args[9] if len(args) > 9 else kwargs.get("temperature")
        is_prefill_step = False
        if input_batch is not None and hasattr(input_batch, "num_scheduled_tokens"):
            try:
                is_prefill_step = bool(
                    int(input_batch.num_scheduled_tokens.max()) > self._llr_num_spec_steps + 1
                )
            except Exception:
                is_prefill_step = False
        if num_sampled is not None and last_sampled is not None and temperature is not None:
            self._llr_step_ctx = (num_sampled, last_sampled, temperature, dummy_run, is_prefill_step)
        else:
            self._llr_step_ctx = None
        try:
            return super().propose(*args, **kwargs)  # type: ignore[misc]
        finally:
            self._llr_step_ctx = None


class _LLRParallelDraftMixin(_LLRSharedOverlayMixin):
    """Zero-Sync GPU LLR Overlay Mixin for Parallel Block Drafters (DFlash, DSpark, MultiModuleMTP).

    Preserves the parallel drafter's native context KV cache, CUDA graphs, and confidence heads
    100% intact, then applies a zero-host-sync GPU Triton overlay for high-confidence Suffix,
    Repo Corpus, Exact Del Spines, Rolling Rejected-Tail Re-Anchoring, and 3-Gram Bank tails
    on greedy requests.
    """

    def __init__(
        self,
        vllm_config: "VllmConfig",
        device: torch.device,
        req_states: "RequestState",
    ):
        super().__init__(vllm_config, device)  # type: ignore[misc]
        self._init_llr_overlay(vllm_config, device, req_states)
        # Parallel block drafters (DFlash/DSpark, K>=10) already predict a full 15-16 token
        # block in one pass; disable per-step full-vocab rejected-logit argmax harvesting so
        # cold novel steps incur ~0.04 ms overlay cost while exact full-block local/corpus/repo
        # matches still fire at full speed.
        if self._llr_num_spec_steps >= 10:
            self.llr_state.enable_regraft = False
            self.llr_state.enable_bank = False
            self._llr_parallel_min_overlay = max(self._llr_parallel_min_overlay, 6)

    @torch.inference_mode()
    def propose(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        drafts = super().propose(*args, **kwargs)  # type: ignore[misc]
        dummy_run = bool(kwargs.get("dummy_run", False))
        is_profile = bool(kwargs.get("is_profile", False))
        if (
            dummy_run
            or is_profile
            or not HAS_TRITON
            or getattr(self, "draft_logits", None) is not None
        ):
            return drafts

        input_batch = args[0] if len(args) > 0 else kwargs.get("input_batch")
        num_sampled = args[5] if len(args) > 5 else kwargs.get("num_sampled")
        last_sampled = args[7] if len(args) > 7 else kwargs.get("last_sampled")
        temperature = args[9] if len(args) > 9 else kwargs.get("temperature")
        if (
            input_batch is None
            or input_batch.num_reqs <= 0
            or num_sampled is None
            or last_sampled is None
            or temperature is None
        ):
            return drafts

        num_reqs = input_batch.num_reqs
        adaptive = bool(getattr(self, "enable_adaptive_verification", False))
        self._run_llr_precheck(input_batch, num_reqs, num_sampled, last_sampled, temperature, adaptive)
        _llr_parallel_merge_kernel[(num_reqs,)](
            input_batch.idx_mapping,
            num_sampled,
            temperature.view(-1),
            self.draft_tokens,
            self.draft_tokens.stride(0),
            self.draft_token_confidence_probs,
            self.draft_token_confidence_probs.stride(0),
            self._llr_fp_drafts,
            self._llr_fp_conf,
            self._llr_fp_mask,
            self._llr_fp_valid_len,
            ADAPTIVE=adaptive,
            K=self._llr_num_spec_steps,
            MIN_OVERLAY_LEN=self._llr_parallel_min_overlay,
            num_warps=2,
        )
        return self.draft_tokens[:num_reqs]


# Concrete speculator classes (gracefully guarded if optional vLLM base classes are absent).
class LLREagle3Speculator:
    """Fallback placeholder when EagleSpeculator is unavailable."""


class LLREagleSpeculator:
    """Fallback placeholder when EagleSpeculator is unavailable."""


class LLRDraftModelSpeculator:
    """Fallback placeholder when StandaloneARSpeculator is unavailable."""


class LLRMTPSpeculator:
    """Fallback placeholder when MTPSpeculator is unavailable."""


class LLRMultiModuleMTPSpeculator:
    """Fallback placeholder when MultiModuleMTPSpeculator is unavailable."""


class LLRDFlashSpeculator:
    """Fallback placeholder when DFlashSpeculator is unavailable."""


class LLRDSparkSpeculator:
    """Fallback placeholder when DSparkSpeculator is unavailable."""


try:
    from vllm.v1.worker.gpu.spec_decode.eagle.speculator import (
        EagleSpeculator as _BaseEagleSpeculator,
    )

    class LLREagle3Speculator(_LLRAutoRegressiveMixin, _BaseEagleSpeculator):  # type: ignore[no-redef]
        """Ultimate vLLM V1 EAGLE-3 + GPU Triton LLR Speculator (Zero-Patch)."""

        _llr_default_quantize_fp8 = True
        _llr_default_ar_steps = 5

    class LLREagleSpeculator(_LLRAutoRegressiveMixin, _BaseEagleSpeculator):  # type: ignore[no-redef]
        """Ultimate vLLM V1 EAGLE (v1/v2) + GPU Triton LLR Speculator (Zero-Patch)."""

        _llr_default_quantize_fp8 = True
        _llr_default_ar_steps = 5

except Exception:
    pass

try:
    from vllm.v1.worker.gpu.spec_decode.standalone_ar.speculator import (
        StandaloneARSpeculator as _BaseStandaloneARSpeculator,
    )

    class LLRDraftModelSpeculator(_LLRAutoRegressiveMixin, _BaseStandaloneARSpeculator):  # type: ignore[no-redef]
        """Ultimate vLLM V1 Standalone Small Draft LLM + GPU Triton LLR Speculator (Zero-Patch)."""

        _llr_default_quantize_fp8 = False
        _llr_default_ar_steps = 4

except Exception:
    pass

try:
    from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator as _BaseMTPSpeculator

    class LLRMTPSpeculator(_LLRAutoRegressiveMixin, _BaseMTPSpeculator):  # type: ignore[no-redef]
        """Ultimate vLLM V1 Built-in MTP + GPU Triton LLR Speculator (Zero-Patch)."""

        _llr_default_quantize_fp8 = False
        _llr_default_ar_steps = 5

except Exception:
    pass

try:
    from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator import (
        MultiModuleMTPSpeculator as _BaseMultiModuleMTPSpeculator,
    )

    class LLRMultiModuleMTPSpeculator(_LLRParallelDraftMixin, _BaseMultiModuleMTPSpeculator):  # type: ignore[no-redef]
        """Ultimate vLLM V1 Multi-Module MTP + Zero-Sync GPU Triton LLR Overlay (Zero-Patch)."""

        _llr_default_quantize_fp8 = False

except Exception:
    pass

try:
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
        DFlashSpeculator as _BaseDFlashSpeculator,
    )

    class LLRDFlashSpeculator(_LLRParallelDraftMixin, _BaseDFlashSpeculator):  # type: ignore[no-redef]
        """Ultimate vLLM V1 DFlash Block-Diffusion + Zero-Sync GPU Triton LLR Overlay (Zero-Patch)."""

        _llr_default_quantize_fp8 = False

except Exception:
    pass

try:
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import (
        DSparkSpeculator as _BaseDSparkSpeculator,
    )

    class LLRDSparkSpeculator(_LLRParallelDraftMixin, _BaseDSparkSpeculator):  # type: ignore[no-redef]
        """Ultimate vLLM V1 DSpark Parallel Draft + Zero-Sync GPU Triton LLR Overlay (Zero-Patch)."""

        _llr_default_quantize_fp8 = False

except Exception:
    pass
