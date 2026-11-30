"""Zero-Patch Production SGLang 2D-Tree LLR Plugin (EAGLEWorkerV2 & EAGLEWorker).

Attaches LLR (Lossless Logit Regrafting) directly onto unmodified SGLang's native
2D EAGLE-3 Tree Attention engine (``EAGLEWorkerV2`` in ``sglang>=0.5.10`` / ``0.5.23+``,
and legacy ``EAGLEWorker``) with ZERO source patches to SGLang:

1. **Zero-Draft 2D Suffix Fast-Path Bypass**:
   Intercepts ``draft_worker.draft()`` (V2) / ``worker.draft()`` (V1). When all
   active greedy requests match Tier-1 (prompt/output history) or Tier-2
   (persistent repo/corpus) suffix chains, skips EAGLE-3's entire multi-step
   draft forward pass (0 ms drafting!) and builds a deep 2D LLR verification tree
   (depth up to 24-31 within SGLang's fixed CUDA-graphed width ``D``) directly in
   SGLang's native ``EagleVerifyInput`` + ``VerifyMask`` buffer.

2. **2D Multi-Source Tree Grafting Alongside EAGLE-3**:
   On non-Fast-Path steps (novel reasoning, code generation, edit boundaries)
   and mixed batches, runs EAGLE-3's CUDA-graphed 2D tree and grafts LLR's
   3-Way Counterfactual Edit Spines (``Del`` / ``Sub`` / ``Ins``), Mid-Chain
   Suffix/Corpus Re-Anchors, and Online 3-Gram Target Bank branches into the
   lowest-priority fringe leaves (keeping EAGLE-3's high-value core tree intact
   with zero slot-fight loss, and leaving pure novel steps 100% untouched).

3. **Zero-Extra-Pass Rejected-Logit Harvesting**:
   Reads target-model argmax predictions directly from SGLang's existing
   ``eagle_sample`` / ``verify`` logits (zero extra target forward pass!) to
   populate the online 3-gram Target Transition Bank and extract counterfactual
   edit spines for the very next decode step.

4. **Full CUDA-Graph Compatibility**:
   Writes 2D tree masks in-place into SGLang's preallocated ``VerifyMask.buffer``
   (supporting both ``FULL_MASK`` and ``QLEN_ONLY`` layouts) and handles deep
   acceptances up to ``D - 1`` cleanly across both V2 full-width draft-extend
   CUDA graphs and legacy V1 eager fallback.

5. **100% Mathematical Losslessness**:
   Never alters SGLang's ``verify_tree_greedy`` or ``tree_speculative_sampling``
   acceptance math or target logits; every proposed node is strictly
   ``H_t``-measurable.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import inspect
import json
import logging
import os
import pathlib
import sys
from typing import Any, Callable

import numpy as np
import torch

from ..config import LLRConfig, SamplingConfig
from ..serving import SGLangLLRAdapter
from ..suffix_bank import CorpusSuffixIndex
from ..tree import DraftTree

logger = logging.getLogger("llr.plugins.sglang")

_ACTIVE_CONTROLLERS: list["SGLang2DTreeLLRController"] = []
_CLASS_HOOK_INSTALLED: bool = False


# ==============================================================================
# Fast Tree <-> SGLang 2D EagleVerifyInput Conversion Utilities (CPU + GPU)
# ==============================================================================


def draft_tree_to_sglang_arrays(
    tree: DraftTree,
    draft_token_num: int,
    *,
    pad_token_id: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Convert an LLR ``DraftTree`` into fixed-width ``D = draft_token_num`` SGLang arrays.

    Returns ``(tokens, depths, next_token, next_sibling, anc_mask, max_depth)``.
    """
    D = int(draft_token_num)
    if D <= 0:
        raise ValueError(f"draft_token_num must be > 0, got {D}")

    n_active = min(len(tree.nodes), D)
    tokens = np.full((D,), int(pad_token_id), dtype=np.int64)
    depths = np.zeros((D,), dtype=np.int64)
    next_tok = np.full((D,), -1, dtype=np.int64)
    next_sib = np.full((D,), -1, dtype=np.int64)
    anc = np.zeros((D, D), dtype=np.bool_)

    if n_active == 0:
        anc[:, 0] = True
        np.fill_diagonal(anc, True)
        return tokens, depths, next_tok, next_sib, anc, 0

    children_by_parent: list[list[int]] = [[] for _ in range(n_active)]
    max_depth = 0

    root = tree.nodes[0]
    tokens[0] = int(root.token_id)
    depths[0] = 0
    anc[0, 0] = True

    for idx in range(1, n_active):
        nd = tree.nodes[idx]
        p = int(nd.parent_idx)
        if not (0 <= p < idx):
            p = 0
        tokens[idx] = int(nd.token_id)
        d = int(depths[p]) + 1
        depths[idx] = d
        if d > max_depth:
            max_depth = d
        anc[idx] = anc[p]
        anc[idx, idx] = True
        children_by_parent[p].append(idx)

    for u in range(n_active):
        ch = children_by_parent[u]
        if ch:
            next_tok[u] = ch[0]
            for j in range(len(ch) - 1):
                next_sib[ch[j]] = ch[j + 1]

    # Unlinked padding nodes attend cleanly to root + self (finite attention, never visited).
    for idx in range(n_active, D):
        anc[idx, 0] = True
        anc[idx, idx] = True

    return tokens, depths, next_tok, next_sib, anc, max_depth


def sglang_arrays_to_draft_tree(
    tokens_row: list[int] | np.ndarray,
    next_tok_row: list[int] | np.ndarray,
    next_sib_row: list[int] | np.ndarray,
    *,
    max_nodes: int | None = None,
    lineage: str = "draft",
) -> DraftTree:
    """Reconstruct a BFS-ordered ``DraftTree`` from one SGLang tree row."""
    D = len(tokens_row)
    if D == 0:
        return DraftTree(0)
    cap = D if max_nodes is None else max(1, min(int(max_nodes), D))

    root_tok = int(tokens_row[0])
    tree = DraftTree(root_tok)

    q: deque[tuple[int, int]] = deque([(0, 0)])
    visited: set[int] = {0}

    while q and len(tree.nodes) < cap:
        orig_u, new_u = q.popleft()
        child = int(next_tok_row[orig_u]) if 0 <= orig_u < D else -1
        steps = 0
        while 0 <= child < D and steps < D:
            steps += 1
            if child not in visited and len(tree.nodes) < cap:
                visited.add(child)
                tok = int(tokens_row[child])
                new_c = tree.add_child(new_u, tok, lineage=lineage)
                q.append((child, new_c))
            nxt = int(next_sib_row[child])
            if nxt == child:
                break
            child = nxt

    return tree


def build_sglang_verify_tensors(
    trees: list[DraftTree],
    seq_lens_cpu: list[int],
    draft_token_num: int,
    device: torch.device | str,
    *,
    mask_mode: int = 0,
    mask_buf: torch.Tensor | None = None,
    pad_token_id: int = 0,
) -> dict[str, Any]:
    """Pack a batch of ``DraftTree`` objects into SGLang ``EagleVerifyInput`` tensors.

    If ``mask_buf`` (from ``attn_backend.verify_mask.buffer``) is supplied, writes
    the tree mask in-place into ``mask_buf`` and returns ``mask_buf`` as
    ``custom_mask`` so CUDA-graphed ``TARGET_VERIFY`` sees the exact static pointer.
    """
    bs = len(trees)
    D = int(draft_token_num)
    dev = torch.device(device)

    tok_arr = np.empty((bs, D), dtype=np.int64)
    pos_arr = np.empty((bs, D), dtype=np.int64)
    nt_arr = np.empty((bs, D), dtype=np.int64)
    ns_arr = np.empty((bs, D), dtype=np.int64)
    anc_arr = np.empty((bs, D, D), dtype=np.bool_)
    ret_idx_arr = np.arange(bs * D, dtype=np.int64).reshape(bs, D)

    max_depth = 0
    for i, (tr, seq_len) in enumerate(zip(trees, seq_lens_cpu)):
        t_i, d_i, nt_i, ns_i, a_i, md = draft_tree_to_sglang_arrays(
            tr, D, pad_token_id=pad_token_id
        )
        tok_arr[i] = t_i
        pos_arr[i] = int(seq_len) + d_i
        nt_arr[i] = nt_i
        ns_arr[i] = ns_i
        anc_arr[i] = a_i
        if md > max_depth:
            max_depth = md

    draft_token = torch.from_numpy(tok_arr.reshape(-1)).to(dev, non_blocking=True)
    positions = torch.from_numpy(pos_arr.reshape(-1)).to(dev, non_blocking=True)
    retrieve_index = torch.from_numpy(ret_idx_arr).to(dev, non_blocking=True)
    retrieve_next_token = torch.from_numpy(nt_arr).to(dev, non_blocking=True)
    retrieve_next_sibling = torch.from_numpy(ns_arr).to(dev, non_blocking=True)
    anc_gpu = torch.from_numpy(anc_arr).to(dev, non_blocking=True)

    seq_lens_sum = int(sum(int(x) for x in seq_lens_cpu))
    if mask_mode == 1:
        need = bs * D * D
        if mask_buf is not None and mask_buf.numel() >= need:
            mask_buf[:need].copy_(anc_gpu.reshape(-1))
            custom_mask = mask_buf
        else:
            custom_mask = anc_gpu.reshape(-1)
    elif mask_mode == 2:
        if D <= 8:
            pdtype = torch.uint8
        elif D <= 16:
            pdtype = torch.uint16
        else:
            pdtype = torch.uint32
        shifts = torch.arange(D, dtype=torch.int64, device=dev)
        packed = (anc_gpu.to(torch.int64) << shifts).sum(dim=-1).to(pdtype).reshape(-1)
        if mask_buf is not None and mask_buf.numel() >= packed.numel():
            mask_buf[: packed.numel()].copy_(packed)
            custom_mask = mask_buf
        else:
            custom_mask = packed
    else:
        total_mask_elems = seq_lens_sum * D + bs * D * D
        if mask_buf is not None and mask_buf.numel() >= total_mask_elems:
            mask_buf[:total_mask_elems].fill_(True)
            custom_mask = mask_buf
        else:
            custom_mask = torch.ones((total_mask_elems,), dtype=torch.bool, device=dev)
        off = 0
        for i, seq_len in enumerate(seq_lens_cpu):
            L = int(seq_len)
            stride = L + D
            span = D * stride
            custom_mask[off : off + span].view(D, stride)[:, L:] = anc_gpu[i]
            off += span

    return {
        "draft_token": draft_token,
        "custom_mask": custom_mask,
        "positions": positions,
        # Provide both modern (`retrieve_*`) and legacy (`retrive_*`) keys cleanly
        "retrieve_index": retrieve_index,
        "retrieve_next_token": retrieve_next_token,
        "retrieve_next_sibling": retrieve_next_sibling,
        "retrive_index": retrieve_index,
        "retrive_next_token": retrieve_next_token,
        "retrive_next_sibling": retrieve_next_sibling,
        "max_depth": max_depth,
        "seq_lens_sum": seq_lens_sum,
    }


def _get_tree_links(verify_input: Any) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Return ``(next_token, next_sibling, uses_modern_spelling)``."""
    if hasattr(verify_input, "retrieve_next_token"):
        return verify_input.retrieve_next_token, verify_input.retrieve_next_sibling, True
    return verify_input.retrive_next_token, verify_input.retrive_next_sibling, False


def _set_tree_fields(verify_input: Any, packed: dict[str, Any], eff_spec_steps: int) -> None:
    verify_input.draft_token = packed["draft_token"]
    verify_input.custom_mask = packed["custom_mask"]
    verify_input.positions = packed["positions"]
    if hasattr(verify_input, "retrieve_index"):
        verify_input.retrieve_index = packed["retrieve_index"]
        verify_input.retrieve_next_token = packed["retrieve_next_token"]
        verify_input.retrieve_next_sibling = packed["retrieve_next_sibling"]
    if hasattr(verify_input, "retrive_index"):
        verify_input.retrive_index = packed["retrive_index"]
        verify_input.retrive_next_token = packed["retrive_next_token"]
        verify_input.retrive_next_sibling = packed["retrive_next_sibling"]
    verify_input.spec_steps = eff_spec_steps


def _infer_mask_mode(custom_mask: torch.Tensor, bs: int, D: int, seq_lens_sum: int) -> int:
    if custom_mask.dtype != torch.bool:
        return 2
    if custom_mask.numel() == bs * D * D and seq_lens_sum > 0:
        return 1
    return 0


def _trace_accepted_nodes_in_tree(
    tree: DraftTree,
    accepted_tokens: list[int],
) -> tuple[list[int], int]:
    """Walk ``tree`` from root along ``accepted_tokens`` (excluding bonus)."""
    if not tree.nodes:
        return [], 0
    path = [0]
    cur = 0
    for tok in accepted_tokens[1:]:
        matched = -1
        for prop in tree.nodes[cur].proposals:
            if tree.nodes[prop.child_idx].token_id == int(tok):
                matched = prop.child_idx
                break
        if matched < 0:
            break
        path.append(matched)
        cur = matched
    return path, cur


# ==============================================================================
# Production SGLang EAGLEWorkerV2 / EAGLEWorker 2D-Tree LLR Controller
# ==============================================================================


class SGLang2DTreeLLRController:
    """Stateful 2D-Tree LLR orchestrator attached to an SGLang ``EAGLEWorkerV2`` or ``EAGLEWorker``."""

    def __init__(
        self,
        worker: Any,
        *,
        is_v2: bool = False,
        config: LLRConfig | None = None,
        corpus_index: CorpusSuffixIndex | None = None,
        corpus_path: str | pathlib.Path | None = None,
        enable_fast_path_skip: bool = True,
        enable_graft: bool = True,
        max_fastpath_depth: int = 24,
        graft_reserve_ratio: float = 0.20,
        tenant_isolation: bool = False,
    ) -> None:
        self.worker = worker
        self.is_v2 = bool(is_v2)
        dw = getattr(worker, "draft_worker", None) if is_v2 else worker

        self.draft_token_num: int = int(
            getattr(worker, "speculative_num_draft_tokens", 0)
            or getattr(dw, "speculative_num_draft_tokens", 0)
            or getattr(getattr(worker, "server_args", None), "speculative_num_draft_tokens", 32)
            or 32
        )
        self.base_spec_steps: int = int(
            getattr(worker, "speculative_num_steps", 0)
            or getattr(dw, "speculative_num_steps", 0)
            or getattr(getattr(worker, "server_args", None), "speculative_num_steps", 5)
            or 5
        )
        self.topk: int = int(
            getattr(worker, "topk", 0) or getattr(dw, "topk", 0) or 4
        )
        self.enable_fast_path_skip = bool(enable_fast_path_skip)
        self.enable_graft = bool(enable_graft)
        self.max_fastpath_depth = max(
            self.base_spec_steps,
            min(int(max_fastpath_depth), max(1, self.draft_token_num - 1)),
        )
        self.graft_reserve = max(4, min(8, int(round(self.draft_token_num * graft_reserve_ratio))))
        self.tenant_isolation = bool(tenant_isolation)

        if config is None:
            cfg = LLRConfig.recommended(temperature=0.0)
            cfg.max_tree_nodes = self.draft_token_num
            cfg.suffix_max_continuation = self.max_fastpath_depth
            cfg.suffix_fast_path_min_match = 4
            cfg.suffix_fast_path_min_cont = 4
            cfg.enable_dual_confirmed_suffix_fp = True
            cfg.enable_adaptive_controller = False  # Fixed SGLang CUDA-graph width D
            cfg.max_spine_len = min(16, max(4, self.draft_token_num // 2))
            config = cfg

        self.adapter = SGLangLLRAdapter(config=config, corpus_index=corpus_index)
        self.proposer = self.adapter.core
        self._preloaded_corpus_path: str = ""
        self._registered_rids: set[str] = set()
        self._pending_trees: dict[str, DraftTree] = {}
        self._pending_rids: list[str] = []
        self._pending_root_toks: list[int] = []
        self._pending_verify_passthrough: bool = False
        self._last_verify_spec_steps: int = self.base_spec_steps

        self.stats: dict[str, int] = {
            "draft_steps": 0,
            "fast_path_full_skips": 0,
            "fast_path_reqs": 0,
            "grafted_steps": 0,
            "grafted_reqs": 0,
            "passthrough_steps": 0,
            "deep_extend_steps": 0,
            "harvested_steps": 0,
            "rej_spines_extracted": 0,
            "is_v2_worker": int(self.is_v2),
        }

        cpath = str(corpus_path or os.environ.get("SGLANG_LLR_CORPUS_PATH", "")).strip()
        if cpath and pathlib.Path(cpath).is_file():
            self.load_corpus_file(cpath)

    def load_corpus_file(self, path: str | pathlib.Path) -> int:
        from .repo_indexer import RepoCorpusIndexer

        p = str(path)
        loaded = RepoCorpusIndexer.load_into_corpus(p, self.proposer.corpus_index)
        self._preloaded_corpus_path = p
        logger.info(
            "SGLang2DTreeLLRController loaded %d repo sequences (%d tokens) from %s.",
            loaded,
            self.proposer.corpus_index.total_tokens,
            p,
        )
        return loaded

    def reset_state(self) -> None:
        self.proposer._requests.clear()
        self.proposer.corpus_index.clear()
        self._registered_rids.clear()
        self._pending_trees.clear()
        self._pending_rids.clear()
        self._pending_root_toks.clear()
        for k in self.stats:
            if k != "is_v2_worker":
                self.stats[k] = 0
        if self._preloaded_corpus_path and pathlib.Path(self._preloaded_corpus_path).is_file():
            self.load_corpus_file(self._preloaded_corpus_path)

    def get_stats(self) -> dict[str, int]:
        return dict(self.stats)

    def dump_stats_if_configured(self) -> None:
        stats_path = os.environ.get("SGLANG_LLR_STATS_FILE", "").strip()
        if not stats_path:
            return
        try:
            p = pathlib.Path(stats_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(self.get_stats(), indent=2), encoding="utf-8")
        except Exception:
            pass

    def _get_verify_mask_info(self, bs: int) -> tuple[torch.Tensor | None, int]:
        """Return ``(mask_buf_or_none, mask_mode_int)`` from target attention backend."""
        tw = getattr(self.worker, "target_worker", None)
        mr = getattr(tw, "model_runner", None) if tw is not None else None
        ab = getattr(mr, "attn_backend", None) if mr is not None else None
        vm = getattr(ab, "verify_mask", None) if ab is not None else None
        if vm is not None:
            mode_int = int(getattr(vm, "mode", 0))
            buf = vm.buffer if (callable(getattr(vm, "fits", None)) and vm.fits(bs)) else None
            return buf, mode_int
        return None, 0

    def _ensure_req_registered(self, req: Any) -> str:
        rid = str(getattr(req, "rid", id(req)))
        if rid not in self._registered_rids:
            prompt_ids = list(getattr(req, "origin_input_ids", None) or [])
            out_ids = list(getattr(req, "output_ids", None) or [])
            init_toks = prompt_ids + (out_ids[:-1] if len(out_ids) > 1 else [])
            self.proposer.register_request(
                rid,
                init_toks,
                share_to_corpus=not self.tenant_isolation,
                tenant_id=rid if self.tenant_isolation else "default",
            )
            self._registered_rids.add(rid)
        return rid

    def on_target_extend(self, batch: Any) -> None:
        reqs = getattr(batch, "reqs", None) or []
        for req in reqs:
            rid = str(getattr(req, "rid", id(req)))
            prompt_ids = list(getattr(req, "origin_input_ids", None) or [])
            if rid not in self._registered_rids and prompt_ids:
                self.proposer.register_request(
                    rid,
                    prompt_ids,
                    share_to_corpus=not self.tenant_isolation,
                    tenant_id=rid if self.tenant_isolation else "default",
                )
                self._registered_rids.add(rid)

    def on_request_finished(self, rid: str) -> None:
        rid_s = str(rid)
        self.proposer.finish_request(
            rid_s, share_output_to_corpus=not self.tenant_isolation
        )
        self._registered_rids.discard(rid_s)

    def _has_high_signal_graft_candidate(self, rid: str, root_tok: int) -> bool:
        ctx = self.proposer._requests.get(rid)
        if ctx is None:
            return False
        if (
            ctx.pending_spine is not None
            and ctx.pending_spine.total_len >= 3
            and ctx.pending_spine.matched_len >= 2
        ):
            return True
        props = ctx.suffix_idx.query(
            int(root_tok),
            min_match_len=3,
            max_continuation=self.max_fastpath_depth,
            max_branches=2,
        )
        if props and len(props[0].tokens) >= 4:
            return True
        prev1 = ctx.committed_tokens[-1] if ctx.committed_tokens else None
        prev2 = ctx.committed_tokens[-2] if len(ctx.committed_tokens) >= 2 else None
        bchains = ctx.target_bank.roll_chains(prev2, prev1, int(root_tok), max_depth=6, max_branches=1)
        return bool(bchains and len(bchains[0]) >= 4)

    def _build_fastpath_tree(self, rid: str, root_tok: int) -> DraftTree:
        batch_prop = self.proposer.propose(
            rid,
            int(root_tok),
            neural_draft_tree=None,
            sampling=SamplingConfig(temperature=0.0),
            max_tree_nodes=self.draft_token_num,
        )
        return batch_prop.tree

    def _graft_onto_eagle_tree(
        self,
        rid: str,
        root_tok: int,
        tokens_row: list[int],
        next_tok_row: list[int],
        next_sib_row: list[int],
    ) -> tuple[DraftTree, bool]:
        """Graft LLR counterfactual spines, suffix & 3-gram bank onto EAGLE-3's 2D tree."""
        D = self.draft_token_num
        ctx = self.proposer._requests.get(rid)
        if ctx is None:
            return sglang_arrays_to_draft_tree(tokens_row, next_tok_row, next_sib_row, max_nodes=D), False

        has_root_signal = self._has_high_signal_graft_candidate(rid, root_tok)

        if has_root_signal:
            core_cap = max(1, D - self.graft_reserve)
            eagle_core = sglang_arrays_to_draft_tree(
                tokens_row, next_tok_row, next_sib_row, max_nodes=core_cap
            )
            batch_prop = self.proposer.propose(
                rid,
                int(root_tok),
                neural_draft_tree=eagle_core,
                sampling=SamplingConfig(temperature=0.0),
                max_tree_nodes=D,
            )
            tree = batch_prop.tree
            if len(tree) < D:
                full_eagle = sglang_arrays_to_draft_tree(
                    tokens_row, next_tok_row, next_sib_row, max_nodes=D
                )
                self._refill_from_eagle(tree, full_eagle, D)
            return tree, True

        # Mid-Chain Suffix / Corpus Re-Anchor on EAGLE-3's primary greedy leaf path
        full_eagle = sglang_arrays_to_draft_tree(
            tokens_row, next_tok_row, next_sib_row, max_nodes=D
        )
        cur = 0
        leaf_path: list[int] = [int(full_eagle.nodes[0].token_id)]
        while full_eagle.nodes[cur].proposals:
            cur = full_eagle.nodes[cur].proposals[0].child_idx
            leaf_path.append(int(full_eagle.nodes[cur].token_id))
        if len(leaf_path) >= 3:
            ext_props = ctx.suffix_idx.query_for_tail(
                leaf_path,
                min_match_len=3,
                max_continuation=min(12, D - len(leaf_path)),
                max_branches=1,
            )
            if ext_props and len(ext_props[0].tokens) >= 2:
                ext_toks = ext_props[0].tokens
                core_cap = max(len(leaf_path), D - len(ext_toks))
                trimmed = sglang_arrays_to_draft_tree(
                    tokens_row, next_tok_row, next_sib_row, max_nodes=core_cap
                )
                node_idx = 0
                for tok in leaf_path[1:]:
                    nxt = -1
                    for p in trimmed.nodes[node_idx].proposals:
                        if trimmed.nodes[p.child_idx].token_id == tok:
                            nxt = p.child_idx
                            break
                    if nxt < 0:
                        if len(trimmed.nodes) < D:
                            nxt = trimmed.add_child(node_idx, tok, lineage="draft")
                        else:
                            break
                    node_idx = nxt
                for tok in ext_toks:
                    if len(trimmed.nodes) >= D:
                        break
                    node_idx = trimmed.add_child(node_idx, int(tok), lineage="suffix")
                if len(trimmed.nodes) < D:
                    self._refill_from_eagle(trimmed, full_eagle, D)
                return trimmed, True

        return full_eagle, False

    @staticmethod
    def _refill_from_eagle(target_tree: DraftTree, full_eagle: DraftTree, cap: int) -> None:
        if len(target_tree.nodes) >= cap or len(full_eagle.nodes) <= 1:
            return
        idx_map: dict[int, int] = {0: 0}
        for e_idx in range(1, len(full_eagle.nodes)):
            if len(target_tree.nodes) >= cap:
                break
            nd = full_eagle.nodes[e_idx]
            mapped_p = idx_map.get(nd.parent_idx)
            if mapped_p is None:
                continue
            existing = -1
            for p in target_tree.nodes[mapped_p].proposals:
                if target_tree.nodes[p.child_idx].token_id == nd.token_id:
                    existing = p.child_idx
                    break
            if existing >= 0:
                idx_map[e_idx] = existing
            else:
                new_c = target_tree.add_child(mapped_p, nd.token_id, lineage="draft")
                idx_map[e_idx] = new_c

    def intercept_draft(
        self,
        orig_draft: Callable[..., Any],
        batch: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        # PP relay requests `(verify_input, parent_list, top_scores_index)` — pass through cleanly.
        if kwargs.get("with_topology", False):
            self._pending_verify_passthrough = True
            return orig_draft(batch, *args, **kwargs)

        self.stats["draft_steps"] += 1
        self._pending_trees.clear()
        self._pending_rids.clear()
        self._pending_root_toks.clear()
        self._pending_verify_passthrough = False
        self._last_verify_spec_steps = self.base_spec_steps

        forward_mode = getattr(batch, "forward_mode", None)
        is_idle = bool(forward_mode is not None and forward_mode.is_idle())
        sampling_info = getattr(batch, "sampling_info", None)
        is_all_greedy = bool(getattr(sampling_info, "is_all_greedy", False))
        has_grammar = bool(getattr(batch, "has_grammar", False))
        reqs = getattr(batch, "reqs", None) or []

        if is_idle or (not is_all_greedy) or has_grammar or (not reqs):
            self.stats["passthrough_steps"] += 1
            self._pending_verify_passthrough = True
            return orig_draft(batch, *args, **kwargs)

        spec_info_in = getattr(batch, "spec_info", None)
        # V2 uses `bonus_tokens`; legacy V1 uses `verified_id`.
        root_tok_t = getattr(spec_info_in, "bonus_tokens", None)
        if root_tok_t is None:
            root_tok_t = getattr(spec_info_in, "verified_id", None)
        if root_tok_t is None or root_tok_t.numel() != len(reqs):
            self.stats["passthrough_steps"] += 1
            self._pending_verify_passthrough = True
            return orig_draft(batch, *args, **kwargs)

        rids = [self._ensure_req_registered(req) for req in reqs]
        root_toks = [int(t) for t in root_tok_t.detach().cpu().tolist()]
        bs = len(reqs)
        D = self.draft_token_num

        # ------------------------------------------------------------------
        # PHASE 1: Pre-Draft Zero-Draft Fast-Path Check (BEFORE EAGLE-3!)
        # ------------------------------------------------------------------
        bypass_flags: list[bool] = []
        if self.enable_fast_path_skip:
            for rid, rtok in zip(rids, root_toks):
                bp, chains = self.proposer.should_bypass_neural_draft(
                    rid, rtok, sampling=SamplingConfig(temperature=0.0)
                )
                bypass_flags.append(bool(bp and chains))
        else:
            bypass_flags = [False] * bs

        if self.enable_fast_path_skip and all(bypass_flags):
            # FULL BATCH FAST-PATH BYPASS: SKIP EAGLE-3 COMPLETELY (0.0 ms drafting)!
            if not self.is_v2:
                if hasattr(batch, "maybe_evict_swa"):
                    batch.maybe_evict_swa()
                for req in reqs:
                    if hasattr(req, "decode_batch_idx"):
                        req.decode_batch_idx += 1
                if (
                    sampling_info is not None
                    and getattr(sampling_info, "penalizer_orchestrator", None) is not None
                    and sampling_info.penalizer_orchestrator.is_required
                ):
                    sampling_info.penalizer_orchestrator.cumulate_output_tokens(
                        root_tok_t.to(torch.int64)
                    )

            trees = [self._build_fastpath_tree(rid, rtok) for rid, rtok in zip(rids, root_toks)]
            seq_lens_cpu_t = getattr(batch, "seq_lens_cpu", None)
            if seq_lens_cpu_t is None or seq_lens_cpu_t.numel() != bs:
                seq_lens_cpu_t = batch.seq_lens.detach().cpu()
            seq_lens_list = [int(x) for x in seq_lens_cpu_t.tolist()]
            dev = batch.seq_lens.device

            mask_buf, mask_mode = self._get_verify_mask_info(bs)
            packed = build_sglang_verify_tensors(
                trees,
                seq_lens_list,
                D,
                dev,
                mask_mode=mask_mode,
                mask_buf=mask_buf,
            )
            eff_spec_steps = min(D - 1, max(self.base_spec_steps, int(packed["max_depth"])))

            verify_input = self._make_eagle_verify_input(
                draft_token=packed["draft_token"],
                custom_mask=packed["custom_mask"],
                positions=packed["positions"],
                retrieve_index=packed["retrieve_index"],
                retrieve_next_token=packed["retrieve_next_token"],
                retrieve_next_sibling=packed["retrieve_next_sibling"],
                spec_steps=eff_spec_steps,
                seq_lens_sum=int(packed["seq_lens_sum"]),
                seq_lens_cpu=seq_lens_cpu_t,
            )

            self._pending_rids = rids
            self._pending_root_toks = root_toks
            self._pending_trees = {rid: tr for rid, tr in zip(rids, trees)}
            self._last_verify_spec_steps = eff_spec_steps
            self.stats["fast_path_full_skips"] += 1
            self.stats["fast_path_reqs"] += bs
            return verify_input

        # ------------------------------------------------------------------
        # PHASE 2: Run Native CUDA-Graphed SGLang EAGLE-3, then Zero-Sync
        # Fast-Reject OR Selective High-Signal 2D Grafting!
        # ------------------------------------------------------------------
        verify_input = orig_draft(batch, *args, **kwargs)
        if verify_input is None or not hasattr(verify_input, "draft_token"):
            self._pending_verify_passthrough = True
            return verify_input

        # CPU-only pre-check BEFORE touching any GPU verify_input tensor:
        # avoids D2H synchronization & Python tree conversion on novel steps!
        need_graft = [
            (not bypass_flags[i])
            and self.enable_graft
            and self._has_high_signal_graft_candidate(rids[i], root_toks[i])
            for i in range(bs)
        ]
        if not any(bypass_flags) and not any(need_graft):
            self._pending_rids = rids
            self._pending_root_toks = root_toks
            self._pending_trees = {}
            self.stats["passthrough_steps"] += 1
            return verify_input

        nt_t, ns_t, _ = _get_tree_links(verify_input)
        cand_cpu = verify_input.draft_token.detach().reshape(bs, D).cpu().tolist()
        nt_cpu = nt_t.detach().cpu().tolist()
        ns_cpu = ns_t.detach().cpu().tolist()

        any_modified = False
        trees: list[DraftTree] = []
        fp_cnt = 0
        graft_cnt = 0
        for i, (rid, rtok) in enumerate(zip(rids, root_toks)):
            if bypass_flags[i]:
                trees.append(self._build_fastpath_tree(rid, rtok))
                any_modified = True
                fp_cnt += 1
            elif need_graft[i]:
                tr, mod = self._graft_onto_eagle_tree(rid, rtok, cand_cpu[i], nt_cpu[i], ns_cpu[i])
                trees.append(tr)
                if mod:
                    any_modified = True
                    graft_cnt += 1
            else:
                trees.append(sglang_arrays_to_draft_tree(cand_cpu[i], nt_cpu[i], ns_cpu[i], max_nodes=D))

        self._pending_rids = rids
        self._pending_root_toks = root_toks
        self._pending_trees = {rid: tr for rid, tr in zip(rids, trees)}

        if not any_modified:
            self.stats["passthrough_steps"] += 1
            return verify_input

        seq_lens_cpu_t = getattr(verify_input, "seq_lens_cpu", None)
        if seq_lens_cpu_t is None or seq_lens_cpu_t.numel() != bs:
            seq_lens_cpu_t = getattr(batch, "seq_lens_cpu", None)
        if seq_lens_cpu_t is None or seq_lens_cpu_t.numel() != bs:
            seq_lens_cpu_t = batch.seq_lens.detach().cpu()
        seq_lens_list = [int(x) for x in seq_lens_cpu_t.tolist()]
        seq_lens_sum = int(sum(seq_lens_list))

        mask_buf, vm_mode = self._get_verify_mask_info(bs)
        if mask_buf is not None:
            mask_mode = vm_mode
        else:
            mask_mode = _infer_mask_mode(verify_input.custom_mask, bs, D, seq_lens_sum)

        packed = build_sglang_verify_tensors(
            trees,
            seq_lens_list,
            D,
            verify_input.draft_token.device,
            mask_mode=mask_mode,
            mask_buf=mask_buf,
        )
        eff_spec_steps = min(D - 1, max(self.base_spec_steps, int(packed["max_depth"])))
        _set_tree_fields(verify_input, packed, eff_spec_steps)
        self._last_verify_spec_steps = eff_spec_steps

        self.stats["fast_path_reqs"] += fp_cnt
        if graft_cnt > 0:
            self.stats["grafted_steps"] += 1
            self.stats["grafted_reqs"] += graft_cnt
        return verify_input

    def _make_eagle_verify_input(
        self,
        *,
        draft_token: torch.Tensor,
        custom_mask: torch.Tensor,
        positions: torch.Tensor,
        retrieve_index: torch.Tensor,
        retrieve_next_token: torch.Tensor,
        retrieve_next_sibling: torch.Tensor,
        spec_steps: int,
        seq_lens_sum: int,
        seq_lens_cpu: torch.Tensor,
    ) -> Any:
        try:
            from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
            from sglang.srt.speculative.eagle_info import EagleVerifyInput

            sig = inspect.signature(EagleVerifyInput.__init__)
            params = sig.parameters
            if "retrieve_index" in params:
                return EagleVerifyInput(
                    draft_token=draft_token,
                    custom_mask=custom_mask,
                    positions=positions,
                    retrieve_index=retrieve_index,
                    retrieve_next_token=retrieve_next_token,
                    retrieve_next_sibling=retrieve_next_sibling,
                    retrieve_cum_len=None,
                    spec_steps=spec_steps,
                    topk=self.topk,
                    draft_token_num=self.draft_token_num,
                    capture_hidden_mode=None if self.is_v2 else CaptureHiddenMode.FULL,
                    seq_lens_sum=None if self.is_v2 else seq_lens_sum,
                    seq_lens_cpu=None if self.is_v2 else seq_lens_cpu,
                )
            return EagleVerifyInput(
                draft_token=draft_token,
                custom_mask=custom_mask,
                positions=positions,
                retrive_index=retrieve_index,
                retrive_next_token=retrieve_next_token,
                retrive_next_sibling=retrieve_next_sibling,
                retrive_cum_len=None,
                spec_steps=spec_steps,
                topk=self.topk,
                draft_token_num=self.draft_token_num,
                capture_hidden_mode=CaptureHiddenMode.FULL,
                seq_lens_sum=seq_lens_sum,
                seq_lens_cpu=seq_lens_cpu,
            )
        except Exception:
            from types import SimpleNamespace

            return SimpleNamespace(
                draft_token=draft_token,
                custom_mask=custom_mask,
                positions=positions,
                retrieve_index=retrieve_index,
                retrieve_next_token=retrieve_next_token,
                retrieve_next_sibling=retrieve_next_sibling,
                retrive_index=retrieve_index,
                retrive_next_token=retrieve_next_token,
                retrive_next_sibling=retrieve_next_sibling,
                retrieve_cum_len=None,
                retrive_cum_len=None,
                spec_steps=spec_steps,
                topk=self.topk,
                draft_token_num=self.draft_token_num,
                seq_lens_sum=seq_lens_sum,
                seq_lens_cpu=seq_lens_cpu,
                is_verify_input=lambda: True,
                kv_loc_plan=None,
                prepared_out_cache_loc=None,
            )

    def intercept_verify_v2(
        self,
        orig_verify: Callable[..., Any],
        batch: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Harvest all verified & rejected target argmax logits on ``EAGLEWorkerV2.verify``."""
        if self._pending_verify_passthrough or not self._pending_rids:
            return orig_verify(batch, *args, **kwargs)

        D = self.draft_token_num
        bs = len(self._pending_rids)

        # Lightweight suffix-only commit path for zero-sync passthrough steps:
        # skips extra argmax kernel & full tree observation while keeping Tier-1 suffix live!
        if not self._pending_trees:
            batch_output = orig_verify(batch, *args, **kwargs)
            accept_lens_t = getattr(batch_output, "accept_lens", None)
            next_tok_t = getattr(batch_output, "next_token_ids", None)
            if (
                accept_lens_t is not None
                and next_tok_t is not None
                and accept_lens_t.numel() == bs
                and next_tok_t.numel() >= bs * D
            ):
                accept_lens = [int(x) for x in accept_lens_t.detach().cpu().tolist()]
                pred_rows = next_tok_t[: bs * D].detach().reshape(bs, D).cpu().tolist()
                for i, (rid, rtok, n_emitted) in enumerate(
                    zip(self._pending_rids, self._pending_root_toks, accept_lens)
                ):
                    ctx = self.proposer._requests.get(rid)
                    if ctx is None or n_emitted <= 0:
                        continue
                    emitted = [int(t) for t in pred_rows[i][: min(n_emitted, D)]]
                    if not emitted:
                        continue
                    committed = [int(rtok)] + emitted[:-1]
                    ctx.committed_tokens.extend(committed)
                    ctx.suffix_idx.extend(committed)
                    ctx.pending_spine = None
                    ctx.pending_graft_fp = False
            self._pending_rids.clear()
            self._pending_root_toks.clear()
            return batch_output

        captured_argmax_gpu: torch.Tensor | None = None

        # Temporarily intercept `eagle_sample` in `eagle_worker_common` (if imported)
        # to read full target argmax across all bs * D nodes before compaction!
        ewc_mod = sys.modules.get("sglang.srt.speculative.eagle_worker_common")
        orig_eagle_sample = getattr(ewc_mod, "eagle_sample", None) if ewc_mod is not None else None

        if callable(orig_eagle_sample):

            def _harvesting_eagle_sample(
                verify_input: Any,
                v_batch: Any,
                logits_output: Any,
                *s_args: Any,
                **s_kwargs: Any,
            ) -> Any:
                nonlocal captured_argmax_gpu
                nl = getattr(logits_output, "next_token_logits", None)
                if (
                    nl is not None
                    and nl.ndim == 2
                    and nl.shape[0] == bs * D
                    and getattr(getattr(v_batch, "sampling_info", None), "is_all_greedy", False)
                ):
                    with torch.no_grad():
                        # Keep on GPU until orig_verify returns to avoid a mid-step D2H sync stall.
                        captured_argmax_gpu = (
                            torch.argmax(nl, dim=-1).to(torch.int32).reshape(bs, D)
                        )
                return orig_eagle_sample(verify_input, v_batch, logits_output, *s_args, **s_kwargs)

            ewc_mod.eagle_sample = _harvesting_eagle_sample  # type: ignore[union-attr]

        try:
            batch_output = orig_verify(batch, *args, **kwargs)
        finally:
            if ewc_mod is not None and orig_eagle_sample is not None:
                ewc_mod.eagle_sample = orig_eagle_sample  # type: ignore[union-attr]

        captured_argmax: list[list[int]] | None = (
            captured_argmax_gpu.detach().cpu().tolist() if captured_argmax_gpu is not None else None
        )

        accept_lens_t = getattr(batch_output, "accept_lens", None)
        next_tok_t = getattr(batch_output, "next_token_ids", None)
        if (
            accept_lens_t is not None
            and next_tok_t is not None
            and accept_lens_t.numel() == bs
            and next_tok_t.numel() >= bs * D
        ):
            accept_lens = [int(x) for x in accept_lens_t.detach().cpu().tolist()]
            pred_rows = next_tok_t[: bs * D].detach().reshape(bs, D).cpu().tolist()
            for i, (rid, n_emitted) in enumerate(zip(self._pending_rids, accept_lens)):
                tree = self._pending_trees.get(rid)
                if tree is None or n_emitted <= 0:
                    continue
                emitted = [int(t) for t in pred_rows[i][: min(n_emitted, D)]]
                if not emitted:
                    continue
                root_tok = int(tree.nodes[0].token_id)
                bonus_tok = int(emitted[-1])
                accepted_chain = [root_tok] + emitted[:-1]
                path_idxs, last_acc_idx = _trace_accepted_nodes_in_tree(tree, accepted_chain)
                committed_tokens = [int(tree.nodes[idx].token_id) for idx in path_idxs]
                rejected_children = [
                    p.child_idx for p in tree.nodes[last_acc_idx].proposals
                ]

                top_ids: list[list[int]] | None = None
                if captured_argmax is not None and i < len(captured_argmax):
                    row_arg = captured_argmax[i]
                    top_ids = [[int(row_arg[k])] for k in range(min(len(tree.nodes), len(row_arg)))]

                self.proposer.observe_verification(
                    rid,
                    tree,
                    committed_tokens=committed_tokens,
                    last_accepted_idx=last_acc_idx,
                    bonus_token=bonus_tok,
                    rejected_child_indices=rejected_children,
                    precomputed_top_ids=top_ids,
                    sampling=SamplingConfig(temperature=0.0),
                )
                ctx = self.proposer._requests.get(rid)
                if ctx is not None and ctx.pending_spine is not None:
                    self.stats["rej_spines_extracted"] += 1

            self.stats["harvested_steps"] += 1
            if (self.stats["harvested_steps"] & 7) == 0:
                self.dump_stats_if_configured()

        self._pending_trees.clear()
        self._pending_rids.clear()
        self._pending_root_toks.clear()
        return batch_output

    def intercept_verify(
        self,
        orig_verify: Callable[[Any, Any], Any],
        batch: Any,
        spec_info: Any,
    ) -> Any:
        """Legacy V1 ``EAGLEWorker.verify(batch, spec_info)`` interceptor."""
        if self._pending_verify_passthrough or not self._pending_rids:
            return orig_verify(batch, spec_info)

        if not self._pending_trees:
            out = orig_verify(batch, spec_info)
            verify_output = out[1] if isinstance(out, tuple) and len(out) >= 2 else out
            accept_lens = list(getattr(verify_output, "accept_length_per_req_cpu", None) or [])
            verified_id_t = getattr(verify_output, "verified_id", None)
            reqs = getattr(batch, "reqs", None) or []
            bs = len(self._pending_rids)
            if verified_id_t is not None and len(accept_lens) == bs and len(reqs) == bs:
                all_verified = [int(x) for x in verified_id_t.detach().cpu().tolist()]
                cursor = 0
                for rid, rtok, acc_len, req in zip(
                    self._pending_rids, self._pending_root_toks, accept_lens, reqs
                ):
                    n_emitted = int(acc_len) + 1
                    emitted = all_verified[cursor : cursor + n_emitted]
                    cursor += n_emitted
                    ctx = self.proposer._requests.get(rid)
                    if ctx is not None and emitted:
                        committed = [int(rtok)] + emitted[:-1]
                        ctx.committed_tokens.extend(committed)
                        ctx.suffix_idx.extend(committed)
                        ctx.pending_spine = None
                        ctx.pending_graft_fp = False
                    if callable(getattr(req, "finished", None)) and req.finished():
                        self.on_request_finished(rid)
            self._pending_rids.clear()
            self._pending_root_toks.clear()
            return out

        orig_spec_verify = getattr(spec_info, "verify", None)
        captured_argmax: list[list[int]] | None = None
        D = self.draft_token_num
        bs = len(self._pending_rids)

        if callable(orig_spec_verify):

            def _harvesting_spec_verify(
                v_batch: Any,
                logits_output: Any,
                *v_args: Any,
                **v_kwargs: Any,
            ) -> Any:
                nonlocal captured_argmax
                nl = getattr(logits_output, "next_token_logits", None)
                if (
                    nl is not None
                    and nl.ndim == 2
                    and nl.shape[0] == bs * D
                    and getattr(getattr(v_batch, "sampling_info", None), "is_all_greedy", False)
                ):
                    with torch.no_grad():
                        captured_argmax = (
                            torch.argmax(nl, dim=-1).reshape(bs, D).detach().cpu().tolist()
                        )
                return orig_spec_verify(v_batch, logits_output, *v_args, **v_kwargs)

            spec_info.verify = _harvesting_spec_verify

        try:
            out = orig_verify(batch, spec_info)
        finally:
            if orig_spec_verify is not None:
                spec_info.verify = orig_spec_verify

        verify_output = out[1] if isinstance(out, tuple) and len(out) >= 2 else out
        accept_lens = list(getattr(verify_output, "accept_length_per_req_cpu", None) or [])
        verified_id_t = getattr(verify_output, "verified_id", None)
        reqs = getattr(batch, "reqs", None) or []

        if verified_id_t is not None and len(accept_lens) == bs and len(reqs) == bs:
            all_verified = [int(x) for x in verified_id_t.detach().cpu().tolist()]
            cursor = 0
            for i, (rid, acc_len, req) in enumerate(zip(self._pending_rids, accept_lens, reqs)):
                n_emitted = int(acc_len) + 1
                emitted = all_verified[cursor : cursor + n_emitted]
                cursor += n_emitted
                tree = self._pending_trees.get(rid)
                if tree is None or not emitted:
                    continue

                root_tok = int(tree.nodes[0].token_id)
                bonus_tok = int(emitted[-1])
                accepted_chain = [root_tok] + emitted[:-1]
                path_idxs, last_acc_idx = _trace_accepted_nodes_in_tree(tree, accepted_chain)
                committed_tokens = [int(tree.nodes[idx].token_id) for idx in path_idxs]
                rejected_children = [
                    p.child_idx for p in tree.nodes[last_acc_idx].proposals
                ]

                top_ids: list[list[int]] | None = None
                if captured_argmax is not None and i < len(captured_argmax):
                    row_arg = captured_argmax[i]
                    top_ids = [[int(row_arg[k])] for k in range(min(len(tree.nodes), len(row_arg)))]

                self.proposer.observe_verification(
                    rid,
                    tree,
                    committed_tokens=committed_tokens,
                    last_accepted_idx=last_acc_idx,
                    bonus_token=bonus_tok,
                    rejected_child_indices=rejected_children,
                    precomputed_top_ids=top_ids,
                    sampling=SamplingConfig(temperature=0.0),
                )
                ctx = self.proposer._requests.get(rid)
                if ctx is not None and ctx.pending_spine is not None:
                    self.stats["rej_spines_extracted"] += 1

                if callable(getattr(req, "finished", None)) and req.finished():
                    self.on_request_finished(rid)

            self.stats["harvested_steps"] += 1
            if (self.stats["harvested_steps"] & 7) == 0:
                self.dump_stats_if_configured()

        self._pending_trees.clear()
        self._pending_rids.clear()
        return out

    def intercept_draft_extend_after_decode(
        self,
        orig_extend: Callable[[Any], Any],
        batch: Any,
    ) -> Any:
        """Legacy V1 deep-accept guard (V2 already captures draft_extend at full width D)."""
        spec_info = getattr(batch, "spec_info", None)
        acc_list = getattr(spec_info, "accept_length_cpu", None) or []
        max_acc = max((int(x) for x in acc_list), default=0)
        orig_steps = int(getattr(self.worker, "speculative_num_steps", self.base_spec_steps))

        if max_acc <= orig_steps:
            return orig_extend(batch)

        self.stats["deep_extend_steps"] += 1
        saved_cg = getattr(self.worker, "cuda_graph_runner_for_draft_extend", None)
        try:
            self.worker.speculative_num_steps = max_acc
            if hasattr(self.worker, "cuda_graph_runner_for_draft_extend"):
                self.worker.cuda_graph_runner_for_draft_extend = None
            return orig_extend(batch)
        finally:
            self.worker.speculative_num_steps = orig_steps
            if hasattr(self.worker, "cuda_graph_runner_for_draft_extend"):
                self.worker.cuda_graph_runner_for_draft_extend = saved_cg


# ==============================================================================
# Public Hook APIs (Instance Hook + Process-Wide Class Hook)
# ==============================================================================


@dataclass
class SGLangLLRHookResult:
    """Handle returned by ``install_sglang_llr_hook`` for inspection & clean unhook."""

    adapter: SGLangLLRAdapter
    attached_target: Any
    uninstall: Callable[[], None]
    controller: SGLang2DTreeLLRController | None = None


def install_sglang_llr_hook(
    eagle_worker: Any,
    *,
    config: LLRConfig | None = None,
    corpus_index: CorpusSuffixIndex | None = None,
    corpus_path: str | pathlib.Path | None = None,
    enable_fast_path_skip: bool = True,
    enable_graft: bool = True,
    max_fastpath_depth: int = 24,
    tenant_isolation: bool | None = None,
) -> SGLangLLRHookResult:
    """Attach LLR non-invasively onto SGLang ``EAGLEWorkerV2``, ``EAGLEWorker``, or duck-typed worker."""
    if tenant_isolation is None:
        tenant_isolation = os.environ.get("SGLANG_LLR_TENANT_ISOLATION", "0").strip().lower() in (
            "1", "true", "yes", "on",
        )

    draft_worker = getattr(eagle_worker, "draft_worker", None)
    is_v2_worker = (
        draft_worker is not None
        and callable(getattr(draft_worker, "draft", None))
        and callable(getattr(eagle_worker, "verify", None))
    )
    is_v1_worker = (not is_v2_worker) and (
        callable(getattr(eagle_worker, "draft", None))
        and callable(getattr(eagle_worker, "verify", None))
    )

    if is_v2_worker:
        controller = SGLang2DTreeLLRController(
            eagle_worker,
            is_v2=True,
            config=config,
            corpus_index=corpus_index,
            corpus_path=corpus_path,
            enable_fast_path_skip=enable_fast_path_skip,
            enable_graft=enable_graft,
            max_fastpath_depth=max_fastpath_depth,
            tenant_isolation=tenant_isolation,
        )

        orig_prefill = getattr(eagle_worker, "_forward_prefill_batch", None)
        orig_draft = draft_worker.draft
        orig_verify = eagle_worker.verify
        orig_note_finished = getattr(eagle_worker, "note_request_finished", None)
        orig_clear_cache = getattr(eagle_worker, "clear_cache_pool", None)

        if callable(orig_prefill):

            def _wrapped_prefill(batch: Any, *args: Any, **kwargs: Any) -> Any:
                controller.on_target_extend(batch)
                return orig_prefill(batch, *args, **kwargs)

            eagle_worker._forward_prefill_batch = _wrapped_prefill

        def _wrapped_draft_v2(batch: Any, *args: Any, **kwargs: Any) -> Any:
            return controller.intercept_draft(orig_draft, batch, *args, **kwargs)

        def _wrapped_verify_v2(batch: Any, *args: Any, **kwargs: Any) -> Any:
            return controller.intercept_verify_v2(orig_verify, batch, *args, **kwargs)

        draft_worker.draft = _wrapped_draft_v2
        eagle_worker.verify = _wrapped_verify_v2

        if callable(orig_note_finished):

            def _wrapped_note_finished(*, rid: str, natural_stop: bool) -> Any:
                controller.on_request_finished(rid)
                return orig_note_finished(rid=rid, natural_stop=natural_stop)

            eagle_worker.note_request_finished = _wrapped_note_finished

        if callable(orig_clear_cache):

            def _wrapped_clear_cache(*args: Any, **kwargs: Any) -> Any:
                controller.dump_stats_if_configured()
                controller.reset_state()
                return orig_clear_cache(*args, **kwargs)

            eagle_worker.clear_cache_pool = _wrapped_clear_cache

        eagle_worker.llr_controller = controller
        eagle_worker.llr_adapter = controller.adapter
        _ACTIVE_CONTROLLERS.append(controller)

        def _uninstall_v2() -> None:
            if orig_prefill is not None:
                eagle_worker._forward_prefill_batch = orig_prefill
            draft_worker.draft = orig_draft
            eagle_worker.verify = orig_verify
            if orig_note_finished is not None:
                eagle_worker.note_request_finished = orig_note_finished
            if orig_clear_cache is not None:
                eagle_worker.clear_cache_pool = orig_clear_cache
            for attr in ("llr_controller", "llr_adapter"):
                if hasattr(eagle_worker, attr):
                    delattr(eagle_worker, attr)
            if controller in _ACTIVE_CONTROLLERS:
                _ACTIVE_CONTROLLERS.remove(controller)

        msg = (
            f"[llr-sglang] Attached SGLang2DTreeLLRController (V2) to {type(eagle_worker).__name__} "
            f"(D={controller.draft_token_num}, base_steps={controller.base_spec_steps}, "
            f"max_fp_depth={controller.max_fastpath_depth}, fast_path={controller.enable_fast_path_skip}, "
            f"graft={controller.enable_graft}, corpus_seqs={controller.proposer.corpus_index.num_sequences}, 100% lossless)."
        )
        logger.info(msg)
        print(msg, flush=True)
        return SGLangLLRHookResult(
            adapter=controller.adapter,
            attached_target=eagle_worker,
            uninstall=_uninstall_v2,
            controller=controller,
        )

    if is_v1_worker:
        controller = SGLang2DTreeLLRController(
            eagle_worker,
            is_v2=False,
            config=config,
            corpus_index=corpus_index,
            corpus_path=corpus_path,
            enable_fast_path_skip=enable_fast_path_skip,
            enable_graft=enable_graft,
            max_fastpath_depth=max_fastpath_depth,
            tenant_isolation=tenant_isolation,
        )

        orig_target_extend = getattr(eagle_worker, "forward_target_extend", None)
        orig_draft = eagle_worker.draft
        orig_verify = eagle_worker.verify
        orig_draft_extend_after_decode = getattr(
            eagle_worker, "forward_draft_extend_after_decode", None
        )
        orig_clear_cache_pool = getattr(eagle_worker, "clear_cache_pool", None)

        if callable(orig_target_extend):

            def _wrapped_target_extend(batch: Any, *args: Any, **kwargs: Any) -> Any:
                controller.on_target_extend(batch)
                return orig_target_extend(batch, *args, **kwargs)

            eagle_worker.forward_target_extend = _wrapped_target_extend

        def _wrapped_draft(batch: Any) -> Any:
            return controller.intercept_draft(orig_draft, batch)

        def _wrapped_verify(batch: Any, spec_info: Any) -> Any:
            return controller.intercept_verify(orig_verify, batch, spec_info)

        eagle_worker.draft = _wrapped_draft
        eagle_worker.verify = _wrapped_verify

        if callable(orig_draft_extend_after_decode):

            def _wrapped_draft_extend_after_decode(batch: Any) -> Any:
                return controller.intercept_draft_extend_after_decode(
                    orig_draft_extend_after_decode, batch
                )

            eagle_worker.forward_draft_extend_after_decode = _wrapped_draft_extend_after_decode

        if callable(orig_clear_cache_pool):

            def _wrapped_clear_cache_pool(*args: Any, **kwargs: Any) -> Any:
                controller.dump_stats_if_configured()
                controller.reset_state()
                return orig_clear_cache_pool(*args, **kwargs)

            eagle_worker.clear_cache_pool = _wrapped_clear_cache_pool

        eagle_worker.llr_controller = controller
        eagle_worker.llr_adapter = controller.adapter
        _ACTIVE_CONTROLLERS.append(controller)

        def _uninstall_v1() -> None:
            if orig_target_extend is not None:
                eagle_worker.forward_target_extend = orig_target_extend
            eagle_worker.draft = orig_draft
            eagle_worker.verify = orig_verify
            if orig_draft_extend_after_decode is not None:
                eagle_worker.forward_draft_extend_after_decode = orig_draft_extend_after_decode
            if orig_clear_cache_pool is not None:
                eagle_worker.clear_cache_pool = orig_clear_cache_pool
            for attr in ("llr_controller", "llr_adapter"):
                if hasattr(eagle_worker, attr):
                    delattr(eagle_worker, attr)
            if controller in _ACTIVE_CONTROLLERS:
                _ACTIVE_CONTROLLERS.remove(controller)

        return SGLangLLRHookResult(
            adapter=controller.adapter,
            attached_target=eagle_worker,
            uninstall=_uninstall_v1,
            controller=controller,
        )

    # Backwards-compatible lightweight duck-typed worker hook (`draft_tree`).
    adapter = SGLangLLRAdapter(
        config=config or LLRConfig.recommended(temperature=0.0),
        corpus_index=corpus_index,
    )
    orig_draft_tree = getattr(eagle_worker, "draft_tree", None)

    def _wrapped_draft_tree(
        rid: str,
        root_token: int,
        device: torch.device | str = "cpu",
        *args: Any,
        **kwargs: Any,
    ) -> dict[str, Any]:
        bypass, _ = adapter.core.should_bypass_neural_draft(rid, int(root_token))
        eagle_tree: DraftTree | None = None
        if not bypass and callable(orig_draft_tree):
            raw = orig_draft_tree(rid, root_token, device=device, *args, **kwargs)
            if isinstance(raw, DraftTree):
                eagle_tree = raw
            elif isinstance(raw, dict) and isinstance(raw.get("tree"), DraftTree):
                eagle_tree = raw["tree"]
        return adapter.prepare_verify_tree(rid, int(root_token), eagle_tree=eagle_tree, device=device)

    setattr(eagle_worker, "llr_adapter", adapter)
    if orig_draft_tree is not None:
        setattr(eagle_worker, "draft_tree", _wrapped_draft_tree)

    def _uninstall_lite() -> None:
        if orig_draft_tree is not None:
            setattr(eagle_worker, "draft_tree", orig_draft_tree)
        if hasattr(eagle_worker, "llr_adapter"):
            delattr(eagle_worker, "llr_adapter")

    return SGLangLLRHookResult(
        adapter=adapter,
        attached_target=eagle_worker,
        uninstall=_uninstall_lite,
        controller=None,
    )


def _patch_worker_cls_init(cls: type[Any]) -> None:
    if getattr(cls, "_llr_hooked", False):
        return
    orig_init = cls.__init__

    def _llr_init(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        if os.environ.get("SGLANG_LLR_ENABLE", "0").strip().lower() in ("1", "true", "yes", "on"):
            fast_path = os.environ.get("SGLANG_LLR_FAST_PATH", "1").strip().lower() not in (
                "0", "false", "no", "off",
            )
            graft = os.environ.get("SGLANG_LLR_GRAFT", "1").strip().lower() not in (
                "0", "false", "no", "off",
            )
            max_fp_depth = int(os.environ.get("SGLANG_LLR_MAX_FP_DEPTH", "24") or "24")
            install_sglang_llr_hook(
                self,
                enable_fast_path_skip=fast_path,
                enable_graft=graft,
                max_fastpath_depth=max_fp_depth,
            )

    cls.__init__ = _llr_init  # type: ignore[method-assign]
    setattr(cls, "_llr_hooked", True)


def install_sglang_llr_class_hooks() -> bool:
    """Idempotently hook SGLang's ``EAGLEWorkerV2`` (``0.5.10+`` / ``0.5.23+``) and legacy ``EAGLEWorker``."""
    global _CLASS_HOOK_INSTALLED
    if _CLASS_HOOK_INSTALLED:
        return True
    patched: list[str] = []
    try:
        from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2

        _patch_worker_cls_init(EAGLEWorkerV2)
        patched.append("EAGLEWorkerV2")
    except Exception:
        pass
    try:
        from sglang.srt.speculative.eagle_worker import EAGLEWorker

        _patch_worker_cls_init(EAGLEWorker)
        patched.append("EAGLEWorker")
    except Exception:
        pass
    if patched:
        _CLASS_HOOK_INSTALLED = True
        msg = f"[llr-sglang] Installed zero-patch LLR 2D-Tree class hooks on: {', '.join(patched)}."
        logger.info(msg)
        print(msg, flush=True)
        return True
    return False


def enable_sglang_llr_runtime(
    *,
    corpus_path: str | pathlib.Path | None = None,
    enable_fast_path: bool = True,
    enable_graft: bool = True,
    max_fastpath_depth: int = 24,
    tenant_isolation: bool = False,
) -> str:
    """Enable zero-patch SGLang 2D-Tree LLR for BOTH in-process and spawned SGLang workers."""
    os.environ["SGLANG_LLR_ENABLE"] = "1"
    os.environ["SGLANG_LLR_FAST_PATH"] = "1" if enable_fast_path else "0"
    os.environ["SGLANG_LLR_GRAFT"] = "1" if enable_graft else "0"
    os.environ["SGLANG_LLR_MAX_FP_DEPTH"] = str(int(max_fastpath_depth))
    os.environ["SGLANG_LLR_TENANT_ISOLATION"] = "1" if tenant_isolation else "0"
    if corpus_path:
        os.environ["SGLANG_LLR_CORPUS_PATH"] = str(corpus_path)

    autoload_dir = str(pathlib.Path(__file__).resolve().parent / "_sglang_autoload")
    cur_pp = os.environ.get("PYTHONPATH", "")
    parts = [p for p in cur_pp.split(os.pathsep) if p]
    if autoload_dir not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([autoload_dir, *parts])

    install_sglang_llr_class_hooks()
    return autoload_dir


def get_active_sglang_llr_stats() -> list[dict[str, int]]:
    """Return telemetry counters for all active LLR controllers in this worker process."""
    return [c.get_stats() for c in _ACTIVE_CONTROLLERS]
