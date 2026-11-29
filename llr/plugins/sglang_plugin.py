"""Zero-Patch Production SGLang 2D-Tree LLR Plugin (EAGLEWorker / FlashInfer / Triton).

Attaches LLR (Lossless Logit Regrafting) directly onto unmodified SGLang's native
2D EAGLE-3 Tree Attention engine (``sglang.srt.speculative.eagle_worker.EAGLEWorker``)
with ZERO source patches to SGLang:

1. **Zero-Draft 2D Suffix Fast-Path Bypass**:
   Intercepts ``EAGLEWorker.draft()``. When all active greedy requests match
   Tier-1 (prompt/output history) or Tier-2 (persistent repo/corpus) suffix
   chains, skips EAGLE-3's entire multi-step draft forward pass (0 ms drafting!)
   and constructs a deep 2D LLR verification tree (depth up to 24-32 within
   SGLang's fixed CUDA-graphed width ``D = speculative_num_draft_tokens``,
   e.g. ``D = 32`` or ``48``) directly in SGLang's native ``EagleVerifyInput``
   format (``draft_token``, ``custom_mask``, ``positions``, ``retrive_index``,
   ``retrive_next_token``, ``retrive_next_sibling``).

2. **2D Multi-Source Tree Grafting Alongside EAGLE-3**:
   On non-Fast-Path steps (novel reasoning, code generation, edit boundaries)
   and mixed batches, runs EAGLE-3's CUDA-graphed 2D tree and grafts LLR's
   3-Way Counterfactual Edit Spines (``Del`` / ``Sub`` / ``Ins``), Mid-Chain
   Suffix/Corpus Re-Anchors, and Online 3-Gram Target Bank branches into the
   lowest-priority fringe leaves (keeping EAGLE-3's high-value core tree intact
   with zero slot-fight loss, and leaving pure novel steps 100% untouched).

3. **Zero-Extra-Pass Rejected-Logit Harvesting**:
   Reads target-model argmax predictions directly from SGLang's existing
   ``EagleVerifyInput.verify()`` logits (zero extra target forward pass!) to
   populate the online 3-gram Target Transition Bank and extract counterfactual
   edit spines for the very next decode step.

4. **Deep-Accept-Safe EAGLE-3 KV Sync**:
   Wraps ``EAGLEWorker.forward_draft_extend_after_decode()`` so whenever an LLR
   2D Fast-Path or Mid-Chain tree accepts more tokens than ``speculative_num_steps``
   in a single verification step, EAGLE-3's draft KV cache extends eagerly over
   all accepted tokens and seamlessly resumes full CUDA-graphed extend afterwards.

5. **100% Mathematical Losslessness**:
   Never alters SGLang's ``verify_tree_greedy`` or ``tree_speculative_sampling``
   acceptance criteria or target logits; every proposed node is strictly
   ``H_t``-measurable.

Also preserves 100% backwards compatibility with lightweight duck-typed workers
exposing ``draft_tree(rid, root_token, device=...)``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import os
import pathlib
from typing import Any, Callable

import numpy as np
import torch

from ..config import LLRConfig, SamplingConfig
from ..serving import SGLangLLRAdapter
from ..suffix_bank import CorpusSuffixIndex
from ..tree import DraftTree

logger = logging.getLogger("llr.plugins.sglang")

# Active controllers registered on live EAGLEWorker instances in this process.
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

    Returns ``(tokens, depths, next_token, next_sibling, anc_mask, max_depth)``:
      - ``tokens``: ``int64[D]`` candidate token IDs (node 0 is root ``verified_id``).
      - ``depths``: ``int64[D]`` depth from root (0 at root; 0 for unlinked pad nodes).
      - ``next_token``: ``int64[D]`` first-child index (``-1`` if leaf or pad).
      - ``next_sibling``: ``int64[D]`` next-sibling index (``-1`` if last child or pad).
      - ``anc_mask``: ``bool[D, D]`` tree ancestor attention matrix (``anc[r, c]`` iff
        ``c`` is on the root-to-``r`` path, inclusive).
      - ``max_depth``: maximum node depth among active nodes (``>= 0``).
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

    # Root (node 0)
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

    # Unlinked padding nodes attend cleanly to root + self (finite attention, never visited by verify).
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
    """Reconstruct a BFS-ordered ``DraftTree`` from one SGLang tree row.

    BFS order guarantees that every node's parent index is strictly smaller
    than its own index and prioritizes shallower / higher-probability EAGLE-3
    core nodes whenever ``max_nodes`` trims fringe leaves.
    """
    D = len(tokens_row)
    if D == 0:
        return DraftTree(0)
    cap = D if max_nodes is None else max(1, min(int(max_nodes), D))

    root_tok = int(tokens_row[0])
    tree = DraftTree(root_tok)

    # Queue holds (orig_sglang_idx, new_tree_idx)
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
    pad_token_id: int = 0,
) -> dict[str, Any]:
    """Pack a batch of ``DraftTree`` objects into SGLang ``EagleVerifyInput`` tensors.

    ``mask_mode`` mirrors ``sglang.srt.speculative.eagle_utils.TreeMaskMode``:
      - ``0`` (``FULL_MASK``): concatenated ``(D, L_i + D)`` bool rows (prefix ``True`` + ``anc_i``).
      - ``1`` (``QLEN_ONLY``): flattened ``(bs, D, D)`` bool tensor.
      - ``2`` (``QLEN_ONLY_BITPACKING``): bitpacked ``(bs * D,)`` uint8/uint16/uint32.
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
    retrive_index = torch.from_numpy(ret_idx_arr).to(dev, non_blocking=True)
    retrive_next_token = torch.from_numpy(nt_arr).to(dev, non_blocking=True)
    retrive_next_sibling = torch.from_numpy(ns_arr).to(dev, non_blocking=True)
    anc_gpu = torch.from_numpy(anc_arr).to(dev, non_blocking=True)

    seq_lens_sum = int(sum(int(x) for x in seq_lens_cpu))
    if mask_mode == 1:
        custom_mask = anc_gpu.reshape(-1)
    elif mask_mode == 2:
        # Bitpack each row of D bits (LSB = col 0)
        if D <= 8:
            pdtype = torch.uint8
        elif D <= 16:
            pdtype = torch.uint16
        else:
            pdtype = torch.uint32
        shifts = torch.arange(D, dtype=torch.int64, device=dev)
        packed = (anc_gpu.to(torch.int64) << shifts).sum(dim=-1).to(pdtype)
        custom_mask = packed.reshape(-1)
    else:
        # TreeMaskMode.FULL_MASK: sum_i D * (L_i + D)
        total_mask_elems = seq_lens_sum * D + bs * D * D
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
        "retrive_index": retrive_index,
        "retrive_next_token": retrive_next_token,
        "retrive_next_sibling": retrive_next_sibling,
        "max_depth": max_depth,
        "seq_lens_sum": seq_lens_sum,
    }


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
    """Walk ``tree`` from root along ``accepted_tokens`` (excluding bonus).

    ``accepted_tokens`` has length ``accept_length + 1`` where ``accepted_tokens[0]``
    is the root token (matched at node 0) and ``accepted_tokens[1:]`` are the
    accepted draft tokens. Returns ``(accepted_node_indices, last_accepted_idx)``.
    """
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
# Production SGLang EAGLEWorker 2D-Tree LLR Controller
# ==============================================================================


class SGLang2DTreeLLRController:
    """Stateful 2D-Tree LLR orchestrator attached to an SGLang ``EAGLEWorker``."""

    def __init__(
        self,
        worker: Any,
        *,
        config: LLRConfig | None = None,
        corpus_index: CorpusSuffixIndex | None = None,
        corpus_path: str | pathlib.Path | None = None,
        enable_fast_path_skip: bool = True,
        enable_graft: bool = True,
        max_fastpath_depth: int = 24,
        graft_reserve_ratio: float = 0.25,
        tenant_isolation: bool = False,
    ) -> None:
        self.worker = worker
        self.draft_token_num: int = int(
            getattr(worker, "speculative_num_draft_tokens", 0)
            or getattr(getattr(worker, "server_args", None), "speculative_num_draft_tokens", 32)
            or 32
        )
        self.base_spec_steps: int = int(
            getattr(worker, "speculative_num_steps", 0)
            or getattr(getattr(worker, "server_args", None), "speculative_num_steps", 5)
            or 5
        )
        self.topk: int = int(getattr(worker, "topk", 4) or 4)
        self.enable_fast_path_skip = bool(enable_fast_path_skip)
        self.enable_graft = bool(enable_graft)
        self.max_fastpath_depth = max(
            self.base_spec_steps,
            min(int(max_fastpath_depth), max(1, self.draft_token_num - 1)),
        )
        self.graft_reserve = max(4, min(16, int(round(self.draft_token_num * graft_reserve_ratio))))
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
        for k in self.stats:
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
            import json

            p = pathlib.Path(stats_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(self.get_stats(), indent=2), encoding="utf-8")
        except Exception:
            pass

    def _ensure_req_registered(self, req: Any) -> str:
        rid = str(getattr(req, "rid", id(req)))
        if rid not in self._registered_rids:
            prompt_ids = list(getattr(req, "origin_input_ids", None) or [])
            # If request already has output tokens (except current root verified_id), sync them.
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

    def _has_high_signal_graft_candidate(self, rid: str, root_tok: int) -> bool:
        ctx = self.proposer._requests.get(rid)
        if ctx is None:
            return False
        if ctx.pending_spine is not None and len(ctx.pending_spine.tokens) >= 2:
            return True
        props = ctx.suffix_idx.query(
            int(root_tok),
            min_match_len=2,
            max_continuation=self.max_fastpath_depth,
            max_branches=2,
        )
        if props and len(props[0].tokens) >= 2:
            return True
        prev1 = ctx.committed_tokens[-1] if ctx.committed_tokens else None
        prev2 = ctx.committed_tokens[-2] if len(ctx.committed_tokens) >= 2 else None
        bchains = ctx.target_bank.roll_chains(prev2, prev1, int(root_tok), max_depth=4, max_branches=1)
        return bool(bchains and len(bchains[0]) >= 2)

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
        """Graft LLR counterfactual spines, suffix & 3-gram bank onto EAGLE-3's 2D tree.

        Returns ``(tree, modified)``. Keeps EAGLE-3's full tree untouched when LLR
        has no new high-signal nodes to add.
        """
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
                # Re-fill any remaining slots from EAGLE-3's full tree leaves!
                full_eagle = sglang_arrays_to_draft_tree(
                    tokens_row, next_tok_row, next_sib_row, max_nodes=D
                )
                self._refill_from_eagle(tree, full_eagle, D)
            return tree, True

        # No root signal: check if Mid-Chain Suffix / Corpus / Bank can extend
        # EAGLE-3's deepest predicted leaves (depth >= 2) into a few fringe slots!
        full_eagle = sglang_arrays_to_draft_tree(
            tokens_row, next_tok_row, next_sib_row, max_nodes=D
        )
        # Quick probe on EAGLE-3's primary greedy leaf path (follows first-child from root)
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
                # Walk trimmed primary path to attach mid-chain suffix continuation!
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

    def intercept_draft(self, orig_draft: Callable[[Any], Any], batch: Any) -> Any:
        self.stats["draft_steps"] += 1
        self._pending_trees.clear()
        self._pending_rids.clear()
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
            return orig_draft(batch)

        spec_info_in = getattr(batch, "spec_info", None)
        verified_id_t = getattr(spec_info_in, "verified_id", None)
        if verified_id_t is None or verified_id_t.numel() != len(reqs):
            self.stats["passthrough_steps"] += 1
            self._pending_verify_passthrough = True
            return orig_draft(batch)

        rids = [self._ensure_req_registered(req) for req in reqs]
        root_toks = [int(t) for t in verified_id_t.detach().cpu().tolist()]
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
                    verified_id_t.to(torch.int64)
                )

            trees = [self._build_fastpath_tree(rid, rtok) for rid, rtok in zip(rids, root_toks)]
            seq_lens_cpu_t = getattr(batch, "seq_lens_cpu", None)
            if seq_lens_cpu_t is None:
                seq_lens_cpu_t = batch.seq_lens.detach().cpu()
            seq_lens_list = [int(x) for x in seq_lens_cpu_t.tolist()]
            dev = batch.seq_lens.device

            packed = build_sglang_verify_tensors(
                trees, seq_lens_list, D, dev, mask_mode=0
            )
            eff_spec_steps = max(self.base_spec_steps, int(packed["max_depth"]))

            # Construct native SGLang EagleVerifyInput (or duck-typed equivalent in tests)
            verify_input = self._make_eagle_verify_input(
                draft_token=packed["draft_token"],
                custom_mask=packed["custom_mask"],
                positions=packed["positions"],
                retrive_index=packed["retrive_index"],
                retrive_next_token=packed["retrive_next_token"],
                retrive_next_sibling=packed["retrive_next_sibling"],
                spec_steps=eff_spec_steps,
                seq_lens_sum=int(packed["seq_lens_sum"]),
                seq_lens_cpu=seq_lens_cpu_t,
            )

            self._pending_rids = rids
            self._pending_trees = {rid: tr for rid, tr in zip(rids, trees)}
            self._last_verify_spec_steps = eff_spec_steps
            self.stats["fast_path_full_skips"] += 1
            self.stats["fast_path_reqs"] += bs
            return verify_input

        # ------------------------------------------------------------------
        # PHASE 2: Run Native CUDA-Graphed SGLang EAGLE-3, then 2D Graft!
        # ------------------------------------------------------------------
        verify_input = orig_draft(batch)
        if verify_input is None or not hasattr(verify_input, "draft_token"):
            self._pending_verify_passthrough = True
            return verify_input

        cand_cpu = verify_input.draft_token.detach().reshape(bs, D).cpu().tolist()
        nt_cpu = verify_input.retrive_next_token.detach().cpu().tolist()
        ns_cpu = verify_input.retrive_next_sibling.detach().cpu().tolist()

        any_modified = False
        trees: list[DraftTree] = []
        fp_cnt = 0
        graft_cnt = 0
        for i, (rid, rtok) in enumerate(zip(rids, root_toks)):
            if bypass_flags[i]:
                trees.append(self._build_fastpath_tree(rid, rtok))
                any_modified = True
                fp_cnt += 1
            elif self.enable_graft:
                tr, mod = self._graft_onto_eagle_tree(rid, rtok, cand_cpu[i], nt_cpu[i], ns_cpu[i])
                trees.append(tr)
                if mod:
                    any_modified = True
                    graft_cnt += 1
            else:
                trees.append(sglang_arrays_to_draft_tree(cand_cpu[i], nt_cpu[i], ns_cpu[i], max_nodes=D))

        self._pending_rids = rids
        self._pending_trees = {rid: tr for rid, tr in zip(rids, trees)}

        if not any_modified:
            self.stats["passthrough_steps"] += 1
            return verify_input

        seq_lens_cpu_t = getattr(verify_input, "seq_lens_cpu", None)
        if seq_lens_cpu_t is None:
            seq_lens_cpu_t = getattr(batch, "seq_lens_cpu", None)
        if seq_lens_cpu_t is None:
            seq_lens_cpu_t = batch.seq_lens.detach().cpu()
        seq_lens_list = [int(x) for x in seq_lens_cpu_t.tolist()]
        seq_lens_sum = int(sum(seq_lens_list))
        mask_mode = _infer_mask_mode(verify_input.custom_mask, bs, D, seq_lens_sum)

        packed = build_sglang_verify_tensors(
            trees,
            seq_lens_list,
            D,
            verify_input.draft_token.device,
            mask_mode=mask_mode,
        )
        eff_spec_steps = max(self.base_spec_steps, int(packed["max_depth"]))

        verify_input.draft_token = packed["draft_token"]
        verify_input.custom_mask = packed["custom_mask"]
        verify_input.positions = packed["positions"]
        verify_input.retrive_index = packed["retrive_index"]
        verify_input.retrive_next_token = packed["retrive_next_token"]
        verify_input.retrive_next_sibling = packed["retrive_next_sibling"]
        verify_input.spec_steps = eff_spec_steps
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
        retrive_index: torch.Tensor,
        retrive_next_token: torch.Tensor,
        retrive_next_sibling: torch.Tensor,
        spec_steps: int,
        seq_lens_sum: int,
        seq_lens_cpu: torch.Tensor,
    ) -> Any:
        try:
            from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
            from sglang.srt.speculative.eagle_info import EagleVerifyInput

            return EagleVerifyInput(
                draft_token=draft_token,
                custom_mask=custom_mask,
                positions=positions,
                retrive_index=retrive_index,
                retrive_next_token=retrive_next_token,
                retrive_next_sibling=retrive_next_sibling,
                retrive_cum_len=None,
                spec_steps=spec_steps,
                topk=self.topk,
                draft_token_num=self.draft_token_num,
                capture_hidden_mode=CaptureHiddenMode.FULL,
                seq_lens_sum=seq_lens_sum,
                seq_lens_cpu=seq_lens_cpu,
            )
        except Exception:
            # Lightweight fallback container for CPU unit tests without SGLang installed
            from types import SimpleNamespace

            return SimpleNamespace(
                draft_token=draft_token,
                custom_mask=custom_mask,
                positions=positions,
                retrive_index=retrive_index,
                retrive_next_token=retrive_next_token,
                retrive_next_sibling=retrive_next_sibling,
                retrive_cum_len=None,
                spec_steps=spec_steps,
                topk=self.topk,
                draft_token_num=self.draft_token_num,
                seq_lens_sum=seq_lens_sum,
                seq_lens_cpu=seq_lens_cpu,
            )

    def intercept_verify(
        self,
        orig_verify: Callable[[Any, Any], Any],
        batch: Any,
        spec_info: Any,
    ) -> Any:
        if self._pending_verify_passthrough or not self._pending_trees:
            return orig_verify(batch, spec_info)

        # Wrap spec_info.verify JUST for this step so we can harvest full target-model
        # argmax predictions BEFORE EAGLEWorker.verify slices logits_output.next_token_logits!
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

        # Extract EagleVerifyOutput (2nd item in 4-tuple returned by EAGLEWorker.verify)
        verify_output = out[1] if isinstance(out, tuple) and len(out) >= 2 else out
        accept_lens = list(getattr(verify_output, "accept_length_per_req_cpu", None) or [])
        verified_id_t = getattr(verify_output, "verified_id", None)
        reqs = getattr(batch, "reqs", None) or []

        if verified_id_t is not None and len(accept_lens) == bs and len(reqs) == bs:
            all_verified = [int(x) for x in verified_id_t.detach().cpu().tolist()]
            cursor = 0
            for i, (rid, acc_len, req) in enumerate(zip(self._pending_rids, accept_lens, reqs)):
                n_emitted = int(acc_len) + 1  # draft accepted + 1 bonus token
                emitted = all_verified[cursor : cursor + n_emitted]
                cursor += n_emitted
                tree = self._pending_trees.get(rid)
                if tree is None or not emitted:
                    continue

                root_tok = int(tree.nodes[0].token_id)
                bonus_tok = int(emitted[-1])
                # Accepted path tokens are [root_tok] + accepted_draft_tokens (= emitted[:-1])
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
                    self.proposer.finish_request(
                        rid, share_output_to_corpus=not self.tenant_isolation
                    )
                    self._registered_rids.discard(rid)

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
        spec_info = getattr(batch, "spec_info", None)
        acc_list = getattr(spec_info, "accept_length_cpu", None) or []
        max_acc = max((int(x) for x in acc_list), default=0)
        orig_steps = int(getattr(self.worker, "speculative_num_steps", self.base_spec_steps))

        if max_acc <= orig_steps:
            return orig_extend(batch)

        # Deep-accept safety: EAGLE-3's draft_extend CUDA graph was captured for
        # `orig_steps + 1` tokens per req; temporarily switch to eager draft_extend
        # with `speculative_num_steps = max_acc` for this single step!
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
    """Attach LLR non-invasively onto a live SGLang ``EAGLEWorker`` (or duck-typed worker).

    - When ``eagle_worker`` is a production SGLang ``EAGLEWorker`` (exposes ``draft``
      and ``verify``), installs the full ``SGLang2DTreeLLRController`` wrapping
      ``forward_target_extend``, ``draft``, ``verify``, and
      ``forward_draft_extend_after_decode``.
    - When ``eagle_worker`` is a lightweight mock/duck-typed worker exposing only
      ``draft_tree``, preserves full backwards-compatible wrapping.
    """
    if tenant_isolation is None:
        tenant_isolation = os.environ.get("SGLANG_LLR_TENANT_ISOLATION", "0").strip().lower() in (
            "1", "true", "yes", "on",
        )

    is_full_eagle_worker = callable(getattr(eagle_worker, "draft", None)) and callable(
        getattr(eagle_worker, "verify", None)
    )

    if is_full_eagle_worker:
        controller = SGLang2DTreeLLRController(
            eagle_worker,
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

        def _uninstall_full() -> None:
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

        logger.info(
            "Attached SGLang2DTreeLLRController to %s (D=%d, base_steps=%d, max_fp_depth=%d, "
            "fast_path=%s, graft=%s, corpus_seqs=%d, 100%% lossless).",
            type(eagle_worker).__name__,
            controller.draft_token_num,
            controller.base_spec_steps,
            controller.max_fastpath_depth,
            controller.enable_fast_path_skip,
            controller.enable_graft,
            controller.proposer.corpus_index.num_sequences,
        )
        return SGLangLLRHookResult(
            adapter=controller.adapter,
            attached_target=eagle_worker,
            uninstall=_uninstall_full,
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


def install_sglang_llr_class_hooks() -> bool:
    """Idempotently hook ``sglang.srt.speculative.eagle_worker.EAGLEWorker.__init__``.

    When ``SGLANG_LLR_ENABLE=1`` is set, every ``EAGLEWorker`` instantiated in
    this process (including SGLang's spawned Scheduler / TP worker subprocesses)
    automatically receives LLR 2D-Tree acceleration with zero SGLang patches.
    """
    global _CLASS_HOOK_INSTALLED
    if _CLASS_HOOK_INSTALLED:
        return True
    try:
        from sglang.srt.speculative.eagle_worker import EAGLEWorker
    except Exception:
        return False

    orig_init = EAGLEWorker.__init__

    def _llr_eagle_worker_init(self: Any, *args: Any, **kwargs: Any) -> None:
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

    EAGLEWorker.__init__ = _llr_eagle_worker_init  # type: ignore[method-assign]
    _CLASS_HOOK_INSTALLED = True
    logger.info("Installed zero-patch LLR 2D-Tree class hook on SGLang EAGLEWorker.")
    return True


def enable_sglang_llr_runtime(
    *,
    corpus_path: str | pathlib.Path | None = None,
    enable_fast_path: bool = True,
    enable_graft: bool = True,
    max_fastpath_depth: int = 24,
    tenant_isolation: bool = False,
) -> str:
    """Enable zero-patch SGLang 2D-Tree LLR for BOTH in-process and spawned SGLang workers.

    Call this BEFORE constructing ``sglang.Engine(...)`` or launching ``sglang.launch_server``.
    Returns the autoload shim directory prepended to ``PYTHONPATH``.
    """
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
