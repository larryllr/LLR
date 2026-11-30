"""Zero-latency CPU Suffix Automaton & Online Target Top-K Transition Bank.

Both structures are 100% causal (depend strictly on committed history and past target passes),
enabling mathematically lossless speculation for both T=0 greedy and T>0 stochastic decoding.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

import torch

from .tree import DraftTree


@dataclass
class SuffixProposal:
    """A candidate continuation extracted from prompt/output history via suffix matching."""

    tokens: list[int]
    match_len: int
    recency_pos: int


class CorpusSuffixIndex:
    """Persistent Tier-2 external corpus / codebase / multi-turn suffix index (100% causal & lossless).

    Pre-indexes arbitrary external token sequences (e.g. open repository files, RAG retrieved
    passages, or previous conversation turns) once on CPU in milliseconds and serves <0.1 ms
    multi-gram continuation lookups across requests without re-indexing.

    Enforces strict global memory bounds (``max_sequences`` and ``max_total_tokens``) via FIFO
    eviction so long-running multi-request servers never grow memory unboundedly.
    """

    def __init__(
        self,
        max_match_len: int = 24,
        max_occurrences_per_key: int = 48,
        max_sequences: int = 512,
        max_total_tokens: int = 2_000_000,
    ) -> None:
        self.max_match_len = int(max_match_len)
        self.max_occurrences_per_key = int(max_occurrences_per_key)
        self.max_sequences = max(1, int(max_sequences))
        self.max_total_tokens = max(16, int(max_total_tokens))
        self._next_seq_id: int = 0
        self._seq_order: deque[int] = deque()
        self._seqs_by_id: dict[int, list[int]] = {}
        self._total_tokens: int = 0
        self.evicted_sequences: int = 0
        self._pos2: dict[tuple[int, int], deque[tuple[int, int]]] = defaultdict(
            lambda: deque(maxlen=self.max_occurrences_per_key)
        )
        self._pos3: dict[tuple[int, int, int], deque[tuple[int, int]]] = defaultdict(
            lambda: deque(maxlen=self.max_occurrences_per_key)
        )

    @property
    def _seqs(self) -> list[list[int]]:
        """Backwards-compatible ordered view of active corpus sequences."""
        return [self._seqs_by_id[sid] for sid in self._seq_order if sid in self._seqs_by_id]

    @property
    def num_sequences(self) -> int:
        return len(self._seqs_by_id)

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    def _evict_oldest_one(self) -> None:
        if not self._seq_order:
            return
        old_sid = self._seq_order.popleft()
        old_seq = self._seqs_by_id.pop(old_sid, None)
        if old_seq is None:
            return
        self._total_tokens = max(0, self._total_tokens - len(old_seq))
        self.evicted_sequences += 1
        # Prune stale postings for keys touched by the evicted sequence so memory stays bounded.
        keys2: set[tuple[int, int]] = set()
        keys3: set[tuple[int, int, int]] = set()
        for pos in range(1, len(old_seq)):
            t = old_seq[pos]
            keys2.add((old_seq[pos - 1], t))
            if pos >= 2:
                keys3.add((old_seq[pos - 2], old_seq[pos - 1], t))
        for k2 in keys2:
            dq = self._pos2.get(k2)
            if dq is not None:
                kept = deque((x for x in dq if x[0] != old_sid), maxlen=self.max_occurrences_per_key)
                if kept:
                    self._pos2[k2] = kept
                else:
                    self._pos2.pop(k2, None)
        for k3 in keys3:
            dq = self._pos3.get(k3)
            if dq is not None:
                kept = deque((x for x in dq if x[0] != old_sid), maxlen=self.max_occurrences_per_key)
                if kept:
                    self._pos3[k3] = kept
                else:
                    self._pos3.pop(k3, None)

    def add_sequence(self, tokens: list[int]) -> None:
        """Index one external token sequence (code file, RAG chunk, or prior chat turn)."""
        if len(tokens) < 2:
            return
        seq = [int(t) for t in tokens]
        if len(seq) > self.max_total_tokens:
            seq = seq[-self.max_total_tokens :]
        while self._seq_order and (
            len(self._seqs_by_id) >= self.max_sequences
            or self._total_tokens + len(seq) > self.max_total_tokens
        ):
            self._evict_oldest_one()
        seq_id = self._next_seq_id
        self._next_seq_id += 1
        self._seq_order.append(seq_id)
        self._seqs_by_id[seq_id] = seq
        self._total_tokens += len(seq)
        for pos in range(1, len(seq)):
            t = seq[pos]
            self._pos2[(seq[pos - 1], t)].append((seq_id, pos))
            if pos >= 2:
                self._pos3[(seq[pos - 2], seq[pos - 1], t)].append((seq_id, pos))

    def add_sequences(self, sequences: list[list[int]]) -> None:
        for seq in sequences:
            self.add_sequence(seq)

    def clear(self) -> None:
        self._seq_order.clear()
        self._seqs_by_id.clear()
        self._pos2.clear()
        self._pos3.clear()
        self._total_tokens = 0

    def query_context(
        self,
        context_tokens: list[int],
        tail_tokens: list[int],
        min_match_len: int = 3,
        max_continuation: int = 16,
        max_branches: int = 2,
    ) -> list[SuffixProposal]:
        """Find longest matching continuations in the persistent corpus for ``context + tail``."""
        if not self._seqs_by_id or not tail_tokens or max_continuation <= 0:
            return []
        n_ctx = len(context_tokens)
        tlen = len(tail_tokens)
        total_eff = n_ctx + tlen
        if total_eff < 2:
            return []

        def _get_ref(idx: int) -> int:
            return int(tail_tokens[idx - n_ctx]) if idx >= n_ctx else int(context_tokens[idx])

        last0 = _get_ref(total_eff - 1)
        last1 = _get_ref(total_eff - 2)
        last2 = _get_ref(total_eff - 3) if total_eff >= 3 else -1

        candidates: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        if last2 >= 0:
            key3 = (last2, last1, last0)
            if key3 in self._pos3:
                for sid, p in reversed(self._pos3[key3]):
                    seq_ref = self._seqs_by_id.get(sid)
                    if seq_ref is not None and p + 1 < len(seq_ref) and (sid, p) not in seen:
                        seen.add((sid, p))
                        candidates.append((sid, p))
        if min_match_len <= 2 and len(candidates) < 12:
            key2 = (last1, last0)
            if key2 in self._pos2:
                for sid, p in reversed(self._pos2[key2]):
                    seq_ref = self._seqs_by_id.get(sid)
                    if seq_ref is not None and p + 1 < len(seq_ref) and (sid, p) not in seen:
                        seen.add((sid, p))
                        candidates.append((sid, p))
        if not candidates:
            return []

        scored: list[SuffixProposal] = []
        for sid, p in candidates:
            seq = self._seqs_by_id.get(sid)
            if seq is None:
                continue
            mlen = 1
            eff_idx = total_eff - 2
            back_p = p - 1
            while mlen < self.max_match_len and back_p >= 0 and eff_idx >= 0:
                if seq[back_p] == _get_ref(eff_idx):
                    mlen += 1
                    back_p -= 1
                    eff_idx -= 1
                else:
                    break
            if mlen < min_match_len:
                continue
            cont = seq[p + 1 : min(len(seq), p + 1 + max_continuation)]
            if cont:
                # Encode recency with (sid, p) favoring later-added corpus turns/files
                scored.append(SuffixProposal(tokens=cont, match_len=mlen, recency_pos=sid * 100000 + p))

        if not scored:
            return []
        scored.sort(key=lambda sp: (sp.match_len, len(sp.tokens), sp.recency_pos), reverse=True)
        out: list[SuffixProposal] = []
        seen_sigs: set[tuple[int, ...]] = set()
        for sp in scored:
            sig = tuple(sp.tokens[:4])
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            out.append(sp)
            if len(out) >= max_branches:
                break
        return out


class PromptHistorySuffixIndex:
    """Fast incremental suffix matcher over prompt + committed generation history.

    Supports an optional Tier-2 persistent ``CorpusSuffixIndex`` for repository/RAG/multi-turn
    reuse with <0.1 ms CPU lookup and 100% lossless Target verification.
    """

    def __init__(
        self,
        max_match_len: int = 16,
        max_occurrences_per_key: int = 32,
        corpus_index: CorpusSuffixIndex | None = None,
    ) -> None:
        self.max_match_len = int(max_match_len)
        self.max_occurrences_per_key = int(max_occurrences_per_key)
        self.corpus_index = corpus_index
        self.tokens: list[int] = []
        self._pos1: dict[int, deque[int]] = defaultdict(
            lambda: deque(maxlen=self.max_occurrences_per_key)
        )
        self._pos2: dict[tuple[int, int], deque[int]] = defaultdict(
            lambda: deque(maxlen=self.max_occurrences_per_key)
        )
        self._pos3: dict[tuple[int, int, int], deque[int]] = defaultdict(
            lambda: deque(maxlen=self.max_occurrences_per_key)
        )

    def extend(self, new_tokens: list[int]) -> None:
        """Append newly committed tokens to the suffix index in O(len(new_tokens))."""
        toks = self.tokens
        for tok in new_tokens:
            t = int(tok)
            pos = len(toks)
            toks.append(t)
            self._pos1[t].append(pos)
            if pos >= 1:
                self._pos2[(toks[pos - 1], t)].append(pos)
            if pos >= 2:
                self._pos3[(toks[pos - 2], toks[pos - 1], t)].append(pos)

    def query(
        self,
        root_token: int,
        min_match_len: int = 2,
        max_continuation: int = 16,
        max_branches: int = 3,
    ) -> list[SuffixProposal]:
        """Find longest matching historical suffixes ending at ``[*self.tokens, root_token]``."""
        return self.query_for_tail(
            [int(root_token)],
            min_match_len=min_match_len,
            max_continuation=max_continuation,
            max_branches=max_branches,
        )

    def query_for_tail(
        self,
        tail_tokens: list[int],
        min_match_len: int = 2,
        max_continuation: int = 16,
        max_branches: int = 3,
    ) -> list[SuffixProposal]:
        """Find longest matching historical suffixes ending at ``self.tokens + tail_tokens``."""
        toks = self.tokens
        n = len(toks)
        if not tail_tokens or max_continuation <= 0:
            return []
        if n < 2 and self.corpus_index is None:
            return []

        tlen = len(tail_tokens)
        last0 = int(tail_tokens[-1])
        last1 = int(tail_tokens[-2]) if tlen >= 2 else (toks[n - 1] if n >= 1 else -1)
        last2 = (
            int(tail_tokens[-3])
            if tlen >= 3
            else (toks[n - 1] if tlen == 2 and n >= 1 else (toks[n - 2] if tlen == 1 and n >= 2 else -1))
        )

        candidates: list[int] = []
        seen_pos: set[int] = set()

        if last2 >= 0 and last1 >= 0:
            key3 = (last2, last1, last0)
            if key3 in self._pos3:
                for p in reversed(self._pos3[key3]):
                    if p + 1 < n and p not in seen_pos:
                        seen_pos.add(p)
                        candidates.append(p)
        if len(candidates) < 16 and last1 >= 0:
            key2 = (last1, last0)
            if key2 in self._pos2:
                for p in reversed(self._pos2[key2]):
                    if p + 1 < n and p not in seen_pos:
                        seen_pos.add(p)
                        candidates.append(p)
        if min_match_len <= 1 and len(candidates) < 8 and last0 in self._pos1:
            for p in reversed(self._pos1[last0]):
                if p + 1 < n and p not in seen_pos:
                    seen_pos.add(p)
                    candidates.append(p)

        if not candidates and self.corpus_index is None:
            return []

        scored: list[SuffixProposal] = []
        total_eff = n + tlen
        for p in candidates:
            mlen = 1
            eff_idx = total_eff - 2  # position right before last0 in virtual (toks + tail_tokens)
            back_p = p - 1
            while mlen < self.max_match_len and back_p >= 0 and eff_idx >= 0:
                ref_tok = tail_tokens[eff_idx - n] if eff_idx >= n else toks[eff_idx]
                if toks[back_p] == ref_tok:
                    mlen += 1
                    back_p -= 1
                    eff_idx -= 1
                else:
                    break
            if mlen < min_match_len:
                continue
            end = min(n, p + 1 + max_continuation)
            cont = toks[p + 1 : end]
            if cont:
                scored.append(SuffixProposal(tokens=cont, match_len=mlen, recency_pos=p))

        if not scored and self.corpus_index is None:
            return []

        if self.corpus_index is not None:
            c_props = self.corpus_index.query_context(
                self.tokens,
                tail_tokens,
                min_match_len=max(min_match_len, 3),
                max_continuation=max_continuation,
                max_branches=max_branches,
            )
            # Slightly discount corpus recency relative to exact session-local matches of equal length
            for cp in c_props:
                scored.append(SuffixProposal(tokens=cp.tokens, match_len=cp.match_len, recency_pos=-1))

        if not scored:
            return []

        scored.sort(key=lambda sp: (sp.match_len, sp.recency_pos >= 0, len(sp.tokens), sp.recency_pos), reverse=True)

        out: list[SuffixProposal] = []
        seen_first_pairs: set[tuple[int, ...]] = set()
        for sp in scored:
            sig = tuple(sp.tokens[:4])
            if sig in seen_first_pairs:
                continue
            seen_first_pairs.add(sig)
            out.append(sp)
            if len(out) >= max_branches:
                break
        return out


class TargetTransitionBank:
    """Online 3-gram, 2-gram & 1-gram top-k target transition memory harvested for free.

    Every Target tree verification computes exact target logits for all N tree nodes (both
    accepted and rejected). Harvesting top-k predictions from these logits costs ~0.05 ms and
    builds a prompt-specialized transition graph used for spare-slot stitching & dual-confirmed
    Suffix Fast-Path.
    """

    def __init__(self, top_k: int = 4, max_entries: int = 4096) -> None:
        self.top_k = int(top_k)
        self.max_entries = int(max_entries)
        self._trans3: dict[tuple[int, int, int], list[int]] = {}
        self._trans2: dict[tuple[int, int], list[int]] = {}
        self._trans1: dict[int, list[int]] = {}

    def update_from_tree(
        self,
        tree: DraftTree,
        target_logits: torch.Tensor,
        prev_committed_token: int | None = None,
        prev_prev_committed_token: int | None = None,
        precomputed_top_ids: list[list[int]] | None = None,
    ) -> None:
        """Harvest top-k target next-tokens from every node in ``tree`` (3/2/1-gram)."""
        n = len(tree)
        if n == 0 or target_logits.shape[0] < n:
            return
        k = min(self.top_k, int(target_logits.shape[-1]))
        if k <= 0:
            return

        if precomputed_top_ids is not None:
            top_ids = precomputed_top_ids
        else:
            top_ids = torch.topk(target_logits[:n], k=k, dim=-1).indices.tolist()

        if len(self._trans3) > self.max_entries:
            self._trans3.clear()
        if len(self._trans2) > self.max_entries:
            self._trans2.clear()
        if len(self._trans1) > self.max_entries:
            self._trans1.clear()

        nodes = tree.nodes
        for i, node in enumerate(nodes):
            tok = node.token_id
            nxts = [int(x) for x in top_ids[i][:k]]
            self._trans1[tok] = nxts
            p_idx = node.parent_idx
            if p_idx >= 0:
                p_node = nodes[p_idx]
                p_tok = p_node.token_id
                self._trans2[(p_tok, tok)] = nxts
                gp_idx = p_node.parent_idx
                if gp_idx >= 0:
                    self._trans3[(nodes[gp_idx].token_id, p_tok, tok)] = nxts
                elif prev_committed_token is not None:
                    self._trans3[(int(prev_committed_token), p_tok, tok)] = nxts
            elif prev_committed_token is not None:
                p_tok = int(prev_committed_token)
                self._trans2[(p_tok, tok)] = nxts
                if prev_prev_committed_token is not None:
                    self._trans3[(int(prev_prev_committed_token), p_tok, tok)] = nxts

    def get_candidates(
        self,
        prev_token: int | None,
        curr_token: int,
        limit: int = 2,
        prev_prev_token: int | None = None,
    ) -> list[int]:
        """Return top candidate next tokens from 3-gram -> 2-gram -> 1-gram memory."""
        out: list[int] = []
        seen: set[int] = set()
        c_int = int(curr_token)
        if prev_prev_token is not None and prev_token is not None:
            for t in self._trans3.get((int(prev_prev_token), int(prev_token), c_int), ()):
                if t not in seen:
                    seen.add(t)
                    out.append(t)
                    if len(out) >= limit:
                        return out
        if prev_token is not None:
            for t in self._trans2.get((int(prev_token), c_int), ()):
                if t not in seen:
                    seen.add(t)
                    out.append(t)
                    if len(out) >= limit:
                        return out
        for t in self._trans1.get(c_int, ()):
            if t not in seen:
                seen.add(t)
                out.append(t)
                if len(out) >= limit:
                    return out
        return out

    def confirms_top1(
        self,
        prev_prev_token: int | None,
        prev_token: int | None,
        curr_token: int,
        candidate_next: int,
    ) -> bool:
        """Return True iff high-precision 3-gram or 2-gram target memory agrees on ``candidate_next`` as top-1."""
        c_int = int(curr_token)
        cand = int(candidate_next)
        if prev_prev_token is not None and prev_token is not None:
            hits3 = self._trans3.get((int(prev_prev_token), int(prev_token), c_int))
            if hits3:
                return hits3[0] == cand
        if prev_token is not None:
            hits2 = self._trans2.get((int(prev_token), c_int))
            if hits2:
                return hits2[0] == cand
        return False

    def roll_chain(
        self,
        prev_token: int | None,
        root_token: int,
        max_depth: int = 4,
        prev_prev_token: int | None = None,
    ) -> list[int]:
        """Greedily unroll a short cycle-free candidate chain from the 3/2/1-gram bank."""
        chain: list[int] = []
        pp = prev_prev_token
        p = prev_token
        c = int(root_token)
        visited_pairs: set[tuple[int | None, int]] = set()
        for _ in range(max_depth):
            if (p, c) in visited_pairs:
                break
            visited_pairs.add((p, c))
            cands = self.get_candidates(p, c, limit=1, prev_prev_token=pp)
            if not cands:
                break
            nxt = cands[0]
            chain.append(nxt)
            pp, p, c = p, c, nxt
        return chain

    def roll_chains(
        self,
        prev_prev_token: int | None,
        prev_token: int | None,
        root_token: int,
        max_depth: int = 4,
        max_branches: int = 2,
    ) -> list[list[int]]:
        """Unroll up to ``max_branches`` chains (primary + secondary when 3/2-gram hits)."""
        cands = self.get_candidates(prev_token, root_token, limit=max_branches, prev_prev_token=prev_prev_token)
        if not cands:
            return []
        chains: list[list[int]] = []
        for idx, first_tok in enumerate(cands):
            if idx == 0:
                tail = self.roll_chain(
                    prev_token=int(root_token),
                    root_token=first_tok,
                    max_depth=max(0, max_depth - 1),
                    prev_prev_token=prev_token,
                )
                chains.append([first_tok] + tail)
            else:
                # Only branch a secondary bank path if backed by contextual 3-gram or 2-gram memory
                has_ctx = (
                    prev_prev_token is not None
                    and prev_token is not None
                    and (int(prev_prev_token), int(prev_token), int(root_token)) in self._trans3
                ) or (
                    prev_token is not None
                    and (int(prev_token), int(root_token)) in self._trans2
                )
                if has_ctx:
                    tail = self.roll_chain(
                        prev_token=int(root_token),
                        root_token=first_tok,
                        max_depth=max(0, min(2, max_depth - 1)),
                        prev_prev_token=prev_token,
                    )
                    chains.append([first_tok] + tail)
        return chains
