"""Unit tests for One-Click SGLang 2D-Tree LLR plugin and CLI."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from llr.plugins.sglang_cli import build_sglang_launch_args
from llr.plugins.sglang_plugin import (
    build_sglang_verify_tensors,
    draft_tree_to_sglang_arrays,
    install_sglang_llr_hook,
    sglang_arrays_to_draft_tree,
)
from llr.tree import DraftTree


def test_draft_tree_sglang_roundtrip_and_mask_invariants() -> None:
    tree = DraftTree(10)
    c1 = tree.add_child(0, 20, lineage="suffix")
    c2 = tree.add_child(0, 30, lineage="draft")
    c1_1 = tree.add_child(c1, 21, lineage="suffix")
    tree.add_child(c1_1, 22, lineage="suffix")
    tree.add_child(c2, 31, lineage="draft")

    D = 12
    tokens, depths, nt, ns, anc, max_d = draft_tree_to_sglang_arrays(tree, D)
    assert len(tokens) == D
    assert max_d == 3
    assert depths[0] == 0
    assert tokens[0] == 10
    # Node 3 (token 21) has ancestors {0, 1, 3}
    assert anc[3, 0] and anc[3, 1] and anc[3, 3] and (not anc[3, 2])
    # Node 5 (token 31) has ancestors {0, 2, 5}
    assert anc[5, 0] and anc[5, 2] and anc[5, 5] and (not anc[5, 1])
    # Padding nodes [6..11] attend to root + self only and are unlinked
    for p in range(6, D):
        assert anc[p, 0] and anc[p, p]
        assert nt[p] == -1 and ns[p] == -1

    rebuilt = sglang_arrays_to_draft_tree(tokens, nt, ns, max_nodes=D)
    assert len(rebuilt.nodes) == len(tree.nodes)
    # BFS reconstruction preserves the exact set of root-to-node token paths
    def _all_paths(tr: DraftTree) -> set[tuple[int, ...]]:
        out: set[tuple[int, ...]] = set()
        for i in range(len(tr.nodes)):
            path: list[int] = []
            cur = i
            while cur >= 0:
                path.append(tr.nodes[cur].token_id)
                cur = tr.nodes[cur].parent_idx
            out.add(tuple(reversed(path)))
        return out

    assert _all_paths(rebuilt) == _all_paths(tree)
    # BFS depth monotonicity
    assert [n.depth for n in rebuilt.nodes] == sorted(n.depth for n in rebuilt.nodes)


def test_build_sglang_verify_tensors_full_and_qlen_modes() -> None:
    t0 = DraftTree(100)
    a = t0.add_child(0, 101, lineage="draft")
    t0.add_child(a, 102, lineage="draft")
    t1 = DraftTree(200)
    t1.add_child(0, 201, lineage="draft")

    D = 8
    seq_lens = [10, 14]
    packed_full = build_sglang_verify_tensors([t0, t1], seq_lens, D, "cpu", mask_mode=0)
    assert packed_full["draft_token"].shape == (2 * D,)
    assert packed_full["positions"].shape == (2 * D,)
    assert packed_full["retrive_index"].shape == (2, D)
    assert packed_full["custom_mask"].shape == ((10 + D) * D + (14 + D) * D,)
    assert packed_full["max_depth"] == 2
    # Check prefix columns are all True
    m0 = packed_full["custom_mask"][: (10 + D) * D].view(D, 10 + D)
    assert bool(m0[:, :10].all())
    assert bool(m0[2, 10 + 0] and m0[2, 10 + 1] and m0[2, 10 + 2])
    assert not bool(m0[1, 10 + 2])

    packed_qlen = build_sglang_verify_tensors([t0, t1], seq_lens, D, "cpu", mask_mode=1)
    assert packed_qlen["custom_mask"].shape == (2 * D * D,)


class _MockForwardMode:
    def __init__(self, idle: bool = False) -> None:
        self._idle = idle

    def is_idle(self) -> bool:
        return self._idle


class _MockReq:
    def __init__(self, rid: str, origin_input_ids: list[int], output_ids: list[int]) -> None:
        self.rid = rid
        self.origin_input_ids = list(origin_input_ids)
        self.output_ids = list(output_ids)
        self.decode_batch_idx = 0
        self._finished = False

    def finished(self) -> bool:
        return self._finished


class _MockEagleWorker:
    def __init__(self, steps: int = 5, topk: int = 4, draft_tokens: int = 24) -> None:
        self.speculative_num_steps = steps
        self.topk = topk
        self.speculative_num_draft_tokens = draft_tokens
        self.cuda_graph_runner_for_draft_extend = object()
        self.orig_draft_calls = 0
        self.extend_seen_steps: list[int] = []
        self.extend_seen_cg: list[bool] = []

    def forward_target_extend(self, batch: Any) -> Any:
        return "extend_ok"

    def draft(self, batch: Any) -> Any:
        self.orig_draft_calls += 1
        bs = len(batch.reqs)
        D = self.speculative_num_draft_tokens
        trees = []
        for i in range(bs):
            rtok = int(batch.spec_info.verified_id[i].item())
            tr = DraftTree(rtok)
            cur = 0
            for k in range(1, self.speculative_num_steps + 1):
                cur = tr.add_child(cur, 900 + k, lineage="draft")
            trees.append(tr)
        packed = build_sglang_verify_tensors(trees, batch.seq_lens_cpu.tolist(), D, "cpu")
        return SimpleNamespace(
            draft_token=packed["draft_token"],
            custom_mask=packed["custom_mask"],
            positions=packed["positions"],
            retrive_index=packed["retrive_index"],
            retrive_next_token=packed["retrive_next_token"],
            retrive_next_sibling=packed["retrive_next_sibling"],
            spec_steps=self.speculative_num_steps,
            topk=self.topk,
            draft_token_num=D,
            seq_lens_sum=packed["seq_lens_sum"],
            seq_lens_cpu=batch.seq_lens_cpu,
            verify=self._spec_verify,
        )

    def _spec_verify(self, batch: Any, logits_output: Any) -> Any:
        # Simulate accepting 9 draft tokens + 1 bonus token (deep accept > 5!)
        bs = len(batch.reqs)
        D = self.speculative_num_draft_tokens
        cand = batch.spec_info.draft_token.reshape(bs, D)
        acc_len = min(9, int(batch.spec_info.spec_steps))
        emitted = list(cand[0, 1 : 1 + acc_len].tolist()) + [777]
        return SimpleNamespace(
            verified_id=torch.tensor(emitted, dtype=torch.long),
            accept_length_per_req_cpu=[acc_len],
            accepted_indices=torch.arange(acc_len + 1, dtype=torch.int32),
        )

    def verify(self, batch: Any, spec_info: Any) -> tuple[Any, Any, Any, bool]:
        batch.spec_info = spec_info
        D = self.speculative_num_draft_tokens
        V = 1024
        logits = torch.zeros((len(batch.reqs) * D, V), dtype=torch.float32)
        logits[:, 777] = 5.0
        logits_output = SimpleNamespace(next_token_logits=logits)
        vout = spec_info.verify(batch, logits_output)
        return logits_output, vout, None, True

    def forward_draft_extend_after_decode(self, batch: Any) -> None:
        self.extend_seen_steps.append(self.speculative_num_steps)
        self.extend_seen_cg.append(self.cuda_graph_runner_for_draft_extend is not None)

    def clear_cache_pool(self) -> None:
        pass


def test_sglang_2d_fastpath_bypass_and_deep_extend_safety() -> None:
    worker = _MockEagleWorker(steps=5, topk=4, draft_tokens=24)
    hook = install_sglang_llr_hook(worker, max_fastpath_depth=16)
    assert hook.controller is not None

    # Prompt contains a repeated 18-token verbatim code sequence [10..27], ending with [10, 11, 12, 13]
    span = list(range(10, 28))
    prompt = span + [50, 51, 10, 11, 12]
    req = _MockReq("req-1", prompt, [13])

    ext_batch = SimpleNamespace(reqs=[req])
    worker.forward_target_extend(ext_batch)

    dec_batch = SimpleNamespace(
        reqs=[req],
        forward_mode=_MockForwardMode(idle=False),
        sampling_info=SimpleNamespace(is_all_greedy=True, penalizer_orchestrator=None),
        has_grammar=False,
        spec_info=SimpleNamespace(verified_id=torch.tensor([13], dtype=torch.long)),
        seq_lens=torch.tensor([len(prompt)], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([len(prompt)], dtype=torch.int32),
    )

    verify_in = worker.draft(dec_batch)
    # Full Fast-Path bypass skipped EAGLE-3 completely (0 draft calls!)
    assert worker.orig_draft_calls == 0
    assert hook.controller.stats["fast_path_full_skips"] == 1
    # Deep 2D tree exceeded base_steps=5 and bumped spec_steps cleanly!
    assert verify_in.spec_steps >= 10
    assert verify_in.draft_token.shape == (24,)
    assert int(verify_in.draft_token[0]) == 13
    assert int(verify_in.draft_token[1]) == 14
    assert int(verify_in.draft_token[2]) == 15

    # Run verify + deep-accept forward_draft_extend_after_decode
    verify_in.verify = worker._spec_verify
    _, vout, _, _ = worker.verify(dec_batch, verify_in)
    assert hook.controller.stats["harvested_steps"] == 1

    # Simulate deep accept (acc_len = 9 > base_steps = 5): must temporarily disable draft_extend CG
    # and bump speculative_num_steps=9, then restore both cleanly!
    dec_batch.spec_info = SimpleNamespace(accept_length_cpu=vout.accept_length_per_req_cpu)
    worker.forward_draft_extend_after_decode(dec_batch)
    assert worker.extend_seen_steps == [9]
    assert worker.extend_seen_cg == [False]
    assert worker.speculative_num_steps == 5
    assert worker.cuda_graph_runner_for_draft_extend is not None
    assert hook.controller.stats["deep_extend_steps"] == 1

    # Clean uninstall restores original methods
    hook.uninstall()
    assert not hasattr(worker, "llr_controller")


def test_sglang_cli_default_flags_and_user_overrides() -> None:
    llr_args, fwd = build_sglang_launch_args(
        ["--model-path", "Qwen/Qwen3-8B", "--speculative-draft-model-path", "Tengyunw/qwen3_8b_eagle3"]
    )
    assert llr_args.llr_max_fp_depth == 24
    assert "--speculative-algorithm" in fwd and "EAGLE3" in fwd
    assert "--speculative-num-draft-tokens" in fwd and "32" in fwd
    assert "--disable-overlap-schedule" in fwd

    _, fwd2 = build_sglang_launch_args(
        ["--model-path", "Qwen/Qwen3-8B", "--speculative-num-draft-tokens", "48"]
    )
    assert fwd2.count("--speculative-num-draft-tokens") == 1
    assert "48" in fwd2


def test_sglang_2d_graft_alongside_eagle3_preserves_core_and_adds_suffix() -> None:
    worker = _MockEagleWorker(steps=4, topk=4, draft_tokens=20)
    hook = install_sglang_llr_hook(worker, max_fastpath_depth=16)
    assert hook.controller is not None

    # Prompt contains [500, 501, 502, 503, 504, 505, 506] -> 3-token suffix match on [500, 501, 502]
    # predicting 4 tokens [503..506] (below Fast-Path min_match=4, above high-signal graft min_match=3, cont>=4!)
    prompt = [500, 501, 502, 503, 504, 505, 506, 600, 601, 500, 501]
    req = _MockReq("req-graft", prompt, [502])
    worker.forward_target_extend(SimpleNamespace(reqs=[req]))

    dec_batch = SimpleNamespace(
        reqs=[req],
        forward_mode=_MockForwardMode(idle=False),
        sampling_info=SimpleNamespace(is_all_greedy=True, penalizer_orchestrator=None),
        has_grammar=False,
        spec_info=SimpleNamespace(verified_id=torch.tensor([502], dtype=torch.long)),
        seq_lens=torch.tensor([len(prompt)], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([len(prompt)], dtype=torch.int32),
    )

    verify_in = worker.draft(dec_batch)
    # EAGLE-3 DID run (not Fast-Path), AND LLR grafted [503..506] alongside EAGLE's [901..904]!
    assert worker.orig_draft_calls == 1
    assert hook.controller.stats["grafted_steps"] == 1
    toks = set(int(x) for x in verify_in.draft_token.tolist())
    assert 901 in toks and 902 in toks  # EAGLE-3 core preserved!
    assert 503 in toks and 504 in toks and 505 in toks  # LLR suffix grafted alongside!

    # Now verify Zero-Sync Passthrough on a pure-novel prompt (only 2-token noise -> 0 grafts, 1 passthrough)
    p_novel = [700, 701, 702, 703, 704, 705, 700]
    req_nov = _MockReq("req-novel", p_novel, [701])
    worker.forward_target_extend(SimpleNamespace(reqs=[req_nov]))
    nov_batch = SimpleNamespace(
        reqs=[req_nov],
        forward_mode=_MockForwardMode(idle=False),
        sampling_info=SimpleNamespace(is_all_greedy=True, penalizer_orchestrator=None),
        has_grammar=False,
        spec_info=SimpleNamespace(verified_id=torch.tensor([701], dtype=torch.long)),
        seq_lens=torch.tensor([len(p_novel)], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([len(p_novel)], dtype=torch.int32),
    )
    vi_nov = worker.draft(nov_batch)
    assert hook.controller.stats["passthrough_steps"] == 1
    assert hook.controller.stats["grafted_steps"] == 1  # unchanged!
    assert hook.controller._pending_trees == {}  # zero Python DraftTree built!
    # Verify still updates Tier-1 suffix history on lightweight passthrough
    vi_nov.verify = worker._spec_verify
    worker.verify(nov_batch, vi_nov)
    ctx_nov = hook.controller.proposer._requests["req-novel"]
    assert 701 in ctx_nov.committed_tokens
    hook.uninstall()


def test_sglang_v2_eagle_worker_v2_fastpath_and_verify_mask_inplace() -> None:
    """Verify exact sglang==0.5.23 EAGLEWorkerV2 + VerifyMask in-place buffer protocol."""
    D = 24
    mask_buf = torch.zeros(1 * D * (64 + D), dtype=torch.bool)
    verify_mask = SimpleNamespace(buffer=mask_buf, mode=0, fits=lambda bs: bs <= 1)

    class _MockDraftWorkerV2:
        def __init__(self) -> None:
            self.speculative_num_steps = 5
            self.speculative_num_draft_tokens = D
            self.topk = 4
            self.calls = 0

        def draft(self, batch: Any, *, with_topology: bool = False) -> Any:
            self.calls += 1
            return SimpleNamespace(draft_token=torch.zeros(D, dtype=torch.long))

    class _MockEagleWorkerV2:
        def __init__(self) -> None:
            self.speculative_num_steps = 5
            self.speculative_num_draft_tokens = D
            self.topk = 4
            self.draft_worker = _MockDraftWorkerV2()
            self.target_worker = SimpleNamespace(
                model_runner=SimpleNamespace(
                    attn_backend=SimpleNamespace(verify_mask=verify_mask)
                )
            )
            self.cleared = 0

        def _forward_prefill_batch(self, batch: Any) -> str:
            return "prefill_ok"

        def verify(self, batch: Any) -> Any:
            # Accept 10 tokens (9 draft + 1 bonus) in compacted front layout
            cand = batch.spec_info.draft_token.reshape(1, D)
            pred = torch.zeros((1, D), dtype=torch.int32)
            pred[0, :9] = cand[0, 1:10].to(torch.int32)
            pred[0, 9] = 888
            return SimpleNamespace(
                accept_lens=torch.tensor([10], dtype=torch.int32),
                next_token_ids=pred.reshape(-1),
            )

        def note_request_finished(self, *, rid: str, natural_stop: bool) -> None:
            pass

        def clear_cache_pool(self) -> None:
            self.cleared += 1

    worker_v2 = _MockEagleWorkerV2()
    hook = install_sglang_llr_hook(worker_v2, max_fastpath_depth=20)
    assert hook.controller is not None and hook.controller.is_v2

    span = list(range(20, 40))
    prompt = span + [70, 71, 20, 21, 22]
    req = _MockReq("req-v2", prompt, [23])
    worker_v2._forward_prefill_batch(SimpleNamespace(reqs=[req]))

    batch = SimpleNamespace(
        reqs=[req],
        forward_mode=_MockForwardMode(idle=False),
        sampling_info=SimpleNamespace(is_all_greedy=True),
        has_grammar=False,
        spec_info=SimpleNamespace(bonus_tokens=torch.tensor([23], dtype=torch.int32)),
        seq_lens=torch.tensor([len(prompt)], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([len(prompt)], dtype=torch.int32),
    )

    vi = worker_v2.draft_worker.draft(batch)
    assert worker_v2.draft_worker.calls == 0  # Full Fast-Path skipped EAGLE-3 V2!
    assert vi.custom_mask is mask_buf  # In-place VerifyMask buffer preserved!
    assert vi.spec_steps >= 12
    assert int(vi.draft_token[0]) == 23 and int(vi.draft_token[1]) == 24

    batch.spec_info = vi
    worker_v2.verify(batch)
    assert hook.controller.stats["harvested_steps"] == 1
    assert hook.controller.stats["fast_path_full_skips"] == 1

    worker_v2.note_request_finished(rid="req-v2", natural_stop=True)
    worker_v2.clear_cache_pool()
    assert worker_v2.cleared == 1
    hook.uninstall()


def test_sglang_2d_counterfactual_spine_graft_and_mixed_batch_full_mask() -> None:
    """Regression test: real CounterfactualSpine (`total_len`) + heterogeneous B=3 mixed batch."""
    from llr.spine import CounterfactualSpine, CounterfactualStep

    D = 20
    worker = _MockEagleWorker(steps=4, topk=4, draft_tokens=D)
    hook = install_sglang_llr_hook(worker, max_fastpath_depth=14)
    assert hook.controller is not None

    # Req 0: strong verbatim Fast-Path match (seq_len=21)
    span = list(range(10, 26))
    p0 = span + [50, 51, 10, 11, 12]
    req0 = _MockReq("mix-fp", p0, [13])

    # Req 1: novel prompt with a real harvested CounterfactualSpine (seq_len=11)
    p1 = [300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310]
    req1 = _MockReq("mix-spine", p1, [311])

    # Req 2: purely novel prompt, no suffix & no spine -> untouched EAGLE-3 (seq_len=7)
    p2 = [400, 401, 402, 403, 404, 405, 406]
    req2 = _MockReq("mix-novel", p2, [407])

    worker.forward_target_extend(SimpleNamespace(reqs=[req0, req1, req2]))

    # Attach a real CounterfactualSpine to req1 to exercise `_has_high_signal_graft_candidate`
    ctx1 = hook.controller.proposer._requests["mix-spine"]
    ctx1.pending_spine = CounterfactualSpine(
        parent_token=310,
        rejected_token=350,
        accepted_token=311,
        steps=[
            CounterfactualStep(token_id=351, q_probs=None, entropy=0.1, matched_draft=True),
            CounterfactualStep(token_id=352, q_probs=None, entropy=0.1, matched_draft=True),
            CounterfactualStep(token_id=353, q_probs=None, entropy=0.1, matched_draft=True),
        ],
        matched_len=3,
    )

    seq_lens = [len(p0), len(p1), len(p2)]
    dec_batch = SimpleNamespace(
        reqs=[req0, req1, req2],
        forward_mode=_MockForwardMode(idle=False),
        sampling_info=SimpleNamespace(is_all_greedy=True, penalizer_orchestrator=None),
        has_grammar=False,
        spec_info=SimpleNamespace(verified_id=torch.tensor([13, 311, 407], dtype=torch.long)),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
    )

    vi = worker.draft(dec_batch)
    # Mixed batch: EAGLE-3 runs for req1+req2, req0 upgraded to deep Fast-Path, req1 grafted with spine!
    assert worker.orig_draft_calls == 1
    assert hook.controller.stats["fast_path_reqs"] == 1
    assert hook.controller.stats["grafted_reqs"] == 1
    assert vi.spec_steps >= 10
    toks_rows = vi.draft_token.reshape(3, D).tolist()
    # Req 0 has deep Fast-Path continuation [13, 14, 15, ...]
    assert toks_rows[0][0] == 13 and toks_rows[0][1] == 14 and toks_rows[0][2] == 15
    # Req 1 preserves EAGLE-3 core [901..904] AND grafts counterfactual spine [350, 351, 352, 353]!
    assert 901 in toks_rows[1] and 902 in toks_rows[1]
    assert 351 in toks_rows[1] and 352 in toks_rows[1]
    # Verify exact heterogeneous FULL_MASK length and per-request prefix/tree slices
    expected_mask_len = sum((L + D) * D for L in seq_lens)
    assert vi.custom_mask.numel() == expected_mask_len
    off = 0
    for L in seq_lens:
        span_len = (L + D) * D
        m = vi.custom_mask[off : off + span_len].view(D, L + D)
        assert bool(m[:, :L].all())
        assert bool(m[0, L + 0])
        off += span_len
    hook.uninstall()
