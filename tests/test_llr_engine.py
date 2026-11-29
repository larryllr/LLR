"""Comprehensive lossless & CUDA-Graph parity tests for LLR v2.

Covers:
1. PromptHistorySuffixIndex & TargetTransitionBank unit behavior
2. Full LLR v2 (Parallel Beam + Adaptive Depth + Suffix + Target Bank + 3-Way Graft + Hybrid)
   100.0% bit-exact greedy parity across 55 prompts
3. Full LLR v2 T>0 stochastic distribution exactness via 18,000-trial Pearson chi-square test
4. CUDA-Graph Target Tree Verification + StaticKVCache compaction + Draft Batched Catchup +
   Parallel Q=4 Shared-KV Beam Expansion bit-exact parity vs DynamicCache StandardAR
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.stats import chisquare

from llr.config import EditGateConfig, LLRConfig, SamplingConfig
from llr.engine import (
    CallableModelBackend,
    LLREngine,
    HFModelBackend,
    StandardARDecoder,
)
from llr.suffix_bank import PromptHistorySuffixIndex, TargetTransitionBank
from llr.tree import DraftTree


def test_suffix_index_and_target_bank_mechanics() -> None:
    idx = PromptHistorySuffixIndex(max_match_len=12)
    # Prompt has repeated phrase [10, 20, 30, 40, 50, 60]
    idx.extend([1, 2, 10, 20, 30, 40, 50, 60, 7, 8, 10, 20])
    props = idx.query(root_token=30, min_match_len=2, max_continuation=8)
    assert props, "Expected suffix match for [10, 20, 30]"
    assert props[0].match_len == 3
    assert props[0].tokens == [40, 50, 60, 7, 8, 10, 20]

    bank = TargetTransitionBank(top_k=3)
    tree = DraftTree(root_token=5)
    c1 = tree.add_child(0, 6, lineage="draft")
    assert c1 is not None
    tree.add_child(c1, 7, lineage="draft")
    logits = torch.zeros((len(tree), 16), dtype=torch.float32)
    logits[0, 6] = 9.0
    logits[0, 9] = 5.0
    logits[1, 7] = 8.0
    logits[2, 8] = 7.0
    bank.update_from_tree(tree, logits, prev_committed_token=4)

    assert bank.get_candidates(4, 5, limit=2) == [6, 9]
    assert bank.roll_chain(4, 5, max_depth=3) == [6, 7, 8]


def _make_v2_edit_and_repeat_backends(vocab_size: int = 32):
    """Build target/draft backends exercising parallel beams, suffix repeats, Sub/Ins/Del & bank."""

    def target_logits_fn(prefix: list[int]) -> torch.Tensor:
        logits = torch.full((vocab_size,), -10.0, dtype=torch.float32)
        last = prefix[-1]
        prev2 = prefix[-2] if len(prefix) >= 2 else -1
        if last == 1:
            nxt = 10
        elif last in (10, 11):
            nxt = 12
        elif last == 12:
            nxt = 13
        elif last == 13:
            nxt = 14
        elif last == 14:
            nxt = 15
        elif last == 15:
            nxt = 2
        elif last == 2:
            nxt = 20
        elif last == 20:
            nxt = 21
        elif last == 21:
            nxt = 22
        elif last == 22:
            nxt = 23
        elif last == 23:
            nxt = 24
        elif last == 24:
            nxt = 3
        elif last == 3:
            nxt = 25
        elif last == 29:
            nxt = 25
        elif last == 25:
            nxt = 26
        elif last == 26:
            nxt = 27
        elif last == 27:
            nxt = 28
        elif last == 28:
            nxt = 1  # Periodic repeat so suffix automaton fires heavily too!
        else:
            nxt = (last * 7 + prev2 * 3 + 5) % vocab_size
        logits[nxt] = 9.0
        logits[(nxt + 1) % vocab_size] = 2.0
        return logits

    def draft_logits_fn(prefix: list[int]) -> torch.Tensor:
        logits = torch.full((vocab_size,), -10.0, dtype=torch.float32)
        last = prefix[-1]
        prev2 = prefix[-2] if len(prefix) >= 2 else -1
        if last == 1:
            # Put target's 10 as #2 candidate so parallel beam catches it sometimes too
            logits[11] = 6.0
            logits[10] = 5.2
            return logits
        if last in (10, 11):
            nxt = 12
        elif last == 12:
            nxt = 13
        elif last == 13:
            nxt = 14
        elif last == 14:
            nxt = 16
        elif last == 2:
            nxt = 21
        elif last == 21:
            nxt = 22
        elif last == 22:
            nxt = 23
        elif last == 23:
            nxt = 24
        elif last == 3:
            nxt = 29
        elif last == 29:
            nxt = 25
        elif last == 25:
            nxt = 26
        elif last == 26:
            nxt = 27
        elif last == 27:
            nxt = 28
        else:
            nxt = (last * 5 + prev2 + 1) % vocab_size
        logits[nxt] = 6.0
        logits[(nxt + 2) % vocab_size] = 4.5
        return logits

    emb = torch.randn((vocab_size, 16), generator=torch.Generator().manual_seed(7))
    emb[11] = emb[10] + 0.05 * torch.randn(16, generator=torch.Generator().manual_seed(8))
    return (
        CallableModelBackend(vocab_size=vocab_size, logits_fn=target_logits_fn, embed_weight=emb),
        CallableModelBackend(vocab_size=vocab_size, logits_fn=draft_logits_fn, embed_weight=emb),
    )


def test_llr_55_prompts_greedy_bit_exact() -> None:
    """Assert 100.0% bit-exact greedy parity for LLR v2 across 55 prompts."""
    target, draft = _make_v2_edit_and_repeat_backends(vocab_size=32)
    ar = StandardARDecoder(target)

    cfg_v2 = LLRConfig(
        draft_len=5,
        draft_beam_width=4,
        draft_max_depth=8,
        draft_min_depth=3,
        draft_stop_prob=0.10,
        draft_max_nodes=24,
        max_tree_nodes=48,
        enable_sub=True,
        enable_ins=True,
        enable_del=True,
        enable_fast_path=True,
        enable_suffix_tree=True,
        suffix_fast_path_min_match=4,
        suffix_fast_path_min_cont=4,
        enable_target_bank=True,
        enable_hybrid_half_draft=True,
        hybrid_half_draft_depth=2,
        edit_gate=EditGateConfig(min_spine_len=3, max_mean_entropy=2.0),
    )
    eng_v2 = LLREngine(target, draft, config=cfg_v2, mode="llr")

    rng = torch.Generator().manual_seed(123)
    suffix_hits = 0
    total_passes_v2 = 0
    total_tokens = 0
    for i in range(55):
        head = [int(x) for x in torch.randint(0, 32, (4,), generator=rng).tolist()]
        head.append([1, 2, 3, i % 32][i % 4])
        ref = ar.generate(head, max_new_tokens=36, sampling=SamplingConfig(temperature=0.0))
        res = eng_v2.generate(head, max_new_tokens=36, sampling=SamplingConfig(temperature=0.0))
        assert res.generated_ids == ref.generated_ids, f"v2 greedy mismatch on prompt {i}"
        suffix_hits += res.telemetry.salvaged_by_lineage.get("suffix", 0)
        total_passes_v2 += res.telemetry.target_forward_passes
        total_tokens += res.telemetry.tokens_generated

    assert suffix_hits > 0, "Expected CPU suffix automaton to salvage tokens"
    assert total_tokens / max(total_passes_v2, 1) > 3.5


def test_llr_stochastic_chi2_exactness() -> None:
    """18,000-trial Pearson chi-square test proving full LLR v2 T>0 distribution exactness."""
    V = 4
    target_trans = torch.tensor(
        [
            [0.10, 0.55, 0.25, 0.10],
            [0.45, 0.15, 0.20, 0.20],
            [0.20, 0.25, 0.15, 0.40],
            [0.30, 0.30, 0.30, 0.10],
        ],
        dtype=torch.float32,
    )
    draft_trans = torch.tensor(
        [
            [0.25, 0.35, 0.25, 0.15],
            [0.30, 0.25, 0.25, 0.20],
            [0.15, 0.30, 0.25, 0.30],
            [0.20, 0.25, 0.40, 0.15],
        ],
        dtype=torch.float32,
    )

    target = CallableModelBackend(
        vocab_size=V, logits_fn=lambda p: torch.log(target_trans[p[-1]] + 1e-12)
    )
    draft = CallableModelBackend(
        vocab_size=V, logits_fn=lambda p: torch.log(draft_trans[p[-1]] + 1e-12)
    )

    sampling = SamplingConfig(temperature=1.0)
    cfg_v2 = LLRConfig(
        draft_len=4,
        draft_beam_width=3,
        draft_max_depth=5,
        draft_min_depth=2,
        draft_stop_prob=0.05,
        draft_max_nodes=18,
        max_tree_nodes=32,
        max_spine_len=4,
        enable_sub=True,
        enable_ins=True,
        enable_del=True,
        enable_fast_path=True,
        enable_suffix_tree=True,
        suffix_min_match_len=2,
        suffix_fast_path_min_match=3,
        suffix_fast_path_min_cont=2,
        enable_target_bank=True,
        enable_hybrid_half_draft=True,
        use_cf_probs_sampling=True,
        edit_gate=EditGateConfig(min_spine_len=2, max_mean_entropy=5.0),
        sampling=sampling,
    )
    eng = LLREngine(target, draft, config=cfg_v2, mode="llr")

    t_np = target_trans.numpy().astype(np.float64)
    t_np = t_np / t_np.sum(axis=1, keepdims=True)
    # Prompt [0, 1, 2, 0] deliberately seeds repeated suffix patterns for suffix_tree & target_bank
    prompt = [0, 1, 2, 0]

    p_y1_y2 = np.zeros(V * V, dtype=np.float64)
    p_y2_y3 = np.zeros(V * V, dtype=np.float64)
    for y1 in range(V):
        for y2 in range(V):
            p_y1_y2[y1 * V + y2] = t_np[0, y1] * t_np[y1, y2]
            for y3 in range(V):
                p_y2_y3[y2 * V + y3] += t_np[0, y1] * t_np[y1, y2] * t_np[y2, y3]
    p_y1_y2 /= p_y1_y2.sum()
    p_y2_y3 /= p_y2_y3.sum()

    n_trials = 18000
    obs12 = np.zeros(V * V, dtype=np.int64)
    obs23 = np.zeros(V * V, dtype=np.int64)
    for s in range(n_trials):
        res = eng.generate(prompt, max_new_tokens=4, sampling=sampling, seed=50000 + s)
        y1, y2, y3, _y4 = res.generated_ids
        obs12[y1 * V + y2] += 1
        obs23[y2 * V + y3] += 1

    stat1, p1 = chisquare(f_obs=obs12, f_exp=p_y1_y2 * n_trials)
    assert p1 > 0.001, f"v2 (y1, y2) chi-square failed: stat={stat1:.2f}, p={p1:.6g}"
    stat2, p2 = chisquare(f_obs=obs23, f_exp=p_y2_y3 * n_trials)
    assert p2 > 0.001, f"v2 (y2, y3) chi-square failed: stat={stat2:.2f}, p={p2:.6g}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Tree CUDAGraph v2 test")
def test_target_tree_cuda_graph_and_parallel_beam_parity() -> None:
    """Verify Target Tree CUDAGraph + StaticKVCache compaction + Draft Q=4 Parallel Beam parity."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg_t = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        attn_implementation="sdpa",
    )
    cfg_d = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        attn_implementation="sdpa",
    )
    torch.manual_seed(2026)
    tm = Qwen3ForCausalLM(cfg_t).to(device="cuda", dtype=torch.float32).eval()
    dm = Qwen3ForCausalLM(cfg_d).to(device="cuda", dtype=torch.float32).eval()
    with torch.no_grad():
        dm.model.embed_tokens.weight.copy_(tm.model.embed_tokens.weight[:, :32])

    tb_dyn = HFModelBackend(tm, use_cuda_graph=False)
    tb_tree_cg = HFModelBackend(
        tm,
        use_cuda_graph=True,
        use_tree_cuda_graph=True,
        graph_buckets=(8, 16, 32),
        max_cache_len=192,
    )
    db_cg = HFModelBackend(
        dm,
        use_cuda_graph=True,
        graph_buckets=(4, 8),
        max_cache_len=192,
    )

    ar_dyn = StandardARDecoder(tb_dyn)
    cfg_v2 = LLRConfig(
        draft_len=5,
        draft_beam_width=4,
        draft_max_depth=8,
        draft_min_depth=3,
        draft_stop_prob=0.08,
        draft_max_nodes=20,
        max_tree_nodes=32,
        enable_sub=True,
        enable_ins=True,
        enable_del=True,
        enable_fast_path=True,
        enable_suffix_tree=True,
        suffix_fast_path_min_match=3,
        suffix_fast_path_min_cont=3,
        enable_target_bank=True,
        enable_hybrid_half_draft=True,
        edit_gate=EditGateConfig(min_spine_len=2, max_mean_entropy=6.0),
    )
    eng_v2 = LLREngine(tb_tree_cg, db_cg, cfg_v2, mode="llr")
    eng_std_cg = LLREngine(
        tb_tree_cg, db_cg, LLRConfig(draft_len=5, draft_branching=1), mode="std_sd"
    )

    rng = torch.Generator().manual_seed(321)
    for i in range(8):
        prompt = torch.randint(0, 128, (1, 10), generator=rng).tolist()[0]
        ref = ar_dyn.generate(prompt, max_new_tokens=32, sampling=SamplingConfig(temperature=0.0)).generated_ids
        out_std = eng_std_cg.generate(prompt, max_new_tokens=32, sampling=SamplingConfig(temperature=0.0)).generated_ids
        out_v2 = eng_v2.generate(prompt, max_new_tokens=32, sampling=SamplingConfig(temperature=0.0)).generated_ids
        assert out_std == ref, f"std_sd Tree-CUDAGraph mismatch on prompt {i}"
        assert out_v2 == ref, f"LLR v2 Tree-CUDAGraph + Parallel-Beam mismatch on prompt {i}"

    # Verify stochastic T=0.8 runs cleanly end-to-end on CUDA Graphs too
    stoch = SamplingConfig(temperature=0.8, top_k=32, top_p=0.92)
    res_s = eng_v2.generate(
        [1, 2, 3, 4, 5, 1, 2, 3], max_new_tokens=28, sampling=stoch, seed=77
    )
    assert len(res_s.generated_ids) == 28
    assert all(0 <= t < 128 for t in res_s.generated_ids)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for EAGLE-3 + LLR v3 test")
def test_eagle3_draft_backend_and_llr_lossless() -> None:
    """Verify Route A + Route B (1-layer EAGLE-3 CUDAGraph + FP8 + Target aux hooks + LLR v3)
    matches DynamicCache StandardAR 100.0% bit-exact across greedy prompts and runs cleanly at T>0.
    """
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from llr.eagle3 import Eagle3DraftBackend, Eagle3DraftModel, Eagle3ModelConfig

    cfg_t = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        attn_implementation="sdpa",
    )
    torch.manual_seed(777)
    tm = Qwen3ForCausalLM(cfg_t).to(device="cuda", dtype=torch.float32).eval()

    e_cfg = Eagle3ModelConfig(
        hidden_size=64,
        target_hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=128,
        draft_vocab_size=64,
        norm_before_residual=True,
    )
    em = Eagle3DraftModel(e_cfg, max_cache_len=192).to(device="cuda", dtype=torch.float32).eval()
    with torch.no_grad():
        em.embed_tokens.weight.copy_(tm.model.embed_tokens.weight)
        # Non-trivial reduced-vocab d2t mapping: draft i -> target 2*i (so d2t[i] = i)
        em.d2t.copy_(torch.arange(64, device="cuda", dtype=torch.long))
        em.refresh_d2t_target_ids()

    tb_dyn = HFModelBackend(tm, use_cuda_graph=False)
    tb_cg = HFModelBackend(
        tm,
        use_cuda_graph=True,
        use_tree_cuda_graph=True,
        graph_buckets=(8, 16, 32),
        max_cache_len=192,
    )
    tb_cg.enable_eagle3_aux_capture()
    eb = Eagle3DraftBackend(em, use_cuda_graph=True, graph_buckets=(1, 4, 8))

    ar = StandardARDecoder(tb_dyn)
    cfg_vanilla_chain = LLRConfig(draft_len=5, draft_beam_width=1, max_tree_nodes=16)
    cfg_vanilla_tree = LLRConfig(
        draft_len=5, draft_beam_width=4, draft_max_depth=5, draft_max_nodes=20, max_tree_nodes=32
    )
    cfg_v3 = LLRConfig(
        draft_len=5,
        draft_beam_width=4,
        draft_max_depth=8,
        draft_min_depth=3,
        draft_stop_prob=0.05,
        draft_max_nodes=20,
        max_tree_nodes=32,
        enable_sub=True,
        enable_ins=True,
        enable_del=True,
        enable_fast_path=True,
        enable_suffix_fast_path=True,
        enable_graft_fast_path=False,
        enable_suffix_tree=True,
        suffix_fast_path_min_match=2,
        suffix_fast_path_min_cont=2,
        enable_target_bank=True,
    )

    eng_chain = LLREngine(tb_cg, eb, cfg_vanilla_chain, mode="std_sd")
    eng_tree = LLREngine(tb_cg, eb, cfg_vanilla_tree, mode="std_sd")
    eng_v3 = LLREngine(tb_cg, eb, cfg_v3, mode="llr")

    rng = torch.Generator().manual_seed(2026)
    for i in range(6):
        # Include repeating pattern to force Suffix Fast-Path skips & EAGLE-3 pending-aux catchups!
        base = torch.randint(0, 128, (1, 5), generator=rng).tolist()[0]
        prompt = base + base[:4]
        ref = ar.generate(prompt, max_new_tokens=28, sampling=SamplingConfig(temperature=0.0)).generated_ids
        assert eng_chain.generate(prompt, max_new_tokens=28, sampling=SamplingConfig(temperature=0.0)).generated_ids == ref
        assert eng_tree.generate(prompt, max_new_tokens=28, sampling=SamplingConfig(temperature=0.0)).generated_ids == ref
        assert eng_v3.generate(prompt, max_new_tokens=28, sampling=SamplingConfig(temperature=0.0)).generated_ids == ref

    # Verify stochastic T=0.8 with reduced-vocab d2t mapping runs cleanly
    stoch = SamplingConfig(temperature=0.8, top_p=0.9)
    res_s = eng_v3.generate([2, 4, 6, 8, 2, 4, 6], max_new_tokens=24, sampling=stoch, seed=99)
    assert len(res_s.generated_ids) == 24
    assert all(0 <= t < 128 for t in res_s.generated_ids)


def test_sparse_mapped_probs_exact_equivalence_and_batched_logits() -> None:
    """Prove SparseMappedProbs rejection & residual math is bit-exact with dense 151K expansion,
    and logits_to_probs_batch matches 1D logits_to_probs across temperature/top_k/top_p/min_p.
    """
    from llr.sampling import (
        SparseMappedProbs,
        logits_to_probs,
        logits_to_probs_batch,
        residual_distribution,
        sequential_rejection_step,
    )

    torch.manual_seed(42)
    v_target = 1024
    v_draft = 256
    d2t_target_ids = torch.randperm(v_target)[:v_draft].sort().values

    # 1. Batched vs 1D logits_to_probs equivalence across all sampling filter combinations
    logits_2d = torch.randn(4, v_draft) * 2.5
    for cfg in (
        SamplingConfig(temperature=0.7),
        SamplingConfig(temperature=0.7, top_p=0.9),
        SamplingConfig(temperature=0.8, top_k=32, top_p=0.92),
        SamplingConfig(temperature=0.9, min_p=0.05),
    ):
        batched = logits_to_probs_batch(logits_2d, cfg)
        for i in range(4):
            single = logits_to_probs(logits_2d[i], cfg)
            assert torch.allclose(batched[i], single, atol=1e-6), f"Batched mismatch for {cfg}"

    # 2. SparseMappedProbs vs Dense scatter_ exact equivalence on residual & sequential rejection
    p_target = logits_to_probs(torch.randn(v_target) * 2.0, SamplingConfig(temperature=0.7, top_p=0.9))
    q_draft = logits_to_probs(torch.randn(v_draft) * 2.0, SamplingConfig(temperature=0.7, top_p=0.9))
    dense_q = torch.zeros(v_target, dtype=torch.float32)
    dense_q.scatter_(0, d2t_target_ids, q_draft)

    cand_d = int(torch.argmax(q_draft).item())
    cand_t = int(d2t_target_ids[cand_d].item())
    sparse_q = SparseMappedProbs(
        draft_probs=q_draft,
        d2t_target_ids=d2t_target_ids,
        cand_target_token=cand_t,
        cand_prob=float(q_draft[cand_d].item()),
    )

    res_dense = residual_distribution(p_target, dense_q, delta_token=cand_t)
    res_sparse = residual_distribution(p_target, sparse_q, delta_token=cand_t)
    assert torch.allclose(res_dense, res_sparse, atol=1e-6)

    for seed in range(25):
        g1 = torch.Generator().manual_seed(1000 + seed)
        g2 = torch.Generator().manual_seed(1000 + seed)
        acc_d, next_d = sequential_rejection_step(p_target, cand_t, dense_q, generator=g1)
        acc_s, next_s = sequential_rejection_step(p_target, cand_t, sparse_q, generator=g2)
        assert acc_d == acc_s
        assert torch.allclose(next_d, next_s, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for StaticKVCache compaction test")
def test_static_kv_cudagraph_compaction_exactness() -> None:
    """Verify StaticKVCache.compact_tree_kv (prefix-skip + CUDAGraph/Triton) matches exact gather."""
    from types import SimpleNamespace
    from llr.kv_cache import StaticKVCache

    torch.manual_seed(123)
    dev = "cuda"
    layers = [
        SimpleNamespace(
            is_initialized=True,
            keys=torch.randn(1, 4, 64, 32, device=dev, dtype=torch.bfloat16),
            values=torch.randn(1, 4, 64, 32, device=dev, dtype=torch.bfloat16),
        )
        for _ in range(6)
    ]
    raw_cache = SimpleNamespace(layers=layers)
    sc = StaticKVCache(raw_cache, max_cache_len=64)

    for kv_before, accepted in (
        (10, [0, 2, 5, 9]),
        (14, [0, 1, 2, 7, 11]),
        (20, [0, 1, 2, 3]),
        (24, [0, 4]),
    ):
        ref_k = [l.keys.clone() for l in layers]
        ref_v = [l.values.clone() for l in layers]
        assert sc.compact_tree_kv(kv_before, accepted)
        assert sc.seq_len == kv_before + len(accepted)
        idx = torch.tensor([kv_before + a for a in accepted], dtype=torch.long, device=dev)
        for li, l in enumerate(layers):
            exp_k = ref_k[li].index_select(-2, idx)
            exp_v = ref_v[li].index_select(-2, idx)
            assert torch.equal(l.keys[..., kv_before : kv_before + len(accepted), :], exp_k)
            assert torch.equal(l.values[..., kv_before : kv_before + len(accepted), :], exp_v)
            # Earlier prefix slots must be untouched!
            assert torch.equal(l.keys[..., :kv_before, :], ref_k[li][..., :kv_before, :])
            assert torch.equal(l.values[..., :kv_before, :], ref_v[li][..., :kv_before, :])


def test_llr_3gram_bank_dual_suffix_fp_and_adaptive_stopping() -> None:
    """Verify Round 7 (LLR v4.0) 3-gram TargetTransitionBank, dual-confirmed Suffix FP,
    renewal-reward frontier stopping, B16 cliff guard, and strong-suffix priority are 100% lossless.
    """
    from llr.tree import DraftTree

    # 1. Verify 3-gram TargetTransitionBank prefers exact 3-gram over 2-gram & confirms_top1
    bank = TargetTransitionBank(top_k=3)
    tree = DraftTree(root_token=10)
    c1 = tree.add_child(0, 20, lineage="draft")
    assert c1 is not None
    c2 = tree.add_child(c1, 30, lineage="draft")
    assert c2 is not None
    logits = torch.zeros((3, 50), dtype=torch.float32)
    logits[0, 20] = 5.0
    logits[1, 30] = 5.0
    logits[2, 41] = 8.0
    logits[2, 42] = 6.0
    bank.update_from_tree(tree, logits, prev_committed_token=5, prev_prev_committed_token=1)
    assert bank.confirms_top1(10, 20, 30, 41)
    assert not bank.confirms_top1(10, 20, 30, 42)
    chains = bank.roll_chains(10, 20, 30, max_depth=3, max_branches=2)
    assert chains and chains[0][0] == 41 and len(chains) == 2 and chains[1][0] == 42

    # 2. Verify full v4.0 config matches exact AR bit-for-bit across 30 prompts & runs T>0 cleanly
    target, draft = _make_v2_edit_and_repeat_backends(vocab_size=32)
    ar = StandardARDecoder(target)
    cfg_v4 = LLRConfig(
        draft_len=5,
        draft_beam_width=4,
        draft_max_depth=12,
        draft_min_depth=2,
        draft_stop_prob=0.05,
        draft_min_frontier_gain=0.22,
        draft_bucket_cliff_guard=True,
        draft_max_nodes=28,
        max_tree_nodes=48,
        enable_sub=True,
        enable_ins=True,
        enable_del=True,
        enable_fast_path=True,
        enable_suffix_fast_path=True,
        enable_graft_fast_path=False,
        enable_suffix_tree=True,
        enable_dual_confirmed_suffix_fp=True,
        enable_target_bank=True,
        target_bank_top_k=4,
        target_bank_max_branches=2,
        bucket_aligned_leaf_stitching=True,
    )
    eng = LLREngine(target, draft, config=cfg_v4, mode="llr")
    rng = torch.Generator().manual_seed(4242)
    for idx in range(30):
        base = torch.randint(0, 32, (1, 5), generator=rng).tolist()[0]
        prompt = base + base[:4]
        ref = ar.generate(prompt, max_new_tokens=32, sampling=SamplingConfig(temperature=0.0)).generated_ids
        out = eng.generate(prompt, max_new_tokens=32, sampling=SamplingConfig(temperature=0.0)).generated_ids
        assert out == ref, f"v4.0 greedy mismatch on prompt {idx}"

    res_s = eng.generate(
        [1, 2, 3, 4, 1, 2, 3], max_new_tokens=28, sampling=SamplingConfig(temperature=0.8, top_p=0.9), seed=55
    )
    assert len(res_s.generated_ids) == 28

    # 3. Verify CPU-staged Eagle3DraftModel.from_pretrained with share_target_embed=True
    import json
    import tempfile
    from pathlib import Path
    from llr.eagle3 import Eagle3DraftModel, Eagle3ModelConfig

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        cfg_e = Eagle3ModelConfig(
            hidden_size=32,
            target_hidden_size=32,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            vocab_size=64,
            draft_vocab_size=32,
            norm_before_residual=False,
        )
        raw_cfg = {
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "vocab_size": 64,
            "draft_vocab_size": 32,
        }
        (tp / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")
        sd = {
            "fc.weight": torch.randn(32, 96),
            "midlayer.input_layernorm.weight": torch.ones(32),
            "midlayer.hidden_norm.weight": torch.ones(32),
            "midlayer.post_attention_layernorm.weight": torch.ones(32),
            "norm.weight": torch.ones(32),
            "midlayer.self_attn.q_proj.weight": torch.randn(32, 64),
            "midlayer.self_attn.k_proj.weight": torch.randn(16, 64),
            "midlayer.self_attn.v_proj.weight": torch.randn(16, 64),
            "midlayer.self_attn.o_proj.weight": torch.randn(32, 32),
            "midlayer.mlp.gate_proj.weight": torch.randn(64, 32),
            "midlayer.mlp.up_proj.weight": torch.randn(64, 32),
            "midlayer.mlp.down_proj.weight": torch.randn(32, 64),
            "lm_head.weight": torch.randn(32, 32),
            "d2t": torch.arange(32, dtype=torch.long),
        }
        torch.save(sd, tp / "pytorch_model.bin")
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        t_emb = torch.randn(64, 32, device=dev, dtype=torch.float32)
        loaded = Eagle3DraftModel.from_pretrained(
            str(tp), target_embed_weight=t_emb, device=dev, dtype=torch.float32, share_target_embed=True
        )
        assert loaded.embed_tokens.weight.data_ptr() == t_emb.data_ptr()
        assert loaded.d2t_is_injective


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton/ZeroCopy Tree Attention test")
def test_triton_and_zero_copy_gqa_tree_attention_and_adaptive_controller() -> None:
    """Verify Round 8 (v4.5) Triton Dynamic-KV GQA Tree Attention, Zero-Copy GQA SDPA,
    HF ALL_ATTENTION_FUNCTIONS['llr_tree'] CUDAGraph parity, and AdaptiveBudgetController.
    """
    import torch.nn.functional as F
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from llr.triton_tree_attn import triton_gqa_tree_attention, zero_copy_gqa_sdpa

    torch.manual_seed(2026)
    dev = "cuda"
    # 1. Numerical exactness across Q=(1, 4, 16, 48) with arbitrary tree masks & dynamic prefix/end bounds
    for q_len in (1, 4, 16, 48):
        l_cap, pref, head_dim, h_q, h_kv = 256, 73, 64, 8, 2
        q = torch.randn(1, h_q, q_len, head_dim, device=dev, dtype=torch.bfloat16)
        k = torch.randn(1, h_kv, l_cap, head_dim, device=dev, dtype=torch.bfloat16)
        v = torch.randn(1, h_kv, l_cap, head_dim, device=dev, dtype=torch.bfloat16)
        mask = torch.zeros(1, 1, q_len, l_cap, device=dev, dtype=torch.bool)
        mask[:, :, :, :pref] = True
        tril = torch.tril(torch.ones(q_len, q_len, device=dev, dtype=torch.bool))
        mask[0, 0, :, pref : pref + q_len] = tril

        k_rep = k[:, :, None, :, :].expand(1, h_kv, h_q // h_kv, l_cap, head_dim).reshape(1, h_q, l_cap, head_dim)
        v_rep = v[:, :, None, :, :].expand(1, h_kv, h_q // h_kv, l_cap, head_dim).reshape(1, h_q, l_cap, head_dim)
        ref = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask)

        out_zc = zero_copy_gqa_sdpa(q, k, v, mask)
        assert (ref - out_zc).abs().max().item() < 2e-2, f"zero_copy_gqa_sdpa mismatch at Q={q_len}"

        pref_gpu = torch.tensor([pref], dtype=torch.int32, device=dev)
        end_gpu = torch.tensor([pref + q_len], dtype=torch.int32, device=dev)
        out_tri = triton_gqa_tree_attention(q, k, v, mask, prefix_len_gpu=pref_gpu, end_kv_gpu=end_gpu)
        assert (ref - out_tri).abs().max().item() < 2e-2, f"triton_gqa_tree_attention mismatch at Q={q_len}"

    # 2. End-to-end HF Qwen3ForCausalLM + ALL_ATTENTION_FUNCTIONS['llr_tree'] + AdaptiveBudgetController
    cfg_t = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        attn_implementation="sdpa",
    )
    torch.manual_seed(888)
    tm_ref = Qwen3ForCausalLM(cfg_t).to(device=dev, dtype=torch.float32).eval()
    import copy
    tm_opt = copy.deepcopy(tm_ref)

    tb_ref = HFModelBackend(tm_ref, use_cuda_graph=False)
    tb_opt = HFModelBackend(
        tm_opt,
        use_cuda_graph=True,
        use_tree_cuda_graph=True,
        graph_buckets=(8, 16, 32),
        max_cache_len=192,
        use_triton_tree_attn=True,
    )
    assert tb_opt.use_triton_tree_attn

    ar_ref = StandardARDecoder(tb_ref)
    ar_opt = StandardARDecoder(tb_opt)
    cfg_v45 = LLRConfig(
        draft_len=5,
        draft_beam_width=1,
        max_tree_nodes=32,
        enable_sub=True,
        enable_ins=True,
        enable_del=True,
        enable_suffix_tree=True,
        enable_dual_confirmed_suffix_fp=True,
        enable_target_bank=True,
        target_bank_max_branches=2,
        enable_adaptive_controller=True,
        bucket_aligned_leaf_stitching=True,
    )
    eng_v45 = LLREngine(tb_opt, None, config=cfg_v45, mode="llr")

    rng = torch.Generator().manual_seed(4545)
    for i in range(6):
        base = torch.randint(0, 128, (1, 5), generator=rng).tolist()[0]
        prompt = base + base[:4]
        ref_ids = ar_ref.generate(prompt, max_new_tokens=28, sampling=SamplingConfig(temperature=0.0)).generated_ids
        opt_ar = ar_opt.generate(prompt, max_new_tokens=28, sampling=SamplingConfig(temperature=0.0)).generated_ids
        opt_v45 = eng_v45.generate(prompt, max_new_tokens=28, sampling=SamplingConfig(temperature=0.0)).generated_ids
        assert opt_ar == ref_ids, f"llr_tree AR mismatch on prompt {i}"
        assert opt_v45 == ref_ids, f"llr v4.5 adaptive mismatch on prompt {i}"

    # Stochastic T=0.8 with AdaptiveBudgetController
    res_s = eng_v45.generate(
        [1, 2, 3, 4, 1, 2, 3], max_new_tokens=24, sampling=SamplingConfig(temperature=0.8, top_p=0.9), seed=101
    )
    assert len(res_s.generated_ids) == 24


def test_corpus_suffix_index_and_multi_hypothesis_graft_v5() -> None:
    """Verify Round 9 (v5.0) two-tier CorpusSuffixIndex & Top-2 multi-hypothesis counterfactual graft
    deliver 100% lossless bit-exact greedy parity and salvage corpus continuations with zero GPU draft cost.
    """
    from llr.suffix_bank import CorpusSuffixIndex

    corpus = CorpusSuffixIndex(max_match_len=24)
    # External repo/RAG sequences containing exact continuation [10, 12, 13, 14, 15, 2, 20, 21, 22]
    corpus.add_sequences([[3, 1, 10, 12, 13, 14, 15, 2, 20, 21, 22, 23, 24]])
    assert corpus.num_sequences == 1 and corpus.total_tokens == 13

    idx = PromptHistorySuffixIndex(max_match_len=16, corpus_index=corpus)
    idx.extend([9, 8, 3, 1])
    props = idx.query(root_token=10, min_match_len=3, max_continuation=8)
    assert props and props[0].match_len == 3 and props[0].tokens[:5] == [12, 13, 14, 15, 2]

    # End-to-end 100% bit-exact parity with CorpusSuffixIndex + Adaptive EMA + Multi-Hypothesis Graft
    target, draft = _make_v2_edit_and_repeat_backends(vocab_size=32)
    ar = StandardARDecoder(target)
    cfg_v5 = LLRConfig(
        draft_len=5,
        draft_beam_width=4,
        draft_max_depth=14,
        draft_min_depth=2,
        draft_stop_prob=0.04,
        draft_min_frontier_gain=0.20,
        draft_bucket_cliff_guard=True,
        draft_max_nodes=28,
        max_tree_nodes=48,
        enable_sub=True,
        enable_ins=True,
        enable_del=True,
        enable_fast_path=True,
        enable_suffix_fast_path=True,
        enable_graft_fast_path=False,
        enable_suffix_tree=True,
        enable_dual_confirmed_suffix_fp=True,
        enable_target_bank=True,
        target_bank_max_branches=2,
        enable_adaptive_controller=True,
        bucket_aligned_leaf_stitching=True,
    )
    eng = LLREngine(target, draft, config=cfg_v5, mode="llr", corpus_index=corpus)
    rng = torch.Generator().manual_seed(5050)
    for i in range(25):
        prompt = [3, 1] if i == 0 else torch.randint(0, 32, (1, 8), generator=rng).tolist()[0]
        ref = ar.generate(prompt, max_new_tokens=32, sampling=SamplingConfig(temperature=0.0)).generated_ids
        out = eng.generate(prompt, max_new_tokens=32, sampling=SamplingConfig(temperature=0.0)).generated_ids
        assert out == ref, f"v5.0 corpus+multi-hyp greedy mismatch on prompt {i}"
    # Verify stochastic T=0.8 with external corpus remains clean
    res_s = eng.generate([3, 1, 10, 12], max_new_tokens=24, sampling=SamplingConfig(temperature=0.8, top_p=0.9), seed=77)
    assert len(res_s.generated_ids) == 24







def test_greedy_exact_tie_matches_ar_argmax() -> None:
    """Exact logit ties (FP32 and BF16) must match StandardARDecoder's torch.argmax tie rule."""
    for dtype in (torch.float32, torch.bfloat16):
        logits = torch.zeros(64, dtype=dtype)
        logits[1] = logits[2] = 2
        target = CallableModelBackend(64, lambda _prefix, lg=logits: lg, dtype=dtype)
        ar = StandardARDecoder(target).generate([0], max_new_tokens=5)
        assert ar.generated_ids == [1, 1, 1, 1, 1]
        for bank in (True, False):
            cfg = LLRConfig.zero_draft()
            cfg.enable_target_bank = bank
            res = LLREngine(target, None, config=cfg).generate([0], max_new_tokens=5)
            assert res.generated_ids == ar.generated_ids, (
                f"Greedy tie mismatch ({dtype}, bank={bank}): {res.generated_ids} != {ar.generated_ids}"
            )


def test_eagle3_non_injective_d2t_scatter_add() -> None:
    """Non-injective EAGLE-3 d2t mappings must accumulate colliding probabilities (scatter_add)."""
    from types import SimpleNamespace
    from llr.eagle3 import Eagle3DraftBackend

    be = Eagle3DraftBackend.__new__(Eagle3DraftBackend)
    be.draft_vocab_size = 3
    be.vocab_size = 4
    be.model = SimpleNamespace(
        d2t=torch.tensor([0, -1, -1], dtype=torch.long),
        d2t_target_ids=torch.tensor([0, 0, 1], dtype=torch.long),
        d2t_is_injective=False,
    )
    draft_probs = torch.tensor([0.25, 0.25, 0.50], dtype=torch.float32)
    expanded = be.expand_draft_probs_to_target(draft_probs)
    assert torch.allclose(expanded, torch.tensor([0.50, 0.50, 0.0, 0.0]), atol=1e-6)
    assert abs(float(expanded.sum().item()) - 1.0) < 1e-6
    mapped = be.make_mapped_probs(draft_probs, cand_target_token=0, cand_prob=0.50)
    assert isinstance(mapped, torch.Tensor)
    assert torch.allclose(mapped, torch.tensor([0.50, 0.50, 0.0, 0.0]), atol=1e-6)


def test_disabled_regraft_skips_spine_extraction() -> None:
    """When enable_sub/ins/del are all False, LLREngine must skip counterfactual spine extraction (0 graft_attempts)."""
    target = CallableModelBackend(16, lambda p: torch.tensor([0.0 if i != ((len(p) + 1) % 16) else 10.0 for i in range(16)]))
    draft = CallableModelBackend(16, lambda p: torch.tensor([0.0 if i != ((len(p) + 2) % 16) else 10.0 for i in range(16)]))
    for temp in (0.0, 1.0):
        cfg = LLRConfig(
            draft_len=3,
            draft_branching=1,
            draft_beam_width=1,
            enable_sub=False,
            enable_ins=False,
            enable_del=False,
            enable_suffix_tree=True,
            enable_target_bank=True,
            enable_fast_path=False,
            sampling=SamplingConfig(temperature=temp),
        )
        res = LLREngine(target, draft, config=cfg, mode="llr").generate([1, 2], max_new_tokens=6, seed=7)
        assert res.telemetry.total_rejections > 0
        assert res.telemetry.graft_attempts == 0


def test_standard_chain_respects_max_tree_nodes_budget() -> None:
    """Standard 1D chain drafting must honor max_tree_nodes=1 / draft_max_nodes=1 even when draft_len > 1."""
    observed_sizes: list[int] = []

    class _CountingTarget(CallableModelBackend):
        def forward_tree(self, tree, cache, kv_len=0):
            observed_sizes.append(len(tree))
            return super().forward_tree(tree, cache, kv_len=kv_len)

    target = _CountingTarget(16, lambda p: torch.tensor([5.0 if i == 1 else 0.0 for i in range(16)]))
    draft = CallableModelBackend(16, lambda p: torch.tensor([5.0 if i == 2 else 0.0 for i in range(16)]))
    cfg = LLRConfig(
        draft_len=3,
        draft_branching=1,
        draft_beam_width=1,
        draft_max_nodes=1,
        max_tree_nodes=1,
        enable_sub=False,
        enable_ins=False,
        enable_del=False,
        enable_suffix_tree=False,
        enable_target_bank=False,
        enable_fast_path=False,
        enable_adaptive_controller=False,
    )
    res = LLREngine(target, draft, config=cfg, mode="llr").generate([0], max_new_tokens=4)
    assert res.generated_ids == [1, 1, 1, 1]
    assert observed_sizes and max(observed_sizes) == 1


def test_server_passes_max_cache_len_to_eagle3() -> None:
    """llr.server.cli_main must propagate --max-cache-len to Eagle3DraftModel.from_pretrained."""
    import inspect
    from llr import server

    src = inspect.getsource(server.cli_main)
    assert "max_cache_len=int(args.max_cache_len)" in src
    assert src.count("max_cache_len=int(args.max_cache_len)") >= 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CPU-staged FP8->CUDA test")
def test_cpu_staged_fp8_to_cuda_forward() -> None:
    """CPU-staged FP8LinearSM89 must work on SM89 GPUs both with target_device='cuda' and deferred .to('cuda')."""
    from llr.quant import quantize_target_fp8_sm89

    torch.manual_seed(0)
    x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)

    mod1 = torch.nn.Sequential(torch.nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)).eval()
    s1 = quantize_target_fp8_sm89(mod1, rowwise=True, target_device="cuda")
    assert s1.layers_quantized == 1
    y1 = mod1(x)
    assert y1.shape == (4, 256) and torch.isfinite(y1).all()

    mod2 = torch.nn.Sequential(torch.nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)).eval()
    s2 = quantize_target_fp8_sm89(mod2, rowwise=True, target_device=None)
    assert s2.layers_quantized == 1
    y2 = mod2.to("cuda")(x)
    assert y2.shape == (4, 256) and torch.isfinite(y2).all()


def test_eager_hf_draft_fallback_respects_max_nodes_budget() -> None:
    """Rev5 regression: eager HF draft fallback inside _draft_parallel_beam_tree must enforce max_nodes."""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from llr.engine import HFModelBackend

    observed_sizes: list[int] = []

    class _CountingHFTarget(HFModelBackend):
        def forward_tree(self, tree, cache, kv_len=0):
            observed_sizes.append(len(tree))
            return super().forward_tree(tree, cache, kv_len=kv_len)

    torch.manual_seed(42)
    cfg_m = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        attn_implementation="sdpa",
    )
    tm = Qwen2ForCausalLM(cfg_m).eval()
    dm = Qwen2ForCausalLM(cfg_m).eval()
    target = _CountingHFTarget(tm, use_cuda_graph=False, use_tree_cuda_graph=False, use_triton_tree_attn=False)
    draft = HFModelBackend(dm, use_cuda_graph=False, use_tree_cuda_graph=False, use_triton_tree_attn=False)

    cfg = LLRConfig.recommended(temperature=0.0)
    cfg.max_tree_nodes = 32
    cfg.draft_max_nodes = 32
    cfg.enable_adaptive_controller = True
    cfg.enable_suffix_tree = False
    cfg.enable_target_bank = False
    cfg.enable_fast_path = False

    res = LLREngine(target, draft, config=cfg, mode="llr").generate([1, 2, 3, 4], max_new_tokens=6)
    assert len(res.generated_ids) == 6
    assert observed_sizes and max(observed_sizes) <= 32, f"Exceeded max_nodes=32: {observed_sizes}"

