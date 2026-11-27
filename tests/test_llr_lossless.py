"""Comprehensive end-to-end lossless tests (T=0 bit-exact across 50+ prompts + T>0 distribution exactness)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.stats import chisquare

from llr.config import EditGateConfig, LLRConfig, SamplingConfig
from llr.engine import CallableModelBackend, LLREngine, StandardARDecoder


def _make_edit_scenario_backends(vocab_size: int = 32):
    """Build deterministic target/draft backends exercising Sub, Ins, Del, and Fast-Path."""

    def target_logits_fn(prefix: list[int]) -> torch.Tensor:
        # Target sequence grammar after prompt:
        # Context-driven deterministic chain with local synonym/ins/del perturbations vs draft
        logits = torch.full((vocab_size,), -12.0, dtype=torch.float32)
        last = prefix[-1]
        prev2 = prefix[-2] if len(prefix) >= 2 else -1

        if last == 1:
            nxt = 10  # Sub: draft predicts 11, target wants 10; both continue -> 12 -> 13 -> 14 -> 15
        elif last in (10, 11):
            nxt = 12
        elif last == 12:
            nxt = 13
        elif last == 13:
            nxt = 14
        elif last == 14:
            nxt = 15
        elif last == 15:
            nxt = 2  # Triggers Insertion case next
        elif last == 2:
            nxt = 20  # Target inserts 20 before draft's 21 -> 22 -> 23 -> 24
        elif last == 20:
            nxt = 21
        elif last == 21:
            nxt = 22
        elif last == 22:
            nxt = 23
        elif last == 23:
            nxt = 24
        elif last == 24:
            nxt = 3  # Triggers Deletion case next
        elif last == 3:
            nxt = 25  # Draft predicts extra token 29 -> 25 -> 26 -> 27; target skips 29 -> 25!
        elif last == 29:
            nxt = 25
        elif last == 25:
            nxt = 26
        elif last == 26:
            nxt = 27
        elif last == 27:
            nxt = 28
        else:
            nxt = (last * 7 + prev2 * 3 + 5) % vocab_size

        logits[nxt] = 10.0
        logits[(nxt + 1) % vocab_size] = 2.0
        return logits

    def draft_logits_fn(prefix: list[int]) -> torch.Tensor:
        logits = torch.full((vocab_size,), -12.0, dtype=torch.float32)
        last = prefix[-1]
        prev2 = prefix[-2] if len(prefix) >= 2 else -1

        if last == 1:
            nxt = 11  # Sub mismatch (target=10)
        elif last in (10, 11):
            nxt = 12
        elif last == 12:
            nxt = 13
        elif last == 13:
            nxt = 14
        elif last == 14:
            nxt = 16  # Intentional tail mismatch so free correction token 15 gets tested!
        elif last == 2:
            nxt = 21  # Ins mismatch (target inserts 20 before 21)
        elif last == 21:
            nxt = 22
        elif last == 22:
            nxt = 23
        elif last == 23:
            nxt = 24
        elif last == 3:
            nxt = 29  # Del mismatch (draft inserts extra 29 before 25 -> 26 -> 27)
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

        logits[nxt] = 10.0
        logits[(nxt + 2) % vocab_size] = 2.0
        return logits

    emb = torch.randn((vocab_size, 16), generator=torch.Generator().manual_seed(7))
    # Make (10, 11) high cosine sim for EditGate
    emb[11] = emb[10] + 0.05 * torch.randn(16, generator=torch.Generator().manual_seed(8))
    target = CallableModelBackend(vocab_size=vocab_size, logits_fn=target_logits_fn, embed_weight=emb)
    draft = CallableModelBackend(vocab_size=vocab_size, logits_fn=draft_logits_fn, embed_weight=emb)
    return target, draft


def test_llr_50_prompts_greedy_bit_exact_and_telemetry() -> None:
    """Assert 100.0% bit-exact match vs StandardAR across 55 diverse prompts and all modes."""
    target, draft = _make_edit_scenario_backends(vocab_size=32)
    ar = StandardARDecoder(target)

    # 55 diverse prompts covering Sub (1), Ins (2), Del (3), and general transitions
    prompts: list[list[int]] = []
    rng = torch.Generator().manual_seed(99)
    for i in range(55):
        head = [int(x) for x in torch.randint(0, 32, (4,), generator=rng).tolist()]
        if i % 4 == 0:
            head.append(1)
        elif i % 4 == 1:
            head.append(2)
        elif i % 4 == 2:
            head.append(3)
        else:
            head.append(int(i % 32))
        prompts.append(head)

    configs = [
        ("std_sd", LLRConfig(draft_len=5, draft_branching=1)),
        ("tree_sd", LLRConfig(draft_len=5, draft_branching=2)),
        (
            "llr",
            LLRConfig(
                draft_len=5,
                draft_branching=1,
                enable_sub=True,
                enable_ins=True,
                enable_del=True,
                enable_fast_path=True,
                edit_gate=EditGateConfig(min_spine_len=3, max_mean_entropy=2.0),
            ),
        ),
        (
            "llr",
            LLRConfig(
                draft_len=5,
                draft_branching=2,
                enable_sub=True,
                enable_ins=True,
                enable_del=True,
                enable_fast_path=True,
                edit_gate=EditGateConfig(min_spine_len=3, max_mean_entropy=2.0),
            ),
        ),
    ]

    total_salvaged_sub = 0
    total_salvaged_ins = 0
    total_salvaged_del = 0
    total_fast_path_hits = 0

    for idx, prompt in enumerate(prompts):
        ar_res = ar.generate(prompt, max_new_tokens=28, sampling=SamplingConfig(temperature=0.0))
        for mode, cfg in configs:
            eng = LLREngine(target, draft, config=cfg, mode=mode)
            res = eng.generate(prompt, max_new_tokens=28, sampling=SamplingConfig(temperature=0.0))
            assert res.generated_ids == ar_res.generated_ids, (
                f"Greedy bit-exact mismatch on prompt {idx} ({mode}): "
                f"got {res.generated_ids} vs AR {ar_res.generated_ids}"
            )
            if mode == "llr" and cfg.draft_branching == 1:
                total_salvaged_sub += res.telemetry.salvaged_by_lineage["sub"]
                total_salvaged_ins += res.telemetry.salvaged_by_lineage["ins"]
                total_salvaged_del += res.telemetry.salvaged_by_lineage["del"]
                total_fast_path_hits += res.telemetry.fast_path_hits

    # Verify all three edit alignments (Sub, Ins, Del) and Fast-Path actually fired and salvaged tokens!
    assert total_salvaged_sub > 0, "Expected Substitution graft to salvage tokens"
    assert total_salvaged_ins > 0, "Expected Insertion graft to salvage tokens"
    assert total_salvaged_del > 0, "Expected Deletion graft to salvage tokens"
    assert total_fast_path_hits > 0, "Expected Fast-Path bypass to hit"


def test_llr_end_to_end_stochastic_distribution_exactness() -> None:
    """Statistical chi-square test of full multi-step LLR vs StandardAR at T>0."""
    V = 4
    # Build stationary Markov chain target & slightly mismatched draft with occasional Del/Ins triggers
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

    def target_fn(prefix: list[int]) -> torch.Tensor:
        return torch.log(target_trans[prefix[-1]] + 1e-12)

    def draft_fn(prefix: list[int]) -> torch.Tensor:
        return torch.log(draft_trans[prefix[-1]] + 1e-12)

    target = CallableModelBackend(vocab_size=V, logits_fn=target_fn)
    draft = CallableModelBackend(vocab_size=V, logits_fn=draft_fn)

    sampling = SamplingConfig(temperature=1.0)
    cfg = LLRConfig(
        draft_len=4,
        draft_branching=2,
        max_spine_len=4,
        enable_sub=True,
        enable_ins=True,
        enable_del=True,
        enable_fast_path=True,
        use_cf_probs_sampling=True,
        edit_gate=EditGateConfig(min_spine_len=2, max_mean_entropy=5.0),
        sampling=sampling,
    )
    engine = LLREngine(target, draft, config=cfg, mode="llr")

    # Exact theoretical joint distribution over 2-token sequences (y1, y2) given prompt=[0]
    p_y1_y2 = np.zeros(V * V, dtype=np.float64)
    t_np = target_trans.numpy().astype(np.float64)
    t_np = t_np / t_np.sum(axis=1, keepdims=True)
    for y1 in range(V):
        for y2 in range(V):
            p_y1_y2[y1 * V + y2] = t_np[0, y1] * t_np[y1, y2]
    p_y1_y2 /= p_y1_y2.sum()

    n_trials = 14000
    obs_counts = np.zeros(V * V, dtype=np.int64)
    # Check joint distribution of (y2, y3) across multi-step rejections, grafting, and fast-path
    p_y2_y3 = np.zeros(V * V, dtype=np.float64)
    for y2 in range(V):
        p_y2 = sum(t_np[0, y1] * t_np[y1, y2] for y1 in range(V))
        for y3 in range(V):
            p_y2_y3[y2 * V + y3] = p_y2 * t_np[y2, y3]
    p_y2_y3 /= p_y2_y3.sum()

    obs_y2_y3 = np.zeros(V * V, dtype=np.int64)
    for s in range(n_trials):
        res = engine.generate([0], max_new_tokens=4, sampling=sampling, seed=10000 + s)
        y1, y2, y3, _y4 = res.generated_ids
        obs_counts[y1 * V + y2] += 1
        obs_y2_y3[y2 * V + y3] += 1

    stat1, p1 = chisquare(f_obs=obs_counts, f_exp=p_y1_y2 * n_trials)
    assert p1 > 0.001, f"(y1, y2) chi-square failed: stat={stat1:.2f}, p={p1:.6g}"

    stat2, p2 = chisquare(f_obs=obs_y2_y3, f_exp=p_y2_y3 * n_trials)
    assert p2 > 0.001, f"(y2, y3) chi-square failed after grafting: stat={stat2:.2f}, p={p2:.6g}"
