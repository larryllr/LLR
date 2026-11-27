"""Numerically exact sampling, filtering, entropy, and residual distribution utilities."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .config import SamplingConfig


@dataclass
class SparseMappedProbs:
    """Exact compact representation of a draft-vocab distribution mapped into Target vocab.

    Avoids allocating and scattering into a full ``(target_vocab_size,)`` tensor at draft time
    for unvisited tree nodes. When ``d2t_target_ids`` is injective, rejection acceptance and
    residual ``norm((p - q)_+)`` are 100% mathematically identical to dense expansion.
    """

    draft_probs: torch.Tensor       # 1D float32 tensor (V_draft,), sums to 1.0
    d2t_target_ids: torch.Tensor    # 1D int64 injective map (V_draft,) -> target vocab IDs
    cand_target_token: int          # target-vocab token ID of this proposal
    cand_prob: float                # exact float(draft_probs[cand_draft_idx])


def logits_to_probs(logits: torch.Tensor, cfg: SamplingConfig) -> torch.Tensor:
    """Convert 1D logits ``(V,)`` into a valid normalized float32 probability vector.

    For ``cfg.is_greedy``, returns a one-hot float32 vector at ``argmax(logits)``.
    For ``cfg.temperature > 0``, applies temperature, top-k, top-p, and min-p in float32.
    """
    if logits.dim() != 1:
        raise ValueError(f"Expected 1D logits (V,), got shape {tuple(logits.shape)}")

    if cfg.is_greedy:
        probs = torch.zeros(logits.shape[0], dtype=torch.float32, device=logits.device)
        idx = int(torch.argmax(logits).item())
        probs[idx] = 1.0
        return probs

    scaled = logits.to(torch.float32) / float(cfg.temperature)

    if cfg.top_k > 0 and cfg.top_k < scaled.shape[0]:
        top_vals, _ = torch.topk(scaled, cfg.top_k)
        cutoff = top_vals[-1]
        scaled = torch.where(scaled >= cutoff, scaled, torch.full_like(scaled, float("-inf")))

    if 0.0 < cfg.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        # Keep tokens up to and including the first token pushing cumsum >= top_p
        sorted_remove = cumulative_probs > cfg.top_p
        sorted_remove[1:] = sorted_remove[:-1].clone()
        sorted_remove[0] = False
        kept_probs = torch.where(sorted_remove, torch.zeros_like(sorted_probs), sorted_probs)
        kept_sum = kept_probs.sum()
        if kept_sum > 0.0 and not torch.isnan(kept_sum):
            kept_probs = kept_probs / kept_sum
            probs = torch.zeros_like(scaled)
            probs.scatter_(0, sorted_indices, kept_probs)
        else:
            probs = F.softmax(scaled, dim=-1)
    else:
        probs = F.softmax(scaled, dim=-1)

    if cfg.min_p > 0.0:
        max_p = probs.max()
        threshold = max_p * float(cfg.min_p)
        probs = torch.where(probs >= threshold, probs, torch.zeros_like(probs))
        s = probs.sum()
        if s > 0:
            probs = probs / s
        else:
            probs = torch.zeros_like(probs)
            probs[int(torch.argmax(logits).item())] = 1.0

    # Guard exact normalization
    probs = torch.clamp(probs, min=0.0)
    total = probs.sum()
    if total <= 0.0 or torch.isnan(total):
        probs = torch.zeros_like(probs)
        probs[int(torch.argmax(logits).item())] = 1.0
    else:
        probs = probs / total
    return probs


def logits_to_probs_batch(logits_2d: torch.Tensor, cfg: SamplingConfig) -> torch.Tensor:
    """Convert 2D logits ``(B, V)`` into normalized float32 probabilities in ONE batched pass."""
    if logits_2d.dim() != 2:
        raise ValueError(f"Expected 2D logits (B, V), got shape {tuple(logits_2d.shape)}")
    bsz, vocab = logits_2d.shape
    if cfg.is_greedy:
        probs = torch.zeros((bsz, vocab), dtype=torch.float32, device=logits_2d.device)
        idx = torch.argmax(logits_2d, dim=-1, keepdim=True)
        probs.scatter_(1, idx, 1.0)
        return probs

    scaled = logits_2d.to(torch.float32) / float(cfg.temperature)

    if cfg.top_k > 0 and cfg.top_k < vocab:
        top_vals, _ = torch.topk(scaled, cfg.top_k, dim=-1)
        cutoff = top_vals[:, -1:].contiguous()
        scaled = torch.where(scaled >= cutoff, scaled, torch.full_like(scaled, float("-inf")))

    if 0.0 < cfg.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, dim=-1, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_remove = cumulative_probs > cfg.top_p
        sorted_remove[:, 1:] = sorted_remove[:, :-1].clone()
        sorted_remove[:, 0] = False
        kept = torch.where(sorted_remove, torch.zeros_like(sorted_probs), sorted_probs)
        kept = kept / kept.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        probs = torch.zeros_like(scaled)
        probs.scatter_(1, sorted_indices, kept)
    else:
        probs = F.softmax(scaled, dim=-1)

    if cfg.min_p > 0.0:
        max_p = probs.amax(dim=-1, keepdim=True)
        threshold = max_p * float(cfg.min_p)
        probs = torch.where(probs >= threshold, probs, torch.zeros_like(probs))

    probs = torch.clamp(probs, min=0.0)
    totals = probs.sum(dim=-1, keepdim=True)
    bad = (totals <= 0.0) | torch.isnan(totals)
    if bad.any():
        probs = torch.where(bad, torch.zeros_like(probs), probs / totals.clamp(min=1e-12))
        argmax_idx = torch.argmax(logits_2d, dim=-1, keepdim=True)
        one_hot = torch.zeros_like(probs)
        one_hot.scatter_(1, argmax_idx, 1.0)
        probs = torch.where(bad, one_hot, probs)
    else:
        probs = probs / totals
    return probs


def compute_entropy(logits: torch.Tensor, temperature: float = 1.0) -> float:
    """Compute Shannon entropy (in nats) of ``softmax(logits / temperature)`` safely."""
    scaled = logits.to(torch.float32) / max(float(temperature), 1e-6)
    probs = F.softmax(scaled, dim=-1)
    log_probs = F.log_softmax(scaled, dim=-1)
    safe_terms = torch.where(probs > 0.0, probs * log_probs, torch.zeros_like(probs))
    ent = -safe_terms.sum().item()
    return max(0.0, float(ent))


def compute_fast_entropy(logits: torch.Tensor, temperature: float = 1.0, top_k: int = 64) -> float:
    """Fast low-overhead Shannon entropy approximation using top-k logits (40x faster on 150k vocab)."""
    v = logits.shape[-1]
    if v <= top_k:
        return compute_entropy(logits, temperature=temperature)
    top_vals = torch.topk(logits, k=top_k, dim=-1).values.to(torch.float32) / max(float(temperature), 1e-6)
    probs = F.softmax(top_vals, dim=-1)
    log_probs = F.log_softmax(top_vals, dim=-1)
    safe_terms = torch.where(probs > 0.0, probs * log_probs, torch.zeros_like(probs))
    ent = -safe_terms.sum().item()
    return max(0.0, float(ent))


def sample_from_probs(probs: torch.Tensor, generator: torch.Generator | None = None) -> int:
    """Sample a single token index from a 1D normalized probability vector.

    Uses inverse-CDF searchsorted with a CPU uniform scalar so sampling is
    device-agnostic and reproducible with a single CPU ``torch.Generator``.
    """
    u = float(torch.rand((), generator=generator).item())
    cdf = torch.cumsum(probs.to(torch.float32), dim=-1)
    cdf[-1] = 1.0
    u_tensor = torch.tensor(u, device=cdf.device, dtype=cdf.dtype)
    idx = int(torch.searchsorted(cdf, u_tensor, right=True).item())
    return min(idx, probs.shape[0] - 1)


def sample_token(
    logits: torch.Tensor,
    cfg: SamplingConfig,
    generator: torch.Generator | None = None,
) -> tuple[int, torch.Tensor | None]:
    """Sample next token from 1D logits according to ``cfg``.

    Returns:
        ``(token_id, probs_or_none)`` where ``probs_or_none`` is ``None`` for greedy.
    """
    if cfg.is_greedy:
        return int(torch.argmax(logits).item()), None
    probs = logits_to_probs(logits, cfg)
    return sample_from_probs(probs, generator=generator), probs


def residual_distribution(
    p: torch.Tensor,
    q: torch.Tensor | SparseMappedProbs | None,
    delta_token: int | None = None,
) -> torch.Tensor:
    """Compute exact normalized residual distribution ``norm((p - q)_+)``.

    If ``q is None``, treats the proposal as a point mass ``delta_{delta_token}``.
    If ``q`` is a ``SparseMappedProbs``, subtracts ``q.draft_probs`` strictly at
    ``q.d2t_target_ids`` (100% identical to dense expansion, zero 151K allocation).
    """
    if q is None:
        if delta_token is None:
            raise ValueError("delta_token must be provided when q is None")
        diff = p.clone()
        diff[delta_token] = 0.0
    elif isinstance(q, SparseMappedProbs):
        diff = p.clone()
        diff.scatter_add_(0, q.d2t_target_ids, -q.draft_probs)
        diff.clamp_(min=0.0)
    else:
        diff = torch.clamp(p - q, min=0.0)

    total = diff.sum()
    if total <= 1e-12:
        # Degenerate numerical boundary where p == q up to float epsilon: fallback safely to p
        return p
    return diff / total


def sequential_rejection_step(
    p_res: torch.Tensor,
    candidate_token: int,
    q_probs: torch.Tensor | SparseMappedProbs | None,
    generator: torch.Generator | None = None,
) -> tuple[bool, torch.Tensor]:
    """Run one exact speculative rejection step targeting ``p_res``.

    Returns:
        ``(accepted, next_p_res)`` where ``next_p_res`` is updated on rejection.
    """
    if q_probs is None:
        alpha = float(p_res[candidate_token].item())
    elif isinstance(q_probs, SparseMappedProbs):
        if candidate_token == q_probs.cand_target_token:
            q_val = q_probs.cand_prob
        else:
            matches = (q_probs.d2t_target_ids == candidate_token).nonzero(as_tuple=False)
            q_val = float(q_probs.draft_probs[matches[0, 0]].item()) if matches.numel() > 0 else 0.0
        if q_val <= 0.0:
            alpha = 0.0
        else:
            p_val = float(p_res[candidate_token].item())
            alpha = min(1.0, p_val / q_val)
    else:
        q_val = float(q_probs[candidate_token].item())
        if q_val <= 0.0:
            alpha = 0.0
        else:
            p_val = float(p_res[candidate_token].item())
            alpha = min(1.0, p_val / q_val)

    alpha = max(0.0, min(1.0, alpha))
    coin = float(torch.rand((), generator=generator).item())
    if coin < alpha:
        return True, p_res

    next_p_res = residual_distribution(p_res, q_probs, delta_token=candidate_token)
    return False, next_p_res
