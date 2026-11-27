"""Strictly-causal Online EMA Adaptive Budget Controller for LLR (100% lossless).

Observes past committed acceptance lengths (``tau_step``) and automatically tunes the
next step's draft tree budget, depth cap, expected-gain stopping threshold, and Target
CUDA-Graph bucket cliff guard across both greedy (T=0) and stochastic (T>0) regimes.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import LLRConfig, SamplingConfig


@dataclass
class StepBudget:
    """Per-step dynamically adapted speculative budget (100% causal -> 100% lossless)."""

    max_tree_nodes: int
    draft_max_nodes: int
    draft_max_depth: int
    draft_min_depth: int
    draft_min_frontier_gain: float
    draft_bucket_cliff_guard: bool


class AdaptiveBudgetController:
    """Online EMA acceptance tracker adjusting tree/draft budgets without per-task manual tuning."""

    def __init__(
        self,
        config: LLRConfig,
        sampling: SamplingConfig,
        ema_alpha: float = 0.28,
    ) -> None:
        self.cfg = config
        self.is_greedy = sampling.is_greedy
        self.ema_alpha = float(ema_alpha)
        self.tau_ema: float = 4.0 if self.is_greedy else 3.2
        self.reject_streak: int = 0
        self.steps: int = 0

    def observe(self, emitted_count: int, had_rejection: bool) -> None:
        """Update online acceptance EMA strictly AFTER committing a verified step."""
        self.steps += 1
        tau_step = float(max(1, emitted_count))
        if self.steps == 1:
            self.tau_ema = tau_step
        else:
            self.tau_ema = (1.0 - self.ema_alpha) * self.tau_ema + self.ema_alpha * tau_step
        if had_rejection and emitted_count <= 2:
            self.reject_streak += 1
        else:
            self.reject_streak = 0

    def next_budget(self, max_step_depth: int) -> StepBudget:
        """Compute optimal tree/draft budget for the upcoming verification step."""
        base_tree = int(self.cfg.max_tree_nodes)
        base_draft_nodes = int(self.cfg.draft_max_nodes)
        base_max_depth = int(self.cfg.draft_max_depth or self.cfg.draft_len)
        base_min_depth = int(self.cfg.draft_min_depth)
        base_gain = float(self.cfg.draft_min_frontier_gain or 0.22)

        if not self.is_greedy:
            # Stochastic (T>0): compact B=32 tree avoids B=48 verify tax & reduces 32K sort calls
            if self.tau_ema < 3.8:
                eff_tree = min(base_tree, 32)
                eff_dnodes = min(base_draft_nodes, 22)
                eff_depth = min(base_max_depth, 10, max_step_depth)
                eff_gain = max(base_gain, 0.25)
                cliff = True
            else:
                eff_tree = min(base_tree, 48)
                eff_dnodes = min(base_draft_nodes, 28)
                eff_depth = min(base_max_depth, 12, max_step_depth)
                eff_gain = max(0.18, base_gain * 0.85)
                cliff = True
            return StepBudget(
                max_tree_nodes=eff_tree,
                draft_max_nodes=eff_dnodes,
                draft_max_depth=max(0, eff_depth),
                draft_min_depth=min(max(1, base_min_depth), max(1, eff_depth)),
                draft_min_frontier_gain=eff_gain,
                draft_bucket_cliff_guard=cliff,
            )

        # Greedy (T=0): 3-regime adaptive controller (calibrated from Round 8 L4 telemetry)
        if self.tau_ema < 2.5 or self.reject_streak >= 3:
            # Hard / uncertain regime: keep tree compact (B<=32, guard B16 cliff), stop early
            eff_tree = min(base_tree, 32)
            eff_dnodes = min(base_draft_nodes, 22)
            eff_depth = min(base_max_depth, 9, max_step_depth)
            eff_gain = max(base_gain, 0.26)
            cliff = True
        elif self.tau_ema >= 5.0:
            # Cruise / high-acceptance regime (code, templates, long repeats): shoot deep!
            eff_tree = base_tree
            eff_dnodes = min(max(base_draft_nodes, 34), max(1, base_tree - 10))
            eff_depth = min(max(base_max_depth, 16), max_step_depth)
            eff_gain = min(base_gain, 0.15)
            cliff = False
        else:
            # Balanced medium regime (preserves full 48-slot multi-source overlay on SpecBench)
            eff_tree = base_tree
            eff_dnodes = base_draft_nodes
            eff_depth = min(base_max_depth, max_step_depth)
            eff_gain = base_gain
            cliff = bool(self.cfg.draft_bucket_cliff_guard)

        return StepBudget(
            max_tree_nodes=eff_tree,
            draft_max_nodes=eff_dnodes,
            draft_max_depth=max(0, eff_depth),
            draft_min_depth=min(max(1, base_min_depth), max(1, eff_depth)),
            draft_min_frontier_gain=eff_gain,
            draft_bucket_cliff_guard=cliff,
        )
