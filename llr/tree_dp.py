"""Pillar 2: Hardware-Calibrated Sequoia-Style Online DP Tree Optimizer (100% Lossless).

Given the target hardware's actual verification latency curve ``T(B16), T(B32), T(B48)``
(calibrated automatically in <50 ms or supplied per precision tier BF16/FP8/INT4) and
strictly-causal per-node acceptance priors ``p_hat(u)``, selects the optimal CUDA-Graph
verification bucket ``B*`` and pruned subtree ``T* subseteq T`` maximizing expected
wall-clock throughput:

    TPS(B) = (1 + sum_{u in T_B} p_hat(u)) / (T_draft + T_verify(B))

Because node priorities and pruning depend strictly on causal draft/suffix/bank/spine
priors computed *before* Target verification, the resulting verification tree preserves
100% mathematical losslessness for both greedy (T=0) and stochastic (T>0) decoding.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from .tree import DraftTree, Lineage


@dataclass
class HardwareLatencyProfile:
    """Measured per-pass verification latency (ms) across CUDA-Graph buckets."""

    bucket_ms: dict[int, float] = field(
        default_factory=lambda: {16: 68.5, 32: 75.1, 48: 77.2}
    )
    draft_ms_per_step: float = 1.9

    @classmethod
    def for_l4_fp8(cls) -> "HardwareLatencyProfile":
        return cls(bucket_ms={16: 46.7, 32: 48.9, 48: 51.3}, draft_ms_per_step=1.9)

    @classmethod
    def for_l4_int4(cls) -> "HardwareLatencyProfile":
        return cls(bucket_ms={16: 32.0, 32: 34.5, 48: 37.0}, draft_ms_per_step=1.9)

    def latency_for(self, num_nodes: int) -> tuple[int, float]:
        """Return ``(selected_bucket, verify_ms)`` for a tree of ``num_nodes``."""
        for b in sorted(self.bucket_ms):
            if num_nodes <= b:
                return b, self.bucket_ms[b]
        top_b = max(self.bucket_ms)
        return top_b, self.bucket_ms[top_b]


# Empirically calibrated causal acceptance priors per non-draft lineage when exact draft
# cumulative probabilities are unavailable (e.g., Suffix / 3-gram Bank / Counterfactual Spine).
_DEFAULT_LINEAGE_PRIOR: dict[Lineage, float] = {
    "suffix": 0.82,
    "bank": 0.42,
    "sub": 0.48,
    "ins": 0.30,
    "del": 0.40,
    "draft": 0.55,
}


@dataclass
class DPTreeDecision:
    """Optimal bucket & expected throughput chosen by ``HardwareDPTreeOptimizer``."""

    selected_bucket: int
    kept_nodes: int
    expected_tau: float
    expected_tps: float
    pruned_count: int


class HardwareDPTreeOptimizer:
    """Hardware-calibrated optimal bucket selector & causal marginal-gain tree pruner.

    Works seamlessly in two roles:
    1. **Post-construction optimal bucket pruning**: Given a candidate multi-source
       ``DraftTree`` (up to 48 nodes) and optional per-node cumulative acceptance estimates,
       finds the prefix-closed subtree ``T_B*`` and CUDA-Graph bucket ``B* in buckets``
       maximizing ``(1 + E[accepted]) / (T_draft + T_verify(B*))``.
    2. **Pre-draft bucket-cliff guard**: Advises whether expanding past a bucket boundary
       (e.g., 16 -> 32 or 32 -> 48) yields positive marginal tokens/sec given the hardware
       latency cliff ``T(B_hi) - T(B_lo)``.
    """

    def __init__(
        self,
        profile: HardwareLatencyProfile | None = None,
        *,
        tau_ema_floor: float = 1.5,
        min_gain_margin: float = 1.005,
    ) -> None:
        self.profile = profile or HardwareLatencyProfile()
        self.tau_ema_floor = float(tau_ema_floor)
        self.min_gain_margin = float(min_gain_margin)

    def calibrate_from_microbench(self, micro: Mapping[str, float]) -> None:
        """Update latency curve directly from ``microbench_target`` (``{'B16': ..., 'B32': ..., 'B48': ...}``)."""
        updated: dict[int, float] = {}
        for k, v in micro.items():
            if k.startswith("B") and k[1:].isdigit():
                updated[int(k[1:])] = float(v)
        if updated:
            self.profile.bucket_ms = updated

    def estimate_node_priors(
        self,
        tree: DraftTree,
        *,
        node_cum_probs: Mapping[int, float] | None = None,
        tau_ema: float = 4.0,
        is_greedy: bool = True,
    ) -> list[float]:
        """Compute strictly-causal expected acceptance probability for every node in ``tree``."""
        n = len(tree)
        priors = [1.0] * n
        # Decay factor calibrated smoothly from online causal tau_ema
        regime_scale = max(0.55, min(1.15, tau_ema / (4.2 if is_greedy else 3.2)))
        lineage_map: dict[int, Lineage] = {}
        for parent in tree.nodes:
            for prop in parent.proposals:
                lineage_map.setdefault(prop.child_idx, prop.lineage)

        for idx in range(1, n):
            if node_cum_probs is not None and idx in node_cum_probs:
                priors[idx] = max(0.0, min(1.0, float(node_cum_probs[idx])))
                continue
            nd = tree.nodes[idx]
            lin = lineage_map.get(idx, "draft")
            base = _DEFAULT_LINEAGE_PRIOR.get(lin, 0.45)
            # Parent-conditioned causal decay (prefix-closed monotonicity!)
            step_p = min(0.96, base * (0.95 if lin == "suffix" else regime_scale))
            priors[idx] = priors[nd.parent_idx] * step_p
        return priors

    def should_cross_bucket(
        self,
        current_nodes: int,
        current_expected_tau: float,
        incremental_frontier_gain: float,
        draft_overhead_ms: float = 6.0,
    ) -> bool:
        """Return True iff upgrading to the next CUDA-Graph bucket increases expected tok/s."""
        buckets = sorted(self.profile.bucket_ms)
        cur_b = next((b for b in buckets if current_nodes <= b), buckets[-1])
        next_bs = [b for b in buckets if b > cur_b]
        if not next_bs:
            return False
        nxt_b = next_bs[0]
        t_cur = self.profile.bucket_ms[cur_b] + draft_overhead_ms
        t_nxt = self.profile.bucket_ms[nxt_b] + draft_overhead_ms + self.profile.draft_ms_per_step
        tps_cur = current_expected_tau / max(t_cur, 1e-6)
        tps_nxt = (current_expected_tau + max(0.0, incremental_frontier_gain)) / max(t_nxt, 1e-6)
        return tps_nxt > tps_cur * self.min_gain_margin

    def optimize_tree(
        self,
        tree: DraftTree,
        *,
        node_cum_probs: Mapping[int, float] | None = None,
        tau_ema: float = 4.0,
        is_greedy: bool = True,
        draft_overhead_ms: float = 6.0,
    ) -> tuple[DraftTree, DPTreeDecision]:
        """Select optimal bucket ``B*`` & prefix-closed top-priority subtree maximizing expected tok/s."""
        n = len(tree)
        buckets = sorted(self.profile.bucket_ms)
        if not is_greedy:
            # Strict T > 0 filtration guard: never prune stochastic edges conditionally on
            # realized sampled probabilities q(x_i); keep the full filtration-exact tree.
            priors = self.estimate_node_priors(tree, node_cum_probs=node_cum_probs, tau_ema=tau_ema, is_greedy=False)
            etau = 1.0 + sum(priors[1:])
            sel_b, sel_ms = self.profile.latency_for(n)
            etps = 1000.0 * etau / max(sel_ms + draft_overhead_ms, 1e-6)
            return tree, DPTreeDecision(sel_b, n, etau, etps, 0)
        if n <= buckets[0]:
            priors = self.estimate_node_priors(tree, node_cum_probs=node_cum_probs, tau_ema=tau_ema, is_greedy=is_greedy)
            etau = 1.0 + sum(priors[1:])
            b0 = buckets[0]
            etps = 1000.0 * etau / max(self.profile.bucket_ms[b0] + draft_overhead_ms, 1e-6)
            return tree, DPTreeDecision(b0, n, etau, etps, 0)

        priors = self.estimate_node_priors(tree, node_cum_probs=node_cum_probs, tau_ema=tau_ema, is_greedy=is_greedy)

        # High-acceptance cruise guard: when online tau_ema >= 3.8 and the hardware curve is not steep
        # (T(B_max)/T(B_min) <= 1.55), keep full candidate lattice so high-acceptance code never under-speculates.
        b_min, b_max = buckets[0], buckets[-1]
        if is_greedy and tau_ema >= 3.8 and (self.profile.bucket_ms[b_max] / max(self.profile.bucket_ms[b_min], 1e-6)) <= 1.55:
            etau = 1.0 + sum(priors[1:])
            sel_b, sel_ms = self.profile.latency_for(n)
            etps = 1000.0 * etau / max(sel_ms + draft_overhead_ms, 1e-6)
            return tree, DPTreeDecision(sel_b, n, etau, etps, 0)

        # Greedy-optimal prefix-closed ordering (Sequoia property: because priors[child] <= priors[parent],
        # sorting nodes by descending prior automatically preserves prefix closure!)
        order = [0] + sorted(range(1, n), key=lambda i: (-priors[i], tree.nodes[i].depth, i))

        best_b = buckets[-1]
        best_keep = n
        best_tps = -1.0
        best_tau = 1.0

        for b in buckets:
            keep = min(n, b)
            etau = 1.0 + sum(priors[i] for i in order[1:keep])
            t_ms = self.profile.bucket_ms[b] + draft_overhead_ms
            etps = 1000.0 * etau / max(t_ms, 1e-6)
            if etps > best_tps * (self.min_gain_margin if best_tps > 0 else 1.0):
                best_tps = etps
                best_b = b
                best_keep = keep
                best_tau = etau
            if keep == n:
                break

        if best_keep >= n:
            return tree, DPTreeDecision(best_b, n, best_tau, best_tps, 0)

        # Materialize exact prefix-closed pruned DraftTree preserving original edge ProposalSpecs
        keep_set = set(order[:best_keep])
        # Guarantee strict prefix closure even if caller passed non-monotone external priors
        closed: set[int] = {0}
        for idx in order[1:best_keep]:
            chain: list[int] = []
            c = idx
            while c > 0 and c not in closed:
                chain.append(c)
                c = tree.nodes[c].parent_idx
            if len(closed) + len(chain) <= best_keep:
                closed.update(chain)
        keep_set = closed

        new_tree = DraftTree(root_token=tree.root_token)
        old_to_new: dict[int, int] = {0: 0}
        for old_idx in range(n):
            if old_idx not in old_to_new:
                continue
            new_p = old_to_new[old_idx]
            for prop in tree.nodes[old_idx].proposals:
                if prop.child_idx not in keep_set:
                    continue
                child_tok = tree.nodes[prop.child_idx].token_id
                new_c = new_tree.add_child(
                    new_p,
                    child_tok,
                    lineage=prop.lineage,
                    q_probs=prop.q_probs,
                    max_nodes=best_b,
                )
                if new_c is not None and prop.child_idx not in old_to_new:
                    old_to_new[prop.child_idx] = new_c

        return new_tree, DPTreeDecision(
            selected_bucket=best_b,
            kept_nodes=len(new_tree),
            expected_tau=best_tau,
            expected_tps=best_tps,
            pruned_count=n - len(new_tree),
        )
