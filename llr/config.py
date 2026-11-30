"""Configuration dataclasses for LLR."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SamplingConfig:
    """Target sampling configuration (must match baseline AR decoding identically).

    Attributes:
        temperature: Sampling temperature. ``0.0`` enables exact greedy decoding.
        top_k: Top-k truncation (``0`` disables top-k).
        top_p: Nucleus sampling threshold in ``(0, 1]`` (``1.0`` disables top-p).
        min_p: Minimum relative probability threshold in ``[0, 1)`` (``0.0`` disables).
        entropy_temperature: Temperature used solely to measure counterfactual entropy
            when ``temperature == 0.0``.
    """

    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    entropy_temperature: float = 1.0

    @property
    def is_greedy(self) -> bool:
        return self.temperature <= 0.0


@dataclass
class EditGateConfig:
    """Configuration for the lightweight local-edit gate controlling Fast-Path Bypass."""

    min_spine_len: int = 4
    min_matched_len: int = 2
    max_mean_entropy: float = 0.95
    max_first_step_entropy: float | None = None
    min_cosine_sim: float = 0.40
    high_conf_spine_len: int = 5
    high_conf_max_entropy: float = 0.55
    allow_insertion_pattern: bool = True
    allow_whitespace_punct_pair: bool = True
    allow_shared_prefix_pair: bool = True


@dataclass
class LLRConfig:
    """Master configuration for LLR engine and ablation modes."""

    draft_len: int = 5
    draft_branching: int = 1  # 1 = standard chain draft; >1 = tree draft branching factor
    max_spine_len: int = 12
    max_tree_nodes: int = 36

    # Feature / ablation toggles
    enable_sub: bool = True
    enable_ins: bool = True
    enable_del: bool = True
    enable_fast_path: bool = True
    enable_suffix_fast_path: bool | None = None  # None => inherits enable_fast_path
    enable_graft_fast_path: bool | None = None   # None => inherits enable_fast_path
    enable_tree_overlay: bool = True
    use_cf_probs_sampling: bool = True

    # Tree drafter sampling width when draft_branching > 1
    draft_top_k_tree: int = 2

    # --- LLR v2: Parallel Shared-KV Beam Tree + Adaptive Depth + Suffix + Target Bank ---
    # Parallel shared-KV frontier expansion width (B > 1 expands B tree nodes in 1 draft pass!)
    draft_beam_width: int = 1
    # Adaptive depth range for parallel beam drafting (None => fixed draft_len)
    draft_max_depth: int | None = None
    draft_min_depth: int = 3
    # Stop beam expansion early once max frontier cumulative probability drops below this threshold
    draft_stop_prob: float = 0.0
    # Round 7 (v4.0): Renewal-reward optimal stopping — stop beam expansion once the expected
    # incremental accepted tokens of the entire frontier `sum(P_cum)` drops below this threshold.
    draft_min_frontier_gain: float = 0.0
    # Round 7 (v4.0): SM89 TensorCore B16->B32 cliff guard — if len(tree) <= 16 and next frontier's
    # expected gain is weak (< 0.30), stop inside B=16 to avoid paying +6.9 ms bucket upgrade tax.
    draft_bucket_cliff_guard: bool = False
    # Cap neural beam tree nodes so Target tree slots remain for Graft + Suffix + Target Bank
    draft_max_nodes: int = 28

    # 0.1 ms CPU Prompt+History Suffix Automaton & Zero-Draft Suffix Fast-Path
    enable_suffix_tree: bool = False
    suffix_min_match_len: int = 2
    suffix_max_continuation: int = 16
    suffix_max_branches: int = 3
    suffix_fast_path_min_match: int = 5
    suffix_fast_path_min_cont: int = 4
    # Round 7 (v4.0): Dual-confirmed & strong-4-gram Suffix Fast-Path (triggers Zero-Draft FP on
    # match_len>=4 with len>=6, or match_len>=3 when TargetTransitionBank 3/2-gram confirms top-1)
    enable_dual_confirmed_suffix_fp: bool = False

    # Online Target Top-K Transition Bank (free distillation from every Target tree verify pass)
    enable_target_bank: bool = False
    target_bank_top_k: int = 4
    target_bank_max_depth: int = 4
    target_bank_max_branches: int = 1

    # Faithful Token Recycling baseline (Luo et al., ACL 2025: |V| x k adjacency matrix + BFS tree)
    enable_token_recycling: bool = False
    token_recycling_top_k: int = 8
    token_recycling_max_depth: int = 10

    # Bucket-aligned spare-slot leaf stitching: only fill spare slots up to the smallest Target
    # CUDA-Graph bucket >= len(tree), avoiding unnecessary bucket upgrades (+8-14 ms/pass savings!)
    bucket_aligned_leaf_stitching: bool = True

    # Round 8 (v4.5): Online strictly-causal EMA budget controller adapting tree/draft caps
    # dynamically across T=0 and T>0 regimes (zero per-dataset manual tuning!)
    enable_adaptive_controller: bool = False

    # Pillar 2: Hardware-calibrated Sequoia-style online DP bucket & subtree optimizer (100% lossless)
    enable_hardware_dp_tree: bool = False
    hardware_bucket_ms: dict[int, float] | None = None

    # Adaptive Hybrid Half-Draft: when a strong spine exists (below ultra-strict 0-draft threshold),
    # trim draft depth to save draft latency without risking a tau=1 Fast-Path miss
    enable_hybrid_half_draft: bool = False
    hybrid_half_draft_depth: int = 2

    edit_gate: EditGateConfig = field(default_factory=EditGateConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)

    @classmethod
    def recommended(
        cls,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        max_tree_nodes: int = 48,
        draft_max_nodes: int = 32,
        draft_beam_width: int = 4,
    ) -> "LLRConfig":
        """Recommended unified LLR preset for EAGLE-3 / MTP / standalone drafters (T=0 & T>0)."""
        return cls(
            draft_len=5,
            draft_branching=2,
            draft_top_k_tree=2,
            draft_beam_width=draft_beam_width,
            draft_min_depth=3,
            draft_max_depth=8,
            draft_stop_prob=0.05,
            draft_min_frontier_gain=0.22,
            draft_bucket_cliff_guard=True,
            draft_max_nodes=draft_max_nodes,
            max_tree_nodes=max_tree_nodes,
            max_spine_len=12,
            enable_sub=True,
            enable_ins=True,
            enable_del=True,
            enable_fast_path=True,
            enable_suffix_fast_path=True,
            enable_graft_fast_path=False,
            enable_tree_overlay=True,
            use_cf_probs_sampling=True,
            enable_suffix_tree=True,
            enable_dual_confirmed_suffix_fp=True,
            enable_target_bank=True,
            bucket_aligned_leaf_stitching=True,
            enable_adaptive_controller=True,
            sampling=SamplingConfig(temperature=temperature, top_p=top_p, top_k=top_k),
        )

    @classmethod
    def ultra(
        cls,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        max_tree_nodes: int = 48,
        draft_max_nodes: int = 32,
        draft_beam_width: int = 4,
        hardware_bucket_ms: dict[int, float] | None = None,
    ) -> "LLRConfig":
        """Recommended preset + Hardware-Calibrated Sequoia-style DP Tree Optimizer (100% lossless)."""
        cfg = cls.recommended(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tree_nodes=max_tree_nodes,
            draft_max_nodes=draft_max_nodes,
            draft_beam_width=draft_beam_width,
        )
        cfg.enable_hardware_dp_tree = True
        cfg.hardware_bucket_ms = dict(hardware_bucket_ms) if hardware_bucket_ms is not None else None
        return cfg

    @classmethod
    def zero_draft(
        cls,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        max_tree_nodes: int = 32,
    ) -> "LLRConfig":
        """Zero-VRAM model-free preset (0 extra weights: Suffix + 3-gram Target Bank + Regrafting)."""
        return cls(
            draft_len=0,
            draft_branching=1,
            draft_beam_width=1,
            draft_max_nodes=0,
            max_tree_nodes=max_tree_nodes,
            max_spine_len=12,
            enable_sub=True,
            enable_ins=True,
            enable_del=True,
            enable_fast_path=True,
            enable_suffix_fast_path=True,
            enable_graft_fast_path=False,
            enable_tree_overlay=True,
            use_cf_probs_sampling=True,
            enable_suffix_tree=True,
            enable_dual_confirmed_suffix_fp=True,
            enable_target_bank=True,
            bucket_aligned_leaf_stitching=True,
            enable_adaptive_controller=False,
            sampling=SamplingConfig(temperature=temperature, top_p=top_p, top_k=top_k),
        )
