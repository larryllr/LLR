"""LLR (Lossless Logit Regrafting): 100% Mathematically Lossless Speculative Tree Decoding."""

__version__ = "0.1.0"

from .adaptive import AdaptiveBudgetController, StepBudget
from .config import EditGateConfig, LLRConfig, SamplingConfig
from .draft_opt import quantize_draft_model_lossless
from .eagle3 import Eagle3DraftBackend, Eagle3DraftModel, Eagle3ModelConfig
from .engine import (
    CallableModelBackend,
    DecodeTelemetry,
    GenerationResult,
    LLREngine,
    HFModelBackend,
    StandardARDecoder,
)
from .graft import EditGate, ThreeWayGraftTrie
from .spine import CounterfactualSpine, CounterfactualSpineExtractor, CounterfactualStep
from .suffix_bank import CorpusSuffixIndex, PromptHistorySuffixIndex, SuffixProposal, TargetTransitionBank
from .tree import DraftNode, DraftTree, ProposalSpec
from .triton_tree_attn import register_llr_attention
from .verifier import TreeVerifier, VerifyResult

__all__ = [
    "AdaptiveBudgetController",
    "CallableModelBackend",
    "CorpusSuffixIndex",
    "CounterfactualSpine",
    "CounterfactualSpineExtractor",
    "CounterfactualStep",
    "DecodeTelemetry",
    "DraftNode",
    "DraftTree",
    "Eagle3DraftBackend",
    "Eagle3DraftModel",
    "Eagle3ModelConfig",
    "EditGate",
    "EditGateConfig",
    "GenerationResult",
    "LLRConfig",
    "LLREngine",
    "HFModelBackend",
    "PromptHistorySuffixIndex",
    "ProposalSpec",
    "quantize_draft_model_lossless",
    "register_llr_attention",
    "SamplingConfig",
    "StandardARDecoder",
    "StepBudget",
    "SuffixProposal",
    "TargetTransitionBank",
    "ThreeWayGraftTrie",
    "TreeVerifier",
    "VerifyResult",
]
