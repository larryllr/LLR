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
from .fast_cpu import FastSuffixIndex, load_fast_suffix_lib
from .graft import EditGate, ThreeWayGraftTrie
from .plugins import (
    RepoCorpusIndexer,
    RepoIndexStats,
    SGLangLLRHookResult,
    VLLMSpecDecodeLLRPlugin,
    install_sglang_llr_hook,
)
from .quant import (
    FP8LinearSM89,
    QuantSummary,
    W4A16TritonLinear,
    dequantize_w4a16_torch,
    pack_w4a16_symmetric,
    quantize_target_fp8_sm89,
    quantize_target_int4_triton,
)
from .serving import LLRProposalBatch, LLRServingProposer, SGLangLLRAdapter, VLLMLLRProposer
from .server import LLRServerState, make_llr_http_server
from .spine import CounterfactualSpine, CounterfactualSpineExtractor, CounterfactualStep
from .suffix_bank import CorpusSuffixIndex, PromptHistorySuffixIndex, SuffixProposal, TargetTransitionBank
from .token_recycling import TokenRecyclingAdjacencyMatrix
from .target_opt import FusedRMSNorm, FusedSwiGLUMLP, TargetOptSummary, fused_swiglu, optimize_target_model_lossless
from .tree import DraftNode, DraftTree, ProposalSpec
from .tree_dp import DPTreeDecision, HardwareDPTreeOptimizer, HardwareLatencyProfile
from .triton_tree_attn import register_llr_attention
from .verifier import TreeVerifier, VerifyResult

__all__ = [
    "AdaptiveBudgetController",
    "CallableModelBackend",
    "CorpusSuffixIndex",
    "CounterfactualSpine",
    "CounterfactualSpineExtractor",
    "CounterfactualStep",
    "DPTreeDecision",
    "DecodeTelemetry",
    "DraftNode",
    "DraftTree",
    "Eagle3DraftBackend",
    "Eagle3DraftModel",
    "Eagle3ModelConfig",
    "EditGate",
    "EditGateConfig",
    "FP8LinearSM89",
    "FastSuffixIndex",
    "FusedRMSNorm",
    "FusedSwiGLUMLP",
    "GenerationResult",
    "HardwareDPTreeOptimizer",
    "HardwareLatencyProfile",
    "LLRConfig",
    "LLREngine",
    "LLRProposalBatch",
    "LLRServerState",
    "LLRServingProposer",
    "HFModelBackend",
    "PromptHistorySuffixIndex",
    "ProposalSpec",
    "QuantSummary",
    "RepoCorpusIndexer",
    "RepoIndexStats",
    "SGLangLLRAdapter",
    "SGLangLLRHookResult",
    "VLLMLLRProposer",
    "VLLMSpecDecodeLLRPlugin",
    "W4A16TritonLinear",
    "dequantize_w4a16_torch",
    "install_sglang_llr_hook",
    "load_fast_suffix_lib",
    "pack_w4a16_symmetric",
    "quantize_draft_model_lossless",
    "quantize_target_fp8_sm89",
    "quantize_target_int4_triton",
    "register_llr_attention",
    "SamplingConfig",
    "StandardARDecoder",
    "StepBudget",
    "SuffixProposal",
    "TargetOptSummary",
    "TargetTransitionBank",
    "ThreeWayGraftTrie",
    "TokenRecyclingAdjacencyMatrix",
    "TreeVerifier",
    "VerifyResult",
    "fused_swiglu",
    "make_llr_http_server",
    "optimize_target_model_lossless",
]
