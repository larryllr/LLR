# LLR Paper Outline (Target: arXiv + NeurIPS / ICML / MLSys / ACL)

**Working Title**:
> **LLR: Lossless Logit Regrafting for Multi-Source Speculative Tree Decoding**

## Planned Structure (8–9 Pages Main Text + Appendix)
1. **Abstract**: Zero-retraining, 100% mathematically lossless inference framework; orthogonal to EAGLE-3/MTP/small drafters/zero-draft; custom Triton Dynamic-KV GQA Tree Attention; up to `5.24×` on L4 BF16 (`+49–65%` over Vanilla EAGLE-3 Tree) + G4 Blackwell 32B & Llama-3.1 scaling results.
2. **Introduction**: Memory-bandwidth bottleneck; why existing speculative tree decoders waste already-computed Target logits inside rejected branches; why HuggingFace/PyTorch `enable_gqa` + static KV padding wastes 5–7 ms/pass.
3. **Method — LLR**:
   - §3.1 Target-Validated Counterfactual Spine & Top-2 Sibling Salvage
   - §3.2 Three-Way Edit Regrafting (`Sub / Ins / Del`) into Prefix-Merged Verification Lattice
   - §3.3 Exact Distribution Preservation Theorem ($T=0$ Greedy & $T>0$ Stochastic with `SparseMappedProbs` & $p_{\text{cf}}$)
   - §3.4 Two-Tier Persistent `CorpusSuffixIndex` + 3-Gram Dual-Confirmed Zero-Draft Fast-Path
   - §3.5 System Co-Design: Triton Fused Dynamic-KV GQA Tree Attention + Single-Launch Triton KV Compaction + Online Causal EMA Controller
4. **Experiments**:
   - Models: `Qwen3-8B` (3 community EAGLE-3 heads + 0.6B + zero-draft), `Qwen3-32B` (G4 96GB scaling), `Llama-3.1-8B-Instruct` (cross-family), `Qwen2.5-7B` (odd `G=7` GQA)
   - Datasets: Full SpecBench / MT-Bench, HumanEval, GSM8K, IDE Code-Edit Turn-2 (`T=0` & `T=0.7`)
   - Baselines: AR, Standard Speculative Decoding, PLD / Token Recycling (ACL 2025), Vanilla EAGLE-3 Chain & Tree (same Triton kernel!)
   - Strict Incremental Ablations & Latency Roofline Breakdown
5. **Related Work**: Speculative Decoding (Leviathan/Chen, SpecInfer, Medusa, EAGLE-1/2/3, Sequoia), Retrieval & Train-Free SD (LLMA, REST, PLD, Lookahead, Token Recycling ACL 2025), Hybrid Linear-Attention / Future Work (e.g., Qwen3.8 Gated DeltaNet recurrent-state checkpointing).
6. **Conclusion & Limitations**: Explicit discussion of high-concurrency batch scaling, drafter entropy ceiling, and hybrid linear-attention architectures.
