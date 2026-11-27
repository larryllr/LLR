<div align="center">

# LLR: Lossless Logit Regrafting

**100% Mathematically Lossless Multi-Source Speculative Tree Decoding with Custom Triton Dynamic-KV GQA Attention**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](https://pytorch.org/)
[![Lossless](https://img.shields.io/badge/Distribution-100%25_Mathematically_Lossless-16a34a.svg)](#mathematical-losslessness)

</div>

**LLR (Lossless Logit Regrafting)** is a pure inference-time, **zero-retraining**, **100% mathematically lossless** speculative decoding framework that stacks orthogonally on top of **any** drafter — 1-layer **EAGLE-3 / MTP heads** (with lossless SM89 FP8 draft quantization), standalone small draft models (`Qwen3-0.6B`, `Qwen2.5-0.5B`), or even **zero-draft model-free decoding (0 GB extra VRAM)**.

<p align="center">
  <img src="assets/llr_l4_hero.png" alt="LLR NVIDIA L4 Benchmark Results" width="100%" />
</p>

---

## Key Highlights

- **Up to `5.24×` lossless speedup on NVIDIA L4 (`Qwen3-8B` BF16)**:
  - **IDE Code-Edit Turn-2 (`T=0`)**: **`79.67 tok/s (5.24×)`** (`+59.6%` over Vanilla EAGLE-3 Tree on the exact same Triton kernel!)
  - **HumanEval (`T=0`)**: **`72.18 tok/s (4.74×)`** (`+49.3% ~ +64.8%` over Vanilla EAGLE-3 Tree)
  - **SpecBench Mixed (`T=0`)**: **`51.27 tok/s (3.35×)`** (`+21.8%` over Vanilla EAGLE-3 Tree)
  - **GSM8K Math CoT (`T=0`)**: **`50.11 tok/s (3.29×)`** (`+6.5%` over Vanilla EAGLE-3 Tree)
  - **SpecBench Stochastic (`T=0.7, top_p=0.9`)**: **`37.84 tok/s (2.52×)`** (`+9.8%` over Vanilla EAGLE-3 Tree)
- **Zero Model Code Edits**: Registers our custom Triton Dynamic-KV GQA Tree Attention directly into HuggingFace `ALL_ATTENTION_FUNCTIONS["llr_tree"]` — works out of the box across **Qwen3**, **Qwen2.5** (including odd `G=7` GQA), **Llama**, **Mistral**, and **Gemma**, slashing Target tree verification latency by **`-5.2 to -6.7 ms/pass`**.
- **Low VRAM Footprint**: CPU-staged EAGLE-3 loader shares Target `embed_tokens` (`17.09 GB` total VRAM for `Qwen3-8B` BF16 + EAGLE-3 on a single 24 GB GPU).
- **100% Mathematically Lossless (`T=0` & `T>0`)**: Proven via **24/24 unit & statistical tests** (including 18,000-trial Pearson $\chi^2$ exact-distribution verification for $T > 0$, `SparseMappedProbs` exactness, Triton GQA parity, and strict `<= 0.5` BF16 logit tie audits with zero algorithmic mismatches).

---

## Core Architecture

1. **Counterfactual Spine Salvage & Multi-Hypothesis Three-Way Regrafting (`Sub / Ins / Del` + Top-2 Sibling Salvage + $p_{\text{cf}}$)**:
   - Standard speculative decoding discards all target logits inside rejected branches. **LLR** harvests already-computed target logits from rejected subtrees to extract both primary and secondary counterfactual spines plus exact target counterfactual distributions $p_{\text{cf}, j}$, regrafting them across **Substitution, Insertion, and Deletion** edit alignments into a compact prefix-merged verification lattice.
2. **Custom Triton Fused Dynamic-KV GQA Tree Attention (`llr/triton_tree_attn.py`)**:
   - Packs all $G$ query heads per KV group into TensorCore MMA tiles with zero `repeat_kv` copies, reads dynamic `(prefix_len, end_kv)` GPU scalars inside CUDA Graphs to stop early at actual sequence length and skip prefix mask loads, with a bit-exact Zero-Copy GQA SDPA fallback on Windows/CPU.
3. **Parallel Shared-KV Beam-Tree Drafting + Online EMA Adaptive Budget Controller (`llr/adaptive.py`)**:
   - Expands $Q=4$ highest-cumulative-probability frontier branches in a single shared-KV CUDA-Graph pass (**`1.90 ms/step`** on 1-layer FP8 + fused `F.rms_norm` EAGLE-3), combining renewal-reward expected frontier stopping, SM89 `B16 -> B32` bucket cliff protection, and a strictly-causal Online EMA controller so one unified config peaks across both `T=0` and `T>0`.
4. **Two-Tier Persistent `CorpusSuffixIndex` + Dual-Confirmed Suffix Fast-Path + 3-Gram Target Bank (`llr/suffix_bank.py`)**:
   - Captures both session-local prompt/history repetitions and persistent repository/RAG/multi-turn corpus spans in `< 0.1 ms` on CPU (skipping neural drafting completely on high-precision or 3-gram bank-confirmed matches with **97%–100% hit rate**).
5. **Fused Triton 36-Layer KV Compaction & Exact `SparseMappedProbs`**:
   - Compacts all Target KV layers in a single Triton launch (**`0.085 ms` vs `1.994 ms` eager — `23.5×` faster**) and eliminates dense 151K-vocab allocations during stochastic drafting.

---

## Quickstart

### Installation

```bash
pip install llr-spec
# Or from source:
git clone https://github.com/YOUR_GITHUB_USERNAME/LLR.git
cd LLR
pip install -e ".[dev,bench]"
```

### 3-Line Usage (HuggingFace `AutoModelForCausalLM`)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from llr import HFModelBackend, LLRConfig, LLREngine, Eagle3DraftBackend

target_id = "Qwen/Qwen3-8B"
tok = AutoTokenizer.from_pretrained(target_id)
model = AutoModelForCausalLM.from_pretrained(target_id, torch_dtype=torch.bfloat16, device_map="cuda")

target = HFModelBackend(model, tok, use_tree_cuda_graph=True, use_triton_tree_attn=True)
draft = Eagle3DraftBackend.from_pretrained("Tengyunw/qwen3_8b_eagle3", target_model=model, use_fp8=True)
engine = LLREngine(target=target, draft=draft, config=LLRConfig.recommended(temperature=0.0))

prompt_ids = tok.encode("def quicksort(arr):", return_tensors="pt")[0].tolist()
result = engine.generate(prompt_ids, max_new_tokens=128)
print(tok.decode(result.generated_ids))
print(f"Speed: {result.tokens_per_sec:.2f} tok/s | Mean accepted tau: {result.telemetry.mean_accepted_len:.2f}")
```

### Zero-Draft Mode (0 GB Extra VRAM)

```python
engine = LLREngine(target=target, draft=None, config=LLRConfig.zero_draft())
result = engine.generate(prompt_ids, max_new_tokens=128)
```

---

## Benchmark Summary (NVIDIA L4 24 GB, BF16, 100% Lossless)

### A. `Qwen3-8B` BF16 + 1-Layer EAGLE-3 (`N=12, max_new=128`, all using Triton GQA Tree Attention)

| Benchmark | AR (HF SDPA) | Vanilla EAGLE-3 Tree (Triton) | **LLR (`RedHatAI`)** | **LLR (`Tengyunw`, 17.1 GB)** | Best Speedup vs AR / vs Vanilla Tree |
|---|---:|---:|---:|---:|---:|
| **IDE Code-Edit Turn-2 (`T=0`)** | 15.21 (1.00×) | 49.92 (3.28×, τ=4.31) | **79.67 tok/s (5.24×, τ=7.41)** | — | **5.24× / +59.6%** |
| **HumanEval (`T=0`)** | 15.24 (1.00×) | 48.33 / 43.60 | **72.18 tok/s (4.74×, τ=6.51)** | **71.87 tok/s (4.72×, τ=6.48)** | **4.74× / +49.3% ~ +64.8%** |
| **SpecBench (`T=0`)** | 15.32 (1.00×) | 38.84 / 42.08 (2.75×) | 45.29 tok/s (2.96×) | **51.27 tok/s (3.35×, τ=4.59)** | **3.35× / +21.8%** |
| **GSM8K (`T=0`)** | 15.25 (1.00×) | 38.44 / 47.05 (3.09×) | 39.65 tok/s (2.60×) | **50.11 tok/s (3.29×, τ=4.58)** | **3.29× / +6.5%** |
| **SpecBench (`T=0.7, top_p=0.9`)** | 15.02 (1.00×) | 34.47 (2.29×, τ=3.28) | **37.84 tok/s (2.52×, τ=3.77)** | — | **2.52× / +9.8%** |

### B. Zero-Code-Change Cross-Model Generalization: `Qwen2.5-7B-Instruct + 0.5B` (Odd `G=7` GQA, `16.49 GB` VRAM)

| Benchmark (`Qwen2.5-7B` BF16) | AR (HF SDPA) | `std_sd` (`g=5`, Triton) | **LLR (Triton)** | Gain vs `std_sd` |
|---|---:|---:|---:|---:|
| **HumanEval (`T=0`)** | 16.83 (1.00×) | 24.14 (1.43×, τ=2.39) | **36.25 tok/s (2.15×, τ=3.87)** | **+50.2%** |
| **SpecBench (`T=0`)** | 16.84 (1.00×) | 19.77 (1.17×, τ=1.97) | **25.81 tok/s (1.53×, τ=2.81)** | **+30.6%** |

### C. Standalone Small Drafter (`Qwen3-0.6B`) & Model-Free Zero-Draft Mode

| Benchmark (`Qwen3-8B` BF16) | AR (CUDA Graph) | `std_sd` (`g=5`, Tree CG) | **LLR (`0.6B` Draft)** | **LLR Zero-Draft (0 GB VRAM)** |
|---|---:|---:|---:|---:|
| **HumanEval (`T=0`)** | 15.25 (1.00×) | 36.71 (2.41×, τ=4.50) | **60.88 tok/s (3.99×, τ=10.38)** | **35.36 tok/s (2.33×, 0% Draft)** |
| **GSM8K (`T=0`)** | 15.26 (1.00×) | 33.99 (2.23×, τ=4.15) | **39.20 tok/s (2.57×, τ=8.04)** | — |
| **SpecBench (`T=0`)** | 15.28 (1.00×) | 29.17 (1.91×, τ=3.55) | **36.65 tok/s (2.40×, τ=6.28)** | **21.97 tok/s (1.44×, 0% Draft)** |

---

## Mathematical Losslessness

Run the complete 24-test verification suite locally (CPU or CUDA):

```bash
pytest -v
```

The suite verifies:
- Bit-exact greedy equivalence against standard autoregressive decoding across 55+ stress prompts (including edit, insertion, deletion, suffix, and multi-hypothesis regrafting triggers).
- Exact stochastic distribution preservation ($T > 0$) via 18,000-trial Pearson $\chi^2$ goodness-of-fit tests and `SparseMappedProbs` bit-exact equivalence.
- Triton Dynamic-KV GQA Tree Attention numeric parity across `Q = 1, 4, 16, 48` and odd GQA ratios (`G = 7`).
- Single-launch Triton & CUDA-Graph KV compaction exactness.

---

## Live Side-by-Side Terminal Demo

```bash
python scripts/demo_side_by_side.py --target Qwen/Qwen3-8B --eagle3 Tengyunw/qwen3_8b_eagle3
```

---

## Citation

If you find **LLR** useful in your research or engineering work, please cite:

```bibtex
@misc{llr2026,
  title  = {LLR: Lossless Logit Regrafting for Multi-Source Speculative Tree Decoding},
  author = {LLR Authors},
  year   = {2026},
  url    = {https://github.com/YOUR_GITHUB_USERNAME/LLR}
}
```

## License

Licensed under the [Apache License 2.0](LICENSE).
