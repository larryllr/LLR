<div align="center">

# LLR: Lossless Logit Regrafting

**100% Mathematically Lossless Multi-Source Speculative Tree Decoding, Roofline Fusion & Zero-Dependency Quantization, and Blackwell SM120 Hybrid Linear-Attention Co-Design**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](https://pytorch.org/)
[![Lossless](https://img.shields.io/badge/Distribution-100%25_Mathematically_Lossless-16a34a.svg)](#mathematical-losslessness)
[![Tests](https://img.shields.io/badge/Tests-35%2F35_PyTest_%2B_12%2F12_Basalt%2FStrata_C%2B%2B20%2FCUDA-2563eb.svg)](#mathematical-losslessness)

</div>

**LLR (Lossless Logit Regrafting)** is a pure inference-time, **zero-retraining**, **100% mathematically lossless** speculative decoding framework that stacks orthogonally on top of **any** drafter — 1-layer **EAGLE-3 / MTP heads**, standalone small draft models (`Qwen2.5-0.5B`), or **zero-draft model-free decoding (0 GB extra VRAM)** — across both pure Transformers (**7B–32B**: Qwen3, Llama-3.1, Qwen2.5) and Blackwell SM120 hybrid linear-attention models (**27B–125B**: Basalt C++20/CUDA NVFP4).

<p align="center">
  <img src="assets/llr_l4_hero.png" alt="LLR 6-Scale Real-GPU Benchmark Suite" width="100%" />
</p>
<p align="center">
  <img src="assets/llr_mechanics_scaling.png" alt="LLR SM120 Memory Bound, Long-Context Scaling & Temperature Sweep" width="100%" />
</p>

---

## Key Highlights (All Real-GPU Measured & Lossless Audited)

- **Up to `112.33 tok/s (7.80×)` on a single NVIDIA L4 (`Qwen3-8B`) in just `5.73 GiB` total VRAM** (`0/48` audit errors!):
  - Stacking our zero-dependency **Target Operator Fusion** (`F.rms_norm` + `Fused QKV` + `Fused GateUp` + single-pass HBM **Triton SwiGLU**) + **Single-Weight-Read Split-K W4A16 INT4** + **Rowwise FP8 `lm_head`** + **LLR Ultra** slashes `Q=1` pass time from `68.94 → 20.65 ms` and `B=48` from `85.92 → 40.13 ms`:
    - **Code-Edit (`T=0`)**: **`112.33 tok/s (7.80× vs BF16 AR, +45.7% vs W4A16 E3-Tree, err=0)`** — and **Zero-Draft LLR (`0 GB` draft VRAM) hits `97.39 tok/s` (`+26.3%` over Vanilla E3-Tree!)**
    - **HumanEval (`T=0`)**: **`94.96 tok/s (6.59× vs BF16 AR, +28.0% vs W4A16 E3-Tree, err=0)`**
  - **Rowwise FP8 + FP8 `lm_head` (`8.85 GiB` total VRAM)**: **`95.55 tok/s`** on Code-Edit (`+51.3%` vs FP8 E3-Tree), **`85.10 tok/s`** on HumanEval (`+33.0%` vs FP8 E3-Tree).
- **32B Pure Transformer Scale Proof on Blackwell G4 96GB (`Qwen/Qwen3-32B` + `RedHatAI/Qwen3-32B-speculator.eagle3`, `0/48` audit errors!)**:
  - **BF16 Fused Ops** (`257× F.rms_norm + 64× Fused QKV + 64× Fused GateUp + Triton SwiGLU`, `63.81 GiB`): Code-Edit **`111.03 tok/s (5.50× vs BF16 AR, +31.1% vs E3-Tree, τ=6.44)`**, HumanEval **`88.10 tok/s (4.34×, +13.5% vs Tree)`**; **Zero-Draft LLR (`0 GB` draft)** reaches **`63.39 tok/s (3.14×)`** on Code-Edit!
  - **Fused Ops + Split-K W4A16 v2 + Rowwise FP8 `lm_head` (`20.07 GiB` total VRAM — fits a single 24GB GPU!)**: Code-Edit **`127.98 tok/s (6.34× vs BF16 AR, +22.2% vs Tree)`**, HumanEval **`107.17 tok/s (5.28× vs BF16 AR, +12.9% vs Tree)`**.
- **3-Family BF16 Cross-Architecture Proof on NVIDIA L4 (`N=16–24, 256 tok`)**:
  - **`Qwen3-8B` + EAGLE-3**: Code-Edit **`60.21 tok/s (4.18×, +43.9% vs Triton E3-Tree)`**, HumanEval **`57.73 (4.00×, +31.9%)`**, GSM8K **`49.46 (3.43×)`**, MT-Bench `T=0.7` **`32.98 (+4.4%)`**; External Tier-2 Corpus proof **`+6.5%`** with **`2.5×`** more Fast-Path hits (`123/137`).
  - **`Llama-3.1-8B-Instruct` + RedHatAI EAGLE-3** (`0/88` mismatches): Code-Edit **`61.30 tok/s (4.10×, +18.5% vs Triton E3-Tree)`**, HumanEval **`54.20 (3.62×, +4.9%)`**, GSM8K **`50.80 (3.40×)`**, MT-Bench **`40.71 (2.72×)`**.
  - **`Qwen2.5-7B-Instruct` + `0.5B` (Odd `G=7` GQA, `0/72` mismatches)**: Code-Edit **`42.98 tok/s (2.66×, +49.5% vs Std-SD)`**, HumanEval **`29.13 (+23.2%)`**, GSM8K **`34.45 (+22.4%)`**, MT-Bench **`22.52 (+33.9%)`**.
- **Blackwell G4 96GB (`RTX PRO 6000` SM120) Hybrid Gated-DeltaNet + MoE (Basalt C++20/CUDA)**:
  - **`Qwen3.8-27B NVFP4` (100% VRAM-resident, ABBA `OFF/ON/ON/OFF`, `11/11` bit-exact)**: **`+18.14%`** on Turn-2 `code_edit_2` (`445.05 → 525.79 tok/s`), positive zero-regression gains across **all 4 categories** (`426.49 → 433.57 tok/s`, **`5.13×`** vs Plain AR `84.46 tok/s`).
  - **Real Blackwell SM120 CUDA Fork-Join Gated-DeltaNet Tree Kernel** ([gdn_tree_window.cu](integrations/basalt/src/kernels/cuda/gdn_tree_window.cu), `5/5` Basalt `ctest` passing): **`0.00e+00`** bit-exact parity vs Basalt's upstream `dec_gdn_rec_split`, **zero global HBM checkpoint writes**, **zero extra shared memory (`40,576 B`)** for 4-branch fan-out trees via LIFO shared-memory union with `wab`, **`39.62 μs/layer`** (**`1.36×`** faster than 4 separate linear chains `53.89 μs`), and a provable Heavy-Child-Last DFS upper bound (**Proposition 1**: $D_{\text{fork}} \le \lfloor \log_2 L \rfloor \le 3 \implies \le 69.2\,\text{KB} < 99\,\text{KB}$ for **every** 16-node tree!).
- **Long-Context Scaling (`512 → 8192`) & Full Stochastic Temperature Robustness (`T = 0.0 → 1.0`, `Qwen3-8B` BF16 on L4)**:
  - **Triton Dynamic-KV GQA (`B=48`, 8K cap)**: **`1.57×`** faster than Static-KV HF SDPA at `L=512` (`77.35 vs 121.78 ms`) and **`1.52×`** faster than Dynamic-KV HF SDPA at `L=8192` (`90.45 vs 137.87 ms`, **`4.2×`** flatter slope!).
  - **Stochastic Sampling (`top_p=0.9`, `N=12` mixed)**: LLR **expands** its gain over Vanilla EAGLE-3 Tree from **`+24.0%`** (`T=0.0`: `52.51 vs 42.36`) to **`+26.1%`** (`T=0.6`), **`+29.6%`** (`T=0.8`: `47.07 vs 36.33`), and **`+27.5%`** (`T=1.0`: `47.05 vs 36.90`), backed by a **30,000-trial full-pipeline Pearson $\chi^2$ audit** (`p > 0.01` across all 6 regimes).
- **Turnkey Ecosystem & Plugins**:
  - One-command OpenAI-compatible local server (**`llr-serve`**) with live **`/v1/llr/corpus`** endpoint + **VS Code / Cursor Companion Extension** ([integrations/vscode-llr-corpus](integrations/vscode-llr-corpus/README.md));
  - Official **vLLM V1 general plugin** (`vllm.general_plugins` entry point), **SGLang `EAGLEWorker` hook**, **`llr-index-repo`** Git corpus CLI, and **`7.05 μs/query` C++17 `FastSuffixIndex`**.

---

## Core Architecture

1. **Counterfactual Spine Salvage & 3-Way Edit Regrafting (`Sub / Ins / Del` + Top-2 Sibling + $p_{\text{cf}}$)**: Recycles already-computed target logits from rejected branches into the next verification lattice (`llr/spine.py`, `llr/graft.py`).
2. **Two-Tier Persistent `CorpusSuffixIndex` + 3-Gram Target Bank + C++17 Accelerator**: Captures session-local and repository/RAG/multi-turn continuations in **`7.05 μs`** (`llr/suffix_bank.py`, `llr/fast_cpu/`), firing Dual-Confirmed Zero-Draft Fast-Paths.
3. **Custom Triton Dynamic-KV GQA Tree Attention (`llr/triton_tree_attn.py`)**: Zero-model-edit HF registration (`ALL_ATTENTION_FUNCTIONS["llr_tree"]`) supporting odd GQA (`G=7`), dynamic CUDA-Graph KV bounds, and `-8.5% to -10.2%` faster tree verification.
4. **Roofline Target Fusion + Zero-Dependency Quantization (`llr/target_opt.py`, `llr/quant.py`)**: `F.rms_norm` + fused `QKV` + fused `GateUp` + single-pass Triton SwiGLU stacked with Per-Token Rowwise FP8 and Single-Weight-Read Split-K W4A16 INT4 (`5.73 GiB` for 8B, `20.07 GiB` for 32B!).
5. **Hardware-Calibrated DP Tree & Online EMA Controller (`llr/tree_dp.py`, `llr/adaptive.py`)**: Strictly-causal dynamic bucket & frontier control (`LLRConfig.ultra()` / `LLRConfig.recommended()`).
6. **Basalt & Strata C++20 / SM120-CUDA Integrations (`integrations/basalt/`, `integrations/strata/`)**:
   - **Basalt (`v0.5.7+` HEAD `3a47e03`)**: Zero-regression Route C v2/v3 patch (`BASALT_LLR=1`, Top-K harvesting, `BASALT_LLR_CORPUS_FILE`), C++20 `DeltaNetTreeVerifier`, native Blackwell SM120 CUDA Fork-Join kernel (`gdn_tree_window.cu`), plus self-contained Colab G4 notebook ([notebooks/colab_llm_unified_LLR_Bench.ipynb](notebooks/colab_llm_unified_LLR_Bench.ipynb)).
   - **Strata (`v0.2.23+` HEAD `4560d03`)**: Backend-agnostic C++20 `strata::spec::DraftSource` plugin ([integrations/strata/](integrations/strata/README.md), `+17 / -3` lines across 5 upstream files, `STRATA_LLR=1` + `STRATA_LLR_CORPUS_FILE` with `--lookup-chain`), compiling across CPU, CUDA, HIP, Metal, and SYCL (`7/7` Strata `ctest` passing, `2.50×` multi-turn step speedup, `60/60` 3-way counterfactual spine salvage, `0` regression on unseen text).

---

## Quickstart

### Installation

```bash
pip install llr-spec
# Or from source:
git clone https://github.com/larryllr/LLR.git
cd LLR
pip install -e ".[dev,bench]"
```

### 1. Ultimate Speed on a Single 8–24 GB GPU (`Fused Ops + Split-K W4A16 + LLR Ultra`, `5.73 GiB` for 8B / `20.07 GiB` for 32B!)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from llr import (
    Eagle3DraftBackend, HFModelBackend, LLRConfig, LLREngine,
    optimize_target_model_lossless, quantize_target_int4_triton,
)

target_id = "Qwen/Qwen3-8B"
tok = AutoTokenizer.from_pretrained(target_id)
model = AutoModelForCausalLM.from_pretrained(target_id, dtype=torch.bfloat16, device_map="cuda").eval()

# 1. Fuse F.rms_norm + Fused QKV + Fused GateUp + Triton SwiGLU (0% loss)
optimize_target_model_lossless(model)
# 2. Single-weight-read Split-K W4A16 INT4 + Rowwise FP8 lm_head (~5.1 GiB on 8B, ~19.3 GiB on 32B)
quantize_target_int4_triton(model, group_size=128, quantize_lm_head_fp8=True)

target = HFModelBackend(model, tok, use_tree_cuda_graph=True, use_triton_tree_attn=True)
draft = Eagle3DraftBackend.from_pretrained("Tengyunw/qwen3_8b_eagle3", target_model=model, use_fp8=True)
engine = LLREngine(target=target, draft=draft, config=LLRConfig.ultra(temperature=0.0))

prompt_ids = tok.encode("def quicksort(arr):", return_tensors="pt")[0].tolist()
result = engine.generate(prompt_ids, max_new_tokens=256)
print(tok.decode(result.generated_ids))
print(f"Speed: {result.telemetry.tokens_per_sec:.2f} tok/s | tau: {result.telemetry.mean_accepted_per_pass:.2f}")
```

### 2. Zero-Draft Mode (`0 GB` Draft VRAM — up to `97.39 tok/s` on L4 8B / `84.11 tok/s` on G4 32B!)

```python
engine = LLREngine(target=target, draft=None, config=LLRConfig.zero_draft())
result = engine.generate(prompt_ids, max_new_tokens=256)
```

### 3. Turnkey Local OpenAI Server + VS Code / Cursor Tier-2 Corpus Plugin

```bash
# Pre-index a Git repo into Tier-2 CorpusSuffixIndex (optional) & start OpenAI-compatible server:
llr-serve --model Qwen/Qwen3-8B --eagle3 Tengyunw/qwen3_8b_eagle3 --quant int4 --repo /path/to/your/repo --port 8000

# Offline repo indexing CLI (JSON for vLLM/SGLang + plain int32 stream for Basalt C++):
llr-index-repo /path/to/your/repo --tokenizer Qwen/Qwen3-8B --out .llr_corpus.json --basalt-out .llr_corpus.basalt
```
Install the companion VS Code / Cursor extension in [integrations/vscode-llr-corpus](integrations/vscode-llr-corpus/README.md) to push saved files live to `POST /v1/llr/corpus`.

### 4. Production Serving Plugins (vLLM V1 & SGLang)

See [integrations/serving/README.md](integrations/serving/README.md) for complete `VLLMLLRProposer` (`VLLM_LLR_ENABLE=1`), `VLLMSpecDecodeLLRPlugin`, and `SGLangLLRAdapter` / `install_sglang_llr_hook` examples.

---

## Benchmark Summary (All 6 Model Scales, 100% Lossless)

### A. 3-Family BF16 Comprehensive Suite on NVIDIA L4 (`N=16–24, max_new=256`, Triton Dynamic-KV GQA)

| Model Family (`VRAM`) | Split (`N`) | AR-HF | Zero-Draft LLR | E3-Chain / SD | E3-Tree (Triton) | **LLR Full (Ours)** | Speedup vs AR / vs Tree |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Qwen3-8B`** + EAGLE-3 (`15.71 GiB`) | Code-Edit (`16`) | 14.40 | **42.20** | 35.88 | 41.85 | **60.21** (`±12.45`, τ=5.29) | **4.18× / +43.9%** |
| **`Qwen3-8B`** + EAGLE-3 | HumanEval (`24`) | 14.42 | 29.64 | 36.30 | 43.77 | **57.73** (`±9.41`, τ=5.20) | **4.00× / +31.9%** |
| **`Qwen3-8B`** + EAGLE-3 | GSM8K (`24`) | 14.42 | 27.72 | 38.84 | 47.64 | **49.46** (`±5.05`, τ=4.45) | **3.43× / +3.8%** |
| **`Qwen3-8B`** + EAGLE-3 | MT-Bench `T=0` (`24`) | 14.43 | 18.88 | 30.21 | 37.42 | **37.95** (`±5.02`, τ=3.25) | **2.63× / +1.4%** |
| **`Qwen3-8B`** + EAGLE-3 | MT-Bench `T=0.7` (`24`) | 14.24 | — | — | 31.60 | **32.98** (`±5.49`, τ=3.21) | **2.32× / +4.4%** |
| **`Llama-3.1-8B`** + EAGLE-3 (`16.42 GiB`) | Code-Edit (`16`) | 14.94 | 38.63 | 42.85 | 51.75 | **61.30** (`±8.83`, τ=5.38) | **4.10× / +18.5%** |
| **`Llama-3.1-8B`** + EAGLE-3 | HumanEval (`24`) | 14.96 | 28.19 | 41.87 | 51.65 | **54.20** (`±5.33`, τ=4.80) | **3.62× / +4.9%** |
| **`Llama-3.1-8B`** + EAGLE-3 | GSM8K (`24`) | 14.95 | 31.08 | 41.22 | 50.79 | **50.80** (`±4.46`, τ=4.53) | **3.40× / +0.0%** |
| **`Llama-3.1-8B`** + EAGLE-3 | MT-Bench `T=0` (`24`) | 14.95 | 20.32 | 32.47 | 40.05 | **40.71** (`±6.08`, τ=3.38) | **2.72× / +1.6%** |
| **`Llama-3.1-8B`** + EAGLE-3 | MT-Bench `T=0.7` (`24`) | 14.79 | — | — | 34.57 | **34.84** (`±5.52`, τ=3.27) | **2.36× / +0.8%** |
| **`Qwen2.5-7B`** + `0.5B` (Odd `G=7`, `15.19 GiB`) | Code-Edit (`12`) | 16.17 | — | 28.75 | — | **42.98** (`±15.45`, τ=4.58) | **2.66× / +49.5%** |
| **`Qwen2.5-7B`** + `0.5B` | HumanEval (`20`) | 16.18 | — | 23.65 | — | **29.13** (`±4.50`, τ=3.01) | **1.80× / +23.2%** |
| **`Qwen2.5-7B`** + `0.5B` | GSM8K (`20`) | 16.19 | — | 28.15 | — | **34.45** (`±3.30`, τ=3.78) | **2.13× / +22.4%** |
| **`Qwen2.5-7B`** + `0.5B` | MT-Bench (`20`) | 16.19 | — | 16.82 | — | **22.52** (`±3.60`, τ=2.14) | **1.39× / +33.9%** |

### B. Roofline Fusion + Zero-Dependency Quantization across 8B (NVIDIA L4) & 32B (Blackwell G4, `N=8, 256 tok`)

| Model & GPU | Target Precision & Fusion Stack | Total VRAM | `Q1 / B16 / B32 / B48` (ms) | Split | AR | Zero-Draft LLR | Vanilla E3 Tree | **LLR (Ours)** | Speedup vs BF16 AR |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| **`Qwen3-8B`** (L4) | **Rowwise FP8 + FP8 `lm_head`** | 8.85 GiB | `42.7 / 43.7 / 45.2 / 48.5` | Code-Edit | 22.99 | 72.13 | 63.14 | **95.55** | **6.64×** (`+51.3%` vs Tree) |
| **`Qwen3-8B`** (L4) | **Rowwise FP8 + FP8 `lm_head`** | 8.85 GiB | `42.7 / 43.7 / 45.2 / 48.5` | HumanEval | 23.10 | 47.31 | 64.00 | **85.10** | **5.90×** (`+33.0%` vs Tree) |
| **`Qwen3-8B`** (L4) | **Fused Ops + Split-K W4A16 v2 + FP8 Head** | **5.73 GiB** | **`20.7 / 30.2 / 34.2 / 40.1`** | **Code-Edit** | 45.79 | **97.39** (`err=0`) | 77.09 | **112.33** (`err=0`) | **7.80×** (`+45.7%` vs Tree) |
| **`Qwen3-8B`** (L4) | **Fused Ops + Split-K W4A16 v2 + FP8 Head** | **5.73 GiB** | **`20.7 / 30.2 / 34.2 / 40.1`** | **HumanEval** | 47.08 | 61.17 (`err=0`) | 74.17 | **94.96** (`err=0`) | **6.59×** (`+28.0%` vs Tree) |
| **`Qwen3-32B`** (G4) | **BF16 Fused Ops** (`257 RMS + 64 QKV/MLP`) | 63.81 GiB | `49.5 / 50.8 / 52.4 / 53.3` | **Code-Edit** | 20.20 | **63.39** (`err=0`) | 84.71 | **111.03** (`err=0`) | **5.50×** (`+31.1%` vs Tree) |
| **`Qwen3-32B`** (G4) | **BF16 Fused Ops** | 63.81 GiB | `49.5 / 50.8 / 52.4 / 53.3` | **HumanEval** | 20.29 | 38.22 (`err=0`) | 77.59 | **88.10** (`err=0`) | **4.34×** (`+13.5%` vs Tree) |
| **`Qwen3-32B`** (G4) | **Fused Ops + Split-K W4A16 v2 + FP8 Head** | **20.07 GiB** | **`16.2 / 34.5 / 37.0 / 43.5`** | **Code-Edit** | 59.35 | **84.11** (`err=0`) | 104.75 | **127.98** (`err=0`) | **6.34×** (`+22.2%` vs Tree) |
| **`Qwen3-32B`** (G4) | **Fused Ops + Split-K W4A16 v2 + FP8 Head** | **20.07 GiB** | **`16.2 / 34.5 / 37.0 / 43.5`** | **HumanEval** | 60.30 | 52.33 (`err=0`) | 94.90 | **107.17** (`err=0`) | **5.28×** (`+12.9%` vs Tree) |

### C. Blackwell G4 96GB Hybrid Linear-Attention (Basalt C++20 `Qwen3.8-27B NVFP4` + Live SM120 CUDA Fork-Join Kernel)

| Category (`--spec 16`, 100% VRAM-resident, Plain AR = `84.46 tok/s`) | Basalt Native (`OFF`) | **Basalt + LLR v2/v3 (`ON`)** | Delta (`11/11` Bit-Exact) |
|---|---:|---:|---:|
| **Code-Edit Turn-2 (`code_edit_2`)** | 445.05 tok/s | **525.79 tok/s** | **+18.14%** |
| **Code-Edit Category Avg** | 535.53 tok/s | **562.37 tok/s** | **+5.01%** |
| **Structured JSON** (`json_2`: `+3.12%`) | 390.27 tok/s | **397.39 tok/s** | **+1.82%** |
| **GSM8K Math** | 442.47 tok/s | **445.47 tok/s** | **+0.68%** |
| **HumanEval Code** | 362.65 tok/s | **363.44 tok/s** | **+0.22%** |
| **Overall ABBA Mean** | 426.49 tok/s (`5.05×`) | **433.57 tok/s (`5.13×`)** | **+1.66% (Zero Regression)** |

**Live Blackwell SM120 CUDA Fork-Join Gated-DeltaNet Kernel (`gdn_tree_window.cu`, `nvcc 13.0.88 -arch=sm_120`, 500-iter microbenchmark at `Qwen3.8-27B` geometry `n_embd=5120, h_k=16, h_v=48, S=128, N=16`)**:

| Kernel Configuration | LIFO Slots | SMEM / Block | Max Error | Latency / Layer | 36-Layer Total | vs Naive Chains |
|---|---:|---:|---:|---:|---:|---:|
| Basalt Upstream Linear `dec_gdn_rec_split` (`T=16`) | 0 | 40,576 B | Reference | 28.77 μs | 1.036 ms | — |
| **LLR SM120 `dec_gdn_rec_tree` (Star 4-Branch, `D_fork=1`)** | **1** | **40,576 B (+0 B!)** | **`0.00e+00`** | **39.62 μs** | **1.426 ms** | **`1.36×`** (vs 53.89 μs) |
| **LLR SM120 `dec_gdn_rec_tree` (Nested 3-Fork 5-Branch, `D_fork=2`)** | **2** | **52,864 B** | **`0.00e+00`** | **56.34 μs** | **2.028 ms** | **`1.17×`** (vs 65.66 μs) |
| **LLR SM120 `gdn_tree_commit` (4-token accepted non-contiguous path)** | — | 1,536 B | **`0.00e+00`** | **10.24 μs** | **0.369 ms** | — |

---

## Mathematical Losslessness

Run the complete **35-test** Python verification suite locally (CPU or CUDA):

```bash
pytest -v
```

And inside Basalt (`integrations/basalt/`), all **5 C++20/SM120-CUDA `ctest` suites** (`suffix_drafter_test`, `draft_policy_test`, `llr_regrafter_test`, `deltanet_tree_verify_test`, `gdn_tree_cuda_test`) pass in `0.49s` on Blackwell G4, proving `0.00e+00` bit-exact parity for both C++20 and SM120 CUDA Fork-Join Gated-DeltaNet tree verification and non-contiguous path commits.

---

## Citation

```bibtex
@misc{li2026llr,
  title  = {LLR: Lossless Logit Regrafting for Multi-Source Speculative Tree Decoding across Transformer and Hybrid Linear-Attention LLMs},
  author = {Liangrui Li},
  year   = {2026},
  url    = {https://github.com/larryllr/LLR}
}
```

## License

Licensed under the [Apache License 2.0](LICENSE).
