<div align="center">

# LLR: Lossless Logit Regrafting

**100% Mathematically Lossless Multi-Source Speculative Tree Decoding, Roofline Fusion & Zero-Dependency Quantization, and Blackwell SM120 Hybrid Linear-Attention Co-Design**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](https://pytorch.org/)
[![Lossless](https://img.shields.io/badge/Distribution-100%25_Mathematically_Lossless-16a34a.svg)](#mathematical-losslessness)
[![Tests](https://img.shields.io/badge/Tests-41%2F41_PyTest_%2B_16%2F16_Basalt%2FStrata_C%2B%2B20%2FCUDA-2563eb.svg)](#mathematical-losslessness)

</div>

**LLR (Lossless Logit Regrafting)** is a pure inference-time, **zero-retraining**, **multi-round filtration-exact** speculative decoding framework that stacks orthogonally on top of **any** drafter — 1-layer **EAGLE-3 / MTP heads**, standalone small draft models (`Qwen2.5-0.5B`), or **zero-draft model-free decoding (0 GB extra VRAM)** — across both pure Transformers (**7B–32B**: Qwen3, Llama-3.1, Qwen2.5) and Blackwell SM120 dense hybrid linear-attention models (**`Qwen3.8-27B`** Basalt C++20/CUDA NVFP4).

<p align="center">
  <img src="assets/llr_l4_hero.png" alt="LLR 6-Scale Real-GPU Benchmark Suite" width="100%" />
</p>
<p align="center">
  <img src="assets/llr_mechanics_scaling.png" alt="LLR SM120 Memory Bound, Long-Context Scaling & Temperature Sweep" width="100%" />
</p>

---

## Key Highlights (All Real-GPU Measured & Lossless Audited)

- **Up to `112.33 tok/s` (`7.80×` vs BF16 AR / `2.45×` vs same-precision W4A16 AR / `1.46×` vs W4A16 E3-Tree) on a single NVIDIA L4 (`Qwen3-8B`) in just `5.73 GiB` total VRAM** (`0/48` audit errors!):
  - Stacking our zero-dependency **Target Operator Fusion** (`F.rms_norm` + `Fused QKV` + `Fused GateUp` + single-pass HBM **Triton SwiGLU**) + **Single-Weight-Read Split-K W4A16 INT4** + **Rowwise FP8 `lm_head`** + **LLR Ultra** (`LLRConfig.ultra()`) slashes `Q=1` pass time from `68.94 → 20.65 ms` and `B=48` from `85.92 → 40.13 ms`:
    - **Code-Edit (`T=0`)**: **`112.33 tok/s` (`7.80×` vs BF16 AR, `2.45×` vs W4A16 AR, `+45.7%` vs W4A16 E3-Tree, `err=0`)** — and **Zero-Draft LLR (`0 GB` draft VRAM) hits `97.39 tok/s` (`+26.3%` over Vanilla E3-Tree!)**
    - **HumanEval (`T=0`)**: **`94.96 tok/s` (`6.59×` vs BF16 AR, `2.02×` vs W4A16 AR, `+28.0%` vs W4A16 E3-Tree, `err=0`)**
  - **Rowwise FP8 + FP8 `lm_head` (`8.85 GiB` total VRAM)**: **`95.55 tok/s`** on Code-Edit (`4.16×` vs FP8 AR, `+51.3%` vs FP8 E3-Tree), **`85.10 tok/s`** on HumanEval (`3.68×` vs FP8 AR, `+33.0%` vs FP8 E3-Tree).
- **32B Pure Transformer Scale Proof on Blackwell G4 96GB (`Qwen/Qwen3-32B` + `RedHatAI/Qwen3-32B-speculator.eagle3`, `0/48` audit errors!)**:
  - **BF16 Fused Ops** (`257× F.rms_norm + 64× Fused QKV + 64× Fused GateUp + Triton SwiGLU`, `63.81 GiB`): Code-Edit **`111.03 tok/s` (`5.50×` vs BF16 AR, `+31.1%` vs E3-Tree, `τ=6.44`)**, HumanEval **`88.10 tok/s` (`4.34×`, `+13.5%` vs Tree)**; **Zero-Draft LLR (`0 GB` draft)** reaches **`63.39 tok/s` (`3.14×`)** on Code-Edit!
  - **Fused Ops + Split-K W4A16 v2 + Rowwise FP8 `lm_head` (`20.07 GiB` total VRAM — fits a single 24GB GPU!)**: Code-Edit **`127.98 tok/s` (`6.34×` vs BF16 AR, `2.16×` vs W4A16 AR, `+22.2%` vs W4A16 Tree)**, HumanEval **`107.17 tok/s` (`5.28×` vs BF16 AR, `1.78×` vs W4A16 AR, `+12.9%` vs W4A16 Tree)**.
- **3-Family BF16 Cross-Architecture Proof & Three-Regime Paired Attribution on NVIDIA L4 (`N=16–32, cap 256 tok`)**:
  - **`Qwen3-8B` + EAGLE-3**: Code-Edit **`60.21–62.37 tok/s` (`3.97–4.18×` same-run AR, `+43.9%` to `+49.0%` vs Triton E3-Tree)**, HumanEval **`57.73 (4.00×, +31.9%)`**, GSM8K **`49.46 (3.43×)`**, MT-Bench `T=0.7` **`32.98 (+4.4%)`**; External Tier-2 Corpus proof **`+6.5%`** with **`2.5×`** more Fast-Path hits (`123/137`).
  - **Three-Regime Paired Attribution (95% paired bootstrap CIs, same Triton GQA kernel)**:
    - **Regime 1 — Zero-Draft (`0 GB` extra VRAM, `56/56` prompts faster across 2 families!)**: 3-way counterfactual regrafting alone adds **`+12.03%`** (`[+9.86%, +14.17%]`, `32/32`) on **`Qwen3-8B`** and **`+14.73%`** (`[+12.56%, +16.94%]`, `24/24`, **`+15.92%`** on unseen low-repeat HumanEval/MT-Bench!) on **`Llama-3.1-8B-Instruct`**.
    - **Regime 2 — 1D MTP / Chain (`Qwen3-8B`, `N=32`, fixed `B=16` bucket, ZERO Suffix)**: pure 3-way regrafting alone adds **`+4.06%`** (`[+2.76%, +5.27%]`, `28/32`, `1,120` tokens salvaged), pure rejected-logit recycling (3-way regraft + 3-gram bank, **no Suffix**) adds **`+12.78%`** (`[+11.03%, +14.54%]`, `31/32`; **`+15.96%`** CE, **`+9.50%`** on unseen low-repeat tasks, `2,187` tokens salvaged), 1D MTP + Full LLR adds **`+39.07%`** (`+61.83%` CE), and Full LLR Tree adds **`+53.34%`** (**`32/32` wins**, `+67.69%` CE, `+40.47%` low-repeat)!
    - **Regime 3 — Wide `B=48` EAGLE-3 Tree (`Qwen3-8B`, `N=32`)**: the online 3-gram bank adds **`+4.04%`** (`[+2.36%, +5.74%]`; **`+6.59%`** on CE) over an in-engine SuffixDecoding-style baseline, while passive 3-way regrafting (`C1b`, `enable_graft_fast_path=False`, now default in `LLRConfig.recommended()`) achieves the highest overall `τ = 4.86` and **`62.37 tok/s` (`τ = 5.55`, `+49.0%` vs E3-Tree)** on Code-Edit.
  - **`Llama-3.1-8B-Instruct` + RedHatAI EAGLE-3** (`0/88` mismatches): Code-Edit **`61.30 tok/s (4.10×, +18.5% vs Triton E3-Tree)`**, HumanEval **`54.20 (3.62×, +4.9%)`**, GSM8K **`50.80 (3.40×, parity)`**, MT-Bench **`40.71 (2.72×)`**.
  - **`Qwen2.5-7B-Instruct` + `0.5B` (Odd `G=7` GQA, `0/72` mismatches)**: Code-Edit **`42.98 tok/s (2.66×, +49.5% vs Std-SD)`**, HumanEval **`29.13 (+23.2%)`**, GSM8K **`34.45 (+22.4%)`**, MT-Bench **`22.52 (+33.9%)`**.
- **Blackwell G4 96GB (`RTX PRO 6000` SM120) Dense Hybrid Gated-DeltaNet + Full-Attention GQA + DFlash 2 (Basalt C++20/CUDA)**:
  - **End-to-End SM120 Multi-Branch Tree Verifier Inside Basalt** ([integrations/basalt/](integrations/basalt/README.md), `BASALT_LLR_TREE=1`, passes **4/4 Basalt CI checks** & **4/4 SM120 `ctest`**): wires our **Fused 4-Block SM120 Cluster Fork-Join GDN Kernel** (`dec_gdn_rec_tree_fused_dev`, `early_trigger` PDL overlap, `0.000e+00` / `0` BF16 mismatches), **Zero-Extra-SMEM `n_slots=1` 2-blocks/SM occupancy** (`32.3 KB` at `T<=8`, `43.0 KB` at `T=16` -> **`36.9 μs/layer`** vs `53.3 μs` at `n_slots=2` `55.3 KB`, **`1.44×` faster**, only `+0.39 ms` across 48 GDN layers vs linear!), **Tree-Masked GQA + FP16/INT8/NVFP4 KV Compaction** (`0` mismatches), GPU DFlash2 Markov Tree extractor (`candidate_tree_kernel`), and Hardware-Aligned 2-Regime (`T ∈ {8, 16}`) Tree Planner directly into dense hybrid `Qwen3.8-27B-QUASAR-NVFP4`:
    - **ABBA (`Chain / Tree / Tree / Chain`)**: **`436.71 → 447.64 tok/s` (`+2.50%`, `5.28×` vs Plain AR `84.82 tok/s`, `10/11` exact match; `T<=8` tree achieves `383.23 tok/s`, `11/11` exact)**, with **`+6.53%`** on `code_edit` (`584.71 tok/s`) and **`+5.41%`** on `structured` (`423.14 tok/s`).
    - **Wide 2-Regime (`BASALT_LLR_TREE_WIDE=1`)**: **`453.17 tok/s` (`+3.77%`, `5.34×` vs Plain AR, `9/11` exact)** — **ALL 4 categories positive simultaneously** (`code_edit 607.54` **`+10.69%`**, `humaneval 374.84` **`+3.16%`**, `gsm8k 467.21` **`+0.77%`**, `structured 408.55` **`+1.78%`**), peaking at **`710.32 tok/s` (`+30.4%`, `8.37×` vs AR)** on `code_edit_3`!
  - **1D Linear Route C v2/v3 (`BASALT_LLR=1`, ABBA `OFF/ON/ON/OFF`, `11/11` bit-exact)**: **`+18.14%`** on Turn-2 `code_edit_2` (`445.05 → 525.79 tok/s`), zero-regression across all 4 categories (`426.49 → 433.57 tok/s`).
  - **Provable Heavy-Child-Last DFS LIFO Bound (Proposition 1)**: $D_{\text{fork}} \le \lfloor \log_2 L \rfloor \le 3 \implies \le 69{,}376\,\text{B}$ (`67.75 KiB`, non-fused) and $\le 71{,}680\,\text{B}$ (`70.00 KiB`, fused cluster) `< 101,376 B` (`99 KiB` SM120 limit) for **every** 16-node tree, and $D_{\text{fork}} \le 1 \implies 43{,}008\,\text{B}$ (2 blocks/SM) for active serving trees!
- **Long-Context Scaling (`512 → 8192`) & Cross-Round Filtration-Exact Stochastic Sweep (`T = 0.0 → 1.0`, `Qwen3-8B` BF16 on L4)**:
  - **Triton Dynamic-KV GQA (`B=48`, 8K cap)**: **`1.57×`** faster than Static-KV HF SDPA at `L=512` (`77.35 vs 121.78 ms`) and **`1.52×`** faster than Dynamic-KV HF SDPA (`1.36×` vs Static-KV SDPA) at `L=8192` (`90.45 vs 137.87 ms`, **`4.2×`** flatter slope!).
  - **Stochastic Sampling (`top_p=0.9`, `N=12` mixed, Cross-Round Filtration-Exact Verifier)**: LLR sustains **`+30.75%`** at `T=0.0` (`54.57 vs 41.74`, CI `[+19.71%, +43.99%]`, `12/12` wins), **`+24.57%`** at `T=0.6` (`45.93 vs 36.87`, CI `[+12.12%, +39.32%]`, `10/12`), **`+28.53%`** at `T=0.8` (`46.90 vs 36.49`, CI `[+17.95%, +41.64%]`, `11/12`), and **`+24.80%`** at `T=1.0` (`47.36 vs 37.95`, CI `[+9.79%, +42.13%]`, `9/12`), backed by a reproducible **30,000-trial 6-regime all-lineage $\chi^2$ audit + 3-counterexample suite** (`python scripts/run_chi2_audit.py --trials 5000 --seed 20261129 --max-nodes 10`, all $p \in [0.125, 0.779]$).
- **Turnkey Ecosystem & Reference Serving Plugins**:
  - One-command OpenAI-compatible local server (**`llr-serve`**) with live **`/v1/llr/corpus`** endpoint + **VS Code / Cursor Companion Extension** ([integrations/vscode-llr-corpus](integrations/vscode-llr-corpus/README.md));
  - Reference **vLLM V1 general plugin** (`vllm.general_plugins` entry point), **SGLang `EAGLEWorker` adapter**, **`llr-index-repo`** Git corpus CLI, and **`7.05 μs/query` C++17 `FastSuffixIndex`**.

---

## Core Architecture

1. **Counterfactual Spine Salvage & 3-Way Edit Regrafting (`Sub / Ins / Del` + Top-2 Sibling + $p_{\text{cf}}$)**: Recycles already-computed target logits from rejected branches into the next verification lattice (`llr/spine.py`, `llr/graft.py`).
2. **Two-Tier Persistent `CorpusSuffixIndex` + 3-Gram Target Bank + C++17 Accelerator**: Captures session-local and repository/RAG/multi-turn continuations in **`7.05 μs`** (`llr/suffix_bank.py`, `llr/fast_cpu/`), firing Dual-Confirmed Zero-Draft Fast-Paths.
3. **Custom Triton Dynamic-KV GQA Tree Attention (`llr/triton_tree_attn.py`)**: Zero-model-edit HF registration (`ALL_ATTENTION_FUNCTIONS["llr_tree"]`) supporting odd GQA (`G=7`), dynamic CUDA-Graph KV bounds, and `-8.5% to -10.2%` faster tree verification.
4. **Roofline Target Fusion + Zero-Dependency Quantization (`llr/target_opt.py`, `llr/quant.py`)**: `F.rms_norm` + fused `QKV` + fused `GateUp` + single-pass Triton SwiGLU stacked with Per-Token Rowwise FP8 and Single-Weight-Read Split-K W4A16 INT4 (`5.73 GiB` for 8B, `20.07 GiB` for 32B!).
5. **Hardware-Calibrated DP Tree & Online EMA Controller (`llr/tree_dp.py`, `llr/adaptive.py`)**: Strictly-causal dynamic bucket & frontier control (`LLRConfig.ultra()` / `LLRConfig.recommended()`).
6. **Basalt & Strata C++20 / SM120-CUDA Integrations (`integrations/basalt/`, `integrations/strata/`)**:
   - **Basalt (`v0.5.7+` HEAD `148bc44`)**: Complete **End-to-End SM120 Multi-Branch Tree Verifier** ([integrations/basalt/apply_llr_tree_patch.py](integrations/basalt/apply_llr_tree_patch.py), `BASALT_LLR_TREE=1` — fused 4-block SM120 cluster GDN kernel, tree-masked GQA + FP16/INT8/NVFP4 KV compaction, GPU DFlash2 Markov tree extractor, and 2-regime `T∈{8,16}` planner), plus 1D linear Route C v2/v3 (`apply_llr_patch.py`, `BASALT_LLR=1`), C++20 `DeltaNetTreeVerifier`, and self-contained Colab G4 notebook ([notebooks/colab_llm_unified_LLR_Bench.ipynb](notebooks/colab_llm_unified_LLR_Bench.ipynb)).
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

### 4. Reference Serving Plugins (vLLM V1 & SGLang)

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

### C. Blackwell G4 96GB Hybrid Linear-Attention (Basalt C++20 `Qwen3.8-27B NVFP4` — End-to-End SM120 Multi-Branch Tree vs 1D Chain)

**End-to-End Serving on `Qwen3.8-27B-QUASAR-NVFP4` (`--spec 16`, 100% VRAM-resident, `11` prompts × `256` tok, Plain AR = `84.82 tok/s`)**:

| Mode | `code_edit` | `humaneval` | `gsm8k` | `structured` | **Overall** | vs AR / vs Chain | Exact Match |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain AR (`--spec 0`) | 84.57 | 84.92 | 84.92 | 84.88 | **84.82 tok/s** | 1.00× / — | 11/11 (ref) |
| Upstream Basalt 1D Chain (ABBA) | 548.84 | 363.36 | 463.66 | 401.41 | **436.71 tok/s** | 5.15× / baseline | **11/11** |
| Basalt + SM120 Tree `T<=8` (1-Slot) | 449.26 | 337.51 | 395.29 | 361.20 | **383.23 tok/s** | 4.52× / -12.3% | **11/11** |
| **Basalt + SM120 Tree 1-Slot (`BASALT_LLR_TREE=1`, ABBA)** | **584.71** (`+6.53%`) | **367.99** (`+1.28%`) | 458.06 (`-1.21%`) | **423.14** (`+5.41%`) | **447.64 tok/s** | **5.28× / +2.50%** | **10/11** |
| **Basalt + SM120 Tree 1-Slot Wide (`WIDE=1`)** | **607.54** (`+10.69%`) | **374.84** (`+3.16%`) | **467.21** (`+0.77%`) | **408.55** (`+1.78%`) | **453.17 tok/s** | **5.34× / +3.77%** | **9/11** (`710.3 tok/s` peak!) |
| Basalt + 1D LLR Route C v2/v3 (`BASALT_LLR=1`, ABBA) | 562.37 (`+5.01%`) | 363.44 (`+0.22%`) | 445.47 (`+0.68%`) | 397.39 (`+1.82%`) | 433.57 tok/s | 5.13× / +1.66% | **11/11** (`+18.1%` Turn-2) |

**Live Blackwell SM120 CUDA Fork-Join Gated-DeltaNet Kernel (`gdn_tree_window.cu`, `nvcc 13.0.88 -arch=sm_120`, `Qwen3.8-27B` geometry `n_embd=5120, h_k=16, h_v=48, S=128`)**:

| Kernel Configuration | LIFO Slots | SMEM / Block | Max Error | Latency / Layer | 48-Layer Total | Occupancy / Speedup |
|---|---:|---:|---:|---:|---:|---|
| Upstream Linear Fused Cluster `dec_gdn_rec` (`T=8 / T=16`) | 0 | 32.2 / 42.9 KB | Reference | 18.2 / 28.7 μs | 0.88 / 1.38 ms | 2 blocks/SM (baseline) |
| **SM120 Fused Cluster Tree `dec_gdn_rec_tree_fused_dev` (`T=8`, `D_fork=1`)** | **1** | **32,320 B (+128 B)** | **`0.000e+00`** | **20.2 μs** | **0.97 ms** | **2 blocks/SM (+0.09 ms / 48L)** |
| **SM120 Fused Cluster Tree `dec_gdn_rec_tree_fused_dev` (`T=16`, `D_fork=1`)** | **1** | **43,008 B (+128 B)** | **`0.000e+00`** | **36.9 μs** | **1.77 ms** | **2 blocks/SM (`1.44×` vs 2-slot!)** |
| SM120 Fused Cluster Tree `dec_gdn_rec_tree_fused_dev` (`T=16`, `D_fork=2`) | 2 | 55,296 B | `0.000e+00` | 53.3 μs | 2.56 ms | 1 block/SM (fallback tier) |
| Non-Cluster Split `dec_gdn_rec_tree` (Star 4-Branch, `D_fork=1`, `T=16`) | 1 | 40,704 B (+128 B) | `0.000e+00` | 39.62 μs | 1.90 ms | `1.36×` vs 4 naive chains (53.89 μs) |
| Multi-Layer `gdn_tree_commit_layers` (4-token non-contiguous path) | — | 1,536 B | `0.000e+00` | 10.24 μs | 0.49 ms | Single-launch pipelined across 48L |

---

## Mathematical Losslessness

Run the complete **41-test** Python verification suite (including all 3 stochastic counterexamples—saturated budgets + 3-round cross-round `INS`/`SUB` collision—greedy exact-tie `torch.argmax` parity across FP32/BF16, Target-First reference verifier parity, 30,000-trial 6-regime all-lineage $\chi^2$ audit, and 20,001-tree Proposition 1 verification) locally (CPU or CUDA):

```bash
pytest -v
python scripts/run_chi2_audit.py --trials 5000 --seed 20261129 --max-nodes 10
```

And inside Basalt (`integrations/basalt/`), both the **4 end-to-end SM120 tree `ctest` suites** (`tree_e2e_cuda_test`, `dense_ops_parity`, `suffix_drafter_test`, `draft_policy_test` in `1.51s`, plus 4/4 Basalt CI checks) and the **5 1D/kernel `ctest` suites** (`llr_regrafter_test`, `deltanet_tree_verify_test`, `gdn_tree_cuda_test`, ...) pass on Blackwell G4, proving `0.000e+00` bit-exact parity (`0` BF16 mismatches) for fused 4-block SM120 cluster Gated-DeltaNet tree verification, multi-layer path commits, and `0`-mismatch FP16/INT8/NVFP4 KV compaction.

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
