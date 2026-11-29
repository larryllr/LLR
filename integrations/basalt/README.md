# LLR × Basalt C++20 / Blackwell SM120 CUDA Integration

This directory contains two strictly opt-in, zero-regression integrations of **LLR (Lossless Logit Regrafting)** for [jesdga95/basalt](https://github.com/jesdga95/basalt):

1. **End-to-End Blackwell SM120 Multi-Branch Tree Verifier (`apply_llr_tree_patch.py`, `BASALT_LLR_TREE=1`)** — Targets upstream Basalt HEAD (`148bc44`, `v0.5.7+` dense hybrid **Gated-DeltaNet + Full-Attention GQA + DFlash 2**), supporting up to **`T = 32`** verification trees with **literal `0.000e+00` bit-exact GDN & GQA parity (`11/11` bit-exact vs Plain AR across all modes)**:
   - **Fused 4-Block SM120 Cluster Fork-Join GDN Kernel (`T <= 32`)** (`src/kernels/cuda/gdn_tree_window.cu`): `dec_gdn_rec_tree_fused_dev` verifies arbitrary DFS-ordered multi-branch trees up to `T = 32` in ONE CUDA launch with `early_trigger = true` PDL overlap, 4× distributed gate projection (`cluster.map_shared_rank`), fused gated RMSNorm + BF16 write (zero intermediate `a.o` HBM traffic), register-cached conv for `T <= 16` + reverse-DFS in-place SMEM conv for `T = 32`, and **`0.000e+00` bit-exact parity** (`0` BF16 mismatches) vs upstream `dec_gdn_rec` (including 20-node non-contiguous wide path commit `gdn_tree_commit_layers_wide_kernel`).
   - **Zero-Extra-SMEM 2-Blocks/SM LIFO Slot Union**: Under Heavy-Child-Last DFS, a 1-slot fork checkpoint unions inside the dead `20.5 KB` `wab` buffer (`32,448 B` for `T = 8`, `43,136 B` for `T = 16`) — keeping **full 2 blocks/SM cluster occupancy** across all 48 GDN layers (**`37.0 μs/layer`** vs `55.8 μs/layer` at `n_slots = 2` / `55,424 B`, **`1.51×` faster**, only `+0.40 ms` across 48 layers vs linear `dec_gdn_rec`!). At `T = 32`, `n_slots = 1` (`64,512 B`, `96.1 μs`) and `n_slots = 2` (`76,800 B < 99 KiB`, `95.9 μs`) share identical 1 block/SM occupancy with zero HBM checkpoint spills.
   - **Bit-Exact Logical-Order MMA Tail GQA + Multi-Layer KV Compaction** (`gqa_attn.cu`): `decode_mma_kernel` processes complete prefix chunks `[0, floor(pos0/32)*32)` identically to Plain AR, while `decode_tree_tail_mma_kernel` gathers the remaining logical prefix + active tree ancestors (`<= 63` cells, `1..2` chunks) in exact chronological order and folds them into `part_all` split `(c_split + tc) % gx` using the exact same `mma16816` QK^T, online softmax, FP16 `P`, and `mma16816` PV instructions as Plain AR. Verified at **`0.000e+00` max error** intra-chunk (`pos0=20`), cross-1-chunk (`pos0=29`), and cross-2-chunk `T=32` (`pos0=45`), with `0` FP16/INT8/NVFP4 KV compaction mismatches — eliminating ALL prior cross-chunk drift and delivering **`11/11` (100% bit-exact) text parity**!
   - **Real Rejected-Node `outv` 3-Way Counterfactual Spines & 3-Gram Bank + 3-Regime Planner** (`include/basalt/spec/llr_tree_planner.hpp`, `dense_ops.cu::candidate_tree_kernel`): Extracts up to 32-node Markov candidate trees from DFlash 2 in one GPU block (~20 μs), harvests rejected-node `outv` tokens into Del/Sub/Ins counterfactual spines + a target-verified 3-gram bank at zero GPU cost, and selects between linear chains (`wg[t]`), 1-Tile Fast Trees (`T=8, nt=1`), 2-Tile Wide Trees (`T=16, nt=2, 2 blk/SM`), and 4-Tile Super Trees (`T=32, nt=4, 1 blk/SM`) using online measured GPU costs.
   - **Passes 4/4 Official Basalt CI Checks** (`check_stderr_logging.sh`, `check_model_layering.sh`, `check_cu_includes.sh`, `check_platform_boundary.sh`) and **4/4 SM120 `ctest` suites** (`tree_e2e_cuda_test`, `dense_ops_parity`, `suffix_drafter_test`, `draft_policy_test` in `1.60s`).

2. **1D Linear Route C v3 Regrafter (`apply_llr_patch.py`, `BASALT_LLR=1`)** — Zero-regression 1D linear chain regrafter with persistent Tier-2 corpus (`BASALT_LLR_CORPUS_FILE`), Top-K harvesting, and Dual-Confirmed Zero-Draft Fast-Path across both `qwen4exp` (`125B`) and `session_engine` (`27B`).

---

## Verified Blackwell G4 (`RTX PRO 6000 96GB`, SM120) End-to-End Benchmarks

Model: **`Qwen3.8-27B-QUASAR-NVFP4.basalt`** (19.7 GiB, 100% VRAM-resident, `--max-context 16384 --parallel 1`, 11 prompts × 256 tokens = 2,809 tokens, greedy `T=0`, interleaved ABBA + controlled `T<=16` / `T<=32` ablations, archived in `outputs_g4/g4_basalt_route_a_results.json`):

| Mode (All **11/11 Bit-Exact** vs Plain AR!) | `code_edit` | `humaneval` | `gsm8k` | `structured` | **Overall** | vs Plain AR (`84.90`) | vs Upstream Chain16 | Exact Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain AR (`--spec 0`) | 84.85 | 84.93 | 84.92 | 84.91 | **84.90 tok/s** | 1.00× | — | **11/11** (ref) |
| Upstream Basalt 1D Chain (`--spec 16`, ABBA) | 564.94 | 364.38 | 458.74 | 397.72 | **437.79 tok/s** | 5.16× | baseline | **11/11** |
| Basalt 1D Chain (`--spec 32`) | 539.64 | 357.29 | 466.30 | 394.82 | 431.92 tok/s | 5.09× | `-1.34%` | **11/11** |
| **SM120 Tree `T<=16` (`BASALT_LLR_TREE=1`, Rec.)** | **579.99** (`+2.66%`) | **374.82** (`+2.86%`) | 457.20 (`-0.34%`) | **414.44** (`+4.21%`) | **447.56 tok/s** | **5.27×** | **`+2.23%`** | **11/11 (100%)** |
| SM120 Tree `T<=16` (`WIDE=0` ablation) | 561.13 (`-0.67%`) | 359.84 (`-1.25%`) | **461.07** (`+0.51%`) | **420.40** (`+5.70%`) | 440.69 tok/s | 5.19× | `+0.66%` | **11/11 (100%)** |
| **SM120 Tree `T<=32` (`--spec 32`, ABBA)** | **573.74** (`+1.56%` / **`+6.32%`** vs Ch32) | **369.47** (`+1.40%` / `+3.41%`) | 442.77 (`-3.48%`) | **403.57** (`+1.47%` / `+2.22%`) | **438.34 tok/s** | **5.16×** | `+0.12%` (**`+1.49%`** vs Ch32) | **11/11 (100%)** |
| SM120 Tree `T<=32` (`WIDE=0`, peak `CE-3: 673.9`) | **572.96** (`+1.42%`) | 362.57 (`-0.50%`) | 444.42 (`-3.12%`) | **414.14** (`+4.13%`) | 438.17 tok/s | 5.16× | `+0.09%` | **11/11 (100%)** |

- **100% Bit-Exact Consistency (`7/7` Audits = `11/11` Exact)**: Every single speculative mode matches Plain AR character-for-character across all 11 prompts (2,809 tokens) — zero text consistency cost!
- **Peak Bit-Exact Prompt Speedups**: `code_edit_3` reaches **`673.86 tok/s`** (`+17.2%` vs Chain16, `7.94×` AR) under `T<=32` and **`620.16 tok/s`** (`+7.9%`) under `T<=16`; `humaneval_1` jumps **`285.05 → 314.81 tok/s` (`+10.4%`)**; `json_1` jumps **`379.23 → 401.82 tok/s` (`+6.0%`)**.
- **Roofline Finding (`T<=16` vs `T<=32`)**: Because DFlash 2's native parallel block width is `<= 16`, extending verification to `T=32` drops SM120 GDN occupancy from `2 blk/SM` (`43.1 KB`, `1.78 ms/48L`) to `1 blk/SM` (`76.8 KB`, `4.60 ms/48L`) and doubles `window_gemm` to `nt=4` (`~17.7 ms → ~25.7 ms/round`, `+45%`). Thus `T<=16` (`447.56 tok/s`, `+2.23%`, `11/11` exact) is the optimal default operating point, while `T<=32` beats `1D Chain (--spec 32)` across Code-Edit (`+6.32%`), HumanEval (`+3.41%`), and Structured (`+2.22%`) and accelerates long verbatim spans up to `673.86 tok/s`.

### SM120 Fused 4-Block Cluster Kernel & Bit-Exact GQA Microbenchmark (`tree_e2e_cuda_test`, 400 iters, 48 GDN layers)

| Kernel (`n_embd=5120, h_k=16, h_v=48, S=128`) | `T = 8` (`nt=1`) | `T = 16` (`nt=2`) | `T = 32` (`nt=4`) | SMEM (`T=16 / T=32`) | Max Error |
|---|---:|---:|---:|---:|---:|
| Upstream Linear `dec_gdn_rec` | 17.5 μs (0.84 ms) | 28.7 μs (1.38 ms) | — | 42,880 B / — | Reference |
| **SM120 Fused Tree `n_slots=1` (2 blk/SM at `T<=16`)** | **22.5 μs (1.08 ms)** | **37.0 μs (1.78 ms)** | 96.1 μs (4.61 ms) | **43,136 B / 64,512 B** | **`0.000e+00`** |
| **SM120 Fused Tree `n_slots=2` (Nested Forks)** | 22.5 μs (1.08 ms) | 55.8 μs (2.68 ms) | **95.9 μs (4.60 ms)** | 55,424 B / **76,800 B** | **`0.000e+00`** |
| **GQA Logical-Tail MMA (`pos0=20 / 29 / 45 T=32`)** | — | — | — | 1–2 tail chunks | **`0.000e+00`** |

---

## Quick Usage

```bash
git clone https://github.com/jesdga95/basalt.git && cd basalt
python /path/to/LLR/integrations/basalt/apply_llr_tree_patch.py .

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen35 -DBUILD_TESTING=ON
cmake --build build --target basalt tree_e2e_cuda_test dense_ops_parity suffix_drafter_test draft_policy_test -j
ctest --test-dir build -R 'tree_e2e_cuda_test|dense_ops_parity|suffix_drafter_test|draft_policy_test' --output-on-failure -V

# Recommended (11/11 bit-exact, 2 blk/SM, +2.23% vs Upstream Chain16):
BASALT_LLR_TREE=1 ./bin/basalt serve Qwen3.8-27B-QUASAR-NVFP4.basalt --spec 16 --max-context 16384 --parallel 1

# Optional 3-regime super-trees up to T=32 (11/11 bit-exact, peak 673.9 tok/s on long verbatim edits):
BASALT_LLR_TREE=1 ./bin/basalt serve Qwen3.8-27B-QUASAR-NVFP4.basalt --spec 32 --max-context 16384 --parallel 1
```
