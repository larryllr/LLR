# LLR × Basalt C++20 / Blackwell SM120 CUDA Integration

This directory contains two strictly opt-in, zero-regression integrations of **LLR (Lossless Logit Regrafting)** for [jesdga95/basalt](https://github.com/jesdga95/basalt):

1. **End-to-End Blackwell SM120 Multi-Branch Tree Verifier (`apply_llr_tree_patch.py`, `BASALT_LLR_TREE=1`)** — Targets upstream Basalt HEAD (`148bc44`, `v0.5.7+` dense hybrid **Gated-DeltaNet + Full-Attention GQA + DFlash 2**):
   - **Fused 4-Block SM120 Cluster Fork-Join GDN Kernel** (`src/kernels/cuda/gdn_tree_window.cu`): `dec_gdn_rec_tree_fused_dev` verifies arbitrary DFS-ordered multi-branch trees in ONE CUDA launch with `early_trigger = true` PDL overlap, 4× distributed gate projection (`cluster.map_shared_rank`), fused gated RMSNorm + BF16 write (zero intermediate `a.o` HBM traffic), and `0.000e+00` bit-exact parity (`0` BF16 mismatches) vs upstream `dec_gdn_rec`.
   - **Zero-Extra-SMEM 2-Blocks/SM LIFO Slot Union (`n_slots = 1`)**: Under Heavy-Child-Last DFS, the single 16 KB fork checkpoint unions inside the dead 20.5 KB `wab` buffer (`32,320 B` for `T <= 8`, `43,008 B` for `T <= 16`) — keeping **full 2 blocks/SM cluster occupancy** across all 48 GDN layers (**`36.9 μs/layer`** vs `53.3 μs/layer` at `n_slots = 2` / `55,296 B`, **`1.44×` faster**, only `+0.39 ms` across 48 layers vs linear `dec_gdn_rec`!).
   - **Tree-Masked Full-Attention GQA + Single-Launch Multi-Layer KV Compaction** (`gqa_attn.cu`): Device-resident `tree_mask_dev` ancestor bitmasks inside `decode_mma_kernel` plus `gqa_compact_kv_path_layers` supporting FP16, INT8, NVFP4, and streamed `KvFar` caches (`0` mismatches).
   - **GPU Best-First Markov Tree Extractor** (`dense_ops.cu::candidate_tree_kernel`): Extracts a 16-node multi-branch Markov tree directly from DFlash 2's `(lp_rows, h, pred, succ)` in a single GPU block (~20 μs, zero extra drafter passes).
   - **Hardware-Aligned 2-Regime Tree Planner** (`include/basalt/spec/llr_tree_planner.hpp`): Merges DFlash 2 Markov trees, Tier-1 Suffix continuations, Main-Leaf→Suffix extensions, Counterfactual Sibling→Suffix spines, and an online 3-gram bank; selects between linear 1D chains (`wg[t]`), 1-Tile Fast Trees (`T = 8`, `nt = 1`), and 2-Tile Wide Trees (`T = 16`, `nt = 2`) aligned to `window_gemm.cu`'s 8-row tile boundary (at most 2 tree CUDA graphs).
   - **Passes 4/4 Official Basalt CI Checks** (`check_stderr_logging.sh`, `check_model_layering.sh`, `check_cu_includes.sh`, `check_platform_boundary.sh`) and **4/4 SM120 `ctest` suites** (`tree_e2e_cuda_test`, `dense_ops_parity`, `suffix_drafter_test`, `draft_policy_test`).

2. **1D Linear Route C v3 Regrafter (`apply_llr_patch.py`, `BASALT_LLR=1`)** — Zero-regression 1D linear chain regrafter with persistent Tier-2 corpus (`BASALT_LLR_CORPUS_FILE`), Top-K harvesting, and Dual-Confirmed Zero-Draft Fast-Path across both `qwen4exp` (`125B`) and `session_engine` (`27B`).

---

## Verified Blackwell G4 (`RTX PRO 6000 96GB`, SM120) End-to-End Benchmarks

Model: **`Qwen3.8-27B-QUASAR-NVFP4.basalt`** (19.7 GiB, 100% VRAM-resident, `--max-context 16384 --parallel 1 --spec 16`, 11 prompts × 256 tokens = 2,809 tokens, greedy `T=0`, interleaved ABBA `Chain / Tree / Tree / Chain` + Wide/Full16 ablations):

| Mode | `code_edit` | `humaneval` | `gsm8k` | `structured` | **Overall** | vs Plain AR (`84.82`) | vs Upstream Chain | Exact Match |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Plain AR (`--spec 0`) | 84.57 | 84.92 | 84.92 | 84.88 | **84.82 tok/s** | 1.00× | — | 11/11 (ref) |
| Upstream Basalt 1D Chain (ABBA) | 548.84 | 363.36 | 463.66 | 401.41 | **436.71 tok/s** | 5.15× | baseline | **11/11** |
| **SM120 Tree 1-Slot (`BASALT_LLR_TREE=1`, ABBA)** | **584.71** (`+6.53%`) | **367.99** (`+1.28%`) | 458.06 (`-1.21%`) | **423.14** (`+5.41%`) | **447.64 tok/s** | **5.28×** | **`+2.50%`** | **10/11** |
| **SM120 Tree 1-Slot Wide (`WIDE=1`)** | **607.54** (`+10.69%`) | **374.84** (`+3.16%`) | **467.21** (`+0.77%`) | **408.55** (`+1.78%`) | **453.17 tok/s** | **5.34×** | **`+3.77%`** | **9/11** |
| **SM120 Tree 1-Slot Full16 (`WIDE=1, MIN_T=16`)** | **597.66** (`+8.89%`) | **376.14** (`+3.52%`) | **464.33** (`+0.15%`) | 399.31 (`-0.52%`) | **449.35 tok/s** | **5.30×** | **`+2.89%`** | **9/11** |

- **Peak Prompt Speedups (`SM120 Tree Wide`)**: `code_edit_3` **`544.9 → 710.32 tok/s` (`+30.4%`, `8.37×` vs AR)**, `humaneval_1` **`286.7 → 316.99 tok/s` (`+10.6%`)**, `gsm8k_1` **`464.7 → 487.62 tok/s` (`+4.9%`)**, `code_edit_1` **`658.3 → 680.89 tok/s` (`+3.4%`, `8.08×` vs AR)**, and `json_2` (`ABBA`) **`423.1 → 449.48 tok/s` (`+6.2%`)**.
- **Exactness Audit**: All GDN cluster tree kernels & multi-layer path commits match linear GDN at **`0.000e+00`** (`0` BF16 mismatches), and FP16/INT8/NVFP4 KV compaction has **`0` mismatches**. Non-contiguous attention branch nodes crossing `CHUNK = 32` boundaries have `max |Δ| = 3.51e-05` (standard FP16/FP32 MMA & chunk-merge non-associativity), yielding `11/11` bit-exact parity at `T <= 8` and `9–10/11` full-sequence exact match at `T = 16` (sole diffs are near-tie synonyms such as `"Edge AI"` vs `"Edge"`).

### SM120 Fused 4-Block Cluster Kernel Microbenchmark (`tree_e2e_cuda_test`, 400 iters, 48 GDN layers)

| Kernel (`n_embd=5120, h_k=16, h_v=48, S=128`) | `T = 8` (`nt=1`) | `T = 16` (`nt=2`) | SMEM (`T=16`) | Max Error |
|---|---:|---:|---:|---:|
| Upstream Linear `dec_gdn_rec` | 18.2 μs (0.88 ms / 48L) | 28.7 μs (1.38 ms / 48L) | 42,880 B (2 blk/SM) | Reference |
| **SM120 Fused Tree `n_slots=1` (Default)** | **20.2 μs (0.97 ms / 48L)** | **36.9 μs (1.77 ms / 48L)** | **43,008 B (2 blk/SM)** | **`0.000e+00`** |
| SM120 Fused Tree `n_slots=2` (Fallback) | 20.2 μs (0.97 ms / 48L) | 53.3 μs (2.56 ms / 48L) | 55,296 B (1 blk/SM) | `0.000e+00` |

---

## Quick Usage

```bash
git clone https://github.com/jesdga95/basalt.git && cd basalt
python /path/to/LLR/integrations/basalt/apply_llr_tree_patch.py .

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen35 -DBUILD_TESTING=ON
cmake --build build --target basalt tree_e2e_cuda_test dense_ops_parity suffix_drafter_test draft_policy_test -j
ctest --test-dir build -R 'tree_e2e_cuda_test|dense_ops_parity|suffix_drafter_test|draft_policy_test' --output-on-failure -V

# Run with end-to-end SM120 Multi-Branch Tree Verification:
BASALT_LLR_TREE=1 BASALT_LLR_TREE_WIDE=1 ./bin/basalt serve Qwen3.8-27B-QUASAR-NVFP4.basalt --spec 16 --max-context 16384 --parallel 1
```
