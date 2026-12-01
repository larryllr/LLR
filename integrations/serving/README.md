# Production Serving Integrations: Universal vLLM V1 Plugin (`method="llr"`) & Zero-Patch SGLang 2D-Tree CLI

LLR ships **two zero-patch, one-click third-party production serving integrations** with zero source forks:
1. **ONE Single Universal vLLM V1 General Plugin (`method="llr"`)**: Auto-discovered by stock `vllm>=0.34.0` via `vllm.general_plugins` (`method="llr_eagle3"` kept as a backwards-compatible alias). Automatically dispatches by `spec.model` across **Zero-Draft** (`~4 MiB` GPU Triton state), **EAGLE-3 / EAGLE** (auto SM89 FP8 draft + Zero-Sync Prefill + Uniform-Batch Dynamic `K`), **DFlash / DSpark** (auto-infers `K = block_size - 1`, zero-truncation parallel overlay), **MTP / MultiModuleMTP**, and **any Standalone Small Draft LLM**!
2. **One-Click Zero-Patch SGLang 2D-Tree LLR (`llr-sglang-serve`)**: Attaches directly onto unmodified `sglang>=0.5.10` / `0.5.23+` `EAGLEWorkerV2` (full CUDA-graphed 2D tree width `D = 32`, Zero-Draft 2D Suffix Fast-Path up to depth 24, zero-sync novel passthrough, high-signal 2D multi-source grafting; falls back cleanly to stock `EAGLEWorkerV2` on stochastic `T>0` or grammar batches). Highest single-stream `B = 1` speed (**`50.2 tok/s` cold**, **`118.9 tok/s` / `3.30×`** held-out `starlette`!)

---

## Quickstart 1: One-Click Universal vLLM V1 Plugin (`method="llr"`, Zero Patches)

Install `llr-spec` into your vLLM environment — **no vLLM source patches required**:

```bash
pip install -e .  # registers universal `method="llr"` via vllm.general_plugins
```

### CLI (`vllm serve`)

```bash
# 1. Zero-Extra-VRAM GPU LLR (~4 MiB Triton state; works on ANY model):
vllm serve Qwen/Qwen3-8B \
    --speculative-config '{"method": "llr", "num_speculative_tokens": 8}'

# 2. EAGLE-3 / EAGLE + GPU LLR (auto SM89 FP8 + Zero-Sync Prefill + Uniform Dynamic K):
vllm serve Qwen/Qwen3-8B \
    --speculative-config '{"method": "llr", "model": "Tengyunw/qwen3_8b_eagle3", "num_speculative_tokens": 8}'

# 3. DFlash / DSpark Block-Diffusion + GPU LLR (auto-infers K=15 for b16):
vllm serve Qwen/Qwen3-4B \
    --speculative-config '{"method": "llr", "model": "z-lab/Qwen3-4B-DFlash-b16"}'

# 4. Built-in MTP or Any Standalone Small Draft LLM + GPU LLR:
vllm serve Qwen/Qwen2.5-7B-Instruct \
    --speculative-config '{"method": "llr", "model": "Qwen/Qwen2.5-0.5B-Instruct", "num_speculative_tokens": 8}'

# 5. Workspace / Repo-Corpus Mode (index your codebase in ~0.3s for 3.3x-4.7x speedups!):
llr-index-repo --repo /path/to/repo --model Qwen/Qwen3-8B --out repo.llr.json
VLLM_LLR_CORPUS_PATH=repo.llr.json \
vllm serve Qwen/Qwen3-8B \
    --speculative-config '{"method": "llr", "model": "Tengyunw/qwen3_8b_eagle3", "num_speculative_tokens": 16}'
```

### Python (`vllm.LLM`)

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-8B",
    speculative_config={
        "method": "llr",
        "model": "Tengyunw/qwen3_8b_eagle3",  # omit for Zero-Draft, or pass DFlash / MTP / small draft LLM!
        "num_speculative_tokens": 8,
        # Optional: "speculator_options": {"corpus_path": "repo.llr.json", "tenant_isolation": False}
    },
)
outputs = llm.generate(["def merge_intervals(intervals):"], SamplingParams(temperature=0.0, max_tokens=160))
```

---

## Quickstart 2: One-Click Zero-Patch SGLang 2D-Tree LLR (`llr-sglang-serve`)

Launch an unmodified SGLang server (`sglang>=0.5.10` / `0.5.23+`) with full 2D-Tree LLR (`EAGLEWorkerV2`, in-place `VerifyMask.buffer`, depth-24 Zero-Draft 2D Fast-Path inside CUDA-graphed `D = 32`, zero-sync passthrough, high-signal 2D grafting):

```bash
# 1. Cold-corpus 2D-Tree LLR (smart EAGLE-3 defaults: steps=5, topk=4, draft_tokens=32, max_fp_depth=24):
llr-sglang-serve \
    --model-path Qwen/Qwen3-8B \
    --speculative-draft-model-path Tengyunw/qwen3_8b_eagle3 \
    --attention-backend triton \
    --port 30000

# 2. One-Click Workspace / Repo-Corpus 2D-Tree LLR (auto-indexes --repo in ~0.6s -> 4.13x B=1 / 3.17x B=8!):
llr-sglang-serve \
    --model-path Qwen/Qwen3-8B \
    --speculative-draft-model-path Tengyunw/qwen3_8b_eagle3 \
    --repo /path/to/your/codebase \
    --attention-backend triton \
    --port 30000
```

Or enable inside Python (`sglang.Engine`):

```python
from llr.plugins.sglang_plugin import enable_sglang_llr_runtime
import sglang as sgl

enable_sglang_llr_runtime(corpus_path="repo.llr.json", max_fastpath_depth=24)
engine = sgl.Engine(
    model_path="Qwen/Qwen3-8B",
    dtype="bfloat16",
    attention_backend="triton",
    speculative_algorithm="EAGLE3",
    speculative_draft_model_path="Tengyunw/qwen3_8b_eagle3",
    speculative_num_steps=5,
    speculative_eagle_topk=4,
    speculative_num_draft_tokens=32,
    disable_overlap_schedule=True,
)
```

---

## Real-GPU Benchmarks on Unmodified Stock Engines (NVIDIA L4 24 GiB & RTX 4080 12 GiB)

All offline cold-corpus benchmarks use 32 balanced prompts across 4 domains (Code-Edit, Structured JSON, CodeGen, GSM8K) submitted in fixed waves of size `B`, `max_tokens = 160`, `temperature = 0.0`, prefix/radix cache disabled, and clean state resets before every `B`. For live continuous arrivals and held-out repository attribution, see Sections 4 and 5 below.

### 1. Stock `vllm==0.34.0` No-Draft-Model `method="llr"` v2 (`K = 8`, `~4 MiB` GPU State)

#### NVIDIA L4 (24 GiB) — `Qwen/Qwen3-8B` BF16 (`outputs_l4_paper/l4_vllm_llr_v2.json`)

| Concurrency | Stock vLLM `AR` | Stock vLLM `ngram` | Stock vLLM `suffix` | **One-Click `llr` v2 (Ours)** | LLR vs `AR` | LLR vs `suffix` (95% CI) | E2E P95 (`suffix → LLR`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B = 1`** | `16.6 tok/s` | `22.0 tok/s` | `30.8 tok/s` (`τ=1.99`) | **`33.0 tok/s` (`τ=2.14`)** | **`1.99×`** (4/4 dom.) | **`+7.2%`** `[+4.3%, +9.7%]` | `8.04s → 7.32s` (`-9.0%`) |
| **`B = 4`** | `50.9 tok/s` | `49.1 tok/s` | `60.7 tok/s` (`τ=1.99`) | **`66.7 tok/s` (`τ=2.16`)** | **`1.31×`** (8/8 wav.) | **`+10.0%`** `[+7.2%, +12.9%]` | `9.18s → 8.37s` (`-8.8%`) |
| **`B = 8`** | `99.6 tok/s` | `93.0 tok/s` | `112.5 tok/s` (`τ=1.97`) | **`124.1 tok/s` (`τ=2.13`)** | **`1.25×`** (4/4 wav.) | **`+10.3%`** `[+7.8%, +13.1%]` | `9.75s → 9.05s` (`-7.1%`) |
| **`B = 16`** | `192.9 tok/s` | `163.2 tok/s` (`0.85×`) | `197.0 tok/s` (`τ=1.97`) | **`219.5 tok/s` (`τ=2.14`)** | **`1.14×`** (2/2 wav.) | **`+11.4%`** `[+11.3%, +11.6%]` | `10.71s → 9.62s` (`-10.2%`) |

#### NVIDIA RTX 4080 Laptop (12 GiB, WSL2) — `Qwen/Qwen3-1.7B` BF16 (`outputs_local_4080/local_4080_vllm_concurrent.json`)

| Concurrency | Stock vLLM `AR` | Stock vLLM `ngram` | Stock vLLM `suffix` | **One-Click `llr` v2 (Ours)** | LLR vs `AR` (95% CI) | LLR vs `suffix` (95% CI) | E2E P95 (`suffix → LLR`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B = 1`** | `108.3 tok/s` | `137.1 tok/s` | `195.1 tok/s` (`τ=1.90`) | **`206.9 tok/s` (`τ=2.04`)** | **`1.910×`** `[1.70, 2.23]` | **`+6.1%`** `[+4.5%, +7.4%]` (`32/32` ex.) | `1230 → 1143 ms` (`-7.1%`) |
| **`B = 4`** | `342.4 tok/s` | `341.6 tok/s` | `431.1 tok/s` (`τ=1.92`) | **`463.5 tok/s` (`τ=2.06`)** | **`1.343×`** `[1.30, 1.40]` | **`+7.5%`** `[+4.7%, +9.9%]` (`32/32` ex.) | `1317 → 1234 ms` (`-6.3%`) |
| **`B = 8`** | `666.7 tok/s` | `628.4 tok/s` | `780.0 tok/s` (`τ=1.89`) | **`820.4 tok/s` (`τ=2.04`)** | **`1.235×`** `[1.21, 1.28]` | **`+5.2%`** `[+1.0%, +8.7%]` | `1433 → 1349 ms` (`-5.9%`) |
| **`B = 16`** | `1256.6 tok/s` | `1063.5 tok/s` (`0.85×`) | `1353.6 tok/s` (`τ=1.88`) | **`1447.3 tok/s` (`τ=2.03`)** | **`1.152×`** `[1.14, 1.17]` | **`+6.9%`** `[+6.1%, +7.8%]` | `1623 → 1529 ms` (`-5.8%`) |

### 2. Stock `vllm==0.34.0` Unified `method="llr"` — Auto EAGLE-3 (`l4_vllm_universal_offline.json`) & Live BF16 DFlash (`l4_vllm_universal_dflash.json`)

**EAGLE-3 Auto-Dispatch** (`Qwen/Qwen3-8B` BF16 + `Tengyunw/qwen3_8b_eagle3`, SM89 FP8 draft + Zero-Sync Prefill + Uniform Dynamic `K`; flips old v3's `+52 ms` `B=8` TTFT stall into **`-33.1 ms`**, `32/32` exact parity at `B=1`):

| Concurrency | Stock `eagle3` (`K=8`) | Tuned `eagle3` (`K=5`) | **Unified `method="llr"`** | TTFT P50 (`e3_8 → LLR`) | vs `eagle3` (`K=8`, 95% CI) | E2E P95 (`e3_8 → LLR`) |
|---|---:|---:|---:|---:|---:|---:|
| **`B = 1` (`K=8`)** | `37.1 tok/s` | `38.1 tok/s` | **`45.8 tok/s`** (`τ=3.40`, `32/32` exact!) | `176.9 → 153.5 ms` (**`-23.4 ms`**) | **`+23.6%`** `[+16.4%, +32.8%]` | `5589 → 4720 ms` (`-15.5%`) |
| **`B = 4` (`K=8`)** | `90.9 tok/s` | `96.1 tok/s` | **`102.2 tok/s`** (`τ=3.41`, `26/32` parity) | `262.8 → 323.7 ms` (`+60.9 ms`) | **`+12.5%`** `[+3.7%, +20.3%]` | `7077 → 5759 ms` (`-18.6%`) |
| **`B = 8` (`K=8`)** | `164.1 tok/s` | `168.4 tok/s` | **`190.8 tok/s`** (`τ=3.40`) | `363.8 → 330.7 ms` (**`-33.1 ms`**) | **`+16.3%`** `[+10.2%, +21.1%]` | `6439 → 5847 ms` (`-9.2%`) |

**Live BF16 DFlash Auto-Dispatch** (`Qwen/Qwen3-4B` BF16 + `z-lab/Qwen3-4B-DFlash-b16`, `{"method": "llr", "model": "z-lab/Qwen3-4B-DFlash-b16"}` auto-infers `K=15`, `27/32` AR parity vs stock DFlash `26/32`):

| Mode / Concurrency | Stock `AR` | Stock `dflash` (`K=15`) | **Unified `method="llr"` (auto `llr_dflash`)** | vs `AR` | vs `dflash` (95% CI) |
|---|---:|---:|---:|---:|---|
| **`B = 1` (cold)** | `30.2 tok/s` | `155.1 tok/s` | `132.0 tok/s` (`27/32` AR parity) | `4.38×` | `0.851×` `[0.806, 0.888]` (4B cold scan) |
| **`B = 4` (cold)** | `95.9 tok/s` | `342.7 tok/s` | `317.1 tok/s` | `3.30×` | `0.925×` `[0.847, 1.005]` |
| **`B = 8` (cold)** | `187.8 tok/s` | `568.8 tok/s` | **`563.8 tok/s`** | `3.00×` | **`0.991×`** `[0.959, 1.012]` (parity) |
| **`B = 4` (warm)** | `95.9 tok/s` | `342.4 tok/s` | **`590.5 tok/s`** | **`6.16×`** | **`1.725×`** `[1.412, 2.212]` (**`+72.5%`**) |
| **`B = 8` (warm)** | `187.8 tok/s` | `579.0 tok/s` | **`878.7 tok/s`** | **`4.68×`** | **`1.518×`** `[1.129, 2.197]` (**`+51.8%`**, agg. warm burst) |

*(Note: warm DFlash rows report aggregate warm-burst wave throughput without per-wave records or a full pre-warming sweep and are treated as a workload-specific stress test.)*

### 3. Stock `sglang==0.5.23` (`EAGLEWorkerV2`, `D = 32`) One-Click 2D-Tree LLR (`outputs_l4_paper/l4_sglang_2d_tree_bench.json`)

| Concurrency | Stock SGLang `AR` | SGLang 2D `E3` (Overlap) | SGLang 2D `E3` | **One-Click SGLang + LLR 2D** | vs `E3` / Overlap (95% CI) | E2E P95 (`E3 → LLR`) |
|---|---:|---:|---:|---:|---:|---:|
| **`B = 1`** | `16.7 tok/s` | `41.9 tok/s` (`τ=3.83`) | `41.8 tok/s` (`τ=3.83`) | **`50.2 tok/s`** (`τ=4.58`, **`3.01×` AR**, `26/32` AR / `23/32` E3) | **`+19.9%`** `[+9.6%, +35.1%]` (**`94.1` JSON = `2.12×`**, `+58.5%` CE) | `4634 → 4239 ms` (`-8.5%`) |
| **`B = 4`** | `50.7 tok/s` | `114.8 tok/s` (`τ=3.83`) | `113.3 tok/s` (`τ=3.83`) | **`115.0 tok/s`** (`τ=4.68`, `2.27×` AR, `27/32` AR & E3) | `+1.6% [-2.9%, +6.3%]` (`+0.2% [-3.6%, +4.5%]` vs Ov.) | `4985 → 4721 ms` (`-5.3%`) |
| **`B = 8`** | `99.8 tok/s` | `162.9 tok/s` (`τ=3.85`) | `164.7 tok/s` (`τ=3.85`) | **`174.2 tok/s`** (`τ=4.60`, `1.75×` AR) | `+5.8% [-3.9%, +14.5%]` (`+6.9% [-2.2%, +14.4%]` vs Ov.) | `6353 → 6259 ms` (`-1.5%`) |

### 4. Single-Trace Live Online Poisson HTTP/SSE (`vllm serve`, `l4_vllm_online_poisson.json` & `l4_vllm_universal_poisson.json`)

64 streaming SSE requests (32 prompts repeated twice; all modes hit the 160-token cap) arriving under one controlled Poisson sequence per rate ($\lambda \in \{2.0, 4.0\}\,\text{req/s}$, prefix cache disabled, fresh `vllm serve` restarted per `(mode, rate)`). *Client In-Flight* is peak client-side in-flight requests (`max_num_seqs=32` on server); *Client TTFT* measures time to first SSE chunk (network + queueing + prefill); `req-sc.` = request-scoped cache isolation (`VLLM_LLR_TENANT_ISOLATION=1`).

| Rate $\lambda$ | Mode | Client In-Flight | Sustained `tok/s` | Client TTFT P50 / P95 | TPOT P50 | E2E P50 / P95 | Paired E2E Speedup (Point / 4-Req Block CI) |
|---|---|---:|---:|---:|---:|---:|---|
| `2.0 req/s` | `suffix_k8` (shared) | 24 | **`264.8`** | `249 / 366 ms` | `39.6 ms` | `6.57 / 13.22 s` | baseline (no-draft) |
| `2.0 req/s` | **`llr_shared_k8`** | 20 | `245.8` | `239 / 319 ms` | `40.0 ms` | `6.61 / 10.71 s` | `1.116×` `[1.037, 1.185]` (blk `[0.980, 1.207]`) |
| `2.0 req/s` | `llr_isolated_k8` (req-sc.) | 27 | `217.1` | `303 / 392 ms` | `80.1 ms` | `13.08 / 15.40 s` | `0.545×` `[0.457, 0.636]` (sharing-off cost) |
| `2.0 req/s` | `eagle3_k8` / `eagle3_k5` | 16 / 13 | `242.4 / 245.4` | `293 / 250 ms` | `36.1 / 32.3 ms` | `6.04 / 5.38 s` | neural baselines |
| `2.0 req/s` | **Unified `method="llr"` (E3, req-sc.)** | **13** | `247.8` | **`236 / 289 ms`** | **`30.1 ms`** | **`5.04 / 6.27 s`** | **`1.174×`** (blk `[1.154, 1.194]`) vs `e3_8`; **`1.068×`** (blk `[1.055, 1.084]`) vs `e3_5` |
| `4.0 req/s` | `suffix_k8` (shared) | 52 | `320.7` | `1369 / 6539 ms` | `68.5 ms` | `14.03 / 19.03 s` | baseline (no-draft) |
| `4.0 req/s` | **`llr_shared_k8`** | 46 | `359.6` (`+12.1%`) | `497 / 4329 ms` (`-63.7%`) | `62.2 ms` | `11.87 / 16.45 s` | **`1.186×`** `[1.151, 1.225]` (blk `[1.159, 1.222]`) |
| `4.0 req/s` | `llr_isolated_k8` (req-sc.) | 54 | `243.9` | `1875 / 9660 ms` | `101.5 ms` | `21.55 / 25.40 s` | `0.671×` `[0.610, 0.738]` (sharing-off cost) |
| `4.0 req/s` | `eagle3_k8` / `eagle3_k5` | 38 / 31 | `364.4 / 410.6` | `459 / 342 ms` | `57.7 / 45.2 ms` | `10.13 / 7.51 s` | neural baselines |
| `4.0 req/s` | **Unified `method="llr"` (E3, req-sc.)** | **30** | **`420.7`** (`+15.4%`) | **`294 / 405 ms`** (**`-80.0%` P95**) | **`40.3 ms`** | **`6.66 / 8.08 s`** | **`1.462×`** (blk `[1.372, 1.548]`) vs `e3_8`; **`1.111×`** (blk `[1.065, 1.153]`) vs `e3_5` |

### 4b. Decisive Matched Multi-Seed Natural-EOS Online Controls (`l4_vllm_matched_online_ablation.json` & `l4_vllm_matched_fp8_nograft_h2h.json`)

Strict 1-variable-at-a-time telescoping ablation on unmodified `vllm serve` (`vllm==0.34.0`, L4, `Qwen/Qwen3-8B` BF16 + `Tengyunw/qwen3_8b_eagle3`, `scripts/run_vllm_matched_online_ablation.py`): **3 independent Poisson arrival seeds (`101, 202, 303`) × 48 streaming requests = 144 requests/arm/rate**, **`max_tokens=384`**, **`enable_thinking=False`** (`83.3%–85.4%` natural EOS, mean `~200.5` tokens/req), prefix caching disabled, `tenant_isolation=true` on all LLR arms, fresh server per `(arm, rate)`, full-text `text_sha256` archived (first-divergence logits were not archived in these online HTTP suites). **Panel A** (L4 VM#1, commit `2254cff`, `git_dirty=False`): Arms 2–5 share identical vLLM native Dynamic `K` `[(1,8,8),(9,16,5),(17,1024,4)]` and Arms 2–4 share identical BF16 draft weights (`nograft` sets both `enable_regraft=false` and `enable_ngram_bank=false`). **Panel B** (L4 VM#2, commit `0835e12`, `git_dirty=False`): dedicated same-VM SM89 FP8 deployment head-to-head (`llr_dyn_fp8_nograft` vs `llr_dyn_fp8_full`), kept separate from VM#1 because VM#2 ran 7–12% faster on `llr_dyn_fp8_full` than VM#1.

| Rate $\lambda$ | Same-VM Arm (`N=144`, 3 seeds) | EOS (`Mean Tok`) | Sust.\ `tok/s` | TTFT P50 / P95 | TPOT P50 | E2E P50 / P95 (`Mean`) | Observed `text_sha256` (`k8` / `dyn`) | Step Ratio & vs `dyn` (4-Req Block CI; 3 Seeds) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| *Panel A (VM#1)* | `2.0 req/s` 1. `e3_k8_bf16` (stock static `K=8`) | `83.3%` (`200.5`) | `279.6` | `324 / 496 ms` | `36.7 ms` | `6.24 / 17.83 s` (`8.02 s`) | `ref` / `105/144` | static `K=8` baseline (peak in-flight `32`) |
| `2.0 req/s` | 2. `e3_dyn_bf16` (+ vLLM native Dyn `K`) | `85.4%` (`200.4`) | `291.2` | `293 / 380 ms` | `32.2 ms` | `5.28 / 15.35 s` (`6.92 s`) | `105/144` / `ref` | **`1.159×`** `[1.131, 1.187]` vs 1 (`1.17/1.21/1.09`) |
| `2.0 req/s` | 3. `llr_dyn_bf16_nograft` (regraft+bank OFF) | `84.0%` (`201.2`) | `299.5` | `278 / 368 ms` | `30.4 ms` | `5.14 / 14.86 s` (`6.65 s`) | `102/144` / `99/144` | **`1.040×`** `[1.015, 1.067]` vs 2 (`1.09/1.03/1.00`) |
| `2.0 req/s` | 4. `llr_dyn_bf16_full` (+ Regraft+Bank) | `84.0%` (`200.8`) | `296.6` | `279 / 391 ms` | `31.1 ms` | `5.21 / 15.33 s` (`6.83 s`) | `102/144` / `104/144` | `0.974×` `[0.956, 0.993]` vs 3; `1.013×` vs 2 |
| `2.0 req/s` | **5. `llr_dyn_fp8_full` (+ SM89 FP8 draft)** | `84.7%` (`200.7`) | **`305.5`** | **`259 / 352 ms`** | **`28.8 ms`** | **`4.94 / 14.26 s`** (**`6.29 s`**) | `101/144` / `102/144` | **`1.087×`** vs 4; **`1.101×`** `[1.075, 1.128]` vs 2 (**`1.276×`** vs 1) |
| `4.0 req/s` | 1. `e3_k8_bf16` (stock static `K=8`) | `85.4%` (`200.2`) | `355.7` | `434 / 1371 ms` | `45.8 ms` | `8.16 / 20.09 s` (`9.86 s`) | `ref` / `110/144` | static `K=8` baseline (peak in-flight `39`) |
| `4.0 req/s` | 2. `e3_dyn_bf16` (+ vLLM native Dyn `K`) | `84.0%` (`200.3`) | `395.0` | `320 / 888 ms` | `37.8 ms` | `6.32 / 16.43 s` (`8.06 s`) | `110/144` / `ref` | **`1.223×`** `[1.209, 1.238]` vs 1 (`1.21/1.22/1.24`) |
| `4.0 req/s` | 3. `llr_dyn_bf16_nograft` (regraft+bank OFF) | `85.4%` (`200.4`) | `401.3` | `326 / 525 ms` | `36.2 ms` | `6.09 / 16.63 s` (`7.77 s`) | `108/144` / `102/144` | **`1.037×`** `[1.018, 1.058]` vs 2 (`1.07/1.04/1.00`) |
| `4.0 req/s` | 4. `llr_dyn_bf16_full` (+ Regraft+Bank) | `84.0%` (`200.6`) | `398.6` | `311 / 534 ms` | `37.0 ms` | `6.30 / 16.40 s` (`7.87 s`) | `101/144` / `101/144` | `0.988×` `[0.979, 0.996]` vs 3; **`1.024×`** vs 2 |
| `4.0 req/s` | **5. `llr_dyn_fp8_full` (+ SM89 FP8 draft)** | `85.4%` (`200.3`) | **`417.9`** | **`300 / 490 ms`** | **`33.8 ms`** | **`5.85 / 15.62 s`** (**`7.29 s`**) | `108/144` / `105/144` | **`1.079×`** vs 4; **`1.105×`** `[1.085, 1.127]` vs 2 (**`1.352×`** vs 1) |
| *Panel B (VM#2)* | `2.0 req/s` B1. `llr_dyn_fp8_full` (same-VM ref) | `83.3%` (`200.9`) | **`312.0`** | `232 / 307 ms` | `26.7 ms` | `4.60 / 13.25 s` (`5.85 s`) | `ref (B1)` | same-VM FP8 full reference |
| `2.0 req/s` | **B2. `llr_dyn_fp8_nograft` (regraft+bank OFF)** | `84.0%` (`200.0`) | `310.1` | **`231 / 303 ms`** | **`26.3 ms`** | **`4.52 / 13.10 s`** (**`5.73 s`**) | `100/144` vs B1 | **`1.021×`** `[1.011, 1.032]` vs B1 (`1.04/1.00/1.02`) |
| `4.0 req/s` | B1. `llr_dyn_fp8_full` (same-VM ref) | `84.7%` (`200.2`) | `441.7` | `265 / 352 ms` | `30.3 ms` | `5.08 / 13.84 s` (`6.48 s`) | `ref (B1)` | same-VM FP8 full reference |
| `4.0 req/s` | **B2. `llr_dyn_fp8_nograft` (regraft+bank OFF)** | `84.0%` (`200.5`) | **`442.2`** | **`262 / 368 ms`** | **`30.2 ms`** | `5.13 / 13.75 s` (**`6.47 s`**) | `104/144` vs B1 | `1.002×` `[0.995, 1.009]` vs B1 (parity) |

*(Deployment takeaway: vLLM native Dynamic `K` contributes the largest share (`1.159× / 1.223×`). Above matched Dynamic-`K` BF16 stock `eagle3`, pure Fast-Path + decoupled steps + Mid-Chain adds **`+3.97% / +3.65%`** across 3/3 seeds and SM89 FP8 draft quantization adds **`+8.65% / +7.94%`** across 3/3 seeds (`+10.1% / +10.5%` net). Because disabling both regraft and the n-gram bank improves latency under both BF16 (`+2.6% / +1.3%`) and same-VM SM89 FP8 (`+2.1%` at `λ=2.0`, parity at `λ=4.0`), deployers running **request-scoped 1D neural EAGLE-3** should set `speculator_options: {"enable_regraft": false, "enable_ngram_bank": false}` — or equivalently `VLLM_LLR_ENABLE_REGRAFT=0 VLLM_LLR_ENABLE_NGRAM_BANK=0` — while keeping regrafting + GPU bank enabled for Zero-Draft and wide-tree deployments.)*

### 5. Held-Out Third-Party `starlette 1.10.0` Attribution & AST Structural Check (`outputs_l4_paper/l4_vllm_heldout_starlette.json`, `l4_sglang_heldout_starlette.json`)

36 `.py` files (`58,877` corpus tokens scanned+tokenized in **`268.5–277.7 ms`**), 16 AST-extracted edit prompts (mean input `217.9` tokens, `max_tokens=320`). **Every single mode passes `16/16` AST structural checks (using the archived `08e93d9` structural checker), `16/16` finish below the 320-token cap, and `16/16 (100%)` exact parity!** (`suffix_repo` = same-repo suffix-only plugin control with regrafting/bank disabled; SGLang `nocorpus` = no external preloaded corpus, dynamic sharing retained.)

| Engine & Batch | Stock `eagle3` | Same-Repo `suffix_repo` / `repo_nograft` | `nocorpus` | **Full LLR + Repo** (`τ`) | vs Stock `eagle3` (95% CI) | E2E P95 (`e3 → LLR`) |
|---|---:|---:|---:|---:|---:|---:|
| **vLLM `B = 1` (`K=16`)** | `34.3 tok/s` (`τ=3.09`) | **`114.2`** (`sfx_repo`, `3.33×`) / `114.3` | `113.9` | `113.4` (`τ=9.80`) | **`3.30×`** `[2.90, 3.72]` | `7.27s → 2.08s` (`-71.4%`) |
| **vLLM `B = 4` (`K=16`)** | `87.4 tok/s` (`τ=3.08`) | **`450.3`** (`sfx_repo`, `5.15×`) / `401.3` | `407.1` | `406.0` (`τ=14.43`) | **`4.65×`** `[4.14, 5.16]` | `8.27s → 1.88s` (`-77.3%`) |
| **SGLang `B = 1` (`D=32`)** | `36.0 tok/s` (`τ=3.30`) | `116.8` (`repo_nograft`) | **`119.8`** | `118.9` (`τ=10.96`) | **`3.30×`** `[2.75, 3.97]` | `6.82s → 2.03s` (`-70.3%`) |
| **SGLang `B = 4` (`D=32`)** | `94.7 tok/s` (`τ=3.30`) | `273.8` (`repo_nograft`) | `264.7` | **`284.6`** (`τ=10.96`; `+7.56% [-0.37%, +15.28%]` vs `nc`; `+3.98% [-0.31%, +9.66%]` vs `nograft`) | **`3.01×`** `[2.15, 3.95]` | `7.48s → 2.46s` (`-67.1%`) |

*(Honest attribution: on verbatim in-prompt edits, Prompt/Suffix Fast-Path drives nearly all of the `3.3×–5.2×` jump over neural EAGLE-3—same-repo suffix-only control `suffix_repo_k16` reaches `114.2 / 450.3 tok/s`—while LLR's regrafting + 3-gram bank adds `+7.2%–11.4%` offline and `+11.6%–18.6%` online over `suffix` on mixed/low-repeat workloads, plus crossing-zero point gains of `+3.98%–7.56%` on SGLang `B=4`.)*

---

## Quickstart 3: Low-Level Multi-Request Python Companion (`VLLMLLRProposer` / `SGLangLLRAdapter`)

For custom serving loops or FlashInfer tree-attention workers (with bounded FIFO corpus eviction and per-tenant isolation via `tenant_id`):

```python
from llr import CorpusSuffixIndex, LLRConfig, VLLMLLRProposer, SGLangLLRAdapter

corpus = CorpusSuffixIndex(max_sequences=512, max_total_tokens=2_000_000)
proposer = VLLMLLRProposer(config=LLRConfig.recommended(temperature=0.0), corpus_index=corpus)
proposer.on_new_request(req_id="req-1", prompt_token_ids=prompt_ids, tenant_id="org-alpha")

need_neural_ids, fast_path_ids = proposer.filter_draft_batch(active_req_ids, last_tokens)
batches = proposer.propose(active_req_ids, last_tokens, neural_draft_trees=neural_trees)
proposer.update_from_verify_outputs(
    req_id="req-1",
    batch=batches["req-1"],
    committed_tokens=accepted_tokens,
    last_accepted_idx=last_acc_node,
    bonus_token=bonus_tok,
    rejected_child_indices=rejected_children,
    target_logits=target_verify_logits,
)
proposer.on_finish_request("req-1")
```

## Lossless Guarantee

All proposal sources (`Tier-1/Tier-2 Suffix`, `Online 3-Gram/2-Gram Target Bank`, `Counterfactual Sub/Ins/Del Spines`, and `Rolling Rejected-Tail Re-Anchor`) are strictly $\mathcal{H}_t$-measurable: they depend only on committed history and target logits computed in *prior* passes. Neither `LLRSpeculator`, `LLREagle3Speculator`, nor `SGLang2DTreeLLRController` modifies target verification math or target logits, preserving greedy and stochastic target distributions whenever per-prefix target logits match (Theorem 1; empirical BF16 parity audited per configuration above, with SGLang falling back cleanly to stock `EAGLEWorkerV2` on stochastic `T>0` or constrained-grammar batches).
