# Production Serving Integrations: Third-Party vLLM V1 Plugin & Zero-Patch SGLang 2D-Tree CLI

LLR ships **two zero-patch, one-click third-party production serving integrations** with zero source forks:
1. **One-Click Third-Party vLLM V1 General Plugin (`method="llr"` & `method="llr_eagle3"` v3)**: Auto-discovered by stock `vllm>=0.34.0` via `vllm.general_plugins` (`~4 MiB` GPU Triton state, no separate draft model for `llr`, automatic SM89 FP8 draft quantization for `llr_eagle3`, zero host sync on the core `LLRSpeculator` Triton path and single-scalar `.item()` Fast-Path check on `LLREagle3Speculator`). Best high-concurrency scaling (`B = 4, 8, 16`)!
2. **One-Click Zero-Patch SGLang 2D-Tree LLR (`llr-sglang-serve`)**: Attaches directly onto unmodified `sglang>=0.5.10` / `0.5.23+` `EAGLEWorkerV2` (full CUDA-graphed 2D tree width `D = 32`, Zero-Draft 2D Suffix Fast-Path up to depth 24, zero-sync novel passthrough, high-signal 2D multi-source grafting; falls back cleanly to stock `EAGLEWorkerV2` on stochastic `T>0` or grammar batches). Highest single-stream `B = 1` speed (**`50.2 tok/s` cold**, **`118.9 tok/s` / `3.30×`** held-out `starlette`!)

---

## Quickstart 1: One-Click Third-Party vLLM V1 Plugin (Zero Patches, `~4 MiB` GPU State)

Install `llr-spec` into your vLLM environment — **no vLLM source patches required**:

```bash
pip install -e .  # registers `method="llr"` & `method="llr_eagle3"` via vllm.general_plugins
```

### CLI (`vllm serve`)

```bash
# 1. No-Draft-Model GPU LLR (~4 MiB Triton state; works on ANY model: Qwen3, Llama-3, DeepSeek, Gemma, ...):
vllm serve Qwen/Qwen3-8B \
    --speculative-config '{"method": "llr", "num_speculative_tokens": 8}'

# 2. Neural EAGLE-3 + LLR v3 GPU Hybrid (auto SM89 FP8 draft + Zero-Decode Fast-Path + Mid-Chain):
vllm serve Qwen/Qwen3-8B \
    --speculative-config '{"method": "llr_eagle3", "model": "Tengyunw/qwen3_8b_eagle3", "num_speculative_tokens": 8}'

# 3. Workspace / Repo-Corpus Mode (index your codebase in ~0.5s for 2.88x-3.73x speedups!):
llr-index-repo --repo /path/to/repo --model Qwen/Qwen3-8B --out repo.llr.json
VLLM_LLR_CORPUS_PATH=repo.llr.json \
vllm serve Qwen/Qwen3-8B \
    --speculative-config '{"method": "llr_eagle3", "model": "Tengyunw/qwen3_8b_eagle3", "num_speculative_tokens": 16}'
```

### Python (`vllm.LLM`)

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-8B",
    speculative_config={
        "method": "llr_eagle3",
        "model": "Tengyunw/qwen3_8b_eagle3",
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

### 2. Stock `vllm==0.34.0` Neural Hybrid `method="llr_eagle3"` v3 — SM89 FP8 Draft (`outputs_l4_paper/l4_vllm_eagle3_v3.json`)

`Qwen/Qwen3-8B` BF16 (100% untouched target) + `Tengyunw/qwen3_8b_eagle3` (algorithmic Fast-Path/4-step/mid-chain `+17.6% / +5.0% / +10.3%` in BF16 + online SM89 FP8 draft quantization `+5.5% / +7.3% / +5.7%` marginal; median TTFT `-27.3 ms` at `B=1` and `+51.6 / +52.0 ms` at `B=4, 8`):

| Concurrency | Stock `eagle3` (`K=8`) | Tuned `eagle3` (`K=5`) | BF16-Draft `llr_e3` | **One-Click `llr_eagle3` v3 (FP8)** | vs `eagle3` (`K=8`, 95% CI) | E2E P95 (`e3_8 → v3`) |
|---|---:|---:|---:|---:|---:|---:|
| **`B = 1` (`K=8`)** | `37.1 tok/s` | `38.1 tok/s` | `43.6 tok/s` | **`46.0 tok/s`** (`32/32` exact!) | **`+24.1%`** `[+16.3%, +34.3%]` (**4/4 dom.**; **`+20.7%`** `[+12.9%, +30.8%]` vs `K=5`) | `5594 → 4739 ms` (`-15.3%`) |
| **`B = 1` (`K=16`)** | `37.1 tok/s` | `38.1 tok/s` | — | **`44.1 tok/s`** (`25/32` parity; **`92.2` JSON = `2.01×`**) | **`+19.0%`** `[+9.8%, +32.5%]` | `5594 → 5229 ms` (`-6.5%`) |
| **`B = 4` (`K=8`)** | `90.9 tok/s` | `96.1 tok/s` | `95.5 tok/s` | **`102.4 tok/s`** (`29/32` parity) | **`+12.7%`** `[+3.6%, +20.7%]` (`+6.6% [-0.6%, +13.2%]` vs `K=5`) | `7080 → 5492 ms` (`-22.4%`) |
| **`B = 8` (`K=8`)** | `163.8 tok/s` | `168.4 tok/s` | `180.7 tok/s` | **`191.0 tok/s`** | **`+16.7%`** `[+11.6%, +20.0%]` (`+13.4% [+11.8%, +15.6%]` vs `K=5`) | `6448 → 5765 ms` (`-10.6%`) |

### 3. Stock `sglang==0.5.23` (`EAGLEWorkerV2`, `D = 32`) One-Click 2D-Tree LLR (`outputs_l4_paper/l4_sglang_2d_tree_bench.json`)

| Concurrency | Stock SGLang `AR` | SGLang 2D `E3` (Overlap) | SGLang 2D `E3` | **One-Click SGLang + LLR 2D** | vs `E3` / Overlap (95% CI) | E2E P95 (`E3 → LLR`) |
|---|---:|---:|---:|---:|---:|---:|
| **`B = 1`** | `16.7 tok/s` | `41.9 tok/s` (`τ=3.83`) | `41.8 tok/s` (`τ=3.83`) | **`50.2 tok/s`** (`τ=4.58`, **`3.01×` AR**, `26/32` AR / `23/32` E3) | **`+19.9%`** `[+9.6%, +35.1%]` (**`94.1` JSON = `2.12×`**, `+58.5%` CE) | `4634 → 4239 ms` (`-8.5%`) |
| **`B = 4`** | `50.7 tok/s` | `114.8 tok/s` (`τ=3.83`) | `113.3 tok/s` (`τ=3.83`) | **`115.0 tok/s`** (`τ=4.68`, `2.27×` AR, `27/32` AR & E3) | `+1.6% [-2.9%, +6.3%]` (`+0.2% [-3.6%, +4.5%]` vs Ov.) | `4985 → 4721 ms` (`-5.3%`) |
| **`B = 8`** | `99.8 tok/s` | `162.9 tok/s` (`τ=3.85`) | `164.7 tok/s` (`τ=3.85`) | **`174.2 tok/s`** (`τ=4.60`, `1.75×` AR) | `+5.8% [-3.9%, +14.5%]` (`+6.9% [-2.2%, +14.4%]` vs Ov.) | `6353 → 6259 ms` (`-1.5%`) |

### 4. Single-Trace Live Online Poisson HTTP/SSE (`vllm serve`, `outputs_l4_paper/l4_vllm_online_poisson.json`)

64 streaming SSE requests (32 prompts repeated twice; all modes hit the 160-token cap) arriving under one controlled Poisson sequence per rate ($\lambda \in \{2.0, 4.0\}\,\text{req/s}$, prefix cache disabled, fresh `vllm serve` restarted per `(mode, rate)`). *Client In-Flight* is peak client-side in-flight requests (`max_num_seqs=32` on server); *Client TTFT* measures time to first SSE chunk (network + queueing + prefill); `req-sc.` = request-scoped cache isolation (`VLLM_LLR_TENANT_ISOLATION=1`).

| Rate $\lambda$ | Mode | Client In-Flight | Sustained `tok/s` | Client TTFT P50 / P95 | TPOT P50 | E2E P50 / P95 | Paired E2E Speedup (Point / 4-Req Block CI) |
|---|---|---:|---:|---:|---:|---:|---|
| `2.0 req/s` | `suffix_k8` (shared) | 24 | **`264.8`** | `249 / 366 ms` | `39.6 ms` | `6.57 / 13.22 s` | baseline (no-draft) |
| `2.0 req/s` | **`llr_shared_k8`** | 20 | `245.8` | **`239 / 319 ms`** | `40.0 ms` | `6.61 / 10.71 s` | `1.116×` `[1.037, 1.185]` (blk `[0.980, 1.207]`) |
| `2.0 req/s` | `llr_isolated_k8` (req-sc.) | 27 | `217.1` | `303 / 392 ms` | `80.1 ms` | `13.08 / 15.40 s` | `0.545×` `[0.457, 0.636]` (sharing-off cost) |
| `2.0 req/s` | `eagle3_k8` / `eagle3_k5` | 14 / 13 | `242.4 / 245.0` | `282 / 244 ms` | `35.6 / 32.2 ms` | `5.96 / 5.36 s` | neural baselines |
| `2.0 req/s` | **`llr_eagle3_v3_k8` (req-sc.)** | **13** | `248.1` | **`233 / 300 ms`** | **`31.1 ms`** | **`5.17 / 6.31 s`** | **`1.136×`** (blk `[1.114, 1.160]`) vs `e3_8`; **`1.045×`** (blk `[1.025, 1.066]`) vs `e3_5` |
| `4.0 req/s` | `suffix_k8` (shared) | 52 | `320.7` | `1369 / 6539 ms` | `68.5 ms` | `14.03 / 19.03 s` | baseline (no-draft) |
| `4.0 req/s` | **`llr_shared_k8`** | 46 | **`359.6`** (`+12.1%`) | **`497 / 4329 ms`** (`-63.7%`) | **`62.2 ms`** | **`11.87 / 16.45 s`** | **`1.186×`** `[1.151, 1.225]` (blk `[1.159, 1.222]`) |
| `4.0 req/s` | `llr_isolated_k8` (req-sc.) | 54 | `243.9` | `1875 / 9660 ms` | `101.5 ms` | `21.55 / 25.40 s` | `0.671×` `[0.610, 0.738]` (sharing-off cost) |
| `4.0 req/s` | `eagle3_k8` / `eagle3_k5` | 37 / 30 | `374.9 / 420.9` | `457 / 311 ms` | `56.0 / 43.5 ms` | `9.64 / 7.21 s` | neural baselines |
| `4.0 req/s` | **`llr_eagle3_v3_k8` (req-sc.)** | 34 | **`398.5`** (`+6.3%`) | **`370 / 495 ms`** (`-73.9%` P95) | `50.6 ms` | `8.44 / 10.58 s` | **`1.127×`** (blk `[1.096, 1.161]`) vs `e3_8`; `0.847×` vs `e3_5` |

### 5. Held-Out Third-Party `starlette 1.10.0` Attribution & AST Structural Check (`outputs_l4_paper/l4_vllm_heldout_starlette.json`, `l4_sglang_heldout_starlette.json`)

36 `.py` files (`58,877` corpus tokens scanned+tokenized in **`268.5–277.7 ms`**), 16 AST-extracted edit prompts (mean input `217.9` tokens, `max_tokens=320`). **Every single mode passes `16/16` AST structural checks (parseable target function, required parameter name, statement count), `16/16` finish below the 320-token cap, and `16/16 (100%)` exact parity!** (`suffix_repo` = same-repo suffix-only plugin control with regrafting/bank disabled; SGLang `nocorpus` = no external preloaded corpus, dynamic sharing retained.)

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
