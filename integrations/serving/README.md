# Production Serving Integrations: One-Click vLLM V1 Plugin & SGLang Adapter

LLR ships a **zero-patch, one-click native vLLM V1 general plugin** (`method="llr"` and `method="llr_eagle3"`) registered automatically via `pyproject.toml`'s `vllm.general_plugins` entry point, plus low-level `VLLMLLRProposer` and `SGLangLLRAdapter` adapters for custom serving stacks.

---

## Quickstart 1 (Recommended): One-Click Official vLLM V1 Plugin (Zero Patches, ~4 MiB Extra VRAM)

Install `llr-spec` into your vLLM environment — **no vLLM source patches and no extra environment variables required**:

```bash
pip install -e .  # registers `method="llr"` & `method="llr_eagle3"` via vllm.general_plugins
```

### CLI (`vllm serve`)

```bash
# 1. Zero-Extra-VRAM GPU LLR (works on ANY model: Qwen3, Llama-3, DeepSeek, Gemma, ...):
vllm serve Qwen/Qwen3-8B \
    --speculative-config '{"method": "llr", "num_speculative_tokens": 8}'

# 2. Optional: pre-warm GPU Suffix + 3-Gram Target Bank from a repo corpus (`llr-index-repo`)
#    or enable strict per-tenant isolation:
VLLM_LLR_CORPUS_PATH=/path/to/repo.llr.json \
VLLM_LLR_TENANT_ISOLATION=0 \
vllm serve Qwen/Qwen3-8B \
    --speculative-config '{"method": "llr", "num_speculative_tokens": 8}'

# 3. Neural EAGLE-3 + LLR GPU Hybrid:
vllm serve Qwen/Qwen3-8B \
    --speculative-config '{"method": "llr_eagle3", "model": "Tengyunw/qwen3_8b_eagle3", "num_speculative_tokens": 8}'
```

### Python (`vllm.LLM`)

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-8B",
    speculative_config={
        "method": "llr",
        "num_speculative_tokens": 8,
        # Optional fine-grained controls:
        "speculator_options": {
            "enable_regraft": True,
            "enable_ngram_bank": True,
            "tenant_isolation": False,
            # "corpus_path": "/path/to/repo.llr.json",
        },
    },
)
outputs = llm.generate(["def merge_intervals(intervals):"], SamplingParams(temperature=0.0, max_tokens=160))
```

### How `method="llr"` Works Inside Stock vLLM V1 (`llr/plugins/vllm_llr_kernels.py`)

`LLRSpeculator` subclasses vLLM's native GPU `SuffixSpeculator` and adds **100% GPU-resident, zero-host-sync, CUDA-graph-safe Triton kernels** (~4.0 MiB extra VRAM):
1. **Masked Rejected-Logit Harvester**: Split-V Triton argmax that early-exits immediately on accepted rows (0 HBM reads) and harvests target-model argmax predictions ONLY on rejected draft rows.
2. **3-Way Counterfactual Edit Spines + 2-Token Rolling Re-Anchor**: Recovers exact deletion shift-left (`bonus == d_1`), coherent substitution (`t_0 == d_1`) target-logit chains, and multi-token BPE edit boundaries.
3. **Lock-Free Online GPU 3-Gram & 2-Gram Target Bank**: Continuously updated every decode step from active prompts, committed tokens across concurrent requests, and rejected target logits (with committed ground-truth priority protection and slot-generation tenant isolation).
4. **Weak-Suffix Override & Tail Completion**: Preserves strong multi-token suffix/corpus matches while replacing vLLM `SuffixSpeculator`'s noisy 1-token matches and degenerate `[last_tok, last_tok, ...]` filler slots.

### Real-GPU Continuous-Batching Benchmarks on Stock Unpatched `vllm==0.34.0`

All runs use cold-corpus `reset_state()` before every batch size `B`, 32 balanced prompts across 4 domains (Code-Edit, Structured JSON, CodeGen, GSM8K), `K = 8`, `max_tokens = 160`, `temperature = 0.0`, `enable_prefix_caching = False`.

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

#### NVIDIA L4 (24 GiB) Neural Hybrid — `method="llr_eagle3"` v2 vs Stock vLLM `eagle3` (`outputs_l4_paper/l4_vllm_eagle3_v2.json`)

`Qwen/Qwen3-8B` BF16 + `Tengyunw/qwen3_8b_eagle3`, zero-decode Fast-Path bypass + decoupled 4-step CUDA graph + mid-chain Suffix/Bank extension, 32 balanced prompts, `max_tokens = 160`, `temperature = 0.0`:

| Config & Concurrency | Stock `eagle3` (`K=8`) | Tuned `eagle3` (`K=5` / `K=16`) | **One-Click `llr_eagle3` v2** | vs `eagle3` (`K=8`, 95% CI) | vs Tuned/Matched `eagle3` | E2E P95 (`e3_8 → LLR`) |
|---|---:|---:|---:|---:|---:|---:|
| **`B = 1` (`K=8, e=4`)** | `37.0 tok/s` (`τ=3.36`) | `38.2` (`K=5`) | **`43.8 tok/s`** (`τ=3.34`) | **`+18.5%`** `[+10.7%, +28.2%]` (`+44.9%` CE / `+66.9%` JSON / `+10.5%` CG) | **`+14.7%`** `[+7.1%, +24.7%]` vs `K=5` | `5677 → 4976 ms` (`-12.3%`) |
| **`B = 1` (`K=16, e=4`)** | `37.0 tok/s` (`τ=3.36`) | `28.8` (`K=16`) | **`42.8 tok/s`** (`τ=3.57`) | **`+15.9%`** `[+6.7%, +28.3%]` (**`+95.3%` / `89.8` JSON**, `+50.5%` CE) | **`+48.6%`** `[+37.4%, +63.9%]` vs `K=16` | `5677 → 5351 ms` (`-5.7%`) |
| **`B = 4` (`K=8, e=4`)** | `90.5 tok/s` (`τ=3.36`) | `96.2` (`K=5`) | **`95.8 tok/s`** (`τ=3.36`) | `+5.9%` `[-1.5%, +12.6%]` | `-0.4%` vs `K=5` (`+33.1%` vs `K=16`) | `7082 → 5884 ms` (`-16.9%`) |
| **`B = 8` (`K=8, e=4`)** | `164.0 tok/s` (`τ=3.33`) | `168.6` (`K=5`) | **`181.7 tok/s`** (`τ=3.38`) | **`+10.8%`** `[+8.0%, +13.8%]` (4/4 waves) | **`+7.8%`** `[+4.3%, +12.1%]` vs `K=5` | `6462 → 5911 ms` (`-8.5%`) |

---

## Quickstart 2: Low-Level Multi-Request Python Companion (`VLLMLLRProposer` / `SGLangLLRAdapter`)

For custom serving loops or SGLang FlashInfer tree-attention workers (with bounded FIFO corpus eviction and per-tenant isolation via `tenant_id`):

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

All proposal sources (`Tier-1/Tier-2 Suffix`, `Online 3-Gram/2-Gram Target Bank`, `Counterfactual Sub/Ins/Del Spines`, and `Rolling Rejected-Tail Re-Anchor`) are **100% $\mathcal{H}_t$-measurable**: they depend strictly on committed history and target logits computed in *prior* passes. Neither `LLRSpeculator` nor `LLREagle3Speculator` modifies `RejectionSampler` verification math or target logits, guaranteeing token-for-token exactness at $T=0$ and exact target distribution preservation at $T>0$.
