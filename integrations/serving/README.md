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

#### NVIDIA L4 (24 GiB) — `Qwen/Qwen3-8B` BF16 (`outputs_l4_paper/l4_rev5_vllm_qwen3_8b_concurrent.json`)

| Concurrency | Stock vLLM `AR` | Stock vLLM `ngram` | Stock vLLM `suffix` | **One-Click `llr` (Ours)** | LLR vs `AR` (95% CI) | LLR vs `suffix` (95% CI) | E2E P95 (`AR → suffix → LLR`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B = 1`** | `16.6 tok/s` | `22.0 tok/s` | `30.9 tok/s` (`τ=1.99`) | **`32.2 tok/s` (`τ=2.08`)** | **`1.938×`** `[1.71, 2.33]` | **`+4.4%`** `[+1.8%, +6.5%]` | `9.65s → 8.02s → 7.43s` |
| **`B = 4`** | `50.9 tok/s` | `49.1 tok/s` | `60.8 tok/s` (`τ=1.99`) | **`65.8 tok/s` (`τ=2.10`)** | **`1.294×`** `[1.24, 1.35]` | **`+8.3%`** `[+5.4%, +11.0%]` | `10.28s → 9.16s → 8.55s` |
| **`B = 8`** | `99.6 tok/s` | `93.0 tok/s` | `112.8 tok/s` (`τ=1.97`) | **`120.2 tok/s` (`τ=2.07`)** | **`1.207×`** `[1.18, 1.23]` | **`+6.6%`** `[+4.3%, +9.0%]` | `10.49s → 9.72s → 8.92s` |
| **`B = 16`** | `192.9 tok/s` | `163.2 tok/s` (`0.85×`) | `197.1 tok/s` (`τ=1.97`) | **`214.9 tok/s` (`τ=2.10`)** | **`1.114×`** `[1.10, 1.13]` | **`+9.0%`** `[+8.9%, +9.1%]` | `10.82s → 10.70s → 9.82s` |

#### NVIDIA RTX 4080 Laptop (12 GiB, WSL2) — `Qwen/Qwen3-1.7B` BF16 (`outputs_local_4080/local_4080_vllm_concurrent.json`)

| Concurrency | Stock vLLM `AR` | Stock vLLM `ngram` | Stock vLLM `suffix` | **One-Click `llr` (Ours)** | LLR vs `AR` (95% CI) | LLR vs `suffix` (95% CI) | E2E P95 (`AR → suffix → LLR`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B = 1`** | `105.8 tok/s` | `134.2 tok/s` | `190.8 tok/s` (`τ=1.90`) | **`197.0 tok/s` (`τ=2.01`)** | **`1.862×`** `[1.67, 2.15]` | **`+3.2%`** `[+0.4%, +5.3%]` | `1519 → 1257 → 1179 ms` |
| **`B = 4`** | `335.5 tok/s` | `334.1 tok/s` | `419.1 tok/s` (`τ=1.92`) | **`450.1 tok/s` (`τ=2.00`)** | **`1.331×`** `[1.29, 1.38]` | **`+7.4%`** `[+5.3%, +9.2%]` | `1607 → 1359 → 1266 ms` |
| **`B = 8`** | `650.3 tok/s` | `614.0 tok/s` | `758.6 tok/s` (`τ=1.89`) | **`796.1 tok/s` (`τ=2.00`)** | **`1.229×`** `[1.20, 1.26]` | **`+4.9%`** `[+3.0%, +6.9%]` | `1666 → 1466 → 1417 ms` |
| **`B = 16`** | `1233.0 tok/s` | `1009.5 tok/s` (`0.82×`) | `1306.3 tok/s` (`τ=1.88`) | **`1350.4 tok/s` (`τ=1.97`)** | **`1.095×`** `[1.08, 1.11]` | **`+3.4%`** `[+3.1%, +3.6%]` | `1759 → 1673 → 1622 ms` |

#### NVIDIA L4 (24 GiB) Neural Hybrid — `method="llr_eagle3"` vs Stock vLLM `eagle3` (`outputs_l4_paper/l4_rev5_vllm_qwen3_8b_eagle3.json`)

`Qwen/Qwen3-8B` BF16 + `Tengyunw/qwen3_8b_eagle3`, `K = 8`, 32 balanced prompts, `max_tokens = 160`, `temperature = 0.0`:

| Concurrency | Stock vLLM `eagle3` | **One-Click `llr_eagle3` (Ours)** | `llr_eagle3` vs `eagle3` (95% CI) | E2E P95 (`eagle3 → llr_eagle3`) | Token Parity |
|---:|---:|---:|---:|---:|---:|
| **`B = 1`** | `37.1 tok/s` (`τ=3.38`) | **`39.7 tok/s` (`τ=3.61`)** | **`+7.1%`** `[+2.9%, +12.7%]` (`+19.8%` CE / `+32.0%` JSON) | `5594 → 5428 ms` (`-3.0%`) | **`32/32` (100%)** |
| **`B = 4`** | `90.8 tok/s` (`τ=3.36`) | **`92.0 tok/s` (`τ=3.60`)** | `+1.3%` `[-1.0%, +3.6%]` | `7080 → 6737 ms` (`-4.8%`) | **`32/32` (100%)** |
| **`B = 8`** | `163.9 tok/s` (`τ=3.35`) | **`167.6 tok/s` (`τ=3.59`)** | `+2.2%` `[-0.7%, +5.2%]` | `6444 → 6350 ms` (`-1.5%`) | — |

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
