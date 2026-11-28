# Route B: vLLM V1 & SGLang Production Serving Adapters for LLR

`llr.serving` decouples **Lossless Logit Regrafting (LLR)** from PyTorch/HuggingFace execution so high-throughput C++/CUDA serving engines (vLLM V1, SGLang, TensorRT-LLM with FP8/NVFP4 + FlashInfer + CUDA Graphs) can stack LLR on top of their native EAGLE-3 / MTP / DraftModel proposers with **zero extra VRAM** and **100% mathematical distribution preservation**.

## Why Stack LLR on vLLM / SGLang?

| Serving Layer | What It Accelerates | Orthogonal? |
|---|---|---|
| **vLLM V1 / SGLang Engine** (FP8/NVFP4 GEMM, FlashInfer, PagedAttention, Continuous Batching) | Single verification forward pass speed ($T_{\text{verify}}$) | Yes |
| **LLR (`VLLMLLRProposer` / `SGLangLLRAdapter`)** | Accepted tokens per pass ($\tau$) via 3-Way Counterfactual Spine Regrafting + Tier-1/Tier-2 Suffix Automaton + 3-Gram Target Bank + Zero-Draft Fast-Path | Yes (multiplicative!) |

Because LLR operates strictly on token IDs, parent indices, ancestor masks, and already-computed target logits (or top-$k$ indices), its CPU overhead is `< 0.15 ms/step` and requires **zero extra GPU weights**.

---

## Quickstart 1: vLLM V1 `SpecDecodeWorker` Integration

```python
from llr import CorpusSuffixIndex, LLRConfig, VLLMLLRProposer

corpus = CorpusSuffixIndex()
proposer = VLLMLLRProposer(config=LLRConfig.recommended(temperature=0.0), corpus_index=corpus)

# Optional: pre-index repository files, RAG passages, or system templates into Tier-2 corpus
proposer.index_corpus([tokenizer.encode(repo_file_text)])

# 1. Request arrival
proposer.on_new_request(req_id="req-1", prompt_token_ids=prompt_ids)

# 2. Before invoking vLLM's EagleProposer / DraftModelProposer:
#    Filter requests that can bypass neural drafting completely via Zero-Draft Fast-Path!
need_neural_ids, fast_path_ids = proposer.filter_draft_batch(active_req_ids, last_tokens)

# Run vLLM native EAGLE/Draft proposer ONLY on `need_neural_ids` -> neural_trees dict
batches = proposer.propose(active_req_ids, last_tokens, neural_draft_trees=neural_trees)

# 3. Verify `batches[rid].token_ids` & `batches[rid].parent_indices` with vLLM Target + RejectionSampler
# 4. Harvest BOTH accepted & rejected verify rows back into LLR (0 extra forward passes!)
proposer.update_from_verify_outputs(
    req_id="req-1",
    batch=batches["req-1"],
    committed_tokens=accepted_tokens,
    last_accepted_idx=last_acc_node,
    bonus_token=bonus_tok,
    rejected_child_indices=rejected_children,
    target_logits=target_verify_logits,  # or precomputed_top_ids=...
)

# 5. Request completion (commits output into shared Tier-2 CorpusSuffixIndex for future turns)
proposer.on_finish_request("req-1")
```

---

## Quickstart 2: SGLang `EAGLEWorker` / FlashInfer Tree-Attention Hook

```python
from llr import CorpusSuffixIndex, LLRConfig, SGLangLLRAdapter

sg_llr = SGLangLLRAdapter(config=LLRConfig.recommended(temperature=0.0))
sg_llr.add_repo_context([repo_token_ids])
sg_llr.begin_req(rid="sg-42", origin_input_ids=prompt_ids)

# Produce FlashInfer-compatible flattened tokens, parent indices, and boolean ancestor mask
verify_pkg = sg_llr.prepare_verify_tree(
    rid="sg-42",
    root_token=last_token,
    eagle_tree=eagle_draft_tree,  # None when bypassed!
    device="cuda",
)
# verify_pkg["draft_tokens"]    -> LongTensor [N]
# verify_pkg["retrieve_parent"] -> LongTensor [N]
# verify_pkg["custom_mask"]     -> BoolTensor [N, N]
# verify_pkg["bypassed_eagle"]  -> bool (True => EAGLE forward pass skipped!)

# Right after SGLang `verify_tree_greedy` / `tree_speculative_sampling_target_only`:
sg_llr.harvest_rejected_logits(
    rid="sg-42",
    verify_pkg=verify_pkg,
    committed_tokens=accepted_tokens,
    last_accepted_idx=last_acc_node,
    bonus_token=bonus_tok,
    rejected_child_indices=rejected_children,
    target_logits=verify_logits,
)
sg_llr.end_req("sg-42")
```

## Lossless Guarantee

All proposal sources in `LLRServingProposer` (`Tier-1/Tier-2 Suffix`, `3-Gram Target Bank`, `Counterfactual Sub/Ins/Del Spine`, and `AdaptiveBudgetController`) are **100% causal**: they depend strictly on committed history and logits computed in *prior* Target passes. When verified by vLLM/SGLang's exact greedy or sequential rejection sampler, the output distribution is mathematically identical to standalone autoregressive decoding for both $T=0$ and $T>0$.
