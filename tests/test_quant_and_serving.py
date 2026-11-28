"""Tests for Route A (FP8 & W4A16 Triton Target Quantization) and Route B (vLLM & SGLang LLR Adapters)."""

from __future__ import annotations

import torch
import torch.nn as nn

from llr import (
    CorpusSuffixIndex,
    DraftTree,
    FP8LinearSM89,
    HFModelBackend,
    LLRConfig,
    LLREngine,
    SGLangLLRAdapter,
    SamplingConfig,
    StandardARDecoder,
    VLLMLLRProposer,
    W4A16TritonLinear,
    dequantize_w4a16_torch,
    pack_w4a16_symmetric,
    quantize_target_fp8_sm89,
    quantize_target_int4_triton,
)


def test_w4a16_pack_dequant_and_linear_parity() -> None:
    torch.manual_seed(0)
    lin = nn.Linear(256, 512, bias=True, dtype=torch.float32)
    qw, sc = pack_w4a16_symmetric(lin.weight, group_size=128)
    assert qw.shape == (32, 512) and qw.dtype == torch.int32
    assert sc.shape == (2, 512)

    w_deq = dequantize_w4a16_torch(qw, sc, group_size=128, dtype=torch.float32)
    rel_err = (w_deq.t() - lin.weight).norm() / lin.weight.norm()
    assert rel_err.item() < 0.09, f"Unexpectedly high INT4 rel_err={rel_err.item()}"

    w4_mod = W4A16TritonLinear(lin, group_size=128)
    assert w4_mod.weight_nbytes < lin.weight.numel() * 2  # smaller than BF16
    x = torch.randn(3, 16, 256)
    y_w4 = w4_mod(x)
    y_ref = x @ w_deq + lin.bias
    assert torch.allclose(y_w4, y_ref, atol=1e-5, rtol=1e-5)


def test_fp8_linear_and_tiny_qwen2_lossless_parity() -> None:
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(42)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    model_int4 = Qwen2ForCausalLM(cfg).eval()
    sum_w4 = quantize_target_int4_triton(model_int4, group_size=128, min_dim=128)
    assert sum_w4.layers_quantized >= 14
    assert sum_w4.compression_ratio > 3.0

    model_fp8 = Qwen2ForCausalLM(cfg).eval()
    sum_fp8 = quantize_target_fp8_sm89(model_fp8, min_dim=128)
    assert sum_fp8.layers_quantized >= 14
    assert sum_fp8.compression_ratio > 1.8

    # LLR(quantized_target) MUST match AR(quantized_target) 100% bit-exact!
    be = HFModelBackend(model_int4)
    ar = StandardARDecoder(be)
    eng = LLREngine(target=be, draft=None, config=LLRConfig.zero_draft(temperature=0.0))
    prompt = [5, 12, 33, 44, 55, 12, 33, 44, 55, 77]
    r_ar = ar.generate(prompt, max_new_tokens=20, sampling=SamplingConfig(temperature=0.0))
    r_llr = eng.generate(prompt, max_new_tokens=20, sampling=SamplingConfig(temperature=0.0))
    assert r_ar.generated_ids == r_llr.generated_ids


def test_vllm_and_sglang_serving_adapters_end_to_end() -> None:
    corpus = CorpusSuffixIndex()
    vllm_prop = VLLMLLRProposer(config=LLRConfig.recommended(temperature=0.0), corpus_index=corpus)
    # Turn 1 indexes a reusable code span into shared persistent Tier-2 corpus
    doc_span = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
    vllm_prop.index_corpus([doc_span])

    # Turn 2 arrives with only the prefix ending in [10, 20, 30, 40, 50]
    vllm_prop.on_new_request("req-2", [1, 2, 10, 20, 30, 40])
    need_draft, bypass_ids = vllm_prop.filter_draft_batch(["req-2"], [50])
    assert bypass_ids == ["req-2"] and need_draft == []

    batches = vllm_prop.propose(["req-2"], [50])
    b2 = batches["req-2"]
    assert b2.bypassed_neural_draft is True
    assert 60 in b2.token_ids and 70 in b2.token_ids

    # Simulate verification with a rejection so LLR harvests 3-gram bank + counterfactual spine!
    # Tree nodes: 0(50) -> 1(60) -> 2(70) -> 3(80); suppose node 0 accepts bonus=61 (rejecting child 1)
    # and node 1's target argmax was 70, node 2's target argmax was 80.
    top_ids = [[61, 60] for _ in range(len(b2.tree))]
    for idx, nd in enumerate(b2.tree.nodes):
        if nd.token_id == 60:
            top_ids[idx] = [70, 71]
        elif nd.token_id == 70:
            top_ids[idx] = [80, 81]
    vllm_prop.update_from_verify_outputs(
        "req-2",
        b2,
        committed_tokens=[50],
        last_accepted_idx=0,
        bonus_token=61,
        rejected_child_indices=[1],
        precomputed_top_ids=top_ids,
    )
    # Next step proposes with regrafted spine + neural draft merged cleanly
    neural = DraftTree(root_token=61)
    neural.add_child(0, 99, lineage="draft")
    b2_next = vllm_prop.propose(["req-2"], [61], neural_draft_trees={"req-2": neural})["req-2"]
    assert 99 in b2_next.token_ids and 70 in b2_next.token_ids
    vllm_prop.on_finish_request("req-2")

    # SGLang adapter produces FlashInfer-ready mask & tensors
    sg = SGLangLLRAdapter(config=LLRConfig.recommended(temperature=0.0), corpus_index=corpus)
    sg.begin_req("sg-1", [3, 4, 10, 20, 30, 40])
    pkg = sg.prepare_verify_tree("sg-1", root_token=50)
    assert pkg["bypassed_eagle"] is True
    assert pkg["custom_mask"].shape[0] == pkg["draft_tokens"].shape[0]
    assert pkg["custom_mask"].dtype == torch.bool
    sg.end_req("sg-1")
