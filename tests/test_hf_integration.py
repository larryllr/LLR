"""HuggingFace Transformers integration test (Qwen2 tiny random-weights model, CPU)."""

from __future__ import annotations

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from llr.config import EditGateConfig, LLRConfig, SamplingConfig
from llr.engine import LLREngine, HFModelBackend, StandardARDecoder


def _build_tiny_qwen2_pair():
    cfg_target = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        attn_implementation="sdpa",
    )
    cfg_draft = Qwen2Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        attn_implementation="sdpa",
    )
    torch.manual_seed(42)
    target = Qwen2ForCausalLM(cfg_target).eval()
    draft = Qwen2ForCausalLM(cfg_draft).eval()
    # Share embeddings slightly to encourage realistic partial draft agreements + rejections
    with torch.no_grad():
        draft.model.embed_tokens.weight.copy_(target.model.embed_tokens.weight[:, :32])
    return target, draft


def test_hf_qwen2_greedy_matches_hf_generate_bit_exact() -> None:
    """Verify LLR + Tree-SD + Std-SD match HF model.generate(do_sample=False) bit-for-bit."""
    target_model, draft_model = _build_tiny_qwen2_pair()
    target_backend = HFModelBackend(target_model)
    draft_backend = HFModelBackend(draft_model)

    ar = StandardARDecoder(target_backend)
    cfg_graft = LLRConfig(
        draft_len=4,
        draft_branching=1,
        enable_sub=True,
        enable_ins=True,
        enable_del=True,
        enable_fast_path=True,
        edit_gate=EditGateConfig(min_spine_len=2, max_mean_entropy=6.0),
    )
    cfg_tree = LLRConfig(draft_len=4, draft_branching=2)
    cfg_std = LLRConfig(draft_len=4, draft_branching=1)

    engines = [
        ("std_sd", LLREngine(target_backend, draft_backend, cfg_std, mode="std_sd")),
        ("tree_sd", LLREngine(target_backend, draft_backend, cfg_tree, mode="tree_sd")),
        ("llr", LLREngine(target_backend, draft_backend, cfg_graft, mode="llr")),
    ]

    rng = torch.Generator().manual_seed(777)
    max_new = 24
    for i in range(15):
        prompt_len = int(torch.randint(3, 12, (1,), generator=rng).item())
        prompt = torch.randint(0, 128, (1, prompt_len), generator=rng)

        with torch.inference_mode():
            hf_out = target_model.generate(
                prompt,
                attention_mask=torch.ones_like(prompt),
                max_new_tokens=max_new,
                do_sample=False,
                use_cache=True,
                pad_token_id=0,
                eos_token_id=None,
            )
        hf_gen = hf_out[0, prompt_len:].tolist()

        ar_gen = ar.generate(prompt, max_new_tokens=max_new, sampling=SamplingConfig(temperature=0.0)).generated_ids
        assert ar_gen == hf_gen, f"StandardAR != HF generate on prompt {i}"

        for name, eng in engines:
            res = eng.generate(prompt, max_new_tokens=max_new, sampling=SamplingConfig(temperature=0.0))
            assert res.generated_ids == hf_gen, (
                f"{name} != HF generate on prompt {i}: got {res.generated_ids} vs {hf_gen}"
            )


def test_hf_qwen2_stochastic_kv_consistency_and_completion() -> None:
    """Verify HF stochastic T>0 run with top_k/top_p + Tree Graft + Fast-Path runs cleanly."""
    target_model, draft_model = _build_tiny_qwen2_pair()
    target_backend = HFModelBackend(target_model)
    draft_backend = HFModelBackend(draft_model)

    sampling = SamplingConfig(temperature=0.8, top_k=32, top_p=0.92)
    cfg = LLRConfig(
        draft_len=4,
        draft_branching=2,
        enable_sub=True,
        enable_ins=True,
        enable_del=True,
        enable_fast_path=True,
        use_cf_probs_sampling=True,
        edit_gate=EditGateConfig(min_spine_len=2, max_mean_entropy=6.0),
        sampling=sampling,
    )
    eng = LLREngine(target_backend, draft_backend, cfg, mode="llr")

    prompt = torch.tensor([[1, 5, 19, 42, 7]], dtype=torch.long)
    res = eng.generate(prompt, max_new_tokens=30, sampling=sampling, seed=123)
    assert len(res.generated_ids) == 30
    assert all(0 <= t < 128 for t in res.generated_ids)
    assert res.telemetry.target_forward_passes >= 2


def test_benchmark_suite_smoke_on_tiny_qwen2() -> None:
    """Smoke test for run_benchmark_suite + offline dataset fallback + Markdown table formatting."""
    from llr.benchmarks.run_benchmark import format_markdown_table, run_benchmark_suite

    class _DummyTokenizer:
        eos_token_id = None
        chat_template = None

        def get_vocab(self):
            return {f"tok_{i}": i for i in range(128)}

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return [(ord(c) % 120) + 1 for c in text[:16]]

    target_model, draft_model = _build_tiny_qwen2_pair()
    tok = _DummyTokenizer()
    target_backend = HFModelBackend(target_model, tokenizer=tok)
    draft_backend = HFModelBackend(draft_model, tokenizer=tok)

    summaries = run_benchmark_suite(
        target_backend=target_backend,
        draft_backend=draft_backend,
        tokenizer=tok,
        dataset_name="specbench",
        limit=3,
        max_new_tokens=16,
        draft_len=4,
        sampling=SamplingConfig(temperature=0.0),
        methods=["standard_ar", "std_sd", "tree_sd", "llr"],
        warmup_runs=1,
        verify_greedy_lossless=True,
    )
    assert len(summaries) == 4
    assert all(s.greedy_exact_match_rate == 1.0 for s in summaries)
    md = format_markdown_table(summaries)
    assert "`llr`" in md and "100.0%" in md


def test_dynamic_cache_crop_compat() -> None:
    """Ensure crop_kv_cache truncates HF DynamicCache cleanly across transformers 4.x and 5.x."""
    from transformers.cache_utils import DynamicCache

    from llr.kv_cache import crop_kv_cache, get_cache_seq_length

    cache = DynamicCache()
    k = torch.randn(1, 2, 10, 8)
    v = torch.randn(1, 2, 10, 8)
    cache.update(k, v, layer_idx=0)
    assert get_cache_seq_length(cache) == 10

    crop_kv_cache(cache, 6)
    assert get_cache_seq_length(cache) == 6
    # No-op when target >= current
    crop_kv_cache(cache, 8)
    assert get_cache_seq_length(cache) == 6
    # Negative relative crop
    crop_kv_cache(cache, -2)
    assert get_cache_seq_length(cache) == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA-Graph StaticKVCache test")
def test_cuda_graph_static_kv_parity() -> None:
    """Verify CUDA-Graph StaticKVCache matches DynamicCache bit-exact across prompts & rewinds."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg_t = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        attn_implementation="sdpa",
    )
    cfg_d = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        attn_implementation="sdpa",
    )
    torch.manual_seed(11)
    tm = Qwen3ForCausalLM(cfg_t).to(device="cuda", dtype=torch.float32).eval()
    dm = Qwen3ForCausalLM(cfg_d).to(device="cuda", dtype=torch.float32).eval()
    with torch.no_grad():
        dm.model.embed_tokens.weight.copy_(tm.model.embed_tokens.weight[:, :32])

    tb_dyn = HFModelBackend(tm, use_cuda_graph=False)
    tb_cg = HFModelBackend(tm, use_cuda_graph=True, max_cache_len=128)
    db_dyn = HFModelBackend(dm, use_cuda_graph=False)
    db_cg = HFModelBackend(dm, use_cuda_graph=True, max_cache_len=128)

    ar_dyn = StandardARDecoder(tb_dyn)
    ar_cg = StandardARDecoder(tb_cg)
    gs_cfg = LLRConfig(
        draft_len=5,
        draft_branching=2,
        enable_fast_path=True,
        edit_gate=EditGateConfig(min_spine_len=2, max_mean_entropy=6.0),
    )
    gs_dyn = LLREngine(tb_dyn, db_dyn, gs_cfg, mode="llr")
    gs_cg = LLREngine(tb_dyn, db_cg, gs_cfg, mode="llr")

    rng = torch.Generator().manual_seed(99)
    for _ in range(5):
        prompt = torch.randint(0, 128, (1, 8), generator=rng).tolist()[0]
        ref = ar_dyn.generate(prompt, max_new_tokens=24, sampling=SamplingConfig(temperature=0.0)).generated_ids
        assert ar_cg.generate(prompt, max_new_tokens=24, sampling=SamplingConfig(temperature=0.0)).generated_ids == ref
        assert gs_dyn.generate(prompt, max_new_tokens=24, sampling=SamplingConfig(temperature=0.0)).generated_ids == ref
        assert gs_cg.generate(prompt, max_new_tokens=24, sampling=SamplingConfig(temperature=0.0)).generated_ids == ref
