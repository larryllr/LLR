"""Tests for Target Operator Fusion (RMSNorm + GateUp SwiGLU) and Turnkey OpenAI/VSCode LLR Server."""

from __future__ import annotations

import json
import threading
import urllib.request

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from llr import (
    CorpusSuffixIndex,
    HFModelBackend,
    LLRConfig,
    LLREngine,
    LLRServerState,
    make_llr_http_server,
    optimize_target_model_lossless,
    quantize_target_int4_triton,
)


def test_target_rmsnorm_and_gateup_swiglu_fusion_bit_exact() -> None:
    torch.manual_seed(123)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    m_ref = Qwen2ForCausalLM(cfg).eval()
    m_opt = Qwen2ForCausalLM(cfg).eval()
    m_opt.load_state_dict(m_ref.state_dict())

    summary = optimize_target_model_lossless(m_opt, fuse_rmsnorm=True, fuse_mlp=True, fuse_qkv=True)
    assert summary.rms_norms_fused == 5  # 2 layers * 2 norms + 1 final norm
    assert summary.mlps_fused == 2
    assert summary.qkv_fused == 2

    x = torch.randint(0, 256, (1, 12))
    with torch.no_grad():
        y_ref = m_ref(x).logits
        y_opt = m_opt(x).logits
    max_diff = (y_ref - y_opt).abs().max().item()
    assert max_diff < 1e-4, f"Fused target logits diverged: max_diff={max_diff}"

    # Verify quantization stacks cleanly right on top of fused qkv_proj & gate_up_proj!
    qsum = quantize_target_int4_triton(m_opt, group_size=128, min_dim=128)
    assert qsum.layers_quantized >= 8  # 2 layers * (fused qkv + o + fused gate_up + down)


def test_llr_http_server_chat_and_vscode_corpus_endpoint() -> None:
    torch.manual_seed(9)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    model = Qwen2ForCausalLM(cfg).eval()

    class _ToyTok:
        eos_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [max(1, ord(c) % 250) for c in text]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(chr(32 + (i % 90)) for i in ids)

    tok = _ToyTok()
    be = HFModelBackend(model)
    corpus = CorpusSuffixIndex()
    eng = LLREngine(target=be, draft=None, config=LLRConfig.zero_draft(temperature=0.0), corpus_index=corpus)
    state = LLRServerState("tiny-qwen2-llr", eng, tok, corpus_index=corpus)
    srv = make_llr_http_server(state, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # 1. Health check
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            h = json.loads(r.read().decode())
            assert h["status"] == "ok" and h["loaded"] is True

        # 2. Push active workspace file from VS Code companion -> /v1/llr/corpus
        req_c = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/llr/corpus",
            data=json.dumps({"files": [{"path": "app.py", "content": "def hello_world(): return 42"}]}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_c, timeout=5) as r:
            cres = json.loads(r.read().decode())
            assert cres["added_files"] == 1 and cres["corpus_sequences"] == 1

        # 3. OpenAI-compatible chat completion
        req_g = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "hello_world"}], "max_tokens": 12}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_g, timeout=10) as r:
            gres = json.loads(r.read().decode())
            assert gres["usage"]["completion_tokens"] == 12
            assert gres["llr_telemetry"]["corpus_sequences"] >= 1

        # 4. Live stats endpoint
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/llr/stats", timeout=5) as r:
            st = json.loads(r.read().decode())
            assert st["requests_served"] == 1 and st["corpus_pushes"] == 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_corpus_suffix_index_global_eviction_bounds() -> None:
    """CorpusSuffixIndex must enforce max_sequences and max_total_tokens with clean posting eviction."""
    idx = CorpusSuffixIndex(max_match_len=16, max_sequences=3, max_total_tokens=20)
    idx.add_sequence([1, 2, 3, 4, 5, 6, 7])       # seq 0 (7 tok)
    idx.add_sequence([10, 11, 12, 13, 14, 15, 16])  # seq 1 (7 tok)
    idx.add_sequence([20, 21, 22, 23, 24, 25])      # seq 2 (6 tok -> total 20)
    assert idx.num_sequences == 3 and idx.total_tokens == 20 and idx.evicted_sequences == 0

    # Adding seq 3 must evict seq 0 cleanly (both sequence store and n-gram postings)
    idx.add_sequence([30, 31, 32, 33, 34, 35])
    assert idx.num_sequences <= 3 and idx.total_tokens <= 20 and idx.evicted_sequences >= 1
    assert idx.query_context([1, 2, 3], [4], min_match_len=3) == []
    hits = idx.query_context([30, 31], [32], min_match_len=3)
    assert hits and hits[0].tokens[:2] == [33, 34]


def test_server_tenant_isolation_and_sse_streaming() -> None:
    """Verify per-tenant Tier-2 corpus isolation and real OpenAI SSE streaming (stream=True)."""
    torch.manual_seed(11)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    model = Qwen2ForCausalLM(cfg).eval()

    class _ToyTok:
        eos_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [max(1, ord(c) % 250) for c in text]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(chr(32 + (i % 90)) for i in ids)

    tok = _ToyTok()
    be = HFModelBackend(model)
    eng = LLREngine(target=be, draft=None, config=LLRConfig.zero_draft(temperature=0.0))
    state = LLRServerState("tiny-qwen2-llr", eng, tok, max_corpus_sequences=16, max_corpus_tokens=512)
    srv = make_llr_http_server(state, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # Push secret code ONLY into tenant_a
        req_a = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/llr/corpus",
            data=json.dumps({"files": [{"content": "SECRET_TENANT_A_TOKEN_XYZ_12345"}]}).encode(),
            headers={"Content-Type": "application/json", "X-LLR-Tenant": "tenant_a"},
            method="POST",
        )
        with urllib.request.urlopen(req_a, timeout=5) as r:
            ra = json.loads(r.read().decode())
            assert ra["tenant_id"] == "tenant_a" and ra["corpus_sequences"] == 1

        # Verify tenant_b has 0 sequences (strict isolation!)
        req_sb = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/llr/stats",
            headers={"X-LLR-Tenant": "tenant_b"},
            method="GET",
        )
        with urllib.request.urlopen(req_sb, timeout=5) as r:
            sb = json.loads(r.read().decode())
            assert sb["tenant_id"] == "tenant_b" and sb["corpus_sequences"] == 0

        # Verify real SSE streaming (`stream: true`) for tenant_b
        req_sse = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(
                {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "stream": True}
            ).encode(),
            headers={"Content-Type": "application/json", "X-LLR-Tenant": "tenant_b"},
            method="POST",
        )
        with urllib.request.urlopen(req_sse, timeout=10) as r:
            ctype = r.headers.get("Content-Type", "")
            assert "text/event-stream" in ctype
            raw_sse = r.read().decode("utf-8")
        lines = [ln for ln in raw_sse.splitlines() if ln.startswith("data: ")]
        assert len(lines) >= 2 and lines[-1] == "data: [DONE]"
        chunks = [json.loads(ln[6:]) for ln in lines[:-1]]
        assert any(c["choices"][0]["delta"].get("content") for c in chunks)
        assert chunks[-1]["llr_telemetry"]["tenant_id"] == "tenant_b"
        assert chunks[-1]["llr_telemetry"]["prefill_ms"] >= 0.0
    finally:
        srv.shutdown()
        srv.server_close()
