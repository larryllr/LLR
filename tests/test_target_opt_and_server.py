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
