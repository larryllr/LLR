"""Turnkey OpenAI-Compatible Local Server with Live VS Code / IDE Tier-2 Corpus Endpoint (``llr-serve``).

Zero extra dependencies (uses Python stdlib ``http.server.ThreadingHTTPServer``).
Endpoints:
  - ``GET  /health``              -> liveness & model info
  - ``GET  /v1/models``           -> OpenAI model listing
  - ``POST /v1/chat/completions`` -> 100% lossless LLR-accelerated chat completion
  - ``POST /v1/llr/corpus``       -> live Tier-2 ``CorpusSuffixIndex`` ingestion (called by ``integrations/vscode-llr-corpus``!)
  - ``GET  /v1/llr/stats``        -> real-time throughput, ``tau``, Fast-Path hit rate & Tier-2 corpus metrics
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .config import LLRConfig, SamplingConfig
from .engine import LLREngine
from .plugins.repo_indexer import RepoCorpusIndexer
from .suffix_bank import CorpusSuffixIndex


class LLRServerState:
    """Thread-safe runtime holding the loaded LLREngine, tokenizer, and tenant-isolated bounded Tier-2 corpora."""

    def __init__(
        self,
        model_name: str,
        engine: LLREngine,
        tokenizer: Any,
        corpus_index: CorpusSuffixIndex | None = None,
        *,
        max_corpus_sequences: int = 512,
        max_corpus_tokens: int = 2_000_000,
    ) -> None:
        self.model_name = model_name
        self.engine = engine
        self.tokenizer = tokenizer
        self.max_corpus_sequences = max(1, int(max_corpus_sequences))
        self.max_corpus_tokens = max(16, int(max_corpus_tokens))
        default_corpus = (
            corpus_index
            if corpus_index is not None
            else (
                engine.corpus_index
                if engine.corpus_index is not None
                else CorpusSuffixIndex(
                    max_sequences=self.max_corpus_sequences,
                    max_total_tokens=self.max_corpus_tokens,
                )
            )
        )
        self.corpus = default_corpus
        self._corpora: dict[str, CorpusSuffixIndex] = {"default": default_corpus}
        self.engine.corpus_index = default_corpus
        self.lock = threading.Lock()
        self.requests_served: int = 0
        self.total_tokens: int = 0
        self.total_decode_s: float = 0.0
        self.corpus_pushes: int = 0

    def get_corpus(self, tenant_id: str | None = None) -> CorpusSuffixIndex:
        tid = (tenant_id or "default").strip() or "default"
        c = self._corpora.get(tid)
        if c is None:
            c = CorpusSuffixIndex(
                max_sequences=self.max_corpus_sequences,
                max_total_tokens=self.max_corpus_tokens,
            )
            self._corpora[tid] = c
        return c

    def _encode_messages(self, messages: list[dict[str, Any]]) -> list[int]:
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                raw = self.tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                raw = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            return [int(x) for x in (raw["input_ids"] if hasattr(raw, "input_ids") else raw)]
        joined = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages) + "\nassistant:"
        return [int(t) for t in self.tokenizer.encode(joined, add_special_tokens=False)]

    def ingest_corpus_files(self, files: list[dict[str, Any]], *, tenant_id: str = "default") -> dict[str, int | str]:
        added_files = 0
        added_tokens = 0
        tid = (tenant_id or "default").strip() or "default"
        with self.lock:
            corpus = self.get_corpus(tid)
            for item in files:
                content = item.get("content", "")
                if not isinstance(content, str) or not content.strip():
                    continue
                toks = [int(t) for t in self.tokenizer.encode(content, add_special_tokens=False)]
                if len(toks) >= 2:
                    corpus.add_sequence(toks)
                    added_files += 1
                    added_tokens += len(toks)
            self.corpus_pushes += 1
            n_seq = corpus.num_sequences
            n_tok = corpus.total_tokens
            evicted = corpus.evicted_sequences
        return {
            "tenant_id": tid,
            "added_files": added_files,
            "added_tokens": added_tokens,
            "corpus_sequences": n_seq,
            "corpus_total_tokens": n_tok,
            "evicted_sequences": evicted,
        }

    def generate_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        tenant_id: str = "default",
        on_chunk: Any = None,
    ) -> dict[str, Any]:
        prompt_ids = self._encode_messages(messages)
        samp = SamplingConfig(temperature=float(temperature), top_p=float(top_p), top_k=int(top_k))
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        tid = (tenant_id or "default").strip() or "default"

        all_stream_ids: list[int] = []
        emitted_text = ""

        def _flush_stream(*, final: bool = False) -> None:
            nonlocal emitted_text
            if on_chunk is None or not all_stream_ids:
                return
            full_text = self.tokenizer.decode(all_stream_ids, skip_special_tokens=True)
            if not final and full_text.endswith("\ufffd"):
                # Buffer incomplete multi-byte UTF-8 sequences split across BPE tokens
                # (e.g. CJK / emoji chars) until the completing byte token arrives.
                safe_text = full_text.rstrip("\ufffd")
            else:
                safe_text = full_text
            if safe_text.startswith(emitted_text):
                delta = safe_text[len(emitted_text) :]
                if delta:
                    emitted_text = safe_text
                    on_chunk(delta)
            elif final and len(safe_text) > len(emitted_text):
                delta = safe_text[len(emitted_text) :]
                emitted_text = safe_text
                on_chunk(delta)

        def _on_tokens(new_ids: list[int]) -> None:
            if on_chunk is None:
                return
            all_stream_ids.extend(new_ids)
            _flush_stream(final=False)

        with self.lock:
            corpus = self.get_corpus(tid)
            t0 = time.perf_counter()
            res = self.engine.generate(
                prompt_ids,
                max_new_tokens=int(max_tokens),
                sampling=samp,
                eos_token_id=eos_id,
                corpus_index=corpus,
                on_tokens=_on_tokens if on_chunk is not None else None,
            )
            _flush_stream(final=True)
            dt = max(time.perf_counter() - t0, 1e-6)
            # Commit generated output strictly into THIS tenant's bounded Tier-2 corpus (zero cross-tenant leakage).
            if len(res.generated_ids) >= 8:
                corpus.add_sequence(list(res.generated_ids))
            self.requests_served += 1
            self.total_tokens += len(res.generated_ids)
            self.total_decode_s += dt
            c_seqs = corpus.num_sequences
            c_toks = corpus.total_tokens

        text = self.tokenizer.decode(res.generated_ids, skip_special_tokens=True)
        return {
            "id": f"chatcmpl-llr-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop" if (eos_id is not None and res.generated_ids and res.generated_ids[-1] == eos_id) else "length",
                }
            ],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(res.generated_ids),
                "total_tokens": len(prompt_ids) + len(res.generated_ids),
            },
            "llr_telemetry": {
                "tenant_id": tid,
                "prefill_ms": round(res.telemetry.prefill_time_s * 1000.0, 2),
                "tokens_per_sec": round(len(res.generated_ids) / dt, 2),
                "mean_accepted_per_pass": round(res.telemetry.mean_accepted_per_pass, 3),
                "fast_path_bypasses": int(res.telemetry.fast_path_bypasses),
                "corpus_sequences": c_seqs,
                "corpus_total_tokens": c_toks,
            },
        }


def make_llr_http_server(state: LLRServerState, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """Create a configured ``ThreadingHTTPServer`` serving OpenAI chat + LLR Tier-2 corpus endpoints."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "loaded": True, "model": state.model_name})
            elif self.path == "/v1/models":
                self._send_json(
                    200,
                    {"object": "list", "data": [{"id": state.model_name, "object": "model", "owned_by": "llr"}]},
                )
            elif self.path == "/v1/llr/stats":
                avg_tps = state.total_tokens / max(state.total_decode_s, 1e-6)
                tid = (self.headers.get("X-LLR-Tenant") or "default").strip() or "default"
                c = state.get_corpus(tid)
                self._send_json(
                    200,
                    {
                        "model": state.model_name,
                        "tenant_id": tid,
                        "tenants_active": len(state._corpora),
                        "requests_served": state.requests_served,
                        "total_tokens": state.total_tokens,
                        "avg_tokens_per_sec": round(avg_tps, 2),
                        "corpus_pushes": state.corpus_pushes,
                        "corpus_sequences": c.num_sequences,
                        "corpus_total_tokens": c.total_tokens,
                        "corpus_evicted_sequences": c.evicted_sequences,
                        "max_corpus_sequences": c.max_sequences,
                        "max_corpus_tokens": c.max_total_tokens,
                    },
                )
            else:
                self._send_json(404, {"error": f"Unknown endpoint {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            tenant_id = str(
                body.get("tenant_id") or self.headers.get("X-LLR-Tenant") or "default"
            ).strip() or "default"

            if self.path == "/v1/llr/corpus":
                files = body.get("files", [])
                if not isinstance(files, list):
                    self._send_json(400, {"error": "'files' must be a list"})
                    return
                res = state.ingest_corpus_files(files, tenant_id=tenant_id)
                self._send_json(200, {"status": "ok", **res})
            elif self.path == "/v1/chat/completions":
                msgs = body.get("messages", [])
                if not isinstance(msgs, list) or not msgs:
                    self._send_json(400, {"error": "'messages' must be a non-empty list"})
                    return
                want_stream = bool(body.get("stream", False))
                if want_stream:
                    req_id = f"chatcmpl-llr-{uuid.uuid4().hex[:12]}"
                    created = int(time.time())
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()

                    def _emit_sse(delta_text: str) -> None:
                        frame = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": state.model_name,
                            "choices": [{"index": 0, "delta": {"content": delta_text}, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(frame, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()

                    out = state.generate_chat(
                        msgs,
                        max_tokens=int(body.get("max_tokens", 256)),
                        temperature=float(body.get("temperature", 0.0)),
                        top_p=float(body.get("top_p", 1.0)),
                        top_k=int(body.get("top_k", 0)),
                        tenant_id=tenant_id,
                        on_chunk=_emit_sse,
                    )
                    fin_frame = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": state.model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": out["choices"][0]["finish_reason"]}],
                        "usage": out["usage"],
                        "llr_telemetry": out["llr_telemetry"],
                    }
                    self.wfile.write(f"data: {json.dumps(fin_frame, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return

                out = state.generate_chat(
                    msgs,
                    max_tokens=int(body.get("max_tokens", 256)),
                    temperature=float(body.get("temperature", 0.0)),
                    top_p=float(body.get("top_p", 1.0)),
                    top_k=int(body.get("top_k", 0)),
                    tenant_id=tenant_id,
                )
                self._send_json(200, out)
            else:
                self._send_json(404, {"error": f"Unknown endpoint {self.path}"})

    return ThreadingHTTPServer((host, int(port)), _Handler)


def cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start turnkey OpenAI-compatible LLR local inference server.")
    parser.add_argument("--model", required=True, help="Target HF model ID or path (e.g. Qwen/Qwen3-8B)")
    parser.add_argument("--eagle3", default="", help="Optional EAGLE-3 draft model ID (omit for Zero-Draft mode)")
    parser.add_argument("--quant", choices=("bf16", "fp8", "int4"), default="bf16", help="Zero-dependency target quantization")
    parser.add_argument("--fuse-ops", action="store_true", default=True, help="Fuse Target RMSNorm + GateUp SwiGLU")
    parser.add_argument("--max-cache-len", type=int, default=2048, help="Static KV cache capacity for CUDA Graphs")
    parser.add_argument("--max-corpus-sequences", type=int, default=512, help="Max sequences retained per tenant Tier-2 corpus")
    parser.add_argument("--max-corpus-tokens", type=int, default=2_000_000, help="Max tokens retained per tenant Tier-2 corpus")
    parser.add_argument("--repo", default="", help="Optional workspace/repo path to pre-index into Tier-2 corpus")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .eagle3 import Eagle3DraftBackend, Eagle3DraftModel
    from .engine import HFModelBackend
    from .quant import quantize_target_fp8_sm89, quantize_target_int4_triton
    from .target_opt import optimize_target_model_lossless

    tok = AutoTokenizer.from_pretrained(args.model)
    # Stage FP8/INT4 quantization on CPU first so 8B models never spike to ~15 GiB BF16 on 12 GiB GPUs.
    load_dev = "cpu" if args.quant in ("fp8", "int4") else "cuda"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map=load_dev).eval()
    if args.fuse_ops:
        opt_sum = optimize_target_model_lossless(model)
        print(f"[llr-serve] Fused {opt_sum.rms_norms_fused} RMSNorm + {opt_sum.mlps_fused} SwiGLU MLP layers", flush=True)
    dst_dev = "cuda" if torch.cuda.is_available() else None
    if args.quant == "fp8":
        q = quantize_target_fp8_sm89(model, quantize_lm_head=True, rowwise=True, target_device=dst_dev)
        print(f"[llr-serve] FP8 ({q.scheme}) quantized {q.layers_quantized} layers ({q.compression_ratio:.2f}x)", flush=True)
    elif args.quant == "int4":
        q = quantize_target_int4_triton(
            model, group_size=128, quantize_lm_head_fp8=True, target_device=dst_dev
        )
        print(f"[llr-serve] W4A16+FP8Head quantized {q.layers_quantized} layers ({q.compression_ratio:.2f}x)", flush=True)
    if load_dev != "cuda" and torch.cuda.is_available():
        model = model.to("cuda")
        torch.cuda.empty_cache()

    target_be = HFModelBackend(
        model,
        tok,
        use_cuda_graph=True,
        use_tree_cuda_graph=True,
        use_triton_tree_attn=True,
        max_cache_len=int(args.max_cache_len),
    )
    draft_be = None
    if args.eagle3:
        target_be.enable_eagle3_aux_capture()
        e3 = Eagle3DraftModel.from_pretrained(
            args.eagle3,
            target_embed_weight=model.get_input_embeddings().weight,
            device="cuda",
            dtype=torch.bfloat16,
            max_cache_len=int(args.max_cache_len),
        )
        e3.quantize_fp8_sm89(quantize_lm_head=True, quantize_fc=True)
        draft_be = Eagle3DraftBackend(e3, use_cuda_graph=True)

    corpus = CorpusSuffixIndex(
        max_sequences=int(args.max_corpus_sequences),
        max_total_tokens=int(args.max_corpus_tokens),
    )
    if args.repo:
        idx = RepoCorpusIndexer(lambda s: tok.encode(s, add_special_tokens=False), corpus_index=corpus)
        st = idx.index_directory(args.repo)
        print(f"[llr-serve] Pre-indexed {st.files_indexed} files ({st.total_tokens:,} tokens) in {st.elapsed_ms:.1f} ms", flush=True)

    cfg = LLRConfig.ultra(temperature=0.0) if draft_be is not None else LLRConfig.zero_draft(temperature=0.0)
    engine = LLREngine(target=target_be, draft=draft_be, config=cfg, corpus_index=corpus)
    state = LLRServerState(
        args.model,
        engine,
        tok,
        corpus_index=corpus,
        max_corpus_sequences=int(args.max_corpus_sequences),
        max_corpus_tokens=int(args.max_corpus_tokens),
    )
    srv = make_llr_http_server(state, host=args.host, port=args.port)
    print(f"[llr-serve] Serving {args.model} on http://{args.host}:{args.port} (POST /v1/chat/completions & /v1/llr/corpus)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
