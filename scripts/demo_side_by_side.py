"""Side-by-side live terminal demo: Standard AR vs LLR (100% Lossless)."""
from __future__ import annotations

import argparse
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llr import (
    Eagle3DraftBackend,
    HFModelBackend,
    LLRConfig,
    LLREngine,
    StandardARDecoder,
)

DEFAULT_PROMPT = (
    "Refactor the following Python function to add memoization and type hints, "
    "preserving all edge cases and docstrings:\n\n"
    "def edit_distance(a, b):\n"
    "    if not a:\n"
    "        return len(b)\n"
    "    if not b:\n"
    "        return len(a)\n"
    "    if a[0] == b[0]:\n"
    "        return edit_distance(a[1:], b[1:])\n"
    "    return 1 + min(edit_distance(a[1:], b), edit_distance(a, b[1:]), edit_distance(a[1:], b[1:]))\n"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="LLR Side-by-Side AR vs LLR Demo")
    parser.add_argument("--target", default="Qwen/Qwen3-8B")
    parser.add_argument("--eagle3", default="Tengyunw/qwen3_8b_eagle3")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--zero-draft", action="store_true", help="Run 0 GB VRAM model-free LLR")
    args = parser.parse_args()

    print(f"[LLR Demo] Loading target model: {args.target} ...")
    tok = AutoTokenizer.from_pretrained(args.target)
    model = AutoModelForCausalLM.from_pretrained(
        args.target,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )

    target_backend = HFModelBackend(
        model,
        tokenizer=tok,
        use_cuda_graph=True,
        use_tree_cuda_graph=True,
        use_triton_tree_attn=True,
        max_cache_len=1024,
    )

    if args.zero_draft:
        draft_backend = None
        cfg = LLRConfig.zero_draft()
    else:
        print(f"[LLR Demo] Loading EAGLE-3 draft head: {args.eagle3} ...")
        draft_backend = Eagle3DraftBackend.from_pretrained(
            args.eagle3,
            target_model=model,
            use_fp8=True,
            use_cuda_graph=True,
            use_triton_tree_attn=True,
        )
        cfg = LLRConfig.recommended(temperature=0.0)

    prompt_ids = tok.encode(args.prompt, return_tensors="pt")[0].tolist()

    ar = StandardARDecoder(target_backend)
    llr = LLREngine(target=target_backend, draft=draft_backend, config=cfg)

    # Warmup
    _ = ar.generate(prompt_ids, max_new_tokens=8, sampling=cfg.sampling)
    _ = llr.generate(prompt_ids, max_new_tokens=8)
    torch.cuda.synchronize()

    print("\n" + "=" * 72)
    print("1) Baseline Autoregressive Decoding (AR)")
    print("=" * 72)
    t0 = time.perf_counter()
    res_ar = ar.generate(prompt_ids, max_new_tokens=args.max_new_tokens, sampling=cfg.sampling)
    torch.cuda.synchronize()
    dt_ar = time.perf_counter() - t0
    ar_tps = len(res_ar.generated_ids) / dt_ar
    print(f"AR  : {len(res_ar.generated_ids)} tokens in {dt_ar:.2f}s  ->  {ar_tps:.2f} tok/s")

    print("\n" + "=" * 72)
    print("2) LLR: Lossless Logit Regrafting")
    print("=" * 72)
    t0 = time.perf_counter()
    res_llr = llr.generate(prompt_ids, max_new_tokens=args.max_new_tokens)
    torch.cuda.synchronize()
    dt_llr = time.perf_counter() - t0
    llr_tps = len(res_llr.generated_ids) / dt_llr
    speedup = llr_tps / ar_tps
    exact_match = sum(a == b for a, b in zip(res_ar.generated_ids, res_llr.generated_ids))
    match_pct = 100.0 * exact_match / max(1, len(res_ar.generated_ids))

    print(f"LLR : {len(res_llr.generated_ids)} tokens in {dt_llr:.2f}s  ->  {llr_tps:.2f} tok/s  ({speedup:.2f}x speedup!)")
    print(f"Mean Accepted Length (tau): {res_llr.telemetry.mean_accepted_len:.2f}")
    print(f"Exact Token Match vs AR   : {exact_match}/{len(res_ar.generated_ids)} ({match_pct:.1f}%)")
    print("-" * 72)
    print(tok.decode(res_llr.generated_ids, skip_special_tokens=True))


if __name__ == "__main__":
    main()
