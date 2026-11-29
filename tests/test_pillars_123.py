"""Comprehensive unit tests for Ultimate LLR Pillars 1, 2, and Plugin Ecosystem."""

from __future__ import annotations

import pathlib

import torch

from llr import (
    CorpusSuffixIndex,
    DraftTree,
    FastSuffixIndex,
    HFModelBackend,
    HardwareDPTreeOptimizer,
    HardwareLatencyProfile,
    LLRConfig,
    LLREngine,
    RepoCorpusIndexer,
    SamplingConfig,
    StandardARDecoder,
    VLLMSpecDecodeLLRPlugin,
    install_sglang_llr_hook,
    quantize_target_fp8_sm89,
    quantize_target_int4_triton,
)


def test_rowwise_fp8_and_hybrid_w4a16_fp8_head_lossless() -> None:
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(7)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    # 1. Rowwise FP8 + FP8 lm_head
    m_fp8 = Qwen2ForCausalLM(cfg).eval()
    s_fp8 = quantize_target_fp8_sm89(m_fp8, quantize_lm_head=True, rowwise=True, min_dim=128)
    assert s_fp8.scheme == "fp8_sm89_rowwise"
    assert s_fp8.layers_quantized >= 15  # 14 transformer linears + lm_head

    # 2. Hybrid W4A16 INT4 + Rowwise FP8 lm_head
    m_hyb = Qwen2ForCausalLM(cfg).eval()
    s_hyb = quantize_target_int4_triton(m_hyb, group_size=128, quantize_lm_head_fp8=True, min_dim=128)
    assert s_hyb.scheme == "w4a16_g128_fp8head"
    assert s_hyb.layers_quantized >= 15
    assert s_hyb.compression_ratio > 3.2

    # 3. 100% lossless bit-exact parity with LLRConfig.ultra() (includes HardwareDPTreeOptimizer!)
    be = HFModelBackend(m_hyb)
    ar = StandardARDecoder(be)
    eng = LLREngine(target=be, draft=None, config=LLRConfig.ultra(temperature=0.0))
    prompt = [5, 11, 22, 33, 44, 11, 22, 33, 44, 55]
    r_ar = ar.generate(prompt, max_new_tokens=20, sampling=SamplingConfig(temperature=0.0))
    r_llr = eng.generate(prompt, max_new_tokens=20, sampling=SamplingConfig(temperature=0.0))
    assert r_ar.generated_ids == r_llr.generated_ids


def test_hardware_dp_tree_optimizer_bucket_selection_and_prefix_closure() -> None:
    # Build a 40-node tree: strong suffix branch (depth 12) + weak low-prior draft branches
    tree = DraftTree(root_token=100)
    cur = 0
    for k in range(1, 13):
        nxt = tree.add_child(cur, 200 + k, lineage="suffix")
        assert nxt is not None
        cur = nxt
    # Add 27 weak speculative branches at root
    for b in range(27):
        tree.add_child(0, 300 + b, lineage="ins")
    assert len(tree) == 40

    # Steep latency cliff: B16=40ms, B32=70ms, B48=95ms -> DP should compact back to B16!
    steep_opt = HardwareDPTreeOptimizer(HardwareLatencyProfile(bucket_ms={16: 40.0, 32: 70.0, 48: 95.0}))
    pruned, dec = steep_opt.optimize_tree(tree, tau_ema=2.2, is_greedy=True)
    assert dec.selected_bucket == 16
    assert len(pruned) <= 16
    assert dec.pruned_count > 0
    # Strict prefix closure: every non-root node's parent_idx < idx
    for nd in pruned.nodes[1:]:
        assert 0 <= nd.parent_idx < nd.idx

    # Flat latency curve (like FP8/INT4 v2): B16=32ms, B32=34ms, B48=36ms -> DP keeps full B48!
    flat_opt = HardwareDPTreeOptimizer(HardwareLatencyProfile.for_l4_int4())
    kept, dec_flat = flat_opt.optimize_tree(tree, tau_ema=5.5, is_greedy=True)
    assert dec_flat.selected_bucket == 48
    assert len(kept) == len(tree)


def test_fast_suffix_index_tier1_and_tier2_parity() -> None:
    corpus = CorpusSuffixIndex()
    corpus.add_sequence([10, 20, 30, 40, 50, 60, 70, 80, 90])
    fsx = FastSuffixIndex(max_match_len=16, corpus_index=corpus)
    fsx.extend([1, 2, 10, 20, 30, 40])
    prop = fsx.query_best([50], min_match_len=3, max_continuation=4)
    assert prop is not None
    assert prop.match_len == 5
    assert prop.tokens == [60, 70, 80, 90]


def test_vllm_sglang_and_repo_indexer_plugins(tmp_path: pathlib.Path) -> None:
    # 1. RepoCorpusIndexer incremental scan + JSON save + Basalt int32 export
    src_file = tmp_path / "demo.py"
    src_file.write_text("def compute_fast_sum(xs):\n    return sum(xs)\n", encoding="utf-8")

    indexer = RepoCorpusIndexer(lambda s: [ord(c) for c in s])
    st1 = indexer.index_directory(tmp_path)
    assert st1.files_indexed == 1 and st1.total_tokens > 20
    st2 = indexer.index_directory(tmp_path)
    assert st2.files_indexed == 0 and st2.files_cached == 1

    json_p = indexer.save(tmp_path / "repo.llr.json")
    basalt_p = indexer.export_basalt_token_stream(tmp_path / "repo.basalt.txt")
    assert json_p.is_file() and basalt_p.is_file()
    assert len(basalt_p.read_text(encoding="utf-8").strip().split()) > 20

    # 2. vLLM plugin loads corpus and bypasses neural draft on matching span
    vplug = VLLMSpecDecodeLLRPlugin()
    assert vplug.load_corpus_file(json_p) == 1
    prefix = [ord(c) for c in "def compute_fast_"]
    vplug.on_request_added("r1", prefix[:-1])
    draft_calls = []
    batches = vplug.prepare_step(["r1"], [prefix[-1]], neural_draft_fn=lambda ids, toks: draft_calls.append(ids) or {})
    assert vplug.total_bypasses == 1
    assert draft_calls == []  # neural drafter skipped completely!
    assert batches["r1"].bypassed_neural_draft is True
    vplug.on_request_finished("r1")

    # 3. SGLang non-invasive worker hook
    class DummyEagleWorker:
        def __init__(self) -> None:
            self.calls = 0

        def draft_tree(self, rid: str, root_token: int, device: str = "cpu") -> DraftTree:
            self.calls += 1
            t = DraftTree(root_token=root_token)
            t.add_child(0, 999, lineage="draft")
            return t

    worker = DummyEagleWorker()
    hook = install_sglang_llr_hook(worker, corpus_index=vplug.corpus)
    hook.adapter.begin_req("sg1", prefix[:-1])
    pkg = worker.draft_tree("sg1", prefix[-1], device="cpu")
    assert pkg["bypassed_eagle"] is True
    assert worker.calls == 0  # EAGLE forward bypassed!
    hook.uninstall()
    assert not hasattr(worker, "llr_adapter")


def test_sm120_heavy_child_last_lifo_bound() -> None:
    """Proposition 1: Heavy-Child-Last DFS bounds LIFO fork-stack depth D_fork <= floor(log2(L)) <= 3
    for every 16-node tree (<= 69,248 B < 101,376 B Blackwell SM120 opt-in shared memory)."""
    import math
    import random

    def run_heavy_last_lifo(children: dict[int, list[int]]) -> tuple[int, int]:
        weight: dict[int, int] = {}

        def calc_w(u: int) -> int:
            weight[u] = 1 if not children[u] else sum(calc_w(c) for c in children[u])
            return weight[u]

        calc_w(0)
        order: list[int] = []
        parent_map: dict[int, int] = {}
        slot_map: dict[int, int] = {}
        free_slots: list[int] = []
        max_slots = 0

        def dfs(u: int, par: int) -> None:
            nonlocal max_slots
            idx = len(order)
            order.append(u)
            parent_map[idx] = par
            ch = sorted(children[u], key=lambda c: weight[c])
            if len(ch) <= 1:
                slot_map[idx] = -1
                for c in ch:
                    dfs(c, idx)
            else:
                s = free_slots.pop() if free_slots else max_slots
                if s == max_slots:
                    max_slots += 1
                slot_map[idx] = s
                for c in ch[:-1]:
                    dfs(c, idx)
                free_slots.append(s)
                dfs(ch[-1], idx)

        dfs(0, -1)
        state_at = {0: "S0"}
        cur_state = "S0"
        cur_node = -1
        ckpt: dict[int, str] = {}
        for t in range(len(order)):
            p = parent_map[t]
            if t > 0 and p != cur_node:
                cur_state = ckpt[slot_map[p]]
            assert cur_state == (state_at[p] if p >= 0 else "S0")
            cur_state = f"{cur_state}->{t}"
            state_at[t] = cur_state
            cur_node = t
            if slot_map[t] >= 0:
                ckpt[slot_map[t]] = cur_state
        return max_slots, weight[0]

    # Worst-case complete binary tree of height 3 (15 nodes, 8 leaves) + 1 node = 16 nodes
    cb: dict[int, list[int]] = {i: [] for i in range(16)}
    for i in range(7):
        cb[i] = [2 * i + 1, 2 * i + 2]
    cb[14] = [15]
    ms_cb, l_cb = run_heavy_last_lifo(cb)
    assert ms_cb == 3 and ms_cb <= int(math.floor(math.log2(l_cb)))

    rng = random.Random(2026)
    for _ in range(20000):
        ch: dict[int, list[int]] = {i: [] for i in range(16)}
        for u in range(1, 16):
            ch[rng.randrange(0, u)].append(u)
        ms, leaves = run_heavy_last_lifo(ch)
        assert ms <= int(math.floor(math.log2(max(1, leaves))))
        assert ms <= 3
        # Exact CUDA struct layouts from integrations/basalt/src/kernels/cuda/gdn_tree_window.cu:
        #   RecTreeSmem<20,16>:        header offsetof(u) = 20,224 B -> 3 slots = 69,376 B (67.75 KiB)
        #   RecTreeClusterSmem<20,16>: header offsetof(u) = 22,528 B -> 3 slots = 71,680 B (70.00 KiB)
        smem_nonfused = 20224 + max(20480, ms * 128 * 32 * 4)
        smem_fused = 22528 + max(20480, ms * 128 * 32 * 4)
        assert smem_nonfused <= 69376 < 101376
        assert smem_fused <= 71680 < 101376

