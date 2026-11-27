"""Tests for LLR public quickstart presets and package metadata."""

from __future__ import annotations

import llr
from llr import LLRConfig


def test_llr_version_and_presets() -> None:
    assert isinstance(llr.__version__, str) and len(llr.__version__) >= 5

    rec = LLRConfig.recommended(temperature=0.0)
    assert rec.enable_sub and rec.enable_ins and rec.enable_del
    assert rec.enable_suffix_tree and rec.enable_dual_confirmed_suffix_fp
    assert rec.enable_target_bank and rec.enable_adaptive_controller
    assert rec.max_tree_nodes == 48
    assert rec.sampling.is_greedy

    rec_stoch = LLRConfig.recommended(temperature=0.7, top_p=0.9)
    assert not rec_stoch.sampling.is_greedy
    assert rec_stoch.sampling.top_p == 0.9

    zd = LLRConfig.zero_draft()
    assert zd.draft_len == 0
    assert zd.draft_max_nodes == 0
    assert zd.enable_suffix_tree and zd.enable_target_bank
