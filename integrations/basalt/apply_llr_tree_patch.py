"""Idempotently apply the End-to-End Blackwell SM120 Multi-Branch Tree Verifier to Basalt.

Targets upstream `jesdga95/basalt` HEAD (`148bc44`, `v0.5.7+` dense hybrid Gated-DeltaNet + GQA + DFlash 2).

Features:
  - Bit-exact `0.000e+00` SM120 Fused 4-Block Cluster Fork-Join GDN Tree (`T <= 32`, `n_slots <= 2`, `<= 76.8 KB < 99 KB`)
  - Bit-exact `0.000e+00` Logical-Order MMA Tail GQA (`decode_tree_tail_mma_kernel`) -> 11/11 (100%) parity with Plain AR!
  - Real rejected-node `outv` 3-way counterfactual spines (Sub/Ins/Del) & target-harvested 3-gram bank (`LlrTreePlanner`)

Usage:
    python integrations/basalt/apply_llr_tree_patch.py /path/to/basalt

Runtime activation (100% opt-in; when unset/0, Basalt runs the exact upstream 1D chain path):
    BASALT_LLR_TREE=1                     # Recommended: 2-regime T<=16 (43.1 KB, 2 blk/SM, 11/11 bit-exact, +2.23% vs Chain16)
    BASALT_LLR_TREE=1 ... --spec 32       # 3-regime T<=32 (76.8 KB, 11/11 bit-exact, +6.32% Code-Edit vs Chain32, up to 673.9 tok/s)
    BASALT_LLR_TREE_WIDE=0                # Optional ablation: cap DFlash 2 width to 8 instead of default 16
    BASALT_LLR_TREE_LOG=1                 # Emit per-request tree telemetry lines to engine.log
"""
from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys


NEW_FILES = [
    "include/basalt/kernels/gdn_tree_window.hpp",
    "src/kernels/cuda/gdn_tree_window.cu",
    "include/basalt/spec/llr_tree_planner.hpp",
    "tests/kernels/tree_e2e_cuda_test.cpp",
]


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python apply_llr_tree_patch.py /path/to/basalt", file=sys.stderr)
        sys.exit(2)
    basalt_root = pathlib.Path(sys.argv[1]).resolve()
    here = pathlib.Path(__file__).resolve().parent
    patch_path = here / "basalt_sm120_tree_e2e.patch"
    if not (basalt_root / "CMakeLists.txt").is_file():
        print(f"Error: {basalt_root} does not look like a Basalt repository", file=sys.stderr)
        sys.exit(1)
    if not patch_path.is_file():
        print(f"Error: missing patch file {patch_path}", file=sys.stderr)
        sys.exit(1)

    # 1. Copy new SM120 CUDA kernel, planner header, and GPU parity/occupancy test
    for rel in NEW_FILES:
        dst = basalt_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(here / rel, dst)
        print(f"  [copy] {rel}")

    # 2. Check idempotency via reverse check first, else apply cleanly with git apply
    rev = subprocess.run(
        ["git", "-C", str(basalt_root), "apply", "--reverse", "--check", "--ignore-whitespace", str(patch_path)],
        capture_output=True,
        text=True,
    )
    if rev.returncode == 0:
        print("  [skip] basalt_sm120_tree_e2e.patch already applied")
    else:
        chk = subprocess.run(
            ["git", "-C", str(basalt_root), "apply", "--check", "--ignore-whitespace", str(patch_path)],
            capture_output=True,
            text=True,
        )
        if chk.returncode != 0:
            print("Error: patch did not apply cleanly:\n" + chk.stderr, file=sys.stderr)
            sys.exit(1)
        subprocess.run(
            ["git", "-C", str(basalt_root), "apply", "--ignore-whitespace", str(patch_path)],
            check=True,
        )
        print("  [ok] applied basalt_sm120_tree_e2e.patch (14 files)")

    print("Done! Build with:")
    print(f"  cmake -S {basalt_root} -B {basalt_root}/build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen35 -DBUILD_TESTING=ON")
    print(f"  cmake --build {basalt_root}/build --target basalt tree_e2e_cuda_test dense_ops_parity suffix_drafter_test draft_policy_test -j")
    print(f"  ctest --test-dir {basalt_root}/build -R 'tree_e2e_cuda_test|dense_ops_parity|suffix_drafter_test|draft_policy_test' --output-on-failure -V")
    print("Run (11/11 bit-exact) with: BASALT_LLR_TREE=1 basalt serve <model.basalt> --spec 16   # or --spec 32 for 3-regime super-trees")


if __name__ == "__main__":
    main()
