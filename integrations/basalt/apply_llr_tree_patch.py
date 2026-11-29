"""Idempotently apply the End-to-End Blackwell SM120 Multi-Branch Tree Verifier to Basalt.

Targets upstream `jesdga95/basalt` HEAD (`148bc44`, `v0.5.7+` dense hybrid Gated-DeltaNet + GQA + DFlash 2).

Usage:
    python integrations/basalt/apply_llr_tree_patch.py /path/to/basalt

Runtime activation (100% opt-in; when unset/0, Basalt runs the exact upstream 1D chain path):
    BASALT_LLR_TREE=1                     # Default 1-slot (43 KB SMEM, 2 blocks/SM) 2-regime T in {8, 16} tree
    BASALT_LLR_TREE=1 BASALT_LLR_TREE_WIDE=1  # Wide DFlash2 (width=16) + 2-regime T in {8, 16} (+3.77% overall, +10.69% code_edit)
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
        print("  [ok] applied basalt_sm120_tree_e2e.patch (11 files)")

    print("Done! Build with:")
    print(f"  cmake -S {basalt_root} -B {basalt_root}/build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen35 -DBUILD_TESTING=ON")
    print(f"  cmake --build {basalt_root}/build --target basalt tree_e2e_cuda_test dense_ops_parity suffix_drafter_test draft_policy_test -j")
    print(f"  ctest --test-dir {basalt_root}/build -R 'tree_e2e_cuda_test|dense_ops_parity|suffix_drafter_test|draft_policy_test' --output-on-failure -V")
    print("Run with: BASALT_LLR_TREE=1 BASALT_LLR_TREE_WIDE=1 basalt serve <model.basalt> --spec 16")


if __name__ == "__main__":
    main()
