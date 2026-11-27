"""Shared Google Drive model & HF cache manager (download once, load offline from Drive).

Both Plan A (LLR) and Plan B (GlideMTP) share `/content/drive/MyDrive/llm_models`
and `/content/drive/MyDrive/hf_cache` so overlapping checkpoints (e.g. Qwen/Qwen3-8B)
are downloaded from HuggingFace strictly once and loaded offline thereafter.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Iterable

DEFAULT_DRIVE_MODELS_DIR = "/content/drive/MyDrive/llm_models"
DEFAULT_DRIVE_HF_CACHE = "/content/drive/MyDrive/hf_cache"
DEFAULT_LOCAL_STAGE_DIR = "/tmp/hf_stage"
COMPLETE_SENTINEL = ".download_complete"
IGNORE_PATTERNS = ("*.msgpack", "*.h5", "*.ot", "original/*", "tf_model*", "flax_model*")


def model_slug(repo_id: str) -> str:
    return repo_id.strip().replace("/", "--")


def configure_shared_hf_env(drive_hf_cache: str = DEFAULT_DRIVE_HF_CACHE) -> None:
    """Point HF datasets/tokenizers cache to Google Drive and enable fast transfer."""
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    if os.path.isdir("/content/drive/MyDrive"):
        cache_path = Path(drive_hf_cache)
        cache_path.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(cache_path))
        os.environ.setdefault("HF_DATASETS_CACHE", str(cache_path / "datasets"))
        os.environ.setdefault("HF_HUB_CACHE", str(cache_path / "hub"))


def _is_complete(model_dir: Path) -> bool:
    return (model_dir / COMPLETE_SENTINEL).is_file() and (model_dir / "config.json").is_file()


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = Path(root) / fn
            try:
                total += fp.stat().st_size
            except OSError:
                pass
    return total


def _copy_tree_overwrite(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.name == ".cache":
            continue
        target = dst / item.name
        if item.is_dir():
            _copy_tree_overwrite(item, target)
        else:
            if target.exists() and target.stat().st_size == item.stat().st_size:
                continue
            shutil.copy2(item, target)


def ensure_model_in_drive(
    repo_id: str,
    drive_models_dir: str = DEFAULT_DRIVE_MODELS_DIR,
    local_stage_dir: str = DEFAULT_LOCAL_STAGE_DIR,
    ignore_patterns: Iterable[str] = IGNORE_PATTERNS,
    wait_lock_timeout_s: int = 2400,
    stale_lock_s: int = 2700,
) -> tuple[str, bool]:
    """Ensure `repo_id` exists in Google Drive and return `(local_path, local_files_only)`.

    Workflow:
    1. If `repo_id` is already a local filesystem directory, return it directly offline.
    2. If `/content/drive/MyDrive` is not mounted (e.g. local desktop / non-Colab),
       fall back to standard HuggingFace resolution (`(repo_id, False)`).
    3. If `<drive_models_dir>/<slug>/.download_complete` exists:
       return `(str(drive_dir), True)` -> zero network download!
    4. Otherwise acquire a lockfile so parallel Colab runtimes don't race on the same model:
       - Download once to fast local SSD (`local_stage_dir/<slug>`) via `snapshot_download`.
       - Persist sequentially into Google Drive (`drive_models_dir/<slug>`).
       - Atomically write `.download_complete` sentinel last.
       - Return `(str(stage_dir), True)` for fast immediate loading on this first run;
         all future sessions load from Drive with `local_files_only=True`.
    """
    if os.path.isdir(repo_id):
        return repo_id, True

    if not os.path.isdir("/content/drive/MyDrive"):
        return repo_id, False

    configure_shared_hf_env()
    models_root = Path(drive_models_dir)
    models_root.mkdir(parents=True, exist_ok=True)

    slug = model_slug(repo_id)
    drive_dir = models_root / slug
    lock_file = models_root / f"{slug}.downloading.lock"
    stage_dir = Path(local_stage_dir) / slug

    # Fast path: already downloaded to Drive!
    if _is_complete(drive_dir):
        print(f"[DriveCache HIT] Loading {repo_id} offline from Drive: {drive_dir}")
        return str(drive_dir), True

    # Check if another parallel Colab runtime is currently downloading the exact same model.
    wait_start = time.time()
    while lock_file.exists():
        if _is_complete(drive_dir):
            print(f"[DriveCache HIT after wait] Loading {repo_id} offline from Drive: {drive_dir}")
            return str(drive_dir), True
        age = time.time() - lock_file.stat().st_mtime
        if age > stale_lock_s:
            print(f"[DriveCache] Removing stale lock ({age:.0f}s old): {lock_file}")
            try:
                lock_file.unlink()
            except OSError:
                pass
            break
        if time.time() - wait_start > wait_lock_timeout_s:
            print(f"[DriveCache] Lock wait timed out; taking over download for {repo_id}.")
            break
        print(f"[DriveCache WAIT] Another runtime is downloading {repo_id} ({age:.0f}s elapsed); waiting 15s...")
        time.sleep(15)

    # Re-check after lock wait
    if _is_complete(drive_dir):
        print(f"[DriveCache HIT] Loading {repo_id} offline from Drive: {drive_dir}")
        return str(drive_dir), True

    # Check Drive free space before downloading
    try:
        free_gb = shutil.disk_usage(models_root).free / (1024**3)
        print(f"[DriveCache] Google Drive free space: {free_gb:.1f} GB")
    except OSError:
        pass

    # Acquire lock and download once to local SSD, then persist to Drive
    lock_file.write_text(
        json.dumps({"repo_id": repo_id, "pid": os.getpid(), "started_at": time.time()}),
        encoding="utf-8",
    )
    try:
        from huggingface_hub import snapshot_download

        t0 = time.time()
        print(f"[DriveCache MISS] Downloading {repo_id} once to local stage: {stage_dir} ...")
        stage_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(stage_dir),
            ignore_patterns=list(ignore_patterns),
        )
        dl_s = time.time() - t0
        size_gb = _dir_size_bytes(stage_dir) / (1024**3)
        print(f"[DriveCache] Downloaded {repo_id} ({size_gb:.2f} GB) in {dl_s:.1f}s. Syncing to Drive: {drive_dir} ...")

        t1 = time.time()
        _copy_tree_overwrite(stage_dir, drive_dir)
        (drive_dir / COMPLETE_SENTINEL).write_text(
            json.dumps(
                {
                    "repo_id": repo_id,
                    "size_gb": round(size_gb, 3),
                    "completed_at": time.time(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        sync_s = time.time() - t1
        print(f"[DriveCache SAVED] {repo_id} persisted to Drive in {sync_s:.1f}s. Future runs will load offline from Drive.")
        return str(stage_dir), True
    finally:
        try:
            lock_file.unlink()
        except OSError:
            pass
