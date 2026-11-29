"""Repository & IDE Tier-2 ``CorpusSuffixIndex`` Incremental Indexer + CLI (``llr-index-repo``).

Indexes local source trees (Git repositories, open IDE workspaces, RAG documents) into a
lightweight persistent token corpus so LLR's Tier-2 Zero-Draft Fast-Path hits immediately
on code edits, refactors, and multi-turn agent loops with 0 ms GPU overhead and 100% lossless
verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from ..suffix_bank import CorpusSuffixIndex

DEFAULT_EXTENSIONS = frozenset(
    {
        ".py", ".pyi", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
        ".cpp", ".cc", ".cxx", ".c", ".h", ".hpp", ".cuh", ".cu",
        ".rs", ".go", ".java", ".kt", ".swift", ".cs", ".rb", ".php",
        ".json", ".yaml", ".yml", ".toml", ".md", ".tex", ".sql", ".sh",
    }
)

DEFAULT_IGNORE_DIRS = frozenset(
    {
        ".git", ".hg", ".svn", "node_modules", "__pycache__", ".pytest_cache",
        ".mypy_cache", ".venv", "venv", "dist", "build", "target", ".next",
    }
)


@dataclass
class RepoIndexStats:
    files_scanned: int
    files_indexed: int
    files_cached: int
    total_tokens: int
    elapsed_ms: float


class RepoCorpusIndexer:
    """Incremental SHA256-cached repository tokenizer feeding LLR's persistent Tier-2 corpus."""

    def __init__(
        self,
        encode_fn: Callable[[str], list[int]],
        *,
        corpus_index: CorpusSuffixIndex | None = None,
        extensions: Iterable[str] = DEFAULT_EXTENSIONS,
        ignore_dirs: Iterable[str] = DEFAULT_IGNORE_DIRS,
        max_file_bytes: int = 256_000,
    ) -> None:
        self.encode_fn = encode_fn
        self.corpus = corpus_index if corpus_index is not None else CorpusSuffixIndex()
        self.extensions = frozenset(e.lower() for e in extensions)
        self.ignore_dirs = frozenset(ignore_dirs)
        self.max_file_bytes = int(max_file_bytes)
        self._file_hashes: dict[str, str] = {}
        self._file_tokens: dict[str, list[int]] = {}

    def index_file(self, path: str | pathlib.Path) -> bool:
        """Index or incrementally refresh a single file. Returns True iff newly (re-)tokenized."""
        p = pathlib.Path(path)
        if not p.is_file() or p.stat().st_size > self.max_file_bytes:
            return False
        raw = p.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        key = str(p.resolve())
        if self._file_hashes.get(key) == digest:
            return False
        text = raw.decode("utf-8", errors="ignore")
        toks = [int(t) for t in self.encode_fn(text)]
        self._file_hashes[key] = digest
        self._file_tokens[key] = toks
        if len(toks) >= 2:
            self.corpus.add_sequence(toks)
        return True

    def index_directory(self, root: str | pathlib.Path, max_files: int = 500) -> RepoIndexStats:
        """Walk a repository or workspace and incrementally index all eligible source files."""
        t0 = time.perf_counter()
        root_p = pathlib.Path(root).resolve()
        scanned = 0
        indexed = 0
        cached = 0
        for p in sorted(root_p.rglob("*")):
            if scanned >= max_files:
                break
            if any(part in self.ignore_dirs for part in p.parts):
                continue
            if not p.is_file() or p.suffix.lower() not in self.extensions:
                continue
            scanned += 1
            if self.index_file(p):
                indexed += 1
            else:
                cached += 1
        return RepoIndexStats(
            files_scanned=scanned,
            files_indexed=indexed,
            files_cached=cached,
            total_tokens=self.corpus.total_tokens,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def save(self, out_path: str | pathlib.Path) -> pathlib.Path:
        """Persist tokenized corpus to JSON (compatible with vLLM, SGLang, and Basalt pre-warm)."""
        out = pathlib.Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "llr_corpus_v1",
            "num_files": len(self._file_tokens),
            "total_tokens": sum(len(v) for v in self._file_tokens.values()),
            "files": [
                {"path": k, "sha256": self._file_hashes[k], "tokens": v}
                for k, v in self._file_tokens.items()
            ],
        }
        out.write_text(json.dumps(payload), encoding="utf-8")
        return out

    def export_basalt_token_stream(self, out_path: str | pathlib.Path) -> pathlib.Path:
        """Export raw space-delimited int32 token lines readable directly by Basalt C++ ``BASALT_LLR_CORPUS_FILE``."""
        out = pathlib.Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        lines = [" ".join(str(t) for t in toks) for toks in self._file_tokens.values() if len(toks) >= 4]
        out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return out

    @staticmethod
    def load_sequences(in_path: str | pathlib.Path) -> list[list[int]]:
        """Load raw token sequences from a saved ``.llr.json`` corpus file."""
        data = json.loads(pathlib.Path(in_path).read_text(encoding="utf-8"))
        out: list[list[int]] = []
        for entry in data.get("files", []):
            toks = entry.get("tokens") or []
            if len(toks) >= 2:
                out.append([int(t) for t in toks])
        return out

    @staticmethod
    def load_into_corpus(in_path: str | pathlib.Path, corpus: CorpusSuffixIndex) -> int:
        """Load a saved ``.llr.json`` corpus file into an existing ``CorpusSuffixIndex``."""
        seqs = RepoCorpusIndexer.load_sequences(in_path)
        for toks in seqs:
            corpus.add_sequence(toks)
        return len(seqs)


def cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-index a Git repository into an LLR Tier-2 CorpusSuffixIndex.")
    parser.add_argument("repo", help="Path to repository or workspace directory")
    parser.add_argument("--tokenizer", required=True, help="HuggingFace tokenizer ID or local path (e.g. Qwen/Qwen3-8B)")
    parser.add_argument("--out", default=".llr_corpus.json", help="Output JSON corpus path")
    parser.add_argument("--basalt-out", default="", help="Optional Basalt C++ plain-int32 corpus output path")
    parser.add_argument("--max-files", type=int, default=500)
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer

    tok: Any = AutoTokenizer.from_pretrained(args.tokenizer)
    indexer = RepoCorpusIndexer(lambda txt: tok.encode(txt, add_special_tokens=False))
    stats = indexer.index_directory(args.repo, max_files=args.max_files)
    indexer.save(args.out)
    if args.basalt_out:
        indexer.export_basalt_token_stream(args.basalt_out)
    print(
        f"[llr-index-repo] Indexed {stats.files_indexed}/{stats.files_scanned} files "
        f"({stats.total_tokens:,} tokens) in {stats.elapsed_ms:.1f} ms -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
