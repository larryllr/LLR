"""Optional Zero-Dependency C++17 Accelerator for LLR CPU Suffix Automaton (<15 us lookups).

Auto-compiles ``llr_fast_suffix.cpp`` via ``g++`` / ``clang++`` into a local cache when
available, and falls back transparently to pure-Python ``PromptHistorySuffixIndex`` on
systems without a C++ compiler (zero build-time requirement!).
"""

from __future__ import annotations

import ctypes
import pathlib
import shutil
import subprocess
import sys

from ..suffix_bank import CorpusSuffixIndex, PromptHistorySuffixIndex, SuffixProposal

_SRC_PATH = pathlib.Path(__file__).resolve().parent / "llr_fast_suffix.cpp"
_LIB_CACHE: ctypes.CDLL | None = None
_TRIED_COMPILE = False


def load_fast_suffix_lib(force_compile: bool = False) -> ctypes.CDLL | None:
    """Compile (if needed) and load the native C++17 suffix shared library, or return None."""
    global _LIB_CACHE, _TRIED_COMPILE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    if _TRIED_COMPILE and not force_compile:
        return None
    _TRIED_COMPILE = True

    ext = ".dll" if sys.platform == "win32" else ".so"
    out_lib = _SRC_PATH.parent / f"_llr_fast_suffix{ext}"
    if not out_lib.is_file() or out_lib.stat().st_mtime < _SRC_PATH.stat().st_mtime:
        compiler = shutil.which("g++") or shutil.which("clang++")
        if compiler is None:
            return None
        flags = ["-O3", "-std=c++17", "-shared"]
        if sys.platform != "win32":
            flags.append("-fPIC")
        try:
            r = subprocess.run(
                [compiler, *flags, str(_SRC_PATH), "-o", str(out_lib)],
                capture_output=True,
                timeout=30,
                check=False,
            )
            if r.returncode != 0 or not out_lib.is_file():
                return None
        except Exception:
            return None

    try:
        lib = ctypes.CDLL(str(out_lib))
        lib.llr_sfx_create.argtypes = [ctypes.c_int]
        lib.llr_sfx_create.restype = ctypes.c_void_p
        lib.llr_sfx_destroy.argtypes = [ctypes.c_void_p]
        lib.llr_sfx_destroy.restype = None
        lib.llr_sfx_reset.argtypes = [ctypes.c_void_p]
        lib.llr_sfx_reset.restype = None
        lib.llr_sfx_extend.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
        lib.llr_sfx_extend.restype = None
        lib.llr_sfx_add_corpus.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
        lib.llr_sfx_add_corpus.restype = None
        lib.llr_sfx_query_best.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.llr_sfx_query_best.restype = ctypes.c_int
        _LIB_CACHE = lib
        return lib
    except Exception:
        return None


class FastSuffixIndex:
    """Drop-in C++17 accelerated Tier-1 + Tier-2 suffix index with transparent Python fallback."""

    def __init__(self, max_match_len: int = 24, corpus_index: CorpusSuffixIndex | None = None) -> None:
        self.max_match_len = int(max_match_len)
        self._lib = load_fast_suffix_lib()
        self._handle: int | None = None
        self._py_fallback: PromptHistorySuffixIndex | None = None
        if self._lib is not None:
            self._handle = int(self._lib.llr_sfx_create(self.max_match_len))
            if corpus_index is not None:
                for seq in getattr(corpus_index, "_seqs", []):
                    self.add_corpus_sequence(seq)
        else:
            self._py_fallback = PromptHistorySuffixIndex(
                max_match_len=self.max_match_len,
                corpus_index=corpus_index,
            )

    @property
    def is_native_cpp(self) -> bool:
        return self._lib is not None and self._handle is not None

    def __del__(self) -> None:
        if getattr(self, "_lib", None) is not None and getattr(self, "_handle", None) is not None:
            try:
                self._lib.llr_sfx_destroy(ctypes.c_void_p(self._handle))
            except Exception:
                pass
            self._handle = None

    def add_corpus_sequence(self, tokens: list[int]) -> None:
        if self.is_native_cpp and tokens:
            arr = (ctypes.c_int32 * len(tokens))(*[int(t) for t in tokens])
            self._lib.llr_sfx_add_corpus(ctypes.c_void_p(self._handle), arr, len(tokens))  # type: ignore[union-attr]
        elif self._py_fallback is not None:
            if self._py_fallback.corpus_index is None:
                self._py_fallback.corpus_index = CorpusSuffixIndex(max_match_len=self.max_match_len)
            self._py_fallback.corpus_index.add_sequence(tokens)

    def extend(self, new_tokens: list[int]) -> None:
        if not new_tokens:
            return
        if self.is_native_cpp:
            arr = (ctypes.c_int32 * len(new_tokens))(*[int(t) for t in new_tokens])
            self._lib.llr_sfx_extend(ctypes.c_void_p(self._handle), arr, len(new_tokens))  # type: ignore[union-attr]
        elif self._py_fallback is not None:
            self._py_fallback.extend(new_tokens)

    def query_best(
        self,
        tail_tokens: list[int],
        *,
        min_match_len: int = 2,
        max_continuation: int = 16,
    ) -> SuffixProposal | None:
        if not tail_tokens or max_continuation <= 0:
            return None
        if self.is_native_cpp:
            t_arr = (ctypes.c_int32 * len(tail_tokens))(*[int(t) for t in tail_tokens])
            out_arr = (ctypes.c_int32 * max_continuation)()
            out_mlen = ctypes.c_int(0)
            clen = int(
                self._lib.llr_sfx_query_best(  # type: ignore[union-attr]
                    ctypes.c_void_p(self._handle),
                    t_arr,
                    len(tail_tokens),
                    int(min_match_len),
                    int(max_continuation),
                    out_arr,
                    ctypes.byref(out_mlen),
                )
            )
            if clen <= 0:
                return None
            return SuffixProposal(
                tokens=[int(out_arr[i]) for i in range(clen)],
                match_len=int(out_mlen.value),
                recency_pos=0,
            )
        assert self._py_fallback is not None
        props = self._py_fallback.query_for_tail(
            tail_tokens,
            min_match_len=min_match_len,
            max_continuation=max_continuation,
            max_branches=1,
        )
        return props[0] if props else None


__all__ = ["FastSuffixIndex", "load_fast_suffix_lib"]
