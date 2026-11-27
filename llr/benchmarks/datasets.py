"""Benchmark prompt dataset loaders (HumanEval, GSM8K, MT-Bench, Spec-Bench) with offline fallback."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BenchmarkPrompt:
    """Single benchmark prompt item."""

    dataset: str
    task_id: str
    prompt: str


_OFFLINE_HUMANEVAL: list[tuple[str, str]] = [
    (
        "HumanEval/0",
        "from typing import List\n\ndef has_close_elements(numbers: List[float], threshold: float) -> bool:\n    \"\"\" Check if in given list of numbers, are any two numbers closer to each other than\n    given threshold.\n    >>> has_close_elements([1.0, 2.0, 3.0], 0.5)\n    False\n    >>> has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)\n    True\n    \"\"\"\n",
    ),
    (
        "HumanEval/1",
        "from typing import List\n\ndef separate_paren_groups(paren_string: str) -> List[str]:\n    \"\"\" Input to this function is a string containing multiple groups of nested parentheses. Your goal is to\n    separate those group into separate strings and return the list of those.\n    >>> separate_paren_groups('( ) (( )) (( )( ))')\n    ['()', '(())', '(()())']\n    \"\"\"\n",
    ),
    (
        "HumanEval/2",
        "def truncate_number(number: float) -> float:\n    \"\"\" Given a positive floating point number, it can be decomposed into\n    and integer part (largest integer smaller than given number) and decimals\n    (leftover part always smaller than 1).\n    Return the decimal part of the number.\n    >>> truncate_number(3.5)\n    0.5\n    \"\"\"\n",
    ),
    (
        "HumanEval/3",
        "from typing import List\n\ndef below_zero(operations: List[int]) -> bool:\n    \"\"\" You're given a list of deposit and withdrawal operations on a bank account that starts with\n    zero balance. Your task is to detect if at any point the balance of account falls below zero.\n    \"\"\"\n",
    ),
    (
        "HumanEval/4",
        "from typing import List\n\ndef mean_absolute_deviation(numbers: List[float]) -> float:\n    \"\"\" For a given list of input numbers, calculate Mean Absolute Deviation\n    around the mean of this dataset.\n    \"\"\"\n",
    ),
]

_OFFLINE_GSM8K: list[tuple[str, str]] = [
    (
        "GSM8K/0",
        "Solve step by step.\nQuestion: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?\nAnswer:",
    ),
    (
        "GSM8K/1",
        "Solve step by step.\nQuestion: Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn?\nAnswer:",
    ),
    (
        "GSM8K/2",
        "Solve step by step.\nQuestion: Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet?\nAnswer:",
    ),
    (
        "GSM8K/3",
        "Solve step by step.\nQuestion: Julie is reading a 120-page book. Yesterday, she was able to read 12 pages and today, she read twice as many pages as yesterday. If she wants to read half of the remaining pages tomorrow, how many pages should she read?\nAnswer:",
    ),
    (
        "GSM8K/4",
        "Solve step by step.\nQuestion: James writes a 3-page letter to 2 different friends twice a week. How many pages does he write a year?\nAnswer:",
    ),
]

_OFFLINE_MTBENCH: list[tuple[str, str]] = [
    (
        "MTBench/writing-0",
        "Compose an engaging travel blog paragraph describing a misty morning walk through Kyoto's Arashiyama bamboo grove.",
    ),
    (
        "MTBench/reasoning-1",
        "Explain clearly why speculative decoding produces the exact same output distribution as autoregressive decoding while reducing memory-bandwidth latency.",
    ),
    (
        "MTBench/coding-2",
        "Write a clean Python function implementing a thread-safe LRU cache without using functools.lru_cache, and briefly explain its time complexity.",
    ),
    (
        "MTBench/extraction-3",
        "Summarize the trade-offs between FP16, BF16, and INT4 weight quantization for single-batch LLM inference on memory-bandwidth-bound GPUs.",
    ),
    (
        "MTBench/math-4",
        "Prove concisely that if f is continuous on [a, b] and differentiable on (a, b) with f(a) = f(b), there exists c in (a, b) where f'(c) = 0.",
    ),
]


def load_benchmark_prompts(
    dataset_name: str,
    limit: int = 20,
    prefer_hf: bool = True,
) -> list[BenchmarkPrompt]:
    """Load prompts for ``humaneval``, ``gsm8k``, ``mtbench``, or ``specbench``.

    Attempts HuggingFace ``datasets`` when ``prefer_hf=True`` and falls back cleanly
    to curated offline prompts when offline or ``datasets`` is unavailable.
    """
    name = dataset_name.lower().strip()
    if name in ("specbench", "spec-bench"):
        # Multi-domain mix matching Spec-Bench categories
        per = max(1, (limit + 2) // 3)
        mixed = (
            load_benchmark_prompts("humaneval", limit=per, prefer_hf=prefer_hf)
            + load_benchmark_prompts("gsm8k", limit=per, prefer_hf=prefer_hf)
            + load_benchmark_prompts("mtbench", limit=per, prefer_hf=prefer_hf)
        )
        return mixed[:limit]

    if prefer_hf:
        try:
            from datasets import load_dataset  # type: ignore

            if name == "humaneval":
                ds = load_dataset("openai/openai_humaneval", split="test")
                out = []
                for row in ds.select(range(min(limit, len(ds)))):
                    out.append(
                        BenchmarkPrompt(
                            dataset="humaneval",
                            task_id=str(row["task_id"]),
                            prompt=f"Complete the following Python function cleanly:\n\n{row['prompt']}",
                        )
                    )
                return out
            if name == "gsm8k":
                ds = load_dataset("openai/gsm8k", "main", split="test")
                out = []
                for i, row in enumerate(ds.select(range(min(limit, len(ds))))):
                    out.append(
                        BenchmarkPrompt(
                            dataset="gsm8k",
                            task_id=f"GSM8K/{i}",
                            prompt=f"Solve step by step and give the final numerical answer.\nQuestion: {row['question']}\nAnswer:",
                        )
                    )
                return out
            if name in ("mtbench", "mt-bench"):
                ds = load_dataset("HuggingFaceH4/mt_bench_prompts", split="train")
                out = []
                for i, row in enumerate(ds.select(range(min(limit, len(ds))))):
                    turns = row.get("prompt") or []
                    text = turns[0] if isinstance(turns, list) and turns else str(turns)
                    out.append(
                        BenchmarkPrompt(
                            dataset="mtbench",
                            task_id=f"MTBench/{row.get('question_id', i)}",
                            prompt=text,
                        )
                    )
                return out
        except Exception:
            pass

    if name == "humaneval":
        src = _OFFLINE_HUMANEVAL
    elif name == "gsm8k":
        src = _OFFLINE_GSM8K
    elif name in ("mtbench", "mt-bench"):
        src = _OFFLINE_MTBENCH
    else:
        raise ValueError(f"Unsupported dataset_name: {dataset_name}")

    items = [BenchmarkPrompt(dataset=name, task_id=tid, prompt=p) for tid, p in src]
    # Repeat with suffix if limit exceeds offline seed size
    while len(items) < limit:
        idx = len(items) % len(src)
        tid, p = src[idx]
        items.append(BenchmarkPrompt(dataset=name, task_id=f"{tid}#rep{len(items)}", prompt=p))
    return items[:limit]
