"""Registro dei benchmark disponibili.

Offline (inclusi nel repo):  builtin-code, builtin-math
Da Hugging Face (`pip install -e .[datasets]`):  humaneval, mbpp, gsm8k
"""

from __future__ import annotations

from collections.abc import Callable

from .base import (
    DATA_DIR,
    Benchmark,
    CodeBenchmark,
    MathBenchmark,
    gsm8k_problem,
    humaneval_problem,
    math_problem,
    mbpp_problem,
    read_jsonl,
)


def _builtin_code() -> Benchmark:
    rows = read_jsonl(DATA_DIR / "builtin_code.jsonl")
    return CodeBenchmark("builtin-code", [humaneval_problem("builtin-code", r) for r in rows])


def _builtin_math() -> Benchmark:
    rows = read_jsonl(DATA_DIR / "builtin_math.jsonl")
    return MathBenchmark("builtin-math", [math_problem("builtin-math", r["id"], r["question"], r["gold"]) for r in rows])


def _hf(name: str, *args: str, split: str):
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Per questo benchmark serve: pip install -e '.[datasets]'") from exc
    return load_dataset(name, *args, split=split)


def _humaneval() -> Benchmark:
    ds = _hf("openai_humaneval", split="test")
    return CodeBenchmark("humaneval", [humaneval_problem("humaneval", dict(r)) for r in ds])


def _mbpp() -> Benchmark:
    ds = _hf("mbpp", "sanitized", split="test")
    return CodeBenchmark("mbpp", [mbpp_problem("mbpp", dict(r)) for r in ds])


def _gsm8k() -> Benchmark:
    ds = _hf("gsm8k", "main", split="test")
    return MathBenchmark("gsm8k", [gsm8k_problem("gsm8k", i, dict(r)) for i, r in enumerate(ds)])


BENCHMARKS: dict[str, Callable[[], Benchmark]] = {
    "builtin-code": _builtin_code,
    "builtin-math": _builtin_math,
    "humaneval": _humaneval,
    "mbpp": _mbpp,
    "gsm8k": _gsm8k,
}


def get_benchmark(name: str) -> Benchmark:
    try:
        return BENCHMARKS[name]()
    except KeyError:
        raise ValueError(f"benchmark sconosciuto: {name!r}. Disponibili: {', '.join(BENCHMARKS)}") from None
