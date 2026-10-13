"""Tipi comuni dei benchmark e valutatori (codice eseguito in sandbox, matematica numerica)."""

from __future__ import annotations

import json
import random
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core.spec import TaskInput
from ..parsing import extract_code, extract_number
from ..tools.sandbox import run_python

CODE_FORMAT = (
    "Return the complete, final Python function (with the exact name and signature required) in ONE "
    "```python code block. Put any needed imports inside the block. Do not include tests or example usage."
)
MATH_FORMAT = (
    "Reason step by step, then end with a final line of exactly this form: #### <number> "
    "(just the number: no units, no currency symbols, no text)."
)

DATA_DIR = Path(__file__).parent / "data"


@dataclass
class Problem:
    id: str
    benchmark: str
    kind: str  # "code" | "math"
    prompt: str
    answer_format: str
    meta: dict[str, Any] = field(default_factory=dict)

    def to_task(self) -> TaskInput:
        return TaskInput(text=self.prompt, answer_format=self.answer_format, domain=self.kind)


@dataclass
class EvalResult:
    correct: bool
    detail: str = ""


class Benchmark(ABC):
    name: str = ""
    kind: str = ""

    @abstractmethod
    def _all(self) -> list[Problem]: ...

    @abstractmethod
    async def evaluate(self, problem: Problem, answer: str) -> EvalResult: ...

    def load(self, limit: int | None = None, seed: int = 0) -> list[Problem]:
        """Sottoinsieme deterministico (stesso `seed` -> stessi problemi per ogni solver)."""
        problems = self._all()
        if limit is not None and limit < len(problems):
            rng = random.Random(seed)
            idx = sorted(rng.sample(range(len(problems)), limit))
            problems = [problems[i] for i in idx]
        return problems


# ---------------------------------------------------------------------- codice
async def run_code_tests(program: str, timeout: float = 10.0) -> EvalResult:
    res = await run_python(program, timeout=timeout)
    if res.ok:
        return EvalResult(True)
    if res.timed_out:
        return EvalResult(False, "timeout")
    last = (res.stderr.strip().splitlines() or ["errore sconosciuto"])[-1]
    return EvalResult(False, last[:300])


def _prompt_imports(prompt_code: str) -> str:
    return "\n".join(l for l in prompt_code.splitlines() if l.startswith(("import ", "from ")))


def build_humaneval_program(meta: dict[str, Any], answer: str) -> str:
    entry = meta["entry_point"]
    code = extract_code(answer) or answer
    if re.search(rf"def\s+{re.escape(entry)}\s*\(", code):
        program = _prompt_imports(meta["prompt_code"]) + "\n" + code
    else:  # il modello ha restituito solo il corpo della funzione
        program = meta["prompt_code"] + "\n" + code
    return f"{program}\n\n{meta['test']}\n\ncheck({entry})\n"


def build_assert_program(meta: dict[str, Any], answer: str) -> str:
    code = extract_code(answer) or answer
    imports = "\n".join(meta.get("test_imports") or [])
    return f"{imports}\n{code}\n\n" + "\n".join(meta["tests"]) + "\n"


class CodeBenchmark(Benchmark):
    kind = "code"

    def __init__(self, name: str, problems: list[Problem]) -> None:
        self.name = name
        self._problems = problems

    def _all(self) -> list[Problem]:
        return self._problems

    async def evaluate(self, problem: Problem, answer: str) -> EvalResult:
        builder = build_humaneval_program if problem.meta["harness"] == "humaneval" else build_assert_program
        if not answer.strip():
            return EvalResult(False, "risposta vuota")
        return await run_code_tests(builder(problem.meta, answer))


def humaneval_problem(bench: str, row: dict[str, Any]) -> Problem:
    prompt = (
        "Complete the following Python function so that it satisfies its specification.\n\n"
        f"```python\n{row['prompt'].rstrip()}\n```"
    )
    return Problem(
        id=str(row["task_id"]),
        benchmark=bench,
        kind="code",
        prompt=prompt,
        answer_format=CODE_FORMAT,
        meta={
            "harness": "humaneval",
            "entry_point": row["entry_point"],
            "prompt_code": row["prompt"],
            "test": row["test"],
        },
    )


def mbpp_problem(bench: str, row: dict[str, Any]) -> Problem:
    tests = list(row["test_list"])
    prompt = (
        f"{row['prompt'].strip()}\n\nYour function must pass this test (and similar hidden ones):\n"
        f"```python\n{tests[0]}\n```"
    )
    return Problem(
        id=f"mbpp/{row['task_id']}",
        benchmark=bench,
        kind="code",
        prompt=prompt,
        answer_format=CODE_FORMAT,
        meta={"harness": "asserts", "tests": tests, "test_imports": list(row.get("test_imports") or [])},
    )


# ---------------------------------------------------------------------- matematica
class MathBenchmark(Benchmark):
    kind = "math"

    def __init__(self, name: str, problems: list[Problem]) -> None:
        self.name = name
        self._problems = problems

    def _all(self) -> list[Problem]:
        return self._problems

    async def evaluate(self, problem: Problem, answer: str) -> EvalResult:
        got = extract_number(answer)
        gold = float(problem.meta["gold"])
        if got is None:
            return EvalResult(False, "nessun numero nella risposta")
        ok = abs(got - gold) <= 1e-6 + 1e-4 * abs(gold)
        return EvalResult(ok, "" if ok else f"atteso {gold:g}, ottenuto {got:g}")


def math_problem(bench: str, pid: str, question: str, gold: float) -> Problem:
    return Problem(id=pid, benchmark=bench, kind="math", prompt=question.strip(), answer_format=MATH_FORMAT, meta={"gold": gold})


def gsm8k_problem(bench: str, idx: int, row: dict[str, Any]) -> Problem:
    gold = float(row["answer"].split("####")[-1].strip().replace(",", ""))
    return math_problem(bench, f"gsm8k/{idx}", row["question"], gold)


# ---------------------------------------------------------------------- utility
def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def take(rows: Iterable[Any], fn: Callable[[Any], Problem]) -> list[Problem]:
    return [fn(r) for r in rows]
