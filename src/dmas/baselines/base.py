"""Interfaccia comune di tutti i sistemi confrontati (baseline e sistema dinamico)."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..core.spec import TaskInput
from ..llm.base import Budget, BudgetExceeded, LLMClient, MeteredClient, Usage
from ..llm.openai_compat import LLMError
from ..tools.registry import ToolPolicy, ToolRegistry
from ..trace import Trace


@dataclass
class SolveResult:
    answer: str
    status: str  # ok | degraded | failed | budget_exceeded
    usage: Usage
    wall_time: float
    trace: Trace
    extra: dict[str, Any] = field(default_factory=dict)  # grafo, specs, repliche... (solo dynamic)
    error: str | None = None


def task_prompt(task: TaskInput) -> str:
    out = f"# Task\n{task.text}"
    if task.answer_format:
        out += f"\n\n# Required answer format\n{task.answer_format}"
    return out


class Solver(ABC):
    """Un sistema che trasforma un `TaskInput` in una risposta testuale.

    `solve()` crea un `MeteredClient` per-run, cosi' ogni sistema e' misurato con lo stesso
    metro (chiamate, token) e soggetto allo stesso budget.
    """

    name: str = "solver"

    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry | None = None,
        policy: ToolPolicy | None = None,
        budget: Budget | None = None,
    ) -> None:
        self.base_llm = llm
        self.registry = registry or ToolRegistry()
        self.policy = policy or ToolPolicy.default()
        self.budget = budget or Budget()

    async def solve(self, task: TaskInput) -> SolveResult:
        llm = MeteredClient(self.base_llm, self.budget)
        trace = Trace()
        t0 = time.monotonic()
        try:
            answer, status, extra = await self._solve(task, llm, trace)
            err = extra.pop("error", None)
        except BudgetExceeded as exc:
            answer, status, extra, err = "", "budget_exceeded", {}, str(exc)
        except LLMError as exc:
            answer, status, extra, err = "", "failed", {}, str(exc)
        return SolveResult(answer, status, llm.usage, time.monotonic() - t0, trace, extra, err)

    @abstractmethod
    async def _solve(self, task: TaskInput, llm: MeteredClient, trace: Trace) -> tuple[str, str, dict[str, Any]]:
        """Ritorna (risposta, status, extra)."""
