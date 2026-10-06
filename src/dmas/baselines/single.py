"""Baseline a modello singolo: Direct, Chain-of-Thought, ReAct."""

from __future__ import annotations

from typing import Any

from ..agent import Agent
from ..core.graph import TaskGraph
from ..core.spec import AgentSpec, TaskInput
from ..llm.base import MeteredClient, system, user
from ..trace import Trace
from .base import Solver, task_prompt


class DirectSolver(Solver):
    """Una chiamata, nessun incoraggiamento al ragionamento."""

    name = "direct"
    SYSTEM = "You are an expert assistant. Answer the task directly and follow the required format."

    async def _solve(self, task: TaskInput, llm: MeteredClient, trace: Trace) -> tuple[str, str, dict[str, Any]]:
        resp = await llm.complete([system(self.SYSTEM), user(task_prompt(task))], tag="direct")
        return resp.text, "ok", {}


class CoTSolver(Solver):
    """Una chiamata con Chain-of-Thought esplicito."""

    name = "cot"
    SYSTEM = (
        "You are an expert assistant. Think step by step: analyse the problem, plan, then give the "
        "final answer following the required format exactly."
    )

    async def _solve(self, task: TaskInput, llm: MeteredClient, trace: Trace) -> tuple[str, str, dict[str, Any]]:
        resp = await llm.complete([system(self.SYSTEM), user(task_prompt(task))], tag="cot")
        return resp.text, "ok", {}


class ReActSolver(Solver):
    """Singolo agente con loop ReAct e tool concessi dalla policy del dominio."""

    name = "react"
    SYSTEM = (
        "You are an expert problem solver. Reason step by step and use the tools to compute or test "
        "things instead of guessing. Verify before answering."
    )

    async def _solve(self, task: TaskInput, llm: MeteredClient, trace: Trace) -> tuple[str, str, dict[str, Any]]:
        node = TaskGraph.single(task.text).nodes["n1"]
        tools, _ = self.policy.filter(sorted(self.policy.allowed(task.domain)), task.domain, self.registry)
        spec = AgentSpec(
            name="react_agent", role="solver", system_prompt=self.SYSTEM,
            strategy="react" if tools else "cot", tools=tools, max_steps=5, origin="template",
        )
        res = await Agent(spec, llm, self.registry, trace).run(task, node, {}, is_final=True, single_node=True)
        return res.output, "ok" if res.ok else "degraded", {}
