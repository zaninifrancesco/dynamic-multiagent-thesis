"""Baseline multi-agente a RUOLI STATICI (hardcoded): il confronto chiave della tesi.

Pipeline fissa Analista -> Esecutore -> Revisore, con prompt scritti a mano per dominio.
Non c'e' decomposizione dipendente dal task, ne' generazione di agenti, ne' backtracking:
e' esattamente il tipo di organizzazione artificiale che il sistema dinamico vuole superare.
"""

from __future__ import annotations

from typing import Any

from ..agent import Agent
from ..core.graph import TaskGraph, TaskNode
from ..core.spec import AgentSpec, TaskInput
from ..llm.base import MeteredClient
from ..trace import Trace
from .base import Solver

ROLES: dict[str, list[tuple[str, str, str]]] = {
    # dominio -> [(nome, prompt di sistema, descrizione sotto-task)]
    "code": [
        (
            "architect",
            "You are a senior software architect. You analyse a specification and describe the algorithm, "
            "edge cases and pitfalls. You do not write the final code.",
            "Analyse the task: state the exact requirements, list edge cases and outline a correct algorithm.",
        ),
        (
            "developer",
            "You are an expert Python developer. You implement exactly what the specification and the "
            "architect's analysis require, with clean and correct code.",
            "Implement the solution following the analysis.",
        ),
        (
            "reviewer",
            "You are a meticulous code reviewer. You mentally run the code on the examples and edge cases, "
            "fix any bug and output the final corrected code.",
            "Review the implementation, fix any defect and output the final answer.",
        ),
    ],
    "math": [
        (
            "analyst",
            "You are a careful problem analyst. You extract all quantities and relationships and set up the "
            "solution plan without computing the final result.",
            "Extract the data and relationships and write the plan to solve the problem.",
        ),
        (
            "solver",
            "You are an expert at arithmetic and algebra. You execute a plan step by step and double-check "
            "every operation.",
            "Carry out the plan and compute the result.",
        ),
        (
            "verifier",
            "You are a meticulous verifier. You re-derive the result independently, fix any mistake and give "
            "the final answer.",
            "Verify the computation and output the final answer.",
        ),
    ],
}
ROLES["general"] = ROLES["math"]


class StaticMASSolver(Solver):
    name = "static_mas"

    async def _solve(self, task: TaskInput, llm: MeteredClient, trace: Trace) -> tuple[str, str, dict[str, Any]]:
        roles = ROLES.get(task.domain, ROLES["general"])
        nodes = [
            TaskNode(id=f"s{i + 1}", title=name, description=desc, depends_on=[f"s{i}"] if i else [])
            for i, (name, _, desc) in enumerate(roles)
        ]
        graph = TaskGraph(nodes)
        outputs: dict[str, str] = {}
        for i, node in enumerate(graph.nodes.values()):
            name, prompt, _ = roles[i]
            spec = AgentSpec(name=name, role=name, system_prompt=prompt, strategy="cot", origin="template")
            inputs = {d: outputs[d] for d in node.depends_on}
            res = await Agent(spec, llm, self.registry, trace).run(
                task, node, inputs, is_final=(i == len(roles) - 1)
            )
            outputs[node.id] = res.output
            trace.emit("node_result", node=node.id, agent=name, chars=len(res.output))
        return outputs[nodes[-1].id], "ok", {}
