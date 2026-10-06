"""Registro dei sistemi confrontabili, incluse le varianti per l'ablation study."""

from __future__ import annotations

from dataclasses import replace

from .baselines import CoTSolver, DirectSolver, DynamicSolver, ReActSolver, Solver, StaticMASSolver
from .llm.base import Budget, LLMClient
from .orchestrator import OrchestratorConfig
from .tools.registry import ToolRegistry

_BASE = OrchestratorConfig()

#: nome -> descrizione breve (usata da `dmas list`)
SOLVER_DOCS: dict[str, str] = {
    "direct": "baseline: 1 chiamata, risposta diretta",
    "cot": "baseline: 1 chiamata, chain-of-thought",
    "react": "baseline: singolo agente ReAct con tool",
    "static_mas": "baseline: MAS a ruoli statici hardcoded (analista -> esecutore -> revisore)",
    "dynamic": "PROPOSTO: DAG + agenti generati + critic + backtracking + replan",
    "dynamic_nocritic": "ablation: senza critic/backtracking/replan",
    "dynamic_nodag": "ablation: un solo nodo (nessuna decomposizione), agente generato",
    "dynamic_static_agents": "ablation: DAG + critic ma agenti template generici (nessuna generazione)",
    "dynamic_planreview": "variante: con Plan Observer prima dell'esecuzione",
}

_DYNAMIC_CONFIGS: dict[str, OrchestratorConfig] = {
    "dynamic": _BASE,
    "dynamic_nocritic": replace(_BASE, critic="off", max_replans=0),
    "dynamic_nodag": replace(_BASE, use_dag=False, max_replans=0),
    "dynamic_static_agents": replace(_BASE, dynamic_agents=False),
    "dynamic_planreview": replace(_BASE, review_plan=True),
}


def make_solver(name: str, llm: LLMClient, registry: ToolRegistry | None = None, budget: Budget | None = None) -> Solver:
    if name in _DYNAMIC_CONFIGS:
        s = DynamicSolver(llm, registry, budget=budget, config=_DYNAMIC_CONFIGS[name])
        s.name = name
        return s
    simple = {"direct": DirectSolver, "cot": CoTSolver, "react": ReActSolver, "static_mas": StaticMASSolver}
    if name in simple:
        return simple[name](llm, registry, budget=budget)
    raise ValueError(f"solver sconosciuto: {name!r}. Disponibili: {', '.join(SOLVER_DOCS)}")
