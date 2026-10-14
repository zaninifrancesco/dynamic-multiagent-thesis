"""Il sistema proposto: wrapper `Solver` attorno all'`Orchestrator`."""

from __future__ import annotations

from typing import Any

from ..core.spec import TaskInput
from ..llm.base import MeteredClient
from ..orchestrator import Orchestrator, OrchestratorConfig
from ..trace import Trace
from .base import Solver


class DynamicSolver(Solver):
    name = "dynamic"
    config = OrchestratorConfig()

    def __init__(self, *args: Any, config: OrchestratorConfig | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if config is not None:
            self.config = config

    async def _solve(self, task: TaskInput, llm: MeteredClient, trace: Trace) -> tuple[str, str, dict[str, Any]]:
        orch = Orchestrator(llm, self.registry, self.config, self.policy, trace=trace)
        res = await orch.run(task)
        extra = {
            "graph": res.graph.to_dict(),
            "specs": {k: v.to_dict() for k, v in res.specs.items()},
            "node_status": res.node_status,
            "replans": res.replans,
            "n_nodes": len(res.graph),
            "error": res.error,
        }
        return res.answer, res.status, extra
