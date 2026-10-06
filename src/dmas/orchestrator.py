"""Orchestratore: il runtime di orchestrazione dinamica.

Pipeline (vedi docs/ARCHITECTURE.md):

    task --> [Planner] --> DAG --> [Plan Reviewer?]
         --> per ogni livello del DAG (nodi indipendenti in parallelo):
               [AgentFactory] genera l'agente --> [Agent] esegue --> [Supervisor/Critic] giudica
               se "revise": backtracking  (1) retry con feedback  (2) respawn di un agente diverso
         --> risposta del nodo finale
         --> se il nodo finale non e' accettato: replan globale (max `max_replans` volte)

Protezioni: `Budget` (chiamate/token/tempo), `LoopGuard` (nessun progresso), policy dei tool
(minimo privilegio), propagazione degli errori senza cascata (i nodi a valle ricevono un avviso).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from .agent import Agent, NodeResult
from .core.graph import TaskGraph
from .core.spec import AgentSpec, TaskInput
from .factory import AgentFactory, template_spec
from .llm.base import BudgetExceeded, LLMClient
from .llm.openai_compat import LLMError
from .parsing import truncate
from .planner import TaskDecomposer
from .supervisor import LoopGuard, Supervisor
from .tools.registry import ToolPolicy, ToolRegistry
from .trace import Trace

CRITIC_MODES = ("off", "nodes", "final")


@dataclass
class OrchestratorConfig:
    max_nodes: int = 4
    batch_agents: bool = True  # progetta tutti gli agenti del piano in UNA chiamata (come il Planner di AutoAgents)
    critic: str = "nodes"  # off | nodes (ogni nodo) | final (solo risposta finale)
    review_plan: bool = False  # Plan Observer prima dell'esecuzione
    max_node_retries: int = 2  # retry #1 stesso agente + feedback, retry #2 respawn
    max_replans: int = 1  # replan globale se il risultato finale non e' accettato
    dynamic_agents: bool = True  # False -> agenti template generici (ablation)
    use_dag: bool = True  # False -> un solo nodo (ablation)
    max_parallel: int = 3
    max_node_output_chars: int = 5000  # troncamento dell'output passato ai nodi a valle
    template_strategy: str = "cot"

    def __post_init__(self) -> None:
        if self.critic not in CRITIC_MODES:
            raise ValueError(f"critic deve essere uno di {CRITIC_MODES}")


@dataclass
class RunResult:
    answer: str
    status: str  # ok | degraded | failed | budget_exceeded
    graph: TaskGraph
    specs: dict[str, AgentSpec]
    node_status: dict[str, str]
    replans: int
    trace: Trace
    error: str | None = None


@dataclass
class _Exec:
    outputs: dict[str, str] = field(default_factory=dict)
    status: dict[str, str] = field(default_factory=dict)  # accepted | degraded | failed | unreviewed
    specs: dict[str, AgentSpec] = field(default_factory=dict)
    notes: dict[str, str] = field(default_factory=dict)


class Orchestrator:
    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry | None = None,
        config: OrchestratorConfig | None = None,
        policy: ToolPolicy | None = None,
        trace: Trace | None = None,
    ) -> None:
        self.llm = llm
        self.registry = registry or ToolRegistry()
        self.config = config or OrchestratorConfig()
        self.trace = trace or Trace()
        self.decomposer = TaskDecomposer(llm, max_nodes=self.config.max_nodes, trace=self.trace)
        self.factory = AgentFactory(llm, self.registry, policy, trace=self.trace)
        self.supervisor = Supervisor(llm, trace=self.trace)
        self.guard = LoopGuard()
        self._best: str = ""
        self._pre_specs: dict[str, AgentSpec] = {}

    # ------------------------------------------------------------------ API
    async def run(self, task: TaskInput) -> RunResult:
        cfg = self.config
        graph = TaskGraph.single(task.text)
        specs: dict[str, AgentSpec] = {}
        node_status: dict[str, str] = {}
        replans = 0
        try:
            graph = await self._plan(task)
            while True:
                ex = await self._execute(task, graph)
                specs.update(ex.specs)
                node_status = ex.status
                sink = graph.sinks()[0]
                answer = ex.outputs.get(sink, "") or self._best
                accepted = ex.status.get(sink) in ("accepted", "unreviewed")

                if cfg.critic == "final" and answer:
                    v = await self.supervisor.review_final(task, answer)
                    self.trace.emit("final_review", accept=v.accept, score=v.score, feedback=v.feedback)
                    accepted = v.accept
                    if not v.accept:
                        ex.notes["final"] = v.feedback

                can_replan = cfg.use_dag and replans < cfg.max_replans
                if accepted or not can_replan:
                    status = "ok" if accepted else ("degraded" if answer else "failed")
                    return RunResult(answer, status, graph, specs, node_status, replans, self.trace)

                replans += 1
                feedback = ex.notes.get("final") or ex.notes.get(sink) or "The final result was not accepted by the reviewer."
                self.trace.emit("replan", n=replans, feedback=truncate(feedback, 400))
                self.guard = LoopGuard()  # nuovo piano = nuovi nodi: azzera i contatori
                graph = await self.decomposer.decompose(task, feedback=feedback, previous=graph)
        except BudgetExceeded as exc:
            self.trace.emit("budget_exceeded", error=str(exc))
            return RunResult(self._best, "budget_exceeded", graph, specs, node_status, replans, self.trace, str(exc))
        except LLMError as exc:
            self.trace.emit("llm_error", error=str(exc))
            return RunResult(self._best, "failed", graph, specs, node_status, replans, self.trace, str(exc))

    # ------------------------------------------------------------------ fasi
    async def _plan(self, task: TaskInput) -> TaskGraph:
        cfg = self.config
        if not cfg.use_dag:
            graph = TaskGraph.single(task.text)
            self.trace.emit("plan", attempt=0, graph=graph.to_dict(), note="use_dag=False")
            return graph
        graph = await self.decomposer.decompose(task)
        if cfg.review_plan and len(graph) > 1:
            v = await self.supervisor.review_plan(task, graph)
            self.trace.emit("plan_review", ok=v.accept, feedback=v.feedback)
            if not v.accept and v.feedback:
                graph = await self.decomposer.decompose(task, feedback=v.feedback, previous=graph)
        return graph

    async def _execute(self, task: TaskInput, graph: TaskGraph) -> _Exec:
        ex = _Exec()
        self._pre_specs = {}
        if self.config.dynamic_agents and self.config.batch_agents and len(graph) > 1:
            self._pre_specs = await self.factory.create_many(task, graph)
        sink = graph.sinks()[0]
        single = len(graph) == 1
        sem = asyncio.Semaphore(self.config.max_parallel)

        async def run_node(nid: str) -> None:
            async with sem:
                await self._run_node(task, graph, nid, ex, is_final=(nid == sink), single=single)

        for level in graph.levels():
            outcomes = await asyncio.gather(*(run_node(nid) for nid in level), return_exceptions=True)
            for o in outcomes:
                if isinstance(o, BaseException):
                    raise o  # BudgetExceeded & co: risalgono a run()
        return ex

    async def _run_node(
        self, task: TaskInput, graph: TaskGraph, nid: str, ex: _Exec, *, is_final: bool, single: bool
    ) -> None:
        cfg = self.config
        node = graph.nodes[nid]
        inputs = {d: self._for_downstream(d, ex) for d in node.depends_on}

        if not self.guard.visit(nid):
            ex.status[nid], ex.outputs[nid] = "failed", ""
            self.trace.emit("node_abort", node=nid, reason="troppe visite (loop guard)")
            return

        try:
            spec = await self._make_spec(task, graph, nid)
            ex.specs[nid] = spec
            feedback: str | None = None
            prev_out: str | None = None
            retries = 0
            while True:
                res = await Agent(spec, self.llm, self.registry, self.trace).run(
                    task, node, inputs, is_final=is_final, single_node=single, feedback=feedback, previous_output=prev_out
                )
                self._remember(res)
                self.trace.emit("node_result", node=nid, agent=spec.name, strategy=spec.strategy, tools=spec.tools,
                                chars=len(res.output), retry=retries)
                if cfg.critic != "nodes":
                    ex.outputs[nid], ex.status[nid] = res.output, "unreviewed"
                    return
                verdict = await self.supervisor.review_node(task, node, res.output, is_final=is_final)
                self.trace.emit("node_review", node=nid, accept=verdict.accept, score=verdict.score,
                                feedback=truncate(verdict.feedback, 300), parsed=verdict.parsed)
                if verdict.accept:
                    ex.outputs[nid], ex.status[nid] = res.output, "accepted"
                    return

                repeated = self.guard.is_repeat(nid, res.output)
                if retries >= cfg.max_node_retries:
                    ex.outputs[nid], ex.status[nid], ex.notes[nid] = res.output, "degraded", verdict.feedback
                    self.trace.emit("node_degraded", node=nid, reason="retry esauriti")
                    return
                retries += 1
                feedback, prev_out = verdict.feedback, res.output
                # Backtracking a due livelli: retry (stesso agente) -> respawn (agente diverso).
                if cfg.dynamic_agents and (repeated or retries >= 2):
                    spec = await self.factory.create(task, node, graph, feedback=feedback, previous=spec)
                    ex.specs[nid] = spec
                    self.trace.emit("backtrack", node=nid, action="respawn",
                                    reason="no_progress" if repeated else "retry_limit")
                else:
                    self.trace.emit("backtrack", node=nid, action="retry")
        except LLMError as exc:
            self.trace.emit("node_error", node=nid, error=str(exc))
            ex.status[nid], ex.outputs[nid], ex.notes[nid] = "failed", "", str(exc)

    async def _make_spec(self, task: TaskInput, graph: TaskGraph, nid: str) -> AgentSpec:
        node = graph.nodes[nid]
        if nid in self._pre_specs:
            return self._pre_specs.pop(nid)
        if self.config.dynamic_agents:
            return await self.factory.create(task, node, graph)
        spec = template_spec(node, strategy=self.config.template_strategy)
        self.trace.emit("agent_spec", node=nid, spec=spec.to_dict())
        return spec

    # ------------------------------------------------------------------ helper
    def _remember(self, res: NodeResult) -> None:
        if res.output:
            self._best = res.output

    def _for_downstream(self, dep: str, ex: _Exec) -> str:
        """Output di un nodo cosi' come lo vede chi dipende da lui (con avvisi anti-cascata)."""
        st = ex.status.get(dep, "failed")
        out = truncate(ex.outputs.get(dep, ""), self.config.max_node_output_chars)
        if st == "failed" or not out:
            return "[WARNING: this upstream sub-task FAILED and produced no result. Solve what you can independently.]"
        if st == "degraded":
            return f"{out}\n[WARNING: a reviewer found unresolved issues in this result: {ex.notes.get(dep, '')}. Verify it before relying on it.]"
        return out
