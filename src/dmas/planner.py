"""Decomposizione del task in DAG (stadio di *drafting* del runtime)."""

from __future__ import annotations

import json

from .core.graph import GraphError, TaskGraph
from .core.spec import TaskInput
from .llm.base import LLMClient, system, user
from .parsing import extract_json
from .trace import Trace

PLANNER_SYSTEM = """\
You are the PLANNER of a multi-agent system. Decompose the task into the SMALLEST useful set of
sub-tasks forming a directed acyclic graph (DAG). Rules:
- Use between 1 and {max_nodes} nodes. Every node costs time and can introduce errors: a node is
  justified ONLY if it is a genuinely different kind of work (e.g. design vs. implementation vs.
  independent verification) or an independent part that can run in parallel.
- NEVER split a calculation or a short reasoning chain into one node per arithmetic step.
  A word problem, a short function, a single question: ONE node.
- Each node has: "id" (short, e.g. "n1"), "title", "description" (self-contained instructions),
  "depends_on" (list of ids of nodes whose result it needs), "role_hint" (e.g. "analyst", "coder",
  "verifier"), "expected_output".
- Independent sub-tasks must NOT depend on each other (they run in parallel).
- The graph must have exactly ONE final node that depends (directly or not) on all the others and
  produces the final answer of the whole task.
Reply with ONLY a JSON object: {{"nodes": [ ... ]}}

Example A (simple task -> 1 node):
{{"nodes": [{{"id": "n1", "title": "Solve", "description": "Solve the whole problem and give the final answer.", "depends_on": [], "role_hint": "solver", "expected_output": "final answer"}}]}}

Example B (complex task -> 3 nodes):
{{"nodes": [{{"id": "n1", "title": "Design", "description": "Specify the algorithm and edge cases.", "depends_on": [], "role_hint": "architect", "expected_output": "algorithm outline"}},
{{"id": "n2", "title": "Implement", "description": "Write the code following the design.", "depends_on": ["n1"], "role_hint": "coder", "expected_output": "code"}},
{{"id": "n3", "title": "Verify", "description": "Check the code against the edge cases and output the final answer.", "depends_on": ["n2"], "role_hint": "verifier", "expected_output": "final answer"}}]}}"""


class TaskDecomposer:
    def __init__(self, llm: LLMClient, *, max_nodes: int = 4, max_attempts: int = 2, trace: Trace | None = None) -> None:
        self.llm = llm
        self.max_nodes = max_nodes
        self.max_attempts = max_attempts
        self.trace = trace or Trace()

    async def decompose(self, task: TaskInput, *, feedback: str | None = None, previous: TaskGraph | None = None) -> TaskGraph:
        """Produce un DAG valido; se il modello fallisce ripiega su un grafo a nodo singolo."""
        prompt = f"# Task\n{task.text}\n"
        if task.answer_format:
            prompt += f"\n# Required final answer format\n{task.answer_format}\n"
        if feedback:
            prev = f"\n# Previous plan (it led to a failed result)\n{json.dumps(previous.to_dict())[:2500]}" if previous else ""
            prompt += f"{prev}\n\n# Why it failed\n{feedback}\n\nProduce a DIFFERENT, better plan.\n"
        prompt += "\nReturn the JSON plan."

        error_note = ""
        for attempt in range(self.max_attempts):
            resp = await self.llm.complete(
                [system(PLANNER_SYSTEM.format(max_nodes=self.max_nodes)), user(prompt + error_note)],
                temperature=0.2 + 0.2 * attempt,
                tag="planner",
            )
            data = extract_json(resp.text)
            try:
                if data is None:
                    raise GraphError("risposta non e' JSON valido")
                graph = TaskGraph.from_dict(data, max_nodes=self.max_nodes)
                graph = self._ensure_single_sink(graph)
                self.trace.emit("plan", attempt=attempt, graph=graph.to_dict())
                return graph
            except GraphError as exc:
                self.trace.emit("plan_invalid", attempt=attempt, error=str(exc))
                error_note = f"\n\nYour previous reply was invalid: {exc}. Return ONLY valid JSON following the rules."
        self.trace.emit("plan_fallback", reason="decomposizione fallita: grafo a nodo singolo")
        return TaskGraph.single(task.text)

    @staticmethod
    def _ensure_single_sink(graph: TaskGraph) -> TaskGraph:
        """Se ci sono piu' nodi finali li collega a un nodo di sintesi esplicito."""
        sinks = graph.sinks()
        if len(sinks) <= 1:
            return graph
        from .core.graph import TaskNode

        nodes = list(graph.nodes.values())
        nodes.append(
            TaskNode(
                id="final",
                title="Combine results into the final answer",
                description="Combine the results of the previous sub-tasks into the final answer of the whole task.",
                depends_on=list(sinks),
                role_hint="synthesizer",
            )
        )
        return TaskGraph(nodes)
