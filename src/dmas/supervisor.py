"""Control plane: Critic/Observer, Plan Reviewer e Loop Guard.

Il supervisore non esegue il lavoro: lo *osserva* e decide se accettare, rifare
(backtracking) o interrompere. E' progettato per fallire "in modo aperto": se il critic
risponde male (JSON non valido) il nodo viene accettato, per non bloccare il sistema.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass

from .core.graph import TaskGraph, TaskNode
from .core.spec import TaskInput
from .llm.base import LLMClient, system, user
from .parsing import extract_json, truncate
from .trace import Trace

CRITIC_SYSTEM = """\
You are a strict but fair REVIEWER in a multi-agent system. Judge whether the work satisfies
its instructions. Check concretely: correctness of facts/arithmetic/logic, completeness,
compliance with the required format. Do NOT nitpick style. Do not solve the task yourself.
Reply with ONLY JSON: {"verdict": "accept" | "revise", "score": <0-10>, "feedback": "<specific, actionable problems if revise, else empty>"}
Use "revise" only for real defects that change the correctness of the result."""

PLAN_REVIEW_SYSTEM = """\
You are the PLAN OBSERVER in a multi-agent system. Review a task decomposition (DAG).
Flag only real problems: missing steps needed to solve the task, redundant or overlapping
nodes, a node that depends on something it should not, or over-engineering of a simple task.
Reply with ONLY JSON: {"ok": true | false, "feedback": "<what to change, else empty>"}"""


@dataclass
class Verdict:
    accept: bool
    score: float | None = None
    feedback: str = ""
    parsed: bool = True  # False -> il critic non ha risposto in formato valido (fail-open)


class Supervisor:
    def __init__(self, llm: LLMClient, trace: Trace | None = None) -> None:
        self.llm = llm
        self.trace = trace or Trace()

    async def review_node(self, task: TaskInput, node: TaskNode, output: str, *, is_final: bool) -> Verdict:
        fmt = f"\n# Required answer format\n{task.answer_format}" if (is_final and task.answer_format) else ""
        prompt = (
            f"# Overall task\n{truncate(task.text, 1800)}\n\n"
            f"# Sub-task given to the agent: {node.title}\n{node.description}\n"
            f"Expected output: {node.expected_output or 'n/a'}{fmt}\n\n"
            f"# Agent output to review\n{truncate(output, 4000)}\n\nReturn the JSON verdict."
        )
        return await self._ask(prompt, tag=f"critic:{node.id}")

    async def review_final(self, task: TaskInput, answer: str) -> Verdict:
        fmt = f"\n# Required answer format\n{task.answer_format}" if task.answer_format else ""
        prompt = (
            f"# Task\n{truncate(task.text, 2500)}{fmt}\n\n# Proposed final answer\n{truncate(answer, 4000)}\n\n"
            "Is this final answer correct and in the required format? Return the JSON verdict."
        )
        return await self._ask(prompt, tag="critic:final")

    async def _ask(self, prompt: str, *, tag: str) -> Verdict:
        resp = await self.llm.complete([system(CRITIC_SYSTEM), user(prompt)], temperature=0.0, tag=tag)
        data = extract_json(resp.text)
        if not isinstance(data, dict) or "verdict" not in data:
            self.trace.emit("critic_unparsed", tag=tag, raw=truncate(resp.text, 300))
            return Verdict(accept=True, parsed=False)
        accept = str(data.get("verdict", "")).lower().strip() != "revise"
        try:
            score = float(data.get("score"))
        except (TypeError, ValueError):
            score = None
        verdict = Verdict(accept=accept, score=score, feedback=str(data.get("feedback") or "").strip())
        if not accept and not verdict.feedback:
            verdict.feedback = "The reviewer found defects but gave no details: re-check the work carefully."
        return verdict

    async def review_plan(self, task: TaskInput, graph: TaskGraph) -> Verdict:
        import json

        prompt = f"# Task\n{truncate(task.text, 2000)}\n\n# Plan\n{json.dumps(graph.to_dict(), indent=1)[:3500]}\n\nReturn the JSON."
        resp = await self.llm.complete([system(PLAN_REVIEW_SYSTEM), user(prompt)], temperature=0.0, tag="plan_review")
        data = extract_json(resp.text)
        if not isinstance(data, dict) or "ok" not in data:
            return Verdict(accept=True, parsed=False)
        ok = bool(data.get("ok")) if not isinstance(data.get("ok"), str) else data["ok"].lower() == "true"
        return Verdict(accept=ok, feedback=str(data.get("feedback") or "").strip())


class LoopGuard:
    """Rileva assenza di progresso: stesso output ripetuto o troppe visite allo stesso nodo.

    E' la difesa contro i *loop infiniti* tra critic e agente: se un retry produce un output
    identico (a meno di whitespace) a uno gia' visto, il retry e' inutile e si passa
    all'escalation (respawn dell'agente) invece di ripetere.
    """

    def __init__(self, max_visits_per_node: int = 4) -> None:
        self.max_visits = max_visits_per_node
        self._visits: Counter[str] = Counter()
        self._seen: dict[str, set[str]] = {}

    @staticmethod
    def _fingerprint(output: str) -> str:
        norm = " ".join(output.split()).lower()
        return hashlib.sha1(norm.encode()).hexdigest()

    def visit(self, node_id: str) -> bool:
        """Registra una visita. False se il nodo ha superato il numero massimo di visite."""
        self._visits[node_id] += 1
        return self._visits[node_id] <= self.max_visits

    def is_repeat(self, node_id: str, output: str) -> bool:
        """True se `output` e' gia' stato prodotto per questo nodo. Lo registra comunque."""
        fp = self._fingerprint(output)
        seen = self._seen.setdefault(node_id, set())
        repeated = fp in seen
        seen.add(fp)
        return repeated
