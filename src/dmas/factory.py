"""Fabbrica di agenti: genera dinamicamente ruolo, prompt, strategia e tool a partire dal nodo."""

from __future__ import annotations

from .core.graph import TaskGraph, TaskNode
from .core.spec import STRATEGIES, AgentSpec, TaskInput
from .llm.base import LLMClient, system, user
from .parsing import extract_json
from .tools.registry import ToolPolicy, ToolRegistry
from .trace import Trace

_FIELDS = """\
- "name": short snake_case name.
- "role": one-line role description (e.g. "Careful Python engineer who checks edge cases").
- "system_prompt": the agent's system prompt (2-4 sentences, max 80 words): expertise, working method,
  pitfalls to avoid for THIS sub-task. Written in second person ("You are ...").
- "strategy": one of "direct" (trivial steps), "cot" (reasoning), "reflect" (draft + self-review,
  good for code or error-prone steps), "react" (needs tools).
- "tools": list of tool names the agent really needs (least privilege: [] if none). Available:
{tools}
- "temperature": number in [0, 0.7] (low for precise tasks, higher for creative ones)."""

FACTORY_SYSTEM = (
    "You are the AGENT DESIGNER of a multi-agent system. Given a sub-task, design the ONE best agent to\n"
    "perform it. Reply with ONLY a JSON object with these fields:\n" + _FIELDS
)

BATCH_SYSTEM = (
    "You are the AGENT DESIGNER of a multi-agent system. Given a plan made of several sub-tasks, design\n"
    "ONE specialised agent per sub-task, each with a DISTINCT role fitted to its sub-task. Reply with ONLY\n"
    'a JSON object {{"agents": [ ... ]}} with one entry per sub-task. Each entry has these fields, plus\n'
    '"node_id" (the id of the sub-task it staffs):\n' + _FIELDS
)

_FALLBACK_PROMPTS = {
    "coder": "You are an expert Python engineer. Write correct, simple, well-tested-by-reasoning code. "
    "Handle edge cases and follow the requested signature exactly.",
    "verifier": "You are a meticulous reviewer. Check the given work step by step, find concrete errors "
    "and output the corrected version.",
    "analyst": "You are a careful analyst. Break the problem into precise facts and relationships, "
    "avoiding assumptions that are not stated.",
}


def template_spec(node: TaskNode, *, strategy: str = "cot") -> AgentSpec:
    """Agente generico (nessuna generazione LLM): usato come fallback e nell'ablation `no dynamic agents`."""
    role = node.role_hint or "solver"
    prompt = _FALLBACK_PROMPTS.get(
        role.lower(),
        "You are a careful and precise expert assistant. Solve the sub-task you are given accurately.",
    )
    return AgentSpec(
        name=f"{role.lower().replace(' ', '_')}_{node.id}",
        role=role,
        system_prompt=prompt,
        strategy=strategy,
        origin="template",
    )


class AgentFactory:
    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry,
        policy: ToolPolicy | None = None,
        trace: Trace | None = None,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.policy = policy or ToolPolicy.default()
        self.trace = trace or Trace()

    async def create_many(self, task: TaskInput, graph: TaskGraph) -> dict[str, AgentSpec]:
        """Progetta gli agenti di TUTTO il piano con una sola chiamata.

        Ritorna solo gli agenti progettati correttamente: per i nodi mancanti o non validi
        l'orchestratore ripiega su `create()` (singola) e, in ultima istanza, sul template.
        """
        allowed = sorted(self.policy.allowed(task.domain) & set(self.registry.names()))
        tools_desc = self.registry.describe(self.registry.names()) or "(none)"
        lines = [
            f"- id={n.id} | title: {n.title} | role hint: {n.role_hint or 'n/a'}\n  description: {n.description}"
            for n in graph.nodes.values()
        ]
        prompt = (
            f"# Overall task\n{task.text[:1800]}\n\n# Plan ({len(graph)} sub-tasks)\n" + "\n".join(lines)
            + f"\n\nTools allowed in this domain: {allowed or 'none'}.\nReturn the JSON."
        )
        resp = await self.llm.complete(
            [system(BATCH_SYSTEM.format(tools=tools_desc)), user(prompt)],
            temperature=0.2,
            max_tokens=min(2048, 450 * len(graph) + 200),
            tag="factory_batch",
        )
        data = extract_json(resp.text)
        items = data.get("agents") if isinstance(data, dict) else data
        specs: dict[str, AgentSpec] = {}
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, dict):
                    continue
                nid = str(item.get("node_id", ""))
                node = graph.nodes.get(nid)
                if node is None or nid in specs or not str(item.get("system_prompt", "")).strip():
                    continue
                specs[nid] = self._to_spec(item, node, task, respawn=False)
                self.trace.emit("agent_spec", node=nid, spec=specs[nid].to_dict(), batch=True)
        missing = [nid for nid in graph.nodes if nid not in specs]
        if missing:
            self.trace.emit("batch_incomplete", missing=missing)
        return specs

    async def create(
        self,
        task: TaskInput,
        node: TaskNode,
        graph: TaskGraph,
        *,
        feedback: str | None = None,
        previous: AgentSpec | None = None,
    ) -> AgentSpec:
        allowed = sorted(self.policy.allowed(task.domain) & set(self.registry.names()))
        # Il designer vede TUTTI i tool del registro (per poter chiederne di fuori policy:
        # verranno negati e tracciati), ma gli viene detto quali sono previsti per il dominio.
        tools_desc = self.registry.describe(self.registry.names()) or "(none)"
        prompt = (
            f"# Overall task\n{task.text[:1800]}\n\n"
            f"# Sub-task to staff: {node.title}\n{node.description}\n"
            f"Suggested role: {node.role_hint or 'n/a'}\nExpected output: {node.expected_output or 'n/a'}\n"
            f"Number of nodes in the plan: {len(graph)}. Tools allowed in this domain: {allowed or 'none'}.\n"
        )
        if feedback and previous:
            prompt += (
                f"\n# A previous agent failed on this sub-task\nPrevious role: {previous.role} "
                f"(strategy {previous.strategy}, tools {previous.tools}).\nReviewer feedback: {feedback}\n"
                "Design a DIFFERENT agent (different role/approach/strategy) that avoids this failure.\n"
            )
        prompt += "\nReturn the JSON."
        resp = await self.llm.complete(
            [system(FACTORY_SYSTEM.format(tools=tools_desc)), user(prompt)],
            temperature=0.4 if previous else 0.2,
            tag="factory",
        )
        spec = self._to_spec(extract_json(resp.text), node, task, respawn=previous is not None)
        self.trace.emit("agent_spec", node=node.id, spec=spec.to_dict())
        return spec

    def _to_spec(self, data: object, node: TaskNode, task: TaskInput, *, respawn: bool) -> AgentSpec:
        if not isinstance(data, dict) or not str(data.get("system_prompt", "")).strip():
            self.trace.emit("agent_spec_fallback", node=node.id, reason="JSON non valido o prompt mancante")
            spec = template_spec(node)
            spec.origin = "template"
            return spec
        requested = data.get("tools") or []
        if not isinstance(requested, list):
            requested = [requested]
        granted, denied = self.policy.filter([str(t) for t in requested], task.domain, self.registry)
        strategy = str(data.get("strategy", "cot")).lower().strip()
        if strategy not in STRATEGIES:
            strategy = "cot"
        if granted and strategy != "react":
            strategy = "react"  # avere tool implica il loop con tool
        if strategy == "react" and not granted:
            strategy = "cot"
        try:
            temp = min(max(float(data.get("temperature", 0.2)), 0.0), 0.7)
        except (TypeError, ValueError):
            temp = 0.2
        name = str(data.get("name") or node.role_hint or "agent")
        name = "".join(c if c.isalnum() or c == "_" else "_" for c in name.lower())[:40] or "agent"
        return AgentSpec(
            name=f"{name}_{node.id}",
            role=str(data.get("role") or node.role_hint or "solver")[:200],
            system_prompt=str(data["system_prompt"]).strip()[:2000],
            strategy=strategy,
            tools=granted,
            denied_tools=denied,
            temperature=temp,
            origin="respawned" if respawn else "generated",
        )
