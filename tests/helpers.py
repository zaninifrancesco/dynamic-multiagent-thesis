"""Utility condivise dai test: un LLM mock che finge i vari ruoli del runtime."""

from __future__ import annotations

import json
import re
from collections.abc import Callable

from dmas.llm import Message, MockLLM

PLAN_2 = {
    "nodes": [
        {"id": "n1", "title": "Analyse", "description": "Analyse the task", "depends_on": [], "role_hint": "analyst"},
        {"id": "n2", "title": "Solve", "description": "Produce the answer", "depends_on": ["n1"], "role_hint": "solver"},
    ]
}
SPEC = {
    "name": "expert",
    "role": "Careful expert",
    "system_prompt": "You are a careful expert. Be precise.",
    "strategy": "cot",
    "tools": [],
    "temperature": 0.2,
}


def role_of(messages: list[Message]) -> str:
    s = messages[0].content
    if "PLANNER" in s:
        return "planner"
    if "AGENT DESIGNER" in s and "ONE specialised agent per sub-task" in s:
        return "factory_batch"
    if "AGENT DESIGNER" in s:
        return "factory"
    if "PLAN OBSERVER" in s:
        return "plan_review"
    if "REVIEWER" in s:
        return "critic"
    return "agent"


def scripted(
    *,
    plan: dict | str | None = None,
    spec: dict | str | None = None,
    agent: Callable[[list[Message]], str] | str = "answer",
    critic: Callable[[list[Message]], str] | str | None = None,
    batch: dict | str | None = None,
) -> MockLLM:
    """Costruisce un MockLLM che risponde in base al ruolo rilevato dal system prompt."""

    def resolve(x, msgs):
        return x(msgs) if callable(x) else x

    def handler(msgs: list[Message]) -> str:
        r = role_of(msgs)
        if r == "planner":
            p = plan if plan is not None else PLAN_2
            return p if isinstance(p, str) else json.dumps(p)
        if r == "factory_batch":
            if batch is not None:
                return batch if isinstance(batch, str) else json.dumps(batch)
            ids = re.findall(r"- id=(\w+)", msgs[1].content)
            base = spec if isinstance(spec, dict) else SPEC
            return json.dumps({"agents": [{**base, "node_id": i, "name": f"agent_{i}"} for i in ids]})
        if r == "factory":
            s = spec if spec is not None else SPEC
            return s if isinstance(s, str) else json.dumps(s)
        if r == "plan_review":
            return '{"ok": true}'
        if r == "critic":
            c = resolve(critic, msgs) if critic is not None else '{"verdict": "accept", "score": 9, "feedback": ""}'
            return c if isinstance(c, str) else json.dumps(c)
        return resolve(agent, msgs)

    return MockLLM(handler)
