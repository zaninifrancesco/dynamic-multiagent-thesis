"""Runtime di un singolo agente: esegue un nodo del DAG secondo la sua `AgentSpec`.

Strategie:
  - direct  : una sola chiamata, risposta diretta.
  - cot     : chain-of-thought, una chiamata.
  - reflect : bozza -> auto-critica -> revisione (self-refinement, come in AutoAgents).
  - react   : loop ragionamento/azione con tool (`<tool name=..>`) fino a `<final>`.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

from .core.graph import TaskNode
from .core.spec import AgentSpec, TaskInput
from .llm.base import LLMClient, Message, assistant, system, user
from .parsing import extract_tag, truncate
from .tools.registry import ToolRegistry
from .trace import Trace

TOOL_PROTOCOL = """\
You can use tools. To call one, write EXACTLY:
<tool name="TOOL_NAME">
INPUT
</tool>
and then STOP: the system replies with <observation>...</observation>. Never write an observation yourself.
You may call at most one tool per message. When you are done, write your final result as:
<final>
YOUR FINAL RESULT
</final>

Available tools:
{tools}"""

_TOOL_RE = re.compile(r"<tool\s+name\s*=\s*[\"']?([\w\-]+)[\"']?\s*>(.*?)(?:</tool>|$)", re.DOTALL | re.IGNORECASE)


@dataclass
class Step:
    kind: str  # "llm" | "tool"
    content: str
    tool: str | None = None
    ok: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "tool": self.tool, "ok": self.ok, "content": truncate(self.content, 1500)}


@dataclass
class NodeResult:
    node_id: str
    output: str
    spec: AgentSpec
    steps: list[Step] = field(default_factory=list)
    ok: bool = True
    error: str | None = None


def build_user_prompt(
    task: TaskInput,
    node: TaskNode,
    inputs: dict[str, str],
    *,
    is_final: bool,
    feedback: str | None,
    single_node: bool,
    previous_output: str | None = None,
) -> str:
    parts: list[str] = []
    if single_node:
        parts.append(f"# Task\n{task.text}")
    else:
        parts.append(f"# Overall task (context)\n{task.text}")
        parts.append(f"# Your sub-task: {node.title}\n{node.description}")
        if node.expected_output:
            parts.append(f"Expected output of this sub-task: {node.expected_output}")
    if inputs:
        ctx = "\n\n".join(f"## Result of '{nid}'\n{out}" for nid, out in inputs.items())
        parts.append(f"# Results from previous sub-tasks\n{ctx}")
    if is_final and task.answer_format:
        parts.append(f"# Required answer format\n{task.answer_format}")
    elif not is_final:
        parts.append("Report only what is needed by the following steps; be concise and precise.")
    if feedback:
        prev = f"\n\nYour previous output was:\n{truncate(previous_output, 2500)}" if previous_output else ""
        parts.append(
            "# Reviewer feedback on your previous attempt\n"
            f"{feedback}{prev}\n\nFix the problems above and produce an improved result."
        )
    return "\n\n".join(parts)


class Agent:
    def __init__(self, spec: AgentSpec, llm: LLMClient, registry: ToolRegistry, trace: Trace | None = None) -> None:
        self.spec = spec
        self.llm = llm
        self.registry = registry
        self.trace = trace or Trace()

    async def run(
        self,
        task: TaskInput,
        node: TaskNode,
        inputs: dict[str, str],
        *,
        is_final: bool = False,
        single_node: bool = False,
        feedback: str | None = None,
        previous_output: str | None = None,
    ) -> NodeResult:
        spec = self.spec
        prompt = build_user_prompt(
            task, node, inputs, is_final=is_final, feedback=feedback, single_node=single_node,
            previous_output=previous_output,
        )
        tools = [t for t in spec.tools if self.registry.get(t)]
        strategy = spec.strategy
        if strategy == "react" and not tools:
            strategy = "cot"  # senza tool il loop non ha senso

        sys_prompt = spec.system_prompt
        if strategy == "cot" or strategy == "reflect":
            sys_prompt += "\n\nThink step by step before giving your result."
        elif strategy == "direct":
            sys_prompt += "\n\nAnswer directly and concisely."
        if tools:
            sys_prompt += "\n\n" + TOOL_PROTOCOL.format(tools=self.registry.describe(tools))

        try:
            if tools:
                result = await self._react(sys_prompt, prompt, tools, node)
            else:
                result = await self._plain(sys_prompt, prompt, node, reflect=(strategy == "reflect"))
        except Exception as exc:  # BudgetExceeded e LLMError risalgono all'orchestratore
            self.trace.emit("agent_error", node=node.id, error=repr(exc))
            raise
        return result

    # ------------------------------------------------------------------ strategie
    async def _plain(self, sys_prompt: str, prompt: str, node: TaskNode, *, reflect: bool) -> NodeResult:
        spec = self.spec
        msgs: list[Message] = [system(sys_prompt), user(prompt)]
        resp = await self.llm.complete(msgs, temperature=spec.temperature, tag=f"agent:{spec.name}")
        steps = [Step("llm", resp.text)]
        out = resp.text
        if reflect:
            msgs += [
                assistant(out),
                user(
                    "Review your answer above critically: look for mistakes, missing cases, wrong arithmetic "
                    "or violations of the required format. If you find problems, write the corrected COMPLETE "
                    "result; if it is already correct, repeat it unchanged. Output only the final result."
                ),
            ]
            r2 = await self.llm.complete(msgs, temperature=spec.temperature, tag=f"agent:{spec.name}:reflect")
            steps.append(Step("llm", r2.text))
            out = r2.text
        return NodeResult(node.id, out.strip(), spec, steps)

    async def _react(self, sys_prompt: str, prompt: str, tools: list[str], node: TaskNode) -> NodeResult:
        spec = self.spec
        msgs: list[Message] = [system(sys_prompt), user(prompt)]
        steps: list[Step] = []
        seen_calls: dict[str, int] = {}
        forced = False
        for _ in range(spec.max_steps + 1):
            resp = await self.llm.complete(
                msgs, temperature=spec.temperature, stop=["<observation>"], tag=f"agent:{spec.name}"
            )
            text = resp.text
            steps.append(Step("llm", text))
            call = _TOOL_RE.search(text)
            final_pos = text.lower().find("<final")
            wants_tool = call is not None and (final_pos == -1 or call.start() < final_pos) and not forced

            if not wants_tool:
                final = extract_tag(text, "final")
                return NodeResult(node.id, (final if final is not None else text).strip(), spec, steps)

            name, tool_input = call.group(1), call.group(2).strip()
            tool = self.registry.get(name) if name in tools else None
            if tool is None:
                obs, ok = f"Tool '{name}' is not available. Available tools: {', '.join(tools)}.", False
            else:
                key = hashlib.sha1(f"{name}\n{tool_input}".encode()).hexdigest()
                seen_calls[key] = seen_calls.get(key, 0) + 1
                if seen_calls[key] > 1:
                    obs, ok = (
                        "You already ran this exact call. Do not repeat it: change approach "
                        "or give your <final> result now.",
                        False,
                    )
                    if seen_calls[key] > 2:
                        forced = True
                else:
                    res = await tool.run(tool_input)
                    obs, ok = res.output, res.ok
            steps.append(Step("tool", f"{tool_input}\n--> {obs}", tool=name, ok=ok))
            self.trace.emit("tool_call", node=node.id, tool=name, ok=ok)
            call_text = text[: call.end()] if call.group(0).lower().endswith("</tool>") else text
            if len([s for s in steps if s.kind == "tool"]) >= spec.max_steps:
                forced = True
            obs_msg = f"<observation>\n{truncate(obs, 3000)}\n</observation>"
            if forced:  # stesso messaggio: alcuni chat template richiedono ruoli alternati
                obs_msg += "\nNo more tool calls allowed. Write your <final> result now."
            msgs += [assistant(call_text), user(obs_msg)]
        return NodeResult(node.id, steps[-1].content.strip(), spec, steps, ok=False, error="max_steps esaurito")
