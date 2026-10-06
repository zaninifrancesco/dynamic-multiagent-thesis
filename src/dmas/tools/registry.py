"""Tool a disposizione degli agenti e registro con policy di minimo privilegio."""

from __future__ import annotations

import ast
import math
import operator
from abc import ABC, abstractmethod
from dataclasses import dataclass

from .sandbox import run_python


@dataclass
class ToolResult:
    ok: bool
    output: str


class Tool(ABC):
    name: str = ""
    description: str = ""

    @abstractmethod
    async def run(self, tool_input: str) -> ToolResult: ...


class PythonExecTool(Tool):
    name = "python_exec"
    description = (
        "Esegue codice Python e restituisce stdout/stderr. Usa print() per vedere i risultati. "
        "Nessuna rete, nessuno stato persistente tra chiamate."
    )

    def __init__(self, timeout: float = 10.0) -> None:
        self.timeout = timeout

    async def run(self, tool_input: str) -> ToolResult:
        res = await run_python(tool_input, timeout=self.timeout)
        return ToolResult(ok=res.ok, output=res.render())


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round, "min": min, "max": max, "floor": math.floor, "ceil": math.ceil}


def safe_eval(expr: str) -> float | int:
    """Valuta un'espressione aritmetica via AST (niente eval())."""

    def ev(node: ast.AST) -> float | int:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("esponente troppo grande")
            return _BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError(f"espressione non consentita: {ast.dump(node)[:60]}")

    return ev(ast.parse(expr.strip(), mode="eval"))


class CalculatorTool(Tool):
    name = "calculator"
    description = "Valuta un'espressione aritmetica (+ - * / // % **, sqrt, abs, round, min, max, floor, ceil)."

    async def run(self, tool_input: str) -> ToolResult:
        try:
            value = safe_eval(tool_input)
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, TypeError) as exc:
            return ToolResult(False, f"errore: {exc}")
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        return ToolResult(True, str(value))


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for t in tools if tools is not None else default_tools():
            self.register(t)

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return sorted(self._tools)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def describe(self, names: list[str]) -> str:
        return "\n".join(f"- {n}: {self._tools[n].description}" for n in names if n in self._tools)


def default_tools() -> list[Tool]:
    return [PythonExecTool(), CalculatorTool()]


@dataclass
class ToolPolicy:
    """Policy di minimo privilegio: quali tool il runtime puo' concedere, per dominio.

    Il decompositore/fabbrica puo' solo *richiedere* tool; la policy decide cosa viene
    davvero concesso. In questo modo un LLM compromesso o confuso non puo' auto-assegnarsi
    capacita' fuori dal dominio del task.
    """

    by_domain: dict[str, set[str]]
    max_tools_per_agent: int = 2

    @classmethod
    def default(cls) -> "ToolPolicy":
        return cls(
            by_domain={
                "code": {"python_exec"},
                "math": {"calculator", "python_exec"},
                "general": {"calculator"},
            }
        )

    def allowed(self, domain: str) -> set[str]:
        return self.by_domain.get(domain, self.by_domain.get("general", set()))

    def filter(self, requested: list[str], domain: str, registry: ToolRegistry) -> tuple[list[str], list[str]]:
        """Ritorna (concessi, negati)."""
        allowed = self.allowed(domain)
        granted: list[str] = []
        denied: list[str] = []
        for name in requested:
            if name in granted or name in denied:
                continue
            if name in allowed and registry.get(name) is not None and len(granted) < self.max_tools_per_agent:
                granted.append(name)
            else:
                denied.append(name)
        return granted, denied
