"""Tipi base e interfaccia astratta del layer LLM."""

from __future__ import annotations

import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Message:
    role: str  # "system" | "user" | "assistant"
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


def system(content: str) -> Message:
    return Message("system", content)


def user(content: str) -> Message:
    return Message("user", content)


def assistant(content: str) -> Message:
    return Message("assistant", content)


@dataclass
class Usage:
    """Consumo cumulativo di risorse LLM."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency: float = 0.0  # somma dei tempi di chiamata (non wall-clock se parallelo)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add(self, other: "Usage") -> None:
        self.calls += other.calls
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.latency += other.latency

    def to_dict(self) -> dict[str, float | int]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "llm_latency": round(self.latency, 3),
        }


@dataclass
class LLMResponse:
    text: str
    usage: Usage = field(default_factory=lambda: Usage(calls=1))
    finish_reason: str | None = None


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Rimuove i blocchi di ragionamento `<think>...</think>` emessi da alcuni modelli."""
    text = _THINK_RE.sub("", text)
    if "</think>" in text.lower():  # tag di apertura perso dal chat template
        text = re.split(r"</think>", text, flags=re.IGNORECASE)[-1]
    return text.strip()


class LLMClient(ABC):
    """Interfaccia minima: una chiamata di chat completion."""

    @abstractmethod
    async def complete(
        self,
        messages: list[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop: list[str] | None = None,
        tag: str = "",
    ) -> LLMResponse:
        """Esegue la chiamata. `tag` e' solo un'etichetta per tracing/metriche."""

    async def aclose(self) -> None:  # pragma: no cover - default no-op
        return None


class BudgetExceeded(RuntimeError):
    """Sollevata quando un budget (chiamate / token / tempo) e' esaurito."""


@dataclass
class Budget:
    """Limiti rigidi di esecuzione per una singola run (evita loop e costi fuori controllo)."""

    max_calls: int = 80
    max_total_tokens: int = 250_000
    max_seconds: float = 900.0


@dataclass
class CallRecord:
    tag: str
    usage: Usage
    seconds: float


class MeteredClient(LLMClient):
    """Wrapper che misura il consumo e applica un `Budget`.

    Ogni run (problema x solver) usa la propria istanza: cosi' `usage` e' per-problema
    e il budget e' un guard-rail contro loop e error cascade.
    """

    def __init__(self, inner: LLMClient, budget: Budget | None = None) -> None:
        self.inner = inner
        self.budget = budget or Budget()
        self.usage = Usage()
        self.records: list[CallRecord] = []
        self._start = time.monotonic()

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self._start

    def check_budget(self) -> None:
        b = self.budget
        if self.usage.calls >= b.max_calls:
            raise BudgetExceeded(f"max_calls={b.max_calls} raggiunto")
        if self.usage.total_tokens >= b.max_total_tokens:
            raise BudgetExceeded(f"max_total_tokens={b.max_total_tokens} raggiunto")
        if self.elapsed >= b.max_seconds:
            raise BudgetExceeded(f"max_seconds={b.max_seconds} raggiunto")

    async def complete(
        self,
        messages: list[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop: list[str] | None = None,
        tag: str = "",
    ) -> LLMResponse:
        self.check_budget()
        t0 = time.monotonic()
        resp = await self.inner.complete(
            messages, temperature=temperature, max_tokens=max_tokens, stop=stop, tag=tag
        )
        dt = time.monotonic() - t0
        resp.usage.latency = dt
        self.usage.add(resp.usage)
        self.records.append(CallRecord(tag=tag, usage=resp.usage, seconds=dt))
        return resp

    async def aclose(self) -> None:
        # Il client interno e' condiviso tra le run: non lo chiudiamo qui.
        return None
