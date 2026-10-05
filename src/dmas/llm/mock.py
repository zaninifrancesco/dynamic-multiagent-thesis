"""LLM finto e deterministico, per test e sviluppo offline."""

from __future__ import annotations

from collections.abc import Callable

from .base import LLMClient, LLMResponse, Message, Usage

Handler = Callable[[list[Message]], str]


class MockLLM(LLMClient):
    """Risponde tramite un handler `messages -> testo` oppure una lista di risposte in coda.

    I token sono stimati (~4 caratteri/token) cosi' budget e metriche si comportano
    in modo realistico nei test.
    """

    def __init__(self, handler: Handler | list[str] | None = None, default: str = "ok") -> None:
        self._queue: list[str] | None = list(handler) if isinstance(handler, list) else None
        self._handler: Handler | None = handler if callable(handler) else None
        self.default = default
        self.calls: list[tuple[str, list[Message]]] = []

    async def complete(
        self,
        messages: list[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop: list[str] | None = None,
        tag: str = "",
    ) -> LLMResponse:
        self.calls.append((tag, messages))
        if self._handler is not None:
            text = self._handler(messages)
        elif self._queue:
            text = self._queue.pop(0)
        else:
            text = self.default
        prompt_chars = sum(len(m.content) for m in messages)
        usage = Usage(calls=1, prompt_tokens=prompt_chars // 4 + 1, completion_tokens=len(text) // 4 + 1)
        return LLMResponse(text=text, usage=usage, finish_reason="stop")
