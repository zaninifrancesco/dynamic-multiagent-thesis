"""Client per endpoint OpenAI-compatibili (Unsloth Studio, llama-server, vLLM, OpenAI...)."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from ..config import LLMConfig
from .base import LLMClient, LLMResponse, Message, Usage, strip_thinking


class LLMError(RuntimeError):
    pass


class OpenAICompatClient(LLMClient):
    """POST `{base_url}/chat/completions` con retry/backoff e limite di concorrenza."""

    def __init__(self, config: LLMConfig | None = None, *, http: httpx.AsyncClient | None = None) -> None:
        self.config = config or LLMConfig.from_env()
        self._http = http or httpx.AsyncClient(timeout=self.config.timeout)
        self._sem = asyncio.Semaphore(self.config.max_concurrency)

    async def complete(
        self,
        messages: list[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop: list[str] | None = None,
        tag: str = "",
    ) -> LLMResponse:
        cfg = self.config
        body: dict[str, Any] = {
            "model": cfg.model,
            "messages": [m.to_dict() for m in messages],
            "temperature": cfg.temperature if temperature is None else temperature,
            "max_tokens": cfg.max_tokens if max_tokens is None else max_tokens,
            "stream": False,
        }
        if stop:
            body["stop"] = stop
        body.update(cfg.extra_body)
        headers = {"Authorization": f"Bearer {cfg.api_key}", "Content-Type": "application/json"}
        url = f"{cfg.base_url}/chat/completions"

        last_exc: Exception | None = None
        for attempt in range(cfg.max_retries + 1):
            try:
                async with self._sem:
                    r = await self._http.post(url, json=body, headers=headers)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise LLMError(f"HTTP {r.status_code}: {r.text[:200]}")
                if r.status_code >= 400:
                    # errore non recuperabile (auth, richiesta malformata...)
                    raise _Fatal(f"HTTP {r.status_code}: {r.text[:500]}")
                return self._parse(r.json())
            except _Fatal as exc:
                raise LLMError(str(exc)) from exc
            except (httpx.TransportError, LLMError, ValueError, KeyError) as exc:
                last_exc = exc
                if attempt < cfg.max_retries:
                    await asyncio.sleep(min(2.0 * 2**attempt, 20.0))
        raise LLMError(f"chiamata LLM fallita dopo {cfg.max_retries + 1} tentativi: {last_exc!r}")

    @staticmethod
    def _parse(data: dict[str, Any]) -> LLMResponse:
        choice = data["choices"][0]
        text = choice["message"].get("content") or ""
        u = data.get("usage") or {}
        usage = Usage(
            calls=1,
            prompt_tokens=int(u.get("prompt_tokens", 0)),
            completion_tokens=int(u.get("completion_tokens", 0)),
        )
        return LLMResponse(text=strip_thinking(text), usage=usage, finish_reason=choice.get("finish_reason"))

    async def aclose(self) -> None:
        await self._http.aclose()


class _Fatal(Exception):
    pass
