"""Configurazione del runtime, letta da variabili d'ambiente / file `.env`."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def load_dotenv(path: str | os.PathLike[str] | None = None) -> dict[str, str]:
    """Carica un file `.env` minimale (KEY=VALUE) in `os.environ`.

    Non sovrascrive variabili gia' presenti nell'ambiente. Ritorna le coppie caricate.
    """
    candidates = [Path(path)] if path else [Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"]
    loaded: dict[str, str] = {}
    for candidate in candidates:
        if not candidate.is_file():
            continue
        for raw in candidate.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                value = value[1:-1]
            if key and key not in os.environ:
                os.environ[key] = value
                loaded[key] = value
        break
    return loaded


@dataclass(frozen=True)
class LLMConfig:
    """Parametri di connessione a un endpoint OpenAI-compatibile (es. Unsloth Studio)."""

    base_url: str = "http://127.0.0.1:8888/v1"
    api_key: str = "unsloth"
    model: str = "default"
    temperature: float = 0.2
    max_tokens: int = 2048
    timeout: float = 600.0
    max_concurrency: int = 2
    max_retries: int = 3
    extra_body: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "LLMConfig":
        load_dotenv()
        env = os.environ
        extra_raw = env.get("DMAS_EXTRA_BODY", "").strip()
        try:
            extra = json.loads(extra_raw) if extra_raw else {}
        except json.JSONDecodeError as exc:
            raise ValueError(f"DMAS_EXTRA_BODY non e' JSON valido: {exc}") from exc
        if not isinstance(extra, dict):
            raise ValueError("DMAS_EXTRA_BODY deve essere un oggetto JSON")
        d = cls()
        return cls(
            base_url=env.get("DMAS_BASE_URL", d.base_url).rstrip("/"),
            api_key=env.get("DMAS_API_KEY", d.api_key),
            model=env.get("DMAS_MODEL", d.model),
            temperature=float(env.get("DMAS_TEMPERATURE", d.temperature)),
            max_tokens=int(env.get("DMAS_MAX_TOKENS", d.max_tokens)),
            timeout=float(env.get("DMAS_TIMEOUT", d.timeout)),
            max_concurrency=int(env.get("DMAS_MAX_CONCURRENCY", d.max_concurrency)),
            max_retries=int(env.get("DMAS_MAX_RETRIES", d.max_retries)),
            extra_body=extra,
        )
