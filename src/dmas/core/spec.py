"""Specifica di un agente generato dinamicamente e tipi di contesto condivisi."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

STRATEGIES = ("direct", "cot", "reflect", "react")


@dataclass
class AgentSpec:
    """Profilo di un agente: ruolo, prompt, strategia di ragionamento e tool concessi.

    I `tools` sono quelli EFFETTIVAMENTE concessi dopo il filtro di minimo privilegio;
    quelli richiesti ma negati restano in `denied_tools` per ispezione/analisi.
    """

    name: str
    role: str
    system_prompt: str
    strategy: str = "cot"
    tools: list[str] = field(default_factory=list)
    temperature: float = 0.2
    max_steps: int = 4
    origin: str = "generated"  # "generated" | "template" | "respawned"
    denied_tools: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "system_prompt": self.system_prompt,
            "strategy": self.strategy,
            "tools": list(self.tools),
            "denied_tools": list(self.denied_tools),
            "temperature": self.temperature,
            "max_steps": self.max_steps,
            "origin": self.origin,
        }


@dataclass
class TaskInput:
    """Un task da risolvere, indipendente dal benchmark."""

    text: str
    answer_format: str = ""  # istruzioni sul formato della risposta finale
    domain: str = "general"  # "code" | "math" | "general": determina i tool ammessi
