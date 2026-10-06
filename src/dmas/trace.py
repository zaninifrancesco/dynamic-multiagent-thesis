"""Tracing strutturato di una run: ogni decisione del runtime e' un evento serializzabile."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Trace:
    events: list[dict[str, Any]] = field(default_factory=list)
    _t0: float = field(default_factory=time.monotonic, repr=False)

    def emit(self, kind: str, **data: Any) -> None:
        self.events.append({"t": round(time.monotonic() - self._t0, 3), "kind": kind, **data})

    def of_kind(self, kind: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["kind"] == kind]

    def to_list(self) -> list[dict[str, Any]]:
        return list(self.events)
