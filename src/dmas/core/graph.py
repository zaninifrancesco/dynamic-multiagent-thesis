"""Grafo diretto aciclico (DAG) di sotto-problemi con dipendenze formali."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


class GraphError(ValueError):
    """Il grafo prodotto dal decompositore non e' valido (cicli, riferimenti, troppi nodi...)."""


@dataclass
class TaskNode:
    id: str
    title: str
    description: str
    depends_on: list[str] = field(default_factory=list)
    role_hint: str = ""  # ruolo suggerito dal decompositore (es. "coder", "verifier")
    expected_output: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "depends_on": list(self.depends_on),
            "role_hint": self.role_hint,
            "expected_output": self.expected_output,
        }


def _slug(raw: Any, fallback: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", str(raw or "")).strip("_").lower()
    return s or fallback


class TaskGraph:
    """DAG ordinato. L'ordine di inserimento e' stabile e usato come tie-break."""

    def __init__(self, nodes: list[TaskNode]) -> None:
        self.nodes: dict[str, TaskNode] = {}
        for n in nodes:
            if n.id in self.nodes:
                raise GraphError(f"id nodo duplicato: {n.id}")
            self.nodes[n.id] = n
        self.validate()

    # ------------------------------------------------------------------ costruzione
    @classmethod
    def single(cls, description: str, title: str = "Risolvi il task", role_hint: str = "solver") -> "TaskGraph":
        return cls([TaskNode(id="n1", title=title, description=description, role_hint=role_hint)])

    @classmethod
    def from_dict(cls, data: Any, *, max_nodes: int = 6) -> "TaskGraph":
        """Costruisce il grafo da JSON del decompositore, sanificando gli errori banali.

        Sanificazione (silenziosa): id normalizzati, dipendenze verso nodi inesistenti o
        verso se stessi rimosse. Errori strutturali (cicli, troppi nodi, vuoto) -> `GraphError`.
        """
        raw_nodes = data.get("nodes") if isinstance(data, dict) else data
        if not isinstance(raw_nodes, list) or not raw_nodes:
            raise GraphError("il JSON deve contenere una lista non vuota 'nodes'")
        if len(raw_nodes) > max_nodes:
            raise GraphError(f"troppi nodi ({len(raw_nodes)} > {max_nodes}): semplifica il piano")

        ids: list[str] = []
        for i, rn in enumerate(raw_nodes):
            if not isinstance(rn, dict):
                raise GraphError(f"nodo #{i} non e' un oggetto")
            nid = _slug(rn.get("id"), f"n{i + 1}")
            while nid in ids:
                nid += "_"
            ids.append(nid)

        id_map = {str(rn.get("id")): nid for rn, nid in zip(raw_nodes, ids)}
        id_map.update({nid: nid for nid in ids})

        nodes: list[TaskNode] = []
        for rn, nid in zip(raw_nodes, ids):
            desc = str(rn.get("description") or rn.get("title") or "").strip()
            if not desc:
                raise GraphError(f"il nodo {nid} non ha descrizione")
            deps_raw = rn.get("depends_on") or []
            if isinstance(deps_raw, (str, int)):
                deps_raw = [deps_raw]
            deps: list[str] = []
            for d in deps_raw:
                mapped = id_map.get(str(d)) or id_map.get(_slug(d, ""))
                if mapped and mapped != nid and mapped not in deps:
                    deps.append(mapped)
            nodes.append(
                TaskNode(
                    id=nid,
                    title=str(rn.get("title") or nid).strip()[:120],
                    description=desc,
                    depends_on=deps,
                    role_hint=str(rn.get("role_hint") or rn.get("role") or "").strip()[:60],
                    expected_output=str(rn.get("expected_output") or "").strip()[:300],
                )
            )
        return cls(nodes)

    # ------------------------------------------------------------------ validazione
    def validate(self) -> None:
        for n in self.nodes.values():
            for d in n.depends_on:
                if d not in self.nodes:
                    raise GraphError(f"{n.id} dipende da un nodo inesistente: {d}")
        self.levels()  # solleva GraphError se ciclico

    def levels(self) -> list[list[str]]:
        """Ordinamento topologico a livelli (Kahn): i nodi di un livello sono indipendenti."""
        remaining = {nid: set(n.depends_on) for nid, n in self.nodes.items()}
        done: set[str] = set()
        out: list[list[str]] = []
        while remaining:
            ready = [nid for nid, deps in remaining.items() if deps <= done]
            if not ready:
                raise GraphError(f"ciclo di dipendenze tra: {sorted(remaining)}")
            out.append(ready)
            done.update(ready)
            for nid in ready:
                del remaining[nid]
        return out

    # ------------------------------------------------------------------ interrogazione
    def topological_order(self) -> list[str]:
        return [nid for level in self.levels() for nid in level]

    def sinks(self) -> list[str]:
        """Nodi da cui nessun altro dipende: producono la risposta finale."""
        depended = {d for n in self.nodes.values() for d in n.depends_on}
        return [nid for nid in self.nodes if nid not in depended]

    def descendants(self, nid: str) -> set[str]:
        out: set[str] = set()
        frontier = [nid]
        while frontier:
            cur = frontier.pop()
            for other in self.nodes.values():
                if cur in other.depends_on and other.id not in out:
                    out.add(other.id)
                    frontier.append(other.id)
        return out

    def __len__(self) -> int:
        return len(self.nodes)

    def to_dict(self) -> dict[str, Any]:
        return {"nodes": [n.to_dict() for n in self.nodes.values()]}
