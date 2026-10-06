"""Parsing robusto dell'output degli LLM (JSON, blocchi di codice, tag, numeri).

I modelli piccoli sbagliano spesso il formato: tutte le funzioni qui sono tolleranti
e ritornano `None` invece di sollevare eccezioni.
"""

from __future__ import annotations

import json
import re
from typing import Any

_FENCE_RE = re.compile(r"```[ \t]*([\w+-]*)[ \t]*\n(.*?)```", re.DOTALL)
_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?")


def extract_json(text: str) -> Any | None:
    """Estrae il primo oggetto/array JSON valido da `text` (anche dentro ```json ... ```)."""
    text = text.strip()
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        pass
    for lang, body in _FENCE_RE.findall(text):
        if lang.lower() in ("json", ""):
            try:
                return json.loads(body.strip())
            except (json.JSONDecodeError, ValueError):
                continue
    # scansione per la prima struttura bilanciata { ... } o [ ... ]
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        while start != -1:
            end = _balanced_end(text, start, opener, closer)
            if end != -1:
                try:
                    return json.loads(text[start : end + 1])
                except (json.JSONDecodeError, ValueError):
                    pass
            start = text.find(opener, start + 1)
    return None


def _balanced_end(text: str, start: int, opener: str, closer: str) -> int:
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return i
    return -1


def extract_code(text: str, lang: str = "python") -> str | None:
    """Ritorna l'ULTIMO blocco di codice del linguaggio dato (o il piu' lungo senza lingua).

    Si preferisce l'ultimo blocco: i modelli spesso mostrano prima esempi/bozze e poi la
    versione finale.
    """
    blocks = _FENCE_RE.findall(text)
    if not blocks:
        return None
    accepted = {"python", "py", "python3"} if lang == "python" else {lang.lower()}
    typed = [body for label, body in blocks if label.lower() in accepted]
    if typed:
        return typed[-1].strip("\n")
    untyped = [body for label, body in blocks if not label]
    if untyped:
        return max(untyped, key=len).strip("\n")
    return None


def extract_tag(text: str, tag: str) -> str | None:
    """Contenuto dell'ultimo `<tag>...</tag>`; tollera il tag di chiusura mancante."""
    matches = re.findall(rf"<{tag}(?:\s[^>]*)?>(.*?)</{tag}>", text, re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[-1].strip()
    m = re.search(rf"<{tag}(?:\s[^>]*)?>(.*)$", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return None


def extract_number(text: str) -> float | None:
    """Estrae la risposta numerica finale: preferisce `#### N`, poi l'ultimo numero del testo."""
    m = re.search(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if m:
        return _to_float(m.group(1))
    m = re.search(r"\\boxed\{\s*\$?(-?[\d,]*\.?\d+)", text)
    if m:
        return _to_float(m.group(1))
    nums = _NUM_RE.findall(text)
    if nums:
        return _to_float(nums[-1])
    return None


def _to_float(raw: str) -> float | None:
    try:
        return float(raw.replace(",", "").rstrip("."))
    except ValueError:
        return None


def truncate(text: str, limit: int, marker: str = "\n...[troncato]...") -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - len(marker))] + marker
