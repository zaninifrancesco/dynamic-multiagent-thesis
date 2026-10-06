"""Statistica per il confronto A/B (solo libreria standard).

Poiche' tutti i sistemi risolvono GLI STESSI problemi, il confronto e' *appaiato*:
  - McNemar esatto sui soli problemi discordanti;
  - bootstrap appaiato per l'intervallo di confidenza della differenza di accuratezza;
  - intervallo di Wilson per l'accuratezza di ogni singolo sistema.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """p-value bilaterale esatto: b = solo A corretto, c = solo B corretto."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_bootstrap(diffs: Sequence[int], iters: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """(media, low, high) al 95% della differenza media; `diffs[i]` in {-1, 0, +1}."""
    n = len(diffs)
    if n == 0:
        return (0.0, 0.0, 0.0)
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return (sum(diffs) / n, means[int(0.025 * iters)], means[int(0.975 * iters) - 1])


@dataclass
class Summary:
    solver: str
    benchmark: str
    n: int
    correct: int
    acc: float
    ci_low: float
    ci_high: float
    mean_calls: float
    mean_tokens: float
    mean_time: float
    failures: int  # run con status failed / budget_exceeded


def summarize(records: list[dict[str, Any]]) -> list[Summary]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[(r["benchmark"], r["solver"])].append(r)
        groups[("ALL", r["solver"])].append(r)
    out: list[Summary] = []
    for (bench, solver), rs in sorted(groups.items(), key=lambda kv: (kv[0][0] == "ALL", kv[0])):
        n = len(rs)
        k = sum(1 for r in rs if r["correct"])
        lo, hi = wilson_interval(k, n)
        out.append(
            Summary(
                solver, bench, n, k, k / n, lo, hi,
                sum(r["calls"] for r in rs) / n,
                sum(r["total_tokens"] for r in rs) / n,
                sum(r["wall_time"] for r in rs) / n,
                sum(1 for r in rs if r["status"] in ("failed", "budget_exceeded")),
            )
        )
    return out


@dataclass
class Comparison:
    a: str
    b: str
    benchmark: str
    n: int
    only_a: int
    only_b: int
    diff: float  # acc(a) - acc(b)
    ci_low: float
    ci_high: float
    p_value: float


def compare(records: list[dict[str, Any]], a: str, b: str, benchmark: str = "ALL", seed: int = 0) -> Comparison | None:
    by: dict[str, dict[tuple[str, str], bool]] = {a: {}, b: {}}
    for r in records:
        if r["solver"] in by and (benchmark == "ALL" or r["benchmark"] == benchmark):
            by[r["solver"]][(r["benchmark"], r["problem_id"])] = bool(r["correct"])
    common = sorted(set(by[a]) & set(by[b]))
    if not common:
        return None
    diffs = [int(by[a][k]) - int(by[b][k]) for k in common]
    only_a, only_b = diffs.count(1), diffs.count(-1)
    mean, lo, hi = paired_bootstrap(diffs, seed=seed)
    return Comparison(a, b, benchmark, len(common), only_a, only_b, mean, lo, hi, mcnemar_exact(only_a, only_b))
