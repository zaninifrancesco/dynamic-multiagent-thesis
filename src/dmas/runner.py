"""Esecuzione degli esperimenti A/B: solver x problemi, con ripresa e tracce complete."""

from __future__ import annotations

import asyncio
import json
import platform
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import __version__
from .bench import get_benchmark
from .bench.base import Problem
from .llm.base import Budget, LLMClient
from .parsing import truncate
from .solvers import make_solver
from .tools.registry import ToolRegistry


@dataclass
class ExperimentConfig:
    benchmarks: list[str]
    solvers: list[str]
    out_dir: Path
    limit: int | None = None  # per benchmark
    seed: int = 0
    concurrency: int = 1  # problemi risolti in parallelo (il limite HTTP resta in DMAS_MAX_CONCURRENCY)
    budget: Budget = field(default_factory=Budget)
    meta: dict[str, Any] = field(default_factory=dict)


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def _done_keys(path: Path) -> set[tuple[str, str, str]]:
    if not path.is_file():
        return set()
    keys = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            keys.add((r["solver"], r["benchmark"], r["problem_id"]))
    return keys


def _log(msg: str) -> None:
    print(msg, flush=True)


async def run_experiment(
    llm: LLMClient, cfg: ExperimentConfig, log: Callable[[str], None] = _log
) -> list[dict[str, Any]]:
    out = cfg.out_dir
    (out / "traces").mkdir(parents=True, exist_ok=True)
    records_path = out / "records.jsonl"
    (out / "config.json").write_text(
        json.dumps(
            {
                "dmas_version": __version__,
                "python": platform.python_version(),
                "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                "benchmarks": cfg.benchmarks,
                "solvers": cfg.solvers,
                "limit": cfg.limit,
                "seed": cfg.seed,
                "budget": vars(cfg.budget),
                **cfg.meta,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    registry = ToolRegistry()
    jobs: list[tuple[str, Problem, Any]] = []
    benches = {b: get_benchmark(b) for b in cfg.benchmarks}
    for bname, bench in benches.items():
        for p in bench.load(cfg.limit, cfg.seed):
            for s in cfg.solvers:
                jobs.append((s, p, bench))
    done = _done_keys(records_path)
    todo = [j for j in jobs if (j[0], j[1].benchmark, j[1].id) not in done]
    log(f"{len(jobs)} job totali, {len(jobs) - len(todo)} gia' completati, {len(todo)} da eseguire")

    sem = asyncio.Semaphore(max(1, cfg.concurrency))
    lock = asyncio.Lock()
    counter = {"n": 0}

    async def one(sname: str, problem: Problem, bench: Any) -> None:
        async with sem:
            solver = make_solver(sname, llm, registry, cfg.budget)
            task = problem.to_task()
            res = await solver.solve(task)
            try:
                ev = await bench.evaluate(problem, res.answer)
            except Exception as exc:  # noqa: BLE001 - un valutatore rotto non deve far perdere l'intero esperimento
                from .bench.base import EvalResult

                ev = EvalResult(False, f"eval_error: {exc!r}"[:200])
            rec = {
                "solver": sname,
                "benchmark": problem.benchmark,
                "problem_id": problem.id,
                "correct": ev.correct,
                "detail": ev.detail,
                "status": res.status,
                "calls": res.usage.calls,
                "prompt_tokens": res.usage.prompt_tokens,
                "completion_tokens": res.usage.completion_tokens,
                "total_tokens": res.usage.total_tokens,
                "wall_time": round(res.wall_time, 2),
                "n_nodes": res.extra.get("n_nodes", 0),
                "replans": res.extra.get("replans", 0),
                "error": res.error,
                "answer": truncate(res.answer, 4000),
            }
            tdir = out / "traces" / _safe(sname)
            tdir.mkdir(parents=True, exist_ok=True)
            (tdir / f"{_safe(problem.id)}.json").write_text(
                json.dumps({"record": rec, "prompt": problem.prompt, "extra": res.extra, "events": res.trace.to_list()},
                           indent=1, default=str),
                encoding="utf-8",
            )
            async with lock:
                with records_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                counter["n"] += 1
                mark = "OK " if ev.correct else "NO "
                log(f"[{counter['n']}/{len(todo)}] {mark} {sname:<22} {problem.id:<14} "
                    f"calls={rec['calls']:<3} tok={rec['total_tokens']:<6} {rec['wall_time']}s {ev.detail[:60]}")

    await asyncio.gather(*(one(*j) for j in todo))
    return [json.loads(l) for l in records_path.read_text(encoding="utf-8").splitlines() if l.strip()]
