"""Interfaccia a riga di comando: `dmas doctor | list | solve | bench | report`."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import httpx

from .bench import BENCHMARKS
from .config import LLMConfig
from .core.spec import TaskInput
from .llm import Budget, LLMClient, MockLLM, OpenAICompatClient, system, user
from .report import write_report
from .runner import ExperimentConfig, run_experiment
from .solvers import SOLVER_DOCS, make_solver


def _client(args: argparse.Namespace) -> LLMClient:
    if getattr(args, "mock", False):
        return MockLLM(default="(mock) nessuna risposta reale")
    return OpenAICompatClient(LLMConfig.from_env())


def _budget(args: argparse.Namespace) -> Budget:
    return Budget(max_calls=args.max_calls, max_total_tokens=args.max_tokens, max_seconds=args.max_seconds)


def _add_budget(p: argparse.ArgumentParser) -> None:
    p.add_argument("--max-calls", type=int, default=80, help="budget: chiamate LLM per problema (default 80)")
    p.add_argument("--max-tokens", type=int, default=250_000, help="budget: token totali per problema")
    p.add_argument("--max-seconds", type=float, default=900.0, help="budget: secondi per problema")


# ---------------------------------------------------------------------- comandi
async def cmd_doctor(args: argparse.Namespace) -> int:
    cfg = LLMConfig.from_env()
    print(f"endpoint : {cfg.base_url}\nmodello  : {cfg.model}\nextra    : {cfg.extra_body or '-'}")
    async with httpx.AsyncClient(timeout=15) as http:
        try:
            r = await http.get(f"{cfg.base_url}/models", headers={"Authorization": f"Bearer {cfg.api_key}"})
            print(f"GET /models -> HTTP {r.status_code}")
            if r.status_code == 200:
                ids = [m.get("id") for m in r.json().get("data", [])]
                print(f"modelli  : {ids}")
        except httpx.HTTPError as exc:
            print(f"ERRORE: endpoint non raggiungibile ({exc!r}).\n"
                  "Avvia il server (vedi docs/LOCAL_LLM.md) e controlla DMAS_BASE_URL in .env.")
            return 1
    client = OpenAICompatClient(cfg)
    try:
        t0 = time.monotonic()
        resp = await client.complete([system("Reply with one word."), user("Say: pong")], max_tokens=16, tag="doctor")
        print(f"chat completion OK in {time.monotonic() - t0:.1f}s -> {resp.text!r}  usage={resp.usage.to_dict()}")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"ERRORE nella chat completion: {exc}")
        return 1
    finally:
        await client.aclose()


async def cmd_list(args: argparse.Namespace) -> int:
    print("Benchmark:")
    for b in BENCHMARKS:
        print(f"  {b}")
    print("\nSolver:")
    for name, doc in SOLVER_DOCS.items():
        print(f"  {name:<24} {doc}")
    return 0


async def cmd_solve(args: argparse.Namespace) -> int:
    client = _client(args)
    try:
        solver = make_solver(args.solver, client, budget=_budget(args))
        task = TaskInput(text=args.task, answer_format=args.format or "", domain=args.domain)
        res = await solver.solve(task)
        if args.trace:
            for e in res.trace.to_list():
                print(json.dumps(e, ensure_ascii=False, default=str)[:600], file=sys.stderr)
        if res.extra.get("graph"):
            nodes = res.extra["graph"]["nodes"]
            print(f"[piano: {len(nodes)} nodi | replan: {res.extra.get('replans', 0)} | stato nodi: {res.extra.get('node_status')}]",
                  file=sys.stderr)
        print(res.answer)
        print(f"\n[{res.status} | {res.usage.calls} chiamate | {res.usage.total_tokens} token | {res.wall_time:.1f}s]",
              file=sys.stderr)
        return 0 if res.status in ("ok", "degraded") else 1
    finally:
        await client.aclose()


async def cmd_bench(args: argparse.Namespace) -> int:
    solvers = [s.strip() for s in args.solvers.split(",") if s.strip()]
    for s in solvers:
        if s not in SOLVER_DOCS:
            print(f"solver sconosciuto: {s}. Usa `dmas list`.")
            return 2
    benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    out = Path(args.out or f"results/run_{time.strftime('%Y%m%d_%H%M%S')}")
    cfg = ExperimentConfig(
        benchmarks=benches, solvers=solvers, out_dir=out, limit=args.limit, seed=args.seed,
        concurrency=args.concurrency, budget=_budget(args),
        meta={"llm": {k: v for k, v in vars(LLMConfig.from_env()).items() if k != "api_key"}, "mock": args.mock},
    )
    client = _client(args)
    try:
        print(f"output: {out}", flush=True)
        await run_experiment(client, cfg)
        path = write_report(out, reference=args.reference)
        print(f"\nreport: {path}\n")
        print(path.read_text(encoding="utf-8"))
        return 0
    finally:
        await client.aclose()


async def cmd_report(args: argparse.Namespace) -> int:
    path = write_report(Path(args.dir), reference=args.reference)
    print(path.read_text(encoding="utf-8"))
    return 0


# ---------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dmas", description="Dynamic Multi-Agent System - runtime e benchmark")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor", help="verifica la connessione all'LLM locale").set_defaults(fn=cmd_doctor)
    sub.add_parser("list", help="elenca benchmark e solver").set_defaults(fn=cmd_list)

    s = sub.add_parser("solve", help="risolve un singolo task")
    s.add_argument("task")
    s.add_argument("--solver", default="dynamic", choices=list(SOLVER_DOCS))
    s.add_argument("--domain", default="general", choices=["general", "code", "math"], help="determina i tool ammessi")
    s.add_argument("--format", default="", help="istruzioni sul formato della risposta finale")
    s.add_argument("--trace", action="store_true", help="stampa gli eventi del runtime su stderr")
    s.add_argument("--mock", action="store_true", help="usa un LLM finto (solo test del flusso)")
    _add_budget(s)
    s.set_defaults(fn=cmd_solve)

    b = sub.add_parser("bench", help="esperimento A/B su benchmark")
    b.add_argument("--benchmarks", default="builtin-code,builtin-math", help="lista separata da virgole")
    b.add_argument("--solvers", default="direct,cot,react,static_mas,dynamic")
    b.add_argument("--limit", type=int, default=None, help="problemi per benchmark (default: tutti)")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--concurrency", type=int, default=1, help="problemi in parallelo")
    b.add_argument("--out", default=None, help="cartella di output (riprende se esiste)")
    b.add_argument("--reference", default="dynamic", help="sistema di riferimento nei confronti appaiati")
    b.add_argument("--mock", action="store_true")
    _add_budget(b)
    b.set_defaults(fn=cmd_bench)

    r = sub.add_parser("report", help="rigenera il report da records.jsonl")
    r.add_argument("dir")
    r.add_argument("--reference", default="dynamic")
    r.set_defaults(fn=cmd_report)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        sys.exit(asyncio.run(args.fn(args)))
    except KeyboardInterrupt:
        print("\ninterrotto (i risultati parziali sono in records.jsonl; rilancia lo stesso comando per riprendere)")
        sys.exit(130)


if __name__ == "__main__":
    main()
