"""Generazione del report Markdown/CSV a partire da `records.jsonl`."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .stats import compare, summarize


def load_records(out_dir: Path) -> list[dict[str, Any]]:
    path = out_dir / "records.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"nessun records.jsonl in {out_dir}")
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def build_report(records: list[dict[str, Any]], reference: str = "dynamic") -> str:
    if not records:
        return "# Report\n\nNessun record.\n"
    solvers = sorted({r["solver"] for r in records})
    benches = sorted({r["benchmark"] for r in records})
    summaries = summarize(records)
    lines = ["# Report sperimentale", "", f"- Record: **{len(records)}**  |  Sistemi: {', '.join(solvers)}",
             f"- Benchmark: {', '.join(benches)}", ""]

    for bench in benches + (["ALL"] if len(benches) > 1 else []):
        lines += [f"## {'Tutti i benchmark (aggregato)' if bench == 'ALL' else bench}", "",
                  "| Sistema | n | Accuratezza | IC 95% (Wilson) | Chiamate LLM | Token medi | Tempo medio (s) | Fallimenti |",
                  "|---|---:|---:|---|---:|---:|---:|---:|"]
        for s in [s for s in summaries if s.benchmark == bench]:
            lines.append(
                f"| {s.solver} | {s.n} | **{_pct(s.acc)}** ({s.correct}/{s.n}) | "
                f"[{_pct(s.ci_low)}, {_pct(s.ci_high)}] | {s.mean_calls:.1f} | {s.mean_tokens:.0f} | "
                f"{s.mean_time:.1f} | {s.failures} |"
            )
        lines.append("")

    if reference in solvers and len(solvers) > 1:
        lines += [f"## Confronti appaiati: `{reference}` vs. gli altri sistemi", "",
                  "Differenza = acc(reference) - acc(altro). IC: bootstrap appaiato 95%. "
                  "p: McNemar esatto bilaterale (nessuna correzione per confronti multipli: riportare con cautela).", "",
                  "| Benchmark | Contro | n | Solo ref. corretto | Solo altro corretto | Diff. | IC 95% | p |",
                  "|---|---|---:|---:|---:|---:|---|---:|"]
        for bench in benches + (["ALL"] if len(benches) > 1 else []):
            for other in solvers:
                if other == reference:
                    continue
                c = compare(records, reference, other, bench)
                if c:
                    lines.append(
                        f"| {bench} | {other} | {c.n} | {c.only_a} | {c.only_b} | {100 * c.diff:+.1f} pp | "
                        f"[{100 * c.ci_low:+.1f}, {100 * c.ci_high:+.1f}] | {c.p_value:.3f} |"
                    )
        lines.append("")

    dyn = [r for r in records if r["solver"].startswith("dynamic") and r.get("n_nodes")]
    if dyn:
        lines += ["## Statistiche del sistema dinamico", "", "| Sistema | Nodi medi | Replan medi | Run con replan |", "|---|---:|---:|---:|"]
        for s in sorted({r["solver"] for r in dyn}):
            rs = [r for r in dyn if r["solver"] == s]
            lines.append(
                f"| {s} | {sum(r['n_nodes'] for r in rs) / len(rs):.2f} | "
                f"{sum(r['replans'] for r in rs) / len(rs):.2f} | {sum(1 for r in rs if r['replans'])}/{len(rs)} |"
            )
        lines.append("")
    return "\n".join(lines)


def write_report(out_dir: Path, reference: str = "dynamic") -> Path:
    records = load_records(out_dir)
    path = out_dir / "REPORT.md"
    path.write_text(build_report(records, reference), encoding="utf-8")
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["benchmark", "solver", "n", "correct", "accuracy", "ci_low", "ci_high",
                    "mean_calls", "mean_tokens", "mean_time_s", "failures"])
        for s in summarize(records):
            w.writerow([s.benchmark, s.solver, s.n, s.correct, f"{s.acc:.4f}", f"{s.ci_low:.4f}", f"{s.ci_high:.4f}",
                        f"{s.mean_calls:.2f}", f"{s.mean_tokens:.1f}", f"{s.mean_time:.2f}", s.failures])
    return path
