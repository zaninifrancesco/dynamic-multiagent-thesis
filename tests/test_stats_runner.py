import asyncio
import json

from helpers import role_of

from dmas.llm import MockLLM
from dmas.report import build_report, load_records
from dmas.runner import ExperimentConfig, run_experiment
from dmas.solvers import SOLVER_DOCS, make_solver
from dmas.stats import compare, mcnemar_exact, paired_bootstrap, summarize, wilson_interval


def test_wilson_and_mcnemar():
    lo, hi = wilson_interval(8, 10)
    assert 0.49 < lo < 0.52 and 0.93 < hi < 0.97
    assert wilson_interval(0, 0) == (0.0, 0.0)
    assert mcnemar_exact(0, 0) == 1.0
    assert abs(mcnemar_exact(10, 0) - 2 / 1024) < 1e-12
    assert mcnemar_exact(5, 5) == 1.0


def test_paired_bootstrap_ci_contains_mean():
    diffs = [1] * 12 + [0] * 6 + [-1] * 2
    mean, lo, hi = paired_bootstrap(diffs, seed=1)
    assert abs(mean - 0.5) < 1e-9 and lo < mean < hi and lo > 0.1


def _rec(solver, pid, correct, bench="b"):
    return {"solver": solver, "benchmark": bench, "problem_id": pid, "correct": correct, "status": "ok",
            "calls": 2, "total_tokens": 100, "wall_time": 1.0, "n_nodes": 2, "replans": 0}


def test_summarize_and_compare():
    recs = [_rec("A", str(i), i < 8) for i in range(10)] + [_rec("B", str(i), i < 4) for i in range(10)]
    s = {(x.benchmark, x.solver): x for x in summarize(recs)}
    assert s[("b", "A")].acc == 0.8 and s[("ALL", "B")].correct == 4
    c = compare(recs, "A", "B")
    assert c.only_a == 4 and c.only_b == 0 and abs(c.diff - 0.4) < 1e-9 and c.p_value < 0.2
    assert "Confronti appaiati" in build_report(recs, reference="A")


def oracle(msgs):
    """LLM mock che risolve davvero il primo problema math (gold 124)."""
    r = role_of(msgs)
    if r == "planner":
        return json.dumps({"nodes": [{"id": "n1", "description": "solve it"}]})
    if r == "factory":
        return json.dumps({"name": "m", "role": "math", "system_prompt": "You solve math.", "strategy": "cot", "tools": []})
    if r == "critic":
        return '{"verdict": "accept", "score": 9, "feedback": ""}'
    return "pensando...\n#### 124"


def test_run_experiment_end_to_end_and_resume(tmp_path):
    cfg = ExperimentConfig(
        benchmarks=["builtin-math"], solvers=["direct", "static_mas", "dynamic"], out_dir=tmp_path, limit=1, seed=0,
    )
    logs: list[str] = []
    recs = asyncio.run(run_experiment(MockLLM(oracle), cfg, log=logs.append))
    assert len(recs) == 3
    by = {r["solver"]: r for r in recs}
    assert by["direct"]["calls"] == 1
    assert by["static_mas"]["calls"] == 3
    assert by["dynamic"]["calls"] >= 3 and by["dynamic"]["n_nodes"] == 1
    # il problema scelto con seed 0 puo' non essere bm/1: controlliamo solo coerenza struttura
    assert all(set(r) >= {"correct", "status", "total_tokens", "wall_time"} for r in recs)
    assert (tmp_path / "config.json").exists() and (tmp_path / "traces" / "dynamic").is_dir()
    trace = json.loads(next((tmp_path / "traces" / "dynamic").glob("*.json")).read_text())
    assert trace["events"] and trace["extra"]["graph"]

    # ripresa: nessun nuovo job
    logs.clear()
    recs2 = asyncio.run(run_experiment(MockLLM(oracle), cfg, log=logs.append))
    assert len(recs2) == 3 and "0 da eseguire" in logs[0]
    assert len(load_records(tmp_path)) == 3


def test_all_registered_solvers_instantiate():
    for name in SOLVER_DOCS:
        s = make_solver(name, MockLLM())
        assert s.name == name
