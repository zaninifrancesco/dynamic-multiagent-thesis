import json

import pytest

from dmas.cli import main


def test_list_command(capsys):
    with pytest.raises(SystemExit) as e:
        main(["list"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    assert "builtin-code" in out and "dynamic_nodag" in out and "static_mas" in out


def test_bench_with_mock_exercises_all_fallback_paths(tmp_path, capsys):
    """Un LLM che risponde solo spazzatura non deve mai far crashare il runtime: tutto degrada."""
    out = tmp_path / "run"
    with pytest.raises(SystemExit) as e:
        main(["bench", "--mock", "--benchmarks", "builtin-math", "--solvers", "direct,react,static_mas,dynamic",
              "--limit", "2", "--out", str(out)])
    assert e.value.code == 0
    recs = [json.loads(l) for l in (out / "records.jsonl").read_text().splitlines()]
    assert len(recs) == 8 and not any(r["correct"] for r in recs)
    assert {r["status"] for r in recs} <= {"ok", "degraded"}
    assert (out / "REPORT.md").exists() and (out / "summary.csv").exists()
    assert "Confronti appaiati" in (out / "REPORT.md").read_text()


def test_solve_with_mock(capsys):
    with pytest.raises(SystemExit) as e:
        main(["solve", "2+2?", "--mock", "--solver", "cot"])
    assert e.value.code == 0
    assert "(mock)" in capsys.readouterr().out
