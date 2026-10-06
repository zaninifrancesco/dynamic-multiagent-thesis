import asyncio

import pytest

from dmas.tools import CalculatorTool, PythonExecTool, ToolPolicy, ToolRegistry, run_python, safe_eval


def test_safe_eval():
    assert safe_eval("2 + 3 * 4") == 14
    assert safe_eval("sqrt(16) + abs(-2)") == 6
    assert safe_eval("-(7 // 2)") == -3
    for bad in ["__import__('os').system('ls')", "open('x')", "2 ** 99999", "a + 1"]:
        with pytest.raises((ValueError, SyntaxError)):
            safe_eval(bad)


def test_calculator_tool():
    t = CalculatorTool()
    assert asyncio.run(t.run("10 / 4")).output == "2.5"
    assert asyncio.run(t.run("8 / 2")).output == "4"
    r = asyncio.run(t.run("1 / 0"))
    assert not r.ok


def test_sandbox_ok_error_and_timeout():
    ok = asyncio.run(run_python("print('ciao')"))
    assert ok.ok and ok.stdout.strip() == "ciao"
    err = asyncio.run(run_python("raise ValueError('boom')"))
    assert not err.ok and "boom" in err.stderr
    slow = asyncio.run(run_python("while True: pass", timeout=1))
    assert slow.timed_out and not slow.ok


def test_python_tool_renders_output():
    r = asyncio.run(PythonExecTool().run("print(6*7)"))
    assert r.ok and "42" in r.output


def test_tool_policy_least_privilege():
    reg = ToolRegistry()
    policy = ToolPolicy.default()
    granted, denied = policy.filter(["python_exec", "calculator", "shell"], "code", reg)
    assert granted == ["python_exec"]
    assert set(denied) == {"calculator", "shell"}
    granted, denied = policy.filter(["calculator", "python_exec", "calculator"], "math", reg)
    assert granted == ["calculator", "python_exec"] and denied == []
    # dominio "general": nessun python_exec
    assert policy.filter(["python_exec"], "general", reg) == ([], ["python_exec"])
