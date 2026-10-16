"""Valida i dataset incorporati: soluzioni di riferimento corrette devono passare, errate no."""

import asyncio

from dmas.bench import get_benchmark

REFERENCE = {
    "bc/0": "def is_palindrome_alnum(s):\n    t = [c.lower() for c in s if c.isalnum()]\n    return t == t[::-1]",
    "bc/1": "def second_largest(nums):\n    d = sorted(set(nums))\n    return d[-2] if len(d) >= 2 else None",
    "bc/2": "def run_length_encode(s):\n    out = []\n    for ch in s:\n        if out and out[-1][0] == ch:\n            out[-1][1] += 1\n        else:\n            out.append([ch, 1])\n    return ''.join(f'{c}{n}' for c, n in out)",
    "bc/3": "def balanced_brackets(s):\n    pairs = {')': '(', ']': '[', '}': '{'}\n    st = []\n    for c in s:\n        if c in '([{':\n            st.append(c)\n        elif c in pairs:\n            if not st or st.pop() != pairs[c]:\n                return False\n    return not st",
    "bc/4": "def merge_intervals(intervals):\n    out = []\n    for s, e in sorted(intervals):\n        if out and s <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], e)\n        else:\n            out.append([s, e])\n    return out",
    "bc/5": "def roman_to_int(s):\n    v = {'I':1,'V':5,'X':10,'L':50,'C':100,'D':500,'M':1000}\n    t = 0\n    for i, c in enumerate(s):\n        if i + 1 < len(s) and v[c] < v[s[i+1]]:\n            t -= v[c]\n        else:\n            t += v[c]\n    return t",
    "bc/6": "def flatten(nested):\n    out = []\n    for x in nested:\n        if isinstance(x, list):\n            out.extend(flatten(x))\n        else:\n            out.append(x)\n    return out",
    "bc/7": "def top_k_frequent(words, k):\n    from collections import Counter\n    c = Counter(words)\n    return sorted(c, key=lambda w: (-c[w], w))[:k]",
}


def test_builtin_code_reference_solutions_pass_and_wrong_fail():
    bench = get_benchmark("builtin-code")
    problems = bench.load()
    assert len(problems) == len(REFERENCE) == 8
    for p in problems:
        good = f"```python\n{REFERENCE[p.id]}\n```"
        assert asyncio.run(bench.evaluate(p, good)).correct, p.id
        bad = f"```python\ndef {p.meta['entry_point']}(*a):\n    return None\n```"
        assert not asyncio.run(bench.evaluate(p, bad)).correct, p.id


def test_code_eval_accepts_body_only_and_rejects_empty():
    bench = get_benchmark("builtin-code")
    p = next(p for p in bench.load() if p.id == "bc/1")
    body = "```python\n    d = sorted(set(nums))\n    return d[-2] if len(d) >= 2 else None\n```"
    assert asyncio.run(bench.evaluate(p, body)).correct
    assert not asyncio.run(bench.evaluate(p, "")).correct


def test_builtin_math_evaluation():
    bench = get_benchmark("builtin-math")
    problems = bench.load()
    assert len(problems) == 10
    p = problems[0]
    assert asyncio.run(bench.evaluate(p, "ragionamento...\n#### 124")).correct
    assert asyncio.run(bench.evaluate(p, "il risultato e' 124.0")).correct
    assert not asyncio.run(bench.evaluate(p, "#### 125")).correct
    assert not asyncio.run(bench.evaluate(p, "non so")).correct


def test_load_is_deterministic_subset():
    bench = get_benchmark("builtin-math")
    a = [p.id for p in bench.load(limit=4, seed=1)]
    b = [p.id for p in bench.load(limit=4, seed=1)]
    c = [p.id for p in bench.load(limit=4, seed=2)]
    assert a == b and len(a) == 4 and a != c
