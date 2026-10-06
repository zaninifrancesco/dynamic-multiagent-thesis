import pytest

from dmas.core.graph import GraphError, TaskGraph
from dmas.llm import strip_thinking
from dmas.parsing import extract_code, extract_json, extract_number, extract_tag, truncate


def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('Sure!\n```json\n{"a": [1, 2]}\n```\nbye') == {"a": [1, 2]}
    assert extract_json('prefix {"a": {"b": "}"}} suffix') == {"a": {"b": "}"}}
    assert extract_json("nessun json qui") is None


def test_extract_code_prefers_last_python_block():
    text = "bozza:\n```python\nx = 1\n```\nfinale:\n```python\nx = 2\n```"
    assert extract_code(text) == "x = 2"
    assert extract_code("```\nprint(1)\n```") == "print(1)"
    assert extract_code("niente codice") is None


def test_extract_tag_and_number():
    assert extract_tag("a <final>42</final> b", "final") == "42"
    assert extract_tag("<final>aperto senza chiusura", "final") == "aperto senza chiusura"
    assert extract_number("calcolo... #### 1,234") == 1234.0
    assert extract_number("risultato: 3.5 mele") == 3.5
    assert extract_number("\\boxed{12}") == 12.0
    assert extract_number("nulla") is None


def test_strip_thinking_and_truncate():
    assert strip_thinking("<think>ragiono</think>ciao") == "ciao"
    assert strip_thinking("ragiono</think>ciao") == "ciao"
    assert len(truncate("x" * 100, 30)) <= 30


def test_graph_levels_and_sinks():
    g = TaskGraph.from_dict(
        {"nodes": [
            {"id": "a", "description": "A"},
            {"id": "b", "description": "B"},
            {"id": "c", "description": "C", "depends_on": ["a", "b"]},
        ]}
    )
    assert g.levels() == [["a", "b"], ["c"]]
    assert g.sinks() == ["c"]
    assert g.descendants("a") == {"c"}


def test_graph_sanitizes_bad_dependencies():
    g = TaskGraph.from_dict(
        {"nodes": [
            {"id": "a", "description": "A", "depends_on": ["a", "ghost"]},
            {"id": "b", "description": "B", "depends_on": "a"},
        ]}
    )
    assert g.nodes["a"].depends_on == []
    assert g.nodes["b"].depends_on == ["a"]


@pytest.mark.parametrize(
    "data",
    [
        {"nodes": []},
        {"nodes": [{"id": "a", "description": ""}]},
        {"nodes": [{"id": "a", "description": "x", "depends_on": ["b"]}, {"id": "b", "description": "y", "depends_on": ["a"]}]},
        {"nodes": [{"id": str(i), "description": "x"} for i in range(9)]},
    ],
)
def test_graph_rejects_invalid(data):
    with pytest.raises(GraphError):
        TaskGraph.from_dict(data, max_nodes=6)
