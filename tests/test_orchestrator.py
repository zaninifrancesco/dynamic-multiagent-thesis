import asyncio
import itertools
import json

from helpers import PLAN_2, SPEC, role_of, scripted

from dmas.agent import Agent
from dmas.core.graph import TaskGraph
from dmas.core.spec import AgentSpec, TaskInput
from dmas.llm import Budget, LLMError, MeteredClient, MockLLM
from dmas.orchestrator import Orchestrator, OrchestratorConfig
from dmas.supervisor import LoopGuard
from dmas.tools import ToolRegistry

TASK = TaskInput(text="Compute something hard.", answer_format="Say the answer.", domain="math")
REVISE = {"verdict": "revise", "score": 3, "feedback": "Fix the arithmetic."}


def run(llm, cfg=None, task=TASK):
    orch = Orchestrator(llm, ToolRegistry(), cfg or OrchestratorConfig())
    return asyncio.run(orch.run(task)), orch


def kinds(res):
    return [e["kind"] for e in res.trace.events]


def test_happy_path_counts_calls_and_runs_levels():
    llm = scripted(agent="the answer")
    res, _ = run(llm)
    assert res.status == "ok" and res.answer == "the answer"
    assert len(res.graph) == 2 and res.replans == 0
    assert len(llm.calls) == 1 + 1 + 2 + 2  # planner + 1 factory_batch + 2 agent + 2 critic
    assert [t for t, _ in llm.calls].count("factory_batch") == 1
    assert set(res.node_status.values()) == {"accepted"}
    assert res.specs["n1"].origin == "generated"


def test_independent_nodes_receive_no_upstream_context_and_final_gets_both():
    plan = {"nodes": [
        {"id": "a", "description": "part A"}, {"id": "b", "description": "part B"},
        {"id": "c", "description": "merge", "depends_on": ["a", "b"]},
    ]}
    seen = {}

    def agent(msgs):
        user = msgs[1].content
        for tag in ("part A", "part B", "merge"):
            if f"Your sub-task" in user and tag in user:
                seen[tag] = user
        return f"out:{'A' if 'part A' in user else 'B' if 'part B' in user else 'C'}"

    res, _ = run(scripted(plan=plan, agent=agent))
    assert "Results from previous sub-tasks" not in seen["part A"]
    assert "out:A" in seen["merge"] and "out:B" in seen["merge"]
    assert res.answer == "out:C"


def test_retry_with_feedback_then_accept():
    counter = itertools.count()
    reviews = {"n2": 0}

    def agent(msgs):
        return f"attempt {next(counter)}"

    def critic(msgs):
        if "Produce the answer" in msgs[1].content and reviews["n2"] == 0:
            reviews["n2"] += 1
            return REVISE
        return {"verdict": "accept", "score": 9, "feedback": ""}

    llm = scripted(agent=agent, critic=critic)
    res, _ = run(llm)
    assert res.status == "ok"
    bt = [e for e in res.trace.events if e["kind"] == "backtrack"]
    assert len(bt) == 1 and bt[0]["node"] == "n2" and bt[0]["action"] == "retry"
    agent_prompts = [m[1].content for t, m in llm.calls if t.startswith("agent:") and "Reviewer feedback" in m[1].content]
    assert agent_prompts and "Fix the arithmetic." in agent_prompts[0]


def test_identical_output_triggers_respawn_not_blind_retry():
    # l'agente ripete sempre lo stesso output -> il loop guard forza il respawn
    state = {"reviews": 0}

    def critic(msgs):
        state["reviews"] += 1
        return REVISE if state["reviews"] <= 2 else {"verdict": "accept", "score": 8, "feedback": ""}

    llm = scripted(plan={"nodes": [{"id": "n1", "description": "solve"}]}, agent="same output", critic=critic)
    res, _ = run(llm)
    respawns = [e for e in res.trace.events if e["kind"] == "backtrack" and e["action"] == "respawn"
                and e["reason"] == "no_progress"]
    assert respawns, kinds(res)
    factories = [t for t, _ in llm.calls if t == "factory"]
    assert len(factories) == 2  # iniziale + respawn
    assert res.specs["n1"].origin == "respawned"


def test_degraded_triggers_replan_then_returns_best_effort():
    llm = scripted(plan={"nodes": [{"id": "n1", "description": "solve"}]}, agent="meh", critic=REVISE)
    cfg = OrchestratorConfig(max_node_retries=1, max_replans=1)
    res, _ = run(llm, cfg)
    assert res.status == "degraded" and res.replans == 1 and res.answer == "meh"
    assert [t for t, _ in llm.calls].count("planner") == 2
    assert "replan" in kinds(res)


def test_no_replan_when_critic_off_or_use_dag_false():
    llm = scripted(agent="x")
    res, _ = run(llm, OrchestratorConfig(critic="off"))
    assert res.status == "ok" and set(res.node_status.values()) == {"unreviewed"}
    assert not [t for t, _ in llm.calls if t.startswith("critic")]

    llm = scripted(agent="x", critic=REVISE)
    res, _ = run(llm, OrchestratorConfig(use_dag=False, max_node_retries=0))
    assert res.status == "degraded" and res.replans == 0 and len(res.graph) == 1
    assert not [t for t, _ in llm.calls if t == "planner"]


def test_final_critic_mode_replans_on_rejection():
    llm = scripted(agent="x", critic=REVISE)
    res, _ = run(llm, OrchestratorConfig(critic="final", max_replans=1))
    assert res.replans == 1 and res.status == "degraded"
    assert [t for t, _ in llm.calls].count("critic:final") == 2


def test_planner_fallback_on_garbage():
    llm = scripted(plan="this is not json at all", agent="solved")
    res, _ = run(llm)
    assert len(res.graph) == 1 and "plan_fallback" in kinds(res)
    assert res.status == "ok" and res.answer == "solved"


def test_unparsable_critic_fails_open():
    llm = scripted(agent="x", critic="boh, sembra ok")
    res, _ = run(llm)
    assert res.status == "ok" and "critic_unparsed" in kinds(res)


def test_least_privilege_denies_unlisted_tools_and_respects_domain():
    spec = {**SPEC, "tools": ["python_exec", "shell", "calculator", "browser"], "strategy": "react"}
    llm = scripted(spec=spec, agent="<final>42</final>", plan={"nodes": [{"id": "n1", "description": "solve"}]})
    res, _ = run(llm, task=TaskInput("t", domain="math"))
    s = res.specs["n1"]
    assert s.tools == ["python_exec", "calculator"][: len(s.tools)] and len(s.tools) <= 2
    assert set(s.denied_tools) >= {"shell", "browser"}
    # dominio generale: python_exec non concesso
    res, _ = run(scripted(spec=spec, plan={"nodes": [{"id": "n1", "description": "solve"}]}, agent="ok"), task=TaskInput("t"))
    assert "python_exec" not in res.specs["n1"].tools and "python_exec" in res.specs["n1"].denied_tools


def test_invalid_factory_output_falls_back_to_template():
    llm = scripted(spec="non json", agent="ok", plan={"nodes": [{"id": "n1", "description": "solve"}]})
    res, _ = run(llm)
    assert res.specs["n1"].origin == "template" and res.status == "ok"


def test_failed_upstream_does_not_cascade_silently():
    seen = []

    def agent(msgs):
        if "Analyse the task" in msgs[1].content:
            raise LLMError("server giu'")
        seen.append(msgs[1].content)
        return "recovered"

    res, _ = run(scripted(agent=agent))
    assert res.node_status["n1"] == "failed"
    assert "FAILED" in seen[0]
    assert res.answer == "recovered"


def test_budget_exceeded_returns_partial_result():
    llm = MeteredClient(scripted(agent="partial"), Budget(max_calls=4))
    res, _ = run(llm)
    assert res.status == "budget_exceeded" and "budget_exceeded" in kinds(res)


def test_dynamic_agents_off_uses_templates_and_skips_factory():
    llm = scripted(agent="ok")
    res, _ = run(llm, OrchestratorConfig(dynamic_agents=False))
    assert all(s.origin == "template" for s in res.specs.values())
    assert not [t for t, _ in llm.calls if t == "factory"]


def test_react_agent_uses_tool_and_stops_on_final():
    seq = [
        'Calcolo.\n<tool name="calculator">\n6*7\n</tool>',
        "<final>42</final>",
    ]
    llm = MockLLM(seq)
    spec = AgentSpec("a", "r", "You are x.", strategy="react", tools=["calculator"])
    node = TaskGraph.single("q").nodes["n1"]
    res = asyncio.run(Agent(spec, llm, ToolRegistry()).run(TaskInput("q"), node, {}, is_final=True, single_node=True))
    assert res.output == "42"
    assert any(s.kind == "tool" and "42" in s.content for s in res.steps)
    # l'osservazione e' stata rimandata al modello
    assert "<observation>" in llm.calls[1][1][-1].content


def test_react_agent_blocks_repeated_calls_and_unknown_tools():
    seq = ['<tool name="calculator">1+1</tool>'] * 2 + ['<tool name="shell">rm -rf /</tool>', "<final>2</final>"]
    llm = MockLLM(seq)
    spec = AgentSpec("a", "r", "You are x.", strategy="react", tools=["calculator"], max_steps=5)
    node = TaskGraph.single("q").nodes["n1"]
    res = asyncio.run(Agent(spec, llm, ToolRegistry()).run(TaskInput("q"), node, {}, is_final=True, single_node=True))
    obs = [s.content for s in res.steps if s.kind == "tool"]
    assert "already ran" in obs[1] and "not available" in obs[2]
    assert res.output == "2"


def test_loop_guard():
    g = LoopGuard(max_visits_per_node=2)
    assert g.visit("n") and g.visit("n") and not g.visit("n")
    assert not g.is_repeat("n", "Hello  World")
    assert g.is_repeat("n", "hello world")
    assert not g.is_repeat("other", "hello world")


def test_plan_json_roundtrip_for_trace():
    res, _ = run(scripted(agent="x"))
    json.dumps(res.trace.to_list())  # deve essere serializzabile
    assert PLAN_2["nodes"][0]["id"] in res.graph.nodes


def test_batch_design_falls_back_to_single_design_for_missing_nodes():
    # il batch progetta solo n1: n2 deve essere progettato con una chiamata singola
    batch = {"agents": [{**SPEC, "node_id": "n1", "name": "only_first"}]}
    llm = scripted(batch=batch, agent="ok")
    res, _ = run(llm)
    tags = [t for t, _ in llm.calls]
    assert tags.count("factory_batch") == 1 and tags.count("factory") == 1
    assert res.specs["n1"].name.startswith("only_first") and res.status == "ok"
    assert "batch_incomplete" in kinds(res)


def test_batch_design_garbage_falls_back_entirely():
    llm = scripted(batch="non json", agent="ok")
    res, _ = run(llm)
    tags = [t for t, _ in llm.calls]
    assert tags.count("factory") == 2 and res.status == "ok"


def test_batch_can_be_disabled():
    llm = scripted(agent="ok")
    run(llm, OrchestratorConfig(batch_agents=False))
    tags = [t for t, _ in llm.calls]
    assert "factory_batch" not in tags and tags.count("factory") == 2
