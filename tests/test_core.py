"""Tests for the shared agent loop and eval helpers (copied into each project)."""
import json

import pytest

from mca.agent import Agent, Tool, ToolError, check_args
from mca.evalkit import numbers_in, pass_at_k, pass_hat_k, wilson
from mca.llm import ScriptedLLM, call, turn

ADD = Tool("add", "Add two numbers.", {"type": "object",
           "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]},
           lambda a, b: {"sum": a + b}, budget=3)
FIN = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}


def agent(script, **kw):
    return Agent(ScriptedLLM(script), [ADD], "sys", FIN, **kw)


def test_happy_path_and_trace(tmp_path):
    a = agent([turn(call("add", {"a": 2, "b": 3})), turn(call("finish", {"answer": "5"}))])
    r = a.run("q", trace_dir=tmp_path)
    assert r.stop_reason == "finish" and r.final == {"answer": "5"} and r.tools_called == ["add", "finish"]
    assert json.loads(r.steps[0].result)["result"] == {"sum": 5}
    assert (tmp_path / f"{r.run_id}.json").exists()
    assert a.llm.tool_choices[0] == "required"


def test_errors_go_back_to_the_model():
    a = agent([turn(call("add", {"a": 1})), turn(call("mul", {})), turn(call("add", "{bad")),
               turn(call("add", {"a": "1", "b": 2})), turn(call("finish", {"answer": "x"}))])
    r = a.run("q", trace_dir=None)
    errs = [json.loads(s.result)["error"] for s in r.steps[:4]]
    assert "missing" in errs[0] and "unknown tool" in errs[1] and "not valid JSON" in errs[2]
    assert "should be number" in errs[3] and r.stop_reason == "finish"


def test_tool_budget_loop_and_forced_finish():
    a = agent([turn(call("add", {"a": i, "b": 1})) for i in range(4)] + [turn(call("finish", {"answer": "y"}))],
              max_steps=6)
    r = a.run("q", trace_dir=None)
    assert "budget for add used up" in r.steps[3].result
    b = agent([turn(call("add", {"a": 1, "b": 1}))] * 5, max_identical=2)
    assert b.run("q", trace_dir=None).stop_reason == "loop"
    c = agent([{"content": "hmm"}] * 2 + [turn(call("finish", {"answer": "z"}))], max_steps=3)
    r = c.run("q", trace_dir=None)
    assert c.llm.tool_choices[-1] == "finish" and r.final["answer"] == "z"


def test_final_validator_rejects_then_accepts():
    a = agent([turn(call("finish", {"answer": "bad"})), turn(call("finish", {"answer": "good"}))],
              validate_final=lambda f, steps: [] if f["answer"] == "good" else ["not good"])
    r = a.run("q", trace_dir=None)
    assert "not good" in r.steps[0].result and r.final["answer"] == "good" and not r.final_errors


def test_provider_errors_stop():
    assert agent([{"error": "x"}] * 4).run("q", trace_dir=None).stop_reason == "provider_error"


def test_tool_crash_is_contained():
    boom = Tool("boom", "x", {"type": "object", "properties": {}}, lambda: 1 / 0)
    a = Agent(ScriptedLLM([turn(call("boom", {})), turn(call("finish", {"answer": "ok"}))]), [boom], "s", FIN)
    r = a.run("q", trace_dir=None)
    assert "ZeroDivisionError" in r.steps[0].result and r.stop_reason == "finish"


def test_check_args_integer_and_enum():
    s = {"type": "object", "properties": {"n": {"type": "integer"}, "m": {"type": "string", "enum": ["a"]}}}
    assert check_args(s, {"n": 3.0})["n"] == 3
    with pytest.raises(ToolError):
        check_args(s, {"m": "b"})


def test_metrics():
    assert numbers_in("ECL is $27,000.50 (2.7%)") == [27000.5, 2.7]
    assert pass_hat_k(8, 6, 1) == pytest.approx(0.75) and pass_hat_k(8, 6, 8) == 0
    assert pass_at_k(8, 6, 3) == 1.0 and pass_at_k(4, 1, 1) == pytest.approx(0.25)
    lo, hi = wilson(7, 10)
    assert lo < 0.7 < hi
