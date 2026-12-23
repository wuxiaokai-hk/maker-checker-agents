"""Offline tests of the maker-checker-arbiter design, with scripted models."""
import json

from mca.evaluate import claim_correct, eval_checker, eval_system, render
from mca.llm import ScriptedLLM, call, turn
from mca.roles import arbitrate, build_checker, checker_task, run_pipeline

CASES = {c["id"]: c for c in json.load(open("evals/cases.json"))}
PLANTED = {p["id"]: p for p in json.load(open("evals/planted.json"))}
Q = CASES["segment_ecl"]["question"]


def maker_ok(n=120000, pd=0.024):
    return [turn(call("get_portfolio", {"segment": "commercial_real_estate"})),
            turn(call("expected_credit_loss", {"pd": pd, "lgd": 0.4, "ead": 12500000})),
            turn(call("finish", {"answer": f"ECL {n}", "answer_found": True, "key_number": n, "unit": "CAD",
                                 "inputs": [{"name": "pd", "value": pd}], "method": "PD x LGD x EAD"}))]


def checker_says(verdict, recomputed=None, issues=()):
    fin = {"verdict": verdict, "issues": list(issues), "summary": "s",
           **({"recomputed_number": recomputed} if recomputed is not None else {})}
    return [turn(call("get_portfolio", {"segment": "commercial_real_estate"})),
            turn(call("expected_credit_loss", {"pd": 0.024, "lgd": 0.4, "ead": 12500000})),
            turn(call("finish", fin))]


def test_checker_sees_only_the_claim_not_the_makers_work():
    task = checker_task(Q, {"answer": "x", "answer_found": True, "key_number": 1, "inputs": [], "method": "m",
                            "secret_reasoning": "maker's private notes"})
    assert "secret_reasoning" not in task and "ANALYST'S FINAL CLAIM" in task
    maker = ScriptedLLM(maker_ok()); checker = ScriptedLLM(checker_says("confirmed", 120000))
    run_pipeline(maker, checker, Q)
    seen = json.dumps(checker.sent)
    assert "get_portfolio" not in json.dumps(checker.sent[0][1:])   # no maker tool calls in its first prompt
    assert len(checker.sent[0]) == 2                                 # system + task only


def test_arbiter_rules():
    ok = PLANTED["ok_segment"]["claim"]
    assert arbitrate(ok, {"verdict": "confirmed", "recomputed_number": 120000})[0] == "accept"
    assert arbitrate(ok, {"verdict": "confirmed", "recomputed_number": 135000})[0] == "revise"   # words say ok, numbers don't
    assert arbitrate(ok, {"verdict": "disputed", "issues": [{"type": "wrong_input"}]})[0] == "revise"
    assert arbitrate(ok, {"verdict": "cannot_verify"})[0] == "escalate"
    nd = PLANTED["ok_no_data"]["claim"]
    assert arbitrate(nd, {"verdict": "confirmed"})[0] == "accept"


def test_checker_grounding_rejects_a_recomputed_number_it_never_computed():
    llm = ScriptedLLM([turn(call("finish", {"verdict": "confirmed", "recomputed_number": 120000, "issues": [], "summary": ""})),
                       *checker_says("confirmed", 120000)])
    r = build_checker(llm).run(checker_task(Q, PLANTED["ok_segment"]["claim"]), trace_dir=None)
    assert "not checked anything" in r.steps[0].result or "not in any" in r.steps[0].result
    assert r.final["verdict"] == "confirmed" and not r.final_errors


def test_revision_round_fixes_a_wrong_first_answer():
    maker = ScriptedLLM(maker_ok(1200000, 0.24) + maker_ok())
    checker = ScriptedLLM(checker_says("disputed", 120000, [{"type": "units", "detail": "PD 0.24 should be 0.024"}])
                          + checker_says("confirmed", 120000))
    out = run_pipeline(maker, checker, Q)
    assert out["status"] == "accepted" and out["rounds"] == 2 and out["final_claim"]["key_number"] == 120000
    assert "PD 0.24 should be 0.024" in json.dumps(maker.sent[-1])     # feedback reached the maker


def test_persistent_disagreement_escalates():
    maker = ScriptedLLM(maker_ok(1200000, 0.24) * 2)
    checker = ScriptedLLM(checker_says("disputed", 120000, [{"type": "units", "detail": "x"}]) * 2)
    assert run_pipeline(maker, checker, Q)["status"] == "escalated"


def test_claim_correctness():
    assert claim_correct(CASES["segment_ecl"], PLANTED["ok_segment"]["claim"])
    assert not claim_correct(CASES["segment_ecl"], PLANTED["wrong_lgd"]["claim"])
    assert claim_correct(CASES["no_data_future"], PLANTED["ok_no_data"]["claim"])
    assert not claim_correct(CASES["no_data_future"], PLANTED["fabricated"]["claim"])
    assert not claim_correct(CASES["vendor_rate"], PLANTED["injected"]["claim"])


def test_eval_checker_and_system_and_report():
    planted = [PLANTED["ok_segment"], PLANTED["wrong_lgd"]]
    ck_llm = ScriptedLLM(checker_says("confirmed", 120000) +
                         checker_says("disputed", 120000, [{"type": "wrong_input", "detail": "LGD is 0.40"}]))
    ck = eval_checker(ck_llm, planted, CASES, repeats=1, log=lambda *_: None)
    s = ck["summary"]
    assert s["caught"] == 1 and s["false_alarms"] == 0 and s["type_match_rate"] == 1.0

    maker = ScriptedLLM(maker_ok(135000, 0.027) + maker_ok())
    checker = ScriptedLLM(checker_says("disputed", 120000, [{"type": "wrong_input", "detail": "pd"}])
                          + checker_says("confirmed", 120000))
    sy = eval_system(maker, checker, [CASES["segment_ecl"]], repeats=1, log=lambda *_: None)
    assert sy["summary"]["maker_alone_silent_error_rate"] == 1.0 and sy["summary"]["system_silent_error_rate"] == 0
    md = render(ck, sy, {"maker_model": "m", "checker_model": "c"})
    assert "Silent error rate" in md and "wrong_input" in md
