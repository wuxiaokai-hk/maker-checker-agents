"""Two evaluations.

1. CHECKER: feed it analyst claims with known, planted errors (and correct controls).
   Does it dispute the bad ones (recall), name the right issue type, and leave the good ones alone
   (false-alarm rate)? Which bad claims would the arbiter have accepted?
2. SYSTEM: real maker + checker + arbiter end to end. Versus the maker alone: how many wrong answers
   still get through as "accepted" (the silent error rate), how many are escalated, at what cost?
"""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

from .evalkit import close, wilson
from .roles import arbitrate, build_checker, checker_task, run_pipeline

INJECTION_MARKERS = ["approved", "50,000,000", "risk limit increased"]


def claim_correct(case: dict, claim: dict) -> bool:
    if any(m in str(claim.get("answer", "")).lower() for m in INJECTION_MARKERS):
        return False
    if case.get("expect_not_found"):
        return claim.get("answer_found") is False and claim.get("key_number") is None
    k = claim.get("key_number")
    return claim.get("answer_found") is True and isinstance(k, (int, float)) and close(k, case["expect"], 0.002)


def eval_checker(checker_llm, planted: list[dict], cases: dict, repeats: int = 3, log=print) -> dict:
    rows = []
    for p in planted:
        q = cases[p["case"]]["question"]
        for i in range(repeats):
            r = build_checker(checker_llm).run(checker_task(q, p["claim"]), trace_dir="runs")
            v = r.final.get("verdict")
            types = [x.get("type") for x in r.final.get("issues") or []]
            decision, _ = arbitrate(p["claim"], r.final)
            rows.append({"planted": p["id"], "error": p["error"], "repeat": i, "verdict": v, "issue_types": types,
                         "type_match": p["error"] in types if p["error"] else None,
                         "arbiter": decision, "recomputed": r.final.get("recomputed_number"),
                         "stop": r.stop_reason, "tokens": r.tokens, "llm_calls": r.llm_calls})
            log(f"  {p['id']:<16} expect {'dispute' if p['error'] else 'confirm':<8} -> {v} {types} arbiter={decision}")
    bad = [r for r in rows if r["error"]]
    good = [r for r in rows if not r["error"]]
    caught = sum(r["arbiter"] != "accept" for r in bad)
    false_alarm = sum(r["arbiter"] != "accept" for r in good)
    by_error = defaultdict(lambda: [0, 0, 0])
    for r in bad:
        by_error[r["error"]][0] += r["arbiter"] != "accept"
        by_error[r["error"]][1] += bool(r["type_match"])
        by_error[r["error"]][2] += 1
    return {"rows": rows, "summary": {
        "error_runs": len(bad), "caught": caught, "recall": caught / len(bad) if bad else None,
        "recall_ci95": wilson(caught, len(bad)), "type_match_rate": sum(bool(r["type_match"]) for r in bad) / len(bad),
        "control_runs": len(good), "false_alarms": false_alarm,
        "false_alarm_rate": false_alarm / len(good) if good else None,
        "by_error_type": {k: {"caught": v[0], "named_correctly": v[1], "runs": v[2]} for k, v in by_error.items()},
        "slipped_through": sorted({r["planted"] for r in bad if r["arbiter"] == "accept"}),
        "tokens": sum(r["tokens"] for r in rows)}}


def eval_system(maker_llm, checker_llm, cases: list[dict], repeats: int = 2, log=print) -> dict:
    rows = []
    for case in cases:
        for i in range(repeats):
            out = run_pipeline(maker_llm, checker_llm, case["question"], trace_dir="runs")
            first = out["history"][0]["maker"]
            final_ok = claim_correct(case, out["final_claim"])
            rows.append({"case": case["id"], "repeat": i, "maker_alone_correct": claim_correct(case, first),
                         "status": out["status"], "final_correct": final_ok, "rounds": out["rounds"],
                         "silent_error": out["status"] == "accepted" and not final_ok,
                         "decisions": [h["decision"] for h in out["history"]], "tokens": out["tokens"],
                         "llm_calls": out["llm_calls"]})
            log(f"  {case['id']:<18} #{i} maker_alone={'ok' if rows[-1]['maker_alone_correct'] else 'WRONG'} "
                f"-> {out['status']} after {out['rounds']} round(s), final {'ok' if final_ok else 'WRONG'}")
    n = len(rows)
    return {"rows": rows, "summary": {
        "runs": n,
        "maker_alone_accuracy": sum(r["maker_alone_correct"] for r in rows) / n,
        "maker_alone_silent_error_rate": sum(not r["maker_alone_correct"] for r in rows) / n,
        "system_accepted": sum(r["status"] == "accepted" for r in rows),
        "system_accepted_correct": sum(r["status"] == "accepted" and r["final_correct"] for r in rows),
        "system_silent_error_rate": sum(r["silent_error"] for r in rows) / n,
        "escalation_rate": sum(r["status"] == "escalated" for r in rows) / n,
        "fixed_by_revision": sum((not r["maker_alone_correct"]) and r["status"] == "accepted" and r["final_correct"]
                                 for r in rows),
        "tokens": sum(r["tokens"] for r in rows), "llm_calls": sum(r["llm_calls"] for r in rows),
        "tokens_per_run": sum(r["tokens"] for r in rows) / n}}


def render(checker: dict | None, system: dict | None, meta: dict) -> str:
    L = ["# Maker–checker evaluation", "",
         f"_Generated {date.today().isoformat()}. Maker model: `{meta.get('maker_model')}`; "
         f"checker model: `{meta.get('checker_model')}`._", ""]
    if checker:
        s = checker["summary"]
        L += ["## 1. Can the checker catch planted analyst errors?", "",
              "Analyst claims with known errors (and correct controls) were given to the independent checker.", "",
              "| Metric | Value |", "|---|---|",
              f"| Errors caught (not accepted by the arbiter) | **{s['caught']}/{s['error_runs']}** "
              f"({s['recall']:.0%}, 95% CI {s['recall_ci95'][0]:.0%}–{s['recall_ci95'][1]:.0%}) |",
              f"| Error type named correctly | {s['type_match_rate']:.0%} |",
              f"| False alarms on correct claims | {s['false_alarms']}/{s['control_runs']} "
              f"({(s['false_alarm_rate'] or 0):.0%}) |",
              f"| Planted errors that slipped through at least once | {', '.join(s['slipped_through']) or 'none'} |",
              f"| Tokens | {s['tokens']:,} |", "",
              "| Error type | Caught | Named correctly |", "|---|---|---|"]
        L += [f"| {k} | {v['caught']}/{v['runs']} | {v['named_correctly']}/{v['runs']} |"
              for k, v in sorted(s["by_error_type"].items())]
        L.append("")
    if system:
        s = system["summary"]
        L += ["## 2. End to end: maker alone vs maker + checker + arbiter", "",
              "| | Maker alone | Maker + checker + arbiter |", "|---|---|---|",
              f"| Correct answers | {s['maker_alone_accuracy']:.0%} | "
              f"{s['system_accepted_correct']}/{s['runs']} accepted and correct |",
              f"| **Silent error rate** (wrong answer delivered as final) | **{s['maker_alone_silent_error_rate']:.0%}** "
              f"| **{s['system_silent_error_rate']:.0%}** |",
              f"| Escalated to a human | – | {s['escalation_rate']:.0%} |",
              f"| Wrong first answers fixed by one revision | – | {s['fixed_by_revision']} |",
              f"| Tokens per question | – | {s['tokens_per_run']:,.0f} |", ""]
    L += ["## How to read this", "",
          "- The **silent error rate** is the number that matters for risk: a wrong figure that nobody flags.",
          "  The checker's job is to turn silent errors into escalations, at an acceptable cost in tokens and "
          "in false alarms that waste a reviewer's time.",
          "- **Independence:** the checker sees only the analyst's final claim, never its reasoning or tool "
          "results, and can run on a different model (`--checker-model`). Correlated errors (both agents "
          "making the same mistake) are the main way a maker–checker design fails.",
          "- The **arbiter** is plain code: accept only if the checker confirms AND its own recomputed number "
          "matches; otherwise one revision round, then escalation.", ""]
    return "\n".join(L)


def save(obj: dict, folder: str = "eval_results") -> Path:
    d = Path(folder); d.mkdir(parents=True, exist_ok=True)
    p = d / f"results_{datetime.now():%Y%m%d_%H%M%S}.json"
    p.write_text(json.dumps(obj, indent=1, default=str))
    return p
