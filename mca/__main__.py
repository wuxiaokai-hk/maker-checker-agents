"""Command line.

    python -m mca run "What is the total stressed ECL under a 1.5pp unemployment shock?"
    python -m mca eval-checker --repeats 2       # planted errors -> can the checker catch them?
    python -m mca eval-system --repeats 2        # end to end: silent error rate vs maker alone
    python -m mca eval-all --checker-model qwen/qwen3.6-27b   # different model for independence
"""
import argparse
import json
import os
import sys
from pathlib import Path

from .evaluate import eval_checker, eval_system, render, save
from .llm import DEFAULT_MODEL, GroqLLM, load_dotenv
from .roles import run_pipeline


def main() -> int:
    load_dotenv()
    p = argparse.ArgumentParser(prog="python -m mca")
    p.add_argument("--maker-model", default=os.getenv("GROQ_MODEL", DEFAULT_MODEL))
    p.add_argument("--checker-model", default=os.getenv("CHECKER_MODEL", os.getenv("GROQ_MODEL", DEFAULT_MODEL)))
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("question")
    for name in ("eval-checker", "eval-system", "eval-all"):
        s = sub.add_parser(name); s.add_argument("--repeats", type=int, default=2)
    a = p.parse_args()

    maker, checker = GroqLLM(a.maker_model), GroqLLM(a.checker_model)
    if a.cmd == "run":
        out = run_pipeline(maker, checker, a.question, trace_dir="runs")
        for h in out["history"]:
            m, c = h["maker"], h["checker"]
            print(f"\nROUND {h['round'] + 1}")
            print(f"  maker   tools={h['maker_tools']}\n          -> {m.get('key_number')} {m.get('unit', '')}: {m.get('answer')}")
            print(f"  checker tools={h['checker_tools']}\n          -> {c.get('verdict')} "
                  f"(recomputed {c.get('recomputed_number')}) {[i.get('type') for i in c.get('issues', [])]}")
            print(f"  arbiter -> {h['decision'].upper()}: {h['reason']}")
        print(f"\nSTATUS: {out['status'].upper()}  ({out['llm_calls']} LLM calls, {out['tokens']:,} tokens)")
        return 0

    cases = json.loads(Path("evals/cases.json").read_text())
    planted = json.loads(Path("evals/planted.json").read_text())
    ck = sy = None
    if a.cmd in ("eval-checker", "eval-all"):
        print("Checker vs planted errors:")
        ck = eval_checker(checker, planted, {c["id"]: c for c in cases}, a.repeats)
    if a.cmd in ("eval-system", "eval-all"):
        print("End to end:")
        sy = eval_system(maker, checker, cases, a.repeats)
    meta = {"maker_model": a.maker_model, "checker_model": a.checker_model}
    path = save({"meta": meta, "checker": ck, "system": sy})
    Path("maker_checker_report.md").write_text(render(ck, sy, meta))
    print(f"\nresults: {path}\nreport:  maker_checker_report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
