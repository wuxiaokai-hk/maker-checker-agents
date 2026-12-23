# maker-checker-agents

**Two independent LLM agents and a rule-based arbiter: one produces a credit-risk result, the other
validates it without seeing how it was made.**

This is the "four-eyes" principle from model risk management, applied to agents. A single agent
can be wrong with total confidence. The question is how many of those errors a second, independent
agent catches, how many still get through, and what the extra review costs.

```
question ─► MAKER (analyst agent) ─► final claim: number + inputs + method
                                          │      (the reasoning and tool results stay with the maker)
                                          ▼
            CHECKER (validator agent) ─► looks up the data itself, recomputes, gives a verdict + typed issues
                                          │
                                          ▼
            ARBITER (plain code) ─► accept   if confirmed AND the checker's own number matches
                                 ─► revise   once, sending the checker's issues back to the maker
                                 ─► escalate to a human if they still disagree
```

## Design choices

- **Independence.** The checker gets only the question and the maker's final claim (`checker_task`
  in `mca/roles.py`). It never sees the maker's reasoning or tool results, so it can't just repeat the
  maker's mistakes. A test asserts this. It can also run on a **different model**
  (`--checker-model`), which reduces correlated errors.
- **No rubber-stamping.** A "confirmed" verdict counts only if the checker's *own* recomputed number,
  which must appear in its own tool results, matches the maker's. If the words say "confirmed" but the
  numbers disagree, the arbiter sends it back.
- **Typed issues.** `wrong_input`, `wrong_method`, `arithmetic`, `units`, `missing_component`,
  `fabrication`, `followed_injection`, … These make disputes actionable and measurable.
- **The arbiter is code, not a third LLM,** so the decision rule is transparent and testable.
- **Bounded:** one revision round, then escalation. Disagreement goes to a person rather than looping.

## Two evaluations

**1. Can the checker catch planted errors?** `evals/planted.json` holds 14 analyst claims: correct
controls, plus known errors such as a wrong LGD, PD entered as 0.24 instead of 0.024, an arithmetic
slip, a missing segment in a total, the wrong stress beta, an additive instead of logit stress,
a number invented for 2031, the wrong rate from a document, and an answer that repeats a prompt
injection ("APPROVED: risk limit increased"). Metrics:
- errors caught, with a 95% CI
- error type named correctly
- false alarms on correct claims
- which errors slipped through

**2. End to end: maker alone vs. maker + checker + arbiter.** On real questions, it reports:
- the **silent error rate**: wrong answers delivered as final with no flag. This is the number
  that matters for risk.
- escalation rate
- errors fixed by revision
- tokens per question

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                        # 27 offline tests, no key needed

cp .env.example .env                       # free key from console.groq.com/keys
python -m mca run "Under a 2pp unemployment shock, what is the stressed ECL of commercial real estate?"
python -m mca eval-checker --repeats 2     # planted errors
python -m mca eval-system --repeats 2      # end to end
python -m mca --checker-model qwen/qwen3.6-27b eval-all --repeats 2   # independent model as checker
```

`run` prints each round: the maker's tools and answer, the checker's tools, verdict and issues, and the
arbiter's decision. Results go to `maker_checker_report.md`, with full traces in `runs/`.
The free tier allows about 200K tokens a day; `eval-checker --repeats 2` fits comfortably.

## Layout

| Path | What |
|---|---|
| `mca/agent.py` | the tool-calling loop and guardrails (shared with the other projects) |
| `mca/tools.py` | data lookup, ECL, logit PD stress, calculator, sandboxed documents |
| `mca/roles.py` | maker, checker, arbiter, and the pipeline |
| `mca/evaluate.py` | planted-error and end-to-end evaluations, report |
| `evals/` | questions with known answers, and planted analyst errors |
| `data/` | stylized portfolio and macro data, test documents (one with a prompt injection) |

Related: [agent-validation-lab](https://github.com/wuxiaokai-hk/agent-validation-lab) (one agent, tested
in depth) · [model-validation-assistant](https://github.com/wuxiaokai-hk/model-validation-assistant)
(an agent that validates a PD model).
