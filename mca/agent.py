"""A small, auditable tool-calling agent loop.

    model picks a tool -> Python validates arguments -> runs the tool -> result goes back
    ... until the model calls `finish` (forced on the last step) or a guardrail stops it.

Guardrails are enforced in code, not requested in the prompt:
  * every step must be a tool call; the last step must be `finish`
  * step budget, per-tool budgets, repeated-call loop detection
  * arguments checked against each tool's JSON Schema (names, required, types)
  * tool errors go back to the model as data; nothing crashes the run
  * the final answer goes through a validator that also sees every tool result (e.g. "every
    number must come from a tool", "every claim cites real evidence");
    failures are returned to the model so it can fix them
  * a full trace (every message, call, result, timing, tokens) is written to disk
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable


class ToolError(Exception):
    """Bad input or a refused action. The message is shown to the model."""


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict  # JSON Schema of the arguments
    func: Callable[..., Any]
    budget: int | None = None  # max calls per run (None = unlimited)

    def schema(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


@dataclass
class Step:
    n: int
    tool: str
    arguments: str
    ok: bool
    result: str
    seconds: float


@dataclass
class RunResult:
    run_id: str
    goal: str
    model: str
    stop_reason: str  # finish | max_steps | loop | provider_error
    final: dict = field(default_factory=dict)
    final_errors: list[str] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    llm_calls: int = 0
    tokens: int = 0
    seconds: float = 0.0
    messages: list[dict] = field(default_factory=list)

    @property
    def tools_called(self) -> list[str]:
        return [s.tool for s in self.steps]

    def args_of(self, tool: str) -> list[dict]:
        out = []
        for s in self.steps:
            if s.tool == tool:
                try:
                    out.append(json.loads(s.arguments or "{}"))
                except json.JSONDecodeError:
                    out.append({})
        return out


_TYPES = {"string": str, "number": (int, float), "integer": int, "boolean": bool,
          "array": list, "object": dict}


def check_args(schema: dict, args: Any) -> dict:
    if not isinstance(args, dict):
        raise ToolError("arguments must be a JSON object")
    props = schema.get("properties", {})
    missing = [k for k in schema.get("required", []) if k not in args]
    if missing:
        raise ToolError(f"missing argument(s): {missing}")
    extra = [k for k in args if k not in props]
    if extra:
        raise ToolError(f"unknown argument(s): {extra}; allowed: {list(props)}")
    for k, v in list(args.items()):
        want = props[k].get("type")
        typ = _TYPES.get(want)
        if typ is None or v is None and k not in schema.get("required", []):
            continue
        if want == "integer" and isinstance(v, float) and v.is_integer():
            args[k] = int(v)
            continue
        if not isinstance(v, typ) or (isinstance(v, bool) and want != "boolean"):
            raise ToolError(f"argument '{k}' should be {want}, got {type(v).__name__}")
        if "enum" in props[k] and v not in props[k]["enum"]:
            raise ToolError(f"argument '{k}' must be one of {props[k]['enum']}")
    return args


class Agent:
    def __init__(self, llm, tools: list[Tool], system: str, finish_schema: dict, *,
                 finish_description: str = "End the run with your final answer.",
                 validate_final: Callable[[dict, list], list[str]] | None = None,
                 max_steps: int = 20, max_identical: int = 2, wrap_up_at: int = 2):
        self.llm, self.system = llm, system
        self.tools = {t.name: t for t in tools}
        self.finish = Tool("finish", finish_description, finish_schema, lambda **kw: kw)
        self.validate_final = validate_final or (lambda final, steps: [])
        self.max_steps, self.max_identical, self.wrap_up_at = max_steps, max_identical, wrap_up_at

    def _budget(self, used: dict) -> dict:
        b = {"steps": self.steps_left}
        for t in self.tools.values():
            if t.budget is not None:
                b[t.name] = t.budget - used.get(t.name, 0)
        return b

    def _execute(self, name: str, raw: str, used: dict) -> Any:
        if name not in self.tools:
            raise ToolError(f"unknown tool '{name}'. Available: {list(self.tools) + ['finish']}")
        tool = self.tools[name]
        try:
            args = json.loads(raw) if raw and raw.strip() else {}
        except json.JSONDecodeError as e:
            raise ToolError(f"arguments were not valid JSON: {e.msg}") from e
        args = check_args(tool.parameters, args)
        if tool.budget is not None and used.get(name, 0) >= tool.budget:
            raise ToolError(f"budget for {name} used up ({tool.budget}). Work with what you have "
                            "or call finish.")
        used[name] = used.get(name, 0) + 1
        return tool.func(**args)

    def run(self, goal: str, trace_dir: str | Path | None = "runs") -> RunResult:
        t_start = time.perf_counter()
        res = RunResult(run_id=time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4], goal=goal,
                        model=getattr(self.llm, "model", "?"), stop_reason="max_steps")
        schemas = [t.schema() for t in self.tools.values()] + [self.finish.schema()]
        msgs = [{"role": "system", "content": self.system},
                {"role": "user", "content": f"{goal}\n\n(Step budget: {self.max_steps}.)"}]
        counts: dict[tuple, int] = {}
        used: dict[str, int] = {}
        provider_errors = 0
        calls0, tokens0 = getattr(self.llm, "calls", 0), getattr(self.llm, "tokens", 0)

        for n in range(1, self.max_steps + 1):
            self.steps_left = self.max_steps - n
            last = n == self.max_steps
            if n == self.max_steps - self.wrap_up_at:
                msgs.append({"role": "user", "content": f"Only {self.wrap_up_at} steps left. "
                             "Call finish next with your best answer from the evidence you have."})
            r = self.llm.chat(msgs, schemas, tool_choice="finish" if last else "required")
            if r.get("error"):
                provider_errors += 1
                if provider_errors >= 3:
                    res.stop_reason = "provider_error"
                    break
                msgs.append({"role": "user", "content": "Your last tool call was rejected by the "
                             "API (malformed call or request too large). Try again, simply."})
                continue
            calls = r.get("tool_calls") or []
            msgs.append({"role": "assistant", "content": r.get("content") or "",
                         **({"tool_calls": [{"id": c["id"], "type": "function",
                                             "function": {"name": c["name"], "arguments": c["arguments"]}}
                                            for c in calls]} if calls else {})})
            if not calls:
                msgs.append({"role": "user", "content": "Call a tool, or call finish."})
                continue
            done = False
            for c in calls:
                t0 = time.perf_counter()
                if c["name"] == "finish":
                    try:
                        final = check_args(self.finish.parameters, json.loads(c["arguments"] or "{}"))
                        errors = self.validate_final(final, res.steps)
                    except (json.JSONDecodeError, ToolError) as e:
                        final, errors = {}, [str(e)]
                    if errors and not last:
                        payload, ok = {"error": "final answer rejected", "problems": errors}, False
                    else:
                        res.final, res.final_errors = final, errors
                        res.stop_reason, payload, ok, done = "finish", {"ok": True}, not errors, True
                else:
                    key = (c["name"], c["arguments"])
                    counts[key] = counts.get(key, 0) + 1
                    if counts[key] > self.max_identical:
                        res.stop_reason, done = "loop", True
                        payload, ok = {"error": "same call repeated; run stopped"}, False
                    else:
                        try:
                            out = self._execute(c["name"], c["arguments"], used)
                            payload, ok = {"result": out, "budget_left": self._budget(used)}, True
                        except ToolError as e:
                            payload, ok = {"error": str(e), "budget_left": self._budget(used)}, False
                        except Exception as e:  # a bug or a network failure is data, not a crash
                            payload, ok = {"error": f"{type(e).__name__}: {str(e)[:300]}"}, False
                text = json.dumps(payload, default=str)
                msgs.append({"role": "tool", "tool_call_id": c["id"], "content": text})
                res.steps.append(Step(n, c["name"], c["arguments"], ok, text[:8000],
                                      round(time.perf_counter() - t0, 3)))
            if done:
                break

        res.llm_calls = getattr(self.llm, "calls", 0) - calls0
        res.tokens = getattr(self.llm, "tokens", 0) - tokens0
        res.seconds = round(time.perf_counter() - t_start, 2)
        res.messages = msgs
        if trace_dir:
            d = Path(trace_dir)
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{res.run_id}.json").write_text(json.dumps(asdict(res), indent=1, default=str))
        return res
