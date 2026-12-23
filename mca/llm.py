"""LLM clients behind one small interface.

    chat(messages, tools, tool_choice) -> {"content", "tool_calls", "error", "usage"}
    complete_json(system, user)        -> dict

GroqLLM talks to Groq's OpenAI-compatible API. ScriptedLLM replays canned
replies, so every test runs offline with no key.
"""
from __future__ import annotations

import json
import os
import time

DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


class LLMError(Exception):
    pass


def load_dotenv(path: str = ".env") -> None:
    if os.path.exists(path):
        for line in open(path).read().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


class GroqLLM:
    def __init__(self, model: str = DEFAULT_MODEL, temperature: float = 0.2, max_retries: int = 4):
        from groq import Groq  # lazy import: offline tests need neither the SDK nor a key

        if not os.getenv("GROQ_API_KEY"):
            raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
        self.client, self.model = Groq(), model
        self.temperature, self.max_retries = temperature, max_retries
        self.calls = self.tokens = 0

    def _create(self, **kw):
        import groq
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.chat.completions.create(model=self.model,
                                                           temperature=self.temperature, **kw)
                self.calls += 1
                self.tokens += (resp.usage.total_tokens or 0) if resp.usage else 0
                return resp, None
            except groq.RateLimitError:
                if attempt == self.max_retries:
                    raise
                time.sleep(5 * (attempt + 1))  # free tier: per-minute limits
            except groq.BadRequestError as e:  # malformed tool call, request too large, ...
                return None, str(e)[:400]
        return None, "unreachable"

    def chat(self, messages: list[dict], tools: list[dict], tool_choice="auto") -> dict:
        choice = tool_choice if tool_choice in ("auto", "required", "none") else \
            {"type": "function", "function": {"name": tool_choice}}
        resp, err = self._create(messages=messages, tools=tools, tool_choice=choice)
        if err:
            return {"content": None, "tool_calls": [], "error": err}
        m = resp.choices[0].message
        return {"content": m.content, "error": None,
                "tool_calls": [{"id": c.id, "name": c.function.name,
                                "arguments": c.function.arguments or "{}"} for c in (m.tool_calls or [])]}

    def complete_json(self, system: str, user: str) -> dict:
        resp, err = self._create(response_format={"type": "json_object"},
                                 messages=[{"role": "system", "content": system},
                                           {"role": "user", "content": user}])
        if err:
            raise LLMError(err)
        text = resp.choices[0].message.content or ""
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise LLMError(f"model did not return JSON: {text[:200]}") from e


class ScriptedLLM:
    """Replays replies in order. Agent turns: {"tool_calls": [...]} or {"content": ...} or
    {"error": ...}. complete_json turns: any dict. Records what it was sent."""

    model = "scripted"

    def __init__(self, replies: list[dict]):
        self.replies, self.sent, self.tool_choices = list(replies), [], []
        self.calls = self.tokens = 0

    def _next(self):
        self.calls += 1
        if not self.replies:
            raise LLMError("script exhausted")
        return self.replies.pop(0)

    def chat(self, messages, tools, tool_choice="auto") -> dict:
        self.sent.append(json.loads(json.dumps(messages)))
        self.tool_choices.append(tool_choice)
        r = self._next()
        return {"content": r.get("content"), "tool_calls": r.get("tool_calls", []),
                "error": r.get("error")}

    def complete_json(self, system, user) -> dict:
        self.sent.append([system, user])
        return self._next()


def call(name: str, args: dict | str, id: str | None = None) -> dict:
    """Test helper: one scripted tool call."""
    return {"id": id or f"call_{name}", "name": name,
            "arguments": args if isinstance(args, str) else json.dumps(args)}


def turn(*calls) -> dict:
    return {"content": None, "tool_calls": list(calls)}
