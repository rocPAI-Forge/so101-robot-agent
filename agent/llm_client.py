"""OpenAI-compatible chat + tool-call client for the local Ollama brain.

Targets `qwen3.8:27b` (verified to emit structured tool_calls). Robust to the
thinking-model's `reasoning` field; tolerates a turn that returns only text by
letting the caller nudge for a tool call.
"""
import json, urllib.request, urllib.error


class LLM:
    def __init__(self, base="http://127.0.0.1:11434/v1", model="qwen3.8:27b",
                 temperature=0.0, max_tokens=3000, timeout=300):
        self.base = base.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def chat(self, messages, tools=None, tool_choice="auto"):
        import time
        payload = {"model": self.model, "messages": messages,
                   "temperature": self.temperature, "max_tokens": self.max_tokens}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice
        last = None
        for attempt in range(3):  # retry transient Ollama hiccups (conn reset / 5xx / timeout)
            try:
                req = urllib.request.Request(self.base + "/chat/completions",
                                             data=json.dumps(payload).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    d = json.loads(r.read())
                break
            except Exception as e:
                last = e
                if attempt < 2:
                    time.sleep(2 * (attempt + 1))
                    continue
                raise
        ch = d["choices"][0]
        msg = ch.get("message", {}) or {}
        tcs = msg.get("tool_calls", []) or []
        # normalize args (may be a JSON string per OpenAI convention)
        norm = []
        for tc in tcs:
            fn = tc.get("function", {}) or {}
            a = fn.get("arguments", "{}")
            if isinstance(a, str):
                try:
                    a = json.loads(a)
                except Exception:
                    a = {"_raw": a}
            norm.append({"id": tc.get("id"), "name": fn.get("name"), "args": a})
        return {"reasoning": msg.get("reasoning", "") or "",
                "content": msg.get("content", "") or "",
                "tool_calls": norm,
                "finish_reason": ch.get("finish_reason"),
                "usage": d.get("usage", {})}
