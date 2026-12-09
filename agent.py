"""LLM tool-use loop over the metabolic-modelling tools (Anthropic Messages API).

Not run in the development sandbox (no SDK / network there): test locally with
    pip install anthropic cobra
    export ANTHROPIC_API_KEY=...
    python agent.py "What happens to growth without oxygen?"
"""
from __future__ import annotations

import json
import os
import sys

from tools import TOOL_SPECS, Session, dispatch

SYSTEM = (
    "You are a metabolic-modelling assistant. Answer questions about the loaded model only by "
    "calling the tools; never guess numbers. Exchange reactions use negative flux for uptake, so "
    "check bounds with get_bounds before changing them. Reset between unrelated scenarios. "
    "Report growth values, the change vs wild type, and the key flux shifts, in a few sentences."
)


def run_agent(question: str, session: Session, client=None, model: str | None = None, max_steps: int = 10):
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    model = model or os.environ.get("CLAUDE_MODEL", "claude-sonnet-5-5")
    messages = [{"role": "user", "content": question}]
    trace = []
    for _ in range(max_steps):
        resp = client.messages.create(model=model, max_tokens=1500, system=SYSTEM,
                                      tools=TOOL_SPECS, messages=messages)
        messages.append({"role": "assistant", "content": resp.content})
        calls = [b for b in resp.content if b.type == "tool_use"]
        if not calls:
            return "".join(b.text for b in resp.content if b.type == "text"), trace
        results = []
        for c in calls:
            out = dispatch(session, c.name, c.input)
            trace.append({"tool": c.name, "input": c.input, "output": out})
            results.append({"type": "tool_result", "tool_use_id": c.id, "content": json.dumps(out)})
        messages.append({"role": "user", "content": results})
    return "Stopped: step limit reached.", trace


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What happens to growth without oxygen?"
    try:
        import cobra.io
        from cobra_adapter import from_cobra
        base = from_cobra(cobra.io.load_model("textbook"))  # E. coli core model
    except ImportError:
        from toy_model import build
        base = build()
    answer, trace = run_agent(question, Session(base))
    for t in trace:
        print("TOOL", t["tool"], t["input"])
    print("\n" + answer)
