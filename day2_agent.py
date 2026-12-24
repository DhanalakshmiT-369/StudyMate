"""
Day 2: an agent loop written by hand.

The loop:
  1. Send the conversation + a list of tools to the model.
  2. If the model asks for a tool, run it and send the result back.
  3. Repeat until the model gives a final answer (or we hit MAX_STEPS).

Uses the same .env as day1_llm.py (LLM_PROVIDER, LLM_API_KEY, LLM_MODEL).

Run:  python day2_agent.py
"""

import ast
import json
import operator
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

PROVIDERS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "groq": "https://api.groq.com/openai/v1",
}
provider = os.getenv("LLM_PROVIDER", "gemini").lower()
model = (os.getenv("LLM_MODEL") or "").removeprefix("models/")
if provider not in PROVIDERS or not os.getenv("LLM_API_KEY") or not model:
    sys.exit("Set LLM_PROVIDER, LLM_API_KEY and LLM_MODEL in .env first (see day1_llm.py).")

client = OpenAI(api_key=os.getenv("LLM_API_KEY"), base_url=PROVIDERS[provider])
MAX_STEPS = 6  # safety limit so a confused agent can't loop forever


# ---------------------------------------------------------------- tools
# A tool is just a normal Python function.

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def calculator(expression: str) -> str:
    """Safely evaluate arithmetic like '23 * 47 + 10' (no eval())."""
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("only numbers and + - * / ** % are allowed")
    try:
        return str(ev(ast.parse(expression, mode="eval").body))
    except Exception as e:
        return f"Error: {e}"


# Dummy notes for now. On Day 3 this becomes a real search over your PDFs.
FAKE_NOTES = {
    "deadlock": "OS notes p.42: Deadlock needs mutual exclusion, hold and wait, "
                "no preemption, and circular wait.",
    "paging": "OS notes p.58: Paging splits memory into fixed-size pages and frames, "
              "avoiding external fragmentation.",
    "normalization": "DBMS notes p.21: 3NF removes transitive dependencies on the key.",
}


def search_notes(query: str) -> str:
    """Look up a topic in the student's notes (fake for now)."""
    hits = [text for key, text in FAKE_NOTES.items() if key in query.lower()]
    return "\n".join(hits) if hits else "No matching notes found."


TOOL_FUNCTIONS = {"calculator": calculator, "search_notes": search_notes}

# The model never sees your code, only these descriptions.
# Good descriptions are what make it pick the right tool.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate an arithmetic expression. Use for ANY maths.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "e.g. '23 * 47 + 10'"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_notes",
            "description": "Search the student's course notes. Use for questions about OS, DBMS or CN topics.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "topic to look up"}},
                "required": ["query"],
            },
        },
    },
]


# ---------------------------------------------------------------- the loop
def run_agent(question: str) -> str:
    messages = [
        {"role": "system", "content": "You are a study assistant. Use tools when they help. "
                                      "When you use notes, mention the page number."},
        {"role": "user", "content": question},
    ]

    for step in range(1, MAX_STEPS + 1):
        resp = client.chat.completions.create(model=model, messages=messages, tools=TOOLS)
        msg = resp.choices[0].message

        # No tool requested -> this is the final answer.
        if not msg.tool_calls:
            return msg.content

        # Keep the model's own message in the history (exactly as returned).
        messages.append(msg.model_dump(exclude_none=True))

        for call in msg.tool_calls:
            name = call.function.name
            args = json.loads(call.function.arguments or "{}")
            func = TOOL_FUNCTIONS.get(name)
            result = func(**args) if func else f"Error: unknown tool '{name}'"
            print(f"  [step {step}] {name}({args}) -> {result}")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    return "Stopped: too many steps without a final answer."


if __name__ == "__main__":
    tests = [
        "What is 23 * 47 plus 10?",                         # should use calculator
        "What are the conditions for deadlock?",            # should use search_notes
        "What is paging, and what is 4096 / 512?",          # should use both
        "Say hello in one word.",                           # should use no tool
    ]
    for q in tests:
        print(f"\nQ: {q}")
        print(f"A: {run_agent(q)}")