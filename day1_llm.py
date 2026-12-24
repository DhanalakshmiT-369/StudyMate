"""
Day 1: your first LLM call, then structured JSON output.

Works with Gemini or Groq through their OpenAI-compatible APIs,
so switching provider is just a change in .env.

Run:  python day1_llm.py
"""

import json
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI, BadRequestError

load_dotenv()

PROVIDERS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "groq": "https://api.groq.com/openai/v1",
}

provider = os.getenv("LLM_PROVIDER", "gemini").lower()
api_key = os.getenv("LLM_API_KEY")
model = os.getenv("LLM_MODEL")

if provider not in PROVIDERS:
    sys.exit(f"LLM_PROVIDER must be one of {list(PROVIDERS)}, got '{provider}'")
if not api_key:
    sys.exit("LLM_API_KEY is missing. Add it to your .env file.")

client = OpenAI(api_key=api_key, base_url=PROVIDERS[provider])

# Model names change often, so if none is set we list what your key can use.
if not model:
    print(f"No LLM_MODEL set. Models available on your {provider} key:\n")
    for m in client.models.list():
        print("  ", m.id.removeprefix("models/"))
    sys.exit("\nPick one (a fast 'flash' or 'instant' model is ideal), "
             "add LLM_MODEL=<name> to .env, and run again.")

model = model.removeprefix("models/")


def explain_and_exit(err):
    """Print the provider's real error message instead of a bare '400'."""
    detail = getattr(err, "response", None)
    detail = detail.text if detail is not None else str(err)
    sys.exit(
        f"\nThe API rejected the request (model: '{model}').\n"
        f"Provider's message:\n{detail}\n\n"
        "Common fixes:\n"
        "  - Use a text chat model, e.g. LLM_MODEL=gemini-2.5-flash\n"
        "  - Check .env has no quotes or spaces: LLM_MODEL=gemini-2.5-flash"
    )


def ask(messages, json_mode=False):
    """Send a list of chat messages and return the reply text."""
    kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
    try:
        resp = client.chat.completions.create(model=model, messages=messages, **kwargs)
    except BadRequestError as err:
        if not json_mode:
            explain_and_exit(err)
        # Some models don't support JSON mode; the prompt still asks for JSON.
        try:
            resp = client.chat.completions.create(model=model, messages=messages)
        except BadRequestError as err2:
            explain_and_exit(err2)
    return resp.choices[0].message.content


def parse_json(text):
    """Turn the model's reply into a Python dict, tolerating ```json fences."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    return json.loads(text)


# ---------- Part 1: a plain call ----------
print("=== Part 1: plain answer ===")
reply = ask([
    {"role": "system", "content": "You are a helpful tutor for engineering students. Be brief."},
    {"role": "user", "content": "What is a deadlock in operating systems?"},
])
print(reply)


# ---------- Part 2: structured JSON ----------
# Agents need replies a program can read, not just prose.
print("\n=== Part 2: JSON answer ===")
system_prompt = """You are a tutor for engineering students.
Reply ONLY with a JSON object in exactly this shape:
{
  "answer": "a 2-3 sentence answer",
  "key_points": ["point 1", "point 2", "point 3"],
  "confidence": "high" | "medium" | "low"
}"""

raw = ask(
    [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "What are the four necessary conditions for deadlock?"},
    ],
    json_mode=True,
)

try:
    data = parse_json(raw)
except json.JSONDecodeError:
    sys.exit(f"The model didn't return valid JSON. Raw reply:\n{raw}")

print("Answer:    ", data["answer"])
print("Confidence:", data["confidence"])
print("Key points:")
for point in data["key_points"]:
    print("  -", point)