"""
SHAP first, LLM second: a local language model rewrites the SHAP explanation
as readable paragraphs.

The order matters. XGBoost makes the prediction and SHAP computes why; only
then is a fixed list of facts, every one read off the SHAP values, handed to
a model running locally under Ollama (https://ollama.com). The LLM is a
writer, not a judge: it never sees the raw answers, never changes the
prediction, and is told to use nothing but those facts.

Safeguards, so the text stays a faithful SHAP explanation:

  * Only facts go out: category, confidence, the top SHAP drivers in plain
    words, their share of the evidence. No name and no student ID; and
    Ollama runs on this machine, so nothing leaves it.
  * temperature 0 and a fixed seed, so the same facts give the same text.
  * Every number in the reply must appear in the facts. If one does not,
    the model gets one retry; after that, or if Ollama is not running, the
    standard template narrative is used and the report says so.
  * The facts sent and the text returned are both kept in the JSON report,
    so a reviewer can check one against the other.

Settings (environment variables):
    OLLAMA_MODEL   model to use (default: llama3.2; install with
                   `ollama pull llama3.2`)
    OLLAMA_HOST    where Ollama listens (default: http://localhost:11434)
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
TIMEOUT_SECONDS = 180

SYSTEM_PROMPT = """\
You are a career guidance counselor at a university. You explain to a \
fourth-year computing student why a machine-learning model recommended a \
work category for them.

Rules:
- Use ONLY the facts given. Do not add reasons, job titles, advice or \
numbers that are not in the facts.
- Copy every number exactly as written in the facts, with the words that go \
with it (a category "at 3%" is at 3%, not 3% behind).
- Do not compare answers with each other, do not call a score high or low, \
and do not say why an answer matters for a job unless a fact says so.
- Describe how decisive the result is using the "How decisive" fact; do not \
exaggerate it.
- Write 3 to 5 short paragraphs of plain English, addressed to the student \
as "you". No headings, no bullet points, no lists.
- End with one sentence saying this explanation comes from the SHAP values \
of the model."""


# --------------------------------------------------------------------------- #
# Facts: everything the LLM may say, computed from SHAP
# --------------------------------------------------------------------------- #
def build_facts(explanation, top_n: int = 5, negative_n: int = 3) -> list[str]:
    from .explain import _group_phrase, describe_value_human

    category = explanation.predicted_category.upper()
    contributions = explanation.contributions
    positive = contributions[contributions["shap_value"] > 0] \
        .sort_values("shap_value", ascending=False)
    negative = contributions[contributions["shap_value"] < 0] \
        .sort_values("shap_value")
    positive_total = float(positive["shap_value"].sum())
    negative_total = float(-negative["shap_value"].sum())

    facts = [f"Recommended work category: {category}, with {explanation.confidence:.0%} confidence."]

    runner_up = explanation.runner_up()
    if runner_up:
        lead = (explanation.confidence - runner_up[1]) * 100
        decisive = ("a close call" if lead < 15 else
                    "a clear lead" if lead < 40 else "a strong lead")
        facts.append(f"Second-closest category: {runner_up[0].upper()}, at {runner_up[1]:.0%}.")
        facts.append(f"How decisive: {decisive} for {category} over {runner_up[0].upper()}.")

    for _, row in positive.head(top_n).iterrows():
        share = float(row["shap_value"]) / positive_total
        facts.append(
            f"Answer supporting {category}: {row['pretty_name']} "
            f"({describe_value_human(row['feature'], row['raw_value'])}); "
            f"{share:.0%} of the supporting evidence.")
    if len(positive) > top_n:
        facts.append(f"{len(positive) - top_n} other answers also supported {category}, each by less.")

    for _, row in negative.head(negative_n).iterrows():
        facts.append(
            f"Answer pulling away from {category}: {row['pretty_name']} "
            f"({describe_value_human(row['feature'], row['raw_value'])}).")
    if positive_total > 0 and len(negative):
        facts.append(f"All answers pulling away, added together, were {negative_total / positive_total:.0%} "
                     f"as large as all answers supporting {category}.")

    grouped: dict[str, float] = {}
    for _, row in contributions.iterrows():
        phrase = _group_phrase(row["feature"])
        grouped[phrase] = grouped.get(phrase, 0.0) + abs(float(row["shap_value"]))
    total = sum(grouped.values())
    if total > 0:
        ranked = sorted(grouped.items(), key=lambda kv: kv[1], reverse=True)[:3]
        facts.append("Where the evidence came from: " +
                     ", ".join(f"{v / total:.0%} from {phrase}" for phrase, v in ranked) + ".")

    contrast = explanation.contrast_with_runner_up()
    if contrast is not None:
        pretty, _, other = contrast
        facts.append(f"The answer that most separated {category} from {other.upper()}: {pretty}.")
    return facts


# --------------------------------------------------------------------------- #
# Checking the reply
# --------------------------------------------------------------------------- #
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def unsupported_numbers(text: str, facts: list[str]) -> list[str]:
    """Numbers in `text` that appear nowhere in `facts`."""
    allowed = set(_NUMBER.findall(" ".join(facts)))
    return sorted(set(_NUMBER.findall(text)) - allowed)


def _paragraphs(text: str) -> list[str]:
    text = re.sub(r"[*#_`]", "", text)
    return [" ".join(p.split()) for p in re.split(r"\n\s*\n", text) if p.strip()]


# --------------------------------------------------------------------------- #
# Ollama
# --------------------------------------------------------------------------- #
def _chat(messages: list[dict]) -> str:
    body = json.dumps({
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0, "seed": 42},
    }).encode()
    request = urllib.request.Request(f"{HOST}/api/chat", data=body,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        return json.load(response)["message"]["content"]


def _ask(facts: list[str], category: str) -> tuple[list[str] | None, str]:
    """(paragraphs, problem). paragraphs is None when the reply failed a check."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Facts:\n" + "\n".join(f"- {f}" for f in facts)},
    ]
    problem = ""
    for _ in range(2):  # one retry, with the problem pointed out
        reply = _chat(messages)
        bad = unsupported_numbers(reply, facts)
        if bad:
            problem = f"it used numbers not in the SHAP facts ({', '.join(bad)})"
        elif category.lower() not in reply.lower():
            problem = f"it did not name the recommended category ({category})"
        else:
            return _paragraphs(reply), ""
        messages += [
            {"role": "assistant", "content": reply},
            {"role": "user", "content": f"Rewrite it: {problem}. Use only the facts given."},
        ]
    return None, problem


def narrate(explanation, top_n: int = 5, negative_n: int = 3) -> list[str]:
    """LLM paragraphs for one student, or the template narrative if that fails.

    The outcome is kept on explanation.llm_record, so the model is asked
    once per student however many times the narrative is shown.
    """
    if explanation.llm_record is not None:
        return explanation.llm_record["paragraphs"]

    from .explain import _narrate_student_human

    if explanation.contributions.empty:
        return _narrate_student_human(explanation, top_n=top_n, negative_n=negative_n)

    category = explanation.predicted_category.upper()
    facts = build_facts(explanation, top_n=top_n, negative_n=negative_n)
    paragraphs, problem = None, ""
    try:
        paragraphs, problem = _ask(facts, category)
    except urllib.error.HTTPError as exc:
        problem = (f"model '{MODEL}' is not installed (run: ollama pull {MODEL})"
                   if exc.code == 404 else f"Ollama returned HTTP {exc.code}")
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        problem = f"Ollama is not reachable at {HOST} ({getattr(exc, 'reason', exc)}); start it with: ollama serve"
    except (KeyError, ValueError) as exc:
        problem = f"unexpected reply from Ollama ({exc})"

    if paragraphs:
        note = (f"Written by the local model {MODEL} from the SHAP values; "
                f"every number was checked against them.")
    else:
        paragraphs = _narrate_student_human(explanation, top_n=top_n, negative_n=negative_n)
        note = f"LLM narration not used: {problem}. Showing the standard SHAP narrative."

    explanation.llm_record = {
        "model": MODEL,
        "used_llm": note.startswith("Written"),
        "note": note,
        "facts_sent": facts,
        "paragraphs": paragraphs,
    }
    return paragraphs


# --------------------------------------------------------------------------- #
# One-time setup: python main.py setup-llm
# --------------------------------------------------------------------------- #
_INSTALL_HELP = {
    "darwin": "Download the macOS app from https://ollama.com/download (or: brew install ollama)",
    "win32": "Download and run the Windows installer from https://ollama.com/download",
    "linux": "Run: curl -fsSL https://ollama.com/install.sh | sh",
}


def _server_up() -> bool:
    try:
        with urllib.request.urlopen(f"{HOST}/api/version", timeout=3):
            return True
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        return False


def _start_server() -> bool:
    """Start `ollama serve` in the background, if Ollama is installed."""
    import shutil
    import subprocess
    import sys
    import time

    binary = shutil.which("ollama")
    if binary is None:
        return False
    flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS} \
        if sys.platform == "win32" else {"start_new_session": True}
    subprocess.Popen([binary, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **flags)
    for _ in range(20):
        time.sleep(1)
        if _server_up():
            return True
    return False


def _pull_model() -> None:
    """Download MODEL through Ollama's API, printing progress."""
    request = urllib.request.Request(
        f"{HOST}/api/pull", data=json.dumps({"model": MODEL}).encode(),
        headers={"Content-Type": "application/json"})
    last = None
    with urllib.request.urlopen(request, timeout=3600) as response:
        for line in response:
            event = json.loads(line)
            if "error" in event:
                raise RuntimeError(event["error"])
            status = event.get("status", "")
            if event.get("total"):
                status += f" {100 * event.get('completed', 0) // event['total']}%"
            if status != last:
                print(f"\r    {status:<60}", end="", flush=True)
                last = status
    print()


def setup() -> bool:
    """Make the LLM narration ready to use. Returns True when it is."""
    import sys

    print(f"  1. Ollama server at {HOST}")
    if _server_up():
        print("     running")
    elif _start_server():
        print("     was not running; started it in the background")
    else:
        print("     NOT FOUND. Install Ollama first, then run this command again:")
        print("       " + _INSTALL_HELP.get(sys.platform, "See https://ollama.com/download"))
        return False

    print(f"  2. Model {MODEL} (about 2 GB the first time)")
    try:
        _pull_model()
    except (urllib.error.URLError, RuntimeError) as exc:
        print(f"     download failed: {exc}")
        return False

    print("  3. Test")
    try:
        reply = _chat([{"role": "user", "content": "Reply with the single word: ready"}])
    except (urllib.error.URLError, TimeoutError, ConnectionError, KeyError, ValueError) as exc:
        print(f"     failed: {exc}")
        return False
    print(f"     the model replied: {reply.strip()[:40]}")
    print("\n  Ready. Explanations are now written by the local LLM, e.g.: python main.py recommend")
    return True
