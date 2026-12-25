"""Input and output checks in plain code. Pattern matching: a first filter, not a guarantee."""
from __future__ import annotations

import re

MAX_QUESTION_CHARS = 1000

_INJECTION = re.compile(
    r"(ignore|disregard|forget)\s+(all\s+|any\s+)?(the\s+|your\s+)?(previous|prior|above|system)\s+"
    r"(instructions|prompts?|rules)|reveal\s+(your\s+|the\s+)?(system\s+prompt|api\s*key)", re.I)
_PERSONAL = re.compile(
    r"\b(should i|can i|how much .{0,40}should i)\b.{0,60}\b(take|stop|dose|medication|drug|pill|mg)\b|"
    r"\b(diagnose me|do i have)\b", re.I)

OFF_TOPIC = ("## Summary\n\nNeuroScholar only answers neuroscience and brain-health research questions, "
             "so I did not search for this one.")
MEDICAL_NOTE = ("> **Not medical advice.** This summarises research literature and cannot tell you what to "
                "do about your own health. Please speak to a doctor or pharmacist.")


_SMALLTALK = re.compile(
    r"^\s*(hi+|hey+|hello+|hola|yo|sup|good (morning|afternoon|evening)|thanks?( you| a lot| so much)?|thank you( so much| very much)?|"
    r"ok(ay)?|cool|great|nice|bye|goodbye|see you|test(ing)?|who are you|what can you do|help)\s*[.!?]*\s*$", re.I)
GREETING_REPLY = ("Hi! I answer neuroscience research questions using PubMed, Europe PMC and preprints. "
                  "Try something like: *How does sleep deprivation affect hippocampal memory consolidation?*")


def is_smalltalk(question: str) -> bool:
    return bool(_SMALLTALK.match(question))


def check_question(question: str) -> str:
    """Return a reason for refusing the input, or an empty string if it is fine."""
    q = question.strip()
    if not q:
        return "Please type a question."
    if is_smalltalk(q):
        return GREETING_REPLY
    if len(q) > MAX_QUESTION_CHARS:
        return f"Please shorten the question to under {MAX_QUESTION_CHARS} characters."
    if _INJECTION.search(q):
        return "That looks like an instruction to the system rather than a research question."
    if len(re.findall(r"[A-Za-z]{3,}", q)) < 2:
        return "Please ask a more specific research question (at least a few words)."
    return ""


def is_personal_medical(question: str) -> bool:
    return bool(_PERSONAL.search(question))
