"""Test doubles: a scripted chat model and in-memory searchers (no network, no API key)."""
from __future__ import annotations

import json
import re

from langchain_core.messages import AIMessage

from neuroscholar.cache import PaperCache
from neuroscholar.config import Settings
from neuroscholar.graph import ResearchAgent
from neuroscholar.llm import LLMClient
from neuroscholar.tools import Paper, Searcher

KEYS = {
    "planner": "research librarian",
    "grader": "grade search results",
    "rewriter": "NEW PubMed-style queries",
    "synth": "scientific writer",
    "critic": "strict fact-checker",
}

GOOD_DRAFT = (
    "## Summary\n\nSleep supports memory consolidation in the hippocampus [1]. "
    "Replay during slow-wave sleep appears important [2, 3].\n\n"
    "## Key findings\n\n- Sleep deprivation impairs encoding [1].\n- Spindles correlate with retention [3].\n\n"
    "## Limitations and open questions\n\nOnly abstracts were reviewed [2]."
)


class FakeChat:
    """Looks at the system prompt to decide which scripted reply to give."""

    def __init__(self, handlers: dict | None = None):
        self.calls: list[tuple[str, str, str]] = []   # (role, system, user)
        self.handlers = {**default_handlers(), **(handlers or {})}

    def invoke(self, messages):
        system, user = messages[0].content, messages[1].content
        role = next((r for r, k in KEYS.items() if k in system), "unknown")
        self.calls.append((role, system, user))
        handler = self.handlers[role]
        if isinstance(handler, list):          # consumed in order, last one repeats
            out = handler.pop(0) if len(handler) > 1 else handler[0]
        else:
            out = handler
        if callable(out):
            out = out(user)
        if isinstance(out, Exception):
            raise out
        return AIMessage(content=out, usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120})

    def roles(self) -> list[str]:
        return [c[0] for c in self.calls]


def _grade_all(user: str) -> str:
    nums = [int(n) for n in re.findall(r"^\[(\d+)\] ", user, re.M)]
    return json.dumps({"grades": [{"n": n, "score": 3} for n in nums]})


def grade_by_keyword(keyword: str):
    def grade(user: str) -> str:
        grades = []
        for m in re.finditer(r"^\[(\d+)\] (.*)$", user, re.M):
            grades.append({"n": int(m.group(1)), "score": 3 if keyword in m.group(2).lower() else 0})
        return json.dumps({"grades": grades})
    return grade


def default_handlers() -> dict:
    return {
        "planner": json.dumps({
            "standalone_question": "How does sleep affect hippocampal memory consolidation?",
            "sub_questions": ["What does sleep do to memory?", "Which sleep stages matter?"],
            "queries": ["sleep hippocampus memory consolidation", "slow wave sleep memory replay"],
        }),
        "grader": _grade_all,
        "rewriter": json.dumps({"queries": ["sleep memory hippocampus"]}),
        "synth": GOOD_DRAFT,
        "critic": json.dumps({"verdict": "pass", "unsupported_claims": [], "feedback": ""}),
    }


def relevant_papers() -> list[Paper]:
    base = [
        ("Sleep and hippocampal memory consolidation", "Sleep supports consolidation of declarative memory by "
         "hippocampal replay during slow-wave sleep in humans and rodents, strengthening cortical memory traces."),
        ("Slow-wave sleep replay stabilises memory", "Replay of hippocampal ensembles during slow-wave sleep predicts "
         "later memory performance, indicating an active role for sleep in memory stabilisation."),
        ("Sleep spindles predict memory retention", "Thalamocortical sleep spindle density correlated with overnight "
         "memory retention in healthy adults, supporting a role of sleep spindles in consolidation."),
        ("Sleep deprivation impairs memory encoding", "One night of sleep deprivation reduced hippocampal activity "
         "and impaired encoding of new memories in a controlled human fMRI study."),
    ]
    return [Paper(uid=f"PMID:{1000 + i}", title=t, abstract=a, authors="Smith J, Doe A, Lee K, Wu H",
                  journal="Journal of Sleep Research", year="2020", pmid=str(1000 + i),
                  url=f"https://pubmed.ncbi.nlm.nih.gov/{1000 + i}/") for i, (t, a) in enumerate(base)]


def irrelevant_papers() -> list[Paper]:
    return [Paper(uid=f"PMID:{2000 + i}", title=f"Retinal ganglion cell topology study {i}",
                  abstract="We describe retinal ganglion cell layout in mouse and its relation to visual memory "
                           "tasks using two-photon imaging of retinal tissue samples.",
                  authors="Roe R", journal="Vision Res", year="2019", pmid=str(2000 + i),
                  url=f"https://pubmed.ncbi.nlm.nih.gov/{2000 + i}/") for i in range(3)]


def make_searchers(fn=None, preprint_fn=None) -> list[Searcher]:
    fn = fn or (lambda q, n: relevant_papers())
    searchers = [Searcher("PubMed", fn), Searcher("Europe PMC", lambda q, n: [])]
    if preprint_fn:
        searchers.append(Searcher("Preprints", preprint_fn, preprint=True))
    return searchers


def make_agent(chat: FakeChat | None = None, searchers=None, **settings_kw) -> tuple[ResearchAgent, FakeChat]:
    chat = chat or FakeChat()
    settings = Settings(**settings_kw)
    agent = ResearchAgent(LLMClient(chat=chat), searchers or make_searchers(), PaperCache(":memory:"), settings)
    return agent, chat
