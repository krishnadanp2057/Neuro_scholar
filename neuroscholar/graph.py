"""The NeuroScholar agent, built with LangGraph.

    START -> planner -> retriever -> grader --(enough evidence)--> synthesizer -> critic
                 ^          ^           |                              ^           |
                 |          +-rewriter--+ (too little evidence)         +--revise---+
                 |                                                                  |
          (skipped when the user approved a plan)                       pass -> reporter -> END
"""
from __future__ import annotations

import operator
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any, Iterator, TypedDict

from langgraph.graph import END, START, StateGraph

from .cache import PaperCache
from . import guardrails
from .citations import extract_citations, finalize_citations, format_reference
from .config import Settings
from .grounding import ground
from .llm import LLMClient, LLMParseError
from .passages import build_context
from .prompts import (CRITIC_SYSTEM, CRITIC_USER, GRADER_SYSTEM, GRADER_USER, SYNTH_USER, NO_EVIDENCE_TEXT, PLANNER_SYSTEM,
                      REWRITER_SYSTEM, SYNTH_SYSTEM)
from .rank import mmr
from .retrieval import HybridIndex
from .routing import OFF_TOPIC_ROUTE, ROUTES, clean_route
from .tools import Paper, Searcher


class AgentState(TypedDict, total=False):
    # inputs
    question: str
    history: list[dict]
    results_per_query: int
    include_preprints: bool
    plan_approved: bool
    # plan
    standalone_question: str
    sub_questions: list[str]
    queries: list[str]
    route: str
    grounding: list[dict]
    # retrieval + grading
    candidates: list[dict]
    evidence: list[dict]
    rejected: list[str]
    graded_count: int
    rewrites: int
    search_failed: bool
    # writing + checking
    draft: str
    critique: dict
    critic_rounds: int
    # outputs
    answer: str
    references: list[dict]
    trace: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]


_ADDITIVE = ("trace", "warnings")


def merge_state(state: dict, update: dict) -> dict:
    """Apply a node's update to a state dict the same way LangGraph does."""
    merged = dict(state)
    for key, value in update.items():
        merged[key] = (merged.get(key, []) + value) if key in _ADDITIVE else value
    return merged


# ----------------------------------------------------------------------------- helpers
def _str_list(value: Any, limit: int = 200) -> list[str]:
    if not isinstance(value, list):
        return []
    seen, out = set(), []
    for item in value:
        text = str(item).strip()[:limit]
        if text and text.lower() not in seen:
            seen.add(text.lower())
            out.append(text)
    return out


def format_history(history: list[dict] | None, turns: int = 3) -> str:
    lines = []
    for turn in (history or [])[-turns:]:
        lines.append(f"Q: {turn.get('q', '')}\nA (summary): {str(turn.get('a', ''))[:500]}")
    return "\n\n".join(lines)


def plan_question(llm: LLMClient, question: str, history: list[dict] | None = None,
                  max_queries: int = 4) -> dict:
    hist = format_history(history)
    user = (f"Conversation so far:\n{hist}\n\nNew question: {question}" if hist
            else f"Question: {question}")
    try:
        data = llm.json(PLANNER_SYSTEM, user)
    except LLMParseError:
        data = {}
    standalone = str(data.get("standalone_question") or question).strip() or question
    return {
        "standalone_question": standalone,
        "route": clean_route(data.get("route")),
        "sub_questions": _str_list(data.get("sub_questions"))[:4] or [standalone],
        "queries": _str_list(data.get("queries"))[:max_queries] or [standalone],
    }


def _evidence_block(evidence: list[dict]) -> str:
    chunks = []
    for i, e in enumerate(evidence, 1):
        chunks.append(
            f"[{i}] {e['title']} — {e.get('authors', '')[:80]} ({e.get('journal', '')}, {e.get('year', '')})\n"
            + (f"Full-text passages: {e['context']}" if e.get("context_source") == "full text"
               else f"Abstract: {e.get('context') or e['abstract'][:1500]}"))
    return "\n\n".join(chunks)


# --------------------------------------------------------------------------- the graph
def build_graph(llm: LLMClient, searchers: list[Searcher], cache: PaperCache, settings: Settings,
                extras: dict):
    session_papers = extras.get("session_papers") or []
    embedder, reranker = extras.get("embedder"), extras.get("reranker")

    # ---- planner
    def planner(state: AgentState) -> dict:
        plan = plan_question(llm, state["question"], state.get("history"))
        return {**plan, "trace": [
            f"Planner: {len(plan['queries'])} search queries → " + " | ".join(plan["queries"])]}

    # ---- retriever
    def retriever(state: AgentState) -> dict:
        queries = state["queries"]
        n = state.get("results_per_query", settings.results_per_query)
        preprints = state.get("include_preprints", True)
        if settings.use_routing:
            preprints = preprints and ROUTES.get(state.get("route", "general"), True)
        active = [s for s in searchers if preprints or not s.preprint]
        jobs = [(s, q) for q in queries for s in active]

        def run(job):
            s, q = job
            try:
                return s.name, q, s.fn(q, n), None
            except Exception as exc:  # one failing source must not kill the run
                return s.name, q, [], str(exc)

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(run, jobs))

        fetched: list[Paper] = []
        errors: list[str] = []
        for name, q, papers, err in results:
            if err:
                errors.append(f"{name} failed for “{q}”: {err}")
            fetched.extend(papers)
        new = cache.upsert(fetched) if fetched else 0

        excluded = set(state.get("rejected", [])) | {e["uid"] for e in state.get("evidence", [])}
        allow_preprints = preprints
        session = [p for p in session_papers if p.uid not in excluded]   # this user's uploads
        pool_papers = session + [p for p in cache.all_papers() if p.uid not in excluded
                                 and (allow_preprints or p.source != "preprint")]
        index = HybridIndex(pool_papers, settings.use_dense, settings.dense_model)
        query_text = " ".join([state["standalone_question"], *state.get("sub_questions", []), *queries])
        k = settings.top_k_candidates
        hits = index.search(query_text, k=k * 2)
        rank_warnings: list[str] = []
        if reranker is not None and hits:
            try:
                scores = reranker.scores(state["standalone_question"],
                                         [f"{p.title}. {p.abstract}" for p, _ in hits])
                hits = [(p, s) for s, (p, _) in sorted(zip(scores, hits), key=lambda x: -x[0])]
            except Exception as exc:
                rank_warnings.append(f"Reranking failed, kept first-stage order: {str(exc)[:120]}")
        if settings.use_mmr:
            hits = [hits[i] for i in mmr([f"{p.title} {p.abstract}" for p, _ in hits], k)]
        else:
            hits = hits[:k]
        if session_papers:      # uploaded documents are always offered to the grader
            seen = {p.uid for p, _ in hits}
            hits = [(p, 0.0) for p in session_papers if p.uid not in excluded and p.uid not in seen] + hits
        candidates = [{**p.to_dict(), "retrieval_score": round(score, 4)} for p, score in hits]

        trace = (f"Retriever: {len(jobs)} searches → {len(fetched)} records ({new} new to cache); "
                 f"ranked {len(pool_papers)} papers → {len(candidates)} fresh candidates")
        warnings = list(errors) + rank_warnings
        if index.dense_error:
            warnings.append(index.dense_error)
        return {"candidates": candidates, "trace": [trace], "warnings": warnings,
                "search_failed": bool(errors) and not fetched}

    # ---- grader
    def grader(state: AgentState) -> dict:
        cands = state.get("candidates", [])
        evidence = list(state.get("evidence", []))
        rejected = list(state.get("rejected", []))
        if not cands:
            return {"trace": ["Grader: no new candidates to grade"]}

        listing = "\n\n".join(
            f"[{i}] {c['title']} ({c.get('year', '')})\n{c['abstract'][:700]}" for i, c in enumerate(cands, 1))
        user = GRADER_USER.format(question=state["standalone_question"], papers=listing)
        warnings: list[str] = []
        try:
            data = llm.json(GRADER_SYSTEM, user)
            grades: dict[int, int] = {}
            for g in data.get("grades", []):
                try:
                    grades[int(g["n"])] = max(0, min(3, int(g["score"])))
                except (KeyError, TypeError, ValueError):
                    continue
            if not grades:
                raise LLMParseError("empty grades")
        except LLMParseError:
            grades = {i: (2 if i <= 6 else 0) for i in range(1, len(cands) + 1)}
            warnings.append("Relevance grader returned unusable output; fell back to the top-ranked papers.")

        merged = {e["uid"]: e for e in evidence}
        relevant = 0
        for i, c in enumerate(cands, 1):
            score = grades.get(i, 0)
            if score >= 2:
                merged[c["uid"]] = {**c, "grade": score}
                relevant += 1
            else:
                rejected.append(c["uid"])
        evidence = sorted(merged.values(), key=lambda e: (-e["grade"], -e.get("retrieval_score", 0)))
        evidence = evidence[: settings.max_evidence]
        return {
            "evidence": evidence, "rejected": rejected,
            "graded_count": state.get("graded_count", 0) + len(cands),
            "trace": [f"Grader: {relevant}/{len(cands)} candidates relevant → evidence pool of {len(evidence)}"],
            "warnings": warnings,
        }

    def route_after_grader(state: AgentState) -> str:
        enough = len(state.get("evidence", [])) >= settings.min_relevant
        exhausted = state.get("rewrites", 0) >= settings.max_rewrites
        if enough or exhausted or state.get("search_failed"):
            return "synthesize"
        return "rewrite"

    # ---- rewriter
    def rewriter(state: AgentState) -> dict:
        previous = state["queries"]
        have = "; ".join(e["title"] for e in state.get("evidence", [])[:5]) or "none yet"
        user = (f"Question: {state['standalone_question']}\nEarlier queries: {previous}\n"
                f"Relevant papers found so far: {have}")
        try:
            new = _str_list(llm.json(REWRITER_SYSTEM, user).get("queries"))[:3]
        except LLMParseError:
            new = []
        new = [q for q in new if q.lower() not in {p.lower() for p in previous}]
        if not new:  # deterministic fallback: shorter, broader query
            words = state["standalone_question"].rstrip("?").split()
            new = [" ".join(words[: max(4, len(words) // 2)])]
        return {"queries": new, "rewrites": state.get("rewrites", 0) + 1,
                "trace": [f"Rewriter (attempt {state.get('rewrites', 0) + 1}): too little evidence → " + " | ".join(new)]}

    # ---- passages: pick the text of each evidence paper the writer will see
    def passages(state: AgentState) -> dict:
        evidence = state.get("evidence", [])
        if not evidence:
            return {}
        query = " ".join([state["standalone_question"], *state.get("sub_questions", [])])
        enriched, warnings, line = build_context(
            evidence, query, settings, fetcher=extras.get("fetcher"), embedder=embedder,
            store=extras.get("store"), reranker=reranker, uploads=extras.get("session_chunks"),
            upload_store=extras.get("upload_store"))
        return {"evidence": enriched, "warnings": warnings, "trace": [line]}

    # ---- synthesizer
    def synthesizer(state: AgentState) -> dict:
        evidence = state.get("evidence", [])
        if not evidence:
            return {"draft": NO_EVIDENCE_TEXT,
                    "trace": ["Synthesizer: no relevant evidence found — returning an honest 'insufficient evidence' answer"]}
        user = SYNTH_USER.format(question=state["standalone_question"],
                                 sub_questions=state.get("sub_questions", []),
                                 evidence=_evidence_block(evidence))
        critique = state.get("critique") or {}
        revising = critique.get("verdict") == "revise" and state.get("draft")
        if revising:
            user += (f"\n\nYour previous draft:\n{state['draft']}\n\nA fact-checker found problems: "
                     f"{critique.get('feedback', '')} Unsupported claims: {critique.get('unsupported_claims', [])}\n"
                     "Rewrite the answer so every claim is supported by the cited evidence.")
        draft = llm.invoke(SYNTH_SYSTEM, user)
        return {"draft": draft, "trace": [
            f"Synthesizer: {'revised' if revising else 'wrote'} a draft from {len(evidence)} papers"]}

    # ---- critic
    def critic(state: AgentState) -> dict:
        evidence, draft = state.get("evidence", []), state.get("draft", "")
        rounds = state.get("critic_rounds", 0) + 1
        if not evidence:
            return {"critique": {"verdict": "pass", "unsupported_claims": [], "feedback": "", "checked": False},
                    "critic_rounds": rounds, "trace": ["Critic: skipped (no evidence)"]}

        issues: list[str] = []
        cited = extract_citations(draft)
        invalid = sorted(n for n in cited if not 1 <= n <= len(evidence))
        if not cited:
            issues.append("The answer has no [n] citations.")
        if invalid:
            issues.append(f"Citation numbers {invalid} do not exist in the evidence list.")

        unsupported: list[str] = []
        feedback, checked, llm_verdict = "", True, "pass"
        try:
            data = llm.json(CRITIC_SYSTEM,
                            CRITIC_USER.format(answer=draft, evidence=_evidence_block(evidence)))
            llm_verdict = str(data.get("verdict", "pass")).lower()
            unsupported = _str_list(data.get("unsupported_claims"))
            feedback = str(data.get("feedback", "")).strip()
        except LLMParseError:
            checked = False

        verdict = "revise" if (issues or llm_verdict == "revise") else "pass"
        critique = {"verdict": verdict, "unsupported_claims": unsupported,
                    "feedback": " ".join([*issues, feedback]).strip(), "checked": checked}
        note = ("automated claim check unavailable" if not checked
                else f"{len(unsupported)} unsupported claim(s)" if verdict == "revise" else "all claims supported")
        return {"critique": critique, "critic_rounds": rounds,
                "trace": [f"Critic (round {rounds}): {verdict.upper()} — {note}"]}

    def route_after_critic(state: AgentState) -> str:
        if state["critique"]["verdict"] == "revise" and state.get("critic_rounds", 0) <= settings.max_critic_rounds:
            return "revise"
        return "finish"

    # ---- reporter
    def reporter(state: AgentState) -> dict:
        evidence = state.get("evidence", [])
        body, order = finalize_citations(state.get("draft", ""), len(evidence))
        parts = [body.strip()]
        references: list[dict] = []

        if order:
            references = [{"n": i + 1, "paper": evidence[o - 1]} for i, o in enumerate(order)]
            parts.append("## References\n\n" + "\n".join(format_reference(r["paper"], r["n"]) for r in references))
        elif evidence:
            references = [{"n": i + 1, "paper": e} for i, e in enumerate(evidence)]
            parts.append("## Sources considered (not cited inline)\n\n" +
                         "\n".join(format_reference(r["paper"], r["n"]) for r in references))

        critique = state.get("critique", {})
        if evidence and critique.get("verdict") == "revise":
            bullets = [f"- {c}" for c in critique.get("unsupported_claims", [])]
            if critique.get("feedback"):
                bullets.append(f"- Fact-checker feedback: {critique['feedback']}")
            parts.append("## Verification notes\n\nThe automated fact-checker still had concerns after "
                         "revision, so treat the affected statements with caution:\n\n" + "\n".join(bullets))
        elif evidence and critique.get("checked") is False:
            parts.append("## Verification notes\n\nThe automated claim check could not run for this answer; "
                         "citations were validated, but claims were not independently checked.")
        grounding = ground(body, {r["n"]: r["paper"].get("context") or r["paper"]["abstract"]
                                  for r in references}) if order else []
        if guardrails.is_personal_medical(state.get("question", "")):
            parts.insert(0, guardrails.MEDICAL_NOTE)
        return {"answer": "\n\n".join(parts), "references": references, "grounding": grounding,
                "trace": [f"Reporter: validated citations → {len(references)} reference(s) listed"]}

    # ---- wiring
    # ---- guard: input checks and off-topic refusal
    def refuse(state: AgentState) -> dict:
        reason = guardrails.check_question(state["question"])
        return {"answer": reason or guardrails.OFF_TOPIC, "references": [], "evidence": [],
                "trace": ["Guardrail: request refused, nothing was searched"]}

    def route_start(state: AgentState) -> str:
        if guardrails.check_question(state["question"]):
            return "refuse"
        return "retriever" if state.get("plan_approved") else "planner"

    def route_after_planner(state: AgentState) -> str:
        return "refuse" if settings.use_routing and state.get("route") == OFF_TOPIC_ROUTE else "retriever"

    g = StateGraph(AgentState)
    for name, fn in [("planner", planner), ("retriever", retriever), ("grader", grader),
                     ("rewriter", rewriter), ("passages", passages), ("refuse", refuse),
                     ("synthesizer", synthesizer),
                     ("critic", critic), ("reporter", reporter)]:
        g.add_node(name, fn)
    g.add_conditional_edges(START, route_start,
                            {"planner": "planner", "retriever": "retriever", "refuse": "refuse"})
    g.add_conditional_edges("planner", route_after_planner, {"retriever": "retriever", "refuse": "refuse"})
    g.add_edge("refuse", END)
    g.add_edge("retriever", "grader")
    g.add_conditional_edges("grader", route_after_grader, {"rewrite": "rewriter", "synthesize": "passages"})
    g.add_edge("passages", "synthesizer")
    g.add_edge("rewriter", "retriever")
    g.add_edge("synthesizer", "critic")
    g.add_conditional_edges("critic", route_after_critic, {"revise": "synthesizer", "finish": "reporter"})
    g.add_edge("reporter", END)
    return g.compile()


# ------------------------------------------------------------------------- public API
class ResearchAgent:
    def __init__(self, llm: LLMClient, searchers: list[Searcher], cache: PaperCache, settings: Settings,
                 **extras):
        """``extras``: fetcher, embedder, reranker, store, session_papers, session_chunks, upload_store."""
        self.llm, self.settings, self.cache = llm, settings, cache
        self.graph = build_graph(llm, searchers, cache, settings, extras)

    def plan(self, question: str, history: list[dict] | None = None) -> dict:
        """Run only the planning step (used for the human-in-the-loop 'review plan' option)."""
        return plan_question(self.llm, question, history)

    def initial_state(self, question: str, history: list[dict] | None = None, plan: dict | None = None,
                      results_per_query: int | None = None, include_preprints: bool | None = None) -> dict:
        state: dict = {
            "question": question, "history": history or [], "rewrites": 0, "critic_rounds": 0,
            "evidence": [], "rejected": [], "graded_count": 0, "trace": [], "warnings": [],
            "results_per_query": results_per_query or self.settings.results_per_query,
            "include_preprints": self.settings.include_preprints if include_preprints is None else include_preprints,
        }
        if plan:
            state.update(plan_approved=True, standalone_question=plan["standalone_question"],
                         sub_questions=plan["sub_questions"], queries=plan["queries"],
                         route=plan.get("route", "general"))
            state["trace"] = ["Plan approved by the user — planner skipped"]
        return state

    def stream(self, state: dict) -> Iterator[tuple[str, dict, dict]]:
        """Yield (node_name, update, state_so_far) as each node finishes."""
        current = dict(state)
        for chunk in self.graph.stream(state, stream_mode="updates",
                                       config={"recursion_limit": self.settings.recursion_limit,
                                               "run_name": "neuroscholar",       # shown in LangSmith
                                               "metadata": {"model": self.settings.model}}):
            for node, update in chunk.items():
                current = merge_state(current, update or {})
                yield node, update or {}, current

    def run(self, question: str, **kwargs) -> dict:
        final: dict = {}
        for _, _, final in self.stream(self.initial_state(question, **kwargs)):
            pass
        return final
