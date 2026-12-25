"""Link each cited sentence to the closest sentence in the evidence it cites.

This is word overlap, not proof: a high score means "look here", and a low score means
"check this one". The critic node is the part that judges meaning.
"""
from __future__ import annotations

from .citations import extract_citations
from .rank import sentences
from .retrieval import tokenize

WEAK = 0.25


def ground(answer_body: str, evidence_by_n: dict[int, str]) -> list[dict]:
    rows = []
    for line in answer_body.splitlines():
        if line.startswith("#"):
            continue
        for claim in sentences(line.lstrip("-* ")):
            cited = sorted(n for n in extract_citations(claim) if n in evidence_by_n)
            words = {w for w in tokenize(claim) if not w.isdigit()}
            if not cited or not words:
                continue
            score, n, best = max(
                ((len(words & set(tokenize(s))) / len(words), n, s)
                 for n in cited for s in sentences(evidence_by_n[n])),
                key=lambda t: t[0], default=(0.0, cited[0], ""))
            rows.append({"claim": claim, "n": n, "passage": best, "score": round(score, 2),
                         "weak": score < WEAK})
    return rows
