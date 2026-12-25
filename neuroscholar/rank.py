"""Ranking steps used after first-stage retrieval: fusion, reranking, MMR, compression."""
from __future__ import annotations

import re

from .retrieval import tokenize


def rrf(rankings: list[list], k: int = 60) -> list:
    """Reciprocal Rank Fusion of several ranked lists of ids."""
    scores: dict = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda i: -scores[i])


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def mmr(texts: list[str], k: int, lam: float = 0.7) -> list[int]:
    """Maximal Marginal Relevance over an already-ranked list: avoid near-duplicate picks.

    Relevance comes from the incoming order; similarity is word overlap, so no model is needed.
    """
    tokens = [set(tokenize(t)) for t in texts]
    n = len(texts)
    picked: list[int] = []
    left = list(range(n))
    while left and len(picked) < k:
        best = max(left, key=lambda i: lam * (1 - i / n)
                   - (1 - lam) * max((_jaccard(tokens[i], tokens[j]) for j in picked), default=0.0))
        picked.append(best)
        left.remove(best)
    return picked


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def compress(text: str, query: str, max_chars: int) -> str:
    """Extractive contextual compression: keep the sentences closest to the query, in order."""
    if len(text) <= max_chars:
        return text
    q = set(tokenize(query))
    parts = sentences(text)
    order = sorted(range(len(parts)), key=lambda i: (-len(q & set(tokenize(parts[i]))), i))
    keep, used = set(), 0
    for i in order:
        if used + len(parts[i]) + 1 <= max_chars:
            keep.add(i)
            used += len(parts[i]) + 1
    return " ".join(parts[i] for i in sorted(keep)) or text[:max_chars]
