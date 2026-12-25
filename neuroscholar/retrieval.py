"""Hybrid retrieval over a pool of papers: BM25 (lexical) + optional dense embeddings.

BM25 (implemented here, no extra dependency) always runs. Dense embeddings are optional (``USE_DENSE_EMBEDDINGS=true`` and
``pip install fastembed``); when enabled the two rankings are merged with Reciprocal Rank
Fusion. If the embedding model cannot be loaded the index quietly stays lexical-only.
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from .tools import Paper

_STOP = frozenset(
    "a an and are as at be by for from has have how in is it its of on or that the their this "
    "to was were what which who why with does do did can could would should about into than "
    "between during after before over under role effect effects".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()) if t not in _STOP and len(t) > 1]


class BM25:
    """Okapi BM25 with the always-positive IDF variant, log(1 + (N-n+0.5)/(n+0.5)).

    (The classic IDF goes negative for terms found in more than half the documents, which
    inverts rankings on small, topic-homogeneous pools - exactly what a paper cache is.)
    """

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.n_docs = len(docs)
        self.avgdl = (sum(len(d) for d in docs) / self.n_docs) if self.n_docs else 1.0
        self.avgdl = self.avgdl or 1.0
        self._tf = [Counter(d) for d in docs]
        df: Counter = Counter()
        for d in docs:
            df.update(set(d))
        self.idf = {t: math.log(1 + (self.n_docs - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def get_scores(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.n_docs)
        terms = set(query_tokens)
        for i, (tf, doc) in enumerate(zip(self._tf, self.docs)):
            norm = self.k1 * (1 - self.b + self.b * len(doc) / self.avgdl)
            for t in terms:
                f = tf.get(t, 0)
                if f:
                    scores[i] += self.idf[t] * f * (self.k1 + 1) / (f + norm)
        return scores


def _doc_text(p: Paper) -> str:
    return f"{p.title} {p.title} {p.abstract}"   # title counted twice = light title boost


class HybridIndex:
    def __init__(self, papers: list[Paper], use_dense: bool = False,
                 dense_model: str = "BAAI/bge-small-en-v1.5"):
        self.papers = papers
        self._tokens = [tokenize(_doc_text(p)) for p in papers]
        self._bm25 = BM25(self._tokens) if papers else None
        self.dense_error = ""
        self._dense = None
        self._dense_vecs = None
        if use_dense and papers:
            self._init_dense(dense_model)

    def _init_dense(self, model_name: str) -> None:
        try:
            from fastembed import TextEmbedding

            self._dense = TextEmbedding(model_name=model_name)
            vecs = np.array(list(self._dense.embed([_doc_text(p) for p in self.papers])))
            self._dense_vecs = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9)
        except Exception as exc:  # missing package, offline, model download failure
            self._dense = None
            self.dense_error = f"Dense embeddings disabled: {exc}"

    @property
    def dense_enabled(self) -> bool:
        return self._dense is not None

    def search(self, query: str, k: int = 10) -> list[tuple[Paper, float]]:
        if not self.papers or self._bm25 is None:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        bm25 = self._bm25.get_scores(q_tokens)
        q_set = set(q_tokens)
        overlap = np.array([len(q_set & set(t)) / len(q_set) for t in self._tokens])
        lexical = bm25 + 0.05 * overlap   # tiny tie-breaker favouring broader query coverage

        if not self.dense_enabled:
            order = np.argsort(-lexical)
            return [(self.papers[i], float(lexical[i])) for i in order[:k] if overlap[i] > 0]

        q_vec = np.array(list(self._dense.embed([query])))[0]
        q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-9)
        dense = self._dense_vecs @ q_vec
        fused: dict[int, float] = {}
        for ranking in (np.argsort(-lexical), np.argsort(-dense)):
            for rank, idx in enumerate(ranking[: max(k * 3, 20)]):
                fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (60 + rank)
        top = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [(self.papers[i], float(score)) for i, score in top]
