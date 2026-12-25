"""Choose what text of each evidence paper the writer actually sees."""
from __future__ import annotations

from .ingest import Chunk, fetch_pmc_sections, make_chunks
from .rank import compress, rrf
from .retrieval import BM25, tokenize


def build_context(evidence: list[dict], query: str, settings, *, fetcher=fetch_pmc_sections,
                  embedder=None, store=None, reranker=None, uploads: list[Chunk] | None = None,
                  upload_store=None) -> tuple[list[dict], list[str], str]:
    """Return (evidence with a ``context`` field, warnings, trace line)."""
    warnings: list[str] = []
    budget = max(400, settings.max_context_chars // max(1, len(evidence)))
    out, full_text = [], 0
    for e in evidence:
        chunks = [c for c in (uploads or []) if c.paper_uid == e["uid"]]
        private = bool(chunks)
        if not chunks and fetcher and settings.use_fulltext and e.get("pmcid") and e.get("open_access"):
            try:
                chunks = make_chunks(e["uid"], fetcher(e["pmcid"]))
            except Exception as exc:
                warnings.append(f"Full text unavailable for {e['pmcid']}: {str(exc)[:120]}")
        if not chunks:
            text = compress(e["abstract"], query, budget) if settings.use_compression else e["abstract"][:budget]
            out.append({**e, "context": text, "context_source": "abstract"})
            continue
        full_text += 1
        by_id = {c.chunk_id: c for c in chunks}
        bm25 = BM25([tokenize(c.text) for c in chunks]).get_scores(tokenize(query))
        rankings = [[chunks[i].chunk_id for i in sorted(range(len(chunks)), key=lambda i: -bm25[i])]]
        active = upload_store if private else store
        if embedder is not None and active is not None:
            try:
                active.add(chunks, embedder.embed([c.text for c in chunks]))
                hits = active.search(embedder.embed([query])[0], [e["uid"]], 20)
                rankings.append([h for h in hits if h in by_id])
            except Exception as exc:
                warnings.append(f"Vector search failed, used keyword ranking: {str(exc)[:120]}")
        ids = rrf(rankings)[:8]
        if reranker is not None:
            try:
                scores = reranker.scores(query, [by_id[i].text for i in ids])
                ids = [i for _, i in sorted(zip(scores, ids), key=lambda p: -p[0])]
            except Exception as exc:
                warnings.append(f"Passage reranking failed: {str(exc)[:120]}")
        picked, used = [], 0
        for cid in ids[:3]:
            c = by_id[cid]
            room = budget - used
            if room < 200:
                break
            share = min(room, budget // 2)
            text = compress(c.text, query, share) if settings.use_compression else c.text[:share]
            picked.append(f"({c.section}) {text}")
            used += len(picked[-1])
        out.append({**e, "context": " ".join(picked), "context_source": "full text"})
    chars = sum(len(e["context"]) for e in out)
    return out, warnings, f"Passages: full text for {full_text}/{len(out)} papers → {chars:,} context characters"
