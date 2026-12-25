"""Vector stores for passage embeddings: in-memory (default) or Pinecone."""
from __future__ import annotations

import numpy as np

from .ingest import Chunk


class LocalStore:
    """Holds vectors in memory. Used by default and always for uploaded (private) documents."""

    def __init__(self):
        self._items: dict[str, tuple[Chunk, np.ndarray]] = {}

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        for chunk, vec in zip(chunks, vectors):
            self._items[chunk.chunk_id] = (chunk, vec)

    def search(self, vector: np.ndarray, paper_uids: list[str], k: int) -> list[str]:
        wanted = set(paper_uids)
        scored = [(float(v @ vector), cid) for cid, (c, v) in self._items.items() if c.paper_uid in wanted]
        return [cid for _, cid in sorted(scored, reverse=True)[:k]]


class PineconeStore:
    """Persistent store. Only public PubMed / PMC text is ever written here."""

    def __init__(self, api_key: str = "", index_name: str = "neuroscholar", dimension: int = 384,
                 index=None):
        if index is None:
            from pinecone import Pinecone, ServerlessSpec

            client = Pinecone(api_key=api_key)
            if not client.has_index(index_name):
                client.create_index(name=index_name, dimension=dimension, metric="cosine",
                                    spec=ServerlessSpec(cloud="aws", region="us-east-1"))
            index = client.Index(index_name)
        self.index = index

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        rows = [{"id": c.chunk_id, "values": [float(x) for x in v],
                 "metadata": {"paper_uid": c.paper_uid, "section": c.section}}
                for c, v in zip(chunks, vectors)]
        for i in range(0, len(rows), 100):
            self.index.upsert(vectors=rows[i:i + 100])

    def search(self, vector: np.ndarray, paper_uids: list[str], k: int) -> list[str]:
        res = self.index.query(top_k=k, vector=[float(x) for x in vector],
                               filter={"paper_uid": {"$in": list(paper_uids)}})
        return [m.id for m in res.matches]
