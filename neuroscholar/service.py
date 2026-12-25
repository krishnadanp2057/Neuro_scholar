"""Factory used by the UI and the evaluation (easy to monkeypatch in tests)."""
from __future__ import annotations

from .cache import PaperCache, get_cache
from .config import Settings
from .embeddings import get_embedder, get_reranker
from .graph import ResearchAgent
from .ingest import fetch_pmc_sections
from .llm import LLMClient
from .tools import default_searchers
from .vectorstore import LocalStore, PineconeStore


def load_extras(settings: Settings) -> dict:
    """Optional models and stores. A part that cannot load is skipped, never fatal."""
    extras: dict = {"fetcher": fetch_pmc_sections}
    notes: list[str] = []
    if settings.use_reranker:
        try:
            extras["reranker"] = get_reranker(settings.reranker_model)
        except Exception as exc:
            notes.append(f"Reranker unavailable: {str(exc)[:120]}")
    if settings.use_dense:
        try:
            extras["embedder"] = get_embedder(settings.dense_model)
            extras["upload_store"] = LocalStore()
            extras["store"] = LocalStore()
            if settings.vector_backend == "pinecone":
                extras["store"] = PineconeStore(settings.pinecone_api_key, settings.pinecone_index)
        except Exception as exc:
            notes.append(f"Vector search unavailable: {str(exc)[:120]}")
    elif settings.vector_backend == "pinecone":
        notes.append("Pinecone is ignored until USE_DENSE_EMBEDDINGS=true.")
    extras["notes"] = notes
    return extras


def make_agent(settings: Settings, api_key: str, cache: PaperCache | None = None,
               session_docs: list | None = None) -> ResearchAgent:
    """``session_docs``: (Paper, chunks) pairs uploaded by this user; never cached or sent to Pinecone."""
    llm = LLMClient(api_key=api_key, model=settings.model, provider=settings.provider, base_url=settings.base_url)
    extras = load_extras(settings)
    extras["session_papers"] = [p for p, _ in session_docs or []]
    extras["session_chunks"] = [c for _, chunks in session_docs or [] for c in chunks]
    agent = ResearchAgent(llm, default_searchers(settings), cache or get_cache(settings.db_path), settings, **extras)
    agent.notes = extras["notes"]
    return agent
