"""Central configuration.

Values come from environment variables. For local development they are read from a
``.env`` file in the project root; on hosting platforms (Streamlit Cloud, Hugging Face
Spaces, Render, ...) set them as secrets / environment variables instead.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
# override=False: real environment variables (hosting secrets) always win over .env
load_dotenv(ROOT / ".env", override=False)

_PLACEHOLDER_PREFIXES = ("your", "paste", "changeme", "sk-ant-xxx", "<")


def clean_secret(value: str | None) -> str:
    """Strip quotes/whitespace and treat template placeholders as 'not set'."""
    v = (value or "").strip().strip('"').strip("'").strip()
    if not v or v.lower().startswith(_PLACEHOLDER_PREFIXES):
        return ""
    return v


def _int(name: str, default: int, lo: int, hi: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        value = default
    return max(lo, min(hi, value))


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# Providers the app can talk to. "anthropic" uses langchain-anthropic; every other entry is reached
# through its OpenAI-compatible endpoint (langchain-openai). Model ids change often - always override
# with LLM_MODEL if the default is not available on your account (check the provider's console).
PROVIDERS: dict[str, dict[str, str]] = {
    "anthropic": {"label": "Anthropic", "key_env": "ANTHROPIC_API_KEY", "model": "claude-sonnet-5-5", "base_url": ""},
    "gemini": {"label": "Google Gemini", "key_env": "GEMINI_API_KEY", "model": "gemini-2.5-flash",
               "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/"},
    "groq": {"label": "Groq", "key_env": "GROQ_API_KEY", "model": "openai/gpt-oss-120b",
             "base_url": "https://api.groq.com/openai/v1"},
    "openai": {"label": "OpenAI", "key_env": "OPENAI_API_KEY", "model": "gpt-4o-mini", "base_url": ""},
}


@dataclass(frozen=True)
class Settings:
    api_key: str = ""               # key for the active provider
    provider: str = "anthropic"     # anthropic | gemini | groq | openai
    base_url: str = ""              # OpenAI-compatible endpoint (non-Anthropic providers)
    model: str = "claude-sonnet-5-5"
    ncbi_api_key: str = ""
    ncbi_email: str = ""
    results_per_query: int = 8      # papers requested per source per query
    top_k_candidates: int = 12      # candidates sent to the grader per round
    max_evidence: int = 8           # papers kept as evidence for the answer
    min_relevant: int = 3           # below this the agent rewrites queries
    max_rewrites: int = 2           # query-rewrite loops
    max_critic_rounds: int = 1      # extra synthesis passes after the critic objects
    max_queries_per_session: int = 10   # cost control when the server key is used
    recursion_limit: int = 40
    db_path: str = str(ROOT / "data" / "papers.db")
    use_dense: bool = False         # optional dense embeddings (needs `fastembed`)
    dense_model: str = "BAAI/bge-small-en-v1.5"
    include_preprints: bool = True
    # --- retrieval upgrades (each can be switched off to measure its effect)
    use_routing: bool = True
    use_mmr: bool = True
    use_compression: bool = True
    use_fulltext: bool = True
    use_reranker: bool = False      # downloads a cross-encoder on first use
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    max_context_chars: int = 12000  # evidence text sent to the writer and the critic
    vector_backend: str = "local"   # local | pinecone (needs use_dense)
    pinecone_api_key: str = ""
    pinecone_index: str = "neuroscholar"
    database_url: str = ""          # Postgres URL (Supabase). Empty: chats go to a local SQLite file
    chats_db_path: str = str(ROOT / "data" / "chats.db")
    require_login: bool = False     # True: the app shows only a sign-in screen to guests

    @property
    def anthropic_api_key(self) -> str:
        """Backward-compatible alias: the key of the active provider."""
        return self.api_key

    @property
    def provider_label(self) -> str:
        return PROVIDERS[self.provider]["label"]

    @property
    def key_env(self) -> str:
        return PROVIDERS[self.provider]["key_env"]

    @classmethod
    def from_env(cls) -> "Settings":
        provider = (os.getenv("LLM_PROVIDER") or "anthropic").strip().lower()
        if provider not in PROVIDERS:
            raise ValueError(f"LLM_PROVIDER={provider!r} is not supported. Choose one of: {', '.join(PROVIDERS)}.")
        info = PROVIDERS[provider]
        # NEUROSCHOLAR_MODEL is the old name and only meaningful for Anthropic; LLM_MODEL works for all.
        model = (os.getenv("LLM_MODEL") or (os.getenv("NEUROSCHOLAR_MODEL") if provider == "anthropic" else "")
                 or info["model"]).strip()
        return cls(
            api_key=clean_secret(os.getenv(info["key_env"])),
            provider=provider,
            base_url=(os.getenv("LLM_BASE_URL") or info["base_url"]).strip(),
            model=model,
            ncbi_api_key=clean_secret(os.getenv("NCBI_API_KEY")),
            ncbi_email=clean_secret(os.getenv("NCBI_EMAIL")),
            results_per_query=_int("RESULTS_PER_QUERY", 8, 1, 25),
            top_k_candidates=_int("TOP_K_CANDIDATES", 12, 3, 30),
            max_evidence=_int("MAX_EVIDENCE", 8, 2, 15),
            min_relevant=_int("MIN_RELEVANT", 3, 1, 10),
            max_rewrites=_int("MAX_REWRITES", 2, 0, 4),
            max_critic_rounds=_int("MAX_CRITIC_ROUNDS", 1, 0, 3),
            max_queries_per_session=_int("MAX_QUERIES_PER_SESSION", 10, 1, 1000),
            db_path=os.getenv("NEUROSCHOLAR_DB_PATH", str(ROOT / "data" / "papers.db")),
            use_dense=_bool("USE_DENSE_EMBEDDINGS", False),
            dense_model=os.getenv("DENSE_MODEL", "BAAI/bge-small-en-v1.5"),
            include_preprints=_bool("INCLUDE_PREPRINTS", True),
            use_routing=_bool("USE_ROUTING", True),
            use_mmr=_bool("USE_MMR", True),
            use_compression=_bool("USE_COMPRESSION", True),
            use_fulltext=_bool("USE_FULLTEXT", True),
            use_reranker=_bool("USE_RERANKER", False),
            reranker_model=os.getenv("RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2"),
            max_context_chars=_int("MAX_CONTEXT_CHARS", 12000, 2000, 60000),
            vector_backend=(os.getenv("VECTOR_BACKEND") or "local").strip().lower(),
            pinecone_api_key=clean_secret(os.getenv("PINECONE_API_KEY")),
            pinecone_index=os.getenv("PINECONE_INDEX", "neuroscholar"),
            database_url=clean_secret(os.getenv("DATABASE_URL")),
            chats_db_path=os.getenv("CHATS_DB_PATH", str(ROOT / "data" / "chats.db")),
            require_login=_bool("REQUIRE_LOGIN", False),
        )

    def with_overrides(self, **kwargs) -> "Settings":
        return replace(self, **kwargs)
