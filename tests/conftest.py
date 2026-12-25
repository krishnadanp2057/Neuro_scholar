"""Make every test hermetic: whatever is in the developer's real .env must not change test outcomes."""
import pytest

_PROVIDER_VARS = ("LLM_PROVIDER", "LLM_MODEL", "LLM_BASE_URL", "NEUROSCHOLAR_MODEL", "ANTHROPIC_API_KEY",
                  "GEMINI_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY")


@pytest.fixture(autouse=True)
def _isolate_provider_env(monkeypatch):
    for name in _PROVIDER_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")   # the provider the legacy tests were written for
