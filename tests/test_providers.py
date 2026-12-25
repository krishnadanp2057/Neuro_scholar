"""Provider selection (Anthropic / Gemini / Groq / OpenAI) - no internet, no real keys."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from neuroscholar.config import PROVIDERS, Settings
from neuroscholar.llm import LLMClient, LLMError, _friendly_error


def _clear(monkeypatch):
    for k in ("LLM_PROVIDER", "LLM_MODEL", "LLM_BASE_URL", "NEUROSCHOLAR_MODEL", "ANTHROPIC_API_KEY",
              "GEMINI_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)


def test_default_provider_is_anthropic_and_reads_old_model_variable(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-x")
    monkeypatch.setenv("NEUROSCHOLAR_MODEL", "my-claude")
    s = Settings.from_env()
    assert (s.provider, s.api_key, s.model, s.base_url) == ("anthropic", "sk-ant-x", "my-claude", "")
    assert s.anthropic_api_key == "sk-ant-x" and s.key_env == "ANTHROPIC_API_KEY"


@pytest.mark.parametrize("provider", ["gemini", "groq", "openai"])
def test_other_providers_read_their_own_key_and_defaults(monkeypatch, provider):
    _clear(monkeypatch)
    info = PROVIDERS[provider]
    monkeypatch.setenv("LLM_PROVIDER", provider.upper())          # case-insensitive
    monkeypatch.setenv(info["key_env"], "real-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "should-be-ignored")
    monkeypatch.setenv("NEUROSCHOLAR_MODEL", "claude-leftover")   # must NOT leak into other providers
    s = Settings.from_env()
    assert s.api_key == "real-key" and s.provider == provider
    assert s.model == info["model"] and s.base_url == info["base_url"]


def test_llm_model_and_base_url_override(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("LLM_MODEL", "gemini-custom")
    monkeypatch.setenv("LLM_BASE_URL", "http://example.test/v1")
    s = Settings.from_env()
    assert s.model == "gemini-custom" and s.base_url == "http://example.test/v1"


def test_placeholder_key_counts_as_missing_and_unknown_provider_is_rejected(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "your-groq-api-key-here")
    assert Settings.from_env().api_key == ""
    monkeypatch.setenv("LLM_PROVIDER", "nonsense")
    with pytest.raises(ValueError, match="not supported"):
        Settings.from_env()


def test_missing_key_message_names_the_right_provider_and_variable():
    with pytest.raises(LLMError) as exc:
        LLMClient(api_key="", model="m", provider="gemini")
    assert "Google Gemini" in str(exc.value) and "GEMINI_API_KEY" in str(exc.value)


def test_non_anthropic_providers_build_an_openai_compatible_client():
    client = LLMClient(api_key="k", model="gemini-2.5-flash", provider="gemini")
    assert type(client.chat).__name__ == "ChatOpenAI"
    assert "generativelanguage.googleapis.com" in str(client.chat.openai_api_base)
    groq = LLMClient(api_key="k", model="llama", provider="groq")
    assert "api.groq.com" in str(groq.chat.openai_api_base)


def test_friendly_errors_use_provider_label_and_cover_quota():
    assert "Groq" in _friendly_error(Exception("Error code: 401 invalid"), "Groq")
    assert "quota" in _friendly_error(Exception("429 RESOURCE_EXHAUSTED quota exceeded"), "Google Gemini").lower()
    assert "LLM_MODEL" in _friendly_error(Exception("404 model not found"), "Groq")


class _FakeOpenAIServer(BaseHTTPRequestHandler):
    seen: list = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeOpenAIServer.seen.append((self.path, self.headers.get("Authorization"), body))
        reply = {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                 "choices": [{"index": 0, "finish_reason": "stop",
                              "message": {"role": "assistant", "content": '{"queries": ["a b c"]}'}}],
                 "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def test_openai_compatible_path_works_end_to_end_against_a_local_server():
    """The real ChatOpenAI client talks to a stand-in for the Gemini/Groq endpoint."""
    server = HTTPServer(("127.0.0.1", 0), _FakeOpenAIServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = LLMClient(api_key="secret-key", model="some-model", provider="groq",
                           base_url=f"http://127.0.0.1:{server.server_port}/v1")
        assert client.json("sys", "user") == {"queries": ["a b c"]}
    finally:
        server.shutdown()
    path, auth, body = _FakeOpenAIServer.seen[-1]
    assert path.endswith("/chat/completions") and auth == "Bearer secret-key"
    assert body["model"] == "some-model" and body["messages"][0]["role"] == "system"
    assert client.usage["input_tokens"] == 11 and client.usage["output_tokens"] == 7
