"""UI tests with Streamlit's AppTest harness. The agent is a scripted fake: no network, no key."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from neuroscholar import service
from neuroscholar.llm import LLMError
from tests.fakes import FakeChat, make_agent, make_searchers, relevant_papers


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-server-key")
    monkeypatch.setenv("MAX_QUERIES_PER_SESSION", "2")
    chat_holder = {"queries": []}

    def search(query, n):
        chat_holder["queries"].append(query)
        return relevant_papers()

    def fake_make_agent(settings, api_key):
        agent, chat = make_agent(FakeChat(), make_searchers(search))
        chat_holder["chat"], chat_holder["key"] = chat, api_key
        return agent

    monkeypatch.setattr(service, "make_agent", fake_make_agent)
    return chat_holder


APP = str(Path(__file__).resolve().parent.parent / "app.py")


def new_app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=60).run()


def texts(elements):
    return " ".join(str(getattr(e, "value", "")) for e in elements)


def test_initial_render_is_clean(env):
    at = new_app()
    assert not at.exception
    assert "NeuroScholar" in texts(at.markdown)
    example_buttons = [b for b in at.button if b.key and b.key.startswith("ex_")]
    assert len(example_buttons) == 4
    assert "queries left" in texts(at.sidebar.caption)


def test_full_question_flow_renders_report_evidence_trace_and_stats(env):
    at = new_app()
    at.chat_input[0].set_value("How does sleep affect memory?").run()
    assert not at.exception and not at.error
    assert env["key"] == "sk-ant-server-key"
    body = texts(at.markdown)
    assert "How does sleep affect memory?" in body            # user's message
    assert "## References" in body or "References" in body
    assert "Planner:" in body and "Critic (round 1): PASS" in body
    assert len(at.tabs) == 4
    labels = {m.label: m.value for m in at.metric}
    assert labels["Used as evidence"] == "4" and labels["Fact-check"] == "Passed"
    assert labels["LLM calls"] == "4"
    assert any(e.proto.label.startswith("Sleep") or "Sleep" in e.proto.label for e in at.expander)
    assert at.session_state["query_count"] == 1
    assert at.session_state["history"][0]["q"] == "How does sleep affect memory?"


def test_example_button_runs_a_query(env):
    at = new_app()
    next(b for b in at.button if b.key == "ex_0").click().run()
    assert not at.exception and len(at.session_state["messages"]) == 2


def test_shared_key_query_limit_then_own_key_unlocks(env):
    at = new_app()
    at.chat_input[0].set_value("q one sleep").run()
    at.chat_input[0].set_value("q two sleep").run()
    at.chat_input[0].set_value("q three sleep").run()
    assert "used its free queries" in texts(at.warning)
    assert at.session_state["query_count"] == 2
    at.sidebar.text_input[0].set_value("sk-ant-my-own-key").run()
    at.chat_input[0].set_value("q four sleep").run()
    assert not at.exception
    assert env["key"] == "sk-ant-my-own-key"
    assert at.session_state["query_count"] == 2               # own key is not counted


def test_missing_key_shows_message(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "your-key-here")  # placeholder == not set
    at = new_app()
    assert "Add an API key" in texts(at.sidebar.warning)
    at.chat_input[0].set_value("How does sleep affect memory?").run()
    assert "add an API key for Anthropic" in texts(at.error)
    assert not at.exception


def test_llm_error_is_shown_not_crashed(env, monkeypatch):
    def broken(settings, api_key):
        raise LLMError("The Anthropic API rejected the key (authentication failed).")

    monkeypatch.setattr(service, "make_agent", broken)
    at = new_app()
    at.chat_input[0].set_value("How does sleep affect memory?").run()
    assert "rejected the key" in texts(at.error) and not at.exception


def test_review_plan_flow_human_in_the_loop(env):
    at = new_app()
    next(t for t in at.sidebar.toggle if t.label.startswith("Review the search plan")).set_value(True).run()
    at.chat_input[0].set_value("How does sleep affect memory?").run()
    assert not at.exception
    assert at.session_state["pending_plan"] is not None
    box = at.text_area[0]
    assert "sleep hippocampus memory consolidation" in box.value
    # Like a browser: the edit and the form-submit click arrive together (a separate rerun in
    # between would discard the uncommitted form value, as real Streamlit forms do).
    box.set_value("my edited sleep memory query")
    next(b for b in at.button if b.label.startswith("▶ Run research")).click().run()
    assert not at.exception and at.session_state["pending_plan"] is None
    assert "Plan approved by the user" in texts(at.markdown)
    assert set(env["queries"]) == {"my edited sleep memory query"}     # the edited plan was what ran
    assert "planner" not in env["chat"].roles()
    assert len(at.session_state["messages"]) == 2


def test_clear_conversation(env):
    at = new_app()
    at.chat_input[0].set_value("How does sleep affect memory?").run()
    next(b for b in at.sidebar.button if "Clear" in b.label).click().run()
    assert at.session_state["messages"] == [] and at.session_state["history"] == []


def test_hosting_secret_replaces_placeholder_env_value(monkeypatch):
    """Streamlit Cloud secrets must win over the 'your-key-here' template value from .env."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "your-anthropic-api-key-here")
    seen = {}

    def fake_make_agent(settings, api_key):
        seen["key"] = api_key
        return make_agent(FakeChat())[0]

    monkeypatch.setattr(service, "make_agent", fake_make_agent)
    at = AppTest.from_file(APP, default_timeout=60)
    at.secrets["ANTHROPIC_API_KEY"] = "sk-ant-from-secrets"
    at.run()
    at.chat_input[0].set_value("How does sleep affect memory?").run()
    assert not at.exception and seen["key"] == "sk-ant-from-secrets"


def test_real_env_value_is_not_overridden_by_secrets(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-from-env")
    seen = {}

    def fake_make_agent(settings, api_key):
        seen["key"] = api_key
        return make_agent(FakeChat())[0]

    monkeypatch.setattr(service, "make_agent", fake_make_agent)
    at = AppTest.from_file(APP, default_timeout=60)
    at.secrets["ANTHROPIC_API_KEY"] = "sk-ant-from-secrets"
    at.run()
    at.chat_input[0].set_value("How does sleep affect memory?").run()
    assert seen["key"] == "sk-ant-from-env"
