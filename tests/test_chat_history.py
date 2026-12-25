"""Saved chats: storage (SQLite always, real Postgres when NS_TEST_PG_URL is set) and the UI flows."""
import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from neuroscholar import auth, db, mailer, service
from neuroscholar.db import MAX_CHATS_PER_USER, MAX_TURNS_PER_CHAT, ChatStore
from tests.fakes import FakeChat, make_agent, make_searchers, relevant_papers

PG_URL = os.getenv("NS_TEST_PG_URL", "")
_REAL_CURRENT_USER = auth.current_user


@pytest.fixture(params=["sqlite"] + (["postgres"] if PG_URL else []))
def store(request):
    s = ChatStore(PG_URL) if request.param == "postgres" else ChatStore()
    for uid in ("alice", "bob"):
        s.delete_all(uid)
    return s


def test_roundtrip_order_and_unicode(store):
    cid = store.create_conversation("alice", "  How does   sleep affect memory?  ")
    store.add_turn("alice", cid, "q1", {"answer": "Schlaf ü – 睡眠", "evidence": [1]})
    store.add_turn("alice", cid, "q2", {"answer": "second"})
    turns = store.get_turns("alice", cid)
    assert [t["question"] for t in turns] == ["q1", "q2"]
    assert turns[0]["result"]["answer"] == "Schlaf ü – 睡眠"
    assert store.list_conversations("alice")[0]["title"] == "How does sleep affect memory?"


def test_users_cannot_touch_each_others_chats(store):
    cid = store.create_conversation("alice", "private")
    store.add_turn("alice", cid, "secret question", {"answer": "x"})
    assert store.get_turns("bob", cid) == []
    assert store.add_turn("bob", cid, "injected", {}) is False
    assert store.delete_conversation("bob", cid) is False
    assert store.list_conversations("bob") == []
    assert len(store.get_turns("alice", cid)) == 1


def test_delete_conversation_and_delete_all(store):
    a, b = store.create_conversation("alice", "a"), store.create_conversation("alice", "b")
    store.add_turn("alice", a, "q", {})
    assert store.delete_conversation("alice", a) and store.get_turns("alice", a) == []
    assert store.delete_all("alice") == 1 and store.list_conversations("alice") == []


def test_limits(store, monkeypatch):
    monkeypatch.setattr(db, "MAX_CHATS_PER_USER", 3)
    monkeypatch.setattr(db, "MAX_TURNS_PER_CHAT", 2)
    ids = [store.create_conversation("alice", f"chat {i}") for i in range(5)]
    assert len(store.list_conversations("alice")) == 3 and ids[0] not in {c["id"] for c in store.list_conversations("alice")}
    cid = ids[-1]
    assert store.add_turn("alice", cid, "1", {}) and store.add_turn("alice", cid, "2", {})
    assert store.add_turn("alice", cid, "3", {}) is False


@pytest.mark.skipif(not PG_URL, reason="needs a Postgres server (set NS_TEST_PG_URL)")
def test_postgres_tables_have_row_level_security():
    import psycopg
    with psycopg.connect(PG_URL) as conn:
        rows = conn.execute("SELECT relname, relrowsecurity FROM pg_class WHERE relname IN ('conversations','turns')").fetchall()
    assert len(rows) == 2 and all(r[1] for r in rows)


# ----------------------------------------------------------------------------- UI
APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def ui(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-server-key")
    monkeypatch.setenv("MAX_QUERIES_PER_SESSION", "20")
    shared = ChatStore()
    state = {"user": {"id": "u-alice", "email": "alice@example.com", "name": "Alice"}}
    monkeypatch.setattr(auth, "is_configured", lambda st: True)
    monkeypatch.setattr(auth, "current_user", lambda st: state["user"])
    monkeypatch.setattr(db, "get_store", lambda *a, **k: shared)
    monkeypatch.setattr(service, "make_agent",
                        lambda settings, key, **kw: make_agent(FakeChat(), make_searchers(lambda q, n: relevant_papers()))[0])
    return state, shared


def run_app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=60).run()


def page(at):
    return " ".join(str(getattr(e, "value", "")) for e in at.markdown)


def test_question_is_saved_listed_and_reopened_in_a_new_session(ui):
    state, shared = ui
    at = run_app()
    at.chat_input[0].set_value("How does sleep affect memory?").run()
    assert not at.exception and not at.error
    saved = shared.list_conversations("u-alice")
    assert len(saved) == 1 and saved[0]["title"] == "How does sleep affect memory?"
    assert any(b.key == f"conv_{saved[0]['id']}" for b in at.sidebar.button)       # appears immediately

    fresh = run_app()                                                              # e.g. next day
    assert "How does sleep affect memory?" not in page(fresh)
    next(b for b in fresh.sidebar.button if b.key == f"conv_{saved[0]['id']}").click().run()
    assert not fresh.exception
    assert "How does sleep affect memory?" in page(fresh) and "References" in page(fresh)
    assert len(fresh.tabs) == 4


def test_follow_up_goes_into_the_same_chat(ui):
    state, shared = ui
    at = run_app()
    at.chat_input[0].set_value("How does sleep affect memory?").run()
    at.chat_input[0].set_value("What about slow wave sleep specifically?").run()
    convs = shared.list_conversations("u-alice")
    assert len(convs) == 1 and len(shared.get_turns("u-alice", convs[0]["id"])) == 2


def test_other_users_do_not_see_my_chats(ui):
    state, shared = ui
    at = run_app()
    at.chat_input[0].set_value("How does sleep affect memory?").run()
    state["user"] = {"id": "u-bob", "email": "bob@example.com", "name": "Bob"}
    bob = run_app()
    assert not [b for b in bob.sidebar.button if b.key and b.key.startswith("conv_")]
    assert "No saved chats yet" in " ".join(str(c.value) for c in bob.sidebar.caption)


def test_delete_all_history(ui):
    state, shared = ui
    at = run_app()
    at.chat_input[0].set_value("How does sleep affect memory?").run()
    at.sidebar.checkbox(key="del_all_confirm").check().run()
    at.sidebar.button(key="del_all").click().run()
    assert shared.list_conversations("u-alice") == [] and not at.exception


def test_guests_are_not_saved_and_can_still_use_the_app(ui, monkeypatch):
    state, shared = ui
    state["user"] = None
    at = run_app()
    at.chat_input[0].set_value("How does sleep affect memory?").run()
    assert not at.exception and "References" in page(at)
    assert shared.list_conversations("u-alice") == []
    assert any("Sign in to save" in str(c.value) for c in at.sidebar.caption)


def test_require_login_blocks_guests(ui, monkeypatch):
    state, _ = ui
    state["user"] = None
    monkeypatch.setenv("REQUIRE_LOGIN", "true")
    at = run_app()
    assert not at.exception and len(at.chat_input) == 0
    assert any("sign in" in str(i.value).lower() for i in at.info)


def test_database_failure_does_not_break_answering(ui, monkeypatch):
    state, shared = ui
    monkeypatch.setattr(shared, "add_turn", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("db down")))
    at = run_app()
    at.chat_input[0].set_value("How does sleep affect memory?").run()
    assert not at.exception and "References" in page(at)
    assert any("Could not save" in str(w.value) for w in at.warning)


def test_bad_database_warns_without_leaking_the_password(ui, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError('invalid percent-encoded token: "pa%ssW0rd"')
    monkeypatch.setattr(db, "get_store", boom)
    at = run_app()
    assert not at.exception
    shown = " ".join(str(w.value) for w in at.sidebar.warning)
    assert "Chat history is unavailable" in shown and "ssW0rd" not in shown + page(at)


# ----------------------------------------------------------------------------- password accounts
def _fresh_account(store):
    import uuid
    name = "u" + uuid.uuid4().hex[:10]
    user, error = store.create_user(f"{name}@Example.com", name, "correct horse")
    assert user and not error
    return name, user


def test_password_accounts(store):
    name, user = _fresh_account(store)
    assert store.verify_user(name, "correct horse")[0]["id"] == user["id"]
    assert store.verify_user(f"{name}@example.com", "correct horse")[0]["id"] == user["id"]
    assert store.verify_user(name, "wrong password")[0] is None
    assert store.create_user(f"{name}@example.com", name + "x", "another pass")[0] is None
    assert store.create_user(f"x{name}@example.com", name, "another pass")[0] is None
    assert store.create_user("not-an-email", "abc", "another pass")[0] is None
    assert store.create_user("a@b.co", "abc", "short")[0] is None


def test_account_locks_after_repeated_wrong_passwords(store):
    name, _ = _fresh_account(store)
    for _i in range(db.MAX_FAILED_LOGINS):
        store.verify_user(name, "nope nope")
    user, error = store.verify_user(name, "correct horse")
    assert user is None and "Too many" in error


def _mailbox(monkeypatch):
    sent = []
    monkeypatch.setattr(mailer, "is_configured", lambda: True)
    monkeypatch.setattr(mailer, "send_code", lambda to, code, purpose: sent.append((to, code, purpose)))
    return sent


def _wrong(code):
    return f"{(int(code) + 1) % 10 ** 6:06d}"


def _click(at, label):
    next(b for b in at.button if b.label == label).click().run()


def test_signup_verify_reset_and_log_out(ui, monkeypatch):
    state, shared = ui
    sent = _mailbox(monkeypatch)
    monkeypatch.setattr(db, "CODE_COOLDOWN", 0)
    monkeypatch.setattr(auth, "current_user", _REAL_CURRENT_USER)
    monkeypatch.setenv("REQUIRE_LOGIN", "true")
    at = run_app()
    assert not at.chat_input
    at.text_input(key="signup_email").set_value("new@example.com")
    at.text_input(key="signup_username").set_value("newperson")
    at.text_input(key="signup_password").set_value("long password")
    at.text_input(key="signup_again").set_value("long password")
    _click(at, "Send verification code")
    assert not at.chat_input and shared.verify_user("newperson", "long password")[0] is None
    at.text_input(key="verify_code").set_value(_wrong(sent[-1][1]))
    _click(at, "Verify and create account")
    assert not at.chat_input
    at.text_input(key="verify_code").set_value(sent[-1][1])
    _click(at, "Verify and create account")
    assert not at.exception and len(at.chat_input) == 1
    token = at.session_state["session_token"]
    assert shared.session_user(token)["name"] == "newperson"
    next(b for b in at.sidebar.button if b.label == "Log out").click().run()
    assert not at.exception and not at.chat_input and shared.session_user(token) is None

    at.text_input(key="forgot_email").set_value("new@example.com")
    _click(at, "Send reset code")
    assert sent[-1][2] == "reset"
    at.text_input(key="reset_code").set_value(sent[-1][1])
    at.text_input(key="reset_password").set_value("another password")
    at.text_input(key="reset_again").set_value("another password")
    _click(at, "Change password")
    assert not at.exception
    assert shared.verify_user("newperson", "long password")[0] is None
    assert shared.verify_user("newperson", "another password")[0]


def test_codes_are_limited_and_single_use(store, monkeypatch):
    import uuid
    name = "u" + uuid.uuid4().hex[:10]
    email = f"{name}@example.com"
    code, _error = store.start_signup(email, name, "correct horse")
    assert store.start_signup(email, name, "correct horse")[0] is None          # cooldown
    for _i in range(db.CODE_ATTEMPTS):
        assert store.finish_signup(email, _wrong(code))[0] is None
    assert store.finish_signup(email, code)[0] is None                          # guessed too often
    monkeypatch.setattr(db, "CODE_COOLDOWN", 0)
    code, _error = store.start_signup(email, name, "correct horse")
    user = store.finish_signup(email, code)[0]
    assert user and store.finish_signup(email, code)[0] is None                 # single use
    token = store.create_session(user["id"])
    reset = store.start_reset(email)
    assert store.finish_reset(email, reset, "new password 1") == ""
    assert store.session_user(token) is None                                    # reset signs out everywhere
    assert store.start_reset("nobody@example.com") is None
