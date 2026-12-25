"""NeuroScholar - Streamlit front end.  Run with:  streamlit run app.py"""
from __future__ import annotations

import logging
import os
import time

import streamlit as st

from neuroscholar import __version__, auth, db, guardrails, mailer, service
from neuroscholar.ingest import pdf_document
from neuroscholar.config import Settings, clean_secret
from neuroscholar.llm import LLMError

st.set_page_config(page_title="NeuroScholar · Agentic Neuroscience Literature Assistant",
                   page_icon="🧠", layout="wide", initial_sidebar_state="expanded")



def _load_hosting_secrets() -> None:
    """Make Streamlit-Cloud style secrets visible as environment variables.

    A real secret replaces an empty/placeholder value (e.g. the template in .env) but never
    overrides a genuinely configured environment variable.
    """
    try:
        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)) and not clean_secret(os.environ.get(key)):
                os.environ[key] = str(value)
    except Exception:  # no secrets file / not on a platform that provides one
        pass


def db_problem(message: str) -> str:
    """Log the details for the owner; show visitors only the plain message.

    Database errors can quote the connection string, password included, so they never reach the page.
    """
    logging.getLogger("neuroscholar").exception(message)
    return message


_load_hosting_secrets()
SETTINGS = Settings.from_env()
USER = auth.current_user(st)             # None for guests (or when Google sign-in is not configured)
STORE = None
if USER or SETTINGS.require_login:
    try:
        STORE = db.get_store(SETTINGS.database_url, SETTINGS.chats_db_path)
    except Exception:                    # bad DATABASE_URL, database down...
        db_problem("Chat history is unavailable.")

COOKIE = "ns_session"


def write_cookie(token: str, max_age: int) -> None:
    """``token`` is only ever one we generated ourselves (URL-safe characters) or empty."""
    st.html(f"<script>document.cookie = '{COOKIE}={token}; path=/; max-age={max_age}; SameSite=Lax'"
            " + (location.protocol === 'https:' ? '; Secure' : '');</script>", unsafe_allow_javascript=True)


# A reload starts a new Streamlit session; the cookie brings a password user back.
if not USER and STORE and SETTINGS.require_login and not st.session_state.get("signed_out"):
    try:
        token = st.context.cookies.get(COOKIE)
        USER = STORE.session_user(token) if token else None
        if USER:
            st.session_state.update(password_user=USER, session_token=token)
    except Exception:
        db_problem("Could not restore the sign-in.")

NODE_LABELS = {
    "planner": "Planning searches",
    "retriever": "Searching PubMed, Europe PMC & preprints",
    "grader": "Grading paper relevance",
    "passages": "Reading the best passages",
    "refuse": "Checking the question",
    "rewriter": "Rewriting queries",
    "synthesizer": "Writing the review",
    "critic": "Fact-checking every claim",
    "reporter": "Validating citations",
}
EXAMPLES = [
    "How does sleep deprivation affect hippocampal memory consolidation?",
    "What is the role of dopamine in reward prediction error and learning?",
    "How do astrocytes regulate synaptic plasticity?",
    "What are the neural mechanisms of working memory in prefrontal cortex?",
]

st.markdown("""
<style>
  .block-container {padding-top: 4.5rem; max-width: 1100px;}   /* clear Streamlit's fixed header */
  .ns-hero {padding: 1.6rem 1.8rem; border-radius: 18px; margin-bottom: 1.2rem; color: #fff;
            background: linear-gradient(120deg, #4338ca 0%, #6d28d9 55%, #0e7490 100%);
            box-shadow: 0 8px 28px rgba(67, 56, 202, .25);}
  .ns-hero h1 {margin: .2rem 0 .3rem 0; font-size: 2.1rem; letter-spacing: -.02em; color: #fff;}
  .ns-hero p {margin: 0; max-width: 760px; opacity: .93; font-size: 1.02rem; line-height: 1.5;}
  .ns-badge {display: inline-block; padding: .15rem .65rem; border-radius: 999px; font-size: .75rem;
             background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.3);}
  .ns-step {font-size: .78rem; opacity: .75;}
  div[data-testid="stMetric"] {background: rgba(99,102,241,.08); border: 1px solid rgba(99,102,241,.18);
                               padding: .7rem .9rem; border-radius: 12px;}
  .ns-foot {text-align: center; font-size: .78rem; opacity: .65; margin-top: 2.5rem;}
</style>
<div class="ns-hero">
  <span class="ns-badge">Agentic RAG · LangGraph · LangChain</span>
  <h1>🧠 NeuroScholar</h1>
  <p>Ask a neuroscience research question. An agent plans the searches, retrieves papers from PubMed,
  Europe PMC and preprint servers, grades what it finds, writes a cited review, and fact-checks its own
  claims before showing you anything.</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- session state
for key, default in {"messages": [], "history": [], "query_count": 0, "pending_plan": None,
                     "approved": None, "queued_prompt": None, "conversation_id": None,
                     "store_error": ""}.items():
    st.session_state.setdefault(key, default)

# ------------------------------------------------------- sign-in gate (only when REQUIRE_LOGIN=true)
def finish_login(result: tuple) -> None:
    user, error = result
    if not user:
        st.error(error)
        return
    st.session_state.pop("signed_out", None)
    st.session_state.pop("verify_email", None)
    st.session_state["password_user"] = user
    try:
        st.session_state["session_token"] = STORE.create_session(user["id"])
    except Exception:                    # still signed in, just not across reloads
        db_problem("Could not remember this sign-in.")
    st.rerun()


def email_code(address: str, code: str, purpose: str) -> bool:
    try:
        mailer.send_code(address, code, purpose)
        return True
    except Exception:
        st.error(db_problem("Could not send the email. Please try again later."))
        return False


def verify_screen() -> None:
    address = st.session_state["verify_email"]
    st.success(f"We emailed a 6-digit code to {address}. Check your spam folder too.")
    with st.form("verify_form"):
        code = st.text_input("Code", key="verify_code", max_chars=6)
        if st.form_submit_button("Verify and create account", use_container_width=True):
            try:
                finish_login(STORE.finish_signup(address, code))
            except Exception:
                st.error(db_problem("Could not verify. Please try again."))
    if st.button("Back", key="verify_back", help="Start again or ask for a new code"):
        del st.session_state["verify_email"]
        st.rerun()


def reset_screen() -> None:
    address = st.session_state["reset_email"]
    st.success(f"If an account exists for {address}, a code is on its way. Check your spam folder too.")
    with st.form("reset_form"):
        code = st.text_input("Code", key="reset_code", max_chars=6)
        password = st.text_input("New password (at least 8 characters)", type="password", key="reset_password")
        again = st.text_input("Repeat new password", type="password", key="reset_again")
        if st.form_submit_button("Change password", use_container_width=True):
            if password != again:
                st.error("The two passwords do not match.")
            else:
                try:
                    error = STORE.finish_reset(address, code, password)
                    if error:
                        st.error(error)
                    else:
                        del st.session_state["reset_email"]
                        st.session_state["notice"] = "Password changed. Log in with the new one."
                        st.rerun()
                except Exception:
                    st.error(db_problem("Could not change the password. Please try again."))
    if st.button("Back", key="reset_back"):
        del st.session_state["reset_email"]
        st.rerun()


def account_forms() -> None:
    if st.session_state.get("notice"):
        st.success(st.session_state.pop("notice"))
    login_tab, signup_tab, forgot_tab = st.tabs(["Log in", "Create account", "Forgot password"])
    with login_tab, st.form("login_form"):
        who = st.text_input("Email or username", key="login_who")
        password = st.text_input("Password", type="password", key="login_password")
        if st.form_submit_button("Log in", use_container_width=True):
            try:
                finish_login(STORE.verify_user(who, password))
            except Exception:
                st.error(db_problem("Could not log in. Please try again."))
    can_email = mailer.is_configured()
    with signup_tab:
        if not can_email:
            st.info("New accounts are unavailable until email sending is set up.")
        with st.form("signup_form"):
            email = st.text_input("Email", key="signup_email")
            username = st.text_input("Username", key="signup_username")
            password = st.text_input("Password (at least 8 characters)", type="password", key="signup_password")
            again = st.text_input("Repeat password", type="password", key="signup_again")
            if st.form_submit_button("Send verification code", use_container_width=True, disabled=not can_email):
                if password != again:
                    st.error("The two passwords do not match.")
                else:
                    try:
                        code, error = STORE.start_signup(email, username, password)
                    except Exception:
                        code, error = None, db_problem("Could not create the account. Please try again.")
                    if error:
                        st.error(error)
                    elif email_code(email.strip().lower(), code, "signup"):
                        st.session_state["verify_email"] = email.strip().lower()
                        st.rerun()
    with forgot_tab:
        if not can_email:
            st.info("Password reset is unavailable until email sending is set up.")
        with st.form("forgot_form"):
            email = st.text_input("Your account email", key="forgot_email")
            if st.form_submit_button("Send reset code", use_container_width=True, disabled=not can_email):
                if "@" not in email:
                    st.error("Enter a valid email address.")
                else:
                    try:
                        code, failed = STORE.start_reset(email), False
                    except Exception:
                        code, failed = None, True
                        st.error(db_problem("Could not start the reset. Please try again."))
                    if not failed and (code is None or email_code(email.strip().lower(), code, "reset")):
                        st.session_state["reset_email"] = email.strip().lower()
                        st.rerun()


if SETTINGS.require_login and not USER:
    if st.session_state.get("signed_out"):
        write_cookie("", 0)
    st.info("Please sign in to use NeuroScholar. Your chats are saved to your account.")
    if auth.is_configured(st):
        st.button("Sign in with Google", on_click=st.login, type="primary", use_container_width=True)
    if not STORE:
        st.error("Username and password sign-in is unavailable because the database cannot be reached.")
    elif "verify_email" in st.session_state:
        verify_screen()
    elif "reset_email" in st.session_state:
        reset_screen()
    else:
        account_forms()
    st.stop()

if st.session_state.get("session_token"):
    write_cookie(st.session_state["session_token"], db.SESSION_SECONDS)


def new_chat() -> None:
    for k in ("messages", "history"):
        st.session_state[k] = []
    for k in ("pending_plan", "approved", "queued_prompt", "conversation_id"):
        st.session_state[k] = None


def open_chat(cid: str) -> None:
    try:
        turns = STORE.get_turns(USER["id"], cid)
    except Exception:
        st.session_state.store_error = db_problem("Could not open that chat.")
        return
    messages, history = [], []
    for t in turns:
        messages += [{"role": "user", "content": t["question"]}, {"role": "assistant", "result": t["result"]}]
        if t["result"].get("evidence"):
            history.append({"q": t["question"], "a": t["result"].get("answer", "")[:700]})
    new_chat()
    st.session_state.update(messages=messages, history=history, conversation_id=cid)


def sign_out() -> None:
    was_password_user = "password_user" in st.session_state
    token = st.session_state.get("session_token")
    if token and STORE:
        try:
            STORE.end_session(token)
        except Exception:
            db_problem("Could not end the saved sign-in.")
    st.session_state.clear()         # nothing from the previous user may stay in this browser session
    st.session_state["signed_out"] = True      # also removes the cookie on the next screen
    if not was_password_user:
        st.logout()


def delete_chat() -> None:
    try:
        STORE.delete_conversation(USER["id"], st.session_state.conversation_id)
    except Exception:
        st.session_state.store_error = db_problem("Could not delete. Please try again.")
    new_chat()


def delete_everything() -> None:
    try:
        STORE.delete_all(USER["id"])
    except Exception:
        st.session_state.store_error = db_problem("Could not delete. Please try again.")
    new_chat()


def save_turn(question: str, result: dict) -> None:
    if not (USER and STORE):
        return
    try:
        cid = st.session_state.conversation_id
        if not cid:
            cid = STORE.create_conversation(USER["id"], question)
            st.session_state.conversation_id = cid
        if not STORE.add_turn(USER["id"], cid, question, result):
            st.warning("This chat has reached its saved-message limit. Start a new chat to keep saving.")
    except Exception:
        st.warning(db_problem("Could not save this chat."))

# ------------------------------------------------------------------------ sidebar
with st.sidebar:
    if auth.is_configured(st) or USER:
        if USER:
            st.caption(f"Signed in as **{USER['email'] or USER['name']}**")
            st.button("Log out", on_click=sign_out, use_container_width=True)
        else:
            st.button("Sign in with Google", on_click=st.login, use_container_width=True)
            st.caption("Sign in to save your chats. Guest chats are not saved.")
        chats_box = st.container()          # filled at the end of the script so new chats show up at once
        st.divider()
    else:
        chats_box = None
    st.header("Settings")
    server_key = SETTINGS.api_key
    user_key = clean_secret(st.text_input(
        f"Your {SETTINGS.provider_label} API key (optional)" if server_key else f"{SETTINGS.provider_label} API key",
        type="password", placeholder="paste key here",
        help="Used only for this browser session and never stored. "
             + ("Leave empty to use the server's key (limited queries per session)." if server_key
                else "Required: this deployment has no server-side key.")))
    api_key = user_key or server_key
    if user_key:
        st.caption("✅ Using your own key — no session query limit.")
    elif server_key:
        left = max(0, SETTINGS.max_queries_per_session - st.session_state.query_count)
        st.caption(f"Using the shared server key · **{left}** queries left this session.")
    else:
        st.warning("Add an API key to start.")

    st.divider()
    per_query = st.slider("Papers per source per query", 3, 15, SETTINGS.results_per_query,
                          help="Higher = broader recall, slower and a little costlier.")
    preprints = st.toggle("Include preprints (bioRxiv / medRxiv)", value=SETTINGS.include_preprints,
                          help="Preprints are not peer reviewed; they are labelled in the references.")
    review_plan = st.toggle("Review the search plan first", value=False,
                            help="Human-in-the-loop: edit the generated queries before any search runs.")
    st.divider()
    uploads = st.file_uploader("Add your own PDFs (optional)", type="pdf", accept_multiple_files=True,
                               help="Kept for this browser session only. Passages are sent to the model provider.")
    session_docs = []
    for f in (uploads or [])[:3]:
        try:
            session_docs.append(pdf_document(f.getvalue(), f.name))
        except Exception as exc:
            st.error(f"Could not read {f.name}: {exc}")
    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        new_chat()
        st.rerun()
    st.caption(f"{SETTINGS.provider_label} · `{SETTINGS.model}` · v{__version__}")
    st.caption("⚠️ Research tool only — summaries are generated from abstracts and are **not medical advice**. "
               "Always check the cited papers.")


# ------------------------------------------------------------------------ helpers
def render_result(res: dict, idx: int) -> None:
    tabs = st.tabs(["📄 Report", f"📚 Evidence ({len(res['evidence'])})", "🧭 Agent trace", "📊 Run stats"])
    with tabs[0]:
        for w in res["warnings"]:
            st.warning(w, icon="⚠️")
        st.markdown(res["answer"])
        if res.get("grounding"):
            with st.expander("🔎 Where each claim comes from"):
                st.caption("Closest matching sentence by word overlap. It helps you check; it is not proof.")
                for row in res["grounding"]:
                    st.markdown(f"{'⚠️' if row['weak'] else '✅'} {row['claim']}")
                    st.caption(f"[{row['n']}] {row['passage']}")
        st.download_button("⬇️ Download report (.md)", data=res["answer"], mime="text/markdown",
                           file_name="neuroscholar_report.md", key=f"dl_{idx}")
    with tabs[1]:
        if not res["evidence"]:
            st.info("No papers passed the relevance check for this question.")
        for e in res["evidence"]:
            badge = "🟢 highly relevant" if e.get("grade", 0) >= 3 else "🟡 relevant"
            tag = " · 📝 preprint" if e.get("source") == "preprint" else ""
            with st.expander(f"{e['title']}  —  {e.get('year', '')}"):
                st.caption(f"{badge}{tag} · {e.get('journal', '') or 'n/a'} · {e.get('authors', '')[:140]}")
                st.write(e["abstract"])
                if e.get("context_source") == "full text":
                    st.markdown("**Passages used from the full text**")
                    st.write(e["context"])
                if e.get("url"):
                    st.markdown(f"[Open source ↗]({e['url']})")
    with tabs[2]:
        for i, line in enumerate(res["trace"], 1):
            st.markdown(f"`{i:02d}` {line}")
    with tabs[3]:
        s = res["stats"]
        a, b, c, d = st.columns(4)
        a.metric("Papers graded", s["graded"])
        b.metric("Used as evidence", s["evidence"])
        c.metric("Query rewrites", s["rewrites"])
        d.metric("Fact-check", s["verdict"])
        a, b, c, d = st.columns(4)
        a.metric("LLM calls", s["llm_calls"])
        b.metric("Tokens in", f"{s['tokens_in']:,}")
        c.metric("Tokens out", f"{s['tokens_out']:,}")
        d.metric("Time", f"{s['seconds']:.1f}s")


def run_research(question: str, plan: dict | None = None) -> None:
    """Run the agent with live progress, then store the result in the session."""
    try:
        agent = service.make_agent(
            SETTINGS.with_overrides(results_per_query=per_query, include_preprints=preprints), api_key,
            **({"session_docs": session_docs} if session_docs else {}))
    except LLMError as exc:
        st.error(str(exc))
        return

    started = time.time()
    state = agent.initial_state(question, history=st.session_state.history, plan=plan,
                                results_per_query=per_query, include_preprints=preprints)
    try:
        with st.status("Researching…", expanded=True) as status:
            for node, update, state in agent.stream(state):
                status.update(label=NODE_LABELS.get(node, node) + "…")
                for line in update.get("trace", []):
                    st.write(f"• {line}")
            status.update(label="Research complete", state="complete", expanded=False)
    except LLMError as exc:
        st.error(f"**The agent stopped:** {exc}")
        return
    except Exception as exc:  # never show a raw traceback to end users
        st.error(f"Something went wrong while researching: {exc}")
        return

    critique = state.get("critique", {})
    verdict = {"pass": "Passed", "revise": "Flagged"}.get(critique.get("verdict"), "n/a")
    if state.get("evidence") and critique.get("checked") is False:
        verdict = "Unchecked"
    result = {
        "question": question, "answer": state.get("answer", ""), "evidence": state.get("evidence", []),
        "trace": state.get("trace", []),
        "warnings": getattr(agent, "notes", []) + state.get("warnings", []),
        "grounding": state.get("grounding", []),
        "stats": {"graded": state.get("graded_count", 0), "evidence": len(state.get("evidence", [])),
                  "rewrites": state.get("rewrites", 0), "verdict": verdict,
                  "llm_calls": agent.llm.usage["calls"], "tokens_in": agent.llm.usage["input_tokens"],
                  "tokens_out": agent.llm.usage["output_tokens"], "seconds": time.time() - started},
    }
    st.session_state.messages.append({"role": "assistant", "result": result})
    if result["evidence"]:      # refusals and "no papers found" replies must not become follow-up context
        st.session_state.history.append({"q": question, "a": result["answer"][:700]})
    save_turn(question, result)
    render_result(result, len(st.session_state.messages))


# ------------------------------------------------------------------------ main flow
prompt = st.chat_input("Ask a neuroscience research question…")
job = prompt or st.session_state.pop("queued_prompt", None)
approved = st.session_state.pop("approved", None)

if not st.session_state.messages and not job and not approved and not st.session_state.pending_plan:
    st.markdown("##### Try an example")
    cols = st.columns(2)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 2].button(ex, key=f"ex_{i}", use_container_width=True):
            st.session_state.queued_prompt = ex
            st.rerun()

for i, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"], avatar="🧠" if m["role"] == "assistant" else None):
        if m["role"] == "user":
            st.markdown(m["content"])
        else:
            render_result(m["result"], i)

limit_reached = (not user_key and server_key and st.session_state.query_count >= SETTINGS.max_queries_per_session)

def spend_query() -> bool:
    """Count one use of the shared key BEFORE calling the model, so failed or cancelled runs count too."""
    if user_key:
        return True
    if st.session_state.query_count >= SETTINGS.max_queries_per_session:
        st.warning("This session has used its free queries. Paste your own API key in the sidebar to continue.")
        return False
    st.session_state.query_count += 1
    return True


if approved:                                           # user confirmed an edited plan
    with st.chat_message("assistant", avatar="🧠"):
        run_research(approved["question"], plan=approved["plan"])
elif job:
    blocked = guardrails.check_question(job)
    if blocked:
        (st.info if guardrails.is_smalltalk(job) else st.warning)(blocked)
    elif not api_key:
        st.error(f"Please add an API key for {SETTINGS.provider_label} in the sidebar (or set {SETTINGS.key_env} on the server).")
    elif limit_reached:
        st.warning("This session has used its free queries. Paste your own API key in the sidebar to continue.")
    else:
        st.session_state.messages.append({"role": "user", "content": job})
        with st.chat_message("user"):
            st.markdown(job)
        if not spend_query():
            pass
        elif review_plan:
            try:
                agent = service.make_agent(SETTINGS, api_key)
                with st.spinner("Drafting a search plan…"):
                    plan = agent.plan(job, st.session_state.history)
                st.session_state.pending_plan = {"question": job, "plan": plan}
                st.rerun()
            except LLMError as exc:
                st.error(str(exc))
        else:
            with st.chat_message("assistant", avatar="🧠"):
                run_research(job)

pending = st.session_state.pending_plan
if pending:
    with st.chat_message("assistant", avatar="🧠"):
        st.markdown("**Review the search plan** — edit the queries (one per line), then run.")
        with st.form("plan_form"):
            text = st.text_area("Search queries", value="\n".join(pending["plan"]["queries"]), height=130)
            go, cancel = st.columns([1, 1])
            run_clicked = go.form_submit_button("▶ Run research", type="primary", use_container_width=True)
            cancel_clicked = cancel.form_submit_button("Cancel", use_container_width=True)
        if run_clicked:
            queries = [q.strip() for q in text.splitlines() if q.strip()][:5]
            if queries:
                st.session_state.approved = {"question": pending["question"],
                                             "plan": {**pending["plan"], "queries": queries}}
                st.session_state.pending_plan = None
                st.rerun()
            else:
                st.error("Add at least one query.")
        if cancel_clicked:
            st.session_state.pending_plan = None
            st.session_state.messages.pop()            # drop the unanswered question
            st.rerun()

st.markdown('<div class="ns-foot">NeuroScholar · data from PubMed (NCBI) and Europe PMC · '
            'built with LangGraph, LangChain and Streamlit</div>', unsafe_allow_html=True)


# --------------------------------------------------------------- saved chats (sidebar, filled last)
if chats_box is not None and USER and STORE:
    with chats_box:
        st.subheader("Your chats")
        st.button("➕ New chat", on_click=new_chat, use_container_width=True, key="new_chat")
        try:
            convs = STORE.list_conversations(USER["id"], limit=15)
        except Exception:
            convs = []
            st.session_state.store_error = db_problem("Chat history is unavailable.")
        for conv in convs:
            current = conv["id"] == st.session_state.conversation_id
            st.button(("▶ " if current else "") + conv["title"], key=f"conv_{conv['id']}", on_click=open_chat,
                      args=(conv["id"],), use_container_width=True)
        if not convs:
            st.caption("No saved chats yet. Ask a question and it will appear here.")
        with st.expander("Manage history"):
            if st.session_state.conversation_id:
                st.button("Delete this chat", on_click=delete_chat, use_container_width=True, key="del_chat")
            sure = st.checkbox("I want to delete ALL my saved chats", key="del_all_confirm")
            st.button("Delete all my history", on_click=delete_everything, disabled=not sure,
                      use_container_width=True, key="del_all")
            st.caption("Chats you save are stored in this app's database, tied to your Google account. "
                       "Only you can open them, and you can delete them at any time.")
        if st.session_state.store_error:
            st.warning(st.session_state.pop("store_error"))
elif chats_box is not None and USER:              # signed in, but the database could not be opened
    chats_box.warning("Chat history is unavailable. Chats from this session are not being saved.")
