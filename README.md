# 🧠 NeuroScholar — Agentic Neuroscience Literature Assistant

An agentic RAG application. You ask a neuroscience research question; a **LangGraph** agent plans the searches, retrieves papers from **PubMed, Europe PMC and preprint servers**, grades their relevance, rewrites its own queries when results are poor, writes a **cited** review, and **fact-checks its own claims** before showing you the answer — all behind a Streamlit web UI.

> Research tool only. Answers are generated from abstracts and are **not medical advice**. Always read the cited papers.

## How it works, step by step (read this first)

Follow one question through the system. Every box is a LangGraph node in `neuroscholar/graph.py`.

```
 question
    │
 [Guardrail]  too long / looks like a prompt-injection?  ──► refused, nothing is searched       (guardrails.py)
    │
 [Planner]    LLM → standalone question, sub-questions, search queries, and a ROUTE label       (routing.py)
    │            route = off_topic ──► polite refusal;  route = clinical ──► preprints skipped
    │
 [Retriever]  PubMed + Europe PMC (+ preprints) searched in parallel → saved in the SQLite cache
    │            ↳ BM25 ranks the whole cache  ↳ optional reranker (cross-encoder) reorders
    │            ↳ MMR removes near-duplicates so the candidates cover different ground          (rank.py)
    │
 [Grader]     LLM scores every candidate 0–3; only 2–3 stay as evidence
    │            too few good papers? ──► [Rewriter] makes new queries and loops back (max 2 times)
    │
 [Passages]   For each evidence paper pick WHAT TEXT the writer sees                             (passages.py)
    │            open-access paper → download full text → split into chunks (ingest.py)
    │            → BM25 (+ vector search) → reciprocal-rank fusion → best 3 chunks
    │            otherwise → the abstract.  Contextual compression keeps only the sentences
    │            closest to the question so the total stays inside MAX_CONTEXT_CHARS.
    │            Your uploaded PDFs go through the same steps but stay private.
    │
 [Synthesizer] LLM writes the review using ONLY the numbered evidence, with [n] citations
    │
 [Critic]     Code checks citation numbers; LLM checks each claim against its source
    │            problems? ──► back to the Synthesizer once (MAX_CRITIC_ROUNDS)
    │
 [Reporter]   Validates and renumbers citations in code, builds the reference list,
              links every claim to its closest source sentence (grounding.py),
              adds a "not medical advice" note for personal health questions.
```

### What each upgrade does and where it lives

| Idea from your plan | File | Switch (`.env`) |
|---|---|---|
| Multi-query generation, query rewriting | `graph.py` (planner, rewriter) | `MAX_REWRITES` |
| Domain-aware routing | `routing.py`, planner prompt | `USE_ROUTING` |
| Hybrid retrieval (BM25 + vectors) | `retrieval.py`, `passages.py` | `USE_DENSE_EMBEDDINGS` |
| MMR | `rank.py` | `USE_MMR` |
| Reranking | `embeddings.py` (cross-encoder), `graph.py`, `passages.py` | `USE_RERANKER` |
| Contextual compression | `rank.compress` | `USE_COMPRESSION` |
| Document ingestion + text splitting | `ingest.py` (PMC full text, PDF upload) | `USE_FULLTEXT` |
| Vector store (Pinecone) | `vectorstore.py` | `VECTOR_BACKEND=pinecone`, `PINECONE_API_KEY` |
| Prompt templating | `prompts.py` (`PromptTemplate`) | – |
| Answer grounding | `grounding.py`, critic node | – |
| Context window optimisation | `passages.py` budget | `MAX_CONTEXT_CHARS` |
| Citations, guardrails | `citations.py`, `guardrails.py` | – |
| Evaluation: Ragas | `evaluation/ragas_eval.py` | – |
| Evaluation: LangSmith | traces every node automatically | `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY` |

Pinecone only ever receives **public** PubMed/PMC text. Uploaded PDFs use an in-memory store and are never cached or sent to Pinecone (their passages do go to your LLM provider when answering).

### Measure every upgrade
```bash
python -m evaluation.ragas_eval --variants full,no_mmr,no_compression,no_routing --limit 5
```
Each variant switches one feature off and prints faithfulness, answer relevancy, context precision and context recall side by side in `evaluation/RAGAS_RESULTS.md`. Review the AI-drafted `reference` answers in `evaluation/questions.json` first. Report only your own measured numbers.

### New environment variables
`USE_ROUTING`, `USE_MMR`, `USE_COMPRESSION`, `USE_FULLTEXT` (default on) · `USE_RERANKER`, `USE_DENSE_EMBEDDINGS` (default off, download a small local model) · `VECTOR_BACKEND`, `PINECONE_API_KEY`, `PINECONE_INDEX` · `MAX_CONTEXT_CHARS` · `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`. The default Groq model is now `openai/gpt-oss-120b` (the old Llama model was retired).

## Saved chats and Google sign-in (optional)

Without any setup the app works as a guest: nothing is saved. With sign-in, each person gets their own chat list in the sidebar (reopen, continue or delete past chats). Chats are stored in a database and are always filtered by the Google account id, so users never see each other's chats.

**1. Supabase (free Postgres)**
1. supabase.com → New project. Choose a region near you and set a database password.
2. *Project Settings → Database → Connection string*: copy the **Session pooler** URI (the direct connection is IPv6-only and often fails from hosting platforms). Replace `[YOUR-PASSWORD]`; encode special characters such as `@` as `%40`.
3. Put it in the secrets as `DATABASE_URL`. The tables are created automatically on first use, with Row Level Security switched on so Supabase's public API cannot read them.

**2. Google sign-in**
1. console.cloud.google.com → create a project → *APIs & Services → OAuth consent screen* → External → fill in the app name and your email. While the app is in "Testing", only emails you add as *Test users* can sign in; click *Publish app* to let anyone in (basic profile and email need no verification).
2. *Credentials → Create credentials → OAuth client ID → Web application*. Add these **Authorized redirect URIs**: `http://localhost:8501/oauth2callback` and, once deployed, `https://<your-app>.streamlit.app/oauth2callback`.
3. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and fill in `client_id`, `client_secret`, a random `cookie_secret`, and the `redirect_uri` for where the app runs. On Streamlit Cloud paste the same text into *Settings → Secrets*.
4. `pip install -r requirements.txt` (adds `psycopg` and `Authlib`), then `streamlit run app.py`. A *Sign in with Google* button appears in the sidebar.

Set `REQUIRE_LOGIN = "true"` to show only a sign-in screen to guests. That screen offers Google sign-in and username/password accounts (salted scrypt hashes, 15-minute lock after 5 wrong passwords). New accounts must confirm an emailed 6-digit code, and "Forgot password" works the same way, so set `SMTP_USER` and `SMTP_PASSWORD` (for Gmail, an app password; optional `SMTP_HOST`, `SMTP_PORT`, `SMTP_FROM`). A cookie keeps password users signed in for 7 days; logging out or resetting the password revokes it. Locally you can skip Supabase: signed-in chats then go to `data/chats.db`.

Privacy: saved chats contain the questions and generated reports. The sidebar has *Delete this chat* and *Delete all my history*. If you deploy publicly, tell users what is stored. Keep `secrets.toml` and `.env` out of Git and out of Docker images (the `.dockerignore` already excludes them; mount the secrets file at run time as shown in `docker-compose.yml`).

## What makes it "agentic" (not just RAG)

| Step | What it does |
|---|---|
| **Planner** | Turns the question (and chat history, for follow-ups) into sub-questions + PubMed-style queries |
| **Retriever** | Calls PubMed, Europe PMC and preprint tools (LangChain tools) in parallel; caches every paper in SQLite; ranks the pool with hybrid BM25 (+ optional dense embeddings) |
| **Grader** | LLM scores each candidate 0–3 for relevance; low scorers are discarded |
| **Rewriter** | If too little relevant evidence survives, rewrites the queries and loops (bounded) |
| **Synthesizer** | Writes the review using *only* the numbered evidence, with `[n]` citations |
| **Critic** | Checks every claim against its cited abstract; sends the draft back for revision if unsupported (bounded) |
| **Reporter** | Validates citations in plain code, renumbers them, builds the reference list, and discloses any concerns the critic still has |

```mermaid
graph TD;
	__start__([start]):::first
	planner(planner)
	retriever(retriever)
	grader(grader)
	rewriter(rewriter)
	synthesizer(synthesizer)
	critic(critic)
	reporter(reporter)
	__end__([end]):::last
	__start__ -.-> planner;
	__start__ -.->|plan approved by user| retriever;
	planner --> retriever;
	retriever --> grader;
	grader -.->|too little evidence| rewriter;
	grader -.->|enough evidence| synthesizer;
	rewriter --> retriever;
	synthesizer --> critic;
	critic -.->|revise| synthesizer;
	critic -.->|pass| reporter;
	reporter --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
*(Generated from the compiled graph with `python -m scripts.export_graph`.)*

**Safeguards built in**
- Citation numbers are validated and renumbered in code; a fabricated `[9]` can never reach the report.
- If nothing relevant is found, the app says so instead of guessing.
- If a source API fails, the run continues with the others and shows a warning; if *all* fail it stops cleanly.
- Abstracts are treated as untrusted input (fenced in prompts, with an instruction to ignore embedded instructions).
- Loops are bounded (`MAX_REWRITES`, `MAX_CRITIC_ROUNDS`), and a per-session query limit protects your API bill on public deployments.
- Human-in-the-loop option: *Review the search plan first* lets the user edit queries before any search runs.

## Project structure

```
neuroscholar/
├── app.py                    # Streamlit UI (chat, tabs: report / evidence / trace / stats)
├── neuroscholar/
│   ├── graph.py              # LangGraph agent: nodes, routing, ResearchAgent
│   ├── tools.py              # PubMed + Europe PMC clients, wrapped as LangChain tools
│   ├── retrieval.py          # BM25 + optional dense embeddings (RRF fusion)
│   ├── cache.py              # SQLite paper cache (the local knowledge base)
│   ├── citations.py          # citation validation / renumbering / reference formatting
│   ├── llm.py                # LangChain chat-model wrapper (Anthropic, or Gemini/Groq/OpenAI via OpenAI-compatible API)
│   ├── prompts.py            # every prompt in one place
│   ├── db.py                 # saved chats (Postgres / SQLite), always filtered by user
│   ├── auth.py               # Google sign-in helper (st.login)
│   ├── config.py             # settings from .env / environment
│   └── service.py            # agent factory used by the UI
├── evaluation/               # baseline-vs-agent benchmark (questions.json, run_eval.py)
├── tests/                    # 115 tests (no network / API key needed)
├── scripts/
│   ├── check_live.py         # 10-second connectivity check for PubMed / Europe PMC / Anthropic
│   └── export_graph.py       # prints the Mermaid diagram above
├── .env                      # your configuration (git-ignored) — put your API key here
├── .env.example  .gitignore  .dockerignore
├── .streamlit/config.toml    # theme;  secrets.toml.example = template for hosting secrets
├── Dockerfile  requirements.txt  requirements-dev.txt
```

## Free API options
No paid key is needed. Set `LLM_PROVIDER` in `.env` and paste the matching key:

| Provider | Cost | Get a key | `.env` |
|---|---|---|---|
| **Google Gemini** | free tier (rate-limited) | aistudio.google.com/apikey | `LLM_PROVIDER=gemini` + `GEMINI_API_KEY=...` |
| **Groq** | free tier (rate-limited) | console.groq.com → API Keys | `LLM_PROVIDER=groq` + `GROQ_API_KEY=...` |
| Anthropic / OpenAI | paid, prepaid credits | console.anthropic.com / platform.openai.com | `LLM_PROVIDER=anthropic` / `openai` |

Free tiers have per-minute and per-day limits, and their terms (including whether prompts may be used for training) change - read the provider's current terms. A run makes ~5-8 model calls, so a rate-limit message just means: wait a minute and retry. Smaller/free models follow the JSON and citation rules less reliably; the app's fallbacks and citation validation still apply, but answer quality can be lower than with a top-tier model. If you see "model not found", set `LLM_MODEL` to a model id currently shown in the provider's console.

## Run it locally

Requires **Python 3.11+** (developed and tested on 3.13).

```bash
cd neuroscholar
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env                  # Windows: copy .env.example .env
# 1) put your key in .env  (e.g. GEMINI_API_KEY=... with LLM_PROVIDER=gemini; free key at https://aistudio.google.com/apikey)
# 2) check that everything is reachable from your machine:
python -m scripts.check_live
# 3) start the app:
streamlit run app.py                 # opens http://localhost:8501
```

### Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` (shipped `.env`: `gemini`) | `gemini` / `groq` (free tiers), `anthropic` / `openai` (paid). |
| `GEMINI_API_KEY` / `GROQ_API_KEY` / `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | – | **Required:** the key for the provider you chose. |
| `LLM_MODEL` | provider default | Model id. Free-tier model names change; override if you see "model not found". `LLM_BASE_URL` overrides the endpoint. |
| `NCBI_API_KEY`, `NCBI_EMAIL` | empty | Optional; raises the PubMed rate limit (~3 → ~10 req/s). Free at ncbi.nlm.nih.gov/account. |
| `RESULTS_PER_QUERY` | 8 | Papers requested per source per query. |
| `TOP_K_CANDIDATES` / `MAX_EVIDENCE` | 12 / 8 | Papers graded per round / kept as evidence. |
| `MIN_RELEVANT` | 3 | Below this many relevant papers the agent rewrites its queries. |
| `MAX_REWRITES` / `MAX_CRITIC_ROUNDS` | 2 / 1 | Loop bounds. |
| `MAX_QUERIES_PER_SESSION` | 10 | Free queries per visitor when *your* key is used; visitors can paste their own key to go beyond. |
| `INCLUDE_PREPRINTS` | true | Include bioRxiv/medRxiv (via Europe PMC); labelled “preprint” in references. |
| `USE_DENSE_EMBEDDINGS` | false | Also `pip install fastembed` to add dense retrieval (falls back to BM25 if unavailable). |

## Deploy it

Never upload `.env` — it is git-ignored. Put the key in the platform's **secrets** instead. All options below use the same code.

### Option A — Streamlit Community Cloud (easiest, free)
1. Push the project to a GitHub repository (the `.gitignore` keeps `.env` out).
   ```bash
   git init && git add . && git commit -m "NeuroScholar"
   git branch -M main && git remote add origin https://github.com/<you>/neuroscholar.git && git push -u origin main
   ```
2. Go to **share.streamlit.io** → *Create app* → pick the repo, branch `main`, main file `app.py`.
3. Open *Advanced settings* → choose Python 3.12 or 3.13 and paste your secrets (same layout as `.streamlit/secrets.toml.example`; `[auth]` stays last):
   ```toml
   LLM_PROVIDER = "groq"
   GROQ_API_KEY = "..."
   MAX_QUERIES_PER_SESSION = "5"
   DATABASE_URL = "postgresql://...session-pooler-string..."

   [auth]
   redirect_uri = "https://<your-app>.streamlit.app/oauth2callback"
   cookie_secret = "<long random string>"
   client_id = "....apps.googleusercontent.com"
   client_secret = "..."
   server_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"
   ```
   Always set `DATABASE_URL` when hosted: the local SQLite file is lost on restart.
4. **Deploy.** You get a public `*.streamlit.app` URL for your resume.

### Option B — Hugging Face Spaces (Docker)
1. Create a new Space → SDK **Docker**.
2. Put this block at the very top of the Space's `README.md` (Spaces read its settings from there):
   ```yaml
   ---
   title: NeuroScholar
   emoji: 🧠
   colorFrom: indigo
   colorTo: purple
   sdk: docker
   app_port: 7860
   pinned: false
   ---
   ```
3. Push the project to the Space's git remote (`git remote add space https://huggingface.co/spaces/<you>/neuroscholar && git push space main`).
4. In the Space → *Settings → Variables and secrets*, add `LLM_PROVIDER` and the matching API key (for example `GROQ_API_KEY`).

### Option C — Render / Railway / any Docker host
- **Render:** New → *Web Service* → connect the GitHub repo → runtime **Docker** → add `LLM_PROVIDER` and the matching API key as environment variables. The `Dockerfile` reads the `PORT` the platform provides.
- **Anywhere with Docker:**
  ```bash
  docker build -t neuroscholar .
  docker run -p 7860:7860 -e LLM_PROVIDER=groq -e GROQ_API_KEY=... neuroscholar     # http://localhost:7860
  ```

### Things to know about free hosting
- **Cold starts:** free tiers sleep when idle; the first visit after a pause takes a few seconds.
- **Ephemeral disk:** the SQLite paper cache resets on restart. Nothing breaks — it just rebuilds as people ask questions. (If the disk is read-only the app automatically falls back to an in-memory cache.)
- **Cost control:** with a shared server key, every visitor gets `MAX_QUERIES_PER_SESSION` free queries, then is asked to paste their own key (used only for their browser session, never stored). Set a **monthly spend limit** in the Anthropic console too — a per-session limit is not a hard cap against someone opening many sessions.
- **Privacy:** questions are sent to the Anthropic API and to PubMed / Europe PMC. Don't deploy publicly for sensitive queries without telling users.

## Evaluate it (this is what makes it resume-worthy)

```bash
python -m evaluation.run_eval --mode both --limit 12
```
Runs each question through a **plain-RAG baseline** (one query → top-5 → one writing call) and the **agentic pipeline**, then reports term coverage, citation validity, LLM-judged faithfulness, evidence count, rewrites, latency and tokens in a table (`evaluation/RESULTS.md`, `results.json`). Add your own questions with expected key terms to `evaluation/questions.json`, and use `--judge-model` to judge with a different model than the one that wrote the answers. Report your *measured* numbers — don't quote anyone else's.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q          # 115 tests, no network or API key needed
```
They cover the XML/JSON parsers, retrieval ranking, cache, citation handling, every agent path (happy path, query rewrite, critic revision, fabricated citations, failing sources, unparseable model output, user-approved plans) and the UI flows (via Streamlit's `AppTest`).

## Known limitations
- Summaries come from **abstracts**, not full text, so details and caveats in the methods/results sections can be missed.
- The critic is an LLM; it reduces but does not eliminate unsupported claims. Remaining concerns are shown under *Verification notes*.
- Quality depends on search terms: unusual jargon can return little. The rewrite loop and plan review exist for this.
- Preprints are not peer reviewed.

## Troubleshooting
| Symptom | Fix |
|---|---|
| “No … API key configured” | Set the key for your `LLM_PROVIDER` in `.env` (or hosting secrets), or paste a key in the sidebar. |
| “authentication failed” / “model name was not found” / “rate limit or quota” | Check the key; set `LLM_MODEL` to a model your account can use; on free tiers wait a minute and retry. |
| Warnings like “PubMed failed …” | Run `python -m scripts.check_live`; usually a firewall / proxy or temporary NCBI outage. |
| Empty / “could not find enough relevant papers” | Rephrase with standard terminology; open the **Agent trace** tab to see what ran. |
| Slow answers | Lower *Papers per source*, or turn preprints off in the sidebar. |

## Resume bullets (fill in *your* measured numbers)
- Built **NeuroScholar**, a LangGraph agentic RAG pipeline (LangGraph) that plans searches, retrieves from PubMed / Europe PMC / preprints through LangChain tools, grades its own retrieval, rewrites failing queries, and fact-checks generated claims against sources.
- Implemented hybrid BM25 + optional dense retrieval, deterministic citation validation, SQLite caching and bounded self-correction loops; wrote a 110-test suite covering parsers, agent paths and UI.
- Evaluated against a plain-RAG baseline on a custom benchmark (faithfulness X → Y, citation validity X → Y); deployed publicly with per-session cost controls.
# Neuro_scholar
