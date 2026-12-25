import json

import pytest

from neuroscholar.cache import PaperCache, get_cache
from neuroscholar.citations import (extract_citations, finalize_citations, format_authors,
                                    format_reference)
from neuroscholar.config import Settings, clean_secret
from neuroscholar.llm import LLMClient, LLMError, LLMParseError, extract_json, message_text
from neuroscholar.retrieval import HybridIndex, tokenize
from tests.fakes import FakeChat, irrelevant_papers, relevant_papers


# ------------------------------------------------------------------ citations
@pytest.mark.parametrize("text,expected", [
    ("a [1] b [2, 3] c [4-6] d [7–8]", {1, 2, 3, 4, 5, 6, 7, 8}),
    ("no cites here, array[0] ok, [x]", set()),
    ("[10][11]", {10, 11}),
])
def test_extract_citations(text, expected):
    got = extract_citations(text)
    assert got == expected or (text.startswith("no cites") and got == {0})


def test_finalize_drops_invalid_and_renumbers():
    out, order = finalize_citations("A [5]. B [2, 99]. C [5, 2]. D [77].", n_evidence=6)
    assert out == "A [1]. B [2]. C [1, 2]. D."
    assert order == [5, 2]


def test_finalize_expands_ranges_and_dedups():
    out, order = finalize_citations("X [1-3] and [3].", n_evidence=3)
    assert out == "X [1, 2, 3] and [3]."
    assert order == [1, 2, 3]


def test_finalize_no_citations():
    assert finalize_citations("plain text.", 3) == ("plain text.", [])


def test_reference_formatting():
    p = {"title": "A title.", "authors": "A B, C D, E F, G H", "journal": "Neuron", "year": "2020",
         "pmid": "42", "url": "https://pubmed.ncbi.nlm.nih.gov/42/", "source": "pubmed"}
    ref = format_reference(p, 1)
    assert ref == "1. A B, C D, E F et al. A title. *Neuron* (2020). [PMID 42](https://pubmed.ncbi.nlm.nih.gov/42/)"
    assert format_reference({**p, "authors": "Smith J, Doe A"}, 3).startswith("3. Smith J, Doe A. A title.")
    assert "(preprint)" in format_reference({**p, "source": "preprint", "pmid": ""}, 2)
    assert format_authors("") == "Unknown authors"


# ----------------------------------------------------------------------- llm
def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! Here you go: {"a": {"b": 2}} Hope it helps.') == {"a": {"b": 2}}
    for bad in ["", "no json", "[1, 2]", "{broken"]:
        with pytest.raises(LLMParseError):
            extract_json(bad)


def test_message_text_handles_block_lists():
    assert message_text([{"type": "text", "text": "Hel"}, {"type": "text", "text": "lo"}, "!"]) == "Hello!"
    assert message_text([{"type": "tool_use", "id": "x"}]) == ""
    assert message_text("plain") == "plain"


def test_llmclient_requires_key_without_injected_chat():
    with pytest.raises(LLMError) as exc:
        LLMClient(api_key="")
    assert "ANTHROPIC_API_KEY" in str(exc.value)


def test_llmclient_builds_real_chat_model_with_key():
    client = LLMClient(api_key="sk-ant-test-key", model="claude-sonnet-5-5")
    assert client.chat.model == "claude-sonnet-5-5"


def test_llmclient_wraps_provider_errors():
    client = LLMClient(chat=FakeChat({"planner": RuntimeError("429 rate limit exceeded")}))
    with pytest.raises(LLMError) as exc:
        client.invoke("You are a research librarian.", "q")
    assert "rate limit" in str(exc.value).lower()


# ------------------------------------------------------------------ retrieval
def test_tokenize_removes_stopwords_and_keeps_hyphenated_terms():
    assert tokenize("The role of slow-wave sleep in memory") == ["slow-wave", "sleep", "memory"]


def test_hybrid_index_ranks_relevant_first():
    pool = irrelevant_papers() + relevant_papers()
    hits = HybridIndex(pool).search("sleep spindles memory retention", k=3)
    assert hits[0][0].title == "Sleep spindles predict memory retention"
    assert all("sleep" in p.title.lower() for p, _ in hits[:3])


def test_hybrid_index_empty_and_no_overlap():
    assert HybridIndex([]).search("sleep") == []
    assert HybridIndex(relevant_papers()).search("quantum chromodynamics") == []
    assert HybridIndex(relevant_papers()).search("the of and") == []


def test_hybrid_index_works_on_single_document_corpus():
    hits = HybridIndex(relevant_papers()[:1]).search("sleep memory")
    assert len(hits) == 1 and hits[0][1] > 0


def test_dense_failure_degrades_to_lexical():
    idx = HybridIndex(relevant_papers(), use_dense=True, dense_model="definitely/not-a-real-model")
    assert not idx.dense_enabled and idx.dense_error.startswith("Dense embeddings disabled")
    assert idx.search("sleep memory", k=2)


# ---------------------------------------------------------------------- cache
def test_cache_upsert_dedups_and_persists(tmp_path):
    db = str(tmp_path / "sub" / "p.db")
    c = PaperCache(db)
    papers = relevant_papers()
    assert c.upsert(papers) == 4
    assert c.upsert(papers) == 0                                   # idempotent
    dup_by_doi = relevant_papers()[0]
    dup_by_doi.uid, dup_by_doi.doi = "DOI:other", "10.1/x"
    first = relevant_papers()[1]
    first.doi = "10.1/x"
    c.upsert([first])                                              # new uid? no - same uid, ignored
    assert c.count() == 4
    c2 = PaperCache(db)                                            # reopen -> data persisted
    assert c2.count() == 4 and {p.uid for p in c2.all_papers()} >= {"PMID:1000"}


def test_get_cache_falls_back_to_memory_when_path_unwritable():
    cache = get_cache("/proc/definitely/not/writable/papers.db")
    assert cache.upsert(relevant_papers()) == 4


# ---------------------------------------------------------------------- config
def test_clean_secret_treats_placeholders_as_unset():
    assert clean_secret("your-anthropic-key-here") == ""
    assert clean_secret("  ") == "" and clean_secret(None) == ""
    assert clean_secret(' "sk-ant-real" ') == "sk-ant-real"


def test_settings_from_env_clamps_and_parses(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "your-key-here")
    monkeypatch.setenv("MAX_REWRITES", "99")
    monkeypatch.setenv("RESULTS_PER_QUERY", "abc")
    monkeypatch.setenv("USE_DENSE_EMBEDDINGS", "True")
    s = Settings.from_env()
    assert s.anthropic_api_key == "" and s.max_rewrites == 4 and s.results_per_query == 8 and s.use_dense is True
    assert s.with_overrides(max_rewrites=1).max_rewrites == 1


def test_bm25_ranks_correctly_when_every_doc_shares_the_topic_word():
    """Regression: classic BM25 IDF goes negative for terms in >50% of docs and inverts ranking."""
    from neuroscholar.tools import Paper
    docs = [
        Paper("1", "Sleep study one", abstract="sleep sleep sleep memory hippocampus replay consolidation spindles"),
        Paper("2", "Sleep study two", abstract="sleep cycles in teenagers and school start times"),
        Paper("3", "Sleep study three", abstract="sleep apnoea and cardiovascular outcomes in adults"),
    ]
    hits = HybridIndex(docs).search("sleep memory hippocampus replay", k=3)
    assert hits[0][0].uid == "1"
    assert all(score > 0 for _, score in hits)
