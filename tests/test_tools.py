import pytest

from neuroscholar import tools
from neuroscholar.config import Settings
from neuroscholar.tools import (APIError, Paper, clean_text, default_searchers, europepmc_search,
                                parse_europepmc_json, parse_pubmed_xml, pubmed_search)

PUBMED_XML = """<?xml version="1.0"?>
<PubmedArticleSet>
 <PubmedArticle>
  <MedlineCitation>
   <PMID Version="1">111</PMID>
   <Article>
    <Journal><JournalIssue><PubDate><Year>2021</Year></PubDate></JournalIssue><Title>Neuron</Title></Journal>
    <ArticleTitle>Sleep and <i>hippocampal</i> replay.</ArticleTitle>
    <Abstract>
      <AbstractText Label="BACKGROUND">Sleep is thought to aid memory.</AbstractText>
      <AbstractText Label="RESULTS">Replay during <i>slow-wave</i> sleep predicted later recall in rats.</AbstractText>
    </Abstract>
    <AuthorList>
      <Author><LastName>Smith</LastName><Initials>J</Initials></Author>
      <Author><CollectiveName>Sleep Consortium</CollectiveName></Author>
    </AuthorList>
   </Article>
  </MedlineCitation>
  <PubmedData><ArticleIdList>
    <ArticleId IdType="pubmed">111</ArticleId><ArticleId IdType="doi">10.1000/xyz123</ArticleId>
  </ArticleIdList></PubmedData>
 </PubmedArticle>
 <PubmedArticle>
  <MedlineCitation><PMID>222</PMID><Article>
    <Journal><JournalIssue><PubDate><MedlineDate>2019 Jan-Feb</MedlineDate></PubDate></JournalIssue><Title>J X</Title></Journal>
    <ArticleTitle>No abstract paper</ArticleTitle>
  </Article></MedlineCitation>
 </PubmedArticle>
 <PubmedArticle>
  <MedlineCitation><PMID>333</PMID><Article>
    <Journal><JournalIssue><PubDate><MedlineDate>2019 Jan-Feb</MedlineDate></PubDate></JournalIssue><Title>J Y</Title></Journal>
    <ArticleTitle>Medline date paper</ArticleTitle>
    <Abstract><AbstractText>Dopamine neurons encode reward prediction errors during learning in primates and rodents.</AbstractText></Abstract>
  </Article></MedlineCitation>
 </PubmedArticle>
</PubmedArticleSet>"""

EPMC_JSON = {"resultList": {"result": [
    {"id": "111", "source": "MED", "pmid": "111", "doi": "10.1000/xyz123", "title": "Astrocytes &amp; plasticity",
     "abstractText": "<h4>Background</h4><p>Astrocytes regulate synaptic plasticity through gliotransmission in the hippocampus.</p>",
     "authorString": "Smith J, Doe A.", "journalTitle": "Glia", "pubYear": "2022"},
    {"id": "PPR999", "source": "PPR", "doi": "10.1101/2023.01.01.1", "title": "A preprint on grid cells",
     "abstractText": "Grid cells in entorhinal cortex show distorted firing fields in novel environments, a preprint study.",
     "authorString": "Roe R", "pubYear": "2023"},
    {"id": "5", "source": "MED", "pmid": "5", "title": "Short", "abstractText": "too short"},
]}}


class Resp:
    def __init__(self, data=None, text=""):
        self._data, self.text = data, text

    def json(self):
        return self._data


def test_parse_pubmed_xml_handles_structure_inline_tags_and_filters():
    papers = parse_pubmed_xml(PUBMED_XML)
    assert [p.pmid for p in papers] == ["111", "333"]          # 222 has no abstract -> dropped
    p = papers[0]
    assert p.title == "Sleep and hippocampal replay."
    assert p.abstract.startswith("Background: Sleep is thought") and "Results: Replay during slow-wave sleep" in p.abstract
    assert p.authors == "Smith J, Sleep Consortium"
    assert (p.year, p.doi, p.journal, p.uid) == ("2021", "10.1000/xyz123", "Neuron", "PMID:111")
    assert p.url == "https://pubmed.ncbi.nlm.nih.gov/111/"
    assert papers[1].year == "2019"                             # parsed from MedlineDate


def test_pubmed_search_makes_two_calls_and_passes_key():
    calls = []

    def fake_get(url, params, **kw):
        calls.append((url, params))
        if url.endswith("esearch.fcgi"):
            return Resp({"esearchresult": {"idlist": ["111", "333"]}})
        return Resp(text=PUBMED_XML)

    papers = pubmed_search("sleep", 5, api_key="K", email="a@b.c", http_get=fake_get)
    assert len(papers) == 2
    assert calls[0][1]["term"] == "sleep" and calls[0][1]["api_key"] == "K" and calls[0][1]["email"] == "a@b.c"
    assert calls[1][1]["id"] == "111,333"


def test_pubmed_search_no_hits_skips_fetch():
    calls = []

    def fake_get(url, params, **kw):
        calls.append(url)
        return Resp({"esearchresult": {"idlist": []}})

    assert pubmed_search("zzz", http_get=fake_get) == []
    assert len(calls) == 1


def test_parse_europepmc_json():
    papers = parse_europepmc_json(EPMC_JSON)
    assert len(papers) == 2                                     # short abstract dropped
    a, b = papers
    assert a.title == "Astrocytes & plasticity" and a.abstract.startswith("Background Astrocytes regulate")
    assert (a.uid, a.source, a.journal, a.year) == ("PMID:111", "europepmc", "Glia", "2022")
    assert a.authors == "Smith J, Doe A"
    assert (b.uid, b.source, b.journal) == ("DOI:10.1101/2023.01.01.1", "preprint", "Preprint")
    assert b.url == "https://doi.org/10.1101/2023.01.01.1"


def test_europepmc_search_builds_queries():
    seen = []

    def fake_get(url, params, **kw):
        seen.append(params["query"])
        return Resp(EPMC_JSON)

    europepmc_search("astrocytes", http_get=fake_get)
    europepmc_search("grid cells", preprints_only=True, http_get=fake_get)
    assert seen == ["(astrocytes) AND HAS_ABSTRACT:y", "(grid cells) AND SRC:PPR"]


def test_dedup_key_prefers_doi_then_pmid_then_title():
    assert Paper("a", "T", doi="10.1/ABC").dedup_key() == "doi:10.1/abc"
    assert Paper("a", "T", pmid="5").dedup_key() == "pmid:5"
    assert Paper("a", "Hello, World!").dedup_key() == "title:hello world"


def test_paper_roundtrip_ignores_unknown_fields():
    p = Paper("PMID:1", "T", abstract="x" * 70, pmid="1")
    d = {**p.to_dict(), "retrieval_score": 0.4, "grade": 3}
    assert Paper.from_dict(d) == p


def test_clean_text():
    assert clean_text("<b>A</b> &amp;  B\n C") == "A & B C"
    assert clean_text(None) == ""


def test_langchain_tools_wrap_search_functions(monkeypatch):
    sample = [Paper("PMID:1", "Title", abstract="a" * 80, pmid="1")]
    monkeypatch.setattr(tools, "pubmed_search", lambda q, n, key, email: sample)
    monkeypatch.setattr(tools, "europepmc_search",
                        lambda q, n, preprints_only=False: [] if not preprints_only else sample)
    searchers = {s.name: s for s in default_searchers(Settings())}
    assert [p.uid for p in searchers["PubMed"].fn("sleep", 3)] == ["PMID:1"]
    assert searchers["Europe PMC"].fn("sleep", 3) == []
    assert searchers["Preprints"].preprint and searchers["Preprints"].fn("x", 3)
    tool = tools.make_langchain_tools(Settings())["pubmed"]
    assert tool.name == "pubmed_search" and "query" in tool.args


def test_langchain_tool_validates_arguments():
    tool = tools.make_langchain_tools(Settings())["pubmed"]
    with pytest.raises(Exception):
        tool.invoke({"query": "x", "max_results": 999})


def test_get_raises_apierror_after_retries(monkeypatch):
    import requests

    def boom(*a, **k):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(requests, "get", boom)
    monkeypatch.setattr(tools.time, "sleep", lambda s: None)
    with pytest.raises(APIError) as exc:
        tools._get("http://x", {}, retries=1)
    assert "2 attempts" in str(exc.value)


def test_europepmc_general_search_never_returns_preprints():
    """The default Europe PMC index includes preprints; only the dedicated preprint tool may return them."""
    abstract = "This abstract is comfortably longer than the sixty character minimum for inclusion."
    payload = {"resultList": {"result": [
        {"id": "111", "source": "MED", "pmid": "111", "title": "Peer reviewed paper", "abstractText": abstract,
         "pubYear": "2022"},
        {"id": "PPR222", "source": "PPR", "doi": "10.1101/2022.01.01.1", "title": "A bioRxiv preprint",
         "abstractText": abstract, "pubYear": "2022"},
    ]}}
    def fake_get(url, params, **kw):
        # Mimic the server: "SRC:PPR" restricts to preprints, otherwise everything comes back.
        if "SRC:PPR" in params["query"]:
            return Resp({"resultList": {"result": payload["resultList"]["result"][1:]}})
        return Resp(payload)

    general = europepmc_search("sleep", http_get=fake_get)
    only_preprints = europepmc_search("sleep", preprints_only=True, http_get=fake_get)
    assert [p.source for p in general] == ["europepmc"]
    assert [p.source for p in only_preprints] == ["preprint"]
