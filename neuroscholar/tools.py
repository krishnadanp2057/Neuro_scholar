"""Literature search tools: PubMed (NCBI E-utilities) and Europe PMC (incl. preprints).

Both APIs are free. Only abstracts / metadata are used - no paywalled full text.
The functions are exposed to the agent as LangChain ``StructuredTool`` objects.
"""
from __future__ import annotations

import html
import re
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from typing import Callable

import requests
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from .config import Settings

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
EUROPEPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
MIN_ABSTRACT_CHARS = 60


class APIError(RuntimeError):
    pass


# --------------------------------------------------------------------------- data model
@dataclass
class Paper:
    uid: str
    title: str
    abstract: str = ""
    authors: str = ""
    journal: str = ""
    year: str = ""
    pmid: str = ""
    doi: str = ""
    source: str = "pubmed"      # pubmed | europepmc | preprint
    url: str = ""
    pmcid: str = ""
    open_access: bool = False

    def dedup_key(self) -> str:
        if self.doi:
            return "doi:" + self.doi.lower()
        if self.pmid:
            return "pmid:" + self.pmid
        return "title:" + re.sub(r"\W+", " ", self.title.lower()).strip()

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Paper":
        fields = cls.__dataclass_fields__
        return cls(**{k: v for k, v in data.items() if k in fields})


def clean_text(text: str | None) -> str:
    """Strip HTML/XML tags and entities from API text and collapse whitespace."""
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _paper_url(pmid: str, doi: str, fallback: str = "") -> str:
    if pmid:
        return f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    if doi:
        return f"https://doi.org/{doi}"
    return fallback


# ----------------------------------------------------------------------------- HTTP
_throttle_lock = threading.Lock()
_last_call = {"t": 0.0}


def _throttle(min_interval: float) -> None:
    """NCBI allows ~3 requests/s without an API key and ~10/s with one."""
    with _throttle_lock:
        wait = _last_call["t"] + min_interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_call["t"] = time.monotonic()


def _get(url: str, params: dict, timeout: int = 20, retries: int = 2) -> requests.Response:
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = requests.get(
                url, params=params, timeout=timeout,
                headers={"User-Agent": "NeuroScholar/1.0 (research assistant)"},
            )
            if resp.status_code == 429 or resp.status_code >= 500:
                raise APIError(f"HTTP {resp.status_code} from {url}")
            resp.raise_for_status()
            return resp
        except (requests.RequestException, APIError) as exc:
            last = exc
            if attempt < retries:
                time.sleep(0.8 * (attempt + 1))
    raise APIError(f"Request failed after {retries + 1} attempts: {last}")


# ---------------------------------------------------------------------------- PubMed
def parse_pubmed_xml(xml_text: str) -> list[Paper]:
    root = ET.fromstring(xml_text)
    papers: list[Paper] = []
    for art in root.findall(".//PubmedArticle"):
        pmid = (art.findtext(".//MedlineCitation/PMID") or "").strip()
        title_el = art.find(".//ArticleTitle")
        title = clean_text("".join(title_el.itertext())) if title_el is not None else ""

        parts = []
        for ab in art.findall(".//Abstract/AbstractText"):
            text = clean_text("".join(ab.itertext()))
            label = ab.get("Label")
            if text:
                parts.append(f"{label.capitalize()}: {text}" if label else text)
        abstract = " ".join(parts)

        names = []
        for author in art.findall(".//AuthorList/Author"):
            last, initials = author.findtext("LastName"), author.findtext("Initials")
            if last:
                names.append(f"{last} {initials}".strip() if initials else last)
            elif author.findtext("CollectiveName"):
                names.append(author.findtext("CollectiveName"))

        year = (art.findtext(".//JournalIssue/PubDate/Year")
                or art.findtext(".//ArticleDate/Year") or "")
        if not year:
            medline = art.findtext(".//JournalIssue/PubDate/MedlineDate") or ""
            m = re.search(r"(19|20)\d{2}", medline)
            year = m.group(0) if m else ""

        doi = pmcid = ""
        for aid in art.findall(".//PubmedData/ArticleIdList/ArticleId"):
            if aid.get("IdType") == "doi" and aid.text:
                doi = aid.text.strip()
            if aid.get("IdType") == "pmc" and aid.text:
                pmcid = aid.text.strip()

        if not pmid or not title or len(abstract) < MIN_ABSTRACT_CHARS:
            continue
        papers.append(Paper(
            uid=f"PMID:{pmid}", title=title, abstract=abstract, authors=", ".join(names),
            journal=clean_text(art.findtext(".//Journal/Title")), year=year, pmid=pmid,
            doi=doi, source="pubmed", url=_paper_url(pmid, doi),
            pmcid=pmcid, open_access=bool(pmcid),   # non-open PMC items just fail the fetch and use the abstract
        ))
    return papers


def pubmed_search(query: str, n: int = 8, api_key: str = "", email: str = "",
                  http_get: Callable = _get) -> list[Paper]:
    base = {"tool": "neuroscholar"}
    if api_key:
        base["api_key"] = api_key
    if email:
        base["email"] = email
    interval = 0.12 if api_key else 0.36

    _throttle(interval)
    found = http_get(f"{EUTILS}/esearch.fcgi", {
        **base, "db": "pubmed", "term": query, "retmax": n, "retmode": "json", "sort": "relevance",
    }).json()
    ids = found.get("esearchresult", {}).get("idlist", [])
    if not ids:
        return []
    _throttle(interval)
    xml_text = http_get(f"{EUTILS}/efetch.fcgi", {
        **base, "db": "pubmed", "id": ",".join(ids), "retmode": "xml",
    }).text
    return parse_pubmed_xml(xml_text)


# ------------------------------------------------------------------------ Europe PMC
def parse_europepmc_json(data: dict) -> list[Paper]:
    papers: list[Paper] = []
    for r in data.get("resultList", {}).get("result", []):
        title = clean_text(r.get("title"))
        abstract = clean_text(r.get("abstractText"))
        if not title or len(abstract) < MIN_ABSTRACT_CHARS:
            continue
        pmid = str(r.get("pmid") or "").strip()
        doi = str(r.get("doi") or "").strip()
        src = r.get("source", "")
        rid = str(r.get("id") or "")
        is_preprint = src == "PPR"
        journal = (r.get("journalTitle")
                   or (r.get("journalInfo") or {}).get("journal", {}).get("title")
                   or ("Preprint" if is_preprint else ""))
        year = str(r.get("pubYear") or (r.get("journalInfo") or {}).get("yearOfPublication") or "")
        uid = f"PMID:{pmid}" if pmid else (f"DOI:{doi}" if doi else f"{src}:{rid}")
        papers.append(Paper(
            uid=uid, title=title, abstract=abstract,
            authors=clean_text(r.get("authorString")).rstrip("."),
            journal=clean_text(journal), year=year, pmid=pmid, doi=doi,
            source="preprint" if is_preprint else "europepmc",
            url=_paper_url(pmid, doi, f"https://europepmc.org/article/{src}/{rid}"),
            pmcid=str(r.get("pmcid") or ""), open_access=r.get("isOpenAccess") == "Y",
        ))
    return papers


def europepmc_search(query: str, n: int = 8, preprints_only: bool = False,
                     http_get: Callable = _get) -> list[Paper]:
    q = f"({query}) AND SRC:PPR" if preprints_only else f"({query}) AND HAS_ABSTRACT:y"
    data = http_get(EUROPEPMC, {
        "query": q, "format": "json", "resultType": "core", "pageSize": n,
    }).json()
    papers = parse_europepmc_json(data)
    if not preprints_only:
        # Europe PMC's default index also contains preprints. The general-search tool must not
        # leak them, otherwise the UI's "Include preprints" switch would not really turn them off.
        papers = [p for p in papers if p.source != "preprint"]
    return papers


# ------------------------------------------------------------- LangChain tool wrappers
class SearchArgs(BaseModel):
    query: str = Field(description="PubMed-style keyword query, e.g. 'hippocampus sleep memory consolidation'")
    max_results: int = Field(default=8, ge=1, le=25, description="Maximum number of papers to return")


@dataclass
class Searcher:
    name: str
    fn: Callable[[str, int], list[Paper]]
    preprint: bool = False
    meta: dict = field(default_factory=dict)


def make_langchain_tools(settings: Settings) -> dict[str, StructuredTool]:
    def _pubmed(query: str, max_results: int = 8) -> list[dict]:
        return [p.to_dict() for p in pubmed_search(
            query, max_results, settings.ncbi_api_key, settings.ncbi_email)]

    def _epmc(query: str, max_results: int = 8) -> list[dict]:
        return [p.to_dict() for p in europepmc_search(query, max_results)]

    def _preprints(query: str, max_results: int = 8) -> list[dict]:
        return [p.to_dict() for p in europepmc_search(query, max_results, preprints_only=True)]

    def tool(func, name, description):
        return StructuredTool.from_function(
            func=func, name=name, description=description, args_schema=SearchArgs)

    return {
        "pubmed": tool(_pubmed, "pubmed_search", "Search PubMed for biomedical papers; returns metadata and abstracts."),
        "europepmc": tool(_epmc, "europepmc_search", "Search Europe PMC for papers with abstracts."),
        "preprints": tool(_preprints, "preprint_search", "Search bioRxiv/medRxiv/other preprints via Europe PMC."),
    }


def default_searchers(settings: Settings) -> list[Searcher]:
    tools = make_langchain_tools(settings)

    def wrap(tool: StructuredTool) -> Callable[[str, int], list[Paper]]:
        def run(query: str, n: int) -> list[Paper]:
            raw = tool.invoke({"query": query, "max_results": n})
            return [Paper.from_dict(d) for d in raw]
        return run

    return [
        Searcher("PubMed", wrap(tools["pubmed"])),
        Searcher("Europe PMC", wrap(tools["europepmc"])),
        Searcher("Preprints", wrap(tools["preprints"]), preprint=True),
    ]
