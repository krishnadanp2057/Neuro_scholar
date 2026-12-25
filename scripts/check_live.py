"""Quick connectivity self-check for your machine / server.

    python -m scripts.check_live

Verifies, one by one: PubMed, Europe PMC, preprint search, and your LLM provider key + model.
Run this first if the app reports empty results or an API error.
"""
from __future__ import annotations

from neuroscholar.config import Settings
from neuroscholar.llm import LLMClient
from neuroscholar.tools import europepmc_search, pubmed_search


def check(name: str, fn) -> bool:
    try:
        detail = fn()
        print(f"  ✅ {name}: {detail}")
        return True
    except Exception as exc:
        print(f"  ❌ {name}: {type(exc).__name__}: {str(exc)[:220]}")
        return False


def _describe(papers) -> str:
    if not papers:
        return "0 papers (request worked but returned nothing)"
    return f"{len(papers)} papers, first: {papers[0].title[:60]!r}"


def main() -> int:
    s = Settings.from_env()
    print("NeuroScholar live check\n")

    def pubmed():
        return _describe(pubmed_search("hippocampus sleep memory", 3, s.ncbi_api_key, s.ncbi_email))

    def europepmc():
        return _describe(europepmc_search("astrocytes synaptic plasticity", 3))

    def preprints():
        return _describe(europepmc_search("grid cells", 3, preprints_only=True))

    def anthropic():
        llm = LLMClient(api_key=s.api_key, model=s.model, provider=s.provider, base_url=s.base_url)
        return f"model {s.model} replied {llm.invoke('Reply with the single word OK.', 'ping')!r}"

    results = [check("PubMed (NCBI E-utilities)", pubmed),
               check("Europe PMC", europepmc),
               check("Europe PMC preprints", preprints)]
    if s.api_key:
        results.append(check(f"{s.provider_label} API", anthropic))
    else:
        print(f"  ⚠️  {s.provider_label} API: {s.key_env} not set (edit .env) — skipped")
        results.append(False)
    print("\nAll good ✅" if all(results) else "\nSome checks failed ❌ (see above)")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
