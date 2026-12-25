"""Deterministic citation handling.

The model cites evidence as ``[n]``. Citations are validated and renumbered in plain code -
never by trusting the model - so a fabricated reference number can never reach the report.
"""
from __future__ import annotations

import re

_CITE = re.compile(r"\[(\d+(?:\s*(?:,|–|—|-)\s*\d+)*)\]")
_RANGE = re.compile(r"(\d+)\s*[–—\-]\s*(\d+)")


def _expand(group: str) -> list[int]:
    nums: list[int] = []
    for part in re.split(r"\s*,\s*", group.strip()):
        m = _RANGE.fullmatch(part)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            nums.extend(range(a, b + 1) if a <= b and b - a <= 50 else [a, b])
        elif part.isdigit():
            nums.append(int(part))
    return nums


def _is_year(group: str) -> bool:
    """A lone bracketed year such as [2020] is prose, not a citation."""
    return group.strip().isdigit() and 1900 <= int(group) <= 2099


def extract_citations(text: str) -> set[int]:
    found: set[int] = set()
    for m in _CITE.finditer(text):
        if not _is_year(m.group(1)):
            found.update(_expand(m.group(1)))
    return found


def finalize_citations(text: str, n_evidence: int) -> tuple[str, list[int]]:
    """Drop invalid citation numbers and renumber the rest by first appearance.

    Returns (new_text, order) where ``order[i]`` is the original 1-based evidence number
    that became citation ``i + 1``.
    """
    mapping: dict[int, int] = {}
    order: list[int] = []

    def repl(match: re.Match) -> str:
        if _is_year(match.group(1)):
            return match.group(0)
        new: list[int] = []
        for n in _expand(match.group(1)):
            if not 1 <= n <= n_evidence:
                continue
            if n not in mapping:
                mapping[n] = len(mapping) + 1
                order.append(n)
            if mapping[n] not in new:
                new.append(mapping[n])
        return "[" + ", ".join(str(x) for x in sorted(new)) + "]" if new else ""

    out = _CITE.sub(repl, text)
    out = re.sub(r"(?<=\S) {2,}", " ", out)       # tidy gaps left by removed citations
    out = re.sub(r" +([.,;:])", r"\1", out)
    return out, order


def format_authors(authors: str, limit: int = 3) -> str:
    names = [a.strip() for a in authors.split(",") if a.strip()]
    if not names:
        return "Unknown authors"
    return ", ".join(names[:limit]) + (" et al." if len(names) > limit else "")


def format_reference(paper: dict, n: int) -> str:
    label = f"PMID {paper['pmid']}" if paper.get("pmid") else ("DOI" if paper.get("doi") else "Link")
    link = f"[{label}]({paper['url']})" if paper.get("url") else label
    tag = " *(preprint)*" if paper.get("source") == "preprint" else ""
    journal = f" *{paper['journal']}*" if paper.get("journal") else ""
    year = f" ({paper['year']})" if paper.get("year") else ""
    authors = format_authors(paper.get("authors", ""))
    authors = authors if authors.endswith(".") else authors + "."
    return f"{n}. {authors} {paper['title'].rstrip('.')}.{journal}{year}.{tag} {link}"
