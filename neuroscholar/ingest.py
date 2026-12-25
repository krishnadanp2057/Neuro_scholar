"""Document ingestion and text splitting: open-access PMC full text and uploaded PDFs."""
from __future__ import annotations

import hashlib
import io
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass

from .tools import EUROPEPMC, Paper, _get, clean_text

_SKIP_SECTIONS = re.compile(r"reference|acknowledg|funding|conflict|competing|author contrib|supplement", re.I)
MAX_PDF_PAGES = 60
MAX_CHUNKS_PER_DOC = 120


@dataclass
class Chunk:
    chunk_id: str
    paper_uid: str
    section: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def split_text(text: str, size: int = 1200, overlap: int = 150) -> list[str]:
    """Pack whole sentences into chunks of about ``size`` characters, repeating a short tail."""
    sentences: list[str] = []
    for s in re.split(r"(?<=[.!?])\s+", text.strip()):
        sentences.extend(s[i:i + size] for i in range(0, len(s), size))   # hard-split run-ons
    chunks: list[str] = []
    current: list[str] = []
    length = fresh = 0
    for s in sentences:
        if fresh and length + len(s) > size:
            chunks.append(" ".join(current))
            tail: list[str] = []
            for prev in reversed(current):
                if sum(map(len, tail)) + len(prev) > overlap:
                    break
                tail.insert(0, prev)
            current, length, fresh = tail, sum(map(len, tail)), 0
        current.append(s)
        length += len(s)
        fresh += 1
    if fresh:
        chunks.append(" ".join(current))
    return chunks


def make_chunks(paper_uid: str, sections: list[tuple[str, str]], size: int = 1200) -> list[Chunk]:
    out: list[Chunk] = []
    for name, text in sections:
        if _SKIP_SECTIONS.search(name):
            continue
        for piece in split_text(text, size):
            out.append(Chunk(f"{paper_uid}#{len(out)}", paper_uid, name, piece))
    return out[:MAX_CHUNKS_PER_DOC]


def parse_jats(xml_text: str) -> list[tuple[str, str]]:
    """(section title, text) pairs from PMC's JATS XML."""
    body = ET.fromstring(xml_text).find(".//body")
    if body is None:
        return []
    sections = []
    loose = " ".join(clean_text("".join(p.itertext())) for p in body.findall("p"))
    if loose:
        sections.append(("Body", loose))
    for sec in body.findall("sec"):
        title = clean_text(sec.findtext("title")) or "Section"
        text = " ".join(clean_text("".join(p.itertext())) for p in sec.iter("p"))
        if text:
            sections.append((title, text))
    return sections


def fetch_pmc_sections(pmcid: str, http_get=_get) -> list[tuple[str, str]]:
    base = EUROPEPMC.rsplit("/", 1)[0]
    return parse_jats(http_get(f"{base}/{pmcid}/fullTextXML", {}).text)


def pdf_document(data: bytes, filename: str) -> tuple[Paper, list[Chunk]]:
    """Turn an uploaded PDF into a paper record plus page-labelled chunks."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    sections = []
    for i, page in enumerate(reader.pages[:MAX_PDF_PAGES], 1):
        text = re.sub(r"\s+", " ", page.extract_text() or "").strip()
        if text:
            sections.append((f"Page {i}", text))
    if not sections:
        raise ValueError(f"No selectable text found in {filename} (scanned PDFs are not supported).")
    uid = "UPLOAD:" + hashlib.sha256(data).hexdigest()[:12]
    paper = Paper(uid=uid, title=filename, abstract=sections[0][1][:1500], journal="Uploaded PDF",
                  source="upload")
    return paper, make_chunks(uid, sections)
