"""Structure-aware chunking.

Splits markdown/plain text on headings first, then paragraphs, then sentences, packing
pieces up to a size budget with overlap. Every chunk keeps its source, section title and
character offsets, so answers can cite exactly where a fact came from.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

HEADING = re.compile(r"^(#{1,6})\s+(.*)$", re.M)
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    section: str
    start: int
    end: int
    meta: dict = field(default_factory=dict)

    def cite(self) -> str:
        return f"{self.source} > {self.section}" if self.section else self.source


def _sections(text: str) -> list[tuple[str, int, str]]:
    """Return (section_title, start_offset, body) tuples."""
    marks = list(HEADING.finditer(text))
    if not marks:
        return [("", 0, text)]
    out = []
    if marks[0].start() > 0 and text[: marks[0].start()].strip():
        out.append(("", 0, text[: marks[0].start()]))
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        out.append((m.group(2).strip(), m.end(), text[m.end():end]))
    return out


def _pieces(body: str) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    pieces: list[str] = []
    for p in paras:
        pieces.extend(SENTENCE.split(p) if len(p) > 600 else [p])
    return pieces


def chunk_document(text: str, source: str, max_chars: int = 700, overlap_pieces: int = 1) -> list[Chunk]:
    chunks: list[Chunk] = []
    for title, sec_start, body in _sections(text):
        pieces = _pieces(body)
        i = 0
        while i < len(pieces):
            buf, j = [], i
            while j < len(pieces) and (not buf or sum(map(len, buf)) + len(pieces[j]) <= max_chars):
                buf.append(pieces[j])
                j += 1
            joined = "\n\n".join(buf)
            start = text.find(buf[0], sec_start)
            start = start if start >= 0 else sec_start
            cid = hashlib.sha1(f"{source}:{start}:{joined[:50]}".encode()).hexdigest()[:12]
            chunks.append(Chunk(cid, joined, source, title, start, start + len(joined)))
            if j >= len(pieces):
                break
            i = max(j - overlap_pieces, i + 1)
    return chunks
