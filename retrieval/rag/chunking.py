"""Document chunking with word-overlap windows."""
from __future__ import annotations

import re
from dataclasses import dataclass

_LINK_RE = re.compile(r"(https?://\S+|www\.\S+|\[[^\]]+\]\(\S+\)|<\S+>)")
_PATH_RE = re.compile(r"([\w./-]+\.(md|txt|pdf|docx?|html?|ipynb|py|js|ts)|\.{1,2}/[\w./-]*|/[\w./-]+)")


def is_link_stub(text: str, max_words: int = 80, max_residual: int = 12) -> bool:
    """True for pointer documents: a short body that contains a link/path and
    whose remaining text carries almost no information. Such stubs rank
    artificially high (BM25 length normalization + normalized embeddings
    favor keyword-dense tiny docs), so they must be filtered at ingestion."""
    words = text.split()
    if not words or len(words) > max_words:
        return False
    if not (_LINK_RE.search(text) or _PATH_RE.search(text)):
        return False  # a short doc with no link/path is just a short doc
    stripped = _LINK_RE.sub(" ", text)
    stripped = _PATH_RE.sub(" ", stripped)
    stripped = re.sub(r"[*_`#>\-|]", " ", stripped)
    residual = stripped.split()
    filler = {"see", "link", "here", "this", "doc", "document", "file", "note",
              "redirect", "moved", "points", "to", "the", "a", "is", "at", "in",
              "of", "same", "as", "and", "for", "full", "content"}
    content_words = [w.lower().strip(".,:;!?\"'()") for w in residual]
    informative = [w for w in content_words if w and w not in filler]
    return len(informative) <= max_residual


@dataclass
class Chunk:
    doc_id: str
    text: str
    index: int
    meta: dict = None

    def __post_init__(self):
        if self.meta is None:
            self.meta = {}


def chunk_text(text: str, doc_id: str, chunk_size: int = 400, overlap: int = 80) -> list[Chunk]:
    """Sliding-window chunker over whitespace tokens. Paragraph boundaries are
    preserved by splitting on blank lines first and greedily packing."""
    paras = [p.strip() for p in re_split(text) if p.strip()]
    chunks, buf, start_idx = [], [], 0
    pos = 0
    packed: list[str] = []
    for p in paras:
        packed.extend(p.split())
    i = 0
    idx = 0
    while i < len(packed):
        window = packed[i : i + chunk_size]
        chunks.append(Chunk(doc_id=doc_id, text=" ".join(window), index=idx))
        idx += 1
        i += max(chunk_size - overlap, 1)
    return chunks


def re_split(text: str) -> list[str]:
    return text.replace("\r\n", "\n").split("\n\n")
