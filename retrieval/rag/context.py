"""Context assembly.

"Lost in the Middle" (Liu et al., 2023): models use information at the
beginning and end of the prompt far better than the middle. So we order
passages by relevance into a sawtooth: best at the very top, second-best at
the very bottom, third next-to-top, etc.
"""
from __future__ import annotations

from .retriever import Retrieved


def lost_in_middle_order(docs: list[Retrieved]) -> list[Retrieved]:
    """docs must already be sorted best -> worst. Returns reordered list with
    strongest evidence at prompt edges."""
    top: list[Retrieved] = []      # goes to positions 0, 2, 4, ...
    bottom: list[Retrieved] = []   # goes to positions ..., 3, 1 from the end
    for i, d in enumerate(docs):
        if i % 2 == 0:
            top.append(d)
        else:
            bottom.insert(0, d)
    return top + bottom


def build_context(docs: list[Retrieved], use_liim: bool = True) -> str:
    ordered = lost_in_middle_order(docs) if use_liim else docs
    return "\n\n".join(
        f"[{i+1}] (source: {d.chunk.doc_id}, chunk {d.chunk.index})\n{d.chunk.text}"
        for i, d in enumerate(ordered)
    )
