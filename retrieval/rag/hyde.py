"""HyDE: Precise Zero-Shot Dense Retrieval without Relevance Labels
(Gao et al., 2022). Embed a hypothetical answer instead of the question —
answer-to-answer similarity beats question-to-answer in embedding space."""
from __future__ import annotations

from .backends import LLMBackend
from .embedders import Embedder

HYDE_PROMPT = """Write a short passage (about 100 words) that directly answers the question below. Do not add commentary — just the passage, even if you are unsure of the facts.

Question: {question}

Passage:"""


def hypothetical_embeddings(
    llm: LLMBackend, embedder: Embedder, question: str, variants: int = 3
) -> list[list[float]]:
    vecs = []
    for _ in range(max(1, variants)):
        doc = llm.generate(HYDE_PROMPT.format(question=question)).strip()
        vecs.append(embedder.encode([doc])[0])
    return vecs


def hyde_dense_scores(
    dense_vectors: list[list[float]], hyde_vecs: list[list[float]]
) -> list[float]:
    """Average cosine similarity between each document vector and the set of
    hypothetical-document vectors."""
    if not dense_vectors:
        return []
    out = []
    for v in dense_vectors:
        out.append(sum(sum(a * b for a, b in zip(v, hv)) for hv in hyde_vecs) / len(hyde_vecs))
    return out
