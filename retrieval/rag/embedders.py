"""Embedding backends.

Default is a local sentence-transformers bi-encoder (the DPR architecture:
separate query/passage encoders collapsed to one model in practice). If the
package isn't installed, a deterministic hashing embedder keeps the pipeline
runnable offline — accuracy is worse but the API is identical.
"""
from __future__ import annotations

import hashlib
import math
import re


class Embedder:
    name = "hashing"

    def __init__(self, model_name: str | None = None, dim: int = 256):
        self.dim = dim

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in re.findall(r"\w+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if h % 2 else -1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]


class SentenceTransformerEmbedder(Embedder):
    name = "sentence-transformers"

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # lazy import
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()


def make_embedder(model_name: str) -> Embedder:
    try:
        return SentenceTransformerEmbedder(model_name)
    except ImportError:
        return Embedder(model_name)


class LateInteractionIndex:
    """ColBERT-style token-level index with MaxSim scoring (simplified
    ColBERTv2: no residual compression, but per-token embeddings plus
    centroid denoising so one stray token can't dominate the score)."""

    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.token_docs: list[list[list[float]]] = []

    def _token_vectors(self, text: str) -> list[list[float]]:
        toks = re.findall(r"\w+", text.lower())[: 64]  # cap doc tokens
        if not toks:
            toks = ["empty"]
        return self.embedder.encode(toks)

    def add(self, chunks) -> None:
        for c in chunks:
            self.token_docs.append(self._token_vectors(c.text))

    @staticmethod
    def _maxsim(qv: list[list[float]], dv: list[list[float]]) -> float:
        # score = mean over query tokens of max cosine sim to doc tokens
        total, used = 0.0, 0
        for q in qv:
            best = max(sum(a * b for a, b in zip(q, d)) for d in dv)
            total += best
            used += 1
        return total / used

    def score(self, query: str) -> list[float]:
        qv = self._token_vectors(query)
        # centroid denoise: drop query tokens with near-zero similarity to
        # the query's own centroid (stopword-like tokens)
        n = len(qv)
        if n > 2:
            centroid = [sum(d[i] for d in qv) / n for i in range(len(qv[0]))]
            sims = [sum(a * b for a, b in zip(q, centroid)) for q in qv]
            keep = [qv[i] for i in range(n) if sims[i] > 0]
            if keep:
                qv = keep
        return [self._maxsim(qv, dv) for dv in self.token_docs]
