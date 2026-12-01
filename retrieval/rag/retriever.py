"""Hybrid retrieval: DPR-style dense vectors + BM25, fused with RRF."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .chunking import Chunk
from .embedders import Embedder


@dataclass
class Retrieved:
    chunk: Chunk
    score: float
    source: str = "hybrid"
    global_index: int = -1  # position in the corpus (used by late interaction)


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs: list[list[str]] = []
        self.tf: list[dict[str, int]] = []
        self.df: dict[str, int] = {}
        self.avgdl = 0.0

    @staticmethod
    def _tok(t: str) -> list[str]:
        return re.findall(r"\w+", t.lower())

    def add(self, chunks: list[Chunk]) -> None:
        for c in chunks:
            toks = self._tok(c.text)
            self.docs.append(toks)
            counts: dict[str, int] = {}
            for t in toks:
                counts[t] = counts.get(t, 0) + 1
            self.tf.append(counts)
            for t in counts:
                self.df[t] = self.df.get(t, 0) + 1
        self.avgdl = sum(len(d) for d in self.docs) / max(len(self.docs), 1)

    def score(self, query: str) -> list[float]:
        q = set(self._tok(query))
        N = len(self.docs)
        out = []
        for i, counts in enumerate(self.tf):
            dl = len(self.docs[i])
            s = 0.0
            for t in q:
                if t not in counts:
                    continue
                idf = math.log(1 + (N - self.df[t] + 0.5) / (self.df[t] + 0.5))
                s += idf * counts[t] * (self.k1 + 1) / (
                    counts[t] + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                )
            out.append(s)
        return out


class DenseIndex:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.vectors: list[list[float]] = []

    def add(self, chunks: list[Chunk]) -> None:
        self.vectors.extend(self.embedder.encode([c.text for c in chunks]))

    def score(self, query: str) -> list[float]:
        if not self.vectors:
            return []
        qv = self.embedder.encode([query])[0]
        return [sum(a * b for a, b in zip(qv, v)) for v in self.vectors]


class HybridRetriever:
    """Fuses BM25 and dense rankings with Reciprocal Rank Fusion."""

    def __init__(self, embedder: Embedder, cfg):
        self.cfg = cfg
        self.chunks: list[Chunk] = []
        self.bm25 = BM25Index()
        self.dense = DenseIndex(embedder)

    def add_documents(self, chunks: list[Chunk]) -> None:
        self.chunks.extend(chunks)
        self.bm25.add(chunks)
        self.dense.add(chunks)

    def retrieve(
        self, query: str, k: int | None = None, dense_scores: list[float] | None = None
    ) -> list[Retrieved]:
        """`dense_scores` lets callers swap in HyDE-based similarities
        (query text still drives BM25 for lexical coverage)."""
        k = k or self.cfg.top_k_retrieve
        if not self.chunks:
            return []
        n = len(self.chunks)
        bm25_scores = self.bm25.score(query)
        dense_scores = dense_scores if dense_scores is not None else self.dense.score(query)

        def top(scores: list[float]) -> list[int]:
            return sorted(range(n), key=lambda i: scores[i], reverse=True)[:k]

        bm_rank, dn_rank = top(bm25_scores), top(dense_scores)

        if self.cfg.use_rrf_fusion:
            rrf = [0.0] * n
            kk = self.cfg.rrf_k
            for rank, i in enumerate(bm_rank):
                rrf[i] += 1.0 / (kk + rank + 1)
            for rank, i in enumerate(dn_rank):
                rrf[i] += 1.0 / (kk + rank + 1)
            fused = rrf
        else:
            mx_b = max(bm25_scores) or 1.0
            mx_d = max(dense_scores) or 1.0
            w = 1.0 - self.cfg.bm25_weight
            fused = [
                self.cfg.bm25_weight * bm25_scores[i] / mx_b + w * dense_scores[i] / mx_d
                for i in range(n)
            ]

        order = sorted(range(n), key=lambda i: fused[i], reverse=True)[:k]
        return [Retrieved(chunk=self.chunks[i], score=fused[i], global_index=i) for i in order]
