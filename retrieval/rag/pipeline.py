"""The end-to-end RAG pipeline.

Flow (Advanced RAG / Modular RAG per Gao et al., 2024):

  query
   ├─ HyDE (optional): embed hypothetical documents, not the query
   ├─ Hybrid retrieval: BM25 ⊕ dense (DPR-style) fused via RRF
   ├─ Rerank: ColBERT-style late interaction (+ optional LLM listwise)
   ├─ Self-RAG relevance filtering (ISREL)
   ├─ Context assembly: lost-in-the-middle sawtooth ordering
   ├─ Generation with reflection (ISSUP / ISUSE)
   └─ If unsupported and rounds remain: re-retrieve with the failed answer
      as query (a lightweight FLARE/active-retrieval substitute), or use
      FLARE lookahead probing when enabled.

Also guards the failure points from Barnett et al. (2024): missing content
(empty index), irrelevant chunks filtered before the prompt, and ranker
misalignment corrected by reranking.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .backends import make_llm
from .chunking import Chunk, chunk_text, is_link_stub
from .config import PipelineConfig
from .context import build_context
from .embedders import LateInteractionIndex, make_embedder
from .hyde import hypothetical_embeddings
from .reranker import rerank
from .retriever import HybridRetriever, Retrieved
from .self_rag import flare_confidence_check, generate_with_reflection, grade_relevance


@dataclass
class PipelineResult:
    answer: str
    supported: bool
    useful: int
    sources: list[dict] = field(default_factory=list)
    trace: list[str] = field(default_factory=list)


class RAGPipeline:
    def __init__(self, cfg: PipelineConfig | None = None):
        self.cfg = cfg or PipelineConfig()
        self.llm = make_llm(self.cfg)
        self.embedder = make_embedder(self.cfg.embedding_model)
        self.retriever = HybridRetriever(self.embedder, self.cfg)
        self.late_index = LateInteractionIndex(self.embedder)
        self._ingested = False
        self._doc_words: dict[str, int] = {}  # doc_id -> substantive word count
        self.ingest_log: list[str] = []

    # ---------- ingestion ----------

    def ingest_text(self, text: str, doc_id: str = "doc") -> None:
        words = len(text.split())
        if is_link_stub(text):
            self.ingest_log.append(f"skipped link stub: {doc_id}")
            return
        if doc_id in self._doc_words:
            if words <= self._doc_words[doc_id]:
                self.ingest_log.append(
                    f"skipped duplicate {doc_id} ({words} words; keeping "
                    f"{self._doc_words[doc_id]}-word version)"
                )
                return
            # new copy is the substantive one; drop the old doc's chunks
            self._drop_doc(doc_id)
            self.ingest_log.append(f"replaced {doc_id} with longer {words}-word version")
        self._doc_words[doc_id] = words
        chunks = chunk_text(text, doc_id, self.cfg.chunk_size, self.cfg.chunk_overlap)
        self.ingest_chunks(chunks)

    def _drop_doc(self, doc_id: str) -> None:
        keep = [i for i, c in enumerate(self.retriever.chunks) if c.doc_id != doc_id]
        if len(keep) == len(self.retriever.chunks):
            return
        self.retriever.chunks = [self.retriever.chunks[i] for i in keep]
        self.retriever = HybridRetriever(self.embedder, self.cfg)
        self.late_index = LateInteractionIndex(self.embedder)
        kept_chunks = self.retriever.chunks
        self.retriever.add_documents(kept_chunks)
        self.late_index.add(kept_chunks)

    def ingest_chunks(self, chunks: list[Chunk]) -> None:
        self.retriever.add_documents(chunks)
        self.late_index.add(chunks)
        self._ingested = True

    # ---------- query ----------

    def query(self, question: str) -> PipelineResult:
        trace: list[str] = []
        if not self._ingested:
            # Barnett failure point #1: missing content — fail loudly.
            raise RuntimeError("Index is empty; call ingest_text/ingest_chunks first.")

        question_for_lexical = question
        hyde_dense = None
        if self.cfg.use_hyde:
            hyde_vecs = hypothetical_embeddings(
                self.llm, self.embedder, question, self.cfg.hyde_variants
            )
            hyde_dense = [
                sum(sum(a * b for a, b in zip(v, hv)) for hv in hyde_vecs) / len(hyde_vecs)
                for v in self.retriever.dense.vectors
            ]
            trace.append(f"HyDE: generated {len(hyde_vecs)} hypothetical documents")

        candidates = self.retriever.retrieve(question_for_lexical, dense_scores=hyde_dense)
        trace.append(f"Hybrid retrieval: {len(candidates)} candidates")

        for round_no in range(max(1, self.cfg.max_reflect_rounds if self.cfg.use_self_rag else 1)):
            top = rerank(self.cfg, self.llm, self.late_index, candidates, question)
            trace.append(f"Rerank (round {round_no + 1}): kept {len(top)} passages")

            if self.cfg.use_self_rag:
                kept = [
                    r
                    for r in top
                    if grade_relevance(self.llm, question, r.chunk.text) >= self.cfg.relevance_threshold
                ]
                if kept:
                    top = kept
                trace.append(f"Self-RAG ISREL filter: {len(top)} passages pass relevance")

            context = build_context(top, self.cfg.lost_in_middle_order)
            result = generate_with_reflection(self.llm, question, context)
            trace.append(
                f"Generation: supported={result['supported']} useful={result['useful']}/5"
            )

            if result["supported"] or not self.cfg.use_self_rag or round_no == self.cfg.max_reflect_rounds - 1:
                return PipelineResult(
                    answer=result["answer"],
                    supported=result["supported"],
                    useful=result["useful"],
                    sources=[_source(r) for r in top],
                    trace=trace,
                )

            # Unsupported answer -> active retrieval: query again using the
            # failed answer as evidence-hunting query (FLARE-inspired).
            probe = question
            if self.cfg.use_flare:
                cont = flare_confidence_check(self.llm, question, result["answer"])
                if cont:
                    probe = f"{question} {cont}"
            candidates = self.retriever.retrieve(probe, dense_scores=hyde_dense)
            trace.append("Active retrieval: re-querying after unsupported answer")

        raise AssertionError("unreachable")


def _source(r: Retrieved) -> dict:
    return {"doc_id": r.chunk.doc_id, "chunk_index": r.chunk.index, "text": r.chunk.text[:200]}
