"""Evaluation harness.

Measures retrieval quality (Recall@k, MRR, position of gold document) across
pipeline ablations, and — when a real LLM backend is configured — generation
faithfulness (keyword coverage) and Self-RAG grounding rates.

Runs fully offline with the hashing embedder; numbers then reflect the
fallback retriever, not the sentence-transformers model. Set
PIPELINE_LLM=openai + OPENAI_API_KEY (and pip install -r requirements.txt)
for production-grade numbers.
"""
from __future__ import annotations

import json
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent))

from rag.config import PipelineConfig
from rag.hyde import hypothetical_embeddings
from rag.pipeline import RAGPipeline
from rag.reranker import rerank
from rag.retriever import HybridRetriever

CORPUS = HERE / "corpus"
DATASET = json.loads((HERE / "dataset.json").read_text())


def build(cfg: PipelineConfig) -> RAGPipeline:
    pipe = RAGPipeline(cfg)
    for p in sorted(CORPUS.glob("*.md")):
        pipe.ingest_text(p.read_text(), p.stem)
    return pipe


def retrieval_metrics(pipe: RAGPipeline, cfg: PipelineConfig) -> dict:
    """Evaluates each stage: fused first-stage, post-rerank, post-ISREL."""
    hits_first, hits_rerank, rr_first, rr_rerank = [], [], [], []
    for item in DATASET:
        q = item["question"]
        hyde_dense = None
        if cfg.use_hyde:
            vecs = hypothetical_embeddings(pipe.llm, pipe.embedder, q, cfg.hyde_variants)
            hyde_dense = [
                sum(sum(a * b for a, b in zip(v, hv)) for hv in vecs) / len(vecs)
                for v in pipe.retriever.dense.vectors
            ]
        cand = pipe.retriever.retrieve(q, dense_scores=hyde_dense)
        gold_pos_first = next(
            (i for i, r in enumerate(cand) if r.chunk.doc_id == item["gold_doc"]), None
        )

        top = rerank(cfg, pipe.llm, pipe.late_index, cand, q)
        gold_pos_rerank = next(
            (i for i, r in enumerate(top) if r.chunk.doc_id == item["gold_doc"]), None
        )

        hits_first.append(gold_pos_first is not None and gold_pos_first < cfg.top_k_retrieve)
        hits_rerank.append(gold_pos_rerank is not None)
        rr_first.append(1.0 / (gold_pos_first + 1) if gold_pos_first is not None else 0.0)
        rr_rerank.append(1.0 / (gold_pos_rerank + 1) if gold_pos_rerank is not None else 0.0)

    return {
        "first_stage_recall": mean(hits_first),
        "first_stage_mrr": mean(rr_first),
        "final_recall@k": mean(hits_rerank),
        "final_mrr": mean(rr_rerank),
    }


def generation_eval(pipe: RAGPipeline) -> dict | None:
    if pipe.cfg.llm_backend == "echo":
        return None  # echo answers carry no content; skip rather than fake numbers
    coverage, grounded = [], []
    for item in DATASET:
        res = pipe.query(item["question"])
        low = res.answer.lower()
        covered = sum(1 for kw in item["gold_keywords"] if kw.lower() in low)
        coverage.append(covered / len(item["gold_keywords"]))
        grounded.append(res.supported)
    return {"keyword_coverage": mean(coverage), "self_rag_supported_rate": mean(grounded)}


def mean(xs: list[float]) -> float:
    return round(statistics.fmean(xs), 3) if xs else 0.0


def variant(name: str, **overrides) -> tuple[str, PipelineConfig]:
    cfg = PipelineConfig()
    cfg.llm_backend = "echo"  # force deterministic retrieval-only eval unless overridden
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return name, cfg


ABLATIONS = [
    variant("full pipeline (HyDE + hybrid + rerank)"),
    variant("no HyDE", use_hyde=False),
    variant("no rerank (late interaction off)", use_late_interaction=False),
    variant("no RRF (weighted fusion)", use_rrf_fusion=False),
    variant("dense only", bm25_weight=0.0, use_rrf_fusion=False),
    variant("bm25 only", bm25_weight=1.0, use_rrf_fusion=False),
]


def main() -> None:
    print(f"Corpus: {len(list(CORPUS.glob('*.md')))} docs, {len(DATASET)} questions\n")
    print(f"{'variant':<42}{'1st recall':>11}{'1st MRR':>9}{'final R@k':>11}{'final MRR':>11}")
    results = {}
    for name, cfg in ABLATIONS:
        m = retrieval_metrics(build(cfg), cfg)
        results[name] = m
        print(
            f"{name:<42}{m['first_stage_recall']:>11}{m['first_stage_mrr']:>9}"
            f"{m['final_recall@k']:>11}{m['final_mrr']:>11}"
        )
    (HERE / "results.json").write_text(json.dumps(results, indent=2))

    prod_cfg = PipelineConfig()
    if prod_cfg.llm_backend != "echo":
        print("\nGeneration eval (real LLM backend):")
        gen = generation_eval(RAGPipeline(prod_cfg) if False else build(prod_cfg))
        if gen:
            for k, v in gen.items():
                print(f"  {k}: {v}")
    else:
        print("\nGeneration eval skipped: no LLM backend configured "
              "(set OPENAI_API_KEY or PIPELINE_LLM=ollama).")


if __name__ == "__main__":
    main()
