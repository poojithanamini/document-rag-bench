"""Offline smoke test (echo backend + hashing embedder, no dependencies)."""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from rag.config import PipelineConfig
from rag.pipeline import RAGPipeline

DOCS = {
    "colbert": (
        "ColBERT stores one embedding per token instead of one per passage. "
        "At query time it computes late interaction: every query token is scored "
        "against every document token with MaxSim, and per-token maxima are summed. "
        "This gives fine-grained matching that beats single-vector DPR baselines. "
        "ColBERTv2 reduces the storage cost of token-level embeddings using "
        "residual compression with centroids, keeping accuracy high."
    ),
    "selfrag": (
        "Self-RAG trains the generator with reflection tokens. The model decides "
        "when to retrieve, grades whether each passage is relevant, and critiques "
        "whether its final answer is supported by the cited evidence. This avoids "
        "over-retrieval and reduces hallucination."
    ),
    "lost": (
        "The Lost in the Middle study showed that language models reliably use "
        "evidence placed at the beginning or end of the prompt but often ignore "
        "relevant information placed in the middle. This motivates reranking and "
        "deliberate context ordering before generation."
    ),
}


def test_pipeline_offline():
    cfg = PipelineConfig()
    cfg.llm_backend = "echo"
    pipe = RAGPipeline(cfg)
    for doc_id, text in DOCS.items():
        pipe.ingest_text(text, doc_id)

    result = pipe.query("How does ColBERT's late interaction work?")
    assert result.answer, "no answer produced"
    assert result.sources, "no sources cited"
    top = result.sources[0]["doc_id"]
    assert top == "colbert", f"expected colbert chunk on top, got {top}"
    assert any("HyDE" in t for t in result.trace)
    assert any("Hybrid retrieval" in t for t in result.trace)
    assert any("Rerank" in t for t in result.trace)
    print("trace:", result.trace)
    print("top source:", top)
    print("OK")


if __name__ == "__main__":
    test_pipeline_offline()
