"""Regression: link-stub docs must not outrank the real content doc."""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from rag.chunking import is_link_stub
from rag.config import PipelineConfig
from rag.pipeline import RAGPipeline

REAL = (
    "Self-RAG trains the generator with reflection tokens so the model can decide when "
    "to retrieve, grade whether each passage is relevant using ISREL tokens, and critique "
    "whether its final answer is supported by evidence using ISSUP tokens. The ISUSE "
    "token measures overall answer utility. This avoids over-retrieval and reduces "
    "hallucination in knowledge-intensive tasks. " * 4
)

STUBS = [
    "self_rag\n\nSee [self_rag](../notes/self_rag.md) for the full document.",
    "self_rag.md -> ../notes/self_rag.md",
    "self_rag\n\n<link>./self_rag.md</link>",
]


def test_stub_detection():
    for s in STUBS:
        assert is_link_stub(s), f"not detected as stub: {s!r}"
    assert not is_link_stub(REAL)
    assert not is_link_stub("A genuinely short but real note: buy milk and eggs tomorrow.")
    print("stub detection OK")


def test_stub_not_ingested_and_duplicate_resolved():
    for stub in STUBS:
        cfg = PipelineConfig()
        cfg.llm_backend = "echo"
        pipe = RAGPipeline(cfg)
        pipe.ingest_text(stub, "self_rag")
        pipe.ingest_text(REAL, "self_rag")  # same doc_id, real content
        result = pipe.query("How does Self-RAG judge passage relevance?")
        assert result.sources, "no sources"
        assert all(s["doc_id"] == "self_rag" for s in result.sources)
        assert len(pipe.retriever.chunks) >= 1
        assert any("ISREL" in c.text or "reflection" in c.text for c in pipe.retriever.chunks), \
            "real content missing from index"

    # reverse order: real doc first, stub second — stub must be dropped, not added
    cfg = PipelineConfig()
    cfg.llm_backend = "echo"
    pipe = RAGPipeline(cfg)
    pipe.ingest_text(REAL, "self_rag")
    pipe.ingest_text(STUBS[0], "self_rag")
    assert all("See [" not in c.text for c in pipe.retriever.chunks)
    print("ingestion dedupe OK")
    print("ingest_log:", pipe.ingest_log)


if __name__ == "__main__":
    test_stub_detection()
    test_stub_not_ingested_and_duplicate_resolved()
    print("OK")
