"""CLI demo: python -m rag.cli docs_folder/ --ask "question" """
from __future__ import annotations

import argparse
import json
import pathlib
import sys

from .config import PipelineConfig
from .pipeline import RAGPipeline


def main() -> int:
    ap = argparse.ArgumentParser(description="Paper-grounded RAG pipeline")
    ap.add_argument("corpus", help="File or directory of .txt/.md files to ingest")
    ap.add_argument("--ask", required=True, help="Question to ask")
    ap.add_argument("--no-hyde", action="store_true")
    ap.add_argument("--no-self-rag", action="store_true")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--llm", default=None, help="openai | ollama | echo")
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args()

    cfg = PipelineConfig()
    cfg.use_hyde = not args.no_hyde
    cfg.use_self_rag = not args.no_self_rag
    cfg.use_late_interaction = not args.no_rerank
    if args.llm:
        cfg.llm_backend = args.llm

    pipe = RAGPipeline(cfg)

    root = pathlib.Path(args.corpus)
    files = sorted(root.glob("*.*")) if root.is_dir() else [root]
    texts = [(p.read_text(errors="ignore"), p.stem) for p in files if p.suffix in (".txt", ".md")]
    if not texts:
        print(f"No .txt/.md files found in {root}", file=sys.stderr)
        return 1
    for text, doc_id in texts:
        pipe.ingest_text(text, doc_id)

    result = pipe.query(args.ask)
    if args.as_json:
        print(json.dumps(result.__dict__, indent=2))
    else:
        print("Answer:\n" + result.answer + "\n\nSources:")
        for s in result.sources:
            print(f"  - {s['doc_id']}#chunk{s['chunk_index']}: {s['text'][:120]}...")
        print("\nTrace:")
        for t in result.trace:
            print(f"  - {t}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
