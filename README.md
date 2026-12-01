# Document RAG Bench

Does better PDF parsing produce better answers? This repository brings together three existing prototypes to test that question on tables, multi-column layouts, and scanned pages.

| Folder | What it contains |
| --- | --- |
| [docling-lab](docling-lab/) | Docling extraction baseline and a synthetic PDF fixture |
| [pdf-pipeline](pdf-pipeline/) | An independent parser built with PyMuPDF, layout detection, Table Transformer, and optional OCR |
| [retrieval](retrieval/) | A hybrid RAG pipeline and an offline retrieval evaluation harness |

## Run the existing prototypes

```sh
(cd retrieval && python3 tests/test_pipeline.py)
(cd retrieval && env -u OPENAI_API_KEY PIPELINE_LLM=echo python3 evals/run_eval.py)
(cd docling-lab && uv run --with-requirements requirements.lock.txt lab.py sample.pdf)
(cd pdf-pipeline && uv run lab.py ../docling-lab/sample.pdf)
```

The retrieval benchmark uses 14 questions over six Markdown documents and compares retrieval configurations. The PDF tools can process the same synthetic fixture. Each parser has its own environment because its dependencies differ.

## Planned experiment

Compare native PyMuPDF text, Docling Markdown, and layout-aware Markdown from the independent parser. Hold the documents, questions, chunking, retrieval, and generation settings fixed. Report answer accuracy and evidence retrieval by document type, plus parsing time and example failures. Keep the three-way results separate from the existing Markdown retrieval benchmark.

Research references: [OmniDocBench](https://arxiv.org/abs/2412.07626) and [RAGChecker](https://arxiv.org/abs/2408.08067).
