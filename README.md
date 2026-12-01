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

## Three-way benchmark

The harness generates six synthetic PDFs and 30 labeled deadline questions.
Two documents have digital tables, two have digital two-column text, and two
are image-only scans. Standard and extended deadlines provide distractors.
Each parser processes the same fixtures. The benchmark uses one intact
page per chunk, the same BM25 and hashing retriever with reciprocal rank
fusion, and only the first retrieved page for answering. Retrieval indexes visible text
with HTML tags removed, while answering receives the original extraction. Use
`--reuse-extractions --raw-index` to reproduce the markup ablation.

Set up the two parser environments from the repository root:

```sh
uv venv --python 3.12 docling-lab/.venv
uv pip sync --python docling-lab/.venv/bin/python docling-lab/requirements.lock.txt
(cd pdf-pipeline && uv sync --python 3.12 --locked)
```

Run the offline scoring pass:

```sh
pdf-pipeline/.venv/bin/python benchmark/run.py
pdf-pipeline/.venv/bin/python -m unittest discover -s benchmark
```

The first extraction run can download model weights. The baseline uses
native PDF text without OCR. Docling and the independent parser enable
OCR and table reconstruction. The deterministic answerer reads the
standard-deadline column or labeled text and abstains on ambiguity.

For generated answers, start Ollama and pull the model. Reuse the same
extractions to avoid rerunning the parsers:

```sh
ollama pull qwen2.5:0.5b
pdf-pipeline/.venv/bin/python benchmark/run.py --reuse-extractions --ollama-model qwen2.5:0.5b
```

Each run writes a separate JSON file under `benchmark/output/` with 30 scored cases per parser, including expected and
predicted answers, retrieved documents, and failure categories. Evidence
at 1 and 3 measures whether the labeled page appears in the ranked
results. Grounded exact match requires both the right number and the right
first page. Parse timings include first-use initialization and any cold
model loading, so they describe the run rather than steady-state latency.

[Results and failure cases](benchmark/RESULTS.md)

Research references: [OmniDocBench](https://arxiv.org/abs/2412.07626) and [RAGChecker](https://arxiv.org/abs/2408.08067).
