# Paper-Grounded RAG Pipeline

A modular, dependency-light RAG pipeline that implements the key ideas from the
influential RAG literature. Every advanced component is a toggle, so you can
ablate against the Naive RAG baseline (Naive / Advanced / Modular RAG per the
Gao et al. 2024 survey).

## Paper → implementation map

| Paper | What's implemented | Where |
|---|---|---|
| Lewis et al. 2020 (RAG) | retrieve-then-generate architecture | `rag/pipeline.py` |
| Karpukhin et al. 2020 (DPR) | bi-encoder dense retrieval (sentence-transformers) | `rag/retriever.py`, `rag/embedders.py` |
| Khattab et al. 2020 (ColBERT) / Santhanam et al. 2022 (ColBERTv2) | token-level late interaction (MaxSim) reranking with centroid denoising | `rag/embedders.py::LateInteractionIndex` |
| Gao et al. 2022 (HyDE) | LLM-generated hypothetical documents drive dense scoring | `rag/hyde.py` |
| Asai et al. 2023 (Self-RAG) | ISREL relevance filtering + ISSUP/ISUSE reflection, re-retrieval on unsupported answers | `rag/self_rag.py` |
| Jiang et al. 2023 (FLARE) | confidence-triggered active retrieval probing | `rag/self_rag.py::flare_confidence_check` |
| Liu et al. 2023 (Lost in the Middle) | sawtooth context ordering — best evidence at prompt edges | `rag/context.py` |
| Barnett et al. 2024 (Failure Points) | loud failure on empty index, pre-prompt relevance filtering, reranking | `rag/pipeline.py` |

## Pipeline flow

```
question
  → HyDE (optional): embed hypothetical answers, not the query
  → Hybrid retrieval: BM25 ⊕ dense, fused via Reciprocal Rank Fusion
  → Rerank: ColBERT-style MaxSim (+ optional LLM listwise rerank)
  → Self-RAG ISREL filter (drop irrelevant chunks before the prompt)
  → Context assembly: lost-in-the-middle sawtooth ordering
  → Generation with ISSUP/ISUSE reflection
  → If unsupported: active re-retrieval (FLARE-inspired)
```

## Quick start

Zero dependencies required for a smoke run (offline echo LLM + hashing
embedder):

```bash
python3 tests/test_pipeline.py                          # offline test
python3 -m rag.cli sample_docs/ --ask "How does HyDE work?" --llm echo
```

For real quality, install the local models and set a generator backend:

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...        # or use --llm ollama
python3 -m rag.cli your_docs/ --ask "your question"
```

Backends: `openai` (default if `OPENAI_API_KEY` is set), `ollama`, `echo`.
With `sentence-transformers` installed, embeddings upgrade automatically from
the hashing fallback to a real bi-encoder.

## Ablations

```bash
python3 -m rag.cli docs/ --ask "..." --no-hyde        # Naive-ish retrieval
python3 -m rag.cli docs/ --ask "..." --no-rerank      # no late interaction
python3 -m rag.cli docs/ --ask "..." --no-self-rag    # no reflection loop
```

All knobs (top-k, RRF k, chunk size/overlap, thresholds, FLARE) live in
`rag/config.py`.

## Notes & limitations

- Late interaction is a faithful-but-lightweight MaxSim (no PLAID/ residual
  compression) — good for reranking ~20 candidates, not corpus-scale ANN.
- FLARE confidence probing approximates token logprobs with continuation
  hedging detection since black-box APIs don't expose logprobs.
- Self-RAG uses structured prompting instead of finetuned reflection tokens,
  which is the standard black-box adaptation.
