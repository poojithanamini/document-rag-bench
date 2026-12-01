"""Pipeline configuration.

Every stage of the pipeline is toggleable so you can ablate Advanced RAG
components against the Naive RAG baseline (Gao et al., 2024 survey's
Naive / Advanced / Modular categorization).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_bool(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).lower() in ("1", "true", "yes")


@dataclass
class PipelineConfig:
    # --- Retrieval (DPR + BM25 hybrid fusion) ---
    top_k_retrieve: int = 20          # candidates pulled from each retriever
    top_k_rerank: int = 5             # survivors after reranking, fed to the LLM
    bm25_weight: float = 0.3          # RRF-free weighted fusion alternative
    use_rrf_fusion: bool = True       # Reciprocal Rank Fusion across retrievers
    rrf_k: int = 60

    # --- Chunking ---
    chunk_size: int = 400             # tokens (word-level approximation)
    chunk_overlap: int = 80

    # --- Advanced components ---
    use_hyde: bool = True             # HyDE (Gao et al., 2022)
    hyde_variants: int = 3            # multiple hypothetical docs, averaged
    use_late_interaction: bool = True # ColBERT-style MaxSim reranking
    use_llm_rerank: bool = False      # LLM listwise rerank (needs LLM backend)
    lost_in_middle_order: bool = True # place best docs at edges (Liu et al., 2023)

    # --- Self-RAG (Asai et al., 2023) reflection loop ---
    use_self_rag: bool = True
    relevance_threshold: float = 0.35 # discard chunks below this relevance
    max_reflect_rounds: int = 2       # re-retrieve on "not enough evidence"

    # --- FLARE (Jiang et al., 2023) active retrieval ---
    use_flare: bool = False           # off by default: needs token logprobs
    flare_confidence_threshold: float = 0.35

    # --- Backends ---
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_backend: str = "echo"         # "echo" (offline) | "openai" | "ollama"
    openai_model: str = "gpt-4o-mini"
    ollama_model: str = "llama3.1"
    openai_api_key: str = field(default_factory=lambda: os.environ.get("OPENAI_API_KEY", ""))
    openai_base_url: str | None = None

    def __post_init__(self) -> None:
        if os.environ.get("OPENAI_API_KEY"):
            if self.llm_backend == "echo":
                self.llm_backend = "openai"
