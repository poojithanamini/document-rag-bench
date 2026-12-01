"""Reranking stage: ColBERT-style late interaction + optional LLM listwise rerank."""
from __future__ import annotations

import json
import re

from .backends import LLMBackend
from .config import PipelineConfig
from .embedders import LateInteractionIndex
from .retriever import Retrieved

RERANK_PROMPT = """You are a reranker. Below is a question and numbered candidate passages. Output ONLY a JSON array of the passage numbers, ordered from most to least relevant to answering the question.

Question: {question}

{passages}

JSON array of numbers:"""


def rerank(
    cfg: PipelineConfig,
    llm: LLMBackend,
    late_index: LateInteractionIndex,
    candidates: list[Retrieved],
    question: str,
) -> list[Retrieved]:
    if len(candidates) <= 1:
        return candidates

    scores: list[float] | None = None
    if cfg.use_late_interaction:
        all_scores = late_index.score(question)
        scores = [all_scores[c.global_index] for c in candidates]

    if cfg.use_llm_rerank:
        llm_order = _llm_rerank(llm, candidates, question)
        if scores is None:
            scores = [0.0] * len(candidates)
        # combine: late-interaction score dominates, LLM order breaks ties
        rank_bonus = {idx: (len(llm_order) - r) * 1e-6 for r, idx in enumerate(llm_order)}
        scores = [s + rank_bonus.get(i, 0.0) for i, s in enumerate(scores)]

    if scores is None:
        return candidates[: cfg.top_k_rerank]

    order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
    return [candidates[i] for i in order[: cfg.top_k_rerank]]


def _llm_rerank(llm: LLMBackend, candidates: list[Retrieved], question: str) -> list[int]:
    passages = "\n\n".join(
        f"[{i}] {c.chunk.text[:500]}" for i, c in enumerate(candidates)
    )
    try:
        raw = llm.generate(RERANK_PROMPT.format(question=question, passages=passages))
        nums = [int(x) for x in re.findall(r"\d+", raw)]
        valid = [n for n in nums if 0 <= n < len(candidates)]
        seen, order = set(), []
        for n in valid:
            if n not in seen:
                seen.add(n)
                order.append(n)
        order.extend(i for i in range(len(candidates)) if i not in seen)
        return order
    except Exception:
        return list(range(len(candidates)))
