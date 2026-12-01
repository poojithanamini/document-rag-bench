"""Self-RAG (Asai et al., 2023): reflection tokens implemented as structured
LLM calls instead of finetuned special tokens.

- Retrieve?      -> handled by the pipeline (need-aware retrieval rounds)
- ISREL         -> is the retrieved passage relevant to the question?
- ISSUP         -> is the answer supported by the passages (grounded)?
- ISUSE         -> is the answer useful overall?
"""
from __future__ import annotations

import json
import re

from .backends import LLMBackend

GRADER_PROMPT = """You are a strict relevance grader. Given a question and a passage, output ONLY JSON: {{"relevant": true/false}}

Question: {question}

Passage: {passage}"""

GENERATE_PROMPT = """Answer the question using ONLY the numbered passages below. Cite passages as [n]. If the passages are insufficient, say so.

Passages:
{context}

Question: {question}

After your answer, on a new line, output ONLY this JSON reflection: {{"supported": true/false, "useful": 1-5}}"""

FLARE_PROMPT = """Continue the partial answer below on the topic of the question. Output ONLY the next sentence, nothing else.

Question: {question}

Partial answer: {partial}

Next sentence:"""


def grade_relevance(llm: LLMBackend, question: str, passage: str) -> float:
    """Returns 1.0 / 0.0 (echo backend returns 1.0)."""
    try:
        raw = llm.generate(GRADER_PROMPT.format(question=question, passage=passage[:1500]))
        return 1.0 if '"relevant": true' in raw.lower().replace("'", '"') else 0.0
    except Exception:
        return 1.0  # fail open: don't drop context on grader errors


def generate_with_reflection(llm: LLMBackend, question: str, context: str) -> dict:
    raw = llm.generate(GENERATE_PROMPT.format(context=context, question=question))
    answer, supported, useful = raw.strip(), True, 3
    m = re.search(r"\{[^{}]*\"supported\"[^{}]*\}", raw, re.DOTALL)
    if m:
        try:
            payload = json.loads(m.group(0).replace("'", '"'))
            answer = raw[: m.start()].strip()
            supported = bool(payload.get("supported", True))
            useful = int(payload.get("useful", 3))
        except (ValueError, TypeError):
            pass
    return {"answer": answer, "supported": supported, "useful": useful}


def flare_confidence_check(llm: LLMBackend, question: str, partial: str) -> str | None:
    """FLARE-style (Jiang et al., 2023) lookahead: ask the model to continue;
    without token logprobs we use a short continuation as the probe. If the
    continuation is empty or hedging, signal retrieval. Returns the
    continuation or None to trigger retrieval."""
    try:
        cont = llm.generate(FLARE_PROMPT.format(question=question, partial=partial)).strip()
    except Exception:
        return ""
    if not cont or re.match(r"^(i('m| am) not|i don't|as an ai|i cannot", cont.lower()):
        return None  # low confidence -> retrieve
    return cont
