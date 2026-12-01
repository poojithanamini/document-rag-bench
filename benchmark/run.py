"""Run the three-way PDF-to-answer benchmark on generated synthetic policies."""
import argparse
from collections import Counter
from html import unescape
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.request import Request, urlopen

from fixtures import generate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "retrieval"))

from rag.chunking import chunk_text
from rag.config import PipelineConfig
from rag.embedders import Embedder
from rag.retriever import HybridRetriever

PARSERS = ("native", "docling", "independent")
CATEGORIES = ("table", "columns", "scan")


def structured_rows(text):
    """Read the small benchmark's simple Markdown and HTML tables."""
    for table in re.findall(r"<table\b[^>]*>(.*?)</table>", text, re.S | re.I):
        yield [
            [unescape(re.sub(r"<[^>]+>", "", cell)).strip() for cell in
             re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", row, re.S | re.I)]
            for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", table, re.S | re.I)
        ]
    for block in re.findall(r"(?:^\s*\|[^\n]+\n?)+", text, re.M):
        yield [[cell.strip() for cell in line.strip().strip("|").split("|")]
               for line in block.splitlines() if line.strip()]


def extract_answer(text, entity):
    """Use the same key-based answerer for every parser; abstain on ambiguity."""
    candidates = set()
    for rows in structured_rows(text):
        for row in rows:
            for column, cell in enumerate(row):
                if "standard deadline" in cell.casefold():
                    candidates.update(
                        candidate[column] for candidate in rows
                        if len(candidate) > column
                        and candidate[0].casefold() == entity.casefold()
                        and re.fullmatch(r"\d+", candidate[column])
                    )
    pattern = r"\b" + re.escape(entity) + r"\s*:\s*(\d+)\s+days\s*\(\s*standard\s*\)"
    candidates.update(re.findall(pattern, text, re.I))
    return next(iter(candidates)) if len(candidates) == 1 else None


def ollama_answer(model, question, text):
    prompt = (
        "Answer the question only from the supplied policy. Return the number of days "
        "as digits, or UNKNOWN if unsupported.\n"
        f"Question: {question}\nPolicy:\n{text}"
    )
    request = Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps({"model": model, "prompt": prompt, "stream": False,
                         "options": {"temperature": 0, "seed": 42, "num_predict": 64}}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=180) as response:
        answer = json.load(response)["response"].strip()
    return answer if re.fullmatch(r"\d+", answer) else None


def retrieval_text(markdown):
    """Index visible text consistently while retaining raw structure for answering."""
    without_comments = re.sub(r"<!--.*?-->", " ", markdown, flags=re.S)
    without_tags = re.sub(r"<[^>]+>", " ", without_comments)
    return unescape(without_tags)


def evaluate(directory, questions, model, raw_index=False):
    documents = {p.stem: p.read_text() for p in sorted(directory.glob("*.md"))}
    expected = {item["document"] for item in questions}
    if documents.keys() != expected:
        raise ValueError(f"{directory.name}: missing or extra extraction files")
    # Single-page fixtures stay intact so table rows and headings are preserved.
    retriever = HybridRetriever(Embedder(), PipelineConfig(top_k_retrieve=3))
    chunks = [
        chunk
        for slug, raw in documents.items()
        for chunk in chunk_text(raw if raw_index else retrieval_text(raw), slug, 2048, 0)
    ]
    if any(chunk.index != 0 for chunk in chunks):
        raise ValueError("A fixture exceeds the page chunk budget")
    retriever.add_documents(chunks)
    cases = []
    for item in questions:
        hits = retriever.retrieve(item["question"])
        ranked = [hit.chunk.doc_id for hit in hits]
        source = ranked[0] if ranked else None
        evidence = documents.get(source, "")
        if re.search(r"\w", evidence) and model:
            answer = ollama_answer(model, item["question"], evidence)
        else:
            answer = extract_answer(evidence, item["entity"])
        if not documents[item["document"]].strip():
            outcome = "empty_extraction"
        elif source != item["document"]:
            outcome = "wrong_source"
        elif answer is None:
            outcome = "abstained"
        elif answer == item["answer"]:
            outcome = "correct"
        else:
            outcome = "wrong_answer"
        cases.append({**item, "retrieved": ranked, "prediction": answer, "outcome": outcome})
    timings = json.loads((directory / "timings.json").read_text())
    summary = {}
    for category in ("all", *CATEGORIES):
        subset = [c for c in cases if category in ("all", c["category"])]
        doc_ids = {c["document"] for c in subset}
        counts = Counter(c["outcome"] for c in subset)
        summary[category] = {
            "questions": len(subset),
            "evidence_at_1": sum(c["document"] in c["retrieved"][:1] for c in subset),
            "evidence_at_3": sum(c["document"] in c["retrieved"] for c in subset),
            "answer_exact_match": sum(c["prediction"] == c["answer"] for c in subset),
            "grounded_exact_match": counts["correct"],
            "outcomes": dict(counts),
            "parse_seconds": round(sum(timings[doc_id] for doc_id in doc_ids), 3),
        }
    return {"summary": summary, "parse_seconds_by_document": timings, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docling-python", default=str(ROOT / "docling-lab/.venv/bin/python"))
    parser.add_argument("--independent-python", default=str(ROOT / "pdf-pipeline/.venv/bin/python"))
    parser.add_argument("--output", type=Path, default=HERE / "output")
    parser.add_argument("--reuse-extractions", action="store_true", help="Score existing Markdown and timings")
    parser.add_argument("--ollama-model", help="Use a local model instead of the deterministic answerer")
    parser.add_argument("--raw-index", action="store_true", help="Keep markup in retrieval text for the ablation")
    args = parser.parse_args()
    output = args.output.resolve()
    source = output / "fixtures"
    if not args.reuse_extractions:
        generate(source)
        for name, interpreter in zip(PARSERS, (sys.executable, args.docling_python, args.independent_python)):
            subprocess.run([interpreter, str(HERE / "extract.py"), name, str(source), str(output / name)], check=True)
    questions = json.loads((source / "questions.json").read_text())
    results = {name: evaluate(output / name, questions, args.ollama_model, args.raw_index) for name in PARSERS}
    payload = {"answerer": args.ollama_model or "deterministic",
               "retrieval_text": "raw" if args.raw_index else "markup-stripped", "parsers": results}
    run_name = re.sub(r"[^a-zA-Z0-9.-]+", "-", args.ollama_model or "deterministic")
    suffix = "-raw-index" if args.raw_index else ""
    (output / f"results-{run_name}{suffix}.json").write_text(json.dumps(payload, indent=2) + "\n")
    for name, result in results.items():
        print(name, json.dumps(result["summary"]["all"]))


if __name__ == "__main__":
    main()
