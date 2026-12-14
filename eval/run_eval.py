"""Gold-set evaluation.

Run from the project root with the same environment variables as the app:
    python -m eval.run_eval

Metrics
- Context recall: share of expected snippets that appear somewhere in the final reranked context.
- Context precision: share of the final contexts that contain an expected snippet.
  With one relevant passage per question this is capped at 1/k, so read it alongside recall.
- Answer accuracy: the answer is not a refusal and contains every expected keyword.
- Refusal rate on unanswerable questions: share correctly refused.
"""
import json
import pathlib
import statistics
import time

from app.config import load_settings
from app.rag import RAGService

ROOT = pathlib.Path(__file__).resolve().parent.parent


def contains_any(text: str, snippets: list[str]) -> bool:
    return any(s.lower() in text.lower() for s in snippets)


def main() -> None:
    gold = json.loads((ROOT / "eval" / "gold.json").read_text(encoding="utf-8"))
    svc = RAGService(load_settings())

    corpus_path = ROOT / gold["corpus"]
    doc = svc.ingest(corpus_path.name, corpus_path.read_bytes())
    doc_id = doc["doc_id"]
    print(f"Indexed {corpus_path.name}: {doc['chunks']} chunks")

    rows = []
    latencies = []
    for item in gold["qa"]:
        started = time.perf_counter()
        res = svc.answer(item["question"], doc_id)
        latencies.append((time.perf_counter() - started) * 1000)

        texts = [s.text for s in res.sources]
        found = [sn for sn in item["expected_snippets"] if any(sn.lower() in t.lower() for t in texts)]
        recall = len(found) / len(item["expected_snippets"])
        precision = sum(contains_any(t, item["expected_snippets"]) for t in texts) / len(texts) if texts else 0.0
        correct = (not res.no_answer) and all(k.lower() in res.answer.lower() for k in item["answer_keywords"])
        rows.append((item["question"], recall, precision, correct, res.answer.replace("\n", " ")[:120]))

    refusals = [svc.answer(q, doc_id).no_answer for q in gold["unanswerable"]]

    avg_recall = statistics.mean(r[1] for r in rows)
    avg_precision = statistics.mean(r[2] for r in rows)
    accuracy = sum(r[3] for r in rows) / len(rows)
    refusal_rate = sum(refusals) / len(refusals)
    median_latency = statistics.median(latencies)

    lines = [
        "# Evaluation results",
        "",
        f"Corpus: `{gold['corpus']}` ({doc['chunks']} chunks). Questions: {len(rows)} answerable, {len(refusals)} unanswerable.",
        "",
        "| Question | Recall | Precision | Correct | Answer (truncated) |",
        "|---|---|---|---|---|",
    ]
    for q, rec, prec, ok, ans in rows:
        lines.append(f"| {q} | {rec:.2f} | {prec:.2f} | {'yes' if ok else 'no'} | {ans} |")
    lines += [
        "",
        f"**Context recall:** {avg_recall:.2f}  ",
        f"**Context precision:** {avg_precision:.2f}  ",
        f"**Answer accuracy:** {accuracy:.0%}  ",
        f"**Refusal rate on unanswerable questions:** {refusal_rate:.0%}  ",
        f"**Median end-to-end latency:** {median_latency:.0f} ms",
        "",
    ]
    report = "\n".join(lines)
    (ROOT / "eval" / "results.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
