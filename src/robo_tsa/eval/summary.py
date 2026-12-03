"""Per-baseline summary of a run's result rows (summary.json), shared by
run_qa_eval.py and judge_results.py."""
from __future__ import annotations


def accuracy(scores: list[dict]) -> dict:
    """Question accuracy and item accuracy over a list of verdict scores."""
    if not scores:
        return {}
    return {
        "question_accuracy": sum(s["question_correct"] for s in scores) / len(scores),
        "item_accuracy": sum(s["items_matched"] for s in scores)
                         / max(1, sum(s["items_total"] for s in scores)),
    }


def summarize(rows: list[dict], judged: bool) -> dict:
    summary = {
        "count": len(rows),
        "answered": sum(bool(r["answer"]) for r in rows),
        "errors": sum(bool(r["error"]) for r in rows),
    }
    if judged:
        scores = [r["score"] for r in rows]
        summary["average_score"] = sum(scores) / len(scores) if scores else 0.0
        summary["full_marks"] = sum(s == 1.0 for s in scores)
    recall = [r["meta"]["retrieval_recall"] for r in rows if "retrieval_recall" in (r.get("meta") or {})]
    if recall:
        summary["retrieval_recall"] = sum(recall) / len(recall)   # gold item types retrieved (RAG)
    rule_recall = [r["meta"]["rule_recall"] for r in rows if (r.get("meta") or {}).get("rule_recall") is not None]
    if rule_recall:
        summary["rule_recall"] = sum(rule_recall) / len(rule_recall)  # gold-item rules retrieved (design 2)
    verdict_rows = [r["verdicts"] for r in rows if r.get("verdicts")]
    if verdict_rows:
        # verdicts transcribed from the plain-English answer
        summary["converted"] = accuracy([v["converted_score"] for v in verdict_rows])
        # the baseline's own verdicts (llm_kb atoms, nesy clingo verdicts)
        summary["formal"] = accuracy([v["formal_score"] for v in verdict_rows if v["formal_score"]])
    return summary
