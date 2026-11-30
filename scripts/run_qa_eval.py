#!/usr/bin/env python3
"""Run QA evaluation across selected baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from robo_tsa.baselines.llm import LLMBaseline
from robo_tsa.utils.config import build_chat_model


def get_question(item: dict) -> str:
    """Support the question field names used by the question generator."""
    question = item.get("question") or item.get("question_nl") or item.get("text")

    if not question:
        raise ValueError(
            f"Could not find a question field. Available fields: {list(item.keys())}"
        )

    return str(question)


def get_reference_answer(item: dict) -> str:
    """Find the expected natural-language answer."""
    answer = (
        item.get("reference_answer")
        or item.get("expected_answer")
        or item.get("reference")
        or item.get("answer")
    )

    if answer is None or answer == "":
        raise ValueError(
            "Could not find a reference answer. "
            f"Available fields: {list(item.keys())}"
        )

    return str(answer)


class ChunkRetrievalBaseline:
    """Placeholder for the chunk-retrieval baseline."""

    name = "chunk_retrieval"

    def __init__(self, context_token_limit: int):
        self.context_token_limit = context_token_limit

    def answer(self, question: str, item: dict, env: dict) -> dict:
        # TODO: Replace this placeholder with the actual retrieval implementation.
        return {
            "answer": None,
            "formal": None,
            "meta": {
                "context_token_limit": self.context_token_limit,
                "status": "not_implemented",
            },
            "error": "Chunk retrieval baseline is not implemented yet.",
        }


class NeSyBaseline:
    """Wrapper around the existing NeSy implementation."""

    name = "nesy"

    def __init__(self, asp_dir: str | Path):
        from robo_tsa.answer_questions.run_ask_nesy import _setup

        self.env = _setup(Path(asp_dir))

    def answer(self, question: str, item: dict, env: dict) -> dict:
        try:
            from robo_tsa.answer_questions.run_ask_nesy import run_one

            result = run_one(question, self.env)

            if isinstance(result, dict):
                answer = result.get("answer")
                return {
                    "answer": answer if answer is not None else str(result),
                    "formal": result.get("formal"),
                    "meta": result.get("meta", {}),
                    "error": result.get("error"),
                }

            return {
                "answer": str(result),
                "formal": None,
                "meta": {},
                "error": None,
            }
        except Exception as e:
            return {
                "answer": None,
                "formal": None,
                "meta": {},
                "error": f"{type(e).__name__}: {e}",
            }


def build_baseline(name: str, args):
    if name == "llm":
        return LLMBaseline()

    if name == "chunk_retrieval":
        return ChunkRetrievalBaseline(args.context_token_limit)

    if name == "nesy":
        return NeSyBaseline(args.asp_dir)

    raise ValueError(f"Unknown baseline: {name}")



def judge_answer(
    judge_llm,
    question: str,
    reference_answer: str,
    predicted_answer: str,
) -> dict:
    """Judge only the final natural-language answer."""

    prompt = f"""You are evaluating an answer to a TSA baggage-rule question.

Question:
{question}

Reference answer:
{reference_answer}

Predicted answer:
{predicted_answer}

Evaluate the predicted answer against the reference answer.

Scoring:
- 1.0: Correct and sufficiently complete.
- 0.5: Partially correct, but missing or misstating important details.
- 0.0: Incorrect, irrelevant, or does not answer the question.

Do not require identical wording. Judge factual correctness.

Return ONLY valid JSON in this format:
{{
  "score": 0.0,
  "feedback": "Brief explanation"
}}
"""

    try:
        response = judge_llm.invoke(prompt)
        content = response.content

        # Handle responses returned as text.
        if isinstance(content, str):
            result = json.loads(content)
        elif isinstance(content, dict):
            result = content
        else:
            raise ValueError(
                f"Unexpected judge response type: {type(content).__name__}"
            )

        score = float(result.get("score", 0))
        score = max(0.0, min(1.0, score))

        return {
            "score": score,
            "feedback": str(result.get("feedback", "")),
        }

    except Exception as e:
        print(f"\n[JUDGE ERROR] {type(e).__name__}: {e}")
        return {
            "score": 0.0,
            "feedback": f"Judge error: {type(e).__name__}: {e}",
        }


def run_eval(items: list[dict], baselines: list[str], args):
    judge_llm = build_chat_model()

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = []

    for baseline_name in baselines:
        print(f"\n--- {baseline_name} ---")

        baseline = build_baseline(baseline_name, args)
        baseline_results = []

        for index, item in enumerate(items):
            question = get_question(item)
            reference_answer = get_reference_answer(item)

            print(f"[{index + 1}/{len(items)}] {question}")

            result = baseline.answer(question, item, {})

            predicted_answer = result.get("answer") or ""

            judgment = judge_answer(
                judge_llm,
                question,
                reference_answer,
                predicted_answer,
            )

            row = {
                "id": item.get("id", index),
                "question": question,
                "reference_answer": reference_answer,
                "answer": predicted_answer,
                "formal": result.get("formal"),
                "meta": result.get("meta", {}),
                "error": result.get("error"),
                "score": judgment["score"],
                "feedback": judgment["feedback"],
            }

            baseline_results.append(row)
            all_results.append(
                {
                    "baseline": baseline_name,
                    **row,
                }
            )

        scores = [row["score"] for row in baseline_results]
        average = sum(scores) / len(scores) if scores else 0.0
        full_marks = sum(score == 1.0 for score in scores)

        print(
            f"{baseline_name}: average={average:.3f}, "
            f"full marks={full_marks}/{len(scores)}"
        )

        result_path = output_dir / f"{baseline_name}_results.json"
        with result_path.open("w", encoding="utf-8") as f:
            json.dump(baseline_results, f, indent=2, ensure_ascii=False)

    with (output_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for row in all_results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {}

    for baseline_name in baselines:
        rows = [row for row in all_results if row["baseline"] == baseline_name]
        scores = [row["score"] for row in rows]

        summary[baseline_name] = {
            "count": len(scores),
            "average_score": sum(scores) / len(scores) if scores else 0.0,
            "full_marks": sum(score == 1.0 for score in scores),
        }

    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--questions",
        required=True,
        help="Path to the JSON file containing evaluation questions and reference answers.",
    )
    parser.add_argument(
        "--baselines",
        nargs="+",
        default=["llm", "chunk_retrieval", "nesy"],
        choices=["llm", "chunk_retrieval", "nesy"],
    )
    parser.add_argument(
        "--context-token-limit",
        type=int,
        default=4000,
        help="Maximum context tokens for chunk retrieval.",
    )
    parser.add_argument(
        "--asp-dir",
        default="input/golden_rules/asp",
    )
    parser.add_argument(
        "--out",
        default="artifacts/eval",
    )

    args = parser.parse_args()

    with open(args.questions, "r", encoding="utf-8") as f:
        data = json.load(f)

    items = data["questions"] if isinstance(data, dict) else data

    if not isinstance(items, list):
        raise ValueError("The questions JSON must contain a list of questions.")

    print(f"{len(items)} questions")
    print(f"Baselines: {', '.join(args.baselines)}")

    run_eval(items, args.baselines, args)


if __name__ == "__main__":
    main()