#!/usr/bin/env python3
"""Run QA evaluation across selected baselines.


uv run scripts/run_qa_eval.py \
    --questions test/test_questions/nirali_questions.json \
    --baselines nesy llm chunk_retrieval \
    --context-token-limit 4000 \
    --model openrouter/nvidia/nemotron-3.5-lightning:free \
    --judge-model openrouter/nvidia/nemotron-3.5-lightning:free \
    --out artifacts/eval/nirali_questions

"""
from __future__ import annotations

if __name__ == "__main__":
    # --model must set LLM_MODELS before robo_tsa.utils.config is imported
    from robo_tsa.utils.models import apply_model_flag
    apply_model_flag()

import argparse
import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from robo_tsa.baselines.llm import LLMBaseline
from robo_tsa.utils.config import LLM_SPEC, LLM_TEMPERATURE
from robo_tsa.llm_config.config import _build_one
from robo_tsa.utils.models import model_help
from robo_tsa.extract_asp.extract_common import Step, StepFailure

DEFAULT_CONTEXT_TOKEN_LIMIT = 4000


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
    """Placeholder for the chunk-retrieval (RAG) baseline.

    The context token limit belongs to this baseline only.
    """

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

        self.asp_dir = Path(asp_dir)

        # Load the NeSy environment only once.
        self.items, self.rules_by_id = _setup(self.asp_dir)

    def answer(self, question: str, item: dict, env: dict) -> dict:
        try:
            from robo_tsa.answer_questions.run_ask_nesy import run_one

            # run_one expects a question dictionary, not a string.
            q = {
                "id": item.get("id", "unknown"),
                "question": question,
            }

            result = run_one(
                q,
                self.items,
                self.rules_by_id,
                self.asp_dir,
            )

            return {
                "answer": result.get("answer"),
                "formal": result.get("asp"),
                "meta": {
                    "scenario": result.get("scenario"),
                    "warnings": result.get("warnings", []),
                },
                "error": result.get("error"),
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


# ═══════════════════════════════════════════════════════════════════════
# JUDGE (only built when --judge-model is given)
# ═══════════════════════════════════════════════════════════════════════
class Judgment(BaseModel):
    score: float = Field(ge=0, le=1)
    feedback: str


JUDGE_SYSTEM = """You evaluate an answer to a TSA baggage-rule question.

Scoring:
- 1: The overall verdict is correct, and the explanation correctly pinpoints the issue
- 0.5: The verdict is correct, but the explanation is missing or misstating important details
- 0: Incorrect, irrelevant, or does not answer the question

Do not require identical wording. Judge factual correctness.
Return ONLY a JSON object: {"score": 0.0, "feedback": "brief explanation"}
""".replace("{", "{{").replace("}", "}}")

JUDGE_HUMAN = """## QUESTION
{question}

## REFERENCE ANSWER
{reference}

## PREDICTED ANSWER
{predicted}"""


def make_judge_step(spec: str) -> Step:
    """Judge Step on its own model, independent of --model.

    Builds a single model for `spec` (no fallback chain), the same way
    build_chat_model builds each entry of LLM_SPECS.

    The model spec is part of the step name, so each judge model gets its own
    cache file and a cached verdict is never reused across judge models.
    """
    name = "judge_" + re.sub(r"[^A-Za-z0-9]+", "_", spec).strip("_")
    return Step(name, JUDGE_SYSTEM, JUDGE_HUMAN, _build_one(spec, LLM_TEMPERATURE), Judgment)


def judge_answer(
    judge_step: Step,
    question: str,
    reference_answer: str,
    predicted_answer: str,
) -> dict:
    """Judge only the final natural-language answer."""
    try:
        j = judge_step.run([{"question": question,
                             "reference": reference_answer,
                             "predicted": predicted_answer}])[0]
        return {"score": j.score, "feedback": j.feedback}
    except StepFailure as e:
        print(f"\n[JUDGE ERROR] {e}")
        return {"score": 0.0, "feedback": f"Judge error: {e}"}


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
    return summary


def run_eval(items: list[dict], baselines: list[str], args, judge_step: Step | None):
    judged = judge_step is not None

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

            if not judged:
                judgment = {"score": None, "feedback": None}
            elif not predicted_answer:
                judgment = {
                    "score": 0.0,
                    "feedback": f"No answer produced: {result.get('error')}",
                }
            else:
                judgment = judge_answer(
                    judge_step,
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

        s = summarize(baseline_results, judged)
        if judged:
            print(
                f"{baseline_name}: average={s['average_score']:.3f}, "
                f"full marks={s['full_marks']}/{s['count']}"
            )
        else:
            print(
                f"{baseline_name}: answered={s['answered']}/{s['count']}, "
                f"errors={s['errors']} (judge not run)"
            )

        result_path = output_dir / f"{baseline_name}_results.json"
        with result_path.open("w", encoding="utf-8") as f:
            json.dump(baseline_results, f, indent=2, ensure_ascii=False)

    with (output_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for row in all_results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "models": {"answerer": LLM_SPEC, "judge": args.judge_model},
    }

    for baseline_name in baselines:
        rows = [row for row in all_results if row["baseline"] == baseline_name]
        summary[baseline_name] = summarize(rows, judged)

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
        "--model",
        required=True,
        help="Answerer model for the selected baselines. " + model_help(),
    )
    parser.add_argument(
        "--judge-model",
        default=None,
        help="Judge model. If omitted, answers are not judged and no scores are produced.",
    )
    parser.add_argument(
        "--context-token-limit",
        type=int,
        default=None,
        help="Maximum context tokens for chunk retrieval "
             f"(only with the chunk_retrieval baseline; default {DEFAULT_CONTEXT_TOKEN_LIMIT}).",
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

    if args.context_token_limit is not None and "chunk_retrieval" not in args.baselines:
        parser.error("--context-token-limit only applies to the chunk_retrieval baseline")
    if "chunk_retrieval" in args.baselines and args.context_token_limit is None:
        args.context_token_limit = DEFAULT_CONTEXT_TOKEN_LIMIT

    with open(args.questions, "r", encoding="utf-8") as f:
        data = json.load(f)

    items = data["questions"] if isinstance(data, dict) else data

    if not isinstance(items, list):
        raise ValueError("The questions JSON must contain a list of questions.")

    judge_step = make_judge_step(args.judge_model) if args.judge_model else None

    print(f"{len(items)} questions")
    print(f"Baselines: {', '.join(args.baselines)}")
    print(f"Answerer model: {LLM_SPEC}")
    print(f"Judge model: {args.judge_model or 'none (judging skipped)'}")
    if "chunk_retrieval" in args.baselines:
        print(f"Chunk retrieval context token limit: {args.context_token_limit}")

    run_eval(items, args.baselines, args, judge_step)


if __name__ == "__main__":
    main()