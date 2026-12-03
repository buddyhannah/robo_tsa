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
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from robo_tsa.baselines.llm import LLMBaseline
from robo_tsa.baselines.llm_kb import LLMKBBaseline
from robo_tsa.baselines.rag import RAGBaseline
from robo_tsa.baselines.rag_split import VARIANTS as RAG_SPLIT, RAGSplitBaseline
from robo_tsa.eval import verdicts as V
from robo_tsa.utils.config import LLM_SPEC, LLM_TEMPERATURE, build_chat_model
from robo_tsa.llm_config.config import LLM_SEED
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


class NeSyBaseline:
    """Wrapper around the existing NeSy implementation."""

    name = "nesy"

    def __init__(self, asp_dir: str | Path, explain: str = "deletion"):
        from robo_tsa.answer_questions.run_ask_nesy import _setup

        self.asp_dir = Path(asp_dir)
        self.explain = explain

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
                self.explain,
            )

            return {
                "answer": result.get("answer"),
                "formal": result.get("asp"),
                "meta": {
                    "scenario": result.get("scenario"),
                    "warnings": result.get("warnings", []),
                    "explain": self.explain,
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
        return RAGBaseline(args.context_token_limit)

    if name == "nesy":
        return NeSyBaseline(args.asp_dir, args.explain)

    if name == "llm_kb":
        return LLMKBBaseline()

    if name in RAG_SPLIT:
        return RAGSplitBaseline(name, args.context_token_limit)

    raise ValueError(f"Unknown baseline: {name}")


BASELINES = ["llm", "llm_kb", "chunk_retrieval", *RAG_SPLIT, "nesy"]
RETRIEVAL = {"chunk_retrieval", *RAG_SPLIT}   # baselines that use --context-token-limit


# ═══════════════════════════════════════════════════════════════════════
# VERDICT SCORING (question / item accuracy against clingo on the gold scenario)
# ═══════════════════════════════════════════════════════════════════════
def formal_score(baseline_name: str, gold: list[dict], result: dict) -> dict | None:
    """Score a baseline's own verdicts, when it produces them."""
    formal = result.get("formal")
    if not formal:
        return None
    if baseline_name == "nesy":                   # parser picks its own item ids
        return V.score_triples(gold, (result.get("meta") or {}).get("scenario"), formal)
    if isinstance(formal, dict) and isinstance(formal.get("verdicts"), dict):
        return V.score_ids(gold, formal["verdicts"])  # keyed by the gold item ids
    return None


def accuracy(scores: list[dict]) -> dict:
    """Question accuracy and item accuracy over a list of verdict scores."""
    if not scores:
        return {}
    return {
        "question_accuracy": sum(s["question_correct"] for s in scores) / len(scores),
        "item_accuracy": sum(s["items_matched"] for s in scores)
                         / max(1, sum(s["items_total"] for s in scores)),
    }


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


def run_eval(items: list[dict], baselines: list[str], args, judge_step: Step | None):
    judged = judge_step is not None

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = []

    # Gold verdicts: clingo on each gold scenario (computed once, shared by baselines).
    gold = {}
    if not args.no_verdicts:
        # Converter: --convert-model if given (keep it fixed across answer models), else the answerer
        convert_llm = (_build_one(args.convert_model, 0.0) if args.convert_model
                       else build_chat_model(temperature=0.0))
        for index, item in enumerate(items):
            if item.get("scenario"):
                gold[index] = V.gold_verdicts(item["scenario"])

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

            verdict_row = None
            if index in gold:
                converted, conv_error = V.convert_answer(
                    convert_llm, question, gold[index], predicted_answer)
                verdict_row = {
                    "gold": gold[index],
                    "converted": converted,
                    "converted_score": V.score_ids(gold[index], converted),
                    "conversion_error": conv_error,
                    "formal_score": formal_score(baseline_name, gold[index], result),
                }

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
                "verdicts": verdict_row,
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
        if "converted" in s:
            print(f"{baseline_name}: verdicts converted={s['converted']} formal={s['formal']}")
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
        "models": {"answerer": LLM_SPEC, "judge": args.judge_model,
                   "converter": args.convert_model or LLM_SPEC, "seed": LLM_SEED},
    }

    for baseline_name in baselines:
        rows = [row for row in all_results if row["baseline"] == baseline_name]
        summary[baseline_name] = summarize(rows, judged)

    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {output_dir}")


def _without(argv: list[str], *flags: str) -> list[str]:
    """argv minus the given options and all their values
    (--flag v, --flag v1 v2 ... up to the next option, and --flag=v)."""
    out, skipping = [], False
    for a in argv:
        if a in flags:
            skipping = True
        elif skipping and not a.startswith("--"):
            continue                      # a value of the option being removed
        elif any(a.startswith(f + "=") for f in flags):
            skipping = False
        else:
            skipping = False
            out.append(a)
    return out


MAX_SEEDS = 10


def repeat_runs(args) -> None:
    """One run per seed, each in a fresh process with its own cache.

    Every LLM call in run <k> uses seed <k> (LLM_SEED, passed to the model
    builder), so a run can be reproduced. The Step cache (parser, judge) is
    keyed on model + prompts + input, with no run number or seed, and its folder
    (CACHE_DIR, from CACHE_EXT) is fixed at import; a shared cache would make
    later runs copy earlier parses/judgments, so each seed gets
    CACHE_EXT=eval_runs/<out name>/seed<k> and writes <out>/seed<k>.
    """
    out = Path(args.out)
    base_argv = _without(sys.argv[1:], "--runs", "--seeds", "--out")
    done = []
    for i, seed in enumerate(args.seeds, 1):
        run_out = out / f"seed{seed}"
        cache_ext = f"eval_runs/{out.name}/seed{seed}"
        print(f"\n=== run {i}/{len(args.seeds)} (seed {seed}): --out {run_out} | CACHE_EXT={cache_ext}", flush=True)
        result = subprocess.run([sys.executable, __file__, *base_argv, "--out", str(run_out)],
                                env={**os.environ, "CACHE_EXT": cache_ext, "LLM_SEED": str(seed)})
        if result.returncode == 0:
            done.append(str(run_out))
        else:
            print(f"seed {seed} failed (exit {result.returncode}); continuing", flush=True)
    if done:
        summarize = Path(__file__).with_name("summarize_qa_eval.py")
        subprocess.run([sys.executable, str(summarize), *done])
    print(f"\n{len(done)}/{len(args.seeds)} seeded runs finished -> {out}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--questions",
        required=True,
        nargs="+",
        help="JSON file(s) with evaluation questions and reference answers (concatenated).",
    )
    parser.add_argument(
        "--baselines",
        nargs="+",
        default=["llm", "chunk_retrieval", "nesy"],
        choices=BASELINES,
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Answerer model for the selected baselines. " + model_help(),
    )
    parser.add_argument(
        "--convert-model",
        default=None,
        help="Model that transcribes answers into verdicts for scoring (temperature 0). "
             "Default: the answerer. Set it (e.g. vllm/Qwen/Qwen3-8B) to keep verdict "
             "scoring identical across answer models.",
    )
    parser.add_argument(
        "--judge-model",
        default="vllm/Qwen/Qwen3-8B",
        help="Judge model (default: vllm/Qwen/Qwen3-8B). Pass 'none' to skip judging; "
             "then no scores are produced.",
    )
    parser.add_argument(
        "--context-token-limit",
        type=int,
        default=None,
        help="Maximum context tokens for chunk retrieval "
             f"(only with the chunk_retrieval baseline; default {DEFAULT_CONTEXT_TOKEN_LIMIT}).",
    )
    parser.add_argument("--limit", type=int, default=0, help="only the first N questions")
    parser.add_argument(
        "--no-verdicts",
        action="store_true",
        help="skip verdict scoring (question/item accuracy against clingo on the gold scenario)",
    )
    parser.add_argument(
        "--explain",
        choices=["deletion", "smallest"],
        default="deletion",
        help="nesy MUS for forbidden items: deletion (subset-minimal) or smallest "
             "(minimum, Algorithm 1 of Vasileiou et al. AAAI-21)",
    )
    parser.add_argument(
        "--asp-dir",
        default="input/golden_rules/asp",
    )
    parser.add_argument(
        "--out",
        default="artifacts/eval",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=None,
        help=f"Seeded repeats with seeds 1..N (N <= {MAX_SEEDS}); same as --seeds 1 .. N.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help=f"Seeded runs, e.g. --seeds 1 2 3 (up to {MAX_SEEDS}). Each seed is a separate "
             "process with its own LLM cache (CACHE_EXT=eval_runs/<out name>/seed<k>) and "
             "LLM_SEED=<k> on every LLM call; results go to <out>/seed<k> plus "
             "summary_runs.json (mean ± std). Without --runs/--seeds, one run in this process "
             "with the current cache and LLM_SEED from the environment (as before).",
    )

    args = parser.parse_args()

    if args.runs is not None and args.seeds is not None:
        parser.error("use either --runs or --seeds, not both")
    if args.runs is not None:
        if not 1 <= args.runs <= MAX_SEEDS:
            parser.error(f"--runs must be between 1 and {MAX_SEEDS}")
        args.seeds = list(range(1, args.runs + 1))
    if args.seeds is not None:
        if not 1 <= len(args.seeds) <= MAX_SEEDS:
            parser.error(f"--seeds takes 1 to {MAX_SEEDS} seeds")
        if len(set(args.seeds)) != len(args.seeds):
            parser.error("--seeds must not repeat a seed")
        repeat_runs(args)
        return

    if args.context_token_limit is not None and not RETRIEVAL & set(args.baselines):
        parser.error("--context-token-limit only applies to the chunk_retrieval baseline")
    if RETRIEVAL & set(args.baselines) and args.context_token_limit is None:
        args.context_token_limit = DEFAULT_CONTEXT_TOKEN_LIMIT

    items = []
    for path in args.questions:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        part = data["questions"] if isinstance(data, dict) else data
        if not isinstance(part, list):
            raise ValueError(f"{path}: the questions JSON must contain a list of questions.")
        items += part
    if args.limit:
        items = items[: args.limit]

    if args.judge_model.lower() == "none":
        args.judge_model = None
    judge_step = make_judge_step(args.judge_model) if args.judge_model else None

    print(f"{len(items)} questions")
    print(f"Baselines: {', '.join(args.baselines)}")
    print(f"Answerer model: {LLM_SPEC}")
    print(f"Judge model: {args.judge_model or 'none (judging skipped)'}")
    if RETRIEVAL & set(args.baselines):
        print(f"Chunk retrieval context token limit: {args.context_token_limit}")

    run_eval(items, args.baselines, args, judge_step)


if __name__ == "__main__":
    main()