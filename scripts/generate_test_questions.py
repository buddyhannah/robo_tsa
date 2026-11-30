#!/usr/bin/env python3
"""
Generate and/or answer TSA test questions with the ASP query engine.

Inputs (at least one required)
------------------------------
  --generate_questions FILE    Write a fresh test set to FILE (always
                               regenerates), then optionally answer it.
  --test_questions_dir DIR     Answer every *.json question file in DIR.
                               *_answers.json / *.answers.json are skipped.
                               Read-only.

Output (optional)
-----------------
  --scenario_answers_dir DIR   Answers land here, one file per input
                               (X.json -> X_answers.json). If omitted, step 2
                               is skipped: questions are generated/listed but
                               no ASP is run.

Prerequisites
-------------
  Golden ASP files must exist (python scripts/run_compile_asp.py).
  --rules-json must be the JSON those files were compiled from.

Usage
-----
  # 1) Generate 100 questions; do not answer.
  uv run scripts/generate_test_questions.py \
      --generate_questions test/test_questions/foo.json --n 100

  # 2) Answer every question file in a directory.
  uv run scripts/generate_test_questions.py \
      --test_questions_dir test/test_questions \
      --scenario_answers_dir test/asp_answers/


  # 3) Generate a fresh set and answer it.
  uv run scripts/generate_test_questions.py \
      --generate_questions test/test_questions/foo.json --n 100 \
      --scenario_answers_dir test/asp_answers/

  # 4) Generate, then answer the new file plus every other *.json in test/.
  uv run scripts/generate_test_questions.py \
      --generate_questions test/test_questions/foo.json \
      --test_questions_dir test/ \
      --scenario_answers_dir test/asp_answers/
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from robo_tsa.utils.config import (
    ATTRIBUTES_FILE,
    GOLDEN_ENCODING,
    GOLDEN_RULES,
    GOLDEN_RULES_JSON,
    SENTENCES_FILE,
    TSA_ITEMS_FILE,
)
from robo_tsa.utils import generate_test_questions as gen
from robo_tsa.answer_questions import step2_asp_query as qry


def generate_questions(args, path):
    """Generate a fresh question set."""
    gen.main(SimpleNamespace(
        sentences=str(args.sentences),
        tsa_all=str(args.tsa_all),
        attributes=str(args.attributes),
        out=str(path),
        n=args.n,
        seed=args.seed,
        mix=gen.parse_mix(args.mix),
        distractor_frac=args.distractor_frac,
        n_distractors=args.n_distractors,
        edge_step=args.edge_step,
        unit_swap=args.unit_swap,
        max_attrs=args.max_attrs,
        min_rel=args.min_rel,
        max_shared=args.max_shared,
        text_chars=args.text_chars,
    ))


def get_question_files(args):
    """Generate and/or collect question files."""
    files = []

    if args.generate_questions:
        path = Path(args.generate_questions).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)

        print(f"Generating questions: {path}")
        generate_questions(args, path)
        files.append(path)

    if args.test_questions_dir:
        directory = Path(args.test_questions_dir).expanduser()

        if not directory.is_dir():
            sys.exit(f"Not a directory: {directory}")

        files.extend(
            p.resolve()
            for p in directory.glob("*.json")
            if not p.stem.endswith("_answers")
            and not p.stem.endswith(".answers")
        )

    # Remove duplicates while preserving order.
    return list(dict.fromkeys(files))


def answer_questions(args, questions_path, answers_path):
    """Answer questions using the golden ASP engine."""
    encoding = Path(args.encoding)
    rules = Path(args.rules)
    rules_json = Path(args.rules_json)

    for path in (encoding, rules, rules_json):
        if not path.exists():
            sys.exit(f"Missing {path}. Check your ASP compilation and rules JSON.")

    with open(args.attributes, encoding="utf-8") as f:
        schema = json.load(f)

    rules_by_id = qry.load_rules_by_id(
        schema, rules_json, Path(args.tsa_all)
    )

    with open(questions_path, encoding="utf-8") as f:
        questions = json.load(f)["questions"]

    print(f"Answering {len(questions)} questions from {questions_path.name}")

    for i, question in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {question['id']}", end="\r", flush=True)

        question["answer"], warnings = qry.run(
            question["scenario"], schema, rules_by_id, encoding, rules
        )

        for warning in warnings:
            print(f"\nWarning ({question['id']}): {warning}", file=sys.stderr)

    print()

    answers = {
        "questions": [
            {
                "id": q["id"],
                "question": q.get(
                    "question_nl", q.get("question", q.get("text", ""))
                ),
                "answer": q.get("answer", []),
            }
            for q in questions
        ]
    }

    answers_path.parent.mkdir(parents=True, exist_ok=True)
    with open(answers_path, "w", encoding="utf-8") as f:
        json.dump(answers, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--sentences", default=str(SENTENCES_FILE))
    parser.add_argument("--tsa-all", default=str(TSA_ITEMS_FILE))
    parser.add_argument("--attributes", default=str(ATTRIBUTES_FILE))

    parser.add_argument("--encoding", default=str(GOLDEN_ENCODING))
    parser.add_argument("--rules", default=str(GOLDEN_RULES))
    parser.add_argument("--rules-json", default=str(GOLDEN_RULES_JSON))

    parser.add_argument("--generate_questions", metavar="FILE")
    parser.add_argument("--test_questions_dir", metavar="DIR")
    parser.add_argument("--scenario_answers_dir", metavar="DIR")

    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mix", default="complete=0.35,edge=0.35,missing=0.3")
    parser.add_argument("--distractor-frac", type=float, default=0.3)
    parser.add_argument("--n-distractors", type=int, default=15)
    parser.add_argument("--edge-step", type=float, default=0.01)
    parser.add_argument("--unit-swap", type=float, default=0.3)
    parser.add_argument("--max-attrs", type=int, default=5)
    parser.add_argument("--min-rel", type=int, default=3)
    parser.add_argument("--max-shared", type=int, default=8)
    parser.add_argument("--text-chars", type=int, default=600)

    args = parser.parse_args()

    if not args.generate_questions and not args.test_questions_dir:
        parser.error("Provide --generate_questions or --test_questions_dir")

    question_files = get_question_files(args)

    if not question_files:
        sys.exit("No question files found.")

    if not args.scenario_answers_dir:
        print(f"\n{len(question_files)} question file(s) found:")
        for path in question_files:
            print(path)
        return

    answers_dir = Path(args.scenario_answers_dir).expanduser()
    answers_dir.mkdir(parents=True, exist_ok=True)

    for path in question_files:
        answers_path = answers_dir / f"{path.stem}_asp_verdict.json"
        answer_questions(args, path, answers_path)

        print(f"Questions: {path}")
        print(f"Answers:   {answers_path}")


if __name__ == "__main__":
    main()