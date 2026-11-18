#!/usr/bin/env python3
"""
Generate (or reuse) test questions, then answer each one with the ASP
query engine (clingo).

Behavior
--------
  default         reuse the cached questions file at --questions-out if it
                  exists; generate a fresh set only when it is missing.
  --regenerate    always generate a fresh test set, overwriting the cache.

Steps
-----
  1. ensure a questions file exists (regenerate if --regenerate, or if the
     cached file is missing)
  2. for each question, translate its scenario to ASP and solve
     (encoding.lp + rules.lp from ASP_DIR + the scenario)
  3. write the questions, now with filled `answer`, to --answers-out

All paths default to robo_tsa.utils.config; override on the CLI.

Prerequisites
-------------
  The ASP files must exist first:
      python scripts/run_compile_asp.py
  (or run step4_compile_asp.main() directly)

Usage
-----
  python scripts/run_test_questions.py                     # reuse cache
  python scripts/run_test_questions.py --regenerate        # new set
  python scripts/run_test_questions.py --regenerate --n 100 --seed 7
  python scripts/run_test_questions.py --asp /tmp/asp --questions-out q.json
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from robo_tsa.utils.config import (
    ASP_DIR, ATTRIBUTES_FILE, RULES_FILE,
    SENTENCES_FILE, TEST_ANSWERS_FILE, TEST_QUESTIONS_FILE, TSA_ITEMS_FILE,
)
from robo_tsa.utils.ids import asp_const as const
from robo_tsa.create_test import generate_test_questions as gen
from robo_tsa.query import query as qry


# ═══════════════════════════════════════════════════════════════════════
# STEP 1: generate (only when needed)
# ═══════════════════════════════════════════════════════════════════════
def run_generate(cli) -> Path:
    """Call generate_test_questions.main() with config-backed defaults."""
    questions_out = Path(cli.questions_out)
    gen_args = SimpleNamespace(
        sentences  = str(cli.sentences),
        tsa_all    = str(cli.tsa_all),
        attributes = str(cli.attributes),
        out        = str(questions_out),
        n          = cli.n,
        seed       = cli.seed,
        mix        = gen.parse_mix(cli.mix) if isinstance(cli.mix, str) else cli.mix,
        distractor_frac = cli.distractor_frac,
        n_distractors   = cli.n_distractors,
        edge_step       = cli.edge_step,
        unit_swap       = cli.unit_swap,
        max_attrs       = cli.max_attrs,
        min_rel         = cli.min_rel,
        max_shared      = cli.max_shared,
        text_chars      = cli.text_chars,
    )
    gen.main(gen_args)
    return questions_out


def ensure_questions(cli) -> Path:
    """Return the questions file, generating one only when required.

    - --regenerate given          -> build a new set (overwrites cache)
    - cache exists (default path) -> reuse it
    - cache missing               -> build one (so a fresh checkout works)
    """
    qpath = Path(cli.questions_out)
    if cli.regenerate:
        print(f"=== Step 1: regenerating test questions -> {qpath} ===")
        return run_generate(cli)
    if qpath.exists():
        print(f"=== Step 1: reusing cached questions at {qpath} "
              f"(pass --regenerate to build a fresh set) ===")
        return qpath
    print(f"=== Step 1: no cached questions at {qpath}; generating new set ===")
    return run_generate(cli)


# ═══════════════════════════════════════════════════════════════════════
# STEP 2: answer
# ═══════════════════════════════════════════════════════════════════════
def answer_one(question: dict, schema: dict, rules_by_id: dict,
               defs: dict, asp_dir: Path, scen_path: Path):
    """Translate a question's scenario to ASP, solve, and return verdicts."""
    scn = question["scenario"]
    lp, warnings = qry.scenario_to_lp(scn, schema)
    scen_path.write_text(lp, encoding="utf-8")
    atoms = qry.solve([asp_dir / "encoding.lp",
                       asp_dir / "rules.lp",
                       scen_path])
    recs = qry.report(atoms, rules_by_id, scn, only=None, defs=defs)
    return recs, warnings


def run_answer(cli, questions_path: Path) -> Path:
    asp_dir = Path(cli.asp)
    for f in ("encoding.lp", "rules.lp"):
        if not (asp_dir / f).exists():
            sys.exit(
                f"{asp_dir / f} missing — run "
                f"`python scripts/run_compile_asp.py` first"
            )
    schema = json.load(open(cli.attributes, encoding="utf-8"))
    rules_raw = json.load(open(cli.rules, encoding="utf-8")) \
        if Path(cli.rules).exists() else []
    rules = rules_raw["rules"] if isinstance(rules_raw, dict) else rules_raw
    rules_by_id = {const(r["id"]): r for r in rules}
    defs = schema.get("definitions", {})

    data = json.load(open(questions_path, encoding="utf-8"))
    questions = data.get("questions", [])
    print(f"Answering {len(questions)} question(s)...")

    scen_path = asp_dir / "scenario.lp"
    for i, q in enumerate(questions, 1):
        print(f"  [{i:>3}/{len(questions)}] {q['id']}", end="\r", flush=True)
        recs, warns = answer_one(q, schema, rules_by_id, defs, asp_dir, scen_path)
        q["answer"] = recs
        for w in warns:
            print(f"\n  warning ({q['id']}): {w}", file=sys.stderr)
    print()

    # Save only the question and ASP solver response.
    clean_data = {
        "questions": [
            {
                "id": q["id"],
                "question": q.get("question_nl", q.get("question", q.get("text", ""))),
                "answer": q.get("answer", [])
            }
            for q in questions
        ]
    }

    out_path = Path(cli.answers_out)
    out_path.write_text(
        json.dumps(clean_data, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )
    return out_path

    return out_path


# ═══════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])

    # source data
    p.add_argument("--sentences",  default=str(SENTENCES_FILE))
    p.add_argument("--tsa-all",    default=str(TSA_ITEMS_FILE))
    p.add_argument("--attributes", default=str(ATTRIBUTES_FILE))

    # ASP + rules
    p.add_argument("--asp",   default=str(ASP_DIR))
    p.add_argument("--rules", default=str(RULES_FILE))

    # outputs
    p.add_argument("--questions-out", default=str(TEST_QUESTIONS_FILE))
    p.add_argument("--answers-out",   default=str(TEST_ANSWERS_FILE))

    # regeneration toggle (default = reuse cached questions if present)
    p.add_argument("--regenerate", action="store_true",
                   help="generate a fresh test set even if --questions-out exists")

    # generation knobs (only used with --regenerate, or when the cache is missing)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mix", default="complete=0.35,edge=0.35,missing=0.3")
    p.add_argument("--distractor-frac", type=float, default=0.3)
    p.add_argument("--n-distractors",   type=int,   default=15)
    p.add_argument("--edge-step",  type=float, default=0.01)
    p.add_argument("--unit-swap",  type=float, default=0.3)
    p.add_argument("--max-attrs",  type=int,   default=5)
    p.add_argument("--min-rel",    type=int,   default=3)
    p.add_argument("--max-shared", type=int,   default=8)
    p.add_argument("--text-chars", type=int,   default=600)

    a = p.parse_args()

    qpath = ensure_questions(a)

    print("\n=== Step 2: answering questions with the ASP engine ===")
    apath = run_answer(a, qpath)

    print(f"\nQuestions: {qpath}")
    print(f"Answers:   {apath}")


if __name__ == "__main__":
    main()