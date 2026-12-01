#!/usr/bin/env python3
"""
Run the neuro-symbolic pipeline on one or more questions and print the answer.

Assumes the ASP rules are already compiled. Defaults to the golden dir
(GOLDEN_ASP_DIR); pass --asp-dir to override. Writes nothing to disk.

Usage:
  uv run src/robo_tsa/answer_questions/run_ask_nesy.py  "Can I bring a 4 oz shampoo?"
  uv run src/robo_tsa/answer_questions/run_ask_nesy.py  --file test/questions.txt
  uv run src/robo_tsa/answer_questions/run_ask_nesy.py  --asp-dir artifacts/asp "Can I ...?"
  uv run src/robo_tsa/answer_questions/run_ask_nesy.py          # interactive loop
"""
if __name__ == "__main__":
    # --model must set LLM_MODELS before robo_tsa.utils.config is imported
    from robo_tsa.utils.models import apply_model_flag
    apply_model_flag()

import argparse, json, sys
from pathlib import Path

from robo_tsa.utils.config import GOLDEN_ASP_DIR, LLM_SPEC
from robo_tsa.utils.models import model_help
from robo_tsa.extract_asp.extract_common import SCHEMA, StepFailure
from robo_tsa.answer_questions import step1_parse_question as step1
from robo_tsa.answer_questions import step2_asp_query as step2
from robo_tsa.answer_questions import step3_translate_answer as step3


def load_questions(path: Path) -> list[dict]:
    """Read questions from a .json ({"questions": [...]} or bare list) or .txt file."""
    if path.suffix == ".json":
        raw = json.load(open(path, encoding="utf-8"))
        raw = raw.get("questions", raw) if isinstance(raw, dict) else raw
        return [{"id": f"p{n:03d}", "question": q} if isinstance(q, str) else q
                for n, q in enumerate(raw, 1)]
    lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines()]
    return [{"id": f"p{n:03d}", "question": q}
            for n, q in enumerate((l for l in lines if l and not l.startswith("#")), 1)]


def run_one(q: dict, items: dict, rules_by_id: dict, asp_dir: Path,
            explain: str = "deletion") -> dict:
    """Question -> scenario -> verdicts -> answer (one record)."""
    rec = {**q, "scenario": None, "asp": None, "warnings": [], "answer": None, "error": None}
    try:
        rec["scenario"] = step1.parse(q["question"], items)
        # step2 keeps the scenario in memory — nothing is written
        rec["asp"], rec["warnings"] = step2.run(
            rec["scenario"], SCHEMA, rules_by_id,
            asp_dir / "encoding.lp", asp_dir / "rules.lp", explain=explain)
        rec["answer"] = step3.translate(q["question"], rec["scenario"], rec["asp"])
    except (StepFailure, ValueError, KeyError) as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    return rec


def _setup(asp_dir: Path):
    """One-time setup: fail fast on missing compiled rules, then load rules/items.

    Rule descriptions always come from the golden rules JSON
    (step2.load_rules_by_id's default), never from the step-4 cache artifact.
    """
    for f in ("encoding.lp", "rules.lp"):
        if not (asp_dir / f).exists():
            sys.exit(f"{asp_dir / f} missing (ASP rules are expected pre-compiled)")
    print(f"[run] model: {LLM_SPEC} | asp: {asp_dir}", file=sys.stderr)
    rules_by_id = step2.load_rules_by_id(SCHEMA)   
    items = step1.load_items()
    return items, rules_by_id


def _print_result(rec: dict, q: dict, index=None) -> None:
    """Print one question's result (warnings, ASP report, answer)."""
    label = f"[{index}] {q['id']}" if index is not None else q["id"]
    print(f"\n{label}: {q['question']}")
    for w in rec["warnings"]:
        print(f"  warning: {w}", file=sys.stderr)
    if rec["error"]:
        print(f"  ERROR {rec['error']}")
        return
    step2.print_report(rec["asp"])
    print(f"\nANSWER:\n{rec['answer']}")


def main(questions: list[dict], asp_dir: Path, explain: str = "deletion") -> None:
    """Batch mode: run every question in order."""
    items, rules_by_id = _setup(asp_dir)
    for n, q in enumerate(questions, 1):
        rec = run_one(q, items, rules_by_id, asp_dir, explain)
        _print_result(rec, q, index=f"{n}/{len(questions)}")
    # No file writes: everything above goes to stdout / stderr only.


def _interactive_loop(asp_dir: Path, explain: str = "deletion") -> None:
    """Prompt one question at a time, print each answer immediately.

    Exits on blank line, 'exit'/'quit', Ctrl-D (EOF), or Ctrl-C.
    """
    items, rules_by_id = _setup(asp_dir)
    print("Enter a question per line. Blank line, 'exit', 'quit', or Ctrl-D to finish.",
          file=sys.stderr)
    n = 0
    while True:
        sys.stderr.write("> ")
        sys.stderr.flush()
        try:
            line = input()
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            break
        text = line.strip()
        if not text or text.lower() in {"exit", "quit"}:
            break
        n += 1
        q = {"id": f"q{n:03d}", "question": text}
        _print_result(run_one(q, items, rules_by_id, asp_dir, explain), q, index=n)
    print(f"[done] {n} question(s) processed.", file=sys.stderr)


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Question -> scenario (LLM) -> clingo + MUS -> answer (LLM). "
                    "Uses pre-compiled ASP rules (default: golden dir) and the "
                    "golden rules JSON. Prints only; no files are written.")
    p.add_argument("question", nargs="?", help="a single question (or use --file, or stdin)")
    p.add_argument("--file", default=None, help="questions file: .txt or .json")
    p.add_argument("--asp-dir", default=None,
                   help=f"ASP directory with encoding.lp/rules.lp "
                        f"(default: {GOLDEN_ASP_DIR})")
    p.add_argument("--model", default=None, help=model_help())
    p.add_argument("--explain", choices=sorted(step2.EXPLAIN), default="deletion",
                   help="MUS for forbidden items: deletion (subset-minimal) or "
                        "smallest (minimum, Algorithm 1 of Vasileiou et al. AAAI-21)")
    a = p.parse_args()

    asp_dir = Path(a.asp_dir) if a.asp_dir else GOLDEN_ASP_DIR

    if a.file:
        questions = load_questions(Path(a.file))
        if not questions:
            sys.exit("no questions provided")
        main(questions, asp_dir, a.explain)
    elif a.question:
        main([{"id": "p001", "question": a.question}], asp_dir, a.explain)
    else:
        _interactive_loop(asp_dir, a.explain)