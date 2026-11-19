#!/usr/bin/env python3
"""
Question parser (LLM) - natural-language traveler question -> scenario JSON.

The neural half of the pipeline: the LLM only extracts facts; clingo decides.
Output matches the scenario format read by robo_tsa.query.query.

Inputs : a questions file (or one question), ATTRIBUTES_FILE, TSA_ITEMS_FILE
Outputs: per question: scenario {"passenger": {...}, "items": [...]}, clingo
         verdicts, and any parse error -> PARSE_RESULTS file (one per model)

Questions file
--------------
  .txt  : one question per line; blank lines and lines starting with # are skipped.
          Ids are p001, p002, ... in file order.
  .json : [{"id": "...", "question": "..."}, ...]  (or a list of strings)

Usage
-----
  python -m robo_tsa.parse_question.parse_question --file test/parse_questions.txt --model qwen-8b
  python -m robo_tsa.parse_question.parse_question --file q.json --out results.json
  python -m robo_tsa.parse_question.parse_question "Can I bring a 4 oz shampoo in my backpack?"
"""
if __name__ == "__main__":
    # --model must set LLM_MODELS before robo_tsa.utils.config is imported
    from robo_tsa.utils.models import apply_model_flag
    apply_model_flag()

import argparse, json, sys
from pathlib import Path
from typing import Literal, Union

from pydantic import BaseModel, Field, ValidationInfo, model_validator

from robo_tsa.utils.config import (
    ASP_DIR, CACHE_DIR, RULES_FILE, TSA_ITEMS_FILE, LLM_SPEC,
    build_chat_model,
)
from robo_tsa.utils.ids import asp_const as const, slugify
from robo_tsa.utils.models import model_help
from robo_tsa.extract_asp.extract_common import SCHEMA, Step, StepFailure, fmt_attributes
from robo_tsa.query import query as qry

# Passenger-level attributes come from the schema (`level: "passenger"`), as in query.py
PASSENGER_ATTRS = {n for n, s in SCHEMA["attributes"].items() if s.get("level") == "passenger"}

# One results file per model, so runs of different models sit side by side
PARSE_RESULTS_FILE = CACHE_DIR / f"parse_results_{slugify(LLM_SPEC)}.json"
PARSE_SCENARIO_FILE = CACHE_DIR / "parse_scenario.lp"  # scratch; leaves input/asp/scenario.lp alone


# ═══════════════════════════════════════════════════════════════════════
# PROMPTS
# ═══════════════════════════════════════════════════════════════════════
# TODO: write together - role, extraction rules, bag mapping, units,
#       unknown facts (leave attrs out, never guess), worked examples.
PARSE_SYSTEM = """You convert a traveler's question into a JSON scenario.

### Output
Return ONLY a JSON object of this exact shape:

{"passenger": {}, "items": [
  {"id": "<item>_1", "types": ["<item id>"], "bag": "carry_on", "attrs": {}}
]}
""".replace("{", "{{").replace("}", "}}")

PARSE_HUMAN = """## ALLOWED ATTRIBUTES
{attributes}

## ALLOWED ITEMS
{items}

## QUESTION
{question}

Return the JSON object now."""

# TODO: fill in as we see real validation failures.
PARSE_REPAIR = """Common fixes:
- `types` must be item ids from ALLOWED ITEMS.
- `attrs` keys must be attribute names from ALLOWED ATTRIBUTES.
- `bag` is carry_on or checked.
"""


# ═══════════════════════════════════════════════════════════════════════
# SCHEMA
# ═══════════════════════════════════════════════════════════════════════
AttrValue = Union[bool, float, str, dict]

class ScenarioItem(BaseModel):
    id: str
    types: list[str] = Field(min_length=1)
    bag: Literal["carry_on", "checked"]
    attrs: dict[str, AttrValue] = Field(default_factory=dict)

class ParsedScenario(BaseModel):
    passenger: dict[str, AttrValue] = Field(default_factory=dict)
    items: list[ScenarioItem]

    @model_validator(mode="after")
    def _check_vocab(self, info: ValidationInfo):
        """Reject item types / attributes outside the schema.

        `valid_items` comes from Step.run via model_validate(..., context=...).
        """
        valid_items = set((info.context or {}).get("valid_items") or [])
        attrs = SCHEMA["attributes"]
        errors = []
        for it in self.items:
            errors += [f"{it.id}: unknown item type {t!r}"
                       for t in it.types if valid_items and t not in valid_items]
            errors += [f"{it.id}: unknown attribute {a!r}" for a in it.attrs if a not in attrs]
            errors += [f"{it.id}: {a!r} belongs in `passenger`"
                       for a in it.attrs if a in PASSENGER_ATTRS]
        errors += [f"passenger: unknown attribute {a!r}" for a in self.passenger if a not in attrs]
        if errors:
            raise ValueError("; ".join(errors[:10]))
        return self


# ═══════════════════════════════════════════════════════════════════════
# STEP INSTANCE
# ═══════════════════════════════════════════════════════════════════════
_llm = build_chat_model()
parse_step = Step(
    "parse_question", PARSE_SYSTEM, PARSE_HUMAN, _llm, ParsedScenario,
    repair_hint=PARSE_REPAIR,
)


# ═══════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════
def load_items(path: Path = TSA_ITEMS_FILE) -> dict[str, str]:
    """item id -> display name, using the same slugs as the rules."""
    return {slugify(e["item"]): e["item"] for e in json.load(open(path, encoding="utf-8"))}


def fmt_items(items: dict[str, str]) -> str:
    return "\n".join(f"- {iid}: {name}" for iid, name in items.items())


def parse(question: str, items: dict[str, str] | None = None) -> dict:
    items = items or load_items()
    out = parse_step.run(
        inputs=[{
            "attributes": fmt_attributes(SCHEMA["attributes"]),
            "items":      fmt_items(items),
            "question":   question,
        }],
        context=[{"valid_items": list(items)}],
    )[0]
    return out.model_dump()


def load_questions(path: Path) -> list[dict]:
    """Questions file (.txt or .json) -> [{"id", "question"}]."""
    if path.suffix == ".json":
        raw = json.load(open(path, encoding="utf-8"))
        raw = raw.get("questions", raw) if isinstance(raw, dict) else raw
        out = [{"id": f"p{n:03d}", "question": q} if isinstance(q, str) else q
               for n, q in enumerate(raw, 1)]
    else:
        lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines()]
        out = [{"id": f"p{n:03d}", "question": q}
               for n, q in enumerate((l for l in lines if l and not l.startswith("#")), 1)]
    ids = [q["id"] for q in out]
    if len(ids) != len(set(ids)):
        sys.exit(f"duplicate question ids in {path}")
    return out


def solve(scenario: dict) -> tuple[list, list]:
    """Scenario -> clingo verdict records (same shape as test_answers.json)."""
    lp, warnings = qry.scenario_to_lp(scenario, SCHEMA)
    PARSE_SCENARIO_FILE.parent.mkdir(parents=True, exist_ok=True)
    PARSE_SCENARIO_FILE.write_text(lp, encoding="utf-8")
    atoms = qry.solve([ASP_DIR / "encoding.lp", ASP_DIR / "rules.lp", PARSE_SCENARIO_FILE])
    rules = json.load(open(RULES_FILE, encoding="utf-8"))
    rules = rules["rules"] if isinstance(rules, dict) else rules
    recs = qry.report(atoms, {const(r["id"]): r for r in rules}, scenario,
                      defs=SCHEMA.get("definitions"))
    return recs, warnings


def run_one(q: dict, items: dict[str, str]) -> dict:
    """Parse + solve one question; a failure is recorded, not raised."""
    rec = {**q, "scenario": None, "answer": None, "warnings": [], "error": None}
    try:
        rec["scenario"] = parse(q["question"], items)
        rec["answer"], rec["warnings"] = solve(rec["scenario"])
    except (StepFailure, ValueError) as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    return rec


def fmt_verdicts(rec: dict) -> str:
    if rec["error"]:
        return f"ERROR {rec['error'][:80]}"
    return "; ".join(f"{a['item']} ({a['bag']}) {a['verdict']}" for a in rec["answer"]) or "(no items)"


def print_single(rec: dict):
    """Full output for one command-line question: scenario JSON + clingo report."""
    if rec["error"]:
        print(f"ERROR: {rec['error']}")
        return
    print(json.dumps(rec["scenario"], indent=2))
    for w in rec["warnings"]:
        print(f"warning: {w}", file=sys.stderr)
    qry.print_report(rec["answer"])


def main(questions: list[dict], out_path: Path):
    print(f"[parse_question] model: {LLM_SPEC}", file=sys.stderr)
    items = load_items()
    results = []
    for n, q in enumerate(questions, 1):
        rec = run_one(q, items)
        results.append(rec)
        if len(questions) == 1:
            print_single(rec)
        else:
            print(f"  [{n:>3}/{len(questions)}] {q['id']}  {fmt_verdicts(rec)}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"model": LLM_SPEC, "results": results},
                                   indent=2, ensure_ascii=False), encoding="utf-8")
    n_err = sum(1 for r in results if r["error"])
    print(f"\n{len(results) - n_err}/{len(results)} parsed -> {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Parse traveler questions with an LLM and solve them with clingo.")
    p.add_argument("question", nargs="?", help="a single question (or use --file)")
    p.add_argument("--file", default=None, help="questions file: .txt (one per line) or .json")
    p.add_argument("--out", default=str(PARSE_RESULTS_FILE),
                   help="results JSON (default: artifacts/parse_results_<model>.json)")
    p.add_argument("--model", default=None, help=model_help())  # applied at the top of the file
    a = p.parse_args()
    if bool(a.question) == bool(a.file):
        p.error("give either a question or --file")
    qs = load_questions(Path(a.file)) if a.file else [{"id": "p001", "question": a.question}]
    main(qs, Path(a.out))
