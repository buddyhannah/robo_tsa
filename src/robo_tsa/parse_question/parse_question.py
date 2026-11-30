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

import argparse, json, re, sys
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
PARSE_SYSTEM = """You convert a traveler's airport-security question into a JSON scenario of FACTS.
You do not decide whether anything is allowed. A rule engine decides that from your facts,
so copy the facts exactly and never guess.

## Output
Return ONLY one JSON object:
{"passenger": {<passenger attrs>}, "items": [
  {"id": "<short_id>", "types": ["<item id>"], "bag": "carry_on" | "checked", "attrs": {<item attrs>}}
]}

## Items
- One entry per physical item the traveler mentions, including harmless ones (books, phones).
- "types": the single best-matching id from ALLOWED ITEMS. Copy it exactly; never invent an id.
  Pick the most specific match (e.g. "screwdriver_longer_than_7_inches" for a 9-inch screwdriver,
  "alcoholic_beverages_over_140_proof" only if the traveler names a drink over 140 proof without
  giving its alcohol %, otherwise "alcoholic_beverages" with abv).
- "id": short unique snake_case name, e.g. "shampoo_1", "shampoo_2".
- Several identical units: ONE entry with attrs.quantity = N ("three spare batteries").
- Different variants of the same kind (a 7-inch and a 9-inch wrench, a frozen and a slushy
  pack): separate entries.
- If the traveler asks about carry-on OR checked for the same item ("can I bring it in my
  carry-on or checked bag?"), make two entries, one per bag, with the same attrs.

## Bags
- carry_on: carry-on, cabin, backpack, purse, handbag, personal item, pocket, "with me".
- checked: checked bag/suitcase/baggage, "check it in".
- If the bag is not stated at all, use carry_on.

## Attributes
- Use only names from ALLOWED ATTRIBUTES, only for what the question states.
- Numbers: {"value": <number>, "unit": "<one of the units listed for that attribute>"},
  e.g. {"value": 3.4, "unit": "oz"}, {"value": 1.5, "unit": "liters"}, {"value": 120, "unit": "Wh"}.
  quantity is a plain number.
- true/false: only when the question says so ("in my quart bag" -> in_quart_bag: true,
  "outside the quart bag" -> false, "terminals covered" -> activation_protected: true).
- UNKNOWN facts: leave the attribute out. "I can't remember if the blade was removed" -> no
  blade_removed. Never fill in a default.
- Passenger-level facts go in "passenger", not on an item: the number of quart-sized liquids
  bags ("my only quart bag" -> quart_bag_count: 1, "split between two quart bags" -> 2).

## Example 1
Question: I have a 7-inch wrench and a 3.4 oz shampoo in my only quart bag in my backpack, and
three spare 120 Wh lithium-ion batteries with airline approval in my carry-on.
{"passenger": {"quart_bag_count": 1}, "items": [
  {"id": "wrench_1", "types": ["wrenches_pliers"], "bag": "carry_on",
   "attrs": {"length": {"value": 7, "unit": "inches"}}},
  {"id": "shampoo_1", "types": ["shampoo"], "bag": "carry_on",
   "attrs": {"container_volume": {"value": 3.4, "unit": "oz"}, "in_quart_bag": true}},
  {"id": "battery_1", "types": ["lithium_batteries_with_more_than_100_watt_hours"], "bag": "carry_on",
   "attrs": {"battery_chemistry": "lithium_ion", "battery_installed": false,
             "watt_hours": {"value": 120, "unit": "Wh"}, "quantity": 3, "airline_approval": true}}
]}

## Example 2
Question: Can I pack a blender in my checked bag? I'm not sure if the blade is still on.
{"passenger": {}, "items": [
  {"id": "blender_1", "types": ["blender"], "bag": "checked", "attrs": {}}
]}
""".replace("{", "{{").replace("}", "}}")

# Message step: the LLM phrases clingo's result for the traveler. It never decides.
EXPLAIN_SYSTEM = """You explain an airport-security decision to a traveler in plain English.
A rule engine has already decided every verdict; you only put its result into words.

- Never change a verdict, never add rules or reasons the result does not contain.
- Say for each item whether it is allowed or not allowed in its bag, with the rule's reason
  in a few words when one is given.
- For an "undetermined" item, say which fact is missing (from "missing") and that a human
  officer will check it.
- 2 to 5 short sentences. No JSON, no rule ids."""

EXPLAIN_HUMAN = """Traveler's question: {question}

Rule engine result (JSON): {result}

Write the explanation now."""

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


def explain(question: str, answer: list) -> str:
    """Message step: the LLM puts clingo's verdicts into plain English (never decides)."""
    from langchain_core.messages import HumanMessage, SystemMessage
    result = [{"item": r["item"], "bag": r["bag"], "verdict": r["verdict"],
               "reasons": [v.get("conditions") for v in r.get("violated", [])],
               "missing": sorted({m for u in r.get("unsure", []) for m in u.get("missing", [])})}
              for r in answer]
    msgs = [SystemMessage(EXPLAIN_SYSTEM),
            HumanMessage(EXPLAIN_HUMAN.format(question=question, result=json.dumps(result)))]
    resp = _llm.invoke(msgs)
    text = getattr(resp, "content", str(resp))
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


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


def run_one(q: dict, items: dict[str, str], with_explanation: bool = False) -> dict:
    """Parse (LLM) + solve (clingo) + optional explanation (LLM); failures are recorded, not raised."""
    rec = {**q, "scenario": None, "answer": None, "warnings": [], "error": None, "explanation": None}
    try:
        rec["scenario"] = parse(q["question"], items)
        rec["answer"], rec["warnings"] = solve(rec["scenario"])
    except (StepFailure, ValueError) as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    if with_explanation and rec["answer"] is not None:
        try:
            rec["explanation"] = explain(q["question"], rec["answer"])
        except Exception as e:                    # an explanation failure never hides the verdicts
            rec["explanation"] = f"(explanation failed: {type(e).__name__}: {e})"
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
