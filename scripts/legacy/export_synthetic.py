#!/usr/bin/env python3
"""Export the synthetic set as shahriar_questions/answers, in the same format as the hand-written test sets.

Reads  test/prompt_eval/synthetic_15.json
Writes test/shahriar_questions.json  {"questions": [{id, scenario, question_nl, answer, notes}]}
       test/shahriar_answers.json    {"questions": [{id, question, answer: [clingo records]}]}

`answer` (questions file) is a short per-item answer built from clingo's verdicts and
the rule that fired; `notes` gives the instance type (no MCS fixes, like the hand-written sets).
The answers file is re-solved with clingo on the current KB.

Usage: uv run python scripts/export_synthetic.py
"""
import json
from pathlib import Path

from robo_tsa.query import query as q
from robo_tsa.utils.config import ASP_DIR, ATTRIBUTES_FILE, CACHE_DIR, RULES_FILE
from robo_tsa.utils.ids import asp_const as const

SRC = Path("test/prompt_eval/synthetic_15.json")
OUT_Q = Path("test/shahriar_questions.json")
OUT_A = Path("test/shahriar_answers.json")
FIRST_ID = 51                  # continues the shared numbering: q001-q015, q016-q050, then q051-
ML_PER_OZ = 100 / 3.4          # same factor as step4_compile_asp
BAG = {"carry_on": "carry-on", "checked": "checked baggage"}


def name(item_id: str) -> str:
    """shampoo_1 -> shampoo, power_bank_1 -> power bank."""
    return item_id.rsplit("_", 1)[0].replace("_", " ")


def ml(v: dict) -> float:
    return v["value"] * (ML_PER_OZ if v["unit"] == "oz" else 1000 if v["unit"] == "liters" else 1)


def reason(rule: str, attrs: dict, bag: str) -> str:
    if rule == "r0001":
        parts = []
        if "container_volume" in attrs and ml(attrs["container_volume"]) > 100:
            parts.append("exceeds 100 ml")
        if attrs.get("in_quart_bag") is False:
            parts.append("not in the quart bag")
        return " and ".join(parts) or "breaks the 3-1-1 liquids rule"
    if rule == "r0005":
        return "over 70% alcohol, not allowed in either bag"
    if rule == "r0020":
        return "blades 4 inches or longer"
    if rule.startswith("tsa_"):
        return f"not allowed in {BAG[bag]}"
    return f"rule {rule}"


def join(xs):
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def answer_text(scn: dict, recs: list) -> str:
    attrs = {it["id"]: it.get("attrs", {}) for it in scn["items"]}
    ok = [name(r["item"]).capitalize() if i == 0 else name(r["item"])
          for i, r in enumerate(x for x in recs if x["verdict"] == "allowed")]
    out = [f"{join(ok)}: yes." if ok else None]
    for r in recs:
        if r["verdict"] == "forbidden":
            rule = r["violated"][-1]["rule"] if r["violated"] else ""
            # prefer the most specific reason when several rules fire (e.g. r0001 + r0005 for rum)
            rules = [v["rule"] for v in r["violated"]]
            rule = "r0005" if "r0005" in rules else rules[0] if rules else ""
            out.append(f"{name(r['item']).capitalize()}: no, {reason(rule, attrs[r['item']], r['bag'])}.")
        elif r["verdict"] == "undetermined":
            out.append(f"{name(r['item']).capitalize()}: undetermined.")
    return " ".join(x for x in out if x)


def fix_text(fixes: list) -> str:
    def act(a):
        kind, rest = a.split("(", 1)
        rest = rest.rstrip(")").split(",")
        return f"move {name(rest[0])} to {BAG[rest[1]]}" if kind == "move" else f"leave {name(rest[0])} at home"
    return " | ".join(" + ".join(act(a) for a in f) for f in fixes)


def notes_text(inst: dict, recs: list) -> str:
    bags = {it["bag"] for it in inst["scenario"]["items"]}
    where = "carry-on and checked" if len(bags) == 2 else BAG[next(iter(bags))]
    n_bad = sum(r["verdict"] == "forbidden" for r in recs)
    # No MCS fixes here, to match the hand-written sets; they stay in synthetic_15.json (fix_text kept for later)
    return f"Synthetic (template). {inst['n_items']} items, {where}; {n_bad} forbidden."


def main():
    schema = json.load(open(ATTRIBUTES_FILE, encoding="utf-8"))
    rules = json.load(open(RULES_FILE, encoding="utf-8"))
    rules = rules["rules"] if isinstance(rules, dict) else rules
    rules_by_id = {const(r["id"]): r for r in rules}
    asp = [ASP_DIR / "encoding.lp", ASP_DIR / "rules.lp"]
    tmp = CACHE_DIR / "export_synthetic.lp"
    tmp.parent.mkdir(parents=True, exist_ok=True)

    qs, ans = [], []
    for n, inst in enumerate(json.load(open(SRC, encoding="utf-8"))["instances"]):
        qid = f"q{FIRST_ID + n:03d}"              # s001 -> q051, ..., s015 -> q065
        lp, warnings = q.scenario_to_lp(inst["scenario"], schema)
        if warnings:
            raise SystemExit(f"{inst['id']}: {warnings}")
        tmp.write_text(lp, encoding="utf-8")
        recs = q.report(q.solve(asp + [tmp]), rules_by_id, inst["scenario"],
                        defs=schema.get("definitions"))
        qs.append({"id": qid, "scenario": inst["scenario"], "question_nl": inst["question"],
                   "answer": answer_text(inst["scenario"], recs),
                   "notes": f"{notes_text(inst, recs)} (synthetic id {inst['id']})"})
        ans.append({"id": qid, "question": inst["question"], "answer": recs})

    OUT_Q.write_text(json.dumps({"questions": qs}, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_A.write_text(json.dumps({"questions": ans}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(qs)} questions -> {OUT_Q}\nWrote {len(ans)} answers   -> {OUT_A}")


if __name__ == "__main__":
    main()
