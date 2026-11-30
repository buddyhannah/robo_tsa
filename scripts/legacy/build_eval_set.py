#!/usr/bin/env python3
"""Combine hand-written / exported test sets into one eval set for run_prompt_eval.py.

Default: q016-q065 = nirali_questions (q016-q030) + nirali_questions_31_50 (q031-q050)
+ shahriar_questions (q051-q065). Expected verdicts come from the matching answers
files (clingo output); other_bag is computed with clingo. Every expected verdict is
re-checked against clingo on the current KB. MCS fixes are off by default (parked);
--with-fixes adds them back.

Usage: uv run python scripts/build_eval_set.py [--out test/prompt_eval/q016_q065.json] [--with-fixes]
"""
import argparse, json, sys
from pathlib import Path

sys.argv, _cli = sys.argv[:1], sys.argv[1:]   # mcs_search reads sys.argv at import
sys.path.insert(0, str(Path(__file__).parent))
import mcs_search as m
from robo_tsa.query import query as q

m.MOVES_ONLY = True
SETS = [("nirali_questions", "nirali_answers"),
        ("nirali_questions_31_50", "nirali_answers_31_50"),
        ("shahriar_questions", "shahriar_answers")]


def other_bag(scn, item_id):
    s = {"passenger": scn.get("passenger", {}),
         "items": [dict(it, bag=m.OTHER[it["bag"]]) for it in scn["items"] if it["id"] == item_id]}
    r = m.all_allowed(s)[1][0]
    return {"item": item_id, "bag": r["bag"], "verdict": r["verdict"],
            "violated": [v["rule"] for v in r["violated"]]}


def fmt_fix(fix):
    return [f"move({c[1]},{c[2]})" if c[0] == "bag" else f"leave({c[1]})" for c in fix]


def main(a):
    out = []
    for qf, af in SETS:
        answers = {x["id"]: x for x in json.load(open(f"test/{af}.json"))["questions"]}
        for x in json.load(open(f"test/{qf}.json"))["questions"]:
            scn = x["scenario"]
            stored = [(r["item"], r["bag"], r["verdict"]) for r in answers[x["id"]]["answer"]]
            _, recs = m.all_allowed(scn)
            now = [(r["item"], r["bag"], r["verdict"]) for r in recs]
            if now != stored:
                raise SystemExit(f"{x['id']}: answers file {stored} != clingo {now}")
            verdicts = [{"item": r["item"], "bag": r["bag"], "verdict": r["verdict"],
                         "violated": [v["rule"] for v in r["violated"]]} for r in recs]
            bad = [r["item"] for r in recs if r["verdict"] != "allowed"]
            expected = {"verdicts": verdicts, "other_bag": [other_bag(scn, i) for i in bad]}
            if a.with_fixes:
                fixes = [fmt_fix(f) for f in m.mcs(scn)] if bad else []
                expected["fixes"] = sorted(fixes, key=lambda f: (sum(s.startswith("leave") for s in f), f))
            lp, _ = q.scenario_to_lp(scn, m.SCHEMA)
            out.append({"id": x["id"], "n_items": len(scn["items"]), "source": qf,
                        "question": x["question_nl"],
                        "input_lp": "\n".join(l for l in lp.splitlines() if not l.startswith("%")),
                        "scenario": scn, "expected": expected})
            print(f"  {x['id']}  {len(scn['items'])} items  {len(bad)} not allowed", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"sets": [s for s, _ in SETS], "instances": out}, indent=1), encoding="utf-8")
    print(f"Wrote {len(out)} instances -> {a.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="test/prompt_eval/q016_q065.json")
    p.add_argument("--with-fixes", action="store_true", help="also compute MCS move/leave fixes (parked)")
    main(p.parse_args(_cli))
