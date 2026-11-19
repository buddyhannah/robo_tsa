#!/usr/bin/env python3
"""Build a small synthetic set for the baseline (LLM-as-officer) prompt.

Each instance: a plain-English traveler question (the LLM's input, written from
templates, no LLM involved), the same scenario as ASP facts and JSON, and the
symbolic ground truth: verdict and violations per item, other_bag for each forbidden
item, and every minimal move/leave fix (MCS). Only fully decided instances are kept
(no undetermined verdict in the item's own bag).

Usage: uv run python scripts/make_prompt_eval.py [--sizes 3,4,5] [--per-size 5] [--seed 0]
"""
import argparse, copy, json, random, sys
from pathlib import Path

sys.argv, _cli = sys.argv[:1], sys.argv[1:]   # mcs_search reads sys.argv at import
sys.path.insert(0, str(Path(__file__).parent))
import mcs_search as m
from robo_tsa.query import query as q

m.MOVES_ONLY = True   # fixes are what a passenger can do: move to the other bag, or leave at home

OUT = Path("test/prompt_eval/synthetic_15.json")

# (item type, short id, attribute options); each option is one possible attrs dict
POOL = [
    ("cell_phones",         "phone",      [{}]),
    ("laptops",             "laptop",     [{}]),
    ("power_banks",         "power_bank", [{}]),
    ("knives",              "knife",      [{}]),
    ("lighters_torch",      "torch_lighter", [{}]),
    ("sparklers",           "sparklers",  [{}]),
    ("scissors",            "scissors",   [{"length": {"value": v, "unit": "inches"}} for v in (2.5, 3.5, 4.5, 6)]),
    ("shampoo",             "shampoo",    [{"container_volume": {"value": v, "unit": u}, "in_quart_bag": b}
                                           for v, u in ((50, "ml"), (3, "oz"), (150, "ml"), (8, "oz")) for b in (True, False)]),
    ("toothpaste",          "toothpaste", [{"container_volume": {"value": v, "unit": u}, "in_quart_bag": b}
                                           for v, u in ((2, "oz"), (6, "oz")) for b in (True, False)]),
    ("sunscreen",           "sunscreen",  [{"container_volume": {"value": v, "unit": "ml"}, "in_quart_bag": True} for v in (90, 200)]),
    ("alcoholic_beverages", "wine",       [{"abv": {"value": 13, "unit": "percent"}, "net_volume": {"value": 0.75, "unit": "liters"},
                                            "container_volume": {"value": 750, "unit": "ml"}, "in_quart_bag": False,
                                            "retail_packaging": True}]),
    ("alcoholic_beverages", "rum",        [{"abv": {"value": 75.5, "unit": "percent"}, "net_volume": {"value": 1, "unit": "liters"},
                                            "container_volume": {"value": 1000, "unit": "ml"}, "in_quart_bag": False,
                                            "retail_packaging": True}]),
]
BAGS = ("carry_on", "checked")


def draw(rng, n):
    picks = rng.sample(POOL, n)
    items = []
    for t, short, opts in picks:
        items.append({"id": f"{short}_1", "type": t, "bag": rng.choice(BAGS),
                      "attrs": copy.deepcopy(rng.choice(opts))})
    return {"passenger": {"quart_bag_count": 1}, "items": items}


def _amount(q):
    v = q["value"]
    v = int(v) if float(v).is_integer() else v
    return {"ml": f"{v} ml", "oz": f"{v} oz", "liters": f"{v}-liter",
            "inches": f"{v}-inch", "percent": f"{v}%"}[q["unit"]]


def _quart(a):
    return "in my quart-sized liquids bag" if a.get("in_quart_bag") else "not in a quart-sized bag"


def phrase(it):
    """One item as a traveler would say it; every fact the rules use is stated."""
    t, a = it["type"], it["attrs"]
    if t == "cell_phones":    return "my phone"
    if t == "laptops":        return "my laptop"
    if t == "power_banks":    return "a power bank"
    if t == "knives":         return "a kitchen knife"
    if t == "lighters_torch": return "a torch lighter"
    if t == "sparklers":      return "a pack of sparklers"
    if t == "scissors":       return f"a pair of scissors with {_amount(a['length'])} blades"
    if t == "shampoo":        return f"a {_amount(a['container_volume'])} bottle of shampoo, {_quart(a)}"
    if t == "toothpaste":     return f"a {_amount(a['container_volume'])} tube of toothpaste, {_quart(a)}"
    if t == "sunscreen":      return f"a {_amount(a['container_volume'])} bottle of sunscreen, {_quart(a)}"
    if t == "alcoholic_beverages":
        drink = "151-proof rum" if a["abv"]["value"] > 70 else "wine"
        return (f"a {_amount(a['container_volume'])} bottle of {drink} ({_amount(a['abv'])} alcohol), "
                f"still sealed in its retail packaging, {_quart(a)}")
    raise KeyError(t)


def _join(parts):
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


OPENINGS = ["I'm flying out tomorrow.", "Quick question before my flight.",
            "I'm packing for a domestic trip.", "I'm checking my bags for a flight next week."]
CLOSINGS = ["Can I bring all of this?", "Is all of that allowed?",
            "Will any of this be a problem at security?", "Which of these can I take?"]


def question(scn, rng):
    by_bag = {b: [phrase(it) for it in scn["items"] if it["bag"] == b] for b in BAGS}
    parts = [rng.choice(OPENINGS)]
    if by_bag["carry_on"]:
        parts.append(f"In my carry-on I have {_join(by_bag['carry_on'])}.")
    if by_bag["checked"]:
        parts.append(f"In my checked suitcase I have {_join(by_bag['checked'])}.")
    if any("in_quart_bag" in it["attrs"] for it in scn["items"]):
        parts.append("I'm only bringing one quart-sized liquids bag.")
    parts.append(rng.choice(CLOSINGS))
    return " ".join(parts)


def other_bag(scn, item_id):
    s = copy.deepcopy(scn)
    s["items"] = [dict(it, bag=m.OTHER[it["bag"]]) for it in s["items"] if it["id"] == item_id]
    r = m.all_allowed(s)[1][0]
    return {"item": item_id, "bag": r["bag"], "verdict": r["verdict"],
            "violated": [v["rule"] for v in r["violated"]]}


def fmt_fix(fix):
    return [f"move({c[1]},{c[2]})" if c[0] == "bag" else f"leave({c[1]})" for c in fix]


def solve_instance(scn):
    _, recs = m.all_allowed(scn)
    if any(r["verdict"] == "undetermined" for r in recs):
        return None
    verdicts = [{"item": r["item"], "bag": r["bag"], "verdict": r["verdict"],
                 "violated": [v["rule"] for v in r["violated"]]} for r in recs]
    forbidden = [r["item"] for r in recs if r["verdict"] == "forbidden"]
    fixes = [fmt_fix(f) for f in m.mcs(scn)] if forbidden else []
    fixes.sort(key=lambda f: (sum(a.startswith("leave") for a in f), f))   # moves first, as the prompt asks
    return {"verdicts": verdicts,
            "other_bag": [other_bag(scn, i) for i in forbidden],
            "fixes": fixes}


def main(a):
    rng = random.Random(a.seed)
    sizes = [int(s) for s in a.sizes.split(",")]
    out, n_id = [], 0
    for n in sizes:
        made, tries = 0, 0
        while made < a.per_size:
            tries += 1
            scn = draw(rng, n)
            truth = solve_instance(scn)
            if truth is None:
                continue
            n_id += 1
            lp, _ = q.scenario_to_lp(scn, m.SCHEMA)
            out.append({"id": f"s{n_id:03d}", "n_items": n,
                        "question": question(scn, rng),
                        "input_lp": "\n".join(l for l in lp.splitlines() if not l.startswith("%")),
                        "scenario": scn, "expected": truth})
            made += 1
            print(f"  {out[-1]['id']}  {n} items  "
                  + ", ".join(f"{v['item']}:{v['verdict'][0]}" for v in truth["verdicts"])
                  + f"  | {len(truth['fixes'])} fix(es)")
        print(f"[{n} items] {made} kept from {tries} draws")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"seed": a.seed, "instances": out}, indent=1), encoding="utf-8")
    print(f"Wrote {len(out)} instances -> {OUT}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", default="3,4,5")
    p.add_argument("--per-size", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args(_cli))
