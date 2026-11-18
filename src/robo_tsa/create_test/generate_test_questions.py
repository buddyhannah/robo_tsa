#!/usr/bin/env python3
"""
Build test_questions.json: ASP-ready scenarios derived ONLY from the source data
(sentences.json, tsa_all.json, tsa_attributes.json). It never reads the extracted rules.

How a question is made
  1. Slots: every schema attribute gets one question (shuffled, seeded); extra slots
     go to attributes that have numeric thresholds.
  2. Item: chosen among items whose name/sentences match the attribute's `applies_to`.
  3. Thresholds: numbers with units are mined from the item's own sentences.
  4. Kind: complete / edge / missing.
  5. Orthogonal tags: bag_mode (carry_on | checked | both), distractor (none | items | attrs).

Same seed + same inputs => identical file.

Defaults for all paths come from robo_tsa.utils.config; override on the CLI.
"""
import argparse, json, math, random, re
from collections import defaultdict
from pathlib import Path

from robo_tsa.utils.config import (
    SENTENCES_FILE, TSA_ITEMS_FILE, ATTRIBUTES_FILE, TEST_QUESTIONS_FILE,
    BAGS,
)

PASSENGER_LEVEL = {"quart_bag_count"}   # attrs that describe the passenger, not an item

NUM_WORDS = {"one": 1, "single": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
UNIT_WORDS = [("percent", r"%|percent"), ("oz", r"fl\.? ?oz\.?|ounces?|oz\b"),
              ("ml", r"milliliters?|millilitres?|ml\b"), ("liters", r"liters?|litres?"),
              ("kg", r"kilograms?|kg\b"), ("lb", r"pounds?|lbs?\b"),
              ("inches", r"inch(?:es)?\b|in\."), ("Wh", r"watt[- ]?hours?|wh\b"),
              ("grams", r"grams?"), ("volts", r"volts?")]
COUNT_RE = re.compile(r"\b(?:no more than|up to|maximum of|limited to|at most|only|limit of)\s+"
                      r"(one|single|two|three|four|five|six|\d+)\b", re.I)
AGG_RE = re.compile(r"per (?:passenger|person)|in total|combined|total of|aggregate", re.I)
EXACT_SWAP = {("liters", "ml"): 1000, ("ml", "liters"): 0.001}
TYPICAL = {"ml": (50, 500), "liters": (0.1, 2), "oz": (1, 16), "kg": (0.1, 5), "lb": (1, 10),
           "inches": (1, 10), "percent": (1, 60), "Wh": (10, 90), "grams": (0.5, 1.5),
           "volts": (6, 12), "count": (1, 2)}


# ═══════════════════════════════════════════════════════════════════════
# SOURCE DATA
# ═══════════════════════════════════════════════════════════════════════
def toks(s):
    return {t[:5] for t in re.findall(r"[a-z]{4,}", s.lower().replace("_", " "))}


def load(a):
    sd = json.load(open(a.sentences, encoding="utf-8"))
    names, sents = sd["items"], sd["sentences"]
    rows = {r["item"].strip().casefold(): r for r in json.load(open(a.tsa_all, encoding="utf-8"))}
    schema_data = json.load(open(a.attributes, encoding="utf-8"))
    schema = schema_data["attributes"]
    definitions = schema_data.get("definitions", {})
    tsa = {i: rows.get(n.strip().casefold()) for i, n in names.items()}
    own = defaultdict(list)                       # item -> its own (non-generic) sentences
    for s in sents:
        if s["count"] <= a.max_shared:
            for i in s["items"]:
                own[i].append(s)
    clean = sorted(i for i, r in tsa.items() if r and not r.get("notes")
                   and r["carry_on"].strip().lower() == "yes" and r["checked"].strip().lower() == "yes")
    return names, schema, definitions, tsa, own, clean


def load_implied(definitions):
    """item_type -> {attr: value} — from every definition with `implies` + `items`."""
    implied = defaultdict(dict)
    for d in definitions.values():
        if "implies" not in d or "items" not in d:
            continue
        a, v = d["implies"]["attr"], d["implies"]["value"]
        for it in d["items"]:
            implied[it][a] = v
    return implied


def relevance(schema, item, own):
    """attr -> score of how well `applies_to` matches the item id / its sentences."""
    it = toks(item)
    st = set().union(*[toks(s["text"]) for s in own[item]]) if own[item] else set()
    out = {}
    for attr, spec in schema.items():
        best = 0
        for ap in spec["applies_to"]:
            et = toks(ap)
            score = 10 if ap == item else 3 if (et & it or (et and et <= it | st)) else 1 if et & st else 0
            best = max(best, score)
        if best:
            out[attr] = best
    return out


def mine_thresholds(schema, item, own, rel, min_rel):
    """attr -> [{'value','unit','sent','agg'}] from numbers in the item's own sentences."""
    out = defaultdict(list)
    for s in own[item]:
        agg = bool(AGG_RE.search(s["text"]))
        found = []
        for unit, pat in UNIT_WORDS:
            for m in re.finditer(rf"(\d+(?:\.\d+)?)\s*(?:{pat})(?!\w)", s["text"], re.I):
                found.append((float(m.group(1)), unit))
        for m in COUNT_RE.finditer(s["text"]):
            w = m.group(1).lower()
            found.append((float(NUM_WORDS.get(w, w if w.isdigit() else 0)), "count"))
        for v, u in found:
            for attr, spec in schema.items():
                if rel.get(attr, 0) < min_rel or attr in PASSENGER_LEVEL or spec["type"] not in ("number", "integer"):
                    continue
                if u in spec["unit"] or any((u, x) in EXACT_SWAP for x in spec["unit"]):
                    t = {"value": v, "unit": u, "sent": s["id"], "agg": agg}
                    if t not in out[attr] and v > 0:
                        out[attr].append(t)
    return out


# ═══════════════════════════════════════════════════════════════════════
# VALUES
# ═══════════════════════════════════════════════════════════════════════
def _natural_step(t: float) -> float:
    """Step one digit below the threshold's leading digit: 300->10, 3.4->0.1, 0.5->0.01."""
    if t <= 0:
        return 1.0
    return max(10.0 ** (math.floor(math.log10(t)) - 1), 0.001)


def edge_value(t, spec, side, step):
    """A value just below / at / just above t.

    The user's `step` is honoured as an upper bound, but never smaller than the
    threshold's own precision — so "just below 3.4 oz" is 3.3 oz, not 3.366 oz.
    """
    if spec["type"] == "integer":
        d = 1
    else:
        d = max(t * step, _natural_step(t))
    v = round({"below": t - d, "at": t, "above": t + d}[side], 3)
    return int(v) if spec["type"] == "integer" else v


def express(spec, v, unit, rng, p_swap, is_edge=False):
    """Express a numeric (value, unit) as a scenario attribute value.

    Edge values keep their mined unit — that is what the source sentence wrote,
    and swapping them produces odd shapes like "0.29 liters".  Non-edge values
    may swap liters<->ml, but only if the converted number itself lands in the
    new unit's typical range.
    """
    units = spec["unit"]
    if unit not in units:
        # Lossless conversion (liters<->ml) if possible, else the canonical unit.
        cands = [x for x in units if (unit, x) in EXACT_SWAP]
        if cands:
            x = cands[0]
            v, unit = round(v * EXACT_SWAP[(unit, x)], 3), x
        else:
            unit = units[0]
    elif not is_edge and len(units) > 1 and rng.random() < p_swap:
        for x in units:
            if x != unit and (unit, x) in EXACT_SWAP:
                new_v = v * EXACT_SWAP[(unit, x)]
                lo, hi = TYPICAL.get(x, (0, float("inf")))
                if lo <= new_v <= hi:
                    v, unit = round(new_v, 3), x
                    break
    v = int(v) if float(v).is_integer() else v
    fmts = ["dict", "str"] + (["bare"] if unit == units[0] else [])
    f = rng.choice(fmts)
    return v if f == "bare" else {"value": v, "unit": unit} if f == "dict" else f"{v} {unit}"


def typical(spec, rng):
    unit = rng.choice(spec["unit"])
    lo, hi = TYPICAL.get(unit, (1, 5))
    v = round(rng.uniform(lo, hi), 1)
    return int(round(v)) if spec["type"] == "integer" else v, unit


def plain_value(attr, spec, thr, rng):
    """A non-edge value: clearly under/over a known threshold, else typical/random."""
    if spec["type"] == "boolean":
        return rng.random() < 0.5
    if spec["type"] == "enum":
        return rng.choice(spec["values"])
    if thr.get(attr):
        t = rng.choice(thr[attr])
        v = round(t["value"] * rng.choice([0.5, 1.5]), 3)
        return (max(1, round(v)) if spec["type"] == "integer" else v), t["unit"]
    return typical(spec, rng)


# ═══════════════════════════════════════════════════════════════════════
# QUESTION BUILDER
# ═══════════════════════════════════════════════════════════════════════
def build(qid, focus, kind, bag_mode, distractor, ctx, rng, a):
    names, schema, implied, tsa, own, clean, rel, thr, used = ctx

    # --- item
    cands = [i for i in sorted(names) if own[i] and rel[i].get(focus, 0) >= a.min_rel
             and (kind != "edge" or thr[i].get(focus))]
    if not cands:
        return None
    cands.sort(key=lambda i: (-rel[i][focus], used[i], i))
    item = rng.choice(cands[:5])
    used[item] += 1
    spec = schema[focus]
    imp = implied.get(item, {})  # attrs the schema will supply automatically

    # Can't test an edge on an implied value: the scenario never sets it.
    if kind == "edge" and focus in imp:
        kind = "complete"

    tags = {"focus_attr": focus, "bag_mode": bag_mode, "distractor": distractor}
    if imp:
        tags["implied_attrs"] = sorted(imp)

    # --- attribute set: focus + most relevant others (passenger-level handled separately)
    others = sorted((x for x in rel[item] if x != focus and x not in PASSENGER_LEVEL
                     and rel[item][x] >= a.min_rel), key=lambda x: (-rel[item][x], x))
    attrs_used = ([focus] if focus not in PASSENGER_LEVEL else []) + others[:a.max_attrs - 1]
    vals, split = {}, None
    for x in attrs_used:
        sx = schema[x]
        if kind == "edge" and thr[item].get(x) and (x == focus or rng.random() < 0.7):
            t = rng.choice(thr[item][x])
            side = rng.choice(["below", "at", "above"])
            vals[x] = (edge_value(t["value"], sx, side, a.edge_step), t["unit"])
            tags.setdefault("edges", []).append({"attr": x, "threshold": t["value"], "unit": t["unit"],
                                                 "side": side, "sentence": t["sent"]})
            if x == focus and t["agg"] and not (sx["type"] == "integer" and vals[x][0] < 2):
                split = x
        else:
            vals[x] = plain_value(x, sx, thr[item], rng)

    # --- implied attributes: remove them from `vals`. The schema's `implies`
    for x in list(vals):
        if x in imp:
            vals.pop(x)

    if kind == "missing":
        pool = [x for x in attrs_used if x not in imp]
        if not pool:
            kind = "complete"               # nothing left to omit
        else:
            k = min(len(pool), rng.choice([1, 2]))
            omit = {focus} if focus in pool and rng.random() < 0.5 else set()
            while len(omit) < k:
                omit.add(rng.choice(pool))
            omit = sorted(omit)
            for x in omit:
                vals.pop(x, None)
            tags["omitted_attrs"] = omit

    if distractor == "attrs":
        irr = sorted(x for x in schema
                     if x not in rel[item] and x not in PASSENGER_LEVEL and x not in imp)
        extra = rng.sample(irr, min(3, len(irr)))
        for x in extra:
            vals[x] = plain_value(x, schema[x], {}, rng)
        tags["distractor_attrs"] = sorted(extra)

    edge_attrs = {e["attr"] for e in tags.get("edges", [])}

    def attrs_for(override=None):
        out = {}
        for x, v in {**vals, **(override or {})}.items():
            if isinstance(v, tuple):
                out[x] = express(schema[x], v[0], v[1], rng, a.unit_swap,
                                 is_edge=x in edge_attrs)
            else:
                out[x] = v
        return out

    # --- placement: instances per bag
    n = [0]

    def inst(bag, attrs):
        n[0] += 1
        return {"id": f"{item}_{n[0]}", "type": item, "bag": bag, "attrs": attrs}

    if split:
        v, u = vals[split]
        va = round(v * 0.6, 3) if schema[split]["type"] != "integer" else max(1, round(v * 0.6))
        vb = round(v - va, 3) if schema[split]["type"] != "integer" else v - va
        bags = BAGS if bag_mode == "both" else (bag_mode, bag_mode)
        items = [inst(bags[0], attrs_for({split: (va, u)})),
                 inst(bags[1], attrs_for({split: (vb, u)}))]
        tags["aggregate_split"] = split
    elif bag_mode == "both":
        items = [inst("carry_on", attrs_for()), inst("checked", attrs_for())]
    else:
        items = [inst(bag_mode, attrs_for())]

    # --- passenger-level attributes
    passenger = {}
    if ("quart_bag_count" in schema
            and (focus == "quart_bag_count" or "in_quart_bag" in rel[item])
            and any(i["bag"] == "carry_on" for i in items)
            and "quart_bag_count" not in tags.get("omitted_attrs", [])
            and "quart_bag_count" not in imp):
        passenger["quart_bag_count"] = rng.choice([0, 1, 2] if focus == "quart_bag_count" else [1, 1, 1, 2])

    # --- distractor items
    if distractor == "items":
        pool = [c for c in clean if c != item]
        picks = rng.sample(pool, min(a.n_distractors, len(pool)))
        for p in picks:
            items.append({"id": f"{p}_d", "type": p, "bag": rng.choice(BAGS), "attrs": {}})
        tags["distractor_items"] = sorted(picks)

    srcs = sorted({s["id"] for s in own[item]})
    sent_text = {s["id"]: s["text"] for s in own[item]}
    cut = a.text_chars
    return {
        "id": qid, "kind": kind, "tags": tags,
        "source": {"item": item, "item_name": names[item],
                   "sentences": [{"id": i, "text": sent_text[i][:cut] + ("…" if cut and len(sent_text[i]) > cut else "")}
                                 for i in srcs],
                   "tsa_all": {k: tsa[item].get(k) for k in ("item", "carry_on", "checked")} if tsa[item] else None},
        "scenario": {**({"passenger": passenger} if passenger else {}), "items": items},
        "question_nl": "", "answer": "", "notes": "",
    }


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════
def main(a):
    rng = random.Random(a.seed)
    names, schema, definitions, tsa, own, clean = load(a)
    implied = load_implied(definitions)
    rel = {i: relevance(schema, i, own) for i in sorted(names)}
    thr = {i: mine_thresholds(schema, i, own, rel[i], a.min_rel) for i in sorted(names)}
    ctx = (names, schema, implied, tsa, own, clean, rel, thr, defaultdict(int))

    covered = [x for x in sorted(schema) if any(own[i] and rel[i].get(x, 0) >= a.min_rel for i in names)]
    edgeable = [x for x in covered if any(thr[i].get(x) for i in names)]
    rng.shuffle(covered)
    rng.shuffle(edgeable)
    slots = [(x, None) for x in covered[:a.n]]
    while len(slots) < a.n and edgeable:
        slots.append((edgeable[(len(slots) - len(covered)) % len(edgeable)], "edge"))
    kinds, weights = zip(*a.mix.items())
    bag_modes = ["carry_on", "checked", "both"]
    d_idx = set(rng.sample(range(len(slots)), round(a.distractor_frac * len(slots))))

    out, d_count = [], 0
    for k, (focus, forced) in enumerate(slots):
        ok = [(k_, w) for k_, w in zip(kinds, weights) if k_ != "edge" or focus in edgeable]
        kind = forced or rng.choices([k_ for k_, _ in ok], [w for _, w in ok])[0]
        distractor = "none"
        if k in d_idx:
            distractor, d_count = ("items", "attrs")[d_count % 2], d_count + 1
        q = build(f"q{len(out) + 1:03d}", focus, kind, bag_modes[k % 3], distractor, ctx, rng, a)
        if q is None and kind == "edge":            # no thresholded item: fall back
            q = build(f"q{len(out) + 1:03d}", focus, "complete", bag_modes[k % 3], distractor, ctx, rng, a)
        if q:
            out.append(q)
    miss = sorted(set(schema) - {q["tags"]["focus_attr"] for q in out})
    meta = {"params": {k: v for k, v in vars(a).items() if k not in ("sentences", "tsa_all", "attributes", "out")},
            "n_questions": len(out), "uncovered_attributes": miss,
            "by_kind": {k: sum(q["kind"] == k for q in out) for k in kinds},
            "by_bag_mode": {b: sum(q["tags"]["bag_mode"] == b for q in out) for b in bag_modes},
            "by_distractor": {d: sum(q["tags"]["distractor"] == d for q in out) for d in ("none", "items", "attrs")}}
    Path(a.out).write_text(json.dumps({"meta": meta, "questions": out}, indent=2, ensure_ascii=False))
    print(json.dumps(meta, indent=1))


def parse_mix(s):
    d = dict(p.split("=") for p in s.split(","))
    return {k: float(v) for k, v in d.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sentences",  default=str(SENTENCES_FILE))
    p.add_argument("--tsa-all",    default=str(TSA_ITEMS_FILE))
    p.add_argument("--attributes", default=str(ATTRIBUTES_FILE))
    p.add_argument("--out",        default=str(TEST_QUESTIONS_FILE))
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mix", type=parse_mix, default="complete=0.35,edge=0.35,missing=0.3",
                   help="kind weights, e.g. complete=0.4,edge=0.3,missing=0.3")
    p.add_argument("--distractor-frac", type=float, default=0.3,
                   help="share of questions with distractors")
    p.add_argument("--n-distractors", type=int, default=15,
                   help="always-allowed items per 'items' distractor")
    p.add_argument("--edge-step", type=float, default=0.01,
                   help="relative step for just-below/above; floored at the "
                        "threshold's natural digit scale (3.4 oz -> 3.3/3.5, "
                        "not 3.366 oz)")
    p.add_argument("--unit-swap", type=float, default=0.3,
                   help="chance to restate liters<->ml (non-edge values only, "
                        "and only when the converted number is natural)")
    p.add_argument("--max-attrs", type=int, default=5,
                   help="attributes per item (focus + relevant)")
    p.add_argument("--min-rel", type=int, default=3,
                   help="min applies_to match score (10 exact, 3 token)")
    p.add_argument("--max-shared", type=int, default=8,
                   help="ignore sentences shared by more items")
    p.add_argument("--text-chars", type=int, default=600,
                   help="truncate source sentence text (0 = full)")
    a = p.parse_args()
    if isinstance(a.mix, str):
        a.mix = parse_mix(a.mix)
    main(a)