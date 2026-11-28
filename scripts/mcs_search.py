"""Brute-force MCS search for a scenario, checked with clingo (experimental).

Usage: uv run python scripts/mcs_search.py scenario.json [tmp_dir] [--moves-only]

Soft (changeable): each item's bag, item attribute values (incl. unknown -> known),
and whether the item is brought at all. Hard: the KB rules. Goal: every brought
item is `allowed` in its bag. An MCS is a subset-minimal set of changes reaching the goal.
--moves-only: only "move to the other bag" and "leave at home" (what a passenger can act on).
"""
import copy, itertools, json, sys
from pathlib import Path
from robo_tsa.query import query as q

ROOT = Path(".")
SCHEMA = json.load(open(ROOT / "input/tsa_attributes.json"))
RULES = json.load(open(ROOT / "input/rules.json"))["rules"]
DEFS = SCHEMA["definitions"]
ASP = [ROOT / "input/asp/encoding.lp", ROOT / "input/asp/rules.lp"]
_POS = [a for a in sys.argv[1:] if not a.startswith("--")]
MOVES_ONLY = "--moves-only" in sys.argv
TMP = Path(_POS[1] if len(_POS) > 1 else "artifacts") / "mcs_tmp.lp"
OTHER = {"carry_on": "checked", "checked": "carry_on"}


def leaves(cond):
    """Attribute leaves of a rule condition (expanding refs with a formal body)."""
    if "ref" in cond:
        f = DEFS.get(cond["ref"], {}).get("formal")
        return leaves(f) if f else []
    if "any" in cond or "all" in cond:
        return [l for c in cond.get("any") or cond.get("all") for l in leaves(c)]
    return [cond] if "attr" in cond else []


def safe_value(leaf):
    """A value that makes this (violation) leaf false."""
    op, v = leaf["op"], leaf["value"]
    if isinstance(v, bool):
        return (not v) if op in ("=", "==") else v
    if not isinstance(v, (int, float)):
        return None
    val = {">": v, ">=": round(v - 0.1, 3), "<": v, "<=": v + 1}.get(op)
    if val is None:
        return None
    return {"value": val, "unit": leaf["unit"]} if leaf.get("unit") else val


def candidates(scn):
    out = []
    for it in scn["items"]:
        i = it["id"]
        out.append(("bag", i, OTHER[it["bag"]]))
        out.append(("leave", i, None))
        if MOVES_ONLY:
            continue
        seen = set()
        for r in RULES:
            if it["type"] not in r["items"]:
                continue
            for c in r["conditions"]:
                for lf in leaves(c):
                    a = lf["attr"]
                    sv = safe_value(lf)
                    if sv is None or (a, json.dumps(sv)) in seen:
                        continue
                    seen.add((a, json.dumps(sv)))
                    kind = "passenger" if a == "quart_bag_count" else "attr"
                    out.append((kind, i, (a, sv)))
    return out


def apply(scn, changes):
    s = copy.deepcopy(scn)
    by_id = {it["id"]: it for it in s["items"]}
    for kind, i, x in changes:
        if kind == "bag":
            by_id[i]["bag"] = x
        elif kind == "attr":
            by_id[i].setdefault("attrs", {})[x[0]] = x[1]
        elif kind == "passenger":
            s.setdefault("passenger", {})[x[0]] = x[1]
        elif kind == "leave":
            by_id[i]["_leave"] = True
    s["items"] = [it for it in s["items"] if not it.pop("_leave", False)]
    return s


def all_allowed(scn):
    if not scn["items"]:
        return True, []
    lp, _ = q.scenario_to_lp(scn, SCHEMA)
    TMP.write_text(lp)
    recs = q.report(q.solve(ASP + [TMP]), {r["id"]: r for r in RULES}, scn, defs=DEFS)
    return all(r["verdict"] == "allowed" for r in recs), recs


def mcs(scn, max_size=6):
    cands = candidates(scn)
    found = []                                    # index sets of MCSs
    for k in range(1, max_size + 1):
        for idx in itertools.combinations(range(len(cands)), k):
            if any(f <= set(idx) for f in found):
                continue                          # superset of a known MCS: not minimal
            combo = [cands[j] for j in idx]
            left = {c[1] for c in combo if c[0] == "leave"}
            if any(c[0] != "leave" and c[1] in left for c in combo):
                continue                          # changing an item you leave at home is pointless
            ok, _ = all_allowed(apply(scn, combo))
            if ok:
                found.append(set(idx))
    return [[cands[j] for j in sorted(f)] for f in found]


if __name__ == "__main__":
    scn = json.loads(Path(sys.argv[1]).read_text())
    ok, recs = all_allowed(scn)
    print("before:", [(r["item"], r["bag"], r["verdict"]) for r in recs])
    for m in mcs(scn):
        print("MCS:", json.dumps(m))
