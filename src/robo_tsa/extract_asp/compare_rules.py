#!/usr/bin/env python3
"""
Compare extracted TSA rulesets against a golden ruleset by logic
"""
import argparse, itertools, json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path

F, U, A = "forbidden", "undetermined", "allowed"
OTHER = "__other__"
COUNT_ATTRS = {"quantity"}

# ═══════════════════════ loading ═══════════════════════
FACT = re.compile(r'\s*([a-z_]\w*)\(((?:"(?:\\.|[^"\\])*"|\([^()]*\)|[^()"])*)\)\s*\.')
ARG = re.compile(r'"(?:\\.|[^"\\])*"|(?:[^,()"]|\([^()]*\))+')


def parse_lp(text, label):
    """Parse a facts-only rules.lp. Anything else is an error (never silently skip)."""
    facts = defaultdict(list)
    for n, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        pos = 0
        while pos < len(line) and not line[pos:].lstrip().startswith("%"):
            m = FACT.match(line, pos)
            if not m:
                sys.exit(f"{label}: line {n} is not a plain fact: {line!r}\n"
                         "Hand-written ASP rules (':-', choice rules, pooling) are not supported.")
            facts[m[1]].append(tuple(a.strip() for a in ARG.findall(m[2])))
            pos = m.end()
    return facts


def tok(s):
    """Parse an ASP token as int if numeric, else keep as string."""
    return int(s) if re.fullmatch(r"-?\d+", s) else s


class Ruleset:
    """In-memory view of one rules.lp: attributes, definitions, and forbidden cells."""

    def __init__(self, facts):
        g = lambda p: facts.get(p, [])

        # Attribute leaves: comparisons, set membership, and passenger-level flags
        self.lattr = {l: a for l, a in g("lattr")}
        self.lcmp = {l: (op, tok(v)) for l, op, v in g("lcmp")}
        self.lset = {l: op for l, op in g("lset")}
        self.lin = defaultdict(set)
        for l, v in g("lin"):
            self.lin[l].add(tok(v))

        # Definition trees (nall / nany / nnot / nleaf / nref)
        self.nkind = {n: k for k in ("all", "any") for (n,) in g("n" + k)}
        self.nchild, self.nleaf, self.nref, self.nnot = (defaultdict(list) for _ in range(4))
        for name, store in (("nchild", self.nchild), ("nleaf", self.nleaf),
                            ("nref", self.nref), ("nnot", self.nnot)):
            for n, x in g(name):
                store[n].append(x)
        self.refroot, self.refmember = defaultdict(list), defaultdict(set)
        for r, n in g("refroot"):
            self.refroot[r].append(n)
        for r, t in g("refmember"):
            self.refmember[r].add(t)

        # Implied attribute values and rule actions
        self.implied = {(t, a): tok(v) for t, a, v in g("implied")}
        self.action = {r: a for r, a in g("raction")}

        # Rule conditions, grouped per rule; a condition with no rc_* facts stays unknown
        ncond, conds = defaultdict(set), defaultdict(list)
        for r, k in g("ncond"):
            ncond[r].add(k)
        for r, k, l in g("rc_leaf"):
            conds[r, k].append(("leaf", l))
        for r, k, n, sign in g("rc_ref"):
            conds[r, k].append(("ref", n, sign))
        for r, k, l, agg, scope in g("rc_agg"):
            conds[r, k].append(("agg", l, agg, scope))
        self.conds = {r: [conds.get((r, k), []) for k in sorted(ncond[r], key=int)]
                      for r in self.action}

        # Index forbid rules by (item_type, bag) so cell lookup is cheap
        items = defaultdict(list)
        for r, t in g("ritem"):
            items[r].append(t)
        self.bans = defaultdict(list)
        for r, b in g("rbag"):
            if self.action[r] == "forbid":
                for t in items[r]:
                    self.bans[t, b].append(r)

    # ---- variables / leaves used by a cell ----
    def var(self, l, agg=None, scope=None):
        """Canonical variable name for a leaf (optionally under an aggregate scope)."""
        return self.lattr[l] if agg is None else f"{agg}({self.lattr[l]})@{scope}"

    def node_leaves(self, n, seen):
        """Yield (var_name, leaf_id) pairs reachable from definition node n."""
        if n in seen:
            return
        seen.add(n)
        for l in self.nleaf.get(n, []):
            yield self.var(l), l
        for c in self.nchild.get(n, []) + self.nnot.get(n, []):
            yield from self.node_leaves(c, seen)
        for r in self.nref.get(n, []):
            for root in self.refroot.get(r, []):
                yield from self.node_leaves(root, seen)

    def leaves(self, rules):
        """Yield (var_name, leaf_id) pairs for all leaves reachable from the given rules."""
        for r in rules:
            for alts in self.conds[r]:
                for c in alts:
                    if c[0] == "leaf":
                        yield self.var(c[1]), c[1]
                    elif c[0] == "agg":
                        yield self.var(c[1], c[2], c[3]), c[1]
                    else:
                        for root in self.refroot.get(c[1], []):
                            yield from self.node_leaves(root, set())

    # ---- three-valued evaluation: True / False / None ----
    def test(self, l, x):
        """Evaluate leaf comparison l against value x (None = unknown)."""
        if x is None:
            return None
        if l in self.lset:
            return (x in self.lin[l]) == (self.lset[l] == "in")
        if l not in self.lcmp:
            return None
        op, v = self.lcmp[l]
        if op == "eq": return x == v
        if op == "ne": return x != v
        # ASP total term order: ints < strings; ints numerically, strings lexically
        key = lambda y: (0, y, "") if isinstance(y, int) else (1, 0, y)
        a, b = key(x), key(v)
        return {"lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b}[op]

    def ref(self, name, t, s):
        """Return (true, false) for a definition ref."""
        true = any(self.node(n, t, s)[0] for n in self.refroot.get(name, []))
        false = any(self.node(n, t, s)[1] for n in self.refroot.get(name, []))
        if self.refmember.get(name):
            if t in self.refmember[name]: true = True
            elif not true: false = True
        return true, false

    def node(self, n, t, s):
        """Return (true, false) for a definition node."""
        true = false = False
        for l in self.nleaf.get(n, []):
            v = self.test(l, s.get(self.var(l)))
            true |= v is True; false |= v is False
        for r in self.nref.get(n, []):
            a, b = self.ref(r, t, s); true |= a; false |= b
        for c in self.nnot.get(n, []):
            a, b = self.node(c, t, s); true |= b; false |= a
        if n in self.nkind:
            kids = [self.node(c, t, s) for c in self.nchild.get(n, [])]
            if self.nkind[n] == "all":
                true |= all(k[0] for k in kids); false |= any(k[1] for k in kids)
            else:
                true |= any(k[0] for k in kids); false |= all(k[1] for k in kids)
        return true, false

    def rule_state(self, r, t, s):
        """Return True (fires), False (blocked), or None (open)."""
        every, blocked = True, False
        for alts in self.conds[r]:
            ct = cf = False
            for c in alts:
                if c[0] == "ref":
                    a, b = self.ref(c[1], t, s)
                    if c[2] == "neg": a, b = b, a
                else:
                    name = self.var(c[1]) if c[0] == "leaf" else self.var(c[1], c[2], c[3])
                    v = self.test(c[1], s.get(name))
                    a, b = v is True, v is False
                ct |= a; cf |= b
            every &= ct; blocked |= cf
        return True if every else False if blocked else None

    def verdict(self, rules, t, s):
        """Three-valued verdict for the given forbid rules on item type t."""
        out = A
        for r in rules:
            st = self.rule_state(r, t, s)
            if st is True: return F
            if st is None: out = U
        return out


def fmt_val(v):
    """Format a SCALE-multiplied integer for human-readable logging."""
    return f"{v / 1000:g}" if isinstance(v, int) else str(v)


# ═══════════════════════ domains ═══════════════════════
def snap_thresholds(sets, tol):
    """Merge near-identical thresholds (unit-conversion rounding) across all rulesets."""
    values = defaultdict(set)
    for rs in sets:
        for l, (_, v) in rs.lcmp.items():
            if isinstance(v, int):
                values[rs.lattr[l]].add(v)
    gold = {(sets[0].lattr[l], v) for l, (_, v) in sets[0].lcmp.items()}
    mapping, log = {}, []
    for a, vs in values.items():
        anchors = []
        for v in sorted(vs, key=lambda v: ((a, v) not in gold, v)):   # prefer gold values
            near = next((x for x in anchors if abs(v - x) <= tol * max(abs(x), 1)), None)
            if near is None:
                anchors.append(v)
            else:
                mapping[a, v] = near
                log.append(f"{a}: {fmt_val(v)} treated as {fmt_val(near)}")
    for rs in sets:
        for l, (op, v) in list(rs.lcmp.items()):
            if isinstance(v, int):
                rs.lcmp[l] = (op, mapping.get((rs.lattr[l], v), v))
    return log


def domains(sides, item):
    """One representative value per behaviourally distinct region of each variable."""
    used = defaultdict(list)
    for rs, leaves in sides:
        for var, l in leaves:
            used[var].append((rs, l))
    out = {}
    for var, tests in sorted(used.items()):
        vals = set()
        # Quantities are stored *1000; aggregations of them should use 1000-step grids
        whole = var in COUNT_ATTRS or var.startswith("count(") or any(
            var.startswith(f"{g}({a})@") for g in ("sum", "max") for a in COUNT_ATTRS)
        step = 1000 if whole else 1
        for rs, l in tests:
            if l in rs.lset:
                vals |= rs.lin[l] | {OTHER}
            elif l in rs.lcmp:
                _, v = rs.lcmp[l]
                if isinstance(v, int):
                    near = (v - v % step, v - v % step + step, v - v % step - step)
                    vals |= {0, *(x for x in near if x >= 0)}
                elif v in ("true", "false"):
                    vals |= {"true", "false"}
                else:
                    vals |= {v, OTHER}
        if whole:
            vals = {x for x in vals if not isinstance(x, int) or x >= 1000}
        # Collapse values that produce identical truth vectors on every involved leaf
        reps = {}
        for x in sorted(vals, key=lambda x: (str(type(x)), x)):
            reps.setdefault(tuple(rs.test(l, x) for rs, l in tests), x)
        out[var] = list(reps.values()) or [OTHER]
    return out


def scenarios(dom, cap, seed):
    """Enumerate all combinations up to `cap`; sample if larger. None = attribute absent."""
    names = list(dom)
    choices = [dom[n] + [None] for n in names]
    size = 1
    for c in choices:
        size *= len(c)
    if size <= cap:
        return [dict(zip(names, p)) for p in itertools.product(*choices)], False
    rng = random.Random(seed)
    out = []
    for i in range(cap):
        # Alternate fully specified and partially specified samples
        pool = [c[:-1] for c in choices] if i % 2 == 0 else choices
        out.append({n: rng.choice(c) for n, c in zip(names, pool)})
    return out, True


def with_implied(rs, item, s):
    """Add implied attribute values for any attribute not explicitly given."""
    out = dict(s)
    for var, v in s.items():
        if v is None and (item, var) in rs.implied:
            out[var] = rs.implied[item, var]
    return out


# ═══════════════════════ comparison ═══════════════════════
def compare_cell(gold, cand, item, bag, scen):
    """Compare one (item, bag) cell across all scenarios. No explanations."""
    g_rules = gold.bans.get((item, bag), [])
    c_rules = cand.bans.get((item, bag), [])
    pairs = Counter()
    bad_strict, bad_unmet = {}, {}
    for s in scen:
        g = gold.verdict(g_rules, item, with_implied(gold, item, s))
        c = cand.verdict(c_rules, item, with_implied(cand, item, s))
        pairs[g, c] += 1
        if (g, c) == (A, F):         # candidate bans what gold allows -> strict rules
            cs = with_implied(cand, item, s)
            for r in c_rules:
                if cand.rule_state(r, item, cs) is True:
                    bad_strict[r] = True
        elif (g, c) == (F, A):       # gold bans, candidate allows -> unmet non-stub gold rules
            gs = with_implied(gold, item, s)
            for r in g_rules:
                if not r.startswith("tsa_") and gold.rule_state(r, item, gs) is True:
                    bad_unmet[r] = True
    lenient, strict = pairs[F, A] > 0, pairs[A, F] > 0
    if all(g == c for (g, c) in pairs): status = "equivalent"
    elif lenient and strict:            status = "contradiction_both"
    elif lenient:                       status = "contradiction_too_lenient"
    elif strict:                        status = "contradiction_too_strict"
    else:                               status = "differs_in_certainty"
    return {"status": status, "lenient": lenient, "strict_rules": bad_strict,
            "unmet_gold_rules": bad_unmet, "cand_rules": c_rules}


def stub_only(rs, cell):
    """True iff every rule banning this cell is a TSA stub."""
    return all(r.startswith("tsa_") for r in rs.bans.get(cell, []))


def attribute(rows, gold, cand):
    """Trace contradictions back to rules. Counts only; no example scenarios."""
    strict_rules, lenient_rules, unmet_rules = set(), set(), set()
    no_rule = 0
    for row in rows.values():
        strict_rules.update(row["strict_rules"])
        if row["lenient"]:
            if row["cand_rules"]:
                lenient_rules.update(row["cand_rules"])
            else:
                no_rule += 1
            unmet_rules.update(row["unmet_gold_rules"])
    # Stubs are TSA ground truth, not extraction logic: exclude from ratios
    non_stub = lambda ids: {r for r in ids if not r.startswith("tsa_")}
    allrules = {r for v in cand.bans.values() for r in v}
    gold_rules = {r for v in gold.bans.values() for r in v}
    return {
        "rules_total": len(non_stub(allrules)),
        "rules_implicated": len(non_stub(strict_rules | lenient_rules)),
        "contradictions_no_candidate_rule": no_rule,
        "gold_rules_total": len(non_stub(gold_rules)),
        "gold_rules_unmet": len(unmet_rules),
    }


def evaluate(gold, cands, cap, seed, include_stubs):
    """Score each candidate against gold; return per-candidate summaries."""
    gold_cells = {c for c, ids in gold.bans.items() if any(not r.startswith("tsa_") for r in ids)}
    summary = {}
    for name, cand in cands.items():
        every = [gold, cand]
        cells = sorted(set(gold.bans) | set(cand.bans))
        rows, n_stub = {}, 0
        scen_total = scen_sampled = 0
        for cell in cells:
            # Skip cells that are stub-only on both sides (would inflate agreement)
            if not include_stubs and all(
                stub_only(rs, cell) and bool(rs.bans.get(cell)) == bool(gold.bans.get(cell))
                for rs in every
            ):
                n_stub += 1
                continue
            item, bag = cell
            sides = [(rs, list(rs.leaves(rs.bans.get(cell, [])))) for rs in every]
            scen, sampled = scenarios(domains(sides, item), cap, seed)
            scen_total += len(scen)
            scen_sampled += sampled
            row = compare_cell(gold, cand, item, bag, scen)
            row["gold_cell"] = cell in gold_cells
            rows[cell] = row
        assert gold_cells <= set(rows), "every gold-restricted cell must be scored"

        g_rows = [r for r in rows.values() if r["gold_cell"]]
        o_rows = [r for r in rows.values() if not r["gold_cell"]]
        status_counts = Counter(r["status"] for r in rows.values())
        bad = lambda r: r["status"].startswith("contradiction")
        summary[name] = {
            "gold_cells": len(g_rows),
            "gold_cells_equivalent_rate": sum(r["status"] == "equivalent" for r in g_rows) / len(g_rows),
            "gold_cells_contradictions": sum(map(bad, g_rows)),
            "candidate_only_cells": len(o_rows),
            # Split candidate-only cells into the three statuses so they sum to the total
            "candidate_only_cells_equivalent": sum(r["status"] == "equivalent" for r in o_rows),
            "candidate_only_cells_certainty": sum(r["status"] == "differs_in_certainty" for r in o_rows),
            "candidate_only_cells_contradictions": sum(map(bad, o_rows)),
            "cells_with_contradiction": sum(v for k, v in status_counts.items()
                                            if k.startswith("contradiction")),
            "stub_cells_excluded": n_stub,
            "scenarios_total": scen_total,
            "cells_sampled": scen_sampled,
        }
        summary[name].update(attribute(rows, gold, cand))
    return summary


# ═══════════════════════ input / output ═══════════════════════
def compile_json(spec, include_review=False, rules_only=False):
    """Compile JSON ruleset(s) to rules.lp text, exactly as step4_compile_asp does.

    Prints the number of contradictory rules dropped during compilation to stderr.
    """
    try:
        from robo_tsa.extract_asp import step4_compile_asp as s4
        from robo_tsa.extract_asp.extract_common import Rule, compile_permits, contradictory
        from robo_tsa.utils.config import ATTRIBUTES_FILE, TSA_ITEMS_FILE
    except ImportError as e:
        sys.exit(f"JSON input needs the robo_tsa package importable ({e}). "
                 "Pass compiled .lp files instead.")

    # Concatenate rules from each JSON file in turn (not deep-merged)
    rules = []
    for path in spec.split("+"):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, list):
            rules += data
            continue
        rules += data["rules"]
        if not rules_only:
            rules += data.get("unconditional", [])
        if include_review:
            rules += [x["rule"] for x in data.get("review", [])]

    # Duplicate ids would silently merge facts in ASP -> abort early
    ids = [r["id"] for r in rules]
    dup = [i for i, n in Counter(ids).items() if n > 1]
    if dup:
        sys.exit(f"{spec}: duplicate rule ids {dup[:5]} (their facts would be merged in ASP)")

    # Count contradictory rules that expand_permits -> simplify will silently drop.
    # compile_permits is a pure transform, so this extra call has no side effects.
    raw_atoms = compile_permits([Rule.model_validate(r) for r in rules])
    n_contradictory = sum(1 for _, _, r in raw_atoms if contradictory(r.conditions))
    if n_contradictory:
        print(f"  {Path(spec.split('+')[0]).name}: {n_contradictory} contradiction(s) "
              f"dropped during compilation", file=sys.stderr)

    # Compile exactly as step4_compile_asp.main does
    schema = json.loads(Path(ATTRIBUTES_FILE).read_text(encoding="utf-8"))
    rules = s4.expand_permits(rules)
    rules, _, _ = s4.merge_tsa_rules(rules, s4.load_tsa(TSA_ITEMS_FILE), s4.schema_item_types(schema))
    text, warnings = s4.compile_rules(rules, schema)
    for w in warnings:
        print(f"  compile warning [{Path(spec.split('+')[0]).name}]: {w}", file=sys.stderr)
    return text


def load(spec, **kw):
    """Load a rules.lp file directly or compile JSON ruleset(s) to facts."""
    if spec.endswith(".lp"):
        return Ruleset(parse_lp(Path(spec).read_text(encoding="utf-8"), spec))
    return Ruleset(parse_lp(compile_json(spec, **kw), spec))


def default_inputs():
    """Load gold and the standard candidate set from config paths."""
    try:
        from robo_tsa.utils import config as C
    except ImportError as e:
        sys.exit(f"robo_tsa not importable ({e}); pass --gold and --cand explicitly.")
    gold = str(C.GOLDEN_RULES if C.GOLDEN_RULES.exists() else C.GOLDEN_RULES_JSON)
    v = str(C.RULES_VALIDATED_FILE)
    return load(gold), {
        "draft": load(f"{C.RULES_DRAFT_FILE}+{C.RULES_UNCONDITIONAL_FILE}"),
        "validated": load(v),
        "validated+review": load(v, include_review=True),
        "validated_as_compiled": load(v, rules_only=True),
    }


def write_outputs(out, summary):
    """Write summary.json and print the headline markdown table."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"candidates": summary}, indent=2))
    names = list(summary)
    of = lambda a, b: lambda s_: f"{s_[a]} of {s_[b]}"
    pct = lambda k: lambda s_: f"{s_[k]:.1%}"
    head = [
        ("Gold's restricted cells (same for all)", lambda s_: str(s_["gold_cells"])),
        ("  matched exactly", pct("gold_cells_equivalent_rate")),
        ("  contradict gold", lambda s_: str(s_["gold_cells_contradictions"])),
        ("Cells with a candidate-only ban rule", lambda s_: str(s_["candidate_only_cells"])),
        ("  matched exactly (rule never fires)", lambda s_: str(s_["candidate_only_cells_equivalent"])),
        ("  differs in certainty", lambda s_: str(s_["candidate_only_cells_certainty"])),
        ("  contradict gold", lambda s_: str(s_["candidate_only_cells_contradictions"])),
        ("Total contradicting cells", lambda s_: str(s_["cells_with_contradiction"])),
        ("  of which: no rule at all (lost)", lambda s_: str(s_["contradictions_no_candidate_rule"])),
        ("Candidate rules tied to a contradiction", of("rules_implicated", "rules_total")),
        ("Gold rules not enforced", of("gold_rules_unmet", "gold_rules_total")),
        ("Scenarios evaluated (gold + candidate)", lambda s_: f"{s_['scenarios_total']:,}"),
        ("  cells sampled instead of enumerated", lambda s_: str(s_["cells_sampled"])),
    ]
    hd = ["| Headline | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    hd += [f"| {label} | " + " | ".join(fn(summary[n]) for n in names) + " |" for label, fn in head]
    print("\n" + "\n".join(hd))
    print(f"\nsummary -> {out}/summary.json")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gold", help="rules.lp or JSON")
    p.add_argument("--cand", action="append", default=[], metavar="NAME=PATH")
    p.add_argument("--out", default="comparison")
    p.add_argument("--tolerance", type=float, default=0.002,
                   help="relative threshold snapping for unit rounding (0 = exact)")
    p.add_argument("--include-stubs", action="store_true", help="also score TSA-stub-only cells")
    p.add_argument("--max-scenarios", type=int, default=50000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if bool(a.gold) != bool(a.cand):
        p.error("give both --gold and --cand, or neither")

    # Load gold + candidates (compiled .lp or JSON)
    if a.gold:
        gold, cands = load(a.gold), {}
        for spec in a.cand:
            name, sep, path = spec.partition("=")
            if not sep:
                p.error("--cand must be NAME=PATH")
            cands[name] = load(path)
    else:
        gold, cands = default_inputs()

    # Snap near-identical thresholds (e.g. oz vs ml unit rounding)
    snapped = snap_thresholds([gold, *cands.values()], a.tolerance)
    for s in snapped:
        print(f"  snapped {s}")

    # Diagnostic: mixed stub/non-stub cells. The stub always fires, so the non-stub
    # rule's logic is never exercised there even though the cell is scored.
    mixed = {c for c, ids in gold.bans.items()
             if any(r.startswith("tsa_") for r in ids)
             and any(not r.startswith("tsa_") for r in ids)}
    if mixed:
        print(f"  note: {len(mixed)} gold cell(s) have both a TSA stub and a non-stub rule; "
              f"the stub makes gold's verdict 'forbidden' in every scenario, so the non-stub "
              f"rule's logic is not exercised there.")

    summary = evaluate(gold, cands, a.max_scenarios, a.seed, a.include_stubs)
    write_outputs(Path(a.out), summary)


if __name__ == "__main__":
    main()