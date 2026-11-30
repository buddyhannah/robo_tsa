#!/usr/bin/env python3
"""
Extract and compile.

Clusters filtered parts, then per cluster the LLM
extracts JSON rules from a data-driven schema slice. Verification happens
in step4_validation.py.

Inputs : PARTS_FILE, SENTENCES_FILE
Outputs: RULES_DRAFT_FILE         = {"rules": [...]}  conditional rules only
         RULES_UNCONDITIONAL_FILE = {"rules": [...]}  forbid / permit with no conditions
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

from robo_tsa.utils.config import (
    PARTS_FILE, SENTENCES_FILE, RULES_DRAFT_FILE, RULES_UNCONDITIONAL_FILE, DATA_DIR,
    HUB_SENTENCE_COUNT, MAX_CLUSTER_ITEMS, MAX_CLUSTER_CHARS,
    LLM_SPEC, build_chat_model,
)
from robo_tsa.extract_asp.extract_common import (
    Part, Rule, Extraction, Step, StepFailure, digest,
    SCHEMA, fmt_attributes, fmt_refs, usable_refs,
    normalize, compile_permits, merge_atoms, to_atoms,
)


# ═══════════════════════════════════════════════════════════════════════
# PROMPTS
# ═══════════════════════════════════════════════════════════════════════
EXTRACT_SYSTEM = """You convert TSA policy PARTS into JSON rules.
Return ONE JSON object: {"rules": [<rule>, ...]}

## Rule format
{"id": "r1", "action": "...", "items": ["item_id"], "context": "carry_on",
 "conditions": [], "unmapped": [], "evidence": ["s001"]}

- id: r1, r2, ... (one per rule)
- items: copy from the PART's "applies to" field; never invent.
- context: copy from the PART (checked | carry_on | both).
- conditions: conditions under which the action applies (see Conditions).
- unmapped: details you cannot express with ALLOWED ATTRIBUTES or ALLOWED REFS.
- evidence: sentence IDs of the PARTS the rule uses

## Actions
| action | conditions | use for |
|---|---|---|
| forbid | [] = always banned; otherwise the VIOLATION | ban, limit, requirement |
| permit_only_if | >= 1; the ALLOWING conditions | exception |
| unconditional_permit | MUST be [] | exemption from another rule |

Choosing an action:
- "exempt from ...", "not subject to ...", "unrestricted" -> unconditional_permit.
  If the exemption names another rule (e.g. 3-1-1), keep conditions=[]
  and put that text in `unmapped`.
- "permitted if / only if", or a bag_exception PART -> permit_only_if,
  conditions = the requirement.
- "prohibited", "limited to N", "must be Y" -> forbid, conditions = the violation.

If one PART bans and another PART permits the same item+bag, output ONE
permit_only_if (no forbid). Two independent exceptions = two permit_only_if rules.

## Conditions
Every condition is ONE of these two shapes.

(1) Attribute condition
    {"attr": "<name>", "op": "<op>", "value": <value>, "unit": "<unit>", "scope": "<scope>", "agg": "<agg>"}
    - attr: exact name from ALLOWED ATTRIBUTES.
    - op: < <= = >= > != in  ("in" takes a list; every other op takes one value).
    - value: number, true/false, or an enum value listed for that attribute.
    - unit: only for numeric attrs; exact unit listed for that attr.
      Omit for true/false and enum.
    - scope: item (default, omit) | passenger (per passenger / total) | bag.
    - agg: sum | count | max. Only with scope passenger or bag.
    - Booleans: {"attr": "declared", "op": "=", "value": true}

(2) Reference condition
    {"ref": "<name>"}
    - Stands alone — no op/value/unit. Use only when the PART's meaning
      matches the ref exactly.

## Wording -> conditions
- Each precondition becomes a condition, or goes in `unmapped` if unexpressible.
- "more than A but not more than B" -> attr > A AND attr <= B
- "limited to N" / "no more than N" -> forbid when attr > N
- "must be Y" -> forbid when attr = (not Y). For true/false attrs use value=false
  (e.g. {"attr": "retail_packaging", "op": "=", "value": false}).
- "allowed only if Z" -> permit_only_if with condition Z
- Counts use the `quantity` attribute.

## Never
- Put conditions on unconditional_permit.
- Invent attributes, refs, units, enum values, or item ids.
- Convert "reasonable quantity" to a number (use `reasonable_quantity`).
- Output a rule without evidence.
- Add a `.N` suffix to evidence — `s001`, never `s001.1`.

## Examples

### 1. Plain ban
PARTS
[s155] kind=bag_rule; context=carry_on; applies to=razor_blades; statement=prohibited in carry-on
OUTPUT
{"rules": [{"id": "r1", "action": "forbid", "items": ["razor_blades"], "context": "carry_on",
  "conditions": [], "unmapped": [], "evidence": ["s155"]}]}

### 2. Limit -> forbid above the limit
PARTS
[s007] kind=bag_rule; context=checked; applies to=alcoholic_beverages; preconditions=alcohol between 24% and 70% ABV; statement=limited to 5 liters per passenger
OUTPUT
{"rules": [{"id": "r1", "action": "forbid", "items": ["alcoholic_beverages"], "context": "checked",
  "conditions": [
    {"attr": "abv", "op": ">", "value": 24, "unit": "percent"},
    {"attr": "abv", "op": "<=", "value": 70, "unit": "percent"},
    {"attr": "net_volume", "op": ">", "value": 5, "unit": "liters", "scope": "passenger", "agg": "sum"}],
  "unmapped": [], "evidence": ["s007"]}]}

### 3. Ban + exception -> ONE permit_only_if, no forbid
PARTS
[s155] kind=bag_rule; context=carry_on; applies to=multi_tools; statement=sharp objects prohibited in carry-on
[s155] kind=bag_exception; context=carry_on; applies to=multi_tools; preconditions=scissors under 4 inches; statement=permitted if scissors are small
OUTPUT
{"rules": [{"id": "r1", "action": "permit_only_if", "items": ["multi_tools"], "context": "carry_on",
  "conditions": [{"attr": "length", "op": "<", "value": 4, "unit": "inches"}],
  "unmapped": [], "evidence": ["s155"]}]}

### 4. Reference condition
PARTS
[s112] kind=bag_rule; context=carry_on; applies to=glow_sticks; statement=must comply with the 3-1-1 liquids rule
OUTPUT
{"rules": [{"id": "r1", "action": "forbid", "items": ["glow_sticks"], "context": "carry_on",
  "conditions": [{"ref": "liquid_limit_violation"}],
  "unmapped": [], "evidence": ["s112"]}]}

### 5. Exemption -> unconditional_permit with unmapped detail
PARTS
[s156] kind=bag_exception; context=carry_on; applies to=nebulizers_cpaps_bipaps_and_apaps; preconditions=liquids with nebulizers; statement=liquids with nebulizers exempt from 3-1-1 liquids rule
OUTPUT
{"rules": [{"id": "r1", "action": "unconditional_permit", "items": ["nebulizers_cpaps_bipaps_and_apaps"],
  "context": "carry_on", "conditions": [],
  "unmapped": ["liquids with nebulizers are exempt from the 3-1-1 rule, in reasonable quantities"],
  "evidence": ["s156"]}]}

Return one JSON object: {"rules": [...]}""".replace("{", "{{").replace("}", "}}")


EXTRACT_HUMAN = """## ALLOWED ATTRIBUTES
{attributes}

## ALLOWED REFS (use only these names in {{"ref": "..."}})
{definitions}

## ITEMS
{items}

{sentences}

Return the JSON object now."""

EXTRACT_REPAIR = """Fix the JSON so it validates. Checklist:
- unconditional_permit: conditions must be []. If it needs conditions use permit_only_if, otherwise move the detail to "unmapped".
- permit_only_if: at least one condition.
- attr must be in ALLOWED ATTRIBUTES; ref must be in ALLOWED REFS. Never invent either.
- unit must be one of the units listed for that attribute; omit unit for true/false and enum attributes.
- op is one of <, <=, =, >=, >, !=, in. "in" takes a list; the others take one value.
- A ref condition contains only "ref".
- scope is item|bag|passenger; agg is sum|count|max and only with scope bag or passenger.
- evidence must be BASE sentence IDs from this batch (e.g. "s001", never "s001.1").
- items must be exact ids from the PARTs' "applies to" fields.
- Keep rules that were already valid, with their evidence.

Return valid JSON only."""


# ═══════════════════════════════════════════════════════════════════════
# STEP INSTANCE
# ═══════════════════════════════════════════════════════════════════════
_llm = build_chat_model()
extract_step = Step(
    "extract", EXTRACT_SYSTEM, EXTRACT_HUMAN, _llm, Extraction,
    repair_hint=EXTRACT_REPAIR,
)


# ═══════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════
def fmt_items(c, names):
    return "\n".join(f"- {i}: {names.get(i, i)}" for i in c["items"])


def fmt_sentences(c):
    lines = []
    for s in c["sentences"]:
        base_id = s["id"].split(".", 1)[0]          # s155.3 -> s155
        pre = "; ".join(s.get("preconditions", [])) or "None stated"
        lines.append(
            f"[{base_id}] kind={s['kind']}; context={s['context']}; "
            f"applies to={', '.join(s['items'])}; preconditions={pre}; "
            f"statement={s['statement']}\nSource evidence: {s['quote']}")
    return "\n\n".join(lines)


def split_rules(atoms):
    """atoms -> (conditional rules, unconditional rules); unconditional ids are u0001..."""
    cond = merge_atoms([a for a in atoms if a[2].conditions])
    unc  = merge_atoms([a for a in atoms if not a[2].conditions])
    for n, r in enumerate(unc, 1):
        r.id = f"u{n:04d}"
    return cond, unc


def build_clusters(parts):
    by_item = defaultdict(list)
    for p in parts:
        for i in p.items:
            by_item[i].append(p)
    parent = {i: i for i in by_item}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for p in parts:
        if len(p.items) <= HUB_SENTENCE_COUNT:
            for other in p.items[1:]:
                parent[find(other)] = find(p.items[0])
    groups = defaultdict(list)
    for i in sorted(by_item):
        groups[find(i)].append(i)
    def fits(items):
        distinct = {p.id: len(p.quote) for i in items for p in by_item[i]}
        return (len(items) <= MAX_CLUSTER_ITEMS
                and sum(distinct.values()) <= MAX_CLUSTER_CHARS)
    packs, cur = [], []
    for members in sorted(groups.values(), key=lambda m: m[0]):
        if cur and not fits(cur + members):
            packs.append(cur); cur = []
        for i in members:
            if cur and not fits(cur + [i]):
                packs.append(cur); cur = []
            cur.append(i)
    if cur:
        packs.append(cur)
    return [make_cluster(p, by_item) for p in packs]


def make_cluster(item_ids, by_item):
    sent = {}
    for i in item_ids:
        for p in by_item[i]:
            sent.setdefault(p.id, {"id": p.id, "kind": p.kind,
                                    "context": p.context, "quote": p.quote,
                                    "statement": p.statement,
                                    "preconditions": p.preconditions,
                                    "items": []})["items"].append(i)
    sentences = sorted(sent.values(), key=lambda s: s["id"])
    return {"id": digest(item_ids,
                          [(s["id"], s["quote"], s["items"]) for s in sentences])[:10],
            "items": item_ids, "sentences": sentences}


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════
def main(parts_path: Path, sentences_path: Path):
    raw = json.load(open(parts_path, encoding="utf-8"))
    parts = [Part.model_validate(r) for r in raw["parts"]]
    data  = json.load(open(sentences_path, encoding="utf-8"))
    names = data["items"]
    DATA_DIR.mkdir(exist_ok=True)

    extractable = [
        p for p in parts
        if p.kind in ("bag_rule", "bag_exception", "bag_implication")
        and p.context in ("checked", "carry_on", "both")
    ]

    print("Building clusters...")
    clusters = build_clusters(extractable)
    print(f"  {len(extractable)} extractable of {len(parts)} parts → {len(clusters)} clusters.")

    # Same schema text for every cluster: all attributes (grouped) + all usable refs.
    attr_text = fmt_attributes(SCHEMA["attributes"])
    ref_text  = fmt_refs(usable_refs(SCHEMA["definitions"]))

    print("Extracting rules...")
    atoms, permits = [], []
    for c in clusters:
        sentences = fmt_sentences(c)
        valid_ids = sorted({s["id"].split(".", 1)[0] for s in c["sentences"]})
        try:
            draft = extract_step.run(
                inputs=[{
                    "items":       fmt_items(c, names),
                    "attributes":  attr_text,
                    "definitions": ref_text,
                    "sentences":   sentences,
                }],
                context=[{
                    "valid_sentence_ids": valid_ids,
                    "valid_items":        c["items"],
                }],
            )[0].rules
            draft = [normalize(r) for r in draft]
        except StepFailure:
            print(f"\n[extract] Failed cluster: {c['id']} (items: {c['items']})",
                  file=sys.stderr)
            raise
        permits += [r for r in draft if r.action == "unconditional_permit"]
        atoms.extend(compile_permits(draft))

    cond, unc = split_rules(atoms + to_atoms(permits))
    for path, rs in ((RULES_DRAFT_FILE, cond), (RULES_UNCONDITIONAL_FILE, unc)):
        path.write_text(json.dumps(
            {"rules": [r.model_dump(exclude_none=True) for r in rs]}, indent=2))
    print(f"  Wrote {len(cond)} conditional rule(s) → {RULES_DRAFT_FILE}")
    print(f"  Wrote {len(unc)} unconditional rule(s) → {RULES_UNCONDITIONAL_FILE}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parts",     nargs="?", default=str(PARTS_FILE))
    p.add_argument("sentences", nargs="?", default=str(SENTENCES_FILE))
    a = p.parse_args()
    if not Path(a.parts).exists():
        sys.exit(f"Parts file not found: {a.parts} (run step2 first)")
    main(Path(a.parts), Path(a.sentences))