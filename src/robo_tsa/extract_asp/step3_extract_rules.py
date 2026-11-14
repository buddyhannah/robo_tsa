#!/usr/bin/env python3
"""
Stage 2 — extract and compile.

Clusters filtered parts (union-find + bin-pack), then per cluster the LLM
extracts JSON rules from a data-driven schema slice. Verification happens
in stage 3 (step4_validation.py).

Inputs : PARTS_FILE, SENTENCES_FILE
Outputs: RULES_DRAFT_FILE = {"rules": [...], "clusters": [...]}
"""
import argparse, json, re, sys
from collections import defaultdict
from pathlib import Path

from robo_tsa.utils.config import (
    PARTS_FILE, SENTENCES_FILE, RULES_DRAFT_FILE, DATA_DIR,
    HUB_SENTENCE_COUNT, MAX_CLUSTER_ITEMS, MAX_CLUSTER_CHARS,
    LLM_SPEC, build_chat_model,
)
from robo_tsa.extract_asp.extract_common import (
    Part, Rule, Extraction, Step, StepFailure, digest,
    SCHEMA, fmt_attributes, fmt_refs,
    normalize, compile_permits, merge_atoms,
)


# ═══════════════════════════════════════════════════════════════════════
# PROMPTS
# ═══════════════════════════════════════════════════════════════════════
EXTRACT_SYSTEM = """Translate TSA sentences (PARTS) into structured JSON rules.

Return ONE JSON object: {"rules": [<rule>, ...]}

Each rule has this shape:
{
  "id": "r1",
  "action": "forbid" | "unconditional_permit" | "permit_only_if",
  "items": ["item_id", ...],
  "context": "checked" | "carry_on" | "both",
  "conditions": [<condition>, ...],
  "unmapped": ["..."],
  "evidence": ["s001.1", ...]
}


## Rule actions
- `forbid`: item is BANNED whenever ALL conditions are true. Empty conditions = banned unconditionally
- `unconditional_permit`: item is always allowed. No conditions needed.
- `permit_only_if`: item is allowed only when ALL conditions are true.

### Items and context
- items: get from the "applies to"  field of the PARTS.

### Conditions
A condition must have one of these formats:

*** (1) Attribute condition ***
{"attr": "<name from ALLOWED ATTRIBUTES>", "op": "=|!=|<|<=|>|>=|in",
 "value": <number|bool|string|list>, "unit": "<unit from schema>"}

For attribute conditions:
- `attr` must exactly match a name in ALLOWED ATTRIBUTES.
- `op` must be one of: <, <=, =, >=, >, !=, in.
- `in` requires a list of values.
- All other operators require a single value.
- `unit` must exactly match a unit allowed for that attribute.


*** (2) Reference condition ***
{"ref": "<name from ALLOWED REFS>"}

For reference conditions:
- Do not include `op`, `value`, or `unit`.


*** Extracting conditions***
Apply these transformations:

- Preconditions become rule conditions.
- "More than A but not more than B" becomes two conditions:
  - attr > A
  - attr <= B
- "Limited to N" means attr <= N.
- "Prohibited" or "not allowed" means forbid the item.
- "Must be Y" means forbid the item when Y = false.

For totals:
- "Per passenger" or "in total" requires:
  - "scope": "passenger"
  - "agg": "sum"

For counts:
- Use the attribute "quantity".


### Unmapped
If a detail cannot be mapped to an allowed attribute, add it to `unmapped`. Keep the rest of the rule.


## Evidence
List the part IDs the rule was derived from, e.g. ["s155.1", "s155.4"].

## Examples

### Example 1 — unconditional forbid
PARTS
[s155.1] kind=bag_rule; context=carry_on; items=multi_tools; statement=sharp objects prohibited in carry-on

OUTPUT
{"rules": [{
  "id": "r1", "action": "forbid",
  "items": ["multi_tools"], "context": "carry_on",
  "conditions": [], "unmapped": [], "evidence": ["s155.1"]
}]}

### Example 2 — limit → forbid over the limit
PARTS
[s007.1] kind=bag_rule; context=checked; items=alcoholic_beverages; preconditions=alcohol between 24% and 70% ABV; statement=limited to 5 liters per passenger

OUTPUT
{"rules": [{
  "id": "r1", "action": "forbid",
  "items": ["alcoholic_beverages"], "context": "checked",
  "conditions": [
    {"attr": "abv", "op": ">",  "value": 24, "unit": "percent"},
    {"attr": "abv", "op": "<=", "value": 70, "unit": "percent"},
    {"attr": "net_volume", "op": ">", "value": 5, "unit": "liters",
     "scope": "passenger", "agg": "sum"}
  ],
  "unmapped": [], "evidence": ["s007.1"]
}]}

### Example 3 
PARTS
[s155.1] kind=bag_rule; context=carry_on; items=multi_tools; statement=sharp objects prohibited in carry-on
[s155.4] kind=bag_exception; context=carry_on; items=multi_tools; preconditions=scissors under 4 inches; statement=permitted if scissors are small
Source evidence: Multi-tools with scissors under 4 inches are permitted.

OUTPUT
{"rules": [{
  "id": "r1", "action": "permit_only_if",
  "items": ["multi_tools"], "context": "carry_on",
  "conditions": [{"attr": "scissor_length", "op": "<", "value": 4, "unit": "inches"}],
  "unmapped": [], "evidence": ["s155.1", "s155.4"]
}]}

### Example 4 — permit_only_if
PARTS
[s099.1] kind=bag_rule; context=carry_on; items=power_banks; statement=allowed only if under 100 Wh

OUTPUT
{"rules": [{
  "id": "r1", "action": "permit_only_if",
  "items": ["power_banks"], "context": "carry_on",
  "conditions": [{"attr": "watt_hours", "op": "<=", "value": 100, "unit": "Wh"}],
  "unmapped": [], "evidence": ["s099.1"]
}]}

### Example 5 — reference condition + unmapped
PARTS
[s112.1] kind=bag_rule; context=carry_on; items=glow_sticks; statement=must comply with 3-1-1 liquids rule
[s156.1] kind=bag_rule; context=carry_on; items=cpap_machines; statement=officer discretion to inspect

OUTPUT
{"rules": [
  {"id": "r1", "action": "forbid", "items": ["glow_sticks"], "context": "carry_on",
   "conditions": [{"ref": "carry_on_liquid_violation"}],
   "unmapped": [], "evidence": ["s112.1"]},
  {"id": "r2", "action": "forbid", "items": ["cpap_machines"], "context": "carry_on",
   "conditions": [], "unmapped": ["officer discretion to inspect"],
   "evidence": ["s156.1"]}
]}

Return one JSON object: {"rules": [...]}""".replace("{", "{{").replace("}", "}}")


EXTRACT_HUMAN = """## ALLOWED ATTRIBUTES
{attributes}

## ALLOWED REFS (use only these names in `{{"ref": ...}}`)
{definitions}

## ITEMS
{items}

## PARTS
{sentences}

Return the JSON object now."""

EXTRACT_REPAIR = """Fix the JSON so it validates:
- attr must exist in ALLOWED ATTRIBUTES; ref must exist in ALLOWED REFS.
- unit must be allowed for its attr.
- op must be one of <, <=, =, >=, >, !=, in. "in" takes a list; others take one value.
- Reference conditions contain only "ref".
- scope in item|bag|passenger; agg in sum|count|max; agg requires scope bag or passenger.
- Unmappable details belong in "unmapped". Never invent attributes, refs, or units.
- Keep valid rules and their evidence.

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
# ATTRIBUTE RANKING (all attributes shipped; only ordering varies)
# ═══════════════════════════════════════════════════════════════════════
def _tokens(text):
    return set(re.findall(r"[a-z][a-z0-9]+", text.lower()))


def _attr_blob(name, a):
    bits = [name.replace("_", " "), a.get("description", "")]
    bits += [str(v).replace("_", " ") for v in a.get("values", [])]
    bits += list(a.get("unit") or [])
    return " ".join(bits)


def _cluster_blob(cluster):
    bits = [i.replace("_", " ") for i in cluster["items"]]
    for s in cluster["sentences"]:
        bits.append(s["statement"])
        bits.extend(s.get("preconditions", []))
    return " ".join(bits)


def relevant_schema(cluster, schema):
    """Return ALL attributes (ordered by overlap) and ALL definitions.
    No filter on applies_to / items / sources."""
    want = _tokens(_cluster_blob(cluster))
    scored = [
        (len(want & _tokens(_attr_blob(n, a))), n, a)
        for n, a in schema["attributes"].items()
    ]
    scored.sort(key=lambda x: (-x[0], x[1]))
    attrs = {n: a for _, n, a in scored}
    refs  = dict(schema["definitions"])
    return attrs, refs


# ═══════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════
def fmt_items(c, names):
    return "\n".join(f"- {i}: {names.get(i, i)}" for i in c["items"])


def fmt_sentences(c):
    lines = []
    for s in c["sentences"]:
        pre = "; ".join(s.get("preconditions", [])) or "None stated"
        lines.append(
            f"[{s['id']}] kind={s['kind']}; context={s['context']}; "
            f"applies to={', '.join(s['items'])}; preconditions={pre}; "
            f"statement={s['statement']}\nSource evidence: {s['quote']}")
    return "\n\n".join(lines)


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
    print(f"  {len(parts)} parts → {len(clusters)} clusters.")

    print("Extracting rules...")
    atoms = []
    for c in clusters:
        attrs, refs = relevant_schema(c, SCHEMA)
        sentences = fmt_sentences(c)
        try:
            draft = extract_step.run([{
                "items":       fmt_items(c, names),
                "attributes":  fmt_attributes(attrs),
                "definitions": fmt_refs(refs),
                "sentences":   sentences,
            }])[0].rules
            draft = [normalize(r) for r in draft]
        except StepFailure:
            print(f"\n[extract] Failed cluster: {c['id']} (items: {c['items']})",
                  file=sys.stderr)
            raise
        atoms.extend(compile_permits(draft))

    rules = merge_atoms(atoms)
    RULES_DRAFT_FILE.write_text(json.dumps(
        {"rules": [r.model_dump(exclude_none=True) for r in rules],
         "clusters": clusters}, indent=2))
    print(f"  Wrote {len(rules)} draft rule(s) → {RULES_DRAFT_FILE}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parts",     nargs="?", default=str(PARTS_FILE))
    p.add_argument("sentences", nargs="?", default=str(SENTENCES_FILE))
    a = p.parse_args()
    if not Path(a.parts).exists():
        sys.exit(f"Parts file not found: {a.parts} (run step2 first)")
    main(Path(a.parts), Path(a.sentences))