#!/usr/bin/env python3
"""
Prepare parts.

Run the semantic decomposition of sentences into atomic policy parts,
then filters advice / unclear / redundant parts and saves artifacts.

Inputs : SENTENCES_FILE, TSA_ITEMS_FILE
Outputs: PARTS_RAW_FILE, PARTS_FILTERED_FILE, PARTS_META_FILE
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from robo_tsa.utils.config import (
    SENTENCES_FILE, TSA_ITEMS_FILE, PARTS_RAW_FILE, PARTS_FILE, DATA_DIR,
    CLASSIFY_BATCH_CHARS, build_chat_model,
)
from robo_tsa.extract_asp.extract_common import (
    Kind, Ctx, Part, Classification, Step, StepFailure,
)

import os
from robo_tsa.utils.config import PARTS_RAW_FILE, CACHE_DIR
# ═══════════════════════════════════════════════════════════════════════
# PROMPTS
# ═══════════════════════════════════════════════════════════════════════
CLASSIFY_SYSTEM = f"""Decompose each TSA source sentence into atomic, independently meaningful policy parts.

For each part, return:
- src: source sentence ID
- quote: verbatim substring supprting the rule.
- kind: bag_rule | bag_exception | bag_implication | advise
- context: checked | carry_on | unclear | not_applicable
- preconditions: List of natural-language conditions under which the part applies. Use [] if none
- statement: Concise, standalone description of the policy

### Classification rules

**Kinds**
- bag_rule: Explicit baggage requirement or restriction.
- bag_exception: Explicit exemption from a baggage restriction. Identify the rule being modified
- bag_implication: Rule reasonably implied by the source but not explicitly stated.
- advise: Recommendation, warning, or procedural instruction not explicitly specifying what can go into the bag

**Context**
- checked: Applies to checked baggage.
- carry_on: Applies to carry-on baggage.
- both: applies to both carry on and checked luggage
- unclear: Ambiguous which bag belongs to
- not_applicable: Not related to baggage restrictions.

### Example
**Source**
    "Alcoholic beverages with more than 24% but not more than 70% alcohol are limited in checked "
    "bags to 5 liters (1.3 gallons) per passenger and must be in unopened retail packaging. Alcoholic "
    "beverages with 24% alcohol or less are not subject to limitations in checked bags. Mini bottles "
    "of alcohol in carry-on must be able to comfortably fit into a single quart-sized bag. "
    "Check with your airline before bringing any alcohol beverages on board. "
    "FAA regulations prohibit travelers from consuming alcohol on board an aircraft unless served by a flight attendant.""

**Expected parts** (quote = minimal supporting snippet)
- src: s1 | quote: "more than 24% but not more than 70% alcohol are limited in checked bags to 5 liters"               | kind: bag_rule        | context: checked        | preconditions: ["alcohol between 24% and 70% ABV"] | statement: "limited to 5 liters per passenger"
- src: s1 | quote: "must be in unopened retail packaging"                                                               | kind: bag_rule        | context: checked        | preconditions: ["alcohol between 24% and 70% ABV"] | statement: "must be in unopened retail packaging"
- src: s1 | quote: "Alcoholic beverages with 24% alcohol or less are not subject to limitations in checked bags"        | kind: bag_exception   | context: checked        | preconditions: ["alcohol at 24% ABV or less"]      | statement: "exempt from checked-bag alcohol limitations"
- src: s1 | quote: "Alcoholic beverages with more than 24% but not more than 70% alcohol are limited in checked bags"   | kind: bag_implication | context: checked        | preconditions: ["alcohol above 70% ABV"]           | statement: "restricted in checked bags"
- src: s1 | quote: "Mini bottles of alcohol in carry-on must be able to comfortably fit into a single quart-sized bag"  | kind: bag_rule        | context: carry_on       | preconditions: ["mini bottles of alcohol"]         | statement: "must fit comfortably in a single quart-sized bag"
- src: s1 | quote: "Check with your airline before bringing any alcohol beverages on board"                              | kind: advise          | context: unclear        | preconditions: []                                  | statement: "check with your airline before bringing alcohol on board"
- src: s1 | quote: "FAA regulations prohibit travelers from consuming alcohol on board an aircraft unless served by a flight attendant" | kind: advise | context: not_applicable | preconditions: [] | statement: "alcohol may only be consumed on board when served by a flight attendant (FAA)"

### Output
Return ONLY a JSON object of this exact shape:

{{"parts": [
  {{"src": "s001", "quote": "<verbatim snippet from the source>", "kind": "bag_rule",
    "context": "checked", "preconditions": ["..."], "statement": "..."}}
]}}
""".replace("{", "{{").replace("}", "}}")

CLASSIFY_HUMAN = "{sentences}"

CLASSIFY_REPAIR = """Common fixes:
- Every sentence in the batch must have at least one part — do not drop sentences.
- `src` must be one of the batch's sentence IDs.
- `quote` must be a verbatim substring of the source sentence.
- `kind` must be one of: bag_rule, bag_exception, bag_implication, advise.
- `context` must be one of: checked, carry_on, both, unclear, not_applicable."""


# ═══════════════════════════════════════════════════════════════════════
# PYDANTIC MODELS
# ═══════════════════════════════════════════════════════════════════════
class RawPart(BaseModel):
    src: str
    quote: str
    kind: Kind
    context: Ctx
    preconditions: list[str] = Field(default_factory=list)
    statement: str

class Classification(BaseModel):
    parts: list[RawPart]


class AttributionError(ValueError):
    pass


# ═══════════════════════════════════════════════════════════════════════
# STEP INSTANCE
# ═══════════════════════════════════════════════════════════════════════
_llm = build_chat_model()
classify_step = Step(
    "classify", CLASSIFY_SYSTEM, CLASSIFY_HUMAN, _llm, Classification,
    repair_hint=CLASSIFY_REPAIR,
)

# ═══════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════
CLEAR_YN = {"yes", "no"}

def load_status(names, path):
    if not path or not Path(path).exists():
        return {}
    by_name = {n.strip().casefold(): i for i, n in names.items()}
    out = {}
    for rec in json.load(open(path, encoding="utf-8")):
        i = by_name.get(str(rec.get("item", "")).strip().casefold())
        if i:
            out[i] = {"carry_on": rec.get("carry_on", ""),
                      "checked":  rec.get("checked", "")}
    return out


def fmt_sentence(s, status):
    st = status.get(s["id"])
    tag = f" | carry_on: {st['carry_on']} | checked: {st['checked']}" if st else ""
    return f"[{s['id']}{tag}] {s['text']}"


def _status_is_clear_yn(part, status):
    if part.context not in ("checked", "carry_on", "both") or not part.items:
        return False
    ctxs = ("checked", "carry_on") if part.context == "both" else (part.context,)
    for item_id in part.items:
        st = status.get(item_id)
        if not st:
            return False
        for ctx in ctxs:
            if str(st.get(ctx, "")).strip().casefold() not in CLEAR_YN:
                return False
    return True


def filter_parts(parts, status):
    counts = {"advise": 0, "unclear": 0, "redundant": 0}
    kept = []
    for p in parts:
        if p.kind == "advise":
            counts["advise"] += 1; continue
        if p.context == "unclear":
            counts["unclear"] += 1; continue
        if not p.preconditions and _status_is_clear_yn(p, status):
            counts["redundant"] += 1; continue
        kept.append(p)
    return kept, counts


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════
def main(sentences_path: Path, tsa_path: Path | None):
    data = json.load(open(sentences_path, encoding="utf-8"))
    names, status = data["items"], load_status(data["items"], str(tsa_path) if tsa_path else None)
    DATA_DIR.mkdir(exist_ok=True)

    # Batch classify
    print("Running semantic decomposition step...")
    groups, cur, size = [], [], 0
    for s in data["sentences"]:
        text = fmt_sentence(s, status)
        if cur and size + len(text) > CLASSIFY_BATCH_CHARS:
            groups.append(cur); cur, size = [], 0
        cur.append(s); size += len(text)
    if cur:
        groups.append(cur)

    parts = []
    for g in groups:
        prompt = "\n".join(fmt_sentence(s, status) for s in g)
        batch_ids = [s["id"] for s in g]
        try:
            out = classify_step.run([{"sentences": prompt}])[0]
        except StepFailure:
            print(f"\n[classify] Failed batch: {batch_ids}", file=sys.stderr)
            raise
        input_ids = {s["id"] for s in g}
        by_src = defaultdict(list)
        for p in out.parts:
            if p.src not in input_ids:
                raise AttributionError(
                    f"Model returned src={p.src!r} not in batch {sorted(input_ids)}.")
            by_src[p.src].append(p)
        for s in g:
            for n, p in enumerate(by_src[s["id"]], 1):
                parts.append(Part(id=f"{s['id']}.{n}", items=s["items"],
                                  **p.model_dump(exclude={"src"})))

    PARTS_RAW_FILE.write_text(json.dumps([p.model_dump() for p in parts], indent=1))

    # Remove advise, unclear, redundant parts
    print("Filtering out advise, unclear, redundant...")
    filtered, filter_counts = filter_parts(parts, status)
    print(f"  Removed {sum(filter_counts.values())} part(s): {filter_counts}")

    # Filtered parts file
    meta = {
        "parts":        [p.model_dump() for p in filtered],
        "advisories":   [p.model_dump() for p in parts if p.kind == "advise"],
        "implications": [p.model_dump() for p in filtered if p.kind == "bag_implication"],
    }
    PARTS_FILE.write_text(json.dumps(meta, indent=1))
    print(f"  Wrote {len(filtered)} filtered parts, "
          f"{len(meta['advisories'])} advisories, {len(meta['implications'])} implications.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sentences", nargs="?", default=str(SENTENCES_FILE))
    p.add_argument("tsa",       nargs="?", default=str(TSA_ITEMS_FILE) if TSA_ITEMS_FILE.exists() else None)
    a = p.parse_args()
    if not Path(a.sentences).exists():
        sys.exit(f"Sentences file not found: {a.sentences}")
    main(Path(a.sentences), Path(a.tsa) if a.tsa else None)