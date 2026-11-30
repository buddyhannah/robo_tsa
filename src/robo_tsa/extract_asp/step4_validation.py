#!/usr/bin/env python3
"""
Validate and correct the extracted rules.

  1. Deterministic checks (TSA status, contradictions, advice-only evidence).
  2. LLM verifier: rules are grouped by overlapping TSA property groups and shown as
     AND / OR text. Per conditional rule it fills a rubric (context, items, conditions)
     and also reports mergeable rules and missing requirements.
  3. LLM corrector: sees only the flagged rules + sources + TSA status + schema and
     returns edits (fix / split / delete / merge / add) or a defense.
  4. Repeat up to MAX_ROUNDS. Rules that still fail go to the review queue (per rule).

permit_only_if rules stay as written here; step4_compile_asp turns them into forbids.

Inputs : RULES_DRAFT_FILE, RULES_UNCONDITIONAL_FILE, PARTS_FILE, SENTENCES_FILE,
         TSA_ITEMS_FILE, GROUPINGS_FILE
Outputs: RULES_VALIDATED_FILE = {"rules": [...], "unconditional": [...], "review": [...],
                                 "missing": [...], "mergeable": [...], "schema_gaps": {...}}
"""
import argparse, json, re, sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

from pydantic import BaseModel, Field, model_validator, ValidationInfo

from robo_tsa.utils.config import (
    PARTS_FILE, SENTENCES_FILE, TSA_ITEMS_FILE, GROUPINGS_FILE,
    RULES_DRAFT_FILE, RULES_UNCONDITIONAL_FILE, RULES_VALIDATED_FILE, DATA_DIR,
    build_chat_model,
)
from robo_tsa.extract_asp.extract_common import (
    BAGS, Part, Rule, Step, SCHEMA, fmt_attributes, fmt_refs, normalize, contradictory,
)
from robo_tsa.extract_asp.step3_extract_rules import EXTRACT_SYSTEM

MAX_ROUNDS  = 2     # verify -> correct cycles before a rule goes to review
BATCH_RULES = 10    # max rules per verifier / corrector call


# ═══════════════════════════════════════════════════════════════════════
# PROMPTS
# ═══════════════════════════════════════════════════════════════════════

VERIFY_SYSTEM = """Audit JSON rules extracted from official TSA text.
Use the supplied TSA ENTRIES and SOURCE SENTENCES.

## TSA status
- No = prohibited; Yes = allowed; Yes (Special Instructions) = allowed with conditions.


## Rule semantics

### What an individual rule means
- BANNED WHEN: The item is prohibited if ALL conditions in the rule are met (AND).
- ALLOWED ONLY IF: The item is permitted if ALL conditions in the rule are met (AND). This represents an exception to a prohibition.
- BANNED ALWAYS / ALWAYS ALLOWED: Unconditional rules with no conditions.

### How multiple rules interact
- Multiple BANNED WHEN rules for the same item and bag are alternatives (OR). Any one rule being satisfied is enough to prohibit the item.
- Multiple ALLOWED ONLY IF rules for the same item and bag are alternatives (OR). Satisfying any one rule is enough to qualify for the exception.
- COMBINED VIEW: Shows how multiple rules for the same item and bag combine using OR.
- context="both": The rule applies to both carry_on and checked bags.

### Supporting information
- unmapped: Records TSA requirements that the schema cannot represent. These requirements are already accounted for and must not be flagged as missing or incorrect.
- defense: Explains why a rule was left unchanged despite an audit finding. Accept a defense only when supported by the TSA text.


A source sentence may be attached to multiple items. Its attachment alone does not prove
that it applies to every item. Judge applicability from the sentence's actual meaning.

## Audit each CONDITIONAL RULE

Return exactly one result per conditional rule ID.

1. context_correct
Does the rule apply to the correct bag(s)?
Example: "Must be packed in checked baggage" prohibits carry_on, not checked.

2. items_relevant
Does the restriction apply to every listed item?
If not, list EVERY irrelevant item and explain why it does not fit the source.

3. conditions_correct
Are the conditions faithful to the source?
Check:
- AND/OR structure: conditions within a rule are AND; alternatives require separate rules.
- Attribute meaning and applicability.
- Thresholds, units, operators, and inclusive/exclusive boundaries.
- Invented conditions or conditions based only on advice ("should", "recommended").

## Additional findings

mergeable:
Report groups of rule IDs that are duplicates, subsume one another, or split a single
requirement across rules. Report only when they can be combined without changing meaning.

missing:
Report TSA requirements that determine whether an item is allowed but appear in neither
the rules nor unmapped.
- expressible: Limits, quantities, contents, or packaging requirements.
- procedural: Declaration, notification, marking, cleaning, or screening requirements.
- Ignore advice that does not establish a requirement.

## Output requirements
- If a check passes, return {"ok": true} only.
- For context_correct or conditions_correct failures, include reason, an exact TSA quote
  under 20 words, and a proposed fix.
- For items_relevant failures, include every bad item and its reason.
- Do not flag equivalent units (e.g. 3.4 oz = 100 ml) or wording differences.
- Return exactly one entry per conditional rule ID. Never invent IDs.

Return ONE JSON object:
{"rules": [{"id": "r0001",
   "context_correct": {"ok": true},
   "items_relevant": {"ok": false, "bad_items": [{"item": "x", "reason": "..."}]},
   "conditions_correct": {"ok": false, "reason": "...", "quote": "...", "fix": "..."}}],
 "mergeable": [["r0002", "r0003"]],
 "missing": [{"items": ["x"], "bag": "carry_on", "requirement": "...", "quote": "...", "kind": "expressible"}]}""".replace("{", "{{").replace("}", "}}")


VERIFY_HUMAN = """## TSA ENTRIES
{entries}

## SOURCE SENTENCES
Each sentence includes its kind, context, and attached items.
{sentences}

## AVAILABLE ATTRIBUTES
{attributes}

## CONDITIONAL RULES
Return one audit entry per rule.
{rules}

## COMBINED VIEW
Rules for items with multiple rules of the same kind.
{combined}

## OTHER RULES
Reference only. Do not audit.
{others}

Audit the rules using VERIFY_SYSTEM and return the required JSON object."""


VERIFY_REPAIR = """Repair the output so it satisfies the required JSON schema:
- Exactly one rules entry per conditional rule ID; no extra IDs.
- context_correct / conditions_correct failures require reason, quote, and fix.
- items_relevant failures require bad_items, each with item and reason.
- mergeable must contain lists of at least two valid rule IDs.
- missing.kind must be "expressible" or "procedural".

Return valid JSON only."""


_CORRECT_HEAD = """Fix only the issues identified by the auditor.
Use ONLY the supplied SOURCE SENTENCES and TSA ENTRIES. Do not use outside knowledge.

Return ONE JSON object:
{"edits": [{"replaces": ["r0007"], "rules": [<rule>, ...]}],
 "defenses": [{"id": "r0007", "text": "..."}]}

## Edit operations

Each edit removes the IDs in `replaces` and inserts the rules in `rules`.

- Fix: Replace a rule with its corrected version, retaining its ID.
  Example: replaces=["r0007"], rules=[corrected r0007].

- Split: Keep the original ID for the corrected portion. Give additional rules new IDs.
  Example: replaces=["r0007"], rules=[r0007, r0007b].

- Delete: Remove an invalid rule.
  Example: replaces=["r0007"], rules=[].

- Merge: Replace equivalent or overlapping rules with one combined rule.
  Example: replaces=["r0001", "r0002"], rules=[rule with ID "M_r0001_r0002"].
  Join original IDs in their existing order.

- Add: Add a missing requirement without replacing an existing rule.
  Example: replaces=[], rules=[new rule with ID "n1"].

Only edit flagged rules and listed missing requirements. Preserve everything else unchanged.

## Defenses

If a finding cannot be fixed because the schema cannot express it or the auditor is wrong:
- Leave the rule unchanged.
- Add a one-sentence defense citing the supporting source sentence.
- Use defenses only when the source clearly supports the existing rule.

Accepted defenses are stored in the rule's `unmapped`.

Requirements the schema cannot express belong in `unmapped`:
- Add them to an existing applicable rule when possible.
- Otherwise, use a new unconditional_permit, but only for a bag whose TSA status is not "No".

## Critical constraints

- Never convert permit_only_if into forbid.
- unconditional_permit is invalid when TSA status is "No".
- Unconditional forbid is invalid when TSA status is "Yes".
- Change context only when the finding identifies an incorrect bag.
- Items must come from flagged rules or listed missing requirements.
- Evidence must contain valid sentence IDs from SOURCE SENTENCES.

## Rule interpretation

- Non-expressible requirements (sheathed, marked, declared, cleaned, etc.) are NOT bans.
  Put them in `unmapped` of an unconditional_permit.
  Use forbid with conditions=[] only for an outright prohibition.

- Alternatives require separate rules:
  "Over 5 lb OR not vented" means two forbid rules.
  Conditions within one rule are always ANDed.

- Express limits using > or <, not !=.
- Apply each source sentence only to relevant items. Exclude unrelated items.
- Advice ("should", "recommended", "may want to") is not a requirement.
  Never create a forbid from advice. Preserve it in `unmapped` of an unconditional_permit.

- "Must be packed in checked baggage" / "only in checked bags":
  Prohibits carry_on, not checked.

- If the source explicitly names one bag (e.g. "not allowed in carry-on"),
  use that bag even if the original rule says "both".

""".replace("{", "{{").replace("}", "}}")

# Reuse step3's rule format / actions / conditions text so the two never drift apart.
_RULE_SPEC = EXTRACT_SYSTEM[EXTRACT_SYSTEM.index("## Rule format"):EXTRACT_SYSTEM.index("## Examples")]
CORRECT_SYSTEM = _CORRECT_HEAD + _RULE_SPEC + "Return one JSON object: {{\"edits\": [...], \"defenses\": [...]}}"


CORRECT_HUMAN = """## ALLOWED ATTRIBUTES
{attributes}

## ALLOWED REFS
{definitions}

## TSA ENTRIES
{entries}

## SOURCE SENTENCES
These are the authoritative source parts.
{sentences}

## OTHER RULES
Reference only. Do not duplicate.
{others}

## AUDITOR FINDINGS
{flagged}

## MERGE SUGGESTIONS
{merges}

## MISSING REQUIREMENTS
{missing}

Apply only the necessary corrections using CORRECT_SYSTEM.
Return the required JSON object."""


CORRECT_REPAIR = """Repair the output so it satisfies the required JSON schema:
- Each edit may replace only flagged rule IDs.
- Every rule must contain the required fields: items, context, conditions, unmapped, evidence.
- unconditional_permit must have conditions=[].
- permit_only_if must have at least one condition.
- attr, ref, unit, op, scope, and agg must match ALLOWED ATTRIBUTES and ALLOWED REFS.
- Items must come from flagged rules or missing requirements.
- Evidence must be a non-empty list of sentence IDs supplied above.
- Defenses must reference flagged rule IDs.

Return valid JSON only."""

# ═══════════════════════════════════════════════════════════════════════
# MODELS
# ═══════════════════════════════════════════════════════════════════════
class Check(BaseModel):
    ok: bool
    reason: str = ""
    quote: str = ""
    fix: str = ""

    @model_validator(mode="after")
    def _evidence(self):
        if not self.ok and not (self.reason.strip() and self.quote.strip() and self.fix.strip()):
            raise ValueError("ok=false needs reason, quote and fix")
        return self

class BadItem(BaseModel):
    item: str
    reason: str

class ItemsCheck(BaseModel):
    ok: bool
    bad_items: list[BadItem] = Field(default_factory=list)

    @model_validator(mode="after")
    def _evidence(self):
        if not self.ok and not self.bad_items:
            raise ValueError("items_relevant ok=false needs bad_items (every item that does not fit)")
        return self

class RuleVerdict(BaseModel):
    id: str
    context_correct: Check
    items_relevant: ItemsCheck
    conditions_correct: Check

class Missing(BaseModel):
    items: list[str]
    bag: str = "both"
    requirement: str
    quote: str = ""
    kind: Literal["expressible", "procedural"] = "expressible"

class Verification(BaseModel):
    rules: list[RuleVerdict]
    mergeable: list[list[str]] = Field(default_factory=list)
    missing: list[Missing] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo):
        want = (info.context or {}).get("valid_rule_ids")
        if want is None:
            return self
        want_set = set(want)

        # Drop verdicts for ids that aren't in this batch; de-duplicate.
        by_id = {v.id: v for v in self.rules if v.id in want_set}
        self.rules = list(by_id.values())

        # Missing verdicts are treated as "no findings" — don't fail the batch.
        # (They just won't be flagged this round.)

        # Drop merge groups that reference unknown ids or collapse to < 2 members.
        self.mergeable = [
            g for g in ([i for i in g if i in want_set] for g in self.mergeable)
            if len(g) >= 2
        ]
        return self
    
class Edit(BaseModel):
    replaces: list[str] = Field(default_factory=list)
    rules: list[Rule] = Field(default_factory=list)

class Defense(BaseModel):
    id: str
    text: str

class Corrections(BaseModel):
    edits: list[Edit] = Field(default_factory=list)
    defenses: list[Defense] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _sanitize(cls, data):
        # LLMs sometimes slip bare strings (e.g. "defenses") or defense objects
        # into `edits`. Drop the strings, hoist the defense dicts.
        if not isinstance(data, dict):
            return data
        raw = data.get("edits")
        if not isinstance(raw, list):
            return data
        clean, hoisted = [], []
        for e in raw:
            if not isinstance(e, dict):
                continue                                   # drop "defenses", None, ...
            if ("id" in e and "text" in e
                    and "replaces" not in e and "rules" not in e):
                hoisted.append({"id": e["id"], "text": e["text"]})
            else:
                clean.append(e)
        out = dict(data)
        out["edits"] = clean
        if hoisted:
            out["defenses"] = list(data.get("defenses") or []) + hoisted
        return out

    @model_validator(mode="after")
    def _check(self, info: ValidationInfo):
        c = info.context or {}
        ids  = set(c.get("valid_ids", []))
        items = set(c.get("valid_items", []))
        ev   = set(c.get("valid_evidence", []))
        errs = []
        for e in self.edits:
            errs += [f"replaces {i!r} is not a flagged rule" for i in e.replaces if i not in ids]
            for r in e.rules:
                errs += [f"rule {r.id}: item {i!r} not allowed" for i in r.items if i not in items]
                if not r.evidence or any(x not in ev for x in r.evidence):
                    errs.append(f"rule {r.id}: evidence must be a non-empty list of ids from {sorted(ev)}")
        if errs:
            raise ValueError(" | ".join(errs[:8]))
        return self
    
# ═══════════════════════════════════════════════════════════════════════
# STEP INSTANCES
# ═══════════════════════════════════════════════════════════════════════
_llm = build_chat_model()
verify_step  = Step("verify_rubric", VERIFY_SYSTEM, VERIFY_HUMAN, _llm, Verification, repair_hint=VERIFY_REPAIR)
correct_step = Step("correct", CORRECT_SYSTEM, CORRECT_HUMAN, _llm, Corrections, repair_hint=CORRECT_REPAIR)


# ═══════════════════════════════════════════════════════════════════════
# RENDERING (rules as AND / OR text, TSA entries, source sentences)
# ═══════════════════════════════════════════════════════════════════════
def bags_of(r):
    return BAGS if r.context == "both" else (r.context,)

def fmt_cond(c):
    if c.ref:
        meaning = SCHEMA.get("definitions", {}).get(c.ref, {}).get("meaning", "")
        return f"{'NOT ' if c.negate else ''}{c.ref}" + (f" ({meaning})" if meaning else "")
    name = c.attr if c.scope == "item" else f"{c.agg}({c.attr}) over {c.scope}"
    op = "NOT in" if c.op == "in" and c.negate else c.op
    v = str(c.value).lower() if isinstance(c.value, bool) else f"{c.value:g}" if isinstance(c.value, float) else c.value
    return f"{name} {op} {v}" + (f" {c.unit}" if c.unit else "")

def cond_text(r):
    return " AND ".join(fmt_cond(c) for c in r.conditions)

def fmt_rule(r, cap=None):
    items = r.items if not cap or len(r.items) <= cap else r.items[:cap] + [f"(+{len(r.items) - cap} more)"]
    body = {"forbid": f"BANNED WHEN {cond_text(r)}" if r.conditions else "BANNED ALWAYS",
            "permit_only_if": f"ALLOWED ONLY IF {cond_text(r)}",
            "unconditional_permit": "ALWAYS ALLOWED"}[r.action]
    out = f"{r.id} [{r.context}] items: {', '.join(items)}\n    {body}"
    if r.unmapped:
        out += "\n    unmapped: " + " | ".join(r.unmapped)
    return out + f"\n    evidence: {', '.join(r.evidence)}"

def fmt_defenses(D, r):
    return "".join(f"\n    defense: {d}" for d in D.defenses.get(r.id, []))

def combined(rules):
    """'(a AND b) OR (c)' view for every item+bag that has more than one rule of the same kind."""
    per = defaultdict(lambda: ([], []))
    for r in rules:
        if r.action != "unconditional_permit" and r.conditions:
            for i in r.items:
                for b in bags_of(r):
                    per[(b, i)][r.action == "permit_only_if"].append(r)
    groups = defaultdict(list)
    for (b, i), (bans, allows) in per.items():
        if len(bans) > 1 or len(allows) > 1:
            key = (b, tuple(sorted((r.id, cond_text(r)) for r in bans)),
                      tuple(sorted((r.id, cond_text(r)) for r in allows)))
            groups[key].append(i)
    lines = []
    for (b, bans, allows), items in sorted(groups.items()):
        parts = []
        if bans:
            parts.append("BANNED WHEN " + " OR ".join(f"[{i}] ({t})" for i, t in bans))
        if allows:
            parts.append("ALLOWED ONLY IF " + " OR ".join(f"[{i}] ({t})" for i, t in allows))
        lines.append(f"{b} / {', '.join(sorted(items))}: " + "; ".join(parts))
    return "\n".join(lines) or "(none)"

def status(D, item, bag):
    return ((D.tsa.get(D.names.get(item, item)) or {}).get(bag) or "").strip()

def fmt_entries(D, items):
    out = []
    for i in items:
        e = D.tsa.get(D.names.get(i, i))
        if not e:
            out.append(f"- {i}: {D.names.get(i, i)}\n  (no TSA entry found)")
            continue
        lines = [f"- {i}: {e['item']}", f"  carry_on: {e['carry_on']}; checked: {e['checked']}"]
        if e.get("disclaimer"):
            lines.append(f"  disclaimer: {e['disclaimer']}")
        lines += [f"  note: {n}" for n in e.get("notes", [])]
        out.append("\n".join(lines))
    return "\n".join(out)

def source_ids(D, items):
    return {p.id.split(".", 1)[0] for i in items for p in D.by_item.get(i, [])}

def fmt_sources(D, items):
    want, sent = set(items), {}
    for i in items:
        for p in D.by_item.get(i, []):
            s = sent.setdefault(p.id.split(".", 1)[0], {"q": [], "items": set(), "kinds": set(), "ctx": set()})
            if p.quote not in s["q"]:
                s["q"].append(p.quote)
            s["items"].update(p.items); s["kinds"].add(p.kind); s["ctx"].add(p.context)
    lines = []
    for sid in sorted(sent):
        s = sent[sid]
        mine = sorted(s["items"] & want)
        other = len(s["items"]) - len(mine)
        lines.append(f"[{sid}] ({'/'.join(sorted(s['kinds']))}; context={'/'.join(sorted(s['ctx']))}) "
                     f"attached to: {', '.join(mine)}" + (f" (+{other} other items)" if other else "")
                     + f"\n  {' '.join(s['q'])[:700]}")
    return "\n".join(lines) or "(none)"


# ═══════════════════════════════════════════════════════════════════════
# DETERMINISTIC CHECKS
# ═══════════════════════════════════════════════════════════════════════
ADVICE = re.compile(r"\b(should|recommend\w*|may want|encourage\w*|suggest\w*)\b", re.I)
HARD   = re.compile(r"\b(must|prohibit\w*|not (?:be )?(?:allowed|permitted)|cannot|may not|only|limited|"
                    r"no more than|required|forbidden)\b", re.I)

def det_check(D, r):
    errs = []
    for item in r.items:
        for bag in bags_of(r):
            s = status(D, item, bag)
            low = s.lower()
            if r.action == "forbid" and not r.conditions and s and low != "no":
                errs.append(f"{item}/{bag}: unconditional forbid but TSA says '{s}'. Put what is banned in "
                            f"conditions; a detail you cannot express goes in `unmapped` of an unconditional_permit.")
            if r.action == "unconditional_permit" and low == "no":
                errs.append(f"{item}/{bag}: unconditional_permit but TSA says 'No'.")
            if r.action == "permit_only_if" and low == "yes":
                errs.append(f"{item}/{bag}: permit_only_if but TSA already allows it ('Yes'). "
                            f"Use forbid for the violation, or unconditional_permit with the detail in `unmapped`.")
    if contradictory(r.conditions):
        errs.append("conditions contradict each other (same attribute = two values); the rule can never apply.")
    for c in r.conditions:
        if c.op == "!=" and isinstance(c.value, (int, float)) and not isinstance(c.value, bool):
            errs.append(f"{c.attr} != {c.value}: limits use > or <, never != N.")
    text = " ".join(D.quote.get(e, "") for e in r.evidence)
    if r.action == "forbid" and ADVICE.search(text) and not HARD.search(text):
        errs.append("evidence is only advice ('should' / 'recommended'); advice is not a rule. Delete the rule, "
                    "or keep the text in `unmapped` of an unconditional_permit.")
    return errs


# ═══════════════════════════════════════════════════════════════════════
# GROUPING
# ═══════════════════════════════════════════════════════════════════════
def make_batches(rules, props):
    """Each rule goes to the overlapping property group that holds most of its items
    (ties: smaller group). Rules in no group go by their first attribute, else 'other'."""
    by = defaultdict(list)
    for r in rules.values():
        s = set(r.items)
        best = max(props, key=lambda p: (len(s & p["items"]), -len(p["items"])), default=None)
        if best and s & best["items"]:
            g = best["property"]
        else:
            g = next((f"attr:{c.attr}" for c in r.conditions if c.attr), "other")
        by[g].append(r)
    out = []
    for g in sorted(by):
        rs = sorted(by[g], key=lambda r: (r.items[0], r.id))
        out += [[r.id for r in rs[k:k + BATCH_RULES]] for k in range(0, len(rs), BATCH_RULES)]
    return out

def batch_view(D, rules, ids):
    mine = [rules[i] for i in ids]
    items = sorted({i for r in mine for i in r.items})
    others = [r for r in rules.values() if r.id not in ids and set(r.items) & set(items)]
    cond = [r for r in mine if r.conditions]
    used = sorted({c.attr for r in mine for c in r.conditions if c.attr})
    return items, others, cond, used


# ═══════════════════════════════════════════════════════════════════════
# AUDIT = deterministic checks + LLM rubric
# ═══════════════════════════════════════════════════════════════════════
def audit(D, rules, props):
    """-> [{"ids", "bad": {rule_id: [issue]}, "merges": [[ids]], "missing": [Missing]}] per batch."""
    batches = make_batches(rules, props)
    res = [{"ids": ids, "bad": defaultdict(list), "merges": [], "missing": []} for ids in batches]
    for b in res:
        for i in b["ids"]:
            b["bad"][i] += [f"[deterministic] {e}" for e in det_check(D, rules[i])]

    todo, inputs = [], []
    for b in res:
        items, others, cond, used = batch_view(D, rules, b["ids"])
        if not cond:
            continue
        todo.append((b, [r.id for r in cond]))
        inputs.append({
            "entries":    fmt_entries(D, items),
            "sentences":  fmt_sources(D, items),
            "attributes": fmt_attributes({a: SCHEMA["attributes"][a] for a in used}),
            "rules":      "\n".join(fmt_rule(r) + fmt_defenses(D, r) for r in cond),
            "combined":   combined(cond + [o for o in others if o.conditions]),
            "others":     "\n".join(fmt_rule(r, cap=8) for r in
                                    [rules[i] for i in b["ids"] if not rules[i].conditions] + others) or "(none)",
        })
    outs = verify_step.run(inputs=inputs, context=[{"valid_rule_ids": ids} for _, ids in todo]) if todo else []

    for (b, _), out in zip(todo, outs):
        for v in out.rules:
            for name in ("context_correct", "conditions_correct"):
                c = getattr(v, name)
                if not c.ok:
                    b["bad"][v.id].append(f"[{name}] {c.reason} | TSA: \"{c.quote}\" | fix: {c.fix}")
            if not v.items_relevant.ok:
                bad = "; ".join(f"{x.item} ({x.reason})" for x in v.items_relevant.bad_items)
                b["bad"][v.id].append(f"[items_relevant] does not apply to: {bad}")
        b["merges"] += out.mergeable
        b["missing"] += out.missing
    for b in res:
        b["bad"] = {i: e for i, e in b["bad"].items() if e}
    return res

def needs_work(res):
    return [b for b in res if b["bad"] or b["merges"] or b["missing"]]


# ═══════════════════════════════════════════════════════════════════════
# CORRECTOR
# ═══════════════════════════════════════════════════════════════════════
def correct(D, rules, work):
    """One corrector call per batch with findings; applies the edits to `rules` in place."""
    ref_attrs, ref_defs = fmt_attributes(SCHEMA["attributes"]), fmt_refs(SCHEMA.get("definitions"))
    inputs, ctxs = [], []
    for b in work:
        flagged = sorted(set(b["bad"]) | {i for g in b["merges"] for i in g})
        items = sorted({i for f in flagged for i in rules[f].items} | {i for m in b["missing"] for i in m.items})
        others = [r for r in rules.values() if r.id not in flagged and set(r.items) & set(items)]
        inputs.append({
            "attributes":  ref_attrs,
            "definitions": ref_defs,
            "entries":     fmt_entries(D, items),
            "sentences":   fmt_sources(D, items),
            "others":      "\n".join(fmt_rule(r, cap=8) for r in others) or "(none)",
            "flagged":     "\n".join(
                json.dumps(rules[f].model_dump(exclude_none=True)) + "\n"
                + "".join(f"    finding: {x}\n" for x in b["bad"].get(f, ["(merge suggested)"]))
                for f in flagged),
            "merges":      "\n".join(f"- merge {g}" for g in b["merges"]) or "(none)",
            "missing":     "\n".join(f"- items={m.items} bag={m.bag} kind={m.kind}: {m.requirement} "
                                     f"(TSA: \"{m.quote}\")" for m in b["missing"]) or "(none)",
        })
        ctxs.append({"valid_ids": flagged, "valid_items": items,
                     "valid_evidence": sorted(source_ids(D, items) | {e for f in flagged for e in rules[f].evidence})})
    for out in correct_step.run(inputs=inputs, context=ctxs):
        for e in out.edits:
            for i in e.replaces:
                rules.pop(i, None)
            for r in e.rules:
                r = normalize(r)
                while r.id in rules:                 # new id clashes with an unrelated rule
                    r.id += "x"
                rules[r.id] = r
        for d in out.defenses:
            if d.id in rules and d.text not in D.defenses[d.id]:
                D.defenses[d.id].append(d.text)


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════
def schema_gaps(rules):
    gaps = defaultdict(set)
    for r in rules:
        for c in r.conditions:
            a = SCHEMA["attributes"].get(c.attr or "", {})
            if a.get("applies_to"):
                gaps[c.attr].update(i for i in r.items if i not in a["applies_to"])
    return {k: sorted(v) for k, v in sorted(gaps.items()) if v}

def main(rules_path, uncond_path, parts_path, sentences_path, tsa_path, groups_path):
    load = lambda p: [Rule.model_validate(r) for r in json.load(open(p, encoding="utf-8"))["rules"]]
    rules = {r.id: normalize(r) for r in load(rules_path) + load(uncond_path)}
    parts = [Part.model_validate(r) for r in json.load(open(parts_path, encoding="utf-8"))["parts"]]
    by_item, quote = defaultdict(list), defaultdict(str)
    for p in parts:
        quote[p.id.split(".", 1)[0]] += " " + p.quote
        for i in p.items:
            by_item[i].append(p)
    D = SimpleNamespace(
        names=json.load(open(sentences_path, encoding="utf-8"))["items"],
        tsa={e["item"]: e for e in json.load(open(tsa_path, encoding="utf-8"))},
        by_item=by_item, quote=quote, defenses=defaultdict(list))
    props = [{"property": p["property"], "items": set(p["items"])}
             for p in json.load(open(groups_path, encoding="utf-8"))["properties"]]
    DATA_DIR.mkdir(exist_ok=True)

    print(f"Auditing {len(rules)} rule(s)...")
    res = audit(D, rules, props)
    for rnd in range(1, MAX_ROUNDS + 1):
        work = needs_work(res)
        n_bad = sum(len(b["bad"]) for b in res)
        print(f"  round {rnd - 1}: {n_bad} rule(s) flagged, "
              f"{sum(len(b['merges']) for b in res)} merge suggestion(s), "
              f"{sum(len(b['missing']) for b in res)} missing requirement(s)")
        if not work:
            break
        print(f"Correcting {len(work)} batch(es)...")
        correct(D, rules, work)
        res = audit(D, rules, props)
    else:
        print(f"  final: {sum(len(b['bad']) for b in res)} rule(s) still flagged")

    bad = {i: e for b in res for i, e in b["bad"].items()}
    ok = []
    for r in sorted(rules.values(), key=lambda r: r.id):
        if r.id not in bad:
            r.unmapped = list(dict.fromkeys(r.unmapped + D.defenses.get(r.id, [])))   # accepted defenses
            ok.append(r)
    dump = lambda rs: [r.model_dump(exclude_none=True) for r in rs]
    review = [{"rule": rules[i].model_dump(exclude_none=True), "issues": e, "defenses": D.defenses.get(i, [])}
              for i, e in sorted(bad.items())]
    out = {"rules": dump(r for r in ok if r.conditions),
           "unconditional": dump(r for r in ok if not r.conditions),
           "review": review,
           "missing": [m.model_dump() for b in res for m in b["missing"]],
           "mergeable": [g for b in res for g in b["merges"]],
           "schema_gaps": schema_gaps(ok)}
    RULES_VALIDATED_FILE.write_text(json.dumps(out, indent=2))
    print(f"  Wrote {len(out['rules'])} validated rule(s) (+{len(out['unconditional'])} unconditional), "
          f"{len(review)} in review, {len(out['missing'])} missing requirement(s) → {RULES_VALIDATED_FILE}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rules",         nargs="?", default=str(RULES_DRAFT_FILE))
    p.add_argument("unconditional", nargs="?", default=str(RULES_UNCONDITIONAL_FILE))
    p.add_argument("parts",         nargs="?", default=str(PARTS_FILE))
    p.add_argument("sentences",     nargs="?", default=str(SENTENCES_FILE))
    p.add_argument("tsa",           nargs="?", default=str(TSA_ITEMS_FILE))
    p.add_argument("groups",        nargs="?", default=str(GROUPINGS_FILE))
    a = p.parse_args()
    for f in (a.rules, a.unconditional, a.parts, a.sentences, a.tsa, a.groups):
        if not Path(f).exists():
            sys.exit(f"File not found: {f} (run step3 first)")
    main(*map(Path, (a.rules, a.unconditional, a.parts, a.sentences, a.tsa, a.groups)))