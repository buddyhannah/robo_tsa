"""Shared models, small helpers, and the caching LLM Step class."""
import hashlib, itertools, json, re, sys
from collections import defaultdict
from pathlib import Path
from typing import Literal, Optional, Union

from pydantic import BaseModel, Field, model_validator, ValidationInfo
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_core.messages import HumanMessage, SystemMessage

from robo_tsa.utils.config import ATTRIBUTES_FILE, CACHE_DIR, LLM_SPEC


# ═══════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════════
MODEL = LLM_SPEC

NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}

Kind = Literal["bag_rule", "bag_exception", "bag_implication", "advise"]
Ctx  = Literal["checked", "carry_on", "unclear", "not_applicable", "both"]

FLIP = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "=": "!=", "!=": "="}
BAGS = ("carry_on", "checked")


# ═══════════════════════════════════════════════════════════════════════
# SCHEMA
# ═══════════════════════════════════════════════════════════════════════
def load_schema(path=ATTRIBUTES_FILE) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"Attribute schema not found: {path}")
    return json.load(open(path, encoding="utf-8"))

SCHEMA = load_schema()


# ═══════════════════════════════════════════════════════════════════════
# EXCEPTIONS
# ═══════════════════════════════════════════════════════════════════════
class StepFailure(RuntimeError):
    def __init__(self, step_name, failed_keys, total):
        self.step_name, self.failed_keys, self.total = step_name, failed_keys, total
        preview = failed_keys[:5]
        more = "" if len(failed_keys) <= 5 else f" (+{len(failed_keys) - 5} more)"
        super().__init__(
            f"[{step_name}] {len(failed_keys)}/{total} call(s) failed. "
            f"Successful results have been cached; re-run to retry only the failures. "
            f"Failed keys: {preview}{more}"
        )

class AttributionError(ValueError):
    pass

class EmptySentenceError(ValueError):
    def __init__(self, sentence_id, sentence_text, batch_ids):
        self.sentence_id, self.sentence_text, self.batch_ids = \
            sentence_id, sentence_text, batch_ids
        super().__init__(
            f"Model returned zero parts for sentence {sentence_id!r} "
            f"(batch: {batch_ids}).\nSentence text: {sentence_text[:200]!r}"
        )


# ═══════════════════════════════════════════════════════════════════════
# UTILITIES
# ═══════════════════════════════════════════════════════════════════════
_DECODER = json.JSONDecoder()


def strip_fences_and_parse(text: str) -> dict:
    """First JSON object in a model reply.

    Tolerates code fences, prose before the object, and trailing text. An empty reply raises a readable ValueError.
    """
    text = re.sub(r"```(?:json)?", "", text or "", flags=re.I)
    start = text.find("{")
    if start == -1:
        raise ValueError(f"no JSON object in model output: {text.strip()[:200]!r}")
    return _DECODER.raw_decode(text[start:])[0]   # ignores anything after the object


def digest(*parts) -> str:
    return hashlib.sha1(
        json.dumps(parts, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]


def numbers_in(text: str) -> set:
    nums = {float(m.replace(",", ""))
            for m in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}
    return nums | {float(NUMBER_WORDS[w])
                   for w in re.findall(r"[a-z]+", text.lower())
                   if w in NUMBER_WORDS}


REPAIR_SUFFIX = """

## REPAIR MODE
Your previous response failed validation. The error below tells you what went wrong.
Fix the fields that caused the error and return the corrected JSON object
in the same shape.
"""


# ═══════════════════════════════════════════════════════════════════════
# PYDANTIC MODELS
# ═══════════════════════════════════════════════════════════════════════
class Part(BaseModel):
    id: str
    items: list[str]
    quote: str
    kind: Kind
    context: Ctx
    preconditions: list[str] = Field(default_factory=list)
    statement: str

class RawPart(BaseModel):
    src: str
    quote: str
    kind: Kind
    context: Ctx
    preconditions: list[str] = Field(default_factory=list)
    statement: str

class Classification(BaseModel):
    parts: list[RawPart]

class Condition(BaseModel):
    attr: Optional[str] = None
    op: Optional[Literal["<", "<=", "=", ">=", ">", "!=", "in"]] = None
    value: Union[bool, float, str, list[str], None] = None
    unit: Optional[str] = None
    scope: Literal["item", "bag", "passenger"] = "item"
    agg: Optional[Literal["sum", "count", "max"]] = None
    ref: Optional[str] = None
    negate: Optional[bool] = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_op(cls, d):
        if isinstance(d, dict) and d.get("op") == "==":
            d = {**d, "op": "="}
        return d

    @model_validator(mode="after")
    def _check_shape(self):
        if (self.ref is None) == (self.attr is None):
            raise ValueError("condition needs either `ref` or `attr`+`op`+`value`")
        if self.ref is not None:
            if self.op is not None or self.value is not None:
                raise ValueError("a `ref` stands alone: no `op`/`value` next to it")
            return self
        if not re.fullmatch(r"[a-z][a-z0-9_]*", self.attr):
            raise ValueError(f"`attr` must be a snake_case property name, got {self.attr!r}")
        if self.attr not in SCHEMA["attributes"]:
            raise ValueError(
                f"`attr` {self.attr!r} is not in ALLOWED ATTRIBUTES. "
                f"Use a schema attribute or put the detail in `unmapped`."
            )
        if self.op is None or self.value is None:
            raise ValueError("attribute condition needs `op` and `value`")
        if (self.op == "in") != isinstance(self.value, list):
            raise ValueError("`in` takes a list; every other op takes a single value")
        if self.negate and self.op != "in":
            raise ValueError("`negate` is only for refs and `in`")
        if self.scope == "item":
            self.agg = None
        elif self.agg is None:
            self.agg = "sum"
        return self

class Rule(BaseModel):
    id: str
    action: Literal["forbid", "unconditional_permit", "permit_only_if"]
    items: list[str]
    context: Literal["checked", "carry_on", "both"]
    conditions: list[Condition] = Field(default_factory=list)
    unmapped: list[str] = Field(default_factory=list)
    evidence: list[str]

    @model_validator(mode="after")
    def _check_action_shape(self):
        if self.action == "unconditional_permit":
            if self.conditions:
                raise ValueError(
                    "unconditional_permit must have conditions=[]. If the permission "
                    "depends on conditions, change the action to permit_only_if; if the "
                    "text is an exemption from another rule, keep conditions=[] and put "
                    "the detail in `unmapped`.")
        elif self.action == "permit_only_if":
            if not self.conditions:
                raise ValueError(
                    "permit_only_if needs at least one condition. With no condition use "
                    "unconditional_permit (always allowed) or forbid (never allowed).")
        return self

class Extraction(BaseModel):
    rules: list[Rule]

    @model_validator(mode="after")
    def _check_evidence(self, info: ValidationInfo):
        """Reject evidence ids / item ids that aren't in this batch.

        `valid_sentence_ids` and `valid_items` come from Step.run via
        model_validate(..., context={...}). Checks are skipped when absent.
        """
        ctx = info.context or {}
        valid_ids   = ctx.get("valid_sentence_ids")
        valid_items = ctx.get("valid_items")

        ev_errors, it_errors = [], []
        if valid_ids is not None:
            valid_ids = set(valid_ids)
            for r in self.rules:
                for e in r.evidence:
                    if e not in valid_ids:
                        ev_errors.append(f"rule {r.id}: evidence {e!r}")
        if valid_items is not None:
            valid_items = set(valid_items)
            for r in self.rules:
                for i in r.items:
                    if i not in valid_items:
                        it_errors.append(f"rule {r.id}: item {i!r}")

        if ev_errors or it_errors:
            parts = []
            if ev_errors:
                parts.append(
                    f"Evidence errors (use BASE sentence ids like 's001', "
                    f"never 's001.1'): valid={sorted(valid_ids)}; got {ev_errors[:5]}")
            if it_errors:
                parts.append(
                    f"Item errors (copy from 'applies to'): valid={sorted(valid_items)}; "
                    f"got {it_errors[:5]}")
            raise ValueError(" | ".join(parts))
        return self


# ═══════════════════════════════════════════════════════════════════════
# CONDITION HELPERS
# ═══════════════════════════════════════════════════════════════════════
def _all_conditions(r):
    return r.conditions

def normalize(r):
    """Boolean-attr written as a ref becomes an attribute test; duplicate conditions are dropped."""
    for c in _all_conditions(r):
        a = SCHEMA["attributes"].get(c.ref or "")
        if a and a["type"] == "boolean":
            c.attr, c.op, c.value, c.ref = c.ref, "=", True, None
    r.conditions = list({c.model_dump_json(): c for c in r.conditions}.values())
    return r


def contradictory(conds):
    """True if the conditions can never all hold (same attribute = two values, ref and not-ref)."""
    eq, refs = {}, {}
    for c in conds:
        if c.ref:
            if refs.setdefault(c.ref, bool(c.negate)) != bool(c.negate):
                return True
        elif c.op == "=" and eq.setdefault((c.attr, c.scope, c.agg), c.value) != c.value:
            return True
    return False


def negate(c):
    n = c.model_copy(deep=True)
    if n.ref is not None or n.op == "in":
        n.negate = None if n.negate else True
    elif isinstance(n.value, bool):
        n.op, n.value = "=", (n.value != (n.op == "="))
    else:
        n.op = FLIP[n.op]
    return n


# ═══════════════════════════════════════════════════════════════════════
# FORMATTING
# ═══════════════════════════════════════════════════════════════════════
def fmt_attributes(attrs):
    if not attrs:
        return "(none)"
    groups = {}
    for n, a in attrs.items():
        groups.setdefault(a.get("group", "other"), []).append((n, a))
    out = []
    for g, rows in groups.items():
        out.append(f"### {g}")
        for n, a in rows:
            t = a["type"]
            if t == "enum":
                t = "one of: " + ", ".join(a.get("values", []))
            elif t == "boolean":
                t = "true/false"
            unit = f"; unit: {' or '.join(a['unit'])}" if a.get("unit") else ""
            out.append(f"- {n} ({t}{unit}): {a['description']}")
    return "\n".join(out)


def usable_refs(defs):
    """Only definitions with a `formal` body can be used as a {"ref": ...} condition."""
    return {n: d for n, d in (defs or {}).items() if "formal" in d}


def fmt_refs(refs):
    refs = usable_refs(refs)
    if not refs:
        return "(none)"
    return "\n".join(f"- {n}: {d['meaning']}" for n, d in refs.items())


# ═══════════════════════════════════════════════════════════════════════
# ATOM DECOMPOSITION / PERMIT COMPILER / MERGE
# ═══════════════════════════════════════════════════════════════════════
def to_atoms(rules):
    return [(i, b, r) for r in rules for i in r.items
            for b in (BAGS if r.context == "both" else (r.context,))]

def compile_permits(rules):
    """rules -> [(item, bag, forbid Rule)]; no permit survives."""
    atoms = to_atoms(rules)
    forbids, only_if = defaultdict(list), defaultdict(list)
    for item, bag, r in atoms:
        if r.action == "forbid":
            forbids[(item, bag)].append(r.model_copy(deep=True))
        elif r.action == "permit_only_if":
            only_if[(item, bag)].append(r)
    out = [(i, b, f) for (i, b), fs in forbids.items() for f in fs]
    for (item, bag), ps in only_if.items():
        ev = sorted({e for p in ps for e in p.evidence})
        um = sorted({u for p in ps for u in p.unmapped})
        src_id = min((p.id for p in ps if p.id), default="")   # keep the permit's id
        for pick in itertools.product(*[p.conditions for p in ps]):
            out.append((item, bag, Rule(id=src_id, action="forbid", items=[item], context=bag,
                                        conditions=[negate(c) for c in pick],
                                        unmapped=um, evidence=ev)))
    return out

def _merge_groups(atoms):
    """Merge identical rules across items and bags -> [(rule, source ids)]."""
    by = {}
    for item, bag, r in atoms:
        e = by.setdefault(r.model_dump_json(exclude={"id", "items", "context", "evidence"}),
                          {"rule": r, "bags": defaultdict(set), "ev": set(), "ids": defaultdict(set)})
        e["bags"][item].add(bag)
        e["ev"].update(r.evidence)
        if r.id:
            e["ids"][item].add(r.id)
    out = []
    for e in by.values():
        groups = defaultdict(list)
        for item, bags in e["bags"].items():
            groups[frozenset(bags)].append(item)
        for bags, items in groups.items():
            rule = e["rule"].model_copy(update={
                "items": sorted(items), "evidence": sorted(e["ev"]),
                "context": "both" if len(bags) == 2 else next(iter(bags))})
            out.append((rule, sorted(set().union(*(e["ids"][i] for i in items)))))
    return out

def merge_atoms(atoms):
    """Merge identical rules across items and bags; renumber ids."""
    out = [r for r, _ in _merge_groups(atoms)]
    for n, r in enumerate(out, 1):
        r.id = f"r{n:04d}"
    return out

def merge_atoms_keep_ids(atoms):
    """Like merge_atoms, but a merged rule keeps its lowest source id instead of
    being renumbered, so compiled ids match the rules JSON. Returns
    [(rule, merged_from)], merged_from = the other source ids it absorbed.
    A rule whose items end up in different bag groups is split; the extra
    parts get the id suffix _2, _3, ...
    """
    out, seen = [], defaultdict(int)
    for rule, ids in _merge_groups(atoms):
        base = ids[0] if ids else "r_unnamed"
        seen[base] += 1
        rule.id = base if seen[base] == 1 else f"{base}_{seen[base]}"
        out.append((rule, ids[1:]))
    return out


# ═══════════════════════════════════════════════════════════════════════
# THE CACHING LLM STEP
# ═══════════════════════════════════════════════════════════════════════
class Step:
    """LLM call with caching + JSON parsing + Pydantic validation, with one
    automatic repair attempt on validation failure.

    `context` (optional, per input) is forwarded to `model_validate` so that
    validators can cross-check against the batch's real sentence/item ids.
    """

    def __init__(self, name, system, human, llm, schema, repair_hint=""):
        self.name, self.schema = name, schema
        self.llm = llm
        self.system = system
        self.human = human
        self.repair_hint = repair_hint
        sig = digest(MODEL, system, human)

        self.chain = (
            ChatPromptTemplate.from_messages([("system", system), ("human", human)])
            | llm.bind(response_format={"type": "json_object"})
            | StrOutputParser()
            | RunnableLambda(strip_fences_and_parse)
        )
        self.path = CACHE_DIR / f"cache_{name}.json"
        self.cache = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.sig = sig

    def _repair_messages(self, inputs: dict, raw, error: str) -> list:
        rendered = ChatPromptTemplate.from_messages([
            ("system", self.system), ("human", self.human),
        ]).format_messages(**inputs)
        system_text = rendered[0].content
        human_text  = rendered[1].content
        prev = json.dumps(raw, indent=2) if raw is not None else \
               "(no parseable output — the previous attempt failed before producing JSON)"
        hint = f"\n\n{self.repair_hint}" if self.repair_hint else ""
        return [
            SystemMessage(system_text + REPAIR_SUFFIX),
            HumanMessage(
                f"## ORIGINAL INPUT\n{human_text}\n\n"
                f"## YOUR PREVIOUS (INVALID) OUTPUT\n{prev}\n\n"
                f"## VALIDATION ERROR\n{error}\n\n"
                f"Fix ONLY the fields that caused the error and return the corrected "
                f"JSON object in the same shape. Do not change fields that were already valid."
                f"{hint}"
            ),
        ]

    def run(self, inputs: list[dict], context: list[dict] | None = None) -> list:
        keys = [digest(self.sig, i) for i in inputs]
        ctxs = context if context is not None else [{} for _ in inputs]
        if len(ctxs) != len(keys):
            raise ValueError(f"context has {len(ctxs)} items, inputs has {len(keys)}")
        ctx_map = dict(zip(keys, ctxs))

        todo = {k: i for k, i in zip(keys, inputs) if k not in self.cache}
        if not todo:
            return [self.schema.model_validate(self.cache[k], context=ctx_map[k])
                    for k in keys]

        print(f"  [{self.name}] {len(todo)} call(s) "
              f"({len(inputs) - len(todo)} cached)")

        raw_outs = self.chain.batch(
            list(todo.values()),
            return_exceptions=True,
        )

        failures = []
        for k, raw in zip(todo, raw_outs):
            if isinstance(raw, Exception) or raw is None:
                failures.append((k, todo[k], None, f"{type(raw).__name__}: {raw}"))
                continue
            try:
                self.cache[k] = self.schema.model_validate(
                    raw, context=ctx_map[k]).model_dump()
            except Exception as e:
                failures.append((k, todo[k], raw, str(e)))

        if failures:
            print(f"  [{self.name}] repairing {len(failures)} failed item(s)...")
            repair_chain = (
                self.llm.bind(response_format={"type": "json_object"})
                | StrOutputParser()
                | RunnableLambda(strip_fences_and_parse)
            )
            repair_msgs = [self._repair_messages(inp, raw, err)
                           for _, inp, raw, err in failures]
            repair_outs = repair_chain.batch(
                repair_msgs, return_exceptions=True,
            )
            still = []
            for (k, _, _, _), raw in zip(failures, repair_outs):
                if isinstance(raw, Exception) or raw is None:
                    still.append((k, raw)); continue
                try:
                    self.cache[k] = self.schema.model_validate(
                        raw, context=ctx_map[k]).model_dump()
                except Exception as e:
                    still.append((k, e))
            failures = still

        CACHE_DIR.mkdir(exist_ok=True)
        self.path.write_text(json.dumps(self.cache))
        if failures:
            for k, o in failures:
                print(f"  ! [{self.name}] call failed "
                      f"({type(o).__name__}: {o})", file=sys.stderr)
            raise StepFailure(self.name, [k for k, _ in failures], len(todo))

        return [self.schema.model_validate(self.cache[k], context=ctx_map[k])
                for k in keys]