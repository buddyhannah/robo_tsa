"""Baseline: LLM as officer, given the KB rules that apply (ported from the Nov 18
scripts/run_prompt_eval.py).

The LLM gets the few-shot officer prompt, the rules.lp blocks for the item types in the
gold scenario (plus the definitions they reference), the gold item ids, and the
question. It answers with ASP-style atoms, e.g. `forbidden(rum_1,checked).`

This is oracle retrieval: the rules are picked from the gold item types, so it is an
upper bound for a retrieval baseline that has to find the rules itself.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from robo_tsa.baselines.base import Baseline
from robo_tsa.utils.config import GOLDEN_RULES, build_chat_model

PROMPT_FILE = Path(__file__).resolve().parents[1] / "extract_asp" / "officer_prompt.md"

ATOM = re.compile(r"\b(allowed|forbidden|undetermined)\(\s*([a-z0-9_]+)\s*,\s*(carry_on|checked)\s*\)")


def load_prompt(path: Path = PROMPT_FILE) -> str:
    text = path.read_text(encoding="utf-8")
    body = text.split('"""', 2)[1] if text.count('"""') >= 2 else text
    return body.strip()


@lru_cache(maxsize=1)
def rule_blocks(rules_lp: Path = GOLDEN_RULES):
    """rules.lp -> {rule_id: block text}, {definition name: block text}."""
    rules, defs, cur, name, kind = {}, {}, [], None, None

    def flush():
        if name:
            (rules if kind == "rule" else defs)[name] = "\n".join(cur)

    for line in Path(rules_lp).read_text().splitlines() + [""]:
        if not line.strip():
            flush()
            cur, name, kind = [], None, None
            continue
        if re.match(r"% [a-z0-9_]+: ", line):            # each definition starts with "% name: meaning"
            flush()
            cur, name, kind = [], line[2:line.index(":")], "def"
        elif line.startswith("rule(") and name is None:
            name, kind = line[5:line.index(")")], "rule"
        if name or line.startswith("rule("):
            cur.append(line)
    return rules, defs


def kb_for(types: set[str]) -> str:
    """The rule blocks that mention any of `types`, preceded by the definitions they use."""
    rules, defs = rule_blocks()
    keep = [b for rid, b in rules.items() if any(f"ritem({rid},{t})." in b for t in types)]
    refs = {r for b in keep for r in re.findall(r"rc_ref\([^,]+,\d+,([a-z0-9_]+),", b)}
    return "\n\n".join([defs[r] for r in sorted(refs) if r in defs] + keep)


def user_message(question: str, scenario: dict) -> str:
    items = ", ".join(f"{it['id']} ({it['type']})" for it in scenario["items"])
    types = {it["type"] for it in scenario["items"]}
    return (f"## KB (the complete set of rules that apply)\n{kb_for(types)}\n\n"
            f"## Item ids (use exactly these in your answer)\n{items}\n\n"
            f"## Passenger question\n{question}\n\n"
            "Answer in the Output format of the examples.")


def parse_verdicts(text: str) -> dict[str, str]:
    """{item id: verdict}; the first atom per item wins."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    out: dict[str, str] = {}
    for verdict, item, _bag in ATOM.findall(text):
        out.setdefault(item, verdict)
    return out


class LLMKBBaseline(Baseline):
    name = "llm_kb"

    def __init__(self):
        self._llm = None
        self.system = load_prompt()

    @property
    def llm(self):
        if self._llm is None:
            self._llm = build_chat_model()
        return self._llm

    def answer(self, question, item, env):
        scenario = item.get("scenario")
        if not scenario:
            return {"answer": None, "formal": None, "meta": {},
                    "error": "llm_kb needs the gold scenario (item types and ids)"}
        try:
            text = str(self.llm.invoke([("system", self.system),
                                        ("human", user_message(question, scenario))]).content)
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
            return {"answer": text, "formal": {"verdicts": parse_verdicts(text)},
                    "meta": {"kb_types": sorted({it["type"] for it in scenario["items"]})},
                    "error": None}
        except Exception as e:
            return {"answer": None, "formal": None, "meta": {}, "error": f"{type(e).__name__}: {e}"}
