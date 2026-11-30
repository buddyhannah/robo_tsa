"""Verdict-level scoring for run_qa_eval.py (ported from the Nov 18 eval_direct.py /
eval_parser.py, which produced the question/item accuracy on the slides).

Gold verdicts: clingo on the gold scenario (the answer key the test sets were built with).
Any baseline's plain-English answer is transcribed into one verdict per gold item
(convert_answer); a baseline that produces its own verdicts is scored on them directly:
by item id when it used the gold ids (score_ids), or by (type, bag) when it picked its
own ids, as the NeSy parser does (score_triples).

Metrics: question_correct (every gold verdict reproduced, nothing extra),
items_matched / items_total.
"""
from __future__ import annotations

import json, re
from functools import lru_cache

from robo_tsa.answer_questions import step2_asp_query as step2
from robo_tsa.extract_asp.extract_common import SCHEMA
from robo_tsa.utils.config import GOLDEN_ENCODING, GOLDEN_RULES

VERDICTS = ("allowed", "forbidden", "undetermined")

CONVERT_SYSTEM = """You transcribe an officer's answer into JSON. You do NOT judge anything yourself.

For each item in ITEMS, read what the ANSWER says about that item in that bag and output:
- "allowed"      if the answer says it can go in that bag (with or without conditions that are met)
- "forbidden"    if the answer says it cannot go in that bag
- "undetermined" if the answer says it depends, needs more information, or does not decide it
Use only the ANSWER. If the answer does not mention an item, output "undetermined".

Return ONLY: {"verdicts": [{"item": "<item id>", "verdict": "allowed|forbidden|undetermined"}]}
with exactly one entry per item in ITEMS."""

CONVERT_HUMAN = """QUESTION: {question}

ITEMS (id: what it is, bag):
{items}

ANSWER:
{answer}"""


def json_from(text: str):
    """Parse JSON from an LLM reply, tolerating <think> blocks and ``` fences."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
    return json.loads(text)


@lru_cache(maxsize=1)
def _rules_by_id():
    return step2.load_rules_by_id(SCHEMA)


def gold_verdicts(scenario: dict) -> list[dict]:
    """[{item, type, bag, verdict}] from clingo on the gold scenario."""
    recs, _ = step2.run(scenario, SCHEMA, _rules_by_id(), GOLDEN_ENCODING, GOLDEN_RULES)
    types = {it["id"]: it.get("type") or it["types"][0] for it in scenario["items"]}
    return [{"item": r["item"], "type": types[r["item"]], "bag": r["bag"], "verdict": r["verdict"]}
            for r in recs]


def convert_answer(llm, question: str, gold: list[dict], answer: str) -> tuple[dict, str | None]:
    """Plain-English answer -> {gold item id: verdict}. One retry if the JSON is off."""
    ids = [g["item"] for g in gold]
    if not answer:
        return {i: "missing" for i in ids}, "empty answer"
    items = "\n".join(f"- {g['item']}: {g['type'].replace('_', ' ')}, {g['bag'].replace('_', '-')}"
                      for g in gold)
    human = CONVERT_HUMAN.format(question=question, items=items, answer=answer)
    last, text = "", ""
    for _ in range(2):
        try:
            text = str(llm.invoke([("system", CONVERT_SYSTEM), ("human", human + last)]).content)
            got = {v["item"]: v["verdict"] for v in json_from(text)["verdicts"]}
            if set(got) >= set(ids) and all(got[i] in VERDICTS for i in ids):
                return {i: got[i] for i in ids}, None
            last = f"\n\nYour previous output missed items or used other words. Use exactly these ids: {ids}"
        except Exception as e:
            last = f"\n\nYour previous output was not valid JSON ({type(e).__name__}). Return only the JSON object."
    return {i: "missing" for i in ids}, f"conversion failed: {text[:200]}"


def score_ids(gold: list[dict], got: dict) -> dict:
    """Verdicts keyed by the gold item ids."""
    ok = [got.get(g["item"]) == g["verdict"] for g in gold]
    return {"question_correct": all(ok), "items_matched": sum(ok), "items_total": len(ok)}


def score_triples(gold: list[dict], scenario: dict | None, verdicts: list[dict] | None) -> dict:
    """Verdicts on items the system named itself: match by (type, bag[, verdict]).
    A parsed item may list several types; it matches a gold item of any of them."""
    types = {it["id"]: set(it.get("types") or [it.get("type")]) for it in (scenario or {}).get("items", [])}
    got = [(types.get(v["item"], set()), v["bag"], v["verdict"]) for v in verdicts or []]

    def matched(with_verdict: bool) -> int:
        used, n = set(), 0
        for g in gold:
            for k, (ts, bag, verdict) in enumerate(got):
                if k not in used and g["type"] in ts and g["bag"] == bag \
                        and (not with_verdict or g["verdict"] == verdict):
                    used.add(k)
                    n += 1
                    break
        return n

    items_matched = matched(True)
    return {"question_correct": items_matched == len(gold) == len(got),
            "items_matched": items_matched, "items_total": len(gold),
            "parse_matched": matched(False), "parsed_total": len(got)}
