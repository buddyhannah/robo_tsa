#!/usr/bin/env python3
"""RAG index, design 2: natural language and logic indexed separately, linked by id.

Two ChromaDB collections in one folder (artifacts/rag/split_gte):
  tsa_nl     one chunk per TSA item: the scraped TSA text only (name, verdicts,
             notes, disclaimer). metadata.rule_ids links it to its logic chunks.
  tsa_logic  one chunk per compiled rule (836, rules.json ids). The embedded text
             is an English rendering of the rule ("Forbid knives, ... in carry-on
             bags when blunt = false."); the ASP block is looked up from rules.lp
             by rule id when building the prompt.

Retrieval (retrieve): for each sub-query (one item mention), search tsa_nl, then
map each hit to its rules by id (no embedding); with direct_logic=True, also
search tsa_logic with the sub-query. Results are taken round-robin over
sub-queries and fitted to the token budget.

Build / inspect:
  python -m robo_tsa.rag.split_index --rebuild
  python -m robo_tsa.rag.split_index --eval [--direct-logic]   # splitter decomposition
"""
from __future__ import annotations

import argparse, glob, json, re, shutil
from collections import defaultdict
from functools import lru_cache

from langchain_core.documents import Document

from robo_tsa.answer_questions import step2_asp_query as step2
from robo_tsa.baselines.llm_kb import rule_blocks
from robo_tsa.extract_asp.extract_common import SCHEMA
from robo_tsa.extract_asp.step4_compile_asp import _slug_from_entry, load_tsa
from robo_tsa.rag.combined_index import EMBED_MODEL, approx_tokens, embeddings, gold_items, segments
from robo_tsa.utils.config import GOLDEN_RULES, PROJECT_ROOT, TSA_ITEMS_FILE
from robo_tsa.utils.ids import asp_const as const

INDEX_DIR = PROJECT_ROOT / "artifacts" / "rag" / "split_gte"   # MiniLM index stays in rag/split
NL_COLLECTION, LOGIC_COLLECTION = "tsa_nl", "tsa_logic"
BAG_NAME = {"carry_on": "carry-on", "checked": "checked", "both": "carry-on and checked"}
OPS = {"=": "=", "==": "=", "!=": "≠", ">": ">", ">=": "≥", "<": "<", "<=": "≤"}


@lru_cache(maxsize=1)
def rules_by_id() -> dict:
    return step2.load_rules_by_id(SCHEMA)


@lru_cache(maxsize=1)
def item_names() -> dict:
    """item id -> TSA display name."""
    out = {}
    for e in load_tsa(TSA_ITEMS_FILE):
        slug = _slug_from_entry(e)
        if slug:
            out.setdefault(const(slug), e["item"])
    return out


def _cond(c: dict) -> str:
    if "ref" in c:
        meaning = SCHEMA.get("definitions", {}).get(c["ref"], {}).get("meaning", c["ref"])
        return ("NOT " if c.get("negate") else "") + f"{c['ref']} ({meaning})"
    unit = f" {c['unit']}" if c.get("unit") else ""
    attr = f"{c['agg']} of {c['attr']}" if c.get("agg") else c["attr"]
    return f"{attr} {OPS.get(c['op'], c['op'])} {c['value']}{unit}"


def render_rule(r: dict) -> str:
    """English rendering of a compiled rule (what gets embedded for tsa_logic)."""
    names = item_names()
    items = ", ".join(names.get(const(t), t.replace("_", " ")) for t in r["items"])
    bag = BAG_NAME.get(r["context"], r["context"])
    if r["action"] == "unconditional_permit":
        return f"TSA: {items} allowed in {bag} bags."
    text = f"Forbid {items} in {bag} bags"
    if r.get("conditions"):
        text += " when " + " AND ".join(_cond(c) for c in r["conditions"])
    text += "."
    if r.get("unmapped"):
        text += " Note: " + "; ".join(r["unmapped"])
    return text


def build_nl_documents() -> list[Document]:
    by_item = defaultdict(list)
    for rid, r in rules_by_id().items():
        for t in r["items"]:
            by_item[const(t)].append(rid)
    docs, seen = [], set()
    for e in load_tsa(TSA_ITEMS_FILE):
        slug = _slug_from_entry(e)
        if not slug or const(slug) in seen:
            continue
        item = const(slug)
        seen.add(item)
        lines = [f"{e['item']}: carry-on {e.get('carry_on') or '-'}, checked {e.get('checked') or '-'}."]
        lines += e.get("notes", [])
        if e.get("disclaimer"):
            lines.append(e["disclaimer"])
        docs.append(Document(id=item, page_content="\n".join(lines), metadata={
            "item": item, "name": e["item"], "url": e.get("url") or "",
            "rule_ids": ",".join(sorted(by_item.get(item, [])))}))
    return docs


def build_logic_documents() -> list[Document]:
    return [Document(id=rid, page_content=render_rule(r), metadata={
                "rule_id": rid, "action": r["action"], "context": r["context"],
                "items": ",".join(const(t) for t in r["items"]),
                "evidence": ",".join(r.get("evidence", []))})
            for rid, r in rules_by_id().items()]


def build_index(rebuild: bool = False):
    """(tsa_nl, tsa_logic) Chroma collections, building them first if needed."""
    from langchain_chroma import Chroma
    if rebuild and INDEX_DIR.exists():
        shutil.rmtree(INDEX_DIR)
    stores = []
    for name, build in ((NL_COLLECTION, build_nl_documents), (LOGIC_COLLECTION, build_logic_documents)):
        store = Chroma(collection_name=name, embedding_function=embeddings(),
                       persist_directory=str(INDEX_DIR), collection_metadata={"hnsw:space": "cosine"})
        if store._collection.count() == 0:
            docs = build()
            store.add_documents(docs, ids=[d.id for d in docs])
        stores.append(store)
    return tuple(stores)


def compact_block(rule_id: str, keep_items: set[str]) -> str:
    """rules.lp block for a rule, keeping only the ritem/2 lines of `keep_items`
    (the 3-1-1 rule alone lists 56 items); the dropped count is noted."""
    blocks, _ = rule_blocks(GOLDEN_RULES)
    lines = blocks[rule_id].splitlines()
    ritems = [l for l in lines if l.startswith("ritem(")]
    kept = [l for l in ritems if l[len(f"ritem({rule_id},"):-2] in keep_items]
    out = [l for l in lines if not l.startswith("ritem(") or l in kept]
    if len(kept) < len(ritems):
        out.append(f"% ... and {len(ritems) - len(kept)} more ritem/2 lines for other items")
    return "\n".join(out)


def definitions_for(rule_ids) -> list[str]:
    blocks, defs = rule_blocks(GOLDEN_RULES)
    refs = sorted({d for r in rule_ids for d in re.findall(r"rc_ref\([^,]+,\d+,([a-z0-9_]+),", blocks[r])})
    return [defs[d] for d in refs if d in defs]


def retrieve(stores, queries: list[str], token_limit: int, per_query: int = 3,
             direct_logic: bool = False, k_logic: int = 2) -> dict:
    """Retrieve for each sub-query, round-robin, within the token budget.

    Returns {"items": [item ids], "rules": [rule ids], "item_rules": {item: [rule ids]},
             "direct_rules": [rule ids found by the logic search], "context": prompt text}.
    """
    nl, logic = stores
    nl_hits = [nl.similarity_search(q, k=per_query) for q in queries]
    lg_hits = [logic.similarity_search(q, k=k_logic) for q in queries] if direct_logic else []

    items, item_rules, direct, used = [], {}, [], 0
    blocks_nl = {}
    for rank in range(max(per_query, k_logic if direct_logic else 0)):
        for i in range(len(queries)):
            if rank < len(nl_hits[i]):
                d = nl_hits[i][rank]
                item = d.metadata["item"]
                if item not in item_rules:
                    rids = [r for r in d.metadata["rule_ids"].split(",") if r]
                    cost = approx_tokens(d.page_content) + sum(approx_tokens(compact_block(r, {item})) for r in rids)
                    if used + cost <= token_limit:
                        items.append(item)
                        item_rules[item] = rids
                        blocks_nl[item] = d.page_content
                        used += cost
            if direct_logic and rank < len(lg_hits[i]):
                rid = lg_hits[i][rank].metadata["rule_id"]
                if rid not in direct and not any(rid in v for v in item_rules.values()):
                    cost = approx_tokens(lg_hits[i][rank].page_content) + 60
                    if used + cost <= token_limit:
                        direct.append(rid)
                        used += cost

    item_rule_ids = {r for rids in item_rules.values() for r in rids}
    direct = [r for r in direct if r not in item_rule_ids]   # already shown under its item
    keep = set(items)
    sections, shown = [], set()
    for item in items:
        new = [r for r in item_rules[item] if r not in shown]
        shown.update(new)
        logic_txt = "\n".join(compact_block(r, keep) for r in new) or "(no rules beyond those shown above)"
        sections.append(f"### {item_names().get(item, item)} ({item})\n"
                        f"TSA text:\n{blocks_nl[item]}\nRules (ASP):\n{logic_txt}")
    if direct:
        rb = rules_by_id()
        sections.append("### Other matching rules\n" + "\n".join(
            f"{render_rule(rb[r])}\n{compact_block(r, keep | {const(t) for t in rb[r]['items'][:3]})}"
            for r in direct))
    all_rules = sorted(shown | set(direct))
    defs = definitions_for(all_rules)
    if defs:
        sections.insert(0, "### Definitions used by the rules\n" + "\n\n".join(defs))
    return {"items": items, "rules": all_rules, "item_rules": item_rules,
            "direct_rules": direct, "context": "\n\n".join(sections)}


def gold_rules(scenario: dict) -> set[str]:
    """Rules about the gold items in their gold bags (what retrieval should surface)."""
    want = {(const(it.get("type") or it["types"][0]), it["bag"]) for it in scenario["items"]}
    out = set()
    for rid, r in rules_by_id().items():
        bags = ("carry_on", "checked") if r["context"] == "both" else (r["context"],)
        if any((const(t), b) in want for t in r["items"] for b in bags):
            out.add(rid)
    return out


def _eval(stores, token_limit: int, direct_logic: bool) -> None:
    qs = [q for f in sorted(glob.glob(str(PROJECT_ROOT / "test/test_questions/*.json")))
          for q in json.load(open(f))["questions"]]
    hi = ti = hr = tr = full = 0
    toks = []
    for q in qs:
        res = retrieve(stores, segments(q["question_nl"]), token_limit, direct_logic=direct_logic)
        g, gr = gold_items(q["scenario"]), gold_rules(q["scenario"])
        hi += len(g & set(res["items"])); ti += len(g); full += g <= set(res["items"])
        hr += len(gr & set(res["rules"])); tr += len(gr)
        toks.append(approx_tokens(res["context"]))
    print(f"splitter decomposition, direct_logic={direct_logic}, budget {token_limit}: "
          f"item recall {hi / ti:.1%} | all items {full}/{len(qs)} | rule recall {hr / tr:.1%} | "
          f"context tokens mean {sum(toks) / len(toks):.0f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Build / evaluate the split (NL + logic) RAG index.")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--direct-logic", action="store_true")
    p.add_argument("--token-limit", type=int, default=4000)
    a = p.parse_args()
    stores = build_index(a.rebuild)
    print(f"{stores[0]._collection.count()} NL chunks, {stores[1]._collection.count()} logic chunks "
          f"in {INDEX_DIR} ({EMBED_MODEL})")
    if a.eval:
        _eval(stores, a.token_limit, a.direct_logic)
