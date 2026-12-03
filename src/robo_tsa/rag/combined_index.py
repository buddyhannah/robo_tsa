#!/usr/bin/env python3
"""RAG index, design 1: logic and natural language embedded together.

One ChromaDB document per TSA item. Its text holds both representations of
that item:
  - natural language: the scraped TSA entry (name, carry-on/checked verdicts,
    notes, disclaimer), from tsa_all.json
  - logic: the compiled ASP rules that mention the item (rules.lp blocks, plus
    the definitions they reference)
and is embedded as one vector with gte-base-en-v1.5 (8192-token input,
normalized, cosine).
Rule ids are the rules.json ids (step4 keeps them), so `rule_ids` in the
metadata links a document to rules.json and rules.lp.

Build / inspect:
  python -m robo_tsa.rag.combined_index --rebuild           # build artifacts/rag/combined_gte
  python -m robo_tsa.rag.combined_index --eval              # retrieval recall on the test set
"""
from __future__ import annotations

import argparse, glob, json, re, shutil
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from langchain_core.documents import Document

from robo_tsa.answer_questions import step2_asp_query as step2
from robo_tsa.baselines.llm_kb import rule_blocks
from robo_tsa.extract_asp.extract_common import SCHEMA
from robo_tsa.extract_asp.step4_compile_asp import _slug_from_entry, load_tsa
from robo_tsa.utils.config import GOLDEN_RULES, PROJECT_ROOT, TSA_ITEMS_FILE
from robo_tsa.utils.ids import asp_const as const

EMBED_MODEL = "Alibaba-NLP/gte-base-en-v1.5"   # 8192 tokens; all-MiniLM-L6-v2 cut 59% of docs at 256
INDEX_DIR = PROJECT_ROOT / "artifacts" / "rag" / "combined_gte"   # MiniLM index stays in rag/combined
COLLECTION = "tsa_combined"
CHARS_PER_TOKEN = 4          # rough token estimate for the context budget


def approx_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN + 1


@lru_cache(maxsize=1)
def embeddings():
    import torch
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL,
                                 model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu",
                                               "trust_remote_code": True},
                                 encode_kwargs={"normalize_embeddings": True})


def build_documents() -> list[Document]:
    """One Document per TSA item: natural-language entry + its ASP rules."""
    rules_by_id = step2.load_rules_by_id(SCHEMA)
    by_item = defaultdict(list)
    for rid, r in rules_by_id.items():
        for t in r["items"]:
            by_item[const(t)].append(rid)
    blocks, defs = rule_blocks(GOLDEN_RULES)

    docs, seen = [], set()
    for e in load_tsa(TSA_ITEMS_FILE):
        slug = _slug_from_entry(e)
        if not slug:
            continue
        item = const(slug)
        if item in seen:                       # keep the first entry per item id
            continue
        seen.add(item)
        rids = sorted(by_item.get(item, []))
        rule_text = [blocks[r] for r in rids if r in blocks]
        refs = sorted({d for b in rule_text for d in re.findall(r"rc_ref\([^,]+,\d+,([a-z0-9_]+),", b)})
        nl = [f"Item: {e['item']} ({item})",
              "Natural language (TSA):",
              f"  Carry-on: {e.get('carry_on') or '-'} | Checked: {e.get('checked') or '-'}"]
        nl += [f"  Note: {n}" for n in e.get("notes", [])]
        if e.get("disclaimer"):
            nl.append(f"  Disclaimer: {e['disclaimer']}")
        logic = ["Logic (ASP rules):"] + [defs[d] for d in refs if d in defs] + rule_text
        docs.append(Document(
            id=item,
            page_content="\n".join(nl + logic),
            metadata={"item": item, "name": e["item"], "carry_on": e.get("carry_on") or "",
                      "checked": e.get("checked") or "", "url": e.get("url") or "",
                      "rule_ids": ",".join(rids), "n_rules": len(rids)},
        ))
    return docs


def build_index(rebuild: bool = False):
    """Load the persistent Chroma collection, building it first if needed."""
    from langchain_chroma import Chroma
    if rebuild and INDEX_DIR.exists():
        shutil.rmtree(INDEX_DIR)
    store = Chroma(collection_name=COLLECTION, embedding_function=embeddings(),
                   persist_directory=str(INDEX_DIR),
                   collection_metadata={"hnsw:space": "cosine"})
    if store._collection.count() == 0:
        docs = build_documents()
        store.add_documents(docs, ids=[d.id for d in docs])
    return store


def segments(question: str) -> list[str]:
    """Split a question into item mentions (clauses on , ; . ? ! and/also/plus).

    Most test questions name 3-5 items; one embedding of the whole question lands
    between them and finds one or two (item recall 34.5% at a 4000-token budget).
    Retrieving per segment brings it to 88.3%.
    """
    parts = re.split(r"[,;.?!]|\band\b|\balso\b|\bplus\b", question, flags=re.I)
    return [p.strip() for p in parts if len(p.split()) >= 2] or [question]


def retrieve(store, question: str, token_limit: int, per_segment: int = 3,
             decompose: bool = True) -> list[tuple[Document, float]]:
    """Documents for a question within the token budget, as (document, similarity) pairs.

    decompose=True: top `per_segment` hits for each segment of the question, taken
    round-robin (every segment's best hit first), skipping duplicates and documents
    that no longer fit the budget. decompose=False: plain top-k on the whole question.
    """
    queries = segments(question) if decompose else [question]
    k = per_segment if decompose else 50
    ranked = [store.similarity_search_with_score(q, k=k) for q in queries]  # score = cosine distance
    picked, seen, used = [], set(), 0
    for rank in range(k):
        for hits in ranked:
            if rank >= len(hits):
                continue
            doc, dist = hits[rank]
            if doc.id in seen:
                continue
            cost = approx_tokens(doc.page_content)
            if used + cost > token_limit:
                continue
            seen.add(doc.id)
            picked.append((doc, 1.0 - dist))
            used += cost
    return picked


def gold_items(scenario: dict) -> set[str]:
    return {const(it.get("type") or it["types"][0]) for it in scenario["items"]}


def _eval(store, token_limit: int) -> None:
    """Retrieval recall against each test question's gold item types."""
    qs = [q for f in sorted(glob.glob(str(PROJECT_ROOT / "test/test_questions/*.json")))
          for q in json.load(open(f))["questions"]]
    hit_items = total_items = full = 0
    n_docs = []
    for q in qs:
        gold = gold_items(q["scenario"])
        got = {d.metadata["item"] for d, _ in retrieve(store, q["question_nl"], token_limit)}
        hit_items += len(gold & got)
        total_items += len(gold)
        full += gold <= got
        n_docs.append(len(got))
    print(f"{len(qs)} questions | token budget {token_limit} | docs retrieved per question: "
          f"mean {sum(n_docs) / len(n_docs):.1f}, min {min(n_docs)}, max {max(n_docs)}")
    print(f"item recall {hit_items}/{total_items} = {hit_items / total_items:.1%} | "
          f"questions with every gold item retrieved {full}/{len(qs)} = {full / len(qs):.1%}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Build / evaluate the combined (logic + natural language) RAG index.")
    p.add_argument("--rebuild", action="store_true", help="delete and rebuild the index")
    p.add_argument("--eval", action="store_true", help="retrieval recall on test/test_questions")
    p.add_argument("--token-limit", type=int, default=4000)
    a = p.parse_args()
    store = build_index(a.rebuild)
    print(f"{store._collection.count()} documents in {INDEX_DIR} (collection {COLLECTION}, {EMBED_MODEL})")
    if a.eval:
        _eval(store, a.token_limit)
