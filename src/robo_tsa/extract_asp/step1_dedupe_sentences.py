#!/usr/bin/env python3
"""Step 1 (no LLM): split TSA notes into sentences and merge by shared item set.

Reads  input/tsa_all.json
Writes artifacts/sentences.json
"""
import json
import re
import sys
from pathlib import Path

from robo_tsa.utils.config import TSA_ITEMS_FILE, SENTENCES_FILE

# Split after . ! ? only when the next token looks like a new sentence.
SPLIT_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"\u201c(])')


def slugify(text: str) -> str:
    """Lowercase snake_case version of an item name, used as an id."""
    text = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
    return text or "item"


def assign_ids(items):
    used, out = set(), []
    for entry in items:
        base = slugify(entry["item"])
        iid, n = base, 2
        while iid in used:
            iid, n = f"{base}_{n}", n + 1
        used.add(iid)
        out.append(iid)
    return out


def clean(text):
    text = re.sub(r"\s+", " ", text or "").strip()
    return re.sub(r"\s+([.,;:!?])", r"\1", text)


def split_sentences(text):
    return [s for s in (clean(p) for p in SPLIT_RE.split(text or "")) if s]


def build(items):
    ids = assign_ids(items)

    sentence_map = {}
    order = 0
    for entry, iid in zip(items, ids):
        texts = list(entry.get("notes", []))
        if entry.get("disclaimer"):
            texts.append(entry["disclaimer"])
        for text in texts:
            for s in split_sentences(text):
                key = s.lower()
                rec = sentence_map.get(key)
                if rec is None:
                    rec = {"text": s, "items": [], "order": order}
                    sentence_map[key] = rec
                    order += 1
                if iid not in rec["items"]:
                    rec["items"].append(iid)

    grouped = {}
    for rec in sentence_map.values():
        item_key = frozenset(rec["items"])
        g = grouped.setdefault(item_key, {"items": rec["items"][:], "sentences": []})
        g["sentences"].append(rec)

    out = []
    for n, (item_key, g) in enumerate(
        sorted(grouped.items(), key=lambda kv: min(r["order"] for r in kv[1]["sentences"])),
        1,
    ):
        sents = sorted(g["sentences"], key=lambda r: r["order"])
        out.append({
            "id": f"s{n:03d}",
            "text": " ".join(r["text"] for r in sents),
            "count": len(item_key),
            "items": g["items"],
        })

    names = {iid: e["item"] for iid, e in zip(ids, items)}
    return {"items": names, "sentences": out}


def raw_sentence_count(items):
    n = 0
    for e in items:
        for note in e.get("notes", []):
            n += len(split_sentences(note))
        n += len(split_sentences(e.get("disclaimer", "")))
    return n


def report(data, total_raw):
    sents = data["sentences"]
    print(
        f"items: {len(data['items'])}   "
        f"raw sentences: {total_raw}   "
        f"merged entries: {len(sents)}"
    )
    print("\nlargest shared-item entries:")
    for s in sorted(sents, key=lambda s: -s["count"])[:8]:
        print(f"  x{s['count']:<3} {s['text'][:95]}")


def main():
    if not TSA_ITEMS_FILE.exists():
        print(f"✗ Missing input file: {TSA_ITEMS_FILE}")
        return

    with open(TSA_ITEMS_FILE, encoding="utf-8") as f:
        items = json.load(f)

    data = build(items)

    SENTENCES_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SENTENCES_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)

    report(data, raw_sentence_count(items))
    print(f"\nwrote {SENTENCES_FILE}")


if __name__ == "__main__":
    main()