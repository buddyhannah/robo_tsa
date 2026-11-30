#!/usr/bin/env python3
"""Evaluate the neuro-symbolic pipeline: LLM question parser -> scenario facts -> clingo.

For each question the LLM (parse_question.PARSE_SYSTEM) writes the scenario JSON, the
schema check validates it, clingo decides the verdicts, and the LLM explains clingo's
result in plain English (EXPLAIN_SYSTEM; never changes a verdict). Scoring compares clingo's
verdicts on the parsed facts with the answer key. The parser picks its own item ids, so
items are matched by (type, bag, verdict) as multisets.

Metrics per question:
  question_correct  every expected (type, bag, verdict) matched, nothing extra
  verdicts_matched  how many expected (type, bag, verdict) triples were reproduced
  parse_matched     how many expected (type, bag) pairs the parser produced
  parse_exact       parsed (type, bag) multiset equals the expected one
Timing is recorded per question; the output name carries a date_time stamp.

Usage (server must be up, e.g. vLLM on simurgh):
  uv run python scripts/eval_parser.py --model qwen-8b --run 1 --base-url http://127.0.0.1:8100/v1
"""
import argparse, os, sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, help="alias or HF id, e.g. qwen-8b")
p.add_argument("--run", type=int, default=1)
p.add_argument("--data", default="test/prompt_eval/q016_q065.json")
p.add_argument("--base-url", default="http://127.0.0.1:8100/v1")
p.add_argument("--temperature", default="0.2")
p.add_argument("--limit", type=int, default=0)
p.add_argument("--out", default="")
a = p.parse_args()

# Must be set before robo_tsa config is imported (it reads these once).
sys.path.insert(0, str(Path(__file__).parent))
from robo_tsa.utils.models import model_spec
os.environ["LLM_MODELS"] = model_spec(a.model)
os.environ["VLLM_BASE_URL"] = a.base_url
os.environ["LLM_TEMPERATURE"] = a.temperature
os.environ["CACHE_EXT"] = f"parse_eval/cache_{a.model}_run{a.run}"   # own cache per run, so runs differ

import json, platform, time
from collections import Counter
from datetime import datetime
import robo_tsa.parse_question.parse_question as pq


def triples_expected(inst):
    types = {it["id"]: it["type"] for it in inst["scenario"]["items"]}
    return [(types[v["item"]], v["bag"], v["verdict"]) for v in inst["expected"]["verdicts"]]


def triples_parsed(rec):
    if not rec["scenario"]:
        return []
    types = {it["id"]: it["types"][0] for it in rec["scenario"]["items"]}
    return [(types[x["item"]], x["bag"], x["verdict"]) for x in rec["answer"] or []]


def overlap(a, b):
    return sum((Counter(a) & Counter(b)).values())


def main():
    data = json.load(open(a.data))["instances"]
    data = data[:a.limit] if a.limit else data
    items = pq.load_items()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(a.out) if a.out else Path("artifacts/parse_eval") / f"parser_{a.model}_{Path(a.data).stem}_run{a.run}_{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"system": "neuro-symbolic (LLM parser + clingo)", "model": a.model, "llm_spec": pq.LLM_SPEC,
            "run": a.run, "temperature": float(a.temperature), "data": a.data, "host": platform.node(),
            "server": a.base_url, "started_at": datetime.now().isoformat(timespec="seconds")}
    started = time.time()
    results = []
    print(f"[{meta['started_at']}] parser {pq.LLM_SPEC} run {a.run} on {Path(a.data).name} ({len(data)} questions) -> {out}", flush=True)
    for inst in data:
        t0 = time.time()
        rec = pq.run_one({"id": inst["id"], "question": inst["question"]}, items, with_explanation=True)
        dt = time.time() - t0
        exp, got = triples_expected(inst), triples_parsed(rec)
        exp_tb = [(t, b) for t, b, _ in exp]
        got_tb = [(t, b) for t, b, _ in got]
        s = {"question_correct": bool(got) and Counter(exp) == Counter(got),
             "verdicts_matched": overlap(exp, got), "verdicts_total": len(exp),
             "parse_matched": overlap(exp_tb, got_tb), "parse_exact": Counter(exp_tb) == Counter(got_tb),
             "extra_items": max(len(got) - overlap(exp_tb, got_tb), 0),
             "needs_human": any(v == "undetermined" for _, _, v in exp),
             "flags_undetermined": any(v == "undetermined" for _, _, v in got),
             "error": rec["error"]}
        results.append({"id": inst["id"], "n_items": inst["n_items"], "seconds": round(dt, 1),
                        "question": inst["question"], "expected": exp, "got": got, "scenario": rec["scenario"],
                        "answer": rec["answer"], "explanation": rec["explanation"],
                        "warnings": rec["warnings"], "score": s})
        print(f"  {inst['id']} ({inst['n_items']}) {dt:5.1f}s  question {'OK ' if s['question_correct'] else 'no '} "
              f"verdicts {s['verdicts_matched']}/{s['verdicts_total']} parse {s['parse_matched']}/{len(exp)}"
              + (f"  ERROR {rec['error'][:80]}" if rec["error"] else ""), flush=True)
        secs = [r["seconds"] for r in results]
        timing = {"total_seconds": round(time.time() - started, 1),
                  "mean_seconds_per_question": round(sum(secs) / len(secs), 2),
                  "max_seconds_per_question": max(secs)}
        out.write_text(json.dumps({**meta, "timing": timing, "results": results}, indent=1), encoding="utf-8")
    meta["finished_at"] = datetime.now().isoformat(timespec="seconds")
    out.write_text(json.dumps({**meta, "timing": timing, "results": results}, indent=1), encoding="utf-8")
    S = [r["score"] for r in results]
    n = len(S)
    print(f"\nparser {a.model} run {a.run}: question accuracy {sum(s['question_correct'] for s in S)}/{n}, "
          f"verdicts {sum(s['verdicts_matched'] for s in S)}/{sum(s['verdicts_total'] for s in S)}, "
          f"parse exact {sum(s['parse_exact'] for s in S)}/{n}, errors {sum(bool(s['error']) for s in S)} | "
          f"time {timing['total_seconds'] / 60:.1f} min ({timing['mean_seconds_per_question']} s/question) -> {out}", flush=True)


if __name__ == "__main__":
    main()
