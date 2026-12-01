#!/usr/bin/env python3
"""Baseline A: ask the LLM directly (no KB), then convert its plain-English answer.

1. Direct answer: the LLM gets only the traveler's question and answers in natural language.
2. Conversion: a constrained, temperature-0 call transcribes that answer into one verdict per
   item (allowed / forbidden / undetermined), using the answer key's item list so items line
   up. It must only transcribe what the answer says, never judge; output is validated JSON.
3. Check: verdicts are compared with the answer key (clingo on correct facts).

Timing per question; output name carries a date_time stamp.

Usage (vLLM server up, e.g. on simurgh):
  uv run python scripts/eval_direct.py --model Qwen/Qwen3-8B --run 1 --base-url http://127.0.0.1:8100/v1
"""
import argparse, json, platform, re, time
from collections import Counter
from datetime import datetime
from pathlib import Path

from openai import OpenAI

DIRECT_SYSTEM = """You are a TSA airport security officer in the United States. A traveler on a
domestic flight asks whether they can bring their items. Answer in plain English: for every
item they mention, say whether it is allowed in the bag they mention (carry-on or checked),
not allowed, or that you would need more information to decide. Be brief."""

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

VERDICTS = {"allowed", "forbidden", "undetermined"}


def chat(client, model, system, user, temperature, seed, max_tokens, json_mode=False):
    kw = {"response_format": {"type": "json_object"}} if json_mode else {}
    r = client.chat.completions.create(
        model=model, temperature=temperature, seed=seed, max_tokens=max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], **kw)
    text = r.choices[0].message.content or ""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip(), r.usage


def convert(client, model, inst, answer):
    items = inst["scenario"]["items"]
    lines = "\n".join(f"- {it['id']}: {it['type'].replace('_', ' ')}, {it['bag'].replace('_', '-')}" for it in items)
    user = CONVERT_HUMAN.format(question=inst["question"], items=lines, answer=answer)
    ids = [it["id"] for it in items]
    last = ""
    for attempt in range(2):                       # one retry if the JSON does not validate
        text, _ = chat(client, model, CONVERT_SYSTEM, user + last, 0.0, 0, 800, json_mode=True)
        try:
            got = {v["item"]: v["verdict"] for v in json.loads(text)["verdicts"]}
            if set(got) >= set(ids) and all(got[i] in VERDICTS for i in ids):
                return {i: got[i] for i in ids}, None
            last = f"\n\nYour previous output missed items or used other words. Use exactly these ids: {ids}"
        except Exception as e:
            last = f"\n\nYour previous output was not valid JSON ({type(e).__name__}). Return only the JSON object."
    return {i: "missing" for i in ids}, f"conversion failed: {text[:200]}"


def main(a):
    client = OpenAI(base_url=a.base_url, api_key="EMPTY", timeout=600, max_retries=2)
    data = json.load(open(a.data))["instances"]
    data = data[:a.limit] if a.limit else data
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(a.out) if a.out else Path("artifacts/direct_eval") / f"direct_{a.label}_{Path(a.data).stem}_run{a.run}_{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"system": "Baseline A: LLM answers directly (no KB), answer converted to verdicts",
            "model": a.model, "label": a.label, "run": a.run, "temperature": a.temperature,
            "data": a.data, "host": platform.node(), "server": a.base_url,
            "started_at": datetime.now().isoformat(timespec="seconds")}
    started, results = time.time(), []
    print(f"[{meta['started_at']}] direct {a.model} run {a.run} on {Path(a.data).name} ({len(data)} questions) -> {out}", flush=True)
    for inst in data:
        t0 = time.time()
        try:
            answer, usage = chat(client, a.model, DIRECT_SYSTEM, inst["question"], a.temperature, a.run, 800)
            t_answer = time.time() - t0
            verdicts, err = convert(client, a.model, inst, answer)
        except Exception as e:
            answer, usage, t_answer, verdicts, err = "", None, time.time() - t0, {}, f"{type(e).__name__}: {e}"
        exp = {v["item"]: v["verdict"] for v in inst["expected"]["verdicts"]}
        ok = [verdicts.get(i) == v for i, v in exp.items()]
        s = {"question_correct": all(ok) and not err, "verdicts_matched": sum(ok), "verdicts_total": len(ok),
             "needs_human": "undetermined" in exp.values(),
             "flags_undetermined": any(verdicts.get(i) == "undetermined" for i, v in exp.items() if v == "undetermined"),
             "error": err}
        dt = time.time() - t0
        results.append({"id": inst["id"], "n_items": inst["n_items"], "seconds": round(dt, 1),
                        "answer_seconds": round(t_answer, 1),
                        "completion_tokens": getattr(usage, "completion_tokens", None),
                        "question": inst["question"], "nl_answer": answer, "converted": verdicts,
                        "expected": exp, "score": s})
        print(f"  {inst['id']} ({inst['n_items']}) {dt:5.1f}s  question {'OK ' if s['question_correct'] else 'no '} "
              f"verdicts {s['verdicts_matched']}/{s['verdicts_total']}" + (f"  ERROR {err[:70]}" if err else ""), flush=True)
        secs = [r["seconds"] for r in results]
        timing = {"total_seconds": round(time.time() - started, 1),
                  "mean_seconds_per_question": round(sum(secs) / len(secs), 2), "max_seconds_per_question": max(secs)}
        out.write_text(json.dumps({**meta, "timing": timing, "results": results}, indent=1), encoding="utf-8")
    meta["finished_at"] = datetime.now().isoformat(timespec="seconds")
    out.write_text(json.dumps({**meta, "timing": timing, "results": results}, indent=1), encoding="utf-8")
    S = [r["score"] for r in results]
    print(f"\ndirect {a.label} run {a.run}: question accuracy {sum(s['question_correct'] for s in S)}/{len(S)}, "
          f"verdicts {sum(s['verdicts_matched'] for s in S)}/{sum(s['verdicts_total'] for s in S)}, "
          f"errors {sum(bool(s['error']) for s in S)} | time {timing['total_seconds'] / 60:.1f} min "
          f"({timing['mean_seconds_per_question']} s/question) -> {out}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-8B", help="model name served by the server")
    p.add_argument("--label", default="qwen-8b")
    p.add_argument("--run", type=int, default=1)
    p.add_argument("--data", default="test/prompt_eval/q016_q065.json")
    p.add_argument("--base-url", default="http://127.0.0.1:8100/v1")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", default="")
    main(p.parse_args())
