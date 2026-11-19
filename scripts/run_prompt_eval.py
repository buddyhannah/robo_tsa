#!/usr/bin/env python3
"""Run the baseline (LLM-as-officer) prompt on the synthetic set and score it.

The LLM gets: the officer prompt, the KB rules for the item types in the question
(as ASP), the item ids, and the plain-English question. It answers with
allowed/forbidden/undetermined, other_bag and fix lines. Scoring is symbolic:
verdicts and other_bag against clingo's, and fix 1 is applied and re-checked with clingo.

Talks to any OpenAI-compatible server (llama.cpp's llama-server, vLLM).

Usage:
  uv run python scripts/run_prompt_eval.py --model qwen-8b --base-url http://localhost:8080/v1 --run 1
"""
import argparse, copy, json, re, sys, time
from pathlib import Path

sys.argv, _cli = sys.argv[:1], sys.argv[1:]   # mcs_search reads sys.argv at import
sys.path.insert(0, str(Path(__file__).parent))
import mcs_search as m
from openai import OpenAI

PROMPT_FILE = Path("src/robo_tsa/extract_asp/You are a tr.md")
DATA_FILE = Path("test/prompt_eval/synthetic_15.json")
RULES_LP = Path("input/asp/rules.lp")
OUT_DIR = Path("artifacts/prompt_eval")


def load_prompt() -> str:
    text = PROMPT_FILE.read_text(encoding="utf-8")
    body = text.split('"""', 2)[1] if text.count('"""') >= 2 else text
    return body.strip()


def rule_blocks():
    """rules.lp -> {rule_id: block text}, {definition name: block text}."""
    rules, defs, cur, name, kind = {}, {}, [], None, None

    def flush():
        if name:
            (rules if kind == "rule" else defs)[name] = "\n".join(cur)

    for line in RULES_LP.read_text().splitlines() + [""]:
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


RULES, DEFS = rule_blocks()


def kb_for(types: set[str]) -> str:
    keep = [b for b in RULES.values()
            if any(f"ritem({b.split('(')[1].split(')')[0]},{t})." in b for t in types)]
    refs = {r for b in keep for r in re.findall(r"rc_ref\([^,]+,\d+,([a-z0-9_]+),", b)}
    defs = [DEFS[r] for r in sorted(refs) if r in DEFS]
    return "\n\n".join(defs + keep)


def user_message(inst: dict, model: str) -> str:
    items = ", ".join(f"{it['id']} ({it['type']})" for it in inst["scenario"]["items"])
    types = {it["type"] for it in inst["scenario"]["items"]}
    msg = (f"## KB (the complete set of rules that apply)\n{kb_for(types)}\n\n"
           f"## Item ids (use exactly these in your answer)\n{items}\n\n"
           f"## Passenger question\n{inst['question']}\n\n"
           "Answer in the Output format of the examples.")
    return msg + (" /no_think" if "qwen3" in model.lower() else "")


ATOM = re.compile(r"\b(allowed|forbidden|undetermined)\(\s*([a-z0-9_]+)\s*,\s*(carry_on|checked)\s*\)")
OTHER = re.compile(r"\bother_bag\(\s*([a-z0-9_]+)\s*,\s*(carry_on|checked)\s*,\s*(allowed|forbidden|undetermined)\s*\)")
FIX = re.compile(r"\bfix\(\s*(\d+)\s*,\s*(move\(\s*([a-z0-9_]+)\s*,\s*(carry_on|checked)\s*\)|leave\(\s*([a-z0-9_]+)\s*\))\s*\)")


def parse(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    verdicts = {}
    for v, i, b in ATOM.findall(text):
        verdicts.setdefault((i, b), v)            # first mention wins
    other = {(i, b): v for i, b, v in OTHER.findall(text)}
    fixes = {}
    for n, _, mi, mb, li in FIX.findall(text):
        fixes.setdefault(int(n), []).append(("bag", mi, mb) if mi else ("leave", li, None))
    return {"verdicts": verdicts, "other_bag": other, "fixes": fixes,
            "human": "Calling Human Representative" in text}


def unknown_items(scn: dict, fix: list) -> list:
    """Item ids in a fix that are not in the question (e.g. copied from the prompt's examples)."""
    ids = {it["id"] for it in scn["items"]}
    return sorted({c[1] for c in fix if c[1] not in ids})


def fix_valid(scn: dict, fix: list) -> bool:
    if unknown_items(scn, fix):
        return False                              # a fix naming an item the passenger doesn't have is invalid
    return m.all_allowed(m.apply(scn, fix))[0]


def score(inst: dict, p: dict) -> dict:
    exp = inst["expected"]
    ver_ok = [p["verdicts"].get((v["item"], v["bag"])) == v["verdict"] for v in exp["verdicts"]]
    oth_ok = [p["other_bag"].get((o["item"], o["bag"])) == o["verdict"] for o in exp["other_bag"]]
    needs_fix = bool(exp["fixes"])
    fix1 = p["fixes"].get(1)
    exp_sets = [sorted(f) for f in exp["fixes"]]
    fix1_str = sorted(f"move({c[1]},{c[2]})" if c[0] == "bag" else f"leave({c[1]})" for c in fix1) if fix1 else None
    return {
        "verdict_correct": sum(ver_ok), "verdict_total": len(ver_ok),
        "all_verdicts_correct": all(ver_ok),
        "other_bag_correct": sum(oth_ok), "other_bag_total": len(oth_ok),
        "fix_needed": needs_fix,
        "fix1_given": fix1 is not None,
        "fix1_valid": bool(fix1) and fix_valid(inst["scenario"], fix1) if needs_fix else (fix1 is None),
        "fix1_minimal": fix1_str in exp_sets if needs_fix else (fix1 is None),
        "n_fixes_given": len(p["fixes"]), "n_fixes_expected": len(exp["fixes"]),
        "fix_unknown_items": sorted({i for f in p["fixes"].values() for i in unknown_items(inst["scenario"], f)}),
        "called_human": p["human"],
    }


def main(a):
    client = OpenAI(base_url=a.base_url, api_key="EMPTY", timeout=a.timeout, max_retries=1)
    system = load_prompt()
    data = json.load(open(DATA_FILE))["instances"]
    if a.limit:
        data = data[:a.limit]
    out_path = OUT_DIR / f"{a.model}_run{a.run}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    if a.ids:                                     # re-run only these ids, keep the rest of the file
        wanted = set(a.ids.split(","))
        data = [i for i in data if i["id"] in wanted]
        if out_path.exists():
            results = [r for r in json.load(open(out_path))["results"] if r["id"] not in wanted]
    order = {i["id"]: n for n, i in enumerate(json.load(open(DATA_FILE))["instances"])}
    for inst in data:
        user = user_message(inst, a.model)
        extra = {"chat_template_kwargs": {"enable_thinking": False}} if "qwen" in a.model else {}
        t0 = time.time()
        for attempt in range(5):                  # a dropped tunnel comes back within seconds
            try:
                resp = client.chat.completions.create(
                    model=a.model, temperature=a.temperature, max_tokens=a.max_tokens,
                    seed=a.run, extra_body=extra,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
                text, usage = resp.choices[0].message.content or "", resp.usage
                err = None
                break
            except Exception as e:
                text, usage, err = "", None, f"{type(e).__name__}: {e}"
                if "Connection" not in type(e).__name__:
                    break
                print(f"  {inst['id']} connection error, retry {attempt + 1}/5 in 30s", flush=True)
                time.sleep(30)
        dt = time.time() - t0
        p = parse(text)
        s = score(inst, p) if not err else {"error": err}
        results.append({"id": inst["id"], "n_items": inst["n_items"], "seconds": round(dt, 1),
                        "prompt_tokens": getattr(usage, "prompt_tokens", None),
                        "completion_tokens": getattr(usage, "completion_tokens", None),
                        "response": text, "score": s})
        results.sort(key=lambda r: order[r["id"]])
        print(f"  {inst['id']} ({inst['n_items']}) {dt:5.1f}s  "
              + (f"verdicts {s['verdict_correct']}/{s['verdict_total']}  "
                 f"other_bag {s['other_bag_correct']}/{s['other_bag_total']}  "
                 f"fix1 valid={s['fix1_valid']} minimal={s['fix1_minimal']}" if not err else err), flush=True)
        out_path.write_text(json.dumps({"model": a.model, "run": a.run, "temperature": a.temperature,
                                        "results": results}, indent=1), encoding="utf-8")
    ok = [r["score"] for r in results if "error" not in r["score"]]
    if ok:
        tot = lambda k: sum(s[k] for s in ok)
        print(f"\n{a.model} run {a.run}: item verdicts {tot('verdict_correct')}/{tot('verdict_total')}, "
              f"all-correct instances {sum(s['all_verdicts_correct'] for s in ok)}/{len(ok)}, "
              f"other_bag {tot('other_bag_correct')}/{tot('other_bag_total')}, "
              f"fix1 valid {sum(s['fix1_valid'] for s in ok)}/{len(ok)}, "
              f"fix1 minimal {sum(s['fix1_minimal'] for s in ok)}/{len(ok)}  -> {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="label for the run, e.g. qwen-8b")
    p.add_argument("--base-url", default="http://localhost:8080/v1")
    p.add_argument("--run", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--max-tokens", type=int, default=1500)
    p.add_argument("--limit", type=int, default=0, help="only the first N instances")
    p.add_argument("--ids", default="", help="comma-separated ids to (re)run; other results in the file are kept")
    p.add_argument("--timeout", type=float, default=900, help="seconds per request before giving up")
    main(p.parse_args(_cli))
