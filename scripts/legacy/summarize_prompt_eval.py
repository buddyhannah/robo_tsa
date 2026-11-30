#!/usr/bin/env python3
"""Summarize prompt-eval runs as mean ± std across runs, per model.

Input: run files from run_prompt_eval.py, picked by glob (newest format:
<model>_<data>_run<N>_<YYYYmmdd-HHMMSS>.json). std is the sample standard
deviation (n-1) over runs. Writes the table to a date_time-stamped summary file.

Usage:
  uv run python scripts/summarize_prompt_eval.py --glob 'artifacts/prompt_eval/qwen-8b_q016_q065_run*_*.json'
  uv run python scripts/summarize_prompt_eval.py --legacy      # old synthetic_15 runs: <model>_run<N>.json
"""
import argparse, glob, json, re, statistics as st
from datetime import datetime
from pathlib import Path

DIR = Path("artifacts/prompt_eval")
MODELS = ["qwen-8b", "llama-8b", "mistral-7b"]


def run_metrics(path: Path) -> dict:
    d = json.load(open(path))
    res = d["results"]
    S = [r["score"] for r in res if "error" not in r["score"]]
    t = lambda k: sum(s[k] for s in S)
    n = len(S)
    out = {
        # one label per question: correct only if every item's verdict matches clingo
        "Question accuracy (%)":          100 * t("all_verdicts_correct") / n,
        "Item verdict accuracy (%)":      100 * t("verdict_correct") / t("verdict_total"),
        "other_bag accuracy (%)":         100 * t("other_bag_correct") / max(t("other_bag_total"), 1),
    }
    if S and "fix1_valid" in S[0]:
        out["Fix 1 valid (%)"] = 100 * t("fix1_valid") / n
        out["Fix 1 minimal (%)"] = 100 * t("fix1_minimal") / n
    if S and "needs_human" in S[0]:
        need = [s for s in S if s["needs_human"]]
        out["Human handoff when needed (%)"] = 100 * sum(s["called_human"] for s in need) / len(need) if need else float("nan")
    tm = d.get("timing")
    out["Minutes per run"] = (tm["total_seconds"] if tm else sum(r["seconds"] for r in res)) / 60
    out["Seconds per question"] = (tm["mean_seconds_per_question"] if tm
                                   else sum(r["seconds"] for r in res) / len(res))
    if tm and tm.get("completion_tokens_per_second"):
        out["Output tokens per second"] = tm["completion_tokens_per_second"]
    out["_errors"] = len(res) - n
    out["_instances"] = len(res)
    out["_model"] = d.get("model", path.name.split("_")[0])
    out["_file"] = path.name
    return out


def fmt(vals):
    vals = [v for v in vals if v == v]           # drop NaN
    if not vals:
        return "n/a"
    m = st.mean(vals)
    s = st.stdev(vals) if len(vals) > 1 else 0.0
    return f"{m:.1f} ± {s:.1f}"


def main(a):
    if a.legacy:
        files = [DIR / f"{m}_run{r}.json" for m in MODELS for r in (1, 2, 3) if (DIR / f"{m}_run{r}.json").exists()]
    elif a.files:
        files = [Path(f) for f in a.files]
    else:
        files = sorted(Path(f) for f in glob.glob(a.glob))
    if not files:
        raise SystemExit(f"no run files match {a.glob!r}")
    table = {}
    for f in files:
        r = run_metrics(f)
        table.setdefault(r["_model"], []).append(r)
    metrics = [k for k in next(iter(table.values()))[0] if not k.startswith("_")]
    lines = ["| Metric | " + " | ".join(f"{m} (n={len(v)})" for m, v in table.items()) + " |",
             "|---|" + "---|" * len(table)]
    for k in metrics:
        lines.append(f"| {k} | " + " | ".join(fmt([r.get(k, float('nan')) for r in v]) for v in table.values()) + " |")
    for m, v in table.items():
        bad = [(r["_file"], r["_errors"]) for r in v if r["_errors"]]
        if bad:
            lines.append(f"\nwarning: {m} has failed instances: {bad}")
    lines.append("\nRuns: " + ", ".join(r["_file"] for v in table.values() for r in v))
    text = "\n".join(lines)
    print(text)
    if not a.no_save:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out = DIR / f"summary_{a.label or '_'.join(table)}_{stamp}.md"
        out.write_text(text + "\n", encoding="utf-8")
        print(f"\nsaved -> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--glob", default="artifacts/prompt_eval/*_q016_q065_run*_*.json")
    p.add_argument("--files", nargs="*", default=[], help="explicit run files (overrides --glob)")
    p.add_argument("--label", default="", help="name in the summary file (default: model names)")
    p.add_argument("--legacy", action="store_true", help="old synthetic_15 runs (<model>_run<N>.json)")
    p.add_argument("--no-save", action="store_true")
    main(p.parse_args())
