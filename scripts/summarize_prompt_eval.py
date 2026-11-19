#!/usr/bin/env python3
"""Summarize prompt-eval runs as mean ± std across runs, per model.

Reads artifacts/prompt_eval/<model>_run<N>.json (N >= 1; run0 is the trial and is skipped).
std is the sample standard deviation (n-1) over runs.

Usage: uv run python scripts/summarize_prompt_eval.py [--runs 1,2,3]
"""
import argparse, json, statistics as st
from pathlib import Path

DIR = Path("artifacts/prompt_eval")
MODELS = ["qwen-8b", "llama-8b", "mistral-7b"]


def run_metrics(path: Path) -> dict:
    res = json.load(open(path))["results"]
    S = [r["score"] for r in res if "error" not in r["score"]]
    t = lambda k: sum(s[k] for s in S)
    n = len(S)
    return {
        # one label per question: correct only if every item's verdict matches clingo
        "Question accuracy (%)":          100 * t("all_verdicts_correct") / n,
        "Item verdict accuracy (%)":      100 * t("verdict_correct") / t("verdict_total"),
        "other_bag accuracy (%)":         100 * t("other_bag_correct") / t("other_bag_total"),
        "Fix 1 valid (%)":                100 * t("fix1_valid") / n,
        "Fix 1 minimal (%)":              100 * t("fix1_minimal") / n,
        "Minutes per run":                sum(r["seconds"] for r in res) / 60,
        "_errors":                        len(res) - n,
        "_instances":                     len(res),
    }


def fmt(vals):
    m = st.mean(vals)
    s = st.stdev(vals) if len(vals) > 1 else 0.0
    return f"{m:.1f} ± {s:.1f}"


def main(a):
    runs = [int(r) for r in a.runs.split(",")]
    table = {}
    for mdl in MODELS:
        ms = [run_metrics(DIR / f"{mdl}_run{r}.json") for r in runs if (DIR / f"{mdl}_run{r}.json").exists()]
        if ms:
            table[mdl] = ms
    if not table:
        raise SystemExit("no run files found")
    metrics = [k for k in next(iter(table.values()))[0] if not k.startswith("_")]
    print("| Metric | " + " | ".join(f"{m} (n={len(v)})" for m, v in table.items()) + " |")
    print("|---|" + "---|" * len(table))
    for k in metrics:
        print(f"| {k} | " + " | ".join(fmt([r[k] for r in v]) for v in table.values()) + " |")
    for mdl, v in table.items():
        bad = [(runs[i], r["_errors"]) for i, r in enumerate(v) if r["_errors"] or r["_instances"] != 15]
        if bad:
            print(f"\nwarning: {mdl} has failed or missing instances in runs {bad}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="1,2,3")
    main(p.parse_args())
