#!/usr/bin/env python3
"""Mean ± sample std across repeated run_qa_eval.py runs.

Usage:
  python scripts/summarize_qa_eval.py artifacts/eval/kaiju_qwen8b_3runs/run*

Each argument is a run's --out directory (must contain summary.json and
<baseline>_results.json). Prints one row per baseline and writes
summary_runs.json next to the run directories.
"""
from __future__ import annotations

import json, statistics, sys
from pathlib import Path

METRICS = [  # (column, path into summary.json)
    ("judge", ("average_score",)),
    ("converted Q", ("converted", "question_accuracy")),
    ("converted item", ("converted", "item_accuracy")),
    ("formal Q", ("formal", "question_accuracy")),
    ("formal item", ("formal", "item_accuracy")),
]


def get(d: dict, path: tuple):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def mean_std(xs: list[float]) -> dict:
    return {"mean": statistics.mean(xs), "std": statistics.stdev(xs) if len(xs) > 1 else 0.0,
            "n": len(xs)}


def main(dirs: list[Path]) -> None:
    runs = [json.loads((d / "summary.json").read_text()) for d in dirs]
    baselines = sorted({b for s in runs for b in s if b != "models"})  # "models": answerer/judge specs
    out = {}
    for b in baselines:
        row = {}
        for name, path in METRICS:
            xs = [get(s[b], path) for s in runs if b in s]
            xs = [x for x in xs if x is not None]
            if xs:
                row[name] = mean_std(xs)
        errors = [sum(bool(r["error"]) for r in json.loads((d / f"{b}_results.json").read_text()))
                  for d in dirs if (d / f"{b}_results.json").exists()]
        row["errors per run"] = errors
        out[b] = row

    cols = [m[0] for m in METRICS]
    print(f"{'baseline':<12}" + "".join(f"{c:>18}" for c in cols) + "   errors/run")
    for b, row in out.items():
        cells = [f"{100 * row[c]['mean']:5.1f} ± {100 * row[c]['std']:4.1f}%" if c in row else "-" for c in cols]
        print(f"{b:<12}" + "".join(f"{x:>18}" for x in cells) + f"   {row['errors per run']}")
    print(f"({len(dirs)} runs)")
    target = dirs[0].parent / "summary_runs.json"
    target.write_text(json.dumps(out, indent=2))
    print(f"-> {target}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main([Path(p) for p in sys.argv[1:]])
