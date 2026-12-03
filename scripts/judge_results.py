#!/usr/bin/env python3
"""Judge saved answers from run_qa_eval.py with a separate judge model.

Answering and judging run as two separate steps, so the judge never has to be
the answerer and the same answers can be re-judged with any model:

  # 1. answer only (no judge)
  python scripts/run_qa_eval.py --questions test/eval_set_60.json \
      --baselines llm llm_kb chunk_retrieval nesy --model gpt-4o-mini \
      --convert-model vllm/Qwen/Qwen3-8B --judge-model none --runs 3 \
      --out artifacts/eval/gpt4omini_60_gte

  # 2. judge every run folder
  python scripts/judge_results.py artifacts/eval/gpt4omini_60_gte/seed* \
      --judge-model vllm/Qwen/Qwen3-8B

Each argument is a run's --out folder. Every row of <baseline>_results.json is
(re)judged and gets score/feedback; results.jsonl and summary.json are rewritten
(summary.json records the judge under models.judge). With several folders,
summarize_qa_eval.py then writes summary_runs.json (mean ± std).

Verdicts are cached per judge model, so re-running with the same judge is cheap.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from robo_tsa.eval.judge import DEFAULT_JUDGE_MODEL, judge_answer, make_judge_step
from robo_tsa.eval.summary import summarize
from robo_tsa.utils.models import model_spec


def judge_run(run_dir: Path, judge_step, judge_spec: str, baselines: list[str] | None) -> None:
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    names = baselines or [b for b in summary if b != "models"] or sorted(
        p.name.removesuffix("_results.json") for p in run_dir.glob("*_results.json"))

    all_rows = []
    for name in names:
        path = run_dir / f"{name}_results.json"
        if not path.exists():
            print(f"{run_dir}: no {path.name}, skipped")
            continue
        rows = json.loads(path.read_text())
        print(f"\n--- {run_dir.name}: {name} ({len(rows)} answers) ---")
        for i, row in enumerate(rows, 1):
            print(f"[{i}/{len(rows)}] {row['question']}")
            row.update(judge_answer(judge_step, row["question"], row["reference_answer"],
                                    row["answer"], row.get("error")))
        path.write_text(json.dumps(rows, indent=2, ensure_ascii=False))

        s = summarize(rows, judged=True)
        summary[name] = s
        print(f"{name}: average={s['average_score']:.3f}, full marks={s['full_marks']}/{s['count']}")
        all_rows += [{"baseline": name, **row} for row in rows]

    # rows of baselines not judged this time keep their place in results.jsonl
    jsonl = run_dir / "results.jsonl"
    judged_names = {r["baseline"] for r in all_rows}
    if jsonl.exists():
        kept = [r for r in map(json.loads, jsonl.read_text().splitlines()) if r["baseline"] not in judged_names]
        all_rows = kept + all_rows
    jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_rows))

    summary.setdefault("models", {})["judge"] = judge_spec
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n{run_dir}: summary.json updated (judge {judge_spec})")


def main() -> None:
    p = argparse.ArgumentParser(description="Judge saved run_qa_eval.py answers with a separate judge model.")
    p.add_argument("runs", nargs="+", type=Path, help="run folders (run_qa_eval.py --out, or its seed<k> folders)")
    p.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL,
                   help=f"judge model: alias, HF id or <provider>/<model> (default {DEFAULT_JUDGE_MODEL})")
    p.add_argument("--baselines", nargs="+", default=None, help="only these baselines (default: all in the folder)")
    a = p.parse_args()

    spec = model_spec(a.judge_model)
    judge_step = make_judge_step(spec)
    print(f"Judge model: {spec}")
    for run_dir in a.runs:
        judge_run(run_dir, judge_step, spec, a.baselines)

    if len(a.runs) > 1:
        summarize_runs = Path(__file__).with_name("summarize_qa_eval.py")
        subprocess.run([sys.executable, str(summarize_runs), *map(str, a.runs)])


if __name__ == "__main__":
    main()
