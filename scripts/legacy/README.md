# Legacy evaluation scripts (Nov 18)

These produced the question/item accuracy numbers on the Nov 18 slides. They import
modules removed in the `answer_questions/` restructure (`parse_question`, `query`,
`mcs_search`) and no longer run. Kept for reference only.

Their logic now lives in the current framework (`scripts/run_qa_eval.py`):

| Legacy script | Replacement |
| --- | --- |
| `eval_direct.py` (answer -> verdicts -> score) | `robo_tsa.eval.verdicts.convert_answer` / `score_ids`, applied to every baseline |
| `eval_parser.py` (NeSy verdicts matched by type and bag) | `robo_tsa.eval.verdicts.score_triples`, used for the `nesy` baseline |
| `run_prompt_eval.py` (officer prompt + KB rules) | `llm_kb` baseline, `robo_tsa.baselines.llm_kb` |
| `build_eval_set.py`, `export_synthetic.py` | pass several files to `run_qa_eval.py --questions` |
| `summarize_prompt_eval.py`, `run_prompt_eval_brooks.sh` | not ported (summaries now in `summary.json`) |
