"""LLM-as-judge, kept separate from the answerers.

The judge scores one final natural-language answer against the reference answer.
It sees only the question, the reference answer and the predicted answer: not the
baseline name, the retrieved context, the ASP rules or the answerer's reasoning.

It runs on its own model (--judge-model), never the answerer's, and can be used
two ways:
  - inside run_qa_eval.py, right after each answer (one command), or
  - on saved answers with scripts/judge_results.py (answer first with
    `run_qa_eval.py --judge-model none`, judge later with any model).

Scores: 1 = verdict and explanation correct; 0.5 = verdict correct, explanation
missing or misstated; 0 = incorrect, irrelevant or no answer.
"""
from __future__ import annotations

import re

from pydantic import BaseModel, Field

from robo_tsa.extract_asp.extract_common import Step, StepFailure
from robo_tsa.llm_config.config import _build_one
from robo_tsa.utils.config import LLM_TEMPERATURE

DEFAULT_JUDGE_MODEL = "vllm/Qwen/Qwen3-8B"


class Judgment(BaseModel):
    score: float = Field(ge=0, le=1)
    feedback: str


JUDGE_SYSTEM = """You evaluate an answer to a TSA baggage-rule question.

Scoring:
- 1: The overall verdict is correct, and the explanation correctly pinpoints the issue
- 0.5: The verdict is correct, but the explanation is missing or misstating important details
- 0: Incorrect, irrelevant, or does not answer the question

Do not require identical wording. Judge factual correctness.
Return ONLY a JSON object: {"score": 0.0, "feedback": "brief explanation"}
""".replace("{", "{{").replace("}", "}}")

JUDGE_HUMAN = """## QUESTION
{question}

## REFERENCE ANSWER
{reference}

## PREDICTED ANSWER
{predicted}"""


def make_judge_step(spec: str) -> Step:
    """Judge Step on its own model, independent of the answerer (--model).

    Builds a single model for `spec` (no fallback chain), the same way
    build_chat_model builds each entry of LLM_SPECS.

    The model spec is part of the step name, so each judge model gets its own
    cache file and a cached verdict is never reused across judge models.
    """
    name = "judge_" + re.sub(r"[^A-Za-z0-9]+", "_", spec).strip("_")
    return Step(name, JUDGE_SYSTEM, JUDGE_HUMAN, _build_one(spec, LLM_TEMPERATURE), Judgment)


def judge_answer(
    judge_step: Step,
    question: str,
    reference_answer: str,
    predicted_answer: str,
    error: str | None = None,
) -> dict:
    """{"score", "feedback"} for one final natural-language answer.

    No answer (the baseline failed) scores 0 without calling the judge.
    """
    if not predicted_answer:
        return {"score": 0.0, "feedback": f"No answer produced: {error}"}
    try:
        j = judge_step.run([{"question": question,
                             "reference": reference_answer,
                             "predicted": predicted_answer}])[0]
        return {"score": j.score, "feedback": j.feedback}
    except StepFailure as e:
        print(f"\n[JUDGE ERROR] {e}")
        return {"score": 0.0, "feedback": f"Judge error: {e}"}
