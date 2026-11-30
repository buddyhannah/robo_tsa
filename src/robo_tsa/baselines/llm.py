
"""Baseline: just ask the LLM. No retrieval, no symbolic step."""
from __future__ import annotations

from robo_tsa.utils.config import build_chat_model
from robo_tsa.baselines.base import Baseline


PROMPT = """You are a TSA baggage-rule expert.

Question: {question}

Answer the question directly and briefly. If you are unsure, say so.

Answer:"""


class LLMBaseline(Baseline):
    name = "llm"

    def __init__(self):
        self._llm = None

    @property
    def llm(self):
        if self._llm is None:
            self._llm = build_chat_model()
        return self._llm

    def answer(self, question, item, env):
        prompt = PROMPT.format(question=question)

        try:
            response = self.llm.invoke(prompt)

            # LangChain chat models return an AIMessage.
            text = response.content

            return {
                "answer": str(text),
                "formal": None,
                "meta": {},
                "error": None,
            }

        except Exception as e:
            return {
                "answer": None,
                "formal": None,
                "meta": {},
                "error": f"{type(e).__name__}: {e}",
            }
