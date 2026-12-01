"""Baseline: RAG, design 2 (natural language and logic indexed separately).

Decompose the question into item mentions (an LLM call, or the rule-based
splitter), retrieve TSA text chunks per mention from tsa_nl, attach each item's
logic chunks by rule id, optionally add rules found by searching tsa_logic
directly, then answer with the same prompt as design 1 (robo_tsa.baselines.rag).

Variants (run_qa_eval --baselines):
  rag_split                   LLM decomposer, NL -> logic by id
  rag_split_direct            LLM decomposer, + direct search of tsa_logic
  rag_split_splitter          splitter decomposer, NL -> logic by id
  rag_split_splitter_direct   splitter decomposer, + direct search of tsa_logic
"""
from __future__ import annotations

import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from robo_tsa.baselines.base import Baseline
from robo_tsa.baselines.rag import HUMAN, SYSTEM
from robo_tsa.eval.verdicts import json_from
from robo_tsa.rag import split_index as index
from robo_tsa.rag.combined_index import approx_tokens, gold_items, segments
from robo_tsa.utils.config import build_chat_model

VARIANTS = {  # name -> (decomposer, direct_logic)
    "rag_split": ("llm", False),
    "rag_split_direct": ("llm", True),
    "rag_split_splitter": ("splitter", False),
    "rag_split_splitter_direct": ("splitter", True),
}

DECOMPOSE_SYSTEM = """List every physical item a traveler mentions in their airport-security question.
One entry per item: a short phrase naming the item with the details that matter for TSA rules
(size, amount, state, battery, whether it is sharp, etc.) and the bag if stated.
Include every item, even ordinary ones such as a phone, laptop or book.
Bags and containers are not items: do not list the suitcase, the carry-on, or a quart-sized bag.
Do not judge anything. Do not add items that are not mentioned.
Return ONLY: {"items": ["<item phrase>", ...]}"""


class RAGSplitBaseline(Baseline):
    def __init__(self, name: str, context_token_limit: int, per_query: int = 3):
        self.name = name
        self.decomposer, self.direct_logic = VARIANTS[name]
        self.context_token_limit = context_token_limit
        self.per_query = per_query
        self.stores = index.build_index()
        llm = build_chat_model()
        self.chain = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", HUMAN)]) | llm | StrOutputParser()
        self.decompose_llm = build_chat_model(temperature=0.0) if self.decomposer == "llm" else None

    def decompose(self, question: str) -> tuple[list[str], str | None]:
        """Item mentions, plus an error note if the LLM call failed (then the splitter is used)."""
        if self.decomposer == "splitter":
            return segments(question), None
        try:
            text = str(self.decompose_llm.invoke([("system", DECOMPOSE_SYSTEM), ("human", question)]).content)
            items = [s.strip() for s in json_from(text)["items"] if isinstance(s, str) and s.strip()]
            if items:
                return items, None
            raise ValueError("no items extracted")
        except Exception as e:
            return segments(question), f"decomposer fell back to splitter: {type(e).__name__}: {e}"

    def answer(self, question, item, env):
        try:
            queries, note = self.decompose(question)
            res = index.retrieve(self.stores, queries, self.context_token_limit,
                                 self.per_query, self.direct_logic)
            text = self.chain.invoke({"context": res["context"], "question": question})
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
            meta = {"decomposer": self.decomposer, "direct_logic": self.direct_logic,
                    "sub_queries": queries, "decomposer_note": note,
                    "retrieved": res["items"], "rules": res["rules"], "direct_rules": res["direct_rules"],
                    "context_tokens": approx_tokens(res["context"]),
                    "context_token_limit": self.context_token_limit}
            if item.get("scenario"):
                gold, grules = gold_items(item["scenario"]), index.gold_rules(item["scenario"])
                meta["retrieval_recall"] = len(gold & set(res["items"])) / len(gold)
                meta["rule_recall"] = len(grules & set(res["rules"])) / len(grules) if grules else None
            return {"answer": text, "formal": None, "meta": meta, "error": None}
        except Exception as e:
            return {"answer": None, "formal": None, "meta": {}, "error": f"{type(e).__name__}: {e}"}
