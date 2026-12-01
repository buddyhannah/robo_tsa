"""Baseline: RAG, design 1 (logic and natural language indexed together).

Retrieve TSA item documents from the combined ChromaDB index
(robo_tsa.rag.combined_index: each document holds an item's TSA text and its
ASP rules), within the context token budget, then answer with the LLM using
only those documents. Retrieval splits the question into item mentions and
retrieves for each (see combined_index.segments).
"""
from __future__ import annotations

import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from robo_tsa.baselines.base import Baseline
from robo_tsa.rag import combined_index as index
from robo_tsa.utils.config import build_chat_model

SYSTEM = """You are a TSA security officer at a US airport, answering a traveler on a domestic flight.
Answer using ONLY the TSA entries below. Each entry gives the TSA's own text (natural language)
and the same rules in logic (ASP), where:
  rule(R) raction(R,forbid) rbag(R,carry_on) ritem(R,knives) = rule R forbids knives in carry-on bags;
  lattr/lcmp give its conditions (e.g. lattr(L,blunt). lcmp(L,eq,false). = "when the item is not blunt");
  rc_ref(R,K,<definition>,pos) = condition K is the named definition; numbers are scaled x1000 (100 ml = 100000).
For every item the traveler mentions, say whether it is allowed in the bag they mention, not allowed,
or that you need more information to decide, and give the reason in one short sentence.
If the entries do not cover an item, say so. Be brief."""

HUMAN = """## TSA entries
{context}

## Traveler's question
{question}"""


class RAGBaseline(Baseline):
    name = "chunk_retrieval"

    def __init__(self, context_token_limit: int, per_segment: int = 3):
        self.context_token_limit = context_token_limit
        self.per_segment = per_segment
        self.store = index.build_index()
        self.chain = (ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", HUMAN)])
                      | build_chat_model() | StrOutputParser())

    def answer(self, question, item, env):
        try:
            hits = index.retrieve(self.store, question, self.context_token_limit, self.per_segment)
            context = "\n\n".join(d.page_content for d, _ in hits)
            text = self.chain.invoke({"context": context, "question": question})
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
            retrieved = [d.metadata["item"] for d, _ in hits]
            meta = {"retrieved": retrieved,
                    "similarities": [round(s, 3) for _, s in hits],
                    "context_tokens": index.approx_tokens(context),
                    "context_token_limit": self.context_token_limit}
            if item.get("scenario"):                       # retrieval recall vs gold item types
                gold = index.gold_items(item["scenario"])
                meta["retrieval_recall"] = len(gold & set(retrieved)) / len(gold)
            return {"answer": text, "formal": None, "meta": meta, "error": None}
        except Exception as e:
            return {"answer": None, "formal": None, "meta": {}, "error": f"{type(e).__name__}: {e}"}
