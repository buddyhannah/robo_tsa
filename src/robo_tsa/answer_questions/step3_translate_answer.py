#!/usr/bin/env python3
"""
Step 3 - translate answer (LLM).

Traveler question + ASP verdicts (violated rules, MUS, missing facts) -> plain-language
answer. The ASP result is authoritative for the rules; the LLM adds common sense about
reasonable quantities and medical necessity.
"""
import json

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from robo_tsa.utils.config import build_chat_model

# ═══════════════════════════════════════════════════════════════════════
# PROMPTS
# ═══════════════════════════════════════════════════════════════════════
ANSWER_SYSTEM = """You answer a traveler's TSA baggage question using the output of a rule engine that checked each item against the TSA rules.

### Reading the engine output (one record per item and bag)
- verdict forbidden: a rule is violated. `violated` lists the rules (`conditions` say when the rule forbids). `mus` is the smallest set of facts from the question that is enough to trigger it: explain the problem using only those facts.
- verdict undetermined: a rule might apply but facts are missing (`unsure[].missing`). Say what is needed and how the answer depends on it.
- verdict allowed: no rule was violated. If `caveats` says no rule mentions the item, say TSA has no specific rule for it.

### Judgement the engine cannot make
- Medical necessity: TSA lets medically necessary liquids, gels and aerosols (medication, baby formula, breast milk and similar) exceed 3.4 oz / 100 ml and stay out of the quart bag, if declared to the officer. If the question makes a medical need plausible, say so even when the engine said forbidden or undetermined.
- Reasonable quantity: TSA gives no number. Judge from the question (trip length, number of travelers, what the item is). A normal supply for the trip is reasonable; a clearly excessive amount is not. Say how you judged.
- Do not invent rules, limits or exceptions beyond the engine output and the two points above. TSA officers make the final decision at the checkpoint.

### Style
Answer the question first (yes / no / depends), then go item by item, briefly. Give the traveler's own units. When something is forbidden, say what would make it allowed if the rule conditions show it (e.g. move it to the checked bag, use a smaller container). Plain language, no rule ids, no ASP terms."""

ANSWER_HUMAN = """## QUESTION
{question}

## SCENARIO
{scenario}

## ENGINE OUTPUT
{results}

Write the answer now."""

# ═══════════════════════════════════════════════════════════════════════
# STEP INSTANCE
# ═══════════════════════════════════════════════════════════════════════
_chain = (ChatPromptTemplate.from_messages([("system", ANSWER_SYSTEM), ("human", ANSWER_HUMAN)])
          | build_chat_model() | StrOutputParser())


def translate(question: str, scenario: dict, recs: list) -> str:
    return _chain.invoke({
        "question": question,
        "scenario": json.dumps(scenario, indent=1),
        "results": json.dumps(recs, indent=1),
    }).strip()