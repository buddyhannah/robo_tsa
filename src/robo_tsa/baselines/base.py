"""Common interface for the baselines. A baseline returns

    {"answer": str | None,       # the final natural-language answer
     "formal": dict | None,      # the formal representation it used/produced (or None)
     "meta": dict,               # arbitrary extra info (kept in the results row)
     "error": str | None}        # set if the baseline failed
"""
from __future__ import annotations
from typing import Any, Dict, Optional


class Baseline:
    """Base class. Subclasses set ``name`` and override ``answer``."""

    name: str = "base"

    def answer(self, question: str, item: Dict[str, Any], env: Dict[str, Any]) -> Dict[str, Any]:
        """Answer ``question`` (with the gold ``item`` available for symbolic_only).

        ``env`` contains shared state: items, rules_by_id, schema, encoding/rules
        paths, chunk_store, embedder, budget, llm, ...
        """
        raise NotImplementedError