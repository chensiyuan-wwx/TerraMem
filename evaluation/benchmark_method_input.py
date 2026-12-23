"""Build the deliberately limited query object exposed to memory methods."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MethodQuery:
    question: str
    options: dict[str, str] | None
    clue_ids: tuple[str, ...] = ()


_ORACLE_METHODS = {"oracle_clues", "oracle_structured"}


def method_query(qa: Any, method_name: str) -> MethodQuery:
    """Hide gold answers and annotations; expose clues only to explicit oracle baselines."""
    clues = tuple(qa.clue_ids or ()) if method_name in _ORACLE_METHODS else ()
    return MethodQuery(question=qa.question, options=qa.options, clue_ids=clues)
