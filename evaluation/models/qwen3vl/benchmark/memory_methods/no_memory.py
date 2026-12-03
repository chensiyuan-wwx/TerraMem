"""No-memory reference (analysis only, not a memory method): the model answers from the question (and options)
alone, with no dialogue history, no images and no retrieval. Measures how much of the benchmark can be answered
without remembering earlier sessions (priors, option bias, question wording). Never report it as a competitor.
"""
from __future__ import annotations

from typing import Any


class NoMemoryMethod:
    name = "no_memory"

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.name = str(self.config.get("name", "no_memory"))

    def prepare(self, history, router=None) -> None:
        return None

    def build_context(self, history, qa, router=None):
        from ..methods import MemoryContext
        return MemoryContext(blocks=[], text="", images=[], metadata={
            "implementation": "no_memory_v1", "retrieved_turn_ids": [], "retrieval_eval_eligible": False,
            "history_turns_used": 0, "images_used": 0})

    def close(self) -> None:
        return None
