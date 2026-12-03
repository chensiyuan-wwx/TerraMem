"""Oracle evidence (analysis only, not a memory method): the context is exactly the question's gold clue turns,
in history order, with their original images. It gives each backbone a perfect-retrieval upper bound, so a memory
method's score can be read as a fraction of what that backbone can do with the right evidence.
Reads qa.clue_ids by design; never report it as a competing method.
"""
from __future__ import annotations

from typing import Any

from .common import build_blocks


class OracleCluesMethod:
    name = "oracle_clues"

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.name = str(self.config.get("name", "oracle_clues"))
        self.include_images = bool(self.config.get("include_images", True))

    def prepare(self, history, router=None) -> None:
        return None

    def build_context(self, history, qa, router=None):
        from ..methods import MemoryContext
        clues = set(qa.clue_ids or [])
        selected = [t for t in history if t.turn_id in clues]
        blocks, text, images = build_blocks(selected, include_images=self.include_images)
        return MemoryContext(blocks=blocks, text=text, images=images, metadata={
            "implementation": "oracle_clues_v1", "retrieved_turn_ids": [t.turn_id for t in selected],
            "clues_found": len(selected), "clues_expected": len(clues),
            "retrieval_eval_eligible": False, "history_turns_used": len(selected), "images_used": len(images)})

    def close(self) -> None:
        return None
