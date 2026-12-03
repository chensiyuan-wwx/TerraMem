from __future__ import annotations

from typing import Any

from ..dataset import HistoryTurn, QAItem
from .common import build_blocks


class QuestionOnlyMethod:
    name = "question_only"
    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
    def prepare(self, history: list[HistoryTurn], router=None) -> None:
        return None
    def build_context(self, history: list[HistoryTurn], qa: QAItem, router=None):
        from ..methods import MemoryContext
        return MemoryContext(metadata={"history_turns_used": 0, "images_used": 0, "implementation": "baseline", "retrieval_eval_eligible": False})
    def close(self) -> None:
        return None


class FullContextMultimodalMethod:
    name = "full_context_multimodal"
    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
    def prepare(self, history: list[HistoryTurn], router=None) -> None:
        return None
    def build_context(self, history: list[HistoryTurn], qa: QAItem, router=None):
        from ..methods import MemoryContext
        max_turns = int(self.config.get("max_turns", 0) or 0)
        max_images = int(self.config.get("max_images", 0) or 0)
        selected = history[-max_turns:] if max_turns > 0 else list(history)
        blocks, text, images = build_blocks(selected, include_images=True)
        if max_images > 0 and len(images) > max_images:
            keep = set(images[:max_images])
            blocks = [b for b in blocks if b.get("type") != "image" or b.get("path") in keep]
            images = images[:max_images]
        return MemoryContext(
            blocks=blocks,
            text=text,
            images=images,
            metadata={
                "history_turns_used": len(selected),
                "images_used": len(images),
                "implementation": "baseline",
                "retrieval_eval_eligible": False,
            },
        )
    def close(self) -> None:
        return None
