from __future__ import annotations

import re
from typing import Any

import numpy as np

from ..dataset import HistoryTurn, QAItem
from .common import SimpleBM25, TextEncoder, build_blocks, normalize_scores, select_indices


class SimpleMemVMethod:
    """Extractive, image-preserving adaptation of session-chunked SimpleMem."""

    name = "simplemem_v"

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.top_k = max(1, int(self.config.get("top_k", 4)))
        self.chunk_size = max(1, int(self.config.get("chunk_size", 2)))
        self.max_turn_chars = max(80, int(self.config.get("max_turn_chars", 420)))
        self.max_images = max(0, int(self.config.get("max_images", 4)))
        self.alpha_dense = float(self.config.get("alpha_dense", 0.65))
        self.model_name = str(self.config.get("text_embedding_model", "sentence-transformers/all-MiniLM-L6-v2"))
        self.units: list[dict[str, Any]] = []
        self.bm25 = None
        self.encoder = None
        self.embeddings = None

    def prepare(self, history: list[HistoryTurn], router=None) -> None:
        self.units = []
        group: list[HistoryTurn] = []
        for turn in history:
            if group and (turn.session_id != group[0].session_id or len(group) >= self.chunk_size):
                self._append_unit(group)
                group = []
            group.append(turn)
        if group:
            self._append_unit(group)
        docs = [unit["text"] for unit in self.units]
        self.bm25 = SimpleBM25(docs)
        self.encoder = TextEncoder(self.model_name, device=str(self.config.get("embedding_device", "cpu"))) if docs else None
        self.embeddings = self.encoder.encode(docs) if docs else None

    def _append_unit(self, turns: list[HistoryTurn]) -> None:
        lines = []
        for turn in turns:
            # Keep assertions from the history, never generate new image descriptions.
            statement = " ".join(x for x in (turn.user, turn.assistant) if x)
            statement = re.sub(r"\s+", " ", statement).strip()[:self.max_turn_chars]
            lines.append(f"{turn.turn_id}: {statement}")
        self.units.append({"turns": list(turns), "text": "\n".join(lines)})

    def build_context(self, history: list[HistoryTurn], qa: QAItem, router=None):
        from ..methods import MemoryContext

        if not self.units:
            return MemoryContext(metadata={"implementation": "adapted_simplemem_v_extractive", "retrieved_turn_ids": []})
        dense = self.embeddings @ self.encoder.encode(qa.question)
        sparse = self.bm25.score(qa.question)
        score = self.alpha_dense * normalize_scores(dense) + (1 - self.alpha_dense) * normalize_scores(sparse)
        ranked = select_indices(score, self.top_k)
        ordered = sorted(ranked)
        selected = [t for i in ordered for t in self.units[i]["turns"]]
        blocks, _, _ = build_blocks(selected, include_images=True)
        # Use the compressed memory text, and keep the original images attached to each turn.
        compact = "\n\n".join(self.units[i]["text"] for i in ordered)
        selected_images = {p for t in selected for p in t.images}
        images: list[str] = []
        kept_blocks = []
        for block in blocks:
            if block["type"] == "image":
                path = block["path"]
                if path not in selected_images or len(images) >= self.max_images:
                    continue
                images.append(path)
            else:
                # Full turn text is replaced with compact memory, below.
                continue
            kept_blocks.append(block)
        kept_blocks.insert(0, {"type": "text", "text": compact})
        return MemoryContext(
            blocks=kept_blocks, text=compact, images=images,
            metadata={
                "implementation": "adapted_simplemem_v_extractive",
                "retrieved_turn_ids": [t.turn_id for i in ranked for t in self.units[i]["turns"]],
                "retrieval_scores": [float(score[i]) for i in ranked],
                "retrieval_eval_eligible": True,
                "history_turns_used": len(selected),
                "images_used": len(images),
            },
        )

    def close(self) -> None:
        self.units = []
        self.bm25 = self.encoder = self.embeddings = None
