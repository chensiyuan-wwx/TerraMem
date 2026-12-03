from __future__ import annotations

from typing import Any

import numpy as np

from ..dataset import HistoryTurn, QAItem
from .common import SimpleBM25, TextEncoder, build_blocks, normalize_scores, select_indices, turn_text


class HybridRAGMethod:
    name = "hybrid_rag"

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.top_k = int(self.config.get("top_k", 6))
        self.alpha_dense = float(self.config.get("alpha_dense", 0.6))
        self.text_model = str(self.config.get("text_embedding_model", "sentence-transformers/all-MiniLM-L6-v2"))
        self.device = self.config.get("embedding_device")
        self.history: list[HistoryTurn] = []
        self.docs: list[str] = []
        self.bm25 = None
        self.encoder = None
        self.doc_emb = None

    def prepare(self, history: list[HistoryTurn], router=None) -> None:
        self.history = list(history)
        self.docs = [turn_text(t) for t in history]
        self.bm25 = SimpleBM25(self.docs)
        self.encoder = TextEncoder(self.text_model, device=self.device)
        self.doc_emb = self.encoder.encode(self.docs)

    def build_context(self, history: list[HistoryTurn], qa: QAItem, router=None):
        from ..methods import MemoryContext
        dense = self.doc_emb @ self.encoder.encode(qa.question)
        sparse = self.bm25.score(qa.question)
        dense_n = normalize_scores(dense)
        sparse_n = normalize_scores(sparse)
        score = self.alpha_dense * dense_n + (1.0 - self.alpha_dense) * sparse_n
        ranked = select_indices(score, self.top_k)
        inject = sorted(ranked) if self.config.get("inject_order", "chronological") == "chronological" else ranked
        turns = [self.history[i] for i in inject]
        blocks, text, images = build_blocks(turns, include_images=bool(self.config.get("include_images", True)))
        return MemoryContext(
            blocks=blocks,
            text=text,
            images=images,
            metadata={
                "implementation": "local_hybrid_bm25_dense",
                "retrieved_turn_ids": [self.history[i].turn_id for i in ranked],
                "retrieval_eval_eligible": True,
                "retrieval_scores": [float(score[i]) for i in ranked],
                "history_turns_used": len(turns),
                "images_used": len(images),
            },
        )

    def close(self) -> None:
        return None
