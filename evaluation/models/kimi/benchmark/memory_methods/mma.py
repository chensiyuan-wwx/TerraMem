from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from ..dataset import HistoryTurn, QAItem
from .common import SigLIPEncoder, TextEncoder, build_blocks, normalize_scores, select_indices, stable_history_id, turn_text


class MMAMethod:
    """Adapted multimodal retrieval with evidence confidence and recency."""

    name = "mma"

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.name = str(self.config.get("name", "mma"))
        self.top_k = max(1, int(self.config.get("top_k", 4)))
        self.max_images = max(0, int(self.config.get("max_images", 4)))
        self.visual_weight = float(self.config.get("visual_weight", 0.5))
        self.confidence_weight = float(self.config.get("confidence_weight", 0.15))
        self.recency_weight = float(self.config.get("recency_weight", 0.10))
        self.text_model = str(self.config.get("text_embedding_model", "sentence-transformers/all-MiniLM-L6-v2"))
        self.visual_model = str(self.config.get("visual_embedding_model", "google/siglip2-base-patch16-224"))
        self.cache_dir = Path(str(self.config.get("cache_dir", "cache/mma_visual")))
        self.history: list[HistoryTurn] = []
        self.text_encoder = self.visual_encoder = None
        self.text_emb = self.visual_emb = None
        self.visual_mask = None

    def prepare(self, history: list[HistoryTurn], router=None) -> None:
        from .store_snapshot import preserve_store
        self.history = list(history)
        if not history:
            return
        self.text_encoder = TextEncoder(self.text_model, device=str(self.config.get("embedding_device", "cpu")))
        self.text_emb = self.text_encoder.encode([turn_text(t) for t in history])
        paths = [p for turn in history for p in turn.images]
        if not paths:
            self.visual_emb = self.visual_mask = None
            preserve_store(self, {"text_emb": self.text_emb}, router)
            return
        self.visual_encoder = SigLIPEncoder(self.visual_model, device=str(self.config.get("visual_device", "cpu")))
        key = hashlib.sha256((stable_history_id(history) + self.visual_model).encode("utf-8")).hexdigest()[:24]
        cache_file = self.cache_dir / f"{key}.npz"
        if cache_file.exists():
            with np.load(cache_file) as cached:
                self.visual_emb = cached["emb"]
                self.visual_mask = cached["mask"]
            if len(self.visual_emb) == len(history):
                preserve_store(self, {"text_emb": self.text_emb, "visual_emb": self.visual_emb,
                                      "visual_mask": self.visual_mask}, router)
                return
        # Encode unique images in bounded GPU batches, then retain each original
        # occurrence and its owner when aggregating per-turn embeddings.
        unique_paths = list(dict.fromkeys(paths))
        for path in unique_paths:
            if not Path(path).is_file():
                raise FileNotFoundError(f"MMA history image missing: {path}")
        vectors = dict(zip(unique_paths, self.visual_encoder.encode_images(unique_paths)))
        accum = None
        counts = np.zeros(len(history), dtype=np.float32)
        for index, turn in enumerate(history):
            for path in turn.images:
                if not Path(path).is_file():
                    raise FileNotFoundError(f"MMA history image missing: {path}")
                vector = vectors[path]
                if accum is None:
                    accum = np.zeros((len(history), len(vector)), dtype=np.float32)
                accum[index] += vector
                counts[index] += 1
        self.visual_mask = counts > 0
        self.visual_emb = accum / np.maximum(counts[:, None], 1)
        self.visual_emb /= np.maximum(np.linalg.norm(self.visual_emb, axis=1, keepdims=True), 1e-8)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_file, emb=self.visual_emb, mask=self.visual_mask)
        preserve_store(self, {"text_emb": self.text_emb, "visual_emb": self.visual_emb,
                              "visual_mask": self.visual_mask}, router)

    def build_context(self, history: list[HistoryTurn], qa: QAItem, router=None):
        from ..methods import MemoryContext

        if not self.history:
            return MemoryContext(metadata={"implementation": "adapted_mma", "retrieved_turn_ids": []})
        text = normalize_scores(self.text_emb @ self.text_encoder.encode(qa.question))
        visual = np.zeros(len(self.history), dtype=np.float32)
        if self.visual_emb is not None:
            visual = normalize_scores(self.visual_emb @ self.visual_encoder.encode_text(qa.question))
            visual = np.where(self.visual_mask, visual, 0.0)
        # Agreement between independent modalities is a transparent confidence proxy.
        confidence = np.where(self.visual_mask, 1.0 - np.abs(text - visual), text) if self.visual_mask is not None else text
        recency = np.linspace(0, 1, len(self.history), dtype=np.float32)
        blend = np.where(self.visual_mask, (1 - self.visual_weight) * text + self.visual_weight * visual, text) if self.visual_mask is not None else text
        score = (1 - self.confidence_weight - self.recency_weight) * blend + self.confidence_weight * confidence + self.recency_weight * recency
        ranked = select_indices(score, self.top_k)
        selected = [self.history[i] for i in sorted(ranked)]
        blocks, memory_text, images = build_blocks(selected, include_images=True)
        if len(images) > self.max_images:
            blocks = [b for b in blocks if b["type"] != "image"] + [{"type": "image", "path": p} for p in images[:self.max_images]]
            images = images[:self.max_images]
        return MemoryContext(
            blocks=blocks, text=memory_text, images=images,
            metadata={
                "implementation": "adapted_mma_siglip_confidence_recency",
                **getattr(self, "store_snapshot", {}),
                "retrieved_turn_ids": [self.history[i].turn_id for i in ranked],
                "retrieval_scores": [float(score[i]) for i in ranked],
                "confidence_scores": [float(confidence[i]) for i in ranked],
                "recency_scores": [float(recency[i]) for i in ranked],
                "retrieval_eval_eligible": True,
                "history_turns_used": len(selected),
                "images_used": len(images),
            },
        )

    def close(self) -> None:
        self.history = []
        self.text_encoder = self.visual_encoder = None
        self.text_emb = self.visual_emb = self.visual_mask = None
