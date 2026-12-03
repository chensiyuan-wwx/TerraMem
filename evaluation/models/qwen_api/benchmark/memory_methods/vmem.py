from __future__ import annotations

from typing import Any

import numpy as np

from ..dataset import HistoryTurn, QAItem
from .common import SimpleBM25, TextEncoder, SigLIPEncoder, build_blocks, normalize_scores, select_indices, turn_text


_VISUAL_HINTS = {
    "color", "colour", "look", "looks", "appearance", "image", "photo", "picture", "shape", "wearing",
    "left", "right", "above", "below", "behind", "front", "visible", "visual", "颜色", "图片", "图像", "照片",
    "长什么", "外观", "左边", "右边", "上方", "下方", "穿", "看到", "标志", "文字"
}


class VMemMethod:
    """Adapted V-Mem implementation for this harness.

    Implements modality lanes, shared-round score transfer, optional hypothetical visual
    anchor generation, and neighbor-span injection. It is designed to match the paper's
    main retrieval ideas while keeping the MiniCPM answer backbone fixed.
    """

    name = "vmem"

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.top_k = int(self.config.get("top_k", 4))
        self.neighbor_radius = int(self.config.get("neighbor_radius", 1))
        self.text_model = str(self.config.get("text_embedding_model", "sentence-transformers/all-MiniLM-L6-v2"))
        self.visual_model = str(self.config.get("visual_embedding_model", "google/siglip2-base-patch16-224"))
        self.use_hyde = bool(self.config.get("use_hypothetical_visual_anchor", True))
        self.history: list[HistoryTurn] = []
        self.docs: list[str] = []
        self.bm25 = None
        self.text_encoder = None
        self.text_emb = None
        self.visual_encoder = None
        self.visual_turn_emb = None

    def prepare(self, history: list[HistoryTurn], router=None) -> None:
        self.history = list(history)
        self.docs = [turn_text(t) for t in history]
        self.bm25 = SimpleBM25(self.docs)
        self.text_encoder = TextEncoder(self.text_model, device=self.config.get("embedding_device"))
        self.text_emb = self.text_encoder.encode(self.docs)
        self.visual_encoder = SigLIPEncoder(self.visual_model, device=str(self.config.get("visual_device", "auto")))

        all_paths: list[str] = []
        owners: list[int] = []
        for i, t in enumerate(history):
            for p in t.images:
                all_paths.append(p)
                owners.append(i)
        if all_paths:
            embs = self.visual_encoder.encode_images(all_paths)
            dim = embs.shape[1]
            agg = np.zeros((len(history), dim), dtype=np.float32)
            cnt = np.zeros(len(history), dtype=np.float32)
            for e, owner in zip(embs, owners):
                agg[owner] += e
                cnt[owner] += 1
            for i in range(len(history)):
                if cnt[i] > 0:
                    agg[i] /= cnt[i]
                    agg[i] /= np.linalg.norm(agg[i]) + 1e-8
            self.visual_turn_emb = agg
        else:
            self.visual_turn_emb = None

    def _visual_target_likelihood(self, question: str) -> float:
        q = question.lower()
        hits = sum(1 for x in _VISUAL_HINTS if x in q)
        return min(1.0, 0.25 + 0.25 * hits) if hits else 0.25

    def build_context(self, history: list[HistoryTurn], qa: QAItem, router=None):
        from ..methods import MemoryContext
        qtext = qa.question
        dense = self.text_emb @ self.text_encoder.encode(qtext)
        sparse = self.bm25.score(qtext)
        text_score = 0.55 * normalize_scores(dense) + 0.45 * normalize_scores(sparse)

        visual_score = np.zeros(len(self.history), dtype=np.float32)
        anchor = qtext
        if self.visual_turn_emb is not None:
            if self.use_hyde and router is not None:
                anchor = router.generate_auxiliary(
                    text=(
                        "Write one short hypothetical visual description of the historical image that would contain the evidence "
                        f"needed to answer this question. Do not answer the question. Question: {qtext}"
                    ),
                    image_paths=[],
                    max_new_tokens=int(self.config.get("anchor_max_new_tokens", 64)),
                )
            qv = self.visual_encoder.encode_text(anchor)
            visual_score = normalize_scores(self.visual_turn_emb @ qv)

        # Matching through shared rounds: evidence found in one lane boosts the bound content in the same turn.
        cross_boost = float(self.config.get("shared_round_boost", 0.20))
        text_x = np.clip(text_score + cross_boost * visual_score, 0.0, 1.5)
        visual_x = np.clip(visual_score + cross_boost * text_score, 0.0, 1.5)
        visual_weight = self._visual_target_likelihood(qtext)
        score = (1.0 - visual_weight) * text_x + visual_weight * visual_x

        ranked = select_indices(score, self.top_k)
        expanded: set[int] = set()
        for i in ranked:
            for j in range(max(0, i - self.neighbor_radius), min(len(self.history), i + self.neighbor_radius + 1)):
                expanded.add(j)
        inject = sorted(expanded)
        turns = [self.history[i] for i in inject]
        blocks, text, images = build_blocks(turns, include_images=True)
        return MemoryContext(
            blocks=blocks,
            text=text,
            images=images,
            metadata={
                "implementation": "adapted_vmem_modality_routed",
                "visual_target_weight": float(visual_weight),
                "anchor": anchor,
                "retrieved_turn_ids": [self.history[i].turn_id for i in ranked],
                "expanded_turn_ids": [self.history[i].turn_id for i in inject],
                "retrieval_eval_eligible": True,
                "retrieval_scores": [float(score[i]) for i in ranked],
                "history_turns_used": len(turns),
                "images_used": len(images),
            },
        )

    def close(self) -> None:
        return None
