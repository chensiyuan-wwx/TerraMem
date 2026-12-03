"""Shared question-independent captions and paired dense retrieval baselines."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .common import TextEncoder, SigLIPEncoder, build_blocks, normalize_scores, select_indices
from ..model_identity import checkpoint_identity, router_cache_identity

CAPTION_PROMPT = (
    "Describe the visible content of this remote-sensing image for later recall. "
    "Include spatial layout, boundaries, texture, relative positions and visible changes "
    "only when supported by the image. State uncertainty. Do not invent dates, locations, "
    "sensor modalities or objects. You have no evaluation question."
)


def caption_history(history, router, config):
    """Cache by image bytes, prompt, generation budget and router configuration."""
    paths = list(dict.fromkeys(p for t in history for p in t.images))
    if paths and router is None:
        raise RuntimeError("Captioned memory requires a VLM router")
    budget = int(config.get("caption_max_new_tokens", 192))
    provenance = json.dumps([CAPTION_PROMPT, budget, router_cache_identity(router), checkpoint_identity(router)],
                            sort_keys=True, default=str)
    root = Path(config.get("caption_cache", "cache/main9_captions_v1"))
    captions = {}
    for path in paths:
        digest = hashlib.sha256(provenance.encode() + Path(path).read_bytes()).hexdigest()
        target = root / (digest + ".json")
        if target.exists():
            caption = json.loads(target.read_text(encoding="utf-8"))["caption"]
        else:
            from ..parallel_inference import file_lease
            root.mkdir(parents=True, exist_ok=True)
            # Different histories may share an image. Serialize only this one
            # caption, then recheck after acquiring the cross-process lease.
            with file_lease(root / (digest + '.lock'), wait=True):
                if target.exists():
                    caption = json.loads(target.read_text(encoding='utf-8'))['caption']
                else:
                    caption = router.generate_auxiliary(text=CAPTION_PROMPT, image_paths=[path],
                                                        max_new_tokens=budget)
                    if not isinstance(caption, str) or not caption.strip():
                        raise RuntimeError(f"Empty generated caption: {path}")
                    temp = target.with_suffix(f'.{os.getpid()}.tmp')
                    temp.write_text(json.dumps({"caption": caption, "key": digest}, ensure_ascii=False), encoding="utf-8")
                    temp.replace(target)
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError(f"Invalid caption cache: {target}")
        captions[path] = caption
    docs = [build_blocks([t], captions, include_images=False)[1] for t in history]
    return captions, docs


class FullContextTextMethod:
    name = "full_context_text"

    def __init__(self, config=None):
        self.config = config or {}

    def prepare(self, history, router=None):
        self.history = list(history)
        self.captions, self.docs = caption_history(history, router, self.config)

    def build_context(self, history, qa, router=None):
        from ..methods import MemoryContext
        blocks, text, images = build_blocks(self.history, self.captions, include_images=False)
        return MemoryContext(blocks=blocks, text=text, images=images, metadata={
            "implementation": "full_context_text_generated_captions_v1",
            "history_turns_used": len(self.history), "images_used": 0,
            "retrieval_eval_eligible": False,
        })

    def close(self):
        self.history, self.docs, self.captions = [], [], {}


class SemanticRAGMethod(FullContextTextMethod):
    def __init__(self, config=None):
        super().__init__(config)
        self.visual = self.config.get("type") == "semantic_rag_multimodal"
        self.name = "semantic_rag_multimodal" if self.visual else "semantic_rag_text"
        self.top_k = int(self.config.get("top_k", 4))
        self.weight = float(self.config.get("visual_weight", 0.5))
        if self.top_k < 1 or not 0 <= self.weight <= 1:
            raise ValueError("top_k must be positive and visual_weight in [0, 1]")

    def prepare(self, history, router=None):
        super().prepare(history, router)
        self.encoder = self.visual_encoder = self.visual_emb = None
        self.mask = np.array([bool(t.images) for t in self.history])
        if not history:
            return
        self.encoder = TextEncoder(self.config.get("text_embedding_model", "sentence-transformers/all-MiniLM-L6-v2"),
                                   device=self.config.get("embedding_device", "cpu"))
        self.text_emb = self.encoder.encode(self.docs)
        if self.visual and self.mask.any():
            self.visual_encoder = SigLIPEncoder(self.config.get("visual_embedding_model", "google/siglip2-base-patch16-224"),
                                                device=self.config.get("visual_device", "cpu"))
            vectors = {}
            for turn in history:
                for path in turn.images:
                    if path not in vectors:
                        vectors[path] = self.visual_encoder.encode_images([path])[0]
            dim = len(next(iter(vectors.values())))
            self.visual_emb = np.zeros((len(history), dim), dtype=np.float32)
            for i, turn in enumerate(history):
                if turn.images:
                    vector = np.mean([vectors[p] for p in turn.images], axis=0)
                    self.visual_emb[i] = vector / max(float(np.linalg.norm(vector)), 1e-8)

    def build_context(self, history, qa, router=None):
        from ..methods import MemoryContext
        ranked = []
        scores = np.zeros(len(self.history))
        if self.history:
            scores = normalize_scores(self.text_emb @ self.encoder.encode(qa.question))
            if self.visual_emb is not None:
                raw = self.visual_emb @ self.visual_encoder.encode_text(qa.question)
                visual = np.zeros(len(self.history))
                visual[self.mask] = normalize_scores(raw[self.mask])
                scores = np.where(self.mask, (1-self.weight)*scores+self.weight*visual, scores)
            ranked = select_indices(scores, self.top_k)
        selected = [self.history[i] for i in sorted(ranked)]
        blocks, text, images = build_blocks(selected, self.captions, include_images=self.visual)
        return MemoryContext(blocks=blocks, text=text, images=images, metadata={
            "implementation": self.name + "_paired_caption_dense_v1",
            "retrieved_turn_ids": [self.history[i].turn_id for i in ranked],
            "retrieval_scores": [float(scores[i]) for i in ranked],
            "retrieval_eval_eligible": True, "history_turns_used": len(selected),
            "images_used": len(images),
        })

    def close(self):
        super().close()
        self.encoder = self.visual_encoder = self.text_emb = self.visual_emb = None
