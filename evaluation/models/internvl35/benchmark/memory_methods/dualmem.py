from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from ..dataset import HistoryTurn, QAItem
from .common import TextEncoder, SigLIPEncoder, build_blocks, normalize_scores, select_indices, turn_text


class DualMemMethod:
    """Adapted DualMem implementation for this benchmark harness.

    It keeps a verbal code (SBERT) and a visual code (SigLIP-2) per history turn,
    fuses retrieval scores, and injects the selected raw image(s) plus optional captions.
    The algorithmic structure follows the published DualMem idea, but this is not vendored
    code from the DMV-Bench repository. Report it as an adapted implementation unless you
    later switch to the official repository implementation.
    """

    name = "dualmem"

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.top_k = int(self.config.get("top_k", 4))
        self.alpha_visual = float(self.config.get("alpha_visual", 0.75))
        self.text_model = str(self.config.get("text_embedding_model", "sentence-transformers/all-MiniLM-L6-v2"))
        self.visual_model = str(self.config.get("visual_embedding_model", "google/siglip2-base-patch16-224"))
        self.caption_images = bool(self.config.get("caption_images", True))
        self.caption_cache_path = Path(str(self.config.get("caption_cache", "cache/dualmem_captions.json")))
        self.history: list[HistoryTurn] = []
        self.text_encoder = None
        self.visual_encoder = None
        self.verbal_emb = None
        self.visual_turn_emb = None
        self.captions: dict[str, str] = {}

    def _load_captions(self) -> None:
        if self.caption_cache_path.exists():
            self.captions = json.loads(self.caption_cache_path.read_text(encoding="utf-8"))

    def _save_captions(self) -> None:
        self.caption_cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.caption_cache_path.write_text(json.dumps(self.captions, ensure_ascii=False, indent=2), encoding="utf-8")

    def prepare(self, history: list[HistoryTurn], router=None) -> None:
        self.history = list(history)
        self._load_captions()
        if self.caption_images:
            if router is None:
                raise RuntimeError("DualMem caption_images=true requires a VLM router.")
            all_images = list(dict.fromkeys(img for turn in history for img in turn.images))
            pending = [img for img in all_images if img not in self.captions]
            with tqdm(
                total=len(all_images),
                initial=len(all_images) - len(pending),
                desc="DualMem prepare | captions",
                unit="image",
            ) as progress:
                for img in pending:
                    self.captions[img] = router.generate_auxiliary(
                        text="Describe this image factually in one concise sentence for long-term memory retrieval.",
                        image_paths=[img],
                        max_new_tokens=int(self.config.get("caption_max_new_tokens", 80)),
                    )
                    self._save_captions()
                    progress.update(1)

        verbal_docs: list[str] = []
        for turn in history:
            caps = [self.captions.get(p, "") for p in turn.images if self.captions.get(p, "")]
            verbal_docs.append(turn_text(turn) + ("\nVisual captions: " + " | ".join(caps) if caps else ""))

        self.text_encoder = TextEncoder(self.text_model, device=self.config.get("embedding_device"))
        self.verbal_emb = self.text_encoder.encode(verbal_docs)

        self.visual_encoder = SigLIPEncoder(self.visual_model, device=str(self.config.get("visual_device", "auto")))
        all_paths: list[str] = []
        owners: list[int] = []
        for i, turn in enumerate(history):
            for p in turn.images:
                all_paths.append(p)
                owners.append(i)
        if all_paths:
            image_emb = self.visual_encoder.encode_images(all_paths)
            dim = image_emb.shape[1]
            turn_emb = np.zeros((len(history), dim), dtype=np.float32)
            counts = np.zeros(len(history), dtype=np.float32)
            for e, owner in zip(image_emb, owners):
                turn_emb[owner] += e
                counts[owner] += 1
            for i in range(len(history)):
                if counts[i] > 0:
                    turn_emb[i] /= counts[i]
                    n = np.linalg.norm(turn_emb[i]) + 1e-8
                    turn_emb[i] /= n
            self.visual_turn_emb = turn_emb
        else:
            self.visual_turn_emb = None

        from .store_snapshot import preserve_store
        preserve_store(self, {"verbal_emb": self.verbal_emb, "visual_turn_emb": self.visual_turn_emb}, router)

    def build_context(self, history: list[HistoryTurn], qa: QAItem, router=None):
        from ..methods import MemoryContext
        verbal = self.verbal_emb @ self.text_encoder.encode(qa.question)
        verbal_n = normalize_scores(verbal)
        if self.visual_turn_emb is not None:
            qv = self.visual_encoder.encode_text(qa.question)
            visual = self.visual_turn_emb @ qv
            visual_n = normalize_scores(visual)
        else:
            visual_n = np.zeros(len(self.history), dtype=np.float32)
        score = self.alpha_visual * visual_n + (1.0 - self.alpha_visual) * verbal_n
        ranked = select_indices(score, self.top_k)
        inject = sorted(ranked)
        turns = [self.history[i] for i in inject]
        blocks, text, images = build_blocks(turns, captions=self.captions, include_images=True)
        return MemoryContext(
            blocks=blocks,
            text=text,
            images=images,
            metadata={
                "implementation": "adapted_dualmem_siglip2_sbert",
                **getattr(self, "store_snapshot", {}),
                "alpha_visual": self.alpha_visual,
                "retrieved_turn_ids": [self.history[i].turn_id for i in ranked],
                "retrieval_eval_eligible": True,
                "retrieval_scores": [float(score[i]) for i in ranked],
                "history_turns_used": len(turns),
                "images_used": len(images),
            },
        )

    def close(self) -> None:
        return None
