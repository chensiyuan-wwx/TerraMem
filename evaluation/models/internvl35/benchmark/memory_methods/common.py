from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from tqdm import tqdm

from ..dataset import HistoryTurn


def turn_text(turn: HistoryTurn) -> str:
    parts: list[str] = []
    if turn.date:
        parts.append(f"Date: {turn.date}")
    if turn.session_id:
        parts.append(f"Session: {turn.session_id}")
    parts.append(f"Turn: {turn.turn_id}")
    if turn.user:
        parts.append(f"User: {turn.user}")
    if turn.assistant:
        parts.append(f"Assistant: {turn.assistant}")
    return "\n".join(parts)


def build_blocks(turns: list[HistoryTurn], captions: dict[str, str] | None = None, include_images: bool = True) -> tuple[list[dict[str, Any]], str, list[str]]:
    captions = captions or {}
    blocks: list[dict[str, Any]] = []
    text_lines: list[str] = []
    images: list[str] = []
    for turn in turns:
        t = turn_text(turn)
        blocks.append({"type": "text", "text": t})
        text_lines.append(t)
        for img in turn.images:
            cap = captions.get(img, "")
            if cap:
                cap_line = f"Visual caption: {cap}"
                blocks.append({"type": "text", "text": cap_line})
                text_lines.append(cap_line)
            if include_images:
                blocks.append({"type": "image", "path": img})
                images.append(img)
        text_lines.append("")
    return blocks, "\n".join(text_lines).strip(), images


def normalize_scores(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return values
    lo = float(values.min())
    hi = float(values.max())
    if hi - lo < 1e-8:
        return np.ones_like(values) if hi > 0 else np.zeros_like(values)
    return (values - lo) / (hi - lo)


def cosine_scores(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    query = np.asarray(query, dtype=np.float32)
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    if query.ndim > 1:
        query = query.reshape(-1)
    qn = np.linalg.norm(query) + 1e-8
    mn = np.linalg.norm(matrix, axis=1) + 1e-8
    return (matrix @ query) / (mn * qn)


def stable_history_id(history: list[HistoryTurn]) -> str:
    payload = [
        {
            "id": t.turn_id,
            "user": t.user,
            "assistant": t.assistant,
            "images": t.images,
            "date": t.date,
            "session": t.session_id,
        }
        for t in history
    ]
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:12]


_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    return [x.lower() for x in _TOKEN_RE.findall(text or "")]


class SimpleBM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.tokens = [tokenize(d) for d in docs]
        self.k1 = k1
        self.b = b
        self.n = len(self.tokens)
        self.avgdl = sum(len(t) for t in self.tokens) / max(1, self.n)
        self.df: dict[str, int] = {}
        for toks in self.tokens:
            for term in set(toks):
                self.df[term] = self.df.get(term, 0) + 1

    def score(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(self.n, dtype=np.float32)
        for i, doc in enumerate(self.tokens):
            if not doc:
                continue
            tf: dict[str, int] = {}
            for term in doc:
                tf[term] = tf.get(term, 0) + 1
            dl = len(doc)
            s = 0.0
            for term in q:
                df = self.df.get(term, 0)
                if df == 0:
                    continue
                idf = math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))
                f = tf.get(term, 0)
                denom = f + self.k1 * (1 - self.b + self.b * dl / max(self.avgdl, 1e-8))
                if denom > 0:
                    s += idf * f * (self.k1 + 1) / denom
            out[i] = s
        return out


class TextEncoder:
    def __init__(self, model_name: str, device: str | None = None):
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            raise RuntimeError(
                "Text retrieval requires sentence-transformers. Install: pip install sentence-transformers"
            ) from exc
        kwargs: dict[str, Any] = {}
        if device:
            kwargs["device"] = device
        self.model = SentenceTransformer(model_name, **kwargs)

    def encode(self, texts: str | list[str]) -> np.ndarray:
        single = isinstance(texts, str)
        arr = [texts] if single else texts
        emb = self.model.encode(
            arr,
            normalize_embeddings=True,
            show_progress_bar=len(arr) > 1,
        )
        emb = np.asarray(emb, dtype=np.float32)
        return emb[0] if single else emb


class SigLIPEncoder:
    def __init__(self, model_name_or_path: str, device: str = "auto"):
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
        except Exception as exc:
            raise RuntimeError("SigLIP retrieval requires transformers + torch.") from exc
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_name_or_path)
        self.model = AutoModel.from_pretrained(model_name_or_path)
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.model.to(self.device)
        self.model.eval()

    def _unwrap_features(self, output):
        """Return pooled embeddings across Transformers feature API versions."""
        if isinstance(output, self.torch.Tensor):
            return output
        pooled = getattr(output, "pooler_output", None)
        if pooled is not None:
            return pooled
        raise TypeError(f"Unsupported SigLIP feature output: {type(output).__name__}")

    def encode_text(self, texts: str | list[str]) -> np.ndarray:
        single = isinstance(texts, str)
        arr = [texts] if single else texts
        # SigLIP's text tower has a fixed position budget (64 for SigLIP2 base).
        # Tokenize directly so newer Processor APIs cannot drop truncation kwargs.
        max_length = int(self.model.config.text_config.max_position_embeddings)
        inputs = self.processor.tokenizer(
            arr, padding="max_length", truncation=True,
            max_length=max_length, return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.inference_mode():
            if hasattr(self.model, "get_text_features"):
                feat = self._unwrap_features(self.model.get_text_features(**inputs))
            else:
                feat = self.model.text_model(**inputs).pooler_output
        feat = self.torch.nn.functional.normalize(feat.float(), dim=-1)
        out = feat.cpu().numpy()
        return out[0] if single else out

    def encode_images(self, paths: list[str], batch_size: int = 16) -> np.ndarray:
        from PIL import Image
        if not paths:
            return np.zeros((0, 1), dtype=np.float32)
        batch_size = max(1, int(batch_size))
        outputs: list[np.ndarray] = []
        starts = range(0, len(paths), batch_size)
        progress = tqdm(
            starts,
            total=math.ceil(len(paths) / batch_size),
            desc="Memory prepare | SigLIP images",
            unit="batch",
            disable=len(paths) <= 1,
        )
        for start in progress:
            imgs = []
            for path in paths[start:start + batch_size]:
                with Image.open(path) as image:
                    imgs.append(image.convert("RGB"))
            inputs = self.processor(images=imgs, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with self.torch.inference_mode():
                if hasattr(self.model, "get_image_features"):
                    feat = self._unwrap_features(self.model.get_image_features(**inputs))
                else:
                    feat = self.model.vision_model(**inputs).pooler_output
            feat = self.torch.nn.functional.normalize(feat.float(), dim=-1)
            outputs.append(feat.cpu().numpy())
        return np.concatenate(outputs, axis=0)


def select_indices(scores: np.ndarray, top_k: int) -> list[int]:
    if len(scores) == 0:
        return []
    top_k = max(1, min(int(top_k), len(scores)))
    order = np.argsort(-scores)[:top_k]
    return [int(i) for i in order]
