from __future__ import annotations

from typing import Any

from ..dataset import HistoryTurn, QAItem
from .common import turn_text


class HippoRAG2Method:
    """Official HippoRAG 2 adapter.

    History turns are indexed as documents. Visual history is captioned with MiniCPM and
    appended to each document before HippoRAG indexing. HippoRAG's retrieve() output is
    then injected into MiniCPM for final answering.
    """

    name = "hipporag2"

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.hippo = None
        self.top_k = int(self.config.get("top_k", 5))

    def prepare(self, history: list[HistoryTurn], router=None) -> None:
        try:
            from hipporag import HippoRAG
        except Exception as exc:
            raise RuntimeError("HippoRAG2 requires the official package: pip install hipporag") from exc
        docs: list[str] = []
        caption_visual = bool(self.config.get("caption_visual_history", True))
        for turn in history:
            text = turn_text(turn)
            if caption_visual and turn.images and router is not None:
                caps = []
                for img in turn.images:
                    caps.append(router.generate_auxiliary(
                        text="Describe the factual visual content in this historical image for long-term memory indexing.",
                        image_paths=[img],
                        max_new_tokens=int(self.config.get("caption_max_new_tokens", 80)),
                    ))
                if caps:
                    text += "\nVisual evidence: " + " | ".join(caps)
            docs.append(text)

        kwargs: dict[str, Any] = {
            "save_dir": str(self.config.get("save_dir", "cache/hipporag2")),
            "llm_model_name": str(self.config.get("llm_model_name", "gpt-4o-mini")),
            "embedding_model_name": str(self.config.get("embedding_model_name", "text-embedding-3-small")),
        }
        for key in ["llm_base_url", "embedding_provider", "embedding_base_url"]:
            if self.config.get(key):
                kwargs[key] = self.config[key]
        self.hippo = HippoRAG(**kwargs)
        self.hippo.index(docs=docs)

    def _extract_passages(self, result: Any) -> list[str]:
        # Current HippoRAG returns query solutions / retrieval results whose exact field names
        # vary across versions. Keep the adapter tolerant to common public result shapes.
        candidates: list[Any] = []
        if isinstance(result, list):
            if len(result) == 1 and not isinstance(result[0], str):
                candidates = [result[0]]
            else:
                candidates = result
        else:
            candidates = [result]
        texts: list[str] = []
        for obj in candidates:
            if isinstance(obj, str):
                texts.append(obj)
                continue
            if isinstance(obj, dict):
                for key in ["docs", "passages", "retrieved_passages", "contexts", "context"]:
                    val = obj.get(key)
                    if val:
                        candidates.extend(val if isinstance(val, list) else [val])
                for key in ["text", "content", "passage"]:
                    if obj.get(key):
                        texts.append(str(obj[key]))
                continue
            for key in ["docs", "passages", "retrieved_passages", "contexts", "context"]:
                val = getattr(obj, key, None)
                if val:
                    candidates.extend(val if isinstance(val, list) else [val])
            for key in ["text", "content", "passage"]:
                val = getattr(obj, key, None)
                if val:
                    texts.append(str(val))
        # stable dedupe
        out: list[str] = []
        seen = set()
        for t in texts:
            if t not in seen:
                seen.add(t)
                out.append(t)
        return out[: self.top_k]

    def build_context(self, history: list[HistoryTurn], qa: QAItem, router=None):
        from ..methods import MemoryContext
        if hasattr(self.hippo, "retrieve"):
            result = self.hippo.retrieve([qa.question])
            texts = self._extract_passages(result)
        else:
            raise RuntimeError(
                "Installed HippoRAG version has no public retrieve() method. Upgrade hipporag or use the official repo main branch."
            )
        text = "\n\n".join(texts)
        return MemoryContext(
            blocks=[{"type": "text", "text": text}] if text else [],
            text=text,
            images=[],
            metadata={
                "implementation": "official_hipporag2_adapter_visual_captioned",
                "retrieval_eval_eligible": False,
                "retrieved_passages": len(texts),
                "history_turns_used": len(texts),
                "images_used": 0,
            },
        )

    def close(self) -> None:
        close = getattr(self.hippo, "close", None)
        if callable(close):
            close()
