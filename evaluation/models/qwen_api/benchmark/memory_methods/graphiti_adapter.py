from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any

from ..dataset import HistoryTurn, QAItem
from .common import turn_text


class GraphitiMethod:
    """Official Graphiti adapter with MiniCPM-based visual caption adaptation."""

    name = "graphiti"

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.graphiti = None
        self.top_k = int(self.config.get("top_k", 8))

    def _run(self, coro):
        return asyncio.run(coro)

    async def _prepare_async(self, history: list[HistoryTurn], router=None):
        try:
            from graphiti_core import Graphiti
            from graphiti_core.nodes import EpisodeType
        except Exception as exc:
            raise RuntimeError("Graphiti requires: pip install graphiti-core") from exc
        uri = str(self.config.get("neo4j_uri", "bolt://localhost:7687"))
        user = str(self.config.get("neo4j_user", "neo4j"))
        password = str(self.config.get("neo4j_password", "password"))
        self.graphiti = Graphiti(uri, user, password)
        base = datetime.now(timezone.utc) - timedelta(seconds=len(history))
        caption_visual = bool(self.config.get("caption_visual_history", True))
        for idx, turn in enumerate(history):
            body = turn_text(turn)
            if caption_visual and turn.images and router is not None:
                caps = []
                for img in turn.images:
                    cap = router.generate_auxiliary(
                        text="Describe the factual visual content in this historical image for a temporal memory graph.",
                        image_paths=[img],
                        max_new_tokens=int(self.config.get("caption_max_new_tokens", 80)),
                    )
                    caps.append(cap)
                if caps:
                    body += "\nVisual evidence: " + " | ".join(caps)
            await self.graphiti.add_episode(
                name=f"visualmem-{turn.turn_id}",
                episode_body=body,
                source=EpisodeType.message,
                source_description="visual-memory benchmark history turn",
                reference_time=base + timedelta(seconds=idx),
            )

    def prepare(self, history: list[HistoryTurn], router=None) -> None:
        self._run(self._prepare_async(history, router=router))

    async def _search_async(self, question: str):
        return await self.graphiti.search(question)

    def build_context(self, history: list[HistoryTurn], qa: QAItem, router=None):
        from ..methods import MemoryContext
        results = self._run(self._search_async(qa.question))
        results = list(results)[: self.top_k]
        facts: list[str] = []
        meta: list[dict[str, Any]] = []
        for r in results:
            fact = str(getattr(r, "fact", "") or "")
            if fact:
                facts.append(fact)
            meta.append({
                "uuid": str(getattr(r, "uuid", "")),
                "valid_at": str(getattr(r, "valid_at", "") or ""),
                "invalid_at": str(getattr(r, "invalid_at", "") or ""),
            })
        text = "\n".join(f"- {f}" for f in facts)
        return MemoryContext(
            blocks=[{"type": "text", "text": text}] if text else [],
            text=text,
            images=[],
            metadata={
                "implementation": "official_graphiti_adapter_visual_captioned",
                "retrieval_eval_eligible": False,
                "retrieved_facts": meta,
                "history_turns_used": len(facts),
                "images_used": 0,
            },
        )

    def close(self) -> None:
        if self.graphiti is not None:
            self._run(self.graphiti.close())
