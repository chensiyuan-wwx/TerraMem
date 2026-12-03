from __future__ import annotations

import os
from importlib.metadata import version
from typing import Any

from ..dataset import HistoryTurn, QAItem
from .common import stable_history_id


class Mem0Method:
    """Mem0 OSS retrieval with InternVL-backed text extraction and local stores."""

    name = "mem0"

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.memory = None
        self.user_id = str(self.config.get("user_id", "visualmem"))
        self.top_k = int(self.config.get("top_k", 8))
        self.history_key = ""
        self.cache_key = ""
        self.cache_status = ""
        self.history: list[HistoryTurn] = []
        self.docs: list[str] = []
        self.captions: dict[str, str] = {}
        self.store_snapshots: list[dict[str, str]] = []

    def prepare(self, history: list[HistoryTurn], router=None) -> None:
        os.environ["MEM0_TELEMETRY"] = "false"
        try:
            import mem0  # noqa: F401
        except Exception as exc:
            raise RuntimeError("Mem0 method requires the official OSS package: pip install -r requirements-memory-official.txt") from exc
        if version("mem0ai") != "2.1.0":
            raise RuntimeError("InternVL local Mem0 is validated with mem0ai==2.1.0; verify before changing version")
        mem_cfg = self.config.get("mem0_config")
        if not isinstance(mem_cfg, dict) or not mem_cfg:
            raise RuntimeError("config/internvl35_8b_six_methods/methods/mem0.yaml needs a non-empty mem0_config")
        if mem_cfg.get("llm", {}).get("provider") != "internvl35_router":
            raise RuntimeError("InternVL Mem0 must use the shared internvl35_router LLM provider")
        if router is None or not hasattr(router, "generate_text_messages"):
            raise RuntimeError("InternVL Mem0 requires the InternVL text-message router")

        self.history = list(history)
        self.history_key = stable_history_id(history)
        self.captions, self.docs = self._prepare_history_text(history, router)
        from .legacy_mem0_cache import prepare_cached
        prepare_cached(self, history, mem_cfg, router)

    def _prepare_history_text(self, history, router):
        from .mem0_local_llm import caption_history
        return caption_history(history, router, self.config)

    def build_context(self, history: list[HistoryTurn], qa: QAItem, router=None):
        from ..methods import MemoryContext
        raw = self.memory.search(query=qa.question, filters={"user_id": self.user_id}, top_k=self.top_k)
        if isinstance(raw, dict):
            items = raw.get("results") or raw.get("memories") or []
        else:
            items = raw or []
        texts: list[str] = []
        ids: list[str] = []
        turn_ids: list[str] = []
        mapped_items = 0
        for index, item in enumerate(items):
            if isinstance(item, str):
                texts.append(item)
                ids.append(str(index))
                continue
            text = item.get("memory") or item.get("text") or item.get("content") or ""
            if text:
                texts.append(str(text))
                ids.append(str(item.get("id") or index))
                metadata = item.get("metadata") or {}
                if isinstance(metadata, dict):
                    turn_id = metadata.get("turn_id") or metadata.get("round_id")
                    if turn_id:
                        turn_ids.append(str(turn_id))
                        mapped_items += 1
        memory_text = "\n".join(f"- {text}" for text in texts)
        blocks = [{"type": "text", "text": memory_text}] if memory_text else []
        return MemoryContext(
            blocks=blocks,
            text=memory_text,
            images=[],
            metadata={
                "implementation": "official_mem0_oss_internvl_router_v1",
                "memory_scope": self.user_id,
                "memory_cache_key": self.cache_key,
                "memory_cache_status": self.cache_status,
                "mem0_version": version("mem0ai"),
                "memory_llm_calls": getattr(getattr(self.memory, "llm", None), "calls", None),
                "retrieved_memory_ids": ids,
                "retrieved_turn_ids": turn_ids,
                "retrieval_eval_eligible": bool(texts) and mapped_items == len(texts),
                "retrieval_id_mapping_coverage": (mapped_items / len(texts)) if texts else 0.0,
                "history_turns_used": len(texts),
                "images_used": 0,
            },
        )

    def close(self) -> None:
        try:
            if self.memory is not None:
                client = getattr(getattr(self.memory, "vector_store", None), "client", None)
                try:
                    if callable(getattr(client, "close", None)):
                        client.close()
                finally:
                    db = getattr(self.memory, "db", None)
                    if callable(getattr(db, "close", None)):
                        db.close()
            from .store_snapshot import archive_closed_mem0
            archive_closed_mem0(self)
        finally:
            self.memory = None
            handle = getattr(self, "_cache_lease", None)
            if handle is not None:
                handle.close()
                self._cache_lease = None
