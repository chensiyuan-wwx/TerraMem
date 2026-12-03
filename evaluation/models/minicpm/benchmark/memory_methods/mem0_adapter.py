from __future__ import annotations

import uuid
import os
import copy
from pathlib import Path
from importlib.metadata import version
from typing import Any

from ..dataset import HistoryTurn, QAItem
from .common import stable_history_id
from .caption_baselines import caption_history


class Mem0Method:
    """Official Mem0 OSS adapter.

    Mem0 performs its own memory extraction/storage/retrieval. MiniCPM remains the final
    answer backbone: retrieved Mem0 memories are injected as text context.
    """

    name = "mem0"

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.memory = None
        self.user_id = str(self.config.get("user_id", "visualmem-user"))
        self.top_k = int(self.config.get("top_k", 8))
        self.history_key = ""

    def prepare(self, history: list[HistoryTurn], router=None) -> None:
        os.environ['MEM0_TELEMETRY'] = 'false'
        try:
            from mem0 import Memory
        except Exception as exc:
            raise RuntimeError("Mem0 method requires the official OSS package: pip install mem0ai") from exc
        mem_cfg = self.config.get("mem0_config")
        if not isinstance(mem_cfg, dict) or not mem_cfg:
            raise RuntimeError(
                "config/methods/mem0.yaml needs a non-empty mem0_config. See config/external/mem0_example.yaml."
            )
        self.history_key = stable_history_id(history)
        scoped_user = f"{self.config.get('user_id', 'visualmem')}-{self.history_key}-{uuid.uuid4().hex}"
        mem_cfg = copy.deepcopy(mem_cfg)
        if mem_cfg.get('llm', {}).get('provider') == 'minicpm_router':
            if version('mem0ai') != '2.1.0':
                raise RuntimeError('Local Mem0 JSON adapter is validated with mem0ai==2.1.0; verify before changing version')
            # Reuse the completed history-only store across MCQ/OpenQA runs,
            # while retaining an exclusive lease for the embedded databases.
            from .mem0_cache import prepare_cached
            self.history = list(history)
            self._snapshot_router_config = getattr(router, 'config', {})
            prepare_cached(self, history, router, mem_cfg)
            return
        else:
            self.user_id = scoped_user
            self.memory = Memory.from_config(mem_cfg)
            self.backend = 'external'
        _, docs = caption_history(history, router, self.config)
        self.written_memories = 0
        for index, (turn, message_content) in enumerate(zip(history, docs), 1):
            result = self.memory.add(
                [{"role": "user", "content": message_content}],
                user_id=self.user_id,
                metadata={"turn_id": turn.turn_id, "history_key": self.history_key},
            )
            self.written_memories += len(result.get('results', [])) if isinstance(result, dict) else 0
            if index == 1 or index % 10 == 0 or index == len(docs):
                print(f'Mem0 ingestion: {index}/{len(docs)} turns, {self.written_memories} written memories', flush=True)

    def build_context(self, history: list[HistoryTurn], qa: QAItem, router=None):
        from ..methods import MemoryContext
        if self.backend == 'minicpm_router':
            raw = self.memory.search(query=qa.question, filters={'user_id': self.user_id}, top_k=self.top_k)
        else:
            raw = self.memory.search(query=qa.question, user_id=self.user_id, limit=self.top_k)
        if isinstance(raw, dict):
            items = raw.get("results") or raw.get("memories") or []
        else:
            items = raw or []
        texts: list[str] = []
        ids: list[str] = []
        turn_ids: list[str] = []
        mapped_items = 0
        for i, item in enumerate(items):
            if isinstance(item, str):
                texts.append(item)
                ids.append(str(i))
                continue
            text = item.get("memory") or item.get("text") or item.get("content") or ""
            if text:
                texts.append(str(text))
                ids.append(str(item.get("id") or i))
                metadata = item.get("metadata") or {}
                if isinstance(metadata, dict):
                    turn_id = metadata.get("turn_id") or metadata.get("round_id")
                    if turn_id:
                        turn_ids.append(str(turn_id))
                        mapped_items += 1
        memory_text = "\n".join(f"- {t}" for t in texts)
        blocks = [{"type": "text", "text": memory_text}] if memory_text else []
        return MemoryContext(
            blocks=blocks,
            text=memory_text,
            images=[],
            metadata={
                "implementation": "official_mem0_text_caption_adapter_v1",
                "memory_scope": self.user_id,
                "memory_backend": self.backend,
                "memory_cache_key": getattr(self, 'cache_key', None),
                "memory_cache_status": getattr(self, 'cache_status', None),
                "memory_llm_calls_this_prepare": getattr(self, 'memory_llm_calls_this_prepare', None),
                "mem0_version": version('mem0ai') if self.backend == 'minicpm_router' else None,
                "memory_llm_calls": getattr(self.memory.llm, 'calls', None) if hasattr(self.memory, 'llm') else None,
                "written_memories": self.written_memories,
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
                store = getattr(self.memory, "vector_store", None)
                client = getattr(store, "client", None)
                close = getattr(client, "close", None)
                try:
                    if callable(close):
                        close()
                finally:
                    db_close = getattr(getattr(self.memory, 'db', None), 'close', None)
                    if callable(db_close):
                        db_close()
                # The copy is made only after both databases are closed and
                # before the cache lease is released.
                if getattr(self, 'backend', None) == 'minicpm_router':
                    from .store_snapshot import archive_closed_mem0
                    archive_closed_mem0(self)
        finally:
            self.memory = None
            lease = getattr(self, '_cache_lease', None)
            if lease is not None:
                lease.close()
                self._cache_lease = None
