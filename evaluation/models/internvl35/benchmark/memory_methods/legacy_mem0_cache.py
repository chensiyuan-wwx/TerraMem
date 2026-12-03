"""History-scoped, persistent stores for the local Mem0 adapter."""
from __future__ import annotations

import copy
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import uuid


def _atomic_json(path: Path, value) -> None:
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def _acquire_lock(path: Path):
    lock = path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            lock.seek(0, os.SEEK_END)
            if lock.tell() == 0:
                lock.write(b"\0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return lock
    except BaseException:
        lock.close()
        raise


def cache_identity(method, history, mem_cfg, router):
    from .common import turn_text

    cfg = copy.deepcopy(mem_cfg)
    if cfg.get("llm", {}).get("provider") != "internvl35_router":
        raise ValueError("Persistent InternVL Mem0 requires the in-process internvl35_router LLM")
    vector = cfg.setdefault("vector_store", {"provider": "qdrant", "config": {}})
    if vector.get("provider") != "qdrant":
        raise ValueError("Persistent InternVL Mem0 requires local Qdrant")
    vc = vector.setdefault("config", {})
    if any(vc.get(key) for key in ("host", "url", "port", "api_key")):
        raise ValueError("Use local Qdrant for history-scoped persistent storage")

    docs = list(getattr(method, "docs", []))
    if len(docs) != len(history):
        docs = [turn_text(turn) for turn in history]
    image_paths = list(dict.fromkeys(path for turn in history for path in turn.images))
    image_hashes = {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in image_paths}
    adapter_path = Path(__file__).with_name("mem0_adapter.py")
    llm_path = Path(__file__).with_name("mem0_local_llm.py")
    cache_path = Path(__file__)
    identity = {
        "schema": 2,
        "history": [{"turn_id": turn.turn_id, "text": text, "images": list(turn.images)}
                    for turn, text in zip(history, docs)],
        "image_sha256": image_hashes,
        "mem0_config": cfg,
        "namespace": str(method.config.get("user_id", "visualmem")),
        "state_dir": str(Path(method.config.get("state_dir", "cache/mem0_local")).resolve()),
        "router_config": getattr(router, "config", {}),
        "caption_max_new_tokens": int(method.config.get("caption_max_new_tokens", 192)),
        "versions": {
            name: version(package) for name, package in (
                ("mem0ai", "mem0ai"),
                ("qdrant_client", "qdrant-client"),
                ("sentence_transformers", "sentence-transformers"),
                ("transformers", "transformers"),
            )
        },
        "adapter_sha256": hashlib.sha256(adapter_path.read_bytes()).hexdigest(),
        "llm_sha256": hashlib.sha256(llm_path.read_bytes()).hexdigest(),
        "cache_impl_sha256": hashlib.sha256(cache_path.read_bytes()).hexdigest(),
    }
    return cfg, identity, docs


def prepare_cached(method, history, mem_cfg, router):
    cfg, identity, docs = cache_identity(method, history, mem_cfg, router)
    vc = cfg["vector_store"]["config"]
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()
    state_root = Path(method.config.get("state_dir", "cache/mem0_local")).expanduser().resolve()
    root = state_root / "_legacy_reuse_v1" / key
    root.mkdir(parents=True, exist_ok=True)
    lock = _acquire_lock(root / ".lock")
    method._cache_lease = lock
    method.cache_key = key
    method._snapshot_router_config = getattr(router, "config", {})
    try:
        marker = root / "manifest.json"
        state = json.loads(marker.read_text(encoding="utf-8")) if marker.is_file() else None
        hit = bool(state and state.get("status") == "complete")
        resume_build = bool(state and state.get('status') == 'building' and state.get('per_turn_checkpoint'))
        if state and state.get('status') == 'building' and not resume_build:
            raise RuntimeError('Legacy partial store requires verified recovery; refusing automatic rebuild')
        if resume_build and state.get('dirty'):
            raise RuntimeError('Mem0 was interrupted during a write; refusing duplicate replay. Inspect inflight_turn_id before recovery.')
        if hit or resume_build:
            if state.get("key") != key or state.get("total_turns") != len(history):
                raise RuntimeError("Invalid completed Mem0 manifest")
            store = (root / state["store"]).resolve()
            if (store.parent != root or not (store / "history.db").is_file()
                    or not (store / "qdrant" / "meta.json").is_file()):
                raise RuntimeError("Completed Mem0 store missing or invalid; refusing silent rebuild")
        else:
            if state:
                _atomic_json(root / ("abandoned-" + uuid.uuid4().hex + ".json"), state)
            store = root / uuid.uuid4().hex
            store.mkdir()
            state = {"key": key, "status": "building", "store": store.name,
                     "user_id": "internvl35-" + key[:16] + "-" + store.name,
                     "total_turns": len(history), "completed_turns": 0, "per_turn_checkpoint": True, "dirty": False}
            _atomic_json(marker, state)

        vc["path"] = str(store / "qdrant")
        vc.pop("on_disk", None)
        cfg["history_db_path"] = str(store / "history.db")
        from .mem0_local_llm import build_local_memory
        method.memory = build_local_memory(cfg, router)
        method.user_id = state["user_id"]
        method.cache_status = "hit" if hit else ("resume_build" if resume_build else "build")
        method.docs = docs
        if not hit:
            from mem0.exceptions import LLMError
            completed = int(state.get('completed_turns', 0))
            if not 0 <= completed <= len(history):
                raise RuntimeError('Invalid completed turn count')
            print(f'Mem0 build starting after {completed}/{len(history)} committed turns', flush=True)
            for index, (turn, text) in enumerate(zip(history, docs), 1):
                if index <= completed:
                    continue
                state.update(dirty=True, inflight_turn_id=turn.turn_id, inflight_index=index)
                _atomic_json(marker, state)
                try:
                    method.memory.add(
                        [{"role": "user", "content": text}],
                        user_id=method.user_id,
                        metadata={"turn_id": turn.turn_id, "history_key": method.history_key},
                    )
                except LLMError as exc:
                    # mem0ai 2.1 raises LLMError in phase 2, before DB writes.
                    state.update(dirty=False, last_error=str(exc))
                    _atomic_json(marker, state)
                    raise
                state.update(completed_turns=index, dirty=False)
                state.pop('inflight_turn_id', None)
                state.pop('inflight_index', None)
                state.pop('last_error', None)
                _atomic_json(marker, state)
                if index == 1 or index % 10 == 0 or index == len(docs):
                    print(f"Mem0 ingestion: {index}/{len(docs)} turns", flush=True)
            state["status"] = "complete"
            _atomic_json(marker, state)
        print(f"Legacy Mem0 cache {method.cache_status}: {root}", flush=True)
    except BaseException:
        try:
            method.close()
        except BaseException:
            pass
        raise
