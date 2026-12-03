"""Reusable history-only stores for the five non-Mem0 retrieval methods.

Keep query generation outside the store. JSON + numeric NPZ only, no pickle.
The factory installs this on retrieval methods; FC and Mem0 remain untouched.
"""
from __future__ import annotations

import functools
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from .common import SimpleBM25, turn_text
from ..store_lock import acquire_lock as _acquire_lock
from ..model_identity import checkpoint_identity

METHODS = {"semantic_rag_text", "semantic_rag_multimodal", "hybrid_rag", "dualmem", "mma", "mma_inspired"}
ARRAYS = {
    "semantic_rag_text": ("text_emb", "visual_emb", "mask"),
    "semantic_rag_multimodal": ("text_emb", "visual_emb", "mask"),
    "hybrid_rag": ("doc_emb",),
    "dualmem": ("verbal_emb", "visual_turn_emb"),
    "mma": ("text_emb", "visual_emb", "visual_mask"),
    "mma_inspired": ("text_emb", "visual_emb", "visual_mask"),
}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _identity(method, history, router):
    module = Path(sys.modules[type(method).__module__].__file__)
    base=Path(__file__).resolve().parents[2]
    sources = [Path(__file__), module, module.with_name("common.py"),
               module.with_name('caption_baselines.py'),base/'router/inference_utils.py',
               base/'router/local_text_memory.py',base/'benchmark/model_identity.py']
    if router is not None:
        router_module = sys.modules.get(type(router).__module__)
        source = getattr(router_module, "__file__", None)
        if source and Path(source).is_file():
            sources.append(Path(source))
    versions = {}
    for package in ("numpy", "torch", "transformers", "sentence-transformers"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    paths = dict.fromkeys(p for turn in history for p in turn.images)
    return {
        "schema": 1, "method": method.name,
        "history": [{"id": t.turn_id, "text": turn_text(t), "images": list(t.images)} for t in history],
        "image_sha256": {p: _sha(Path(p).read_bytes()) for p in paths},
        "method_config": method.config,
        "router_config": getattr(router, "config", {}),
        "checkpoint": checkpoint_identity(router),
        "sources": {p.name: _sha(p.read_bytes()) for p in sources},
        "versions": versions,
    }


def _capture(method):
    arrays = {}
    absent = []
    for name in ARRAYS[method.name]:
        value = getattr(method, name, None)
        if value is None:
            absent.append(name)
        else:
            arrays[name] = np.asarray(value)
            if arrays[name].dtype.hasobject:
                raise TypeError("Object arrays are not allowed in retrieval stores")
    state = {"absent_arrays": absent}
    for name in ("docs", "captions"):
        if hasattr(method, name):
            state[name] = getattr(method, name)
    if method.name == "hybrid_rag":
        # Save the actual lexical index, including tokens/DF and parameters.
        state["bm25"] = vars(method.bm25)
    return state, arrays


def _save(path, identity, method):
    state, arrays = _capture(method)
    payload = {"identity": identity, "state": state, "arrays": {
        name: {"shape": list(a.shape), "dtype": str(a.dtype), "sha256": _sha(a.tobytes())}
        for name, a in arrays.items()
    }}
    encoded = _json(payload)
    fd, tmp = tempfile.mkstemp(prefix=".store-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(stream, manifest_json=np.asarray(encoded),
                                manifest_sha256=np.asarray(_sha(encoded.encode())), **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _load(path, identity):
    with np.load(path, allow_pickle=False) as saved:
        encoded = str(saved["manifest_json"].item())
        if _sha(encoded.encode()) != str(saved["manifest_sha256"].item()):
            raise ValueError("Retrieval store manifest checksum mismatch")
        payload = json.loads(encoded)
        if payload["identity"] != identity:
            raise ValueError("Retrieval store identity mismatch")
        if set(saved.files) != set(payload["arrays"]) | {"manifest_json", "manifest_sha256"}:
            raise ValueError("Unexpected retrieval store array set")
        arrays = {}
        for name, info in payload["arrays"].items():
            a = saved[name].copy()
            if (list(a.shape) != info["shape"] or str(a.dtype) != info["dtype"]
                    or _sha(a.tobytes()) != info["sha256"]):
                raise ValueError("Retrieval store array checksum mismatch: " + name)
            if len(a) != len(identity["history"]):
                raise ValueError("Retrieval store row count mismatch")
            arrays[name] = a
        expected = set(ARRAYS[identity["method"]])
        if set(arrays) | set(payload["state"]["absent_arrays"]) != expected:
            raise ValueError("Incomplete retrieval store")
    return payload["state"], arrays


def _restore(method, history, state, arrays):
    module = sys.modules[type(method).__module__]
    method.history = list(history)
    for name in ARRAYS[method.name]:
        setattr(method, name, arrays.get(name))
    for name in ("docs", "captions"):
        if name in state:
            setattr(method, name, state[name])
    # Only query encoders are instantiated. No history is encoded on a hit.
    cfg = method.config
    text_model = cfg.get("text_embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
    visual_model = cfg.get("visual_embedding_model", "google/siglip2-base-patch16-224")
    text = module.TextEncoder(text_model, device=cfg.get("embedding_device", "cpu"))
    if method.name in {"semantic_rag_text", "semantic_rag_multimodal", "hybrid_rag"}:
        method.encoder = text
    else:
        method.text_encoder = text
    if method.name == "hybrid_rag":
        method.bm25 = SimpleBM25.__new__(SimpleBM25)
        method.bm25.__dict__.update(state["bm25"])
    elif method.name == "dualmem":
        method.visual_encoder = (module.SigLIPEncoder(visual_model, device=cfg.get("visual_device", "auto"))
                                 if method.visual_turn_emb is not None else None)
    else:
        method.visual_encoder = (module.SigLIPEncoder(visual_model, device=cfg.get("visual_device", "cpu"))
                                 if method.visual_emb is not None else None)


def enable_persistent_store(method):
    if method.name not in METHODS:
        return method
    prepare = method.prepare
    build_context = method.build_context

    @functools.wraps(prepare)
    def persistent_prepare(history, router=None):
        history = list(history)
        identity = _identity(method, history, router)
        key = _sha(_json(identity).encode())
        default_root = Path(__file__).resolve().parents[2] / "artifacts/memory_store_snapshots_v3"
        root = Path(method.config.get("store_dir", default_root)).resolve() / method.name / key
        root.mkdir(parents=True, exist_ok=True)
        path = root / "store.npz"
        lock = _acquire_lock(root / ".lock")
        try:
            if path.exists():
                state, arrays = _load(path, identity)
                _restore(method, history, state, arrays)
                status = "hit"
            else:
                # Do not import stale path-only legacy caches on a new identity.
                if method.name == "dualmem":
                    method.captions = {}
                    method.caption_cache_path = root / "captions.json"
                elif method.name in {"mma", "mma_inspired"}:
                    method.cache_dir = root / "visual_cache"
                prepare(history, router=router)
                _save(path, identity, method)
                _load(path, identity)
                status = "build"
        finally:
            lock.close()
        record = {"memory_cache_key": key, "store_snapshot_key": key,
                  "store_snapshot_path": str(path), "memory_store_path": str(path)}
        method.store_snapshot = record
        method.memory_store_metadata = {**record, "memory_cache_status": status}
        if not hasattr(method, "store_snapshots"):
            method.store_snapshots = []
        if record not in method.store_snapshots:
            method.store_snapshots.append(record)
        print(f"Retrieval store {status}: {method.name} {path}", flush=True)

    @functools.wraps(build_context)
    def persistent_context(*args, **kwargs):
        context = build_context(*args, **kwargs)
        context.metadata.update(method.memory_store_metadata)
        return context

    method.prepare = persistent_prepare
    method.build_context = persistent_context
    return method
