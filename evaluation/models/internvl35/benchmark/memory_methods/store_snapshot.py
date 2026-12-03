"""Preserve exact retrieval stores and closed Mem0 databases with provenance."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np


def provenance(method, router=None):
    base = Path(__file__).resolve().parents[2]
    suite = base / "config/suite.json"
    router_config = getattr(router, "config", None) or getattr(method, "_snapshot_router_config", {})
    source = Path(sys.modules[type(method).__module__].__file__)
    files = [source, source.with_name("common.py"), source.with_name("caption_baselines.py"),
             source.with_name("mem0_local_llm.py"), source.with_name("legacy_mem0_cache.py"),
             base / "router/internvl35_local.py", base / "router/local_text_memory.py",
             base / "router/json_constraint.py"]
    if method.name == "mem0":
        try:
            spec = __import__("importlib.util", fromlist=["find_spec"]).find_spec("mem0")
            if spec and spec.origin:
                files.extend(Path(spec.origin).parent.rglob("*prompt*.py"))
        except (ImportError, AttributeError, ValueError):
            pass
    sources = {}
    for path in files:
        if path.is_file():
            sources[str(path)] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                  "source": path.read_text(encoding="utf-8")}
    return {
        "backbone_tag": json.loads(suite.read_text(encoding="utf-8"))["backbone_tag"] if suite.is_file()
                        else router_config.get("name", base.name),
        "router_config": router_config,
        "method_config": method.config,
        "generation_parameters": {
            "configured_temperature": router_config.get("temperature"),
            "configured_seed": router_config.get("seed"),
            "configured_do_sample": router_config.get("do_sample"),
            "seed_note": "null means no seed recorded in router config; not assumed zero",
            "mem0_llm_config": method.config.get("mem0_config", {}).get("llm"),
        },
        "prompt_and_implementation_sources": sources,
    }


def preserve_store(method, arrays, router=None):
    from .common import turn_text

    arrays = {key: np.asarray(value) for key, value in arrays.items() if value is not None}
    history = [{"turn_id": turn.turn_id, "text": turn_text(turn), "images": list(turn.images)}
               for turn in method.history]
    image_paths = list(dict.fromkeys(path for turn in method.history for path in turn.images))
    versions = {}
    for name in ("numpy", "torch", "transformers", "sentence-transformers"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    source = Path(sys.modules[type(method).__module__].__file__)
    manifest = {
        "schema": 2,
        "method": method.name,
        "history": history,
        "provenance": provenance(method, router),
        "captions": {path: method.captions[path] for path in image_paths
                     if path in getattr(method, "captions", {})},
        "image_sha256": {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in image_paths},
        "method_config": method.config,
        "router_config": getattr(router, "config", {}),
        "versions": versions,
        "argv": sys.argv,
        "implementation_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "common_sha256": hashlib.sha256(source.with_name("common.py").read_bytes()).hexdigest(),
        "arrays": {key: {"shape": list(value.shape), "dtype": str(value.dtype),
                         "sha256": hashlib.sha256(value.tobytes(order="C")).hexdigest()}
                   for key, value in arrays.items()},
    }
    encoded = json.dumps(manifest, ensure_ascii=False, sort_keys=True, default=str)
    key = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    root = Path(__file__).resolve().parents[2] / "artifacts/memory_store_snapshots_v2" / method.name
    root.mkdir(parents=True, exist_ok=True)
    target = root / (key + ".npz")
    if target.exists():
        with np.load(target, allow_pickle=False) as saved:
            if str(saved["manifest_json"].item()) != encoded:
                raise RuntimeError("Store snapshot manifest mismatch")
            for name, value in arrays.items():
                if not np.array_equal(saved[name], value, equal_nan=True):
                    raise RuntimeError("Store snapshot array mismatch: " + name)
    else:
        fd, temp = tempfile.mkstemp(prefix=".snapshot-", suffix=".tmp", dir=root)
        try:
            with os.fdopen(fd, "wb") as stream:
                np.savez_compressed(stream, manifest_json=np.array(encoded), **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, target)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)
    method.store_snapshot = {"store_snapshot_path": str(target.resolve()), "store_snapshot_key": key}
    snapshots = getattr(method, "store_snapshots", None)
    if snapshots is None:
        snapshots = method.store_snapshots = []
    if method.store_snapshot not in snapshots:
        snapshots.append(dict(method.store_snapshot))
    print("Retrieval store preserved: " + str(target), flush=True)


def archive_closed_mem0(method):
    """Copy the finished local store only after both DB handles have closed."""
    root = Path(method.config.get("state_dir", "cache/mem0_local")).expanduser().resolve()
    key = getattr(method, "cache_key", None)
    if not key:
        return
    marker = root / "_reuse_v1" / key / "manifest.json"
    if not marker.is_file():
        marker = root / "_legacy_reuse_v1" / key / "manifest.json"
    if not marker.is_file():
        return
    state = json.loads(marker.read_text(encoding="utf-8"))
    if state.get("status") != "complete" or state.get("dirty"):
        return
    parent = marker.parent if "_legacy_reuse_v1" in marker.parts else root
    store = (parent / state["store"]).resolve()
    if store.parent != parent.resolve():
        raise RuntimeError("Unexpected Mem0 store path")
    file_hashes = {str(path.relative_to(store)): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in sorted(store.rglob("*")) if path.is_file()}
    from .common import turn_text
    history = [{"turn_id": turn.turn_id, "text": turn_text(turn), "images": list(turn.images)}
               for turn in getattr(method, "history", [])]
    image_paths = list(dict.fromkeys(path for turn in history for path in turn["images"]))
    manifest = {
        "schema": 2,
        "method": "mem0",
        "cache_manifest": state,
        "provenance": provenance(method),
        "source_store": str(store),
        "argv": sys.argv,
        "history": history,
        "files": file_hashes,
        "image_sha256": {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in image_paths},
    }
    encoded = json.dumps(manifest, ensure_ascii=False, sort_keys=True, default=str)
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    destination_root = Path(__file__).resolve().parents[2] / "artifacts/memory_store_snapshots_v2/mem0"
    destination_root.mkdir(parents=True, exist_ok=True)
    target = destination_root / digest
    if target.exists():
        if (target / "manifest.json").read_text(encoding="utf-8") != encoded:
            raise RuntimeError("Mem0 snapshot manifest mismatch")
        for name, sha in file_hashes.items():
            if hashlib.sha256((target / "store" / name).read_bytes()).hexdigest() != sha:
                raise RuntimeError("Mem0 snapshot file mismatch: " + name)
    else:
        temp = Path(tempfile.mkdtemp(prefix=".snapshot-", dir=destination_root))
        try:
            shutil.copytree(store, temp / "store")
            (temp / "manifest.json").write_text(encoded, encoding="utf-8")
            os.rename(temp, target)
        finally:
            if temp.exists():
                shutil.rmtree(temp)
    method.store_snapshot_path = str(target.resolve())
    record = {"memory_cache_key": key, "store_snapshot_path": method.store_snapshot_path}
    snapshots = getattr(method, "store_snapshots", None)
    if snapshots is None:
        snapshots = method.store_snapshots = []
    if record not in snapshots:
        snapshots.append(record)
    print("Closed Mem0 store snapshot preserved: " + str(target), flush=True)
