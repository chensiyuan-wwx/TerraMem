"""Archive the exact retrieval stores used by a prepared memory method."""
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
    files = [
        source,
        source.with_name("common.py"),
        source.with_name("caption_baselines.py"),
        source.with_name("mem0_local_llm.py"),
        base / "router/minicpm_local.py",
        base / "router/json_constraint.py",
    ]
    sources = {}
    if method.name == "mem0":
        try:
            spec = __import__("importlib.util", fromlist=["find_spec"]).find_spec("mem0")
            if spec and spec.origin:
                files.extend(Path(spec.origin).parent.rglob("*prompt*.py"))
        except (ImportError, AttributeError):
            pass
    for path in files:
        if path.is_file():
            sources[str(path)] = {
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "source": path.read_text(encoding="utf-8"),
            }
    backbone_tag = router_config.get("name", base.name) if isinstance(router_config, dict) else base.name
    if suite.is_file():
        try:
            backbone_tag = json.loads(suite.read_text(encoding="utf-8")).get("backbone_tag", backbone_tag)
        except (OSError, ValueError):
            pass
    mem0_llm = method.config.get("mem0_config", {}).get("llm") if method.name == "mem0" else None
    return {
        "backbone_tag": backbone_tag,
        "router_config": router_config,
        "method_config": method.config,
        "generation_parameters": {
            "configured_temperature": router_config.get("temperature") if isinstance(router_config, dict) else None,
            "configured_seed": router_config.get("seed") if isinstance(router_config, dict) else None,
            "configured_do_sample": router_config.get("do_sample") if isinstance(router_config, dict) else None,
            "seed_note": "null means no seed recorded in router config; not assumed zero",
            "mem0_llm_config": mem0_llm,
        },
        "prompt_and_implementation_sources": sources,
    }


def preserve_store(method, arrays, router=None):
    """Write an immutable, content-addressed copy of the prepared arrays."""
    from .common import turn_text

    arrays = {key: np.asarray(value) for key, value in arrays.items() if value is not None}
    history = [
        {"turn_id": turn.turn_id, "text": turn_text(turn), "images": list(turn.images)}
        for turn in getattr(method, "history", [])
    ]
    image_paths = dict.fromkeys(path for turn in getattr(method, "history", []) for path in turn.images)
    versions = {}
    for package in ("numpy", "torch", "transformers", "sentence-transformers"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    source = Path(sys.modules[type(method).__module__].__file__)
    manifest = {
        "schema": 2,
        "method": method.name,
        "history": history,
        "provenance": provenance(method, router),
        "captions": {
            path: method.captions[path]
            for path in image_paths
            if path in getattr(method, "captions", {})
        },
        "image_sha256": {
            path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in image_paths
        },
        "method_config": method.config,
        "router_config": getattr(router, "config", {}),
        "versions": versions,
        "argv": sys.argv,
        "implementation_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "common_sha256": hashlib.sha256(source.with_name("common.py").read_bytes()).hexdigest(),
        "arrays": {
            key: {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "sha256": hashlib.sha256(value.tobytes(order="C")).hexdigest(),
            }
            for key, value in arrays.items()
        },
    }
    encoded = json.dumps(manifest, ensure_ascii=False, sort_keys=True, default=str)
    key = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    root = Path(__file__).resolve().parents[2] / "artifacts/memory_store_snapshots_v2" / method.name
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{key}.npz"
    if target.exists():
        with np.load(target, allow_pickle=False) as saved:
            if str(saved["manifest_json"].item()) != encoded:
                raise RuntimeError("Store snapshot manifest mismatch")
            for name, value in arrays.items():
                if not np.array_equal(saved[name], value, equal_nan=True):
                    raise RuntimeError(f"Store snapshot array mismatch: {name}")
    else:
        fd, temporary = tempfile.mkstemp(prefix=".snapshot-", suffix=".tmp", dir=root)
        try:
            with os.fdopen(fd, "wb") as stream:
                np.savez_compressed(stream, manifest_json=np.array(encoded), **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, target)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    method.store_snapshot = {
        "store_snapshot_path": str(target.resolve()),
        "store_snapshot_key": key,
    }
    print(f"Retrieval store preserved: {target}", flush=True)


def archive_closed_mem0(method):
    """Copy a completed, closed local Mem0 store while its cache lease is held."""
    root = Path(method.config.get("state_dir", "cache/mem0_local")).resolve()
    key = getattr(method, "cache_key", None)
    if not key:
        return
    marker = root / "_reuse_v1" / key / "manifest.json"
    if not marker.exists():
        marker = root / "_legacy_reuse_v1" / key / "manifest.json"
    if not marker.exists():
        return
    state = json.loads(marker.read_text(encoding="utf-8"))
    if state.get("status") != "complete" or state.get("dirty"):
        return
    parent = marker.parent if "_legacy_reuse_v1" in marker.parts else root
    store = (parent / state["store"]).resolve()
    if store.parent != parent:
        raise RuntimeError("Unexpected Mem0 store path")
    file_hashes = {
        str(path.relative_to(store)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(store.rglob("*"))
        if path.is_file()
    }
    from .common import turn_text

    history = [
        {"turn_id": turn.turn_id, "text": turn_text(turn), "images": list(turn.images)}
        for turn in getattr(method, "history", [])
    ]
    image_paths = dict.fromkeys(path for item in history for path in item["images"])
    manifest = {
        "schema": 2,
        "method": "mem0",
        "cache_manifest": state,
        "provenance": provenance(method),
        "source_store": str(store),
        "argv": sys.argv,
        "history": history,
        "files": file_hashes,
        "image_sha256": {
            path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in image_paths
        },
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
                raise RuntimeError("Mem0 snapshot file mismatch")
    else:
        temporary = Path(tempfile.mkdtemp(prefix=".snapshot-", dir=destination_root))
        try:
            shutil.copytree(store, temporary / "store")
            (temporary / "manifest.json").write_text(encoded, encoding="utf-8")
            os.replace(temporary, target)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    print(f"Closed Mem0 store snapshot preserved: {target}", flush=True)
