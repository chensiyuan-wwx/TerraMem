"""Archive the exact retrieval arrays used by a prepared method, without recomputation."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np


def preserve_store(method, arrays, router=None):
    from .common import turn_text

    arrays = {k: np.asarray(v) for k, v in arrays.items() if v is not None}
    history = [{"turn_id": t.turn_id, "text": turn_text(t), "images": list(t.images)}
               for t in method.history]
    paths = dict.fromkeys(p for t in method.history for p in t.images)
    versions = {}
    for name in ("numpy", "torch", "transformers", "sentence-transformers"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    source = Path(sys.modules[type(method).__module__].__file__)
    manifest = {
        "schema": 1, "method": method.name, "history": history,
        "captions": {p: method.captions[p] for p in paths
                     if p in getattr(method, "captions", {})},
        "image_sha256": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths},
        "method_config": method.config, "router_config": getattr(router, "config", {}),
        "versions": versions, "argv": sys.argv,
        "implementation_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "common_sha256": hashlib.sha256(source.with_name("common.py").read_bytes()).hexdigest(),
        "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype),
                        "sha256": hashlib.sha256(v.tobytes(order="C")).hexdigest()}
                   for k, v in arrays.items()},
    }
    encoded = json.dumps(manifest, ensure_ascii=False, sort_keys=True, default=str)
    key = hashlib.sha256(encoded.encode()).hexdigest()
    root = Path("cache/retrieval_store_snapshots_v1") / method.name
    root.mkdir(parents=True, exist_ok=True)
    target = root / (key + ".npz")
    if target.exists():
        with np.load(target, allow_pickle=False) as saved:
            if str(saved["manifest_json"].item()) != encoded:
                raise RuntimeError("Store snapshot manifest mismatch")
            for k, v in arrays.items():
                if not np.array_equal(saved[k], v, equal_nan=True):
                    raise RuntimeError("Store snapshot array mismatch: " + k)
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
    method.store_snapshot = {"store_snapshot_path": str(target.resolve()),
                             "store_snapshot_key": key}
    print("Retrieval store preserved: " + str(target), flush=True)
