"""Archive the exact retrieval arrays used by a prepared method, without recomputation."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tempfile
import shutil

import numpy as np


def provenance(method, router=None):
    base = Path(__file__).resolve().parents[2]
    suite = base / 'config/suite.json'
    rc = getattr(router, 'config', None) or getattr(method, '_snapshot_router_config', {})
    source = Path(sys.modules[type(method).__module__].__file__)
    files = [source, source.with_name('common.py'), source.with_name('caption_baselines.py'),
             source.with_name('mem0_local_llm.py'), base / 'router/local_text_memory.py',
             base / 'router/json_constraint.py']
    prompts = {}
    if method.name == 'mem0':
        try:
            spec = __import__('importlib.util', fromlist=['find_spec']).find_spec('mem0')
            package = Path(spec.origin).parent
            files.extend(package.rglob('*prompt*.py'))
        except (ImportError, AttributeError):
            pass
    for f in files:
        if f.is_file():
            content = f.read_text(encoding='utf-8')
            prompts[str(f)] = {'sha256': hashlib.sha256(f.read_bytes()).hexdigest(), 'source': content}
    return {'backbone_tag': json.loads(suite.read_text())['backbone_tag'] if suite.exists()
            else rc.get('name', base.name),
            'router_config': rc, 'method_config': method.config,
            'generation_parameters': {'configured_temperature': rc.get('temperature'),
                                      'configured_seed': rc.get('seed'),
                                      'configured_do_sample': rc.get('do_sample'),
                                      'seed_note': 'null means no seed recorded in router config; not assumed zero',
                                      'mem0_llm_config': method.config.get('mem0_config', {}).get('llm')},
            'prompt_and_implementation_sources': prompts}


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
        "schema": 2, "method": method.name, "history": history,
        "provenance": provenance(method, router),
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
    root = Path(__file__).resolve().parents[2] / 'artifacts/memory_store_snapshots_v2' / method.name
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


def archive_closed_mem0(method):
    """Call only after closing both databases, while still holding the cache lease."""
    root = Path(method.config.get('state_dir', 'cache/mem0_local')).resolve()
    key = getattr(method, 'cache_key', None)
    if not key:
        return
    marker = root / '_reuse_v1' / key / 'manifest.json'
    if not marker.exists():
        marker = root / '_legacy_reuse_v1' / key / 'manifest.json'
    if not marker.exists():
        return
    state = json.loads(marker.read_text())
    if state.get('status') != 'complete' or state.get('dirty'):
        return
    parent = marker.parent if '_legacy_reuse_v1' in marker.parts else root
    store = (parent / state['store']).resolve()
    if store.parent != parent:
        raise RuntimeError('Unexpected Mem0 store path')
    file_hashes = {str(p.relative_to(store)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(store.rglob('*')) if p.is_file()}
    from .common import turn_text
    history = [{'turn_id': t.turn_id, 'text': turn_text(t), 'images': list(t.images)}
               for t in getattr(method, 'history', [])]
    image_paths = dict.fromkeys(p for t in history for p in t['images'])
    manifest = {'schema': 2, 'method': 'mem0', 'cache_manifest': state,
                'provenance': provenance(method), 'source_store': str(store),
                'argv': sys.argv, 'history': history, 'files': file_hashes,
                'ingestion_documents': getattr(method, '_snapshot_documents', None),
                'image_sha256': {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in image_paths}}
    encoded = json.dumps(manifest, ensure_ascii=False, sort_keys=True, default=str)
    digest = hashlib.sha256(encoded.encode()).hexdigest()
    destroot = Path(__file__).resolve().parents[2] / 'artifacts/memory_store_snapshots_v2/mem0'
    destroot.mkdir(parents=True, exist_ok=True)
    target = destroot / digest
    if target.exists():
        if (target / 'manifest.json').read_text(encoding='utf-8') != encoded:
            raise RuntimeError('Mem0 snapshot manifest mismatch')
        for name, sha in file_hashes.items():
            if hashlib.sha256((target / 'store' / name).read_bytes()).hexdigest() != sha:
                raise RuntimeError('Mem0 snapshot file mismatch')
    else:
        temp = Path(tempfile.mkdtemp(prefix='.snapshot-', dir=destroot))
        try:
            shutil.copytree(store, temp / 'store')
            (temp / 'manifest.json').write_text(encoded, encoding='utf-8')
            os.rename(temp, target)
        finally:
            if temp.exists():
                shutil.rmtree(temp)
    print('Closed Mem0 store snapshot preserved: ' + str(target), flush=True)
