"""History-only persistent Mem0 cache shared by MCQ and OpenQA.

The cache contains no questions, options, answers or predictions. An exclusive
lease prevents simultaneous users of Qdrant's embedded store. Dirty interrupted
writes are never treated as a completed cache.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import time
import uuid
from importlib.metadata import version

from .common import stable_history_id
from .caption_baselines import caption_history
from .mem0_local_llm import build_local_memory, MemoryExtractionError


def extraction_failed_before_write(exc):
    """Only the audited Mem0 2.1 extraction stage is known to precede writes.

    Unknown versions, storage errors and interruptions must remain dirty.
    """
    from mem0.exceptions import LLMError
    from mem0.memory import main
    if not isinstance(exc, LLMError) or not isinstance(exc.__cause__, MemoryExtractionError):
        return False
    expected = '5b1b75e2f00aca7bd368a6e9cd5905145d60fd05a0e36d6b1ef3e2f1b4f28ca1'
    return version('mem0ai') == '2.1.0' and hashlib.sha256(Path(main.__file__).read_bytes()).hexdigest() == expected


def add_turn(method, marker, state, document, turn_id):
    state['dirty'] = True
    atomic_json(marker, state)
    try:
        return method.memory.add(
            [{'role': 'user', 'content': document}], user_id=method.user_id,
            metadata={'turn_id': turn_id, 'history_key': method.history_key})
    except Exception as exc:
        if extraction_failed_before_write(exc):
            state.update(dirty=False, last_extraction_failure={
                'turn_id': turn_id, 'completed_turns': state['completed_turns'],
                'reason': 'audited_prewrite_extraction_failure'})
            atomic_json(marker, state)
            print(f"Mem0 extraction failed before writes; preserved {state['completed_turns']} completed turns.", flush=True)
        raise


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with tmp.open('w', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def identity(history, docs, config, router):
    """Exact inputs to memory creation; deliberately independent of QA mode."""
    from . import mem0_local_llm, caption_baselines
    from router import local_text_memory, json_constraint
    image_hashes = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                    for p in dict.fromkeys(p for turn in history for p in turn.images)}
    model_path = Path(getattr(router, 'model_path', router.config.get('model_path', '')))
    model_files = []
    if model_path.is_dir():
        for p in sorted(model_path.iterdir()):
            if p.is_file() and p.suffix in ('.json', '.safetensors', '.bin', '.py', '.model'):
                st = p.stat()
                model_files.append((p.name, st.st_size, st.st_mtime_ns))
    payload = {
        'schema': 1, 'mem0_version': version('mem0ai'),
        'qdrant_version': version('qdrant-client'),
        'history_key': stable_history_id(history),
        'turn_ids': [t.turn_id for t in history], 'documents': docs,
        'images': image_hashes, 'model_config': router.config,
        'effective_model_path': str(model_path.resolve()), 'model_files': model_files,
        'memory_config': config['mem0_config'],
        'user_namespace': config.get('user_id', 'visualmem'),
        'caption_budget': config.get('caption_max_new_tokens', 192),
        'implementation': {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                           for m in (mem0_local_llm, caption_baselines, local_text_memory, json_constraint)},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                     default=str).encode()).hexdigest()


def lease(method, cache_dir):
    import fcntl
    handle = (cache_dir / '.lock').open('a+')
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise RuntimeError('This Mem0 history is already in use; run MCQ and OpenQA sequentially.')
    method._cache_lease = handle


def release(method):
    handle = getattr(method, '_cache_lease', None)
    if handle is not None:
        handle.close()
        method._cache_lease = None


def prepare_cached(method, history, router, mem_cfg):
    started = time.perf_counter()
    _, docs = caption_history(history, router, method.config)
    method._snapshot_documents = docs
    key = identity(history, docs, method.config, router)
    root = Path(method.config.get('state_dir', 'cache/mem0_local')).resolve()
    cache_dir = root / '_reuse_v1' / key
    cache_dir.mkdir(parents=True, exist_ok=True)
    lease(method, cache_dir)
    marker = cache_dir / 'manifest.json'
    method.cache_key = key
    try:
        state = json.loads(marker.read_text(encoding='utf-8')) if marker.exists() else None
        if state is not None:
            if state.get('key') != key or state.get('total_turns') != len(history):
                raise RuntimeError('Invalid Mem0 cache manifest; refusing to reuse mismatched history.')
            if state.get('dirty'):
                # A process could die between Qdrant and SQLite commits. Retain it
                # for inspection, but build a separate store rather than replaying
                # an uncertain write into the same database.
                atomic_json(cache_dir / ('abandoned-' + uuid.uuid4().hex + '.json'), state)
                print('Mem0 cache: previous write was incomplete; rebuilding in a new store.', flush=True)
                state = None
        if state is None:
            user_id = f"{method.config.get('user_id', 'visualmem')}-{method.history_key}-{uuid.uuid4().hex}"
            state = {'key': key, 'history_key': method.history_key, 'user_id': user_id,
                     'store': user_id, 'total_turns': len(history), 'completed_turns': 0,
                     'status': 'building', 'dirty': False, 'written_memories': 0,
                     'llm_calls': 0, 'ingestion_elapsed_s': 0.0}
            atomic_json(marker, state)
        done = state['completed_turns']
        if not isinstance(done, int) or not 0 <= done <= len(history):
            raise RuntimeError('Invalid Mem0 cache progress.')
        if state['status'] == 'complete' and done != len(history):
            raise RuntimeError('Incomplete Mem0 cache marked complete.')
        store = (root / state['store']).resolve()
        if store.parent != root or store.name != state['user_id']:
            raise RuntimeError('Mem0 store path is outside its allowed root.')
        if done and not ((store / 'history.db').is_file() and (store / 'qdrant/meta.json').is_file()):
            raise RuntimeError('Mem0 cache database is missing; refusing an empty-cache reuse.')
        store.mkdir(parents=True, exist_ok=True)
        method.user_id = state['user_id']
        cfg = copy.deepcopy(mem_cfg)
        cfg['history_db_path'] = str(store / 'history.db')
        cfg['vector_store']['config']['path'] = str(store / 'qdrant')
        method.memory = build_local_memory(cfg, router)
        method.backend = 'backbone_router'
        method.written_memories = state['written_memories']
        method.memory.llm.calls = state['llm_calls']
        initial_calls = state['llm_calls']
        method.cache_status = 'hit' if state['status'] == 'complete' else ('resume' if done else 'build')
        if method.cache_status == 'hit':
            print(f'Mem0 cache hit: {len(history)}/{len(history)} turns, '
                  f'{method.written_memories} memories; no extraction needed.', flush=True)
        else:
            print(f'Mem0 cache {method.cache_status}: {done}/{len(history)} turns already saved.', flush=True)
        segment_start = time.perf_counter()
        elapsed_before = state['ingestion_elapsed_s']
        for index in range(done, len(history)):
            # Publish intent before any write; publish completion only after add
            # has committed both its vector data and message history.
            result = add_turn(method, marker, state, docs[index], history[index].turn_id)
            method.written_memories += len(result.get('results', [])) if isinstance(result, dict) else 0
            state.update(completed_turns=index + 1, dirty=False,
                         written_memories=method.written_memories,
                         llm_calls=method.memory.llm.calls,
                         ingestion_elapsed_s=elapsed_before + time.perf_counter() - segment_start)
            atomic_json(marker, state)
            if index == done or (index + 1) % 10 == 0 or index + 1 == len(history):
                seconds = time.perf_counter() - segment_start
                eta = seconds / (index + 1 - done) * (len(history) - index - 1)
                print(f'Mem0 ingestion: {index + 1}/{len(history)} turns, '
                      f'{method.written_memories} memories, segment {seconds / 60:.1f} min, '
                      f'ETA {eta / 60:.1f} min', flush=True)
        if state['status'] != 'complete':
            state.update(status='complete', dirty=False)
            atomic_json(marker, state)
        method.memory_llm_calls_this_prepare = method.memory.llm.calls - initial_calls
        method.cached_ingestion_elapsed_s = state['ingestion_elapsed_s']
        method.cache_prepare_s = time.perf_counter() - started
    except BaseException:
        method.close()
        raise
