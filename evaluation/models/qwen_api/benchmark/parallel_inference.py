"""Strict planning/merge helpers for independent-history GPU workers."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time


def fingerprint(task):
    # Identical to run_inference.py's original experiment fingerprint.
    return hashlib.sha256(json.dumps([
        dict(id=q.qa_id, question=q.question, answer=q.answer, options=q.options,
             history=[dict(id=t.turn_id, user=t.user, assistant=t.assistant, images=t.images)
                      for t in (q.history if q.history is not None else task.history)])
        for q in task.qas], sort_keys=True).encode()).hexdigest()


def history_key(history):
    return hashlib.sha256(json.dumps([
        dict(id=t.turn_id, user=t.user, assistant=t.assistant, images=t.images,
             date=t.date, session=t.session_id) for t in history
    ], sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open('rb') as stream:
        for number, line in enumerate(stream, 1):
            if not line.endswith(b'\n'):
                raise ValueError(f'Incomplete final record: {path}:{number}; inspect before resuming')
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'Invalid prediction: {path}:{number}')
            rows.append(row)
    return rows


def validate_rows(rows, qas, require_complete=False):
    expected = {q.qa_id: q for q in qas}
    if len(expected) != len(qas):
        raise ValueError('Duplicate QA IDs in the input task')
    found = {}
    for row in rows:
        key = row.get('qa_id')
        if key not in expected or key in found:
            raise ValueError(f'Unexpected or duplicate prediction ID: {key}')
        q = expected[key]
        for field, value in [('question', q.question), ('options', q.options),
                             ('ground_truth', q.answer), ('group', q.metadata.get('group'))]:
            if row.get(field) != value:
                raise ValueError(f'Prediction mismatch at {key}: {field}')
        if row.get('error') or not isinstance(row.get('prediction'), str):
            raise ValueError(f'Invalid/error prediction at {key}')
        found[key] = row
    if require_complete and len(found) != len(expected):
        raise ValueError(f'Incomplete result: {len(found)}/{len(expected)}')
    return found


def plan_history_jobs(task, methods, modes, completed):
    groups = {}
    for qa in task.qas:
        mode = 'mcq' if qa.options else 'openqa'
        if mode not in modes:
            continue
        history = qa.history if qa.history is not None else task.history
        key = history_key(history)
        entry = groups.setdefault(key, {'turns': len(history), 'mcq': [], 'openqa': []})
        entry[mode].append(qa.qa_id)
    jobs = []
    for method in methods:
        for key, group in groups.items():
            todo = {mode: [q for q in group[mode] if q not in completed.get((method, mode), set())]
                    for mode in modes}
            if any(todo.values()):
                jobs.append(dict(method=method, history=key, turns=group['turns'], qas=todo))
    # Start long Mem0 histories first; MCQ/OpenQA for one history stay together.
    return sorted(jobs, key=lambda j: (j['method'] != 'mem0', -j['turns'], j['method'], j['history']))


@contextmanager
def file_lease(path, wait=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as handle:
        if os.name == 'nt':
            import msvcrt
            # Windows supports a byte-range lock beyond EOF. Do not initialize
            # the file before locking: another opener can already hold byte 0.
            def lock():
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            def lock():
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                lock()
                break
            except OSError as exc:
                if not wait:
                    raise RuntimeError(f'Another process holds {path}. Do not delete the lock file.') from exc
                time.sleep(0.25)
        yield


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(temp, path)
