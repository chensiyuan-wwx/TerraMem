"""Recover only provably empty, never-written Mem0 initialization attempts."""
import json
from pathlib import Path
import uuid

from .memory_methods.legacy_mem0_cache import _acquire_lock


def recover_empty_initializations(state_dir):
    repaired=[]
    root=Path(state_dir).expanduser().resolve()/'_legacy_reuse_v1'
    for marker in sorted(root.glob('*/manifest.json')):
        lock=_acquire_lock(marker.parent/'.lock')
        try:
            if not marker.is_file():
                continue
            state=json.loads(marker.read_text(encoding='utf-8'))
            if not (state.get('status')=='building' and state.get('completed_turns')==0
                    and state.get('dirty') is False and state.get('per_turn_checkpoint') is True
                    and state.get('key')==marker.parent.name
                    and not state.get('inflight_turn_id') and not state.get('inflight_index')):
                continue
            name=state.get('store')
            if not isinstance(name,str) or Path(name).name!=name:
                continue
            store=marker.parent/name
            if store.is_symlink() or store.resolve().parent!=marker.parent.resolve():
                continue
            # Even one unknown/hidden file prevents recovery. Never discard DBs,
            # dirty writes or a partially populated store as an "empty" attempt.
            if store.exists() and (not store.is_dir() or any(store.iterdir())):
                continue
            archive=marker.with_name('empty_initialization_'+uuid.uuid4().hex+'.json')
            marker.rename(archive)
            repaired.append(dict(key=state['key'],archived_manifest=str(archive)))
            print('Archived empty Mem0 initialization: '+str(archive),flush=True)
        finally:
            lock.close()
    return repaired
