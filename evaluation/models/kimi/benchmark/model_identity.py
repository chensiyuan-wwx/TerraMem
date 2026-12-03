"""Checkpoint/cache identity; large shards use size/mtime, not transfer hashes."""
import hashlib
from pathlib import Path
import sys


def router_cache_identity(router):
    """Generation identity, excluding run locations, credentials and operational caps."""
    identity = getattr(router, 'cache_identity', None)
    return identity() if callable(identity) else getattr(router, 'config', {})


def router_source_hash(router):
    module=sys.modules.get(type(router).__module__)
    source=getattr(module,'__file__',None)
    return hashlib.sha256(Path(source).read_bytes()).hexdigest() if source and Path(source).is_file() else None


def checkpoint_identity(router):
    value=getattr(router,'model_path',None) or getattr(router,'config',{}).get('model_path')
    if not value:return None
    root=Path(value).resolve();files={}
    if root.is_dir():
        for path in sorted(root.iterdir()):
            if not path.is_file() or path.suffix not in {'.json','.txt','.model','.safetensors','.bin','.py'}:continue
            stat=path.stat();record={'size':stat.st_size,'mtime_ns':stat.st_mtime_ns}
            if stat.st_size<32*2**20:record['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
            files[path.name]=record
    return {'path':str(root),'files':files,'router_source_sha256':router_source_hash(router)}
