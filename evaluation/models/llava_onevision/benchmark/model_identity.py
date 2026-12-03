"""Cheap local checkpoint identity for cache invalidation, not upload verification."""
import hashlib
from pathlib import Path


def checkpoint_identity(router):
    value = getattr(router, 'model_path', None) or getattr(router, 'config', {}).get('model_path')
    if not value:
        return None
    root = Path(value).resolve()
    files = {}
    if root.is_dir():
        for path in sorted(root.iterdir()):
            if not path.is_file() or path.suffix not in {'.json', '.txt', '.model', '.safetensors', '.bin', '.py'}:
                continue
            stat = path.stat()
            record = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
            if stat.st_size < 32 * 2**20:
                record['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            files[path.name] = record
    return {'path': str(root), 'files': files}
