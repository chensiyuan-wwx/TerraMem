"""Explicit relocation of dataset image roots; never match by filename alone."""
from pathlib import Path


def relocate_image(path, mappings, base):
    normalized = str(path).replace('\\', '/')
    for mapping in mappings:
        source = mapping['source'].replace('\\', '/').rstrip('/')
        candidate = normalized
        # Windows resolves /home/... against the current drive (E:/home/...).
        if source.startswith('/') and len(candidate) > 2 and candidate[1:3] == ':/':
            candidate = candidate[2:]
        if candidate.startswith(source + '/'):
            root = (base / mapping['target']).resolve()
            result = (root / candidate[len(source) + 1:]).resolve()
            if not result.is_relative_to(root):
                raise ValueError('Image path escapes its configured root')
            return str(result)
    return str(path)


def relocate_task_images(task, mappings, base):
    seen = set()
    for history in [task.history] + [q.history for q in task.qas if q.history is not None]:
        for turn in history:
            if id(turn) not in seen:
                turn.images = [relocate_image(p, mappings, base) for p in turn.images]
                seen.add(id(turn))
    for qa in task.qas:
        qa.query_images = [relocate_image(p, mappings, base) for p in qa.query_images]
