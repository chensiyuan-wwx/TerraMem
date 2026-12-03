"""Per-caption locking with the original caption keys and document formats."""
import hashlib
import json
from pathlib import Path
import os
import uuid

from .parallel_inference import file_lease


def caption_history(history, router, config, prompt, mem0=False):
    from .memory_methods.common import turn_text, build_blocks
    paths = list(dict.fromkeys(p for turn in history for p in turn.images))
    if paths and router is None:
        raise RuntimeError('Caption generation requires a router')
    budget = int(config.get('caption_max_new_tokens', 192))
    # Keep the exact serialization used by both original implementations.
    provenance = json.dumps([prompt, budget, getattr(router, 'config', {})],
                            sort_keys=True, default=str).encode('utf-8')
    default = 'cache/internvl35_8b/mem0_captions_v1' if mem0 else 'cache/internvl35_8b/main8_captions_v1'
    root = Path(config.get('caption_cache', default))
    captions = {}
    for path in paths:
        key = hashlib.sha256(provenance + Path(path).read_bytes()).hexdigest()
        target = root / f'{key}.json'
        # Different images can be encoded concurrently; the same key has one writer.
        with file_lease(root/'.locks'/f'{key}.lock', wait=True):
            if target.is_file():
                entry = json.loads(target.read_text(encoding='utf-8'))
                if entry.get('key') != key:
                    raise ValueError(f'Invalid caption key: {target}')
                text = entry.get('caption')
            else:
                text = router.generate_auxiliary(text=prompt, image_paths=[path], max_new_tokens=budget)
                if not isinstance(text, str) or not text.strip():
                    raise RuntimeError(f'Empty generated caption: {path}')
                temporary = target.with_name(f'{key}.{os.getpid()}.{uuid.uuid4().hex}.tmp')
                temporary.write_text(json.dumps(dict(key=key, caption=text), ensure_ascii=False), encoding='utf-8')
                os.replace(temporary, target)
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f'Invalid caption: {target}')
            captions[path] = text
    docs = []
    for turn in history:
        if mem0:
            text = turn_text(turn)
            visual = [captions[p] for p in turn.images if captions.get(p)]
            if visual:
                text += '\nVisual captions: ' + ' | '.join(visual)
        else:
            text = build_blocks([turn], captions, include_images=False)[1]
        docs.append(text)
    return captions, docs


def install(include_mem0):
    from .memory_methods import caption_baselines
    def baseline(history, router, config):
        return caption_history(history, router, config, caption_baselines.CAPTION_PROMPT)
    caption_baselines.caption_history = baseline
    if include_mem0:
        from .memory_methods import mem0_local_llm
        def memory(history, router, config):
            return caption_history(history, router, config, mem0_local_llm.CAPTION_PROMPT, mem0=True)
        mem0_local_llm.caption_history = memory


def reusable_weights(old_config, new_config):
    # Only residency and bookkeeping differences may share one loaded model.
    ignored = {'name', 'offload_folder', 'gpu_max_memory', 'cpu_max_memory',
               'minimum_free_gpu_gib', 'cuda_cleanup_every'}
    return ({k:v for k,v in old_config.items() if k not in ignored}
            == {k:v for k,v in new_config.items() if k not in ignored})
