"""Read-only checks for migrated inference inputs; never load model weights."""
import json
import os
from pathlib import Path


def check_retrieval_models():
    from huggingface_hub import snapshot_download
    assets={
        'sentence-transformers/all-MiniLM-L6-v2': ['model.safetensors','config.json','modules.json',
            '1_Pooling/config.json','tokenizer_config.json','tokenizer.json','vocab.txt'],
        'google/siglip2-base-patch16-224': ['model.safetensors','config.json',
            'preprocessor_config.json','tokenizer_config.json','tokenizer.json'],
    }
    reports=[]
    for repo,names in assets.items():
        try:
            root=Path(snapshot_download(repo_id=repo,local_files_only=True))
        except Exception as exc:
            raise RuntimeError(f'Retrieval model is not cached: {repo}. Download before inference.') from exc
        missing=[name for name in names if not (root/name).is_file() or (root/name).stat().st_size==0]
        if missing:
            raise RuntimeError(f'Incomplete retrieval model {repo}: {missing}')
        reports.append(dict(repo=repo,snapshot=str(root),files_checked=len(names)))
    return reports


def check_inputs(task, configs, environ=None):
    env = os.environ if environ is None else environ
    images = set()
    for qa in task.qas:
        history = qa.history if qa.history is not None else task.history
        images.update(p for turn in history for p in turn.images)
        images.update(getattr(qa, 'query_images', []))
    missing = [p for p in sorted(images) if not Path(p).is_file() or Path(p).stat().st_size == 0]
    if missing:
        raise FileNotFoundError(f'{len(missing)} missing/empty image files; first paths: {missing[:8]}')
    models = []
    roots = {str(Path(env.get('INTERNVL35_MODEL_PATH') or cfg['model']['model_path']).expanduser())
             for cfg in configs.values()}
    for value in sorted(roots):
        root = Path(value)
        # This adapter uses use_fast=False with the released Qwen tokenizer assets.
        required = ['config.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt',
                    'configuration_internvl_chat.py', 'configuration_intern_vit.py',
                    'modeling_internvl_chat.py', 'modeling_intern_vit.py', 'conversation.py',
                    'model.safetensors.index.json']
        missing = [name for name in required if not (root/name).is_file() or (root/name).stat().st_size == 0]
        if missing:
            raise FileNotFoundError(f'Incomplete InternVL model at {root}: {missing}')
        index = json.loads((root/'model.safetensors.index.json').read_text(encoding='utf-8'))
        mapping = index.get('weight_map')
        if not isinstance(mapping, dict) or not mapping or not all(isinstance(v,str) for v in mapping.values()):
            raise ValueError(f'Invalid model shard index: {root}')
        shards = sorted(set(mapping.values()))
        total_bytes = 0
        for name in shards:
            path = root/name
            if Path(name).is_absolute() or '..' in Path(name).parts:
                raise ValueError(f'Invalid shard path: {name}')
            if not path.is_file() or path.stat().st_size == 0:
                raise FileNotFoundError(f'Missing/empty model shard: {path}')
            total_bytes += path.stat().st_size
        expected = index.get('metadata',{}).get('total_size')
        if isinstance(expected,int) and expected > total_bytes:
            raise ValueError(f'Model shards smaller than indexed tensors: {root}; download may be incomplete')
        models.append(dict(path=str(root), shards=len(shards), total_bytes=total_bytes))
    return dict(unique_images=len(images), models=models,
                note='Checks file presence and aggregate shard size; does not replace archive SHA256 verification.')
