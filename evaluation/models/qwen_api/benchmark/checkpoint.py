"""Verify that real weight tensors, not only metadata, have been downloaded."""
import json
from pathlib import Path


def verify_checkpoint(root,kind=None,expected_text_config=None):
    root=Path(root).resolve()
    config=json.loads((root/'config.json').read_text(encoding='utf-8'))
    if kind and config.get('model_type')!=kind:raise ValueError('Wrong model family in checkpoint')
    for key, expected in (expected_text_config or {}).items():
        if config.get('text_config', {}).get(key) != expected:
            raise ValueError('Wrong model size/configuration: '+key)
    index=json.loads((root/'model.safetensors.index.json').read_text(encoding='utf-8'))
    mapping=index['weight_map'];names=sorted(set(mapping.values()))
    missing=[name for name in names if not (root/name).is_file()]
    if missing:raise FileNotFoundError('Missing weight shards (metadata alone is not a model): '+', '.join(missing))
    from safetensors import safe_open
    for name in names:
        path=root/name
        if not path.resolve().is_relative_to(root):raise ValueError('Weight shard outside checkpoint directory')
        with safe_open(str(path),framework='pt',device='cpu') as weights:
            if set(weights.keys())!={key for key,value in mapping.items() if value==name}:
                raise ValueError('Tensor index mismatch: '+name)
    return {'model_type':config['model_type'],'shards':len(names),'bytes':sum((root/name).stat().st_size for name in names)}
