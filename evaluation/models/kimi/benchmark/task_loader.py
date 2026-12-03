from __future__ import annotations

from pathlib import Path
from typing import Any

from .config_utils import resolve_path
from .dataset import load_split_directories, load_task_data, TaskData
from .image_paths import relocate_task_images


def load_task_from_config(task_cfg: dict[str, Any], task_cfg_path: Path) -> tuple[TaskData, dict[str, Any]]:
    dataset_cfg = task_cfg.get('dataset', {})
    dataset_format = str(dataset_cfg.get('format') or 'flat_json')
    image_root = resolve_path(dataset_cfg.get('image_root'), task_cfg_path.parent)
    task_section = task_cfg.get('task', {})
    task_name = task_section.get('name') or task_cfg.get('name')
    resolved_dialog_json = None
    resolved_groups = None

    if dataset_format == 'split_directories':
        groups = []
        for raw_group in dataset_cfg.get('groups', []):
            group = dict(raw_group)
            for key in ('dialogues_dir', 'question_inputs_dir', 'questions_dir'):
                group[key] = resolve_path(group.get(key), task_cfg_path.parent)
                if not group[key]:
                    raise ValueError(f'dataset group must set {key}')
            groups.append(group)
        task = load_split_directories(groups=groups, image_root=image_root, name=task_name)
        resolved_groups = groups
    else:
        resolved_dialog_json = resolve_path(dataset_cfg.get('dialog_json'), task_cfg_path.parent)
        if not resolved_dialog_json:
            raise ValueError('task config must set dataset.dialog_json')
        task = load_task_data(dialog_json=resolved_dialog_json, image_root=image_root, name=task_name)

    mappings = dataset_cfg.get('image_path_mappings', [])
    relocate_task_images(task, mappings, task_cfg_path.parent)

    if not task.qas:
        raise RuntimeError('Dataset contains 0 QA samples. Please check dataset paths, schema, and matching keys.')

    resolved = {
        'dataset_format': dataset_format,
        'resolved_dialog_json': resolved_dialog_json,
        'resolved_groups': resolved_groups,
        'resolved_image_root': image_root,
        'image_path_mappings': mappings,
    }
    return task, resolved
