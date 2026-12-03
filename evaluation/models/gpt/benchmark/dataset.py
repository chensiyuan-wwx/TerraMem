from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable


@dataclass
class HistoryTurn:
    turn_id: str
    user: str = ''
    assistant: str = ''
    images: list[str] = field(default_factory=list)
    session_id: str = ''
    date: str = ''
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class QAItem:
    qa_id: str
    question: str
    answer: str = ''
    options: dict[str, str] | list[str] | None = None
    clue_ids: list[str] = field(default_factory=list)
    x_tags: list[str] = field(default_factory=list)
    y_tags: list[str] = field(default_factory=list)
    query_images: list[str] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)
    history: list[HistoryTurn] | None = None
    question_input: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskData:
    name: str
    history: list[HistoryTurn]
    qas: list[QAItem]
    source_path: str
    load_report: dict[str, Any] = field(default_factory=dict)


def _expand_openqa(qas: list[QAItem]) -> list[QAItem]:
    expanded: list[QAItem] = []
    used_ids = {qa.qa_id for qa in qas}
    for qa in qas:
        expanded.append(qa)
        open_question = qa.raw.get('open_question')
        if not qa.options or not isinstance(open_question, str) or not open_question.strip():
            continue
        open_id = f'{qa.qa_id}::openqa'
        if open_id in used_ids:
            raise ValueError(f'OpenQA ID collision: {open_id}')
        used_ids.add(open_id)
        answer = next((str(qa.raw[key]) for key in ('ground_truth', 'answer', 'correct_answer', 'label')
                       if qa.raw.get(key) not in (None, '')), '')
        expanded.append(replace(
            qa, qa_id=open_id, question=open_question, answer=answer, options=None,
            metadata={**qa.metadata, 'question_type': 'open', 'source_qa_id': qa.qa_id},
        ))
    return expanded


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _resolve_images(images: Iterable[Any], image_root: Path, sample_id: str = '') -> list[str]:
    out: list[str] = []
    for item in images:
        if not item:
            continue
        if isinstance(item, dict):
            item = item.get('path') or item.get('file') or item.get('image') or item.get('url')
        if not isinstance(item, str):
            continue
        p = Path(item)
        if p.is_absolute():
            # Preserve absolute paths exactly and avoid touching a potentially
            # slow/offline data volume during dataset parsing.
            out.append(str(p))
        else:
            out.append(str((image_root / p).resolve()))
    return out




def _extract_options(row: dict[str, Any]) -> dict[str, str] | list[str] | None:
    for key in ('options', 'choices', 'mcq_options', 'multiple_choice_options'):
        value = row.get(key)
        if isinstance(value, (dict, list)) and value:
            return value
    for key in ('mcq', 'multiple_choice'):
        nested = row.get(key)
        if isinstance(nested, dict):
            value = nested.get('options') or nested.get('choices')
            if isinstance(value, (dict, list)) and value:
                return value
    return None


def _extract_question_text(row: dict[str, Any], options: Any = None) -> str:
    keys = (
        ('multiple_choice_question', 'mcq_question', 'question', 'query', 'open_question')
        if options
        else ('open_question', 'question', 'query', 'multiple_choice_question', 'mcq_question')
    )
    for key in keys:
        value = row.get(key)
        if value not in (None, ''):
            return str(value)
    for key in ('mcq', 'multiple_choice'):
        nested = row.get(key)
        if isinstance(nested, dict):
            value = nested.get('question') or nested.get('query')
            if value not in (None, ''):
                return str(value)
    return ''


def _extract_answer(row: dict[str, Any], options: Any = None) -> str:
    keys = (
        ('correct_option', 'correct_choice', 'mcq_answer', 'correct_answer', 'answer', 'ground_truth', 'label')
        if options
        else ('ground_truth', 'answer', 'correct_answer', 'label', 'correct_option')
    )
    for key in keys:
        value = row.get(key)
        if value not in (None, ''):
            return str(value)
    for key in ('mcq', 'multiple_choice'):
        nested = row.get(key)
        if isinstance(nested, dict):
            for nested_key in ('correct_option', 'correct_choice', 'answer', 'correct_answer', 'label'):
                value = nested.get(nested_key)
                if value not in (None, ''):
                    return str(value)
    return ''

def _parse_points(point: Any) -> tuple[list[str], list[str]]:
    x_tags: list[str] = []
    y_tags: list[str] = []
    for group in _as_list(point):
        for tag in _as_list(group):
            if not isinstance(tag, str):
                continue
            if tag.upper().startswith('X'):
                x_tags.append(tag)
            elif tag.upper().startswith('Y'):
                y_tags.append(tag)
    return x_tags, y_tags


def _load_memeye_style(obj: dict[str, Any], image_root: Path, name: str, source_path: str) -> TaskData:
    history: list[HistoryTurn] = []
    for session in obj.get('multi_session_dialogues', []):
        sid = str(session.get('session_id', ''))
        date = str(session.get('date', ''))
        for idx, turn in enumerate(session.get('dialogues', [])):
            tid = str(turn.get('round') or turn.get('turn_id') or f'{sid}:{idx + 1}')
            images = _resolve_images(
                turn.get('input_image') or turn.get('images') or turn.get('image') or [],
                image_root,
            )
            history.append(
                HistoryTurn(
                    turn_id=tid,
                    user=str(turn.get('user', '')),
                    assistant=str(turn.get('assistant', '')),
                    images=images,
                    session_id=sid,
                    date=date,
                    raw=turn,
                )
            )

    qa_raw = (
        obj.get('human-annotated QAs')
        or obj.get('human_annotated_qas')
        or obj.get('qas')
        or obj.get('qa')
        or []
    )
    qas: list[QAItem] = []
    for idx, qa in enumerate(qa_raw):
        x_tags, y_tags = _parse_points(qa.get('point'))
        options = _extract_options(qa)
        qas.append(
            QAItem(
                qa_id=str(qa.get('qa_id') or qa.get('id') or f'qa_{idx + 1}'),
                question=_extract_question_text(qa, options),
                answer=_extract_answer(qa, options),
                options=options,
                clue_ids=[str(x) for x in _as_list(qa.get('clue'))],
                x_tags=x_tags,
                y_tags=y_tags,
                query_images=_resolve_images(qa.get('input_image') or qa.get('images') or qa.get('image') or [], image_root),
                raw=qa,
            )
        )
    return TaskData(name=name, history=history, qas=_expand_openqa(qas), source_path=source_path)


def _load_flat_style(obj: dict[str, Any], image_root: Path, name: str, source_path: str) -> TaskData:
    history_raw = obj.get('history') or obj.get('histories') or obj.get('dialogue') or []
    history: list[HistoryTurn] = []
    for idx, turn in enumerate(history_raw):
        if isinstance(turn, str):
            history.append(HistoryTurn(turn_id=f'h_{idx + 1}', user=turn))
            continue
        tid = str(turn.get('round') or turn.get('turn_id') or turn.get('id') or f'h_{idx + 1}')
        text = turn.get('text') or turn.get('content') or ''
        user = turn.get('user') or text
        assistant = turn.get('assistant') or turn.get('response') or ''
        images = _resolve_images(
            turn.get('input_image') or turn.get('images') or turn.get('image') or [],
            image_root,
        )
        history.append(
            HistoryTurn(
                turn_id=tid,
                user=str(user),
                assistant=str(assistant),
                images=images,
                session_id=str(turn.get('session_id', '')),
                date=str(turn.get('date', '')),
                raw=turn,
            )
        )

    qa_raw = obj.get('qa') or obj.get('qas') or obj.get('questions') or []
    qas: list[QAItem] = []
    for idx, qa in enumerate(qa_raw):
        if isinstance(qa, str):
            qas.append(QAItem(qa_id=f'qa_{idx + 1}', question=qa))
            continue
        x_tags, y_tags = _parse_points(qa.get('point'))
        options = _extract_options(qa)
        qas.append(
            QAItem(
                qa_id=str(qa.get('qa_id') or qa.get('id') or f'qa_{idx + 1}'),
                question=_extract_question_text(qa, options),
                answer=_extract_answer(qa, options),
                options=options,
                clue_ids=[str(x) for x in _as_list(qa.get('clue') or qa.get('clue_ids'))],
                x_tags=x_tags,
                y_tags=y_tags,
                query_images=_resolve_images(qa.get('input_image') or qa.get('images') or qa.get('image') or [], image_root),
                raw=qa,
            )
        )
    return TaskData(name=name, history=history, qas=_expand_openqa(qas), source_path=source_path)


def load_task_data(dialog_json: str, image_root: str | None = None, name: str | None = None) -> TaskData:
    source = Path(dialog_json).resolve()
    with source.open('r', encoding='utf-8') as f:
        obj = json.load(f)

    if not isinstance(obj, dict):
        raise ValueError('Task JSON must be a JSON object. If your dataset is a list of samples, wrap one sample per task file or add a dataset adapter.')

    root = Path(image_root).resolve() if image_root else source.parent
    task_name = name or source.stem

    if 'multi_session_dialogues' in obj:
        return _load_memeye_style(obj, root, task_name, str(source))
    return _load_flat_style(obj, root, task_name, str(source))


def _document_key(path: Path, base: Path, suffixes: tuple[str, ...]) -> str:
    relative = path.relative_to(base)
    if relative.parts[:-1]:
        # The domain subdirectory is the stable identity in the real corpus;
        # filenames vary (for example urban vs urban_industrial).
        return '/'.join(relative.parts[:-1]).lower()
    stem = path.stem
    for suffix in suffixes:
        if stem.endswith(suffix):
            stem = stem[:-len(suffix)]
            break
    return '/'.join((*relative.parts[:-1], stem)).lower()


def _index_documents(base: Path, kind: str) -> tuple[dict[str, tuple[Path, Any]], list[str]]:
    suffixes = {'dialogues': ('_dialogues',), 'question_inputs': ('_question_generation_inputs', '_question_inputs'), 'questions': ('_questions',)}[kind]
    indexed: dict[str, tuple[Path, Any]] = {}
    ignored: list[str] = []
    for path in sorted(base.rglob('*.json')) if base.exists() else []:
        if any(marker in path.stem.lower() for marker in ('text_only', '_pre_', '_cleaned', '_clean')):
            ignored.append(str(path))
            continue
        try:
            with path.open('r', encoding='utf-8') as handle:
                obj = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            ignored.append(f'{path}: unreadable ({exc})')
            continue
        rows = (obj.get('questions') or obj.get('items') or []) if isinstance(obj, dict) else obj if isinstance(obj, list) else []
        valid = (
            kind == 'dialogues' and isinstance(obj, dict) and isinstance(obj.get('multi_session_dialogues'), list)
            or kind == 'question_inputs' and isinstance(obj, dict) and isinstance(obj.get('items'), list)
               and bool(obj['items']) and 'evidence_context' in obj['items'][0]
            or kind == 'questions' and isinstance(rows, list) and bool(rows) and isinstance(rows[0], dict)
               and ('open_question' in rows[0] or 'question' in rows[0])
        )
        if not valid:
            ignored.append(str(path))
            continue
        key = _document_key(path, base, suffixes)
        if key in indexed:
            ignored.append(str(path))
            continue
        indexed[key] = (path, obj)
    return indexed, ignored


def _question_rows(obj: Any) -> list[dict[str, Any]]:
    if isinstance(obj, list):
        return [x for x in obj if isinstance(x, dict)]
    return [x for x in (obj.get('questions') or obj.get('items') or []) if isinstance(x, dict)]


def _input_round_ids(item: dict[str, Any]) -> tuple[str, ...]:
    return tuple(str(x.get('round_id')) for x in item.get('evidence_context', []) if isinstance(x, dict) and x.get('round_id'))


def _match_question_input(qa: dict[str, Any], inputs: list[dict[str, Any]]) -> dict[str, Any]:
    clues = tuple(str(x) for x in _as_list(qa.get('clue_rounds') or qa.get('clue') or qa.get('clue_ids')))
    matches = [item for item in inputs if _input_round_ids(item) == clues]
    if len(matches) != 1 and clues:
        matches = [item for item in inputs if set(_input_round_ids(item)) == set(clues)]
    if len(matches) > 1:
        narrowed = [item for item in matches if item.get('target_X') == qa.get('target_X') and item.get('target_Y') == qa.get('target_Y')]
        matches = narrowed or matches
    return matches[0] if len(matches) == 1 else {}


def load_split_directories(groups: list[dict[str, Any]], image_root: str | None = None, name: str | None = None) -> TaskData:
    root = Path(image_root).resolve() if image_root else Path.cwd()
    all_history: list[HistoryTurn] = []
    all_qas: list[QAItem] = []
    report: dict[str, Any] = {'groups': {}}
    sources: list[str] = []
    for group_cfg in groups:
        group = str(group_cfg.get('name') or 'unnamed')
        dirs = {kind: Path(str(group_cfg[f'{kind}_dir'])).resolve() for kind in ('dialogues', 'question_inputs', 'questions')}
        dmap, dignored = _index_documents(dirs['dialogues'], 'dialogues')
        imap, iignored = _index_documents(dirs['question_inputs'], 'question_inputs')
        qmap, qignored = _index_documents(dirs['questions'], 'questions')
        common = sorted(set(dmap) & set(qmap))
        unmatched = {'dialogues': sorted(set(dmap) - set(qmap)), 'question_inputs': sorted(set(imap) - set(qmap)), 'questions': sorted(set(qmap) - set(dmap))}
        info = {'dialogue_files': len(dmap), 'question_input_files': len(imap), 'question_files': len(qmap), 'matched_documents': len(common), 'matched_samples': 0, 'question_inputs_matched': 0, 'question_inputs_unmatched': 0, 'unmatched': unmatched, 'ignored_files': dignored + iignored + qignored}
        report['groups'][group] = info
        for kind, keys in unmatched.items():
            if keys:
                warnings.warn(f'Group {group}: unmatched {kind} keys: {", ".join(keys)}', stacklevel=2)
        for key in common:
            dialogue_path, dialogue_obj = dmap[key]
            _, question_obj = qmap[key]
            inputs = imap[key][1].get('items', []) if key in imap else []
            history = _load_memeye_style(dialogue_obj, root, key, str(dialogue_path)).history
            all_history.extend(history)
            sources.append(str(dialogue_path))
            known_rounds = {turn.turn_id for turn in history}
            for idx, row in enumerate(_question_rows(question_obj), 1):
                local_id = str(row.get('question_id') or row.get('qa_id') or row.get('id') or f'Q{idx:04d}')
                qa_id = f'{group}:{key}:{local_id}'
                clues = [str(x) for x in _as_list(row.get('clue_rounds') or row.get('clue') or row.get('clue_ids'))]
                missing = [x for x in clues if x not in known_rounds]
                if missing:
                    warnings.warn(f'{qa_id}: clue rounds not found in history: {", ".join(missing)}', stacklevel=2)
                question_input = _match_question_input(row, inputs)
                info['question_inputs_matched' if question_input else 'question_inputs_unmatched'] += 1
                options = _extract_options(row)
                all_qas.append(QAItem(
                    qa_id=qa_id,
                    question=_extract_question_text(row, options),
                    answer=_extract_answer(row, options),
                    options=options, clue_ids=clues,
                    x_tags=[str(row['target_X'])] if row.get('target_X') else [],
                    y_tags=[str(row['target_Y'])] if row.get('target_Y') else [],
                    query_images=_resolve_images(row.get('input_image') or row.get('images') or [], root, qa_id),
                    raw=row, history=history, question_input=question_input,
                    metadata={'group': group, 'document_key': key, 'question_type': 'mcq' if options else 'open'},
                ))
                info['matched_samples'] += 1
    all_qas = _expand_openqa(all_qas)
    report['qa_samples'] = len(all_qas)
    report['mcq_samples'] = sum(bool(qa.options) for qa in all_qas)
    report['openqa_samples'] = sum(not qa.options for qa in all_qas)
    return TaskData(name=name or 'task', history=all_history, qas=all_qas, source_path=';'.join(sources), load_report=report)
