from __future__ import annotations

from collections import defaultdict
import re
import statistics
import string
from typing import Any, Iterable


def normalize_text(text: str) -> str:
    text = (text or '').strip().lower()
    table = str.maketrans('', '', string.punctuation)
    text = text.translate(table)
    return ' '.join(text.split())


def exact_match(prediction: str, answer: str) -> float:
    """Legacy open-QA exact match kept only for debugging/backward compatibility."""
    if not answer:
        return 0.0
    return float(normalize_text(prediction) == normalize_text(answer))


def _option_map(options: Any) -> dict[str, str]:
    if isinstance(options, dict):
        return {str(k).strip().upper(): str(v) for k, v in options.items() if str(k).strip()}
    if isinstance(options, list):
        letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
        return {letters[i]: str(v) for i, v in enumerate(options) if i < len(letters)}
    return {}


def _valid_labels(options: Any = None) -> list[str]:
    labels = list(_option_map(options).keys())
    return labels or list('ABCD')


def _extract_choice_before_format_fix(text: str, options: Any = None) -> str:
    """Extract one MCQ option label without treating arbitrary prose letters as answers.

    The extractor intentionally avoids a generic ``\b([A-D])\b`` fallback because that
    can misread the English article "A" as an answer. It accepts exact labels, common
    answer/option/choice forms, parenthesized labels, and an exact option-text match.
    """
    raw = (text or '').strip()
    if not raw:
        return ''

    labels = _valid_labels(options)
    label_set = set(labels)
    upper = raw.upper().strip()
    if upper in label_set:
        return upper
    # Bare label with trailing punctuation, e.g. 'B.' or '(B):'.
    bare = re.fullmatch(r'\(?([A-Z])\)?\s*[.:：)]?', upper)
    if bare and bare.group(1) in label_set:
        return bare.group(1)

    # Exact option text is also a valid answer if it maps uniquely to one label.
    opt_map = _option_map(options)
    norm = normalize_text(raw)
    exact_text_matches = [label for label, value in opt_map.items() if normalize_text(value) == norm]
    if len(exact_text_matches) == 1:
        return exact_text_matches[0]

    chars = ''.join(re.escape(x) for x in labels)
    structured_patterns = [
        rf'\b(?:ANSWER|OPTION|CHOICE)\s*(?:IS\s*)?[:：=\-]?\s*\(?([{chars}])\)?\b',
        rf'\b(?:CORRECT\s+(?:ANSWER|OPTION|CHOICE))\s*(?:IS\s*)?[:：=\-]?\s*\(?([{chars}])\)?\b',
        rf'^\s*\(?([{chars}])\)?\s*[\.:：\-]?\s*(?:BECAUSE|IS)\b',
    ]
    hits: list[str] = []
    for pattern in structured_patterns:
        hits.extend(m.group(1).upper() for m in re.finditer(pattern, upper))

    # Parenthesized labels are usually deliberate answer markers.
    hits.extend(m.group(1).upper() for m in re.finditer(rf'\(([{chars}])\)', upper))

    unique_hits = [x for x in dict.fromkeys(hits) if x in label_set]
    if len(unique_hits) == 1:
        return unique_hits[0]
    return ''


def resolve_gold_choice(answer: str, options: Any = None) -> str:
    """Resolve the gold answer to an option label.

    Gold data sometimes stores a letter and sometimes stores the option text. Both are
    supported. If the answer is ambiguous or cannot be mapped, an empty string is returned.
    """
    raw = (answer or '').strip()
    if not raw:
        return ''
    labels = _valid_labels(options)
    upper = raw.upper()
    if upper in set(labels):
        return upper

    extracted = extract_choice(raw, options=options)
    if extracted:
        return extracted

    opt_map = _option_map(options)
    norm = normalize_text(raw)
    matches = [label for label, value in opt_map.items() if normalize_text(value) == norm]
    return matches[0] if len(matches) == 1 else ''


def mcq_exact_match(prediction: str, answer: str, options: Any = None) -> float:
    gold = resolve_gold_choice(answer, options=options)
    pred = extract_choice(prediction, options=options)
    return float(bool(gold) and pred == gold)


def _safe_mean(values: Iterable[float]) -> float | None:
    vals = [float(v) for v in values]
    return sum(vals) / len(vals) if vals else None


def _safe_median(values: Iterable[float]) -> float | None:
    vals = [float(v) for v in values]
    return float(statistics.median(vals)) if vals else None


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _unique_strs(values: Any) -> list[str]:
    if values is None:
        return []
    if not isinstance(values, list):
        values = [values]
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def _category_summary(rows: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], float | None, dict[str, float | None]]:
    by_tag: dict[str, list[int]] = defaultdict(list)
    by_axis: dict[str, dict[str, list[int]]] = {
        'x_tags': defaultdict(list),
        'y_tags': defaultdict(list),
    }

    for row in rows:
        if not row.get('scorable'):
            continue
        value = int(bool(row.get('correct')))
        for axis in ('x_tags', 'y_tags'):
            for tag in _unique_strs(row.get(axis)):
                by_tag[tag].append(value)
                by_axis[axis][tag].append(value)

    per_category: dict[str, dict[str, Any]] = {}
    for tag in sorted(by_tag):
        vals = by_tag[tag]
        per_category[tag] = {
            'num_questions': len(vals),
            'num_correct': int(sum(vals)),
            'accuracy': _safe_mean(vals),
        }

    macro = _safe_mean([entry['accuracy'] for entry in per_category.values() if entry['accuracy'] is not None])
    macro_by_axis: dict[str, float | None] = {}
    for axis, groups in by_axis.items():
        axis_acc = [_safe_mean(vals) for vals in groups.values()]
        macro_by_axis[axis] = _safe_mean([x for x in axis_acc if x is not None])
    return per_category, macro, macro_by_axis


def _retrieval_metrics(rows: list[dict[str, Any]], recall_ks: tuple[int, ...]) -> dict[str, Any]:
    recall_values: dict[int, list[float]] = {k: [] for k in recall_ks}
    reciprocal_ranks: list[float] = []
    eligible = 0

    for row in rows:
        clues = _unique_strs(row.get('clue_ids'))
        meta = row.get('memory_metadata') or {}
        if not isinstance(meta, dict) or not clues:
            continue

        explicit_eligible = meta.get('retrieval_eval_eligible')
        has_ranked_ids = 'retrieved_turn_ids' in meta
        if explicit_eligible is False or not has_ranked_ids:
            continue

        retrieved = _unique_strs(meta.get('retrieved_turn_ids'))
        eligible += 1
        gold = set(clues)
        for k in recall_ks:
            topk = set(retrieved[:k])
            recall_values[k].append(len(gold & topk) / len(gold))

        first_rank = 0
        for rank, item_id in enumerate(retrieved, 1):
            if item_id in gold:
                first_rank = rank
                break
        reciprocal_ranks.append(1.0 / first_rank if first_rank else 0.0)

    return {
        'num_retrieval_evaluable': eligible,
        'retrieval_evaluation_coverage': eligible / len(rows) if rows else None,
        'recall_at_k': {str(k): _safe_mean(recall_values[k]) for k in recall_ks},
        'mrr': _safe_mean(reciprocal_ranks),
    }


def evaluate_mcq_records(records: list[dict[str, Any]], recall_ks: tuple[int, ...] = (1, 3, 5)) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate already-generated MCQ predictions.

    This function performs no model inference. It can be rerun cheaply whenever scoring
    rules change, which keeps expensive VLM generation completely separate from evaluation.
    """
    recall_ks = tuple(sorted({int(k) for k in recall_ks if int(k) > 0})) or (1, 3, 5)

    scored_rows: list[dict[str, Any]] = []
    correct_values: list[int] = []
    valid_values: list[int] = []
    unscorable = 0

    for record in records:
        options = record.get('options')
        gold = resolve_gold_choice(str(record.get('ground_truth') or ''), options=options)
        pred = extract_choice(str(record.get('prediction') or ''), options=options)
        scorable = bool(gold)
        valid = bool(pred)
        correct = bool(scorable and valid and pred == gold)

        valid_values.append(int(valid))
        if scorable:
            correct_values.append(int(correct))
        else:
            unscorable += 1

        out = dict(record)
        out.update({
            'gold_choice': gold or None,
            'predicted_choice': pred or None,
            'valid_answer': valid,
            'scorable': scorable,
            'correct': correct if scorable else None,
        })
        scored_rows.append(out)

    per_category, macro_accuracy, macro_by_axis = _category_summary(scored_rows)
    retrieval = _retrieval_metrics(scored_rows, recall_ks=recall_ks)

    answer_latencies = [v for r in records if (v := _number(r.get('answer_latency_s'))) is not None]
    context_latencies = [v for r in records if (v := _number(r.get('context_latency_s'))) is not None]
    end_to_end_latencies = [v for r in records if (v := _number(r.get('end_to_end_latency_s'))) is not None]
    history_sizes = [v for r in records if (v := _number(r.get('num_history_turns'))) is not None]
    image_sizes = [v for r in records if (v := _number(r.get('num_images'))) is not None]
    retrieved_sizes = [v for r in records if (v := _number(r.get('num_retrieved_items'))) is not None]
    memory_chars = [v for r in records if (v := _number(r.get('memory_text_chars'))) is not None]
    memory_blocks = [v for r in records if (v := _number(r.get('num_memory_blocks'))) is not None]

    metrics: dict[str, Any] = {
        'eval_mode': 'mcq',
        'num_questions': len(records),
        'num_scorable_questions': len(correct_values),
        'num_unscorable_questions': unscorable,
        'overall_accuracy': _safe_mean(correct_values),
        'macro_accuracy': macro_accuracy,
        'macro_accuracy_by_axis': macro_by_axis,
        'per_category_accuracy': per_category,
        'valid_answer_rate': _safe_mean(valid_values),
        **retrieval,
        'latency_s': {
            'answer_mean': _safe_mean(answer_latencies),
            'answer_median': _safe_median(answer_latencies),
            'context_mean': _safe_mean(context_latencies),
            'context_median': _safe_median(context_latencies),
            'end_to_end_mean': _safe_mean(end_to_end_latencies),
            'end_to_end_median': _safe_median(end_to_end_latencies),
        },
        'context_size': {
            'mean_history_turns_used': _safe_mean(history_sizes),
            'mean_images_used': _safe_mean(image_sizes),
            'mean_retrieved_items': _safe_mean(retrieved_sizes),
            'mean_memory_text_chars': _safe_mean(memory_chars),
            'mean_memory_blocks': _safe_mean(memory_blocks),
        },
    }
    return metrics, scored_rows


# MCQ_EXACT_LABELED_TEXT_FIX_V1
def extract_choice(text: str, options: Any = None) -> str:
    existing = _extract_choice_before_format_fix(text, options)
    if existing:
        return existing
    match = re.fullmatch(r"([A-D])[.:]\s*(.+)", (text or "").strip(), re.S)
    if match:
        label, body = match.groups()
        option = _option_map(options).get(label)
        if option is not None and body.strip().rstrip(".") == option.strip().rstrip("."):
            return label
    return ""
