"""Versioned requirement labels and offline statistics; never changes judge scores."""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

VERSION = 'rs_openqa_five_level_v2_elements_20261024'
ELEMENT_TYPES = ('location', 'tone', 'texture', 'shape', 'extent', 'sensor',
                 'state', 'identity', 'relation', 'count')
WEIGHTS = {'matched': 1.0, 'partial': 0.5, 'missing': 0.0, 'contradicted': 0.0}
STATUSES = tuple(WEIGHTS) + ('unverifiable',)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def requirement_status(item):
    """Keep v2's status; allow verdict only in externally supplied offline data."""
    if 'status' in item and 'verdict' in item and item['status'] != item['verdict']:
        raise ValueError('Conflicting requirement status/verdict')
    status = item.get('status', item.get('verdict'))
    if status not in STATUSES:
        raise ValueError('Invalid requirement status: ' + str(status))
    return status


def validate_requirements(items):
    if not isinstance(items, list) or not items:
        raise ValueError('Nonempty requirements required')
    for item in items:
        if not isinstance(item, dict):
            raise ValueError('Each requirement must be an object')
        requirement_status(item)
        if item.get('element_type') not in ELEMENT_TYPES:
            raise ValueError('Missing/invalid element_type; old untyped scores need the new judge protocol')
        if not isinstance(item.get('fact'), str) or not item['fact'].strip():
            raise ValueError('Nonempty requirement fact required')
    return items


def load_lexicon(path):
    raw = Path(path).read_bytes()
    obj = json.loads(raw)
    patterns = obj['patterns']
    if not patterns or any(k not in ELEMENT_TYPES for k in patterns):
        raise ValueError('Invalid lexicon element types')
    return {k: re.compile(v, re.I) for k, v in patterns.items()}, {
        'sha256': hashlib.sha256(raw).hexdigest(), 'version': obj['version'],
        'source': obj.get('source'), 'checked_types': list(patterns),
    }


def flatten(records, method, patterns):
    out, seen = [], set()
    for row in records:
        qid = row.get('qa_id', row.get('id'))
        if not isinstance(qid, str) or not qid or qid in seen:
            raise ValueError(f'{method}: missing or duplicate question ID: {qid}')
        seen.add(qid)
        details = row.get('llm_judge_details', row)
        items = validate_requirements(details.get('requirements'))
        score = row.get('llm_judge_score', details.get('score'))
        review = row.get('llm_judge_needs_review', details.get('needs_review'))
        if type(review) is not bool:
            raise ValueError('Boolean needs_review required')
        if score is not None and (type(score) not in (int, float) or score not in (0, .25, .5, .75, 1)):
            raise ValueError('Invalid five-level question score')
        if score is None and not review:
            raise ValueError('Null question score requires review')
        for key in ('question', 'ground_truth', 'prediction'):
            if not isinstance(row.get(key), str):
                raise ValueError(f'{method}/{qid}: {key} is required for auditable aggregation')
        for index, item in enumerate(items):
            tag = item['element_type']
            checked = tag in patterns
            suspicious = checked and patterns[tag].search(item['fact']) is None
            out.append(dict(method=method, qa_id=qid, requirement_index=index,
                question=row['question'], ground_truth=row['ground_truth'], prediction=row['prediction'],
                input_signature=digest([row['question'], row['ground_truth']]),
                x_tags=row.get('x_tags', []), y_tags=row.get('y_tags', []),
                element_type=tag, fact=item['fact'], status=requirement_status(item),
                assessment=item.get('assessment', ''), question_score=score,
                needs_review=review, lexical_checked=checked, lexical_suspicious=suspicious,
                suspicion_reason='no_dictionary_cue_in_fact' if suspicious else ''))
    return out


def summarize(items):
    """Micro over requirements; macro over questions with this element present."""
    known = [r for r in items if r['status'] != 'unverifiable']
    total, den = len(items), len(known)
    unver = total - den
    weighted = sum(WEIGHTS[r['status']] for r in known)
    strict = sum(r['status'] == 'matched' for r in known)
    groups = defaultdict(list)
    for row in items:
        groups[(row['method'], row['qa_id'])].append(row)
    w_macro, s_macro, w_lower, w_upper, s_lower, s_upper = [], [], [], [], [], []
    for group in groups.values():
        resolved = [r for r in group if r['status'] != 'unverifiable']
        n, d = len(group), len(resolved)
        w = sum(WEIGHTS[r['status']] for r in resolved)
        s = sum(r['status'] == 'matched' for r in resolved)
        if d:
            w_macro.append(w / d)
            s_macro.append(s / d)
        w_lower.append(w / n)
        w_upper.append((w + n - d) / n)
        s_lower.append(s / n)
        s_upper.append((s + n - d) / n)
    mean = lambda values: sum(values) / len(values) if values else None
    q_scored = sum(group[0]['question_score'] is not None for group in groups.values())
    lexical_n = sum(r['lexical_checked'] for r in items)
    suspicious_n = sum(r['lexical_suspicious'] for r in items)
    return dict(total_requirements=total, denominator=den, unverifiable=unver,
        coverage=den / total if total else None, weighted_numerator=weighted,
        strict_numerator=strict, micro_weighted=weighted / den if den else None,
        micro_strict=strict / den if den else None,
        micro_weighted_lower=weighted / total if total else None,
        micro_weighted_upper=(weighted + unver) / total if total else None,
        micro_strict_lower=strict / total if total else None,
        micro_strict_upper=(strict + unver) / total if total else None,
        questions_with_element=len(groups), macro_question_denominator=len(w_macro),
        macro_question_coverage=len(w_macro) / len(groups) if groups else None,
        macro_weighted=mean(w_macro), macro_strict=mean(s_macro),
        macro_weighted_lower=mean(w_lower), macro_weighted_upper=mean(w_upper),
        macro_strict_lower=mean(s_lower), macro_strict_upper=mean(s_upper),
        questions_unresolved=len(groups) - q_scored,
        questions_needing_review=sum(group[0]['needs_review'] for group in groups.values()),
        lexical_checked=lexical_n, lexical_suspicious=suspicious_n,
        suspicion_rate_checked=suspicious_n / lexical_n if lexical_n else None,
        suspicion_rate_all=suspicious_n / total if total else None,
        type_annotation_warning=(suspicious_n / lexical_n > .05) if lexical_n else False)


def aggregate(method_rows):
    """Common fully-verifiable questions are provided in addition to all-record results."""
    result = {'methods': {}, 'common_fully_verifiable': {}, 'comparability': {}}
    signatures, resolved_ids = {}, {}
    for method, rows in method_rows.items():
        qgroups = defaultdict(list)
        for row in rows:
            qgroups[row['qa_id']].append(row)
        signatures[method] = {q: r[0]['input_signature'] for q, r in qgroups.items()}
        resolved_ids[method] = {q for q, r in qgroups.items()
            if r[0]['question_score'] is not None and not r[0]['needs_review']
            and all(x['status'] != 'unverifiable' for x in r)}
        result['methods'][method] = {
            'overall': summarize(rows),
            'by_element': {e: summarize([r for r in rows if r['element_type'] == e]) for e in ELEMENT_TYPES}}
    common_ids = set.intersection(*(set(s) for s in signatures.values())) if signatures else set()
    conflicting = sorted(q for q in common_ids if len({s[q] for s in signatures.values()}) != 1)
    if conflicting:
        raise ValueError('Question/reference mismatch across methods: ' + ', '.join(conflicting[:5]))
    eligible = set.intersection(*resolved_ids.values()) if resolved_ids else set()
    all_ids = set.union(*(set(s) for s in signatures.values())) if signatures else set()
    result['comparability'] = dict(union_question_count=len(all_ids),
        common_input_count=len(common_ids), common_fully_verifiable_count=len(eligible),
        common_fully_verifiable_ids=sorted(eligible),
        common_coverage_over_union=len(eligible) / len(all_ids) if all_ids else None,
        question_sets_identical=all(set(s) == all_ids for s in signatures.values()),
        requirement_alignment='Judge decomposition is not guaranteed identical across methods; inspect review sample.')
    for method, rows in method_rows.items():
        shared = [r for r in rows if r['qa_id'] in eligible]
        result['common_fully_verifiable'][method] = {
            'overall': summarize(shared),
            'by_element': {e: summarize([r for r in shared if r['element_type'] == e]) for e in ELEMENT_TYPES}}
    return result


def review_sample(rows, size=100, seed=20261024):
    """Blinded, reproducible strata sample; blank human labels are never auto-filled."""
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for row in rows:
        key = (row['element_type'], tuple(row['x_tags']), tuple(row['y_tags']), row['status'])
        buckets[key].append(row)
    keys = sorted(buckets)
    rng.shuffle(keys)
    for group in buckets.values():
        rng.shuffle(group)
    chosen = []
    while keys and len(chosen) < size:
        remaining = []
        for key in keys:
            if len(chosen) == size:
                break
            chosen.append(buckets[key].pop())
            if buckets[key]:
                remaining.append(key)
        keys = remaining
    sample, mapping = [], []
    for row in chosen:
        blind = digest([seed, row['method'], row['qa_id'], row['requirement_index']])[:16]
        sample.append(dict(sample_id=blind, question=row['question'], reference_answer=row['ground_truth'],
            prediction=row['prediction'], fact=row['fact'], judge_element_type=row['element_type'],
            judge_status=row['status'], judge_question_score=row['question_score'],
            x_tags='|'.join(row['x_tags']), y_tags='|'.join(row['y_tags']),
            lexical_suspicious=row['lexical_suspicious'],
            reviewer1_element_type='', reviewer2_element_type='', adjudicated_element_type='',
            reviewer1_question_score='', reviewer2_question_score='', adjudicated_question_score='', notes=''))
        mapping.append(dict(sample_id=blind, method=row['method'], qa_id=row['qa_id'],
                            requirement_index=row['requirement_index']))
    return sample, mapping
