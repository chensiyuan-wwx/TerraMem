from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
from typing import Any, Callable, Iterable

from tqdm import tqdm


JudgeCallable = Callable[[str, str, str], dict[str, Any]]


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


def _tokenize_meteor(text: str) -> list[str]:
    # Avoid NLTK punkt dependency while keeping punctuation boundaries deterministic.
    return re.findall(r"\w+|[^\w\s]", (text or '').lower(), flags=re.UNICODE)


def _load_rouge_scorer(use_stemmer: bool = True):
    try:
        from rouge_score import rouge_scorer
    except ImportError as exc:
        raise RuntimeError(
            'ROUGE-L requires the rouge-score package. Install with: '
            'python -m pip install -r requirements-evaluation.txt'
        ) from exc
    return rouge_scorer.RougeScorer(['rougeL'], use_stemmer=use_stemmer)


def _meteor_score(reference: str, prediction: str) -> float:
    try:
        from nltk.translate.meteor_score import meteor_score
    except ImportError as exc:
        raise RuntimeError(
            'METEOR requires nltk. Install with: python -m pip install -r requirements-evaluation.txt'
        ) from exc

    refs = [_tokenize_meteor(reference)]
    hyp = _tokenize_meteor(prediction)
    try:
        return float(meteor_score(refs, hyp))
    except LookupError as exc:
        raise RuntimeError(
            'METEOR synonym matching requires NLTK WordNet data. Run once: '
            'python -m nltk.downloader wordnet omw-1.4'
        ) from exc


def compute_lexical_metrics(
    references: list[str],
    predictions: list[str],
    *,
    rouge_use_stemmer: bool = True,
) -> list[dict[str, float]]:
    if len(references) != len(predictions):
        raise ValueError('references and predictions must have the same length')

    scorer = _load_rouge_scorer(use_stemmer=rouge_use_stemmer)
    rows: list[dict[str, float]] = []
    for ref, pred in zip(references, predictions):
        rouge = scorer.score(ref or '', pred or '')['rougeL']
        rows.append({
            'rouge_l_precision': float(rouge.precision),
            'rouge_l_recall': float(rouge.recall),
            'rouge_l_f1': float(rouge.fmeasure),
            'meteor': _meteor_score(ref or '', pred or ''),
        })
    return rows


def compute_bertscore(
    references: list[str],
    predictions: list[str],
    *,
    lang: str = 'en',
    model_type: str | None = None,
    device: str | None = None,
    batch_size: int = 16,
    rescale_with_baseline: bool = False,
) -> list[dict[str, float]]:
    if len(references) != len(predictions):
        raise ValueError('references and predictions must have the same length')
    try:
        from bert_score import score as bert_score
    except ImportError as exc:
        raise RuntimeError(
            'BERTScore requires bert-score. Install with: '
            'python -m pip install -r requirements-evaluation.txt'
        ) from exc

    kwargs: dict[str, Any] = {
        'cands': predictions,
        'refs': references,
        'lang': lang,
        'verbose': False,
        'batch_size': int(batch_size),
        'rescale_with_baseline': bool(rescale_with_baseline),
    }
    if model_type:
        kwargs['model_type'] = model_type
    if device:
        kwargs['device'] = device

    p, r, f1 = bert_score(**kwargs)
    return [
        {
            'bertscore_precision': float(p[i].item()),
            'bertscore_recall': float(r[i].item()),
            'bertscore_f1': float(f1[i].item()),
        }
        for i in range(len(references))
    ]


DEFAULT_JUDGE_PROMPT_VERSION = 'openqa_fact_correctness_v1'


def build_judge_messages(
    question: str,
    ground_truth: str,
    prediction: str,
    *,
    scoring_mode: str = 'three_level',
) -> list[dict[str, str]]:
    if scoring_mode not in {'three_level', 'continuous_0_1'}:
        raise ValueError(f'Unsupported judge scoring mode: {scoring_mode}')

    if scoring_mode == 'three_level':
        score_rule = (
            'Use exactly one of these scores: 1.0 = correct, 0.5 = partially_correct, 0.0 = incorrect.'
        )
    else:
        score_rule = (
            'Give a factual-correctness score from 0.0 to 1.0. Use 1.0 for fully correct, '
            '0.0 for clearly incorrect, and intermediate values only for genuinely partial correctness.'
        )

    system = (
        'You are a strict evaluator for open-ended question answering. '
        'Judge the prediction against the reference answer for the given question. '
        'Accept semantically equivalent paraphrases, synonyms, and harmless wording differences. '
        'Do not require lexical overlap. Do not reward verbosity by itself. '
        'Penalize factual contradictions, missing key facts, wrong entities, wrong temporal/state claims, '
        'or answers that do not actually answer the question. '
        'Ignore the memory method and model identity; evaluate only the answer content. '
        + score_rule + ' '
        'Return JSON only with keys: label, score, reason. '
        'label must be one of: correct, partially_correct, incorrect. '
        'reason must be concise and should identify the decisive factual point.'
    )
    user = (
        f'Question:\n{question}\n\n'
        f'Reference answer:\n{ground_truth}\n\n'
        f'Prediction:\n{prediction}\n'
    )
    return [
        {'role': 'system', 'content': system},
        {'role': 'user', 'content': user},
    ]


def _extract_json_object(text: str) -> dict[str, Any]:
    raw = (text or '').strip()
    if not raw:
        raise ValueError('Judge returned an empty response')
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    start = raw.find('{')
    end = raw.rfind('}')
    if start >= 0 and end > start:
        obj = json.loads(raw[start:end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError(f'Judge did not return a JSON object: {raw[:500]}')


def _normalize_judge_result(obj: dict[str, Any], scoring_mode: str) -> dict[str, Any]:
    label = str(obj.get('label') or '').strip().lower().replace(' ', '_').replace('-', '_')
    aliases = {
        'partial': 'partially_correct',
        'partially': 'partially_correct',
        'partly_correct': 'partially_correct',
        'wrong': 'incorrect',
        'fully_correct': 'correct',
    }
    label = aliases.get(label, label)
    if label not in {'correct', 'partially_correct', 'incorrect'}:
        raise ValueError(f'Invalid judge label: {label!r}')

    score_raw = obj.get('score')
    try:
        score = float(score_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Invalid judge score: {score_raw!r}') from exc
    if not 0.0 <= score <= 1.0:
        raise ValueError(f'Judge score must be in [0,1], got {score}')

    if scoring_mode == 'three_level':
        expected = {'correct': 1.0, 'partially_correct': 0.5, 'incorrect': 0.0}[label]
        # Make the metric deterministic even if the judge writes 0.49/0.51 accidentally.
        score = expected

    return {
        'label': label,
        'score': score,
        'reason': str(obj.get('reason') or '').strip(),
    }


@dataclass
class OpenAICompatibleJudge:
    model: str
    api_key_env: str = 'OPENQA_JUDGE_API_KEY'
    base_url: str | None = None
    scoring_mode: str = 'three_level'
    temperature: float = 0.0
    max_tokens: int = 256
    prompt_version: str = DEFAULT_JUDGE_PROMPT_VERSION

    def __post_init__(self) -> None:
        if not self.model or self.model == 'YOUR_JUDGE_MODEL':
            raise ValueError('Judge model is not configured. Edit config/evaluation/openqa_judge.yaml or pass --judge-model.')
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                'LLM-as-a-Judge requires openai. Install with: '
                'python -m pip install -r requirements-evaluation.txt'
            ) from exc
        api_key = os.getenv(self.api_key_env, '').strip()
        if not api_key:
            raise RuntimeError(
                f'Missing judge API key. Set environment variable {self.api_key_env} before evaluation.'
            )
        kwargs: dict[str, Any] = {'api_key': api_key}
        if self.base_url:
            kwargs['base_url'] = self.base_url
        self._client = OpenAI(**kwargs)

    def __call__(self, question: str, ground_truth: str, prediction: str) -> dict[str, Any]:
        messages = build_judge_messages(
            question,
            ground_truth,
            prediction,
            scoring_mode=self.scoring_mode,
        )
        completion = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=float(self.temperature),
            max_tokens=int(self.max_tokens),
        )
        content = completion.choices[0].message.content or ''
        return _normalize_judge_result(_extract_json_object(content), self.scoring_mode)


def make_judge_cache_key(
    *,
    question: str,
    ground_truth: str,
    prediction: str,
    judge_model: str,
    prompt_version: str,
    scoring_mode: str,
) -> str:
    payload = json.dumps({
        'question': question,
        'ground_truth': ground_truth,
        'prediction': prediction,
        'judge_model': judge_model,
        'prompt_version': prompt_version,
        'scoring_mode': scoring_mode,
    }, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def load_judge_cache(path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cache
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = str(obj.get('cache_key') or '')
            result = obj.get('result')
            if key and isinstance(result, dict):
                cache[key] = result
    return cache


def append_judge_cache(path: Path, key: str, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps({'cache_key': key, 'result': result}, ensure_ascii=False) + '\n')


def _metric_summary(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    fields = [
        'llm_judge_score',
        'rouge_l_precision',
        'rouge_l_recall',
        'rouge_l_f1',
        'meteor',
        'bertscore_precision',
        'bertscore_recall',
        'bertscore_f1',
    ]
    return {
        field: _safe_mean(
            value for row in rows
            if (value := _number(row.get(field))) is not None
        )
        for field in fields
    }


def _category_breakdown(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    axis_groups: dict[str, dict[str, list[dict[str, Any]]]] = {
        'x_tags': defaultdict(list),
        'y_tags': defaultdict(list),
    }
    for row in rows:
        for axis in ('x_tags', 'y_tags'):
            for tag in _unique_strs(row.get(axis)):
                groups[tag].append(row)
                axis_groups[axis][tag].append(row)

    per_category: dict[str, Any] = {}
    for tag in sorted(groups):
        per_category[tag] = {
            'num_questions': len(groups[tag]),
            **_metric_summary(groups[tag]),
        }

    macro_by_axis: dict[str, Any] = {}
    for axis, mapping in axis_groups.items():
        metric_names = list(_metric_summary(rows).keys())
        metric_values: dict[str, list[float]] = {name: [] for name in metric_names}
        for tag_rows in mapping.values():
            summary = _metric_summary(tag_rows)
            for name, value in summary.items():
                if value is not None:
                    metric_values[name].append(float(value))
        macro_by_axis[axis] = {name: _safe_mean(vals) for name, vals in metric_values.items()}
    return per_category, macro_by_axis


def evaluate_openqa_records(
    records: list[dict[str, Any]],
    *,
    judge: JudgeCallable | None,
    compute_bertscore_metrics: bool = True,
    bertscore_lang: str = 'en',
    bertscore_model: str | None = None,
    bertscore_device: str | None = None,
    bertscore_batch_size: int = 16,
    bertscore_rescale_with_baseline: bool = False,
    rouge_use_stemmer: bool = True,
    judge_cache_path: Path | None = None,
    judge_model_name: str = 'judge',
    judge_prompt_version: str = DEFAULT_JUDGE_PROMPT_VERSION,
    judge_scoring_mode: str = 'three_level',
    reuse_precomputed_local_metrics: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score already-generated Open QA predictions; performs no answer-backbone inference."""
    scorable_indices: list[int] = []
    refs: list[str] = []
    preds: list[str] = []
    scored_rows = [dict(r) for r in records]

    for idx, row in enumerate(scored_rows):
        ref = str(row.get('ground_truth') or '').strip()
        pred = str(row.get('prediction') or '').strip()
        row['openqa_scorable'] = bool(ref)
        if ref:
            scorable_indices.append(idx)
            refs.append(ref)
            preds.append(pred)

    if not scorable_indices:
        raise RuntimeError('No Open QA records with non-empty ground_truth were found.')

    if reuse_precomputed_local_metrics:
        lexical = [
            {
                'rouge_l_precision': scored_rows[index]['rouge_l_precision'],
                'rouge_l_recall': scored_rows[index]['rouge_l_recall'],
                'rouge_l_f1': scored_rows[index]['rouge_l_f1'],
                'meteor': scored_rows[index]['meteor'],
            }
            for index in scorable_indices
        ]
        bert_rows = [
            {
                'bertscore_precision': scored_rows[index]['bertscore_precision'],
                'bertscore_recall': scored_rows[index]['bertscore_recall'],
                'bertscore_f1': scored_rows[index]['bertscore_f1'],
            }
            for index in scorable_indices
        ]
    else:
        lexical = compute_lexical_metrics(refs, preds, rouge_use_stemmer=rouge_use_stemmer)
        bert_rows = (
            compute_bertscore(
                refs,
                preds,
                lang=bertscore_lang,
                model_type=bertscore_model,
                device=bertscore_device,
                batch_size=bertscore_batch_size,
                rescale_with_baseline=bertscore_rescale_with_baseline,
            )
            if compute_bertscore_metrics
            else [{} for _ in refs]
        )

    cache = load_judge_cache(judge_cache_path) if judge_cache_path else {}
    judge_label_counts = {'correct': 0, 'partially_correct': 0, 'incorrect': 0}

    iterator = tqdm(
        enumerate(scorable_indices),
        total=len(scorable_indices),
        desc='LLM Judge',
        unit='question',
        disable=judge is None,
    )
    for local_i, row_i in iterator:
        row = scored_rows[row_i]
        row.update(lexical[local_i])
        row.update(bert_rows[local_i])

        if judge is not None:
            q = str(row.get('question') or '')
            g = str(row.get('ground_truth') or '')
            p = str(row.get('prediction') or '')
            key = make_judge_cache_key(
                question=q,
                ground_truth=g,
                prediction=p,
                judge_model=judge_model_name,
                prompt_version=judge_prompt_version,
                scoring_mode=judge_scoring_mode,
            )
            result = cache.get(key)
            if result is None:
                result = judge(q, g, p)
                result = _normalize_judge_result(dict(result), judge_scoring_mode)
                if judge_cache_path:
                    append_judge_cache(judge_cache_path, key, result)
                    cache[key] = result
            row['llm_judge_label'] = result['label']
            row['llm_judge_score'] = float(result['score'])
            row['llm_judge_reason'] = result.get('reason', '')
            judge_label_counts[result['label']] += 1
        else:
            row['llm_judge_label'] = None
            row['llm_judge_score'] = None
            row['llm_judge_reason'] = None

    evaluated = [scored_rows[i] for i in scorable_indices]
    overall = _metric_summary(evaluated)
    per_category, macro_by_axis = _category_breakdown(evaluated)

    answer_latencies = [v for r in evaluated if (v := _number(r.get('answer_latency_s'))) is not None]
    context_latencies = [v for r in evaluated if (v := _number(r.get('context_latency_s'))) is not None]
    e2e_latencies = [v for r in evaluated if (v := _number(r.get('end_to_end_latency_s'))) is not None]

    metrics: dict[str, Any] = {
        'eval_mode': 'open_qa',
        'num_questions': len(records),
        'num_scorable_questions': len(evaluated),
        'num_unscorable_questions': len(records) - len(evaluated),
        'primary_metric': 'llm_judge_score',
        'llm_as_a_judge': {
            'enabled': judge is not None,
            'mean_score': overall['llm_judge_score'],
            'label_counts': judge_label_counts if judge is not None else None,
            'scoring_mode': judge_scoring_mode,
            'judge_model': judge_model_name if judge is not None else None,
            'prompt_version': judge_prompt_version if judge is not None else None,
        },
        'rouge_l': {
            'precision': overall['rouge_l_precision'],
            'recall': overall['rouge_l_recall'],
            'f1': overall['rouge_l_f1'],
        },
        'meteor': overall['meteor'],
        'bertscore': {
            'enabled': compute_bertscore_metrics,
            'precision': overall['bertscore_precision'],
            'recall': overall['bertscore_recall'],
            'f1': overall['bertscore_f1'],
            'lang': bertscore_lang,
            'model_type': bertscore_model,
            'rescale_with_baseline': bertscore_rescale_with_baseline,
        },
        'per_category': per_category,
        'macro_by_axis': macro_by_axis,
        'latency_s': {
            'answer_mean': _safe_mean(answer_latencies),
            'answer_median': _safe_median(answer_latencies),
            'context_mean': _safe_mean(context_latencies),
            'context_median': _safe_median(context_latencies),
            'end_to_end_mean': _safe_mean(e2e_latencies),
            'end_to_end_median': _safe_median(e2e_latencies),
        },
    }
    return metrics, scored_rows
