from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from tqdm import tqdm

from benchmark_method_input import method_query

from .dataset import TaskData


def _retrieved_item_count(metadata: dict[str, Any]) -> int | None:
    for key in ('retrieved_turn_ids', 'retrieved_memory_ids'):
        value = metadata.get(key)
        if isinstance(value, list):
            return len(value)
    value = metadata.get('retrieved_facts')
    if isinstance(value, list):
        return len(value)
    value = metadata.get('retrieved_passages')
    if isinstance(value, int):
        return value
    return None


def _answer_timeout(exc, router, out_dir, qa_id):
    import re
    import urllib.error
    from router.codex_api import APIError
    if isinstance(exc, TimeoutError):
        return 'transport_timeout'
    if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, TimeoutError):
        return 'transport_timeout'
    if isinstance(exc, APIError):
        match = re.match(r'API HTTP (408|504|524);', str(exc))
        if match:
            return 'http_' + match.group(1)
        if str(exc).startswith('Network request failed;'):
            from collections import deque
            path = out_dir / 'api_usage.jsonl'
            if path.is_file():
                with path.open(encoding='utf-8') as f:
                    tail = deque(f, maxlen=8)
                for line in reversed(tail):
                    event = json.loads(line)
                    if (event.get('event') == 'transport_error'
                            and event.get('qa_id') == qa_id
                            and event.get('call_number') == getattr(router, 'calls', None)
                            and event.get('error_type') in {'TimeoutError', 'timeout'}):
                        return 'transport_timeout'
    return None


def _authorize_timeout_skip(out_dir, qa_id, method, reason):
    import os
    path = out_dir / 'authorized_skips.json'
    registry = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'method': method, 'qa_ids': []}
    if registry.get('method', method) != method:
        raise ValueError('Skip registry method mismatch')
    if qa_id not in registry['qa_ids']:
        registry['qa_ids'].append(qa_id)
    event_key = 'image_limit_events' if reason == 'inline_image_limit_exceeded' else 'timeout_events'
    registry.setdefault(event_key, {})[qa_id] = {'reason': reason, 'time_unix': time.time()}
    if event_key == 'image_limit_events':
        registry['image_limit_policy'] = 'User authorized skipping answer items exceeding yybb.dog 150 inline images, 2026-11-09'
    registry['timeout_policy'] = 'User authorized skipping answer requests on timeout, 2026-11-09'
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(registry, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _inline_image_limit(ctx, router):
    # Verified limit of this specific proxy. Count payload occurrences, not unique paths.
    from urllib.parse import urlsplit
    config = getattr(router, 'config', {})
    if urlsplit(config.get('base_url', '')).hostname != 'yybb.dog':
        return None
    count = (sum(b.get('type') == 'image' for b in ctx.blocks)
             if ctx.blocks else len(ctx.images or []))
    return {'count': count, 'limit': 150} if count > 150 else None


def _coverage(rows):
    skipped = [r['qa_id'] for r in rows if r.get('inference_status') == 'skipped']
    return dict(num_answered=len(rows)-len(skipped), num_skipped=len(skipped),
                skipped_qa_ids=skipped, coverage=(len(rows)-len(skipped))/len(rows) if rows else 0,
                latency_scope='all processed items, including time spent on failed requests')

class BenchmarkRunner:
    """Inference-only benchmark runner.

    IMPORTANT: this class intentionally does not score predictions. Expensive VLM inference
    writes immutable raw predictions first; offline evaluators score those predictions later.
    """

    def __init__(
        self,
        task: TaskData,
        router,
        method,
        max_questions: int = 0,
        mcq_only: bool = False,
        openqa_only: bool = False,
    ):
        self.task = task
        self.router = router
        self.method = method
        self.max_questions = max_questions
        if mcq_only and openqa_only:
            raise ValueError('mcq_only and openqa_only cannot both be true')
        self.mcq_only = mcq_only
        self.openqa_only = openqa_only

    def _select_qas(self):
        qas = list(self.task.qas)
        if self.mcq_only:
            qas = [qa for qa in qas if qa.options]
        elif self.openqa_only:
            qas = [qa for qa in qas if not qa.options]
        if self.max_questions > 0:
            qas = qas[: self.max_questions]
        return qas

    @staticmethod
    def _load_resume_rows(pred_path: Path, qas) -> list[dict[str, Any]]:
        if not pred_path.is_file():
            raise FileNotFoundError(f'Cannot resume: predictions missing: {pred_path}')
        rows = []
        with pred_path.open('rb') as f:
            for line_no, raw in enumerate(f, 1):
                if not raw.endswith(b'\n'):
                    raise ValueError(f'Cannot resume: incomplete line {line_no} in {pred_path}')
                try:
                    row = json.loads(raw)
                except (ValueError, UnicodeDecodeError) as exc:
                    raise ValueError(f'Cannot resume: invalid JSON line {line_no} in {pred_path}') from exc
                if not isinstance(row, dict) or line_no > len(qas):
                    raise ValueError(f'Cannot resume: unexpected row {line_no} in {pred_path}')
                qa = qas[line_no - 1]
                if (row.get('qa_id') != qa.qa_id or row.get('question') != qa.question
                        or row.get('options') != qa.options or row.get('ground_truth') != qa.answer
                        or row.get('group') != qa.metadata.get('group')):
                    raise ValueError(f'Cannot resume: QA mismatch at line {line_no} in {pred_path}')
                if row.get('inference_status')=='skipped':
                    registry=json.loads((pred_path.parent/'authorized_skips.json').read_text(encoding='utf-8'))
                    if row['qa_id'] not in registry['qa_ids'] or row.get('prediction')!='' or row.get('score_eligible') is not False:raise ValueError('Invalid authorized skip record')
                rows.append(row)
        if not rows:
            raise ValueError(f'Cannot resume: no completed predictions in {pred_path}')
        return rows

    def run(self, output_dir: str, resume: bool = False) -> dict[str, Any]:
        qas = self._select_qas()
        if not qas:
            mode_hint = ' after --mcq-only filtering' if self.mcq_only else (' after --openqa-only filtering' if self.openqa_only else '')
            raise RuntimeError(
                f'Dataset contains 0 QA samples{mode_hint}. Please check dataset paths, schema, options, and matching keys.'
            )

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        pred_path = out_dir / 'predictions.jsonl'
        existing = self._load_resume_rows(pred_path, qas) if resume else []
        start_index = len(existing)
        all_records = list(existing)
        if resume and start_index == len(qas):
            summary_path = out_dir / 'inference_summary.json'
            if summary_path.is_file():
                return json.loads(summary_path.read_text(encoding='utf-8'))
            # Recover a crash after the final prediction was fsynced but before the summary write.
            recovered = {
                'task': self.task.name, 'method': self.method.name, 'stage': 'inference',
                'evaluation_status': 'not_run', 'num_questions': len(qas),
                'resumed_from_questions': len(qas), 'new_questions_this_run': 0,
                'recovered_summary': True, 'predictions_file': str(pred_path),
                'mean_answer_latency_s': sum(float(r['answer_latency_s']) for r in existing) / len(existing),
                'mean_context_latency_s': sum(float(r['context_latency_s']) for r in existing) / len(existing),
                'mean_end_to_end_latency_s': sum(float(r['end_to_end_latency_s']) for r in existing) / len(existing),
            }
            recovered.update(_coverage(existing))
            summary_path.write_text(json.dumps(recovered, ensure_ascii=False, indent=2), encoding='utf-8')
            return recovered

        # A new inference run invalidates evaluation files from earlier predictions.
        for stale_name in (
            'metrics.json',
            'mcq_metrics.json',
            'mcq_scored_predictions.jsonl',
            'openqa_metrics.json',
            'openqa_scored_predictions.jsonl',
            'openqa_judge_cache.jsonl',
        ):
            stale = out_dir / stale_name
            if stale.exists():
                stale.unlink()

        answer_latencies: list[float] = [float(r['answer_latency_s']) for r in existing]
        context_latencies: list[float] = [float(r['context_latency_s']) for r in existing]
        end_to_end_latencies: list[float] = [float(r['end_to_end_latency_s']) for r in existing]
        prepare_latencies: list[float] = []

        active_history = qas[start_index].history if qas[start_index].history is not None else self.task.history
        self.router.current_qa_id = qas[start_index].qa_id
        prepare_t0 = time.perf_counter()
        self.method.prepare(active_history, router=self.router)
        prepare_latencies.append(time.perf_counter() - prepare_t0)

        try:
            with pred_path.open('a' if resume else 'w', encoding='utf-8') as f:
                for qa in tqdm(qas[start_index:], initial=start_index, total=len(qas),
                               desc=f'{self.task.name} | {self.method.name}'):
                    self.router.current_qa_id = qa.qa_id
                    qa_history = qa.history if qa.history is not None else self.task.history
                    if qa_history is not active_history:
                        self.method.close()
                        prepare_t0 = time.perf_counter()
                        self.method.prepare(qa_history, router=self.router)
                        prepare_latencies.append(time.perf_counter() - prepare_t0)
                        active_history = qa_history

                    e2e_t0 = time.perf_counter()
                    ctx_t0 = time.perf_counter()
                    ctx = self.method.build_context(
                        qa_history, method_query(qa, self.method.name), router=self.router
                    )
                    from .context_window import fit_fc_context
                    ctx = fit_fc_context(ctx, qa_history, qa, self.router, self.method)
                    context_latency = time.perf_counter() - ctx_t0

                    answer_t0 = time.perf_counter()
                    self.router.current_qa_id = qa.qa_id
                    image_limit = _inline_image_limit(ctx, self.router)
                    skip_reason = None
                    if image_limit:
                        skip_reason = 'inline_image_limit_exceeded'
                        _authorize_timeout_skip(out_dir, qa.qa_id, self.method.name, skip_reason)
                        prediction = ''
                        print(f'AUTO_SKIP_IMAGE_LIMIT: {qa.qa_id}; {image_limit["count"]}>{image_limit["limit"]}; no API request; excluded from scoring; continuing', flush=True)
                    else:
                        try:
                            prediction = self.router.generate(
                                question=qa.question, memory_text=ctx.text, image_paths=ctx.images,
                                options=qa.options, memory_blocks=ctx.blocks,
                            )
                        except Exception as exc:
                            skip_reason = _answer_timeout(exc, self.router, out_dir, qa.qa_id)
                            if skip_reason is None:
                                raise
                            _authorize_timeout_skip(out_dir, qa.qa_id, self.method.name, skip_reason)
                            prediction = ''
                            print(f'AUTO_SKIP_TIMEOUT: {qa.qa_id}; {skip_reason}; excluded from scoring; continuing', flush=True)
                    answer_latency = time.perf_counter() - answer_t0
                    end_to_end_latency = time.perf_counter() - e2e_t0

                    context_latencies.append(context_latency)
                    answer_latencies.append(answer_latency)
                    end_to_end_latencies.append(end_to_end_latency)
                    meta = dict(ctx.metadata or {})

                    record = {
                        'qa_id': qa.qa_id,
                        'id': qa.qa_id,
                        'group': qa.metadata.get('group'),
                        'question': qa.question,
                        'options': qa.options,
                        'ground_truth': qa.answer,
                        'prediction': prediction,
                        # No score here: inference and evaluation are intentionally separate.
                        'answer_latency_s': answer_latency,
                        'context_latency_s': context_latency,
                        'retrieval_latency_s': context_latency,
                        'end_to_end_latency_s': end_to_end_latency,
                        'num_history_turns': int(meta.get('history_turns_used', 0) or 0),
                        'num_images': int(meta.get('images_used', 0) or 0),
                        'num_retrieved_items': _retrieved_item_count(meta),
                        'memory_text_chars': len(ctx.text or ''),
                        'num_memory_blocks': len(ctx.blocks or []),
                        'x_tags': qa.x_tags,
                        'y_tags': qa.y_tags,
                        'clue_ids': qa.clue_ids,
                        'memory_metadata': meta,
                        'api_response': getattr(self.router, 'last_response_metadata', {}),
                    }
                    if skip_reason:
                        record.update(inference_status='skipped', score_eligible=False, skip_reason=skip_reason,
                                      api_response=({'request_attempted': False, 'user_authorized_skip': True,
                                                     'inline_image_count': image_limit['count'],
                                                     'inline_image_limit': image_limit['limit']}
                                                    if image_limit else
                                                    {'timeout': True, 'request_attempted': True, 'user_authorized_skip': True}))
                    all_records.append(record)
                    f.write(json.dumps(record, ensure_ascii=False) + '\n')
                    f.flush()
                    __import__('os').fsync(f.fileno())
                    completed = len(answer_latencies)
                    del record
                    del meta
                    del prediction
                    del ctx
                    release = getattr(self.router, 'release_after_request', None)
                    if callable(release):
                        release(completed)
        finally:
            self.method.close()
            release = getattr(self.router, 'release_after_request', None)
            if callable(release):
                release(max(1, len(answer_latencies)))

        total_prepare_s = sum(prepare_latencies)
        summary = {
            'task': self.task.name,
            'method': self.method.name,
            'stage': 'inference',
            'evaluation_status': 'not_run',
            'num_questions': len(qas),
            'resumed_from_questions': start_index,
            'new_questions_this_run': len(qas) - start_index,
            'mcq_only': self.mcq_only,
            'openqa_only': self.openqa_only,
            'num_memory_prepares': len(prepare_latencies),
            'total_memory_prepare_s': total_prepare_s,
            'amortized_memory_prepare_s_per_question': total_prepare_s / (len(qas) - start_index),
            'memory_prepare_stats_scope': 'resumed_segment' if resume else 'all_questions',
            'mean_context_latency_s': sum(context_latencies) / len(context_latencies) if context_latencies else None,
            'mean_answer_latency_s': sum(answer_latencies) / len(answer_latencies) if answer_latencies else None,
            'mean_end_to_end_latency_s': sum(end_to_end_latencies) / len(end_to_end_latencies) if end_to_end_latencies else None,
            'predictions_file': str(pred_path),
            'next_step': (
                f'python evaluate_mcq.py --predictions "{pred_path}"' if self.mcq_only
                else f'python evaluate_openqa.py --predictions "{pred_path}"' if self.openqa_only
                else 'Run evaluate_mcq.py or evaluate_openqa.py on the appropriate prediction subset.'
            ),
        }
        summary.update(_coverage(all_records))
        with (out_dir / 'inference_summary.json').open('w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        return summary
