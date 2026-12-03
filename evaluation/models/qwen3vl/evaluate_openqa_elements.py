"""Five-level API judge; overwrites scores on completion, reuses local metrics, never loads a VLM."""
import argparse
import hashlib
import json
import os
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from openqa_elements import validate_requirements
from judge_retry_policy_20261105 import describe_error, retry_delay

VERSION = 'rs_openqa_five_level_v2_elements_20261024'
ROOT = Path(__file__).resolve().parent

def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

def read_rows(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]

def validate(obj):
    if 'score' not in obj or type(obj.get('needs_review')) is not bool:
        raise ValueError('score and boolean needs_review required')
    score = obj['score']
    if score is not None and (type(score) not in (int, float) or score not in (0, .25, .5, .75, 1)):
        raise ValueError('Invalid five-level score; no rounding is allowed')
    if score is None and not obj['needs_review']:
        raise ValueError('Null score requires review')
    for key in ('reason', 'review_reason'):
        if not isinstance(obj.get(key), str):
            raise ValueError(key + ' must be a string')
    if obj['needs_review'] and not obj['review_reason'].strip():
        raise ValueError('Review requires explanation')
    if not isinstance(obj.get('requirements'), list) or not obj['requirements']:
        raise ValueError('Nonempty requirements required')
    validate_requirements(obj['requirements'])
    for item in obj['requirements']:
        if item.get('status') == 'wrong_attribute':
            item['status'] = 'contradicted'
        if item.get('status') not in ('matched', 'partial', 'missing', 'contradicted', 'unverifiable'):
            raise ValueError('Invalid requirement status')
        if not all(isinstance(item.get(k), str) and item[k].strip() for k in ('fact', 'assessment')):
            raise ValueError('Requirement fact and assessment required')
    if not isinstance(obj.get('error_types'), list) or not all(isinstance(x, str) for x in obj['error_types']):
        raise ValueError('error_types must be a string list')
    return obj

def summarize(rows):
    scores = [r['llm_judge_score'] for r in rows if r['llm_judge_score'] is not None]
    n = len(rows)
    return dict(num_questions=n, num_scored=len(scores), num_unresolved=n-len(scores),
                review_count=sum(r['llm_judge_needs_review'] for r in rows),
                mean_score=sum(scores)/len(scores) if scores else None,
                mean_score_scope='resolved_only; use bounds until unresolved cases are adjudicated',
                coverage=len(scores)/n if n else None,
                full_set_lower_bound=sum(scores)/n if n else None,
                full_set_upper_bound=(sum(scores)+n-len(scores))/n if n else None,
                strict_correct_rate_resolved=sum(v == 1 for v in scores)/len(scores) if scores else None,
                score_counts=dict(Counter(str(v) for v in scores)))

def main():
    import yaml
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--judge-config', default='config/evaluation/openqa_judge_v2_elements_20261024.yaml')
    parser.add_argument('--output-dir')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    pred = Path(args.predictions).resolve()
    rows = read_rows(pred)
    assert rows and all(not r.get('options') and str(r.get('ground_truth', '')).strip() for r in rows), 'Requires Open QA with references'
    ids = [r.get('qa_id', r.get('id')) for r in rows]
    assert all(ids) and len(ids) == len(set(ids)), 'Missing or duplicate IDs'
    cfg = yaml.safe_load(Path(args.judge_config).read_text(encoding='utf-8'))
    assert cfg['scoring_mode'] == 'five_level' and cfg['prompt_version'] == VERSION
    prompt = (ROOT / cfg['prompt_file']).read_text(encoding='utf-8')
    # Keep trusted instructions in system; put all variable fields in user data.
    start, end = prompt.index('INPUTS\n'), prompt.index('The evidence packet may be empty.')
    system = prompt[:start] + prompt[end:]
    protocol = dict(version=VERSION, model=cfg['model'], base_url=cfg.get('base_url'),
                    prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                    temperature=cfg.get('temperature', 0), max_tokens=cfg.get('max_tokens', 2048), evidence_mode='reference_only')
    assert not any(r.get('evidence_packet') for r in rows), 'Evidence mode requires a separately validated shared packet; not silently ignored'
    namespace = digest(protocol)[:12]
    out = Path(args.output_dir).resolve() if args.output_dir else pred.parent / 'judge_v2_elements_20261024'
    local_path = pred.parent / 'openqa_scored_predictions.jsonl'
    local = {r.get('qa_id', r.get('id')): r for r in read_rows(local_path)} if local_path.exists() else {}
    local_keys = ['rouge_l_precision','rouge_l_recall','rouge_l_f1','meteor','bertscore_precision','bertscore_recall','bertscore_f1']
    for row in rows:
        prior = local.get(row.get('qa_id', row.get('id')), {})
        if prior:
            assert all(prior.get(k) == row.get(k) for k in ('question','ground_truth','prediction')), 'Local metric source mismatch'
            row.update({k: prior[k] for k in local_keys if k in prior})
    manifest = dict(protocol=protocol, predictions_sha256=hashlib.sha256(pred.read_bytes()).hexdigest())
    if args.dry_run:
        print(json.dumps(dict(status='dry_run_ok', num_questions=len(rows), output_dir=str(out), protocol=protocol, api_calls=0), indent=2))
        return
    out.mkdir(parents=True, exist_ok=True)
    for existing in out.glob('judge_manifest_*.json'):
        if json.loads(existing.read_text(encoding='utf-8')) != manifest:
            raise ValueError('Output directory contains different inputs/protocol; choose a new directory')
    manifest_path = out / ('judge_manifest_'+namespace+'_'+manifest['predictions_sha256'][:12]+'.json')
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text()) == manifest, 'Output belongs to different predictions/protocol'
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    from openai import OpenAI
    api_key = os.environ.get(cfg.get('api_key_env','OPENQA_JUDGE_API_KEY'), '').strip()
    if not api_key:
        raise RuntimeError('Judge API key environment variable is not set')
    client = OpenAI(api_key=api_key, base_url=cfg.get('base_url'), max_retries=0, timeout=120)
    cache_path = out / ('openqa_judge_cache_' + namespace + '.jsonl')
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding='utf-8').splitlines():
            try:
                entry = json.loads(line); validate(entry['result']); cache[entry['cache_key']] = entry['result']
            except (ValueError, KeyError, TypeError):
                continue
    results = []
    for index, row in enumerate(rows):
        data = dict(question=row['question'], reference_answer=row['ground_truth'], prediction=row['prediction'], evidence_packet=None)
        key = digest(dict(protocol=protocol, data=data))
        result = cache.get(key)
        if result is None:
            for attempt in range(1, 9):
                raw = None
                audit = dict(cache_key=key, qa_id=row.get('qa_id',row.get('id')), attempt=attempt, timestamp=datetime.now(timezone.utc).isoformat())
                try:
                    completion = client.chat.completions.create(model=cfg['model'], messages=[dict(role='system',content=system),dict(role='user',content=json.dumps(data,ensure_ascii=False))], temperature=protocol['temperature'], max_tokens=protocol['max_tokens'])
                    raw = completion.choices[0].message.content or ''
                    audit.update(raw_response=raw, response_id=completion.id, model=completion.model, finish_reason=completion.choices[0].finish_reason)
                    if completion.choices[0].finish_reason == 'length':
                        raise ValueError('Truncated judge response')
                    result = validate(json.loads(raw))
                    audit['result'] = result
                except Exception as exc:
                    audit['error_type'] = type(exc).__name__
                    info = describe_error(exc, api_key)
                    audit.update(info)
                    print(f'Judge request failed: {audit["error_type"]}, HTTP={info["http_status"]}, code={info["api_error_code"]}: {info["error_message"]}', flush=True)
                    with (out/'judge_attempts.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(audit,ensure_ascii=False)+'\n')
                    if info['terminal'] or (info['transient'] and attempt == 8):
                        print('JUDGE_SERVICE_BLOCKED: stop batch; cached progress preserved.', flush=True)
                        raise SystemExit(75)
                    if not info['transient'] and attempt >= 3:
                        raise RuntimeError(f'Judge validation failed for {audit["qa_id"]}; cached progress preserved') from None
                    delay = retry_delay(info, attempt) if info['transient'] else attempt*2
                    print(f'Retrying in {delay:.0f} seconds; attempt {attempt}/8', flush=True)
                    time.sleep(delay)
                else:
                    with (out/'judge_attempts.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(audit,ensure_ascii=False)+'\n')
                    with cache_path.open('a',encoding='utf-8') as f: f.write(json.dumps(dict(cache_key=key,result=result),ensure_ascii=False)+'\n')
                    cache[key] = result
                    break
        r = {k:v for k,v in row.items() if not k.startswith('llm_judge_')}
        r.update(llm_judge_score=result['score'], llm_judge_reason=result['reason'], llm_judge_needs_review=result['needs_review'], llm_judge_details=result, llm_judge_protocol=VERSION, llm_judge_protocol_sha256=digest(protocol), llm_judge_input_sha256=digest(data), llm_judge_run_predictions_sha256=manifest['predictions_sha256'])
        results.append(r)
        print(f'Judge v2 {index+1}/{len(rows)}', flush=True)
    metrics = dict(eval_mode='open_qa', primary_metric='llm_judge_score', num_questions=len(results), llm_as_a_judge={**protocol, **summarize(results)}, per_category={}, per_xy={})
    for tag in ['X1','X2','X3','X4','Y1','Y2','Y3']:
        group = [r for r in results if tag in r.get('x_tags',[])+r.get('y_tags',[])]
        if group: metrics['per_category'][tag] = summarize(group)
    for x in ['X1','X2','X3','X4']:
        for y in ['Y1','Y2','Y3']:
            group = [r for r in results if x in r.get('x_tags',[]) and y in r.get('y_tags',[])]
            if group: metrics['per_xy'][x+'_'+y] = summarize(group)
    cells = list(metrics['per_xy'].values())
    metrics['xy_macro_mean'] = sum(c['mean_score'] for c in cells)/len(cells) if cells and all(c['num_unresolved']==0 for c in cells) else None
    for name, content in [('openqa_metrics.json',json.dumps(metrics,indent=2)), ('openqa_scored_predictions.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in results))]:
        tmp = out/(name+'.tmp'); tmp.write_text(content,encoding='utf-8'); tmp.replace(out/name)
    print(json.dumps(metrics['llm_as_a_judge'],indent=2))

if __name__ == '__main__':
    main()
