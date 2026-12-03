from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark.evaluator import evaluate_mcq_records


def _load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open('r', encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'Invalid JSONL at {path}:{line_no}: {exc}') from exc
            if not isinstance(obj, dict):
                raise ValueError(f'Expected JSON object at {path}:{line_no}')
            records.append(obj)
    if not records:
        raise RuntimeError(f'No prediction records found in {path}')
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description='Offline MCQ evaluator for Visual Memory predictions')
    parser.add_argument('--predictions', required=True, help='Path to inference predictions.jsonl')
    parser.add_argument('--output-dir', default=None, help='Default: same directory as predictions')
    parser.add_argument('--recall-k', type=int, nargs='+', default=[1, 3, 5], help='Recall@K cutoffs')
    args = parser.parse_args()

    pred_path = Path(args.predictions).resolve()
    if not pred_path.exists():
        raise FileNotFoundError(pred_path)
    all_records = _load_jsonl(pred_path)
    mcq_rows=[row for row in all_records if row.get('options')]
    skipped=[row for row in mcq_rows if row.get('inference_status')=='skipped']
    records = [row for row in mcq_rows if row.get('inference_status')!='skipped']
    if not records:
        raise ValueError('No MCQ records in predictions; open-ended rows require the OpenQA evaluator')

    metrics, scored = evaluate_mcq_records(records, recall_ks=tuple(args.recall_k))
    metrics['predictions_file'] = str(pred_path)
    metrics['input_rows'] = len(all_records)
    metrics['skipped_non_mcq_rows'] = len(all_records) - len(mcq_rows)
    metrics['authorized_skip_count']=len(skipped)
    metrics['authorized_skip_ids']=[row['qa_id'] for row in skipped]
    metrics['answer_coverage']=len(records)/len(mcq_rows)
    metrics['score_scope']='answered MCQ only; authorized skips excluded, coverage reported separately'

    out_dir = Path(args.output_dir).resolve() if args.output_dir else pred_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / 'mcq_metrics.json'
    scored_path = out_dir / 'mcq_scored_predictions.jsonl'
    metrics['scored_predictions_file'] = str(scored_path)

    with scored_path.open('w', encoding='utf-8') as f:
        for row in scored:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    with metrics_path.open('w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
