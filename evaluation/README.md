# RS-MemBench evaluation

Run the commands below from the repository root. The public release contains 210 questions, each with a multiple-choice and an open-ended formulation. Each question uses the full dialogue history for its domain and modality. A score on this release covers the selected questions only.

## Models and methods

The local model directories are `minicpm`, `qwen3vl`, `internvl35`, `ovis2`, `llava_onevision`, `idefics3` and `gemma3_4b`. The API directories are `kimi`, `minimax`, `qwen_api` and `gpt`. Each directory contains the corresponding benchmark runner, model adapter, model configuration, method configurations and MCQ evaluator. The registry in `models.json` identifies the original experiment directory for each model.

For the shared GeoMem implementation, default configuration and ablations, see [the GeoMem guide](../geomem/README.md). The runner loads the checked-in indexed `qa/` and `histories/` layout; a legacy `data/qa.jsonl` export is accepted only when the index is absent.

Use the filename stem in a model's `methods/` directory as the value of `--method`. The available methods and GeoMem variants depend on the backbone. The default is `full_context_multimodal`.

## Check the data

```sh
python evaluation/run.py --model minicpm --check-data
```

This checks that each clue round belongs to the question's history and resolves all referenced image files. Use `--dataset PATH` for another checkout of the public release.

## Run a local model

Install the selected model's dependencies in a separate Python environment with a compatible PyTorch/CUDA build. For example, with MiniCPM weights available locally:

```sh
python -m pip install -r evaluation/models/minicpm/requirements-minicpm.txt
python evaluation/run.py --model minicpm --weights /path/to/checkpoint --method full_context_multimodal --mode mcq --limit 1 --output runs/minicpm-smoke
python evaluation/models/minicpm/evaluate_mcq.py --predictions runs/minicpm-smoke/predictions.jsonl
```

Omit `--limit` to run the full subset and choose a fresh output directory for each run. Some retrieval methods also require an embedding checkpoint or an optional memory backend. See the selected model's requirements and method configuration.

## Run an API model

Set `RS_API_BASE_URL` to the HTTPS base URL for a compatible provider. Supply the credential through the environment variable named by `api_key_env` in the selected model's `model.json`. Check the model ID, API dialect and call budget in that file before starting.

```sh
python evaluation/run.py --model kimi --method full_context_multimodal --mode openqa --limit 1 --output runs/kimi-open-smoke
```

## Score open answers

The element-based OpenQA evaluator consumes the runner's prediction JSONL. Install its Python dependencies (including PyYAML and the OpenAI client), check the judge model and endpoint in its YAML, and set the judge key named there for live scoring. To validate a prediction file and judge prompt offline:

```sh
python evaluation/models/minicpm/evaluate_openqa_elements.py --predictions runs/kimi-open-smoke/predictions.jsonl --judge-config evaluation/models/minicpm/config/evaluation/openqa_judge_v2_elements_20261024.yaml --dry-run
```

Remove `--dry-run` to request judge scores. The judge protocol and output directory are recorded by the evaluator.
