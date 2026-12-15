# GeoMem reproduction on the public RS-MemBench split

GeoMem is a training-free, place-anchored memory method for remote-sensing dialogue. This directory exposes the implementation independently of the benchmark baselines. It runs on the histories, QA files and images already checked into this repository. Model weights (or a vision-language API account) and a text embedding model are additional runtime dependencies; no private data, precomputed captions, original experiment cache or local drive layout is required.

## Implementation

- `method.py`: structured image records; four-quadrant descriptions; place/document routing; chronological discussion logs; question-part decomposition; original-image verification.
- `configs/default.json`: GeoMem v4 settings copied from the experiment source.
- `configs/geomem_v4_no_*.json`: the seven v4 ablations (structure, tiles, place index, state log, decomposition, image verification and document expansion).
- `configs/geomem_v4_1.json`: optional location-triggered image verification. This extension is explicit and is not the default.
- `run.py`: entry point reusing the existing model adapters and inference/scoring contracts under `evaluation/`.
- `source_manifest.json`: implementation provenance and the small integration changes.
- `tests/`: offline integration checks with a fake VLM and a fake text encoder. These checks establish wiring and data coverage, not model accuracy.

The canonical source was collected from the `qwen3vl_mem_benchmark_ready` experiment. The algorithm and prompts are retained. Import paths are adapted to the chosen backbone utilities. The visual-record cache excludes the output directory and HTTP call budget from its identity, while retaining the backbone and generation settings, allowing compatible MCQ/OpenQA runs to reuse records.

## Data and scope

The current public release has 210 question instances over 14 complete dialogue histories. Each instance supports MCQ and OpenQA. The loader reads `metadata/history_index.json`, `qa/<theme>/<single|dual>.json` and `histories/<theme>/<single|dual>.json`, resolving images relative to the dataset root. The older `data/qa.jsonl` export is supported as a fallback only when the indexed layout is absent. Do not count both layouts as different questions.

The public split supports rerunning inference and scoring on the released questions. It does not reproduce scores on the unreleased full question collection or a different experimental subset. Pretrained model revision, provider model ID, inference settings and judge settings also affect numerical results.

GeoMem receives dialogue text, chronology and referenced images. It generates visual descriptions using the answering backbone itself. The method does not receive the reference answer, evidence slots, clue annotations, granularity/reasoning tags or dataset captions. The benchmark loader checks annotations for consistency, and the evaluator uses them after inference.

Four-quadrant tiles are created in the runtime cache. The 14 agricultural closer-view crops under `images/derived/` are different: they are original dialogue inputs and are required to load the complete histories.

## Install and validate

Run all commands from the repository root. Python 3.10 or newer is required. Install a PyTorch/CUDA build and the dependencies for your selected backbone in its own environment, then install the GeoMem additions:

```sh
python -m pip install -r evaluation/models/qwen3vl/requirements-minicpm.txt
python -m pip install -r geomem/requirements.txt
python geomem/run.py --model qwen3vl --check-data
python -m unittest discover -s geomem/tests -v
```

For another backbone, use its corresponding dependency file in `evaluation/models/`. The data check does not load model weights, download embeddings or make API calls. The offline tests require only NumPy, Pillow and tqdm in addition to Python. They cover all released questions in both answer modes, every shared method configuration, required image hashes, prediction writing and resume behavior.

## Local VLM

```sh
python geomem/run.py --model qwen3vl --weights /path/to/checkpoint --mode mcq --limit 1 --output runs/geomem-qwen-mcq-smoke
python geomem/run.py --model qwen3vl --weights /path/to/checkpoint --mode mcq --output runs/geomem-qwen-mcq
python geomem/run.py --model qwen3vl --weights /path/to/checkpoint --mode openqa --output runs/geomem-qwen-openqa
```

Other registered local backbones are `minicpm`, `internvl35`, `ovis2`, `llava_onevision`, `idefics3` and `gemma3_4b`. Select the weights compatible with that adapter. To use a locally downloaded embedding checkpoint, add `--embedding-model /path/to/all-MiniLM-L6-v2`. The default is `sentence-transformers/all-MiniLM-L6-v2` on CPU. Use `--embedding-device cuda` if appropriate.

`--limit 1` limits answers, not the history: GeoMem still writes memory for that question's complete history. Each previously unseen image normally needs one structured-record call and four tile-description calls, with an additional retry for invalid JSON.

## API VLM

Registered API adapters are `qwen_api`, `kimi`, `minimax` and `gpt`. Check the selected adapter's `model.json`, including its model ID, API dialect and key environment variable. If necessary, make a credential-free copy and pass `--model-config /path/to/model.json`; the exact provider model must support images. The following PowerShell example uses the Qwen-compatible adapter:

```powershell
$env:RS_API_BASE_URL = "https://YOUR-PROVIDER/v1"
$env:DASHSCOPE_API_KEY = "YOUR-KEY"
python geomem/run.py --model qwen_api --mode mcq --limit 1 --max-api-calls 600 --output runs/geomem-api-smoke
python geomem/run.py --model qwen_api --mode mcq --output runs/geomem-api-mcq
python geomem/run.py --model qwen_api --mode openqa --output runs/geomem-api-openqa
```

The GeoMem entry point defaults to a ceiling of 6,000 HTTP attempts, including memory construction and retries. Set a smaller explicit `--max-api-calls` for a smoke run. This is an attempt ceiling, not an estimated token or monetary cost. No paid requests were made while validating this release.

## Selection, caching and resume

Use `--domain agriculture --modality single` to select questions while preserving the complete corresponding history. Caches default to `cache/geomem/<model>/`. Use the same explicit `--cache-dir` for compatible runs when desired; image content, prompts and backbone settings are included in each record key. Do not mix different model implementations behind an unchanged model ID.

Results go to separate output folders. `predictions.jsonl` contains unscored model responses; `run_config.json` records the question selection and resolved configurations without credentials. To resume, repeat the same command with `--resume`. The configuration must match and completed predictions must form a valid prefix. An interrupted API request may have incurred cost even if no complete prediction was written; API adapters maintain their own request ledger.

## Ablations

Choose a shared config explicitly, for example:

```sh
python geomem/run.py --model qwen3vl --weights /path/to/checkpoint --method-config geomem/configs/geomem_v4_no_state.json --mode mcq --output runs/geomem-no-state-mcq
```

Use a new output folder for each variant. Structure/tile ablations have different write-time caches; read-time ablations can reuse compatible image records.

## Scoring

Use the existing evaluators and their original protocols. For example:

```sh
python evaluation/models/qwen3vl/evaluate_mcq.py --predictions runs/geomem-qwen-mcq/predictions.jsonl
python evaluation/models/qwen3vl/evaluate_openqa_elements.py --predictions runs/geomem-qwen-openqa/predictions.jsonl --judge-config evaluation/models/qwen3vl/config/evaluation/openqa_judge_v2_elements_20261024.yaml --dry-run
```

For live OpenQA scoring, install the judge dependencies (including the OpenAI Python client), inspect the judge configuration and set the named environment variable before removing `--dry-run`. A judge API is a separate runtime service and may incur charges. Use the same judge protocol when comparing methods.
