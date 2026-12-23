<div align="center">

# TerraMem

**Benchmarking Cross-Session Multimodal Memory for Remote-Sensing Agents**

[Dataset](#dataset) · [Quick start](#quick-start) · [Run GeoMem](#run-geomem) · [Evaluate memory methods](#evaluate-memory-methods)

</div>

---

## Overview

Remote-sensing analysts revisit the same locations over weeks or months. A provisional reading made from SAR imagery
may be confirmed, narrowed or replaced once a cloud-free optical image arrives. An agent that supports this work must
remember what it saw at each place, in which sensor, and which interpretation currently holds, even when the image is
no longer in its context.

Existing remote-sensing benchmarks supply the imagery with each question, and general multimodal memory benchmarks
use everyday photos. **TerraMem** evaluates the missing setting: answering questions about remote-sensing evidence
seen in **earlier dialogue sessions**, with **no new imagery at question time**. It targets three difficulties:

- **Look-alike places.** Different locations of the same land-cover class can look almost identical.
- **Cross-sensor appearance.** The same ground looks very different in Sentinel-1 SAR and Sentinel-2 optical imagery.
- **Evolving interpretations.** Earlier readings are revised as new evidence arrives, so the current one must be told
  apart from superseded ones.

We also provide **GeoMem**, a training-free memory framework that keeps visual records, dialogue turns and revision
logs under shared place identifiers.

## Highlights

- **14 multi-session histories** over **7 themes**: agriculture, forest, grassland, shrubland, urban, wetland and flood.
- **Single-sensor and dual-sensor settings** built from **co-located Sentinel-1 SAR and Sentinel-2 optical** imagery.
- Every question has a **multiple-choice (MCQ)** and an **open-ended (OpenQA)** form, plus **gold clue turns** for
  evaluating retrieval.
- **Two evaluation axes**: visual granularity (X1–X4) and memory reasoning complexity (Y1–Y3).
- **Long-range recall**: in the full benchmark, 73.5% of questions span two or more sessions, and 70% are asked at
  least 10 sessions after their last clue.
- **Human-validated**: five annotators with optical and SAR interpretation experience reach 88.5% MCQ accuracy;
  OpenQA agreement is Fleiss' κ = 0.75.

## Dataset

### This release

This repository contains a **public release of 210 questions** over all **14 complete histories** and the images they
reference. Each question has both an MCQ and an OpenQA form. The full benchmark has 1,034 questions; the statistics
below describe the full benchmark, and scores on this release cover the released questions only.

This is a partial data release. The complete dataset will be made publicly available after the paper is accepted.

### Full benchmark statistics

| Item | Value |
|---|---|
| Histories (7 themes × 2 sensor settings) | 14 |
| Sessions / turns | 853 / 1,418 |
| Follow-up sessions without a new image | 201 (23.6%) |
| Distinct images / source locations | 633 / 327 |
| Questions (each with MCQ + OpenQA) | 1,034 |
| Single-sensor / dual-sensor questions | 560 / 474 |
| Gold clue turns per question (mean) | 2.4 |
| Clue span, Y2 / Y3 (sessions, mean) | 19.1 / 29.5 |
| Sessions after the last clue (mean) | 23.6 |

### Question levels

| Level | What the question requires |
|---|---|
| **X1** | Whole-scene appearance or dominant cover |
| **X2** | Regional layout and spatial relationships |
| **X3** | A specific object or instance |
| **X4** | Fine details, boundaries or local features |
| **Y1** | Retrieve one sufficient memory |
| **Y2** | Combine two or more memories from different sessions, sites or sensors |
| **Y3** | Resolve a revised interpretation using earlier and later records |

### Imagery

- **Land-cover themes**: Sentinel-2 patches from BigEarthNet v1, each paired with the first intersecting Sentinel-1
  GRD acquisition (IW, VV/VH) within ±30 days. Both views are 256 × 256 PNGs. SAR maps VV linearly over [−25, 0] dB;
  optical uses B4/B3/B2 with a fixed linear stretch over [0, 3000].
- **Flood**: hand-labeled Sen1Floods11 pairs at 512 × 512, with per-channel 2–98% percentile stretching.

Each location has a stable, neutral place name (e.g. *Grove Block*, *Aster Vale*) that is unique across the benchmark
and does not reveal its class or content. It works like an area-of-interest code or parcel number.

### Repository structure

```
TerraMem/
├── histories/<theme>/<single|dual>.json   # 14 complete multi-session dialogue histories
├── qa/<theme>/<single|dual>.json          # questions: MCQ + OpenQA forms, answers, X/Y levels, clue rounds
├── images/                                # Sentinel-1 / Sentinel-2 PNGs referenced by the histories
├── annotations/                           # image captions (not used by GeoMem)
├── metadata/                              # history index, image manifest, selection and validation records
├── geomem/                                # GeoMem implementation, configs, ablations and entry point
├── evaluation/                            # backbone adapters, memory methods and MCQ / OpenQA scoring
└── README.md
```

A question entry looks like this (abridged):

```json
{
  "question_id": "AG2_Q015",
  "target_X": "X2",
  "target_Y": "Y1",
  "mcq_question": "Where do the thin pale lines meet within the Aster Block RGB parcel layout?",
  "open_question": "Where do the thin pale lines meet within the Aster Block RGB parcel layout?",
  "options": {"A": "Near the upper right.", "B": "Near the lower middle.", "C": "Near the upper left.", "D": "Near the middle of the left edge."},
  "correct_option": "B",
  "ground_truth": "Near the lower middle.",
  "clue_rounds": ["AG_S1:R1"]
}
```

## Evaluation protocol

1. The agent reads all sessions of a history in chronological order and builds its memory.
2. Questions are asked only after the last session. No new images are given; reference answers, clue rounds and X/Y
   tags are hidden from the method.
3. MCQ and OpenQA forms are run and scored separately.

| Metric | Definition |
|---|---|
| **MCQ accuracy** | Percentage of questions for which the selected option is correct. |
| **OpenQA score** | An LLM judge splits the reference answer into required elements and scores each response 0, 0.25, 0.5, 0.75 or 1. Reported as the mean × 100. |

## Quick start

Run all commands from the repository root with Python 3.10 or newer. Use a separate environment per backbone with a
matching PyTorch/CUDA build.

Check the data (no model weights or API key needed):

```sh
python geomem/run.py --model qwen3vl --check-data
python evaluation/run.py --model qwen3vl --check-data
```

Run the offline tests (fake VLM and encoder; checks wiring and data coverage, not accuracy):

```sh
python -m unittest discover -s geomem/tests -v
```

## Run GeoMem

### Local backbone

```sh
python -m pip install -r evaluation/models/qwen3vl/requirements-minicpm.txt     # backbone runtime (transformers, torchvision, ...)
python -m pip install -r evaluation/models/qwen3vl/requirements-evaluation.txt  # scoring (openai, pyyaml, ...)
python -m pip install -r geomem/requirements.txt

# smoke test on one question (memory is still built from the complete history)
python geomem/run.py --model qwen3vl --weights /path/to/Qwen3-VL-8B --mode mcq --limit 1 --output runs/geomem-qwen-smoke

# full public release
python geomem/run.py --model qwen3vl --weights /path/to/Qwen3-VL-8B --mode mcq    --output runs/geomem-qwen-mcq
python geomem/run.py --model qwen3vl --weights /path/to/Qwen3-VL-8B --mode openqa --output runs/geomem-qwen-openqa
```

Supported local backbones: `qwen3vl`, `minicpm`, `internvl35`, `ovis2`, `llava_onevision`, `idefics3`, `gemma3_4b`.
Install the dependency file of the chosen backbone from `evaluation/models/<model>/`.

Useful options:

| Option | Purpose |
|---|---|
| `--embedding-model PATH` | Local copy of `all-MiniLM-L6-v2` (default: downloaded on first use) |
| `--embedding-device cuda` | Run the sentence encoder on GPU (default: CPU) |
| `--domain agriculture --modality single` | Run one theme and sensor setting; the complete history is still used |
| `--cache-dir DIR` | Share visual records across compatible runs (MCQ and OpenQA can reuse them) |
| `--resume` | Continue an interrupted run with the same command and output folder |

### API backbone

Registered API adapters: `qwen_api`, `kimi`, `minimax`, `gpt`. Check the model ID and the key variable in
`evaluation/models/<model>/model.json` first.

```powershell
$env:RS_API_BASE_URL = "https://YOUR-PROVIDER/v1"
$env:DASHSCOPE_API_KEY = "YOUR-KEY"
python geomem/run.py --model qwen_api --mode mcq --limit 1 --max-api-calls 600 --output runs/geomem-api-smoke
python geomem/run.py --model qwen_api --mode mcq    --output runs/geomem-api-mcq
python geomem/run.py --model qwen_api --mode openqa --output runs/geomem-api-openqa
```

`--max-api-calls` caps HTTP attempts, including memory construction (default 6,000).

### Ablations

Each ablation turns off one component. Use a new output folder for each variant:

```sh
python geomem/run.py --model qwen3vl --weights /path/to/Qwen3-VL-8B \
    --method-config geomem/configs/geomem_v4_no_state.json --mode mcq --output runs/geomem-no-state-mcq
```

| Config | Component removed |
|---|---|
| `geomem_v4_no_index.json` | Place gate (falls back to hybrid retrieval) |
| `geomem_v4_no_state.json` | Revision log |
| `geomem_v4_no_struct.json` | Structured visual records |
| `geomem_v4_no_tiles.json` | Quarter descriptions |
| `geomem_v4_no_decompose.json` | Question-part routing |
| `geomem_v4_no_verify.json` | Original-image re-look |
| `geomem_v4_no_docs.json` | Archive-document expansion |

## Evaluate memory methods

The same runner evaluates the general-purpose memory methods. Pass the file name (without extension) from
`evaluation/models/<model>/methods/` to `--method`, e.g. `full_context_text`, `full_context_multimodal`,
`semantic_rag_text`, `semantic_rag_multimodal`, `hybrid_rag`, `mem0`, `dualmem` or `mma_inspired`.

```sh
python -m pip install -r evaluation/models/minicpm/requirements-minicpm.txt
python evaluation/run.py --model minicpm --weights /path/to/MiniCPM-V-4.6 --method hybrid_rag --mode mcq    --output runs/minicpm-hybrid-mcq
python evaluation/run.py --model minicpm --weights /path/to/MiniCPM-V-4.6 --method hybrid_rag --mode openqa --output runs/minicpm-hybrid-openqa
```

API backbones work the same way without `--weights`:

```sh
python evaluation/run.py --model kimi --method full_context_multimodal --mode openqa --output runs/kimi-fcv-openqa
```

## Scoring

MCQ accuracy:

```sh
python evaluation/models/qwen3vl/evaluate_mcq.py --predictions runs/geomem-qwen-mcq/predictions.jsonl
```

OpenQA score with the element-based LLM judge. Check the judge model, endpoint and key variable in the YAML first.
`--dry-run` validates the inputs without calling the judge; remove it to score:

```sh
python evaluation/models/qwen3vl/evaluate_openqa_elements.py \
    --predictions runs/geomem-qwen-openqa/predictions.jsonl \
    --judge-config evaluation/models/qwen3vl/config/evaluation/openqa_judge_v2_elements_20261024.yaml \
    --dry-run
```

Each output folder contains `predictions.jsonl` (unscored responses) and `run_config.json` (question selection and
resolved settings, without credentials). Use the same judge configuration when comparing methods.

## License

- **Code** (`geomem/` and `evaluation/`): [MIT License](LICENSE).
- **Data** (dialogue histories, questions and annotations in `histories/`, `qa/`, `annotations/` and `metadata/`):
  [CC BY 4.0](LICENSE-DATA). Please cite TerraMem when you use them.
- **Imagery** (`images/`) is derived from [BigEarthNet](https://bigearth.net/) and
  [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11). It remains subject to the licenses of these source
  datasets, and Sentinel data is provided under the Copernicus open-access terms.

## Citation

```bibtex
@article{terramem2026,
  title   = {TerraMem: Benchmarking Cross-Session Multimodal Memory for Remote-Sensing Agents},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026},
  note    = {Under review}
}
```
