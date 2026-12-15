# RS-MemBench

**RS-MemBench: Evaluating and Enhancing Cross-Session Multimodal Memory in Remote-Sensing Dialogue**

## Overview

RS-MemBench is a benchmark for evaluating cross-session multimodal memory in remote-sensing dialogue. It contains 14 multi-session dialogue histories and 1,034 questions spanning seven remote-sensing themes, four visual granularity levels, and three memory reasoning levels.

We also introduce GeoMem, a training-free memory framework that organizes historical visual evidence, dialogue history, and evolving interpretations around shared place identifiers.

## Dataset

The RS-MemBench dataset is hosted on Hugging Face:

[Download RS-MemBench](https://huggingface.co/datasets/RS-MemBench/RS-MemBench)

## Code

- [GeoMem implementation and reproduction guide](geomem/README.md): core method, default settings, seven ablations, and MCQ/OpenQA commands using the checked-in public split.
- [Benchmark evaluation](evaluation/README.md): backbone adapters, baseline methods and scoring scripts.

Quick data check (no model weights or API key required):

```sh
python geomem/run.py --model qwen3vl --check-data
```

The checked-in public split contains 210 question instances and the complete histories/images needed for them. The 1,034-question figure above describes the full benchmark, not the number of questions in this release.

## Anonymous Review

This repository is anonymized for peer review.
