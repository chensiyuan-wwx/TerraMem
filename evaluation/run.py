"""Run one model and memory method against the public RS-MemBench subset."""
import argparse
import importlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = json.loads((HERE / "models.json").read_text(encoding="utf-8"))


def load_public_task(root, mode):
    from benchmark.dataset import QAItem, TaskData, _load_memeye_style

    histories = {}
    all_turns = []
    items = []
    source = root / "data" / "qa.jsonl"
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["history_path"]
            if key not in histories:
                path = root / key
                doc = json.loads(path.read_text(encoding="utf-8"))
                turns = _load_memeye_style(doc, root, row["history_id"], str(path)).history
                histories[key] = turns
                all_turns.extend(turns)
            turns = histories[key]
            if not set(row["clue_rounds"]).issubset({t.turn_id for t in turns}):
                raise ValueError(f"History mismatch for {row['qa_id']}")
            mcq = mode == "mcq"
            items.append(QAItem(
                qa_id=row["qa_id"] if mcq else row["qa_id"] + "::openqa",
                question=row["mcq_question" if mcq else "open_question"],
                answer=row["correct_option" if mcq else "ground_truth"],
                options=row["options"] if mcq else None, clue_ids=row["clue_rounds"],
                x_tags=[row["target_X"]], y_tags=[row["target_Y"]], history=turns,
                raw=row, metadata={"group": row["modality"], "document_key": row["domain"],
                                   "source_qa_id": row["qa_id"], "question_type": "mcq" if mcq else "open"},
            ))
    images = {image for t in all_turns for image in t.images}
    for image in images:
        if not Path(image).is_file():
            raise FileNotFoundError(image)
    print(f"{len(items)} {mode} items, {len(histories)} histories, {len(images)} images")
    return TaskData("RS-MemBench", all_turns, items, str(source))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--mode", choices=["mcq", "openqa"], default="mcq")
    parser.add_argument("--method", default="full_context_multimodal")
    parser.add_argument("--dataset", type=Path, default=HERE.parent)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--check-data", action="store_true")
    args = parser.parse_args()
    folder = HERE / "models" / args.model
    sys.path.insert(0, str(folder))
    task = load_public_task(args.dataset.resolve(), args.mode)
    if args.check_data:
        return
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        task.qas = task.qas[:args.limit]
    from benchmark.config_utils import load_config
    from benchmark.methods import build_method
    from benchmark.runner import BenchmarkRunner

    spec = MODELS[args.model]
    config = load_config(folder / spec["model_config"])
    methods = {p.stem: p for p in (folder / "methods").iterdir()}
    if args.method not in methods:
        parser.error("Available methods: " + ", ".join(sorted(methods)))
    method_config = load_config(methods[args.method])
    output = (args.output or Path("runs") / args.model / args.method / args.mode).resolve()
    if output.exists() and any(output.iterdir()):
        parser.error(f"Choose a fresh output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    weights_path = str(args.weights.resolve()) if args.weights else None
    os.chdir(output)
    if "router" in spec:
        config["base_url"] = os.environ["RS_API_BASE_URL"]
        config["run_dir"] = str(output)
        cls = getattr(importlib.import_module("router." + spec["router"]), spec["class"])
        router = cls(config)
    else:
        if args.weights is None:
            parser.error("Local models require --weights")
        config["model_path"] = weights_path
        from router.factory import build_router
        router = build_router(config)
    runner = BenchmarkRunner(task, router, build_method(method_config))
    print(json.dumps(runner.run(str(output)), indent=2))


if __name__ == "__main__":
    main()
