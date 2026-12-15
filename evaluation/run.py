"""Run one model and memory method against the public RS-MemBench subset."""
import argparse
import importlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = json.loads((HERE / "models.json").read_text(encoding="utf-8"))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from public_data import load_public_task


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
    parser.add_argument("--domain", help="Restrict questions to one theme; keep its complete history")
    parser.add_argument("--modality", choices=["single", "dual"])
    parser.add_argument("--method-config", type=Path, help="Explicit JSON/YAML method config")
    parser.add_argument("--model-config", type=Path, help="Explicit JSON/YAML model config")
    parser.add_argument("--embedding-model", help="Embedding checkpoint name or local directory")
    parser.add_argument("--embedding-device", choices=["cpu", "cuda"])
    parser.add_argument("--cache-dir", type=Path, help="GeoMem cache shared across compatible runs")
    parser.add_argument("--max-api-calls", type=int, help="HTTP attempt limit, including memory writing")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.dataset = args.dataset.resolve()
    folder = HERE / "models" / args.model
    sys.path.insert(0, str(folder))
    task = load_public_task(args.dataset, args.mode, args.domain, args.modality)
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
    if "router" not in spec and args.weights is None:
        parser.error("Local models require --weights")
    config = load_config(args.model_config or folder / spec["model_config"])
    if {"api_key", "authorization", "headers"} & set(config):
        parser.error("Store credentials in environment variables, not model configs")
    methods = {p.stem: p for p in (folder / "methods").iterdir() if p.suffix in {".json", ".yaml", ".yml"}}
    if args.method_config is None and args.method not in methods:
        parser.error("Available methods: " + ", ".join(sorted(methods)))
    method_config = load_config(args.method_config or methods[args.method])
    if args.embedding_model:
        value = Path(args.embedding_model).expanduser()
        method_config["text_embedding_model"] = str(value.resolve()) if value.exists() else args.embedding_model
    if args.embedding_device:
        method_config["embedding_device"] = args.embedding_device
    if args.cache_dir:
        method_config["cache_dir"] = str(args.cache_dir.resolve())
    elif method_config.get("type") == "geomem":
        method_config["cache_dir"] = str((HERE.parent / "cache/geomem" / args.model).resolve())
    if args.max_api_calls is not None:
        if args.max_api_calls < 1:
            parser.error("--max-api-calls must be positive")
        config["max_api_calls"] = args.max_api_calls
    method_name = method_config.get("name", args.method)
    output = (args.output or Path("runs") / args.model / method_name / args.mode).resolve()
    if output.exists() and any(output.iterdir()) and not args.resume:
        parser.error(f"Choose a fresh output directory: {output}")
    if "router" in spec:
        base_url = os.environ.get("RS_API_BASE_URL", config.get("base_url", ""))
        if not base_url:
            parser.error("API models require RS_API_BASE_URL or a base_url in --model-config")
        config["base_url"] = base_url
        config["run_dir"] = str(output)
    else:
        config["model_path"] = str(args.weights.resolve())
    manifest = {"model": args.model, "mode": args.mode, "method": method_config,
                "domain": args.domain, "modality": args.modality,
                "qa_ids": [q.qa_id for q in task.qas], "dataset": str(args.dataset),
                "model_config": config}
    manifest_path = output / "run_config.json"
    if args.resume:
        if not manifest_path.is_file():
            parser.error("Cannot resume without run_config.json")
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            parser.error("Resume configuration does not match the original run")
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(output)
    if "router" in spec:
        cls = getattr(importlib.import_module("router." + spec["router"]), spec["class"])
        router = cls(config)
    else:
        from router.factory import build_router
        router = build_router(config)
    if method_config.get("type") == "geomem":
        sys.path.insert(0, str(HERE.parent))
        from geomem.method import GeoMemMethod
        method = GeoMemMethod(method_config)
    else:
        method = build_method(method_config)
    if not args.resume:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    runner = BenchmarkRunner(task, router, method)
    print(json.dumps(runner.run(str(output), resume=args.resume), indent=2))


if __name__ == "__main__":
    main()
