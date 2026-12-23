"""Offline contract tests. Fake outputs validate plumbing, never accuracy."""
import copy
import contextlib
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT / "evaluation/models/qwen3vl"))
from public_data import load_public_task, public_rows
from benchmark_method_input import method_query
from geomem import method as core
from benchmark.dataset import TaskData
from benchmark.runner import BenchmarkRunner


@contextlib.contextmanager
def restore_working_directory():
    original = Path.cwd()
    try:
        yield
    finally:
        os.chdir(original)


class FakeEncoder:
    def __init__(self, *args, **kwargs):
        pass

    def encode(self, texts):
        single = isinstance(texts, str)
        vectors = []
        for text in [texts] if single else texts:
            vec = np.frombuffer(hashlib.sha256(text.encode()).digest(), dtype=np.uint8).astype(np.float32) + 1
            vectors.append(vec / np.linalg.norm(vec))
        out = np.array(vectors)
        return out[0] if single else out


class FakeRouter:
    config = {"model": "offline-test-only"}

    def __init__(self):
        self.calls = 0

    def generate_auxiliary(self, text, image_paths, **kwargs):
        self.calls += 1
        for path in image_paths:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        if "JSON" in text:
            return json.dumps({"look": "optical", "scene": "Light and dark patches.",
                               "layout": {"center": "a pale region"}, "objects": [], "details": []})
        return "A pale irregular patch borders a darker region."

    def generate(self, question, memory_text, image_paths, options, memory_blocks):
        assert memory_text and all(Path(p).is_file() for p in image_paths)
        return "A" if options else "A pale region is near the center."


class PublicReleaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = load_public_task(ROOT, "mcq")
        cls.config = json.loads((ROOT / "geomem/configs/default.json").read_text())

    def test_assets_match_manifest(self):
        entries = json.loads((ROOT / "metadata/image_manifest.json").read_text())
        for entry in entries:
            with self.subTest(path=entry["path"]):
                data = (ROOT / entry["path"]).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), entry["sha256"])

    def test_public_split_and_openqa(self):
        rows = list(public_rows(ROOT))
        other = load_public_task(ROOT, "openqa")
        self.assertEqual(len(rows), 210)
        self.assertEqual(len(self.task.qas), len(other.qas))
        self.assertEqual(len({id(q.history) for q in self.task.qas}), 14)
        self.assertTrue(all(q.options is None and q.qa_id.endswith("::openqa") for q in other.qas))
        self.assertTrue(all("image_caption" not in t.raw for t in self.task.history))
        subset = load_public_task(ROOT, "mcq", "agriculture", "single")
        self.assertEqual(len(subset.qas), 15)
        self.assertEqual(len(subset.history), len(self.task.qas[0].history))

    def test_method_query_hides_gold_metadata(self):
        qa = self.task.qas[0]
        regular = method_query(qa, "geomem_v4")
        self.assertEqual(regular.question, qa.question)
        self.assertEqual(regular.options, qa.options)
        self.assertEqual(regular.clue_ids, ())
        for field in ("answer", "correct_option", "raw", "x_tags", "y_tags", "metadata"):
            self.assertFalse(hasattr(regular, field), field)
        oracle = method_query(qa, "oracle_clues")
        self.assertEqual(oracle.clue_ids, tuple(qa.clue_ids))

    def test_all_questions_without_annotation_access(self):
        other = load_public_task(ROOT, "openqa")
        with tempfile.TemporaryDirectory() as tmp, patch.object(core, "TextEncoder", FakeEncoder):
            router = FakeRouter()
            method = core.GeoMemMethod({**self.config, "cache_dir": tmp})
            active = None
            for qa in self.task.qas + other.qas:
                if qa.history is not active:
                    method.prepare(qa.history, router)
                    active = qa.history
                # Method cannot access answers, clue IDs, X/Y tags or raw QA metadata.
                visible = SimpleNamespace(question=qa.question, options=qa.options)
                context = method.build_context(qa.history, visible, router)
                self.assertTrue(context.text, qa.qa_id)
                self.assertTrue(set(context.metadata["retrieved_turn_ids"]).issubset({t.turn_id for t in qa.history}))
                self.assertTrue(all(Path(p).is_file() for p in context.images))
            calls = router.calls
            method.prepare(self.task.qas[0].history, router)
            self.assertEqual(router.calls, calls, "Repeat preparation should reuse records")
            method.close()

    def test_variants_build_context(self):
        qa = self.task.qas[0]
        with tempfile.TemporaryDirectory() as tmp, patch.object(core, "TextEncoder", FakeEncoder):
            for path in sorted((ROOT / "geomem/configs").glob("*.json")):
                with self.subTest(variant=path.name):
                    config = json.loads(path.read_text())
                    method = core.GeoMemMethod({**config, "cache_dir": tmp})
                    method.prepare(qa.history, FakeRouter())
                    ctx = method.build_context(qa.history, SimpleNamespace(question=qa.question, options=qa.options))
                    self.assertTrue(ctx.text)
                    method.close()

    def test_cache_identity(self):
        qa = self.task.qas[0]
        image = next(p for t in qa.history for p in t.images)
        method = core.GeoMemMethod(self.config)
        a = SimpleNamespace(config={"model": "a", "run_dir": "mcq", "max_api_calls": 100})
        b = SimpleNamespace(config={"model": "a", "run_dir": "openqa", "max_api_calls": 200})
        c = SimpleNamespace(config={"model": "b", "run_dir": "openqa"})
        self.assertEqual(method._cache_key(image, a), method._cache_key(image, b))
        self.assertNotEqual(method._cache_key(image, a), method._cache_key(image, c))

    def test_cli_prediction_manifest_and_resume(self):
        import run as public_runner
        cwd = Path.cwd()
        try:
            with tempfile.TemporaryDirectory() as tmp, restore_working_directory(), patch.object(core, "TextEncoder", FakeEncoder):
                factory = SimpleNamespace(build_router=lambda config: FakeRouter())
                with patch.dict(sys.modules, {"router.factory": factory}):
                    original_build = core.GeoMemMethod.build_context

                    def guarded_build(method, history, query, router=None):
                        self.assertFalse(hasattr(query, "answer"))
                        self.assertFalse(hasattr(query, "raw"))
                        self.assertEqual(query.clue_ids, ())
                        return original_build(method, history, query, router=router)

                    with patch.object(core.GeoMemMethod, "build_context", guarded_build):
                        for mode in ["mcq", "openqa"]:
                            output = Path(tmp) / mode
                            argv = ["run.py", "--model", "qwen3vl", "--weights", str(ROOT),
                                    "--dataset", str(ROOT), "--mode", mode, "--limit", "1",
                                    "--method-config", str(ROOT / "geomem/configs/default.json"),
                                    "--cache-dir", str(Path(tmp) / "cache"), "--output", str(output)]
                            with patch.object(sys, "argv", argv):
                                public_runner.main()
                            manifest = json.loads((output / "run_config.json").read_text())
                            self.assertEqual(manifest["mode"], mode)
                            self.assertEqual(len(manifest["qa_ids"]), 1)
                            with patch.object(sys, "argv", argv + ["--resume"]):
                                public_runner.main()
                            self.assertEqual(len((output / "predictions.jsonl").read_text().splitlines()), 1)
        finally:
            os.chdir(cwd)

    def test_predictions_resume_and_scoring(self):
        from benchmark.evaluator import evaluate_mcq_records
        qa = copy.deepcopy(self.task.qas[0])
        # Use the fake model's known output to check evaluator integration.
        qa.answer = "A"
        task = TaskData("offline-smoke", qa.history, [qa], self.task.source_path)
        with tempfile.TemporaryDirectory() as tmp, patch.object(core, "TextEncoder", FakeEncoder):
            method = core.GeoMemMethod({**self.config, "cache_dir": str(Path(tmp) / "cache")})
            runner = BenchmarkRunner(task, FakeRouter(), method)
            runner.run(tmp)
            row = json.loads((Path(tmp) / "predictions.jsonl").read_text())
            self.assertEqual(row["qa_id"], qa.qa_id)
            self.assertEqual(row["prediction"], "A")
            metrics, scored = evaluate_mcq_records([row])
            self.assertTrue(scored[0]["correct"])
            self.assertEqual(metrics["overall_accuracy"], 1.0)
            runner.run(tmp, resume=True)
            self.assertEqual(len((Path(tmp) / "predictions.jsonl").read_text().splitlines()), 1)


if __name__ == "__main__":
    unittest.main()
