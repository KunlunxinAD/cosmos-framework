# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""CPU-only tests for the optional pre-torchrun LLaVA-OV index preparation."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from tools import prepare_llava_ov_batch_plan as prep


class PrepareBatchPlanTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.model = self.root / "model"
        self.model.mkdir()
        self.dataset = self.root / "dataset"
        self.dataset.mkdir()
        (self.dataset / "train.parquet").write_bytes(b"fixture")
        self.path = self.root / "cache" / "index.json"
        self.settings = dict(max_batch_size=14, pool_size=128, max_tokens=131072,
                             long_threshold=6400, batching_strategy="prefer_closest",
                             apply_long_sample_halving=True)
        self.processor = {"model": str(self.model), "files": [], "versions": {}}
        mocked = patch.object(prep, "processor_inputs", return_value=self.processor)
        mocked.start()
        self.addCleanup(mocked.stop)
        self.calls = []

    def builder(self, directory, model, settings, strategy):
        self.calls.append(strategy)
        time.sleep(0.03)
        arrow = directory / "raw.arrow"
        arrow.write_bytes(b"fixture")
        index = dict(version=1, dp=8, workers=2, strategy=strategy, batcher=settings,
                     processor=self.processor, sources=prep.source_signatures(self.dataset),
                     arrow_path=str(arrow), arrow_signature=prep.file_signature(arrow),
                     stock=[[]], planned=[[]])
        (directory / "index.json").write_text(json.dumps(index))

    def ensure(self, strategy="auto", builder=None, settings=None):
        return prep.ensure_index(self.path, str(self.model), str(self.dataset),
                                 self.settings if settings is None else settings,
                                 strategy, builder=builder or self.builder)

    def test_missing_build_then_reuse(self):
        self.assertEqual(self.ensure(), self.path)
        stat = self.path.stat()
        self.assertEqual(self.ensure(), self.path)
        self.assertEqual(self.calls, ["fixed_global"])
        self.assertEqual(self.path.stat().st_mtime_ns, stat.st_mtime_ns)
        self.assertTrue(Path(json.loads(self.path.read_text())["arrow_path"]).is_file())

    def test_explicit_v1_and_auto_reuse(self):
        self.ensure("step_preserving")
        self.ensure()
        self.assertEqual(self.calls, ["step_preserving"])
        with self.assertRaisesRegex(ValueError, "strategy mismatch"):
            self.ensure("fixed_global")

    def test_concurrent_missing_build_once(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            result = list(pool.map(lambda _: self.ensure(), range(2)))
        self.assertEqual(result, [self.path, self.path])
        self.assertEqual(self.calls, ["fixed_global"])

    def test_failed_build_never_publishes(self):
        def fail(directory, *_):
            (directory / "raw.arrow").write_bytes(b"partial")
            raise RuntimeError("builder failed")
        with self.assertRaisesRegex(RuntimeError, "builder failed"):
            self.ensure(builder=fail)
        self.assertFalse(self.path.exists())
        self.assertEqual(list(self.path.parent.glob(".index-build-*")), [])
        self.ensure()

    def test_incompatible_index_not_overwritten(self):
        self.ensure()
        before = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, "settings mismatch"):
            self.ensure(settings=dict(self.settings, max_batch_size=16))
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(self.calls, ["fixed_global"])

    def test_missing_arrow_rejected(self):
        self.ensure()
        Path(json.loads(self.path.read_text())["arrow_path"]).unlink()
        with self.assertRaises(FileNotFoundError):
            self.ensure()
        self.assertEqual(self.calls, ["fixed_global"])

    def test_effective_overrides_and_default_key(self):
        model, settings = prep.launch_settings([
            f"model.config.policy.backbone.model_name={self.model}",
            "dataloader_train.batcher.max_batch_size=14",
            "dataloader_train.batcher.pool_size=128",
            "dataloader_train.batcher.max_tokens=131072",
            "dataloader_train.batcher.max_batch_size=16",
            "trainer.max_iter=100",
        ])
        self.assertEqual(settings["max_batch_size"], 16)
        self.assertNotEqual(prep.default_index(model, self.dataset, settings, "fixed_global"),
                            prep.default_index(model, self.dataset, self.settings, "fixed_global"))


if __name__ == "__main__":
    unittest.main()
