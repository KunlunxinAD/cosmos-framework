#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Prepare a local LLaVA-OV batch plan once, before torchrun.

Stdout contains only the absolute index path; progress goes to stderr.
The training factory remains the authoritative full fingerprint validator.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

STRATEGIES = ("step_preserving", "fixed_global")
REPO_ROOT = Path(__file__).resolve().parents[1]
BATCHER_PREFIX = "dataloader_train.batcher."


def log(message):
    print(message, file=sys.stderr, flush=True)


def launch_settings(overrides):
    """Use the last effective launcher override, not stale environment defaults."""
    values = {}
    for override in overrides:
        key, sep, value = override.partition("=")
        if not sep:
            raise ValueError(f"Unsupported launcher override: {override}")
        values[key.lstrip("+")] = value
    required = ("max_batch_size", "pool_size", "max_tokens")
    settings = {key: int(values[BATCHER_PREFIX + key]) for key in required}
    if min(settings.values()) < 1:
        raise ValueError("Batch size, pool size and token budget must be positive")
    settings.update(long_threshold=6400, batching_strategy="prefer_closest", apply_long_sample_halving=True)
    supported = {
        "dataloader_train.num_workers": "2",
        "trainer.grad_accum_iter": "1",
        "model.config.parallelism.context_parallel_shard_degree": "1",
        "model.config.parallelism.data_parallel_shard_degree": "8",
        "experiment": "pre_exp012_llava_ov",
        BATCHER_PREFIX + "long_threshold": "6400",
        BATCHER_PREFIX + "batching_strategy": "prefer_closest",
        BATCHER_PREFIX + "apply_long_sample_halving": "true",
    }
    for key, value in values.items():
        if key in supported:
            if value.lower() != supported[key].lower():
                raise ValueError(f"Batch planner does not support {key}={value}")
        elif key.startswith("dataloader_train.") and key not in {
            BATCHER_PREFIX + x for x in required
        } and not key.startswith("dataloader_train.collator."):
            raise ValueError(f"Batch planner does not support overriding {key}")
    model = values["model.config.policy.backbone.model_name"]
    return model, settings


def file_signature(path):
    path = Path(path).resolve()
    st = path.stat()
    return [str(path), st.st_size, st.st_mtime_ns]


def source_signatures(dataset):
    # Same local subset/split resolution as get_llava_ov_streaming.
    base = Path(dataset)
    subset = base / "ai2d(gpt4v)"
    folder = subset if subset.is_dir() else base
    paths = sorted(folder.glob("train*.parquet")) or sorted(folder.glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No local parquet shards under {folder}")
    return [file_signature(p) for p in paths]


def processor_inputs(model):
    model = Path(model).resolve()
    files = sorted(p for p in model.iterdir() if p.is_file()
                   and p.suffix in {".json", ".jinja", ".txt", ".model", ".tiktoken"})
    return {
        "model": str(model),
        "files": [[p.name, hashlib.sha256(p.read_bytes()).hexdigest()] for p in files],
        "versions": {name: importlib.metadata.version(name) for name in
                     ("datasets", "pyarrow", "transformers", "torch", "torchvision", "pillow")},
    }


def default_index(model, dataset, settings, strategy):
    root = Path(os.environ.get("LLAVA_OV_BATCH_PLAN_CACHE_DIR") or f"/tmp/llava_ov_batch_plan_{os.getuid()}")
    key = json.dumps([processor_inputs(model), source_signatures(dataset), settings, strategy],
                     sort_keys=True)
    digest = hashlib.sha256(key.encode()).hexdigest()[:20]
    # Keep different batch sizes and strategies in independent immutable caches.
    return root / strategy / f"bs{settings['max_batch_size']}" / digest / "index.json"


def check_index(path, model, dataset, settings, strategy):
    index = json.loads(path.read_text())
    if index.get("version") != 1:
        raise ValueError("Unsupported batch plan version")
    actual_strategy = index.get("strategy", "step_preserving")
    if actual_strategy not in STRATEGIES or (strategy != "auto" and actual_strategy != strategy):
        raise ValueError(f"Batch plan strategy mismatch: requested {strategy}, got {actual_strategy}")
    if (index["dp"], index["workers"]) != (8, 2):
        raise ValueError("Batch plan requires DP=8 and workers=2")
    if index["batcher"] != settings:
        raise ValueError(f"Batch plan batcher settings mismatch: {index['batcher']} vs {settings}")
    inputs = processor_inputs(model)
    if any(index["processor"].get(key) != value for key, value in inputs.items()):
        raise ValueError("Batch plan model/processor fingerprint mismatch")
    if index["sources"] != source_signatures(dataset):
        raise ValueError("Batch plan dataset fingerprint mismatch")
    if index["arrow_signature"] != file_signature(index["arrow_path"]):
        raise ValueError("Batch plan Arrow cache fingerprint mismatch")
    if not index.get("stock") or not index.get("planned"):
        raise ValueError("Empty batch plan")
    return actual_strategy


def build_index(directory, model, settings, strategy):
    command = [sys.executable, str(REPO_ROOT / "tools/llava_ov_batch_plan.py"),
               "--out", str(directory), "--model", model,
               "--batch-size", str(settings["max_batch_size"]),
               "--pool-size", str(settings["pool_size"]),
               "--max-tokens", str(settings["max_tokens"]), "--strategy", strategy]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO_ROOT))
    subprocess.run(command, cwd=REPO_ROOT, env=env, stdout=sys.stderr, check=True)


def ensure_index(path, model, dataset, settings, strategy, builder=build_index):
    """Serialize builders and publish only a fully built index atomically.

    Arrow cache remains in a unique generation directory because its resolved
    filename is part of the index signature. Never replace an existing index.
    """
    path = Path(path).resolve()
    if strategy not in ("auto", *STRATEGIES):
        raise ValueError(f"Unsupported batch plan strategy: {strategy}")
    # A valid existing index is immutable: do not require write access to reuse it.
    if path.exists():
        actual = check_index(path, model, dataset, settings, strategy)
        log(f"BATCH_PLAN_REUSE {actual} {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            actual = check_index(path, model, dataset, settings, strategy)
            log(f"BATCH_PLAN_REUSE {actual} {path}")
            return path
        selected = "fixed_global" if strategy == "auto" else strategy
        staging = Path(tempfile.mkdtemp(prefix=f".{path.stem}-build-", dir=path.parent))
        published = False
        try:
            log(f"BATCH_PLAN_BUILD {selected} {path}")
            builder(staging, model, settings, selected)
            candidate = staging / "index.json"
            check_index(candidate, model, dataset, settings, selected)
            # Same filesystem, so readers cannot observe a partial JSON file.
            os.replace(candidate, path)
            published = True
            log(f"BATCH_PLAN_READY {path}")
            return path
        finally:
            if not published and not path.exists():
                shutil.rmtree(staging, ignore_errors=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", default="")
    p.add_argument("--strategy", choices=("auto", *STRATEGIES), default="auto")
    p.add_argument("overrides", nargs=argparse.REMAINDER)
    args = p.parse_args()
    try:
        model, settings = launch_settings(args.overrides[1:] if args.overrides[:1] == ["--"] else args.overrides)
        dataset = os.environ["LLAVA_OV_LOCAL_DATA_DIR"]
        selected = "fixed_global" if args.strategy == "auto" else args.strategy
        path = Path(args.index) if args.index else default_index(model, dataset, settings, selected)
        print(ensure_index(path, model, dataset, settings, args.strategy), flush=True)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        p.exit(1, f"ERROR: batch plan preparation failed: {exc}. Existing indexes are not overwritten; choose a new index path if inputs changed.\n")


if __name__ == "__main__":
    main()
