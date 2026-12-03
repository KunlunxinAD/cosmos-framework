# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Opt-in local LLaVA-OV batch planner; preserves the stock global step sets.

Only for the current DP8/GA1/CP1, two-worker streaming recipe. Preserves
its existing sample coverage and non-resumable streaming semantics.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path

from cosmos_framework.data.generator.dataflow import CosmosDataLoader
from cosmos_framework.data.generator.dataflow.base import DataDistributor, RawItemProcessor, SampleBatcher

PLAN_VERSION = 1


def file_signature(path):
    p = Path(path).resolve()
    st = p.stat()
    return [str(p), st.st_size, st.st_mtime_ns]


def processor_signature(processor):
    model = Path(processor._processor.name).resolve()
    files = sorted(p for p in model.iterdir() if p.is_file() and p.suffix in {".json", ".jinja", ".txt", ".model", ".tiktoken"})
    return {
        "model": str(model),
        "files": [[p.name, hashlib.sha256(p.read_bytes()).hexdigest()] for p in files],
        "versions": {name: importlib.metadata.version(name) for name in
                     ("datasets", "pyarrow", "transformers", "torch", "torchvision", "pillow")},
        "implementation": hashlib.sha256(
            (inspect.getsource(type(processor)) + inspect.getsource(type(processor._processor))).encode()
        ).hexdigest(),
    }


def sample_metadata(sample):
    return {
        "length": len(sample["input_ids"]),
        "vision": int(sample["pixel_values"].shape[0]) if "pixel_values" in sample else 0,
        "supervised": int((sample["labels"][1:] != sample["ignore_index"]).sum()),
    }


def group_metrics(group):
    if not group:
        raise ValueError("Empty rank batch")
    lengths = [r["length"] for r in group]
    padded = len(group) * ((max(lengths) + 15) // 16 * 16)
    vision = sum(r["vision"] for r in group)
    supervised = sum(r["supervised"] for r in group)
    quadratic = sum(n*n for n in lengths)
    # Uncalibrated proxy in token-equivalent units, not predicted wall time.
    cost = padded + vision / 4 + quadratic / 4096 + supervised
    return dict(padded=padded, useful=sum(lengths), vision=vision,
                supervised=supervised, quadratic=quadratic, cost=cost)


def plan_step(batches, max_tokens, long_threshold):
    """Reassign one global step without changing its sample set or rank BS."""
    original = [list(g) for g in batches]
    sizes = [len(g) for g in original]
    ref = [group_metrics(g) for g in original]
    max_pad = max(m["padded"] for m in ref)
    max_vis = max(m["vision"] for m in ref)
    max_sup = max(m["supervised"] for m in ref)
    sum_pad = sum(m["padded"] for m in ref)

    def feasible(g, m):
        length = max(r["length"] for r in g)
        limit = max_tokens if length < 1000 else max_tokens // 2
        return (m["padded"] <= min(limit, max_pad) and m["vision"] <= max_vis
                and m["supervised"] <= max_sup and (len(g) == 1 or length < long_threshold))

    def score(ms):
        return (max(m["cost"] for m in ms), sum(m["padded"] for m in ms), sum(m["cost"] for m in ms))

    if not all(feasible(g, m) for g, m in zip(original, ref)):
        raise ValueError("Stock group violates planner memory guard; unsupported shape")
    best, metrics = original, ref

    def consider(groups):
        nonlocal best, metrics
        ms = [group_metrics(g) for g in groups]
        if sum(m["padded"] for m in ms) <= sum_pad and all(feasible(g, m) for g, m in zip(groups, ms)) and score(ms) < score(metrics):
            best, metrics = [list(g) for g in groups], ms

    flat = sorted((r for g in original for r in g), key=lambda r: (r["length"], r["vision"], r["row"]))
    for order in (flat, list(reversed(flat))):
        groups, at = [], 0
        for n in sizes:
            groups.append(order[at:at+n])
            at += n
        consider(groups)
    groups = [[] for _ in sizes]
    for row in reversed(flat):
        candidates = [i for i, n in enumerate(sizes) if len(groups[i]) < n]
        i = min(candidates, key=lambda i: (group_metrics(groups[i]+[row])["cost"], i))
        groups[i].append(row)
    consider(groups)
    for _ in range(3):
        improved = False
        for a in range(len(best)):
            for b in range(a+1, len(best)):
                for i in range(len(best[a])):
                    for j in range(len(best[b])):
                        ga, gb = best[a][:], best[b][:]
                        ga[i], gb[j] = gb[j], ga[i]
                        ma, mb = group_metrics(ga), group_metrics(gb)
                        if not (feasible(ga, ma) and feasible(gb, mb)):
                            continue
                        candidate = metrics[:]
                        candidate[a], candidate[b] = ma, mb
                        if sum(m["padded"] for m in candidate) <= sum_pad and score(candidate) < score(metrics):
                            best[a], best[b], metrics = ga, gb, candidate
                            improved = True
        if not improved:
            break
    return best



def summarize(steps):
    ms = [[group_metrics(g) for g in step] for step in steps]
    useful = sum(m["useful"] for step in ms for m in step)
    padded = sum(m["padded"] for step in ms for m in step)
    return {
        "steps": len(steps), "samples": sum(len(g) for step in steps for g in step),
        "useful_tokens": useful, "padded_tokens": padded, "useful_util": useful / padded,
        "sum_peak_cost": sum(max(m["cost"] for m in step) for step in ms),
        "mean_peak_to_mean_cost": sum(max(m["cost"] for m in step) /
             (sum(m["cost"] for m in step) / len(step)) for step in ms) / len(ms),
        "sum_peak_padded": sum(max(m["padded"] for m in step) for step in ms),
        "sum_peak_vision": sum(max(m["vision"] for m in step) for step in ms),
    }


def validate_plan(stock, planned):
    if len(stock) != len(planned):
        raise ValueError("Step count changed")
    seen = set()
    for old, new in zip(stock, planned):
        if [len(g) for g in old] != [len(g) for g in new]:
            raise ValueError("Rank batch cardinality changed")
        old_rows = sorted(r["row"] for g in old for r in g)
        new_rows = sorted(r["row"] for g in new for r in g)
        if old_rows != new_rows or len(set(new_rows)) != len(new_rows) or seen.intersection(new_rows):
            raise ValueError("Global step sample membership or uniqueness changed")
        seen.update(new_rows)
    return len(seen)


class PlannedDistributor(DataDistributor):
    """Each worker receives complete planned batches for its step lane."""
    def __init__(self, index):
        self.index = index

    def stream(self, dp_rank, dp_world_size, worker_id, num_workers):
        import pyarrow as pa
        if (dp_world_size, num_workers) != (self.index["dp"], self.index["workers"]):
            raise ValueError("Batch plan DP/worker mismatch")
        with pa.memory_map(self.index["arrow_path"], "r") as source:
            table = pa.ipc.open_file(source).read_all()
            for step in range(worker_id, len(self.index["planned"]), num_workers):
                records = []
                for meta in self.index["planned"][step][dp_rank]:
                    row = table.slice(meta["row"], 1).to_pylist()[0]
                    if row["id"] != meta["id"]:
                        raise ValueError("Batch plan raw row ID mismatch")
                    records.append((row, meta))
                yield {"records": records}


class PlannedProcessor(RawItemProcessor):
    def __init__(self, processor):
        self.processor = processor

    def process(self, item):
        group = []
        for row, expected in item["records"]:
            sample = self.processor.process(row)
            if sample_metadata(sample) != {k: expected[k] for k in ("length", "vision", "supervised")}:
                raise ValueError("Batch plan processor output changed; rebuild index")
            group.append(sample)
        return {"group": group}


class PlannedBatcher(SampleBatcher):
    preserves_source_order = True

    def batches(self, samples):
        for item in samples:
            yield item["group"]


def build_llava_ov_dataloader(distributor, processor, batcher, collator, num_workers=2,
                              plan_grad_accum_iter=1, plan_context_parallel_shard_degree=1, **kwargs):
    """Only the LLaVA-OV streaming recipe uses this factory; disabled is stock."""
    if os.environ.get("LLAVA_OV_GLOBAL_BATCH_PLAN", "0") != "1":
        return CosmosDataLoader(distributor=distributor, processor=processor, batcher=batcher,
                                collator=collator, num_workers=num_workers, **kwargs)
    if (int(plan_grad_accum_iter), int(plan_context_parallel_shard_degree)) != (1, 1):
        raise ValueError("Batch plan currently requires GA=1 and CP=1")
    if os.environ.get("LLAVA_OV_DEFER_IMAGE_DECODE", "0") != "1":
        raise ValueError("Batch plan requires LLAVA_OV_DEFER_IMAGE_DECODE=1")
    import torch
    from cosmos_framework.configs.base.reasoner.experiment.llava_ov_vlm import _resolve_local_llava_ov_parquet_files
    path = os.environ.get("LLAVA_OV_BATCH_PLAN_INDEX", "")
    if not path:
        raise ValueError("Set LLAVA_OV_BATCH_PLAN_INDEX to the offline plan JSON")
    index = json.loads(Path(path).read_text())
    if index.get("version") != PLAN_VERSION:
        raise ValueError("Unsupported batch plan version")
    local = os.environ.get("LLAVA_OV_LOCAL_DATA_DIR", "")
    if not local:
        raise ValueError("Batch planner requires the local ai2d(gpt4v) dataset")
    files = _resolve_local_llava_ov_parquet_files(local, "ai2d(gpt4v)", "train")
    if index["sources"] != [file_signature(p) for p in files]:
        raise ValueError("Batch plan dataset fingerprint mismatch")
    if index["processor"] != processor_signature(processor):
        raise ValueError("Batch plan processor fingerprint mismatch")
    if index["arrow_signature"] != file_signature(index["arrow_path"]):
        raise ValueError("Batch plan Arrow cache fingerprint mismatch")
    actual = {k: getattr(batcher, k) for k in ("max_batch_size", "pool_size", "max_tokens", "long_threshold", "batching_strategy", "apply_long_sample_halving")}
    if actual != index["batcher"]:
        raise ValueError(f"Batch plan batcher settings mismatch: {actual}")
    pd = kwargs.get("parallel_dims")
    dp = pd.dp_coord[1] if pd is not None else (torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1)
    if (dp, int(num_workers)) != (8, 2) or (dp, int(num_workers)) != (index["dp"], index["workers"]):
        raise ValueError("Batch plan currently requires DP=8 and workers=2")
    strategy = index.get("strategy", "step_preserving")
    if strategy == "step_preserving":
        validate_plan(index["stock"], index["planned"])
    elif strategy == "fixed_global":
        from cosmos_framework.configs.base.reasoner.experiment.llava_ov_fixed_batch_plan import validate_fixed_plan
        validate_fixed_plan(index["stock"], index["planned"], dp, actual)
    else:
        raise ValueError(f"Unsupported batch plan strategy: {strategy}")
    return CosmosDataLoader(distributor=PlannedDistributor(index), processor=PlannedProcessor(processor),
                            batcher=PlannedBatcher(), collator=collator, num_workers=num_workers, **kwargs)

