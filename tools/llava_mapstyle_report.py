#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Compare probe logs or report steady-state throughput for pure-DP runs."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def read_log(path, first, last, ranks, grad_accum):
    batches, steps = defaultdict(list), {}
    for line in Path(path).read_text().splitlines():
        for kind in ("LLAVA_BATCH", "LLAVA_STEP"):
            marker = f"{kind} "
            if marker not in line:
                continue
            row = json.loads(line.split(marker, 1)[1])
            if first <= row["step"] <= last:
                key = row["step"], row["rank"]
                if kind == "LLAVA_BATCH":
                    batches[key].append(row)
                elif key in steps:
                    raise ValueError(f"Duplicate step/rank {key} in {path}")
                else:
                    steps[key] = row
    expected = {(s, r) for s in range(first, last + 1) for r in range(ranks)}
    if steps.keys() != expected:
        raise ValueError(f"Missing or unexpected steps/ranks in {path}: {expected ^ steps.keys()}")
    if grad_accum and (batches.keys() != expected or any(len(v) != grad_accum for v in batches.values())):
        raise ValueError(f"Incomplete batch trace in {path}")
    return batches, steps


def compare(ref, resumed, tolerance):
    ref_batches, ref_steps = ref
    resumed_batches, resumed_steps = resumed
    if ref_batches != resumed_batches:
        mismatch = next(key for key in ref_batches if ref_batches[key] != resumed_batches[key])
        raise ValueError(f"Batch/cursor mismatch at step/rank {mismatch}")
    max_loss_diff = 0.0
    for key, x in ref_steps.items():
        y = resumed_steps[key]
        if x["next_lr"] != y["next_lr"]:
            raise ValueError(f"LR mismatch at {key}")
        max_loss_diff = max(max_loss_diff, abs(x["loss"] - y["loss"]))
        if not math.isclose(x["loss"], y["loss"], abs_tol=tolerance, rel_tol=0):
            raise ValueError(f"Loss mismatch at {key}: {x['loss']} != {y['loss']}")
        for a, b in zip(x["state_samples"], y["state_samples"], strict=True):
            if a[:2] != b[:2] or not all(
                math.isclose(i, j, abs_tol=tolerance, rel_tol=0) for i, j in zip(a[2], b[2], strict=True)
            ):
                raise ValueError(f"Local model/optimizer state sample mismatch at {key}: {a[:2]}")
    return {"matched_rank_steps": len(ref_steps), "max_absolute_loss_diff": max_loss_diff}


def performance(steps):
    by_step = defaultdict(list)
    for (step, _), record in steps.items():
        by_step[step].append(record)
    seconds = sum(max(r["step_seconds"] for r in rows) for rows in by_step.values())
    samples = sum(r["samples"] for r in steps.values())
    return {
        "steps": len(by_step),
        "rank_max_sum_seconds_excluding_checkpoint": seconds,
        "seconds_per_step": seconds / len(by_step),
        "samples_per_second": samples / seconds,
        "mean_rank_max_data_seconds_per_step": sum(max(r["data_seconds"] for r in rows) for rows in by_step.values())
        / len(by_step),
        "peak_allocated_gib": max(r["peak_allocated_bytes"] for r in steps.values()) / 2**30,
        "checkpoint_seconds": sum(max(r["save_seconds"] for r in rows) for rows in by_step.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("--resumed")
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--last", type=int, required=True)
    parser.add_argument("--ranks", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--atol", type=float, default=0)
    args = parser.parse_args()
    if not (1 <= args.first <= args.last and args.ranks > 0 and args.grad_accum > 0):
        parser.error("require 1 <= first <= last and positive ranks and grad-accum")
    if not math.isfinite(args.atol) or args.atol < 0:
        parser.error("atol must be finite and non-negative")
    grad_accum = args.grad_accum if args.resumed else 0
    ref = read_log(args.reference, args.first, args.last, args.ranks, grad_accum)
    if args.resumed:
        resumed = read_log(args.resumed, args.first, args.last, args.ranks, grad_accum)
        result = compare(ref, resumed, args.atol)
    else:
        result = performance(ref[1])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
