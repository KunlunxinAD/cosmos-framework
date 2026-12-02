#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Summarize a torch.profiler Chrome trace (A800/CUDA) by step and kernel class.

Kernel durations are summed; `dur` includes intra-kernel waiting for peers, so
shares are relative. The GPU-busy number is the union of kernel intervals inside
each ProfilerStep window, which is a lower bound on occupancy.
"""

import argparse
import collections
import gzip
import json
import re

CATS = [
    (
        "nccl",
        re.compile(r"nccl|allgather|all_gather|reducescatter|reduce_scatter|allreduce|all_reduce|broadcast", re.I),
    ),
    ("attention", re.compile(r"fmha|flash|attention|sdpa|softmax|mem_eff|efficient_attention", re.I)),
    ("gemm", re.compile(r"gemm|cutlass::Kernel|nvjet|cublas|sgemm|xmma|ampere_", re.I)),
    ("optimizer", re.compile(r"adam|optimizer|multi_tensor_apply", re.I)),
    ("layout/copy", re.compile(r"chunk_cat|split_with_sizes|transpose|strided|cast|copy|cat", re.I)),
    (
        "elementwise/norm",
        re.compile(
            r"elementwise|rms_norm|rmsnorm|layer_norm|layernorm|silu|gelu|swiglu|reduce_kernel|vectorized", re.I
        ),
    ),
]


def categorize(name):
    for label, rx in CATS:
        if rx.search(name):
            return label
    return "other"


def union_len(intervals):
    if not intervals:
        return 0.0
    intervals = sorted(intervals)
    total = 0.0
    start, end = intervals[0]
    for a, b in intervals[1:]:
        if a <= end:
            end = max(end, b)
        else:
            total += end - start
            start, end = a, b
    return total + end - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    parser.add_argument("--first", type=int, default=None)
    parser.add_argument("--last", type=int, default=None)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    with gzip.open(args.trace, "rt") as f:
        events = json.load(f)["traceEvents"]

    steps = {}
    for event in events:
        name = str(event.get("name", ""))
        if event.get("cat") == "user_annotation" and name.startswith("ProfilerStep#"):
            step = int(name.split("#", 1)[1])
            steps.setdefault(step, (event["ts"], event["dur"]))
    if not steps:
        raise SystemExit("no ProfilerStep annotations")
    selected = sorted(steps)
    if args.first is not None:
        selected = [s for s in selected if s >= args.first]
    if args.last is not None:
        selected = [s for s in selected if s <= args.last]
    windows = {s: steps[s] for s in selected}
    kernels = [e for e in events if e.get("cat") == "kernel" and "dur" in e and "ts" in e]
    memcpy = [e for e in events if e.get("cat") in ("gpu_memcpy", "gpu_memset") and "dur" in e]

    per_step = {}
    for step, (start, dur) in windows.items():
        end = start + dur
        cats = collections.Counter()
        catn = collections.Counter()
        intervals = []
        for event in kernels:
            if start <= event["ts"] < end:
                label = categorize(str(event.get("name", "")))
                cats[label] += event["dur"]
                catn[label] += 1
                intervals.append((event["ts"], event["ts"] + event["dur"]))
        for event in memcpy:
            if start <= event["ts"] < end:
                label = "memcpy/memset" if event.get("cat") == "gpu_memcpy" else "memset"
                cats[label] += event["dur"]
                catn[label] += 1
                intervals.append((event["ts"], event["ts"] + event["dur"]))
        total = sum(cats.values())
        per_step[step] = {
            "wall_s": dur / 1e6,
            "kernel_s": total / 1e6,
            "busy_s": union_len(intervals) / 1e6,
            "shares": {k: cats[k] / total for k in cats} if total else {},
            "seconds": {k: cats[k] / 1e6 for k in cats},
            "counts": dict(catn),
        }

    print(f"steps: {selected}")
    print(f"{'step':>5} {'wall_s':>8} {'kern_s':>8} {'busy%':>7} " + " ".join(f"{c:>18}" for c, _ in CATS))
    for step in selected:
        row = per_step[step]
        shares = " ".join(f"{100 * row['shares'].get(c, 0):17.2f}%" for c, _ in CATS)
        print(
            f"{step:>5} {row['wall_s']:>8.3f} {row['kernel_s']:>8.3f} {100 * row['busy_s'] / row['wall_s']:>6.2f}% {shares}"
        )

    agg = collections.Counter()
    for row in per_step.values():
        for key, value in row["seconds"].items():
            agg[key] += value
    total = sum(agg.values())
    print(f"\n=== aggregate {selected} ===")
    for key, value in agg.most_common():
        print(f"  {100 * value / total:6.2f}%  {value:8.3f} s  {key}")
    print(f"  total kernel/memcpy {total:.3f} s; wall {sum(r['wall_s'] for r in per_step.values()):.3f} s")

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"per_step": per_step, "aggregate_seconds": dict(agg)}, f, indent=2)


if __name__ == "__main__":
    main()
