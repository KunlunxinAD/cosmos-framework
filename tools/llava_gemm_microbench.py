#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Measure bf16 GEMM throughput on P800 for Qwen3-VL-8B shapes."""

import json
import statistics
import sys
import time

import torch


def bench(m, k, n, iters=30, warmup=10):
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
    for _ in range(warmup):
        torch.mm(a, b)
    torch.cuda.synchronize()
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(iters):
            torch.mm(a, b)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) / iters)
    dt = statistics.median(times)
    return dt, 2 * m * k * n / dt / 1e12


def main():
    shapes = []
    for tokens in (512, 1024, 2048, 4096):
        shapes += [
            (tokens, 4096, 4096, f"T{tokens} q_proj"),
            (tokens, 4096, 1024, f"T{tokens} k/v_proj"),
            (tokens, 4096, 4096, f"T{tokens} o_proj"),
            (tokens, 4096, 12288, f"T{tokens} gate/up"),
            (tokens, 12288, 4096, f"T{tokens} down"),
        ]
    shapes += [
        (2048, 4096, 151936, "T2048 lm_head"),
        (8192, 8192, 8192, "8192^3 peak"),
    ]
    rows = []
    print(f"{'shape':24s} {'ms':>10s} {'TFLOPS':>9s}", flush=True)
    for m, k, n, tag in shapes:
        try:
            dt, tflops = bench(m, k, n)
            rows.append({"tag": tag, "m": m, "k": k, "n": n, "ms": dt * 1e3, "tflops": tflops})
            print(f"{tag:24s} {dt * 1e3:10.3f} {tflops:9.1f}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"{tag:24s} FAILED {type(exc).__name__}: {exc}", flush=True)
            rows.append({"tag": tag, "error": f"{type(exc).__name__}: {exc}"})
    json.dump(rows, open(sys.argv[1] if len(sys.argv) > 1 else "/tmp/llava_gemm.json", "w"), indent=2)


if __name__ == "__main__":
    main()
