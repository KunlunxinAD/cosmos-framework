#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Measure the BHSD<->BSHD contiguous transposes used by HF Qwen3-VL SDPA."""

import statistics
import time

import torch


def bench(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) / iters)
    return statistics.median(times) * 1e3


def main():
    print(f"{'S':>6} {'q/k/v in':>10} {'q/k/v out':>10} {'o out':>10} {'36-layer total':>15}")
    for seq in (1024, 2048, 4096):
        q = torch.randn(1, seq, 32, 128, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(1, seq, 8, 128, device="cuda", dtype=torch.bfloat16)
        q_in = bench(lambda: q.transpose(1, 2).contiguous())
        kv_in = bench(lambda: kv.transpose(1, 2).contiguous())
        out = torch.randn(1, 32, seq, 128, device="cuda", dtype=torch.bfloat16)
        o_out = bench(lambda: out.transpose(1, 2).contiguous())
        # Per layer: q + 2*KV transposes in, plus one output transpose.
        per_layer = q_in + 2 * kv_in + o_out
        print(f"{seq:6d} {q_in + 2 * kv_in:9.3f}ms {o_out:9.3f}ms {o_out:9.3f}ms {per_layer * 36:13.1f}ms")


if __name__ == "__main__":
    main()
