#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Measure SiLU fwd/bwd and FSDP chunk_cat copy cost on P800."""

import statistics
import time

import torch
import torch.nn.functional as F


def timed(fn, iters=10, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        values.append((time.perf_counter() - t0) / iters)
    return statistics.median(values) * 1e3


def main():
    seq, hidden, layers = 2048, 12288, 36
    x = torch.randn(1, seq, hidden, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn_like(x)

    def silu_step():
        y = F.silu(x)
        y.backward(grad, retain_graph=True)

    per_layer = timed(silu_step)
    print(f"SiLU fwd+bwd per layer: {per_layer:.3f} ms; x36: {per_layer * layers:.1f} ms")

    # FSDP2 reduce-scatter copy-in: pack ~8B bf16 grads into one contiguous buffer.
    total = 8_000_000_000
    n = 750
    per = total // n
    tensors = [torch.empty(per, device="cuda", dtype=torch.bfloat16) for _ in range(n)]
    out = torch.empty(total, device="cuda", dtype=torch.bfloat16)
    copy_ms = timed(lambda: torch._chunk_cat(tensors, 0, 8, out=out), iters=3, warmup=1)
    print(f"chunk_cat 8B bf16 (750 tensors): {copy_ms:.1f} ms")


if __name__ == "__main__":
    main()
