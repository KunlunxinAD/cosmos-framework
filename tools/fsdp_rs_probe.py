#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Opt-in probe for FSDP2's reduce-scatter copy-in (chunk_cat)."""

import time

import torch


def install_probe(max_sync_calls: int = 8) -> None:
    from torch.distributed.fsdp._fully_shard import _fsdp_collectives as collectives

    if getattr(collectives, "_llava_rs_probe", False):
        return
    collectives._llava_rs_probe = True
    original = collectives.foreach_reduce_scatter_copy_in
    state = {"calls": 0, "synced": 0}

    def wrapper(unsharded_grads, reduce_scatter_input, world_size):
        state["calls"] += 1
        if state["synced"] < max_sync_calls:
            state["synced"] += 1
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = original(unsharded_grads, reduce_scatter_input, world_size)
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - start) * 1e3
            dtype = unsharded_grads[0].dtype
            numel = sum(grad.numel() for grad in unsharded_grads)
            gib = numel * unsharded_grads[0].element_size() / 2**30
            print(
                f"[fsdp-rs-probe] call={state['calls']} tensors={len(unsharded_grads)} "
                f"dtype={dtype} total={gib:.2f}GiB copy_ms={elapsed_ms:.2f}",
                flush=True,
            )
            return result
        return original(unsharded_grads, reduce_scatter_input, world_size)

    collectives.foreach_reduce_scatter_copy_in = wrapper
    print("[fsdp-rs-probe] installed", flush=True)
