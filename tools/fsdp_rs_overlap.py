#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Opt-in FSDP2 patch: run reduce-scatter copy-in on the RS stream.

The stock implementation copies the unsharded gradients into the contiguous
reduce-scatter input on the current (backward) stream, so that copy blocks the
backward stream. This patch moves the copy into the dedicated reduce-scatter
stream, after that stream waits for the gradients, and records the gradient
storages on the RS stream so the allocator keeps them alive. The current stream
can then continue with the next layer's backward while the copy + reduce-scatter
run. Math is unchanged.
"""

import inspect
import textwrap


def install() -> None:
    import torch.distributed.fsdp._fully_shard._fsdp_collectives as collectives
    import torch.distributed.fsdp._fully_shard._fsdp_param_group as param_group

    if getattr(collectives, "_llava_rs_overlap", False):
        return

    source = textwrap.dedent(inspect.getsource(collectives.foreach_reduce))
    old = """    foreach_reduce_scatter_copy_in(unsharded_grads, reduce_scatter_input, world_size)
    current_stream = device_handle.current_stream()
    # Only after the copy-in finishes can we free the gradients
    unsharded_grads.clear()
    reduce_scatter_stream.wait_stream(current_stream)
    all_reduce_input = None
    all_reduce_event = None
    with device_handle.stream(reduce_scatter_stream):
        reduce_output = reduce_scatter_comm.allocate("""
    new = """    current_stream = device_handle.current_stream()
    reduce_scatter_stream.wait_stream(current_stream)
    reduce_scatter_input.record_stream(reduce_scatter_stream)
    all_reduce_input = None
    all_reduce_event = None
    with device_handle.stream(reduce_scatter_stream):
        foreach_reduce_scatter_copy_in(unsharded_grads, reduce_scatter_input, world_size)
        for _grad in unsharded_grads:
            _grad.record_stream(reduce_scatter_stream)
        unsharded_grads.clear()
        reduce_output = reduce_scatter_comm.allocate("""
    if old not in source:
        raise RuntimeError("FSDP foreach_reduce source changed; overlap patch not applicable")
    patched_source = source.replace(old, new)
    namespace = dict(collectives.__dict__)
    exec(compile(patched_source, "<fsdp_rs_overlap>", "exec"), namespace)  # noqa: S102
    patched = namespace["foreach_reduce"]
    collectives.foreach_reduce = patched
    param_group.foreach_reduce = patched
    collectives._llava_rs_overlap = True
    print("[fsdp-rs-overlap] installed", flush=True)
