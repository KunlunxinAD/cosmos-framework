# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Checkpoint->restart resume parity for CosmosDataLoader(MapDistributor) using
CosmosDataLoaderStateCallback. Single process, num_workers=0."""

from __future__ import annotations

import os
import threading
from itertools import islice
from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.callbacks.cosmos_dataloader_state import CosmosDataLoaderStateCallback
from cosmos_framework.data.generator.dataflow import (
    ContiguousBatcher,
    CosmosDataLoader,
    IdentityProcessor,
    MapDistributor,
    PoolPackingBatcher,
    RawItemProcessor,
)


class _IdDS(torch.utils.data.Dataset):
    def __init__(self, n):
        self._n = n

    def __len__(self):
        return self._n

    def __getitem__(self, idx):
        return {"id": torch.tensor(idx), "input_ids": torch.tensor([idx])}


def _build(seed=0):
    return CosmosDataLoader(
        distributor=MapDistributor(_IdDS(20), shuffle=False, seed=seed),
        processor=IdentityProcessor(),
        batch_size=1,
        num_workers=0,
    )


def test_resume_continues_without_dup_or_skip():
    cb = CosmosDataLoaderStateCallback()
    loader = _build()
    it = iter(loader)
    seen_ids = []
    for _ in range(5):
        b = next(it)
        cb._update_state_from_batch(b)
        seen_ids.append(b["id"].item())
    assert seen_ids == [0, 1, 2, 3, 4]

    state = cb.state_dict()
    assert state[0]["index"] == 4
    cb2 = CosmosDataLoaderStateCallback()
    cb2.load_state_dict(state)

    loader2 = _build()
    it2 = iter(loader2)  # one iterator: env-var fast-forward happens once, then continues
    resumed = [next(it2)["id"].item() for _ in range(3)]
    assert resumed == [5, 6, 7]


@pytest.mark.parametrize("cut", [1, 3, 6, 7])
def test_exact_map_resume_preserves_prefetched_worker_order(cut, monkeypatch):
    def build(rank):
        return CosmosDataLoader(
            distributor=MapDistributor(_IdDS(12), seed=42),
            processor=IdentityProcessor(),
            batcher=PoolPackingBatcher(max_tokens=16, pool_size=4, max_batch_size=1),
            parallel_dims=SimpleNamespace(dp_coord=(rank, 2)),
            num_workers=2,
            prefetch_factor=3,
            exact_map_resume=True,
        )

    def trace(batch):
        return tuple(batch[key].tolist() for key in ("id", "sample_worker_id", "sample_epoch", "sample_index"))

    sample_ids = []
    for rank in range(2):
        loader = build(rank)
        it = iter(loader)
        cb = CosmosDataLoaderStateCallback()
        prefix = []
        for batch in islice(it, cut):
            cb._update_state_from_batch(batch)
            prefix.append(trace(batch))
        tail = [trace(batch) for batch in islice(it, 8)]
        del it, loader

        with monkeypatch.context() as env:
            # Register the keys with monkeypatch so it restores the parent
            # environment even on failure (workers pop only their copies).
            for worker in cb.state:
                for field in ("EPOCH", "INDEX"):
                    key = f"COSMOS_DL_STATE_WORKER_{worker}_{field}"
                    env.setenv(key, os.environ.get(key, "0"))
            CosmosDataLoaderStateCallback().load_state_dict(cb.state_dict())
            resumed = build(rank)
            resumed.set_start_iteration(cut)
            rng = torch.get_rng_state()
            actual = [trace(batch) for batch in islice(resumed, 8)]
            del resumed
        assert torch.equal(rng, torch.get_rng_state())
        assert actual == tail
        sample_ids.extend(record[0][0] for record in (prefix + actual)[:6])
    assert sorted(sample_ids) == list(range(12))


def test_contiguous_multisample_batches_resume_without_dup_or_skip():
    callback = CosmosDataLoaderStateCallback()
    loader = CosmosDataLoader(
        distributor=MapDistributor(_IdDS(20), shuffle=False),
        processor=IdentityProcessor(),
        batcher=ContiguousBatcher(max_batch_size=4),
        num_workers=0,
    )
    first = next(iter(loader))
    callback._update_state_from_batch(first)

    assert first["id"].tolist() == [0, 1, 2, 3]
    assert callback.state_dict()[0]["index"] == 3

    resumed_callback = CosmosDataLoaderStateCallback()
    resumed_callback.load_state_dict(callback.state_dict())
    resumed_loader = CosmosDataLoader(
        distributor=MapDistributor(_IdDS(20), shuffle=False),
        processor=IdentityProcessor(),
        batcher=ContiguousBatcher(max_batch_size=4),
        num_workers=0,
    )

    assert next(iter(resumed_loader))["id"].tolist() == [4, 5, 6, 7]


def test_contiguous_batch_crossing_epochs_stamps_last_stream_cursor():
    callback = CosmosDataLoaderStateCallback()
    loader = CosmosDataLoader(
        distributor=MapDistributor(_IdDS(2), shuffle=False),
        processor=IdentityProcessor(),
        batcher=ContiguousBatcher(max_batch_size=4),
        num_workers=0,
    )

    first = next(iter(loader))
    callback._update_state_from_batch(first)

    assert first["id"].tolist() == [0, 1, 0, 1]
    assert first["sample_epoch"].tolist() == [1, 1, 1, 1]
    assert first["sample_index"].tolist() == [1, 1, 1, 1]
    assert callback.state_dict()[0] == {"epoch": 1, "index": 1}

    resumed_callback = CosmosDataLoaderStateCallback()
    resumed_callback.load_state_dict(callback.state_dict())
    resumed_loader = CosmosDataLoader(
        distributor=MapDistributor(_IdDS(2), shuffle=False),
        processor=IdentityProcessor(),
        batcher=ContiguousBatcher(max_batch_size=4),
        num_workers=0,
    )
    resumed = next(iter(resumed_loader))

    assert resumed["id"].tolist() == [0, 1, 0, 1]
    assert resumed["sample_epoch"].tolist() == [3, 3, 3, 3]
    assert resumed["sample_index"].tolist() == [1, 1, 1, 1]


def test_contiguous_batcher_sequence_ceiling_preserves_fixed_batch_size():
    batcher = ContiguousBatcher(max_batch_size=3, max_tokens=4)
    samples = iter(
        [
            {"id": 0, "input_ids": [1, 2]},
            {"id": 1, "input_ids": [1, 2, 3, 4]},
            {"id": 2, "input_ids": [1]},
        ]
    )
    assert [[item["id"] for item in batch] for batch in batcher.batches(samples)] == [
        [0, 1, 2]
    ]


def test_contiguous_batcher_rejects_sample_over_sequence_ceiling():
    batcher = ContiguousBatcher(max_batch_size=2, max_tokens=3)
    with pytest.raises(ValueError, match="exceeds max_tokens"):
        list(batcher.batches(iter([{"input_ids": [1, 2, 3, 4]}])))


def test_map_distributor_normalizes_environment_style_seed_string():
    distributor = MapDistributor(_IdDS(4), shuffle=True, seed="42")

    assert distributor._seed == 42
    first = [item["id"].item() for item in islice(distributor.stream(0, 1, 0, 1), 4)]
    second = [
        item["id"].item() for item in islice(MapDistributor(_IdDS(4), shuffle=True, seed=42).stream(0, 1, 0, 1), 4)
    ]
    assert first == second


class _ConcurrentIdentityProcessor(RawItemProcessor):
    def __init__(self, participants: int):
        self._barrier = threading.Barrier(participants, timeout=2)
        self._lock = threading.Lock()
        self.active = 0
        self.peak = 0

    def process(self, item):
        with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        self._barrier.wait()
        with self._lock:
            self.active -= 1
        return item


def test_processing_threads_preserve_order_and_run_concurrently():
    processor = _ConcurrentIdentityProcessor(participants=4)
    loader = CosmosDataLoader(
        distributor=MapDistributor(_IdDS(8), shuffle=False),
        processor=processor,
        batch_size=1,
        num_workers=0,
        processing_threads="4",
    )

    batches = list(islice(loader, 4))

    assert [batch["id"].item() for batch in batches] == [0, 1, 2, 3]
    assert processor.peak == 4


def test_processing_threads_rejects_zero():
    with pytest.raises(ValueError, match="processing_threads"):
        CosmosDataLoader(
            distributor=MapDistributor(_IdDS(1), shuffle=False),
            processor=IdentityProcessor(),
            batch_size=1,
            processing_threads=0,
        )


def test_spawn_prefetch_is_enabled_only_with_workers():
    worker_loader = CosmosDataLoader(
        distributor=MapDistributor(_IdDS(4), shuffle=False),
        processor=IdentityProcessor(),
        batch_size=1,
        num_workers="1",
        prefetch_factor="2",
        persistent_workers=True,
        multiprocessing_context="spawn",
    )
    assert worker_loader.num_workers == 1
    assert worker_loader.prefetch_factor == 2
    assert worker_loader.persistent_workers is True
    assert worker_loader.multiprocessing_context.get_start_method() == "spawn"

    inline_loader = CosmosDataLoader(
        distributor=MapDistributor(_IdDS(4), shuffle=False),
        processor=IdentityProcessor(),
        batch_size=1,
        num_workers=0,
        prefetch_factor=2,
        persistent_workers=True,
        multiprocessing_context="spawn",
    )
    assert inline_loader.num_workers == 0
    assert inline_loader.prefetch_factor is None
    assert inline_loader.persistent_workers is False
    assert inline_loader.multiprocessing_context is None
