# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import pytest
import torch

from cosmos_framework.configs.base.reasoner.experiment.dataflow_roles import VLMCollator
from cosmos_framework.runtime.device import to

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _sample(ids, labels):
    return {
        "input_ids": torch.tensor(ids),
        "labels": torch.tensor(labels),
        "token_mask": torch.tensor([x != -100 for x in labels]),
        "attention_mask": torch.ones(len(ids), dtype=torch.bool),
        "pad_token_id": 0,
        "ignore_index": -100,
    }


def test_cpu_telemetry_is_opt_in_and_preserves_batch():
    # The first sample contains a valid token equal to pad_token_id.
    samples = [_sample([1, 0, 3], [1, -100, 3]), _sample([4, 5], [-100, 5])]
    baseline = VLMCollator().collate(samples)
    batch = VLMCollator(cpu_telemetry=True).collate(samples)
    fields = {"content_tokens": 5, "supervised_tokens": 2, "seq_max_len": 3, "sum_len_sq": 13}
    assert set(batch) - set(baseline) == set(fields)
    for key, value in baseline.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(batch[key], value), key
        else:
            assert batch[key] == value, key
    for key, value in fields.items():
        assert type(batch[key]) is int
        assert batch[key] == value
    assert batch["content_tokens"] == int(batch["attention_mask"].sum())
    assert batch["supervised_tokens"] == int((batch["labels"][:, 1:] != -100).sum())
    assert batch["input_ids"].shape == (2, 16)
    assert to(fields, device="cpu") == fields


def test_cpu_telemetry_already_collated_passthrough():
    batch = {"collated": True}
    assert VLMCollator(cpu_telemetry=True).collate([batch]) is batch
