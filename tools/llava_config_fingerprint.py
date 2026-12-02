#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Emit the performance-relevant, host-independent part of a resolved SFT config.

Two runs that are meant to be the same configuration must produce byte-identical
JSON. Absolute paths (model snapshot, Parquet directory, output roots) are
normalized, so the comparison is about settings rather than filesystem layout.
"""

import argparse
import json

from omegaconf import OmegaConf

TRAINER_KEYS = (
    "distributed_parallelism",
    "grad_accum_iter",
    "logging_iter",
    "max_iter",
    "run_validation",
    "seed",
)
CHECKPOINT_KEYS = (
    "dcp_async_mode_enabled",
    "keys_to_skip_loading",
    "load_training_state",
    "save_iter",
    "strict_resume",
)


def normalize(value):
    if OmegaConf.is_config(value) or OmegaConf.is_list(value):
        return normalize(OmegaConf.to_container(value, resolve=True))
    if isinstance(value, dict):
        return {key: normalize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [normalize(item) for item in value]
    if isinstance(value, str) and value.startswith("/"):
        return "<ABS_PATH>"
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="resolved config.yaml written by the run")
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    trainer = {key: OmegaConf.select(cfg, f"trainer.{key}", default="<missing>") for key in TRAINER_KEYS}
    checkpoint = {key: OmegaConf.select(cfg, f"checkpoint.{key}", default="<missing>") for key in CHECKPOINT_KEYS}
    selected = {
        "model.config": OmegaConf.to_container(cfg.model.config, resolve=True),
        "optimizer": OmegaConf.to_container(cfg.optimizer, resolve=True),
        "scheduler": OmegaConf.to_container(cfg.scheduler, resolve=True),
        "dataloader_train": OmegaConf.to_container(cfg.dataloader_train, resolve=True),
        "trainer": trainer,
        "checkpoint": checkpoint,
    }
    print(json.dumps(normalize(selected), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
