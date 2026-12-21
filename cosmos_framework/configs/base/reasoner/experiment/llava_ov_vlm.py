# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""VLM training on lmms-lab/LLaVA-OneVision-Data via CosmosDataLoader.

Self-contained — inlines the Phase 2 VLMModel/FSDP2 base (formerly the
``pre_exp012_000_phase2_vlm_smoke_4gpu_8b`` smoke recipe in
``pre_exp012_phase2_vlm_smoke.py``) and replaces the dataloader with the
OSS-facing CosmosDataLoader + four-role dataflow pattern. Hydra defaults
below pin the VLM model (``vlm_fsdp`` / ``qwen3_vl_8b_instruct``), the
checkpoint backend, and callbacks.

The dataset is loaded in streaming mode from the HuggingFace Hub so no local
download is required.  Each record is converted from ShareGPT conversation
format to the OpenAI message format expected by Qwen3-VL's processor, then
tokenized in the DataLoader worker via ``processor.apply_chat_template``.

Resume semantics
----------------
The streaming HF dataset is a ``datasets.IterableDataset``, which
CosmosDataLoader's IterableDistributor flags with no stateful resume
(streaming has no meaningful position to record). On checkpoint save the
dataloader shard stores placeholder ``(epoch=0, index=0)`` per worker.
When resuming with ``checkpoint.load_training_state=true``:

  - model / optim / scheduler / trainer state restore correctly (iter
    counter, optimizer momentum, LR schedule position all continue).
  - dataloader stream position does NOT restore; the streamed dataset
    re-yields from the beginning, so the first N resumed iters see the
    same samples as the first N iters of the original run.

For a true position-stateful resume, swap the data_source to a map-style
dataset (``load_dataset(..., streaming=False)``).

Usage (smoke test)::

    torchrun --nproc_per_node=4 --master_port=12344 -m cosmos_framework.scripts.train \\
        --config=cosmos_framework/configs/base/reasoner/config.py -- \\
        experiment=pre_exp012_llava_ov \\
        "model.config.policy.backbone.model_name=/path/to/Siglip2-Qwen3-1.7B-BF16-Alignment" \\
        trainer.max_iter=10 trainer.logging_iter=1 \\
        job.wandb_mode=disabled ckpt_type=dummy

See ``launch_vlm_llava_ov.sh`` for a ready-to-run shell script.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

from hydra.core.config_store import ConfigStore

from cosmos_framework.utils.lazy_config import LazyCall as L
from cosmos_framework.utils.lazy_config import LazyDict
from cosmos_framework.data.generator.dataflow import (
    CosmosDataLoader,
    IterableDistributor,
    MapDistributor,
    PoolPackingBatcher,
)
from cosmos_framework.data.reasoner.processors.factory import build_processor
from cosmos_framework.contracts.training import IGNORE_INDEX
from cosmos_framework.configs.base.reasoner.experiment.dataflow_roles import VLMProcessor, VLMCollator
from cosmos_framework.callbacks.cosmos_dataloader_state import CosmosDataLoaderStateCallback
from cosmos_framework.configs.base.reasoner.experiment.llava_ov_batch_plan import build_llava_ov_dataloader
from cosmos_framework.callbacks.llava_mapstyle_probe import LLaVAMapstyleProbe

cs = ConfigStore.instance()


# ---------------------------------------------------------------------------
# LLaVA-OneVision-Data source factory
#
# Loads lmms-lab/LLaVA-OneVision-Data in streaming mode so no local download
# is needed.  streaming=True returns an IterableDataset which CosmosDataLoader
# wraps directly via IterableDistributor.
# ---------------------------------------------------------------------------


def _resolve_local_llava_ov_parquet_files(local_dir: str, subset: str, split: str) -> list[str]:
    """Resolve local parquet shard files for LLaVA-OneVision-Data."""
    base = Path(local_dir)
    if not base.is_dir():
        raise FileNotFoundError(f"LLAVA_OV_LOCAL_DATA_DIR does not exist or is not a directory: {local_dir}")
    candidate_dir = base / subset if (base / subset).is_dir() else base
    parquet_files = sorted(str(p) for p in candidate_dir.glob(f"{split}*.parquet"))
    if not parquet_files:
        parquet_files = sorted(str(p) for p in candidate_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found for split={split!r} under {candidate_dir}")
    return parquet_files


def get_llava_ov_streaming(
    subset: str = "si",
    split: str = "train",
) -> Any:
    """Load lmms-lab/LLaVA-OneVision-Data as a streaming HuggingFace IterableDataset.

    Args:
        subset: Dataset config/subset name.  ``"si"`` (single-image, ~1M samples)
            is the standard choice; pass any valid config name from the Hub.
        split: Dataset split (default ``"train"``).

    Returns:
        A streaming ``datasets.IterableDataset`` whose items have keys:
        ``id``, ``image``, ``conversations`` (ShareGPT format).
        With LLAVA_OV_DEFER_IMAGE_DECODE=1, images remain encoded until
        VLMProcessor decodes the selected samples.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("pip install datasets to use lmms-lab/LLaVA-OneVision-Data") from exc

    local_dir = os.environ.get("LLAVA_OV_LOCAL_DATA_DIR", "").strip()
    if local_dir:
        parquet_files = _resolve_local_llava_ov_parquet_files(local_dir, subset, split)
        ds = load_dataset(
            "parquet",
            data_files={split: parquet_files},
            split=split,
            streaming=True,
        )
    else:
        ds = load_dataset(
            "lmms-lab/LLaVA-OneVision-Data",
            name=subset,
            split=split,
            streaming=True,
        )
    # Opt-in: newer HF Datasets versions can decode PIL images and encode them
    # back into Arrow during filter(), even for rows later discarded by the
    # distributor. Keep encoded images until VLMProcessor._decode_image.
    if os.environ.get("LLAVA_OV_DEFER_IMAGE_DECODE", "0") == "1":
        from datasets import Image as HFImage

        image_feature = (ds.features or {}).get("image")
        if isinstance(image_feature, HFImage):
            image_feature = copy.copy(image_feature)
            image_feature.decode = False
            ds = ds.cast_column("image", image_feature)
    # Pre-filter to remove records without an image or conversations so
    # sft_process_sample never receives unparseable samples (the packing
    # engine does not tolerate None returns from the processor).
    return ds.filter(lambda x: x.get("image") is not None and len(x.get("conversations") or []) >= 2)


# ---------------------------------------------------------------------------
# Map-style data source factory (for the resumable variant below)
#
# Loads a subset as a real on-disk ``datasets.Dataset`` (streaming=False —
# random-access), filters it, and caps it to ``n`` rows so ``MapDistributor``
# can checkpoint exact ``(epoch, index)`` positions per worker.
# ---------------------------------------------------------------------------


def get_llava_ov_map(
    subset: str = "ai2d(gpt4v)",
    split: str = "train",
    n: int = 4000,
) -> Any:
    """Load a filtered LLaVA-OV subset as a real map-style ``datasets.Dataset``.

    Uses ``load_dataset(..., streaming=False)`` so the result is a genuine
    random-access (map-style) Dataset — exactly the case ``MapDistributor`` is
    built to shard + resume.  The subset is filtered to valid image/conversation
    rows and capped to ``n`` rows (via ``.select``) so a ``save_iter=100`` run
    saves/resumes well inside one epoch (mid-epoch resume, no epoch-wrap).

    Args:
        subset: Dataset config/subset name (e.g. ``"ai2d(gpt4v)"``).
        split: Dataset split (default ``"train"``).
        n: Max number of rows to keep after filtering.

    Returns:
        A ``datasets.Dataset`` (map-style) with columns from LLaVA-OV.
    """
    from datasets import Image, load_dataset

    local_dir = os.environ.get("LLAVA_OV_LOCAL_DATA_DIR", "").strip()
    if local_dir:
        parquet_files = _resolve_local_llava_ov_parquet_files(local_dir, subset, split)
        ds = load_dataset("parquet", data_files={split: parquet_files}, split=split, streaming=False)
    else:
        ds = load_dataset("lmms-lab/LLaVA-OneVision-Data", name=subset, split=split, streaming=False)
    # Keep encoded images until VLMProcessor runs in the loader worker.
    ds = ds.cast_column("image", Image(decode=False))
    ds = ds.filter(lambda x: x.get("image") is not None and len(x.get("conversations") or []) >= 2)
    if n is not None and n < len(ds):
        ds = ds.select(range(n))
    return ds


# ---------------------------------------------------------------------------
# Experiment registration
# ---------------------------------------------------------------------------


pre_exp012_llava_ov = LazyDict(
    dict(
        # Hydra defaults — inlined from the former pre_exp012_000_phase2_vlm_smoke_4gpu_8b
        # smoke recipe. data_train/data_val intentionally omitted because the
        # dataloader_train below is a self-contained CosmosDataLoader; pulling in
        # the smoke's s3 webdataset defaults would let storage_type schema bleed into
        # our CosmosDataLoader config.
        defaults=[
            {"override /checkpoint": "s3"},
            {"override /model": "vlm_fsdp"},
            {"override /vlm_policy": "qwen3_vl_8b_instruct"},
            {"override /callbacks": ["basic_vlm", "basic_log"]},
            "_self_",
        ],
        job=dict(
            name="pre_exp012_llava_ov_${now:%Y-%m-%d}_${now:%H-%M-%S}",
            group="vlm_llava_ov_demo",
            wandb_mode="disabled",
        ),
        trainer=dict(
            max_iter=10,
            logging_iter=1,
            run_validation=False,
            callbacks=dict(
                wandb=dict(log_train_loss_to_console=True),
            ),
        ),
        optimizer=dict(
            lr=1e-5,
            fused=True,
        ),
        model=dict(
            config=dict(
                # Phase 2 requires a trainable_params regex; ".*" = full fine-tune.
                freeze=dict(
                    trainable_params=[".*"],
                ),
                parallelism=dict(
                    data_parallel_shard_degree=4,
                    data_parallel_replicate_degree=-1,
                ),
            ),
        ),
        # Local-only mode: disable the parent's object-store IO and clear the
        # S3 credentials/bucket so maybe_download_hf_model_from_s3 falls back
        # to HuggingFace Hub (avoids opening credentials/s3_training.secret in
        # OSS smoke runs). Pattern mirrors vision_sft_nano.py.
        checkpoint=dict(
            # Don't save checkpoints during smoke runs.
            save_iter=100000,
            load_from_object_store=dict(enabled=False, credentials="", bucket=""),
            save_to_object_store=dict(enabled=False, credentials="", bucket=""),
        ),
        # Replace the S3 WebDataset-based dataloader with CosmosDataLoader
        # pointing at lmms-lab/LLaVA-OneVision-Data streamed from HuggingFace Hub,
        # wired through the four-role dataflow (IterableDistributor, VLMProcessor,
        # PoolPackingBatcher, VLMCollator).
        dataloader_train=L(build_llava_ov_dataloader)(
            distributor=L(IterableDistributor)(
                iterable=L(get_llava_ov_streaming)(subset="ai2d(gpt4v)", split="train"),
            ),
            processor=L(VLMProcessor)(
                processor=L(build_processor)(
                    tokenizer_type="${model.config.policy.backbone.model_name}",
                    # OSS smoke mode: route the processor download through the
                    # HF Hub fallback rather than the S3 default (which would
                    # try to open credentials/s3_training.secret).
                    config_variant="hf",
                ),
                ignore_index=IGNORE_INDEX,
            ),
            batcher=L(PoolPackingBatcher)(
                max_tokens=16000, pool_size=16, max_batch_size=1, long_threshold=6400,
            ),
            collator=L(VLMCollator)(cpu_telemetry=False),
            num_workers=2,
            plan_grad_accum_iter="${trainer.grad_accum_iter}",
            plan_context_parallel_shard_degree="${model.config.parallelism.context_parallel_shard_degree}",
        ),
        dataloader_val=None,
        # Suppress S3 uploads in callbacks (iter_speed.save_s3, param_count.save_s3,
        # wandb_*.save_s3 all interpolate from ${upload_reproducible_setup}). Mirrors
        # the VFM SFT experiments under cosmos/configs/base/experiment/sft/.
        upload_reproducible_setup=False,
    ),
    flags={"allow_objects": True},
)

cs.store(
    group="experiment",
    package="_global_",
    name="pre_exp012_llava_ov",
    node=pre_exp012_llava_ov,
)


# ---------------------------------------------------------------------------
# pre_exp012_llava_ov_mapstyle_dataloader — map-style, resumable variant.
#
# Identical to pre_exp012_llava_ov except it swaps the streaming
# IterableDistributor for a MapDistributor over a real on-disk Dataset
# (get_llava_ov_map, streaming=False), which gives exact per-worker (epoch,
# index) checkpoint/resume. It therefore also: wires the dataloader_state
# CosmosDataLoaderStateCallback (sets COSMOS_DL_STATE_* env vars on resume so
# MapDistributor fast-forwards), enables checkpoint saving (save_iter=100), and
# opts into exact worker dispatch on resume. The general recipe defaults to
# num_workers=0; the P800 launcher uses two workers per rank. Every other block
# is reused verbatim from pre_exp012_llava_ov.
# ---------------------------------------------------------------------------
pre_exp012_llava_ov_mapstyle_dataloader = copy.deepcopy(pre_exp012_llava_ov)
pre_exp012_llava_ov_mapstyle_dataloader.job.name = (
    "pre_exp012_llava_ov_mapstyle_dataloader_${now:%Y-%m-%d}_${now:%H-%M-%S}"
)
pre_exp012_llava_ov_mapstyle_dataloader.trainer.callbacks.dataloader_state = L(CosmosDataLoaderStateCallback)(
    require_exact_resume=True,
)
pre_exp012_llava_ov_mapstyle_dataloader.trainer.callbacks.mapstyle_probe = L(LLaVAMapstyleProbe)()
pre_exp012_llava_ov_mapstyle_dataloader.checkpoint.save_iter = 100
pre_exp012_llava_ov_mapstyle_dataloader.dataloader_train = L(CosmosDataLoader)(
    distributor=L(MapDistributor)(
        dataset=L(get_llava_ov_map)(subset="ai2d(gpt4v)", split="train", n=4000),
        shuffle=True,
        seed=42,
        name="",
    ),
    processor=L(VLMProcessor)(
        processor=L(build_processor)(
            tokenizer_type="${model.config.policy.backbone.model_name}",
            config_variant="hf",
        ),
        ignore_index=IGNORE_INDEX,
    ),
    batcher=L(PoolPackingBatcher)(
        max_tokens=16000, pool_size=16, max_batch_size=1, long_threshold=6400,
    ),
    collator=L(VLMCollator)(),
    num_workers=0,
    exact_map_resume=True,
)

cs.store(
    group="experiment",
    package="_global_",
    name="pre_exp012_llava_ov_mapstyle_dataloader",
    node=pre_exp012_llava_ov_mapstyle_dataloader,
)
