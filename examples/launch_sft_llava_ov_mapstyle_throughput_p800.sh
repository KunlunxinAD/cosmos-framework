#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

# Throughput-mode launcher for the LLaVA-OneVision map-style recipe.
#
# This is a NEW BASELINE, not the exact-resume default:
#   * PoolPackingBatcher(max_batch_size=2) -> 2 samples/rank/step
#   * exact_map_resume=false / require_exact_resume=false
#   * one dataset epoch = 250 optimizer steps; LR cycle = 250, warmup = 500
#     -> step 250 LR = 0.525x base, matching the exact-resume default at
#     step 500 (1000-step warmup).
#   * Stable full-epoch default: AC_MODE=full -> 250-step epoch validated:
#     2.798 s/step, 5.718 samples/s (+49%), 40.87 GiB (also fits A800 80 GB);
#     one-epoch final-50 loss 0.5200 vs 0.5337 for the exact-resume default.
#   * AC_MODE=none is the max-speed 24-step variant (2.467 s/step, 6.486
#     samples/s, 86.14 GiB) but OOMed at step 29 of a 250-step epoch
#     (80.6 GiB allocated + 4.2 GiB request). Do not use it for long runs
#     without a memory fix.
# Loss is not step-comparable with the exact-resume default because batch
# composition/padding changes; compare one-epoch final loss and throughput.
# XPU-only knobs are gated on xpu-smi below.

set -eu
: "${DATASET_PATH:?set DATASET_PATH to the local ai2d(gpt4v) parquet directory}"
: "${MODEL_PATH:?set MODEL_PATH to a local Qwen3-VL-8B-Instruct snapshot}"
: "${CUDA_VISIBLE_DEVICES:?explicitly select your allocated devices}"
: "${NPROC_PER_NODE:=8}"
: "${RUN_NAME:=llava_ov_mapstyle_throughput_p800_$(date +%Y%m%d_%H%M%S)}"
: "${MASTER_PORT:=50016}"
: "${OUTPUT_ROOT:=output/llava_ov_mapstyle_p800_throughput}"
: "${LOG_FILENAME:=$RUN_NAME.log}"
# Current default P800 configuration (500-step epoch, 2026-11-26):
#   AC=none + FSDP_NOSHARD_ALL=1 + FAST_MATH=1 + VISION_THREE_PIECE=1
#   + COMM_OPT=1 + REDUCE_BF16=1 + XBLAS_BF16=1
#   -> 2.079 s/step, 3.848 samples/s, 57.61 GiB allocated.
#   Loss vs the COMM_OPT default: 500-step MAE 0.0022, max 0.0270, final-50
#   +0.0004, Pearson r 0.9993; vs the exact baseline add fast-math mean
#   0.005/max 0.028.
# Historical baseline is AC=full + FSDP_NOSHARD_ALL=0 (4.604 s/step, 23.59 GiB).
# Revert with:
#   AC_MODE=full FSDP_NOSHARD_ALL=0 FAST_MATH=0 VISION_THREE_PIECE=0 COMM_OPT=0 \
#   REDUCE_BF16=0 XBLAS_BF16=0
: "${AC_MODE:=full}"
: "${FSDP_NOSHARD_ALL:=1}"
case "$AC_MODE" in
    none|full|selective) ;;
    *) echo "ERROR: AC_MODE must be none|full|selective" >&2; exit 1 ;;
esac
case "$FSDP_NOSHARD_ALL" in
    0|1) ;;
    *) echo "ERROR: FSDP_NOSHARD_ALL must be 0 or 1" >&2; exit 1 ;;
esac
export FSDP_NOSHARD_ALL
# XPU fast-math bundle (accepted 2026-11-26): faster SiLU/division/bf16 rounding.
# Measured 3.394-3.397 s/step vs 3.4846 without it (-2.5%), loss mean |delta|
# 0.005 and max 0.028 over steps 9-24 (no non-finite values). Revert with
# FAST_MATH=0 to get the exact-loss 3.4846 s/step configuration.
: "${FAST_MATH:=1}"
case "$FAST_MATH" in
    0|1) ;;
    *) echo "ERROR: FAST_MATH must be 0 or 1" >&2; exit 1 ;;
esac
if [[ "$FAST_MATH" == "1" ]]; then
    export XDNN_USE_FAST_SWISH=1
    export XDNN_USE_FAST_GELU=1
    export XDNN_FAST_DIV_SCALAR=true
    export XPUAPI_SDNN_BF16_ROUND_MODE=3
fi
# PR #39 vision three-piece (ported 2026-11-26): CPU visual indexing, host
# vision cu_seqlens, eager vision RoPE. Loss-neutral over 24 steps / 192
# rank-steps (max |delta| 0.0 vs baseline). Eager RoPE needs XMLIR's preserved
# original function, so all three are enabled only on Kunlun hosts. Revert
# with VISION_THREE_PIECE=0.
: "${VISION_THREE_PIECE:=1}"
case "$VISION_THREE_PIECE" in
    0|1) ;;
    *) echo "ERROR: VISION_THREE_PIECE must be 0 or 1" >&2; exit 1 ;;
esac
if [[ "$VISION_THREE_PIECE" == "1" ]] && command -v xpu-smi >/dev/null 2>&1; then
    export COSMOS_QWEN3VL_VISUAL_INDEX=1
    export COSMOS_QWEN3VL_VISION_HOST_CU_SEQLENS=1
    export COSMOS_QWEN3VL_VISION_ROPE_EAGER=1
fi
# PR #39 sparse/chunked CE (evaluated 2026-11-26): -0.62% on the 3.376
# baseline but +1.9 GiB peak and a deterministic gradient change (loss mean
# 0.0031/max 0.0141 over 192 rank-steps, grad-norm differences up to 61%).
# Opt-in only until a 500-step convergence + downstream check. Revert with
# CHUNKED_CE=0.
: "${CHUNKED_CE:=0}"
case "$CHUNKED_CE" in
    0|1) ;;
    *) echo "ERROR: CHUNKED_CE must be 0 or 1" >&2; exit 1 ;;
esac
if [[ "$CHUNKED_CE" == "1" ]]; then
    export COSMOS_TORCH_CHUNKED_CE_TOKENS="${CHUNKED_CE_TOKENS:-4096}"
fi
# Loss-exact communication/tuning stack (measured 2026-11-26): fast RMSNorm
# + BKCL 8 clusters -> 2.928-2.931 s/step vs 3.376 (-13.2%), loss 0.0, peak
# 57.14 GiB. Kunlun-only; revert with COMM_OPT=0.
: "${COMM_OPT:=1}"
case "$COMM_OPT" in
    0|1) ;;
    *) echo "ERROR: COMM_OPT must be 0 or 1" >&2; exit 1 ;;
esac
if [[ "$COMM_OPT" == "1" ]] && command -v xpu-smi >/dev/null 2>&1; then
    export USE_FAST_RMS_LAYER_NORM=1
    export BKCL_MAX_CLUSTERS=8
fi
# BF16 gradient reduce-scatter (math-changing, now default): -24% on top of
# the 3.376 default; with COMM_OPT -> 2.13 s/step. Validated over a 500-step
# epoch: loss MAE 0.0022/max 0.027 vs the FP32-reduce default, final-50
# +0.0004, no non-finite (step 1 is bit-identical; divergence starts step 2).
# Revert with REDUCE_BF16=0.
: "${REDUCE_BF16:=1}"
case "$REDUCE_BF16" in
    0|1) ;;
    *) echo "ERROR: REDUCE_BF16 must be 0 or 1" >&2; exit 1 ;;
esac
# XBLAS bf16 GEMM (forward math-changing, now default): -2.3% on top of
# REDUCE_BF16+COMM_OPT (2.083 vs 2.130); step-1 loss differs, 500-step MAE
# 0.0022 vs the COMM_OPT default. Both -> 2.079 s/step, -28.8% vs the
# previous default. Revert with XBLAS_BF16=0.
: "${XBLAS_BF16:=1}"
case "$XBLAS_BF16" in
    0|1) ;;
    *) echo "ERROR: XBLAS_BF16 must be 0 or 1" >&2; exit 1 ;;
esac
if [[ "$XBLAS_BF16" == "1" ]] && command -v xpu-smi >/dev/null 2>&1; then
    export XBLAS_GEMM_COMPUTE_TYPE=bf16
fi
TOML_FILE=examples/toml/sft_config/llava_ov_mapstyle_dataloader.toml

if [[ ${NNODES:-1} != 1 ]]; then
    echo "This recipe launcher supports single-node FSDP only" >&2
    exit 1
fi

DATASET_PATH=$(realpath "$DATASET_PATH")
export LLAVA_OV_LOCAL_DATA_DIR="$DATASET_PATH"
MODEL_PATH=$(realpath "$MODEL_PATH")
OUTPUT_ROOT=$(realpath -m "$OUTPUT_ROOT")
IMAGINAIRE_OUTPUT_ROOT=$(realpath -m "${IMAGINAIRE_OUTPUT_ROOT:-$OUTPUT_ROOT}")
[[ -f "$MODEL_PATH/config.json" ]] || { echo "Missing $MODEL_PATH/config.json" >&2; exit 1; }
compgen -G "$DATASET_PATH/train-*.parquet" >/dev/null || { echo "Missing train-*.parquet" >&2; exit 1; }
if [[ -n "${RESUME_FROM_CKPT:-}" ]]; then
    RESUME_FROM_CKPT=$(realpath "$RESUME_FROM_CKPT")
    latest="$IMAGINAIRE_OUTPUT_ROOT/cosmos_oss_alignment/vlm_llava_ov_demo/$RUN_NAME/checkpoints/latest_checkpoint.txt"
    if [[ -e "$latest" ]]; then
        echo "Choose a new RUN_NAME for explicit resume (existing latest checkpoint would take priority)" >&2
        exit 1
    fi
    for component in model optim scheduler trainer; do
        [[ -f "$RESUME_FROM_CKPT/$component/.metadata" ]] || { echo "Missing checkpoint $component metadata" >&2; exit 1; }
    done
    for ((rank = 0; rank < NPROC_PER_NODE; rank++)); do
        [[ -f "$RESUME_FROM_CKPT/dataloader/rank_$rank.pkl" ]] || { echo "Missing checkpoint loader state for rank $rank" >&2; exit 1; }
    done
fi

# Default to PCI order; a profiling wrapper may set OAM_ID so XProfiler
# device ids line up with the ranks it traces.
: "${CUDA_DEVICE_ORDER:=PCI_BUS_ID}"
export CUDA_DEVICE_ORDER
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 COSMOS_TRAINING=1 PYTHONHASHSEED=42
export TOKENIZERS_PARALLELISM=false
# Kunlun-only: ask the XPU cudart shim to skip dummy registration. NVIDIA CUDA
# does not read this variable, so leave it unset on A800/CUDA hosts.
if command -v xpu-smi >/dev/null 2>&1; then
    export CUDART_DUMMY_REGISTER=1
fi

TAIL_OVERRIDES=(
    "job.name=$RUN_NAME"
    "trainer.seed=42"
    "trainer.max_iter=${MAX_ITER:-250}"
    "checkpoint.save_iter=${SAVE_ITER:-100}"
    "checkpoint.dcp_async_mode_enabled=false"
    "checkpoint.load_path=${RESUME_FROM_CKPT:-}"
    "model.config.policy.backbone.model_name=$MODEL_PATH"
    "model.config.policy.attn_implementation=sdpa"
    "model.config.parallelism.data_parallel_shard_degree=$NPROC_PER_NODE"
    "model.config.parallelism.data_parallel_replicate_degree=1"
    "model.config.parallelism.fsdp_master_dtype=float32"
    "model.config.activation_checkpointing.mode=$AC_MODE"
    "dataloader_train.distributor.dataset.n=${DATASET_ROWS:-4000}"
    "dataloader_train.num_workers=${NUM_WORKERS:-2}"
    "dataloader_train.exact_map_resume=false"
    "trainer.callbacks.dataloader_state.require_exact_resume=false"
    "dataloader_train.batcher.max_batch_size=2"
    "scheduler.cycle_lengths=[250]"
    "scheduler.warm_up_steps=[500]"
)
if [[ -n "${RESUME_FROM_CKPT:-}" ]]; then
    TAIL_OVERRIDES+=("checkpoint.load_training_state=true")
fi
if [[ "$REDUCE_BF16" == "1" ]] && command -v xpu-smi >/dev/null 2>&1; then
    TAIL_OVERRIDES+=("model.config.parallelism.fsdp_reduce_dtype=bfloat16")
fi
TAIL_OVERRIDES+=("$@")
source "$(dirname "${BASH_SOURCE[0]}")/_sft_launcher_common.sh"
