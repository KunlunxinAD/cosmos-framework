#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Collect a Kunlun XProfiler trace for the LLaVA map-style recipe on P800.
#
# Mirrors output/videophy2_sft_edge_p800/profile_nanostack/run_profile.sh:
#   xprofiler daemon + XPU tracing env + trainer.profiling.enable_nsys window.
# P800 has no working torch.profiler device timeline, so the XPU trace and
# report.csv are the primary artifacts.
#
# Usage:
#   DATASET_PATH=... MODEL_PATH=... tools/profile_llava_mapstyle_p800.sh <run_tag> [hydra overrides...]
#
# Common knobs:
#   XPU_DEVS=8,9,10,11,12,13,14,15   physical xpu-smi ids (must match CUDA_VISIBLE_DEVICES)
#   MAX_ITER=12 PROFILE_FREQ=12 PROFILE_WARMUP=0 PROFILE_ACTIVE=4
#   NVTX=1                            also emit forward/backward/optimizer NVTX ranges
#   NVTX_SYNC=0                       synchronize at phase boundaries (0 keeps overhead lower)
#   OUTPUT_ROOT=...                   default <repo>/output/llava_mapstyle_p800_profile
#
# P800 notes: the xprofiler daemon must see ALL devices, so do not export
# CUDA_VISIBLE_DEVICES before launching it. The training process uses
# CUDA_DEVICE_ORDER=OAM_ID so its ranks map to the same physical ids passed
# via --xpu. 1 GiB trace buffers overflow on this recipe; 4 GiB is the default.
set -uo pipefail

RUN_TAG=${1:?usage: profile_llava_mapstyle_p800.sh <run_tag> [hydra overrides...]}
shift || true
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PROF=${XPROFILER_ROOT:-/home/xprofiler-Linux_x86_64-2.0.2.13}
: "${DATASET_PATH:?set DATASET_PATH to the local ai2d(gpt4v) parquet dir}"
: "${MODEL_PATH:?set MODEL_PATH to the local Qwen3-VL-8B-Instruct snapshot}"
: "${XPU_DEVS:=8,9,10,11,12,13,14,15}"
: "${MAX_ITER:=12}"
: "${PROFILE_FREQ:=12}"
: "${PROFILE_WARMUP:=0}"
: "${PROFILE_ACTIVE:=4}"
: "${NVTX:=0}"
: "${NVTX_SYNC:=0}"
: "${DATASET_ROWS:=4000}"
: "${PROFILE_ROOT:=${OUTPUT_ROOT:-$REPO/output/llava_mapstyle_p800_profile}}"
: "${MASTER_PORT:=50117}"
: "${XPROF_SYNC:=1}"
: "${XPROF_XPUTX:=1}"
: "${XPROF_RES:=500}"
: "${XPROF_BUFFER:=4096}"

OUT="$PROFILE_ROOT/${RUN_TAG}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
existing=$(pgrep -x xprofiler | tr '\n' ' ')
if [[ -n "$existing" ]]; then
    echo "[prof] an xprofiler daemon is already running (pids: $existing); stop it first" >&2
    exit 1
fi
cd "$REPO"
rm -f /tmp/xprofiler.sock /tmp/xputx.sock

: "${DEVICE_ORDER:=OAM_ID}"
export CUDA_DEVICE_ORDER="$DEVICE_ORDER"
export XPU_ENABLE_PROFILER_TRACING=1
export XPU_TRACING_OUTPUT_NAME=/tmp/xprofiler.sock
export XPUTX_RUN_MODE=client
export XPUTX_LISTEN_ADDR=unix:/tmp/xputx.sock
export DATASET_PATH MODEL_PATH DATASET_ROWS NPROC_PER_NODE=8 MASTER_PORT
# Keep logs/config inside this profile run, not in a shared root.
export OUTPUT_ROOT="$OUT"

OVERRIDES=(
    "trainer.profiling.enable_nsys=true"
    "trainer.profiling.profile_freq=$PROFILE_FREQ"
    "trainer.profiling.profile_warmup=$PROFILE_WARMUP"
    "trainer.profiling.profile_active=$PROFILE_ACTIVE"
)
if [[ "$NVTX" == "1" ]]; then
    export NVTX_INJECTION64_PATH="$PROF/so/libxpuToolsExt.so"
    OVERRIDES+=(
        "+trainer.callbacks.nvtx._target_=cosmos_framework.utils.callback.NVTXCallback"
        "+trainer.callbacks.nvtx.synchronize=$NVTX_SYNC"
    )
fi
OVERRIDES+=("$@")

XFLAGS=(--cpu --gzip -r"$XPROF_RES" -b "$XPROF_BUFFER" -d --trace-count=1)
[[ "$XPROF_SYNC" == "1" ]] && XFLAGS+=(--sync)
[[ "$XPROF_XPUTX" == "1" ]] && XFLAGS+=(--xputx)
"$PROF/bin/xprofiler" --xpu="$XPU_DEVS" --report --report-csv-file="$OUT/xprofiler.report.csv" \
    "${XFLAGS[@]}" --socket-path=/tmp/ -e "$OUT" > "$OUT/xprofiler.log" 2>&1 &
XPID=$!
trap 'kill "$XPID" 2>/dev/null' EXIT
ready=0
for _ in $(seq 1 60); do [ -S /tmp/xprofiler.sock ] && { ready=1; break; }; sleep 1; done
if [[ "$ready" != "1" ]]; then
    echo "[prof] xprofiler socket missing; see $OUT/xprofiler.log" >&2
    kill "$XPID" 2>/dev/null
    exit 1
fi

CUDA_VISIBLE_DEVICES="$XPU_DEVS" RUN_NAME="$RUN_TAG" MAX_ITER="$MAX_ITER" SAVE_ITER=9999 LOG_FILENAME=profile.log \
    COSMOS_SKIP_FINAL_CHECKPOINT=1 \
    bash examples/launch_sft_llava_ov_mapstyle_dataloader_p800.sh "${OVERRIDES[@]}" \
    > "$OUT/train_stdout.log" 2>&1
RC=$?
echo "[prof] train exit=$RC"
if [[ "$RC" -ne 0 ]]; then
    kill "$XPID" 2>/dev/null
fi

for _ in $(seq 1 600); do kill -0 "$XPID" 2>/dev/null || break; sleep 1; done
kill "$XPID" 2>/dev/null

{
    echo "run_tag: $RUN_TAG"
    echo "out: $OUT"
    echo "env: CUDA_VISIBLE_DEVICES=$XPU_DEVS CUDA_DEVICE_ORDER=$DEVICE_ORDER XPU_ENABLE_PROFILER_TRACING=1 XPU_TRACING_OUTPUT_NAME=/tmp/xprofiler.sock XPUTX_RUN_MODE=client XPUTX_LISTEN_ADDR=unix:/tmp/xputx.sock NVTX=$NVTX"
    echo "xprofiler: $PROF/bin/xprofiler --xpu=$XPU_DEVS --report --report-csv-file=$OUT/xprofiler.report.csv ${XFLAGS[*]} --socket-path=/tmp/ -e $OUT"
    echo "train_overrides: ${OVERRIDES[*]}"
    echo "train_exit: $RC"
} > "$OUT/profile_cmd.txt"

if [[ -f "$OUT/xprofiler.report.csv" ]]; then
    python tools/xprofiler_report.py "$OUT/xprofiler.report.csv" > "$OUT/report_analysis.txt" 2>&1 || true
fi
TRACE=$(find "$OUT" -maxdepth 1 -name 'xprofiler.*.gz' -print -quit)
if [[ -n "$TRACE" ]]; then
    python tools/xprofiler_trace.py "$TRACE" > "$OUT/trace_analysis.txt" 2>&1 || true
fi

echo "[prof] artifacts:"
ls -lh "$OUT"
exit "$RC"
