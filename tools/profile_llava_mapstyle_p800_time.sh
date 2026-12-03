#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
# Time-mode XProfiler trace for the LLaVA map-style recipe.
#
# Unlike the daemon script, this starts `xprofiler -t SECS` after the training
# loop reaches a chosen step. It does not use cudaProfilerStart or --sync, so it
# is the low-perturbation cross-check for the daemon-run shares.
set -uo pipefail
RUN_TAG=${1:?usage: profile_llava_mapstyle_p800_time.sh <run_tag> [hydra overrides...]}
shift || true
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PROF=${XPROFILER_ROOT:-/home/xprofiler-Linux_x86_64-2.0.2.13}
: "${DATASET_PATH:?set DATASET_PATH}"
: "${MODEL_PATH:?set MODEL_PATH}"
: "${XPU_DEVS:=8,9,10,11,12,13,14,15}"
: "${MAX_ITER:=10}"
: "${START_AFTER_STEP:=3}"
: "${TIME_SECS:=15}"
: "${DATASET_ROWS:=4000}"
: "${PROFILE_ROOT:=${OUTPUT_ROOT:-$REPO/output/llava_mapstyle_p800_profile}}"
: "${MASTER_PORT:=50124}"

OUT="$PROFILE_ROOT/${RUN_TAG}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
cd "$REPO"
LOG="$OUT/train_stdout.log"

env -u XPU_ENABLE_PROFILER_TRACING -u XPU_TRACING_OUTPUT_NAME -u XPUTX_RUN_MODE -u XPUTX_LISTEN_ADDR \
    CUDA_VISIBLE_DEVICES="$XPU_DEVS" CUDA_DEVICE_ORDER=OAM_ID \
    DATASET_PATH="$DATASET_PATH" MODEL_PATH="$MODEL_PATH" DATASET_ROWS="$DATASET_ROWS" \
    OUTPUT_ROOT="$OUT" NPROC_PER_NODE=8 MASTER_PORT="$MASTER_PORT" \
    RUN_NAME="$RUN_TAG" MAX_ITER="$MAX_ITER" SAVE_ITER=9999 LOG_FILENAME=profile.log \
    COSMOS_SKIP_FINAL_CHECKPOINT=1 \
    bash examples/launch_sft_llava_ov_mapstyle_dataloader_p800.sh "$@" > "$LOG" 2>&1 &
TPID=$!

ready=0
for _ in $(seq 1 300); do
    if grep -q "Iteration ${START_AFTER_STEP}:" "$LOG"; then ready=1; break; fi
    kill -0 "$TPID" 2>/dev/null || break
    sleep 1
done
if [[ "$ready" != "1" ]]; then
    echo "[time-prof] training did not reach iteration ${START_AFTER_STEP}; see $LOG" >&2
    wait "$TPID"
    exit 1
fi

"$PROF/bin/xprofiler" --xpu="$XPU_DEVS" --time="$TIME_SECS" --report \
    --report-csv-file="$OUT/xprofiler.report.csv" --cpu --gzip -r500 -b 4096 \
    -e "$OUT" > "$OUT/xprofiler.log" 2>&1
XPID=$?
echo "[time-prof] xprofiler exit=$XPID"

wait "$TPID"; RC=$?
echo "[time-prof] train exit=$RC"
{
    echo "run_tag: $RUN_TAG"
    echo "out: $OUT"
    echo "env: CUDA_VISIBLE_DEVICES=$XPU_DEVS CUDA_DEVICE_ORDER=OAM_ID (training); no XPU client env"
    echo "xprofiler: $PROF/bin/xprofiler --xpu=$XPU_DEVS --time=$TIME_SECS --report --report-csv-file=$OUT/xprofiler.report.csv --cpu --gzip -r500 -b 4096 -e $OUT"
    echo "start_after_step: $START_AFTER_STEP"
    echo "overrides: $*"
    echo "train_exit: $RC"
} > "$OUT/profile_cmd.txt"

if [[ -f "$OUT/xprofiler.report.csv" ]]; then
    python tools/xprofiler_report.py "$OUT/xprofiler.report.csv" > "$OUT/report_analysis.txt" 2>&1 || true
fi
TRACE=$(find "$OUT" -maxdepth 1 -name 'xprofiler.*.gz' -print -quit)
if [[ -n "$TRACE" ]]; then
    python tools/xprofiler_trace.py "$TRACE" > "$OUT/trace_analysis.txt" 2>&1 || true
fi
ls -lh "$OUT"
exit "$RC"
