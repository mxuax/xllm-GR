#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Launch tune grid on hk01dgx036 (gallant_elgamal docker, GPU 6).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export XLLM_DOCKER="${XLLM_DOCKER:-gallant_elgamal}"
export XLLM_GPU="${XLLM_GPU:-6}"
export XLLM_DEVICES="${XLLM_DEVICES:-cuda:0}"
export FLASHINFER_OPS_PATH="${FLASHINFER_OPS_PATH:-/flashinfer_ops}"
export GRID_MODE="${GRID_MODE:-quick}"
export SKIP_ACCURACY="${SKIP_ACCURACY:-1}"
export NUM_BEAMS="${NUM_BEAMS:-32}"
export MAX_SAMPLES="${MAX_SAMPLES:-254}"
export WARMUP="${WARMUP:-16}"
export GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.9}"

# Phase 2 refine: set after quick run reads tune_summary.md
# export TUNE_CENTER_INFLIGHT=8
# export TUNE_CENTER_CONCURRENCY=32
# export TUNE_CENTER_WORKER=4
# export GRID_MODE=ablate

echo "[036-tune] GRID_MODE=${GRID_MODE} GPU=${XLLM_GPU} docker=${XLLM_DOCKER}"
bash "${ROOT_DIR}/scripts/perf_tune_openonerec_grid.sh" "$@"
