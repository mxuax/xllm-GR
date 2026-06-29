#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Validate xLLM OpenOneRec CB: sync accuracy baseline + async inflight perf.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

MODEL="${MODEL:-}"
DATA_DIR="${DATA_DIR:-}"
DEVICES="${DEVICES:-cuda:0}"
NUM_BEAMS="${NUM_BEAMS:-32}"
MAX_SAMPLES="${MAX_SAMPLES:-16}"
WARMUP="${WARMUP:-4}"
INFLIGHT="${INFLIGHT:-8}"
LIB_PATH="${LIB_PATH:-}"

if [[ -z "${MODEL}" || -z "${DATA_DIR}" ]]; then
  echo "Set MODEL and DATA_DIR env vars before running." >&2
  exit 1
fi

COMMON=(
  --model "${MODEL}"
  --data-dir "${DATA_DIR}"
  --devices "${DEVICES}"
  --num-beams "${NUM_BEAMS}"
  --max-samples "${MAX_SAMPLES}"
  --warmup "${WARMUP}"
  --enable-thinking
)

LIB_ARG=()
if [[ -n "${LIB_PATH}" ]]; then
  LIB_ARG=(--lib-path "${LIB_PATH}")
fi

echo "== Sync baseline (disable async) =="
python3 benchmarks/openonerec/run_benchmark.py \
  "${COMMON[@]}" \
  "${LIB_ARG[@]}" \
  --disable-async-openonerec \
  --openonerec-max-inflight 1 \
  --output /tmp/xllm_onerec_sync_validate.json

echo "== Async CB inflight=${INFLIGHT} =="
python3 benchmarks/openonerec/run_benchmark.py \
  "${COMMON[@]}" \
  "${LIB_ARG[@]}" \
  --openonerec-max-inflight "${INFLIGHT}" \
  --rec-worker-max-concurrency 4 \
  --output "/tmp/xllm_onerec_async_inflight_${INFLIGHT}.json"

echo "Done. Compare pass@k in /tmp/xllm_onerec_*.json"
