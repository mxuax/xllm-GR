#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Profile Stage1 latency breakdown for vLLM and xLLM OpenOneRec.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLLM_ROOT="${ROOT_DIR}/../vllm-gr-v2-xms"

MODEL="${1:-OpenOneRec/OneRec-1.7B}"
MAX_SAMPLES="${2:-32}"
VLLM_GPU="${VLLM_GPU:-5}"
XLLM_GPU="${XLLM_GPU:-7}"
PROFILE_DIR="${PROFILE_DIR:-${ROOT_DIR}/compare_results/profile_$(date +%Y%m%d_%H%M%S)}"
DATA_DIR="${VLLM_ROOT}/data/OpenOneRec-RecIF/benchmark_data"
PYTHON_BIN="${PYTHON_BIN:-/home/fq9hpsac/fq9hpsacuser04/miniforge3/envs/vllm-gr/bin/python}"
XLLM_DOCKER="${XLLM_DOCKER:-gallant_elgamal}"

mkdir -p "${PROFILE_DIR}"

find_libxllm() {
  for c in "${ROOT_DIR}/build/xllm/core/server/libxllm.so" "${ROOT_DIR}/build/libxllm.so"; do
    [[ -f "${c}" ]] && echo "${c}" && return 0
  done
  return 1
}

LIB_PATH="$(find_libxllm)"
[[ -n "${LIB_PATH}" ]] || { echo "libxllm.so not found" >&2; exit 1; }

echo "[profile] output: ${PROFILE_DIR}"

echo "[profile] vLLM with profiling..."
(
  cd "${VLLM_ROOT}"
  CUDA_VISIBLE_DEVICES="${VLLM_GPU}" "${PYTHON_BIN}" -m benchmarks.perf_accuracy_v2.run_benchmark \
    --model "${MODEL}" \
    --data-dir "${DATA_DIR}" \
    --task product \
    --runners openonerec \
    --max-samples "${MAX_SAMPLES}" \
    --warmup 2 \
    --enable-thinking \
    --num-beams 16 \
    --max-thinking-tokens 1000 \
    --temperature 0.0 \
    --top-p 1.0 \
    --top-k -1 \
    --stage1-repetition-penalty 1.0 \
    --gpu-memory-utilization 0.5 \
    --batch-size 1 \
    --enable-profiling \
    --profiling-level full \
    --profiling-output "${PROFILE_DIR}/vllm" \
    --output "${PROFILE_DIR}/vllm_report.json"
)

echo "[profile] xLLM with profiling..."
docker exec "${XLLM_DOCKER}" bash -lc "
  cd '${ROOT_DIR}' &&
  export LD_LIBRARY_PATH='$(dirname "${LIB_PATH}")':\${LD_LIBRARY_PATH:-} &&
  export CUDA_VISIBLE_DEVICES='${XLLM_GPU}' &&
  python3 -m benchmarks.openonerec.run_benchmark \
    --model '${MODEL}' \
    --model-path '${MODEL}' \
    --data-dir '${DATA_DIR}' \
    --task product \
    --max-samples '${MAX_SAMPLES}' \
    --warmup 2 \
    --enable-thinking \
    --num-beams 16 \
    --max-thinking-tokens 1000 \
    --temperature 0.0 \
    --top-p 1.0 \
    --top-k -1 \
    --stage1-repetition-penalty 1.0 \
    --gpu-memory-utilization 0.5 \
    --batch-size 1 \
    --devices cuda:0 \
    --lib-path '${LIB_PATH}' \
    --enable-profiling \
    --profiling-level full \
    --profiling-output '${PROFILE_DIR}/xllm' \
    --output '${PROFILE_DIR}/xllm_report.json'
"

echo "[profile] done: ${PROFILE_DIR}"
