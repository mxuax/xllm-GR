#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Stepwise Stage1 logits drift: HF vs xLLM baseline / graph / chunked.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLLM_ROOT="${ROOT_DIR}/../vllm-gr-v2-xms"
DATA_DIR="${DATA_DIR:-${VLLM_ROOT}/data/OpenOneRec-RecIF/benchmark_data}"
MODEL="${1:-OpenOneRec/OneRec-1.7B}"
SAMPLE_ID="${2:-2}"
GPU="${GPU:-7}"
MAX_STEPS="${MAX_STEPS:-16}"
WARMUP_STEPS="${WARMUP_STEPS:-8}"
TOPK="${TOPK:-8}"
CONFIGS="${CONFIGS:-baseline,cuda_graph,chunked_prefill,graph_and_chunked}"
XLLM_DOCKER="${XLLM_DOCKER:-gallant_elgamal}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/compare_results/engine_logits_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${OUT_DIR}"

find_libxllm() {
  local candidate
  for candidate in \
    "${ROOT_DIR}/build/xllm/core/server/libxllm.so" \
    "${ROOT_DIR}/build/libxllm.so" \
    "${ROOT_DIR}/build/xllm/libxllm.so" \
    "${ROOT_DIR}"/build/lib.*/xllm/libxllm.so; do
    if [[ -f "${candidate}" ]]; then
      echo "${candidate}"
      return 0
    fi
  done
  return 1
}

LIB_PATH="$(find_libxllm || true)"
if [[ -z "${LIB_PATH}" ]]; then
  echo "libxllm.so not found; build xLLM first." >&2
  exit 1
fi

REPORT="${OUT_DIR}/engine_logits_sample_${SAMPLE_ID}.json"
echo "[debug] sample=${SAMPLE_ID} gpu=${GPU} report=${REPORT}"

run_py() {
  local -a cmd=(
    python3 -m benchmarks.openonerec.debug_engine_logits
    --model "${MODEL}"
    --data-dir "${DATA_DIR}"
    --sample-id "${SAMPLE_ID}"
    --max-steps "${MAX_STEPS}"
    --warmup-steps "${WARMUP_STEPS}"
    --topk "${TOPK}"
    --configs "${CONFIGS}"
    --lib-path "${LIB_PATH}"
    --gpu 0
    --output "${REPORT}"
  )
  if command -v docker >/dev/null 2>&1 && docker ps --format '{{.Names}}' | grep -qx "${XLLM_DOCKER}"; then
    docker exec "${XLLM_DOCKER}" bash -lc "
      cd '${ROOT_DIR}' &&
      export LD_LIBRARY_PATH='$(dirname "${LIB_PATH}")':\${LD_LIBRARY_PATH:-} &&
      export CUDA_VISIBLE_DEVICES='${GPU}' &&
      ${cmd[*]}
    "
  else
    cd "${ROOT_DIR}"
    export LD_LIBRARY_PATH="$(dirname "${LIB_PATH}"):${LD_LIBRARY_PATH:-}"
    CUDA_VISIBLE_DEVICES="${GPU}" "${cmd[@]}"
  fi
}

run_py
echo "[debug] Done: ${REPORT}"
