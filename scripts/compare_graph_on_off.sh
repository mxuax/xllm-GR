#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Paired 254-sample A/B: CUDA graph OFF vs ON (same runner, dump predictions).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLLM_ROOT="${ROOT_DIR}/../vllm-gr-v2-xms"
DATA_DIR="${DATA_DIR:-${VLLM_ROOT}/data/OpenOneRec-RecIF/benchmark_data}"
MAX_SAMPLES="${MAX_SAMPLES:-254}"
GPU="${GPU:-7}"
XLLM_DOCKER="${XLLM_DOCKER:-gallant_elgamal}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/compare_results/compare_graph_ab_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${OUT_DIR}/predictions"

find_libxllm() {
  local c
  for c in \
    "${ROOT_DIR}/build/xllm/core/server/libxllm.so" \
    "${ROOT_DIR}/build/libxllm.so" \
    "${ROOT_DIR}/build/xllm/libxllm.so" \
    "${ROOT_DIR}"/build/lib.*/xllm/libxllm.so; do
    [[ -f "${c}" ]] && echo "${c}" && return 0
  done
  return 1
}

LIB_PATH="$(find_libxllm || true)"
[[ -n "${LIB_PATH}" ]] || { echo "libxllm.so not found" >&2; exit 1; }

run_mode() {
  local mode="$1"
  local gflags
  if [[ "${mode}" == "off" ]]; then
    gflags="--no-enable-cuda-graph --no-enable-chunked-prefill"
  else
    gflags="--enable-cuda-graph --no-enable-chunked-prefill"
  fi
  local -a cmd=(
    python3 -m benchmarks.openonerec.run_benchmark
    --model OpenOneRec/OneRec-1.7B
    --data-dir "${DATA_DIR}"
    --max-samples "${MAX_SAMPLES}"
    --warmup 2
    --enable-thinking
    --num-beams 16
    --max-thinking-tokens 1000
    --temperature 0.0
    --gpu-memory-utilization 0.5
    --lib-path "${LIB_PATH}"
    ${gflags}
    --dump-predictions
    --predictions-dir "${OUT_DIR}/predictions"
    --output "${OUT_DIR}/xllm_graph_${mode}.json"
  )
  if docker ps --format '{{.Names}}' | grep -qx "${XLLM_DOCKER}"; then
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

echo "[graph-ab] OUT=${OUT_DIR}"
run_mode off
run_mode on

cd "${ROOT_DIR}"
python3 -m benchmarks.openonerec.compare_graph_on_off \
  --graph-off "${OUT_DIR}/predictions/xllm_openonerec_graph_off_predictions.jsonl" \
  --graph-on "${OUT_DIR}/predictions/xllm_openonerec_graph_on_predictions.jsonl" \
  --output "${OUT_DIR}/graph_on_off_compare.json"

echo "[graph-ab] Done: ${OUT_DIR}/graph_on_off_compare.json"
