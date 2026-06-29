#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Compare vLLM (vllm-gr-v2-xms) and xLLM OpenOneRec on aligned inputs/hparams.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLLM_ROOT="${ROOT_DIR}/../vllm-gr-v2-xms"

MODEL="${1:-OpenOneRec/OneRec-1.7B}"
MAX_SAMPLES="${2:-32}"
VLLM_GPU="${VLLM_GPU:-5}"
XLLM_GPU="${XLLM_GPU:-7}"
NUM_BEAMS="${NUM_BEAMS:-16}"
MAX_THINKING_TOKENS="${MAX_THINKING_TOKENS:-1000}"
WARMUP="${WARMUP:-2}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.5}"

PYTHON_BIN="${PYTHON_BIN:-/home/fq9hpsac/fq9hpsacuser04/miniforge3/envs/vllm-gr/bin/python}"
XLLM_DOCKER="${XLLM_DOCKER:-gallant_elgamal}"
XLLM_PYTHON="${XLLM_PYTHON:-python3}"
DATA_DIR="${VLLM_ROOT}/data/OpenOneRec-RecIF/benchmark_data"
COMPARE_BASE="${COMPARE_BASE:-${ROOT_DIR}/compare_results}"
_probe="${COMPARE_BASE}/.write_probe_$$"
if ! (mkdir -p "${COMPARE_BASE}" 2>/dev/null && touch "${_probe}" 2>/dev/null); then
  COMPARE_BASE="/tmp/xllm_openonerec_compare/${USER:-user}"
  mkdir -p "${COMPARE_BASE}"
else
  rm -f "${_probe}"
fi
COMPARE_DIR="${COMPARE_DIR:-${COMPARE_BASE}/compare_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${COMPARE_DIR}"
VLLM_REPORT="${COMPARE_DIR}/vllm_onerec_report.json"
XLLM_REPORT="${COMPARE_DIR}/xllm_onerec_report.json"
PRED_DIR="${COMPARE_DIR}/predictions"
COMPARE_MD="${COMPARE_DIR}/openonerec_compare.md"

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

mkdir -p "${COMPARE_DIR}"

echo "[compare] model=${MODEL} max_samples=${MAX_SAMPLES} beams=${NUM_BEAMS} thinking=${MAX_THINKING_TOKENS}"
echo "[compare] vLLM GPU=${VLLM_GPU}, xLLM GPU=${XLLM_GPU}, gpu_mem_util=${GPU_MEM_UTIL}"
echo "[compare] output dir: ${COMPARE_DIR}"

if [[ "${SKIP_VLLM:-0}" != "1" ]]; then
echo "[compare] Running vLLM baseline (vllm-gr)..."
(
  cd "${VLLM_ROOT}"
  CUDA_VISIBLE_DEVICES="${VLLM_GPU}" "${PYTHON_BIN}" -m benchmarks.perf_accuracy_v2.run_benchmark \
    --model "${MODEL}" \
    --data-dir "${DATA_DIR}" \
    --task product \
    --runners openonerec \
    --max-samples "${MAX_SAMPLES}" \
    --warmup "${WARMUP}" \
    --enable-thinking \
    --num-beams "${NUM_BEAMS}" \
    --max-thinking-tokens "${MAX_THINKING_TOKENS}" \
    --temperature 0.0 \
    --top-p 1.0 \
    --top-k -1 \
    --stage1-repetition-penalty 1.0 \
    --gpu-memory-utilization "${GPU_MEM_UTIL}" \
    --batch-size 1 \
    --dump-predictions \
    --prediction-topk "${NUM_BEAMS}" \
    --output "${VLLM_REPORT}"
  mkdir -p "${PRED_DIR}"
)
VLLM_PRED="${PRED_DIR}/openonerec_predictions.jsonl"
if [[ ! -f "${VLLM_PRED}" ]]; then
  echo "vLLM predictions not found at ${VLLM_PRED}" >&2
  exit 1
fi
else
  echo "[compare] SKIP_VLLM=1, reusing existing vLLM artifacts under ${COMPARE_DIR}"
  if [[ ! -f "${VLLM_REPORT}" ]]; then
    echo "Missing vLLM report: ${VLLM_REPORT}" >&2
    exit 1
  fi
fi

LIB_PATH="$(find_libxllm || true)"
if [[ -z "${LIB_PATH}" ]]; then
  echo "libxllm.so not found; build xLLM first." >&2
  exit 1
fi

run_xllm_benchmark() {
  local -a cmd=(
    "${XLLM_PYTHON}" -m benchmarks.openonerec.run_benchmark
    --model "${MODEL}"
    --model-path "${MODEL}"
    --data-dir "${DATA_DIR}"
    --task product
    --max-samples "${MAX_SAMPLES}"
    --warmup "${WARMUP}"
    --enable-thinking
    --num-beams "${NUM_BEAMS}"
    --max-thinking-tokens "${MAX_THINKING_TOKENS}"
    --temperature 0.0
    --top-p 1.0
    --top-k -1
    --stage1-repetition-penalty 1.0
    --gpu-memory-utilization "${GPU_MEM_UTIL}"
    --batch-size 1
    --devices "cuda:0"
    --lib-path "${LIB_PATH}"
    --timeout-ms 1800000
    --dump-predictions
    --predictions-dir "${PRED_DIR}"
    --prediction-topk "${NUM_BEAMS}"
    --output "${XLLM_REPORT}"
  )

  if command -v docker >/dev/null 2>&1 && docker ps --format '{{.Names}}' | grep -qx "${XLLM_DOCKER}"; then
    # Use workspace paths so host and container share reports/predictions.
    docker exec "${XLLM_DOCKER}" bash -lc "
      cd '${ROOT_DIR}' &&
      export LD_LIBRARY_PATH='$(dirname "${LIB_PATH}")':\${LD_LIBRARY_PATH:-} &&
      export CUDA_VISIBLE_DEVICES='${XLLM_GPU}' &&
      COMPARE_DIR='${COMPARE_DIR}' PRED_DIR='${PRED_DIR}' XLLM_REPORT='${XLLM_REPORT}' &&
      ${cmd[*]}
    "
  else
    cd "${ROOT_DIR}"
    export LD_LIBRARY_PATH="$(dirname "${LIB_PATH}"):${LD_LIBRARY_PATH:-}"
    CUDA_VISIBLE_DEVICES="${XLLM_GPU}" "${cmd[@]}"
  fi
}

echo "[compare] Running xLLM benchmark..."
run_xllm_benchmark

echo "[compare] Generating comparison report..."
(
  cd "${ROOT_DIR}"
  "${PYTHON_BIN}" -m benchmarks.openonerec.compare_with_vllm \
  --vllm-report "${VLLM_REPORT}" \
  --xllm-report "${XLLM_REPORT}" \
  --vllm-predictions "${PRED_DIR}/openonerec_predictions.jsonl" \
  --xllm-predictions "${PRED_DIR}/xllm_openonerec_predictions.jsonl" \
  --prediction-topk "${NUM_BEAMS}" \
  --output "${COMPARE_MD}"
  "${PYTHON_BIN}" -m benchmarks.openonerec.analyze_stage1_lengths \
    --vllm-predictions "${PRED_DIR}/openonerec_predictions.jsonl" \
    --xllm-predictions "${PRED_DIR}/xllm_openonerec_predictions.jsonl" \
    --model "${MODEL}" \
    --output "${COMPARE_DIR}/stage1_length_analysis.md"
)

echo "[compare] Done:"
echo "  report: ${COMPARE_MD}"
echo "  vLLM json: ${VLLM_REPORT}"
echo "  xLLM json: ${XLLM_REPORT}"
