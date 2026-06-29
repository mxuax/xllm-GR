#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Per-stage kernel profiling: vLLM + xLLM (nsys preferred; torch.profiler fallback).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLLM_ROOT="${ROOT_DIR}/../vllm-gr-v2-xms"

MODEL="${1:-OpenOneRec/OneRec-1.7B}"
MAX_SAMPLES="${2:-8}"
MAX_THINKING="${MAX_THINKING:-300}"
VLLM_GPU="${VLLM_GPU:-5}"
XLLM_GPU="${XLLM_GPU:-7}"
XLLM_DOCKER="${XLLM_DOCKER:-gallant_elgamal}"
PYTHON_BIN="${PYTHON_BIN:-/home/fq9hpsac/fq9hpsacuser04/miniforge3/envs/vllm-gr/bin/python}"
CONDA_LIB="$(dirname "$(dirname "${PYTHON_BIN}")")/lib"
NSYS_BIN="${NSYS_BIN:-}"
if [[ -z "${NSYS_BIN}" ]]; then
  if command -v nsys >/dev/null 2>&1; then
    NSYS_BIN="$(command -v nsys)"
  elif [[ -x /opt/nvidia/nsight-systems/bin/nsys ]]; then
    NSYS_BIN="/opt/nvidia/nsight-systems/bin/nsys"
  fi
fi
DATA_DIR="${VLLM_ROOT}/data/OpenOneRec-RecIF/benchmark_data"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/compare_results/kernel_profile_$(date +%Y%m%d_%H%M%S)}"

LIB_PATH="${ROOT_DIR}/build/xllm/core/server/libxllm.so"
[[ -f "${LIB_PATH}" ]] || { echo "missing ${LIB_PATH}" >&2; exit 1; }

mkdir -p "${OUT_DIR}"

echo "[kernel-profile] output=${OUT_DIR}"

run_vllm_profile() {
  local stage="$1"
  local label="vllm_${stage}"
  echo "[kernel-profile] vLLM ${stage} (GPU ${VLLM_GPU})..."
  mkdir -p "${OUT_DIR}/${label}"
  local prof_args=(
    --framework vllm --stage "${stage}"
    --model "${MODEL}" --data-dir "${DATA_DIR}"
    --max-samples "${MAX_SAMPLES}" --max-thinking-tokens "${MAX_THINKING}"
    --warmup 1 --output-dir "${OUT_DIR}/${label}"
  )
  if [[ -n "${NSYS_BIN}" ]]; then
    LD_LIBRARY_PATH="${CONDA_LIB}:${LD_LIBRARY_PATH:-}" \
    PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES="${VLLM_GPU}" \
      "${NSYS_BIN}" profile --force-overwrite=true --trace=cuda,nvtx,osrt \
        --sample=none --cpuctxsw=none \
        -o "${OUT_DIR}/${label}/${label}" \
        "${PYTHON_BIN}" "${ROOT_DIR}/benchmarks/openonerec/profile_stages_kernels.py" \
        "${prof_args[@]}"
  else
    LD_LIBRARY_PATH="${CONDA_LIB}:${LD_LIBRARY_PATH:-}" \
    PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}" CUDA_VISIBLE_DEVICES="${VLLM_GPU}" \
      "${PYTHON_BIN}" "${ROOT_DIR}/benchmarks/openonerec/profile_stages_kernels.py" \
      "${prof_args[@]}" --torch-profiler
  fi
}

if [[ "${SKIP_VLLM:-0}" != "1" ]]; then
  run_vllm_profile stage1
  run_vllm_profile stage2
else
  echo "[kernel-profile] SKIP_VLLM=1, skipping vLLM profiling"
fi

run_xllm_nsys() {
  local stage="$1"
  local label="xllm_${stage}"
  echo "[kernel-profile] xLLM ${stage} nsys (GPU ${XLLM_GPU})..."
  docker exec "${XLLM_DOCKER}" bash -lc "
    set -euo pipefail
    cd '${ROOT_DIR}'
    export LD_LIBRARY_PATH='$(dirname "${LIB_PATH}")':\${LD_LIBRARY_PATH:-}
    export CUDA_VISIBLE_DEVICES='${XLLM_GPU}'
    export PYTHONPATH='${ROOT_DIR}:\${PYTHONPATH:-}'
    mkdir -p '${OUT_DIR}/${label}'
    if [[ -n '${NSYS_BIN}' ]]; then
      '${NSYS_BIN}' profile --force-overwrite=true --trace=cuda,nvtx,osrt \
        --sample=none --cpuctxsw=none \
        -o '${OUT_DIR}/${label}/${label}' \
        python3 '${ROOT_DIR}/benchmarks/openonerec/profile_stages_kernels.py' \
          --framework xllm --stage ${stage} \
          --model '${MODEL}' --data-dir '${DATA_DIR}' \
          --max-samples ${MAX_SAMPLES} --max-thinking-tokens ${MAX_THINKING} --warmup 1 \
          --lib-path '${LIB_PATH}' \
          --output-dir '${OUT_DIR}/${label}'
    else
      python3 -m benchmarks.openonerec.profile_stages_kernels \
        --framework xllm --stage ${stage} \
        --model '${MODEL}' --data-dir '${DATA_DIR}' \
        --max-samples ${MAX_SAMPLES} --max-thinking-tokens ${MAX_THINKING} --warmup 1 \
        --lib-path '${LIB_PATH}' \
        --output-dir '${OUT_DIR}/${label}'
    fi
  "
}

if [[ "${SKIP_XLLM:-0}" != "1" ]]; then
  run_xllm_nsys stage1
  run_xllm_nsys stage2
else
  echo "[kernel-profile] SKIP_XLLM=1, skipping xLLM profiling"
fi

echo "[kernel-profile] analyzing traces..."
if [[ -n "${NSYS_BIN}" ]]; then
  docker exec "${XLLM_DOCKER}" bash -lc "
    export NSYS_BIN='${NSYS_BIN}'
    export PYTHONPATH='${ROOT_DIR}:\${PYTHONPATH:-}'
    python3 '${ROOT_DIR}/benchmarks/openonerec/analyze_kernel_traces.py' \
      --input-dir '${OUT_DIR}' \
      --topk 15 \
      --output '${OUT_DIR}/kernel_summary.md'
  "
else
  PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}" "${PYTHON_BIN}" "${ROOT_DIR}/benchmarks/openonerec/analyze_kernel_traces.py" \
    --input-dir "${OUT_DIR}" \
    --topk 15 \
    --output "${OUT_DIR}/kernel_summary.md"
fi

echo "[kernel-profile] done: ${OUT_DIR}"
