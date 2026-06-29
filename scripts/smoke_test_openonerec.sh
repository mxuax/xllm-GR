#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

MODEL_PATH="${1:-OpenOneRec/OneRec-1.7B}"
DEVICES="${2:-cuda:0}"

# Smoke defaults (override via env).
SMOKE_MAX_SAMPLES="${SMOKE_MAX_SAMPLES:-1}"
SMOKE_MAX_THINKING_TOKENS="${SMOKE_MAX_THINKING_TOKENS:-128}"
SMOKE_NUM_BEAMS="${SMOKE_NUM_BEAMS:-2}"
SMOKE_TIMEOUT_MS="${SMOKE_TIMEOUT_MS:-1800000}"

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

echo "[smoke] Building xLLM shared library (CUDA) if needed..."
if ! find_libxllm >/dev/null; then
  python setup.py build --generate-so true
fi

LIB_PATH="$(find_libxllm || true)"
if [[ -z "${LIB_PATH}" ]]; then
  echo "libxllm.so not found after build (need: python setup.py build --generate-so true)" >&2
  exit 1
fi

find_recif_data_dir() {
  local candidate
  for candidate in \
    "${OPENONEREC_DATA_DIR:-}" \
    "${ROOT_DIR}/../vllm-gr-v2-xms/data/OpenOneRec-RecIF/benchmark_data" \
    "${ROOT_DIR}/../vllm-gr-xms/data/OpenOneRec-RecIF/benchmark_data" \
    "${ROOT_DIR}/data/OpenOneRec-RecIF/benchmark_data"; do
    if [[ -n "${candidate}" && -f "${candidate}/product/product_test.parquet" ]]; then
      echo "${candidate}"
      return 0
    fi
  done
  return 1
}

echo "[smoke] Checking Python benchmark dependencies..."
python -c "import pandas, pyarrow" 2>/dev/null || pip install -q -r benchmarks/openonerec/requirements.txt

DATA_DIR="$(find_recif_data_dir || true)"
if [[ -z "${DATA_DIR}" ]]; then
  cat >&2 <<EOF
RecIF benchmark data not found.
Expected: .../OpenOneRec-RecIF/benchmark_data/product/product_test.parquet

Download (requires HF login + dataset access approval):
  huggingface-cli login
  huggingface-cli download OpenOneRec/OpenOneRec-RecIF \\
    --repo-type dataset \\
    --include "benchmark_data/product/product_test.parquet" \\
    --local-dir data/OpenOneRec-RecIF

Or set OPENONEREC_DATA_DIR to an existing benchmark_data directory.
EOF
  exit 1
fi

export LD_LIBRARY_PATH="$(dirname "${LIB_PATH}"):${LD_LIBRARY_PATH:-}"

# Avoid stale benchmark processes holding GPU memory.
if pgrep -f "benchmarks.openonerec.run_benchmark" >/dev/null 2>&1; then
  echo "[smoke] Stopping stale OpenOneRec benchmark processes..."
  pkill -f "benchmarks.openonerec.run_benchmark" || true
  sleep 2
fi

echo "[smoke] Running xLLM OpenOneRec benchmark (max_samples=${SMOKE_MAX_SAMPLES}, beams=${SMOKE_NUM_BEAMS}, thinking=${SMOKE_MAX_THINKING_TOKENS}, rec_worker_max_concurrency=1)..."
python -m benchmarks.openonerec.run_benchmark \
  --model "${MODEL_PATH}" \
  --model-path "${MODEL_PATH}" \
  --data-dir "${DATA_DIR}" \
  --task product \
  --max-samples "${SMOKE_MAX_SAMPLES}" \
  --warmup 0 \
  --enable-thinking \
  --max-thinking-tokens "${SMOKE_MAX_THINKING_TOKENS}" \
  --num-beams "${SMOKE_NUM_BEAMS}" \
  --timeout-ms "${SMOKE_TIMEOUT_MS}" \
  --devices "${DEVICES}" \
  --lib-path "${LIB_PATH}" \
  --output results/smoke_xllm_onerec_report.json

echo "[smoke] OK: results/smoke_xllm_onerec_report.json"
