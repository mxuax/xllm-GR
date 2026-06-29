#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# 4-GPU parallel fair compare: vLLM on GPU 4+5, xLLM on GPU 6+7 (single-GPU jobs).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/compare_results/fair_4gpu_parallel_$(date +%Y%m%d_%H%M%S)}"

export GRID_MODE="${GRID_MODE:-inflight}"
export PARALLEL_MODE=1
export VLLM_GPU_POOL="${VLLM_GPU_POOL:-4,5}"
export XLLM_GPU_POOL="${XLLM_GPU_POOL:-6,7}"
export VLLM_GPU="${VLLM_GPU:-4}"
export XLLM_GPU="${XLLM_GPU:-6}"
export OUT_DIR

echo "[4gpu-parallel] OUT_DIR=${OUT_DIR}"
echo "[4gpu-parallel] vLLM GPUs: ${VLLM_GPU_POOL} | xLLM GPUs: ${XLLM_GPU_POOL}"
echo "[4gpu-parallel] GRID_MODE=${GRID_MODE}"

exec bash "${ROOT_DIR}/scripts/perf_fair_compare_vllm_xllm.sh"
