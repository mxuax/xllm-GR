#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Deprecated: use perf_sweep_vllm_xllm.sh with SKIP_VLLM=1 RUN_ONLY=xllm_chunk_*.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/compare_results/perf_4gpu_036_$(date +%Y%m%d_%H%M%S)}"
export OUT_DIR SKIP_VLLM=1 XLLM_PIPELINE_INFLIGHT="${XLLM_PIPELINE_INFLIGHT:-16}"

echo "[deprecated] rerun_xllm_4gpu_036.sh -> perf_sweep_vllm_xllm.sh SKIP_VLLM=1" >&2
RUN_ONLY=xllm_chunk_on XLLM_GPU=6 bash "${ROOT_DIR}/scripts/perf_sweep_vllm_xllm.sh"
RUN_ONLY=xllm_chunk_off XLLM_GPU=7 bash "${ROOT_DIR}/scripts/perf_sweep_vllm_xllm.sh"

source "${ROOT_DIR}/scripts/openonerec/benchmark_common.sh"
openonerec_rebuild_manifest "${OUT_DIR}"
cd "${ROOT_DIR}"
python3 -m benchmarks.openonerec.summarize_perf_sweep \
  --manifest "${OUT_DIR}/manifest.json" \
  --output "${OUT_DIR}/summary.md"
echo "[rerun] Done: ${OUT_DIR}/summary.md"
