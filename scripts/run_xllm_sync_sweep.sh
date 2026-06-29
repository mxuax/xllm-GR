#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Deprecated: use perf_sweep_vllm_xllm.sh SKIP_VLLM=1 with sync flags in xllm runner.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/compare_results/xllm_sync_sweep_$(date +%Y%m%d_%H%M%S)}"
export OUT_DIR SKIP_VLLM=1

echo "[deprecated] run_xllm_sync_sweep.sh -> use perf_multigpu or run_benchmark --disable-async-openonerec" >&2
mkdir -p "${OUT_DIR}"
LIB_PATH="${LIB_PATH:-$("${ROOT_DIR}/scripts/openonerec/benchmark_common.sh" 2>/dev/null || true)}"
source "${ROOT_DIR}/scripts/openonerec/benchmark_common.sh"
LIB_PATH="$(openonerec_find_libxllm)"

run_sync() {
  local tag="$1" gpu="$2" chunked="$3"
  CUDA_VISIBLE_DEVICES="${gpu}" python3 -m benchmarks.openonerec.run_benchmark \
    --model OpenOneRec/OneRec-1.7B --model-path OpenOneRec/OneRec-1.7B \
    --data-dir "${OPENONEREC_DATA_DIR}" --task product --devices cuda:0 \
    --max-samples 254 --warmup 16 --enable-thinking --num-beams 32 \
    --max-thinking-tokens 1000 --gpu-memory-utilization 0.9 \
    --rec-worker-max-concurrency 4 --disable-async-openonerec \
    --pipeline-max-inflight 1 --lib-path "${LIB_PATH}" \
    --enable-cuda-graph --max-tokens-per-chunk-for-prefill 1024 \
    --no-enable-prefix-cache "${chunked}" \
    --output "${OUT_DIR}/xllm_sync_chunk_${tag}.json"
}

cd "${OPENONEREC_ROOT_DIR}"
run_sync on 6 --enable-chunked-prefill
run_sync off 7 --no-enable-chunked-prefill
openonerec_rebuild_manifest "${OUT_DIR}"
python3 -m benchmarks.openonerec.summarize_perf_sweep \
  --manifest "${OUT_DIR}/manifest.json" --output "${OUT_DIR}/summary.md"
echo "[sync] Done: ${OUT_DIR}/summary.md"
