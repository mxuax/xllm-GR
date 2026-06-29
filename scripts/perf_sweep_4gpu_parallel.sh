#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Deprecated: use perf_sweep_vllm_xllm.sh with parallel GPU launch.
# Runs vLLM chunked on/off on GPU 4+5, xLLM chunked on/off on GPU 6+7.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/compare_results/perf_4gpu_$(date +%Y%m%d_%H%M%S)}"
export OUT_DIR SKIP_ACCURACY="${SKIP_ACCURACY:-0}"

echo "[deprecated] perf_sweep_4gpu_parallel.sh -> use perf_sweep_vllm_xllm.sh + RUN_ONLY" >&2
mkdir -p "${OUT_DIR}"

launch_vllm() {
  RUN_ONLY="$1" VLLM_GPU="$2" XLLM_GPU="$2" \
    bash "${ROOT_DIR}/scripts/perf_sweep_vllm_xllm.sh" > "${OUT_DIR}/${1}.launcher.log" 2>&1 &
  echo $! > "${OUT_DIR}/${1}.pid"
}

launch_vllm vllm_chunk_on 4
launch_vllm vllm_chunk_off 5
wait

for name in xllm_chunk_on xllm_chunk_off; do
  gpu=$([[ "${name}" == *on ]] && echo 6 || echo 7)
  RUN_ONLY="${name}" XLLM_GPU="${gpu}" VLLM_GPU="${gpu}" \
    bash "${ROOT_DIR}/scripts/perf_sweep_vllm_xllm.sh" > "${OUT_DIR}/${name}.launcher.log" 2>&1
done

source "${ROOT_DIR}/scripts/openonerec/benchmark_common.sh"
openonerec_rebuild_manifest "${OUT_DIR}"
cd "${ROOT_DIR}"
python3 -m benchmarks.openonerec.summarize_perf_sweep \
  --manifest "${OUT_DIR}/manifest.json" \
  --output "${OUT_DIR}/summary.md"
echo "[4gpu] Done: ${OUT_DIR}/summary.md"
