#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Fast chunked-prefill A/B on a small slice (graph + piecewise compile ON).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-${ROOT_DIR}/../vllm-gr-v2-xms/data/OpenOneRec-RecIF/benchmark_data}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/compare_results/debug_chunked_$(date +%Y%m%d_%H%M%S)}"
GPU="${GPU:-7}"
MAX_SAMPLES="${MAX_SAMPLES:-8}"
NUM_BEAMS="${NUM_BEAMS:-16}"
SAMPLE_OFFSET="${SAMPLE_OFFSET:-0}"
WARMUP="${WARMUP:-0}"
CHUNK="${CHUNK:-1024}"
PREFIX_CACHE="${PREFIX_CACHE:-false}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.9}"

find_libxllm() {
  local c
  for c in \
    "${ROOT_DIR}/build/lib.linux-x86_64-cpython-312/xllm/libxllm.so" \
    "${ROOT_DIR}"/build/lib.*/xllm/libxllm.so; do
    [[ -f "${c}" ]] && echo "${c}" && return 0
  done
  return 1
}

LIB_PATH="$(find_libxllm || true)"
[[ -n "${LIB_PATH}" ]] || { echo "libxllm.so not found; build first" >&2; exit 1; }

mkdir -p "${OUT_DIR}"

run_mode() {
  local tag="$1"
  local chunked="$2"
  local pred_dir="${OUT_DIR}/preds_${tag}"
  mkdir -p "${pred_dir}"
  local -a prefix_args=()
  if [[ "${PREFIX_CACHE}" == "false" ]]; then
    prefix_args+=(--no-enable-prefix-cache)
  fi
  echo "[debug-chunked] ${tag} chunked=${chunked} graph=ON n=${MAX_SAMPLES} offset=${SAMPLE_OFFSET}"
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "${XLLM_DOCKER:-gallant_elgamal}"; then
    docker exec "${XLLM_DOCKER:-gallant_elgamal}" bash -lc "
      cd '${ROOT_DIR}' &&
      export LD_LIBRARY_PATH='$(dirname "${LIB_PATH}")':\${LD_LIBRARY_PATH:-} &&
      export CUDA_VISIBLE_DEVICES='${GPU}' &&
      python3 -m benchmarks.openonerec.run_benchmark \
        --model OpenOneRec/OneRec-1.7B \
        --data-dir '${DATA_DIR}' \
        --max-samples '${MAX_SAMPLES}' \
        --sample-offset '${SAMPLE_OFFSET}' \
        --warmup '${WARMUP}' \
        --enable-thinking --num-beams "${NUM_BEAMS:-16}" \
        --max-thinking-tokens 1000 --temperature 0.0 \
        --gpu-memory-utilization '${GPU_MEMORY_UTILIZATION}' \
        --lib-path '${LIB_PATH}' \
        --enable-cuda-graph \
        --max-tokens-per-chunk-for-prefill '${CHUNK}' \
        \$( [[ '${chunked}' == true ]] && echo --enable-chunked-prefill || echo --no-enable-chunked-prefill ) \
        ${prefix_args[*]} \
        --dump-predictions --predictions-dir '${pred_dir}' \
        --output '${OUT_DIR}/${tag}.json'
    "
  else
    cd "${ROOT_DIR}"
    export LD_LIBRARY_PATH="$(dirname "${LIB_PATH}"):${LD_LIBRARY_PATH:-}"
    CUDA_VISIBLE_DEVICES="${GPU}" python3 -m benchmarks.openonerec.run_benchmark \
      --model OpenOneRec/OneRec-1.7B \
      --data-dir "${DATA_DIR}" \
      --max-samples "${MAX_SAMPLES}" \
      --sample-offset "${SAMPLE_OFFSET}" \
      --warmup "${WARMUP}" \
      --enable-thinking --num-beams "${NUM_BEAMS:-16}" \
      --max-thinking-tokens 1000 --temperature 0.0 \
      --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
      --lib-path "${LIB_PATH}" \
      --enable-cuda-graph \
      --max-tokens-per-chunk-for-prefill "${CHUNK}" \
      $( [[ "${chunked}" == true ]] && echo --enable-chunked-prefill || echo --no-enable-chunked-prefill ) \
      "${prefix_args[@]}" \
      --dump-predictions --predictions-dir "${pred_dir}" \
      --output "${OUT_DIR}/${tag}.json"
  fi
}

run_mode off false
run_mode on true

cd "${ROOT_DIR}"
python3 -m benchmarks.openonerec.compare_graph_on_off \
  --graph-off "${OUT_DIR}/preds_off/xllm_openonerec_graph_on_predictions.jsonl" \
  --graph-on "${OUT_DIR}/preds_on/xllm_openonerec_graph_on_predictions.jsonl" \
  --output "${OUT_DIR}/compare.json"

python3 - <<PY
import json
off = json.load(open("${OUT_DIR}/off.json"))
on = json.load(open("${OUT_DIR}/on.json"))
cmp = json.load(open("${OUT_DIR}/compare.json"))
acc = "xllm_openonerec"
off_p = off["accuracy"][acc]["pass@32"]
on_p = on["accuracy"][acc]["pass@32"]
print("OFF pass@32", off_p)
print("ON  pass@32", on_p)
print("delta pp", (on_p - off_p) * 100)
print("sid_top1_match", cmp["sid_top1_match_rate"])
print("stage1_match", cmp["stage1_text_exact_match_rate"])
PY

echo "[debug-chunked] Done: ${OUT_DIR}"
