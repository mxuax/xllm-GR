#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Large-scale vLLM vs xLLM perf sweep: large beam, high concurrency, chunked ON/OFF.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLLM_ROOT="${ROOT_DIR}/../vllm-gr-v2-xms"

MODEL="${MODEL:-OpenOneRec/OneRec-1.7B}"
DATA_DIR="${DATA_DIR:-${VLLM_ROOT}/data/OpenOneRec-RecIF/benchmark_data}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/compare_results/perf_sweep_$(date +%Y%m%d_%H%M%S)}"

VLLM_GPU="${VLLM_GPU:-5}"
XLLM_GPU="${XLLM_GPU:-7}"
NUM_BEAMS="${NUM_BEAMS:-32}"
MAX_SAMPLES="${MAX_SAMPLES:-254}"
WARMUP="${WARMUP:-16}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.9}"
MAX_THINKING_TOKENS="${MAX_THINKING_TOKENS:-1000}"

# vLLM continuous-batching pressure knobs
VLLM_BATCH_SIZE="${VLLM_BATCH_SIZE:-32}"
VLLM_INFLIGHT="${VLLM_INFLIGHT:-64}"
VLLM_PIPELINE_MODE="${VLLM_PIPELINE_MODE:-cb}"

# xLLM client submit + worker concurrency
XLLM_BATCH_SIZE="${XLLM_BATCH_SIZE:-32}"
XLLM_PIPELINE_INFLIGHT="${XLLM_PIPELINE_INFLIGHT:-16}"
XLLM_REC_WORKER_MAX_CONCURRENCY="${XLLM_REC_WORKER_MAX_CONCURRENCY:-4}"
XLLM_MAX_INFLIGHT="${XLLM_MAX_INFLIGHT:-16}"
CHUNK_SIZE="${CHUNK_SIZE:-1024}"

SKIP_VLLM="${SKIP_VLLM:-0}"
SKIP_XLLM="${SKIP_XLLM:-0}"
SKIP_ACCURACY="${SKIP_ACCURACY:-0}"
# RUN_ONLY: vllm_chunk_on | vllm_chunk_off | xllm_chunk_on | xllm_chunk_off | (empty=all sequential)
RUN_ONLY="${RUN_ONLY:-}"

PYTHON_BIN="${PYTHON_BIN:-/home/fq9hpsac/fq9hpsacuser04/miniforge3/envs/vllm-gr/bin/python}"
XLLM_DOCKER="${XLLM_DOCKER:-gallant_elgamal}"
XLLM_PYTHON="${XLLM_PYTHON:-python3}"

mkdir -p "${OUT_DIR}"

find_libxllm() {
  local candidate
  for candidate in \
    "${ROOT_DIR}/build/lib.linux-x86_64-cpython-312/xllm/libxllm.so" \
    "${ROOT_DIR}/build/xllm/core/server/libxllm.so" \
    "${ROOT_DIR}/build/libxllm.so" \
    "${ROOT_DIR}"/build/lib.*/xllm/libxllm.so; do
    [[ -f "${candidate}" ]] && echo "${candidate}" && return 0
  done
  return 1
}

LIB_PATH="$(find_libxllm || true)"
if [[ "${SKIP_XLLM}" != "1" && -z "${LIB_PATH}" ]]; then
  echo "libxllm.so not found; build xLLM first or set SKIP_XLLM=1" >&2
  exit 1
fi

echo "[perf-sweep] OUT_DIR=${OUT_DIR}"
echo "[perf-sweep] beams=${NUM_BEAMS} samples=${MAX_SAMPLES} warmup=${WARMUP} gpu_mem=${GPU_MEM_UTIL}"
echo "[perf-sweep] vLLM: gpu=${VLLM_GPU} bs=${VLLM_BATCH_SIZE} inflight=${VLLM_INFLIGHT} mode=${VLLM_PIPELINE_MODE}"
echo "[perf-sweep] xLLM: gpu=${XLLM_GPU} batch=${XLLM_BATCH_SIZE} inflight=${XLLM_PIPELINE_INFLIGHT} worker=${XLLM_REC_WORKER_MAX_CONCURRENCY}"

MANIFEST="${OUT_DIR}/manifest.json"
echo "[" > "${MANIFEST}"
manifest_first=1

append_manifest() {
  local label="$1"
  local path="$2"
  if [[ "${manifest_first}" -eq 0 ]]; then
    echo "," >> "${MANIFEST}"
  fi
  manifest_first=0
  printf '  {"label": "%s", "path": "%s"}' "${label}" "${path}" >> "${MANIFEST}"
}

run_vllm() {
  local tag="$1"
  local chunked="$2"
  local gpu="${3:-${VLLM_GPU}}"
  local report="${OUT_DIR}/vllm_${tag}.json"
  local pred_dir="${OUT_DIR}/preds_vllm_${tag}"
  local -a chunk_args=(--enable-chunked-prefill)
  if [[ "${chunked}" == "false" ]]; then
    chunk_args=(--no-enable-chunked-prefill)
  fi
  local -a perf_args=(--perf-mode --no-gate-a-enabled)
  local -a dump_args=()
  if [[ "${SKIP_ACCURACY}" != "1" ]]; then
    perf_args=()
    mkdir -p "${pred_dir}"
    dump_args+=(--dump-predictions --prediction-topk "${NUM_BEAMS}" --prediction-output-dir "${pred_dir}")
  fi

  echo "[perf-sweep] vLLM ${tag} chunked=${chunked} gpu=${gpu}"
  (
    cd "${VLLM_ROOT}"
    CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON_BIN}" -m benchmarks.perf_accuracy_v2.run_benchmark \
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
      --batch-size "${VLLM_BATCH_SIZE}" \
      --openonerec-pipeline-mode "${VLLM_PIPELINE_MODE}" \
      --v2-cb-max-inflight-requests "${VLLM_INFLIGHT}" \
      --no-v2-cb-adaptive-inflight-enabled \
      --k-values "1,${NUM_BEAMS}" \
      "${perf_args[@]}" \
      "${chunk_args[@]}" \
      --no-enable-prefix-caching \
      "${dump_args[@]}" \
      --output "${report}" \
      2>&1 | tee "${OUT_DIR}/vllm_${tag}.log"
  )
  append_manifest "vllm_${tag}" "${report}"
}

run_xllm() {
  local tag="$1"
  local chunked="$2"
  local gpu="${3:-${XLLM_GPU}}"
  local report="${OUT_DIR}/xllm_${tag}.json"
  local pred_dir="${OUT_DIR}/preds_xllm_${tag}"
  mkdir -p "${pred_dir}"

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
    --batch-size "${XLLM_BATCH_SIZE}"
    --pipeline-max-inflight "${XLLM_PIPELINE_INFLIGHT}"
    --rec-worker-max-concurrency "${XLLM_REC_WORKER_MAX_CONCURRENCY}"
    --lib-path "${LIB_PATH}"
    --timeout-ms 1800000
    --max-tokens-per-chunk-for-prefill "${CHUNK_SIZE}"
    --no-enable-prefix-cache
    --output "${report}"
  )
  if [[ "${XLLM_PIPELINE_INFLIGHT:-1}" -gt 1 ]]; then
    cmd+=(--no-enable-cuda-graph)
  else
    cmd+=(--enable-cuda-graph)
  fi
  if [[ "${chunked}" == "true" ]]; then
    cmd+=(--enable-chunked-prefill)
  else
    cmd+=(--no-enable-chunked-prefill)
  fi
  if [[ "${SKIP_ACCURACY}" != "1" ]]; then
    cmd+=(--dump-predictions --predictions-dir "${pred_dir}" --prediction-topk "${NUM_BEAMS}")
  fi

  local fi_ops="${FLASHINFER_OPS_PATH:-/flashinfer_ops}"
  echo "[perf-sweep] xLLM ${tag} chunked=${chunked} gpu=${gpu}"
  if command -v docker >/dev/null 2>&1 && docker ps --format '{{.Names}}' | grep -qx "${XLLM_DOCKER}"; then
    docker exec "${XLLM_DOCKER}" bash -lc "
      cd '${ROOT_DIR}' &&
      export LD_LIBRARY_PATH='$(dirname "${LIB_PATH}")':/usr/local/lib/python3.12/dist-packages/tvm_ffi/lib:\${LD_LIBRARY_PATH:-} &&
      export FLASHINFER_OPS_PATH='${fi_ops}' &&
      export CUDA_VISIBLE_DEVICES='${gpu}' &&
      export XLLM_MAX_INFLIGHT='${XLLM_PIPELINE_INFLIGHT}' &&
      ${cmd[*]} 2>&1 | tee '${OUT_DIR}/xllm_${tag}.log'
    "
  else
    cd "${ROOT_DIR}"
    export LD_LIBRARY_PATH="$(dirname "${LIB_PATH}"):/usr/local/lib/python3.12/dist-packages/tvm_ffi/lib:${LD_LIBRARY_PATH:-}"
    export FLASHINFER_OPS_PATH="${fi_ops}"
    export XLLM_MAX_INFLIGHT="${XLLM_PIPELINE_INFLIGHT}"
    CUDA_VISIBLE_DEVICES="${gpu}" "${cmd[@]}" 2>&1 | tee "${OUT_DIR}/xllm_${tag}.log"
  fi
  append_manifest "xllm_${tag}" "${report}"
}

should_run() {
  local name="$1"
  [[ -z "${RUN_ONLY}" || "${RUN_ONLY}" == "${name}" ]]
}

if [[ "${SKIP_VLLM}" != "1" ]]; then
  if should_run vllm_chunk_on; then run_vllm chunk_on true "${VLLM_GPU_CHUNK_ON:-${VLLM_GPU}}"; fi
  if should_run vllm_chunk_off; then run_vllm chunk_off false "${VLLM_GPU_CHUNK_OFF:-${VLLM_GPU}}"; fi
fi

if [[ "${SKIP_XLLM}" != "1" ]]; then
  if should_run xllm_chunk_on; then run_xllm chunk_on true "${XLLM_GPU_CHUNK_ON:-${XLLM_GPU}}"; fi
  if should_run xllm_chunk_off; then run_xllm chunk_off false "${XLLM_GPU_CHUNK_OFF:-${XLLM_GPU}}"; fi
fi

if [[ -n "${RUN_ONLY}" ]]; then
  exit 0
fi

echo "]" >> "${MANIFEST}"

cd "${ROOT_DIR}"
python3 -m benchmarks.openonerec.summarize_perf_sweep \
  --manifest "${MANIFEST}" \
  --output "${OUT_DIR}/summary.md"

cat > "${OUT_DIR}/config.env" <<EOF
MODEL=${MODEL}
NUM_BEAMS=${NUM_BEAMS}
MAX_SAMPLES=${MAX_SAMPLES}
WARMUP=${WARMUP}
GPU_MEM_UTIL=${GPU_MEM_UTIL}
VLLM_GPU=${VLLM_GPU}
VLLM_BATCH_SIZE=${VLLM_BATCH_SIZE}
VLLM_INFLIGHT=${VLLM_INFLIGHT}
VLLM_PIPELINE_MODE=${VLLM_PIPELINE_MODE}
XLLM_GPU=${XLLM_GPU}
XLLM_BATCH_SIZE=${XLLM_BATCH_SIZE}
XLLM_PIPELINE_INFLIGHT=${XLLM_PIPELINE_INFLIGHT}
XLLM_REC_WORKER_MAX_CONCURRENCY=${XLLM_REC_WORKER_MAX_CONCURRENCY}
CHUNK_SIZE=${CHUNK_SIZE}
EOF

echo "[perf-sweep] Done: ${OUT_DIR}/summary.md"
