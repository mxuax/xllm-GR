#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Fine-grained OpenOneRec perf grid: cuda graph, chunked prefill, batch/inflight/worker parallelism.
#
# Torch Compile is NOT exposed in OpenOneRec benchmark runners; use CUDA Graph + async CB instead.
#
# GRID_MODE:
#   quick   - ~20 async points + sync-graph baseline (default)
#   async   - full async CB cross-product (graph OFF, chunked ON)
#   graph   - sync path with cuda graph ON (inflight=1)
#   ablate  - chunked/graph/chunk_size ablation around TUNE_CENTER_* env
#   vllm    - vLLM batch × inflight grid on VLLM_GPU
#   tp      - TP1 vs TP2 with center async config (graph off)
#   full    - async + graph + ablate (long run)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLLM_ROOT="${ROOT_DIR}/../vllm-gr-v2-xms"

MODEL="${MODEL:-OpenOneRec/OneRec-1.7B}"
DATA_DIR="${DATA_DIR:-${VLLM_ROOT}/data/OpenOneRec-RecIF/benchmark_data}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/compare_results/tune_grid_$(date +%Y%m%d_%H%M%S)}"
GRID_MODE="${GRID_MODE:-quick}"

XLLM_GPU="${XLLM_GPU:-6}"
VLLM_GPU="${VLLM_GPU:-4}"
XLLM_DEVICES="${XLLM_DEVICES:-cuda:0}"
NUM_BEAMS="${NUM_BEAMS:-32}"
MAX_SAMPLES="${MAX_SAMPLES:-254}"
WARMUP="${WARMUP:-16}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.9}"
MAX_THINKING_TOKENS="${MAX_THINKING_TOKENS:-1000}"
CHUNK_SIZE="${CHUNK_SIZE:-1024}"

SKIP_XLLM="${SKIP_XLLM:-0}"
SKIP_VLLM="${SKIP_VLLM:-1}"
SKIP_ACCURACY="${SKIP_ACCURACY:-1}"

PYTHON_BIN="${PYTHON_BIN:-/home/fq9hpsac/fq9hpsacuser04/miniforge3/envs/vllm-gr/bin/python}"
XLLM_DOCKER="${XLLM_DOCKER:-gallant_elgamal}"
XLLM_PYTHON="${XLLM_PYTHON:-python3}"
FLASHINFER_OPS_PATH="${FLASHINFER_OPS_PATH:-/flashinfer_ops}"

# Refine/ablate center (override after quick run)
TUNE_CENTER_INFLIGHT="${TUNE_CENTER_INFLIGHT:-8}"
TUNE_CENTER_WORKER="${TUNE_CENTER_WORKER:-4}"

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

run_xllm_case() {
  local tag="$1"
  local inflight="$2"
  local worker="$3"
  local batch_size="$4"
  local cuda_graph="$5"   # true|false
  local chunked="$6"      # true|false
  local chunk_size="${7:-${CHUNK_SIZE}}"
  local disable_async="${8:-0}"

  local report="${OUT_DIR}/xllm_${tag}.json"
  local log="${OUT_DIR}/xllm_${tag}.log"
  local pred_dir="${OUT_DIR}/preds_xllm_${tag}"

  local -a cmd=(
    "${XLLM_PYTHON}" -m benchmarks.openonerec.run_benchmark
    --model "${MODEL}"
    --model-path "${MODEL}"
    --data-dir "${DATA_DIR}"
    --task product
    --devices "${XLLM_DEVICES}"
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
    --batch-size "${batch_size}"
    --pipeline-max-inflight "${inflight}"
    --rec-worker-max-concurrency "${worker}"
    --lib-path "${LIB_PATH}"
    --timeout-ms 1800000
    --max-tokens-per-chunk-for-prefill "${chunk_size}"
    --no-enable-prefix-cache
    --output "${report}"
  )
  if [[ "${cuda_graph}" == "true" ]]; then
    cmd+=(--enable-cuda-graph)
  else
    cmd+=(--no-enable-cuda-graph)
  fi
  if [[ "${chunked}" == "true" ]]; then
    cmd+=(--enable-chunked-prefill)
  else
    cmd+=(--no-enable-chunked-prefill)
  fi
  if [[ "${disable_async}" == "1" ]]; then
    cmd+=(--disable-async-openonerec)
  fi
  if [[ "${SKIP_ACCURACY}" != "1" ]]; then
    mkdir -p "${pred_dir}"
    cmd+=(--dump-predictions --predictions-dir "${pred_dir}" --prediction-topk "${NUM_BEAMS}")
  fi

  echo "[tune-grid] xLLM tag=${tag} inflight=${inflight} worker=${worker} bs=${batch_size} graph=${cuda_graph} chunk=${chunked} chunk_sz=${chunk_size}"
  if command -v docker >/dev/null 2>&1 && docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "${XLLM_DOCKER}"; then
    docker exec "${XLLM_DOCKER}" bash -lc "
      cd '${ROOT_DIR}' &&
      export LD_LIBRARY_PATH='$(dirname "${LIB_PATH}")':/usr/local/lib/python3.12/dist-packages/tvm_ffi/lib:\${LD_LIBRARY_PATH:-} &&
      export FLASHINFER_OPS_PATH='${FLASHINFER_OPS_PATH}' &&
      export CUDA_VISIBLE_DEVICES='${XLLM_GPU}' &&
      export XLLM_MAX_INFLIGHT='${inflight}' &&
      ${cmd[*]} 2>&1 | tee '${log}'
    "
  else
    cd "${ROOT_DIR}"
    export LD_LIBRARY_PATH="$(dirname "${LIB_PATH}"):/usr/local/lib/python3.12/dist-packages/tvm_ffi/lib:${LD_LIBRARY_PATH:-}"
    export FLASHINFER_OPS_PATH="${FLASHINFER_OPS_PATH}"
    export XLLM_MAX_INFLIGHT="${inflight}"
    CUDA_VISIBLE_DEVICES="${XLLM_GPU}" "${cmd[@]}" 2>&1 | tee "${log}"
  fi
  append_manifest "xllm_${tag}" "${report}"
}

run_vllm_case() {
  local tag="$1"
  local batch_size="$2"
  local inflight="$3"
  local chunked="$4"  # true|false

  local report="${OUT_DIR}/vllm_${tag}.json"
  local log="${OUT_DIR}/vllm_${tag}.log"
  local -a chunk_args=(--enable-chunked-prefill)
  if [[ "${chunked}" == "false" ]]; then
    chunk_args=(--no-enable-chunked-prefill)
  fi

  echo "[tune-grid] vLLM tag=${tag} bs=${batch_size} inflight=${inflight} chunk=${chunked}"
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
      --batch-size "${batch_size}" \
      --openonerec-pipeline-mode cb \
      --v2-cb-max-inflight-requests "${inflight}" \
      --no-v2-cb-adaptive-inflight-enabled \
      --perf-mode --no-gate-a-enabled \
      --k-values "1,${NUM_BEAMS}" \
      "${chunk_args[@]}" \
      --no-enable-prefix-caching \
      --output "${report}" \
      2>&1 | tee "${log}"
  )
  append_manifest "vllm_${tag}" "${report}"
}

grid_async() {
  local -a inflights workers
  if [[ "${GRID_MODE}" == "quick" ]]; then
    inflights=(8 16 24 32)
    workers=(4 8)
  else
    inflights=(4 8 16 24 32 48 64)
    workers=(1 2 4 8)
  fi
  local inf wrk tag
  for inf in "${inflights[@]}"; do
    for wrk in "${workers[@]}"; do
      tag="async_i${inf}_w${wrk}_goff_chon"
      run_xllm_case "${tag}" "${inf}" "${wrk}" 1 false true "${CHUNK_SIZE}" 0
    done
  done
}

grid_graph_sync() {
  local -a workers batch_sizes
  if [[ "${GRID_MODE}" == "quick" ]]; then
    workers=(4)
    batch_sizes=(1 8)
  else
    workers=(1 2 4 8)
    batch_sizes=(1 4 8 16)
  fi
  local wrk bs tag
  for wrk in "${workers[@]}"; do
    for bs in "${batch_sizes[@]}"; do
      tag="sync_i1_w${wrk}_bs${bs}_gon_chon"
      run_xllm_case "${tag}" 1 "${wrk}" "${bs}" true true "${CHUNK_SIZE}" 0
    done
  done
}

grid_ablate() {
  local inf="${TUNE_CENTER_INFLIGHT}"
  local wrk="${TUNE_CENTER_WORKER}"
  local tag

  tag="ablate_center_goff_chon"
  run_xllm_case "${tag}" "${inf}" "${wrk}" 1 false true "${CHUNK_SIZE}" 0
  tag="ablate_center_goff_choff"
  run_xllm_case "${tag}" "${inf}" "${wrk}" 1 false false "${CHUNK_SIZE}" 0

  tag="ablate_sync_gon_chon"
  run_xllm_case "${tag}" 1 "${wrk}" 1 true true "${CHUNK_SIZE}" 0
  tag="ablate_sync_goff_chon"
  run_xllm_case "${tag}" 1 "${wrk}" 1 false true "${CHUNK_SIZE}" 0

  for cs in 512 1024 2048; do
    tag="ablate_chunk${cs}"
    run_xllm_case "${tag}" "${inf}" "${wrk}" 1 false true "${cs}" 0
  done
}

grid_tp() {
  local inf="${TUNE_CENTER_INFLIGHT}"
  local wrk="${TUNE_CENTER_WORKER}"
  local tag
  local saved_gpu="${XLLM_GPU}"
  local saved_devices="${XLLM_DEVICES}"

  XLLM_DEVICES="cuda:0"
  tag="tp1_i${inf}_w${wrk}"
  run_xllm_case "${tag}" "${inf}" "${wrk}" 1 false true "${CHUNK_SIZE}" 0

  XLLM_DEVICES="cuda:0,1"
  XLLM_GPU="${saved_gpu%%,*},$(( ${saved_gpu%%,*} + 1 ))"
  tag="tp2_i${inf}_w${wrk}"
  run_xllm_case "${tag}" "${inf}" "${wrk}" 1 false true "${CHUNK_SIZE}" 0

  XLLM_GPU="${saved_gpu}"
  XLLM_DEVICES="${saved_devices}"
}

grid_vllm() {
  local -a batches inflights
  if [[ "${GRID_MODE}" == "quick" ]]; then
    batches=(16 32 64)
    inflights=(32 64 128)
  else
    batches=(8 16 32 64)
    inflights=(16 32 64 128)
  fi
  local bs inf tag
  for bs in "${batches[@]}"; do
    for inf in "${inflights[@]}"; do
      tag="vllm_bs${bs}_inf${inf}_chon"
      run_vllm_case "${tag}" "${bs}" "${inf}" true
      tag="vllm_bs${bs}_inf${inf}_choff"
      run_vllm_case "${tag}" "${bs}" "${inf}" false
    done
  done
}

echo "[tune-grid] OUT_DIR=${OUT_DIR} GRID_MODE=${GRID_MODE} GPU=${XLLM_GPU} devices=${XLLM_DEVICES}"
echo "[tune-grid] beams=${NUM_BEAMS} samples=${MAX_SAMPLES} warmup=${WARMUP}"

case "${GRID_MODE}" in
  quick)
    [[ "${SKIP_XLLM}" != "1" ]] && grid_async
    [[ "${SKIP_XLLM}" != "1" ]] && grid_graph_sync
  ;;
  async)
    [[ "${SKIP_XLLM}" != "1" ]] && grid_async
  ;;
  graph)
    [[ "${SKIP_XLLM}" != "1" ]] && grid_graph_sync
  ;;
  ablate)
    [[ "${SKIP_XLLM}" != "1" ]] && grid_ablate
  ;;
  vllm)
    [[ "${SKIP_VLLM}" != "1" ]] && grid_vllm
  ;;
  tp)
    [[ "${SKIP_XLLM}" != "1" ]] && grid_tp
  ;;
  full)
    [[ "${SKIP_XLLM}" != "1" ]] && grid_async
    [[ "${SKIP_XLLM}" != "1" ]] && grid_graph_sync
    [[ "${SKIP_XLLM}" != "1" ]] && grid_ablate
    [[ "${SKIP_VLLM}" != "1" ]] && grid_vllm
  ;;
  *)
    echo "Unknown GRID_MODE=${GRID_MODE}" >&2
    exit 1
  ;;
esac

echo "]" >> "${MANIFEST}"

cd "${ROOT_DIR}"
python3 -m benchmarks.openonerec.summarize_tune_grid \
  --dir "${OUT_DIR}" \
  --manifest "${MANIFEST}" \
  --output "${OUT_DIR}/tune_summary.md"

cat > "${OUT_DIR}/config.env" <<EOF
GRID_MODE=${GRID_MODE}
MODEL=${MODEL}
NUM_BEAMS=${NUM_BEAMS}
MAX_SAMPLES=${MAX_SAMPLES}
WARMUP=${WARMUP}
XLLM_GPU=${XLLM_GPU}
XLLM_DEVICES=${XLLM_DEVICES}
CHUNK_SIZE=${CHUNK_SIZE}
TUNE_CENTER_INFLIGHT=${TUNE_CENTER_INFLIGHT}
TUNE_CENTER_WORKER=${TUNE_CENTER_WORKER}
EOF

echo "[tune-grid] Done: ${OUT_DIR}/tune_summary.md"
