#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Attribute 1.8pp gap: prompt compare + runner init A/B + random-sample runs.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLLM_ROOT="${ROOT_DIR}/../vllm-gr-v2-xms"
DATA_DIR="${DATA_DIR:-${VLLM_ROOT}/data/OpenOneRec-RecIF/benchmark_data}"
GPU="${GPU:-7}"
XLLM_DOCKER="${XLLM_DOCKER:-gallant_elgamal}"
REF_PRED="${REF_PRED:-${ROOT_DIR}/compare_results/compare_20260611_131828/predictions/xllm_openonerec_predictions.jsonl}"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/compare_results/attribution_$(date +%Y%m%d_%H%M%S)}"
FLIP_IDS="${FLIP_IDS:-21,58,63,65,79,113,215,218,225,238,241,250}"
RUNNER_COUNT="${RUNNER_COUNT:-48}"
RANDOM_N="${RANDOM_N:-128}"
RANDOM_SEEDS="${RANDOM_SEEDS:-11,22,33}"

mkdir -p "${OUT_DIR}"

find_libxllm() {
  local c
  for c in \
    "${ROOT_DIR}/build/lib.linux-x86_64-cpython-312/xllm/libxllm.so" \
    "${ROOT_DIR}/build/xllm/core/server/libxllm.so" \
    "${ROOT_DIR}/build/libxllm.so"; do
    [[ -f "${c}" ]] && echo "${c}" && return 0
  done
  return 1
}

LIB_PATH="$(find_libxllm || true)"
[[ -n "${LIB_PATH}" ]] || { echo "libxllm.so not found" >&2; exit 1; }

run_in_env() {
  if docker ps --format '{{.Names}}' | grep -qx "${XLLM_DOCKER}"; then
    docker exec "${XLLM_DOCKER}" bash -lc "
      cd '${ROOT_DIR}' &&
      export LD_LIBRARY_PATH='$(dirname "${LIB_PATH}")':\${LD_LIBRARY_PATH:-} &&
      export CUDA_VISIBLE_DEVICES='${GPU}' &&
      $*
    "
  else
    cd "${ROOT_DIR}"
    export LD_LIBRARY_PATH="$(dirname "${LIB_PATH}"):${LD_LIBRARY_PATH:-}"
    CUDA_VISIBLE_DEVICES="${GPU}" bash -lc "$*"
  fi
}

echo "[attr] OUT=${OUT_DIR}"

echo "[attr] Step 1: prompt compare (full parquet)"
run_in_env "python3 -m benchmarks.openonerec.attribution_prompt_compare \
  --data-dir '${DATA_DIR}' \
  --output '${OUT_DIR}/prompt_compare.json'"

echo "[attr] Step 2: runner init A/B on flip+random samples"
run_in_env "python3 -m benchmarks.openonerec.attribution_runner_ab \
  --data-dir '${DATA_DIR}' \
  --lib-path '${LIB_PATH}' \
  --reference '${REF_PRED}' \
  --sample-ids '${FLIP_IDS}' \
  --count '${RUNNER_COUNT}' \
  --seed 42 \
  --repeat 2 \
  --profiles current,legacy_default,legacy_bs1,legacy_fast_sampler \
  --output '${OUT_DIR}/runner_ab.json'"

echo "[attr] Step 3: random-sample benchmark runs"
random_jsons=()
IFS=',' read -ra SEEDS <<< "${RANDOM_SEEDS}"
for seed in "${SEEDS[@]}"; do
  off=$((seed * 7 % 500))
  rep="${OUT_DIR}/random_seed${seed}_n${RANDOM_N}.json"
  run_in_env "python3 -m benchmarks.openonerec.run_benchmark \
    --model OpenOneRec/OneRec-1.7B \
    --data-dir '${DATA_DIR}' \
    --max-samples '${RANDOM_N}' \
    --sample-seed '${seed}' \
    --sample-offset '${off}' \
    --warmup 2 \
    --enable-thinking \
    --num-beams 16 \
    --max-thinking-tokens 1000 \
    --temperature 0.0 \
    --gpu-memory-utilization 0.5 \
    --lib-path '${LIB_PATH}' \
    --no-enable-cuda-graph \
    --no-enable-chunked-prefill \
    --output '${rep}'"
  random_jsons+=("${rep}")
done

echo "[attr] Step 4: markdown report"
RANDOM_ARGS=""
for j in "${random_jsons[@]}"; do
  RANDOM_ARGS+=" --random-json '${j}'"
done
run_in_env "python3 -m benchmarks.openonerec.attribution_report \
  --prompt-json '${OUT_DIR}/prompt_compare.json' \
  --runner-json '${OUT_DIR}/runner_ab.json' \
  ${RANDOM_ARGS} \
  --output '${OUT_DIR}/attribution_summary.md'"

echo "[attr] Done: ${OUT_DIR}/attribution_summary.md"
