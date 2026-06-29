#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Shared helpers for OpenOneRec vLLM/xLLM benchmark scripts.
#
# Usage: source "$(dirname "${BASH_SOURCE[0]}")/openonerec/benchmark_common.sh"

_OPENONEREC_COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPENONEREC_ROOT_DIR="$(cd "${_OPENONEREC_COMMON_DIR}/../.." && pwd)"
OPENONEREC_VLLM_ROOT="${OPENONEREC_VLLM_ROOT:-${OPENONEREC_ROOT_DIR}/../vllm-gr-v2-xms}"

# Defaults (override before sourcing or after).
OPENONEREC_MODEL="${OPENONEREC_MODEL:-OpenOneRec/OneRec-1.7B}"
OPENONEREC_DATA_DIR="${OPENONEREC_DATA_DIR:-${OPENONEREC_VLLM_ROOT}/data/OpenOneRec-RecIF/benchmark_data}"
OPENONEREC_NUM_BEAMS="${OPENONEREC_NUM_BEAMS:-32}"
OPENONEREC_MAX_SAMPLES="${OPENONEREC_MAX_SAMPLES:-254}"
OPENONEREC_WARMUP="${OPENONEREC_WARMUP:-16}"
OPENONEREC_GPU_MEM="${OPENONEREC_GPU_MEM:-0.9}"
OPENONEREC_MAX_THINKING="${OPENONEREC_MAX_THINKING:-1000}"
OPENONEREC_CHUNK_SIZE="${OPENONEREC_CHUNK_SIZE:-1024}"
OPENONEREC_REC_WORKER="${OPENONEREC_REC_WORKER:-4}"
OPENONEREC_PYTHON_BIN="${OPENONEREC_PYTHON_BIN:-/home/fq9hpsac/fq9hpsacuser04/miniforge3/envs/vllm-gr/bin/python}"
OPENONEREC_XLLM_DOCKER="${OPENONEREC_XLLM_DOCKER:-gallant_elgamal}"
OPENONEREC_XLLM_PYTHON="${OPENONEREC_XLLM_PYTHON:-python3}"
OPENONEREC_FLASHINFER="${OPENONEREC_FLASHINFER:-/flashinfer_ops}"

openonerec_abs_out_dir() {
  local rel="${1:?out dir required}"
  if [[ "${rel}" = /* ]]; then
    mkdir -p "${rel}"
    echo "${rel}"
    return 0
  fi
  (
    cd "${OPENONEREC_ROOT_DIR}"
    mkdir -p "${rel}"
    cd "${rel}" && pwd
  )
}

openonerec_find_libxllm() {
  local candidate
  for candidate in \
    "${OPENONEREC_ROOT_DIR}/build/lib.linux-x86_64-cpython-312/xllm/libxllm.so" \
    "${OPENONEREC_ROOT_DIR}/build/xllm/core/server/libxllm.so" \
    "${OPENONEREC_ROOT_DIR}/build/libxllm.so" \
    "${OPENONEREC_ROOT_DIR}"/build/lib.*/xllm/libxllm.so; do
    [[ -f "${candidate}" ]] && echo "${candidate}" && return 0
  done
  return 1
}

openonerec_validate_report_json() {
  local report="$1"
  local backend="$2"
  "${OPENONEREC_PYTHON_BIN}" - <<'PY' "${report}" "${backend}"
import json, sys
path, backend = sys.argv[1], sys.argv[2]
keys = ("openonerec", "xllm_openonerec") if backend == "vllm" else ("xllm_openonerec", "openonerec")
try:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    perf = data.get("performance") or {}
    block = None
    for key in keys:
        if key in perf:
            block = perf[key]
            break
    if block is None and perf:
        block = next(iter(perf.values()))
    if not block or float(block.get("throughput_req_s") or 0.0) <= 0.0:
        sys.exit(1)
except Exception:
    sys.exit(1)
PY
}

openonerec_cleanup_vllm_gpu() {
  local gpu="$1"
  local pid
  while IFS= read -r pid; do
    [[ -n "${pid}" ]] || continue
    kill "${pid}" 2>/dev/null || true
  done < <(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "${gpu}" 2>/dev/null | tr -d ' ')
  sleep 2
}

# Run xLLM benchmark inside docker (or host fallback).
# Args: gpu inflight report log extra_args...
openonerec_run_xllm_benchmark() {
  local gpu="$1"
  local inflight="$2"
  local report="$3"
  local log="$4"
  shift 4
  local lib_path="$1"
  shift
  local -a extra_args=("$@")

  local -a cmd=(
    "${OPENONEREC_XLLM_PYTHON}" -m benchmarks.openonerec.run_benchmark
    --model "${OPENONEREC_MODEL}"
    --model-path "${OPENONEREC_MODEL}"
    --data-dir "${OPENONEREC_DATA_DIR}"
    --task product
    --devices cuda:0
    --max-samples "${OPENONEREC_MAX_SAMPLES}"
    --warmup "${OPENONEREC_WARMUP}"
    --enable-thinking
    --num-beams "${OPENONEREC_NUM_BEAMS}"
    --max-thinking-tokens "${OPENONEREC_MAX_THINKING}"
    --temperature 0.0
    --top-p 1.0
    --top-k -1
    --stage1-repetition-penalty 1.0
    --gpu-memory-utilization "${OPENONEREC_GPU_MEM}"
    --pipeline-max-inflight "${inflight}"
    --rec-worker-max-concurrency "${OPENONEREC_REC_WORKER}"
    --lib-path "${lib_path}"
    --timeout-ms 1800000
    --max-tokens-per-chunk-for-prefill "${OPENONEREC_CHUNK_SIZE}"
    --no-enable-prefix-cache
    --no-enable-cuda-graph
    --enable-chunked-prefill
    --output "${report}"
    "${extra_args[@]}"
  )

  if command -v docker >/dev/null 2>&1 && docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "${OPENONEREC_XLLM_DOCKER}"; then
    docker exec "${OPENONEREC_XLLM_DOCKER}" bash -lc "
      cd '${OPENONEREC_ROOT_DIR}' &&
      export LD_LIBRARY_PATH='$(dirname "${lib_path}")':/usr/local/lib/python3.12/dist-packages/tvm_ffi/lib:\${LD_LIBRARY_PATH:-} &&
      export FLASHINFER_OPS_PATH='${OPENONEREC_FLASHINFER}' &&
      export CUDA_VISIBLE_DEVICES='${gpu}' &&
      export XLLM_MAX_INFLIGHT='${inflight}' &&
      ${cmd[*]} 2>&1 | tee '${log}'
    "
  else
    cd "${OPENONEREC_ROOT_DIR}"
    export LD_LIBRARY_PATH="$(dirname "${lib_path}"):/usr/local/lib/python3.12/dist-packages/tvm_ffi/lib:${LD_LIBRARY_PATH:-}"
    export FLASHINFER_OPS_PATH="${OPENONEREC_FLASHINFER}"
    export XLLM_MAX_INFLIGHT="${inflight}"
    CUDA_VISIBLE_DEVICES="${gpu}" "${cmd[@]}" 2>&1 | tee "${log}"
  fi
}

openonerec_rebuild_manifest() {
  local out_dir="$1"
  python3 - <<PY
import json
from pathlib import Path
out = Path("${out_dir}")
rows = [
    {"label": p.stem, "path": str(p)}
    for p in sorted(out.glob("*.json"))
    if p.name not in ("manifest.json", "run_config.json") and not p.name.startswith(".")
]
out.joinpath("manifest.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
print(f"manifest: {len(rows)} reports")
PY
}
