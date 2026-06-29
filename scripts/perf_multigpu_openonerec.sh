#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# OpenOneRec xLLM multi-GPU TP sweep (1/2/4 cards on CUDA_VISIBLE_DEVICES).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-${ROOT_DIR}/compare_results/multigpu_$(date +%Y%m%d_%H%M%S)}"
LIB_PATH="${LIB_PATH:-${ROOT_DIR}/build/lib.linux-x86_64-cpython-312/xllm/libxllm.so}"
DATA_DIR="${DATA_DIR:-${ROOT_DIR}/../vllm-gr-v2-xms/data/OpenOneRec-RecIF/benchmark_data}"

# Physical GPUs on host (mapped to cuda:0..N-1 inside container).
GPU_POOL="${GPU_POOL:-4,5,6,7}"
MAX_SAMPLES="${MAX_SAMPLES:-64}"
WARMUP="${WARMUP:-8}"
NUM_BEAMS="${NUM_BEAMS:-32}"
MAX_THINKING_TOKENS="${MAX_THINKING_TOKENS:-1000}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.9}"
REC_WORKER_CONC="${REC_WORKER_CONC:-4}"
# Sync mode: async drain still hangs on large runs.
DISABLE_ASYNC="${DISABLE_ASYNC:-1}"
INFLIGHT="${INFLIGHT:-1}"
GPU_COUNTS="${GPU_COUNTS:-1 2 4}"
XLLM_PG_TIMEOUT_SEC="${XLLM_PROCESS_GROUP_ASYNC_TIMEOUT_SECONDS:-60}"
XLLM_DOCKER="${XLLM_DOCKER:-gallant_elgamal}"
XLLM_PYTHON="${XLLM_PYTHON:-python3}"
FLASHINFER_OPS_PATH="${FLASHINFER_OPS_PATH:-/flashinfer_ops}"

mkdir -p "${OUT_DIR}"
export LD_LIBRARY_PATH="$(dirname "${LIB_PATH}"):/usr/local/lib/python3.12/dist-packages/tvm_ffi/lib:${LD_LIBRARY_PATH:-}"
export XLLM_PROCESS_GROUP_ASYNC_TIMEOUT_SECONDS="${XLLM_PG_TIMEOUT_SEC}"

IFS=',' read -r -a POOL <<< "${GPU_POOL}"

build_devices() {
  local ngpu="$1"
  local out=""
  local i
  for ((i = 0; i < ngpu; i++)); do
    out+="cuda:${i},"
  done
  echo "${out%,}"
}

build_visible() {
  local ngpu="$1"
  local out=""
  local i
  for ((i = 0; i < ngpu; i++)); do
    out+="${POOL[$i]},"
  done
  echo "${out%,}"
}

run_ngpu() {
  local ngpu="$1"
  local devices
  local visible
  devices="$(build_devices "${ngpu}")"
  visible="$(build_visible "${ngpu}")"
  local tag="xllm_tp${ngpu}"
  local report="${OUT_DIR}/${tag}.json"
  local log="${OUT_DIR}/${tag}.log"
  local pred_dir="${OUT_DIR}/preds_${tag}"
  mkdir -p "${pred_dir}"

  # Avoid stale master_node_addr (127.0.0.1:18899) collisions from hung runs.
  pkill -f "benchmarks.openonerec.run_benchmark.*--devices ${devices}" 2>/dev/null || true
  sleep 1

  local -a async_args=()
  if [[ "${DISABLE_ASYNC}" == "1" ]]; then
    async_args+=(--disable-async-openonerec --openonerec-max-inflight "${INFLIGHT}")
  else
    async_args+=(--openonerec-max-inflight "${INFLIGHT}")
  fi

  local -a graph_args=(--enable-cuda-graph)
  if (( ngpu > 1 )); then
    graph_args=(--no-enable-cuda-graph)
  fi

  echo "[multigpu] ngpu=${ngpu} visible=${visible} devices=${devices} graph=${graph_args[*]}"
  local -a cmd=(
    "${XLLM_PYTHON}" -m benchmarks.openonerec.run_benchmark
    --model OpenOneRec/OneRec-1.7B
    --model-path OpenOneRec/OneRec-1.7B
    --data-dir "${DATA_DIR}"
    --task product
    --devices "${devices}"
    --max-samples "${MAX_SAMPLES}"
    --warmup "${WARMUP}"
    --enable-thinking
    --num-beams "${NUM_BEAMS}"
    --max-thinking-tokens "${MAX_THINKING_TOKENS}"
    --gpu-memory-utilization "${GPU_MEM_UTIL}"
    --rec-worker-max-concurrency "${REC_WORKER_CONC}"
    "${async_args[@]}"
    --lib-path "${LIB_PATH}"
    "${graph_args[@]}"
    --enable-chunked-prefill
    --max-tokens-per-chunk-for-prefill 1024
    --no-enable-prefix-cache
    --dump-predictions
    --predictions-dir "${pred_dir}"
    --prediction-topk "${NUM_BEAMS}"
    --output "${report}"
  )
  if command -v docker >/dev/null 2>&1 && docker ps --format '{{.Names}}' | grep -qx "${XLLM_DOCKER}"; then
    docker exec "${XLLM_DOCKER}" bash -lc "
      cd '${ROOT_DIR}' &&
      export LD_LIBRARY_PATH='$(dirname "${LIB_PATH}")':/usr/local/lib/python3.12/dist-packages/tvm_ffi/lib:\${LD_LIBRARY_PATH:-} &&
      export FLASHINFER_OPS_PATH='${FLASHINFER_OPS_PATH}' &&
      export CUDA_VISIBLE_DEVICES='${visible}' &&
      export XLLM_PROCESS_GROUP_ASYNC_TIMEOUT_SECONDS='${XLLM_PG_TIMEOUT_SEC}' &&
      ${cmd[*]} 2>&1 | tee '${log}'
    "
  else
    CUDA_VISIBLE_DEVICES="${visible}" "${cmd[@]}" 2>&1 | tee "${log}"
  fi
}

cd "${ROOT_DIR}"
export OUT_DIR
for ngpu in ${GPU_COUNTS}; do
  if (( ngpu > ${#POOL[@]} )); then
    echo "[multigpu] skip ngpu=${ngpu}: only ${#POOL[@]} GPUs in GPU_POOL" >&2
    continue
  fi
  run_ngpu "${ngpu}"
done

python3 - <<'PY'
import json
import os
from pathlib import Path

out = Path(os.environ["OUT_DIR"])
max_samples = os.environ.get("MAX_SAMPLES", "")
warmup = os.environ.get("WARMUP", "")
num_beams = os.environ.get("NUM_BEAMS", "")
gpu_pool = os.environ.get("GPU_POOL", "")
disable_async = os.environ.get("DISABLE_ASYNC", "1")
inflight = os.environ.get("INFLIGHT", "1")

rows = []
for path in sorted(out.glob("xllm_tp*.json")):
    d = json.loads(path.read_text(encoding="utf-8"))
    key = next(iter(d.get("performance", {})))
    perf = d["performance"][key]
    acc = d.get("accuracy", {}).get(key, {})
    ngpu = path.stem.replace("xllm_tp", "")
    rows.append({
        "label": path.stem,
        "ngpu": int(ngpu),
        "throughput_req_s": perf.get("throughput_req_s"),
        "avg_latency_ms": perf.get("avg_latency_ms"),
        "p50_latency_ms": perf.get("p50_latency_ms"),
        "avg_stage1_latency_ms": perf.get("avg_stage1_latency_ms"),
        "avg_stage2_latency_ms": perf.get("avg_stage2_latency_ms"),
        "pass_at_32": acc.get("pass@32"),
        "num_samples": perf.get("num_samples"),
    })

summary = out / "summary.md"
async_mode = "off" if disable_async == "1" else "on"
lines = [
    "# xLLM OpenOneRec Multi-GPU TP Sweep",
    "",
    f"- samples: {max_samples} (warmup {warmup})",
    f"- beam: {num_beams}",
    f"- GPU pool: {gpu_pool}",
    f"- async: {async_mode} inflight={inflight}",
    "",
    "| TP | req/s | avg_ms | p50_ms | S1_ms | S2_ms | pass@32 |",
    "|---:|---:|---:|---:|---:|---:|---:|",
]
for r in rows:
    p32 = r["pass_at_32"]
    p32s = f"{100*p32:.2f}%" if isinstance(p32, (int, float)) else "-"
    lines.append(
        f"| {r['ngpu']} | {r['throughput_req_s']:.4f} | "
        f"{r['avg_latency_ms']:.1f} | {r['p50_latency_ms']:.1f} | "
        f"{r['avg_stage1_latency_ms']:.1f} | {r['avg_stage2_latency_ms']:.1f} | {p32s} |"
    )
summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
(out / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
print(f"Wrote {summary}")
PY

echo "[multigpu] Done: ${OUT_DIR}/summary.md"
