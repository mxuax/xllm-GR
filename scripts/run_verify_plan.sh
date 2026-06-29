#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Execute OpenOneRec verify plan phases on GPU (run inside xllm/ on hk01dgx006 docker).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERIFY_DIR="${VERIFY_DIR:-${ROOT_DIR}/compare_results/verify_20260615}"
DATA_DIR="${DATA_DIR:-${ROOT_DIR}/../vllm-gr-v2-xms/data/OpenOneRec-RecIF/benchmark_data}"
LIB_PATH="${LIB_PATH:-${ROOT_DIR}/build/lib.linux-x86_64-cpython-312/xllm/libxllm.so}"
GPU="${GPU:-7}"
PHASE="${1:-all}"

mkdir -p "${VERIFY_DIR}"

export LD_LIBRARY_PATH="$(dirname "${LIB_PATH}"):${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${GPU}"

BENCH_COMMON=(
  python3 -m benchmarks.openonerec.run_benchmark
  --model OpenOneRec/OneRec-1.7B
  --data-dir "${DATA_DIR}"
  --enable-thinking
  --num-beams 16
  --max-thinking-tokens 1000
  --temperature 0.0
  --gpu-memory-utilization 0.5
  --lib-path "${LIB_PATH}"
)

run_bench() {
  local out="$1"
  local pred_dir="$2"
  shift 2
  mkdir -p "$(dirname "${out}")" "${pred_dir}"
  echo "[run] ${out}"
  "${BENCH_COMMON[@]}" "$@" \
    --dump-predictions \
    --predictions-dir "${pred_dir}" \
    --output "${out}"
}

phase0() {
  echo "=== Phase 0: teardown smoke ==="
  mkdir -p "${VERIFY_DIR}/stage0_teardown"
  START=$(date +%s)
  run_bench "${VERIFY_DIR}/stage0_teardown/report.json" \
    "${VERIFY_DIR}/stage0_teardown/preds" \
    --max-samples 1 --warmup 0 \
    --no-enable-chunked-prefill --no-enable-cuda-graph \
    2>&1 | tee "${VERIFY_DIR}/stage0_teardown/run.log"
  echo "ELAPSED=$(( $(date +%s) - START ))s"
  grep -E "Server\[xllm::WorkerService\] is going to quit|stage1 first" \
    "${VERIFY_DIR}/stage0_teardown/run.log" || true
}

phase1() {
  echo "=== Phase 1: stage1 gate ==="
  mkdir -p "${VERIFY_DIR}/stage1_gate"
  run_bench "${VERIFY_DIR}/stage1_gate/report.json" \
    "${VERIFY_DIR}/stage1_gate/preds" \
    --max-samples 1 --warmup 0 \
    --no-enable-chunked-prefill --no-enable-cuda-graph \
    2>&1 | tee "${VERIFY_DIR}/stage1_gate/run.log"
  python3 - <<PY
import json, re
from pathlib import Path
log = Path("${VERIFY_DIR}/stage1_gate/run.log").read_text()
pred = Path("${VERIFY_DIR}/stage1_gate/preds/xllm_openonerec_predictions.jsonl").read_text().splitlines()[0]
row = json.loads(pred)
m = re.search(r"first tokens: \[(\d+)", log)
first = int(m.group(1)) if m else -1
sid = row.get("predicted_sids_topk", [""])[0]
print("stage1_first_token", first)
print("top1_sid", sid[:80])
print("pass@32", json.load(open("${VERIFY_DIR}/stage1_gate/report.json"))["accuracy"])
PY
}

phase2() {
  echo "=== Phase 2: baseline OFF progressive ==="
  for n in 3 32 254; do
    w=0; [[ "${n}" -gt 3 ]] && w=2
    run_bench "${VERIFY_DIR}/baseline_off_n${n}/report.json" \
      "${VERIFY_DIR}/baseline_off_n${n}/preds" \
      --max-samples "${n}" --warmup "${w}" \
      --no-enable-chunked-prefill --no-enable-cuda-graph
  done
  python3 -m benchmarks.openonerec.compare_graph_on_off \
    --graph-off "${VERIFY_DIR}/baseline_off_n254/preds/xllm_openonerec_predictions.jsonl" \
    --graph-on "${ROOT_DIR}/compare_results/compare_graph_ab_20260612_081218/predictions/xllm_openonerec_graph_off_predictions.jsonl" \
    --output "${VERIFY_DIR}/baseline_vs_jun12.json"
}

phase3() {
  echo "=== Phase 3: chunked ON/OFF ==="
  run_bench "${VERIFY_DIR}/chunked_ab/off.json" \
    "${VERIFY_DIR}/chunked_ab/preds_off" \
    --max-samples 254 --warmup 2 \
    --no-enable-chunked-prefill --no-enable-cuda-graph
  run_bench "${VERIFY_DIR}/chunked_ab/on.json" \
    "${VERIFY_DIR}/chunked_ab/preds_on" \
    --max-samples 254 --warmup 2 \
    --enable-chunked-prefill --no-enable-cuda-graph
  python3 -m benchmarks.openonerec.compare_graph_on_off \
    --graph-off "${VERIFY_DIR}/chunked_ab/preds_off/xllm_openonerec_graph_off_predictions.jsonl" \
    --graph-on "${VERIFY_DIR}/chunked_ab/preds_on/xllm_openonerec_graph_off_predictions.jsonl" \
    --output "${VERIFY_DIR}/chunked_ab/chunked_compare.json"
}

phase4() {
  echo "=== Phase 4: problem A attribution ==="
  mkdir -p "${VERIFY_DIR}/problem_a"
  python3 -m benchmarks.openonerec.vllm_sample_stability \
    --predictions "${ROOT_DIR}/compare_results/compare_20260611_131828/predictions/openonerec_predictions.jsonl" \
    --prefix-sizes 64 128 254 256 \
    --output "${VERIFY_DIR}/problem_a/vllm_sample_stability.json"
  python3 -m benchmarks.openonerec.stage1_divergence_report \
    --a "${ROOT_DIR}/compare_results/compare_20260611_131828/predictions/xllm_openonerec_predictions.jsonl" \
    --b "${ROOT_DIR}/compare_results/compare_graph_ab_20260612_081218/predictions/xllm_openonerec_graph_off_predictions.jsonl" \
    --label-a jun11 --label-b jun12_graph_off \
    --output "${VERIFY_DIR}/problem_a/stage1_div_jun11_jun12.json"
  if [[ -f "${VERIFY_DIR}/baseline_off_n254/preds/xllm_openonerec_predictions.jsonl" ]]; then
    python3 -m benchmarks.openonerec.stage1_divergence_report \
      --a "${ROOT_DIR}/compare_results/compare_graph_ab_20260612_081218/predictions/xllm_openonerec_graph_off_predictions.jsonl" \
      --b "${VERIFY_DIR}/baseline_off_n254/preds/xllm_openonerec_predictions.jsonl" \
      --label-a jun12 --label-b current \
      --output "${VERIFY_DIR}/problem_a/stage1_div_jun12_current.json"
  fi
  MAX_SAMPLES=32 GPU="${GPU}" OUT_DIR="${VERIFY_DIR}/graph_ab_quick" \
    bash "${ROOT_DIR}/scripts/compare_graph_on_off.sh"
}

phase5() {
  echo "=== Phase 5: stage1 alignment ==="
  mkdir -p "${VERIFY_DIR}/stage1_logits" "${VERIFY_DIR}/stage1_alignment"
  python3 -m benchmarks.openonerec.compare_stage1_logits \
    --sample-id 2 --max-steps 50 \
    --output "${VERIFY_DIR}/stage1_logits/sample_2.json" || true
  python3 -m benchmarks.openonerec.analyze_stage1_alignment \
    --xllm "${VERIFY_DIR}/baseline_off_n254/preds/xllm_openonerec_predictions.jsonl" \
    --vllm "${ROOT_DIR}/compare_results/compare_20260611_131828/predictions/openonerec_predictions.jsonl" \
    --output "${VERIFY_DIR}/stage1_alignment/" || true
  python3 -m benchmarks.openonerec.compare_with_vllm \
    --xllm "${VERIFY_DIR}/baseline_off_n254/report.json" \
    --vllm "${ROOT_DIR}/compare_results/compare_20260611_131828/vllm_onerec_report.json" \
    --output "${VERIFY_DIR}/xllm_vs_vllm.md" || true
}

phase6() {
  echo "=== Phase 6: perf 2x2 matrix (32 samples) ==="
  local modes=(off_on off_off on_on on_off)
  local flags=(
    "--enable-chunked-prefill --enable-cuda-graph"
    "--no-enable-chunked-prefill --enable-cuda-graph"
    "--enable-chunked-prefill --no-enable-cuda-graph"
    "--no-enable-chunked-prefill --no-enable-cuda-graph"
  )
  for i in "${!modes[@]}"; do
    run_bench "${VERIFY_DIR}/perf_matrix/${modes[$i]}.json" \
      "${VERIFY_DIR}/perf_matrix/preds_${modes[$i]}" \
      --max-samples 32 --warmup 2 ${flags[$i]}
  done
}

cd "${ROOT_DIR}"
sha256sum "${LIB_PATH}" | tee "${VERIFY_DIR}/lib_sha.txt"

case "${PHASE}" in
  0) phase0 ;;
  1) phase1 ;;
  2) phase2 ;;
  3) phase3 ;;
  4) phase4 ;;
  5) phase5 ;;
  6) phase6 ;;
  all)
    phase0
    phase1
    phase2
    phase3
    phase4
    phase5
    phase6
    ;;
  *) echo "Unknown phase: ${PHASE}"; exit 1 ;;
esac

echo "=== Done phase ${PHASE} ==="
