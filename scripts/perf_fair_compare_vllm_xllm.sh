#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Fair vLLM vs xLLM grid: aligned (batch_size B, pipeline inflight I).
#
# effective_pipeline_inflight = min(B, I) per macro-batch (same on both sides).
#
# GRID_MODE:
#   quick    - B={32,254} x I={16,32}  (4 points each side)
#   full     - B={32,64,128,254} x I={8,16,32,64}
#   inflight - B=254 fixed, I={32,48,64,96,128} (high-inflight sweep)
#
# PARALLEL_MODE=1: dispatch grid jobs across GPU pools (VLLM_GPU_POOL / XLLM_GPU_POOL).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=openonerec/benchmark_common.sh
source "${ROOT_DIR}/scripts/openonerec/benchmark_common.sh"
VLLM_ROOT="${ROOT_DIR}/../vllm-gr-v2-xms"
OUT_DIR="$(openonerec_abs_out_dir "${OUT_DIR:-${ROOT_DIR}/compare_results/fair_compare_$(date +%Y%m%d_%H%M%S)}")"
GRID_MODE="${GRID_MODE:-quick}"

MODEL="${MODEL:-OpenOneRec/OneRec-1.7B}"
DATA_DIR="${DATA_DIR:-${VLLM_ROOT}/data/OpenOneRec-RecIF/benchmark_data}"
NUM_BEAMS="${NUM_BEAMS:-32}"
MAX_SAMPLES="${MAX_SAMPLES:-254}"
WARMUP="${WARMUP:-16}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.9}"
MAX_THINKING_TOKENS="${MAX_THINKING_TOKENS:-1000}"
CHUNK_SIZE="${CHUNK_SIZE:-1024}"
XLLM_REC_WORKER="${XLLM_REC_WORKER:-4}"

VLLM_GPU="${VLLM_GPU:-4}"
XLLM_GPU="${XLLM_GPU:-6}"
PARALLEL_MODE="${PARALLEL_MODE:-0}"
VLLM_GPU_POOL="${VLLM_GPU_POOL:-${VLLM_GPU}}"
XLLM_GPU_POOL="${XLLM_GPU_POOL:-${XLLM_GPU}}"
SKIP_VLLM="${SKIP_VLLM:-0}"
SKIP_XLLM="${SKIP_XLLM:-0}"
SKIP_ACCURACY="${SKIP_ACCURACY:-1}"

PYTHON_BIN="${PYTHON_BIN:-/home/fq9hpsac/fq9hpsacuser04/miniforge3/envs/vllm-gr/bin/python}"
XLLM_DOCKER="${XLLM_DOCKER:-gallant_elgamal}"
OPENONEREC_XLLM_DOCKER="${XLLM_DOCKER}"
XLLM_PYTHON="${XLLM_PYTHON:-python3}"
FLASHINFER_OPS_PATH="${FLASHINFER_OPS_PATH:-/flashinfer_ops}"

mkdir -p "${OUT_DIR}"

find_libxllm() { openonerec_find_libxllm; }

LIB_PATH="$(find_libxllm || true)"
if [[ "${SKIP_XLLM}" != "1" && -z "${LIB_PATH}" ]]; then
  echo "libxllm.so not found" >&2
  exit 1
fi

if [[ "${GRID_MODE}" == "quick" ]]; then
  BATCHES=(32 254)
  INFLIGHTS=(16 32)
elif [[ "${GRID_MODE}" == "inflight" ]]; then
  BATCHES=(254)
  INFLIGHTS=(32 48 64 96 128)
else
  BATCHES=(32 64 128 254)
  INFLIGHTS=(8 16 32 64)
fi
if [[ -n "${BATCHES_OVERRIDE:-}" ]]; then
  read -r -a BATCHES <<< "${BATCHES_OVERRIDE}"
fi
if [[ -n "${INFLIGHTS_OVERRIDE:-}" ]]; then
  read -r -a INFLIGHTS <<< "${INFLIGHTS_OVERRIDE}"
fi

IFS=',' read -r -a VLLM_GPUS <<< "${VLLM_GPU_POOL}"
IFS=',' read -r -a XLLM_GPUS <<< "${XLLM_GPU_POOL}"

JOB_QUEUE=()
for bs in "${BATCHES[@]}"; do
  for inf in "${INFLIGHTS[@]}"; do
    JOB_QUEUE+=("${bs}:${inf}")
  done
done

write_run_config() {
  local cfg_json="${OUT_DIR}/run_config.json"
  local cfg_md="${OUT_DIR}/run_config.md"
  local vllm_ver vllm_defaults
  vllm_ver="$("${PYTHON_BIN}" -c 'import vllm; print(vllm.__version__)' 2>/dev/null || echo unknown)"
  vllm_defaults="$("${PYTHON_BIN}" - <<'PY' 2>/dev/null || echo '{}'
import json
try:
    from vllm.engine.arg_utils import AsyncEngineArgs
    a = AsyncEngineArgs(model="dummy")
    keys = [
        "enforce_eager", "compilation_config", "cuda_graph_sizes",
        "enable_chunked_prefill", "enable_prefix_caching",
        "max_model_len", "dtype", "quantization",
    ]
    out = {k: getattr(a, k, None) for k in keys if hasattr(a, k)}
    print(json.dumps(out, default=str))
except Exception as e:
    print(json.dumps({"error": str(e)}))
PY
)"
  printf '%s' "${vllm_defaults}" > "${OUT_DIR}/.vllm_defaults.json"

  FAIR_OUT_DIR="${OUT_DIR}" \
  FAIR_GRID_MODE="${GRID_MODE}" \
  FAIR_BATCHES="${BATCHES[*]}" \
  FAIR_INFLIGHTS="${INFLIGHTS[*]}" \
  FAIR_PYTHON_BIN="${PYTHON_BIN}" \
  FAIR_VLLM_VER="${vllm_ver}" \
  FAIR_XLLM_DOCKER="${XLLM_DOCKER}" \
  FAIR_XLLM_PYTHON="${XLLM_PYTHON}" \
  FAIR_LIB_PATH="${LIB_PATH:-}" \
  FAIR_FLASHINFER="${FLASHINFER_OPS_PATH}" \
  FAIR_MODEL="${MODEL}" \
  FAIR_DATA_DIR="${DATA_DIR}" \
  FAIR_NUM_BEAMS="${NUM_BEAMS}" \
  FAIR_MAX_THINKING="${MAX_THINKING_TOKENS}" \
  FAIR_MAX_SAMPLES="${MAX_SAMPLES}" \
  FAIR_WARMUP="${WARMUP}" \
  FAIR_GPU_MEM="${GPU_MEM_UTIL}" \
  FAIR_CHUNK="${CHUNK_SIZE}" \
  FAIR_VLLM_GPU="${VLLM_GPU}" \
  FAIR_XLLM_GPU="${XLLM_GPU}" \
  FAIR_REC_WORKER="${XLLM_REC_WORKER}" \
  FAIR_SKIP_VLLM="${SKIP_VLLM}" \
  FAIR_SKIP_XLLM="${SKIP_XLLM}" \
  FAIR_SKIP_ACCURACY="${SKIP_ACCURACY}" \
  FAIR_PARALLEL_MODE="${PARALLEL_MODE}" \
  FAIR_VLLM_GPU_POOL="${VLLM_GPU_POOL}" \
  FAIR_XLLM_GPU_POOL="${XLLM_GPU_POOL}" \
  python3 - <<'PY'
import json, os, platform, subprocess
from datetime import datetime, timezone

out_dir = os.environ["FAIR_OUT_DIR"]
batches = [int(x) for x in os.environ["FAIR_BATCHES"].split()]
inflights = [int(x) for x in os.environ["FAIR_INFLIGHTS"].split()]

def gpu_info():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        return [ln.strip() for ln in r.stdout.strip().splitlines() if ln.strip()]
    except Exception:
        return []

try:
    with open(os.path.join(out_dir, ".vllm_defaults.json"), encoding="utf-8") as fh:
        vllm_defaults = json.load(fh)
except Exception:
    vllm_defaults = {}

cfg = {
    "run_id": os.path.basename(out_dir),
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "hostname": platform.node(),
    "grid": {
        "mode": os.environ["FAIR_GRID_MODE"],
        "batch_sizes": batches,
        "pipeline_inflights": inflights,
        "effective_inflight_formula": "min(batch_size, pipeline_inflight) per macro-batch",
        "grid_points": len(batches) * len(inflights),
    },
    "environment": {
        "node": platform.node(),
        "python_bin": os.environ["FAIR_PYTHON_BIN"],
        "vllm_version": os.environ["FAIR_VLLM_VER"],
        "xllm_docker": os.environ["FAIR_XLLM_DOCKER"],
        "xllm_python": os.environ["FAIR_XLLM_PYTHON"],
        "xllm_lib_path": os.environ.get("FAIR_LIB_PATH", ""),
        "flashinfer_ops_path": os.environ["FAIR_FLASHINFER"],
        "gpus_visible": gpu_info(),
    },
    "shared": {
        "model": os.environ["FAIR_MODEL"],
        "data_dir": os.environ["FAIR_DATA_DIR"],
        "task": "product",
        "split": "test",
        "num_beams": int(os.environ["FAIR_NUM_BEAMS"]),
        "max_sid_tokens": 3,
        "max_thinking_tokens": int(os.environ["FAIR_MAX_THINKING"]),
        "max_samples": int(os.environ["FAIR_MAX_SAMPLES"]),
        "warmup": int(os.environ["FAIR_WARMUP"]),
        "enable_thinking": True,
        "stage1_temperature": 0.0,
        "stage1_top_p": 1.0,
        "stage1_top_k": -1,
        "stage1_repetition_penalty": 1.0,
        "gpu_memory_utilization": float(os.environ["FAIR_GPU_MEM"]),
        "chunked_prefill": True,
        "chunk_size_tokens": int(os.environ["FAIR_CHUNK"]),
        "prefix_caching": False,
    },
    "vllm": {
        "cuda_visible_devices": os.environ["FAIR_VLLM_GPU"],
        "gpu_label": "H800 GPU " + os.environ["FAIR_VLLM_GPU"],
        "runner": "openonerec",
        "pipeline_mode": "cb",
        "v2_cb_max_inflight_requests": "per-grid (see batch runs)",
        "v2_cb_adaptive_inflight_enabled": False,
        "perf_mode": True,
        "gate_a_enabled": False,
        "async_engine_args_explicit": {
            "enable_chunked_prefill": True,
            "enable_prefix_caching": False,
            "max_logprobs": 384,
        },
        "async_engine_args_defaults_unset": vllm_defaults,
        "notes": {
            "enforce_eager": "not set; vLLM default (CUDA graph typically ON)",
            "compilation_config": "not set; torch.compile typically OFF",
            "stage2_path": "cb_pipeline tick loop, max_tokens=1 per beam step",
        },
    },
    "xllm": {
        "cuda_visible_devices": os.environ["FAIR_XLLM_GPU"],
        "gpu_label": "H800 GPU " + os.environ["FAIR_XLLM_GPU"],
        "docker_container": os.environ["FAIR_XLLM_DOCKER"],
        "pipeline_max_inflight": "per-grid (XLLM_MAX_INFLIGHT env)",
        "rec_worker_max_concurrency": int(os.environ["FAIR_REC_WORKER"]),
        "enable_cuda_graph": False,
        "enable_prefix_cache": False,
        "enable_chunked_prefill": True,
        "max_tokens_per_chunk_for_prefill": int(os.environ["FAIR_CHUNK"]),
        "timeout_ms": 1800000,
        "async_submit": True,
        "notes": {
            "cuda_graph": "disabled when inflight>1 (dynamic batch shapes)",
            "stage2_path": "single Request beam_width=num_beams, rec_beam_search kernel",
        },
    },
    "skip_flags": {
        "SKIP_VLLM": os.environ["FAIR_SKIP_VLLM"],
        "SKIP_XLLM": os.environ["FAIR_SKIP_XLLM"],
        "SKIP_ACCURACY": os.environ["FAIR_SKIP_ACCURACY"],
    },
    "parallel": {
        "enabled": os.environ["FAIR_PARALLEL_MODE"] == "1",
        "vllm_gpu_pool": [g.strip() for g in os.environ["FAIR_VLLM_GPU_POOL"].split(",") if g.strip()],
        "xllm_gpu_pool": [g.strip() for g in os.environ["FAIR_XLLM_GPU_POOL"].split(",") if g.strip()],
        "max_concurrent_jobs": (
            len([g.strip() for g in os.environ["FAIR_VLLM_GPU_POOL"].split(",") if g.strip()])
            + len([g.strip() for g in os.environ["FAIR_XLLM_GPU_POOL"].split(",") if g.strip()])
            if os.environ["FAIR_PARALLEL_MODE"] == "1"
            else 2
        ),
    },
}
path = os.path.join(out_dir, "run_config.json")
with open(path, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2, ensure_ascii=False)

lines = [
    "# Fair Compare Run Configuration",
    "",
    "- **Run ID**: " + cfg["run_id"],
    "- **Timestamp (UTC)**: " + cfg["timestamp_utc"],
    "- **Host**: " + cfg["hostname"],
    "- **Grid mode**: " + cfg["grid"]["mode"],
    "- **Grid points**: " + str(cfg["grid"]["grid_points"]) + " (B=" + str(batches) + ", I=" + str(inflights) + ")",
    "",
    "## Environment",
    "",
    "- vLLM version: **" + cfg["environment"]["vllm_version"] + "**",
    "- xLLM lib: " + cfg["environment"]["xllm_lib_path"],
    "- Docker: " + cfg["environment"]["xllm_docker"],
    "",
    "### GPUs",
    "",
]
for g in cfg["environment"]["gpus_visible"]:
    lines.append("- " + g)
lines += [
    "",
    "## Shared Parameters",
    "",
    "| Parameter | Value |",
    "|-----------|-------|",
]
for k, v in cfg["shared"].items():
    lines.append("| " + k + " | " + str(v) + " |")
lines += [
    "",
    "## vLLM Settings",
    "",
    "- GPU: **" + cfg["vllm"]["cuda_visible_devices"] + "**",
    "- Pipeline: " + cfg["vllm"]["pipeline_mode"],
    "- Adaptive inflight: " + str(cfg["vllm"]["v2_cb_adaptive_inflight_enabled"]),
    "",
    "### AsyncEngineArgs (explicit)",
    "",
    "| Key | Value |",
    "|-----|-------|",
]
for k, v in cfg["vllm"]["async_engine_args_explicit"].items():
    lines.append("| " + k + " | " + str(v) + " |")
lines += [
    "",
    "### AsyncEngineArgs (defaults, unset in benchmark)",
    "",
    "```json",
    json.dumps(cfg["vllm"]["async_engine_args_defaults_unset"], indent=2),
    "```",
    "",
    "## xLLM Settings",
    "",
    "- GPU: **" + cfg["xllm"]["cuda_visible_devices"] + "** (via docker exec)",
    "- rec_worker_max_concurrency: **" + str(cfg["xllm"]["rec_worker_max_concurrency"]) + "**",
    "- enable_cuda_graph: **" + str(cfg["xllm"]["enable_cuda_graph"]) + "**",
    "- enable_prefix_cache: **" + str(cfg["xllm"]["enable_prefix_cache"]) + "**",
    "- enable_chunked_prefill: **" + str(cfg["xllm"]["enable_chunked_prefill"]) + "**",
    "",
    "## Parallel Scheduling",
    "",
    "- parallel_mode: **" + str(cfg["parallel"]["enabled"]) + "**",
    "- vllm_gpu_pool: " + str(cfg["parallel"]["vllm_gpu_pool"]),
    "- xllm_gpu_pool: " + str(cfg["parallel"]["xllm_gpu_pool"]),
    "- max_concurrent_jobs: " + str(cfg["parallel"]["max_concurrent_jobs"]),
    "",
]
md_path = os.path.join(out_dir, "run_config.md")
with open(md_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("Wrote " + path)
print("Wrote " + md_path)
PY
}

write_run_config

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

cleanup_vllm_gpu() { openonerec_cleanup_vllm_gpu "$1"; }

validate_report_json() { openonerec_validate_report_json "$1" "$2"; }

run_vllm_once() {
  local bs="$1"
  local inflight="$2"
  local gpu="${3:-${VLLM_GPU}}"
  cleanup_vllm_gpu "${gpu}"
  local tag="vllm_bs${bs}_i${inflight}"
  local report="${OUT_DIR}/${tag}.json"
  local log="${OUT_DIR}/${tag}.log"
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
      --batch-size "${bs}" \
      --openonerec-pipeline-mode cb \
      --v2-cb-max-inflight-requests "${inflight}" \
      --no-v2-cb-adaptive-inflight-enabled \
      --enable-chunked-prefill \
      --no-enable-prefix-caching \
      --perf-mode --no-gate-a-enabled \
      --k-values "1,${NUM_BEAMS}" \
      --output "${report}" \
      2>&1 | tee "${log}"
  )
}

run_vllm_job() {
  local bs="$1"
  local inflight="$2"
  local gpu="$3"
  echo "[fair] vLLM gpu=${gpu} B=${bs} I=${inflight} effective=min(${bs},${inflight})"
  run_vllm_once "${bs}" "${inflight}" "${gpu}"
  if ! validate_report_json "${OUT_DIR}/vllm_bs${bs}_i${inflight}.json" "vllm"; then
    echo "[fair] RETRY vLLM gpu=${gpu} B=${bs} I=${inflight}" >&2
    run_vllm_once "${bs}" "${inflight}" "${gpu}"
    if ! validate_report_json "${OUT_DIR}/vllm_bs${bs}_i${inflight}.json" "vllm"; then
      echo "[fair] FAILED vLLM gpu=${gpu} B=${bs} I=${inflight} (empty performance)" >&2
      return 1
    fi
  fi
}

run_vllm() {
  local bs="$1"
  local inflight="$2"
  local gpu="${3:-${VLLM_GPU}}"
  run_vllm_job "${bs}" "${inflight}" "${gpu}"
  append_manifest "vllm_bs${bs}_i${inflight}" "${OUT_DIR}/vllm_bs${bs}_i${inflight}.json"
}

run_xllm_once() {
  local bs="$1"
  local inflight="$2"
  local gpu="${3:-${XLLM_GPU}}"
  local tag="xllm_bs${bs}_i${inflight}"
  local report="${OUT_DIR}/${tag}.json"
  local log="${OUT_DIR}/${tag}.log"
  local -a cmd=(
    "${XLLM_PYTHON}" -m benchmarks.openonerec.run_benchmark
    --model "${MODEL}"
    --model-path "${MODEL}"
    --data-dir "${DATA_DIR}"
    --task product
    --devices cuda:0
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
    --batch-size "${bs}"
    --pipeline-max-inflight "${inflight}"
    --rec-worker-max-concurrency "${XLLM_REC_WORKER}"
    --lib-path "${LIB_PATH}"
    --timeout-ms 1800000
    --max-tokens-per-chunk-for-prefill "${CHUNK_SIZE}"
    --no-enable-prefix-cache
    --no-enable-cuda-graph
    --enable-chunked-prefill
    --output "${report}"
  )
  if command -v docker >/dev/null 2>&1 && docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "${XLLM_DOCKER}"; then
    docker exec "${XLLM_DOCKER}" bash -lc "
      cd '${ROOT_DIR}' &&
      export LD_LIBRARY_PATH='$(dirname "${LIB_PATH}")':/usr/local/lib/python3.12/dist-packages/tvm_ffi/lib:\${LD_LIBRARY_PATH:-} &&
      export FLASHINFER_OPS_PATH='${FLASHINFER_OPS_PATH}' &&
      export CUDA_VISIBLE_DEVICES='${gpu}' &&
      export XLLM_MAX_INFLIGHT='${inflight}' &&
      ${cmd[*]} 2>&1 | tee '${log}'
    "
  else
    cd "${ROOT_DIR}"
    export LD_LIBRARY_PATH="$(dirname "${LIB_PATH}"):/usr/local/lib/python3.12/dist-packages/tvm_ffi/lib:${LD_LIBRARY_PATH:-}"
    export FLASHINFER_OPS_PATH="${FLASHINFER_OPS_PATH}"
    export XLLM_MAX_INFLIGHT="${inflight}"
    CUDA_VISIBLE_DEVICES="${gpu}" "${cmd[@]}" 2>&1 | tee "${log}"
  fi
}

run_xllm_job() {
  local bs="$1"
  local inflight="$2"
  local gpu="$3"
  echo "[fair] xLLM gpu=${gpu} B=${bs} I=${inflight} effective=min(${bs},${inflight})"
  run_xllm_once "${bs}" "${inflight}" "${gpu}"
  if ! validate_report_json "${OUT_DIR}/xllm_bs${bs}_i${inflight}.json" "xllm"; then
    echo "[fair] RETRY xLLM gpu=${gpu} B=${bs} I=${inflight}" >&2
    run_xllm_once "${bs}" "${inflight}" "${gpu}"
    if ! validate_report_json "${OUT_DIR}/xllm_bs${bs}_i${inflight}.json" "xllm"; then
      echo "[fair] FAILED xLLM gpu=${gpu} B=${bs} I=${inflight} (empty performance)" >&2
      return 1
    fi
  fi
}

run_xllm() {
  local bs="$1"
  local inflight="$2"
  local gpu="${3:-${XLLM_GPU}}"
  run_xllm_job "${bs}" "${inflight}" "${gpu}"
  append_manifest "xllm_bs${bs}_i${inflight}" "${OUT_DIR}/xllm_bs${bs}_i${inflight}.json"
}

run_gpu_pool() {
  local runner="$1"
  shift
  local -a gpu_slots=("$@")
  local q_idx=0
  local -a active_pids=()
  local -a active_gpus=()
  local -a active_jobs=()

  pool_wait_one() {
    local finished_pid="" finished_status=0
    set +e
    wait -n -p finished_pid
    finished_status=$?
    if (( finished_status != 0 )) && [[ -z "${finished_pid}" ]]; then
      finished_pid="${active_pids[0]}"
      wait "${finished_pid}"
      finished_status=$?
    fi
    set -e
    local i
    for i in "${!active_pids[@]}"; do
      if [[ "${active_pids[$i]}" == "${finished_pid}" ]]; then
        echo "[fair] pool ${runner} done gpu=${active_gpus[$i]} job=${active_jobs[$i]} status=${finished_status}"
        unset 'active_pids[i]'
        unset 'active_gpus[i]'
        unset 'active_jobs[i]'
        active_pids=("${active_pids[@]}")
        active_gpus=("${active_gpus[@]}")
        active_jobs=("${active_jobs[@]}")
        return 0
      fi
    done
  }

  while (( q_idx < ${#JOB_QUEUE[@]} )) || (( ${#active_pids[@]} > 0 )); do
    local gpu job bs inf launched=0
    for gpu in "${gpu_slots[@]}"; do
      if (( q_idx >= ${#JOB_QUEUE[@]} )); then
        break
      fi
      local in_use=0
      local g
      for g in "${active_gpus[@]}"; do
        if [[ "${g}" == "${gpu}" ]]; then
          in_use=1
          break
        fi
      done
      if (( in_use )); then
        continue
      fi
      job="${JOB_QUEUE[$q_idx]}"
      IFS=: read -r bs inf <<< "${job}"
      "${runner}" "${bs}" "${inf}" "${gpu}" &
      active_pids+=("$!")
      active_gpus+=("${gpu}")
      active_jobs+=("${job}")
      ((q_idx++)) || true
      launched=1
    done
    if (( launched )); then
      continue
    fi
    if (( ${#active_pids[@]} > 0 )); then
      pool_wait_one
    else
      break
    fi
  done
}

run_pair() {
  local bs="$1"
  local inflight="$2"
  if [[ "${SKIP_VLLM}" != "1" ]]; then
    run_vllm "${bs}" "${inflight}" &
    local vllm_pid=$!
  fi
  if [[ "${SKIP_XLLM}" != "1" ]]; then
    run_xllm "${bs}" "${inflight}"
  fi
  if [[ "${SKIP_VLLM}" != "1" ]]; then
    wait "${vllm_pid}"
  fi
}

echo "[fair] OUT_DIR=${OUT_DIR} GRID_MODE=${GRID_MODE} PARALLEL_MODE=${PARALLEL_MODE}"
echo "[fair] B=${BATCHES[*]} I=${INFLIGHTS[*]} jobs=${#JOB_QUEUE[@]}"
if [[ "${PARALLEL_MODE}" == "1" ]]; then
  echo "[fair] vLLM pool: ${VLLM_GPUS[*]} | xLLM pool: ${XLLM_GPUS[*]}"
  if [[ "${SKIP_VLLM}" != "1" ]]; then
    run_gpu_pool run_vllm_job "${VLLM_GPUS[@]}" &
    vllm_pool_pid=$!
  fi
  if [[ "${SKIP_XLLM}" != "1" ]]; then
    run_gpu_pool run_xllm_job "${XLLM_GPUS[@]}" &
    xllm_pool_pid=$!
  fi
  if [[ "${SKIP_VLLM}" != "1" ]]; then
    wait "${vllm_pool_pid}"
  fi
  if [[ "${SKIP_XLLM}" != "1" ]]; then
    wait "${xllm_pool_pid}"
  fi
else
  for bs in "${BATCHES[@]}"; do
    for inf in "${INFLIGHTS[@]}"; do
      run_pair "${bs}" "${inf}"
    done
  done
fi

echo "]" >> "${MANIFEST}"

# Rebuild manifest from reports (avoid partial writes if a run aborts mid-flight).
openonerec_rebuild_manifest "${OUT_DIR}"

cd "${ROOT_DIR}"
python3 -m benchmarks.openonerec.summarize_fair_compare \
  --dir "${OUT_DIR}" \
  --manifest "${MANIFEST}" \
  --output "${OUT_DIR}/fair_summary.md"

echo "[fair] Done: ${OUT_DIR}/fair_summary.md"
