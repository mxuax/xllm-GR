# xLLM OpenOneRec Adaptation Summary

> Reference node: hk01dgx036 (H800 GPUs 4–7) | Model: OneRec-1.7B | Baseline: vLLM-gr-v2-xms CB pipeline

---

## 1. Features Added for OpenOneRec

### 1.1 Two-Stage Inference Pipeline (Core)

OpenOneRec is not a single `generate()` call. It is a fixed **Stage1 (thinking) + Stage2 (SID beam)** pipeline:

| Stage | Behavior | xLLM implementation |
|-------|----------|----------------------|
| Stage1 | Long CoT decode until `<\|sid_begin\|>` | `OpenOneRecSession` → `:stage1` request via `ContinuousScheduler` |
| Stage2 | Beam search on shared prefix, beam=32, max_sid_tokens=3 | Single request with `beam_width=32` + `rec_beam_search` kernel |

**Key C++ modules** (`xllm/core/openonerec/`):

- `OpenOneRecSessionManager` — parent session state machine, Stage2 FIFO queue, async completion callbacks
- `OpenOneRecKVBridge` — register/reuse Stage1 KV blocks; skip duplicate Stage2 prefill
- `OpenOneRecAdmissionController` — Stage1 admission by `max_inflight` and KV pressure

**Orchestration path**: `openonerec_orchestrator` → `RecMaster::schedule_openonerec_request` → `SessionManager`

### 1.2 C API

Exposed in `xllm/c_api/rec.h`:

- `xllm_rec_openonerec_generate` — synchronous
- `xllm_rec_openonerec_generate_async` + `try_get` — async continuous batching
- Environment variable `XLLM_MAX_INFLIGHT` controls pipeline concurrency

### 1.3 Python Benchmark Layer

Under `benchmarks/openonerec/`:

- `run_benchmark.py` — main CLI (macro-batch, warmup, perf/accuracy)
- `xllm_runner.py` — ctypes bindings; async path submits via `generate_async` + drain
- `summarize_fair_compare.py` — summarize (B, I) grid results

---

## 2. New Capabilities

These axes are **independent**. Semantics are aligned with vLLM for fair comparison:

| Feature | CLI / config | Role |
|---------|--------------|------|
| **Async continuous batching** | On by default; `--disable-async-openonerec` to disable | Interleave Stage1/Stage2 across parents |
| **Pipeline inflight** | `--pipeline-max-inflight` / `XLLM_MAX_INFLIGHT` | Cap concurrent parent sessions in the engine |
| **Macro-batch** | `--batch-size` | Client submit chunk size; effective concurrency ≈ `min(B, I)` |
| **Rec worker parallelism** | `--rec-worker-max-concurrency` | Parallel GPU forward pipelines |
| **Chunked prefill** | `--enable-chunked-prefill` | Split long prefills into chunks |
| **CUDA Graph** | `--enable-cuda-graph` | OK at low inflight on single GPU; **must disable when inflight > 1** |
| **KV Bridge** | Internal | Zero-copy Stage1 prefix reuse in Stage2 |
| **Dedicated Stage2 kernel** | `rec_beam_search.cu` | 32 beams parallel inside the kernel (not 32 sub-requests) |

**Key difference vs vLLM**: vLLM CB Stage2 issues one-step AsyncLLM sub-requests per beam (`max_tokens=1`). xLLM uses **two engine requests per parent** (`:stage1` + `:stage2`).

---

## 3. Benchmark Results

### 3.1 Fair compare (single GPU, B×I grid)

Directory: `compare_results/fair_compare_20260626_102511/`

| B | I | vLLM req/s | xLLM req/s | vLLM S2 (ms) | xLLM S2 (ms) |
|---:|---:|---:|---:|---:|---:|
| 32 | 16 | 1.31 | 1.75 | ~4,884 | ~60 |
| 32 | 32 | 1.31 | 4.28 | ~9,162 | ~132 |
| 254 | 32 | 1.36 | 4.48 | ~36,938 | ~45 |

**Takeaway**: With aligned (B, I), xLLM achieves **~3.3×** throughput. The gap is almost entirely **Stage2** (vLLM: seconds–tens of seconds vs xLLM: tens of milliseconds).

### 3.2 Inflight sweep (B=254, single-GPU xLLM)

Directory: `compare_results/fair_inflight_20260629_run/`

| I | xLLM req/s | S1 (ms) | S2 (ms) |
|---:|---:|---:|---:|
| 32 | 4.35 | 5,996 | 46 |
| 48 | 5.13 | 6,167 | 54 |
| 64 | 5.43 | 6,855 | 92 |
| **96** | **5.93** | 8,445 | 103 |
| 128 | 5.71 | 9,408 | 173 |

Throughput rises with inflight until I≈96; at I=128, longer Stage1 latency slightly reduces end-to-end throughput.

### 3.3 Four-GPU parallel compare (vLLM on GPUs 4–5, xLLM on GPUs 6–7)

Directory: `compare_results/fair_4gpu_parallel_20260629_run/`

| I | vLLM req/s | xLLM req/s | Ratio |
|---:|---:|---:|---:|
| 32 | 1.39 | 4.29 | 3.1× |
| 48 | 1.39 | 5.14 | 3.7× |
| 64 | **1.42** | 5.01 | 3.5× |
| 96 | 1.37 | 5.89 | 4.3× |
| 128 | 1.37 | **7.14** | 5.2× |

- **vLLM**: ~1.37–1.42 req/s, largely insensitive to inflight; Stage2 dominates latency
- **xLLM**: **7.14 req/s @ I=128** (no regression from parallel job scheduling)
- **`batch_size`** only affects client-side chunking; engine concurrency is governed by **I**

### 3.4 Other experiments (reference)

| Experiment | Finding |
|------------|---------|
| Chunked prefill on/off | <5% impact on both frameworks |
| TP2 (sync) | Lower Stage2 latency; slower Stage1 due to comm; TP4 NCCL timeout still open |
| CUDA graph (inflight=1) | Useful at low concurrency; must disable at high inflight |

---

## 4. Benchmark Script Layout (after refactor)

```
scripts/
  openonerec/
    benchmark_common.sh      # shared: lib lookup, docker exec, JSON validation, manifest
  smoke_test_openonerec.sh   # CI smoke test
  validate_openonerec_cb.sh  # async CB correctness gate
  perf_fair_compare_vllm_xllm.sh   # main entry: fair (B,I) grid + PARALLEL_MODE
  perf_fair_compare_4gpu_parallel.sh  # preset: parallel on GPUs 4–7
  perf_sweep_vllm_xllm.sh    # chunked prefill on/off sweep
  perf_tune_openonerec_grid.sh     # inflight × worker × graph tuning
  perf_multigpu_openonerec.sh      # TP1/2/4
```

**Deprecated / merged** (thin wrappers around the scripts above):

- `perf_sweep_4gpu_parallel.sh` → `perf_sweep` + `RUN_ONLY` + parallel launch
- `rerun_xllm_4gpu_036.sh` → `perf_sweep` + `SKIP_VLLM=1`
- `run_xllm_sync_sweep.sh` → sync mode via `run_benchmark --disable-async-openonerec`

**Accuracy compare** (with prediction dumps): `compare_openonerec_vllm_xllm.sh`.

---

## 5. Docker Runtime

- Dev container name on 036: `gallant_elgamal`
- Frozen image: `xllm-openonerec-runtime:latest` (see `scripts/docker/commit_runtime_image.sh`)
- Required mounts: workspace, `FLASHINFER_OPS_PATH=/flashinfer_ops`

```bash
# Commit from a running container (on the benchmark host)
bash scripts/docker/commit_runtime_image.sh

# Start from image (example)
docker run -d --gpus '"device=6"' --name xllm-bench \
  -v /path/to/xllm:/workspace/xllm \
  -v /flashinfer_ops:/flashinfer_ops \
  xllm-openonerec-runtime:latest sleep infinity
```
