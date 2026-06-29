# xLLM OpenOneRec

High-performance **OpenOneRec** two-stage recommendation inference on xLLM, with fair benchmarking against vLLM.

OpenOneRec is not a single `generate()` call. Each sample runs **Stage1** (long CoT thinking until `<|sid_begin|>`) followed by **Stage2** (SID beam search, typically beam=32). xLLM implements this as a native engine pipeline with KV reuse and a dedicated Stage2 kernel—rather than emulating beams as many one-token sub-requests.

**Deep dive**: [docs/openonerec/adaptation_summary.md](../../docs/openonerec/adaptation_summary.md)

---

## Why xLLM vs vLLM

| | vLLM (CB pipeline) | xLLM (this repo) |
|---|-------------------|------------------|
| Stage2 execution | One `max_tokens=1` sub-request **per beam** in a Python tick loop | **One engine request** with `beam_width=32` + `rec_beam_search.cu` |
| Requests per parent | Many async sub-requests | Two (`:stage1` + `:stage2`) |
| Stage1 KV in Stage2 | Re-prefill or partial reuse | **KV Bridge** — register/reuse Stage1 blocks, skip duplicate prefill |
| Concurrency knob | `v2_cb_max_inflight_requests` | `pipeline_max_inflight` / `XLLM_MAX_INFLIGHT` |
| Typical Stage2 latency | Seconds to tens of seconds | Tens to hundreds of ms |

The throughput gap in benchmarks is almost entirely **Stage2**; Stage1 latencies are comparable.

### Adaptation layout

```
xllm/core/openonerec/          # C++ session manager, KV bridge, admission
xllm/c_api/rec.h               # xllm_rec_openonerec_generate[_async]
benchmarks/openonerec/         # Python benchmark + ctypes runner
scripts/perf_fair_compare_*.sh # Fair vLLM vs xLLM grids
```

---

## Deploy

### 1. Build `libxllm.so`

On a CUDA host (H800 / A100 / etc.):

```bash
cd /path/to/xllm
python setup.py build --generate-so true
```

The shared library is typically at:

`build/lib.linux-x86_64-cpython-3XX/xllm/libxllm.so`

### 2. Runtime image (recommended)

Use the frozen benchmark image or build from a dev container:

```bash
# From a running container with deps + built libxllm.so
bash scripts/docker/commit_runtime_image.sh
```

See [docker/README.md](../../docker/README.md) for `docker run` / save / load.

```bash
docker run -d --gpus '"device=0"' --name xllm-bench \
  -v "$(pwd)":/workspace/xllm \
  -v /flashinfer_ops:/flashinfer_ops \
  -e FLASHINFER_OPS_PATH=/flashinfer_ops \
  -w /workspace/xllm \
  xllm-openonerec-runtime:latest sleep infinity
```

### 3. Data and model

- **Model**: `OpenOneRec/OneRec-1.7B` (Hugging Face)
- **Benchmark data**: OpenOneRec-RecIF `benchmark_data` (e.g. `product` task, 254 test samples)

Point `--data-dir` at your local copy of the RecIF benchmark tree.

### 4. Environment

| Variable | Role |
|----------|------|
| `XLLM_MAX_INFLIGHT` | Engine pipeline concurrency (same semantics as `--pipeline-max-inflight`) |
| `FLASHINFER_OPS_PATH` | Path to FlashInfer ops inside Docker |

---

## Use

### Smoke test (1 sample)

```bash
bash scripts/smoke_test_openonerec.sh OpenOneRec/OneRec-1.7B cuda:0
```

### Production-like benchmark run

```bash
python -m benchmarks.openonerec.run_benchmark \
  --model OpenOneRec/OneRec-1.7B \
  --data-dir /path/to/OpenOneRec-RecIF/benchmark_data \
  --task product \
  --max-samples 254 \
  --warmup 16 \
  --enable-thinking \
  --num-beams 32 \
  --batch-size 254 \
  --pipeline-max-inflight 96 \
  --rec-worker-max-concurrency 4 \
  --no-enable-cuda-graph \
  --enable-chunked-prefill \
  --lib-path build/lib.linux-x86_64-cpython-312/xllm/libxllm.so \
  --output results/xllm_onerec_report.json
```

### Key tuning knobs

| Flag | Meaning |
|------|---------|
| `--batch-size` | Client macro-batch (chunk size for submits). Effective engine concurrency ≈ `min(B, I)`. |
| `--pipeline-max-inflight` | Max concurrent parent sessions in the engine. **Primary throughput lever.** |
| `--rec-worker-max-concurrency` | Parallel GPU forward pipelines for rec worker. |
| `--enable-cuda-graph` | Helps at **low** inflight only; **disable when inflight > 1**. |
| `--disable-async-openonerec` | Sync path (debug / correctness). |
| `--enable-chunked-prefill` | Split long prefills; minor impact in our sweeps. |

Async continuous batching is **on by default** so Stage1 and Stage2 from different parents can interleave.

### Compare accuracy with a vLLM report

```bash
python -m benchmarks.openonerec.compare_with_vllm \
  --vllm-report /path/to/vllm_report.json \
  --xllm-report results/xllm_onerec_report.json \
  --output results/openonerec_compare.md
```

---

## Performance vs vLLM

Benchmarks use aligned semantics: same model, 254 samples, beam=32, warmup=16.  
`batch_size = B` (client chunking), `inflight = I` (pipeline cap), effective concurrency ≈ `min(B, I)`.

Baseline vLLM: **vLLM-gr-v2-xms** continuous-batching OpenOneRec pipeline.  
Hardware reference: **NVIDIA H800**, single-GPU jobs unless noted.

### Single-GPU fair compare (B=254, varying I)

| I | vLLM req/s | xLLM req/s | Ratio | vLLM S2 (ms) | xLLM S2 (ms) |
|---:|---:|---:|---:|---:|---:|
| 32 | 1.36 | 4.48 | **3.3×** | ~36,938 | ~45 |
| 32 (B=32) | 1.31 | 4.28 | 3.3× | ~9,162 | ~132 |

xLLM reaches **~3.3×** end-to-end throughput; Stage2 is where vLLM spends most of the time.

### xLLM inflight sweep (B=254, single GPU)

| I | xLLM req/s | S1 (ms) | S2 (ms) |
|---:|---:|---:|---:|
| 32 | 4.35 | 5,996 | 46 |
| 64 | 5.43 | 6,855 | 92 |
| **96** | **5.93** | 8,445 | 103 |
| 128 | 5.71 | 9,408 | 173 |

Peak throughput around **I≈96**; higher inflight increases Stage1 queueing.

### Four-GPU parallel sweep (vLLM GPUs 4–5, xLLM GPUs 6–7)

| I | vLLM req/s | xLLM req/s | Ratio |
|---:|---:|---:|---:|
| 32 | 1.39 | 4.29 | 3.1× |
| 64 | 1.42 | 5.01 | 3.5× |
| 96 | 1.37 | 5.89 | 4.3× |
| 128 | 1.37 | **7.14** | **5.2×** |

vLLM stays ~**1.37–1.42 req/s** (Stage2-bound, weak scaling with inflight).  
xLLM scales to **7.14 req/s @ I=128** on a single GPU per job.

> Full tables and experiment notes: [adaptation_summary.md §3](../../docs/openonerec/adaptation_summary.md#3-benchmark-results)

### Reproduce fair compare

**Single machine, serial grid:**

```bash
export GRID_MODE=inflight   # or quick | full
bash scripts/perf_fair_compare_vllm_xllm.sh
```

**4-GPU parallel** (vLLM on GPUs 4–5, xLLM on 6–7):

```bash
export VLLM_GPU_POOL=4,5
export XLLM_GPU_POOL=6,7
bash scripts/perf_fair_compare_4gpu_parallel.sh
```

Outputs land in `compare_results/` (`fair_summary.md`, per-run JSON, `run_config.md`). Summarize with:

```bash
python -m benchmarks.openonerec.summarize_fair_compare --dir compare_results/<run_dir>
```

---

## Benchmark scripts

| Script | Purpose |
|--------|---------|
| `scripts/smoke_test_openonerec.sh` | CI smoke (1 sample) |
| `scripts/validate_openonerec_cb.sh` | Async CB correctness gate |
| `scripts/perf_fair_compare_vllm_xllm.sh` | Main fair (B, I) grid vs vLLM |
| `scripts/perf_fair_compare_4gpu_parallel.sh` | 4-GPU parallel preset |
| `scripts/perf_sweep_vllm_xllm.sh` | Chunked prefill on/off |
| `scripts/perf_tune_openonerec_grid.sh` | Inflight × worker × CUDA graph |
| `scripts/perf_multigpu_openonerec.sh` | Tensor parallel TP1/2/4 |
| `scripts/compare_openonerec_vllm_xllm.sh` | Accuracy + prediction dumps |

Shared helpers: `scripts/openonerec/benchmark_common.sh`

---

## C API (embedding)

```c
// Synchronous
xllm_rec_openonerec_generate(...);

// Async continuous batching
xllm_rec_openonerec_generate_async(...);
xllm_rec_openonerec_try_get(...);
```

Set `XLLM_MAX_INFLIGHT` before engine init to cap pipeline concurrency. See `xllm/c_api/rec.h`.
