# SPDX-License-Identifier: Apache-2.0
"""Benchmark configuration for xLLM OpenOneRec."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class BenchmarkConfig:
    model: str = ""
    model_path: str = ""
    data_dir: str = ""
    task: str = "product"
    split: str = "test"
    devices: str = "cuda:0"

    num_beams: int = 16
    max_sid_tokens: int = 3
    max_thinking_tokens: int = 1000
    enable_thinking: bool = True
    temperature: float = 0.0
    top_p: float = 0.95
    top_k: int = 50
    stage1_repetition_penalty: float = 1.0

    max_samples: int = 256
    sample_seed: int = -1
    sample_offset: int = 0
    warmup: int = 2
    batch_size: int = 32
    rec_worker_max_concurrency: int = 1
    pipeline_max_inflight: int = 16
    use_async_openonerec: bool = True
    seed: int = 42

    lib_path: str = ""
    timeout_ms: int = 300_000
    gpu_memory_utilization: float = 0.9
    enable_cuda_graph: bool = True
    enable_chunked_prefill: bool = True
    enable_prefix_cache: bool = False
    max_tokens_per_chunk_for_prefill: int = 1024

    enable_profiling: bool = False
    profiling_level: str = "lite"
    profiling_output: str = ""
    output: str = "results/xllm_onerec_report.json"

    metrics_exclude_warmup: bool = True
