# SPDX-License-Identifier: Apache-2.0
"""Benchmark reporter aligned with vllm-gr-v2 schema."""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from benchmarks.openonerec.config import BenchmarkConfig
from benchmarks.openonerec.metrics import AccuracyMetrics, PerfMetrics


class BenchmarkReporter:
    def __init__(self, config: BenchmarkConfig) -> None:
        self.config = config
        self.perf: dict[str, PerfMetrics] = {}
        self.accuracy: dict[str, AccuracyMetrics] = {}

    def add_perf(self, runner_name: str, metrics: PerfMetrics) -> None:
        self.perf[runner_name] = metrics

    def add_accuracy(self, runner_name: str, metrics: AccuracyMetrics) -> None:
        self.accuracy[runner_name] = metrics

    def _get_gpu_info(self) -> str:
        if not torch.cuda.is_available():
            return "N/A"
        props = torch.cuda.get_device_properties(0)
        mem_gb = props.total_memory / (1024**3)
        return f"{props.name} ({mem_gb:.1f} GB)"

    def _get_libxllm_sha256(self) -> str:
        lib_path = self.config.lib_path
        if not lib_path:
            return ""
        path = Path(lib_path)
        if not path.is_file():
            return ""
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "meta": {
                "model": self.config.model,
                "task": self.config.task,
                "num_beams": self.config.num_beams,
                "enable_thinking": self.config.enable_thinking,
                "max_thinking_tokens": self.config.max_thinking_tokens,
                "max_sid_tokens": self.config.max_sid_tokens,
                "temperature": self.config.temperature,
                "backend": "xllm",
                "max_samples": self.config.max_samples,
                "sample_seed": self.config.sample_seed,
                "sample_offset": self.config.sample_offset,
                "warmup": self.config.warmup,
                "batch_size": self.config.batch_size,
                "pipeline_max_inflight": self.config.pipeline_max_inflight,
                "openonerec_max_inflight": self.config.pipeline_max_inflight,
                "rec_worker_max_concurrency": self.config.rec_worker_max_concurrency,
                "use_async_openonerec": self.config.use_async_openonerec,
                "enable_cuda_graph": self.config.enable_cuda_graph,
                "enable_chunked_prefill": self.config.enable_chunked_prefill,
                "enable_prefix_cache": self.config.enable_prefix_cache,
                "gpu_memory_utilization": self.config.gpu_memory_utilization,
                "devices": self.config.devices,
                "max_tokens_per_chunk_for_prefill": (
                    self.config.max_tokens_per_chunk_for_prefill
                ),
                "enable_profiling": self.config.enable_profiling,
                "profiling_level": self.config.profiling_level,
                "gpu": self._get_gpu_info(),
                "platform": platform.platform(),
                "lib_path": self.config.lib_path,
                "libxllm_sha256": self._get_libxllm_sha256(),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
            "performance": {k: v.to_dict() for k, v in self.perf.items()},
            "accuracy": {k: v.to_dict() for k, v in self.accuracy.items()},
        }

    def save(self, path: str) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
