# SPDX-License-Identifier: Apache-2.0
"""Accuracy and performance metrics."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import torch

from benchmarks.openonerec.sid_utils import extract_id_from_generation
from benchmarks.openonerec.xllm_runner import RunnerResult

SID_BEGIN = "<|sid_begin|>"
SID_END = "<|sid_end|>"


def extract_sids_from_answer(answer: str) -> set[str]:
    out: set[str] = set()
    for part in answer.split(SID_BEGIN):
        if SID_END in part:
            sid = part.split(SID_END)[0].strip()
            if sid:
                out.add(sid)
    return out


def extract_first_sid_from_answer(answer: str) -> str:
    for part in answer.split(SID_BEGIN):
        if SID_END in part:
            sid = part.split(SID_END)[0].strip()
            if sid:
                return sid
    return ""


@dataclass
class AccuracyMetrics:
    pass_at_k: dict[int, float] = field(default_factory=dict)
    position1_pass_at_k: dict[int, float] = field(default_factory=dict)
    recall_at_k: dict[int, float] = field(default_factory=dict)
    num_samples: int = 0

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {}
        for k, v in self.pass_at_k.items():
            d[f"pass@{k}"] = round(v, 6)
        for k, v in self.position1_pass_at_k.items():
            d[f"position1_pass@{k}"] = round(v, 6)
        for k, v in self.recall_at_k.items():
            d[f"recall@{k}"] = round(v, 6)
        d["num_samples"] = self.num_samples
        return d


@dataclass
class PerfMetrics:
    e2e_latency_ms: float = 0.0
    avg_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p90_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    throughput_req_s: float = 0.0
    token_throughput_s: float = 0.0
    avg_stage1_latency_ms: float = 0.0
    avg_stage2_latency_ms: float = 0.0
    gpu_memory_peak_gb: float = 0.0
    num_samples: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "e2e_latency_ms": round(self.e2e_latency_ms, 2),
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "p50_latency_ms": round(self.p50_latency_ms, 2),
            "p90_latency_ms": round(self.p90_latency_ms, 2),
            "p99_latency_ms": round(self.p99_latency_ms, 2),
            "throughput_req_s": round(self.throughput_req_s, 4),
            "token_throughput_s": round(self.token_throughput_s, 2),
            "avg_stage1_latency_ms": round(self.avg_stage1_latency_ms, 2),
            "avg_stage2_latency_ms": round(self.avg_stage2_latency_ms, 2),
            "gpu_memory_peak_gb": round(self.gpu_memory_peak_gb, 3),
            "num_samples": self.num_samples,
        }


class AccuracyCollector:
    def __init__(self, k_values: list[int] | None = None) -> None:
        self.k_values = k_values or [1, 32]

    def compute(self, results: list[RunnerResult]) -> AccuracyMetrics:
        if not results:
            return AccuracyMetrics()
        n = len(results)
        valid_ks = [k for k in self.k_values if k > 0]
        pass_acc = {k: 0 for k in valid_ks}
        pos1_acc = {k: 0 for k in valid_ks}
        recall_acc = {k: 0.0 for k in valid_ks}

        for r in results:
            gt_sids = extract_sids_from_answer(r.ground_truth)
            first_sid = extract_first_sid_from_answer(r.ground_truth)
            preds = r.predicted_sids
            for k in valid_ks:
                top_k = preds[:k]
                if gt_sids and any(s in gt_sids for s in top_k):
                    pass_acc[k] += 1
                if first_sid and first_sid in top_k:
                    pos1_acc[k] += 1
                if gt_sids:
                    hit = len(set(top_k) & gt_sids)
                    recall_acc[k] += hit / len(gt_sids)

        return AccuracyMetrics(
            pass_at_k={k: pass_acc[k] / n for k in valid_ks},
            position1_pass_at_k={k: pos1_acc[k] / n for k in valid_ks},
            recall_at_k={k: recall_acc[k] / n for k in valid_ks},
            num_samples=n,
        )


class PerfCollector:
    def __init__(self) -> None:
        self._start_time = 0.0
        self._end_time = 0.0
        self._gpu_peak_gb = 0.0

    def start(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self._start_time = time.perf_counter()

    def stop(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            self._gpu_peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        self._end_time = time.perf_counter()

    @staticmethod
    def _percentile_index(n: int, q: float) -> int:
        if n <= 0:
            return 0
        return min(n - 1, max(0, int(q * n) - 1))

    def compute(self, results: list[RunnerResult]) -> PerfMetrics:
        if not results:
            return PerfMetrics()
        wall_time_ms = (self._end_time - self._start_time) * 1000.0
        latencies = sorted(r.latency_ms for r in results)
        n = len(latencies)
        total_tokens = sum(r.num_output_tokens for r in results)
        wall_time_s = wall_time_ms / 1000.0
        stage1_lats = [r.stage1_latency_ms for r in results if r.stage1_latency_ms > 0]
        stage2_lats = [r.stage2_latency_ms for r in results if r.stage2_latency_ms > 0]
        return PerfMetrics(
            e2e_latency_ms=wall_time_ms,
            avg_latency_ms=sum(latencies) / n,
            p50_latency_ms=latencies[self._percentile_index(n, 0.50)],
            p90_latency_ms=latencies[self._percentile_index(n, 0.90)],
            p99_latency_ms=latencies[self._percentile_index(n, 0.99)],
            throughput_req_s=n / wall_time_s if wall_time_s > 0 else 0.0,
            token_throughput_s=total_tokens / wall_time_s if wall_time_s > 0 else 0.0,
            avg_stage1_latency_ms=sum(stage1_lats) / len(stage1_lats) if stage1_lats else 0.0,
            avg_stage2_latency_ms=sum(stage2_lats) / len(stage2_lats) if stage2_lats else 0.0,
            gpu_memory_peak_gb=self._gpu_peak_gb,
            num_samples=n,
        )


def enrich_runner_results(results: list[RunnerResult], num_beams: int) -> None:
    for result in results:
        if result.predicted_sids:
            continue
        result.predicted_sids = []
        for gen in result.generations:
            sid = extract_id_from_generation(gen)
            if sid and sid not in result.predicted_sids:
                result.predicted_sids.append(sid)
            if len(result.predicted_sids) >= num_beams:
                break
