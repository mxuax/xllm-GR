#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A/B runner init profiles vs reference predictions for pass@32 attribution."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.openonerec.config import BenchmarkConfig
from benchmarks.openonerec.ctypes_bindings import parse_response
from benchmarks.openonerec.data_adapter import BenchmarkSample, OpenOneRecDataAdapter
from benchmarks.openonerec.metrics import AccuracyCollector
from benchmarks.openonerec.model_utils import find_libxllm, resolve_model_path
from benchmarks.openonerec.predictions import load_predictions
from benchmarks.openonerec.sid_utils import get_unique_generations
from benchmarks.openonerec.xllm_runner import RunnerResult, XLLMOpenOneRecRunner


INIT_PROFILES = (
    "current",
    "jun11_estimated",
    "legacy_default",
    "legacy_bs1",
    "legacy_fast_sampler",
    "legacy_graph_default_on",
)


@dataclass(frozen=True)
class ProfileOverrides:
    apply_rec_tuning: bool = True
    block_size: int | None = None
    enable_rec_fast_sampler: bool | None = None
    enable_cuda_graph: bool | None = None
    enable_chunked_prefill: bool | None = None
    max_token_per_req: int | None = None
    max_tokens_per_batch: int | None = None
    max_seqs_per_batch: int | None = None


PROFILE_MAP: dict[str, ProfileOverrides] = {
    "current": ProfileOverrides(),
    # 6/11 13:46 中期 runner：block_size=1、fast_sampler ON、graph 关、seqs=4。
    "jun11_v2": ProfileOverrides(
        block_size=1,
        enable_rec_fast_sampler=True,
        enable_cuda_graph=False,
        enable_chunked_prefill=False,
        max_seqs_per_batch=4,
    ),
    # 仅缩小 scheduler batch，其余同 current（保留 32768+ batch 预算）。
    "current_seqs4": ProfileOverrides(
        max_seqs_per_batch=4,
    ),
    "legacy_default": ProfileOverrides(apply_rec_tuning=False),
    "legacy_bs1": ProfileOverrides(block_size=1),
    "legacy_fast_sampler": ProfileOverrides(enable_rec_fast_sampler=True),
    # 仅验证 init default 里 enable_graph=1 的影响（chunked 仍关）。
    "legacy_graph_default_on": ProfileOverrides(
        enable_cuda_graph=True,
        enable_chunked_prefill=False,
    ),
}


class AttributionRunner(XLLMOpenOneRecRunner):
    def __init__(self, config: BenchmarkConfig, profile: str) -> None:
        super().__init__(config)
        if profile not in PROFILE_MAP:
            raise ValueError(f"unknown profile: {profile}")
        self.profile = profile
        self.overrides = PROFILE_MAP[profile]

    def _apply_rec_init_options(self, opts: ctypes.Structure) -> None:
        if not self.overrides.apply_rec_tuning:
            opts.max_decode_rounds = 0
            opts.beam_width = self.config.num_beams
            opts.max_memory_utilization = self.config.gpu_memory_utilization
            # Default max_cache_size (~1MB) is too small for long OpenOneRec prompts.
            opts.max_cache_size = 0
            opts.max_token_per_req = max(
                8192,
                self.config.max_thinking_tokens + self.config.max_sid_tokens + 4096,
            )
            opts.max_seqs_per_batch = max(self.config.num_beams, self.config.batch_size)
            opts.enable_graph = False
            opts.enable_prefill_piecewise_graph = False
            opts.enable_graph_mode_decode_no_padding = False
            return
        super()._apply_rec_init_options(opts)
        if self.overrides.block_size is not None:
            opts.block_size = self.overrides.block_size
        if self.overrides.enable_rec_fast_sampler is not None:
            opts.enable_rec_fast_sampler = self.overrides.enable_rec_fast_sampler
        if self.overrides.enable_cuda_graph is not None:
            g = bool(self.overrides.enable_cuda_graph)
            opts.enable_graph = g
            opts.enable_prefill_piecewise_graph = g
            opts.enable_graph_mode_decode_no_padding = g
        if self.overrides.enable_chunked_prefill is not None:
            opts.enable_chunked_prefill = bool(self.overrides.enable_chunked_prefill)
        if self.overrides.max_token_per_req is not None:
            opts.max_token_per_req = self.overrides.max_token_per_req
        if self.overrides.max_tokens_per_batch is not None:
            opts.max_tokens_per_batch = self.overrides.max_tokens_per_batch
        if self.overrides.max_seqs_per_batch is not None:
            opts.max_seqs_per_batch = self.overrides.max_seqs_per_batch


def _select_samples(
    all_samples: list[BenchmarkSample],
    *,
    sample_ids: list[str] | None,
    offset: int,
    count: int,
    seed: int,
) -> list[BenchmarkSample]:
    import random

    selected: list[BenchmarkSample] = []
    if sample_ids:
        by_id = {s.sample_id: s for s in all_samples}
        selected = [by_id[sid] for sid in sample_ids if sid in by_id]
    if len(selected) < count:
        rng = random.Random(seed)
        used = {s.sample_id for s in selected}
        pool = [s for s in all_samples if s.sample_id not in used]
        rng.shuffle(pool)
        start = offset if not sample_ids else 0
        selected.extend(pool[start : start + (count - len(selected))])
    return sorted(selected[:count], key=lambda s: int(s.sample_id))


def _results_from_rows(rows: list[dict]) -> list[RunnerResult]:
    out: list[RunnerResult] = []
    for r in rows:
        suffixes = r.get("generation_suffix_topk") or [""]
        shared = r.get("shared_text", "")
        out.append(
            RunnerResult(
                sample_id=str(r["sample_id"]),
                generations=[shared + suffixes[0]],
                predicted_sids=list(r.get("predicted_sids_topk", [])),
                ground_truth=r.get("ground_truth", ""),
                latency_ms=float(r.get("latency_ms", 0)),
                stage1_latency_ms=float(r.get("stage1_latency_ms", 0)),
                stage2_latency_ms=float(r.get("stage2_latency_ms", 0)),
            )
        )
    return out


def _pass_at_32(results: list[RunnerResult]) -> float:
    return AccuracyCollector().compute(results).pass_at_k[32]


def _compare_results(a: list[RunnerResult], b: list[RunnerResult]) -> dict[str, Any]:
    amap = {r.sample_id: r for r in a}
    bmap = {r.sample_id: r for r in b}
    common = sorted(set(amap) & set(bmap), key=lambda x: int(x))
    acc = AccuracyCollector()
    stage1_same = 0
    sid1_same = 0
    pass_flips = 0
    for sid in common:
        ra, rb = amap[sid], bmap[sid]
        ga = (ra.generations[0] if ra.generations else "")[:500]
        gb = (rb.generations[0] if rb.generations else "")[:500]
        if ga == gb:
            stage1_same += 1
        if (ra.predicted_sids[:1] or [""])[0] == (rb.predicted_sids[:1] or [""])[0]:
            sid1_same += 1
        pa = acc.compute([ra]).pass_at_k[32] > 0
        pb = acc.compute([rb]).pass_at_k[32] > 0
        if pa != pb:
            pass_flips += 1
    return {
        "samples": len(common),
        "pass_at_32_a": _pass_at_32([amap[s] for s in common]),
        "pass_at_32_b": _pass_at_32([bmap[s] for s in common]),
        "stage1_prefix_match_rate": stage1_same / len(common) if common else 0.0,
        "sid_top1_match_rate": sid1_same / len(common) if common else 0.0,
        "pass_flips": pass_flips,
    }


def run_profile(
    config: BenchmarkConfig,
    profile: str,
    samples: list[BenchmarkSample],
) -> list[RunnerResult]:
    runner = AttributionRunner(config, profile)
    runner.setup()
    try:
        return runner.run_batch(samples)
    finally:
        runner.teardown()


def main() -> None:
    parser = argparse.ArgumentParser(description="Runner init profile A/B attribution")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--model", type=str, default="OpenOneRec/OneRec-1.7B")
    parser.add_argument("--lib-path", type=str, default="")
    parser.add_argument("--devices", type=str, default="cuda:0")
    parser.add_argument("--reference", type=str, default="", help="6/11 predictions jsonl")
    parser.add_argument("--profiles", type=str, default=",".join(INIT_PROFILES))
    parser.add_argument("--sample-ids", type=str, default="", help="comma-separated ids")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeat", type=int, default=1, help="repeat current profile")
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--gpu-mem", type=float, default=0.5)
    args = parser.parse_args()

    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    sample_ids = [s.strip() for s in args.sample_ids.split(",") if s.strip()] or None

    config = BenchmarkConfig(
        model=args.model,
        data_dir=args.data_dir,
        devices=args.devices,
        lib_path=args.lib_path or str(find_libxllm("")),
        gpu_memory_utilization=args.gpu_mem,
        num_beams=16,
        max_thinking_tokens=1000,
        enable_thinking=True,
        temperature=0.0,
        max_samples=100000,
    )

    adapter = OpenOneRecDataAdapter(
        config.data_dir, "product", "test", config.model, enable_thinking=True
    )
    all_samples = adapter.load_samples()
    samples = _select_samples(
        all_samples,
        sample_ids=sample_ids,
        offset=args.offset,
        count=args.count,
        seed=args.seed,
    )
    print(f"selected {len(samples)} samples ids={[s.sample_id for s in samples[:5]]}...")

    ref_results: list[RunnerResult] | None = None
    if args.reference:
        ref_results = _results_from_rows(load_predictions(args.reference))
        ref_map = {r.sample_id: r for r in ref_results}
        ref_subset = [ref_map[s.sample_id] for s in samples if s.sample_id in ref_map]
        print(f"reference pass@32 on subset: {_pass_at_32(ref_subset):.4f}")

    report: dict[str, Any] = {
        "meta": {
            "profiles": profiles,
            "sample_count": len(samples),
            "sample_ids": [s.sample_id for s in samples],
            "seed": args.seed,
            "offset": args.offset,
            "reference": args.reference,
            "libxllm": config.lib_path,
            "model_path": resolve_model_path(config.model, config.model_path),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "profiles": {},
        "pairwise": [],
    }

    profile_results: dict[str, list[RunnerResult]] = {}
    for profile in profiles:
        runs: list[list[RunnerResult]] = []
        n_repeat = args.repeat if profile == "current" else 1
        for rep in range(n_repeat):
            tag = profile if args.repeat == 1 else f"{profile}_run{rep}"
            print(f"=== running {tag} ===")
            t0 = time.perf_counter()
            runs.append(run_profile(config, profile, samples))
            elapsed = time.perf_counter() - t0
            print(f"{tag} pass@32={_pass_at_32(runs[-1]):.4f} elapsed={elapsed:.1f}s")
        profile_results[profile] = runs[0]
        report["profiles"][profile] = {
            "pass_at_32": _pass_at_32(runs[0]),
            "repeat_pass_at_32": [_pass_at_32(r) for r in runs],
            "repeat_stage1_match": (
                _compare_results(runs[0], runs[1])["stage1_prefix_match_rate"]
                if len(runs) > 1
                else None
            ),
        }
        if ref_results:
            ref_subset = [
                next(r for r in ref_results if r.sample_id == s.sample_id)
                for s in samples
                if any(r.sample_id == s.sample_id for r in ref_results)
            ]
            cmp = _compare_results(runs[0], ref_subset)
            cmp["vs"] = f"{profile}_vs_reference"
            report["profiles"][profile]["vs_reference"] = cmp

    keys = list(profile_results.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            cmp = _compare_results(profile_results[a], profile_results[b])
            cmp["vs"] = f"{a}_vs_{b}"
            report["pairwise"].append(cmp)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
