#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bisect 6/11 -> 6/12 pass@32 regression by replaying runner init profiles."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.openonerec.attribution_runner_ab import run_profile
from benchmarks.openonerec.config import BenchmarkConfig
from benchmarks.openonerec.data_adapter import OpenOneRecDataAdapter
from benchmarks.openonerec.metrics import AccuracyCollector
from benchmarks.openonerec.model_utils import find_libxllm
from benchmarks.openonerec.predictions import load_predictions
from benchmarks.openonerec.xllm_runner import RunnerResult


def _eval_slice_ids(n: int = 254, warmup_skip: int = 2) -> list[str]:
    return [str(i) for i in range(warmup_skip, warmup_skip + n)]


def _match_rate(a: list[RunnerResult], ref_rows: list[dict]) -> dict:
    ref = {r["sample_id"]: r for r in ref_rows}
    common = [s for s in _eval_slice_ids() if s in {x.sample_id for x in a} and s in ref]
    acc = AccuracyCollector()
    stage1 = sid1 = 0
    for sid in common:
        ra = next(x for x in a if x.sample_id == sid)
        rb = ref[sid]
        if (ra.generations[0] if ra.generations else "") == (
            (rb.get("shared_text") or "") + (rb.get("generation_suffix_topk") or [""])[0]
        ):
            stage1 += 1
        if (ra.predicted_sids[:1] or [""])[0] == (rb.get("predicted_sids_topk") or [""])[0]:
            sid1 += 1
    ref_results = [
        RunnerResult(
            sample_id=sid,
            predicted_sids=list(ref[sid].get("predicted_sids_topk", [])),
            ground_truth=ref[sid].get("ground_truth", ""),
        )
        for sid in common
    ]
    cur_results = [next(x for x in a if x.sample_id == sid) for sid in common]
    return {
        "samples": len(common),
        "pass_at_32": acc.compute(cur_results).pass_at_k[32],
        "ref_pass_at_32": acc.compute(ref_results).pass_at_k[32],
        "stage1_match": stage1 / len(common) if common else 0.0,
        "sid_top1_match": sid1 / len(common) if common else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--lib-path", default="")
    parser.add_argument("--max-samples", type=int, default=64)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    config = BenchmarkConfig(
        model="OpenOneRec/OneRec-1.7B",
        data_dir=args.data_dir,
        lib_path=args.lib_path or str(find_libxllm("")),
        gpu_memory_utilization=0.5,
        num_beams=16,
        max_thinking_tokens=1000,
        enable_thinking=True,
        temperature=0.0,
        enable_cuda_graph=False,
        enable_chunked_prefill=False,
    )
    adapter = OpenOneRecDataAdapter(
        config.data_dir, "product", "test", config.model, enable_thinking=True
    )
    want = set(_eval_slice_ids(args.max_samples))
    samples = [s for s in adapter.load_samples() if s.sample_id in want]
    samples.sort(key=lambda s: int(s.sample_id))
    ref_rows = load_predictions(args.reference)

    # current_seqs4 / jun11_v2(max_seqs=4) 与 num_beams=16 不兼容，勿加入列表。
    profiles = ["current"]
    report = {"meta": {"max_samples": args.max_samples, "lib": config.lib_path}, "profiles": {}}
    for profile in profiles:
        print(f"=== {profile} ===")
        results = run_profile(config, profile, samples)
        stats = _match_rate(results, ref_rows)
        report["profiles"][profile] = stats
        print(json.dumps(stats, indent=2))

    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
