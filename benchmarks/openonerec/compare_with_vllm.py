#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare xLLM and vLLM OpenOneRec benchmark reports and predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmarks.openonerec.predictions import compare_prediction_files


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _pct(v: float) -> str:
    return f"{100.0 * v:.2f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare xLLM vs vLLM OpenOneRec reports")
    parser.add_argument("--vllm-report", type=str, required=True)
    parser.add_argument("--xllm-report", type=str, required=True)
    parser.add_argument("--vllm-predictions", type=str, default="")
    parser.add_argument("--xllm-predictions", type=str, default="")
    parser.add_argument("--prediction-topk", type=int, default=16)
    parser.add_argument("--output", type=str, default="results/openonerec_compare.md")
    args = parser.parse_args()

    vllm = _load(args.vllm_report)
    xllm = _load(args.xllm_report)

    v_perf = vllm.get("performance", {}).get("openonerec", {})
    x_perf = xllm.get("performance", {}).get("xllm_openonerec", {})
    v_acc = vllm.get("accuracy", {}).get("openonerec", {})
    x_acc = xllm.get("accuracy", {}).get("xllm_openonerec", {})
    v_meta = vllm.get("meta", {})
    x_meta = xllm.get("meta", {})

    lines = [
        "# OpenOneRec vLLM vs xLLM Comparison",
        "",
        "## Config",
        "",
        f"- model: `{v_meta.get('model', '')}`",
        f"- task: `{v_meta.get('task', '')}`",
        f"- num_beams: {v_meta.get('num_beams', '')}",
        f"- max_thinking_tokens: {v_meta.get('max_thinking_tokens', '')}",
        f"- enable_thinking: {v_meta.get('enable_thinking', '')}",
        f"- temperature: {v_meta.get('temperature', '')}",
        f"- max_samples: {v_meta.get('max_samples', '')}",
        "",
        "## Performance",
        "",
        "| Metric | vLLM | xLLM | Delta (xLLM-vLLM) | Speedup (vLLM/xLLM) |",
        "|---|---:|---:|---:|---:|",
    ]
    for key in [
        "e2e_latency_ms",
        "avg_latency_ms",
        "p50_latency_ms",
        "p90_latency_ms",
        "p99_latency_ms",
        "throughput_req_s",
        "avg_stage1_latency_ms",
        "avg_stage2_latency_ms",
    ]:
        v = float(v_perf.get(key, 0.0))
        x = float(x_perf.get(key, 0.0))
        delta = x - v
        speedup = (v / x) if x > 0 else 0.0
        if key == "throughput_req_s":
            speedup = (x / v) if v > 0 else 0.0
        lines.append(f"| {key} | {v:.2f} | {x:.2f} | {delta:+.2f} | {speedup:.2f}x |")

    lines.extend(["", "## Accuracy", "", "| Metric | vLLM | xLLM | Delta |", "|---|---:|---:|---:|"])
    for key in ["pass@1", "pass@32", "recall@1", "recall@32"]:
        v = float(v_acc.get(key, 0.0))
        x = float(x_acc.get(key, 0.0))
        delta = x - v
        lines.append(f"| {key} | {v:.6f} | {x:.6f} | {delta:+.6f} |")

    if args.vllm_predictions and args.xllm_predictions:
        from benchmarks.openonerec.analyze_stage1_lengths import _summarize
        from benchmarks.openonerec.predictions import load_predictions

        vllm_rows = load_predictions(args.vllm_predictions)
        xllm_rows = load_predictions(args.xllm_predictions)
        n_len = min(len(vllm_rows), len(xllm_rows))
        v_stage1 = _summarize(vllm_rows[:n_len], "vLLM")
        x_stage1 = _summarize(xllm_rows[:n_len], "xLLM")

        consistency = compare_prediction_files(
            args.vllm_predictions,
            args.xllm_predictions,
            topk=args.prediction_topk,
        )
        lines.extend(
            [
                "",
                "## Stage1 Length (profiling)",
                "",
                f"| Metric | vLLM | xLLM |",
                f"|---|---:|---:|",
                f"| avg tokens | {v_stage1['avg_tokens']:.1f} | {x_stage1['avg_tokens']:.1f} |",
                f"| p50 tokens | {v_stage1['p50_tokens']:.1f} | {x_stage1['p50_tokens']:.1f} |",
                f"| min/max tokens | {v_stage1['min_tokens']}/{v_stage1['max_tokens']} | "
                f"{x_stage1['min_tokens']}/{x_stage1['max_tokens']} |",
                f"| avg chars | {v_stage1['avg_chars']:.1f} | {x_stage1['avg_chars']:.1f} |",
                "",
                "## Output Consistency",
                "",
                f"- samples compared: {consistency['num_samples']}",
                f"- SID top-1 match rate: {_pct(consistency['sid_top1_match_rate'])}",
                f"- SID top-{consistency['topk']} exact match rate: "
                f"{_pct(consistency['sid_topk_exact_match_rate'])}",
                f"- generation exact match rate (beam-1): "
                f"{_pct(consistency['generation_exact_match_rate'])}",
                "",
            ]
        )
        mismatches = consistency.get("mismatches", [])
        if mismatches:
            lines.append("### Sample mismatches (up to 10)")
            lines.append("")
            for m in mismatches:
                lines.append(f"#### `{m['sample_id']}` (index {m['sample_index']})")
                lines.append(f"- vLLM SID top-3: `{m['vllm_sid_top1']}`")
                lines.append(f"- xLLM SID top-3: `{m['xllm_sid_top1']}`")
                lines.append(f"- vLLM gen preview: `{m['vllm_gen_preview'][:120]}...`")
                lines.append(f"- xLLM gen preview: `{m['xllm_gen_preview'][:120]}...`")
                lines.append("")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote comparison report to {out}")


if __name__ == "__main__":
    main()
