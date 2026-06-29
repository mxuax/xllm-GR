#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Per-stage performance breakdown from prediction jsonl + benchmark reports."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from benchmarks.openonerec.predictions import load_predictions
from benchmarks.openonerec.stage1_utils import extract_stage1_text


def _first_gen(row: dict) -> str:
    return (row.get("shared_text") or "") + (
        (row.get("generation_suffix_topk") or [""])[0]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-level perf breakdown")
    parser.add_argument("--vllm-predictions", required=True)
    parser.add_argument("--xllm-predictions", required=True)
    parser.add_argument("--vllm-report", default="")
    parser.add_argument("--xllm-report", default="")
    parser.add_argument("--model", default="OpenOneRec/OneRec-1.7B")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    v_rows = load_predictions(args.vllm_predictions)
    x_rows = load_predictions(args.xllm_predictions)
    n = min(len(v_rows), len(x_rows))

    tok = None
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    except Exception:
        pass

    def stage1_lens(rows):
        lens = []
        for r in rows[:n]:
            body = extract_stage1_text(_first_gen(r))
            if tok and body:
                lens.append(len(tok.encode(body, add_special_tokens=False)))
            elif r.get("stage1_token_count"):
                lens.append(int(r["stage1_token_count"]))
        return lens

    v_s1 = [r.get("stage1_latency_ms", 0) for r in v_rows[:n]]
    x_s1 = [r.get("stage1_latency_ms", 0) for r in x_rows[:n]]
    v_s2 = [r.get("stage2_latency_ms", 0) for r in v_rows[:n]]
    x_s2 = [r.get("stage2_latency_ms", 0) for r in x_rows[:n]]
    v_total = [r.get("latency_ms", 0) for r in v_rows[:n]]
    x_total = [r.get("latency_ms", 0) for r in x_rows[:n]]
    v_lens = stage1_lens(v_rows)
    x_lens = stage1_lens(x_rows)

    def ms_per_tok(latencies, lens):
        pairs = [(l, t) for l, t in zip(latencies, lens) if l > 0 and t > 0]
        if not pairs:
            return 0.0
        return statistics.mean(l / t for l, t in pairs)

    lines = [
        "# Per-Stage Performance Breakdown",
        "",
        f"- samples: {n}",
        "",
        "## Wall time (ms)",
        "",
        "| Stage | vLLM avg | xLLM avg | xLLM/vLLM |",
        "|---|---:|---:|---:|",
        f"| Stage1 | {statistics.mean(v_s1):.1f} | {statistics.mean(x_s1):.1f} | {statistics.mean(x_s1)/statistics.mean(v_s1):.2f}x |",
        f"| Stage2 | {statistics.mean(v_s2):.1f} | {statistics.mean(x_s2):.1f} | {statistics.mean(x_s2)/statistics.mean(v_s2):.2f}x |",
        f"| Total | {statistics.mean(v_total):.1f} | {statistics.mean(x_total):.1f} | {statistics.mean(x_total)/statistics.mean(v_total):.2f}x |",
        "",
        "## Stage1 tokens",
        "",
        f"| | vLLM | xLLM |",
        f"|---|---:|---:|",
        f"| avg tokens | {statistics.mean(v_lens):.1f} | {statistics.mean(x_lens):.1f} |",
        f"| p50 tokens | {statistics.median(v_lens):.1f} | {statistics.median(x_lens):.1f} |",
        "",
        "## Stage1 ms/token (from per-sample latency)",
        "",
        f"- vLLM: **{ms_per_tok(v_s1, v_lens):.2f} ms/tok**",
        f"- xLLM: **{ms_per_tok(x_s1, x_lens):.2f} ms/tok**",
        f"- ratio: **{ms_per_tok(x_s1, x_lens)/max(ms_per_tok(v_s1, v_lens), 1e-6):.2f}x**",
        "",
        "## Stage share of total latency",
        "",
        f"- vLLM Stage1: {100*statistics.mean(v_s1)/statistics.mean(v_total):.1f}%",
        f"- xLLM Stage1: {100*statistics.mean(x_s1)/statistics.mean(x_total):.1f}%",
    ]
    text = "\n".join(lines) + "\n"
    print(text)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
