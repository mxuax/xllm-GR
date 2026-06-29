#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Analyze Stage1 output length statistics from prediction jsonl files."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from benchmarks.openonerec.predictions import load_predictions
from benchmarks.openonerec.stage1_utils import extract_stage1_text


def _stage1_char_len(row: dict) -> int:
    text = row.get("stage1_text") or extract_stage1_text(
        (row.get("shared_text") or "")
        + ((row.get("generation_suffix_topk") or [""])[0])
    )
    return len(text)


def _stage1_token_len(row: dict, tokenizer=None) -> int:
    count = int(row.get("stage1_token_count") or 0)
    if count > 0:
        return count
    if tokenizer is None:
        return 0
    text = row.get("stage1_text") or extract_stage1_text(
        (row.get("shared_text") or "")
        + ((row.get("generation_suffix_topk") or [""])[0])
    )
    if not text:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False))


def _summarize(rows: list[dict], label: str, tokenizer=None) -> dict:
    char_lens = [_stage1_char_len(r) for r in rows]
    token_lens = [_stage1_token_len(r, tokenizer) for r in rows]
    finish = {}
    for r in rows:
        reason = str(r.get("stage1_finish_reason") or "unknown")
        finish[reason] = finish.get(reason, 0) + 1
    return {
        "label": label,
        "num_samples": len(rows),
        "avg_chars": statistics.mean(char_lens) if char_lens else 0.0,
        "p50_chars": statistics.median(char_lens) if char_lens else 0.0,
        "avg_tokens": statistics.mean(token_lens) if token_lens else 0.0,
        "p50_tokens": statistics.median(token_lens) if token_lens else 0.0,
        "min_tokens": min(token_lens) if token_lens else 0,
        "max_tokens": max(token_lens) if token_lens else 0,
        "finish_reason_counts": finish,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage1 length stats for vLLM vs xLLM")
    parser.add_argument("--vllm-predictions", type=str, required=True)
    parser.add_argument("--xllm-predictions", type=str, required=True)
    parser.add_argument("--model", type=str, default="OpenOneRec/OneRec-1.7B")
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args()

    vllm_rows = load_predictions(args.vllm_predictions)
    xllm_rows = load_predictions(args.xllm_predictions)
    n = min(len(vllm_rows), len(xllm_rows))
    vllm_rows = vllm_rows[:n]
    xllm_rows = xllm_rows[:n]

    tokenizer = None
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    except Exception:
        pass

    v_stats = _summarize(vllm_rows, "vLLM", tokenizer)
    x_stats = _summarize(xllm_rows, "xLLM", tokenizer)

    token_deltas = []
    for v, x in zip(vllm_rows, xllm_rows):
        token_deltas.append(_stage1_token_len(x, tokenizer) - _stage1_token_len(v, tokenizer))

    report = {
        "num_samples": n,
        "vllm": v_stats,
        "xllm": x_stats,
        "delta_avg_tokens_xllm_minus_vllm": (
            statistics.mean(token_deltas) if token_deltas else 0.0
        ),
    }

    lines = [
        "# Stage1 Output Length Analysis",
        "",
        f"- samples compared: {n}",
        "",
        "## vLLM",
        f"- avg tokens: {v_stats['avg_tokens']:.1f}",
        f"- p50 tokens: {v_stats['p50_tokens']:.1f}",
        f"- min/max tokens: {v_stats['min_tokens']}/{v_stats['max_tokens']}",
        f"- avg chars: {v_stats['avg_chars']:.1f}",
        f"- finish_reason: {v_stats['finish_reason_counts']}",
        "",
        "## xLLM",
        f"- avg tokens: {x_stats['avg_tokens']:.1f}",
        f"- p50 tokens: {x_stats['p50_tokens']:.1f}",
        f"- min/max tokens: {x_stats['min_tokens']}/{x_stats['max_tokens']}",
        f"- avg chars: {x_stats['avg_chars']:.1f}",
        f"- finish_reason: {x_stats['finish_reason_counts']}",
        "",
        "## Delta (xLLM - vLLM)",
        f"- avg token delta: {report['delta_avg_tokens_xllm_minus_vllm']:+.1f}",
    ]
    text = "\n".join(lines) + "\n"
    print(text)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        out.with_suffix(".json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
