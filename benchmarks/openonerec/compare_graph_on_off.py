#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare xLLM OpenOneRec predictions: CUDA graph OFF vs ON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmarks.openonerec.metrics import extract_sids_from_answer
from benchmarks.openonerec.predictions import load_predictions


def _pass_at_k(rows: list[dict], k: int) -> float:
    hits = 0
    for row in rows:
        gt = extract_sids_from_answer(row.get("ground_truth", ""))
        preds = row.get("predicted_sids_topk", [])[:k]
        if gt and any(p in gt for p in preds):
            hits += 1
    return hits / len(rows) if rows else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-off", type=str, required=True)
    parser.add_argument("--graph-on", type=str, required=True)
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--topk", type=int, default=16)
    args = parser.parse_args()

    off_rows = load_predictions(args.graph_off)
    on_rows = load_predictions(args.graph_on)
    n = min(len(off_rows), len(on_rows))
    off_rows = off_rows[:n]
    on_rows = on_rows[:n]

    sid_top1_match = 0
    sid_topk_exact = 0
    gen_exact = 0
    stage1_exact = 0
    mismatches: list[dict] = []

    for i, (a, b) in enumerate(zip(off_rows, on_rows)):
        sid_a = a.get("predicted_sids_topk", [])
        sid_b = b.get("predicted_sids_topk", [])
        if sid_a and sid_b and sid_a[0] == sid_b[0]:
            sid_top1_match += 1
        if sid_a[: args.topk] == sid_b[: args.topk]:
            sid_topk_exact += 1
        gen_a = (a.get("shared_text", "") + (a.get("generation_suffix_topk") or [""])[0])
        gen_b = (b.get("shared_text", "") + (b.get("generation_suffix_topk") or [""])[0])
        if gen_a == gen_b:
            gen_exact += 1
        if a.get("shared_text", "") == b.get("shared_text", ""):
            stage1_exact += 1
        if sid_a and sid_b and sid_a[0] != sid_b[0] and len(mismatches) < 10:
            mismatches.append(
                {
                    "sample_id": a.get("sample_id", str(i)),
                    "off_sid_top3": sid_a[:3],
                    "on_sid_top3": sid_b[:3],
                    "off_stage1_chars": len(a.get("shared_text", "")),
                    "on_stage1_chars": len(b.get("shared_text", "")),
                }
            )

    report = {
        "samples_compared": n,
        "pass_at_k": {
            "graph_off": _pass_at_k(off_rows, args.topk),
            "graph_on": _pass_at_k(on_rows, args.topk),
            "delta_on_minus_off": _pass_at_k(on_rows, args.topk) - _pass_at_k(off_rows, args.topk),
        },
        "sid_top1_match_rate": sid_top1_match / n if n else 0.0,
        "sid_topk_exact_match_rate": sid_topk_exact / n if n else 0.0,
        "generation_exact_match_rate": gen_exact / n if n else 0.0,
        "stage1_text_exact_match_rate": stage1_exact / n if n else 0.0,
        "sample_mismatches": mismatches,
    }

    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"Wrote {args.output}")
    print(text)


if __name__ == "__main__":
    main()
