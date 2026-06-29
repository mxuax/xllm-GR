#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Show pass@32 is a fixed eval-set metric, not a function of eval sample count."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmarks.openonerec.metrics import extract_sids_from_answer


def load_predictions(path: str) -> list[dict]:
    rows: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def pass_at_32(rows: list[dict], num_beams: int = 16) -> float:
    if not rows:
        return 0.0
    hits = 0
    for row in rows:
        gt = extract_sids_from_answer(row.get("ground_truth", ""))
        preds = row.get("predicted_sids_topk") or []
        if gt and any(s in gt for s in preds[:32]):
            hits += 1
    return hits / len(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, help="jsonl from vLLM or xLLM")
    parser.add_argument("--prefix-sizes", type=int, nargs="+", default=[64, 128, 254, 256])
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    rows = sorted(load_predictions(args.predictions), key=lambda r: int(r["sample_id"]))
    report: dict[str, object] = {
        "source": args.predictions,
        "total_rows": len(rows),
        "prefix_pass_at_32": {},
    }
    for n in args.prefix_sizes:
        if n > len(rows):
            continue
        report["prefix_pass_at_32"][str(n)] = pass_at_32(rows[:n])

    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
