#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Quantify how Stage1 divergence drives pass@32 gaps between runs."""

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


def stage1_text(row: dict) -> str:
    suf = (row.get("generation_suffix_topk") or [""])[0]
    return (row.get("shared_text") or "") + suf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True)
    parser.add_argument("--b", required=True)
    parser.add_argument("--label-a", default="a")
    parser.add_argument("--label-b", default="b")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    ra = {str(r["sample_id"]): r for r in load_predictions(args.a)}
    rb = {str(r["sample_id"]): r for r in load_predictions(args.b)}
    common = sorted(set(ra) & set(rb), key=int)

    def pass32(rows_map: dict[str, dict], ids: list[str]) -> float:
        hits = 0
        for sid in ids:
            gt = extract_sids_from_answer(rows_map[sid].get("ground_truth", ""))
            preds = rows_map[sid].get("predicted_sids_topk", [])[:32]
            if gt and any(s in gt for s in preds):
                hits += 1
        return hits / len(ids) if ids else 0.0

    s1_same = 0
    pass_a = pass32(ra, common)
    pass_b = pass32(rb, common)
    flip = 0
    for sid in common:
        if stage1_text(ra[sid]) == stage1_text(rb[sid]):
            s1_same += 1
        ga = set(ra[sid].get("predicted_sids_topk", [])[:32])
        gb = set(rb[sid].get("predicted_sids_topk", [])[:32])
        gt = ra[sid]["ground_truth"]
        gts = set()
        for part in gt.split("<|sid_begin|>"):
            if "<|sid_end|>" in part:
                s = part.split("<|sid_end|>")[0].strip()
                if s:
                    gts.add(s)
        hit_a = bool(gts & ga)
        hit_b = bool(gts & gb)
        if hit_a != hit_b:
            flip += 1

    report = {
        "label_a": args.label_a,
        "label_b": args.label_b,
        "samples": len(common),
        f"pass@32_{args.label_a}": pass_a,
        f"pass@32_{args.label_b}": pass_b,
        "delta_pp": (pass_b - pass_a) * 100.0,
        "stage1_exact_match_rate": s1_same / len(common) if common else 0.0,
        "pass_flip_count": flip,
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
