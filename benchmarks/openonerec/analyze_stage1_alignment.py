#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage1 token/text alignment analysis between vLLM and xLLM predictions."""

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


def _tokenize(tokenizer, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage1 alignment stats")
    parser.add_argument("--vllm-predictions", type=str, required=True)
    parser.add_argument("--xllm-predictions", type=str, required=True)
    parser.add_argument("--model", type=str, default="OpenOneRec/OneRec-1.7B")
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    v_rows = load_predictions(args.vllm_predictions)
    x_rows = load_predictions(args.xllm_predictions)
    n = min(len(v_rows), len(x_rows))

    exact_text = 0
    exact_tokens = 0
    prefix10 = 0
    prefix50 = 0
    fork_positions: list[int] = []
    sid_top1_when_stage1_match = 0
    sid_top1_when_stage1_mismatch = 0
    stage1_match_count = 0
    stage1_mismatch_count = 0
    sid_top1_matches = 0
    rows_detail: list[dict] = []

    for i in range(n):
        v, x = v_rows[i], x_rows[i]
        # Always normalize via tag extraction; raw stage1_text may include tags.
        v_body = extract_stage1_text(_first_gen(v))
        x_body = extract_stage1_text(_first_gen(x))
        v_ids = _tokenize(tok, v_body)
        x_ids = _tokenize(tok, x_body)

        if v_body == x_body:
            exact_text += 1
        if v_ids == x_ids:
            exact_tokens += 1

        common = 0
        for a, b in zip(v_ids, x_ids):
            if a != b:
                break
            common += 1
        fork_positions.append(common)
        if common >= 10:
            prefix10 += 1
        if common >= 50:
            prefix50 += 1

        v_sid = (v.get("predicted_sids_topk") or [""])[0]
        x_sid = (x.get("predicted_sids_topk") or [""])[0]
        sid_match = bool(v_sid and x_sid and v_sid == x_sid)
        if sid_match:
            sid_top1_matches += 1

        stage1_match = v_ids == x_ids
        if stage1_match:
            stage1_match_count += 1
            if sid_match:
                sid_top1_when_stage1_match += 1
        else:
            stage1_mismatch_count += 1
            if sid_match:
                sid_top1_when_stage1_mismatch += 1

        if common <= 10:
            rows_detail.append(
                {
                    "sample_id": v.get("sample_id", ""),
                    "fork_at": common,
                    "v_token": v_ids[common] if common < len(v_ids) else None,
                    "x_token": x_ids[common] if common < len(x_ids) else None,
                    "v_text": tok.decode([v_ids[common]]) if common < len(v_ids) else "",
                    "x_text": tok.decode([x_ids[common]]) if common < len(x_ids) else "",
                    "sid_top1_match": sid_match,
                }
            )

    report = {
        "num_samples": n,
        "stage1_text_exact_rate": exact_text / n if n else 0,
        "stage1_token_exact_rate": exact_tokens / n if n else 0,
        "prefix10_match_rate": prefix10 / n if n else 0,
        "prefix50_match_rate": prefix50 / n if n else 0,
        "avg_fork_position": statistics.mean(fork_positions) if fork_positions else 0,
        "median_fork_position": statistics.median(fork_positions) if fork_positions else 0,
        "early_fork_le10": sum(1 for p in fork_positions if p <= 10),
        "sid_top1_match_rate": sid_top1_matches / n if n else 0,
        "sid_top1_given_stage1_exact": (
            sid_top1_when_stage1_match / stage1_match_count if stage1_match_count else 0
        ),
        "sid_top1_given_stage1_diff": (
            sid_top1_when_stage1_mismatch / stage1_mismatch_count
            if stage1_mismatch_count
            else 0
        ),
        "early_forks": rows_detail[:15],
    }

    lines = [
        "# Stage1 Alignment Analysis",
        "",
        f"- samples: {n}",
        f"- thinking text exact: {exact_text}/{n} ({100*report['stage1_text_exact_rate']:.1f}%)",
        f"- thinking token exact: {exact_tokens}/{n} ({100*report['stage1_token_exact_rate']:.1f}%)",
        f"- prefix-10 match: {prefix10}/{n} ({100*report['prefix10_match_rate']:.1f}%)",
        f"- prefix-50 match: {prefix50}/{n} ({100*report['prefix50_match_rate']:.1f}%)",
        f"- avg/median fork position: {report['avg_fork_position']:.1f} / {report['median_fork_position']:.1f}",
        f"- fork within 10 tokens: {report['early_fork_le10']}/{n}",
        "",
        "## SID top-1 vs Stage1 alignment",
        "",
        f"- SID top-1 match rate: {100*report['sid_top1_match_rate']:.1f}%",
        f"- P(SID match | Stage1 exact): {100*report['sid_top1_given_stage1_exact']:.1f}%",
        f"- P(SID match | Stage1 differ): {100*report['sid_top1_given_stage1_diff']:.1f}%",
        "",
        "## Early forks (<=10 tokens)",
        "",
    ]
    for r in rows_detail[:10]:
        lines.append(
            f"- sample `{r['sample_id']}` fork@{r['fork_at']}: "
            f"v={r['v_text']!r} x={r['x_text']!r} sid_match={r['sid_top1_match']}"
        )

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
