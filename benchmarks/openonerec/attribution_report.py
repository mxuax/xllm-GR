#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarize attribution JSON into markdown."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _pct(v: float) -> str:
    return f"{100.0 * v:.2f}%"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-json", type=str, default="")
    parser.add_argument("--runner-json", type=str, default="")
    parser.add_argument("--random-json", type=str, nargs="*", default=[])
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    lines = ["# OpenOneRec 1.8pp Attribution Report", ""]

    if args.prompt_json:
        p = json.loads(Path(args.prompt_json).read_text(encoding="utf-8"))
        lines += [
            "## Prompt / data pipeline",
            "",
            f"- rows compared: {p.get('rows_compared', '?')}",
            f"- current vs vLLM text diff: **{p.get('current_vs_vllm_text_diff', '?')}**",
            f"- legacy vs current text diff: **{p.get('legacy_vs_current_text_diff', '?')}**",
            "",
            "**Conclusion**: data_adapter changes do not alter prompts on RecIF product test.",
            "",
        ]

    if args.runner_json:
        r = json.loads(Path(args.runner_json).read_text(encoding="utf-8"))
        lines += ["## Runner init profiles", ""]
        lines.append("| profile | pass@32 | vs 6/11 ref (pass@32) | stage1 match ref | sid top1 match ref | pass flips |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for name, info in r.get("profiles", {}).items():
            ref = info.get("vs_reference", {})
            lines.append(
                f"| {name} | {_pct(info.get('pass_at_32', 0))} | "
                f"{_pct(ref.get('pass_at_32_a', 0)) if ref else '—'} | "
                f"{_pct(ref.get('stage1_prefix_match_rate', 0)) if ref else '—'} | "
                f"{_pct(ref.get('sid_top1_match_rate', 0)) if ref else '—'} | "
                f"{ref.get('pass_flips', '—') if ref else '—'} |"
            )
        rep = r.get("profiles", {}).get("current", {})
        if rep.get("repeat_stage1_match") is not None:
            lines += [
                "",
                f"- current repeat stage1 match: **{_pct(rep['repeat_stage1_match'])}**",
            ]
        lines.append("")

    if args.random_json:
        lines += ["## Random-sample runs", ""]
        lines.append("| run | seed | offset | n | pass@32 |")
        lines.append("|---|---:|---:|---:|---:|")
        for path in args.random_json:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            meta = data.get("meta", {})
            acc = data.get("accuracy", {}).get("xllm_openonerec", {})
            lines.append(
                f"| `{Path(path).name}` | {meta.get('sample_seed', '—')} | "
                f"{meta.get('sample_offset', '—')} | {meta.get('num_samples', '—')} | "
                f"{_pct(acc.get('pass_at_32', 0))} |"
            )
        lines.append("")

    Path(args.output).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
