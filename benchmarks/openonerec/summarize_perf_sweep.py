#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarize vLLM vs xLLM perf sweep JSON reports into a markdown table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def _pick_perf(report: dict[str, Any]) -> dict[str, Any]:
    perf = report.get("performance", {})
    if not perf:
        return {}
    if "openonerec" in perf:
        return perf["openonerec"]
    if "xllm_openonerec" in perf:
        return perf["xllm_openonerec"]
    return next(iter(perf.values()))


def _pick_accuracy(report: dict[str, Any], num_beams: int) -> float | None:
    acc = report.get("accuracy", {})
    if not acc:
        return None
    block = acc.get("openonerec") or acc.get("xllm_openonerec") or next(iter(acc.values()))
    key = f"pass@{num_beams}"
    if key in block:
        return float(block[key])
    if "pass@32" in block:
        return float(block["pass@32"])
    return None


def _meta_flag(report: dict[str, Any], key: str, default: str = "?") -> str:
    meta = report.get("meta", {})
    val = meta.get(key)
    if val is None:
        return default
    if isinstance(val, bool):
        return "on" if val else "off"
    return str(val)


def _format_row(label: str, report_path: Path) -> str:
    report = _load(report_path)
    meta = report.get("meta", {})
    perf = _pick_perf(report)
    num_beams = int(meta.get("num_beams", 32))
    pass_k = _pick_accuracy(report, num_beams)
    pass_s = f"{pass_k * 100:.2f}%" if pass_k is not None else "n/a"
    return (
        f"| {label} "
        f"| {_meta_flag(report, 'enable_chunked_prefill')} "
        f"| {meta.get('batch_size', '-')} "
        f"| {meta.get('v2_cb_max_inflight_requests', meta.get('openonerec_max_inflight', meta.get('rec_worker_max_concurrency', '-')))} "
        f"| {meta.get('warmup', '-')} "
        f"| {perf.get('throughput_req_s', 0):.3f} "
        f"| {perf.get('avg_latency_ms', 0):.0f} "
        f"| {perf.get('p50_latency_ms', 0):.0f} "
        f"| {perf.get('p90_latency_ms', 0):.0f} "
        f"| {perf.get('avg_stage1_latency_ms', 0):.0f} "
        f"| {perf.get('avg_stage2_latency_ms', 0):.0f} "
        f"| {perf.get('gpu_memory_peak_gb', 0):.1f} "
        f"| {pass_s} |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize perf sweep reports")
    parser.add_argument(
        "--manifest",
        type=str,
        required=True,
        help="JSON manifest: [{\"label\": \"...\", \"path\": \"...\"}, ...]",
    )
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    rows = json.loads(manifest_path.read_text(encoding="utf-8"))
    header = (
        "| Config | Chunked | BS/Conc | Inflight/Worker | Warmup "
        "| req/s | avg_ms | p50_ms | p90_ms | S1_ms | S2_ms | peak_GB | pass@k |"
    )
    sep = "|---" * 13 + "|"
    body = [_format_row(row["label"], Path(row["path"])) for row in rows]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join([header, sep, *body, ""]), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
