#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarize top CUDA kernels from Chrome/torch profiler traces."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def _load_events(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "traceEvents" in data:
        return data["traceEvents"]
    if isinstance(data, list):
        return data
    return []


def summarize_trace(path: Path, topk: int = 20) -> list[dict]:
    totals: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    cuda_totals: dict[str, float] = defaultdict(float)
    for ev in _load_events(path):
        if ev.get("ph") != "X":
            continue
        cat = str(ev.get("cat", ""))
        name = str(ev.get("name", ""))
        dur_us = float(ev.get("dur", 0.0))
        if dur_us <= 0:
            continue
        is_cuda_kernel = (
            "kernel" in cat.lower()
            or name.startswith("void")
            or "gemm" in name.lower()
            or "cutlass" in name.lower()
            or "flash" in name.lower()
        )
        if is_cuda_kernel:
            cuda_totals[name] += dur_us
            counts[name] += 1
    totals = cuda_totals
    if not totals:
        # vLLM V1 runs workers in subprocess; torch.profiler only sees host-side wait.
        for ev in _load_events(path):
            if ev.get("ph") != "X":
                continue
            cat = str(ev.get("cat", ""))
            if cat not in ("python_function", "cpu_op"):
                continue
            name = str(ev.get("name", ""))
            dur_us = float(ev.get("dur", 0.0))
            if dur_us <= 1000:
                continue
            if any(x in name for x in ("threading", "selectors", "queue", "zmq", "Profiler")):
                continue
            totals[name] += dur_us
            counts[name] += 1
    ranked = sorted(totals.items(), key=lambda x: x[1], reverse=True)[:topk]
    total_ms = sum(totals.values()) / 1000.0
    rows = []
    for name, dur_us in ranked:
        ms = dur_us / 1000.0
        rows.append(
            {
                "name": name,
                "total_ms": round(ms, 3),
                "pct": round(100.0 * ms / total_ms, 2) if total_ms > 0 else 0.0,
                "count": counts[name],
            }
        )
    return rows


def summarize_nsys_rep(rep_path: Path, topk: int = 20) -> list[dict]:
    """Parse nsys stats csv if nsys CLI available; fallback empty."""
    import subprocess

    if not rep_path.exists():
        return []
    nsys = _find_nsys()
    if not nsys:
        return []
    try:
        out = subprocess.check_output(
            [nsys, "stats", "--report", "cuda_gpu_kern_sum", str(rep_path)],
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except Exception:
        return []
    rows: list[dict] = []
    for line in out.splitlines():
        stripped = line.strip()
        if (
            not stripped
            or stripped.startswith("*")
            or stripped.startswith("-")
            or "Time (%)" in stripped
            or stripped.startswith("Processing")
            or stripped.startswith("Generating")
        ):
            continue
        parts = stripped.split()
        if len(parts) < 9:
            continue
        try:
            pct = float(parts[0].replace("%", ""))
            total_ns = float(parts[1])
            count = int(parts[2])
            name = " ".join(parts[8:])
            if not name:
                continue
            rows.append(
                {
                    "name": name,
                    "total_ms": round(total_ns / 1e6, 3),
                    "pct": pct,
                    "count": count,
                }
            )
        except ValueError:
            continue
        if len(rows) >= topk:
            break
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze kernel profiler traces")
    parser.add_argument("--input-dir", type=str, required=True)
    parser.add_argument("--topk", type=int, default=15)
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    lines = ["# Kernel Profiling Summary", ""]
    report: dict[str, list[dict]] = {}

    for trace in sorted(in_dir.rglob("*.json")):
        if "summary" in trace.name:
            continue
        label = str(trace.relative_to(in_dir))
        rows = summarize_trace(trace, args.topk)
        if not rows:
            continue
        report[label] = rows
        lines.append(f"## {label}")
        lines.append("")
        lines.append("| Kernel | Total ms | % | Count |")
        lines.append("|---|---:|---:|---:|")
        for r in rows:
            short = r["name"][:80]
            lines.append(
                f"| `{short}` | {r['total_ms']} | {r['pct']} | {r['count']} |"
            )
        lines.append("")

    for rep in sorted(in_dir.rglob("*.nsys-rep")):
        label = str(rep.relative_to(in_dir))
        rows = summarize_nsys_rep(rep, args.topk)
        if not rows:
            continue
        report[label] = rows
        lines.append(f"## nsys: {label}")
        lines.append("")
        lines.append("| Kernel | Total ms | % | Count |")
        lines.append("|---|---:|---:|---:|")
        for r in rows:
            short = r["name"][:80]
            lines.append(
                f"| `{short}` | {r['total_ms']} | {r['pct']} | {r['count']} |"
            )
        lines.append("")

    text = "\n".join(lines) + "\n"
    print(text)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        out.with_suffix(".json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
