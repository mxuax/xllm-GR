#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Rank OpenOneRec tune-grid JSON reports by throughput and export best config."""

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
    for key in ("xllm_openonerec", "openonerec"):
        if key in perf:
            return perf[key]
    return next(iter(perf.values()))


def _pick_pass(report: dict[str, Any], num_beams: int) -> float | None:
    acc = report.get("accuracy", {})
    if not acc:
        return None
    block = acc.get("xllm_openonerec") or acc.get("openonerec") or next(iter(acc.values()))
    for key in (f"pass@{num_beams}", "pass@32"):
        if key in block:
            return float(block[key])
    return None


def _row_from_report(path: Path) -> dict[str, Any] | None:
    try:
        report = _load(path)
    except (OSError, json.JSONDecodeError):
        return None
    meta = report.get("meta", {})
    perf = _pick_perf(report)
    if not perf:
        return None
    num_beams = int(meta.get("num_beams", 32))
    pass_k = _pick_pass(report, num_beams)
    return {
        "path": str(path),
        "label": path.stem,
        "req_per_s": float(perf.get("throughput_req_s", perf.get("requests_per_second", 0.0))),
        "stage1_ms": float(
            perf.get("avg_stage1_latency_ms", perf.get("stage1_latency_ms", perf.get("avg_stage1_ms", 0.0)))
        ),
        "stage2_ms": float(
            perf.get("avg_stage2_latency_ms", perf.get("stage2_latency_ms", perf.get("avg_stage2_ms", 0.0)))
        ),
        "pass_at_k": pass_k,
        "num_beams": num_beams,
        "inflight": meta.get("pipeline_max_inflight", meta.get("openonerec_max_inflight")),
        "rec_worker": meta.get("rec_worker_max_concurrency"),
        "batch_size": meta.get("batch_size"),
        "cuda_graph": meta.get("enable_cuda_graph"),
        "chunked": meta.get("enable_chunked_prefill"),
        "chunk_size": meta.get("max_tokens_per_chunk_for_prefill"),
        "async_cb": meta.get("use_async_openonerec"),
        "devices": meta.get("devices", "cuda:0"),
        "backend": meta.get("backend", "xllm"),
    }


def _fmt_bool(val: Any) -> str:
    if val is None:
        return "?"
    return "on" if bool(val) else "off"


def _fmt_pass(val: float | None, num_beams: int) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100:.2f}%"


def _is_full_opt(row: dict[str, Any]) -> bool:
    """Heuristic: chunked on; graph on when inflight==1 else graph off is expected."""
    if not row.get("chunked"):
        return False
    inflight = int(row.get("inflight") or 1)
    graph = bool(row.get("cuda_graph"))
    if inflight > 1 and graph:
        return False
    if inflight == 1 and not graph:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize tune-grid benchmark results")
    parser.add_argument("--dir", type=str, required=True, help="Directory with *.json reports")
    parser.add_argument("--manifest", type=str, default="", help="Optional manifest.json path list")
    parser.add_argument("--output", type=str, default="", help="Write markdown summary here")
    parser.add_argument("--top", type=int, default=15)
    args = parser.parse_args()

    root = Path(args.dir)
    paths: list[Path] = []
    if args.manifest:
        manifest = _load(Path(args.manifest))
        if isinstance(manifest, list):
            paths = [Path(item["path"] if isinstance(item, dict) else item) for item in manifest]
    else:
        paths = sorted(root.glob("*.json"))
        paths = [p for p in paths if p.name not in ("manifest.json",)]

    rows = [r for p in paths if (r := _row_from_report(p)) is not None]
    rows.sort(key=lambda r: r["req_per_s"], reverse=True)

    best_any = rows[0] if rows else None
    full_opt = [r for r in rows if _is_full_opt(r)]
    best_full = full_opt[0] if full_opt else None

    lines = [
        "# OpenOneRec Tune Grid Summary",
        "",
        f"Runs: {len(rows)} | Dir: `{root}`",
        "",
        "> Torch Compile: not exposed in OpenOneRec benchmark runners (xLLM/vLLM-GR); omitted.",
        "",
    ]

    if best_full:
        lines += [
            "## Best (all applicable optimizations ON)",
            "",
            f"- **{best_full['req_per_s']:.3f} req/s** — `{best_full['label']}`",
            f"- inflight={best_full['inflight']} worker={best_full['rec_worker']} batch={best_full['batch_size']}",
            f"- cuda_graph={_fmt_bool(best_full['cuda_graph'])} chunked={_fmt_bool(best_full['chunked'])} "
            f"chunk={best_full['chunk_size']}",
            f"- pass@{best_full['num_beams']}={_fmt_pass(best_full['pass_at_k'], best_full['num_beams'])} "
            f"S1={best_full['stage1_ms']:.0f}ms S2={best_full['stage2_ms']:.0f}ms",
            "",
            "```bash",
            f"export XLLM_PIPELINE_INFLIGHT={best_full['inflight']}",
            f"export XLLM_BATCH_SIZE={best_full['batch_size']}",
            f"export XLLM_REC_WORKER_MAX_CONCURRENCY={best_full['rec_worker']}",
            f"export CHUNK_SIZE={best_full['chunk_size']}",
            "```",
            "",
        ]

    if best_any and best_any is not best_full:
        lines += [
            "## Best overall (may include graph/chunk ablation)",
            "",
            f"- **{best_any['req_per_s']:.3f} req/s** — `{best_any['label']}`",
            "",
        ]

    lines += [
        "## Top runs",
        "",
        "| rank | req/s | inflight | worker | batch | graph | chunk | pass@k | S1 ms | S2 ms | label |",
        "|------|-------|----------|--------|-------|-------|-------|--------|-------|-------|-------|",
    ]
    for i, row in enumerate(rows[: args.top], start=1):
        lines.append(
            f"| {i} "
            f"| {row['req_per_s']:.3f} "
            f"| {row['inflight']} "
            f"| {row['rec_worker']} "
            f"| {row['batch_size']} "
            f"| {_fmt_bool(row['cuda_graph'])} "
            f"| {_fmt_bool(row['chunked'])} "
            f"| {_fmt_pass(row['pass_at_k'], row['num_beams'])} "
            f"| {row['stage1_ms']:.0f} "
            f"| {row['stage2_ms']:.0f} "
            f"| {row['label']} |"
        )

    text = "\n".join(lines) + "\n"
    out_path = Path(args.output) if args.output else root / "tune_summary.md"
    out_path.write_text(text, encoding="utf-8")
    print(text)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
