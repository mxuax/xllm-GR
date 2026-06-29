#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarize fair vLLM vs xLLM (B, I) grid comparisons."""

from __future__ import annotations

import argparse
import json
import re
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


def _parse_tag(name: str) -> tuple[str, int, int] | None:
    m = re.match(r"(vllm|xllm)_bs(\d+)_i(\d+)", name)
    if not m:
        return None
    return m.group(1), int(m.group(2)), int(m.group(3))


def _row(path: Path) -> dict[str, Any] | None:
    parsed = _parse_tag(path.stem)
    if not parsed:
        return None
    backend, bs, inflight = parsed
    report = _load(path)
    meta = report.get("meta", {})
    perf = _pick_perf(report)
    if not perf:
        return None
    return {
        "backend": backend,
        "batch_size": bs,
        "inflight": inflight,
        "effective_inflight": min(bs, inflight),
        "req_per_s": float(perf.get("throughput_req_s", 0.0)),
        "s1_ms": float(perf.get("avg_stage1_latency_ms", 0.0)),
        "s2_ms": float(perf.get("avg_stage2_latency_ms", 0.0)),
        "worker": meta.get("rec_worker_max_concurrency", "-"),
        "label": path.stem,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--manifest", default="")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    root = Path(args.dir)
    paths: list[Path] = []
    if args.manifest:
        manifest = _load(Path(args.manifest))
        paths = [Path(x["path"] if isinstance(x, dict) else x) for x in manifest]
    else:
        paths = sorted(root.glob("*.json"))

    rows = [r for p in paths if (r := _row(p)) is not None]
    by_key: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
    for row in rows:
        key = (row["batch_size"], row["inflight"])
        by_key.setdefault(key, {})[row["backend"]] = row

    lines = [
        "# Fair vLLM vs xLLM Comparison",
        "",
        f"Runs: {len(rows)} | Dir: `{root}`",
        "",
    ]
    cfg_path = root / "run_config.md"
    if cfg_path.is_file():
        lines += [
            "> Full run configuration: [run_config.md](./run_config.md) and [run_config.json](./run_config.json)",
            "",
        ]
    lines += [
        "Aligned: `batch_size=B`, `pipeline inflight=I`, `effective=min(B,I)`.",
        "",
        "| B | I | eff | vLLM req/s | xLLM req/s | xLLM/vLLM | vLLM S1 | xLLM S1 | vLLM S2 | xLLM S2 | xLLM worker |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    xllm_rows = [r for r in rows if r["backend"] == "xllm"]
    vllm_rows = [r for r in rows if r["backend"] == "vllm"]
    best_xllm = max(xllm_rows, key=lambda r: r["req_per_s"]) if xllm_rows else None
    best_vllm = max(vllm_rows, key=lambda r: r["req_per_s"]) if vllm_rows else None

    for key in sorted(by_key.keys()):
        pair = by_key[key]
        v = pair.get("vllm")
        x = pair.get("xllm")
        bs, inf = key
        eff = min(bs, inf)
        v_r = f"{v['req_per_s']:.3f}" if v else "n/a"
        x_r = f"{x['req_per_s']:.3f}" if x else "n/a"
        ratio = "n/a"
        if v and x and v["req_per_s"] > 0:
            ratio = f"{x['req_per_s'] / v['req_per_s']:.2f}x"
        v_s1 = f"{v['s1_ms']:.0f}" if v else "n/a"
        x_s1 = f"{x['s1_ms']:.0f}" if x else "n/a"
        v_s2 = f"{v['s2_ms']:.0f}" if v else "n/a"
        x_s2 = f"{x['s2_ms']:.0f}" if x else "n/a"
        worker = str(x["worker"]) if x else "-"
        lines.append(
            f"| {bs} | {inf} | {eff} | {v_r} | {x_r} | {ratio} "
            f"| {v_s1} | {x_s1} | {v_s2} | {x_s2} | {worker} |"
        )

    lines += ["", "## Peak", ""]
    if best_vllm:
        lines.append(
            f"- vLLM best: **{best_vllm['req_per_s']:.3f} req/s** "
            f"(B={best_vllm['batch_size']}, I={best_vllm['inflight']})"
        )
    if best_xllm:
        lines.append(
            f"- xLLM best: **{best_xllm['req_per_s']:.3f} req/s** "
            f"(B={best_xllm['batch_size']}, I={best_xllm['inflight']}, worker={best_xllm['worker']})"
        )

    text = "\n".join(lines) + "\n"
    out = Path(args.output) if args.output else root / "fair_summary.md"
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
