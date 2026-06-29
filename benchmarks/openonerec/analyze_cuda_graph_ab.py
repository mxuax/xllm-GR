#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare CUDA graph on/off nsys profiles side by side."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_kernel_traces import summarize_nsys_rep


def _load_summary(path: Path) -> dict:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list) and data:
        return data[0]
    if isinstance(data, dict):
        return data
    return {}


def _short(name: str, n: int = 72) -> str:
    return name if len(name) <= n else name[: n - 3] + "..."


def _nsys_totals(rep_path: Path) -> dict:
    import subprocess

    from analyze_kernel_traces import _find_nsys

    nsys = _find_nsys()
    if not nsys or not rep_path.exists():
        return {"instances": 0, "gpu_ms": 0.0}
    try:
        out = subprocess.check_output(
            [nsys, "stats", "--report", "cuda_gpu_kern_sum", "--force-export=true", str(rep_path)],
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except Exception:
        return {"instances": 0, "gpu_ms": 0.0}
    inst = 0
    gpu_ns = 0.0
    for line in out.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("*") or stripped.startswith("-"):
            continue
        parts = stripped.split()
        if len(parts) < 9:
            continue
        try:
            gpu_ns += float(parts[1])
            inst += int(parts[2])
        except ValueError:
            continue
    return {"instances": inst, "gpu_ms": round(gpu_ns / 1e6, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description="CUDA graph A/B nsys comparison")
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    root = Path(args.input_dir)
    variants = {
        "graph_on": root / "graph_on" / "xllm_stage1" / "xllm_stage1.nsys-rep",
        "graph_off": root / "graph_off" / "xllm_stage1" / "xllm_stage1.nsys-rep",
    }
    summaries = {
        "graph_on": _load_summary(root / "graph_on" / "xllm_stage1" / "stage_profile_summary.json"),
        "graph_off": _load_summary(root / "graph_off" / "xllm_stage1" / "stage_profile_summary.json"),
    }
    kernels = {k: summarize_nsys_rep(p, args.topk) for k, p in variants.items()}
    totals = {k: _nsys_totals(p) for k, p in variants.items()}

    on_ms = summaries["graph_on"].get("wall_ms", 0.0)
    off_ms = summaries["graph_off"].get("wall_ms", 0.0)
    on_tok = summaries["graph_on"].get("total_gen_tokens", 0)
    off_tok = summaries["graph_off"].get("total_gen_tokens", 0)
    on_mpt = summaries["graph_on"].get("ms_per_token", 0.0)
    off_mpt = summaries["graph_off"].get("ms_per_token", 0.0)

    lines = [
        "# CUDA Graph A/B (xLLM Stage1)",
        "",
        f"- output: `{root}`",
        "",
        "## Wall time",
        "",
        "| Variant | wall_ms | gen_tokens | ms/token |",
        "|---|---:|---:|---:|",
        f"| graph_on | {on_ms:.1f} | {on_tok} | {on_mpt:.3f} |",
        f"| graph_off | {off_ms:.1f} | {off_tok} | {off_mpt:.3f} |",
    ]
    if on_ms > 0 and off_ms > 0:
        lines.append(f"| speedup (off/on) | {off_ms / on_ms:.2f}x | — | {off_mpt / on_mpt:.2f}x |")
    lines.append("")
    lines.append(
        "> 注：`wall_ms` 含 nsys 窗口内的模型 init + graph capture；"
        "不代表稳态 decode 吞吐。以下 GPU kernel 总量更能反映 graph 收益。"
    )
    lines.append("")
    lines.append("## GPU kernel 总量（nsys cuda_gpu_kern_sum）")
    lines.append("")
    lines.append("| Variant | kernel instances | GPU ms | vs off |")
    lines.append("|---|---:|---:|---:|")
    off_inst = totals["graph_off"]["instances"]
    off_gpu = totals["graph_off"]["gpu_ms"]
    on_inst = totals["graph_on"]["instances"]
    on_gpu = totals["graph_on"]["gpu_ms"]
    inst_ratio = off_inst / on_inst if on_inst else 0.0
    gpu_ratio = off_gpu / on_gpu if on_gpu else 0.0
    lines.append(f"| graph_on | {on_inst} | {on_gpu} | — |")
    lines.append(f"| graph_off | {off_inst} | {off_gpu} | — |")
    lines.append(f"| 倍率 (off/on) | {inst_ratio:.1f}x | {gpu_ratio:.2f}x | — |")
    lines.append("")

    # Kernel launch count from top kernels (approximate total instances in report)
    for label, title in (("graph_on", "Graph ON"), ("graph_off", "Graph OFF")):
        rows = kernels[label]
        if not rows:
            continue
        total_count = sum(r["count"] for r in rows)
        total_ms = sum(r["total_ms"] for r in rows)
        lines.append(f"## Top kernels — {title}")
        lines.append("")
        lines.append(f"_top-{args.topk} kernel instances (partial): {total_count}, GPU ms (partial): {total_ms:.1f}_")
        lines.append("")
        lines.append("| Kernel | ms | % | count |")
        lines.append("|---|---:|---:|---:|")
        for r in rows:
            lines.append(
                f"| `{_short(r['name'])}` | {r['total_ms']} | {r['pct']} | {r['count']} |"
            )
        lines.append("")

    # Side-by-side top-5 kernel names
    lines.append("## Top-5 kernel comparison")
    lines.append("")
    lines.append("| rank | graph_on | graph_off |")
    lines.append("|---:|---|---|")
    for i in range(min(5, args.topk)):
        on_name = _short(kernels["graph_on"][i]["name"]) if i < len(kernels["graph_on"]) else "—"
        off_name = _short(kernels["graph_off"][i]["name"]) if i < len(kernels["graph_off"]) else "—"
        lines.append(f"| {i + 1} | `{on_name}` | `{off_name}` |")
    lines.append("")

    text = "\n".join(lines) + "\n"
    print(text)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        payload = {
            "summaries": summaries,
            "kernels": kernels,
            "totals": totals,
        }
        out.with_suffix(".json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
