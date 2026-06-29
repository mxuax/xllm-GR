# SPDX-License-Identifier: Apache-2.0
"""Prediction dump/load helpers aligned with vllm-gr-v2 schema."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from benchmarks.openonerec.stage1_utils import extract_stage1_block, extract_stage1_text
from benchmarks.openonerec.xllm_runner import RunnerResult


def _common_prefix(strings: list[str]) -> str:
    if not strings:
        return ""
    prefix = strings[0]
    for s in strings[1:]:
        max_len = min(len(prefix), len(s))
        i = 0
        while i < max_len and prefix[i] == s[i]:
            i += 1
        prefix = prefix[:i]
        if not prefix:
            break
    return prefix


def dump_predictions(
    runner_name: str,
    results: list[RunnerResult],
    output_dir: str | Path,
    topk: int = 16,
) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{runner_name}_predictions.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for i, r in enumerate(results):
            top_generations = list(r.generations[:topk])
            shared_text = _common_prefix(top_generations)
            generation_suffix_topk = [
                g[len(shared_text) :] if shared_text and g.startswith(shared_text) else g
                for g in top_generations
            ]
            first_gen = top_generations[0] if top_generations else ""
            stage1_text = r.extra.get("stage1_text") or extract_stage1_text(first_gen)
            stage1_block = extract_stage1_block(first_gen)
            stage1_token_count = int(
                r.extra.get("stage1_token_count")
                or r.extra.get("stage1_token_ids_count")
                or 0
            )
            rec = {
                "sample_index": i,
                "sample_id": r.sample_id,
                "predicted_sids_topk": list(r.predicted_sids[:topk]),
                "shared_text": shared_text,
                "generation_suffix_topk": generation_suffix_topk,
                "logprobs_topk": list(r.logprobs[:topk]),
                "ground_truth": r.ground_truth,
                "latency_ms": r.latency_ms,
                "stage1_latency_ms": r.stage1_latency_ms,
                "stage2_latency_ms": r.stage2_latency_ms,
                "stage1_text": stage1_text,
                "stage1_block": stage1_block,
                "stage1_token_count": stage1_token_count,
                "stage1_finish_reason": r.extra.get("stage1_finish_reason", ""),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out_path


def load_predictions(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def compare_prediction_files(
    vllm_path: str | Path,
    xllm_path: str | Path,
    topk: int = 16,
) -> dict:
    vllm_rows = load_predictions(vllm_path)
    xllm_rows = load_predictions(xllm_path)
    n = min(len(vllm_rows), len(xllm_rows))
    if n == 0:
        return {
            "num_samples": 0,
            "sid_top1_match_rate": 0.0,
            "sid_topk_exact_match_rate": 0.0,
            "generation_exact_match_rate": 0.0,
            "mismatches": [],
        }

    sid_top1_matches = 0
    sid_topk_exact = 0
    generation_exact = 0
    mismatches: list[dict] = []

    for i in range(n):
        v = vllm_rows[i]
        x = xllm_rows[i]
        v_sids = list(v.get("predicted_sids_topk", []))[:topk]
        x_sids = list(x.get("predicted_sids_topk", []))[:topk]
        v_gen = (v.get("shared_text", "") or "") + (
            (v.get("generation_suffix_topk") or [""])[0]
        )
        x_gen = (x.get("shared_text", "") or "") + (
            (x.get("generation_suffix_topk") or [""])[0]
        )

        if v_sids and x_sids and v_sids[0] == x_sids[0]:
            sid_top1_matches += 1
        if v_sids == x_sids:
            sid_topk_exact += 1
        if v_gen == x_gen:
            generation_exact += 1
        elif len(mismatches) < 10:
            mismatches.append(
                {
                    "sample_index": i,
                    "sample_id": v.get("sample_id", x.get("sample_id", "")),
                    "vllm_sid_top1": v_sids[:3] if v_sids else [],
                    "xllm_sid_top1": x_sids[:3] if x_sids else [],
                    "vllm_gen_preview": v_gen[:200],
                    "xllm_gen_preview": x_gen[:200],
                }
            )

    return {
        "num_samples": n,
        "topk": topk,
        "sid_top1_match_rate": sid_top1_matches / n,
        "sid_topk_exact_match_rate": sid_topk_exact / n,
        "generation_exact_match_rate": generation_exact / n,
        "mismatches": mismatches,
    }
