#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare prompt construction variants for 1.8pp attribution."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
VLLM_ROOT = ROOT.parent / "vllm-gr-v2-xms"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(VLLM_ROOT) not in sys.path:
    sys.path.insert(0, str(VLLM_ROOT))

import pandas as pd

from benchmarks.openonerec.data_adapter import OpenOneRecDataAdapter
from vllm_gr_v2.data.openonerec_adapter import OpenOneRecDataAdapterV2


def legacy_normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """6/11-era xLLM message normalization (join text parts, no newline)."""
    out: list[dict[str, str]] = []
    for msg in messages:
        if isinstance(msg, str):
            msg = json.loads(msg)
        content = msg.get("content")
        if isinstance(content, list):
            text_parts = [
                item.get("text", "")
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            out.append({"role": str(msg.get("role", "")), "content": "".join(text_parts)})
        else:
            out.append({"role": str(msg.get("role", "")), "content": str(content)})
    return out


def build_prompt(
    tokenizer: Any,
    messages: list,
    *,
    normalize: str,
    enable_thinking: bool,
) -> str:
    if normalize == "current":
        adapter = OpenOneRecDataAdapter.__new__(OpenOneRecDataAdapter)
        norm = adapter._normalize_messages(messages)  # noqa: SLF001
    elif normalize == "legacy":
        norm = legacy_normalize_messages(messages)
    elif normalize == "vllm":
        norm = OpenOneRecDataAdapterV2._normalize_messages(None, messages)  # noqa: SLF001
    else:
        raise ValueError(normalize)
    return tokenizer.apply_chat_template(
        norm,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )


def first_diff(a: str, b: str) -> tuple[int, str, str]:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i, a[max(0, i - 30) : i + 50], b[max(0, i - 30) : i + 50]
    return min(len(a), len(b)), a[-50:], b[-50:]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare OpenOneRec prompt variants")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--model", type=str, default="OpenOneRec/OneRec-1.7B")
    parser.add_argument("--task", type=str, default="product")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--max-samples", type=int, default=0, help="0 = all rows")
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args()

    parquet = Path(args.data_dir) / args.task / f"{args.task}_{args.split}.parquet"
    df = pd.read_parquet(parquet)
    print(f"parquet rows={len(df)} index_head={list(df.index[:5])} index_tail={list(df.index[-3:])}")

    xllm_adapter = OpenOneRecDataAdapter(
        args.data_dir, args.task, args.split, args.model, enable_thinking=True
    )
    vllm_adapter = OpenOneRecDataAdapterV2(
        args.data_dir, args.task, args.split, model_path=args.model, enable_thinking=True
    )
    tok = xllm_adapter.tokenizer

    xllm_by_id = {s.sample_id: s for s in xllm_adapter.load_samples()}
    vllm_by_id = {s.sample_id: s for s in vllm_adapter.samples}
    print(f"xllm_samples={len(xllm_by_id)} vllm_samples={len(vllm_by_id)}")

    max_n = args.max_samples or len(df)
    stats = {
        "current_vs_vllm_text_diff": 0,
        "current_vs_vllm_token_diff": 0,
        "legacy_vs_current_text_diff": 0,
        "legacy_vs_current_token_diff": 0,
        "legacy_vs_vllm_text_diff": 0,
        "legacy_vs_vllm_token_diff": 0,
        "sample_id_mismatch": 0,
        "examples": [],
    }

    for n, (idx, row) in enumerate(df.iterrows()):
        if n >= max_n:
            break
        sid_xllm = str(idx)
        sid_vllm = str(n)
        if sid_xllm != sid_vllm:
            stats["sample_id_mismatch"] += 1

        messages = row["messages"]
        if isinstance(messages, str):
            messages = json.loads(messages)

        p_current = build_prompt(tok, messages, normalize="current", enable_thinking=True)
        p_legacy = build_prompt(tok, messages, normalize="legacy", enable_thinking=True)
        p_vllm = vllm_by_id.get(sid_vllm)
        p_vllm_text = p_vllm.prompt if p_vllm else build_prompt(
            vllm_adapter.tokenizer, messages, normalize="vllm", enable_thinking=True
        )

        pairs = [
            ("current_vs_vllm", p_current, p_vllm_text),
            ("legacy_vs_current", p_legacy, p_current),
            ("legacy_vs_vllm", p_legacy, p_vllm_text),
        ]
        for key, a, b in pairs:
            if a != b:
                stats[f"{key}_text_diff"] += 1
                if len(tok.encode(a)) != len(tok.encode(b)):
                    stats[f"{key}_token_diff"] += 1
                if len(stats["examples"]) < 5 and key == "current_vs_vllm":
                    pos, ctx_a, ctx_b = first_diff(a, b)
                    stats["examples"].append(
                        {
                            "sample_id": sid_xllm,
                            "pair": key,
                            "diff_pos": pos,
                            "current_ctx": ctx_a,
                            "other_ctx": ctx_b,
                            "token_lens": [len(tok.encode(a)), len(tok.encode(b))],
                        }
                    )

    stats["rows_compared"] = min(max_n, len(df))
    report = json.dumps(stats, ensure_ascii=False, indent=2)
    print(report)
    if args.output:
        Path(args.output).write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
