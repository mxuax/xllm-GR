#!/usr/bin/env python3
"""Rec-only first token smoke test (no LLM backend)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.openonerec.compare_stage1_backends import _load_lib, _run_rec
from benchmarks.openonerec.data_adapter import OpenOneRecDataAdapter
from benchmarks.openonerec.model_utils import resolve_model_path


def main() -> None:
    adapter = OpenOneRecDataAdapter(
        data_dir="/home/fq9hpsac/fq9hpsacuser04/workspace/vllm-gr-v2-xms/data/OpenOneRec-RecIF/benchmark_data",
        task="product",
        split="test",
        model="OpenOneRec/OneRec-1.7B",
        enable_thinking=True,
    )
    sample = adapter.load_samples(max_samples=2)[1]
    token_ids = adapter.tokenizer.encode(sample.prompt, add_special_tokens=False)
    print(f"sample_id={sample.sample_id} prompt_tokens={len(token_ids)}")
    print("HF greedy expected first token: 151667")

    model_path = resolve_model_path("OpenOneRec/OneRec-1.7B", "")
    model_id = Path(model_path).name
    lib = _load_lib()
    rec = _run_rec(lib, model_path, model_id, "cuda:0", token_ids)
    c0 = rec["choices"][0]
    out_ids = c0["token_ids"][:5]
    print(f"rec token_ids[:5]={out_ids}")
    print(f"rec text={c0['text'][:120]!r}")
    print(f"rec finish_reason={c0.get('finish_reason')}")
    print("MATCH" if out_ids and out_ids[0] == 151667 else "MISMATCH")


if __name__ == "__main__":
    main()
