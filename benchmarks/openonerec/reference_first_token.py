#!/usr/bin/env python3
"""HF greedy first-token reference for OpenOneRec Stage1 prompt."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.openonerec.data_adapter import OpenOneRecDataAdapter


def main() -> None:
    adapter = OpenOneRecDataAdapter(
        data_dir="/home/fq9hpsac/fq9hpsacuser04/workspace/vllm-gr-v2-xms/data/OpenOneRec-RecIF/benchmark_data",
        task="product",
        split="test",
        model="OpenOneRec/OneRec-1.7B",
        enable_thinking=True,
    )
    prompt = adapter.load_samples(max_samples=2)[1].prompt
    ids = adapter.load_samples(max_samples=2)[1]
    token_ids = adapter.tokenizer.encode(prompt, add_special_tokens=False)
    print(f"sample_id={ids.sample_id} prompt_tokens={len(token_ids)}")
    print(f"prompt tail: {adapter.tokenizer.decode(token_ids[-30:])!r}")

    model = (
        AutoModelForCausalLM.from_pretrained(
            "OpenOneRec/OneRec-1.7B",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
        .cuda()
        .eval()
    )
    with torch.no_grad():
        logits = model(torch.tensor([token_ids], device="cuda:0")).logits[0, -1]
        top = torch.topk(logits, 10)
        for i in range(10):
            tid = int(top.indices[i].item())
            print(
                f"top{i}: id={tid} "
                f"tok={adapter.tokenizer.decode([tid])!r} "
                f"logit={top.values[i].item():.2f}"
            )
        greedy = int(logits.argmax().item())
        print(f"greedy: id={greedy} tok={adapter.tokenizer.decode([greedy])!r}")


if __name__ == "__main__":
    main()
