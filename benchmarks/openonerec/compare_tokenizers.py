#!/usr/bin/env python3
"""Compare HF vs tokenizers-rs encoding for OpenOneRec prompts."""

from __future__ import annotations

import sys
from pathlib import Path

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
    samples = adapter.load_samples(max_samples=2)
    prompt = samples[1].prompt

    hf_ids = adapter.tokenizer.encode(prompt, add_special_tokens=False)

    from tokenizers import Tokenizer

    model_path = adapter.tokenizer.save_pretrained("/tmp/onerec_tok_check")  # noqa: F841
    tok_path = Path(adapter.tokenizer.name_or_path)
    if hasattr(adapter.tokenizer, "vocab_file"):
        tokenizer_json = Path(adapter.tokenizer.vocab_file).parent / "tokenizer.json"
    else:
        tokenizer_json = Path.home() / ".cache/huggingface/hub/models--OpenOneRec--OneRec-1.7B/snapshots/cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b/tokenizer.json"

    if not tokenizer_json.exists():
        # resolve from HF cache via adapter tokenizer
        from huggingface_hub import snapshot_download

        snap = snapshot_download("OpenOneRec/OneRec-1.7B")
        tokenizer_json = Path(snap) / "tokenizer.json"

    rust_tok = Tokenizer.from_file(str(tokenizer_json))
    rust_ids = rust_tok.encode(prompt, add_special_tokens=False).ids

    print(f"prompt chars: {len(prompt)}")
    print(f"HF ids: {len(hf_ids)}  rust ids: {len(rust_ids)}")
    if hf_ids == rust_ids:
        print("MATCH: HF and tokenizers-rs ids identical")
        return

    print("MISMATCH between HF and tokenizers-rs!")
    # find first diff
    for i, (a, b) in enumerate(zip(hf_ids, rust_ids)):
        if a != b:
            print(f"  first diff at {i}: HF={a} rust={b}")
            print(f"  HF ctx: {hf_ids[max(0,i-3):i+4]}")
            print(f"  rust ctx: {rust_ids[max(0,i-3):i+4]}")
            break
    else:
        print(f"  length diff only: HF={len(hf_ids)} rust={len(rust_ids)}")


if __name__ == "__main__":
    main()
