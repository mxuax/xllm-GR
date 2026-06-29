#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Debug CUDA graph / chunked prefill logits drift against HF reference."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.openonerec.data_adapter import OpenOneRecDataAdapter
from benchmarks.openonerec.engine_logits import (
    ENGINE_CONFIGS,
    EngineConfig,
    XLLMEngineSession,
    classify_fork,
    compare_step_to_hf,
    first_mismatch,
    format_topk,
    greedy_trace,
    hf_next_step,
    load_hf_reference,
    resolve_paths,
    run_warmup,
)


def _parse_configs(raw: str) -> list[EngineConfig]:
    wanted = {name.strip() for name in raw.split(",") if name.strip()}
    selected = [cfg for cfg in ENGINE_CONFIGS if cfg.name in wanted]
    if not selected:
        raise SystemExit(f"No engine configs matched: {raw}")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Debug graph/chunked logits drift")
    parser.add_argument("--sample-id", type=str, default="2")
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--model", type=str, default="OpenOneRec/OneRec-1.7B")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--lib-path", type=str, default="")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--configs",
        type=str,
        default="baseline,cuda_graph,chunked_prefill,graph_and_chunked",
    )
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    configs = _parse_configs(args.configs)

    adapter = OpenOneRecDataAdapter(
        data_dir=args.data_dir,
        task="product",
        split="test",
        model=args.model,
        enable_thinking=True,
    )
    sample = None
    for item in adapter.load_samples(max_samples=2000):
        if item.sample_id == args.sample_id:
            sample = item
            break
    if sample is None:
        raise SystemExit(f"sample_id={args.sample_id} not found")

    prompt_ids = adapter.tokenizer.encode(sample.prompt, add_special_tokens=False)
    print(f"sample_id={sample.sample_id} prompt_tokens={len(prompt_ids)}")

    hf_model = load_hf_reference(args.model)
    hf_generated, hf_steps = greedy_trace(
        "HF",
        adapter.tokenizer,
        prompt_ids,
        lambda ids, k: hf_next_step(hf_model, ids, k),
        args.max_steps,
        args.topk,
    )
    del hf_model
    gc.collect()
    torch.cuda.empty_cache()

    model_path, model_id, lib_path = resolve_paths(args.model, args.lib_path)
    report: dict[str, Any] = {
        "sample_id": sample.sample_id,
        "prompt_tokens": len(prompt_ids),
        "hf_generated_prefix": hf_generated[: args.max_steps],
        "configs": {},
    }

    for cfg in configs:
        print(f"\n===== xLLM config: {cfg.name} =====")
        session = XLLMEngineSession(
            model_path=model_path,
            model_id=model_id,
            devices="cuda:0",
            lib_path=str(lib_path),
            engine=cfg,
        )
        try:
            if cfg.enable_graph and args.warmup_steps > 0:
                run_warmup(prompt_ids, session.next_step, args.warmup_steps, args.topk)
            generated, steps = greedy_trace(
                cfg.name,
                adapter.tokenizer,
                prompt_ids,
                session.next_step,
                args.max_steps,
                args.topk,
            )
        finally:
            session.close()
        gc.collect()
        torch.cuda.empty_cache()

        fork = first_mismatch(hf_generated, generated)
        step_details: list[dict[str, Any]] = []
        for i, (hf_step, x_step) in enumerate(zip(hf_steps, steps)):
            detail = compare_step_to_hf(hf_step, x_step)
            detail["step"] = i
            step_details.append(detail)
            if not detail["greedy_match"]:
                print(f"\n-- mismatch at step {i} ({classify_fork(i)})")
                print(f"HF greedy={hf_step.greedy_id} xLLM greedy={x_step.greedy_id}")
                print("HF top-k:")
                print(format_topk(adapter.tokenizer, hf_step.top_ids, hf_step.top_logprobs, hf_step.greedy_id))
                print("xLLM top-k:")
                print(format_topk(adapter.tokenizer, x_step.top_ids, x_step.top_logprobs, x_step.greedy_id))
                break

        entry = {
            "generated_prefix": generated,
            "first_mismatch_index": fork,
            "fork_phase": classify_fork(fork),
            "greedy_match_steps": sum(1 for d in step_details if d["greedy_match"]),
            "compared_steps": len(step_details),
            "step_details": step_details,
        }
        report["configs"][cfg.name] = entry
        print(
            f"[{cfg.name}] fork={fork} phase={entry['fork_phase']} "
            f"matched_steps={entry['greedy_match_steps']}/{entry['compared_steps']}"
        )

    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"\nWrote report to {args.output}")
    else:
        print("\n=== JSON report ===")
        print(text)


if __name__ == "__main__":
    main()
