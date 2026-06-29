#!/usr/bin/env python3
"""Quick A/B test: block_size impact on OpenOneRec Stage1 generation."""

from __future__ import annotations

import ctypes
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.openonerec.config import BenchmarkConfig
from benchmarks.openonerec.ctypes_bindings import parse_response
from benchmarks.openonerec.data_adapter import OpenOneRecDataAdapter
from benchmarks.openonerec.xllm_runner import XLLMOpenOneRecRunner, _find_libxllm

LIB_PATH = ROOT / "build/lib.linux-x86_64-cpython-312/xllm/libxllm.so"
MODEL_SNAPSHOT = (
    Path.home()
    / ".cache/huggingface/hub/models--OpenOneRec--OneRec-1.7B/snapshots/cc4d0b5b7294ecf75e40be1c77fa6b7d284bb84b"
)


def run_once(block_size: int, prompt: str) -> None:
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.xllm_rec_create.restype = ctypes.c_void_p
    lib.xllm_rec_initialize.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
    ]
    lib.xllm_rec_initialize.restype = ctypes.c_bool
    lib.xllm_rec_destroy.argtypes = [ctypes.c_void_p]
    lib.xllm_rec_init_options_default.argtypes = [ctypes.c_void_p]
    lib.xllm_rec_openonerec_request_params_default.argtypes = [ctypes.c_void_p]
    lib.xllm_rec_openonerec_generate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    lib.xllm_rec_openonerec_generate.restype = ctypes.c_void_p
    lib.xllm_rec_free_response.argtypes = [ctypes.c_void_p]

    runner = XLLMOpenOneRecRunner.__new__(XLLMOpenOneRecRunner)
    runner.config = BenchmarkConfig(
        model="OpenOneRec/OneRec-1.7B",
        data_dir=".",
        devices="cuda:0",
        num_beams=4,
        max_thinking_tokens=200,
        enable_thinking=True,
        lib_path=str(LIB_PATH),
    )
    runner._lib = lib

    handler = lib.xllm_rec_create()
    opts = runner._build_init_options()
    lib.xllm_rec_init_options_default(ctypes.byref(opts))
    opts.max_decode_rounds = 0
    opts.beam_width = 4
    opts.max_memory_utilization = 0.5
    opts.max_cache_size = 0
    opts.rec_worker_max_concurrency = 1
    opts.max_seqs_per_batch = 4
    opts.max_tokens_per_batch = 4096
    opts.max_token_per_req = 8192
    opts.enable_graph = False
    opts.block_size = block_size

    model_path = str(MODEL_SNAPSHOT if MODEL_SNAPSHOT.is_dir() else "OpenOneRec/OneRec-1.7B")
    ok = lib.xllm_rec_initialize(handler, model_path.encode(), b"cuda:0", ctypes.byref(opts))
    if not ok:
        print(f"block_size={block_size}: init failed")
        return

    params = runner._build_openonerec_params()
    params.max_thinking_tokens = 200
    params.num_beams = 4

    t0 = time.perf_counter()
    resp = lib.xllm_rec_openonerec_generate(
        handler, b"m", prompt.encode(), None, 0, 600_000, ctypes.byref(params)
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    parsed = parse_response(resp)
    lib.xllm_rec_free_response(resp)
    lib.xllm_rec_destroy(handler)

    choices = parsed.get("choices", [])
    gen = choices[0]["text"] if choices else ""
    print(f"=== block_size={block_size} latency={latency_ms:.0f}ms choices={len(choices)} ===")
    print(f"head: {gen[:200]!r}")
    print(f"has <think>: {'<think>' in gen}")
    print(f"has </think>: {'</think>' in gen}")
    if choices:
        fr = choices[0].get("finish_reason", "")
        print(f"finish_reason: {fr}")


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
    print(f"prompt tokens: {len(adapter.tokenizer.encode(prompt, add_special_tokens=False))}")
    for bs in [1, 16, 32]:
        run_once(bs, prompt)
        print()


if __name__ == "__main__":
    main()
