#!/usr/bin/env python3
"""Compare Stage1 first tokens: HF reference vs xLLM rec/llm backends."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.openonerec.ctypes_bindings import parse_response
from benchmarks.openonerec.data_adapter import OpenOneRecDataAdapter
from benchmarks.openonerec.model_utils import find_libxllm, resolve_model_path


def _load_lib() -> ctypes.CDLL:
    lib_path = find_libxllm("")
    lib = ctypes.CDLL(str(lib_path))
    os.environ.setdefault("LD_LIBRARY_PATH", str(lib_path.parent))
    return lib


def _bind_rec(lib: ctypes.CDLL) -> None:
    lib.xllm_rec_create.restype = ctypes.c_void_p
    lib.xllm_rec_destroy.argtypes = [ctypes.c_void_p]
    lib.xllm_rec_initialize.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
    ]
    lib.xllm_rec_initialize.restype = ctypes.c_bool
    lib.xllm_rec_init_options_default.argtypes = [ctypes.c_void_p]
    lib.xllm_rec_request_params_default.argtypes = [ctypes.c_void_p]
    lib.xllm_rec_token_completions.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    lib.xllm_rec_token_completions.restype = ctypes.c_void_p
    lib.xllm_rec_free_response.argtypes = [ctypes.c_void_p]


def _bind_llm(lib: ctypes.CDLL) -> None:
    lib.xllm_llm_create.restype = ctypes.c_void_p
    lib.xllm_llm_destroy.argtypes = [ctypes.c_void_p]
    lib.xllm_llm_initialize.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
    ]
    lib.xllm_llm_initialize.restype = ctypes.c_bool
    lib.xllm_llm_init_options_default.argtypes = [ctypes.c_void_p]
    lib.xllm_llm_request_params_default.argtypes = [ctypes.c_void_p]
    lib.xllm_llm_completions.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    lib.xllm_llm_completions.restype = ctypes.c_void_p
    lib.xllm_llm_free_response.argtypes = [ctypes.c_void_p]


class InitOptions(ctypes.Structure):
    _fields_ = [
        ("enable_chunked_prefill", ctypes.c_bool),
        ("enable_prefill_sp", ctypes.c_bool),
        ("enable_prefix_cache", ctypes.c_bool),
        ("enable_disagg_pd", ctypes.c_bool),
        ("enable_pd_ooc", ctypes.c_bool),
        ("enable_schedule_overlap", ctypes.c_bool),
        ("enable_shm", ctypes.c_bool),
        ("enable_graph", ctypes.c_bool),
        ("enable_rec_fast_sampler", ctypes.c_bool),
        ("enable_prefill_piecewise_graph", ctypes.c_bool),
        ("enable_xattention_one_stage", ctypes.c_bool),
        ("enable_graph_mode_decode_no_padding", ctypes.c_bool),
        ("enable_block_copy_kernel", ctypes.c_bool),
        ("enable_topk_sorted", ctypes.c_bool),
        ("enable_rec_prefill_only", ctypes.c_bool),
        ("transfer_listen_port", ctypes.c_uint32),
        ("nnodes", ctypes.c_uint32),
        ("node_rank", ctypes.c_uint32),
        ("dp_size", ctypes.c_uint32),
        ("ep_size", ctypes.c_uint32),
        ("block_size", ctypes.c_uint32),
        ("max_cache_size", ctypes.c_uint32),
        ("max_tokens_per_batch", ctypes.c_uint32),
        ("max_seqs_per_batch", ctypes.c_uint32),
        ("max_tokens_per_chunk_for_prefill", ctypes.c_uint32),
        ("num_speculative_tokens", ctypes.c_uint32),
        ("num_request_handling_threads", ctypes.c_uint32),
        ("expert_parallel_degree", ctypes.c_uint32),
        ("server_idx", ctypes.c_uint32),
        ("beam_width", ctypes.c_uint32),
        ("max_decode_rounds", ctypes.c_uint32),
        ("max_token_per_req", ctypes.c_uint32),
        ("max_memory_utilization", ctypes.c_float),
        ("rec_worker_max_concurrency", ctypes.c_uint32),
        ("flashinfer_workspace_buffer_size", ctypes.c_uint32),
        ("task", ctypes.c_char * 128),
        ("communication_backend", ctypes.c_char * 128),
        ("instance_role", ctypes.c_char * 128),
        ("master_node_addr", ctypes.c_char * 128),
        ("xservice_addr", ctypes.c_char * 128),
        ("instance_name", ctypes.c_char * 128),
        ("kv_cache_transfer_mode", ctypes.c_char * 128),
        ("log_dir", ctypes.c_char * 128),
        ("draft_model", ctypes.c_char * 128),
        ("draft_devices", ctypes.c_char * 128),
        ("cpu_affinity", ctypes.c_char * 128),
    ]


class RequestParams(ctypes.Structure):
    _fields_ = [
        ("echo", ctypes.c_bool),
        ("offline", ctypes.c_bool),
        ("logprobs", ctypes.c_bool),
        ("ignore_eos", ctypes.c_bool),
        ("n", ctypes.c_uint32),
        ("max_tokens", ctypes.c_uint32),
        ("best_of", ctypes.c_uint32),
        ("ttlt_slo_ms", ctypes.c_int32),
        ("ttft_slo_ms", ctypes.c_int32),
        ("tpot_slo_ms", ctypes.c_int32),
        ("beam_width", ctypes.c_uint32),
        ("num_return_sequences", ctypes.c_uint32),
        ("top_logprobs", ctypes.c_int64),
        ("top_k", ctypes.c_int64),
        ("top_p", ctypes.c_float),
        ("frequency_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("repetition_penalty", ctypes.c_float),
        ("temperature", ctypes.c_float),
        ("request_id", ctypes.c_char * 128),
    ]


def _run_rec(
    lib: ctypes.CDLL,
    model_path: str,
    model_id: str,
    devices: str,
    token_ids: list[int],
) -> dict:
    _bind_rec(lib)
    handler = lib.xllm_rec_create()
    opts = InitOptions()
    lib.xllm_rec_init_options_default(ctypes.byref(opts))
    opts.max_decode_rounds = 0
    opts.block_size = 32
    opts.max_cache_size = 0
    opts.max_memory_utilization = 0.9
    opts.max_token_per_req = 8192
    opts.rec_worker_max_concurrency = 1
    opts.enable_graph = False
    opts.enable_rec_fast_sampler = False
    opts.enable_prefill_piecewise_graph = False
    if not lib.xllm_rec_initialize(
        handler, model_path.encode(), devices.encode(), ctypes.byref(opts)
    ):
        raise RuntimeError("xllm_rec_initialize failed")

    params = RequestParams()
    lib.xllm_rec_request_params_default(ctypes.byref(params))
    params.max_tokens = 5
    params.temperature = 0.0
    params.top_p = 1.0
    params.top_k = -1
    params.repetition_penalty = 1.0
    params.beam_width = 0

    arr = (ctypes.c_int32 * len(token_ids))(*token_ids)
    raw = lib.xllm_rec_token_completions(
        handler,
        model_id.encode(),
        arr,
        len(token_ids),
        300_000,
        ctypes.byref(params),
    )
    try:
        return parse_response(raw)
    finally:
        lib.xllm_rec_free_response(raw)
        lib.xllm_rec_destroy(handler)


def _run_llm(
    lib: ctypes.CDLL, model_path: str, model_id: str, devices: str, prompt: str
) -> dict:
    _bind_llm(lib)
    handler = lib.xllm_llm_create()
    opts = InitOptions()
    lib.xllm_llm_init_options_default(ctypes.byref(opts))
    opts.block_size = 32
    opts.max_memory_utilization = 0.9
    opts.enable_graph = False
    if not lib.xllm_llm_initialize(
        handler, model_path.encode(), devices.encode(), ctypes.byref(opts)
    ):
        raise RuntimeError("xllm_llm_initialize failed")

    params = RequestParams()
    lib.xllm_llm_request_params_default(ctypes.byref(params))
    params.max_tokens = 5
    params.temperature = 0.0
    params.top_p = 1.0
    params.top_k = -1
    params.repetition_penalty = 1.0

    raw = lib.xllm_llm_completions(
        handler,
        model_id.encode(),
        prompt.encode(),
        300_000,
        ctypes.byref(params),
    )
    try:
        return parse_response(raw)
    finally:
        lib.xllm_llm_free_response(raw)
        lib.xllm_llm_destroy(handler)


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
    print(f"HF greedy first token expected: id=151667 tok='<think>'")

    model_path = resolve_model_path("OpenOneRec/OneRec-1.7B", "")
    model_id = Path(model_path).name
    lib = _load_lib()

    print("\n=== xLLM rec (token_completions, graph=off) ===")
    # When CUDA_VISIBLE_DEVICES is set, always use the remapped cuda:0.
    devices = "cuda:0" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cuda:0"
    rec = _run_rec(lib, model_path, model_id, devices, token_ids)
    c0 = rec["choices"][0]
    print(f"text={c0['text'][:120]!r}")
    print(f"token_ids[:5]={c0['token_ids'][:5]}")
    print(f"finish_reason={c0.get('finish_reason')}")

    print("\n=== xLLM llm (text_completions, graph=off) ===")
    llm = _run_llm(lib, model_path, model_id, devices, sample.prompt)
    c1 = llm["choices"][0]
    print(f"text={c1['text'][:120]!r}")
    print(f"token_ids[:5]={c1['token_ids'][:5]}")
    print(f"finish_reason={c1.get('finish_reason')}")


if __name__ == "__main__":
    main()
