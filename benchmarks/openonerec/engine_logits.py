# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for engine-level Stage1 logits comparison."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM

from benchmarks.openonerec.ctypes_bindings import parse_response
from benchmarks.openonerec.model_utils import find_libxllm, resolve_model_path

THINKING_STOP = chr(60) + "/" + "redacted_thinking" + chr(62)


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


@dataclass(frozen=True)
class EngineConfig:
    name: str
    enable_graph: bool = False
    enable_chunked_prefill: bool = False
    max_tokens_per_chunk_for_prefill: int = 1024


ENGINE_CONFIGS: tuple[EngineConfig, ...] = (
    EngineConfig("baseline"),
    EngineConfig("cuda_graph", enable_graph=True),
    EngineConfig(
        "chunked_prefill",
        enable_chunked_prefill=True,
        max_tokens_per_chunk_for_prefill=1024,
    ),
    EngineConfig(
        "graph_and_chunked",
        enable_graph=True,
        enable_chunked_prefill=True,
        max_tokens_per_chunk_for_prefill=1024,
    ),
)


@dataclass
class StepResult:
    greedy_id: int
    top_ids: list[int]
    top_logprobs: list[float]
    ctx_len: int


def format_topk(tokenizer, top_ids: list[int], top_lps: list[float], greedy_id: int) -> str:
    lines: list[str] = []
    for tid, lp in zip(top_ids, top_lps):
        mark = "*" if tid == greedy_id else " "
        lines.append(f"  {mark} id={tid:6d} logprob={lp:8.4f} tok={tokenizer.decode([tid])!r}")
    return "\n".join(lines)


def hf_next_step(model, token_ids: list[int], topk: int) -> StepResult:
    with torch.no_grad():
        logits = model(torch.tensor([token_ids], device=model.device)).logits[0, -1]
        top = torch.topk(logits, topk)
        greedy = int(logits.argmax().item())
        return StepResult(
            greedy_id=greedy,
            top_ids=[int(i.item()) for i in top.indices],
            top_logprobs=[float(v.item()) for v in top.values],
            ctx_len=len(token_ids),
        )


class XLLMEngineSession:
    def __init__(
        self,
        model_path: str,
        model_id: str,
        devices: str,
        lib_path: str,
        engine: EngineConfig,
        gpu_memory_utilization: float = 0.5,
    ) -> None:
        self.engine = engine
        self.lib = ctypes.CDLL(str(lib_path))
        os.environ.setdefault("LD_LIBRARY_PATH", str(Path(lib_path).parent))
        self.lib.xllm_rec_create.restype = ctypes.c_void_p
        self.lib.xllm_rec_destroy.argtypes = [ctypes.c_void_p]
        self.lib.xllm_rec_initialize.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_void_p,
        ]
        self.lib.xllm_rec_initialize.restype = ctypes.c_bool
        self.lib.xllm_rec_init_options_default.argtypes = [ctypes.c_void_p]
        self.lib.xllm_rec_request_params_default.argtypes = [ctypes.c_void_p]
        self.lib.xllm_rec_token_completions.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        self.lib.xllm_rec_token_completions.restype = ctypes.c_void_p
        self.lib.xllm_rec_free_response.argtypes = [ctypes.c_void_p]

        self.model_id = model_id
        self.handler = self.lib.xllm_rec_create()
        opts = InitOptions()
        self.lib.xllm_rec_init_options_default(ctypes.byref(opts))
        opts.max_decode_rounds = 0
        opts.block_size = 32
        opts.max_cache_size = 0
        opts.max_memory_utilization = gpu_memory_utilization
        opts.max_token_per_req = 8192
        opts.max_tokens_per_batch = 32768
        opts.max_seqs_per_batch = 4
        opts.beam_width = 1
        opts.rec_worker_max_concurrency = 1
        opts.enable_rec_fast_sampler = False
        opts.enable_chunked_prefill = bool(engine.enable_chunked_prefill)
        opts.max_tokens_per_chunk_for_prefill = int(engine.max_tokens_per_chunk_for_prefill)
        opts.enable_graph = bool(engine.enable_graph)
        opts.enable_prefill_piecewise_graph = bool(engine.enable_graph)
        opts.enable_graph_mode_decode_no_padding = bool(engine.enable_graph)
        if not self.lib.xllm_rec_initialize(
            self.handler,
            model_path.encode(),
            devices.encode(),
            ctypes.byref(opts),
        ):
            raise RuntimeError(f"xllm_rec_initialize failed for config={engine.name}")

    def next_step(self, token_ids: list[int], topk: int) -> StepResult:
        params = RequestParams()
        self.lib.xllm_rec_request_params_default(ctypes.byref(params))
        params.max_tokens = 1
        params.temperature = 0.0
        params.top_p = 1.0
        params.top_k = -1
        params.repetition_penalty = 1.0
        params.logprobs = True
        params.top_logprobs = topk
        params.beam_width = 0

        arr = (ctypes.c_int32 * len(token_ids))(*token_ids)
        raw = self.lib.xllm_rec_token_completions(
            self.handler,
            self.model_id.encode(),
            arr,
            len(token_ids),
            300_000,
            ctypes.byref(params),
        )
        try:
            parsed = parse_response(raw)
            choice = parsed["choices"][0]
            greedy = int(choice["token_ids"][0])
            ranked = sorted(
                choice.get("logprobs", []),
                key=lambda item: item["logprob"],
                reverse=True,
            )[:topk]
            return StepResult(
                greedy_id=greedy,
                top_ids=[int(item["token_id"]) for item in ranked],
                top_logprobs=[float(item["logprob"]) for item in ranked],
                ctx_len=len(token_ids),
            )
        finally:
            self.lib.xllm_rec_free_response(raw)

    def close(self) -> None:
        if self.handler:
            self.lib.xllm_rec_destroy(self.handler)
            self.handler = None


def run_warmup(
    prompt_ids: list[int],
    next_fn,
    warmup_steps: int,
    topk: int,
) -> None:
    """Warm up CUDA graph capture in an isolated context (does not mutate prompt)."""
    if warmup_steps <= 0:
        return
    ids = list(prompt_ids)
    for _ in range(warmup_steps):
        result = next_fn(ids, topk)
        ids.append(result.greedy_id)


def greedy_trace(
    name: str,
    tokenizer,
    prompt_ids: list[int],
    next_fn,
    max_steps: int,
    topk: int,
    warmup_steps: int = 0,
) -> tuple[list[int], list[StepResult]]:
    run_warmup(prompt_ids, next_fn, warmup_steps, topk)
    ids = list(prompt_ids)
    generated: list[int] = []
    steps: list[StepResult] = []
    for step in range(max_steps):
        result = next_fn(ids, topk)
        steps.append(result)
        generated.append(result.greedy_id)
        ids.append(result.greedy_id)
        if THINKING_STOP in tokenizer.decode(generated):
            break
    return generated, steps


def first_mismatch(ref: list[int], other: list[int]) -> int | None:
    n = min(len(ref), len(other))
    for i in range(n):
        if ref[i] != other[i]:
            return i
    if len(ref) != len(other):
        return n
    return None


def classify_fork(step_index: int | None) -> str:
    if step_index is None:
        return "match"
    if step_index == 0:
        return "prefill_or_first_decode"
    return "decode_drift"


def load_hf_reference(model_name: str):
    return (
        AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
        )
        .cuda()
        .eval()
    )


def resolve_paths(model: str, lib_path: str) -> tuple[str, str, Path]:
    resolved_lib = find_libxllm(lib_path)
    model_path = resolve_model_path(model, "")
    model_id = Path(model_path).name
    return model_path, model_id, resolved_lib


def compare_step_to_hf(hf_step: StepResult, xllm_step: StepResult) -> dict[str, Any]:
    greedy_match = hf_step.greedy_id == xllm_step.greedy_id
    hf_top = set(hf_step.top_ids[:5])
    xllm_top = set(xllm_step.top_ids[:5])
    return {
        "greedy_match": greedy_match,
        "hf_greedy": hf_step.greedy_id,
        "xllm_greedy": xllm_step.greedy_id,
        "top5_overlap": len(hf_top & xllm_top),
        "hf_top5": hf_step.top_ids[:5],
        "xllm_top5": xllm_step.top_ids[:5],
    }
