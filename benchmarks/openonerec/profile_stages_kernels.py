#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage-separated kernel profiling for vLLM and xLLM OpenOneRec."""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.openonerec.data_adapter import OpenOneRecDataAdapter
from benchmarks.openonerec.xllm_runner import _find_libxllm, _resolve_model_path

THINKING_STOP = chr(60) + "/" + "think" + chr(62)
SID_BEGIN = "<|sid_begin|>"


@contextmanager
def torch_profiler_scope(out_dir: Path, label: str) -> Iterator[Any]:
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / f"{label}.json"
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:
        yield prof
    prof.export_chrome_trace(str(trace_path))
    print(f"[profiler] wrote chrome trace: {trace_path}")


def _load_vllm(model: str, gpu_mem: float):
    from vllm import LLM

    return LLM(
        model=model,
        trust_remote_code=True,
        max_model_len=4096,
        gpu_memory_utilization=gpu_mem,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        max_logprobs=64,
    )


def _vllm_stage1_params(sample_ids: list[str], max_thinking: int):
    from vllm import SamplingParams

    params = []
    for sid in sample_ids:
        params.append(
            SamplingParams(
                n=1,
                temperature=0.0,
                top_p=1.0,
                top_k=-1,
                repetition_penalty=1.0,
                max_tokens=max_thinking,
                stop=[THINKING_STOP],
            )
        )
    return params


def profile_vllm_stage1(
    samples,
    model: str,
    gpu_mem: float,
    max_thinking: int,
    out_dir: Path,
    use_profiler: bool,
) -> dict:
    llm = _load_vllm(model, gpu_mem)
    prompts = [s.prompt for s in samples]
    params = _vllm_stage1_params([s.sample_id for s in samples], max_thinking)

    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    def _run():
        return llm.generate(prompts, params, use_tqdm=False)

    if use_profiler:
        with torch_profiler_scope(out_dir, "vllm_stage1") as prof:
            outputs = _run()
            if prof is not None:
                prof.step()
    else:
        outputs = _run()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0

    total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "framework": "vllm",
        "stage": "stage1",
        "num_samples": len(samples),
        "wall_ms": ms,
        "total_gen_tokens": total_tokens,
        "ms_per_token": ms / max(total_tokens, 1),
        "ms_per_sample": ms / max(len(samples), 1),
    }


def profile_vllm_stage2(
    samples,
    model: str,
    gpu_mem: float,
    num_beams: int,
    max_sid_tokens: int,
    out_dir: Path,
    use_profiler: bool,
) -> dict:
    from vllm import SamplingParams
    from vllm.sampling_params import BeamSearchParams

    llm = _load_vllm(model, gpu_mem)
    prompts = [s.prompt for s in samples]
    s1_params = _vllm_stage1_params([s.sample_id for s in samples], 1000)
    s1_out = llm.generate(prompts, s1_params, use_tqdm=False)

    stage2_prompts = []
    for prompt, out in zip(prompts, s1_out):
        thinking = out.outputs[0].text
        stage2_prompts.append(
            prompt + thinking + THINKING_STOP + "\n" + SID_BEGIN
        )

    bp = BeamSearchParams(beam_width=num_beams, max_tokens=max_sid_tokens)
    prompt_dicts = [{"prompt": p} for p in stage2_prompts]

    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    def _run():
        return llm.beam_search(prompt_dicts, bp)

    if use_profiler:
        with torch_profiler_scope(out_dir, "vllm_stage2") as prof:
            outputs = _run()
            if prof is not None:
                prof.step()
    else:
        outputs = _run()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0

    total_tokens = sum(
        sum(len(seq.tokens) for seq in o.sequences) for o in outputs
    )
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "framework": "vllm",
        "stage": "stage2",
        "num_samples": len(samples),
        "wall_ms": ms,
        "total_gen_tokens": total_tokens,
        "ms_per_token": ms / max(total_tokens, 1),
        "ms_per_sample": ms / max(len(samples), 1),
        "num_beams": num_beams,
    }


class _XLLMRec:
    def __init__(
        self,
        lib_path: str,
        model_path: str,
        devices: str,
        gpu_mem: float,
        enable_cuda_graph: bool = True,
        max_thinking_tokens: int = 1000,
        max_sid_tokens: int = 3,
    ):
        self.lib = ctypes.CDLL(lib_path)
        os.environ.setdefault("LD_LIBRARY_PATH", str(Path(lib_path).parent))
        self._bind()
        self.handler = self.lib.xllm_rec_create()
        opts = self._InitOptions()
        self.lib.xllm_rec_init_options_default(ctypes.byref(opts))
        opts.max_decode_rounds = 0
        opts.block_size = 32
        opts.max_cache_size = 0
        opts.max_memory_utilization = gpu_mem
        opts.enable_rec_fast_sampler = False
        opts.max_seqs_per_batch = 16
        opts.max_token_per_req = max(8192, max_thinking_tokens + max_sid_tokens + 4096)
        opts.max_tokens_per_batch = max(32768, opts.max_token_per_req * 16)
        opts.enable_graph = bool(enable_cuda_graph)
        opts.enable_prefill_piecewise_graph = bool(enable_cuda_graph)
        opts.enable_graph_mode_decode_no_padding = bool(enable_cuda_graph)
        opts.rec_worker_max_concurrency = 1
        if not self.lib.xllm_rec_initialize(
            self.handler, model_path.encode(), devices.encode(), ctypes.byref(opts)
        ):
            raise RuntimeError("xllm_rec_initialize failed")
        self.model_path = model_path
        self.model_id = Path(model_path).name.encode()

    def _bind(self) -> None:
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
        self.lib.xllm_rec_openonerec_request_params_default.argtypes = [ctypes.c_void_p]
        self.lib.xllm_rec_openonerec_generate.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        self.lib.xllm_rec_openonerec_generate.restype = ctypes.c_void_p
        self.lib.xllm_rec_token_completions.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        self.lib.xllm_rec_token_completions.restype = ctypes.c_void_p
        self.lib.xllm_rec_request_params_default.argtypes = [ctypes.c_void_p]
        self.lib.xllm_rec_free_response.argtypes = [ctypes.c_void_p]
        self.tokenizer = None

    class _InitOptions(ctypes.Structure):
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

    class _RequestParams(ctypes.Structure):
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

    class _OpenOneRecParams(ctypes.Structure):
        _fields_ = [
            ("enable_thinking", ctypes.c_bool),
            ("max_thinking_tokens", ctypes.c_uint32),
            ("num_beams", ctypes.c_uint32),
            ("max_sid_tokens", ctypes.c_uint32),
            ("stage1_repetition_penalty", ctypes.c_float),
            ("temperature", ctypes.c_float),
            ("top_p", ctypes.c_float),
            ("top_k", ctypes.c_int64),
            ("include_stop_in_output", ctypes.c_bool),
            ("thinking_stop", ctypes.c_char * 128),
            ("sid_begin_token", ctypes.c_char * 128),
        ]

    def _default_params(self, num_beams: int, max_thinking: int, max_sid: int):
        p = self._OpenOneRecParams()
        self.lib.xllm_rec_openonerec_request_params_default(ctypes.byref(p))
        p.max_thinking_tokens = max_thinking
        p.num_beams = num_beams
        p.max_sid_tokens = max_sid
        p.temperature = 0.0
        p.top_p = 1.0
        p.top_k = -1
        p.stage1_repetition_penalty = 1.0
        p.thinking_stop = THINKING_STOP.encode()
        p.sid_begin_token = SID_BEGIN.encode()
        return p

    def _get_tokenizer(self):
        if self.tokenizer is None:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path, trust_remote_code=True
            )
        return self.tokenizer

    def run_token_completions(
        self,
        token_ids: list[int],
        max_tokens: int,
        beam_width: int = 0,
    ) -> list[int]:
        from benchmarks.openonerec.ctypes_bindings import parse_response

        params = self._RequestParams()
        self.lib.xllm_rec_request_params_default(ctypes.byref(params))
        params.max_tokens = max_tokens
        params.temperature = 0.0
        params.top_p = 1.0
        params.top_k = -1
        params.repetition_penalty = 1.0
        params.beam_width = beam_width
        if beam_width > 0:
            params.num_return_sequences = beam_width
            params.logprobs = True
        arr = (ctypes.c_int32 * len(token_ids))(*token_ids)
        raw = self.lib.xllm_rec_token_completions(
            self.handler,
            self.model_id,
            arr,
            len(token_ids),
            600_000,
            ctypes.byref(params),
        )
        gen: list[int] = []
        try:
            parsed = parse_response(raw)
            for c in parsed["choices"]:
                gen.extend(c["token_ids"])
        finally:
            if raw:
                self.lib.xllm_rec_free_response(raw)
        return gen

    def run_openonerec(self, prompt: str, params) -> None:
        raw = self.lib.xllm_rec_openonerec_generate(
            self.handler,
            self.model_id,
            prompt.encode(),
            None,
            0,
            600_000,
            ctypes.byref(params),
        )
        if raw:
            self.lib.xllm_rec_free_response(raw)

    def close(self) -> None:
        if self.handler:
            self.lib.xllm_rec_destroy(self.handler)
            self.handler = None


def profile_xllm_stage(
    samples,
    model: str,
    lib_path: str,
    stage: str,
    num_beams: int,
    max_thinking: int,
    max_sid: int,
    gpu_mem: float,
    enable_cuda_graph: bool = True,
) -> dict:
    model_path = _resolve_model_path(model, "")
    runner = _XLLMRec(
        lib_path,
        model_path,
        "cuda:0",
        gpu_mem,
        enable_cuda_graph=enable_cuda_graph,
        max_thinking_tokens=max_thinking,
        max_sid_tokens=max_sid,
    )
    tok = runner._get_tokenizer()
    transition = THINKING_STOP + "\n" + SID_BEGIN
    trans_ids = tok.encode(transition, add_special_tokens=False)

    stage2_inputs: list[list[int]] = []
    if stage == "stage2":
        for sample in samples:
            prompt_ids = tok.encode(sample.prompt, add_special_tokens=False)
            s1 = runner.run_token_completions(
                prompt_ids, max_tokens=max_thinking, beam_width=0
            )
            stage2_inputs.append(prompt_ids + s1 + trans_ids)

    t0 = time.perf_counter()
    total_tokens = 0
    try:
        if stage == "stage1":
            for sample in samples:
                prompt_ids = tok.encode(sample.prompt, add_special_tokens=False)
                gen = runner.run_token_completions(
                    prompt_ids, max_tokens=max_thinking, beam_width=0
                )
                total_tokens += len(gen)
        elif stage == "stage2":
            for stage2_ids in stage2_inputs:
                gen = runner.run_token_completions(
                    stage2_ids, max_tokens=max_sid, beam_width=num_beams
                )
                total_tokens += len(gen)
        else:
            raise ValueError(stage)
    finally:
        runner.close()
    ms = (time.perf_counter() - t0) * 1000.0
    return {
        "framework": "xllm",
        "stage": stage,
        "num_samples": len(samples),
        "wall_ms": ms,
        "total_gen_tokens": total_tokens,
        "ms_per_token": ms / max(total_tokens, 1),
        "ms_per_sample": ms / max(len(samples), 1),
        "enable_cuda_graph": enable_cuda_graph,
        "note": "xLLM kernels captured via nsys wrapper",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-separated kernel profiling")
    parser.add_argument("--framework", choices=["vllm", "xllm", "both"], default="both")
    parser.add_argument("--stage", choices=["stage1", "stage2", "both"], default="both")
    parser.add_argument("--model", default="OpenOneRec/OneRec-1.7B")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--num-beams", type=int, default=16)
    parser.add_argument("--max-thinking-tokens", type=int, default=1000)
    parser.add_argument("--max-sid-tokens", type=int, default=3)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--lib-path", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--torch-profiler", action="store_true")
    parser.add_argument(
        "--enable-cuda-graph",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter = OpenOneRecDataAdapter(
        data_dir=args.data_dir,
        task="product",
        split="test",
        model=args.model,
        enable_thinking=True,
    )
    all_samples = adapter.load_samples(args.max_samples + args.warmup)
    warmup = all_samples[: args.warmup]
    samples = all_samples[args.warmup :]

    stages = ["stage1", "stage2"] if args.stage == "both" else [args.stage]
    frameworks = ["vllm", "xllm"] if args.framework == "both" else [args.framework]
    results: list[dict] = []

    for fw in frameworks:
        for stage in stages:
            label = f"{fw}_{stage}"
            print(f"\n[profile] === {label} samples={len(samples)} ===")
            if fw == "vllm":
                if warmup:
                    if stage == "stage1":
                        profile_vllm_stage1(
                            warmup, args.model, args.gpu_memory_utilization,
                            args.max_thinking_tokens, out_dir, False,
                        )
                    else:
                        profile_vllm_stage2(
                            warmup, args.model, args.gpu_memory_utilization,
                            args.num_beams, args.max_sid_tokens, out_dir, False,
                        )
                stage_out = out_dir / label
                stage_out.mkdir(parents=True, exist_ok=True)
                if stage == "stage1":
                    r = profile_vllm_stage1(
                        samples,
                        args.model,
                        args.gpu_memory_utilization,
                        args.max_thinking_tokens,
                        stage_out,
                        args.torch_profiler,
                    )
                else:
                    r = profile_vllm_stage2(
                        samples,
                        args.model,
                        args.gpu_memory_utilization,
                        args.num_beams,
                        args.max_sid_tokens,
                        stage_out,
                        args.torch_profiler,
                    )
            else:
                lib = str(_find_libxllm(args.lib_path))
                if warmup:
                    profile_xllm_stage(
                        warmup, args.model, lib, stage,
                        args.num_beams, args.max_thinking_tokens,
                        args.max_sid_tokens, args.gpu_memory_utilization,
                        args.enable_cuda_graph,
                    )
                r = profile_xllm_stage(
                    samples, args.model, lib, stage,
                    args.num_beams, args.max_thinking_tokens,
                    args.max_sid_tokens, args.gpu_memory_utilization,
                    args.enable_cuda_graph,
                )
            results.append(r)
            print(json.dumps(r, indent=2))

    summary_path = out_dir / "stage_profile_summary.json"
    summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[profile] summary: {summary_path}")


if __name__ == "__main__":
    main()
