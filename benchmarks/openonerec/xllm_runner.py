# SPDX-License-Identifier: Apache-2.0
"""xLLM OpenOneRec runner via libxllm C API."""

from __future__ import annotations

import ctypes
import os
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from benchmarks.openonerec.config import BenchmarkConfig
from benchmarks.openonerec.ctypes_bindings import parse_response
from benchmarks.openonerec.data_adapter import BenchmarkSample
from benchmarks.openonerec.model_utils import find_libxllm, resolve_model_path
from benchmarks.openonerec.profiling import ProfilingSink
from benchmarks.openonerec.sid_utils import get_unique_generations


@dataclass
class RunnerResult:
    sample_id: str
    generations: list[str] = field(default_factory=list)
    predicted_sids: list[str] = field(default_factory=list)
    ground_truth: str = ""
    logprobs: list[float] = field(default_factory=list)
    latency_ms: float = 0.0
    stage1_latency_ms: float = 0.0
    stage2_latency_ms: float = 0.0
    num_output_tokens: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


class XLLMOpenOneRecRunner:
    name = "xllm_openonerec"

    def __init__(self, config: BenchmarkConfig) -> None:
        self.config = config
        self._lib: Any = None
        self._handler = None
        self._model_id = ""
        self._profiling = ProfilingSink(config, self.name)

    def setup(self) -> None:
        lib_path = find_libxllm(self.config.lib_path)
        self._lib = ctypes.CDLL(str(lib_path))
        os.environ.setdefault("LD_LIBRARY_PATH", str(lib_path.parent))

        self._lib.xllm_rec_create.restype = ctypes.c_void_p
        self._lib.xllm_rec_destroy.argtypes = [ctypes.c_void_p]
        self._lib.xllm_rec_initialize.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_void_p,
        ]
        self._lib.xllm_rec_initialize.restype = ctypes.c_bool
        self._lib.xllm_rec_init_options_default.argtypes = [ctypes.c_void_p]
        self._lib.xllm_rec_openonerec_generate.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        self._lib.xllm_rec_openonerec_generate.restype = ctypes.c_void_p
        self._lib.xllm_rec_openonerec_request_params_default.argtypes = [
            ctypes.c_void_p
        ]
        self._lib.xllm_rec_openonerec_generate_async.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self._lib.xllm_rec_openonerec_generate_async.restype = ctypes.c_void_p
        self._lib.xllm_rec_openonerec_try_get.argtypes = [ctypes.c_void_p]
        self._lib.xllm_rec_openonerec_try_get.restype = ctypes.c_void_p
        self._lib.xllm_rec_openonerec_free_handle.argtypes = [ctypes.c_void_p]
        self._lib.xllm_rec_openonerec_cancel.argtypes = [ctypes.c_void_p]
        self._lib.xllm_rec_free_response.argtypes = [ctypes.c_void_p]

        handler = self._lib.xllm_rec_create()
        if not handler:
            raise RuntimeError("xllm_rec_create failed")

        init_opts = self._build_init_options()
        model_path = resolve_model_path(self.config.model, self.config.model_path)
        os.environ["XLLM_MAX_INFLIGHT"] = str(
            max(1, int(self.config.pipeline_max_inflight))
        )
        ok = self._lib.xllm_rec_initialize(
            handler,
            model_path.encode("utf-8"),
            self.config.devices.encode("utf-8"),
            ctypes.byref(init_opts),
        )
        if not ok:
            self._lib.xllm_rec_destroy(handler)
            raise RuntimeError(f"xllm_rec_initialize failed for model={model_path}")

        self._handler = handler
        self._model_id = Path(model_path).name or "default"

    def _build_init_options(self) -> ctypes.Structure:
        class XLLMInitOptions(ctypes.Structure):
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

        opts = XLLMInitOptions()
        self._lib.xllm_rec_init_options_default(ctypes.byref(opts))
        self._apply_rec_init_options(opts)
        return opts

    @staticmethod
    def _count_devices(devices: str) -> int:
        return len([d for d in devices.split(",") if d.strip()])

    @staticmethod
    def _pick_master_node_addr() -> bytes:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return f"127.0.0.1:{sock.getsockname()[1]}".encode("utf-8")

    def _apply_rec_init_options(self, opts: ctypes.Structure) -> None:
        """Tune REC init options for OpenOneRec two-stage (max_decode_rounds=0)."""
        ngpu = self._count_devices(self.config.devices)
        opts.master_node_addr = self._pick_master_node_addr()
        opts.max_decode_rounds = 0
        opts.beam_width = self.config.num_beams
        opts.block_size = 32
        opts.max_memory_utilization = self.config.gpu_memory_utilization
        opts.max_cache_size = 0
        worker_slots = max(1, int(self.config.rec_worker_max_concurrency))
        max_inflight = max(1, int(self.config.pipeline_max_inflight))
        opts.rec_worker_max_concurrency = worker_slots
        opts.enable_rec_fast_sampler = False
        opts.enable_block_copy_kernel = True
        opts.enable_topk_sorted = True
        seq_budget = min(
            self.config.num_beams * max_inflight,
            max(self.config.num_beams * 4, 64),
        )
        opts.max_seqs_per_batch = max(self.config.num_beams, seq_budget)
        opts.max_token_per_req = max(
            8192,
            self.config.max_thinking_tokens + self.config.max_sid_tokens + 4096,
        )
        opts.max_tokens_per_batch = max(
            32768, opts.max_token_per_req * opts.max_seqs_per_batch
        )
        opts.enable_chunked_prefill = bool(self.config.enable_chunked_prefill)
        opts.enable_prefix_cache = bool(self.config.enable_prefix_cache)
        opts.max_tokens_per_chunk_for_prefill = int(
            self.config.max_tokens_per_chunk_for_prefill
        )
        opts.enable_graph = bool(self.config.enable_cuda_graph)
        opts.enable_prefill_piecewise_graph = bool(self.config.enable_cuda_graph)
        opts.enable_graph_mode_decode_no_padding = bool(self.config.enable_cuda_graph)
        if ngpu > 1:
            opts.enable_graph = False
            opts.enable_prefill_piecewise_graph = False
            opts.enable_graph_mode_decode_no_padding = False

    def _build_openonerec_params(self) -> ctypes.Structure:
        class XLLMOpenOneRecRequestParams(ctypes.Structure):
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

        params = XLLMOpenOneRecRequestParams()
        self._lib.xllm_rec_openonerec_request_params_default(ctypes.byref(params))
        params.enable_thinking = self.config.enable_thinking
        params.max_thinking_tokens = self.config.max_thinking_tokens
        params.num_beams = self.config.num_beams
        params.max_sid_tokens = self.config.max_sid_tokens
        params.stage1_repetition_penalty = self.config.stage1_repetition_penalty
        params.temperature = self.config.temperature
        params.top_p = 1.0 if self.config.temperature == 0.0 else self.config.top_p
        params.top_k = -1 if self.config.temperature == 0.0 else self.config.top_k
        params.include_stop_in_output = False
        params.sid_begin_token = b"<|sid_begin|>"
        return params

    def run_batch(self, samples: list[BenchmarkSample]) -> list[RunnerResult]:
        if self.config.use_async_openonerec and self.config.pipeline_max_inflight > 1:
            return self._run_batch_async(samples)
        return [self.run_one(sample) for sample in samples]

    def _run_batch_async(self, samples: list[BenchmarkSample]) -> list[RunnerResult]:
        if self._handler is None:
            raise RuntimeError("runner not initialized")

        params = self._build_openonerec_params()
        inflight: dict[str, tuple[Any, BenchmarkSample, float]] = {}

        # Submit the whole macro-batch; SessionManager admission caps active parents.
        for sample in samples:
            start = time.perf_counter()
            handle = self._lib.xllm_rec_openonerec_generate_async(
                self._handler,
                self._model_id.encode("utf-8"),
                sample.prompt.encode("utf-8"),
                None,
                0,
                ctypes.byref(params),
                None,
                None,
            )
            if not handle:
                raise RuntimeError(
                    f"xllm_rec_openonerec_generate_async failed for {sample.sample_id}"
                )
            inflight[sample.sample_id] = (handle, sample, start)

        results_by_id: dict[str, RunnerResult] = {}
        while inflight:
            completed: list[str] = []
            for sample_id, (handle, sample, start) in list(inflight.items()):
                resp_ptr = self._lib.xllm_rec_openonerec_try_get(handle)
                if not resp_ptr:
                    continue
                latency_ms = (time.perf_counter() - start) * 1000.0
                try:
                    parsed = parse_response(resp_ptr)
                    generations = [c["text"] for c in parsed["choices"] if c["text"]]
                    predicted_sids = get_unique_generations(
                        generations, self.config.num_beams, None
                    )
                    timing = parsed["timing"]
                    usage = parsed["usage"]
                    results_by_id[sample.sample_id] = RunnerResult(
                            sample_id=sample.sample_id,
                            generations=generations,
                            predicted_sids=predicted_sids,
                            ground_truth=sample.ground_truth,
                            latency_ms=latency_ms,
                            stage1_latency_ms=float(timing["stage1_latency_ms"]),
                            stage2_latency_ms=float(timing["stage2_latency_ms"]),
                            num_output_tokens=int(usage.get("completion_tokens", 0)),
                        )
                finally:
                    self._lib.xllm_rec_free_response(resp_ptr)
                    self._lib.xllm_rec_openonerec_free_handle(handle)
                completed.append(sample_id)

            for sample_id in completed:
                inflight.pop(sample_id, None)

            if inflight and not completed:
                time.sleep(0.001)

        return [results_by_id[s.sample_id] for s in samples]

    def run_one(self, sample: BenchmarkSample) -> RunnerResult:
        if self._handler is None:
            raise RuntimeError("runner not initialized")

        params = self._build_openonerec_params()
        self._profiling.emit("xllm_openonerec_request_start", {"sample_id": sample.sample_id})
        start = time.perf_counter()
        resp_ptr = self._lib.xllm_rec_openonerec_generate(
            self._handler,
            self._model_id.encode("utf-8"),
            sample.prompt.encode("utf-8"),
            None,
            0,
            ctypes.c_uint32(self.config.timeout_ms),
            ctypes.byref(params),
        )
        latency_ms = (time.perf_counter() - start) * 1000.0
        if not resp_ptr:
            raise RuntimeError(
                f"xllm_rec_openonerec_generate returned null for {sample.sample_id}"
            )

        try:
            parsed = parse_response(resp_ptr)
            generations = [c["text"] for c in parsed["choices"] if c["text"]]
            predicted_sids = get_unique_generations(
                generations, self.config.num_beams, None
            )
            timing = parsed["timing"]
            usage = parsed["usage"]
            result = RunnerResult(
                sample_id=sample.sample_id,
                generations=generations,
                predicted_sids=predicted_sids,
                ground_truth=sample.ground_truth,
                latency_ms=latency_ms,
                stage1_latency_ms=float(timing["stage1_latency_ms"]),
                stage2_latency_ms=float(timing["stage2_latency_ms"]),
                num_output_tokens=int(usage.get("completion_tokens", 0)),
            )
        finally:
            self._lib.xllm_rec_free_response(resp_ptr)

        self._profiling.emit(
            "xllm_openonerec_request_done",
            {
                "sample_id": sample.sample_id,
                "latency_ms": latency_ms,
                "stage1_latency_ms": result.stage1_latency_ms,
                "stage2_latency_ms": result.stage2_latency_ms,
            },
        )
        return result

    def teardown(self) -> None:
        if self._handler is not None and self._lib is not None:
            self._lib.xllm_rec_destroy(self._handler)
            self._handler = None
        self._profiling.close()
