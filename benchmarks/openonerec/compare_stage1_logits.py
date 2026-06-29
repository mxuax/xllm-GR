#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Step-by-step Stage1 logits comparison: HF vs vLLM vs xLLM."""

from __future__ import annotations

import argparse
import ctypes
import gc
import os
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.openonerec.ctypes_bindings import parse_response
from benchmarks.openonerec.data_adapter import OpenOneRecDataAdapter
from benchmarks.openonerec.xllm_runner import _find_libxllm, _resolve_model_path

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


def _format_topk(
    tokenizer,
    top_ids: list[int],
    top_logits: list[float],
    greedy_id: int,
) -> str:
    lines = []
    for tid, logit in zip(top_ids, top_logits):
        mark = "*" if tid == greedy_id else " "
        tok = tokenizer.decode([tid])
        lines.append(f"  {mark} id={tid:6d} logit={logit:8.3f} tok={tok!r}")
    return "\n".join(lines)


def hf_next_logits(
    model,
    token_ids: list[int],
    topk: int,
) -> tuple[int, list[int], list[float]]:
    with torch.no_grad():
        logits = model(torch.tensor([token_ids], device=model.device)).logits[0, -1]
        top = torch.topk(logits, topk)
        greedy = int(logits.argmax().item())
        return (
            greedy,
            [int(i.item()) for i in top.indices],
            [float(v.item()) for v in top.values],
        )


def vllm_next_token(
    llm: Any,
    tokenizer,
    token_ids: list[int],
    topk: int,
) -> tuple[int, list[int], list[float]]:
    from vllm import SamplingParams

    sp = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        repetition_penalty=1.0,
        max_tokens=1,
        logprobs=topk,
    )
    out = llm.generate(
        [{"prompt_token_ids": token_ids}],
        sp,
        use_tqdm=False,
    )[0]
    seq = out.outputs[0]
    greedy = int(seq.token_ids[0])
    top_ids: list[int] = []
    top_lps: list[float] = []
    if seq.logprobs and seq.logprobs[0]:
        ranked = sorted(
            seq.logprobs[0].items(),
            key=lambda kv: kv[1].logprob,
            reverse=True,
        )[:topk]
        for tid, lp in ranked:
            top_ids.append(int(tid))
            top_lps.append(float(lp.logprob))
    return greedy, top_ids, top_lps


class XLLMRunner:
    def __init__(self, model_path: str, model_id: str, devices: str, lib_path: str) -> None:
        self.model_id = model_id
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

        self.handler = self.lib.xllm_rec_create()
        opts = InitOptions()
        self.lib.xllm_rec_init_options_default(ctypes.byref(opts))
        opts.max_decode_rounds = 0
        opts.block_size = 32
        opts.max_cache_size = 0
        opts.max_memory_utilization = 0.5
        opts.max_token_per_req = 8192
        opts.rec_worker_max_concurrency = 1
        opts.enable_graph = False
        opts.enable_rec_fast_sampler = False
        if not self.lib.xllm_rec_initialize(
            self.handler,
            model_path.encode(),
            devices.encode(),
            ctypes.byref(opts),
        ):
            raise RuntimeError("xllm_rec_initialize failed")

    def next_token(
        self,
        token_ids: list[int],
        topk: int,
    ) -> tuple[int, list[int], list[float]]:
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
                key=lambda e: e["logprob"],
                reverse=True,
            )[:topk]
            top_ids = [int(e["token_id"]) for e in ranked]
            top_lps = [float(e["logprob"]) for e in ranked]
            return greedy, top_ids, top_lps
        finally:
            self.lib.xllm_rec_free_response(raw)

    def close(self) -> None:
        if self.handler:
            self.lib.xllm_rec_destroy(self.handler)
            self.handler = None


def greedy_trace(
    name: str,
    tokenizer,
    prompt_ids: list[int],
    next_fn,
    max_steps: int,
    topk: int,
) -> list[int]:
    ids = list(prompt_ids)
    generated: list[int] = []
    print(f"\n=== {name} greedy trace (prefix tokens={len(prompt_ids)}) ===")
    for step in range(max_steps):
        greedy, top_ids, top_lps = next_fn(ids, topk)
        print(f"\n-- step {step} (ctx_len={len(ids)}) greedy={greedy} {tokenizer.decode([greedy])!r}")
        if top_ids:
            print(_format_topk(tokenizer, top_ids, top_lps, greedy))
        ids.append(greedy)
        generated.append(greedy)
        decoded = tokenizer.decode(generated)
        if THINKING_STOP in decoded:
            print(f"[{name}] hit stop at step {step}")
            break
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage1 step logits: HF/vLLM/xLLM")
    parser.add_argument("--sample-id", type=str, default="2")
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--model", type=str, default="OpenOneRec/OneRec-1.7B")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--lib-path", type=str, default="")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--skip-vllm", action="store_true")
    parser.add_argument("--skip-xllm", action="store_true")
    parser.add_argument("--skip-hf", action="store_true")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    adapter = OpenOneRecDataAdapter(
        data_dir=args.data_dir,
        task="product",
        split="test",
        model=args.model,
        enable_thinking=True,
    )
    sample = None
    for s in adapter.load_samples(max_samples=1000):
        if s.sample_id == args.sample_id:
            sample = s
            break
    if sample is None:
        raise SystemExit(f"sample_id={args.sample_id} not found")

    prompt_ids = adapter.tokenizer.encode(sample.prompt, add_special_tokens=False)
    vllm_prompt_ids = adapter.tokenizer.encode(sample.prompt, add_special_tokens=True)
    print(f"sample_id={sample.sample_id}")
    print(f"prompt chars={len(sample.prompt)}")
    print(f"xLLM/HF token ids (add_special_tokens=False): {len(prompt_ids)}")
    print(f"vLLM token ids (add_special_tokens=True): {len(vllm_prompt_ids)}")
    if prompt_ids != vllm_prompt_ids:
        print("WARNING: prompt tokenization differs between add_special_tokens True/False")
        for i, (a, b) in enumerate(zip(prompt_ids, vllm_prompt_ids)):
            if a != b:
                print(f"  first diff at {i}: false={a} true={b}")
                break
        else:
            print(f"  length diff: false={len(prompt_ids)} true={len(vllm_prompt_ids)}")

    hf_model = None
    hf_gen: list[int] = []
    if not args.skip_hf:
        from transformers import AutoModelForCausalLM

        hf_model = (
            AutoModelForCausalLM.from_pretrained(
                args.model,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
            )
            .cuda()
            .eval()
        )
        hf_gen = greedy_trace(
            "HF",
            adapter.tokenizer,
            prompt_ids,
            lambda ids, k: hf_next_logits(hf_model, ids, k),
            args.max_steps,
            args.topk,
        )
        del hf_model
        gc.collect()
        torch.cuda.empty_cache()

    vllm_gen: list[int] = []
    if not args.skip_vllm:
        from vllm import LLM, SamplingParams

        llm = LLM(
            model=args.model,
            trust_remote_code=True,
            max_model_len=4096,
            gpu_memory_utilization=0.5,
            enable_chunked_prefill=True,
            enable_prefix_caching=False,
            max_logprobs=max(20, args.topk),
        )
        vllm_gen = greedy_trace(
            "vLLM (prompt_token_ids, add_special_tokens=False)",
            adapter.tokenizer,
            prompt_ids,
            lambda ids, k: vllm_next_token(llm, adapter.tokenizer, ids, k),
            args.max_steps,
            args.topk,
        )
        if prompt_ids != vllm_prompt_ids:
            greedy_trace(
                "vLLM (prompt_token_ids, add_special_tokens=True)",
                adapter.tokenizer,
                vllm_prompt_ids,
                lambda ids, k: vllm_next_token(llm, adapter.tokenizer, ids, k),
                args.max_steps,
                args.topk,
            )
        del llm
        gc.collect()
        torch.cuda.empty_cache()

    xllm_gen: list[int] = []
    if not args.skip_xllm:
        lib_path = _find_libxllm(args.lib_path)
        model_path = _resolve_model_path(args.model, "")
        model_id = Path(model_path).name
        runner = XLLMRunner(model_path, model_id, "cuda:0", str(lib_path))
        try:
            xllm_gen = greedy_trace(
                "xLLM (token_completions, llm backend)",
                adapter.tokenizer,
                prompt_ids,
                runner.next_token,
                args.max_steps,
                args.topk,
            )
        finally:
            runner.close()
        gc.collect()
        torch.cuda.empty_cache()

    print("\n=== Summary ===")
    if hf_gen:
        print(f"HF  first diverge check: generated {len(hf_gen)} tokens")
    if vllm_gen:
        print(f"vLLM generated {len(vllm_gen)} tokens, prefix={vllm_gen[:10]}")
    if xllm_gen:
        print(f"xLLM generated {len(xllm_gen)} tokens, prefix={xllm_gen[:10]}")
    if vllm_gen and xllm_gen:
        n = min(len(vllm_gen), len(xllm_gen))
        fork = n
        for i in range(n):
            if vllm_gen[i] != xllm_gen[i]:
                fork = i
                break
        print(f"vLLM vs xLLM first token mismatch at generated index {fork}")
        if fork < n:
            print(
                f"  vLLM={vllm_gen[fork]} {adapter.tokenizer.decode([vllm_gen[fork]])!r} "
                f"xLLM={xllm_gen[fork]} {adapter.tokenizer.decode([xllm_gen[fork]])!r}"
            )


if __name__ == "__main__":
    main()
