#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run xLLM OpenOneRec benchmark."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.openonerec.config import BenchmarkConfig
from benchmarks.openonerec.data_adapter import OpenOneRecDataAdapter
from benchmarks.openonerec.metrics import AccuracyCollector, PerfCollector
from benchmarks.openonerec.predictions import dump_predictions
from benchmarks.openonerec.reporter import BenchmarkReporter
from benchmarks.openonerec.xllm_runner import XLLMOpenOneRecRunner

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> tuple[BenchmarkConfig, argparse.Namespace]:
    parser = argparse.ArgumentParser(description="xLLM OpenOneRec benchmark")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--task", type=str, default="product")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--devices", type=str, default="cuda:0")
    parser.add_argument("--num-beams", type=int, default=16)
    parser.add_argument("--max-sid-tokens", type=int, default=3)
    parser.add_argument("--max-thinking-tokens", type=int, default=1000)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--stage1-repetition-penalty", type=float, default=1.0)
    parser.add_argument("--max-samples", type=int, default=256)
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=-1,
        help="Shuffle all rows with this seed before slicing (>=0 enables)",
    )
    parser.add_argument(
        "--sample-offset",
        type=int,
        default=0,
        help="Start index after shuffle for eval slice",
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Client macro-batch: samples per run_batch call (aligned with vLLM batch_size)",
    )
    parser.add_argument(
        "--pipeline-max-inflight",
        type=int,
        default=16,
        help="Max concurrent OpenOneRec parent sessions in engine pipeline (SessionManager admission)",
    )
    parser.add_argument(
        "--openonerec-max-inflight",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--rec-worker-max-concurrency",
        type=int,
        default=1,
        help="RecWorker GPU execution pipelines (parallel forward streams on device)",
    )
    parser.add_argument(
        "--disable-async-openonerec",
        action="store_true",
        help="Use sync xllm_rec_openonerec_generate per sample",
    )
    parser.add_argument("--lib-path", type=str, default="")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument(
        "--enable-cuda-graph",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--enable-chunked-prefill",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--enable-prefix-cache",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--max-tokens-per-chunk-for-prefill", type=int, default=1024)
    parser.add_argument("--timeout-ms", type=int, default=300_000)
    parser.add_argument("--enable-profiling", action="store_true")
    parser.add_argument("--profiling-level", type=str, default="lite", choices=["lite", "full"])
    parser.add_argument("--profiling-output", type=str, default="")
    parser.add_argument("--output", type=str, default="results/xllm_onerec_report.json")
    parser.add_argument("--dump-predictions", action="store_true")
    parser.add_argument("--predictions-dir", type=str, default="")
    parser.add_argument("--prediction-topk", type=int, default=16)
    args = parser.parse_args()
    pipeline_inflight = int(args.pipeline_max_inflight)
    if args.openonerec_max_inflight is not None:
        pipeline_inflight = int(args.openonerec_max_inflight)
    if args.concurrency is not None and args.batch_size == 32:
        # Legacy: concurrency>1 meant "full eval in one run_batch".
        if int(args.concurrency) > 1:
            pipeline_inflight = max(pipeline_inflight, 8)
    config = BenchmarkConfig(
        model=args.model,
        model_path=args.model_path,
        data_dir=args.data_dir,
        task=args.task,
        split=args.split,
        devices=args.devices,
        num_beams=args.num_beams,
        max_sid_tokens=args.max_sid_tokens,
        max_thinking_tokens=args.max_thinking_tokens,
        enable_thinking=args.enable_thinking,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        stage1_repetition_penalty=args.stage1_repetition_penalty,
        max_samples=args.max_samples,
        sample_seed=args.sample_seed,
        sample_offset=args.sample_offset,
        seed=args.sample_seed if args.sample_seed >= 0 else 42,
        warmup=args.warmup,
        batch_size=args.batch_size,
        rec_worker_max_concurrency=args.rec_worker_max_concurrency,
        pipeline_max_inflight=pipeline_inflight,
        use_async_openonerec=not args.disable_async_openonerec,
        lib_path=args.lib_path,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_cuda_graph=args.enable_cuda_graph,
        enable_chunked_prefill=args.enable_chunked_prefill,
        enable_prefix_cache=args.enable_prefix_cache,
        max_tokens_per_chunk_for_prefill=args.max_tokens_per_chunk_for_prefill,
        timeout_ms=args.timeout_ms,
        enable_profiling=args.enable_profiling,
        profiling_level=args.profiling_level,
        profiling_output=args.profiling_output,
        output=args.output,
    )
    return config, args


def main() -> None:
    config, args = parse_args()
    adapter = OpenOneRecDataAdapter(
        data_dir=config.data_dir,
        task=config.task,
        split=config.split,
        model=config.model,
        enable_thinking=config.enable_thinking,
    )
    all_samples = adapter.load_samples()
    if args.sample_seed >= 0:
        import random

        rng = random.Random(args.sample_seed)
        pool = list(all_samples)
        rng.shuffle(pool)
        start = args.sample_offset
        need = config.warmup + config.max_samples
        samples = pool[start : start + need]
        logger.info(
            "Random sample slice seed=%d offset=%d picked=%d",
            args.sample_seed,
            args.sample_offset,
            len(samples),
        )
    else:
        samples = all_samples[: config.warmup + config.max_samples]
    warmup_samples = samples[: config.warmup]
    eval_samples = samples[config.warmup : config.warmup + config.max_samples]

    runner = XLLMOpenOneRecRunner(config)
    runner.setup()
    try:
        if warmup_samples:
            logger.info("Running warmup on %d samples", len(warmup_samples))
            runner.run_batch(warmup_samples)

        perf_collector = PerfCollector()
        perf_collector.start()
        results = []
        bs = max(1, config.batch_size)
        for start in range(0, len(eval_samples), bs):
            batch = eval_samples[start : start + bs]
            results.extend(runner.run_batch(batch))
        perf_collector.stop()
    finally:
        runner.teardown()

    accuracy = AccuracyCollector(k_values=[1, config.num_beams]).compute(results)
    perf = perf_collector.compute(results)

    reporter = BenchmarkReporter(config)
    reporter.add_accuracy(runner.name, accuracy)
    reporter.add_perf(runner.name, perf)
    reporter.save(config.output)
    logger.info("Wrote benchmark report to %s", config.output)
    if args.dump_predictions:
        pred_dir = args.predictions_dir or str(Path(config.output).parent / "predictions")
        tag = "graph_on" if config.enable_cuda_graph else "graph_off"
        dump_path = dump_predictions(
            f"xllm_openonerec_{tag}",
            results,
            pred_dir,
            topk=args.prediction_topk,
        )
        logger.info("Wrote predictions to %s", dump_path)


if __name__ == "__main__":
    main()
