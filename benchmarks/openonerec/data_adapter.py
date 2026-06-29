# SPDX-License-Identifier: Apache-2.0
"""RecIF data adapter for OpenOneRec benchmarks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from transformers import AutoTokenizer


@dataclass
class BenchmarkSample:
    sample_id: str
    prompt: str
    ground_truth: str
    metadata: dict[str, Any]


class OpenOneRecDataAdapter:
    def __init__(
        self,
        data_dir: str,
        task: str,
        split: str,
        model: str,
        enable_thinking: bool = True,
        trust_remote_code: bool = True,
    ) -> None:
        self.data_dir = self._resolve_data_dir(Path(data_dir), task, split)
        self.task = task
        self.split = split
        self.enable_thinking = enable_thinking
        from benchmarks.openonerec.model_utils import resolve_model_path

        model_path = resolve_model_path(model, model)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=trust_remote_code
        )
        self._load_custom_template_if_found()

    @staticmethod
    def _resolve_data_dir(data_dir: Path, task: str, split: str) -> Path:
        candidates = [data_dir]
        if (data_dir / "benchmark_data").is_dir():
            candidates.insert(0, data_dir / "benchmark_data")
        for candidate in candidates:
            parquet_path = candidate / task / f"{task}_{split}.parquet"
            if parquet_path.exists():
                return candidate
        return data_dir

    def _normalize_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for msg in messages:
            if isinstance(msg, str):
                msg = json.loads(msg)
            content = msg.get("content")
            if isinstance(content, list):
                text_parts = [
                    item.get("text", "")
                    for item in content
                    if isinstance(item, dict) and item.get("type") == "text"
                ]
                out.append({"role": msg.get("role", ""), "content": "".join(text_parts)})
            else:
                out.append({"role": msg.get("role", ""), "content": str(content)})
        return out

    def _load_custom_template_if_found(self) -> None:
        root = Path(__file__).resolve().parents[2]
        candidates = [
            root / "benchmarks" / "templates" / "qwen3_soft_switch.jinja2",
            root.parent
            / "OpenOneRec"
            / "benchmarks"
            / "benchmark"
            / "tasks"
            / "v1_0"
            / "qwen3_soft_switch.jinja2",
        ]
        for path in candidates:
            if path.exists():
                self.tokenizer.chat_template = path.read_text(encoding="utf-8")
                return

    def load_samples(self, max_samples: int | None = None) -> list[BenchmarkSample]:
        parquet_path = self.data_dir / self.task / f"{self.task}_{self.split}.parquet"
        if not parquet_path.exists():
            raise FileNotFoundError(f"Missing benchmark data: {parquet_path}")

        df = pd.read_parquet(parquet_path)
        samples: list[BenchmarkSample] = []
        for idx, row in df.iterrows():
            messages = row["messages"]
            if isinstance(messages, str):
                messages = json.loads(messages)
            metadata = row.get("metadata", {})
            if isinstance(metadata, str):
                metadata = json.loads(metadata)
            answer = metadata.get("answer", "")
            prompt = self.tokenizer.apply_chat_template(
                self._normalize_messages(messages),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
            samples.append(
                BenchmarkSample(
                    sample_id=str(idx),
                    prompt=prompt,
                    ground_truth=str(answer),
                    metadata=metadata if isinstance(metadata, dict) else {},
                )
            )
            if max_samples is not None and len(samples) >= max_samples:
                break
        return samples
