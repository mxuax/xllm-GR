# SPDX-License-Identifier: Apache-2.0
"""JSONL profiling sink for xLLM OpenOneRec benchmarks."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from benchmarks.openonerec.config import BenchmarkConfig


class ProfilingSink:
    def __init__(self, config: BenchmarkConfig, runner_name: str) -> None:
        self.runner_name = runner_name
        self.level = config.profiling_level
        self.enabled = config.enable_profiling
        self._fh = None
        if self.enabled:
            out_dir = Path(config.profiling_output or Path(config.output).parent / "profiling")
            out_dir.mkdir(parents=True, exist_ok=True)
            self._fh = open(out_dir / f"{runner_name}_profiling.jsonl", "w", encoding="utf-8")

    def emit(self, event: str, payload: dict[str, Any]) -> None:
        if not self.enabled or self._fh is None:
            return
        record = {
            "ts": time.time(),
            "event": event,
            "runner": self.runner_name,
            "payload": payload,
        }
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
