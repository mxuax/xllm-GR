# SPDX-License-Identifier: Apache-2.0
"""Model / lib path helpers for OpenOneRec benchmarks."""

from __future__ import annotations

from pathlib import Path


def find_libxllm(explicit: str) -> Path:
    if explicit:
        path = Path(explicit)
        if path.exists():
            return path
        raise FileNotFoundError(f"libxllm not found: {explicit}")

    root = Path(__file__).resolve().parents[2]
    candidates = []
    candidates.extend(sorted(root.glob("build/lib.*/xllm/libxllm.so")))
    candidates.extend(
        [
            root / "build" / "xllm" / "core" / "server" / "libxllm.so",
            root / "build" / "libxllm.so",
            root / "build" / "xllm" / "libxllm.so",
            Path("/usr/local/lib/libxllm.so"),
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "libxllm.so not found. Build xLLM with `python setup.py build` first."
    )


def resolve_model_path(model: str, explicit_path: str = "") -> str:
    candidate = explicit_path or model
    path = Path(candidate)
    if path.is_dir() and (path / "config.json").exists():
        return str(path.resolve())

    if "/" not in candidate:
        raise FileNotFoundError(
            f"Model path does not exist: {candidate}. "
            "Pass a local directory or a HuggingFace repo id like OpenOneRec/OneRec-1.7B."
        )

    from huggingface_hub import snapshot_download

    return snapshot_download(candidate)
