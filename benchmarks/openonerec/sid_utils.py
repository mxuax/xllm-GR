# SPDX-License-Identifier: Apache-2.0
"""SID extraction helpers aligned with vllm-gr-v2."""

from __future__ import annotations

SID_BEGIN = "<|sid_begin|>"
SID_END = "<|sid_end|>"
THINK_END = "</think>"


def extract_id_from_generation(generation: str) -> str:
    text = generation.strip()
    if THINK_END in text:
        text = text.split(THINK_END)[-1].strip()
    if SID_BEGIN in text:
        for part in text.split(SID_BEGIN):
            if SID_END in part:
                sid = part.split(SID_END)[0].strip()
                if sid:
                    return sid
            elif part.strip():
                return part.strip()
    return text


def get_unique_generations(
    generations: list[str],
    max_count: int,
    logprobs: list[float] | None = None,
) -> list[str]:
    if logprobs is not None and len(logprobs) == len(generations):
        pairs = sorted(zip(generations, logprobs), key=lambda x: x[1], reverse=True)
        ordered = [g for g, _ in pairs]
    else:
        ordered = generations

    out: list[str] = []
    seen: set[str] = set()
    for gen in ordered:
        if not gen or not gen.strip():
            continue
        sid = extract_id_from_generation(gen)
        if not sid or sid in seen:
            continue
        seen.add(sid)
        out.append(sid)
        if len(out) >= max_count:
            break
    return out
