# SPDX-License-Identifier: Apache-2.0
"""Shared Stage1 text extraction helpers."""

from __future__ import annotations

THINKING_OPEN = chr(60) + "redacted_thinking" + chr(62)
THINKING_CLOSE = chr(60) + "/" + "redacted_thinking" + chr(62)


def extract_stage1_text(generation: str) -> str:
    """Return Stage1 thinking body (without open/close tags)."""
    if THINKING_OPEN not in generation:
        return ""
    body = generation.split(THINKING_OPEN, 1)[1]
    if THINKING_CLOSE in body:
        body = body.split(THINKING_CLOSE, 1)[0]
    return body


def extract_stage1_block(generation: str) -> str:
    """Return Stage1 block including tags but excluding Stage2 suffix."""
    if THINKING_OPEN not in generation:
        return ""
    prefix = generation.split(THINKING_OPEN, 1)[0] + THINKING_OPEN
    rest = generation.split(THINKING_OPEN, 1)[1]
    if THINKING_CLOSE in rest:
        return prefix + rest.split(THINKING_CLOSE, 1)[0] + THINKING_CLOSE
    return prefix + rest
