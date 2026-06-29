# SPDX-License-Identifier: Apache-2.0
"""ctypes bindings for libxllm OpenOneRec C API."""

from __future__ import annotations

import ctypes

META_LEN = 128
ERROR_LEN = 512


class XLLMLogProb(ctypes.Structure):
    _fields_ = [
        ("token_id", ctypes.c_uint32),
        ("logprob", ctypes.c_float),
    ]


class XLLMLogProbs(ctypes.Structure):
    _fields_ = [
        ("entries", ctypes.POINTER(XLLMLogProb)),
        ("entries_size", ctypes.c_size_t),
    ]


class XLLMChoice(ctypes.Structure):
    _fields_ = [
        ("index", ctypes.c_uint32),
        ("text", ctypes.c_char_p),
        ("message", ctypes.c_void_p),
        ("token_ids", ctypes.POINTER(ctypes.c_int32)),
        ("token_size", ctypes.c_size_t),
        ("logprobs", XLLMLogProbs),
        ("finish_reason", ctypes.c_char * META_LEN),
    ]


class XLLMChoices(ctypes.Structure):
    _fields_ = [
        ("entries", ctypes.POINTER(XLLMChoice)),
        ("entries_size", ctypes.c_size_t),
    ]


class XLLMUsage(ctypes.Structure):
    _fields_ = [
        ("prompt_tokens", ctypes.c_int32),
        ("completion_tokens", ctypes.c_int32),
        ("total_tokens", ctypes.c_int32),
        ("cached_tokens", ctypes.c_int32),
    ]


class XLLMRecOutput(ctypes.Structure):
    _fields_ = [
        ("index", ctypes.c_uint32),
        ("item_ids", ctypes.POINTER(ctypes.c_int64)),
        ("item_ids_size", ctypes.c_size_t),
        ("rec_token_logprobs", ctypes.POINTER(ctypes.c_float)),
        ("rec_token_logprobs_size", ctypes.c_size_t),
    ]


class XLLMRecOutputs(ctypes.Structure):
    _fields_ = [
        ("entries", ctypes.POINTER(XLLMRecOutput)),
        ("entries_size", ctypes.c_size_t),
    ]


class XLLMOpenOneRecTiming(ctypes.Structure):
    _fields_ = [
        ("stage1_latency_ms", ctypes.c_double),
        ("stage2_latency_ms", ctypes.c_double),
    ]


class XLLMResponse(ctypes.Structure):
    _fields_ = [
        ("status_code", ctypes.c_int),
        ("error_info", ctypes.c_char * ERROR_LEN),
        ("id", ctypes.c_char * META_LEN),
        ("object", ctypes.c_char * META_LEN),
        ("created", ctypes.c_int64),
        ("model", ctypes.c_char * META_LEN),
        ("choices", XLLMChoices),
        ("usage", XLLMUsage),
        ("rec_outputs", XLLMRecOutputs),
        ("has_openonerec_timing", ctypes.c_bool),
        ("openonerec_timing", XLLMOpenOneRecTiming),
    ]


def parse_response(resp_ptr: int) -> dict:
    resp = ctypes.cast(resp_ptr, ctypes.POINTER(XLLMResponse)).contents
    if resp.status_code != 0:
        raise RuntimeError(resp.error_info.decode("utf-8", errors="ignore"))

    choices: list[dict] = []
    for i in range(resp.choices.entries_size):
        choice = resp.choices.entries[i]
        text = ""
        if choice.text:
            text = choice.text.decode("utf-8", errors="ignore")
        token_ids: list[int] = []
        if choice.token_ids and choice.token_size > 0:
            token_ids = [choice.token_ids[j] for j in range(choice.token_size)]
        logprobs: list[dict] = []
        if choice.logprobs.entries and choice.logprobs.entries_size > 0:
            for j in range(choice.logprobs.entries_size):
                entry = choice.logprobs.entries[j]
                logprobs.append(
                    {
                        "token_id": int(entry.token_id),
                        "logprob": float(entry.logprob),
                    }
                )
        choices.append(
            {
                "text": text,
                "token_ids": token_ids,
                "index": choice.index,
                "logprobs": logprobs,
            }
        )

    timing = (
        {
            "stage1_latency_ms": resp.openonerec_timing.stage1_latency_ms,
            "stage2_latency_ms": resp.openonerec_timing.stage2_latency_ms,
        }
        if resp.has_openonerec_timing
        else {"stage1_latency_ms": 0.0, "stage2_latency_ms": 0.0}
    )

    usage = {
        "prompt_tokens": resp.usage.prompt_tokens,
        "completion_tokens": resp.usage.completion_tokens,
        "total_tokens": resp.usage.total_tokens,
    }
    return {"choices": choices, "timing": timing, "usage": usage}
