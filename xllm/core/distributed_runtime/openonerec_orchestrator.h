/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "core/framework/request/request_output.h"

namespace xllm {

class RecMaster;

struct OpenOneRecRequestConfig {
  bool enable_thinking = true;
  int32_t max_thinking_tokens = 1000;
  int32_t num_beams = 16;
  int32_t max_sid_tokens = 3;
  float temperature = 0.0f;
  float top_p = 0.95f;
  int32_t top_k = 50;
  float stage1_repetition_penalty = 1.0f;
  std::string thinking_stop = "";
  std::string sid_begin_token = "<|sid_begin|>";
  bool include_stop_in_output = false;
};

struct OpenOneRecRunResult {
  RequestOutput output;
  double stage1_latency_ms = 0.0;
  double stage2_latency_ms = 0.0;
  std::string stage1_text;
  std::vector<int32_t> stage1_token_ids;
};

OpenOneRecRunResult run_openonerec_inference(
    RecMaster& master,
    std::string prompt,
    std::optional<std::vector<int>> prompt_tokens,
    const OpenOneRecRequestConfig& config);

using OpenOneRecCallback = std::function<void(OpenOneRecRunResult)>;

std::string submit_openonerec_inference(
    RecMaster& master,
    std::string prompt,
    std::optional<std::vector<int>> prompt_tokens,
    const OpenOneRecRequestConfig& config,
    OpenOneRecCallback callback);

bool cancel_openonerec_session(RecMaster& master,
                               const std::string& session_id);

}  // namespace xllm
