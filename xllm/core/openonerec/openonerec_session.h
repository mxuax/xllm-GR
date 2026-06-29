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

#include <absl/time/clock.h>
#include <absl/time/time.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "core/distributed_runtime/openonerec_orchestrator.h"
#include "core/framework/request/request_output.h"

namespace xllm {

class Request;

enum class OpenOneRecSessionStage {
  kPending = 0,
  kStage1Running,
  kStage1DoneWaitingStage2,
  kStage2Submitting,
  kStage2Running,
  kFinished,
  kFailed,
  kCancelled,
};

struct OpenOneRecSession {
  std::string session_id;
  std::string prompt;
  std::optional<std::vector<int>> prompt_tokens;
  OpenOneRecRequestConfig config;

  OpenOneRecSessionStage stage = OpenOneRecSessionStage::kPending;
  std::atomic<bool> cancelled{false};

  double stage1_latency_ms = 0.0;
  double stage2_latency_ms = 0.0;
  std::string stage1_text;
  std::vector<int32_t> stage1_token_ids;
  std::vector<int32_t> stage2_prompt_ids;

  std::weak_ptr<Request> stage1_request;
  std::weak_ptr<Request> stage2_request;

  absl::Time stage1_start;
  absl::Time stage2_start;

  using UserCallback = std::function<void(OpenOneRecRunResult)>;
  UserCallback user_callback;
};

}  // namespace xllm
