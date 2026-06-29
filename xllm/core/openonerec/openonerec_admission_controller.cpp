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

#include "openonerec_admission_controller.h"

#include <algorithm>
#include <cmath>

namespace xllm {

OpenOneRecAdmissionController::OpenOneRecAdmissionController(
    OpenOneRecAdmissionConfig config)
    : config_(std::move(config)) {}

void OpenOneRecAdmissionController::update_config(
    OpenOneRecAdmissionConfig config) {
  config_ = std::move(config);
}

OpenOneRecAdmissionDecision
OpenOneRecAdmissionController::compute_stage1_admit_quota(
    const OpenOneRecAdmissionSignals& signals) const {
  OpenOneRecAdmissionDecision decision;
  if (!config_.enabled) {
    decision.stage1_admit_quota =
        std::max(0, config_.max_inflight - signals.stage1_pending);
    return decision;
  }

  const int32_t capacity =
      std::max(0, config_.max_inflight - signals.stage1_pending);
  decision.stage1_admit_quota = std::min(capacity, config_.max_admit_per_tick);

  if (config_.kv_cache_memory_bytes > 0 &&
      config_.stage1_bytes_per_token > 0.0f &&
      config_.stage2_bytes_per_token > 0.0f) {
    const double budget = static_cast<double>(config_.kv_cache_memory_bytes) *
                          static_cast<double>(config_.kv_share_factor);
    const double soft_gate = budget * config_.soft_ratio;
    const double hard_gate = budget * config_.hard_ratio;
    const double estimated =
        static_cast<double>(signals.pending_stage2_prefix_tokens_sum) *
            config_.stage1_bytes_per_token +
        static_cast<double>(signals.active_beam_suffix_tokens_sum) *
            config_.stage2_bytes_per_token;

    if (estimated >= hard_gate) {
      decision.hard_gate = true;
      decision.stage1_admit_quota = 0;
      return decision;
    }
    if (estimated >= soft_gate) {
      decision.stage1_admit_quota =
          std::min(decision.stage1_admit_quota, config_.low_quota_cap);
    }
  }

  if (signals.gpu_cache_usage >= config_.hard_ratio) {
    decision.hard_gate = true;
    decision.stage1_admit_quota = 0;
  } else if (signals.gpu_cache_usage >= config_.soft_ratio) {
    decision.stage1_admit_quota =
        std::min(decision.stage1_admit_quota, config_.low_quota_cap);
  } else if (signals.gpu_cache_usage <= config_.recover_ratio) {
    decision.stage1_admit_quota = capacity;
  }

  decision.stage1_admit_quota =
      std::max(0, std::min(decision.stage1_admit_quota, capacity));
  return decision;
}

bool OpenOneRecAdmissionController::can_submit_stage1(
    const OpenOneRecAdmissionSignals& signals,
    int32_t active_parents) const {
  (void)signals;
  return active_parents < config_.max_inflight;
}

}  // namespace xllm
