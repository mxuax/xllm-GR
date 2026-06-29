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

namespace xllm {

struct OpenOneRecAdmissionSignals {
  int32_t stage1_queue = 0;
  int32_t stage1_pending = 0;
  int32_t stage2_active_parents = 0;
  int32_t stage1_done_waiting_stage2 = 0;
  int64_t pending_stage2_prefix_tokens_sum = 0;
  int64_t active_beam_suffix_tokens_sum = 0;
  float gpu_cache_usage = 0.0f;
  int64_t free_blocks = 0;
};

struct OpenOneRecAdmissionDecision {
  int32_t stage1_admit_quota = 0;
  bool hard_gate = false;
};

struct OpenOneRecAdmissionConfig {
  bool enabled = true;
  int32_t max_inflight = 16;
  float kv_share_factor = 0.85f;
  float soft_ratio = 0.95f;
  float hard_ratio = 0.98f;
  float recover_ratio = 0.92f;
  int32_t max_admit_per_tick = 16;
  int32_t low_quota_cap = 1;
  float stage1_bytes_per_token = 0.0f;
  float stage2_bytes_per_token = 0.0f;
  int64_t kv_cache_memory_bytes = 0;
};

class OpenOneRecAdmissionController {
 public:
  explicit OpenOneRecAdmissionController(OpenOneRecAdmissionConfig config);

  void update_config(OpenOneRecAdmissionConfig config);

  OpenOneRecAdmissionDecision compute_stage1_admit_quota(
      const OpenOneRecAdmissionSignals& signals) const;

  bool can_submit_stage1(const OpenOneRecAdmissionSignals& signals,
                         int32_t active_parents) const;

 private:
  OpenOneRecAdmissionConfig config_;
};

}  // namespace xllm
