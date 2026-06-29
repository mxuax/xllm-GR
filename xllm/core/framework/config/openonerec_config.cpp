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

#include "core/framework/config/openonerec_config.h"

#include "core/common/global_flags.h"
#include "core/framework/config/config_utils.h"

DEFINE_bool(enable_openonerec_two_stage,
            true,
            "Enable OpenOneRec two-stage inference (CoT + SID beam). "
            "Forces max_decode_rounds=0 at init.");

DEFINE_int32(openonerec_max_thinking_tokens,
             1000,
             "Maximum thinking tokens for OpenOneRec stage-1.");

DEFINE_string(openonerec_thinking_stop,
              "",
              "Stop sequence for OpenOneRec stage-1.");

DEFINE_string(openonerec_sid_begin_token,
              "<|sid_begin|>",
              "SID begin token for OpenOneRec stage-2.");

DEFINE_bool(openonerec_include_stop_in_output,
            false,
            "Whether stage-1 output includes the thinking stop string.");

DEFINE_int32(openonerec_num_beams, 16, "Beam width for OpenOneRec stage-2.");

DEFINE_int32(openonerec_max_sid_tokens,
             3,
             "Number of itemic tokens to generate in OpenOneRec stage-2.");

DEFINE_int32(openonerec_max_inflight_requests,
             16,
             "Maximum in-flight OpenOneRec parent requests.");

DEFINE_bool(openonerec_adaptive_admission_enabled,
            true,
            "Enable adaptive Stage1 admission for OpenOneRec CB.");

DEFINE_double(openonerec_kv_share_factor,
              0.85,
              "KV budget share factor for OpenOneRec admission.");

DEFINE_double(openonerec_admission_soft_ratio,
              0.95,
              "Soft KV pressure ratio for OpenOneRec admission.");

DEFINE_double(openonerec_admission_hard_ratio,
              0.98,
              "Hard KV pressure ratio for OpenOneRec admission.");

DEFINE_double(openonerec_admission_recover_ratio,
              0.92,
              "Recover KV pressure ratio for OpenOneRec admission.");

DEFINE_int32(openonerec_admission_max_admit_per_tick,
             16,
             "Max Stage1 admits per OpenOneRec admission tick.");

DEFINE_int32(openonerec_admission_low_quota_cap,
             1,
             "Stage1 admit cap under soft KV pressure.");

namespace xllm {

void OpenOneRecConfig::from_flags() {
  XLLM_CONFIG_ASSIGN_FROM_FLAG(enable_openonerec_two_stage);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(openonerec_max_thinking_tokens);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(openonerec_thinking_stop);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(openonerec_sid_begin_token);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(openonerec_include_stop_in_output);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(openonerec_num_beams);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(openonerec_max_sid_tokens);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(openonerec_max_inflight_requests);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(openonerec_adaptive_admission_enabled);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(openonerec_kv_share_factor);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(openonerec_admission_soft_ratio);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(openonerec_admission_hard_ratio);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(openonerec_admission_recover_ratio);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(openonerec_admission_max_admit_per_tick);
  XLLM_CONFIG_ASSIGN_FROM_FLAG(openonerec_admission_low_quota_cap);
}

void OpenOneRecConfig::from_json(const JsonReader& json) {
  XLLM_CONFIG_ASSIGN_FROM_JSON(enable_openonerec_two_stage);
  XLLM_CONFIG_ASSIGN_FROM_JSON(openonerec_max_thinking_tokens);
  XLLM_CONFIG_ASSIGN_FROM_JSON(openonerec_thinking_stop);
  XLLM_CONFIG_ASSIGN_FROM_JSON(openonerec_sid_begin_token);
  XLLM_CONFIG_ASSIGN_FROM_JSON(openonerec_include_stop_in_output);
  XLLM_CONFIG_ASSIGN_FROM_JSON(openonerec_num_beams);
  XLLM_CONFIG_ASSIGN_FROM_JSON(openonerec_max_sid_tokens);
  XLLM_CONFIG_ASSIGN_FROM_JSON(openonerec_max_inflight_requests);
  XLLM_CONFIG_ASSIGN_FROM_JSON(openonerec_adaptive_admission_enabled);
  XLLM_CONFIG_ASSIGN_FROM_JSON(openonerec_kv_share_factor);
  XLLM_CONFIG_ASSIGN_FROM_JSON(openonerec_admission_soft_ratio);
  XLLM_CONFIG_ASSIGN_FROM_JSON(openonerec_admission_hard_ratio);
  XLLM_CONFIG_ASSIGN_FROM_JSON(openonerec_admission_recover_ratio);
  XLLM_CONFIG_ASSIGN_FROM_JSON(openonerec_admission_max_admit_per_tick);
  XLLM_CONFIG_ASSIGN_FROM_JSON(openonerec_admission_low_quota_cap);
}

OpenOneRecConfig& OpenOneRecConfig::get_instance() {
  static OpenOneRecConfig config;
  return config;
}

void OpenOneRecConfig::initialize() {
  from_flags();
  if (const auto& json_config = config::get_parsed_json_config()) {
    from_json(*json_config);
  }
}

}  // namespace xllm
