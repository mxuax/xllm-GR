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
#include <string>

#include "core/common/macros.h"
#include "core/framework/config/option_category.h"

namespace xllm {

class JsonReader;

class OpenOneRecConfig final {
 public:
  OpenOneRecConfig() = default;
  ~OpenOneRecConfig() = default;

  static OpenOneRecConfig& get_instance();

  void from_flags();
  void from_json(const JsonReader& json);
  void initialize();

  [[nodiscard]] static const OptionCategory& option_category() {
    static const OptionCategory kOptionCategory = {
        "OPENONEREC OPTIONS",
        {"enable_openonerec_two_stage",
         "openonerec_max_thinking_tokens",
         "openonerec_thinking_stop",
         "openonerec_sid_begin_token",
         "openonerec_include_stop_in_output",
         "openonerec_num_beams",
         "openonerec_max_sid_tokens",
         "openonerec_max_inflight_requests",
         "openonerec_adaptive_admission_enabled",
         "openonerec_kv_share_factor",
         "openonerec_admission_soft_ratio",
         "openonerec_admission_hard_ratio",
         "openonerec_admission_recover_ratio",
         "openonerec_admission_max_admit_per_tick",
         "openonerec_admission_low_quota_cap"}};
    return kOptionCategory;
  }

  PROPERTY(bool, enable_openonerec_two_stage) = true;
  PROPERTY(int32_t, openonerec_max_thinking_tokens) = 1000;
  PROPERTY(std::string, openonerec_thinking_stop) = "";
  PROPERTY(std::string, openonerec_sid_begin_token) = "<|sid_begin|>";
  PROPERTY(bool, openonerec_include_stop_in_output) = false;
  PROPERTY(int32_t, openonerec_num_beams) = 16;
  PROPERTY(int32_t, openonerec_max_sid_tokens) = 3;
  PROPERTY(int32_t, openonerec_max_inflight_requests) = 16;
  PROPERTY(bool, openonerec_adaptive_admission_enabled) = true;
  PROPERTY(double, openonerec_kv_share_factor) = 0.85;
  PROPERTY(double, openonerec_admission_soft_ratio) = 0.95;
  PROPERTY(double, openonerec_admission_hard_ratio) = 0.98;
  PROPERTY(double, openonerec_admission_recover_ratio) = 0.92;
  PROPERTY(int32_t, openonerec_admission_max_admit_per_tick) = 16;
  PROPERTY(int32_t, openonerec_admission_low_quota_cap) = 1;
};

}  // namespace xllm
