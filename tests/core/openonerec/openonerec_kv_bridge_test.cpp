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

#include "core/openonerec/openonerec_kv_bridge.h"

#include <gtest/gtest.h>

#include "core/openonerec/openonerec_admission_controller.h"

namespace xllm {
namespace {

TEST(OpenOneRecKVBridgeTest, RegisterAndRelease) {
  OpenOneRecKVBridge bridge;
  EXPECT_FALSE(bridge.register_shared_prefix("", {}, {}, 0));
  EXPECT_TRUE(bridge.assert_no_leak());
  EXPECT_EQ(bridge.stats().shared_prefix_count, 0u);
}

TEST(OpenOneRecAdmissionTest, HardGateBlocksAdmit) {
  OpenOneRecAdmissionConfig config;
  config.enabled = true;
  config.max_inflight = 8;
  config.kv_cache_memory_bytes = 1024;
  config.stage1_bytes_per_token = 1.0f;
  config.stage2_bytes_per_token = 1.0f;
  OpenOneRecAdmissionController controller(config);

  OpenOneRecAdmissionSignals signals;
  signals.pending_stage2_prefix_tokens_sum = 2000;
  signals.active_beam_suffix_tokens_sum = 0;
  const auto decision = controller.compute_stage1_admit_quota(signals);
  EXPECT_TRUE(decision.hard_gate);
  EXPECT_EQ(decision.stage1_admit_quota, 0);
}

TEST(OpenOneRecAdmissionTest, DisabledUsesInflightCap) {
  OpenOneRecAdmissionConfig config;
  config.enabled = false;
  config.max_inflight = 4;
  OpenOneRecAdmissionController controller(config);

  OpenOneRecAdmissionSignals signals;
  signals.stage1_pending = 1;
  EXPECT_TRUE(controller.can_submit_stage1(signals, 1));
  EXPECT_FALSE(controller.can_submit_stage1(signals, 4));
}

}  // namespace
}  // namespace xllm
