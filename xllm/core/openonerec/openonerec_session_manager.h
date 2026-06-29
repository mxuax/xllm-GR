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

#include <folly/futures/Future.h>
#include <folly/futures/Promise.h>

#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/distributed_runtime/openonerec_orchestrator.h"
#include "core/openonerec/openonerec_admission_controller.h"
#include "core/openonerec/openonerec_kv_bridge.h"
#include "core/openonerec/openonerec_session.h"

namespace xllm {

class RecMaster;

class OpenOneRecSessionManager {
 public:
  explicit OpenOneRecSessionManager(RecMaster& master);

  std::string submit(std::string prompt,
                     std::optional<std::vector<int>> prompt_tokens,
                     const OpenOneRecRequestConfig& config,
                     OpenOneRecSession::UserCallback callback);

  OpenOneRecRunResult run_sync(std::string prompt,
                               std::optional<std::vector<int>> prompt_tokens,
                               const OpenOneRecRequestConfig& config);

  bool cancel(const std::string& session_id);

  void drain_pending();

  OpenOneRecAdmissionSignals collect_signals() const;

  OpenOneRecKVBridge& kv_bridge() { return kv_bridge_; }

 private:
  OpenOneRecAdmissionSignals collect_signals_unlocked() const;

  std::string next_session_id();

  void try_admit_pending();
  void try_submit_waiting_stage2();
  void submit_stage1(const std::shared_ptr<OpenOneRecSession>& session);
  void on_stage1_complete(const std::shared_ptr<OpenOneRecSession>& session,
                          RequestOutput output);
  void submit_stage2(const std::shared_ptr<OpenOneRecSession>& session);
  void on_stage2_complete(const std::shared_ptr<OpenOneRecSession>& session,
                          RequestOutput output);
  void finish_session(const std::shared_ptr<OpenOneRecSession>& session,
                      OpenOneRecRunResult result);
  void fail_session(const std::shared_ptr<OpenOneRecSession>& session,
                    const std::string& message);

  bool build_stage2_prompt(const std::shared_ptr<OpenOneRecSession>& session,
                           std::vector<int32_t>* stage2_prompt_ids,
                           std::string* error);

  RecMaster& master_;
  OpenOneRecKVBridge kv_bridge_;
  OpenOneRecAdmissionController admission_;

  mutable std::mutex mutex_;
  std::unordered_map<std::string, std::shared_ptr<OpenOneRecSession>> sessions_;
  std::deque<std::string> waiting_stage2_queue_;
  std::deque<std::shared_ptr<OpenOneRecSession>> pending_queue_;
  std::atomic<uint64_t> session_counter_{0};
};

}  // namespace xllm
