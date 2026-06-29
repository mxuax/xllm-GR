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

#include "openonerec_session_manager.h"

#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <glog/logging.h>

#include <algorithm>
#include <unordered_set>
#include <utility>

#include "core/distributed_runtime/rec_master.h"
#include "core/framework/config/openonerec_config.h"
#include "core/framework/request/request.h"
#include "util/rec_model_utils.h"

namespace xllm {
namespace {

constexpr const char* kDefaultThinkingStop = "</think>";

RequestOutput make_error_output(const std::string& message) {
  RequestOutput output;
  output.status = Status(StatusCode::INVALID_ARGUMENT, message);
  output.finished = true;
  return output;
}

std::string assemble_openonerec_generation(bool enable_thinking,
                                           const std::string& thinking_stop,
                                           const std::string& sid_begin_token,
                                           const std::string& stage1_text,
                                           const std::string& stage2_text) {
  if (!enable_thinking) {
    return sid_begin_token + stage2_text;
  }
  std::string thinking = stage1_text;
  if (!thinking_stop.empty() && thinking.size() >= thinking_stop.size() &&
      thinking.compare(thinking.size() - thinking_stop.size(),
                       thinking_stop.size(),
                       thinking_stop) == 0) {
    thinking.resize(thinking.size() - thinking_stop.size());
  }
  return thinking + thinking_stop + "\n" + sid_begin_token + stage2_text;
}

bool is_terminal_output(const RequestOutput& output) {
  return output.finished || (output.status.has_value() && !output.status->ok());
}

RequestOutput normalize_terminal_output(RequestOutput output) {
  if (!output.finished && output.status.has_value() && !output.status->ok()) {
    output.finished = true;
  }
  return output;
}

int32_t count_active_parent_sessions(
    const std::unordered_map<std::string, std::shared_ptr<OpenOneRecSession>>&
        sessions) {
  int32_t active_parents = 0;
  for (const auto& [_, session] : sessions) {
    switch (session->stage) {
      case OpenOneRecSessionStage::kStage1Running:
      case OpenOneRecSessionStage::kStage1DoneWaitingStage2:
      case OpenOneRecSessionStage::kStage2Submitting:
      case OpenOneRecSessionStage::kStage2Running:
        active_parents++;
        break;
      default:
        break;
    }
  }
  return active_parents;
}

uint64_t openonerec_session_rank(const std::string& session_id) {
  const auto pos = session_id.rfind(':');
  if (pos == std::string::npos) {
    return 0;
  }
  try {
    return std::stoull(session_id.substr(pos + 1));
  } catch (...) {
    return 0;
  }
}

void enqueue_waiting_stage2(std::deque<std::string>& waiting_stage2_queue,
                            const std::string& session_id) {
  if (std::find(waiting_stage2_queue.begin(),
                waiting_stage2_queue.end(),
                session_id) == waiting_stage2_queue.end()) {
    waiting_stage2_queue.push_back(session_id);
  }
}

OpenOneRecAdmissionConfig make_admission_config() {
  OpenOneRecAdmissionConfig admission_config;
  const auto& cfg = OpenOneRecConfig::get_instance();
  admission_config.enabled = cfg.openonerec_adaptive_admission_enabled();
  admission_config.max_inflight = cfg.openonerec_max_inflight_requests();
  admission_config.kv_share_factor =
      static_cast<float>(cfg.openonerec_kv_share_factor());
  admission_config.soft_ratio =
      static_cast<float>(cfg.openonerec_admission_soft_ratio());
  admission_config.hard_ratio =
      static_cast<float>(cfg.openonerec_admission_hard_ratio());
  admission_config.recover_ratio =
      static_cast<float>(cfg.openonerec_admission_recover_ratio());
  admission_config.max_admit_per_tick =
      cfg.openonerec_admission_max_admit_per_tick();
  admission_config.low_quota_cap = cfg.openonerec_admission_low_quota_cap();
  return admission_config;
}

}  // namespace

OpenOneRecSessionManager::OpenOneRecSessionManager(RecMaster& master)
    : master_(master), admission_(make_admission_config()) {}

std::string OpenOneRecSessionManager::next_session_id() {
  const uint64_t id = session_counter_.fetch_add(1, std::memory_order_relaxed);
  return "openonerec:" + std::to_string(id);
}

OpenOneRecAdmissionSignals OpenOneRecSessionManager::collect_signals() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return collect_signals_unlocked();
}

OpenOneRecAdmissionSignals OpenOneRecSessionManager::collect_signals_unlocked()
    const {
  OpenOneRecAdmissionSignals signals;
  signals.stage1_queue = static_cast<int32_t>(pending_queue_.size());
  for (const auto& [_, session] : sessions_) {
    switch (session->stage) {
      case OpenOneRecSessionStage::kStage1Running:
        signals.stage1_pending++;
        break;
      case OpenOneRecSessionStage::kStage1DoneWaitingStage2:
        signals.stage1_done_waiting_stage2++;
        signals.pending_stage2_prefix_tokens_sum +=
            static_cast<int64_t>(session->stage2_prompt_ids.size());
        break;
      case OpenOneRecSessionStage::kStage2Running:
        signals.stage2_active_parents++;
        if (auto req = session->stage2_request.lock()) {
          for (const auto& seq : req->sequences()) {
            if (seq != nullptr) {
              signals.active_beam_suffix_tokens_sum +=
                  static_cast<int64_t>(seq->num_generated_tokens());
            }
          }
        }
        break;
      default:
        break;
    }
  }
  signals.gpu_cache_usage = master_.gpu_cache_usage();
  signals.free_blocks = static_cast<int64_t>(master_.num_free_kv_blocks());
  return signals;
}

std::string OpenOneRecSessionManager::submit(
    std::string prompt,
    std::optional<std::vector<int>> prompt_tokens,
    const OpenOneRecRequestConfig& config,
    OpenOneRecSession::UserCallback callback) {
  if (master_.rec_type() != RecType::kLlmRec) {
    if (callback) {
      OpenOneRecRunResult result;
      result.output = make_error_output(
          "OpenOneRec inference requires LlmRec (qwen3) backend");
      callback(std::move(result));
    }
    return "";
  }
  if (is_rec_multi_round_mode()) {
    if (callback) {
      OpenOneRecRunResult result;
      result.output = make_error_output(
          "OpenOneRec two-stage requires max_decode_rounds=0 at init");
      callback(std::move(result));
    }
    return "";
  }

  auto session = std::make_shared<OpenOneRecSession>();
  session->session_id = next_session_id();
  session->prompt = std::move(prompt);
  session->prompt_tokens = std::move(prompt_tokens);
  session->config = config;
  session->user_callback = std::move(callback);

  {
    std::lock_guard<std::mutex> lock(mutex_);
    sessions_[session->session_id] = session;
    pending_queue_.push_back(session);
  }
  try_admit_pending();
  return session->session_id;
}

OpenOneRecRunResult OpenOneRecSessionManager::run_sync(
    std::string prompt,
    std::optional<std::vector<int>> prompt_tokens,
    const OpenOneRecRequestConfig& config) {
  auto promise_ptr = std::make_shared<folly::Promise<OpenOneRecRunResult>>();
  auto future = promise_ptr->getFuture();
  submit(std::move(prompt),
         std::move(prompt_tokens),
         config,
         [promise_ptr](OpenOneRecRunResult result) mutable {
           promise_ptr->setValue(std::move(result));
         });
  return std::move(future).get();
}

bool OpenOneRecSessionManager::cancel(const std::string& session_id) {
  std::shared_ptr<OpenOneRecSession> session;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = sessions_.find(session_id);
    if (it == sessions_.end()) {
      return false;
    }
    session = it->second;
    session->cancelled.store(true, std::memory_order_relaxed);
  }
  if (auto req = session->stage1_request.lock()) {
    req->set_cancel();
  }
  if (auto req = session->stage2_request.lock()) {
    req->set_cancel();
  }
  fail_session(session, "OpenOneRec session cancelled");
  return true;
}

void OpenOneRecSessionManager::drain_pending() {
  try_submit_waiting_stage2();
  try_admit_pending();
}

void recover_stuck_stage2_sessions_unlocked(
    std::unordered_map<std::string, std::shared_ptr<OpenOneRecSession>>&
        sessions,
    std::deque<std::string>& waiting_stage2_queue) {
  const auto now = absl::Now();
  for (auto& [_, session] : sessions) {
    if (session->stage != OpenOneRecSessionStage::kStage2Submitting &&
        session->stage != OpenOneRecSessionStage::kStage2Running) {
      continue;
    }
    if (session->stage2_request.lock()) {
      continue;
    }
    const double elapsed = absl::ToDoubleSeconds(now - session->stage2_start);
    if (elapsed < 10.0) {
      continue;
    }
    session->stage = OpenOneRecSessionStage::kStage1DoneWaitingStage2;
    enqueue_waiting_stage2(waiting_stage2_queue, session->session_id);
  }
}

void OpenOneRecSessionManager::try_submit_waiting_stage2() {
  std::vector<std::shared_ptr<OpenOneRecSession>> to_submit;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    recover_stuck_stage2_sessions_unlocked(sessions_, waiting_stage2_queue_);

    std::unordered_set<std::string> queued(waiting_stage2_queue_.begin(),
                                           waiting_stage2_queue_.end());
    for (const auto& [session_id, session] : sessions_) {
      if (session->stage == OpenOneRecSessionStage::kStage1DoneWaitingStage2 &&
          !queued.count(session_id)) {
        waiting_stage2_queue_.push_back(session_id);
        queued.insert(session_id);
      }
    }

    int32_t stage2_inflight = 0;
    for (const auto& [_, session] : sessions_) {
      if (session->stage == OpenOneRecSessionStage::kStage2Submitting ||
          session->stage == OpenOneRecSessionStage::kStage2Running) {
        stage2_inflight++;
      }
    }
    const int32_t stage2_cap =
        OpenOneRecConfig::get_instance().openonerec_max_inflight_requests();
    int32_t stage2_slots = std::max(0, stage2_cap - stage2_inflight);
    while (stage2_slots > 0 && !waiting_stage2_queue_.empty()) {
      const std::string session_id = waiting_stage2_queue_.front();
      waiting_stage2_queue_.pop_front();
      auto it = sessions_.find(session_id);
      if (it == sessions_.end()) {
        continue;
      }
      auto session = it->second;
      if (session->stage != OpenOneRecSessionStage::kStage1DoneWaitingStage2) {
        continue;
      }
      to_submit.push_back(std::move(session));
      stage2_slots--;
    }
  }
  for (auto& session : to_submit) {
    submit_stage2(session);
  }
}

void OpenOneRecSessionManager::try_admit_pending() {
  while (true) {
    std::shared_ptr<OpenOneRecSession> session;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (pending_queue_.empty()) {
        return;
      }
      const auto signals = collect_signals_unlocked();
      const int32_t active_parents = count_active_parent_sessions(sessions_);
      if (!admission_.can_submit_stage1(signals, active_parents)) {
        return;
      }
      session = pending_queue_.front();
      pending_queue_.pop_front();
      session->stage = OpenOneRecSessionStage::kStage1Running;
    }
    submit_stage1(session);
  }
}

void OpenOneRecSessionManager::submit_stage1(
    const std::shared_ptr<OpenOneRecSession>& session) {
  const auto& defaults = OpenOneRecConfig::get_instance();
  const std::string thinking_stop =
      session->config.thinking_stop.empty()
          ? (defaults.openonerec_thinking_stop().empty()
                 ? kDefaultThinkingStop
                 : defaults.openonerec_thinking_stop())
          : session->config.thinking_stop;

  RequestParams stage1_params;
  if (!session->config.enable_thinking) {
    session->stage = OpenOneRecSessionStage::kStage1DoneWaitingStage2;
    session->stage1_latency_ms = 0.0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      enqueue_waiting_stage2(waiting_stage2_queue_, session->session_id);
    }
    try_submit_waiting_stage2();
    return;
  }

  stage1_params.request_id = session->session_id + ":stage1";
  stage1_params.max_tokens =
      static_cast<uint32_t>(session->config.max_thinking_tokens);
  stage1_params.temperature = session->config.temperature;
  if (session->config.temperature == 0.0f) {
    stage1_params.top_p = 1.0f;
    stage1_params.top_k = -1;
  } else {
    stage1_params.top_p = session->config.top_p;
    stage1_params.top_k = session->config.top_k;
  }
  stage1_params.repetition_penalty = session->config.stage1_repetition_penalty;
  stage1_params.n = 1;
  stage1_params.beam_width = 1;
  stage1_params.num_return_sequences = 1;
  stage1_params.add_special_tokens = false;
  stage1_params.skip_special_tokens = false;
  stage1_params.stop = std::vector<std::string>{thinking_stop};
  const auto thinking_stop_ids =
      master_.encode_text(thinking_stop, /*add_special_tokens=*/false);
  if (!thinking_stop_ids.empty()) {
    stage1_params.stop_token_ids =
        std::vector<int>(thinking_stop_ids.begin(), thinking_stop_ids.end());
  }

  session->stage1_start = absl::Now();
  const std::string prompt = session->prompt;
  const auto prompt_tokens = session->prompt_tokens;
  master_.schedule_openonerec_request(
      std::move(stage1_params),
      prompt,
      prompt_tokens,
      [this, session](RequestOutput output) {
        on_stage1_complete(session, std::move(output));
        return false;
      },
      [session](const std::shared_ptr<Request>& request) {
        session->stage1_request = request;
      });
}

bool OpenOneRecSessionManager::build_stage2_prompt(
    const std::shared_ptr<OpenOneRecSession>& session,
    std::vector<int32_t>* stage2_prompt_ids,
    std::string* error) {
  const auto& defaults = OpenOneRecConfig::get_instance();
  const std::string thinking_stop =
      session->config.thinking_stop.empty()
          ? (defaults.openonerec_thinking_stop().empty()
                 ? kDefaultThinkingStop
                 : defaults.openonerec_thinking_stop())
          : session->config.thinking_stop;
  const std::string sid_begin_token =
      session->config.sid_begin_token.empty()
          ? defaults.openonerec_sid_begin_token()
          : session->config.sid_begin_token;

  std::vector<int32_t> base_prompt_ids =
      master_.resolve_prompt_token_ids(session->prompt, session->prompt_tokens);
  if (base_prompt_ids.empty() && !session->prompt.empty()) {
    if (error != nullptr) {
      *error = "Failed to tokenize OpenOneRec prompt";
    }
    return false;
  }

  *stage2_prompt_ids = base_prompt_ids;
  if (session->config.enable_thinking) {
    auto stage1_ids = master_.encode_text(session->stage1_text,
                                          /*add_special_tokens=*/false);
    if (stage1_ids.empty() && !session->stage1_text.empty()) {
      stage2_prompt_ids->insert(stage2_prompt_ids->end(),
                                session->stage1_token_ids.begin(),
                                session->stage1_token_ids.end());
    } else {
      stage2_prompt_ids->insert(
          stage2_prompt_ids->end(), stage1_ids.begin(), stage1_ids.end());
    }

    const std::string transition = thinking_stop + "\n" + sid_begin_token;
    auto transition_ids =
        master_.encode_text(transition, /*add_special_tokens=*/false);
    if (transition_ids.empty()) {
      if (error != nullptr) {
        *error = "Failed to encode OpenOneRec transition";
      }
      return false;
    }
    stage2_prompt_ids->insert(
        stage2_prompt_ids->end(), transition_ids.begin(), transition_ids.end());
  } else {
    auto sid_begin_ids =
        master_.encode_text(sid_begin_token, /*add_special_tokens=*/false);
    if (sid_begin_ids.empty()) {
      if (error != nullptr) {
        *error = "Failed to encode <|sid_begin|> token";
      }
      return false;
    }
    stage2_prompt_ids->insert(
        stage2_prompt_ids->end(), sid_begin_ids.begin(), sid_begin_ids.end());
  }
  return true;
}

void OpenOneRecSessionManager::on_stage1_complete(
    const std::shared_ptr<OpenOneRecSession>& session,
    RequestOutput output) {
  if (!is_terminal_output(output)) {
    return;
  }
  output = normalize_terminal_output(std::move(output));
  session->stage1_latency_ms =
      absl::ToDoubleMilliseconds(absl::Now() - session->stage1_start);

  if (session->cancelled.load(std::memory_order_relaxed)) {
    return;
  }
  if (output.status.has_value() && !output.status->ok()) {
    OpenOneRecRunResult result;
    result.output = std::move(output);
    result.stage1_latency_ms = session->stage1_latency_ms;
    finish_session(session, std::move(result));
    return;
  }
  if (output.outputs.empty()) {
    fail_session(session, "OpenOneRec stage-1 produced no output");
    return;
  }

  session->stage1_text = output.outputs[0].text;
  session->stage1_token_ids = output.outputs[0].token_ids;

  const auto& defaults = OpenOneRecConfig::get_instance();
  const std::string thinking_stop =
      session->config.thinking_stop.empty()
          ? (defaults.openonerec_thinking_stop().empty()
                 ? kDefaultThinkingStop
                 : defaults.openonerec_thinking_stop())
          : session->config.thinking_stop;
  const auto thinking_stop_ids =
      master_.encode_text(thinking_stop, /*add_special_tokens=*/false);
  if (!thinking_stop.empty() &&
      session->stage1_text.size() >= thinking_stop.size() &&
      session->stage1_text.compare(
          session->stage1_text.size() - thinking_stop.size(),
          thinking_stop.size(),
          thinking_stop) == 0) {
    session->stage1_text.resize(session->stage1_text.size() -
                                thinking_stop.size());
  }
  if (!thinking_stop.empty() &&
      session->stage1_token_ids.size() >= thinking_stop_ids.size()) {
    if (std::equal(thinking_stop_ids.rbegin(),
                   thinking_stop_ids.rend(),
                   session->stage1_token_ids.rbegin())) {
      session->stage1_token_ids.resize(session->stage1_token_ids.size() -
                                       thinking_stop_ids.size());
    }
  }

  std::string error;
  if (!build_stage2_prompt(session, &session->stage2_prompt_ids, &error)) {
    fail_session(session, error);
    return;
  }

  session->stage = OpenOneRecSessionStage::kStage1DoneWaitingStage2;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    enqueue_waiting_stage2(waiting_stage2_queue_, session->session_id);
  }
  try_submit_waiting_stage2();
  try_admit_pending();
}

void OpenOneRecSessionManager::submit_stage2(
    const std::shared_ptr<OpenOneRecSession>& session) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (session->stage != OpenOneRecSessionStage::kStage1DoneWaitingStage2) {
      return;
    }
    session->stage = OpenOneRecSessionStage::kStage2Submitting;
    session->stage2_start = absl::Now();
  }

  if (auto stage1_req = session->stage1_request.lock()) {
    if (!stage1_req->sequences().empty()) {
      auto* seq = stage1_req->sequences()[0].get();
      const size_t cached = seq->kv_state().kv_cache_tokens_num();
      if (cached > 0) {
        std::vector<int32_t> cached_tokens(
            seq->tokens().begin(),
            seq->tokens().begin() + static_cast<std::ptrdiff_t>(
                                        std::min(cached, seq->num_tokens())));
        std::vector<Block> blocks;
        blocks.assign(seq->kv_state().kv_blocks().begin(),
                      seq->kv_state().kv_blocks().end());
        kv_bridge_.register_shared_prefix(
            session->session_id, cached_tokens, blocks, cached);
      }
    }
  }

  RequestParams stage2_params;
  stage2_params.request_id = session->session_id + ":stage2";
  stage2_params.max_tokens =
      static_cast<uint32_t>(session->config.max_sid_tokens);
  stage2_params.temperature = 0.0f;
  stage2_params.top_p = 1.0f;
  stage2_params.top_k = -1;
  stage2_params.n = 1;
  stage2_params.beam_width = static_cast<uint32_t>(session->config.num_beams);
  stage2_params.num_return_sequences =
      static_cast<uint32_t>(session->config.num_beams);
  stage2_params.logprobs = true;
  stage2_params.top_logprobs = session->config.num_beams;
  stage2_params.add_special_tokens = false;
  stage2_params.skip_special_tokens = false;
  if (session->config.num_beams > 1) {
    stage2_params.force_disable_chunked_prefill = true;
  }

  const auto stage2_prompt_ids = session->stage2_prompt_ids;
  master_.schedule_openonerec_request(
      std::move(stage2_params),
      std::string(""),
      std::vector<int>(stage2_prompt_ids.begin(), stage2_prompt_ids.end()),
      [this, session](RequestOutput output) {
        on_stage2_complete(session, std::move(output));
        return false;
      },
      [this, session](const std::shared_ptr<Request>& request) {
        {
          std::lock_guard<std::mutex> lock(mutex_);
          if (request) {
            session->stage = OpenOneRecSessionStage::kStage2Running;
          } else if (session->stage ==
                     OpenOneRecSessionStage::kStage2Submitting) {
            session->stage = OpenOneRecSessionStage::kStage1DoneWaitingStage2;
            enqueue_waiting_stage2(waiting_stage2_queue_, session->session_id);
            return;
          }
        }
        if (!request) {
          return;
        }
        session->stage2_request = request;
        if (!request->sequences().empty()) {
          kv_bridge_.consume_for_stage2(session->session_id,
                                        request->sequences()[0].get(),
                                        session->stage2_prompt_ids);
        }
      });
}

void OpenOneRecSessionManager::on_stage2_complete(
    const std::shared_ptr<OpenOneRecSession>& session,
    RequestOutput output) {
  if (!is_terminal_output(output)) {
    return;
  }
  output = normalize_terminal_output(std::move(output));
  session->stage2_latency_ms =
      absl::ToDoubleMilliseconds(absl::Now() - session->stage2_start);

  const auto& defaults = OpenOneRecConfig::get_instance();
  const std::string thinking_stop =
      session->config.thinking_stop.empty()
          ? (defaults.openonerec_thinking_stop().empty()
                 ? kDefaultThinkingStop
                 : defaults.openonerec_thinking_stop())
          : session->config.thinking_stop;
  const std::string sid_begin_token =
      session->config.sid_begin_token.empty()
          ? defaults.openonerec_sid_begin_token()
          : session->config.sid_begin_token;

  for (auto& out : output.outputs) {
    out.text = assemble_openonerec_generation(session->config.enable_thinking,
                                              thinking_stop,
                                              sid_begin_token,
                                              session->stage1_text,
                                              out.text);
  }

  OpenOneRecRunResult result;
  result.output = std::move(output);
  result.stage1_latency_ms = session->stage1_latency_ms;
  result.stage2_latency_ms = session->stage2_latency_ms;
  result.stage1_text = session->stage1_text;
  result.stage1_token_ids = session->stage1_token_ids;
  finish_session(session, std::move(result));
  try_submit_waiting_stage2();
  try_admit_pending();
}

void OpenOneRecSessionManager::finish_session(
    const std::shared_ptr<OpenOneRecSession>& session,
    OpenOneRecRunResult result) {
  OpenOneRecSession::UserCallback callback;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    session->stage =
        result.output.status.has_value() && !result.output.status->ok()
            ? OpenOneRecSessionStage::kFailed
            : OpenOneRecSessionStage::kFinished;
    callback = std::move(session->user_callback);
    sessions_.erase(session->session_id);
    waiting_stage2_queue_.erase(std::remove(waiting_stage2_queue_.begin(),
                                            waiting_stage2_queue_.end(),
                                            session->session_id),
                                waiting_stage2_queue_.end());
  }
  kv_bridge_.release_session(session->session_id);
  if (callback) {
    callback(std::move(result));
  }
}

void OpenOneRecSessionManager::fail_session(
    const std::shared_ptr<OpenOneRecSession>& session,
    const std::string& message) {
  OpenOneRecRunResult result;
  result.output = make_error_output(message);
  result.stage1_latency_ms = session->stage1_latency_ms;
  result.stage2_latency_ms = session->stage2_latency_ms;
  finish_session(session, std::move(result));
  try_submit_waiting_stage2();
  try_admit_pending();
}

}  // namespace xllm
