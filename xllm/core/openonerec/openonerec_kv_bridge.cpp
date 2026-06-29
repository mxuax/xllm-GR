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

#include "openonerec_kv_bridge.h"

#include <glog/logging.h>

#include <algorithm>

namespace xllm {
namespace {

size_t common_prefix_length(const std::vector<int32_t>& a,
                            const std::vector<int32_t>& b) {
  const size_t n = std::min(a.size(), b.size());
  size_t i = 0;
  for (; i < n; ++i) {
    if (a[i] != b[i]) {
      break;
    }
  }
  return i;
}

}  // namespace

size_t OpenOneRecKVBridge::align_token_count_to_blocks(size_t token_count,
                                                       size_t block_size) {
  if (block_size == 0 || token_count == 0) {
    return 0;
  }
  if (token_count % block_size == 0) {
    return token_count;
  }
  return (token_count / block_size) * block_size;
}

bool OpenOneRecKVBridge::register_shared_prefix(
    const std::string& session_id,
    const std::vector<int32_t>& prefix_token_ids,
    const std::vector<Block>& source_blocks,
    size_t cached_token_count) {
  if (session_id.empty() || source_blocks.empty() || cached_token_count == 0) {
    return false;
  }

  std::lock_guard<std::mutex> lock(mutex_);
  SharedPrefixEntry entry;
  entry.token_ids = prefix_token_ids;
  entry.blocks = source_blocks;
  entry.cached_token_count = cached_token_count;
  entry.ref_count = 1;
  prefixes_[session_id] = std::move(entry);
  return true;
}

bool OpenOneRecKVBridge::consume_for_stage2(
    const std::string& session_id,
    Sequence* sequence,
    const std::vector<int32_t>& full_prompt_token_ids) {
  if (sequence == nullptr) {
    return false;
  }

  std::lock_guard<std::mutex> lock(mutex_);
  auto it = prefixes_.find(session_id);
  if (it == prefixes_.end()) {
    return false;
  }

  auto& entry = it->second;
  if (entry.blocks.empty() || entry.cached_token_count == 0) {
    return false;
  }

  const size_t block_size = entry.blocks[0].size();
  const size_t matched =
      common_prefix_length(entry.token_ids, full_prompt_token_ids);
  size_t reusable_tokens = std::min(
      {matched, entry.cached_token_count, full_prompt_token_ids.size()});
  reusable_tokens = align_token_count_to_blocks(reusable_tokens, block_size);
  if (reusable_tokens == 0) {
    return false;
  }

  const size_t reusable_blocks =
      (reusable_tokens + block_size - 1) / block_size;
  if (reusable_blocks > entry.blocks.size()) {
    return false;
  }

  std::vector<Block> attached_blocks(entry.blocks.begin(),
                                     entry.blocks.begin() + reusable_blocks);
  sequence->kv_state().add_shared_kv_blocks(std::move(attached_blocks),
                                            full_prompt_token_ids.size());
  if (sequence->kv_state().kv_cache_tokens_num() != reusable_tokens) {
    sequence->kv_state().set_kv_cache_tokens_num(reusable_tokens);
  }
  entry.ref_count++;
  return true;
}

void OpenOneRecKVBridge::release_session(const std::string& session_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  prefixes_.erase(session_id);
}

OpenOneRecKVBridgeStats OpenOneRecKVBridge::stats() const {
  std::lock_guard<std::mutex> lock(mutex_);
  OpenOneRecKVBridgeStats out;
  out.shared_prefix_count = prefixes_.size();
  out.active_session_count = prefixes_.size();
  for (const auto& [_, entry] : prefixes_) {
    out.total_shared_block_refs += entry.ref_count;
  }
  return out;
}

bool OpenOneRecKVBridge::assert_no_leak() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!prefixes_.empty()) {
    LOG(ERROR) << "OpenOneRecKVBridge leak: " << prefixes_.size()
               << " unreleased prefixes";
    return false;
  }
  return true;
}

}  // namespace xllm
