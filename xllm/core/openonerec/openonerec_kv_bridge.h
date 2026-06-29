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

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/framework/block/block.h"
#include "core/framework/request/sequence.h"

namespace xllm {

struct OpenOneRecKVBridgeStats {
  size_t shared_prefix_count = 0;
  size_t active_session_count = 0;
  size_t total_shared_block_refs = 0;
};

// Maps OpenOneRec stage-1 KV blocks to stage-2 requests with refcounting.
class OpenOneRecKVBridge {
 public:
  OpenOneRecKVBridge() = default;

  bool register_shared_prefix(const std::string& session_id,
                              const std::vector<int32_t>& prefix_token_ids,
                              const std::vector<Block>& source_blocks,
                              size_t cached_token_count);

  bool consume_for_stage2(const std::string& session_id,
                          Sequence* sequence,
                          const std::vector<int32_t>& full_prompt_token_ids);

  void release_session(const std::string& session_id);

  OpenOneRecKVBridgeStats stats() const;

  bool assert_no_leak() const;

 private:
  struct SharedPrefixEntry {
    std::vector<int32_t> token_ids;
    std::vector<Block> blocks;
    size_t cached_token_count = 0;
    size_t ref_count = 0;
  };

  static size_t align_token_count_to_blocks(size_t token_count,
                                            size_t block_size);

  mutable std::mutex mutex_;
  std::unordered_map<std::string, SharedPrefixEntry> prefixes_;
};

}  // namespace xllm
