/* Copyright 2026 The xLLM Authors. All Rights Reserved. */

#include <iostream>
#include <string>

#include "rec.h"

#if defined(USE_CUDA)
const char* kDevices = "cuda:0";
#else
const char* kDevices = "npu:0";
#endif

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage: " << argv[0] << " <model_path> <prompt>\n";
    return 1;
  }

  const char* model_path = argv[1];
  const char* prompt = argv[2];

  XLLM_REC_Handler* handler = xllm_rec_create();
  XLLM_InitOptions init_options;
  xllm_rec_init_options_default(&init_options);
  init_options.max_decode_rounds = 0;
  init_options.beam_width = 16;
  init_options.max_memory_utilization = 0.9f;

  if (!xllm_rec_initialize(handler, model_path, kDevices, &init_options)) {
    std::cerr << "xllm_rec_initialize failed\n";
    xllm_rec_destroy(handler);
    return 2;
  }

  XLLM_OpenOneRecRequestParams params;
  xllm_rec_openonerec_request_params_default(&params);
  params.enable_thinking = true;
  params.num_beams = 16;
  params.max_sid_tokens = 3;

  XLLM_Response* response = xllm_rec_openonerec_generate(
      handler, model_path, prompt, 300000, &params);
  if (response == nullptr || response->status_code != kSuccess) {
    std::cerr << "OpenOneRec generate failed\n";
    xllm_rec_free_response(response);
    xllm_rec_destroy(handler);
    return 3;
  }

  for (size_t i = 0; i < response->choices.entries_size; ++i) {
    const auto& choice = response->choices.entries[i];
    if (choice.text != nullptr) {
      std::cout << "choice[" << i << "]: " << choice.text << "\n";
    }
  }
  if (response->has_openonerec_timing) {
    std::cout << "stage1_ms=" << response->openonerec_timing.stage1_latency_ms
              << " stage2_ms=" << response->openonerec_timing.stage2_latency_ms
              << "\n";
  }

  xllm_rec_free_response(response);
  xllm_rec_destroy(handler);
  return 0;
}
