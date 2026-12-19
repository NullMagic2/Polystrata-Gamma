// src/kernels/gguf_lora_stub.cpp - Non-CUDA/HIP stub for gguf_lora.
#include "strata/kernels/gguf_lora.hpp"

namespace strata::kernels {
namespace {
GgufLoraAdapter g_empty;
}

const GgufLoraAdapter& gguf_lora() { return g_empty; }

bool gguf_lora_load(const std::string&, float, const core::ModelGeometry&, std::string&, std::string& err) {
    err = "gguf_lora: --lora is only supported on CUDA/HIP builds";
    return false;
}

bool gguf_lora_replicate(std::string&) { return true; }
void gguf_lora_free() {}
void gguf_lora_add(const float*, int, float*, int, int64_t, GgufLoraTarget, int, void*) {}
void gguf_lora_add_grouped(int64_t, const float*, float*, const int32_t*, const int32_t*, const int32_t*, const int32_t*, int, void*) {}
void gguf_lora_add_f16(const uint16_t*, int, float*, int, int64_t, GgufLoraTarget, int, void*, int) {}
void gguf_lora_gdn_ab_epilogue(const float*, const float*, const float*, const float*, float*, float*, int, int, void*) {}

}  // namespace strata::kernels
