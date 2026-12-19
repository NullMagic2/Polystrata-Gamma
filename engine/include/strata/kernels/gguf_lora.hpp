// include/strata/kernels/gguf_lora.hpp - Runtime GGUF LoRA adapter loader & GPU kernels.
//
// Loads standard llama.cpp GGUF v2/v3 LoRA adapters (`general.type = "adapter"`, `adapter.type = "lora"`)
// with F32, F16, or BF16 tensors and applies `y += (scale * alpha / rank) * (x @ A^T) @ B^T` at the
// engine's GDN, QSA, MoE router, shared-expert and routed down projections.
//
// Orthogonal to Loop (`loop_adapter.hpp`), DFlash2, and MTP: works on single-pass and looped runs alike,
// uses separate per-stream scratch slots so verify's concurrent QSA query and shared-expert side streams
// never race, and keeps decode/verify (`n_tok <= 16`) on pure HIP/CUDA kernels for graph capture safety.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core { struct ModelGeometry; }

namespace strata::kernels {

enum class GgufLoraTarget : int {
    kGdnQkv = 0,
    kGdnZ = 1,
    kGdnA = 2,
    kGdnB = 3,
    kGdnOut = 4,
    kQsaQ = 5,
    kQsaK = 6,
    kQsaV = 7,
    kQsaO = 8,
    kMoeGate = 9,
    kShGate = 10,
    kShUp = 11,
    kShDown = 12,
    kRoutedDown = 13,
    kCount = 14,
};

struct GgufLoraPair {
    const float* a = nullptr;       // [rank, in_dim] row-major FP32 (device)
    const float* b_eff = nullptr;   // [out_dim, rank] row-major FP32 (device), pre-multiplied by scale * alpha / rank
    int in_dim = 0;
    int out_dim = 0;
    int rank = 0;
    int experts = 1;

    // A routed GGUF stores contiguous A and B matrices per expert.
    GgufLoraPair expert(int id) const {
        if (!present() || id < 0 || id >= experts) return {};
        return {a + (size_t) id * rank * in_dim, b_eff + (size_t) id * rank * out_dim, in_dim, out_dim, rank};
    }

    bool present() const { return a != nullptr && b_eff != nullptr && rank > 0; }
};

struct GgufLoraAdapter {
    bool active = false;
    int64_t n_layers = 0;
    float scale = 1.0f;
    float alpha = 0.0f;
    int max_rank = 0;
    int pair_count = 0;
    uint64_t cache_key = 0;
    std::string path;

    // Host-side presence bitmap indexed by [layer * kCount + target] (device-independent fast check).
    std::vector<uint8_t> present_mask;
    std::vector<uint8_t> gdn_layer_mask;
    std::vector<uint8_t> gdn_ab_layer_mask;
    std::vector<uint8_t> qsa_layer_mask;
    std::vector<uint8_t> sh_layer_mask;

    std::vector<GgufLoraPair> routed_cpu;  // views into the host weights, indexed by layer
    GgufLoraPair routed(int64_t layer) const {
        return active && (size_t) layer < routed_cpu.size() ? routed_cpu[(size_t) layer] : GgufLoraPair{};
    }

    bool loaded() const { return active; }

    bool has_lora(int64_t layer, GgufLoraTarget t) const {
        if (!active || layer < 0 || layer >= n_layers) return false;
        const size_t idx = (size_t) layer * (size_t) GgufLoraTarget::kCount + (size_t) t;
        return idx < present_mask.size() && present_mask[idx] != 0;
    }
    bool has_gdn_lora(int64_t layer) const {
        return active && layer >= 0 && layer < n_layers && (size_t) layer < gdn_layer_mask.size() &&
               gdn_layer_mask[(size_t) layer] != 0;
    }
    bool has_gdn_ab_lora(int64_t layer) const {
        return active && layer >= 0 && layer < n_layers && (size_t) layer < gdn_ab_layer_mask.size() &&
               gdn_ab_layer_mask[(size_t) layer] != 0;
    }
    bool has_qsa_lora(int64_t layer) const {
        return active && layer >= 0 && layer < n_layers && (size_t) layer < qsa_layer_mask.size() &&
               qsa_layer_mask[(size_t) layer] != 0;
    }
    bool has_sh_lora(int64_t layer) const {
        return active && layer >= 0 && layer < n_layers && (size_t) layer < sh_layer_mask.size() &&
               sh_layer_mask[(size_t) layer] != 0;
    }
};

/// Process-wide loaded GGUF LoRA descriptor (empty/inactive by default).
const GgufLoraAdapter& gguf_lora();

/// Load a llama.cpp GGUF LoRA file and upload its pre-scaled weights to the current GPU.
/// If `scale == 0.0f`, validates the GGUF header and leaves the adapter inactive (zero runtime cost).
bool gguf_lora_load(const std::string& gguf_path, float scale, const core::ModelGeometry& geometry,
                    std::string& summary, std::string& err);

/// Replicate the loaded GGUF LoRA weights onto the current GPU (for multi-GPU layer split).
bool gguf_lora_replicate(std::string& err);

/// Release all GPU allocations held by the GGUF LoRA adapter.
void gguf_lora_free();

/// Apply LoRA to FP32 input `x` [n_tok, in_dim] (stride `x_ld`) and accumulate into FP32 `y` [n_tok, out_dim]
/// (stride `y_ld`) on `stream`. No-op if the adapter is inactive or absent for `(layer, target)`.
void gguf_lora_add(const float* x, int x_ld, float* y, int y_ld, int64_t layer, GgufLoraTarget target,
                   int n_tok, void* stream);

// The grouped GPU walk stores hidden rows in group order, outputs and ids in token/top-k order.
void gguf_lora_add_grouped(int64_t layer, const float* hidden, float* out, const int32_t* ids,
                           const int32_t* dst, const int32_t* starts, const int32_t* groups, int cap, void* stream);

/// Apply LoRA to FP16 input `x_f16` [n_tok, in_dim] (stride `x_ld`) and accumulate into FP32 `y` [n_tok, out_dim]
/// (stride `y_ld`) on `stream`. Used by prefill projections whose input activation is FP16.
void gguf_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int64_t layer, GgufLoraTarget target,
                       int n_tok, void* stream, int expert = -1);

/// Compute GDN gate & beta epilogue from separate FP32 alpha/beta buffers (for GDN layers with ssm_alpha/ssm_beta LoRA).
void gguf_lora_gdn_ab_epilogue(const float* alpha, const float* beta_in, const float* dt_bias, const float* ssm_a,
                               float* gate_out, float* beta_out, int n_heads, int n_tok, void* stream);

}  // namespace strata::kernels
