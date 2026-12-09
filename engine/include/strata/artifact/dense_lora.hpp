#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/quant/fp16.hpp"
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>

namespace strata {

// Apply paired GGUF matrices to the loader's current dense projection before upload.
// The base mapping remains read-only. A sidecar draft never receives target weights.
class DenseLora {
    GgufFile file_;
    float scale_;
    struct Pair {
        const TensorInfo* a;
        const TensorInfo* b;
        bool used = false;
    };
    std::map<std::string, Pair> pairs_;

    float value(const TensorInfo& t, size_t i) const {
        const auto* data = file_.tensor_data(t);
        if (t.type == 0) {
            float v;
            std::memcpy(&v, data + i * 4, 4);
            return v;
        }
        uint16_t v;
        std::memcpy(&v, data + i * 2, 2);
        return t.type == 1 ? quant::fp16_to_fp32(v) : quant::f32_from_bits(uint32_t(v) << 16);
    }

public:
    static float parse_scale(const std::string& s) {
        size_t end = 0;
        const float v = std::stof(s, &end);
        if (end != s.size() || !std::isfinite(v) || v < 0 || v > 2)
            throw std::runtime_error("LoRA scale must be between 0 and 2");
        return v;
    }

    DenseLora(const std::string& path, float scale, const MetaValue* arch) : file_(path), scale_(scale) {
        const auto* kind = file_.get("general.type");
        const auto* adapter = file_.get("adapter.type");
        const auto* family = file_.get("general.architecture");
        if (!kind || kind->s != "adapter" || !adapter || adapter->s != "lora")
            throw std::runtime_error("Expected a GGUF LoRA adapter");
        if (family && arch && family->s != arch->s)
            throw std::runtime_error("LoRA architecture does not match the selected model");
        if (const auto* alpha = file_.get("adapter.lora.alpha")) {
            if (!alpha->is_num() || !std::isfinite(alpha->num()) || alpha->num() <= 0)
                throw std::runtime_error("Invalid LoRA alpha");
        }
        for (const auto& t : file_.tensors()) {
            const auto pos = t.name.rfind(".lora_");
            if (pos == std::string::npos || t.shape.size() != 2 || !t.shape[0] || !t.shape[1] ||
                (t.type != 0 && t.type != 1 && t.type != 30))
                throw std::runtime_error("Unsupported LoRA tensor: " + t.name);
            const auto bytes = tensor_payload_bytes(t);
            const auto available = file_.file_size() - file_.data_start();
            if (!bytes || t.offset > available || bytes > available - t.offset)
                throw std::runtime_error("Truncated LoRA tensor: " + t.name);
            const auto key = t.name.substr(0, pos);
            const auto* a = file_.find(key + ".lora_a");
            const auto* b = file_.find(key + ".lora_b");
            if (!a || !b || (&t != a && &t != b) || a->shape.size() != 2 || b->shape.size() != 2 ||
                a->shape[1] != b->shape[0])
                throw std::runtime_error("Invalid LoRA pair: " + key);
            pairs_.emplace(key, Pair{a, b});
        }
        if (pairs_.empty()) throw std::runtime_error("Empty LoRA adapter");
    }

    bool has(const std::string& name) const { return pairs_.count(name) != 0; }

    void add(const std::string& name, float* weights, size_t in, size_t out) {
        auto& pair = pairs_.at(name);
        if (pair.a->shape[0] != in || pair.b->shape[1] != out)
            throw std::runtime_error("LoRA shape mismatch: " + name);
        const size_t rank = pair.a->shape[1];
        const auto* alpha = file_.get("adapter.lora.alpha");
        const float factor = alpha ? scale_ * float(alpha->num() / rank) : scale_;
        std::vector<float> a(in * rank);
        for (size_t i = 0; i < a.size(); ++i) a[i] = value(*pair.a, i);
        for (size_t row = 0; row < out; ++row) {
            for (size_t k = 0; k < rank; ++k) {
                const float b = factor * value(*pair.b, row * rank + k);
                for (size_t i = 0; i < in; ++i) weights[row * in + i] += b * a[k * in + i];
            }
        }
        pair.used = true;
    }

    void check_applied() const {
        for (const auto& entry : pairs_)
            if (!entry.second.used) throw std::runtime_error("Unsupported LoRA target: " + entry.first);
    }
};

} // namespace strata
