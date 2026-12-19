// src/kernels/cuda/gguf_lora.cu - Runtime GGUF LoRA adapter loader & CUDA/HIP kernels.
#include "strata/kernels/gguf_lora.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int kChunkTok = 256;
constexpr int kMaxDevices = 16;
// Decode/verify windows are at most 16 tokens and may be captured in HIP/CUDA graphs or run on concurrent
// side streams; keep n_tok <= 16 on pure device kernels and use cuBLAS/hipBLAS for single-stream prefill.
constexpr int kCublasMinTok = 17;

constexpr uint32_t kGgufMagic = 0x46554747u;  // "GGUF"
constexpr uint32_t kGgmlTypeF32 = 0u;
constexpr uint32_t kGgmlTypeF16 = 1u;
constexpr uint32_t kGgmlTypeBF16 = 30u;

struct HostPair {
    int64_t layer = -1;
    GgufLoraTarget target = GgufLoraTarget::kCount;
    int in_dim = 0;
    int out_dim = 0;
    int rank = 0;
    float alpha = 0.0f;
    std::vector<float> a;      // [rank, in_dim]
    std::vector<float> b_eff;  // [out_dim, rank]
};

struct DeviceStore {
    bool ready = false;
    float* arena = nullptr;
    size_t arena_floats = 0;
    float* d_lora_tmp = nullptr;     // [kChunkTok * max_rank] main stream scratch
    float* d_q_lora_tmp = nullptr;   // [kChunkTok * max_rank] QSA query side-stream scratch
    float* d_sh_lora_tmp = nullptr;  // [kChunkTok * max_rank] shared-expert side-stream scratch
    float* d_f16_tmp = nullptr;      // [kChunkTok * max_f16_in_dim] FP16->FP32 prefill conversion scratch
    int max_f16_in_dim = 0;
    cublasHandle_t blas = nullptr;
    std::vector<GgufLoraPair> table;  // [n_layers * kCount]
};

GgufLoraAdapter g_pub;
std::vector<HostPair> g_host_pairs;
DeviceStore g_stores[kMaxDevices];

// ---- Binary reader helpers for GGUF v2/v3 ----
struct BinReader {
    std::ifstream f;
    bool ok = true;

    explicit BinReader(const std::string& path) : f(path, std::ios::binary) {
        if (!f) ok = false;
    }

    bool read_bytes(void* dst, size_t n) {
        if (!ok) return false;
        if (n == 0) return true;
        if (!f.read(reinterpret_cast<char*>(dst), (std::streamsize) n)) {
            ok = false;
            return false;
        }
        return true;
    }

    template <typename T>
    bool read_val(T& v) {
        return read_bytes(&v, sizeof(T));
    }

    bool read_str(std::string& s) {
        uint64_t len = 0;
        if (!read_val(len)) return false;
        if (len > (1ull << 24)) {
            ok = false;
            return false;
        }
        s.resize((size_t) len);
        return read_bytes(s.data(), (size_t) len);
    }

    bool skip(uint64_t n) {
        if (!ok) return false;
        f.seekg((std::streamoff) n, std::ios::cur);
        if (!f) {
            ok = false;
            return false;
        }
        return true;
    }

    bool skip_gguf_value(uint32_t vtype) {
        switch (vtype) {
            case 0: case 1: case 7: return skip(1);
            case 2: case 3: return skip(2);
            case 4: case 5: case 6: return skip(4);
            case 10: case 11: case 12: return skip(8);
            case 8: {
                uint64_t len = 0;
                if (!read_val(len)) return false;
                return skip(len);
            }
            case 9: {
                uint32_t etype = 0;
                uint64_t count = 0;
                if (!read_val(etype) || !read_val(count)) return false;
                if (etype == 0 || etype == 1 || etype == 7) return skip(count);
                if (etype == 2 || etype == 3) return skip(count * 2);
                if (etype == 4 || etype == 5 || etype == 6) return skip(count * 4);
                if (etype == 10 || etype == 11 || etype == 12) return skip(count * 8);
                for (uint64_t i = 0; i < count; ++i) {
                    if (!skip_gguf_value(etype)) return false;
                }
                return true;
            }
            default:
                ok = false;
                return false;
        }
    }

    bool read_number_as_float(uint32_t vtype, float& out) {
        switch (vtype) {
            case 4: { uint32_t v = 0; if (!read_val(v)) return false; out = (float) v; return true; }
            case 5: { int32_t v = 0; if (!read_val(v)) return false; out = (float) v; return true; }
            case 6: { float v = 0.0f; if (!read_val(v)) return false; out = v; return true; }
            case 10: { uint64_t v = 0; if (!read_val(v)) return false; out = (float) v; return true; }
            case 11: { int64_t v = 0; if (!read_val(v)) return false; out = (float) v; return true; }
            case 12: { double v = 0.0; if (!read_val(v)) return false; out = (float) v; return true; }
            default: return skip_gguf_value(vtype);
        }
    }
};

struct GgufTensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t ne[4] = {0, 0, 0, 0};
    uint32_t type = 0;
    uint64_t offset = 0;
};

bool map_target_name(const std::string& proj, GgufLoraTarget& out) {
    if (proj == "attn_qkv") { out = GgufLoraTarget::kGdnQkv; return true; }
    if (proj == "attn_gate") { out = GgufLoraTarget::kGdnZ; return true; }
    if (proj == "ssm_alpha") { out = GgufLoraTarget::kGdnA; return true; }
    if (proj == "ssm_beta") { out = GgufLoraTarget::kGdnB; return true; }
    if (proj == "ssm_out") { out = GgufLoraTarget::kGdnOut; return true; }
    if (proj == "attn_q") { out = GgufLoraTarget::kQsaQ; return true; }
    if (proj == "attn_k") { out = GgufLoraTarget::kQsaK; return true; }
    if (proj == "attn_v") { out = GgufLoraTarget::kQsaV; return true; }
    if (proj == "attn_output") { out = GgufLoraTarget::kQsaO; return true; }
    if (proj == "ffn_gate_inp") { out = GgufLoraTarget::kMoeGate; return true; }
    if (proj == "ffn_gate_shexp") { out = GgufLoraTarget::kShGate; return true; }
    if (proj == "ffn_up_shexp") { out = GgufLoraTarget::kShUp; return true; }
    if (proj == "ffn_down_exps") { out = GgufLoraTarget::kRoutedDown; return true; }
    if (proj == "ffn_down_shexp") { out = GgufLoraTarget::kShDown; return true; }
    return false;
}

// Parse `blk.<L>.<proj>.weight.lora_a` or `.lora_b` (also accepts without `.weight`).
bool parse_lora_tensor_name(const std::string& name, int64_t& layer, GgufLoraTarget& target, bool& is_a) {
    if (name.rfind("blk.", 0) != 0) return false;
    const size_t dot1 = name.find('.', 4);
    if (dot1 == std::string::npos || dot1 == 4) return false;
    int64_t l = 0;
    for (size_t i = 4; i < dot1; ++i) {
        if (name[i] < '0' || name[i] > '9') return false;
        l = l * 10 + (name[i] - '0');
    }
    const std::string rest = name.substr(dot1 + 1);
    const std::string suf_a = ".lora_a";
    const std::string suf_b = ".lora_b";
    std::string stem;
    if (rest.size() > suf_a.size() && rest.compare(rest.size() - suf_a.size(), suf_a.size(), suf_a) == 0) {
        is_a = true;
        stem = rest.substr(0, rest.size() - suf_a.size());
    } else if (rest.size() > suf_b.size() && rest.compare(rest.size() - suf_b.size(), suf_b.size(), suf_b) == 0) {
        is_a = false;
        stem = rest.substr(0, rest.size() - suf_b.size());
    } else {
        return false;
    }
    const std::string w_suf = ".weight";
    if (stem.size() > w_suf.size() && stem.compare(stem.size() - w_suf.size(), w_suf.size(), w_suf) == 0) {
        stem.resize(stem.size() - w_suf.size());
    }
    if (!map_target_name(stem, target)) return false;
    layer = l;
    return true;
}

bool read_tensor_f32(std::ifstream& f, uint64_t data_base, const GgufTensorInfo& ti,
                     std::vector<float>& out, std::string& err) {
    uint64_t elems = 1;
    // Validate against the actual remaining file span before allocating a 3-D tensor.
    f.seekg(0, std::ios::end);
    const auto end = f.tellg();
    if (end < 0 || data_base > (uint64_t) end || ti.offset > (uint64_t) end - data_base) {
        err = "gguf_lora: invalid data offset for " + ti.name;
        return false;
    }
    const uint64_t available = ((uint64_t) end - data_base - ti.offset) / (ti.type == kGgmlTypeF32 ? 4 : 2);
    for (uint32_t d = 0; d < ti.n_dims; ++d) {
        if (!ti.ne[d] || ti.ne[d] > available / elems) {
            err = "gguf_lora: invalid or truncated tensor " + ti.name;
            return false;
        }
        elems *= ti.ne[d];
    }
    out.resize((size_t) elems);
    f.seekg((std::streamoff) (data_base + ti.offset), std::ios::beg);
    if (!f) {
        err = "gguf_lora: seek failed for tensor " + ti.name;
        return false;
    }
    if (ti.type == kGgmlTypeF32) {
        if (!f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) (elems * 4))) {
            err = "gguf_lora: truncated F32 tensor " + ti.name;
            return false;
        }
        return true;
    }
    if (ti.type == kGgmlTypeF16 || ti.type == kGgmlTypeBF16) {
        std::vector<uint16_t> raw((size_t) elems);
        if (!f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) (elems * 2))) {
            err = "gguf_lora: truncated 16-bit tensor " + ti.name;
            return false;
        }
        if (ti.type == kGgmlTypeF16) {
            for (size_t i = 0; i < (size_t) elems; ++i) out[i] = f32_from_f16(raw[i]);
        } else {
            for (size_t i = 0; i < (size_t) elems; ++i) {
                uint32_t bits = ((uint32_t) raw[i]) << 16;
                float fv = 0.0f;
                std::memcpy(&fv, &bits, sizeof(float));
                out[i] = fv;
            }
        }
        return true;
    }
    err = "gguf_lora: unsupported tensor type " + std::to_string(ti.type) + " on " + ti.name +
          " (expected F32, F16, or BF16)";
    return false;
}

uint64_t fnv1a_mix(uint64_t h, const void* data, size_t n) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t) p[i];
        h *= 1099511628211ull;
    }
    return h;
}

// ---- CUDA / HIP Kernels ----
__device__ __forceinline__ float block_reduce_sum_256(float val) {
    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFFu, val, off);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < 8) ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) w += __shfl_down_sync(0xFFFFFFFFu, w, off);
        if (lane == 0) smem[0] = w;
    }
    __syncthreads();
    return smem[0];
}

__global__ void gguf_lora_proj_a_f32_kernel(const float* __restrict__ x, int x_ld,
                                            const float* __restrict__ a, float* __restrict__ tmp,
                                            int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const float* xr = x + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < in_dim; i += blockDim.x) {
        sum += xr[i] * ar[i];
    }
    sum = block_reduce_sum_256(sum);
    if (threadIdx.x == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = sum;
}

__global__ void gguf_lora_proj_a_f16_kernel(const uint16_t* __restrict__ x_f16, int x_ld,
                                            const float* __restrict__ a, float* __restrict__ tmp,
                                            int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const uint16_t* xr = x_f16 + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < in_dim; i += blockDim.x) {
        sum += f32_from_f16(xr[i]) * ar[i];
    }
    sum = block_reduce_sum_256(sum);
    if (threadIdx.x == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = sum;
}

__global__ void gguf_lora_proj_b_add_kernel(const float* __restrict__ tmp, const float* __restrict__ b_eff,
                                            float* __restrict__ y, int y_ld, int out_dim, int rank) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (o >= out_dim) return;
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = b_eff + (size_t) o * (size_t) rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
        acc += tr[r] * br[r];
    }
    y[(size_t) t * (size_t) y_ld + (size_t) o] += acc;
}

__global__ void gguf_f16_to_f32_rows_kernel(const uint16_t* __restrict__ src, int src_ld,
                                            float* __restrict__ dst, int cols, int n_tok) {
    const size_t idx = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t total = (size_t) n_tok * (size_t) cols;
    if (idx >= total) return;
    const int t = (int) (idx / (size_t) cols);
    const int c = (int) (idx - (size_t) t * (size_t) cols);
    dst[idx] = f32_from_f16(src[(size_t) t * (size_t) src_ld + (size_t) c]);
}

__global__ void gguf_gdn_ab_epilogue_kernel(const float* __restrict__ alpha, const float* __restrict__ beta_in,
                                            const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
                                            float* __restrict__ gate_out, float* __restrict__ beta_out,
                                            int n_heads, int n_tok) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tok * n_heads) return;
    const int h = idx % n_heads;
    const float a = alpha[idx] + dt_bias[h];
    const float sp = (a > 20.0f) ? a : log1pf(expf(a));
    gate_out[idx] = sp * ssm_a[h];
    beta_out[idx] = 1.0f / (1.0f + expf(-beta_in[idx]));
}

void free_store(int dev) {
    DeviceStore& st = g_stores[dev];
    if (!st.ready && !st.arena && !st.blas) return;
    int prev = 0;
    (void) cudaGetDevice(&prev);
    if (cudaSetDevice(dev) == cudaSuccess) {
        if (st.arena) (void) cudaFree(st.arena);
        if (st.d_lora_tmp) (void) cudaFree(st.d_lora_tmp);
        if (st.d_q_lora_tmp) (void) cudaFree(st.d_q_lora_tmp);
        if (st.d_sh_lora_tmp) (void) cudaFree(st.d_sh_lora_tmp);
        if (st.d_f16_tmp) (void) cudaFree(st.d_f16_tmp);
        if (st.blas) cublasDestroy(st.blas);
    }
    (void) cudaSetDevice(prev);
    st = DeviceStore{};
}

bool upload_to_current_device(std::string& err) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) {
        err = "gguf_lora: invalid current GPU device";
        return false;
    }
    free_store(dev);
    DeviceStore& st = g_stores[dev];

    size_t total_floats = 0;
    int max_f16_in = 0;
    for (const HostPair& hp : g_host_pairs) {
        total_floats += hp.a.size() + hp.b_eff.size();
        if (hp.target == GgufLoraTarget::kGdnOut || hp.target == GgufLoraTarget::kQsaO ||
            hp.target == GgufLoraTarget::kShDown || hp.target == GgufLoraTarget::kRoutedDown) {
            max_f16_in = std::max(max_f16_in, hp.in_dim);
        }
    }
    if (total_floats == 0) {
        st.ready = true;
        return true;
    }

    std::vector<float> flat(total_floats);
    size_t off = 0;
    struct OffPair {
        size_t a_off;
        size_t b_off;
    };
    std::vector<OffPair> offs(g_host_pairs.size());
    for (size_t i = 0; i < g_host_pairs.size(); ++i) {
        const HostPair& hp = g_host_pairs[i];
        offs[i].a_off = off;
        std::memcpy(flat.data() + off, hp.a.data(), hp.a.size() * sizeof(float));
        off += hp.a.size();
        offs[i].b_off = off;
        std::memcpy(flat.data() + off, hp.b_eff.data(), hp.b_eff.size() * sizeof(float));
        off += hp.b_eff.size();
    }

    auto fail = [&](const char* what, cudaError_t e) -> bool {
        err = std::string("gguf_lora: ") + what + ": " + cudaGetErrorString(e);
        free_store(dev);
        return false;
    };

    cudaError_t ce = cudaMalloc(&st.arena, total_floats * sizeof(float));
    if (ce != cudaSuccess) return fail("cudaMalloc(arena)", ce);
    st.arena_floats = total_floats;
    ce = cudaMemcpy(st.arena, flat.data(), total_floats * sizeof(float), cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) return fail("cudaMemcpy(arena)", ce);

    const size_t tmp_bytes = (size_t) kChunkTok * (size_t) std::max(1, g_pub.max_rank) * sizeof(float);
    ce = cudaMalloc(&st.d_lora_tmp, tmp_bytes);
    if (ce != cudaSuccess) return fail("cudaMalloc(d_lora_tmp)", ce);
    ce = cudaMalloc(&st.d_q_lora_tmp, tmp_bytes);
    if (ce != cudaSuccess) return fail("cudaMalloc(d_q_lora_tmp)", ce);
    ce = cudaMalloc(&st.d_sh_lora_tmp, tmp_bytes);
    if (ce != cudaSuccess) return fail("cudaMalloc(d_sh_lora_tmp)", ce);
    if (max_f16_in > 0) {
        st.max_f16_in_dim = max_f16_in;
        ce = cudaMalloc(&st.d_f16_tmp, (size_t) kChunkTok * (size_t) max_f16_in * sizeof(float));
        if (ce != cudaSuccess) return fail("cudaMalloc(d_f16_tmp)", ce);
    }

    if (cublasCreate(&st.blas) != CUBLAS_STATUS_SUCCESS) {
        st.blas = nullptr;  // fall back to pure kernels
    }

    st.table.assign((size_t) g_pub.n_layers * (size_t) GgufLoraTarget::kCount, GgufLoraPair{});
    for (size_t i = 0; i < g_host_pairs.size(); ++i) {
        const HostPair& hp = g_host_pairs[i];
        const size_t slot = (size_t) hp.layer * (size_t) GgufLoraTarget::kCount + (size_t) hp.target;
        GgufLoraPair& lp = st.table[slot];
        lp.a = st.arena + offs[i].a_off;
        lp.b_eff = st.arena + offs[i].b_off;
        lp.in_dim = hp.in_dim;
        lp.out_dim = hp.out_dim;
        lp.rank = hp.rank;
        lp.experts = (int) (hp.a.size() / hp.rank / hp.in_dim);
    }

    st.ready = true;
    return true;
}

DeviceStore& current_store() {
    int dev = 0;
    (void) cudaGetDevice(&dev);
    if (dev < 0 || dev >= kMaxDevices) dev = 0;
    return g_stores[dev];
}

float* scratch_for(DeviceStore& st, GgufLoraTarget target) {
    if (target == GgufLoraTarget::kQsaQ) return st.d_q_lora_tmp;
    if (target == GgufLoraTarget::kShGate || target == GgufLoraTarget::kShUp || target == GgufLoraTarget::kShDown)
        return st.d_sh_lora_tmp;
    return st.d_lora_tmp;
}

}  // namespace

const GgufLoraAdapter& gguf_lora() { return g_pub; }

void gguf_lora_free() {
    for (int d = 0; d < kMaxDevices; ++d) free_store(d);
    g_host_pairs.clear();
    g_pub = GgufLoraAdapter{};
}

bool gguf_lora_load(const std::string& gguf_path, float scale, const core::ModelGeometry& geometry,
                    std::string& summary, std::string& err) {
    gguf_lora_free();
    if (gguf_path.empty()) {
        err = "gguf_lora: empty path";
        return false;
    }
    const int64_t n_layers = geometry.n_layers;
    if (n_layers <= 0) {
        err = "gguf_lora: invalid n_layers";
        return false;
    }

    BinReader rd(gguf_path);
    if (!rd.ok) {
        err = "gguf_lora: cannot open " + gguf_path;
        return false;
    }

    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd.read_val(magic) || !rd.read_val(version) || !rd.read_val(n_tensors) || !rd.read_val(n_kv)) {
        err = "gguf_lora: truncated header in " + gguf_path;
        return false;
    }
    if (magic != kGgufMagic || (version != 2 && version != 3)) {
        err = "gguf_lora: not a valid GGUF v2/v3 file: " + gguf_path;
        return false;
    }

    std::string general_type, adapter_type;
    float global_alpha = 0.0f;
    uint32_t alignment = 32;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!rd.read_str(key) || !rd.read_val(vtype)) {
            err = "gguf_lora: corrupted metadata KV in " + gguf_path;
            return false;
        }
        if (key == "general.type" && vtype == 8) {
            if (!rd.read_str(general_type)) { err = "gguf_lora: bad general.type"; return false; }
        } else if (key == "adapter.type" && vtype == 8) {
            if (!rd.read_str(adapter_type)) { err = "gguf_lora: bad adapter.type"; return false; }
        } else if (key == "adapter.lora.alpha") {
            if (!rd.read_number_as_float(vtype, global_alpha)) { err = "gguf_lora: bad adapter.lora.alpha"; return false; }
        } else if (key == "general.alignment" && (vtype == 4 || vtype == 5)) {
            uint32_t a = 32;
            if (!rd.read_val(a)) { err = "gguf_lora: bad general.alignment"; return false; }
            if (a > 0) alignment = a;
        } else {
            if (!rd.skip_gguf_value(vtype)) {
                err = "gguf_lora: failed skipping metadata key '" + key + "'";
                return false;
            }
        }
    }

    if (!general_type.empty() && general_type != "adapter") {
        err = "gguf_lora: '" + gguf_path + "' has general.type='" + general_type + "' (expected 'adapter')";
        return false;
    }
    if (!adapter_type.empty() && adapter_type != "lora") {
        err = "gguf_lora: '" + gguf_path + "' has adapter.type='" + adapter_type + "' (expected 'lora')";
        return false;
    }

    std::vector<GgufTensorInfo> infos;
    infos.reserve((size_t) n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensorInfo ti;
        if (!rd.read_str(ti.name) || !rd.read_val(ti.n_dims) || ti.n_dims == 0 || ti.n_dims > 4) {
            err = "gguf_lora: invalid tensor header in " + gguf_path;
            return false;
        }
        for (uint32_t d = 0; d < ti.n_dims; ++d) {
            if (!rd.read_val(ti.ne[d])) {
                err = "gguf_lora: truncated tensor dims for " + ti.name;
                return false;
            }
        }
        if (!rd.read_val(ti.type) || !rd.read_val(ti.offset)) {
            err = "gguf_lora: truncated tensor meta for " + ti.name;
            return false;
        }
        infos.push_back(std::move(ti));
    }

    const uint64_t pos_after = (uint64_t) rd.f.tellg();
    const uint64_t data_base = ((pos_after + (uint64_t) alignment - 1ull) / (uint64_t) alignment) * (uint64_t) alignment;

    if (std::fabs(scale) < 1e-8f) {
        summary = "scale=0 (disabled), tensors=" + std::to_string(n_tensors);
        return true;
    }

    struct RawKey {
        int64_t layer;
        int target;
        bool operator<(const RawKey& o) const {
            return layer != o.layer ? layer < o.layer : target < o.target;
        }
    };
    struct PairIdx {
        int a_idx = -1;
        int b_idx = -1;
    };
    std::map<RawKey, PairIdx> pairs_map;
    int skipped = 0;

    for (int i = 0; i < (int) infos.size(); ++i) {
        int64_t layer = -1;
        GgufLoraTarget target = GgufLoraTarget::kCount;
        bool is_a = false;
        if (!parse_lora_tensor_name(infos[(size_t) i].name, layer, target, is_a)) {
            ++skipped;
            continue;
        }
        if (layer < 0 || layer >= n_layers) {
            err = "gguf_lora: tensor '" + infos[(size_t) i].name + "' layer " + std::to_string(layer) +
                  " out of range [0, " + std::to_string(n_layers) + ")";
            return false;
        }
        PairIdx& p = pairs_map[{layer, (int) target}];
        if (is_a) p.a_idx = i;
        else p.b_idx = i;
    }

    if (pairs_map.empty()) {
        err = "gguf_lora: no supported LoRA tensors found in " + gguf_path;
        return false;
    }

    g_pub.n_layers = n_layers;
    g_pub.scale = scale;
    g_pub.alpha = global_alpha;
    g_pub.path = gguf_path;
    g_pub.present_mask.assign((size_t) n_layers * (size_t) GgufLoraTarget::kCount, 0);
    g_pub.gdn_layer_mask.assign((size_t) n_layers, 0);
    g_pub.gdn_ab_layer_mask.assign((size_t) n_layers, 0);
    g_pub.qsa_layer_mask.assign((size_t) n_layers, 0);
    g_pub.sh_layer_mask.assign((size_t) n_layers, 0);

    int max_rank = 0;
    int64_t min_layer = n_layers, max_layer = -1;
    size_t total_params = 0;

    for (const auto& kv : pairs_map) {
        if (kv.second.a_idx < 0 || kv.second.b_idx < 0) {
            err = "gguf_lora: unpaired lora_a/lora_b at layer " + std::to_string(kv.first.layer);
            gguf_lora_free();
            return false;
        }
        const GgufTensorInfo& ta = infos[(size_t) kv.second.a_idx];
        const GgufTensorInfo& tb = infos[(size_t) kv.second.b_idx];
        const auto target = static_cast<GgufLoraTarget>(kv.first.target);
        const bool routed = target == GgufLoraTarget::kRoutedDown;
        const uint32_t dims = routed ? 3 : 2;
        if (routed && (ta.n_dims != 3 || tb.n_dims != 3 || ta.ne[2] != (uint64_t) geometry.n_expert || tb.ne[2] != ta.ne[2])) {
            err = "gguf_lora: expected " + std::to_string(geometry.n_expert) + " experts for " + ta.name + " and " + tb.name;
            gguf_lora_free();
            return false;
        }
        if (ta.n_dims != dims || tb.n_dims != dims || ta.ne[1] != tb.ne[0] || ta.ne[1] == 0 || ta.ne[1] > INT32_MAX) {
            err = "gguf_lora: incompatible LoRA shapes for " + ta.name + " [" + std::to_string(ta.ne[0]) + "," +
                  std::to_string(ta.ne[1]) + "] vs " + tb.name + " [" + std::to_string(tb.ne[0]) + "," +
                  std::to_string(tb.ne[1]) + "]";
            gguf_lora_free();
            return false;
        }

        // The GPU kernels use the base model's strides. Check both projections before uploading.
        const auto& g = geometry;
        int64_t input = g.n_embd;
        int64_t output = g.n_embd;
        switch (target) {
            case GgufLoraTarget::kGdnQkv: output = g.ssm_conv_channels; break;
            case GgufLoraTarget::kGdnZ: output = g.ssm_value_dim; break;
            case GgufLoraTarget::kGdnA:
            case GgufLoraTarget::kGdnB: output = g.ssm_v_heads; break;
            case GgufLoraTarget::kGdnOut: input = g.ssm_value_dim; break;
            case GgufLoraTarget::kQsaQ: output = g.n_head * 2 * g.head_dim; break;
            case GgufLoraTarget::kQsaK:
            case GgufLoraTarget::kQsaV: output = g.n_head_kv * g.head_dim; break;
            case GgufLoraTarget::kQsaO: input = g.n_head * g.head_dim; break;
            case GgufLoraTarget::kMoeGate: output = g.n_expert; break;
            case GgufLoraTarget::kShGate:
            case GgufLoraTarget::kShUp: output = g.n_ff_shexp; break;
            case GgufLoraTarget::kShDown: input = g.n_ff_shexp; break;
            case GgufLoraTarget::kRoutedDown: input = g.n_ff; break;
            case GgufLoraTarget::kCount: break;
        }
        const bool attention = (kv.first.layer + 1) % g.qsa_interval == 0;
        const bool wrong_layer = (target <= GgufLoraTarget::kGdnOut && attention) ||
            (target >= GgufLoraTarget::kQsaQ && target <= GgufLoraTarget::kQsaO && !attention);
        if (wrong_layer || ta.ne[0] != uint64_t(input) || tb.ne[1] != uint64_t(output)) {
            err = "gguf_lora: " + ta.name + " does not match this base model. Choose an adapter trained for it.";
            gguf_lora_free();
            return false;
        }

        HostPair hp;
        hp.layer = kv.first.layer;
        hp.target = (GgufLoraTarget) kv.first.target;
        hp.in_dim = (int) ta.ne[0];
        hp.rank = (int) ta.ne[1];
        hp.out_dim = (int) tb.ne[1];
        hp.alpha = (global_alpha > 0.0f) ? global_alpha : (float) hp.rank;

        if (!read_tensor_f32(rd.f, data_base, ta, hp.a, err) ||
            !read_tensor_f32(rd.f, data_base, tb, hp.b_eff, err)) {
            gguf_lora_free();
            return false;
        }

        const float eff_scale = scale * (hp.alpha / (float) hp.rank);
        for (float& v : hp.b_eff) v *= eff_scale;

        max_rank = std::max(max_rank, hp.rank);
        min_layer = std::min(min_layer, hp.layer);
        max_layer = std::max(max_layer, hp.layer);
        total_params += hp.a.size() + hp.b_eff.size();

        const size_t slot = (size_t) hp.layer * (size_t) GgufLoraTarget::kCount + (size_t) hp.target;
        g_pub.present_mask[slot] = 1;
        if (hp.target == GgufLoraTarget::kGdnQkv || hp.target == GgufLoraTarget::kGdnZ ||
            hp.target == GgufLoraTarget::kGdnA || hp.target == GgufLoraTarget::kGdnB ||
            hp.target == GgufLoraTarget::kGdnOut) {
            g_pub.gdn_layer_mask[(size_t) hp.layer] = 1;
        }
        if (hp.target == GgufLoraTarget::kGdnA || hp.target == GgufLoraTarget::kGdnB) {
            g_pub.gdn_ab_layer_mask[(size_t) hp.layer] = 1;
        }
        if (hp.target == GgufLoraTarget::kQsaQ || hp.target == GgufLoraTarget::kQsaK ||
            hp.target == GgufLoraTarget::kQsaV || hp.target == GgufLoraTarget::kQsaO) {
            g_pub.qsa_layer_mask[(size_t) hp.layer] = 1;
        }
        if (hp.target == GgufLoraTarget::kShGate || hp.target == GgufLoraTarget::kShUp ||
            hp.target == GgufLoraTarget::kShDown) {
            g_pub.sh_layer_mask[(size_t) hp.layer] = 1;
        }

        if (routed) {
            if (g_pub.routed_cpu.empty()) g_pub.routed_cpu.resize((size_t) n_layers);
            // Moving the vectors into g_host_pairs preserves the underlying allocations.
            g_pub.routed_cpu[(size_t) hp.layer] = {hp.a.data(), hp.b_eff.data(), hp.in_dim, hp.out_dim, hp.rank, (int) g.n_expert};
        }
        g_host_pairs.push_back(std::move(hp));
    }

    g_pub.max_rank = max_rank;
    g_pub.pair_count = (int) g_host_pairs.size();
    uint64_t h = 14695981039346656037ull;
    h = fnv1a_mix(h, gguf_path.data(), gguf_path.size());
    h = fnv1a_mix(h, &scale, sizeof(scale));
    h = fnv1a_mix(h, &global_alpha, sizeof(global_alpha));
    h = fnv1a_mix(h, &n_tensors, sizeof(n_tensors));
    // Invalidate prefix caches made when routed pairs were silently skipped.
    if (!g_pub.routed_cpu.empty()) h = fnv1a_mix(h, &g_pub.pair_count, sizeof(g_pub.pair_count));
    g_pub.cache_key = h ? h : 1ull;

    if (!upload_to_current_device(err)) {
        gguf_lora_free();
        return false;
    }

    g_pub.active = true;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%d pairs, layers %lld..%lld, rank<=%d, alpha=%.1f, scale=%.2f, %.1f MiB FP32%s",
                  g_pub.pair_count, (long long) min_layer, (long long) max_layer, max_rank,
                  global_alpha > 0.0f ? global_alpha : (float) max_rank, scale,
                  (double) (total_params * sizeof(float)) / (1024.0 * 1024.0),
                  skipped > 0 ? " (unmatched tensors skipped)" : "");
    summary = buf;
    return true;
}

bool gguf_lora_replicate(std::string& err) {
    if (!g_pub.active) return true;
    return upload_to_current_device(err);
}

void gguf_lora_add(const float* x, int x_ld, float* y, int y_ld, int64_t layer, GgufLoraTarget target,
                   int n_tok, void* stream) {
    if (!g_pub.active || n_tok <= 0 || layer < 0 || layer >= g_pub.n_layers) return;
    const size_t slot = (size_t) layer * (size_t) GgufLoraTarget::kCount + (size_t) target;
    if (slot >= g_pub.present_mask.size() || !g_pub.present_mask[slot]) return;
    DeviceStore& st = current_store();
    if (!st.ready || slot >= st.table.size()) return;
    const GgufLoraPair& lp = st.table[slot];
    if (!lp.present()) return;

    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    float* tmp = scratch_for(st, target);
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* xp = x + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas) {
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp.rank, nt, lp.in_dim, &one, lp.a, lp.in_dim,
                        xp, x_ld, &zero, tmp, lp.rank);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp.out_dim, nt, lp.rank, &one, lp.b_eff, lp.rank,
                        tmp, lp.rank, &one, yp, y_ld);
        } else {
            gguf_lora_proj_a_f32_kernel<<<dim3((unsigned) lp.rank, (unsigned) nt), 256, 0, cs>>>(
                xp, x_ld, lp.a, tmp, lp.in_dim, lp.rank);
            gguf_lora_proj_b_add_kernel<<<dim3((unsigned) ((lp.out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp.b_eff, yp, y_ld, lp.out_dim, lp.rank);
        }
    }
}

// One block owns one routed entry. The second (PCIe) group may start at a nonzero
// offset. Both lists live on the GPU, including during graph replay.
__global__ void routed_down_kernel(GgufLoraPair pair, const float* hidden, float* out, const int32_t* ids,
                                   const int32_t* dst, const int32_t* starts, const int32_t* groups) {
    if (*groups <= 0) return;
    const int row = starts[0] + blockIdx.x;
    if (row >= (int) gridDim.x || row >= starts[*groups]) return;
    const int slot = dst[row];
    const int id = ids[slot];
    if (id < 0 || id >= pair.experts) return;
    const float* x = hidden + (size_t) row * pair.in_dim;
    float* y = out + (size_t) slot * pair.out_dim;
    const float* a = pair.a + (size_t) id * pair.rank * pair.in_dim;
    const float* b = pair.b_eff + (size_t) id * pair.rank * pair.out_dim;
    for (int r = 0; r < pair.rank; ++r) {
        float dot = 0;
        for (int i = threadIdx.x; i < pair.in_dim; i += 256) dot += a[r * pair.in_dim + i] * x[i];
        const float v = block_reduce_sum_256(dot);
        for (int j = threadIdx.x; j < pair.out_dim; j += 256) y[j] += b[j * pair.rank + r] * v;
        __syncthreads();
    }
}

void gguf_lora_add_grouped(int64_t layer, const float* hidden, float* out, const int32_t* ids,
                           const int32_t* dst, const int32_t* starts, const int32_t* groups, int cap, void* stream) {
    const auto slot = (size_t) layer * (size_t) GgufLoraTarget::kCount + (size_t) GgufLoraTarget::kRoutedDown;
    const auto& st = current_store();
    if (!st.ready || slot >= st.table.size() || !st.table[slot].present()) return;
    routed_down_kernel<<<cap, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        st.table[slot], hidden, out, ids, dst, starts, groups);
}

void gguf_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int64_t layer, GgufLoraTarget target,
                       int n_tok, void* stream, int expert) {
    if (!g_pub.active || n_tok <= 0 || layer < 0 || layer >= g_pub.n_layers) return;
    const size_t slot = (size_t) layer * (size_t) GgufLoraTarget::kCount + (size_t) target;
    if (slot >= g_pub.present_mask.size() || !g_pub.present_mask[slot]) return;
    DeviceStore& st = current_store();
    if (!st.ready || slot >= st.table.size()) return;
    GgufLoraPair lp = st.table[slot];
    if (!lp.present()) return;
    if (target == GgufLoraTarget::kRoutedDown) {
        if (expert < 0 || expert >= lp.experts) return;
        lp = lp.expert(expert);
    }

    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    float* tmp = scratch_for(st, target);
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr && st.d_f16_tmp != nullptr &&
                           lp.in_dim <= st.max_f16_in_dim);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const uint16_t* xp = x_f16 + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas) {
            const size_t total = (size_t) nt * (size_t) lp.in_dim;
            gguf_f16_to_f32_rows_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, cs>>>(
                xp, x_ld, st.d_f16_tmp, lp.in_dim, nt);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp.rank, nt, lp.in_dim, &one, lp.a, lp.in_dim,
                        st.d_f16_tmp, lp.in_dim, &zero, tmp, lp.rank);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp.out_dim, nt, lp.rank, &one, lp.b_eff, lp.rank,
                        tmp, lp.rank, &one, yp, y_ld);
        } else {
            gguf_lora_proj_a_f16_kernel<<<dim3((unsigned) lp.rank, (unsigned) nt), 256, 0, cs>>>(
                xp, x_ld, lp.a, tmp, lp.in_dim, lp.rank);
            gguf_lora_proj_b_add_kernel<<<dim3((unsigned) ((lp.out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp.b_eff, yp, y_ld, lp.out_dim, lp.rank);
        }
    }
}

void gguf_lora_gdn_ab_epilogue(const float* alpha, const float* beta_in, const float* dt_bias, const float* ssm_a,
                               float* gate_out, float* beta_out, int n_heads, int n_tok, void* stream) {
    if (n_tok <= 0 || n_heads <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int total = n_tok * n_heads;
    gguf_gdn_ab_epilogue_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, cs>>>(
        alpha, beta_in, dt_bias, ssm_a, gate_out, beta_out, n_heads, n_tok);
}

}  // namespace strata::kernels
