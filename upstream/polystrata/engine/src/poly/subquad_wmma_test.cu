// src/poly/subquad_wmma_test.cu - Standalone GPU numerical parity, edge-case, 0-ULP HIP/CUDA Graph replay,
// and kernel latency microbenchmark for Phase 1 (#3a) SubQuad WMMA / MMA Tensor-Core Block-Sparse Page Gather.
// Exits 77 when no compatible WMMA/MMA GPU is present so CTest skips cleanly on unsupported hardware.
#include "subquad_wmma.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using strata::poly::launch_subquad_attend_far_wmma;
using strata::poly::query_subquad_wmma_supported;
using strata::poly::subquad_wmma::kBootstrapPages;
using strata::poly::subquad_wmma::kFineGran;
using strata::poly::subquad_wmma::kMaxSplitK;
using strata::poly::subquad_wmma::kMaxSplitQueries;
using strata::poly::subquad_wmma::kMaxTopKPages;
using strata::poly::subquad_wmma::kNumClusters;
using strata::poly::subquad_wmma::kPageTokens;
using strata::poly::subquad_wmma::kWarp;
using strata::poly::subquad_wmma::SqDeviceStepParams;
using strata::poly::subquad_wmma::SqQ4Block;

constexpr int kRefAttnWarps = 4;

void ck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;

    DevBuf() = default;
    explicit DevBuf(size_t n) : count(n) {
        if (n > 0) ck(cudaMalloc(&ptr, n * sizeof(T)), "cudaMalloc");
    }
    ~DevBuf() {
        if (ptr) (void) cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), count(o.count) {
        o.ptr = nullptr;
        o.count = 0;
    }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            if (ptr) (void) cudaFree(ptr);
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }

    void upload(const std::vector<T>& h) {
        if (h.size() > count) throw std::runtime_error("DevBuf::upload overflow");
        if (!h.empty()) {
            ck(cudaMemcpy(ptr, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
        }
    }

    std::vector<T> download(size_t n) const {
        if (n > count) throw std::runtime_error("DevBuf::download overflow");
        std::vector<T> h(n);
        if (n > 0) {
            ck(cudaMemcpy(h.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
        }
        return h;
    }

    void zero() {
        if (ptr && count > 0) ck(cudaMemset(ptr, 0, count * sizeof(T)), "cudaMemset");
    }
};

__device__ __forceinline__ float ref_warp_sum(float x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, kWarp);
    return x;
}

__device__ __forceinline__ float ref_warp_min(float x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) x = fminf(x, __shfl_xor_sync(0xffffffffu, x, o, kWarp));
    return x;
}

__device__ __forceinline__ float ref_warp_max(float x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o, kWarp));
    return x;
}

// Exact Q4_1 quantization kernel matching subquad_gpu.cu::quantize_kv_q4_kernel.
__global__ void ref_quantize_q4_kernel(
    const float* __restrict__ src,
    int stride,
    int n_kv,
    int dim,
    int n_blks,
    int n_tokens,
    SqQ4Block* __restrict__ dst
) {
    const int t = (int) blockIdx.y;
    if (t < 0 || t >= n_tokens) return;
    const int hb = (int) blockIdx.x;
    const int hk = hb / n_blks;
    const int b = hb % n_blks;
    const int lane = (int) threadIdx.x;
    const int col = b * 32 + lane;
    const bool valid = col < dim;

    const float val = valid ? src[(size_t) t * stride + (size_t) hk * dim + col] : 0.0f;
    float vmin = ref_warp_min(valid ? val : INFINITY);
    float vmax = ref_warp_max(valid ? val : -INFINITY);
    if (!isfinite(vmin) || !isfinite(vmax)) {
        vmin = 0.0f;
        vmax = 0.0f;
    }

    const float raw_d = (vmax > vmin) ? ((vmax - vmin) / 15.0f) : 0.0f;
    const half hd = __float2half(raw_d);
    const half hm = __float2half(vmin);
    const float fd = __half2float(hd);
    const float fm = __half2float(hm);
    const float inv_d = (fd > 0.0f) ? (1.0f / fd) : 0.0f;

    int q = 0;
    if (valid && inv_d > 0.0f) {
        q = (int) rintf((val - fm) * inv_d);
        q = max(0, min(15, q));
    }
    const int q_hi = __shfl_down_sync(0xffffffffu, q, 16, kWarp);

    SqQ4Block* out = dst + (((size_t) t * n_kv + hk) * n_blks + b);
    if (lane < 16) out->qs[lane] = (uint8_t) ((q & 0x0F) | ((q_hi & 0x0F) << 4));
    if (lane == 0) {
        out->d = hd;
        out->m = hm;
    }
}

// Exact Scalar FP32 reference kernel matching subquad_gpu.cu::subquad_attend_far_kernel.
template <int KBlks, int VBlks, int GqaTile>
__global__ void __launch_bounds__(kRefAttnWarps * kWarp) ref_subquad_attend_far_scalar_kernel(
    const float* __restrict__ q_span,
    const SqQ4Block* __restrict__ k_q4,
    const SqQ4Block* __restrict__ v_q4,
    const int32_t* __restrict__ cluster_counts,
    const float* __restrict__ cluster_k_mean,
    const float* __restrict__ cluster_k_var,
    const float* __restrict__ cluster_v_mean,
    const int32_t* __restrict__ route_ref_fi,
    const int32_t* __restrict__ routed_horizon_pages,
    const int32_t* __restrict__ sel_pages_all,
    const int32_t* __restrict__ n_sel_all,
    const uint32_t* __restrict__ sel_cluster_counts_all,
    int64_t span_pos0,
    int n_queries_span,
    int local_window,
    int gpu_len,
    int max_gpu_tokens,
    int committed_pages,
    int n_head,
    int n_kv,
    int gqa_tiles_per_kv,
    int k_dim,
    int v_dim,
    int k_blks,
    int v_blks,
    int anchor_pages,
    int split_k,
    float scale,
    float softcap,
    bool uniform_horizon,
    bool block_context_only,
    const long long* __restrict__ d_at,
    const SqDeviceStepParams* __restrict__ d_params,
    float* __restrict__ far_out_span,
    float* __restrict__ far_ml_span
) {
    __shared__ float sm_m[kRefAttnWarps];
    __shared__ float sm_l[kRefAttnWarps];
    __shared__ float sm_o[kRefAttnWarps][VBlks * kWarp];

    if (d_params) {
        committed_pages = d_params->committed_pages;
        anchor_pages = d_params->eff_anchors;
    }
    if (d_at) {
        span_pos0 = (int64_t) d_at[0];
        const int64_t dyn_end = span_pos0 + (block_context_only ? 0 : (int64_t) n_queries_span);
        gpu_len = (int) min<int64_t>((int64_t) max_gpu_tokens, max<int64_t>(0, dyn_end));
    }

    const int group_size = n_head / n_kv;
    const int hk = (int) blockIdx.x / gqa_tiles_per_kv;
    const int g0 = ((int) blockIdx.x % gqa_tiles_per_kv) * GqaTile;
    const int n_g = min(GqaTile, group_size - g0);
    const int hq_base = hk * group_size + g0;
    const int qi = (int) blockIdx.y;
    const int sk = (int) blockIdx.z;

    const int tid = (int) threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int global_warp = sk * kRefAttnWarps + warp_id;
    const int total_warps = split_k * kRefAttnWarps;
    const size_t split_rows = (size_t) n_queries_span * (size_t) n_head;

    const int64_t q_pos = uniform_horizon ? span_pos0 : (span_pos0 + qi);
    const int fe_i = (q_pos + 1 > local_window) ? (int) min<int64_t>(q_pos + 1 - local_window, gpu_len) : 0;
    if (fe_i <= 0) {
        for (int gh = 0; gh < n_g; ++gh) {
            const size_t row_idx = (size_t) sk * split_rows + (size_t) qi * n_head + (hq_base + gh);
            float* dst_out = far_out_span + row_idx * (size_t) v_dim;
            float* dst_ml = far_ml_span + 2 * row_idx;
            for (int d = tid; d < v_dim; d += (int) blockDim.x) dst_out[d] = 0.0f;
            if (tid == 0) {
                dst_ml[0] = -INFINITY;
                dst_ml[1] = 0.0f;
            }
        }
        return;
    }

    float q_reg[GqaTile][KBlks];
#pragma unroll
    for (int gh = 0; gh < GqaTile; ++gh) {
        const float* qr = (gh < n_g) ? (q_span + ((size_t) qi * n_head + (hq_base + gh)) * (size_t) k_dim) : nullptr;
#pragma unroll
        for (int b = 0; b < KBlks; ++b) {
            const int col = b * 32 + lane;
            q_reg[gh][b] = (qr && b < k_blks && col < k_dim) ? qr[col] : 0.0f;
        }
    }

    float m_w[GqaTile];
    float l_w[GqaTile];
    float o_w[GqaTile][VBlks];
#pragma unroll
    for (int gh = 0; gh < GqaTile; ++gh) {
        m_w[gh] = -INFINITY;
        l_w[gh] = 0.0f;
#pragma unroll
        for (int b = 0; b < VBlks; ++b) o_w[gh][b] = 0.0f;
    }

    const int byte_idx = lane & 15;
    const int shift = (lane & 16) >> 2;

    auto attend_token = [&](int tok) {
        const SqQ4Block* kb = k_q4 + ((size_t) tok * n_kv + hk) * (size_t) k_blks;
        float dot[GqaTile];
#pragma unroll
        for (int gh = 0; gh < GqaTile; ++gh) dot[gh] = 0.0f;

#pragma unroll
        for (int b = 0; b < KBlks; ++b) {
            if (b < k_blks) {
                const SqQ4Block& blk = kb[b];
                const int nib = (blk.qs[byte_idx] >> shift) & 0x0F;
                const float kv = __half2float(blk.m) + (float) nib * __half2float(blk.d);
#pragma unroll
                for (int gh = 0; gh < GqaTile; ++gh) dot[gh] += q_reg[gh][b] * kv;
            }
        }

        float alpha[GqaTile];
        float beta[GqaTile];
#pragma unroll
        for (int gh = 0; gh < GqaTile; ++gh) {
            if (gh < n_g) {
                float s = ref_warp_sum(dot[gh]) * scale;
                if (softcap > 0.0f) s = softcap * tanhf(s / softcap);
                const float m_new = fmaxf(m_w[gh], s);
                alpha[gh] = (m_w[gh] == -INFINITY) ? 0.0f : expf(m_w[gh] - m_new);
                beta[gh] = expf(s - m_new);
                l_w[gh] = l_w[gh] * alpha[gh] + beta[gh];
                m_w[gh] = m_new;
            }
        }

        const SqQ4Block* vb = v_q4 + ((size_t) tok * n_kv + hk) * (size_t) v_blks;
#pragma unroll
        for (int b = 0; b < VBlks; ++b) {
            if (b < v_blks) {
                const SqQ4Block& blk = vb[b];
                const int nib = (blk.qs[byte_idx] >> shift) & 0x0F;
                const int col = b * 32 + lane;
                const float vv = (col < v_dim) ? (__half2float(blk.m) + (float) nib * __half2float(blk.d)) : 0.0f;
#pragma unroll
                for (int gh = 0; gh < GqaTile; ++gh) {
                    if (gh < n_g) o_w[gh][b] = o_w[gh][b] * alpha[gh] + beta[gh] * vv;
                }
            }
        }
    };

    const int fi = qi / kFineGran;
    const int ref_fi = route_ref_fi[(size_t) fi * n_kv + hk];
    const size_t rfhk = (size_t) ref_fi * n_kv + hk;
    const int horizon_pages = routed_horizon_pages[rfhk];
    const int anc_tok_end = min(anchor_pages, horizon_pages) * kPageTokens;
    const int bridge_start = horizon_pages * kPageTokens;

    for (int t = global_warp; t < anc_tok_end; t += total_warps) attend_token(t);

    const int n_sel = n_sel_all[rfhk];
    const int32_t* sel_pages = sel_pages_all + rfhk * kMaxTopKPages;
    const int total_sel_toks = n_sel * kPageTokens;
    for (int idx = global_warp; idx < total_sel_toks; idx += total_warps) {
        const int pid = sel_pages[idx >> 4];
        attend_token((pid << 4) + (idx & 15));
    }

    for (int t = bridge_start + global_warp; t < fe_i; t += total_warps) attend_token(t);

    if (committed_pages >= kBootstrapPages && cluster_counts != nullptr) {
        const uint32_t* sel_cc = sel_cluster_counts_all + rfhk * kNumClusters;
        const float scale_sq = scale * scale;
        for (int m = global_warp; m < kNumClusters; m += total_warps) {
            const int tot_p = cluster_counts[hk * kNumClusters + m];
            const int sel_p = (int) sel_cc[m];
            if (tot_p <= sel_p) continue;

            const float log_u = logf((float) ((tot_p - sel_p) * kPageTokens));
            const float* km = cluster_k_mean + ((size_t) hk * kNumClusters + m) * k_dim;
            const float* kv_var = cluster_k_var + ((size_t) hk * kNumClusters + m) * k_dim;
            const float* vm = cluster_v_mean + ((size_t) hk * kNumClusters + m) * v_dim;

            float raw_mu[GqaTile];
            float raw_var[GqaTile];
#pragma unroll
            for (int gh = 0; gh < GqaTile; ++gh) {
                raw_mu[gh] = 0.0f;
                raw_var[gh] = 0.0f;
            }
#pragma unroll
            for (int b = 0; b < KBlks; ++b) {
                const int col = b * 32 + lane;
                if (b < k_blks && col < k_dim) {
                    const float km_c = km[col];
                    const float kv_c = kv_var[col];
#pragma unroll
                    for (int gh = 0; gh < GqaTile; ++gh) {
                        const float qv = q_reg[gh][b];
                        raw_mu[gh] += qv * km_c;
                        raw_var[gh] += (qv * qv) * kv_c;
                    }
                }
            }

            float alpha[GqaTile];
            float beta[GqaTile];
#pragma unroll
            for (int gh = 0; gh < GqaTile; ++gh) {
                if (gh < n_g) {
                    const float mu_s = ref_warp_sum(raw_mu[gh]) * scale;
                    const float var_s = ref_warp_sum(raw_var[gh]) * scale_sq;
                    float mu_dot = mu_s;
                    float deriv_sq = 1.0f;
                    if (softcap > 0.0f) {
                        const float th = tanhf(mu_s / softcap);
                        const float sech2 = 1.0f - th * th;
                        mu_dot = softcap * th;
                        deriv_sq = sech2 * sech2;
                    }
                    const float jensen = fminf(4.5f, fmaxf(0.0f, 0.5f * var_s * deriv_sq));
                    const float lz = log_u + mu_dot + jensen;
                    const float m_new = fmaxf(m_w[gh], lz);
                    alpha[gh] = (m_w[gh] == -INFINITY) ? 0.0f : expf(m_w[gh] - m_new);
                    beta[gh] = expf(lz - m_new);
                    l_w[gh] = l_w[gh] * alpha[gh] + beta[gh];
                    m_w[gh] = m_new;
                }
            }

#pragma unroll
            for (int b = 0; b < VBlks; ++b) {
                const int col = b * 32 + lane;
                const float vv = (b < v_blks && col < v_dim) ? vm[col] : 0.0f;
#pragma unroll
                for (int gh = 0; gh < GqaTile; ++gh) {
                    if (gh < n_g) o_w[gh][b] = o_w[gh][b] * alpha[gh] + beta[gh] * vv;
                }
            }
        }
    }

    for (int gh = 0; gh < n_g; ++gh) {
        if (lane == 0) {
            sm_m[warp_id] = m_w[gh];
            sm_l[warp_id] = l_w[gh];
        }
#pragma unroll
        for (int b = 0; b < VBlks; ++b) {
            const int col = b * 32 + lane;
            if (b < v_blks && col < v_dim) sm_o[warp_id][col] = o_w[gh][b];
        }
        __syncthreads();

        const size_t row_idx = (size_t) sk * split_rows + (size_t) qi * n_head + (hq_base + gh);
        float* dst_out = far_out_span + row_idx * (size_t) v_dim;
        float* dst_ml = far_ml_span + 2 * row_idx;

        float m_tot = -INFINITY;
#pragma unroll
        for (int w = 0; w < kRefAttnWarps; ++w) m_tot = fmaxf(m_tot, sm_m[w]);

        if (!isfinite(m_tot)) {
            for (int d = tid; d < v_dim; d += (int) blockDim.x) dst_out[d] = 0.0f;
            if (tid == 0) {
                dst_ml[0] = -INFINITY;
                dst_ml[1] = 0.0f;
            }
        } else {
            float w_scale[kRefAttnWarps];
            float l_tot = 0.0f;
#pragma unroll
            for (int w = 0; w < kRefAttnWarps; ++w) {
                w_scale[w] = (sm_m[w] == -INFINITY) ? 0.0f : expf(sm_m[w] - m_tot);
                l_tot += sm_l[w] * w_scale[w];
            }
            const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            for (int d = tid; d < v_dim; d += (int) blockDim.x) {
                float acc = 0.0f;
#pragma unroll
                for (int w = 0; w < kRefAttnWarps; ++w) acc += w_scale[w] * sm_o[w][d];
                dst_out[d] = acc * inv_l;
            }
            if (tid == 0) {
                dst_ml[0] = m_tot;
                dst_ml[1] = l_tot;
            }
        }
        __syncthreads();
    }
}

__global__ void ref_subquad_reduce_splits_kernel(
    const float* __restrict__ split_out,
    const float* __restrict__ split_ml,
    int split_rows,
    int v_dim,
    int split_k,
    float* __restrict__ far_out,
    float* __restrict__ far_ml
) {
    const int row = (int) blockIdx.x;
    if (row >= split_rows) return;
    const int tid = (int) threadIdx.x;

    float m_tot = -INFINITY;
    float ms[kMaxSplitK];
    float ls[kMaxSplitK];
    for (int sk = 0; sk < split_k; ++sk) {
        const size_t idx = (size_t) sk * split_rows + row;
        ms[sk] = split_ml[2 * idx + 0];
        ls[sk] = split_ml[2 * idx + 1];
        m_tot = fmaxf(m_tot, ms[sk]);
    }

    float* dst_out = far_out + (size_t) row * v_dim;
    float* dst_ml = far_ml + 2 * (size_t) row;
    if (!isfinite(m_tot)) {
        for (int d = tid; d < v_dim; d += (int) blockDim.x) dst_out[d] = 0.0f;
        if (tid == 0) {
            dst_ml[0] = -INFINITY;
            dst_ml[1] = 0.0f;
        }
        return;
    }

    float ws[kMaxSplitK];
    float l_tot = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        ws[sk] = (isfinite(ms[sk]) && ls[sk] > 0.0f) ? (ls[sk] * expf(ms[sk] - m_tot)) : 0.0f;
        l_tot += ws[sk];
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    for (int d = tid; d < v_dim; d += (int) blockDim.x) {
        float acc = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) {
            if (ws[sk] > 0.0f) {
                acc += ws[sk] * split_out[((size_t) sk * split_rows + row) * v_dim + d];
            }
        }
        dst_out[d] = acc * inv_l;
    }
    if (tid == 0) {
        dst_ml[0] = m_tot;
        dst_ml[1] = l_tot;
    }
}

void launch_ref_scalar(
    const float* q_span,
    const SqQ4Block* k_q4,
    const SqQ4Block* v_q4,
    const int32_t* cluster_counts,
    const float* cluster_k_mean,
    const float* cluster_k_var,
    const float* cluster_v_mean,
    const int32_t* route_ref_fi,
    const int32_t* routed_horizon_pages,
    const int32_t* sel_pages_all,
    const int32_t* n_sel_all,
    const uint32_t* sel_cluster_counts_all,
    int64_t span_pos0,
    int span_q,
    int local_window,
    int gpu_len,
    int max_gpu_tokens,
    int committed_pages,
    int n_head,
    int n_kv,
    int k_dim,
    int v_dim,
    int anchor_pages,
    float scale,
    float softcap,
    bool uniform_horizon,
    bool block_context_only,
    const long long* d_at,
    const SqDeviceStepParams* d_params,
    float* out_span,
    float* ml_span,
    float* d_split_out,
    float* d_split_ml,
    cudaStream_t st = nullptr
) {
    const int k_blks = (k_dim + 31) / 32;
    const int v_blks = (v_dim + 31) / 32;
    const int group_size = n_head / n_kv;
    const int gqa_tile = (k_blks > 8 || v_blks > 8) ? 2 : 4;
    const int gqa_tiles_per_kv = (group_size + gqa_tile - 1) / gqa_tile;
    const int base_blocks = n_kv * gqa_tiles_per_kv * span_q;

    int split_k = 1;
    if (d_split_out && d_split_ml && span_q <= kMaxSplitQueries && base_blocks < 64) {
        split_k = std::min(kMaxSplitK, std::max(1, 64 / std::max(1, base_blocks)));
    }

    float* dst_o = (split_k == 1) ? out_span : d_split_out;
    float* dst_m = (split_k == 1) ? ml_span : d_split_ml;
    const dim3 grid((unsigned) (n_kv * gqa_tiles_per_kv), (unsigned) span_q, (unsigned) split_k);
    constexpr int kBlk = kRefAttnWarps * kWarp;

    if (k_blks <= 2 && v_blks <= 2) {
        ref_subquad_attend_far_scalar_kernel<2, 2, 4><<<grid, kBlk, 0, st>>>(
            q_span, k_q4, v_q4, cluster_counts, cluster_k_mean, cluster_k_var, cluster_v_mean,
            route_ref_fi, routed_horizon_pages, sel_pages_all, n_sel_all, sel_cluster_counts_all,
            span_pos0, span_q, local_window, gpu_len, max_gpu_tokens, committed_pages,
            n_head, n_kv, gqa_tiles_per_kv, k_dim, v_dim, k_blks, v_blks,
            anchor_pages, split_k, scale, softcap, uniform_horizon, block_context_only,
            d_at, d_params, dst_o, dst_m);
    } else if (k_blks <= 4 && v_blks <= 4) {
        ref_subquad_attend_far_scalar_kernel<4, 4, 4><<<grid, kBlk, 0, st>>>(
            q_span, k_q4, v_q4, cluster_counts, cluster_k_mean, cluster_k_var, cluster_v_mean,
            route_ref_fi, routed_horizon_pages, sel_pages_all, n_sel_all, sel_cluster_counts_all,
            span_pos0, span_q, local_window, gpu_len, max_gpu_tokens, committed_pages,
            n_head, n_kv, gqa_tiles_per_kv, k_dim, v_dim, k_blks, v_blks,
            anchor_pages, split_k, scale, softcap, uniform_horizon, block_context_only,
            d_at, d_params, dst_o, dst_m);
    } else {
        ref_subquad_attend_far_scalar_kernel<8, 8, 4><<<grid, kBlk, 0, st>>>(
            q_span, k_q4, v_q4, cluster_counts, cluster_k_mean, cluster_k_var, cluster_v_mean,
            route_ref_fi, routed_horizon_pages, sel_pages_all, n_sel_all, sel_cluster_counts_all,
            span_pos0, span_q, local_window, gpu_len, max_gpu_tokens, committed_pages,
            n_head, n_kv, gqa_tiles_per_kv, k_dim, v_dim, k_blks, v_blks,
            anchor_pages, split_k, scale, softcap, uniform_horizon, block_context_only,
            d_at, d_params, dst_o, dst_m);
    }

    if (split_k > 1) {
        const int split_rows = span_q * n_head;
        ref_subquad_reduce_splits_kernel<<<split_rows, 128, 0, st>>>(
            d_split_out, d_split_ml, split_rows, v_dim, split_k, out_span, ml_span);
    }
}

struct TestConfig {
    const char* name;
    int total_tokens;
    int committed_pages;
    int64_t span_pos0;
    int span_q;
    int local_window;
    int n_head;
    int n_kv;
    int k_dim;
    int v_dim;
    int anchor_pages;
    int top_k_pages;
    float softcap;
    bool uniform_horizon;
    bool block_context_only;
    bool adaptive_ref_reuse;
    bool use_split_workspace;
};

struct ParityMetrics {
    double min_cos = 1.0;
    double mean_cos = 0.0;
    float max_out_diff = 0.0f;
    float max_lse_diff = 0.0f;
    float max_m_diff = 0.0f;
    bool any_nan = false;
    int zero_fe_rows = 0;
    int active_rows = 0;
};

struct BuiltScenario {
    int total_tokens = 0;
    int n_head = 0;
    int n_kv = 0;
    int k_dim = 0;
    int v_dim = 0;
    int k_blks = 0;
    int v_blks = 0;
    int n_fine = 0;

    DevBuf<float> d_q;
    DevBuf<SqQ4Block> d_k_q4;
    DevBuf<SqQ4Block> d_v_q4;
    DevBuf<int32_t> d_cluster_counts;
    DevBuf<float> d_cluster_k_mean;
    DevBuf<float> d_cluster_k_var;
    DevBuf<float> d_cluster_v_mean;
    DevBuf<int32_t> d_route_ref_fi;
    DevBuf<int32_t> d_routed_horizon;
    DevBuf<int32_t> d_sel_pages;
    DevBuf<int32_t> d_n_sel;
    DevBuf<uint32_t> d_sel_cc;
    DevBuf<float> d_split_out;
    DevBuf<float> d_split_ml;
};

BuiltScenario build_scenario(const TestConfig& cfg, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist_q(-1.1f, 1.1f);
    std::uniform_real_distribution<float> dist_kv(-1.3f, 1.3f);

    BuiltScenario s;
    s.total_tokens = cfg.total_tokens;
    s.n_head = cfg.n_head;
    s.n_kv = cfg.n_kv;
    s.k_dim = cfg.k_dim;
    s.v_dim = cfg.v_dim;
    s.k_blks = (cfg.k_dim + 31) / 32;
    s.v_blks = (cfg.v_dim + 31) / 32;
    s.n_fine = (cfg.span_q + kFineGran - 1) / kFineGran;

    std::vector<float> h_q((size_t) cfg.span_q * cfg.n_head * cfg.k_dim);
    for (float& x : h_q) x = dist_q(rng);
    s.d_q = DevBuf<float>(h_q.size());
    s.d_q.upload(h_q);

    // Quantize realistic FP32 K and V caches into GPU Q4_1 blocks.
    std::vector<float> h_k((size_t) cfg.total_tokens * cfg.n_kv * cfg.k_dim);
    std::vector<float> h_v((size_t) cfg.total_tokens * cfg.n_kv * cfg.v_dim);
    for (float& x : h_k) x = dist_kv(rng);
    for (float& x : h_v) x = dist_kv(rng);

    {
        s.d_k_q4 = DevBuf<SqQ4Block>((size_t) cfg.total_tokens * cfg.n_kv * s.k_blks);
        DevBuf<float> tmp_k(h_k.size());
        tmp_k.upload(h_k);
        ref_quantize_q4_kernel<<<dim3((unsigned) (cfg.n_kv * s.k_blks), (unsigned) cfg.total_tokens, 1), kWarp>>>(
            tmp_k.ptr, cfg.n_kv * cfg.k_dim, cfg.n_kv, cfg.k_dim, s.k_blks, cfg.total_tokens, s.d_k_q4.ptr);
        ck(cudaDeviceSynchronize(), "quantize k");
    }
    {
        s.d_v_q4 = DevBuf<SqQ4Block>((size_t) cfg.total_tokens * cfg.n_kv * s.v_blks);
        DevBuf<float> tmp_v(h_v.size());
        tmp_v.upload(h_v);
        ref_quantize_q4_kernel<<<dim3((unsigned) (cfg.n_kv * s.v_blks), (unsigned) cfg.total_tokens, 1), kWarp>>>(
            tmp_v.ptr, cfg.n_kv * cfg.v_dim, cfg.n_kv, cfg.v_dim, s.v_blks, cfg.total_tokens, s.d_v_q4.ptr);
        ck(cudaDeviceSynchronize(), "quantize v");
    }

    // Build exact per-semantic-cluster moments from the committed pages [0 .. committed_pages) for realistic C1v.
    const int n_pages_tot = cfg.total_tokens / kPageTokens;
    std::vector<int32_t> page_cluster((size_t) std::max(1, n_pages_tot) * cfg.n_kv, -1);
    std::vector<int32_t> h_cc((size_t) cfg.n_kv * kNumClusters, 0);
    std::vector<float> h_km((size_t) cfg.n_kv * kNumClusters * cfg.k_dim, 0.0f);
    std::vector<float> h_kv_var((size_t) cfg.n_kv * kNumClusters * cfg.k_dim, 0.0f);
    std::vector<float> h_vm((size_t) cfg.n_kv * kNumClusters * cfg.v_dim, 0.0f);

    if (cfg.committed_pages >= kBootstrapPages) {
        std::vector<double> k_sum((size_t) cfg.n_kv * kNumClusters * cfg.k_dim, 0.0);
        std::vector<double> k_sq((size_t) cfg.n_kv * kNumClusters * cfg.k_dim, 0.0);
        std::vector<double> v_sum((size_t) cfg.n_kv * kNumClusters * cfg.v_dim, 0.0);

        for (int p = 0; p < cfg.committed_pages; ++p) {
            for (int hk = 0; hk < cfg.n_kv; ++hk) {
                const int c = (p * 131 + hk * 37) & (kNumClusters - 1);
                page_cluster[(size_t) p * cfg.n_kv + hk] = c;
                h_cc[(size_t) hk * kNumClusters + c] += 1;
                for (int dt = 0; dt < kPageTokens; ++dt) {
                    const int tok = p * kPageTokens + dt;
                    const float* kr = &h_k[((size_t) tok * cfg.n_kv + hk) * cfg.k_dim];
                    const float* vr = &h_v[((size_t) tok * cfg.n_kv + hk) * cfg.v_dim];
                    double* ks = &k_sum[((size_t) hk * kNumClusters + c) * cfg.k_dim];
                    double* kq = &k_sq[((size_t) hk * kNumClusters + c) * cfg.k_dim];
                    double* vs = &v_sum[((size_t) hk * kNumClusters + c) * cfg.v_dim];
                    for (int d = 0; d < cfg.k_dim; ++d) {
                        ks[d] += (double) kr[d];
                        kq[d] += (double) kr[d] * (double) kr[d];
                    }
                    for (int d = 0; d < cfg.v_dim; ++d) vs[d] += (double) vr[d];
                }
            }
        }
        for (int hk = 0; hk < cfg.n_kv; ++hk) {
            for (int c = 0; c < kNumClusters; ++c) {
                const int cnt = h_cc[(size_t) hk * kNumClusters + c];
                if (cnt <= 0) continue;
                const double inv = 1.0 / (double) (cnt * kPageTokens);
                for (int d = 0; d < cfg.k_dim; ++d) {
                    const size_t idx = ((size_t) hk * kNumClusters + c) * cfg.k_dim + d;
                    const double m = k_sum[idx] * inv;
                    const double v = std::max(0.0, k_sq[idx] * inv - m * m);
                    h_km[idx] = (float) m;
                    h_kv_var[idx] = (float) v;
                }
                for (int d = 0; d < cfg.v_dim; ++d) {
                    const size_t idx = ((size_t) hk * kNumClusters + c) * cfg.v_dim + d;
                    h_vm[idx] = (float) (v_sum[idx] * inv);
                }
            }
        }
    }

    s.d_cluster_counts = DevBuf<int32_t>(h_cc.size());
    s.d_cluster_k_mean = DevBuf<float>(h_km.size());
    s.d_cluster_k_var = DevBuf<float>(h_kv_var.size());
    s.d_cluster_v_mean = DevBuf<float>(h_vm.size());
    s.d_cluster_counts.upload(h_cc);
    s.d_cluster_k_mean.upload(h_km);
    s.d_cluster_k_var.upload(h_kv_var);
    s.d_cluster_v_mean.upload(h_vm);

    // Build routing metadata matching gpu_route_leaves_adaptive_kernel semantics.
    const size_t fhk_tot = (size_t) s.n_fine * cfg.n_kv;
    std::vector<int32_t> h_ref_fi(fhk_tot, 0);
    std::vector<int32_t> h_horizon(fhk_tot, 0);
    std::vector<int32_t> h_n_sel(fhk_tot, 0);
    std::vector<int32_t> h_sel_pages(fhk_tot * kMaxTopKPages, 0);
    std::vector<uint32_t> h_sel_cc(fhk_tot * kNumClusters, 0u);

    const int eff_len = cfg.block_context_only
                            ? cfg.total_tokens
                            : std::min(cfg.total_tokens, (int) (cfg.span_pos0 + cfg.span_q));

    for (int fi = 0; fi < s.n_fine; ++fi) {
        for (int hk = 0; hk < cfg.n_kv; ++hk) {
            const size_t fhk = (size_t) fi * cfg.n_kv + hk;
            const int base_fi = (fi / 4) * 4;
            if (cfg.adaptive_ref_reuse && fi != base_fi && ((fi + hk) % 2 == 1)) {
                h_ref_fi[fhk] = base_fi;
                continue;
            }
            h_ref_fi[fhk] = fi;

            const int qi_rep = std::min(cfg.span_q - 1, fi * kFineGran);
            const int64_t qp_rep = cfg.uniform_horizon ? cfg.span_pos0 : (cfg.span_pos0 + qi_rep);
            const int fe_rep = (qp_rep + 1 > cfg.local_window)
                                   ? (int) std::min<int64_t>(qp_rep + 1 - cfg.local_window, eff_len)
                                   : 0;
            const int full_pages = fe_rep / kPageTokens;
            const int anc_p = std::min(cfg.anchor_pages, full_pages);
            const int avail = std::max(0, full_pages - anc_p);

            h_horizon[fhk] = full_pages;
            uint32_t* cc_out = &h_sel_cc[fhk * kNumClusters];
            for (int p = 0; p < std::min(anc_p, cfg.committed_pages); ++p) {
                const int c = page_cluster[(size_t) p * cfg.n_kv + hk];
                if (c >= 0 && c < kNumClusters) cc_out[c] += 1u;
            }

            const int take = std::min({avail, cfg.top_k_pages, kMaxTopKPages});
            h_n_sel[fhk] = take;
            if (take > 0) {
                std::vector<int> pool(avail);
                for (int i = 0; i < avail; ++i) pool[i] = anc_p + i;
                std::shuffle(pool.begin(), pool.end(), rng);
                pool.resize(take);
                std::sort(pool.begin(), pool.end());
                for (int i = 0; i < take; ++i) {
                    const int pid = pool[i];
                    h_sel_pages[fhk * kMaxTopKPages + i] = pid;
                    if (pid < cfg.committed_pages) {
                        const int c = page_cluster[(size_t) pid * cfg.n_kv + hk];
                        if (c >= 0 && c < kNumClusters) cc_out[c] += 1u;
                    }
                }
            }
        }
    }

    s.d_route_ref_fi = DevBuf<int32_t>(h_ref_fi.size());
    s.d_routed_horizon = DevBuf<int32_t>(h_horizon.size());
    s.d_sel_pages = DevBuf<int32_t>(h_sel_pages.size());
    s.d_n_sel = DevBuf<int32_t>(h_n_sel.size());
    s.d_sel_cc = DevBuf<uint32_t>(h_sel_cc.size());
    s.d_route_ref_fi.upload(h_ref_fi);
    s.d_routed_horizon.upload(h_horizon);
    s.d_sel_pages.upload(h_sel_pages);
    s.d_n_sel.upload(h_n_sel);
    s.d_sel_cc.upload(h_sel_cc);

    const size_t split_cap = (size_t) kMaxSplitK * (size_t) kMaxSplitQueries;
    s.d_split_out = DevBuf<float>(split_cap * (size_t) cfg.n_head * (size_t) cfg.v_dim);
    s.d_split_ml = DevBuf<float>(2 * split_cap * (size_t) cfg.n_head);
    return s;
}

ParityMetrics evaluate_parity(
    const TestConfig& cfg,
    const std::vector<float>& ref_out,
    const std::vector<float>& ref_ml,
    const std::vector<float>& wmma_out,
    const std::vector<float>& wmma_ml
) {
    ParityMetrics pm{};
    const int total_rows = cfg.span_q * cfg.n_head;
    const int eff_len = cfg.block_context_only
                            ? cfg.total_tokens
                            : std::min(cfg.total_tokens, (int) (cfg.span_pos0 + cfg.span_q));
    double cos_sum = 0.0;

    for (float x : wmma_out) {
        if (std::isnan(x) || std::isinf(x)) pm.any_nan = true;
    }
    for (int r = 0; r < total_rows; ++r) {
        const int qi = r / cfg.n_head;
        const int64_t qp = cfg.uniform_horizon ? cfg.span_pos0 : (cfg.span_pos0 + qi);
        const int fe = (qp + 1 > cfg.local_window) ? (int) std::min<int64_t>(qp + 1 - cfg.local_window, eff_len) : 0;

        const float rm = ref_ml[2 * r + 0];
        const float rl = ref_ml[2 * r + 1];
        const float wm = wmma_ml[2 * r + 0];
        const float wl = wmma_ml[2 * r + 1];

        if (std::isnan(wm) || std::isnan(wl)) pm.any_nan = true;

        if (fe <= 0) {
            ++pm.zero_fe_rows;
            if (!(wm == -INFINITY && wl == 0.0f)) pm.any_nan = true;
            for (int d = 0; d < cfg.v_dim; ++d) {
                const float diff = std::fabs(wmma_out[(size_t) r * cfg.v_dim + d]);
                pm.max_out_diff = std::max(pm.max_out_diff, diff);
            }
            continue;
        }

        ++pm.active_rows;
        pm.max_m_diff = std::max(pm.max_m_diff, std::fabs(wm - rm));
        const float rlse = rm + std::log(std::max(rl, 1e-30f));
        const float wlse = wm + std::log(std::max(wl, 1e-30f));
        pm.max_lse_diff = std::max(pm.max_lse_diff, std::fabs(wlse - rlse));

        double dot = 0.0, nr = 0.0, nw = 0.0;
        for (int d = 0; d < cfg.v_dim; ++d) {
            const float rv = ref_out[(size_t) r * cfg.v_dim + d];
            const float wv = wmma_out[(size_t) r * cfg.v_dim + d];
            pm.max_out_diff = std::max(pm.max_out_diff, std::fabs(wv - rv));
            dot += (double) rv * (double) wv;
            nr += (double) rv * (double) rv;
            nw += (double) wv * (double) wv;
        }
        const double cos_v = (nr > 0.0 && nw > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(nw))) : 1.0;
        pm.min_cos = std::min(pm.min_cos, cos_v);
        cos_sum += cos_v;
    }
    pm.mean_cos = (pm.active_rows > 0) ? (cos_sum / (double) pm.active_rows) : 1.0;
    return pm;
}

bool run_parity_case(const TestConfig& cfg, uint32_t seed) {
    BuiltScenario s = build_scenario(cfg, seed);
    const int eff_len = cfg.block_context_only
                            ? cfg.total_tokens
                            : std::min(cfg.total_tokens, (int) (cfg.span_pos0 + cfg.span_q));
    const float scale = 1.0f / std::sqrt((float) cfg.k_dim);
    const size_t out_n = (size_t) cfg.span_q * cfg.n_head * cfg.v_dim;
    const size_t ml_n = 2 * (size_t) cfg.span_q * cfg.n_head;

    DevBuf<float> d_ref_out(out_n), d_ref_ml(ml_n);
    DevBuf<float> d_wmma_out(out_n), d_wmma_ml(ml_n);
    DevBuf<float> d_wmma_out2(out_n), d_wmma_ml2(ml_n);
    d_ref_out.zero();
    d_ref_ml.zero();
    d_wmma_out.zero();
    d_wmma_ml.zero();
    d_wmma_out2.zero();
    d_wmma_ml2.zero();

    launch_ref_scalar(
        s.d_q.ptr, s.d_k_q4.ptr, s.d_v_q4.ptr,
        s.d_cluster_counts.ptr, s.d_cluster_k_mean.ptr, s.d_cluster_k_var.ptr, s.d_cluster_v_mean.ptr,
        s.d_route_ref_fi.ptr, s.d_routed_horizon.ptr, s.d_sel_pages.ptr, s.d_n_sel.ptr, s.d_sel_cc.ptr,
        cfg.span_pos0, cfg.span_q, cfg.local_window, eff_len, cfg.total_tokens, cfg.committed_pages,
        cfg.n_head, cfg.n_kv, cfg.k_dim, cfg.v_dim, cfg.anchor_pages,
        scale, cfg.softcap, cfg.uniform_horizon, cfg.block_context_only,
        nullptr, nullptr, d_ref_out.ptr, d_ref_ml.ptr, s.d_split_out.ptr, s.d_split_ml.ptr);

    float* ws_out = cfg.use_split_workspace ? s.d_split_out.ptr : nullptr;
    float* ws_ml = cfg.use_split_workspace ? s.d_split_ml.ptr : nullptr;

    const bool ok1 = launch_subquad_attend_far_wmma(
        true, s.d_q.ptr, s.d_k_q4.ptr, s.d_v_q4.ptr,
        s.d_cluster_counts.ptr, s.d_cluster_k_mean.ptr, s.d_cluster_k_var.ptr, s.d_cluster_v_mean.ptr,
        s.d_route_ref_fi.ptr, s.d_routed_horizon.ptr, s.d_sel_pages.ptr, s.d_n_sel.ptr, s.d_sel_cc.ptr,
        cfg.span_pos0, cfg.span_q, cfg.local_window, eff_len, cfg.total_tokens, cfg.committed_pages,
        cfg.n_head, cfg.n_kv, cfg.k_dim, cfg.v_dim, s.k_blks, s.v_blks, cfg.anchor_pages,
        scale, cfg.softcap, cfg.uniform_horizon, cfg.block_context_only,
        nullptr, nullptr, d_wmma_out.ptr, d_wmma_ml.ptr, nullptr, ws_out, ws_ml);

    const bool ok2 = launch_subquad_attend_far_wmma(
        true, s.d_q.ptr, s.d_k_q4.ptr, s.d_v_q4.ptr,
        s.d_cluster_counts.ptr, s.d_cluster_k_mean.ptr, s.d_cluster_k_var.ptr, s.d_cluster_v_mean.ptr,
        s.d_route_ref_fi.ptr, s.d_routed_horizon.ptr, s.d_sel_pages.ptr, s.d_n_sel.ptr, s.d_sel_cc.ptr,
        cfg.span_pos0, cfg.span_q, cfg.local_window, eff_len, cfg.total_tokens, cfg.committed_pages,
        cfg.n_head, cfg.n_kv, cfg.k_dim, cfg.v_dim, s.k_blks, s.v_blks, cfg.anchor_pages,
        scale, cfg.softcap, cfg.uniform_horizon, cfg.block_context_only,
        nullptr, nullptr, d_wmma_out2.ptr, d_wmma_ml2.ptr, nullptr, ws_out, ws_ml);

    ck(cudaDeviceSynchronize(), "parity sync");
    ck(cudaGetLastError(), "parity kernel err");

    if (!ok1 || !ok2) {
        std::printf("[FAIL] %-46s launch returned false unexpectedly\n", cfg.name);
        return false;
    }

    const auto h_ref_out = d_ref_out.download(out_n);
    const auto h_ref_ml = d_ref_ml.download(ml_n);
    const auto h_wmma_out = d_wmma_out.download(out_n);
    const auto h_wmma_ml = d_wmma_ml.download(ml_n);
    const auto h_wmma_out2 = d_wmma_out2.download(out_n);
    const auto h_wmma_ml2 = d_wmma_ml2.download(ml_n);

    const bool det_ok = (std::memcmp(h_wmma_out.data(), h_wmma_out2.data(), out_n * sizeof(float)) == 0) &&
                        (std::memcmp(h_wmma_ml.data(), h_wmma_ml2.data(), ml_n * sizeof(float)) == 0);

    const ParityMetrics pm = evaluate_parity(cfg, h_ref_out, h_ref_ml, h_wmma_out, h_wmma_ml);
    const bool pass = det_ok && !pm.any_nan && (pm.min_cos > 0.9999) &&
                      (pm.max_out_diff < 3.5e-3f) && (pm.max_lse_diff < 5.0e-3f);

    std::printf("[%s] %-46s min_cos=%.7f max_out=%.2e max_lse=%.2e 0-ULP=%s\n",
                pass ? "PASS" : "FAIL", cfg.name, pm.min_cos, pm.max_out_diff, pm.max_lse_diff,
                det_ok ? "ok" : "DIFF");
    return pass;
}

bool run_fallback_checks() {
    float dummy_f = 0.0f;
    int32_t dummy_i = 0;
    uint32_t dummy_u = 0;
    SqQ4Block dummy_q4{};

    auto try_dispatch = [&](bool sup, int span_q, int nh, int nkv, int kd, int vd) {
        return launch_subquad_attend_far_wmma(
            sup, &dummy_f, &dummy_q4, &dummy_q4,
            &dummy_i, &dummy_f, &dummy_f, &dummy_f,
            &dummy_i, &dummy_i, &dummy_i, &dummy_i, &dummy_u,
            4096, span_q, 1024, 4100, 8192, 0,
            nh, nkv, kd, vd, (kd + 31) / 32, (vd + 31) / 32,
            16, 0.125f, 0.0f, false, false,
            nullptr, nullptr, &dummy_f, &dummy_f);
    };

    const bool c_unsup = !try_dispatch(false, 8, 32, 8, 128, 128);
    const bool c_kbig = !try_dispatch(true, 8, 32, 8, 512, 128);
    const bool c_vbig = !try_dispatch(true, 8, 32, 8, 128, 512);
    const bool c_unaligned = !try_dispatch(true, 8, 32, 8, 72, 128);
    const bool c_small_rows1 = !try_dispatch(true, 1, 32, 8, 128, 128);   // 1 * 4 = 4 < 8
    const bool c_small_rows2 = !try_dispatch(true, 7, 16, 16, 128, 128);  // 7 * 1 = 7 < 8
    const bool ok = c_unsup && c_kbig && c_vbig && c_unaligned && c_small_rows1 && c_small_rows2;
    std::printf("[%s] %-46s (!sup=%d k>256=%d v>256=%d k%%16=%d rows<8=%d,%d)\n",
                ok ? "PASS" : "FAIL", "Fallback guard policy checks",
                c_unsup, c_kbig, c_vbig, c_unaligned, c_small_rows1, c_small_rows2);
    return ok;
}

bool run_graph_capture_replay_test(bool use_split_workspace, bool block_ctx_only) {
    TestConfig base_cfg{
        use_split_workspace ? "HIP/CUDA Graph 0-ULP replay (split-K)" : "HIP/CUDA Graph 0-ULP replay (1-launch)",
        8192,   // total_tokens
        384,    // committed_pages (>= 256 -> C1v active)
        7200,   // initial span_pos0
        8,      // span_q (speculative verify B=8)
        1024,   // local_window
        32,     // n_head
        8,      // n_kv
        128,    // k_dim
        128,    // v_dim
        16,     // anchor_pages
        64,     // top_k_pages
        50.0f,  // softcap
        false,  // uniform_horizon
        block_ctx_only,
        false,
        use_split_workspace,
    };

    BuiltScenario s = build_scenario(base_cfg, 20261228u + (use_split_workspace ? 17u : 0u) + (block_ctx_only ? 31u : 0u));
    const float scale = 1.0f / std::sqrt((float) base_cfg.k_dim);
    const size_t out_n = (size_t) base_cfg.span_q * base_cfg.n_head * base_cfg.v_dim;
    const size_t ml_n = 2 * (size_t) base_cfg.span_q * base_cfg.n_head;

    DevBuf<float> d_graph_out(out_n), d_graph_ml(ml_n);
    DevBuf<float> d_eager_out(out_n), d_eager_ml(ml_n);
    DevBuf<long long> d_at(2 * base_cfg.span_q);
    DevBuf<SqDeviceStepParams> d_params(1);

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream create");

    std::vector<long long> h_at(2 * base_cfg.span_q, 0);
    h_at[0] = base_cfg.span_pos0;
    d_at.upload(h_at);
    std::vector<SqDeviceStepParams> h_params{SqDeviceStepParams{384, 16, 48, 64}};
    d_params.upload(h_params);
    ck(cudaStreamSynchronize(st), "init upload");

    float* ws_out = use_split_workspace ? s.d_split_out.ptr : nullptr;
    float* ws_ml = use_split_workspace ? s.d_split_ml.ptr : nullptr;

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin capture");
    const bool cap_launched = launch_subquad_attend_far_wmma(
        true, s.d_q.ptr, s.d_k_q4.ptr, s.d_v_q4.ptr,
        s.d_cluster_counts.ptr, s.d_cluster_k_mean.ptr, s.d_cluster_k_var.ptr, s.d_cluster_v_mean.ptr,
        s.d_route_ref_fi.ptr, s.d_routed_horizon.ptr, s.d_sel_pages.ptr, s.d_n_sel.ptr, s.d_sel_cc.ptr,
        0, base_cfg.span_q, base_cfg.local_window, 0, base_cfg.total_tokens, 0,
        base_cfg.n_head, base_cfg.n_kv, base_cfg.k_dim, base_cfg.v_dim, s.k_blks, s.v_blks, 0,
        scale, base_cfg.softcap, base_cfg.uniform_horizon, base_cfg.block_context_only,
        d_at.ptr, d_params.ptr, d_graph_out.ptr, d_graph_ml.ptr, st, ws_out, ws_ml);
    ck(cudaStreamEndCapture(st, &graph), "end capture");
    ck(cudaGraphInstantiate(&exec, graph, 0ULL), "graph instantiate");

    if (!cap_launched) {
        std::printf("[FAIL] Graph capture launch returned false\n");
        return false;
    }

    struct StepCase {
        long long pos;
        int32_t comm_pages;
        int32_t anchors;
    };
    const StepCase steps[] = {
        {7200LL, 384, 16},
        {7351LL, 384, 8},    // mid-page bridge boundary + dynamically changed anchor_pages!
        {7605LL, 0, 12},     // dynamically toggled committed_pages < 256 (C1v disabled via d_params)!
        {1018LL, 384, 16},   // crosses local_window=1024 partway across the 8 verify tokens (rows 0..5 fe=0, 6..7 fe>0)!
    };

    bool all_exact = true;
    for (const StepCase& sc : steps) {
        h_at[0] = sc.pos;
        d_at.upload(h_at);
        h_params[0] = SqDeviceStepParams{sc.comm_pages, sc.anchors, 48, 64};
        d_params.upload(h_params);

        d_graph_out.zero();
        d_graph_ml.zero();
        ck(cudaGraphLaunch(exec, st), "graph launch");
        ck(cudaStreamSynchronize(st), "graph sync");

        const int eager_gpu_len = std::min(base_cfg.total_tokens,
                                           std::max(0, (int) sc.pos + (base_cfg.block_context_only ? 0 : base_cfg.span_q)));
        d_eager_out.zero();
        d_eager_ml.zero();
        (void) launch_subquad_attend_far_wmma(
            true, s.d_q.ptr, s.d_k_q4.ptr, s.d_v_q4.ptr,
            s.d_cluster_counts.ptr, s.d_cluster_k_mean.ptr, s.d_cluster_k_var.ptr, s.d_cluster_v_mean.ptr,
            s.d_route_ref_fi.ptr, s.d_routed_horizon.ptr, s.d_sel_pages.ptr, s.d_n_sel.ptr, s.d_sel_cc.ptr,
            sc.pos, base_cfg.span_q, base_cfg.local_window, eager_gpu_len, base_cfg.total_tokens, sc.comm_pages,
            base_cfg.n_head, base_cfg.n_kv, base_cfg.k_dim, base_cfg.v_dim, s.k_blks, s.v_blks, sc.anchors,
            scale, base_cfg.softcap, base_cfg.uniform_horizon, base_cfg.block_context_only,
            nullptr, nullptr, d_eager_out.ptr, d_eager_ml.ptr, st, ws_out, ws_ml);
        ck(cudaStreamSynchronize(st), "eager sync");

        const auto g_out = d_graph_out.download(out_n);
        const auto g_ml = d_graph_ml.download(ml_n);
        const auto e_out = d_eager_out.download(out_n);
        const auto e_ml = d_eager_ml.download(ml_n);

        const bool exact_out = (std::memcmp(g_out.data(), e_out.data(), out_n * sizeof(float)) == 0);
        const bool exact_ml = (std::memcmp(g_ml.data(), e_ml.data(), ml_n * sizeof(float)) == 0);
        if (!exact_out || !exact_ml) {
            all_exact = false;
            std::printf("  -> MISMATCH at pos=%lld comm=%d anc=%d (out=%d ml=%d)\n",
                        sc.pos, sc.comm_pages, sc.anchors, exact_out, exact_ml);
        }
    }

    ck(cudaGraphExecDestroy(exec), "destroy exec");
    ck(cudaGraphDestroy(graph), "destroy graph");
    ck(cudaStreamDestroy(st), "destroy stream");

    std::printf("[%s] %-46s (ctx_only=%d, 4 dynamic steps 0-ULP bit-exact)\n",
                all_exact ? "PASS" : "FAIL", base_cfg.name, (int) block_ctx_only);
    return all_exact;
}

struct BenchSpec {
    const char* label;
    int span_q;
    int n_head;
    int n_kv;
    int k_dim;
    int v_dim;
    int top_k_pages;
    int anchor_pages;
};

void run_microbenchmarks() {
    std::printf("\n=== SubQuad Block-Sparse Page Gather GPU Latency Benchmark (top_k + anchors + 256-cluster C1v) ===\n");
    std::printf("%-48s %11s %11s %11s %10s %10s\n",
                "Workload", "Scalar(us)", "WMMA-1L(us)", "WMMA-SK(us)", "1L-Spdup", "Best-Spdup");

    const BenchSpec specs[] = {
        {"Verify B=8   nh=32 nkv=8  d=128 (64p+16a+C1v)", 8, 32, 8, 128, 128, 64, 16},
        {"Verify B=8   nh=64 nkv=8  d=128 (64p+16a+C1v)", 8, 64, 8, 128, 128, 64, 16},
        {"Decode B=1   nh=64 nkv=8  d=128 (64p+16a+C1v)", 1, 64, 8, 128, 128, 64, 16},
        {"Verify B=16  nh=32 nkv=8  d=128 (64p+16a+C1v)", 16, 32, 8, 128, 128, 64, 16},
        {"Verify B=8   nh=32 nkv=8  d=64  (64p+16a+C1v)", 8, 32, 8, 64, 64, 64, 16},
        {"Verify B=8   nh=32 nkv=8  d=256 (64p+16a+C1v)", 8, 32, 8, 256, 256, 64, 16},
        {"Prefill Q=64  nh=32 nkv=8  d=128 (64p+16a+C1v)", 64, 32, 8, 128, 128, 64, 16},
        {"Prefill Q=128 nh=32 nkv=8  d=128 (64p+16a+C1v)", 128, 32, 8, 128, 128, 64, 16},
        {"Prefill Q=256 nh=32 nkv=8  d=128 (64p+16a+C1v)", 256, 32, 8, 128, 128, 64, 16},
        {"Prefill Q=256 nh=64 nkv=8  d=128 (64p+16a+C1v)", 256, 64, 8, 128, 128, 64, 16},
        {"Prefill Q=128 nh=32 nkv=8  d=256 (64p+16a+C1v)", 128, 32, 8, 256, 256, 64, 16},
    };

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");

    constexpr int kWarmup = 40;
    constexpr int kIters = 200;

    for (size_t si = 0; si < sizeof(specs) / sizeof(specs[0]); ++si) {
        const BenchSpec& bs = specs[si];
        TestConfig cfg{
            bs.label,
            16384,          // total_tokens (1024 pages)
            768,            // committed_pages (C1v active across all 256 clusters)
            15000,          // span_pos0
            bs.span_q,
            1024,           // local_window
            bs.n_head,
            bs.n_kv,
            bs.k_dim,
            bs.v_dim,
            bs.anchor_pages,
            bs.top_k_pages,
            0.0f,
            false,
            false,
            false,
            true,
        };

        BuiltScenario s = build_scenario(cfg, 9000u + (uint32_t) si);
        const int eff_len = std::min(cfg.total_tokens, (int) (cfg.span_pos0 + cfg.span_q));
        const float scale = 1.0f / std::sqrt((float) cfg.k_dim);
        DevBuf<float> d_out((size_t) cfg.span_q * cfg.n_head * cfg.v_dim);
        DevBuf<float> d_ml(2 * (size_t) cfg.span_q * cfg.n_head);

        auto bench_fn = [&](auto&& fn) -> double {
            for (int i = 0; i < kWarmup; ++i) fn();
            ck(cudaDeviceSynchronize(), "warmup sync");
            ck(cudaEventRecord(ev0), "rec0");
            for (int i = 0; i < kIters; ++i) fn();
            ck(cudaEventRecord(ev1), "rec1");
            ck(cudaEventSynchronize(ev1), "ev sync");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
            return ((double) ms * 1000.0) / (double) kIters;
        };

        const double us_scalar = bench_fn([&]() {
            launch_ref_scalar(
                s.d_q.ptr, s.d_k_q4.ptr, s.d_v_q4.ptr,
                s.d_cluster_counts.ptr, s.d_cluster_k_mean.ptr, s.d_cluster_k_var.ptr, s.d_cluster_v_mean.ptr,
                s.d_route_ref_fi.ptr, s.d_routed_horizon.ptr, s.d_sel_pages.ptr, s.d_n_sel.ptr, s.d_sel_cc.ptr,
                cfg.span_pos0, cfg.span_q, cfg.local_window, eff_len, cfg.total_tokens, cfg.committed_pages,
                cfg.n_head, cfg.n_kv, cfg.k_dim, cfg.v_dim, cfg.anchor_pages,
                scale, cfg.softcap, cfg.uniform_horizon, cfg.block_context_only,
                nullptr, nullptr, d_out.ptr, d_ml.ptr, s.d_split_out.ptr, s.d_split_ml.ptr);
        });

        const double us_wmma_1l = bench_fn([&]() {
            (void) launch_subquad_attend_far_wmma(
                true, s.d_q.ptr, s.d_k_q4.ptr, s.d_v_q4.ptr,
                s.d_cluster_counts.ptr, s.d_cluster_k_mean.ptr, s.d_cluster_k_var.ptr, s.d_cluster_v_mean.ptr,
                s.d_route_ref_fi.ptr, s.d_routed_horizon.ptr, s.d_sel_pages.ptr, s.d_n_sel.ptr, s.d_sel_cc.ptr,
                cfg.span_pos0, cfg.span_q, cfg.local_window, eff_len, cfg.total_tokens, cfg.committed_pages,
                cfg.n_head, cfg.n_kv, cfg.k_dim, cfg.v_dim, s.k_blks, s.v_blks, cfg.anchor_pages,
                scale, cfg.softcap, cfg.uniform_horizon, cfg.block_context_only,
                nullptr, nullptr, d_out.ptr, d_ml.ptr, nullptr, nullptr, nullptr);
        });

        const double us_wmma_sk = bench_fn([&]() {
            (void) launch_subquad_attend_far_wmma(
                true, s.d_q.ptr, s.d_k_q4.ptr, s.d_v_q4.ptr,
                s.d_cluster_counts.ptr, s.d_cluster_k_mean.ptr, s.d_cluster_k_var.ptr, s.d_cluster_v_mean.ptr,
                s.d_route_ref_fi.ptr, s.d_routed_horizon.ptr, s.d_sel_pages.ptr, s.d_n_sel.ptr, s.d_sel_cc.ptr,
                cfg.span_pos0, cfg.span_q, cfg.local_window, eff_len, cfg.total_tokens, cfg.committed_pages,
                cfg.n_head, cfg.n_kv, cfg.k_dim, cfg.v_dim, s.k_blks, s.v_blks, cfg.anchor_pages,
                scale, cfg.softcap, cfg.uniform_horizon, cfg.block_context_only,
                nullptr, nullptr, d_out.ptr, d_ml.ptr, nullptr, s.d_split_out.ptr, s.d_split_ml.ptr);
        });

        const double best_wmma = std::min(us_wmma_1l, us_wmma_sk);
        std::printf("%-48s %11.2f %11.2f %11.2f %9.2fx %9.2fx\n",
                    bs.label, us_scalar, us_wmma_1l, us_wmma_sk,
                    us_scalar / us_wmma_1l, us_scalar / best_wmma);
    }

    ck(cudaEventDestroy(ev0), "destroy ev0");
    ck(cudaEventDestroy(ev1), "destroy ev1");
}

}  // namespace

int main() {
    try {
        int dev_count = 0;
        if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
            std::printf("SKIP: no GPU device detected\n");
            return 77;
        }
        cudaDeviceProp prop{};
        ck(cudaGetDeviceProperties(&prop, 0), "getDeviceProperties");
#if defined(__HIP_PLATFORM_AMD__)
        std::printf("SubQuad WMMA Test on HIP device: %s (%s, %d CUs)\n",
                    prop.name, prop.gcnArchName, prop.multiProcessorCount);
#else
        std::printf("SubQuad MMA Test on CUDA device: %s (sm_%d%d, %d SMs)\n",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount);
#endif
        if (!query_subquad_wmma_supported(0)) {
            std::printf("SKIP: device does not support RDNA3 WMMA (gfx110x/gfx115x) or CUDA SM80+ MMA\n");
            return 77;
        }

        int failures = 0;
        if (!run_fallback_checks()) ++failures;

        const TestConfig cases[] = {
            // 1. Standard dimensions & speculative verify (1-launch & split-K workspace)
            {"Verify B=8 GQA=4 dim=128 C1v (1-launch)", 8192, 384, 7103, 8, 1024, 32, 8, 128, 128, 16, 64, 0.0f, false, false, false, false},
            {"Verify B=8 GQA=4 dim=128 C1v (split-K)", 8192, 384, 7103, 8, 1024, 32, 8, 128, 128, 16, 64, 0.0f, false, false, false, true},
            {"Verify B=8 GQA=8 dim=128 softcap=50 C1v", 8192, 384, 7111, 8, 1024, 64, 8, 128, 128, 16, 64, 50.0f, false, false, false, true},
            {"Decode B=1 GQA=8 dim=128 C1v (split-K)", 8192, 384, 7250, 1, 1024, 64, 8, 128, 128, 16, 64, 0.0f, false, false, false, true},
            // 2. dim=64 and dim=256 + softcap
            {"Verify B=8 GQA=4 dim=64 C1v", 8192, 384, 6905, 8, 1024, 32, 8, 64, 64, 16, 64, 0.0f, false, false, false, false},
            {"Prefill Q=37 GQA=4 dim=64 softcap=50 C1v", 8192, 384, 6801, 37, 1024, 32, 8, 64, 64, 12, 48, 50.0f, false, false, true, false},
            {"Verify B=8 GQA=4 dim=256 C1v (1-launch)", 8192, 384, 6507, 8, 1024, 32, 8, 256, 256, 16, 64, 0.0f, false, false, false, false},
            {"Verify B=8 GQA=4 dim=256 softcap=50 (SK)", 8192, 384, 6507, 8, 1024, 32, 8, 256, 256, 16, 64, 50.0f, false, false, false, true},
            // 3. Asymmetric (k_dim != v_dim) & non-power-of-2 multiples of 16 (96, 192)
            {"Asymmetric k=192 v=128 GQA=4 Q=19 C1v", 8192, 384, 6403, 19, 1024, 16, 4, 192, 128, 16, 48, 0.0f, false, false, false, false},
            {"Asymmetric k=96 v=64 GQA=4 Q=11 softcap=50", 8192, 384, 6409, 11, 1024, 16, 4, 96, 64, 8, 32, 50.0f, false, false, false, true},
            {"Asymmetric k=128 v=256 GQA=4 Q=12 C1v", 8192, 384, 6413, 12, 1024, 16, 4, 128, 256, 16, 32, 0.0f, false, false, false, false},
            // 4. Odd GQA group_size = 7, 13 & MHA group_size = 1
            {"Odd GQA=7 (nh=28,nkv=4) Q=13 dim=128 C1v", 8192, 384, 6777, 13, 1024, 28, 4, 128, 128, 16, 64, 0.0f, false, false, false, true},
            {"Odd GQA=7 Q=67 dim=128 softcap=50 reuse", 8192, 384, 6777, 67, 1024, 28, 4, 128, 128, 16, 64, 50.0f, false, false, true, false},
            {"Odd GQA=13 (nh=26,nkv=2) Q=5 dim=128 C1v", 8192, 384, 6815, 5, 1024, 26, 2, 128, 128, 16, 48, 0.0f, false, false, false, true},
            {"MHA GQA=1 (nh=16,nkv=16) Q=21 dim=128 C1v", 8192, 384, 6611, 21, 1024, 16, 16, 128, 128, 16, 48, 0.0f, false, false, false, false},
            // 5. fe_i == 0 NaN-free (all-zero tile AND mixed fe_i==0 / fe_i>0 boundary tile)
            {"All fe_i==0 NaN-free (pos < local_window)", 4096, 0, 500, 16, 1024, 32, 8, 128, 128, 16, 64, 50.0f, false, false, false, true},
            {"Mixed fe_i==0..9 boundary tile + C1v", 8192, 256, 1018, 16, 1024, 28, 4, 128, 128, 16, 64, 50.0f, false, false, false, false},
            // 6. uniform_horizon & block_context_only (DFlash2 drafter mode)
            {"Drafter uniform_horizon + block_ctx_only", 8192, 384, 7005, 8, 1024, 32, 8, 128, 128, 16, 16, 0.0f, true, true, false, true},
            // 7. Long prefill span_q=133 with adaptive coarse->fine routing reuse & unaligned bridge tail
            {"Prefill Q=133 GQA=4 dim=128 adaptive+C1v", 8192, 384, 7003, 133, 1024, 32, 8, 128, 128, 16, 64, 0.0f, false, false, true, false},
        };

        for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
            if (!run_parity_case(cases[i], 1337u + (uint32_t) i * 97u)) ++failures;
        }

        if (!run_graph_capture_replay_test(false, false)) ++failures;
        if (!run_graph_capture_replay_test(true, false)) ++failures;
        if (!run_graph_capture_replay_test(true, true)) ++failures;

        run_microbenchmarks();

        if (failures > 0) {
            std::printf("\nFAILED: %d check(s) failed\n", failures);
            return 1;
        }
        std::printf("\nALL CHECKS PASSED (0 failures)\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
