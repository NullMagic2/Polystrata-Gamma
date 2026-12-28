// src/poly/subquad_gpu.cu - Exact GPU execution of ZelligeAI SubQuad S2 (CausalStreamingSubQIndex):
// 1. Short/medium-context exact dense GPU FlashAttention bypass below min_subq_seq_len.
// 2. Exact d_idx=64 Distilled Visit or Universal WHT page indexer exported from Rust crates/strata-subquad.
// 3. Causal 2-level online semantic k-means cluster tree (M=256 balanced anchors, 64-page causal block commits,
//    48-cluster beam search, per-head GQA logsumexp aggregation, adaptive g=64->16 prefill splitting) +
//    Phase 1 (#2) Conservative CLSA 2-layer pair shortlist sharing ("You Only Index Once").
// 4. Phase 1 (#3a) Hardware WMMA / MMA Tensor-Core 16x16 block-sparse Q4_1 page gather + per-semantic-cluster
//    Barnes-Hut C1v 2nd-order cumulant tail compensation, plus Phase 1 (#5) TriForce O(1) 32-page drafter cap.
#include "subquad_gpu.hpp"

#if defined(STRATA_HAVE_SUBQUAD) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)

#include "strata_subquad.h"
#include "subquad_clsa.cuh"
#include "subquad_wmma.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {
namespace {

constexpr int kDrafterAutoTopKPages = 16;  // Phase 1 (#5 TriForce): O(1) 16 anchors + 16 top-k = 32 pages (512 tok)

constexpr int kWarp = 32;
constexpr int kPageTokens = 16;
constexpr int kMaxDIdx = 64;
constexpr int kNumClusters = 256;
constexpr int kBootstrapPages = 256;      // 4,096 tokens
constexpr int kCommitBlockPages = 64;     // 1,024 tokens
constexpr int kBeamClusters = 48;
constexpr int kCoarseGran = 64;
constexpr int kFineGran = 16;             // 4 fine sub-blocks per 64-query coarse block
constexpr int kMaxFineChunk = 32;         // 32 * 16 = 512 queries per GPU routing batch
constexpr int kMaxDim = 512;
constexpr int kMaxTopKPages = 256;
constexpr int kAttnWarps = 4;
constexpr int kMaxSplitK = 8;
constexpr int kMaxSplitQueries = 16;

inline cudaStream_t to_stream(void* s) { return static_cast<cudaStream_t>(s); }

inline void sq_ck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("SubQuad GPU (") + what + "): " + cudaGetErrorString(err));
    }
}

struct alignas(16) SqDeviceStepParams {
    int32_t committed_pages;
    int32_t eff_anchors;
    int32_t dyn_beam;
    int32_t eff_top_k;
};

inline int compute_dyn_beam(int comm_pages, int top_k_p) noexcept {
    if (comm_pages <= kBootstrapPages) return kBeamClusters;
    const int num = (5 * top_k_p * kNumClusters + 2 * comm_pages - 1) / (2 * comm_pages);
    return std::max(8, std::min(kBeamClusters, num));
}

struct alignas(4) SqQ4Block {
    half d;
    half m;
    uint8_t qs[16];
};
static_assert(sizeof(SqQ4Block) == 20, "SqQ4Block must be 20 bytes");

__device__ __forceinline__ float sq_warp_sum(float x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, kWarp);
    return x;
}

__device__ __forceinline__ float sq_warp_min(float x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) x = fminf(x, __shfl_xor_sync(0xffffffff, x, o, kWarp));
    return x;
}

__device__ __forceinline__ float sq_warp_max(float x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, o, kWarp));
    return x;
}

__device__ __forceinline__ float sq_block_max256(float x, float* sm_part) {
    x = sq_warp_max(x);
    if ((threadIdx.x & 31) == 0) sm_part[threadIdx.x >> 5] = x;
    __syncthreads();
    float m = sm_part[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) m = fmaxf(m, sm_part[w]);
    __syncthreads();
    return m;
}

__device__ __forceinline__ float sq_block_sum256(float x, float* sm_part) {
    x = sq_warp_sum(x);
    if ((threadIdx.x & 31) == 0) sm_part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += sm_part[w];
    __syncthreads();
    return s;
}

__device__ __forceinline__ void sq_block_argmax256(
    float val,
    int idx,
    float* sm_val,
    int* sm_idx,
    float& out_val,
    int& out_idx
) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffff, val, o, kWarp);
        const int oi = __shfl_xor_sync(0xffffffff, idx, o, kWarp);
        if (ov > val || (ov == val && oi >= 0 && (idx < 0 || oi < idx))) {
            val = ov;
            idx = oi;
        }
    }
    if ((threadIdx.x & 31) == 0) {
        sm_val[threadIdx.x >> 5] = val;
        sm_idx[threadIdx.x >> 5] = idx;
    }
    __syncthreads();
    float gv = -INFINITY;
    int gi = -1;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float wv = sm_val[w];
        const int wi = sm_idx[w];
        if (wv > gv || (wv == gv && wi >= 0 && (gi < 0 || wi < gi))) {
            gv = wv;
            gi = wi;
        }
    }
    __syncthreads();
    out_val = gv;
    out_idx = gi;
}

// Quantizes [n, n_kv * dim] FP32 K (and optionally V when k_dim == v_dim via blockIdx.z) into GPU Q4_1 blocks.
__global__ void quantize_kv_q4_kernel(
    const float* __restrict__ src_k,
    int k_stride,
    const float* __restrict__ src_v,
    int v_stride,
    int n_kv,
    int dim,
    int n_blks,
    int pos,
    int max_tokens,
    const long long* __restrict__ d_at,
    SqQ4Block* __restrict__ dst_k,
    SqQ4Block* __restrict__ dst_v
) {
    const int t = (int) blockIdx.y;
    const int dst_tok = d_at ? (int) d_at[2 * t] : (pos + t);
    if (dst_tok < 0 || dst_tok >= max_tokens) return;

    const bool is_v = blockIdx.z != 0;
    const float* src = is_v ? src_v : src_k;
    const int stride = is_v ? v_stride : k_stride;
    SqQ4Block* dst = is_v ? dst_v : dst_k;

    const int hb = (int) blockIdx.x;
    const int hk = hb / n_blks;
    const int b = hb % n_blks;
    const int lane = (int) threadIdx.x;
    const int col = b * 32 + lane;
    const bool valid = col < dim;

    const float val = valid ? src[(size_t) t * stride + (size_t) hk * dim + col] : 0.0f;
    float vmin = sq_warp_min(valid ? val : INFINITY);
    float vmax = sq_warp_max(valid ? val : -INFINITY);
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
    const int q_hi = __shfl_down_sync(0xffffffff, q, 16, kWarp);

    SqQ4Block* out = dst + (((size_t) dst_tok * n_kv + hk) * n_blks + b);
    if (lane < 16) out->qs[lane] = (uint8_t) ((q & 0x0F) | ((q_hi & 0x0F) << 4));
    if (lane == 0) {
        out->d = hd;
        out->m = hm;
    }
}

// Projects 16-token page keys through exact Rust-exported d_idx=64 Distilled Visit or Universal WHT indexer,
// writing page_proto[64], page_bmin[64], page_bmax[64] (matching crates/strata-subquad/src/indexer.rs).
// Grid: dim3(n_new_pages, n_kv), Block: 128 (4 warps).
__global__ void build_page_summaries_kernel(
    const SqQ4Block* __restrict__ k_q4,
    const float* __restrict__ k_proj_t,
    const float* __restrict__ k_proj_bias,
    const float* __restrict__ k_norm_weight,
    const float* __restrict__ salience_q,
    const float* __restrict__ salience_scale,
    int n_kv,
    int k_dim,
    int k_blks,
    int d_idx,
    int is_distilled,
    int s_cnt,
    float rms_eps,
    int page_start,
    int max_pages,
    const long long* __restrict__ d_at,
    int dyn_n_tokens,
    float* __restrict__ page_proto,
    float* __restrict__ page_bmin,
    float* __restrict__ page_bmax
) {
    __shared__ float s_kt[kMaxDim];
    __shared__ float s_kidx[kPageTokens][kMaxDIdx];
    __shared__ float s_logits[kPageTokens];

    int p = page_start + (int) blockIdx.x;
    if (d_at) {
        const int pos0 = (int) d_at[0];
        const int p_lo = pos0 / kPageTokens;
        const int p_hi = (pos0 + dyn_n_tokens) / kPageTokens;
        p = p_lo + (int) blockIdx.x;
        if (p >= p_hi) return;
    }
    if (p < 0 || p >= max_pages) return;
    const int hk = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = (int) blockDim.x >> 5;  // 4
    const int tok0 = p * kPageTokens;

    const float* w_mat = k_proj_t + (size_t) hk * d_idx * k_dim;
    const float* w_bias = k_proj_bias + (size_t) hk * d_idx;
    const float* w_norm = k_norm_weight + (size_t) hk * d_idx;

    for (int dt = 0; dt < kPageTokens; ++dt) {
        const SqQ4Block* kb = k_q4 + ((size_t) (tok0 + dt) * n_kv + hk) * (size_t) k_blks;
        for (int col = tid; col < k_dim; col += (int) blockDim.x) {
            const SqQ4Block& blk = kb[col >> 5];
            const int l = col & 31;
            const int nib = (blk.qs[l & 15] >> ((l & 16) >> 2)) & 0x0F;
            s_kt[col] = __half2float(blk.m) + (float) nib * __half2float(blk.d);
        }
        __syncthreads();

        for (int row = warp_id; row < d_idx; row += n_warps) {
            const float* wr = w_mat + (size_t) row * k_dim;
            float dot = 0.0f;
            for (int col = lane; col < k_dim; col += kWarp) {
                dot += wr[col] * s_kt[col];
            }
            dot = sq_warp_sum(dot);
            if (lane == 0) {
                s_kidx[dt][row] = dot + w_bias[row];
            }
        }
        __syncthreads();

        if (is_distilled) {
            if (warp_id == 0) {
                float sq = 0.0f;
                for (int i = lane; i < d_idx; i += kWarp) {
                    const float v = s_kidx[dt][i];
                    sq += v * v;
                }
                sq = sq_warp_sum(sq);
                const float rms = rsqrtf(sq / (float) d_idx + rms_eps);
                for (int i = lane; i < d_idx; i += kWarp) {
                    s_kidx[dt][i] = s_kidx[dt][i] * rms * w_norm[i];
                }
            }
            __syncthreads();
        }
    }

    const size_t out_base = ((size_t) p * n_kv + hk) * (size_t) d_idx;
    for (int i = tid; i < d_idx; i += (int) blockDim.x) {
        float bmin = INFINITY;
        float bmax = -INFINITY;
        float mean = 0.0f;
#pragma unroll
        for (int dt = 0; dt < kPageTokens; ++dt) {
            const float v = s_kidx[dt][i];
            bmin = fminf(bmin, v);
            bmax = fmaxf(bmax, v);
            mean += v;
        }
        page_bmin[out_base + i] = bmin;
        page_bmax[out_base + i] = bmax;
        if (!is_distilled) {
            page_proto[out_base + i] = mean * (1.0f / (float) kPageTokens);
        } else {
            page_proto[out_base + i] = 0.0f;
        }
    }
    __syncthreads();

    if (is_distilled) {
        const float inv_s = 1.0f / (float) max(1, s_cnt);
        for (int si = 0; si < s_cnt; ++si) {
            if (warp_id == 0 && lane < kPageTokens) {
                const float* sq_vec = salience_q + ((size_t) hk * s_cnt + si) * (size_t) d_idx;
                const float sc = salience_scale[hk * s_cnt + si];
                float dot = 0.0f;
                for (int i = 0; i < d_idx; ++i) dot += s_kidx[lane][i] * sq_vec[i];
                s_logits[lane] = dot * sc;
            }
            __syncthreads();
            if (tid == 0) {
                float mx = -INFINITY;
                for (int dt = 0; dt < kPageTokens; ++dt) mx = fmaxf(mx, s_logits[dt]);
                float sw = 0.0f;
                for (int dt = 0; dt < kPageTokens; ++dt) {
                    s_logits[dt] = expf(s_logits[dt] - mx);
                    sw += s_logits[dt];
                }
                const float inv_w = (sw > 0.0f) ? (inv_s / sw) : 0.0f;
                for (int dt = 0; dt < kPageTokens; ++dt) s_logits[dt] *= inv_w;
            }
            __syncthreads();
            for (int i = tid; i < d_idx; i += (int) blockDim.x) {
                float acc = 0.0f;
#pragma unroll
                for (int dt = 0; dt < kPageTokens; ++dt) acc += s_logits[dt] * s_kidx[dt][i];
                page_proto[out_base + i] += acc;
            }
            __syncthreads();
        }
    }
}

// One-shot causal 8-iteration k-means bootstrap + balanced cap reassignment + L2-normalized semantic anchors.
// Grid: dim3(n_kv), Block: 256 (1 thread per cluster c = 0..255).
__global__ void gpu_kmeans_bootstrap_kernel(
    const float* __restrict__ page_proto,
    int n_kv,
    int d_idx,
    int bp,
    float* __restrict__ anchor_centroids,
    int32_t* __restrict__ page_cluster,
    int32_t* __restrict__ cluster_counts,
    float* __restrict__ cluster_proto_sum,
    float* __restrict__ cluster_protos,
    float* __restrict__ cluster_min,
    float* __restrict__ cluster_max,
    float* __restrict__ cluster_k_sum,
    float* __restrict__ cluster_k_sq_sum,
    float* __restrict__ cluster_v_sum,
    float* __restrict__ cluster_k_mean,
    float* __restrict__ cluster_k_var,
    float* __restrict__ cluster_v_mean,
    int k_dim,
    int v_dim
) {
    __shared__ float s_cnorm_sq[kNumClusters];
    __shared__ int s_counts[kNumClusters];
    __shared__ float s_pt[kMaxDIdx];
    __shared__ float s_red_v[8];
    __shared__ int s_red_i[8];
    __shared__ int s_over_c;

    const int hk = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;  // 0..255 (1 thread per cluster)
    const int m_cnt = min(kNumClusters, bp);
    float* cents = anchor_centroids + (size_t) hk * kNumClusters * d_idx;

    // Clear all cluster accumulators for head hk.
    cluster_counts[hk * kNumClusters + tid] = 0;
    float* cps = cluster_proto_sum + ((size_t) hk * kNumClusters + tid) * d_idx;
    float* cp = cluster_protos + ((size_t) hk * kNumClusters + tid) * d_idx;
    float* cmin = cluster_min + ((size_t) hk * kNumClusters + tid) * d_idx;
    float* cmax = cluster_max + ((size_t) hk * kNumClusters + tid) * d_idx;
    for (int i = 0; i < d_idx; ++i) {
        cps[i] = 0.0f;
        cp[i] = 0.0f;
        cmin[i] = INFINITY;
        cmax[i] = -INFINITY;
    }
    float* cks = cluster_k_sum + ((size_t) hk * kNumClusters + tid) * k_dim;
    float* ckq = cluster_k_sq_sum + ((size_t) hk * kNumClusters + tid) * k_dim;
    float* ckm = cluster_k_mean + ((size_t) hk * kNumClusters + tid) * k_dim;
    float* ckv = cluster_k_var + ((size_t) hk * kNumClusters + tid) * k_dim;
    for (int j = 0; j < k_dim; ++j) {
        cks[j] = 0.0f;
        ckq[j] = 0.0f;
        ckm[j] = 0.0f;
        ckv[j] = 0.0f;
    }
    float* cvs = cluster_v_sum + ((size_t) hk * kNumClusters + tid) * v_dim;
    float* cvm = cluster_v_mean + ((size_t) hk * kNumClusters + tid) * v_dim;
    for (int j = 0; j < v_dim; ++j) {
        cvs[j] = 0.0f;
        cvm[j] = 0.0f;
    }

    // Evenly spaced initial centroids matching tree.rs:254.
    if (tid < m_cnt) {
        const int pick = (m_cnt > 1)
                             ? min(bp - 1, (int) rintf(((float) tid * (float) (bp - 1)) / (float) (m_cnt - 1)))
                             : 0;
        const float* src = page_proto + ((size_t) pick * n_kv + hk) * d_idx;
        float* dst = cents + (size_t) tid * d_idx;
        for (int i = 0; i < d_idx; ++i) dst[i] = src[i];
    }
    __syncthreads();

    // 8 Lloyd k-means iterations.
    for (int it = 0; it < 8; ++it) {
        if (tid < m_cnt) {
            const float* ct = cents + (size_t) tid * d_idx;
            float nsq = 0.0f;
            for (int i = 0; i < d_idx; ++i) nsq += ct[i] * ct[i];
            s_cnorm_sq[tid] = nsq;
        }
        __syncthreads();

        for (int p = tid; p < bp; p += kNumClusters) {
            const float* pt = page_proto + ((size_t) p * n_kv + hk) * d_idx;
            int best_c = 0;
            float best_s = -INFINITY;
            for (int c = 0; c < m_cnt; ++c) {
                const float* ct = cents + (size_t) c * d_idx;
                float dot = 0.0f;
                for (int i = 0; i < d_idx; ++i) dot += pt[i] * ct[i];
                const float sc = 2.0f * dot - s_cnorm_sq[c];
                if (sc > best_s) {
                    best_s = sc;
                    best_c = c;
                }
            }
            page_cluster[p * n_kv + hk] = best_c;
        }
        __syncthreads();

        if (tid < m_cnt) {
            float sum_c[kMaxDIdx];
            for (int i = 0; i < d_idx; ++i) sum_c[i] = 0.0f;
            int cnt = 0;
            for (int p = 0; p < bp; ++p) {
                if (page_cluster[p * n_kv + hk] == tid) {
                    const float* pt = page_proto + ((size_t) p * n_kv + hk) * d_idx;
                    for (int i = 0; i < d_idx; ++i) sum_c[i] += pt[i];
                    ++cnt;
                }
            }
            s_counts[tid] = cnt;
            float* dst = cents + (size_t) tid * d_idx;
            if (cnt > 0) {
                const float inv = 1.0f / (float) cnt;
                for (int i = 0; i < d_idx; ++i) dst[i] = sum_c[i] * inv;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int empty_ord = 0;
            for (int c = 0; c < m_cnt; ++c) {
                if (s_counts[c] == 0) {
                    const int pick = (c * 997 + empty_ord * 31) % bp;
                    ++empty_ord;
                    const float* src = page_proto + ((size_t) pick * n_kv + hk) * d_idx;
                    float* dst = cents + (size_t) c * d_idx;
                    for (int i = 0; i < d_idx; ++i) dst[i] = src[i];
                }
            }
        }
        __syncthreads();
    }

    // Balanced capacity enforcement across all 256 threads: boot_cap = ceil(1.5 * bp / m_cnt).
    const int boot_cap = max(1, (3 * bp + 2 * m_cnt - 1) / (2 * m_cnt));
    if (m_cnt > 1 && m_cnt * boot_cap >= bp) {
        if (tid < m_cnt) {
            const float* ct = cents + (size_t) tid * d_idx;
            float nsq = 0.0f;
            for (int i = 0; i < d_idx; ++i) nsq += ct[i] * ct[i];
            s_cnorm_sq[tid] = nsq;
        }
        __syncthreads();
        for (int p = 0; p < bp; ++p) {
            if (tid == 0) s_over_c = page_cluster[p * n_kv + hk];
            if (tid < d_idx) s_pt[tid] = page_proto[((size_t) p * n_kv + hk) * d_idx + tid];
            __syncthreads();
            const int c = s_over_c;
            if (s_counts[c] <= boot_cap) continue;

            float sc = -INFINITY;
            if (tid < m_cnt && s_counts[tid] < boot_cap) {
                const float* ct = cents + (size_t) tid * d_idx;
                float dot = 0.0f;
                for (int i = 0; i < d_idx; ++i) dot += s_pt[i] * ct[i];
                sc = 2.0f * dot - s_cnorm_sq[tid];
            }
            float best_s = -INFINITY;
            int best_open = -1;
            sq_block_argmax256(sc, tid, s_red_v, s_red_i, best_s, best_open);
            if (tid == 0 && best_open >= 0 && isfinite(best_s)) {
                s_counts[c]--;
                s_counts[best_open]++;
                page_cluster[p * n_kv + hk] = best_open;
            }
            __syncthreads();
        }
    }

    // Build L2-normalized cluster anchors matching tree.rs:753-775.
    float anchor_buf[kMaxDIdx];
    for (int i = 0; i < d_idx; ++i) anchor_buf[i] = 0.0f;
    int cnt = 0;
    if (tid < m_cnt) {
        for (int p = 0; p < bp; ++p) {
            if (page_cluster[p * n_kv + hk] == tid) {
                const float* pt = page_proto + ((size_t) p * n_kv + hk) * d_idx;
                float nsq = 0.0f;
                for (int i = 0; i < d_idx; ++i) nsq += pt[i] * pt[i];
                const float inv = (nsq > 1e-24f) ? rsqrtf(nsq) : 0.0f;
                for (int i = 0; i < d_idx; ++i) anchor_buf[i] += pt[i] * inv;
                ++cnt;
            }
        }
        if (cnt == 0) {
            const float* pt = page_proto + ((size_t) (tid % bp) * n_kv + hk) * d_idx;
            for (int i = 0; i < d_idx; ++i) anchor_buf[i] = pt[i];
        }
    }
    float ansq = 0.0f;
    for (int i = 0; i < d_idx; ++i) ansq += anchor_buf[i] * anchor_buf[i];
    const float ainv = (ansq > 1e-24f) ? rsqrtf(ansq) : 0.0f;
    float* dst_anch = cents + (size_t) tid * d_idx;
    for (int i = 0; i < d_idx; ++i) dst_anch[i] = anchor_buf[i] * ainv;
}

// Online causal 64-page block assignment matching tree.rs:785-808.
// Grid: dim3(n_kv), Block: 256 (1 thread per cluster m = 0..255).
__global__ void gpu_assign_online_block_kernel(
    const float* __restrict__ page_proto,
    const float* __restrict__ anchor_centroids,
    const int32_t* __restrict__ cluster_counts,
    int n_kv,
    int d_idx,
    int p0,
    int p1,
    int32_t* __restrict__ page_cluster
) {
    __shared__ int s_cnt[kNumClusters];
    __shared__ float s_pnorm[kMaxDIdx];
    __shared__ float s_red_v[8];
    __shared__ int s_red_i[8];

    const int hk = (int) blockIdx.x;
    const int m = (int) threadIdx.x;
    s_cnt[m] = cluster_counts[hk * kNumClusters + m];
    __syncthreads();

    const float target_avg = fmaxf(1.0f, (float) p0 / (float) kNumClusters);
    const float* my_anch = anchor_centroids + ((size_t) hk * kNumClusters + m) * d_idx;

    for (int p = p0; p < p1; ++p) {
        if (m < d_idx) {
            s_pnorm[m] = page_proto[((size_t) p * n_kv + hk) * d_idx + m];
        }
        __syncthreads();
        if (m == 0) {
            float nsq = 0.0f;
            for (int i = 0; i < d_idx; ++i) nsq += s_pnorm[i] * s_pnorm[i];
            const float inv = (nsq > 1e-24f) ? rsqrtf(nsq) : 0.0f;
            for (int i = 0; i < d_idx; ++i) s_pnorm[i] *= inv;
        }
        __syncthreads();

        float sim = 0.0f;
        for (int i = 0; i < d_idx; ++i) sim += s_pnorm[i] * my_anch[i];
        const float pen = 0.05f * fminf(4.0f, (float) s_cnt[m] / target_avg);
        const float adj = sim - pen;

        float best_v = -INFINITY;
        int best_m = 0;
        sq_block_argmax256(adj, m, s_red_v, s_red_i, best_v, best_m);
        if (m == 0) {
            const int chosen = max(0, best_m);
            page_cluster[p * n_kv + hk] = chosen;
            s_cnt[chosen]++;
        }
        __syncthreads();
    }
}

// Commits assigned pages [p0 .. p1) into semantic cluster prototypes, envelopes, and Barnes-Hut C1v moments.
// Grid: dim3(kNumClusters, n_kv), Block: 128.
__global__ void gpu_commit_assigned_range_kernel(
    const SqQ4Block* __restrict__ k_q4,
    const SqQ4Block* __restrict__ v_q4,
    const float* __restrict__ page_proto,
    const float* __restrict__ page_bmin,
    const float* __restrict__ page_bmax,
    const int32_t* __restrict__ page_cluster,
    int n_kv,
    int k_dim,
    int v_dim,
    int k_blks,
    int v_blks,
    int d_idx,
    int p0,
    int p1,
    int32_t* __restrict__ cluster_counts,
    float* __restrict__ cluster_proto_sum,
    float* __restrict__ cluster_protos,
    float* __restrict__ cluster_min,
    float* __restrict__ cluster_max,
    float* __restrict__ cluster_k_sum,
    float* __restrict__ cluster_k_sq_sum,
    float* __restrict__ cluster_v_sum,
    float* __restrict__ cluster_k_mean,
    float* __restrict__ cluster_k_var,
    float* __restrict__ cluster_v_mean
) {
    __shared__ int s_pages[256];
    __shared__ int s_np;

    const int m = (int) blockIdx.x;
    const int hk = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;

    // Process in chunks of up to 256 pages so s_pages never overflows even on large bootstrap ranges.
    bool touched = false;
    for (int base = p0; base < p1; base += 256) {
        const int end = min(p1, base + 256);
        if (tid == 0) {
            int np = 0;
            for (int p = base; p < end; ++p) {
                if (page_cluster[p * n_kv + hk] == m) {
                    s_pages[np++] = p;
                }
            }
            s_np = np;
            if (np > 0) cluster_counts[hk * kNumClusters + m] += np;
        }
        __syncthreads();

        const int np = s_np;
        if (np == 0) {
            __syncthreads();
            continue;
        }
        touched = true;

        const size_t d_off = ((size_t) hk * kNumClusters + m) * d_idx;
        for (int i = tid; i < d_idx; i += (int) blockDim.x) {
            float psum = cluster_proto_sum[d_off + i];
            float cmin = cluster_min[d_off + i];
            float cmax = cluster_max[d_off + i];
            for (int idx = 0; idx < np; ++idx) {
                const size_t p_off = ((size_t) s_pages[idx] * n_kv + hk) * d_idx + i;
                psum += page_proto[p_off];
                cmin = fminf(cmin, page_bmin[p_off]);
                cmax = fmaxf(cmax, page_bmax[p_off]);
            }
            cluster_proto_sum[d_off + i] = psum;
            cluster_min[d_off + i] = cmin;
            cluster_max[d_off + i] = cmax;
        }

        const size_t k_off = ((size_t) hk * kNumClusters + m) * k_dim;
        for (int col = tid; col < k_dim; col += (int) blockDim.x) {
            const int b = col >> 5;
            const int l = col & 31;
            const int byte_idx = l & 15;
            const int shift = (l & 16) >> 2;
            float ks = 0.0f;
            float ksq = 0.0f;
            for (int idx = 0; idx < np; ++idx) {
                const int tok0 = s_pages[idx] * kPageTokens;
#pragma unroll
                for (int dt = 0; dt < kPageTokens; ++dt) {
                    const SqQ4Block& blk = k_q4[(((size_t) (tok0 + dt) * n_kv + hk) * k_blks) + b];
                    const int nib = (blk.qs[byte_idx] >> shift) & 0x0F;
                    const float kv = __half2float(blk.m) + (float) nib * __half2float(blk.d);
                    ks += kv;
                    ksq += kv * kv;
                }
            }
            cluster_k_sum[k_off + col] += ks;
            cluster_k_sq_sum[k_off + col] += ksq;
        }

        const size_t v_off = ((size_t) hk * kNumClusters + m) * v_dim;
        for (int col = tid; col < v_dim; col += (int) blockDim.x) {
            const int b = col >> 5;
            const int l = col & 31;
            const int byte_idx = l & 15;
            const int shift = (l & 16) >> 2;
            float vs = 0.0f;
            for (int idx = 0; idx < np; ++idx) {
                const int tok0 = s_pages[idx] * kPageTokens;
#pragma unroll
                for (int dt = 0; dt < kPageTokens; ++dt) {
                    const SqQ4Block& blk = v_q4[(((size_t) (tok0 + dt) * n_kv + hk) * v_blks) + b];
                    const int nib = (blk.qs[byte_idx] >> shift) & 0x0F;
                    vs += __half2float(blk.m) + (float) nib * __half2float(blk.d);
                }
            }
            cluster_v_sum[v_off + col] += vs;
        }
        __syncthreads();
    }

    if (!touched) return;
    const int tot_cnt = cluster_counts[hk * kNumClusters + m];
    if (tot_cnt <= 0) return;

    const float inv_c = 1.0f / (float) tot_cnt;
    const float inv_tok = 1.0f / (float) (tot_cnt * kPageTokens);
    const size_t d_off = ((size_t) hk * kNumClusters + m) * d_idx;
    for (int i = tid; i < d_idx; i += (int) blockDim.x) {
        cluster_protos[d_off + i] = cluster_proto_sum[d_off + i] * inv_c;
    }
    const size_t k_off = ((size_t) hk * kNumClusters + m) * k_dim;
    for (int col = tid; col < k_dim; col += (int) blockDim.x) {
        const float km = cluster_k_sum[k_off + col] * inv_tok;
        const float kv = fmaxf(0.0f, cluster_k_sq_sum[k_off + col] * inv_tok - km * km);
        cluster_k_mean[k_off + col] = km;
        cluster_k_var[k_off + col] = kv;
    }
    const size_t v_off = ((size_t) hk * kNumClusters + m) * v_dim;
    for (int col = tid; col < v_dim; col += (int) blockDim.x) {
        cluster_v_mean[v_off + col] = cluster_v_sum[v_off + col] * inv_tok;
    }
}

// Projects representative query rows for all fine blocks and all query heads in parallel across CUs.
// Grid: dim3(n_fine, n_head), Block: 256 (8 warps).
__global__ void gpu_project_queries_kernel(
    const float* __restrict__ q_span,
    const float* __restrict__ q_proj_t,
    const float* __restrict__ q_proj_bias,
    int n_queries_span,
    int n_head,
    int k_dim,
    int d_idx,
    float* __restrict__ out_q_idx
) {
    __shared__ float s_qr[kMaxDim];

    const int fi = (int) blockIdx.x;
    const int hq = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int qi_rep = min(n_queries_span - 1, fi * kFineGran);
    const float* qr_src = q_span + ((size_t) qi_rep * n_head + hq) * k_dim;
    for (int col = tid; col < k_dim; col += 256) s_qr[col] = qr_src[col];
    __syncthreads();

    const float* qw = q_proj_t + (size_t) hq * d_idx * k_dim;
    const float* qb = q_proj_bias + (size_t) hq * d_idx;
    float* dst = out_q_idx + ((size_t) fi * n_head + hq) * d_idx;
    for (int row = warp_id; row < d_idx; row += 8) {
        const float* wr = qw + (size_t) row * k_dim;
        float dot = 0.0f;
        for (int col = lane; col < k_dim; col += kWarp) dot += wr[col] * s_qr[col];
        dot = sq_warp_sum(dot);
        if (lane == 0) dst[row] = dot + qb[row];
    }
}

// Level-2 semantic cluster beam routing with exact per-head GQA logsumexp aggregation (tree.rs:815-898).
// Grid: dim3(n_fine, n_kv), Block: 256 (1 thread per cluster m = 0..255).
__global__ void gpu_route_beams_kernel(
    const float* __restrict__ d_q_idx,
    const float* __restrict__ proto_scale,
    const float* __restrict__ box_weight,
    const int32_t* __restrict__ cluster_counts,
    const float* __restrict__ cluster_protos,
    const float* __restrict__ cluster_min,
    const float* __restrict__ cluster_max,
    int n_head,
    int n_kv,
    int d_idx,
    int committed_pages,
    int beam_clusters,
    const SqDeviceStepParams* __restrict__ d_params,
    uint8_t* __restrict__ out_beam_mask
) {
    __shared__ float s_qidx[kMaxDIdx];
    __shared__ float s_bw[kMaxDIdx];
    __shared__ float s_scores[kNumClusters];
    __shared__ float s_red_v[8];

    if (d_params) {
        committed_pages = d_params->committed_pages;
        beam_clusters = d_params->dyn_beam;
    }

    const int fi = (int) blockIdx.x;
    const int hk = (int) blockIdx.y;
    const int m = (int) threadIdx.x;  // 0..255

    uint8_t* bmask = out_beam_mask + ((size_t) fi * n_kv + hk) * kNumClusters;
    if (committed_pages < kBootstrapPages) {
        bmask[m] = 1;
        return;
    }

    const int cnt_m = cluster_counts[hk * kNumClusters + m];
    const bool active = cnt_m > 0;
    const int n_active = (int) sq_block_sum256(active ? 1.0f : 0.0f, s_red_v);
    if (n_active <= beam_clusters) {
        bmask[m] = active ? 1 : 0;
        return;
    }
    bmask[m] = 0;

    const int group_size = n_head / n_kv;
    if (m < d_idx) s_bw[m] = box_weight[(size_t) hk * d_idx + m];
    const size_t c_off = ((size_t) hk * kNumClusters + m) * d_idx;
    const float* c_proto = cluster_protos + c_off;
    const float* c_min = cluster_min + c_off;
    const float* c_max = cluster_max + c_off;

    float agg_m = -INFINITY;
    float agg_l = 0.0f;

    for (int g = 0; g < group_size; ++g) {
        const int hq = hk * group_size + g;
        if (m < d_idx) s_qidx[m] = d_q_idx[((size_t) fi * n_head + hq) * d_idx + m];
        __syncthreads();

        float raw_s = -INFINITY;
        if (active) {
            const float ps = proto_scale[hq];
            float dp = 0.0f;
            float bx = 0.0f;
            for (int i = 0; i < d_idx; ++i) {
                const float qi_v = s_qidx[i];
                const float wq = qi_v * s_bw[i];
                dp += qi_v * c_proto[i];
                bx += wq * (wq >= 0.0f ? c_max[i] : c_min[i]);
            }
            raw_s = ps * dp + bx;
        }

        const float max_s = sq_block_max256(raw_s, s_red_v);
        const float sum_e = sq_block_sum256(active ? expf(raw_s - max_s) : 0.0f, s_red_v);
        const float lse_g = max_s + logf(fmaxf(sum_e, 1e-30f));

        if (active) {
            const float norm_s = raw_s - lse_g;
            const float m_new = fmaxf(agg_m, norm_s);
            const float alpha = (agg_m == -INFINITY) ? 0.0f : expf(agg_m - m_new);
            agg_l = agg_l * alpha + expf(norm_s - m_new);
            agg_m = m_new;
        }
        __syncthreads();
    }

    s_scores[m] = active ? (agg_m + logf(fmaxf(agg_l, 1e-30f))) : -INFINITY;
    __syncthreads();

    // Zero-barrier exact rank selection of top beam_clusters out of 256 in shared memory.
    const float ms = s_scores[m];
    if (isfinite(ms)) {
        int better = 0;
#pragma unroll 16
        for (int c = 0; c < kNumClusters; ++c) {
            const float cs = s_scores[c];
            if (cs > ms || (cs == ms && c < m)) ++better;
        }
        bmask[m] = (better < beam_clusters) ? 1 : 0;
    }
}

// Compile-time VGPR-unrolled Q4_1 sparse page gather + exact per-semantic-cluster Barnes-Hut C1v merge (zero spill).
// Grid: dim3(n_kv * gqa_tiles_per_kv, n_queries_span, split_k), Block: 128 (4 warps).
template <int KBlks, int VBlks, int GqaTile>
__global__ void __launch_bounds__(kAttnWarps * kWarp) subquad_attend_far_kernel(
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
    __shared__ float sm_m[kAttnWarps];
    __shared__ float sm_l[kAttnWarps];
    __shared__ float sm_o[kAttnWarps][VBlks * kWarp];

    if (d_params) {
        committed_pages = d_params->committed_pages;
        anchor_pages = d_params->eff_anchors;
    }
    if (d_at) {
        span_pos0 = (int64_t) d_at[0];
        gpu_len = min(max_gpu_tokens, max(0, (int) span_pos0 + (block_context_only ? 0 : n_queries_span)));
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
    const int global_warp = sk * kAttnWarps + warp_id;
    const int total_warps = split_k * kAttnWarps;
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
                for (int gh = 0; gh < GqaTile; ++gh) {
                    dot[gh] += q_reg[gh][b] * kv;
                }
            }
        }

        float alpha[GqaTile];
        float beta[GqaTile];
#pragma unroll
        for (int gh = 0; gh < GqaTile; ++gh) {
            if (gh < n_g) {
                float s = sq_warp_sum(dot[gh]) * scale;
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

    // Per-semantic-cluster Barnes-Hut C1v 2nd-order cumulant tail compensation (tree.rs:1062-1153).
    if (committed_pages >= kBootstrapPages) {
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
                    const float mu_s = sq_warp_sum(raw_mu[gh]) * scale;
                    const float var_s = sq_warp_sum(raw_var[gh]) * scale_sq;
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
        for (int w = 0; w < kAttnWarps; ++w) m_tot = fmaxf(m_tot, sm_m[w]);

        if (!isfinite(m_tot)) {
            for (int d = tid; d < v_dim; d += (int) blockDim.x) dst_out[d] = 0.0f;
            if (tid == 0) {
                dst_ml[0] = -INFINITY;
                dst_ml[1] = 0.0f;
            }
        } else {
            float w_scale[kAttnWarps];
            float l_tot = 0.0f;
#pragma unroll
            for (int w = 0; w < kAttnWarps; ++w) {
                w_scale[w] = (sm_m[w] == -INFINITY) ? 0.0f : expf(sm_m[w] - m_tot);
                l_tot += sm_l[w] * w_scale[w];
            }
            const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            for (int d = tid; d < v_dim; d += (int) blockDim.x) {
                float acc = 0.0f;
#pragma unroll
                for (int w = 0; w < kAttnWarps; ++w) acc += w_scale[w] * sm_o[w][d];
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

__global__ void subquad_reduce_splits_kernel(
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

__global__ void subquad_inkling_merge_kernel(
    int nh,
    int dim,
    const float* __restrict__ d_sink,
    const float* __restrict__ d_gate,
    float* __restrict__ d_near_out,
    const float* __restrict__ d_near_ml,
    const float* __restrict__ d_far_out,
    const float* __restrict__ d_far_ml,
    bool has_gpu_far
) {
    const int th = (int) blockIdx.x;
    if (th >= nh) return;
    const float m_near = d_near_ml[2 * th + 0];
    const float l_near = d_near_ml[2 * th + 1];
    const float sk = d_sink[th];

    bool has_far = false;
    float lse_far = -INFINITY;
    if (has_gpu_far) {
        const float mf = d_far_ml[2 * th + 0];
        const float lf = d_far_ml[2 * th + 1];
        if (isfinite(mf) && lf > 0.0f) {
            has_far = true;
            lse_far = (mf + logf(lf)) - sk;
        }
    }

    float m_fin = fmaxf(0.0f, m_near);
    if (has_far) m_fin = fmaxf(m_fin, lse_far);
    const float f_near = isfinite(m_near) ? expf(m_near - m_fin) : 0.0f;
    const float f_far = has_far ? expf(lse_far - m_fin) : 0.0f;
    const float denom = l_near * f_near + f_far + expf(-m_fin);
    const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    float* near_row = d_near_out + (size_t) th * dim;
    const float* far_row = has_far ? (d_far_out + (size_t) th * dim) : nullptr;
    const float* gate_row = d_gate ? (d_gate + (size_t) th * dim) : nullptr;

    for (int d = (int) threadIdx.x; d < dim; d += (int) blockDim.x) {
        float v = (near_row[d] * f_near + (has_far ? far_row[d] * f_far : 0.0f)) * inv;
        if (gate_row) v *= 1.0f / (1.0f + expf(-gate_row[d]));
        near_row[d] = v;
    }
}

struct LayerIndexerGpu {
    int d_idx = 64;
    int is_distilled = 0;
    int s_cnt = 1;
    float rms_eps = 1e-6f;
    float* d_k_proj_t = nullptr;
    float* d_k_proj_bias = nullptr;
    float* d_k_norm_weight = nullptr;
    float* d_salience_q = nullptr;
    float* d_salience_scale = nullptr;
    float* d_q_proj_t = nullptr;
    float* d_q_proj_bias = nullptr;
    float* d_proto_scale = nullptr;
    float* d_box_weight = nullptr;

    void free_device() noexcept {
        if (d_k_proj_t) { (void) cudaFree(d_k_proj_t); d_k_proj_t = nullptr; }
        if (d_k_proj_bias) { (void) cudaFree(d_k_proj_bias); d_k_proj_bias = nullptr; }
        if (d_k_norm_weight) { (void) cudaFree(d_k_norm_weight); d_k_norm_weight = nullptr; }
        if (d_salience_q) { (void) cudaFree(d_salience_q); d_salience_q = nullptr; }
        if (d_salience_scale) { (void) cudaFree(d_salience_scale); d_salience_scale = nullptr; }
        if (d_q_proj_t) { (void) cudaFree(d_q_proj_t); d_q_proj_t = nullptr; }
        if (d_q_proj_bias) { (void) cudaFree(d_q_proj_bias); d_q_proj_bias = nullptr; }
        if (d_proto_scale) { (void) cudaFree(d_proto_scale); d_proto_scale = nullptr; }
        if (d_box_weight) { (void) cudaFree(d_box_weight); d_box_weight = nullptr; }
    }
};

struct LayerSeqBuffers {
    int alloc_tokens = 0;
    int len = 0;
    int sealed_pages = 0;
    int committed_pages = 0;
    bool bootstrapped = false;

    SqQ4Block* d_k_q4 = nullptr;
    SqQ4Block* d_v_q4 = nullptr;
    float* d_page_proto = nullptr;
    float* d_page_bmin = nullptr;
    float* d_page_bmax = nullptr;
    int32_t* d_page_cluster = nullptr;

    // Fixed-size per-KV-head semantic cluster state (M = 256 clusters).
    bool clusters_allocated = false;
    float* d_anchor_centroids = nullptr;
    int32_t* d_cluster_counts = nullptr;
    float* d_cluster_proto_sum = nullptr;
    float* d_cluster_protos = nullptr;
    float* d_cluster_min = nullptr;
    float* d_cluster_max = nullptr;
    float* d_cluster_k_sum = nullptr;
    float* d_cluster_k_sq_sum = nullptr;
    float* d_cluster_v_sum = nullptr;
    float* d_cluster_k_mean = nullptr;
    float* d_cluster_k_var = nullptr;
    float* d_cluster_v_mean = nullptr;

    void free_device() noexcept {
        if (d_k_q4) { (void) cudaFree(d_k_q4); d_k_q4 = nullptr; }
        if (d_v_q4) { (void) cudaFree(d_v_q4); d_v_q4 = nullptr; }
        if (d_page_proto) { (void) cudaFree(d_page_proto); d_page_proto = nullptr; }
        if (d_page_bmin) { (void) cudaFree(d_page_bmin); d_page_bmin = nullptr; }
        if (d_page_bmax) { (void) cudaFree(d_page_bmax); d_page_bmax = nullptr; }
        if (d_page_cluster) { (void) cudaFree(d_page_cluster); d_page_cluster = nullptr; }
        if (d_anchor_centroids) { (void) cudaFree(d_anchor_centroids); d_anchor_centroids = nullptr; }
        if (d_cluster_counts) { (void) cudaFree(d_cluster_counts); d_cluster_counts = nullptr; }
        if (d_cluster_proto_sum) { (void) cudaFree(d_cluster_proto_sum); d_cluster_proto_sum = nullptr; }
        if (d_cluster_protos) { (void) cudaFree(d_cluster_protos); d_cluster_protos = nullptr; }
        if (d_cluster_min) { (void) cudaFree(d_cluster_min); d_cluster_min = nullptr; }
        if (d_cluster_max) { (void) cudaFree(d_cluster_max); d_cluster_max = nullptr; }
        if (d_cluster_k_sum) { (void) cudaFree(d_cluster_k_sum); d_cluster_k_sum = nullptr; }
        if (d_cluster_k_sq_sum) { (void) cudaFree(d_cluster_k_sq_sum); d_cluster_k_sq_sum = nullptr; }
        if (d_cluster_v_sum) { (void) cudaFree(d_cluster_v_sum); d_cluster_v_sum = nullptr; }
        if (d_cluster_k_mean) { (void) cudaFree(d_cluster_k_mean); d_cluster_k_mean = nullptr; }
        if (d_cluster_k_var) { (void) cudaFree(d_cluster_k_var); d_cluster_k_var = nullptr; }
        if (d_cluster_v_mean) { (void) cudaFree(d_cluster_v_mean); d_cluster_v_mean = nullptr; }
        alloc_tokens = 0;
        len = 0;
        sealed_pages = 0;
        committed_pages = 0;
        bootstrapped = false;
        clusters_allocated = false;
    }
};

struct LayerGeometry {
    int n_head = 0;
    int n_kv = 0;
    int k_dim = 0;
    int v_dim = 0;
    int k_blks = 0;
    int v_blks = 0;
    float softcap = 0.0f;
};

}  // namespace

struct SubQuadGpuPool {
    int num_layers = 0;
    int max_seqs = 0;
    int max_tokens = 0;
    int min_seq_len = 8192;
    int max_n_kv = 1;
    int max_n_head = 1;
    int max_hv = 1;
    int scratch_cap_pages = 0;

    std::vector<LayerGeometry> layers;
    std::vector<LayerIndexerGpu> indexers;
    std::vector<uint8_t> is_draft_layer;
    std::vector<int> host_layer_idx;
    std::vector<int> clsa_leader;
    std::vector<uint8_t> clsa_has_follower;
    ClsaConfig clsa_cfg{};
    ClsaShortlistStamp clsa_stamp{};
    bool wmma_supported = false;
    bool wmma_enabled = true;
    std::vector<std::vector<LayerSeqBuffers>> seqs;

    // Routing workspace for up to kMaxFineChunk = 32 fine blocks (512 queries) per kernel batch.
    uint8_t* d_beam_mask = nullptr;
    int32_t* d_route_ref_fi = nullptr;
    int32_t* d_clsa_leader_ref_fi = nullptr;
    int32_t* d_clsa_pages = nullptr;
    int32_t* d_clsa_n = nullptr;
    int32_t* d_routed_horizon = nullptr;
    int32_t* d_n_sel = nullptr;
    int32_t* d_sel_pages = nullptr;
    uint32_t* d_sel_cluster_counts = nullptr;
    int32_t* d_cand_pids = nullptr;
    float* d_cand_agg_max = nullptr;
    float* d_cand_agg_sum = nullptr;
    float* d_split_out = nullptr;
    float* d_split_ml = nullptr;
    float* d_q_idx = nullptr;
    SqDeviceStepParams* d_step_params = nullptr;
    SqDeviceStepParams h_step_params{0, 0, 0, 0};

    void rebuild_clsa_pairs() noexcept {
        (void) build_clsa_pair_plan_into(
            layers, host_layer_idx, is_draft_layer, clsa_cfg, clsa_leader, clsa_has_follower);
        clsa_stamp.reset();
    }

    ~SubQuadGpuPool() {
        for (auto& ix : indexers) ix.free_device();
        for (auto& s : seqs) {
            for (auto& lb : s) lb.free_device();
        }
        if (d_beam_mask) (void) cudaFree(d_beam_mask);
        if (d_route_ref_fi) (void) cudaFree(d_route_ref_fi);
        if (d_clsa_leader_ref_fi) (void) cudaFree(d_clsa_leader_ref_fi);
        if (d_clsa_pages) (void) cudaFree(d_clsa_pages);
        if (d_clsa_n) (void) cudaFree(d_clsa_n);
        if (d_routed_horizon) (void) cudaFree(d_routed_horizon);
        if (d_n_sel) (void) cudaFree(d_n_sel);
        if (d_sel_pages) (void) cudaFree(d_sel_pages);
        if (d_sel_cluster_counts) (void) cudaFree(d_sel_cluster_counts);
        if (d_cand_pids) (void) cudaFree(d_cand_pids);
        if (d_cand_agg_max) (void) cudaFree(d_cand_agg_max);
        if (d_cand_agg_sum) (void) cudaFree(d_cand_agg_sum);
        if (d_split_out) (void) cudaFree(d_split_out);
        if (d_split_ml) (void) cudaFree(d_split_ml);
        if (d_q_idx) (void) cudaFree(d_q_idx);
        if (d_step_params) (void) cudaFree(d_step_params);
    }

    bool ensure_cand_scratch(int needed_pages) {
        if (needed_pages <= scratch_cap_pages) return true;
        const int new_cap = std::max(512, ((needed_pages + 255) / 256) * 256);
        const size_t fhk = (size_t) kMaxFineChunk * (size_t) max_n_kv;
        int32_t* np = nullptr;
        float* nm = nullptr;
        float* ns = nullptr;
        if (cudaMalloc(&np, fhk * (size_t) new_cap * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&nm, fhk * (size_t) new_cap * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&ns, fhk * (size_t) new_cap * sizeof(float)) != cudaSuccess) {
            if (np) (void) cudaFree(np);
            if (nm) (void) cudaFree(nm);
            if (ns) (void) cudaFree(ns);
            (void) cudaGetLastError();
            return false;
        }
        if (d_cand_pids) (void) cudaFree(d_cand_pids);
        if (d_cand_agg_max) (void) cudaFree(d_cand_agg_max);
        if (d_cand_agg_sum) (void) cudaFree(d_cand_agg_sum);
        d_cand_pids = np;
        d_cand_agg_max = nm;
        d_cand_agg_sum = ns;
        scratch_cap_pages = new_cap;
        return true;
    }

    bool ensure_cluster_buffers(int seq_id, int sq_layer) {
        LayerSeqBuffers& b = seqs[(size_t) seq_id][(size_t) sq_layer];
        if (b.clusters_allocated) return true;
        const LayerGeometry& g = layers[(size_t) sq_layer];
        const int d_idx = indexers[(size_t) sq_layer].d_idx;
        const size_t hc = (size_t) g.n_kv * kNumClusters;

        if (cudaMalloc(&b.d_anchor_centroids, hc * d_idx * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&b.d_cluster_counts, hc * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&b.d_cluster_proto_sum, hc * d_idx * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&b.d_cluster_protos, hc * d_idx * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&b.d_cluster_min, hc * d_idx * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&b.d_cluster_max, hc * d_idx * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&b.d_cluster_k_sum, hc * g.k_dim * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&b.d_cluster_k_sq_sum, hc * g.k_dim * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&b.d_cluster_v_sum, hc * g.v_dim * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&b.d_cluster_k_mean, hc * g.k_dim * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&b.d_cluster_k_var, hc * g.k_dim * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&b.d_cluster_v_mean, hc * g.v_dim * sizeof(float)) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        b.clusters_allocated = true;
        return true;
    }

    bool ensure_seq_capacity(int seq_id, int sq_layer, int want_tokens, cudaStream_t st) {
        LayerSeqBuffers& b = seqs[(size_t) seq_id][(size_t) sq_layer];
        if (want_tokens <= b.alloc_tokens) return true;
        if (want_tokens > max_tokens) return false;

        const LayerGeometry& g = layers[(size_t) sq_layer];
        const int d_idx = indexers[(size_t) sq_layer].d_idx;

        int new_tok = 0;
        if (b.alloc_tokens == 0) {
            size_t cur_free = 0, cur_tot = 0;
            int safe_init = 8192;
            if (cudaMemGetInfo(&cur_free, &cur_tot) == cudaSuccess && cur_free > 0) {
                size_t per_tok_all = 0;
                for (const LayerGeometry& lg : layers) {
                    per_tok_all += (size_t) lg.n_kv * (size_t) (lg.k_blks + lg.v_blks) * sizeof(SqQ4Block)
                                   + (size_t) lg.n_kv * 52;
                }
                const size_t fit = (cur_free * 3 / 5) / std::max<size_t>(1, per_tok_all);
                safe_init = (int) std::min<size_t>((size_t) max_tokens, std::max<size_t>(8192, fit));
            } else {
                (void) cudaGetLastError();
            }
            new_tok = std::max(want_tokens, std::min(max_tokens, safe_init));
        } else {
            new_tok = b.alloc_tokens * 2;
            while (new_tok < want_tokens) new_tok *= 2;
        }
        new_tok = std::min(new_tok, max_tokens);
        new_tok = ((new_tok + 255) / 256) * 256;
        if (new_tok < want_tokens) return false;

        const size_t n_pages = (size_t) (new_tok / kPageTokens);
        if (!ensure_cand_scratch((int) n_pages)) return false;

        const size_t old_k_bytes = (size_t) b.len * g.n_kv * g.k_blks * sizeof(SqQ4Block);
        const size_t old_v_bytes = (size_t) b.len * g.n_kv * g.v_blks * sizeof(SqQ4Block);
        const size_t old_p_bytes = (size_t) b.sealed_pages * g.n_kv * d_idx * sizeof(float);
        const size_t old_c_bytes = (size_t) b.sealed_pages * g.n_kv * sizeof(int32_t);
        std::vector<uint8_t> hk, hv, hpp, hpmin, hpmax, hpc;
        if (b.len > 0) {
            hk.resize(old_k_bytes);
            hv.resize(old_v_bytes);
            sq_ck(cudaMemcpyAsync(hk.data(), b.d_k_q4, old_k_bytes, cudaMemcpyDeviceToHost, st), "stage k");
            sq_ck(cudaMemcpyAsync(hv.data(), b.d_v_q4, old_v_bytes, cudaMemcpyDeviceToHost, st), "stage v");
            if (b.sealed_pages > 0) {
                hpp.resize(old_p_bytes);
                hpmin.resize(old_p_bytes);
                hpmax.resize(old_p_bytes);
                hpc.resize(old_c_bytes);
                sq_ck(cudaMemcpyAsync(hpp.data(), b.d_page_proto, old_p_bytes, cudaMemcpyDeviceToHost, st), "stage proto");
                sq_ck(cudaMemcpyAsync(hpmin.data(), b.d_page_bmin, old_p_bytes, cudaMemcpyDeviceToHost, st), "stage bmin");
                sq_ck(cudaMemcpyAsync(hpmax.data(), b.d_page_bmax, old_p_bytes, cudaMemcpyDeviceToHost, st), "stage bmax");
                sq_ck(cudaMemcpyAsync(hpc.data(), b.d_page_cluster, old_c_bytes, cudaMemcpyDeviceToHost, st), "stage pc");
            }
            sq_ck(cudaStreamSynchronize(st), "stage sync");
            if (b.d_k_q4) { (void) cudaFree(b.d_k_q4); b.d_k_q4 = nullptr; }
            if (b.d_v_q4) { (void) cudaFree(b.d_v_q4); b.d_v_q4 = nullptr; }
            if (b.d_page_proto) { (void) cudaFree(b.d_page_proto); b.d_page_proto = nullptr; }
            if (b.d_page_bmin) { (void) cudaFree(b.d_page_bmin); b.d_page_bmin = nullptr; }
            if (b.d_page_bmax) { (void) cudaFree(b.d_page_bmax); b.d_page_bmax = nullptr; }
            if (b.d_page_cluster) { (void) cudaFree(b.d_page_cluster); b.d_page_cluster = nullptr; }
            b.alloc_tokens = 0;
        }

        SqQ4Block* nk = nullptr;
        SqQ4Block* nv = nullptr;
        float* npp = nullptr;
        float* npmin = nullptr;
        float* npmax = nullptr;
        int32_t* npc = nullptr;

        auto cleanup = [&]() {
            if (nk) (void) cudaFree(nk);
            if (nv) (void) cudaFree(nv);
            if (npp) (void) cudaFree(npp);
            if (npmin) (void) cudaFree(npmin);
            if (npmax) (void) cudaFree(npmax);
            if (npc) (void) cudaFree(npc);
            (void) cudaGetLastError();
        };

        if (cudaMalloc(&nk, (size_t) new_tok * g.n_kv * g.k_blks * sizeof(SqQ4Block)) != cudaSuccess ||
            cudaMalloc(&nv, (size_t) new_tok * g.n_kv * g.v_blks * sizeof(SqQ4Block)) != cudaSuccess ||
            cudaMalloc(&npp, n_pages * g.n_kv * d_idx * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&npmin, n_pages * g.n_kv * d_idx * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&npmax, n_pages * g.n_kv * d_idx * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&npc, n_pages * g.n_kv * sizeof(int32_t)) != cudaSuccess) {
            cleanup();
            // Step down to exact aligned want_tokens before giving up to host RAM spill.
            const int min_aligned = ((want_tokens + 255) / 256) * 256;
            if (hk.empty() && new_tok > min_aligned) {
                new_tok = min_aligned;
                const size_t min_pages = (size_t) (new_tok / kPageTokens);
                if (cudaMalloc(&nk, (size_t) new_tok * g.n_kv * g.k_blks * sizeof(SqQ4Block)) != cudaSuccess ||
                    cudaMalloc(&nv, (size_t) new_tok * g.n_kv * g.v_blks * sizeof(SqQ4Block)) != cudaSuccess ||
                    cudaMalloc(&npp, min_pages * g.n_kv * d_idx * sizeof(float)) != cudaSuccess ||
                    cudaMalloc(&npmin, min_pages * g.n_kv * d_idx * sizeof(float)) != cudaSuccess ||
                    cudaMalloc(&npmax, min_pages * g.n_kv * d_idx * sizeof(float)) != cudaSuccess ||
                    cudaMalloc(&npc, min_pages * g.n_kv * sizeof(int32_t)) != cudaSuccess) {
                    cleanup();
                    return false;
                }
                sq_ck(cudaMemsetAsync(npc, 0xFF, min_pages * g.n_kv * sizeof(int32_t), st), "init page_cluster -1");
                b.d_k_q4 = nk;
                b.d_v_q4 = nv;
                b.d_page_proto = npp;
                b.d_page_bmin = npmin;
                b.d_page_bmax = npmax;
                b.d_page_cluster = npc;
                b.alloc_tokens = new_tok;
                return true;
            }
            b.len = 0;
            b.sealed_pages = 0;
            b.committed_pages = 0;
            b.bootstrapped = false;
            return false;
        }
        sq_ck(cudaMemsetAsync(npc, 0xFF, n_pages * g.n_kv * sizeof(int32_t), st), "init page_cluster -1");

        if (!hk.empty()) {
            sq_ck(cudaMemcpyAsync(nk, hk.data(), old_k_bytes, cudaMemcpyHostToDevice, st), "restore k");
            sq_ck(cudaMemcpyAsync(nv, hv.data(), old_v_bytes, cudaMemcpyHostToDevice, st), "restore v");
            if (!hpp.empty()) {
                sq_ck(cudaMemcpyAsync(npp, hpp.data(), old_p_bytes, cudaMemcpyHostToDevice, st), "restore proto");
                sq_ck(cudaMemcpyAsync(npmin, hpmin.data(), old_p_bytes, cudaMemcpyHostToDevice, st), "restore bmin");
                sq_ck(cudaMemcpyAsync(npmax, hpmax.data(), old_p_bytes, cudaMemcpyHostToDevice, st), "restore bmax");
                sq_ck(cudaMemcpyAsync(npc, hpc.data(), old_c_bytes, cudaMemcpyHostToDevice, st), "restore pc");
            }
            sq_ck(cudaStreamSynchronize(st), "restore sync");
        }

        b.d_k_q4 = nk;
        b.d_v_q4 = nv;
        b.d_page_proto = npp;
        b.d_page_bmin = npmin;
        b.d_page_bmax = npmax;
        b.d_page_cluster = npc;
        b.alloc_tokens = new_tok;
        return true;
    }

    void sync_commits_to(int seq_id, int sq_layer, int target_epoch, cudaStream_t st) {
        LayerSeqBuffers& b = seqs[(size_t) seq_id][(size_t) sq_layer];
        const LayerGeometry& g = layers[(size_t) sq_layer];
        const int d_idx = indexers[(size_t) sq_layer].d_idx;
        const int target = std::min(target_epoch, b.sealed_pages);
        if (target < kBootstrapPages || target <= b.committed_pages) return;
        if (!ensure_cluster_buffers(seq_id, sq_layer)) return;

        if (!b.bootstrapped || b.committed_pages < kBootstrapPages) {
            gpu_kmeans_bootstrap_kernel<<<g.n_kv, kNumClusters, 0, st>>>(
                b.d_page_proto, g.n_kv, d_idx, kBootstrapPages,
                b.d_anchor_centroids, b.d_page_cluster, b.d_cluster_counts,
                b.d_cluster_proto_sum, b.d_cluster_protos, b.d_cluster_min, b.d_cluster_max,
                b.d_cluster_k_sum, b.d_cluster_k_sq_sum, b.d_cluster_v_sum,
                b.d_cluster_k_mean, b.d_cluster_k_var, b.d_cluster_v_mean,
                g.k_dim, g.v_dim);
            gpu_commit_assigned_range_kernel<<<dim3(kNumClusters, g.n_kv), 128, 0, st>>>(
                b.d_k_q4, b.d_v_q4, b.d_page_proto, b.d_page_bmin, b.d_page_bmax, b.d_page_cluster,
                g.n_kv, g.k_dim, g.v_dim, g.k_blks, g.v_blks, d_idx, 0, kBootstrapPages,
                b.d_cluster_counts, b.d_cluster_proto_sum, b.d_cluster_protos, b.d_cluster_min, b.d_cluster_max,
                b.d_cluster_k_sum, b.d_cluster_k_sq_sum, b.d_cluster_v_sum,
                b.d_cluster_k_mean, b.d_cluster_k_var, b.d_cluster_v_mean);
            b.bootstrapped = true;
            b.committed_pages = kBootstrapPages;
        }

        int p0 = b.committed_pages;
        while (p0 + kCommitBlockPages <= target) {
            const int p1 = p0 + kCommitBlockPages;
            gpu_assign_online_block_kernel<<<g.n_kv, kNumClusters, 0, st>>>(
                b.d_page_proto, b.d_anchor_centroids, b.d_cluster_counts,
                g.n_kv, d_idx, p0, p1, b.d_page_cluster);
            gpu_commit_assigned_range_kernel<<<dim3(kNumClusters, g.n_kv), 128, 0, st>>>(
                b.d_k_q4, b.d_v_q4, b.d_page_proto, b.d_page_bmin, b.d_page_bmax, b.d_page_cluster,
                g.n_kv, g.k_dim, g.v_dim, g.k_blks, g.v_blks, d_idx, p0, p1,
                b.d_cluster_counts, b.d_cluster_proto_sum, b.d_cluster_protos, b.d_cluster_min, b.d_cluster_max,
                b.d_cluster_k_sum, b.d_cluster_k_sq_sum, b.d_cluster_v_sum,
                b.d_cluster_k_mean, b.d_cluster_k_var, b.d_cluster_v_mean);
            p0 = p1;
            b.committed_pages = p0;
        }
    }
};

SubQuadGpuPool* subquad_gpu_create(
    const SubQuadEngine* rust_eng,
    const SubQuadLayerSpecEx* specs,
    int num_layers,
    int max_seqs,
    int max_batch_rows,
    int max_context_tokens,
    int min_subq_seq_len
) {
    (void) max_batch_rows;
    if (!rust_eng || !specs || num_layers <= 0 || max_seqs <= 0) return nullptr;

    int max_n_kv = 1;
    int max_n_head = 1;
    int max_hv = 1;
    for (int i = 0; i < num_layers; ++i) {
        const int kd = specs[i].k_dim;
        const int vd = specs[i].v_dim > 0 ? specs[i].v_dim : kd;
        if (kd <= 0 || kd > kMaxDim || vd <= 0 || vd > kMaxDim || specs[i].num_kv_heads <= 0) {
            return nullptr;
        }
        max_n_kv = std::max(max_n_kv, (int) specs[i].num_kv_heads);
        max_n_head = std::max(max_n_head, (int) specs[i].num_q_heads);
        max_hv = std::max(max_hv, (int) specs[i].num_q_heads * vd);
    }

    size_t free_vram = 0, total_vram = 0;
    if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }

    const int eff_ctx = max_context_tokens > 0 ? max_context_tokens : 1048576;
    int32_t planned_gpu_tokens = 0;
    if (strata_subquad_plan_gpu_tier(rust_eng, (uint64_t) free_vram, (uint64_t) total_vram, eff_ctx,
                                     &planned_gpu_tokens) != 0 ||
        planned_gpu_tokens < 256) {
        return nullptr;
    }

    auto* pool = new SubQuadGpuPool();
    pool->num_layers = num_layers;
    pool->max_seqs = max_seqs;
    pool->max_tokens = planned_gpu_tokens;
    pool->min_seq_len = std::max(0, min_subq_seq_len);
    pool->max_n_kv = max_n_kv;
    pool->max_n_head = max_n_head;
    pool->max_hv = max_hv;

    pool->layers.resize((size_t) num_layers);
    pool->indexers.resize((size_t) num_layers);
    pool->is_draft_layer.assign((size_t) num_layers, 0);
    pool->host_layer_idx.assign((size_t) num_layers, -1);
    pool->clsa_leader.assign((size_t) num_layers, -1);
    pool->clsa_has_follower.assign((size_t) num_layers, 0);
    pool->clsa_cfg = parse_clsa_env();
    if (const char* wmma_env = std::getenv("STRATA_SUBQUAD_WMMA"); wmma_env && wmma_env[0] == '0') {
        pool->wmma_enabled = false;
    }
    pool->wmma_supported = query_subquad_wmma_supported();
    for (int i = 0; i < num_layers; ++i) {
        LayerGeometry g{};
        g.n_head = specs[i].num_q_heads;
        g.n_kv = specs[i].num_kv_heads;
        g.k_dim = specs[i].k_dim;
        g.v_dim = specs[i].v_dim > 0 ? specs[i].v_dim : g.k_dim;
        g.k_blks = (g.k_dim + 31) / 32;
        g.v_blks = (g.v_dim + 31) / 32;
        g.softcap = specs[i].logit_softcap;
        pool->layers[(size_t) i] = g;

        SubQuadExportedIndexer meta{};
        if (strata_subquad_export_gpu_indexer(rust_eng, i, &meta,
                                              nullptr, nullptr, nullptr, nullptr, nullptr,
                                              nullptr, nullptr, nullptr, nullptr) != 0 ||
            meta.d_idx <= 0 || meta.d_idx > kMaxDIdx) {
            delete pool;
            return nullptr;
        }
        const int d = meta.d_idx;
        const int sc = std::max(1, (int) meta.num_salience_protos);
        std::vector<float> hk_proj((size_t) g.n_kv * d * g.k_dim);
        std::vector<float> hk_bias((size_t) g.n_kv * d);
        std::vector<float> hk_norm((size_t) g.n_kv * d);
        std::vector<float> hsal_q((size_t) g.n_kv * sc * d);
        std::vector<float> hsal_sc((size_t) g.n_kv * sc);
        std::vector<float> hq_proj((size_t) g.n_head * d * g.k_dim);
        std::vector<float> hq_bias((size_t) g.n_head * d);
        std::vector<float> hproto_sc((size_t) g.n_head);
        std::vector<float> hbox_w((size_t) g.n_kv * d);

        if (strata_subquad_export_gpu_indexer(
                rust_eng, i, &meta,
                hk_proj.data(), hk_bias.data(), hk_norm.data(),
                hsal_q.data(), hsal_sc.data(),
                hq_proj.data(), hq_bias.data(), hproto_sc.data(), hbox_w.data()) != 0) {
            delete pool;
            return nullptr;
        }

        LayerIndexerGpu& ix = pool->indexers[(size_t) i];
        ix.d_idx = d;
        ix.is_distilled = meta.is_distilled;
        ix.s_cnt = sc;
        ix.rms_eps = meta.rms_eps;

        auto up = [&](float** dst, const std::vector<float>& src) -> bool {
            if (cudaMalloc(dst, src.size() * sizeof(float)) != cudaSuccess) return false;
            if (cudaMemcpy(*dst, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
            return true;
        };
        if (!up(&ix.d_k_proj_t, hk_proj) || !up(&ix.d_k_proj_bias, hk_bias) || !up(&ix.d_k_norm_weight, hk_norm) ||
            !up(&ix.d_salience_q, hsal_q) || !up(&ix.d_salience_scale, hsal_sc) ||
            !up(&ix.d_q_proj_t, hq_proj) || !up(&ix.d_q_proj_bias, hq_bias) ||
            !up(&ix.d_proto_scale, hproto_sc) || !up(&ix.d_box_weight, hbox_w)) {
            (void) cudaGetLastError();
            delete pool;
            return nullptr;
        }
    }

    pool->seqs.assign((size_t) max_seqs, std::vector<LayerSeqBuffers>((size_t) num_layers));

    const size_t fhk = (size_t) kMaxFineChunk * (size_t) max_n_kv;
    const size_t split_cap = (size_t) kMaxSplitK * (size_t) kMaxSplitQueries;
    if (cudaMalloc(&pool->d_beam_mask, fhk * kNumClusters * sizeof(uint8_t)) != cudaSuccess ||
        cudaMalloc(&pool->d_route_ref_fi, fhk * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&pool->d_clsa_leader_ref_fi, fhk * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&pool->d_clsa_pages, fhk * kMaxTopKPages * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&pool->d_clsa_n, fhk * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&pool->d_routed_horizon, fhk * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&pool->d_n_sel, fhk * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&pool->d_sel_pages, fhk * kMaxTopKPages * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&pool->d_sel_cluster_counts, fhk * kNumClusters * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&pool->d_split_out, split_cap * (size_t) max_hv * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&pool->d_split_ml, 2 * split_cap * (size_t) max_n_head * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&pool->d_q_idx, (size_t) kMaxFineChunk * max_n_head * kMaxDIdx * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&pool->d_step_params, sizeof(SqDeviceStepParams)) != cudaSuccess ||
        !pool->ensure_cand_scratch(512)) {
        (void) cudaGetLastError();
        delete pool;
        return nullptr;
    }
    return pool;
}

void subquad_gpu_destroy(SubQuadGpuPool* pool) noexcept {
    delete pool;
}

int subquad_gpu_max_tokens(const SubQuadGpuPool* pool) noexcept {
    return pool ? pool->max_tokens : 0;
}

int subquad_gpu_min_seq_len(const SubQuadGpuPool* pool) noexcept {
    return pool ? pool->min_seq_len : 0;
}

int subquad_gpu_seq_len(const SubQuadGpuPool* pool, int seq_id, int sq_layer) noexcept {
    if (!pool || seq_id < 0 || seq_id >= pool->max_seqs || sq_layer < 0 || sq_layer >= pool->num_layers) return 0;
    return pool->seqs[(size_t) seq_id][(size_t) sq_layer].len;
}

int subquad_gpu_append_f32(
    SubQuadGpuPool* pool,
    int seq_id,
    int sq_layer,
    int64_t pos,
    int n,
    const float* d_k,
    int k_stride,
    const float* d_v,
    int v_stride,
    void* stream,
    const long long* d_at
) {
    if (!pool || seq_id < 0 || seq_id >= pool->max_seqs || sq_layer < 0 || sq_layer >= pool->num_layers || n <= 0) {
        return 0;
    }
    if (pos >= pool->max_tokens) return 0;

    LayerSeqBuffers& b = pool->seqs[(size_t) seq_id][(size_t) sq_layer];
    const LayerGeometry& g = pool->layers[(size_t) sq_layer];
    const LayerIndexerGpu& ix = pool->indexers[(size_t) sq_layer];
    cudaStream_t st = to_stream(stream);

    if (d_at != nullptr) {
        const int take = std::min(n, std::max(0, b.alloc_tokens - (int) pos));
        if (take <= 0) return 0;
        if (g.k_dim == g.v_dim) {
            quantize_kv_q4_kernel<<<dim3(g.n_kv * g.k_blks, take, 2), kWarp, 0, st>>>(
                d_k, k_stride, d_v, v_stride, g.n_kv, g.k_dim, g.k_blks, 0, b.alloc_tokens, d_at, b.d_k_q4, b.d_v_q4);
        } else {
            quantize_kv_q4_kernel<<<dim3(g.n_kv * g.k_blks, take, 1), kWarp, 0, st>>>(
                d_k, k_stride, d_k, k_stride, g.n_kv, g.k_dim, g.k_blks, 0, b.alloc_tokens, d_at, b.d_k_q4, b.d_k_q4);
            quantize_kv_q4_kernel<<<dim3(g.n_kv * g.v_blks, take, 1), kWarp, 0, st>>>(
                d_v, v_stride, d_v, v_stride, g.n_kv, g.v_dim, g.v_blks, 0, b.alloc_tokens, d_at, b.d_v_q4, b.d_v_q4);
        }
        const int max_new_pages = (take + kPageTokens - 1) / kPageTokens + 1;
        build_page_summaries_kernel<<<dim3(max_new_pages, g.n_kv), 128, 0, st>>>(
            b.d_k_q4, ix.d_k_proj_t, ix.d_k_proj_bias, ix.d_k_norm_weight,
            ix.d_salience_q, ix.d_salience_scale,
            g.n_kv, g.k_dim, g.k_blks, ix.d_idx, ix.is_distilled, ix.s_cnt, ix.rms_eps,
            0, b.alloc_tokens / kPageTokens, d_at, take, b.d_page_proto, b.d_page_bmin, b.d_page_bmax);
        return take;
    }

    if (pos < b.len) {
        b.len = (int) pos;
        b.sealed_pages = std::min(b.sealed_pages, b.len / kPageTokens);
        if (b.sealed_pages < b.committed_pages) {
            b.committed_pages = 0;
            b.bootstrapped = false;
            if (b.d_page_cluster && b.alloc_tokens > 0) {
                sq_ck(cudaMemsetAsync(b.d_page_cluster, 0xFF,
                                      (size_t) (b.alloc_tokens / kPageTokens) * g.n_kv * sizeof(int32_t), st),
                      "reset page_cluster on rollback");
            }
        }
    }

    const int take = (int) std::min<int64_t>(n, pool->max_tokens - pos);
    if (take <= 0) return 0;
    const int end_pos = (int) pos + take;
    if (!pool->ensure_seq_capacity(seq_id, sq_layer, end_pos, st)) {
        const int avail = std::max(0, b.alloc_tokens - (int) pos);
        if (avail <= 0) return 0;
        return subquad_gpu_append_f32(pool, seq_id, sq_layer, pos, avail, d_k, k_stride, d_v, v_stride, stream, nullptr);
    }

    if (pos > b.len) {
        const int gap = (int) pos - b.len;
        sq_ck(cudaMemsetAsync(b.d_k_q4 + (size_t) b.len * g.n_kv * g.k_blks, 0,
                              (size_t) gap * g.n_kv * g.k_blks * sizeof(SqQ4Block), st), "gap zero k");
        sq_ck(cudaMemsetAsync(b.d_v_q4 + (size_t) b.len * g.n_kv * g.v_blks, 0,
                              (size_t) gap * g.n_kv * g.v_blks * sizeof(SqQ4Block), st), "gap zero v");
    }

    if (g.k_dim == g.v_dim) {
        quantize_kv_q4_kernel<<<dim3(g.n_kv * g.k_blks, take, 2), kWarp, 0, st>>>(
            d_k, k_stride, d_v, v_stride, g.n_kv, g.k_dim, g.k_blks, (int) pos, b.alloc_tokens, nullptr, b.d_k_q4, b.d_v_q4);
    } else {
        quantize_kv_q4_kernel<<<dim3(g.n_kv * g.k_blks, take, 1), kWarp, 0, st>>>(
            d_k, k_stride, d_k, k_stride, g.n_kv, g.k_dim, g.k_blks, (int) pos, b.alloc_tokens, nullptr, b.d_k_q4, b.d_k_q4);
        quantize_kv_q4_kernel<<<dim3(g.n_kv * g.v_blks, take, 1), kWarp, 0, st>>>(
            d_v, v_stride, d_v, v_stride, g.n_kv, g.v_dim, g.v_blks, (int) pos, b.alloc_tokens, nullptr, b.d_v_q4, b.d_v_q4);
    }

    b.len = end_pos;
    const int new_pages = b.len / kPageTokens;
    if (new_pages > b.sealed_pages) {
        build_page_summaries_kernel<<<dim3(new_pages - b.sealed_pages, g.n_kv), 128, 0, st>>>(
            b.d_k_q4, ix.d_k_proj_t, ix.d_k_proj_bias, ix.d_k_norm_weight,
            ix.d_salience_q, ix.d_salience_scale,
            g.n_kv, g.k_dim, g.k_blks, ix.d_idx, ix.is_distilled, ix.s_cnt, ix.rms_eps,
            b.sealed_pages, b.alloc_tokens / kPageTokens, nullptr, 0, b.d_page_proto, b.d_page_bmin, b.d_page_bmax);
        b.sealed_pages = new_pages;
    }

    return take;
}

bool subquad_gpu_attend_far_f32(
    SubQuadGpuPool* pool,
    const SubQuadEngine* rust_eng,
    int seq_id,
    int sq_layer,
    int64_t pos,
    int n,
    int local_window,
    int top_k_pages,
    int anchor_pages,
    float scale,
    const float* d_q,
    float* d_far_out,
    float* d_far_ml,
    void* stream,
    const long long* d_at,
    bool uniform_horizon,
    bool block_context_only
) {
    if (!pool || seq_id < 0 || seq_id >= pool->max_seqs ||
        sq_layer < 0 || sq_layer >= pool->num_layers || n <= 0) {
        return false;
    }
    const bool graph_drafter = (d_at != nullptr && block_context_only);
    const int64_t q_hi = uniform_horizon ? (pos + 1) : (pos + n);
    if (!graph_drafter && (q_hi <= local_window || q_hi <= pool->min_seq_len)) {
        return false;
    }
    LayerSeqBuffers& b = pool->seqs[(size_t) seq_id][(size_t) sq_layer];
    if (d_at != nullptr && b.alloc_tokens <= 0) return false;
    const int eff_len = (d_at != nullptr)
                            ? (block_context_only ? b.alloc_tokens : std::min(b.alloc_tokens, (int) (pos + n)))
                            : b.len;
    if (eff_len <= 0) return false;
    const int64_t max_far_tok = graph_drafter
                                    ? std::max<int64_t>(1, b.alloc_tokens)
                                    : std::min<int64_t>(q_hi - local_window, eff_len);
    if (max_far_tok <= 0) return false;

    const LayerGeometry& g = pool->layers[(size_t) sq_layer];
    const LayerIndexerGpu& ix = pool->indexers[(size_t) sq_layer];
    cudaStream_t st = to_stream(stream);

    const bool is_draft = (size_t) sq_layer < pool->is_draft_layer.size() && pool->is_draft_layer[(size_t) sq_layer];
    const int req_top_k = (top_k_pages > 0) ? top_k_pages : (is_draft ? kDrafterAutoTopKPages : 0);

    int planned_anchors = std::max(0, anchor_pages);
    int planned_beam = kBeamClusters;
    int planned_top_k = req_top_k > 0 ? req_top_k : kMaxTopKPages;
    if (req_top_k <= 0 && rust_eng) {
        (void) strata_subquad_plan_lookup(rust_eng, (int32_t) max_far_tok,
                                          &planned_anchors, &planned_beam, &planned_top_k);
    }
    const int eff_top_k = std::max(16, std::min(planned_top_k, kMaxTopKPages));
    const int eff_anchors = std::max(0, planned_anchors);
    const int alloc_pages = b.alloc_tokens / kPageTokens;
    const int group_size = g.n_head / g.n_kv;
    const int gqa_tile = (g.k_blks > 8 || g.v_blks > 8) ? 2 : 4;
    const int gqa_tiles_per_kv = (group_size + gqa_tile - 1) / gqa_tile;
    const SqDeviceStepParams* d_params = (d_at != nullptr && !is_draft) ? pool->d_step_params
                                       : (graph_drafter ? pool->d_step_params : nullptr);

    const int total_fine = (n + kFineGran - 1) / kFineGran;
    const bool can_stage_clsa = (total_fine <= kMaxFineChunk);
    const int leader_sq = ((size_t) sq_layer < pool->clsa_leader.size()) ? pool->clsa_leader[(size_t) sq_layer] : -1;
    const bool use_clsa = (leader_sq >= 0) && can_stage_clsa &&
                          pool->clsa_stamp.matches_follower(
                              seq_id, leader_sq, pos, n, local_window, eff_len, uniform_horizon, block_context_only);
    const bool emit_clsa = can_stage_clsa &&
                           ((size_t) sq_layer < pool->clsa_has_follower.size()) &&
                           (pool->clsa_has_follower[(size_t) sq_layer] != 0);

    auto epoch_for_q = [&](int q_off) -> int {
        const int64_t qp = uniform_horizon ? pos : (pos + q_off);
        const int fe = (qp + 1 > local_window) ? (int) std::min<int64_t>(qp + 1 - local_window, eff_len) : 0;
        const int fp = fe / kPageTokens;
        if (fp < kBootstrapPages) return 0;
        return kBootstrapPages + ((fp - kBootstrapPages) / kCommitBlockPages) * kCommitBlockPages;
    };

    auto launch_attend = [&](const int32_t* route_ref_fi, const float* q_sp, int64_t sp_pos0, int sp_q, int sk,
                             float* dst_o, float* dst_m) {
        const dim3 grid(g.n_kv * gqa_tiles_per_kv, sp_q, sk);
        constexpr int kBlk = kAttnWarps * kWarp;
        if (g.k_blks <= 2 && g.v_blks <= 2) {
            subquad_attend_far_kernel<2, 2, 4><<<grid, kBlk, 0, st>>>(
                q_sp, b.d_k_q4, b.d_v_q4,
                b.d_cluster_counts, b.d_cluster_k_mean, b.d_cluster_k_var, b.d_cluster_v_mean,
                route_ref_fi, pool->d_routed_horizon,
                pool->d_sel_pages, pool->d_n_sel, pool->d_sel_cluster_counts,
                sp_pos0, sp_q, local_window, eff_len, b.alloc_tokens, b.committed_pages,
                g.n_head, g.n_kv, gqa_tiles_per_kv, g.k_dim, g.v_dim, g.k_blks, g.v_blks,
                eff_anchors, sk, scale, g.softcap, uniform_horizon, block_context_only, d_at, d_params, dst_o, dst_m);
        } else if (g.k_blks <= 4 && g.v_blks <= 4) {
            subquad_attend_far_kernel<4, 4, 4><<<grid, kBlk, 0, st>>>(
                q_sp, b.d_k_q4, b.d_v_q4,
                b.d_cluster_counts, b.d_cluster_k_mean, b.d_cluster_k_var, b.d_cluster_v_mean,
                route_ref_fi, pool->d_routed_horizon,
                pool->d_sel_pages, pool->d_n_sel, pool->d_sel_cluster_counts,
                sp_pos0, sp_q, local_window, eff_len, b.alloc_tokens, b.committed_pages,
                g.n_head, g.n_kv, gqa_tiles_per_kv, g.k_dim, g.v_dim, g.k_blks, g.v_blks,
                eff_anchors, sk, scale, g.softcap, uniform_horizon, block_context_only, d_at, d_params, dst_o, dst_m);
        } else if (g.k_blks <= 8 && g.v_blks <= 8) {
            subquad_attend_far_kernel<8, 8, 4><<<grid, kBlk, 0, st>>>(
                q_sp, b.d_k_q4, b.d_v_q4,
                b.d_cluster_counts, b.d_cluster_k_mean, b.d_cluster_k_var, b.d_cluster_v_mean,
                route_ref_fi, pool->d_routed_horizon,
                pool->d_sel_pages, pool->d_n_sel, pool->d_sel_cluster_counts,
                sp_pos0, sp_q, local_window, eff_len, b.alloc_tokens, b.committed_pages,
                g.n_head, g.n_kv, gqa_tiles_per_kv, g.k_dim, g.v_dim, g.k_blks, g.v_blks,
                eff_anchors, sk, scale, g.softcap, uniform_horizon, block_context_only, d_at, d_params, dst_o, dst_m);
        } else if (g.v_blks <= 8) {
            subquad_attend_far_kernel<16, 8, 2><<<grid, kBlk, 0, st>>>(
                q_sp, b.d_k_q4, b.d_v_q4,
                b.d_cluster_counts, b.d_cluster_k_mean, b.d_cluster_k_var, b.d_cluster_v_mean,
                route_ref_fi, pool->d_routed_horizon,
                pool->d_sel_pages, pool->d_n_sel, pool->d_sel_cluster_counts,
                sp_pos0, sp_q, local_window, eff_len, b.alloc_tokens, b.committed_pages,
                g.n_head, g.n_kv, gqa_tiles_per_kv, g.k_dim, g.v_dim, g.k_blks, g.v_blks,
                eff_anchors, sk, scale, g.softcap, uniform_horizon, block_context_only, d_at, d_params, dst_o, dst_m);
        } else {
            subquad_attend_far_kernel<16, 16, 2><<<grid, kBlk, 0, st>>>(
                q_sp, b.d_k_q4, b.d_v_q4,
                b.d_cluster_counts, b.d_cluster_k_mean, b.d_cluster_k_var, b.d_cluster_v_mean,
                route_ref_fi, pool->d_routed_horizon,
                pool->d_sel_pages, pool->d_n_sel, pool->d_sel_cluster_counts,
                sp_pos0, sp_q, local_window, eff_len, b.alloc_tokens, b.committed_pages,
                g.n_head, g.n_kv, gqa_tiles_per_kv, g.k_dim, g.v_dim, g.k_blks, g.v_blks,
                eff_anchors, sk, scale, g.softcap, uniform_horizon, block_context_only, d_at, d_params, dst_o, dst_m);
        }
    };

    const int max_span_q = kMaxFineChunk * kFineGran;
    int span_start = 0;
    while (span_start < n) {
        const int epoch = epoch_for_q(span_start);
        int span_end = (d_at != nullptr) ? n : std::min(n, span_start + kCoarseGran);
        if (d_at == nullptr) {
            while (span_end < n && (span_end - span_start) < max_span_q && epoch_for_q(span_end) == epoch) {
                span_end = std::min({n, span_start + max_span_q, span_end + kCoarseGran});
            }
            pool->sync_commits_to(seq_id, sq_layer, epoch, st);
        }

        const int span_q = span_end - span_start;
        const int n_fine = (span_q + kFineGran - 1) / kFineGran;
        const int fi_off = can_stage_clsa ? (span_start / kFineGran) : 0;
        int32_t* span_clsa_ref_fi = pool->d_clsa_leader_ref_fi + (size_t) fi_off * g.n_kv;
        int32_t* span_clsa_pages = pool->d_clsa_pages + (size_t) fi_off * g.n_kv * kMaxTopKPages;
        int32_t* span_clsa_n = pool->d_clsa_n + (size_t) fi_off * g.n_kv;
        int32_t* span_route_ref_fi = emit_clsa ? span_clsa_ref_fi : pool->d_route_ref_fi;

        const float* q_span = d_q + (size_t) span_start * g.n_head * g.k_dim;
        float* out_span = d_far_out + (size_t) span_start * g.n_head * g.v_dim;
        float* ml_span = d_far_ml + 2 * (size_t) span_start * g.n_head;

        gpu_project_queries_kernel<<<dim3(n_fine, g.n_head), 256, 0, st>>>(
            q_span, ix.d_q_proj_t, ix.d_q_proj_bias, span_q, g.n_head, g.k_dim, ix.d_idx, pool->d_q_idx);

        const bool span_use_clsa = use_clsa && (d_at != nullptr || epoch < kBootstrapPages || b.clusters_allocated);
        if (span_use_clsa) {
            launch_route_leaves_clsa_follower(
                n_fine, g.n_kv, st,
                pool->d_q_idx, ix.d_proto_scale, ix.d_box_weight,
                b.d_page_proto, b.d_page_bmin, b.d_page_bmax, b.d_page_cluster,
                span_clsa_ref_fi, span_clsa_pages, span_clsa_n,
                pos + span_start, span_q, local_window, eff_len, b.alloc_tokens, b.committed_pages, alloc_pages,
                g.n_head, ix.d_idx, eff_anchors, eff_top_k, uniform_horizon, block_context_only,
                d_at, d_params,
                pool->d_cand_pids, pool->d_cand_agg_max, pool->d_cand_agg_sum,
                span_route_ref_fi, pool->d_routed_horizon, pool->d_n_sel,
                pool->d_sel_pages, pool->d_sel_cluster_counts);
        } else {
            const int dyn_beam = compute_dyn_beam(b.committed_pages, eff_top_k);
            if (b.clusters_allocated && (d_at != nullptr || b.committed_pages >= kBootstrapPages)) {
                gpu_route_beams_kernel<<<dim3(n_fine, g.n_kv), kNumClusters, 0, st>>>(
                    pool->d_q_idx, ix.d_proto_scale, ix.d_box_weight,
                    b.d_cluster_counts, b.d_cluster_protos, b.d_cluster_min, b.d_cluster_max,
                    g.n_head, g.n_kv, ix.d_idx, b.committed_pages, dyn_beam, d_params,
                    pool->d_beam_mask);
            }
            launch_route_leaves_clsa_leader(
                n_fine, g.n_kv, st,
                pool->d_q_idx, ix.d_proto_scale, ix.d_box_weight,
                b.d_page_proto, b.d_page_bmin, b.d_page_bmax, b.d_page_cluster,
                b.clusters_allocated ? pool->d_beam_mask : nullptr,
                pos + span_start, span_q, local_window, eff_len, b.alloc_tokens, b.committed_pages, alloc_pages,
                g.n_head, ix.d_idx, eff_anchors, eff_top_k, uniform_horizon, block_context_only,
                d_at, d_params,
                pool->d_cand_pids, pool->d_cand_agg_max, pool->d_cand_agg_sum,
                span_route_ref_fi, pool->d_routed_horizon, pool->d_n_sel,
                pool->d_sel_pages, pool->d_sel_cluster_counts,
                emit_clsa, span_clsa_pages, span_clsa_n);
        }

        const bool ran_wmma = launch_subquad_attend_far_wmma(
            pool->wmma_supported && pool->wmma_enabled,
            q_span, b.d_k_q4, b.d_v_q4,
            b.d_cluster_counts, b.d_cluster_k_mean, b.d_cluster_k_var, b.d_cluster_v_mean,
            span_route_ref_fi, pool->d_routed_horizon,
            pool->d_sel_pages, pool->d_n_sel, pool->d_sel_cluster_counts,
            pos + span_start, span_q, local_window, eff_len, b.alloc_tokens, b.committed_pages,
            g.n_head, g.n_kv, g.k_dim, g.v_dim, g.k_blks, g.v_blks,
            eff_anchors, scale, g.softcap, uniform_horizon, block_context_only,
            d_at, d_params, out_span, ml_span, st,
            pool->d_split_out, pool->d_split_ml);

        if (!ran_wmma) {
            const int base_blocks = g.n_kv * gqa_tiles_per_kv * span_q;
            int split_k = 1;
            if (span_q <= kMaxSplitQueries && base_blocks < 64) {
                split_k = std::min(kMaxSplitK, std::max(1, 64 / std::max(1, base_blocks)));
            }

            if (split_k == 1) {
                launch_attend(span_route_ref_fi, q_span, pos + span_start, span_q, 1, out_span, ml_span);
            } else {
                const int split_rows = span_q * g.n_head;
                launch_attend(span_route_ref_fi, q_span, pos + span_start, span_q, split_k, pool->d_split_out, pool->d_split_ml);
                subquad_reduce_splits_kernel<<<split_rows, 128, 0, st>>>(
                    pool->d_split_out, pool->d_split_ml, split_rows, g.v_dim, split_k, out_span, ml_span);
            }
        }

        span_start = span_end;
    }

    if (emit_clsa) {
        pool->clsa_stamp.record_leader(
            seq_id, sq_layer, pos, n, local_window, eff_len, uniform_horizon, block_context_only);
    } else if (!use_clsa) {
        pool->clsa_stamp.reset();
    }
    return true;
}

bool subquad_gpu_prepare_graph_step(
    SubQuadGpuPool* pool,
    const SubQuadEngine* rust_eng,
    int seq_id,
    int64_t pos,
    int n,
    int local_window,
    int user_top_k_pages,
    int anchor_pages,
    void* stream,
    int* out_graph_key
) {
    if (!pool || !rust_eng || !out_graph_key || seq_id < 0 || seq_id >= pool->max_seqs ||
        n <= 0 || n > kCoarseGran || pos < 0 || pos + n > pool->max_tokens) {
        return false;
    }
    pool->clsa_stamp.reset();
    const int eff_win0 = (pos + 1 <= pool->min_seq_len) ? std::max(local_window, pool->min_seq_len) : local_window;
    const int eff_win1 = (pos + n <= pool->min_seq_len) ? std::max(local_window, pool->min_seq_len) : local_window;
    if (eff_win0 != eff_win1) return false;

    const bool use_far = (pos + n > eff_win1);
    if (use_far && ((pos + 1 <= local_window) != (pos + n <= local_window))) return false;

    auto epoch_of_fe = [](int64_t fe) -> int {
        const int fp = (int) (fe / kPageTokens);
        if (fp < kBootstrapPages) return 0;
        return kBootstrapPages + ((fp - kBootstrapPages) / kCommitBlockPages) * kCommitBlockPages;
    };
    int target_epoch = 0;
    if (use_far) {
        const int64_t fe0 = std::max<int64_t>(0, pos + 1 - local_window);
        const int64_t fe1 = std::max<int64_t>(0, pos + n - local_window);
        const int ep0 = epoch_of_fe(fe0);
        const int ep1 = epoch_of_fe(fe1);
        if (ep0 != ep1) return false;
        target_epoch = ep1;
    }

    cudaStream_t st = to_stream(stream);
    int common_alloc = 0;
    int common_committed = 0;
    bool common_clusters = false;
    bool first_trunk = true;
    for (int l = 0; l < pool->num_layers; ++l) {
        if ((size_t) l < pool->is_draft_layer.size() && pool->is_draft_layer[(size_t) l]) continue;
        if (strata_subquad_seq_len(rust_eng, seq_id, l) > 0) return false;
        LayerSeqBuffers& b = pool->seqs[(size_t) seq_id][(size_t) l];
        const LayerGeometry& g = pool->layers[(size_t) l];
        if (pos < b.len) {
            b.len = (int) pos;
            b.sealed_pages = std::min(b.sealed_pages, b.len / kPageTokens);
            if (b.sealed_pages < b.committed_pages) {
                b.committed_pages = 0;
                b.bootstrapped = false;
                if (b.d_page_cluster && b.alloc_tokens > 0) {
                    sq_ck(cudaMemsetAsync(b.d_page_cluster, 0xFF,
                                          (size_t) (b.alloc_tokens / kPageTokens) * g.n_kv * sizeof(int32_t), st),
                          "reset page_cluster on graph rollback");
                }
            }
        } else if (pos > b.len) {
            return false;
        }
        if (!pool->ensure_seq_capacity(seq_id, l, (int) (pos + n), st)) return false;
        if (use_far && target_epoch >= kBootstrapPages) {
            pool->sync_commits_to(seq_id, l, target_epoch, st);
        }
        if (first_trunk) {
            first_trunk = false;
            common_alloc = b.alloc_tokens;
            common_committed = b.committed_pages;
            common_clusters = b.clusters_allocated;
        } else if (b.alloc_tokens != common_alloc || b.committed_pages != common_committed ||
                   b.clusters_allocated != common_clusters) {
            return false;
        }
    }
    if (first_trunk) return false;

    if (use_far) {
        const int64_t max_far_tok = std::max<int64_t>(1, pos + n - local_window);
        int planned_anchors = std::max(0, anchor_pages);
        int planned_beam = kBeamClusters;
        int planned_top_k = user_top_k_pages > 0 ? user_top_k_pages : kMaxTopKPages;
        if (user_top_k_pages <= 0) {
            (void) strata_subquad_plan_lookup(rust_eng, (int32_t) max_far_tok,
                                              &planned_anchors, &planned_beam, &planned_top_k);
        }
        const int eff_top_k = std::max(16, std::min(planned_top_k, kMaxTopKPages));
        const int eff_anchors = std::max(0, planned_anchors);
        const int dyn_beam = compute_dyn_beam(common_committed, eff_top_k);
        pool->h_step_params = SqDeviceStepParams{common_committed, eff_anchors, dyn_beam, eff_top_k};
        sq_ck(cudaMemcpyAsync(pool->d_step_params, &pool->h_step_params, sizeof(pool->h_step_params),
                              cudaMemcpyHostToDevice, st),
              "upload step params");
    }

    *out_graph_key = ((common_alloc / 256) << 2) | (common_clusters ? 2 : 0) | (use_far ? 1 : 0);
    return true;
}

void subquad_gpu_advance_graph_step(
    SubQuadGpuPool* pool,
    int seq_id,
    int64_t pos,
    int n
) noexcept {
    if (!pool || seq_id < 0 || seq_id >= pool->max_seqs || n <= 0) return;
    const int end_pos = (int) std::min<int64_t>(pool->max_tokens, pos + n);
    for (int l = 0; l < pool->num_layers; ++l) {
        if ((size_t) l < pool->is_draft_layer.size() && pool->is_draft_layer[(size_t) l]) continue;
        LayerSeqBuffers& b = pool->seqs[(size_t) seq_id][(size_t) l];
        b.len = std::max(b.len, end_pos);
        b.sealed_pages = std::max(b.sealed_pages, b.len / kPageTokens);
    }
}

void subquad_gpu_mark_draft_layer(SubQuadGpuPool* pool, int sq_layer) noexcept {
    if (!pool || sq_layer < 0 || sq_layer >= pool->num_layers) return;
    pool->is_draft_layer[(size_t) sq_layer] = 1;
    pool->rebuild_clsa_pairs();
}

void subquad_gpu_set_host_layer(SubQuadGpuPool* pool, int sq_layer, int host_il) noexcept {
    if (!pool || sq_layer < 0 || sq_layer >= pool->num_layers) return;
    pool->host_layer_idx[(size_t) sq_layer] = host_il;
    pool->rebuild_clsa_pairs();
}

bool subquad_gpu_preallocate(
    SubQuadGpuPool* pool,
    int seq_id,
    int want_tokens,
    size_t max_vram_bytes,
    void* stream
) {
    if (!pool || seq_id < 0 || seq_id >= pool->max_seqs || want_tokens <= 0) return false;
    size_t per_tok_all = 0;
    size_t cluster_bytes_all = 0;
    for (int l = 0; l < pool->num_layers; ++l) {
        const LayerGeometry& lg = pool->layers[(size_t) l];
        const int d_idx = pool->indexers[(size_t) l].d_idx;
        per_tok_all += (size_t) lg.n_kv * (size_t) (lg.k_blks + lg.v_blks) * sizeof(SqQ4Block)
                       + (size_t) lg.n_kv * 52u;
        const size_t hc = (size_t) lg.n_kv * kNumClusters;
        cluster_bytes_all += hc * ((size_t) (5 * d_idx + 2 * lg.k_dim + 2 * lg.v_dim + lg.k_dim + lg.v_dim) * sizeof(float)
                                   + sizeof(int32_t));
    }
    int target = std::min(pool->max_tokens, ((want_tokens + 255) / 256) * 256);
    if (max_vram_bytes > 0 && per_tok_all > 0) {
        if (max_vram_bytes <= cluster_bytes_all + (size_t) 4096 * per_tok_all) return false;
        const size_t fit = (max_vram_bytes - cluster_bytes_all) / per_tok_all;
        target = std::min(target, (int) ((fit / 256) * 256));
    }
    if (target < 4096) return false;

    cudaStream_t st = to_stream(stream);
    const int saved_max = pool->max_tokens;
    pool->max_tokens = target;
    for (int l = 0; l < pool->num_layers; ++l) {
        if (!pool->ensure_cluster_buffers(seq_id, l) ||
            !pool->ensure_seq_capacity(seq_id, l, target, st)) {
            pool->max_tokens = saved_max;
            subquad_gpu_reset(pool, seq_id);
            return false;
        }
    }
    pool->h_step_params = SqDeviceStepParams{0, 16, kBeamClusters, 64};
    if (cudaMemcpyAsync(pool->d_step_params, &pool->h_step_params, sizeof(pool->h_step_params),
                        cudaMemcpyHostToDevice, st) != cudaSuccess) {
        (void) cudaGetLastError();
        pool->max_tokens = saved_max;
        subquad_gpu_reset(pool, seq_id);
        return false;
    }
    return true;
}

void subquad_gpu_note_written(
    SubQuadGpuPool* pool,
    int seq_id,
    int64_t pos,
    int n
) noexcept {
    if (!pool || seq_id < 0 || seq_id >= pool->max_seqs || n <= 0 || pos < 0) return;
    for (int l = 0; l < pool->num_layers; ++l) {
        LayerSeqBuffers& b = pool->seqs[(size_t) seq_id][(size_t) l];
        if (b.alloc_tokens <= 0) continue;
        const int end_pos = (int) std::min<int64_t>(b.alloc_tokens, pos + n);
        if (end_pos > b.len) {
            b.len = end_pos;
            b.sealed_pages = std::max(b.sealed_pages, b.len / kPageTokens);
        }
    }
}

void subquad_gpu_sync_drafter(
    SubQuadGpuPool* pool,
    const SubQuadEngine* rust_eng,
    int seq_id,
    int64_t anchor_pos,
    int local_window,
    int user_top_k_pages,
    int anchor_pages,
    void* stream
) {
    if (!pool || seq_id < 0 || seq_id >= pool->max_seqs || anchor_pos < 0) return;
    cudaStream_t st = to_stream(stream);
    int common_committed = 0;
    for (int l = 0; l < pool->num_layers; ++l) {
        LayerSeqBuffers& b = pool->seqs[(size_t) seq_id][(size_t) l];
        if (b.alloc_tokens <= 0) return;
        const LayerGeometry& g = pool->layers[(size_t) l];
        const int clamped = (int) std::min<int64_t>(b.alloc_tokens, anchor_pos);
        if (clamped < b.len) {
            b.len = clamped;
            b.sealed_pages = std::min(b.sealed_pages, b.len / kPageTokens);
            if (b.sealed_pages < b.committed_pages) {
                b.committed_pages = 0;
                b.bootstrapped = false;
                if (b.d_page_cluster && b.alloc_tokens > 0) {
                    sq_ck(cudaMemsetAsync(b.d_page_cluster, 0xFF,
                                          (size_t) (b.alloc_tokens / kPageTokens) * g.n_kv * sizeof(int32_t), st),
                          "drafter rollback page_cluster");
                }
            }
        } else if (clamped > b.len) {
            b.len = clamped;
            b.sealed_pages = std::max(b.sealed_pages, b.len / kPageTokens);
        }
        if (anchor_pos + 1 > local_window) {
            const int fe = (int) std::min<int64_t>(anchor_pos + 1 - local_window, b.len);
            const int fp = fe / kPageTokens;
            const int target_epoch = (fp < kBootstrapPages)
                                         ? 0
                                         : (kBootstrapPages + ((fp - kBootstrapPages) / kCommitBlockPages) * kCommitBlockPages);
            if (target_epoch >= kBootstrapPages) {
                pool->sync_commits_to(seq_id, l, target_epoch, st);
            }
        }
        if (l == 0) common_committed = b.committed_pages;
    }

    int eff_anchors = std::max(0, anchor_pages);
    int eff_top_k = user_top_k_pages > 0 ? std::min(user_top_k_pages, kMaxTopKPages) : 64;
    if (anchor_pos + 8 > local_window) {
        const int64_t max_far_tok = std::max<int64_t>(1, anchor_pos + 8 - local_window);
        int planned_anchors = eff_anchors;
        int planned_beam = kBeamClusters;
        int planned_top_k = user_top_k_pages > 0 ? user_top_k_pages : kMaxTopKPages;
        if (user_top_k_pages <= 0 && rust_eng) {
            (void) strata_subquad_plan_lookup(rust_eng, (int32_t) max_far_tok,
                                              &planned_anchors, &planned_beam, &planned_top_k);
        }
        eff_top_k = std::max(16, std::min(planned_top_k, kMaxTopKPages));
        eff_anchors = std::max(0, planned_anchors);
    }
    const int dyn_beam = compute_dyn_beam(common_committed, eff_top_k);
    const SqDeviceStepParams next_params{common_committed, eff_anchors, dyn_beam, eff_top_k};
    if (std::memcmp(&next_params, &pool->h_step_params, sizeof(next_params)) != 0) {
        pool->h_step_params = next_params;
        sq_ck(cudaMemcpyAsync(pool->d_step_params, &pool->h_step_params, sizeof(pool->h_step_params),
                              cudaMemcpyHostToDevice, st),
              "upload drafter step params");
    }
}

void subquad_gpu_merge_inkling_f32(
    int n,
    int n_head,
    int dim,
    const float* d_sink,
    const float* d_gate,
    float* d_unnorm_near_out,
    const float* d_near_ml,
    const float* d_far_out,
    const float* d_far_ml,
    bool has_gpu_far,
    void* stream
) {
    const int nh = n * n_head;
    if (nh <= 0 || dim <= 0) return;
    subquad_inkling_merge_kernel<<<nh, 128, 0, to_stream(stream)>>>(
        nh, dim, d_sink, d_gate, d_unnorm_near_out, d_near_ml, d_far_out, d_far_ml, has_gpu_far);
}

void subquad_gpu_truncate_layer(SubQuadGpuPool* pool, int seq_id, int sq_layer, int new_len) noexcept {
    if (!pool || seq_id < 0 || seq_id >= pool->max_seqs || sq_layer < 0 || sq_layer >= pool->num_layers) return;
    pool->clsa_stamp.reset();
    const int clamped = std::max(0, new_len);
    auto& b = pool->seqs[(size_t) seq_id][(size_t) sq_layer];
    if (clamped < b.len) {
        b.len = clamped;
        b.sealed_pages = std::min(b.sealed_pages, clamped / kPageTokens);
        if (b.sealed_pages < b.committed_pages) {
            b.committed_pages = 0;
            b.bootstrapped = false;
            if (b.d_page_cluster && b.alloc_tokens > 0) {
                (void) cudaMemset(b.d_page_cluster, 0xFF,
                                  (size_t) (b.alloc_tokens / kPageTokens) * pool->layers[(size_t) sq_layer].n_kv * sizeof(int32_t));
            }
        }
    }
}

void subquad_gpu_truncate_trunk(SubQuadGpuPool* pool, int seq_id, int new_len) noexcept {
    if (!pool || seq_id < 0 || seq_id >= pool->max_seqs) return;
    for (int l = 0; l < pool->num_layers; ++l) {
        if ((size_t) l < pool->is_draft_layer.size() && pool->is_draft_layer[(size_t) l]) continue;
        subquad_gpu_truncate_layer(pool, seq_id, l, new_len);
    }
}

void subquad_gpu_truncate(SubQuadGpuPool* pool, int seq_id, int new_len) noexcept {
    if (!pool || seq_id < 0 || seq_id >= pool->max_seqs) return;
    for (int l = 0; l < pool->num_layers; ++l) {
        subquad_gpu_truncate_layer(pool, seq_id, l, new_len);
    }
}

void subquad_gpu_reset(SubQuadGpuPool* pool, int seq_id) noexcept {
    if (!pool || seq_id < 0 || seq_id >= pool->max_seqs) return;
    pool->clsa_stamp.reset();
    for (auto& b : pool->seqs[(size_t) seq_id]) {
        b.free_device();
    }
}

void subquad_gpu_copy_seq(SubQuadGpuPool* pool, int src_seq, int dst_seq, int max_len, void* stream) {
    if (!pool || src_seq < 0 || src_seq >= pool->max_seqs || dst_seq < 0 || dst_seq >= pool->max_seqs ||
        src_seq == dst_seq) {
        return;
    }
    cudaStream_t st = to_stream(stream);
    for (int l = 0; l < pool->num_layers; ++l) {
        const LayerSeqBuffers& src = pool->seqs[(size_t) src_seq][(size_t) l];
        LayerSeqBuffers& dst = pool->seqs[(size_t) dst_seq][(size_t) l];
        const int copy_len = max_len < 0 ? src.len : std::min(src.len, max_len);
        if (copy_len <= 0) {
            dst.free_device();
            continue;
        }
        if (!pool->ensure_seq_capacity(dst_seq, l, copy_len, st)) continue;
        const LayerGeometry& g = pool->layers[(size_t) l];
        const int d_idx = pool->indexers[(size_t) l].d_idx;
        dst.len = copy_len;
        dst.sealed_pages = std::min(src.sealed_pages, copy_len / kPageTokens);
        dst.committed_pages = 0;
        dst.bootstrapped = false;

        sq_ck(cudaMemcpyAsync(dst.d_k_q4, src.d_k_q4, (size_t) copy_len * g.n_kv * g.k_blks * sizeof(SqQ4Block),
                              cudaMemcpyDeviceToDevice, st), "copy_seq k");
        sq_ck(cudaMemcpyAsync(dst.d_v_q4, src.d_v_q4, (size_t) copy_len * g.n_kv * g.v_blks * sizeof(SqQ4Block),
                              cudaMemcpyDeviceToDevice, st), "copy_seq v");
        if (dst.sealed_pages > 0) {
            const size_t pf = (size_t) dst.sealed_pages * g.n_kv * d_idx;
            sq_ck(cudaMemcpyAsync(dst.d_page_proto, src.d_page_proto, pf * sizeof(float), cudaMemcpyDeviceToDevice, st), "copy_seq proto");
            sq_ck(cudaMemcpyAsync(dst.d_page_bmin, src.d_page_bmin, pf * sizeof(float), cudaMemcpyDeviceToDevice, st), "copy_seq bmin");
            sq_ck(cudaMemcpyAsync(dst.d_page_bmax, src.d_page_bmax, pf * sizeof(float), cudaMemcpyDeviceToDevice, st), "copy_seq bmax");
            sq_ck(cudaMemsetAsync(dst.d_page_cluster, 0xFF,
                                  (size_t) (dst.alloc_tokens / kPageTokens) * g.n_kv * sizeof(int32_t), st), "copy_seq page_cluster");
        }
        if (src.bootstrapped && dst.sealed_pages >= kBootstrapPages && src.committed_pages <= dst.sealed_pages) {
            const size_t hc = (size_t) g.n_kv * kNumClusters;
            dst.bootstrapped = true;
            dst.committed_pages = src.committed_pages;
            sq_ck(cudaMemcpyAsync(dst.d_page_cluster, src.d_page_cluster,
                                  (size_t) dst.sealed_pages * g.n_kv * sizeof(int32_t), cudaMemcpyDeviceToDevice, st), "copy_seq pc");
            sq_ck(cudaMemcpyAsync(dst.d_anchor_centroids, src.d_anchor_centroids, hc * d_idx * sizeof(float), cudaMemcpyDeviceToDevice, st), "copy_seq anch");
            sq_ck(cudaMemcpyAsync(dst.d_cluster_counts, src.d_cluster_counts, hc * sizeof(int32_t), cudaMemcpyDeviceToDevice, st), "copy_seq cc");
            sq_ck(cudaMemcpyAsync(dst.d_cluster_proto_sum, src.d_cluster_proto_sum, hc * d_idx * sizeof(float), cudaMemcpyDeviceToDevice, st), "copy_seq cps");
            sq_ck(cudaMemcpyAsync(dst.d_cluster_protos, src.d_cluster_protos, hc * d_idx * sizeof(float), cudaMemcpyDeviceToDevice, st), "copy_seq cp");
            sq_ck(cudaMemcpyAsync(dst.d_cluster_min, src.d_cluster_min, hc * d_idx * sizeof(float), cudaMemcpyDeviceToDevice, st), "copy_seq cmin");
            sq_ck(cudaMemcpyAsync(dst.d_cluster_max, src.d_cluster_max, hc * d_idx * sizeof(float), cudaMemcpyDeviceToDevice, st), "copy_seq cmax");
            sq_ck(cudaMemcpyAsync(dst.d_cluster_k_sum, src.d_cluster_k_sum, hc * g.k_dim * sizeof(float), cudaMemcpyDeviceToDevice, st), "copy_seq cks");
            sq_ck(cudaMemcpyAsync(dst.d_cluster_k_sq_sum, src.d_cluster_k_sq_sum, hc * g.k_dim * sizeof(float), cudaMemcpyDeviceToDevice, st), "copy_seq ckq");
            sq_ck(cudaMemcpyAsync(dst.d_cluster_v_sum, src.d_cluster_v_sum, hc * g.v_dim * sizeof(float), cudaMemcpyDeviceToDevice, st), "copy_seq cvs");
            sq_ck(cudaMemcpyAsync(dst.d_cluster_k_mean, src.d_cluster_k_mean, hc * g.k_dim * sizeof(float), cudaMemcpyDeviceToDevice, st), "copy_seq ckm");
            sq_ck(cudaMemcpyAsync(dst.d_cluster_k_var, src.d_cluster_k_var, hc * g.k_dim * sizeof(float), cudaMemcpyDeviceToDevice, st), "copy_seq ckv");
            sq_ck(cudaMemcpyAsync(dst.d_cluster_v_mean, src.d_cluster_v_mean, hc * g.v_dim * sizeof(float), cudaMemcpyDeviceToDevice, st), "copy_seq cvm");
        }
    }
}

}  // namespace strata::poly

#else

namespace strata::poly {
struct SubQuadGpuPool {};
SubQuadGpuPool* subquad_gpu_create(const SubQuadEngine*, const SubQuadLayerSpecEx*, int, int, int, int, int) { return nullptr; }
void subquad_gpu_destroy(SubQuadGpuPool*) noexcept {}
int subquad_gpu_max_tokens(const SubQuadGpuPool*) noexcept { return 0; }
int subquad_gpu_min_seq_len(const SubQuadGpuPool*) noexcept { return 0; }
int subquad_gpu_seq_len(const SubQuadGpuPool*, int, int) noexcept { return 0; }
int subquad_gpu_append_f32(SubQuadGpuPool*, int, int, int64_t, int, const float*, int, const float*, int, void*, const long long*) { return 0; }
bool subquad_gpu_attend_far_f32(SubQuadGpuPool*, const SubQuadEngine*, int, int, int64_t, int, int, int, int, float,
                                const float*, float*, float*, void*, const long long*, bool, bool) { return false; }
void subquad_gpu_mark_draft_layer(SubQuadGpuPool*, int) noexcept {}
void subquad_gpu_set_host_layer(SubQuadGpuPool*, int, int) noexcept {}
bool subquad_gpu_preallocate(SubQuadGpuPool*, int, int, size_t, void*) { return false; }
void subquad_gpu_note_written(SubQuadGpuPool*, int, int64_t, int) noexcept {}
void subquad_gpu_sync_drafter(SubQuadGpuPool*, const SubQuadEngine*, int, int64_t, int, int, int, void*) {}
bool subquad_gpu_prepare_graph_step(SubQuadGpuPool*, const SubQuadEngine*, int, int64_t, int, int, int, int, void*, int*) { return false; }
void subquad_gpu_advance_graph_step(SubQuadGpuPool*, int, int64_t, int) noexcept {}
void subquad_gpu_merge_inkling_f32(int, int, int, const float*, const float*, float*, const float*,
                                   const float*, const float*, bool, void*) {}
void subquad_gpu_truncate(SubQuadGpuPool*, int, int) noexcept {}
void subquad_gpu_truncate_trunk(SubQuadGpuPool*, int, int) noexcept {}
void subquad_gpu_truncate_layer(SubQuadGpuPool*, int, int, int) noexcept {}
void subquad_gpu_reset(SubQuadGpuPool*, int) noexcept {}
void subquad_gpu_copy_seq(SubQuadGpuPool*, int, int, int, void*) {}
}  // namespace strata::poly

#endif
