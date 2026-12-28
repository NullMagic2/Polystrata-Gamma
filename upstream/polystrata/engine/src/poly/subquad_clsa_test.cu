// src/poly/subquad_clsa_test.cu - End-to-end validation & latency microbenchmark for SubQuad S2
// Conservative Cross-Layer Beam & Shortlist Sharing (CLSA 2-layer pairs — "You Only Index Once"):
// 1. Pair planner verification across dense (il=0..5, il=0..63), hybrid interleaved (3:1 & 1:1),
//    mixed-GQA geometry, MTP/DFlash2 draft layers (never paired), and STRATA_SUBQUAD_CLSA=0|1|gap=<N>.
// 2. 16,384-token (1,024-page > 256 bootstrap pages) end-to-end GPU multi-needle retrieval with
//    independent per-layer Rademacher-WHT subspaces, independent per-layer k-means cluster IDs,
//    residual-perturbed adjacent layer keys/values/queries (K_{l+1} = K_l + eps), adaptive g=64->16
//    fi > base_fi split mismatch over poisoned unpopulated shortlist slots, exact Barnes-Hut C1v
//    cluster-count mass conservation, and 0-ULP bit-exact CUDA/HIP Graph capture vs eager execution.
// 3. 8-layer dense Transformer routing kernel latency microbenchmark (Independent 2-Level vs CLSA Pairs).

#include "subquad_clsa.cuh"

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

using namespace strata::poly;
using namespace strata::poly::clsa;

constexpr int kWarp = 32;
constexpr int kPageTokens = 16;
constexpr int kMaxDIdx = 64;
constexpr int kNumClusters = 256;
constexpr int kBootstrapPages = 256;
constexpr int kCommitBlockPages = 64;
constexpr int kBeamClusters = 48;
constexpr int kFineGran = 16;
constexpr int kMaxTopKPages = 256;
constexpr int kMaxDim = 256;
constexpr int kAttnWarps = 4;

void ck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "FAIL CUDA/HIP (%s): %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

void require_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL assertion: %s\n", msg);
        std::exit(1);
    }
}

struct alignas(4) TestQ4Block {
    half d;
    half m;
    uint8_t qs[16];
};
static_assert(sizeof(TestQ4Block) == 20, "TestQ4Block must be 20 bytes");

inline int compute_dyn_beam_host(int comm_pages, int top_k_p) noexcept {
    if (comm_pages <= kBootstrapPages) return kBeamClusters;
    const int num = (5 * top_k_p * kNumClusters + 2 * comm_pages - 1) / (2 * comm_pages);
    return std::max(8, std::min(kBeamClusters, num));
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, kWarp);
    return x;
}

__device__ __forceinline__ float warp_min(float x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) x = fminf(x, __shfl_xor_sync(0xffffffffu, x, o, kWarp));
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o, kWarp));
    return x;
}

__device__ __forceinline__ float block_max256(float x, float* sm_part) {
    x = warp_max(x);
    if ((threadIdx.x & 31) == 0) sm_part[threadIdx.x >> 5] = x;
    __syncthreads();
    float m = sm_part[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) m = fmaxf(m, sm_part[w]);
    __syncthreads();
    return m;
}

__device__ __forceinline__ float block_sum256(float x, float* sm_part) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) sm_part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += sm_part[w];
    __syncthreads();
    return s;
}

__device__ __forceinline__ void block_argmax256(
    float val,
    int idx,
    float* sm_val,
    int* sm_idx,
    float& out_val,
    int& out_idx
) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, val, o, kWarp);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, o, kWarp);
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

__global__ void test_quantize_kv_q4_kernel(
    const float* __restrict__ src_k,
    const float* __restrict__ src_v,
    int n_kv,
    int dim,
    int n_blks,
    int max_tokens,
    TestQ4Block* __restrict__ dst_k,
    TestQ4Block* __restrict__ dst_v
) {
    const int tok = static_cast<int>(blockIdx.y);
    if (tok < 0 || tok >= max_tokens) return;
    const bool is_v = blockIdx.z != 0;
    const float* src = is_v ? src_v : src_k;
    TestQ4Block* dst = is_v ? dst_v : dst_k;

    const int hb = static_cast<int>(blockIdx.x);
    const int hk = hb / n_blks;
    const int b = hb % n_blks;
    const int lane = static_cast<int>(threadIdx.x);
    const int col = b * 32 + lane;
    const bool valid = col < dim;

    const float val = valid ? src[(static_cast<size_t>(tok) * n_kv + hk) * dim + col] : 0.0f;
    float vmin = warp_min(valid ? val : INFINITY);
    float vmax = warp_max(valid ? val : -INFINITY);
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
        q = static_cast<int>(rintf((val - fm) * inv_d));
        q = max(0, min(15, q));
    }
    const int q_hi = __shfl_down_sync(0xffffffffu, q, 16, kWarp);

    TestQ4Block* out = dst + ((static_cast<size_t>(tok) * n_kv + hk) * n_blks + b);
    if (lane < 16) out->qs[lane] = static_cast<uint8_t>((q & 0x0F) | ((q_hi & 0x0F) << 4));
    if (lane == 0) {
        out->d = hd;
        out->m = hm;
    }
}

__global__ void test_build_page_summaries_kernel(
    const TestQ4Block* __restrict__ k_q4,
    const float* __restrict__ k_proj_t,
    int n_kv,
    int k_dim,
    int k_blks,
    int d_idx,
    int n_pages,
    float* __restrict__ page_proto,
    float* __restrict__ page_bmin,
    float* __restrict__ page_bmax
) {
    __shared__ float s_kt[kMaxDim];
    __shared__ float s_kidx[kPageTokens][kMaxDIdx];

    const int p = static_cast<int>(blockIdx.x);
    if (p < 0 || p >= n_pages) return;
    const int hk = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = static_cast<int>(blockDim.x) >> 5;
    const int tok0 = p * kPageTokens;
    const float* w_mat = k_proj_t + static_cast<size_t>(hk) * d_idx * k_dim;

    for (int dt = 0; dt < kPageTokens; ++dt) {
        const TestQ4Block* kb = k_q4 + (static_cast<size_t>(tok0 + dt) * n_kv + hk) * k_blks;
        for (int col = tid; col < k_dim; col += static_cast<int>(blockDim.x)) {
            const TestQ4Block& blk = kb[col >> 5];
            const int l = col & 31;
            const int nib = (blk.qs[l & 15] >> ((l & 16) >> 2)) & 0x0F;
            s_kt[col] = __half2float(blk.m) + static_cast<float>(nib) * __half2float(blk.d);
        }
        __syncthreads();

        for (int row = warp_id; row < d_idx; row += n_warps) {
            const float* wr = w_mat + static_cast<size_t>(row) * k_dim;
            float dot = 0.0f;
            for (int col = lane; col < k_dim; col += kWarp) dot += wr[col] * s_kt[col];
            dot = warp_sum(dot);
            if (lane == 0) s_kidx[dt][row] = dot;
        }
        __syncthreads();
    }

    const size_t out_base = (static_cast<size_t>(p) * n_kv + hk) * d_idx;
    for (int i = tid; i < d_idx; i += static_cast<int>(blockDim.x)) {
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
        page_proto[out_base + i] = mean * (1.0f / static_cast<float>(kPageTokens));
    }
}

// Per-layer k-means bootstrap with layer_seed_shift so each layer's initial cluster IDs [0..255]
// are seeded independently (verifying CLSA never assumes cluster ID alignment across layers!).
__global__ void test_kmeans_bootstrap_kernel(
    const float* __restrict__ page_proto,
    int n_kv,
    int d_idx,
    int bp,
    int layer_seed_shift,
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

    const int hk = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int m_cnt = min(kNumClusters, bp);
    float* cents = anchor_centroids + static_cast<size_t>(hk) * kNumClusters * d_idx;

    cluster_counts[hk * kNumClusters + tid] = 0;
    float* cps = cluster_proto_sum + (static_cast<size_t>(hk) * kNumClusters + tid) * d_idx;
    float* cp = cluster_protos + (static_cast<size_t>(hk) * kNumClusters + tid) * d_idx;
    float* cmin = cluster_min + (static_cast<size_t>(hk) * kNumClusters + tid) * d_idx;
    float* cmax = cluster_max + (static_cast<size_t>(hk) * kNumClusters + tid) * d_idx;
    for (int i = 0; i < d_idx; ++i) {
        cps[i] = 0.0f;
        cp[i] = 0.0f;
        cmin[i] = INFINITY;
        cmax[i] = -INFINITY;
    }
    float* cks = cluster_k_sum + (static_cast<size_t>(hk) * kNumClusters + tid) * k_dim;
    float* ckq = cluster_k_sq_sum + (static_cast<size_t>(hk) * kNumClusters + tid) * k_dim;
    float* ckm = cluster_k_mean + (static_cast<size_t>(hk) * kNumClusters + tid) * k_dim;
    float* ckv = cluster_k_var + (static_cast<size_t>(hk) * kNumClusters + tid) * k_dim;
    for (int j = 0; j < k_dim; ++j) {
        cks[j] = 0.0f;
        ckq[j] = 0.0f;
        ckm[j] = 0.0f;
        ckv[j] = 0.0f;
    }
    float* cvs = cluster_v_sum + (static_cast<size_t>(hk) * kNumClusters + tid) * v_dim;
    float* cvm = cluster_v_mean + (static_cast<size_t>(hk) * kNumClusters + tid) * v_dim;
    for (int j = 0; j < v_dim; ++j) {
        cvs[j] = 0.0f;
        cvm[j] = 0.0f;
    }

    if (tid < m_cnt) {
        const int pick = ((tid * 73 + layer_seed_shift * 97 + hk * 29) % bp + bp) % bp;
        const float* src = page_proto + (static_cast<size_t>(pick) * n_kv + hk) * d_idx;
        float* dst = cents + static_cast<size_t>(tid) * d_idx;
        for (int i = 0; i < d_idx; ++i) dst[i] = src[i];
    }
    __syncthreads();

    for (int it = 0; it < 8; ++it) {
        if (tid < m_cnt) {
            const float* ct = cents + static_cast<size_t>(tid) * d_idx;
            float nsq = 0.0f;
            for (int i = 0; i < d_idx; ++i) nsq += ct[i] * ct[i];
            s_cnorm_sq[tid] = nsq;
        }
        __syncthreads();

        for (int p = tid; p < bp; p += kNumClusters) {
            const float* pt = page_proto + (static_cast<size_t>(p) * n_kv + hk) * d_idx;
            int best_c = 0;
            float best_s = -INFINITY;
            for (int c = 0; c < m_cnt; ++c) {
                const float* ct = cents + static_cast<size_t>(c) * d_idx;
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
                    const float* pt = page_proto + (static_cast<size_t>(p) * n_kv + hk) * d_idx;
                    for (int i = 0; i < d_idx; ++i) sum_c[i] += pt[i];
                    ++cnt;
                }
            }
            s_counts[tid] = cnt;
            float* dst = cents + static_cast<size_t>(tid) * d_idx;
            if (cnt > 0) {
                const float inv = 1.0f / static_cast<float>(cnt);
                for (int i = 0; i < d_idx; ++i) dst[i] = sum_c[i] * inv;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int empty_ord = 0;
            for (int c = 0; c < m_cnt; ++c) {
                if (s_counts[c] == 0) {
                    const int pick = (c * 997 + empty_ord * 31 + layer_seed_shift * 53) % bp;
                    ++empty_ord;
                    const float* src = page_proto + (static_cast<size_t>(pick) * n_kv + hk) * d_idx;
                    float* dst = cents + static_cast<size_t>(c) * d_idx;
                    for (int i = 0; i < d_idx; ++i) dst[i] = src[i];
                }
            }
        }
        __syncthreads();
    }

    const int boot_cap = max(1, (3 * bp + 2 * m_cnt - 1) / (2 * m_cnt));
    if (m_cnt > 1 && m_cnt * boot_cap >= bp) {
        if (tid < m_cnt) {
            const float* ct = cents + static_cast<size_t>(tid) * d_idx;
            float nsq = 0.0f;
            for (int i = 0; i < d_idx; ++i) nsq += ct[i] * ct[i];
            s_cnorm_sq[tid] = nsq;
        }
        __syncthreads();
        for (int p = 0; p < bp; ++p) {
            if (tid == 0) s_over_c = page_cluster[p * n_kv + hk];
            if (tid < d_idx) s_pt[tid] = page_proto[(static_cast<size_t>(p) * n_kv + hk) * d_idx + tid];
            __syncthreads();
            const int c = s_over_c;
            if (s_counts[c] <= boot_cap) continue;

            float sc = -INFINITY;
            if (tid < m_cnt && s_counts[tid] < boot_cap) {
                const float* ct = cents + static_cast<size_t>(tid) * d_idx;
                float dot = 0.0f;
                for (int i = 0; i < d_idx; ++i) dot += s_pt[i] * ct[i];
                sc = 2.0f * dot - s_cnorm_sq[tid];
            }
            float best_s = -INFINITY;
            int best_open = -1;
            block_argmax256(sc, tid, s_red_v, s_red_i, best_s, best_open);
            if (tid == 0 && best_open >= 0 && isfinite(best_s)) {
                s_counts[c]--;
                s_counts[best_open]++;
                page_cluster[p * n_kv + hk] = best_open;
            }
            __syncthreads();
        }
    }

    float anchor_buf[kMaxDIdx];
    for (int i = 0; i < d_idx; ++i) anchor_buf[i] = 0.0f;
    int cnt = 0;
    if (tid < m_cnt) {
        for (int p = 0; p < bp; ++p) {
            if (page_cluster[p * n_kv + hk] == tid) {
                const float* pt = page_proto + (static_cast<size_t>(p) * n_kv + hk) * d_idx;
                float nsq = 0.0f;
                for (int i = 0; i < d_idx; ++i) nsq += pt[i] * pt[i];
                const float inv = (nsq > 1e-24f) ? rsqrtf(nsq) : 0.0f;
                for (int i = 0; i < d_idx; ++i) anchor_buf[i] += pt[i] * inv;
                ++cnt;
            }
        }
        if (cnt == 0) {
            const float* pt = page_proto + (static_cast<size_t>((tid + layer_seed_shift) % bp) * n_kv + hk) * d_idx;
            for (int i = 0; i < d_idx; ++i) anchor_buf[i] = pt[i];
        }
    }
    float ansq = 0.0f;
    for (int i = 0; i < d_idx; ++i) ansq += anchor_buf[i] * anchor_buf[i];
    const float ainv = (ansq > 1e-24f) ? rsqrtf(ansq) : 0.0f;
    float* dst_anch = cents + static_cast<size_t>(tid) * d_idx;
    for (int i = 0; i < d_idx; ++i) dst_anch[i] = anchor_buf[i] * ainv;
}

__global__ void test_assign_online_block_kernel(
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

    const int hk = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(threadIdx.x);
    s_cnt[m] = cluster_counts[hk * kNumClusters + m];
    __syncthreads();

    const float target_avg = fmaxf(1.0f, static_cast<float>(p0) / static_cast<float>(kNumClusters));
    const float* my_anch = anchor_centroids + (static_cast<size_t>(hk) * kNumClusters + m) * d_idx;

    for (int p = p0; p < p1; ++p) {
        if (m < d_idx) s_pnorm[m] = page_proto[(static_cast<size_t>(p) * n_kv + hk) * d_idx + m];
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
        const float pen = 0.05f * fminf(4.0f, static_cast<float>(s_cnt[m]) / target_avg);
        const float adj = sim - pen;

        float best_v = -INFINITY;
        int best_m = 0;
        block_argmax256(adj, m, s_red_v, s_red_i, best_v, best_m);
        if (m == 0) {
            const int chosen = max(0, best_m);
            page_cluster[p * n_kv + hk] = chosen;
            s_cnt[chosen]++;
        }
        __syncthreads();
    }
}

__global__ void test_commit_assigned_range_kernel(
    const TestQ4Block* __restrict__ k_q4,
    const TestQ4Block* __restrict__ v_q4,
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

    const int m = static_cast<int>(blockIdx.x);
    const int hk = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    bool touched = false;
    for (int base = p0; base < p1; base += 256) {
        const int end = min(p1, base + 256);
        if (tid == 0) {
            int np = 0;
            for (int p = base; p < end; ++p) {
                if (page_cluster[p * n_kv + hk] == m) s_pages[np++] = p;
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

        const size_t d_off = (static_cast<size_t>(hk) * kNumClusters + m) * d_idx;
        for (int i = tid; i < d_idx; i += static_cast<int>(blockDim.x)) {
            float psum = cluster_proto_sum[d_off + i];
            float cmin = cluster_min[d_off + i];
            float cmax = cluster_max[d_off + i];
            for (int idx = 0; idx < np; ++idx) {
                const size_t p_off = (static_cast<size_t>(s_pages[idx]) * n_kv + hk) * d_idx + i;
                psum += page_proto[p_off];
                cmin = fminf(cmin, page_bmin[p_off]);
                cmax = fmaxf(cmax, page_bmax[p_off]);
            }
            cluster_proto_sum[d_off + i] = psum;
            cluster_min[d_off + i] = cmin;
            cluster_max[d_off + i] = cmax;
        }

        const size_t k_off = (static_cast<size_t>(hk) * kNumClusters + m) * k_dim;
        for (int col = tid; col < k_dim; col += static_cast<int>(blockDim.x)) {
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
                    const TestQ4Block& blk = k_q4[((static_cast<size_t>(tok0 + dt) * n_kv + hk) * k_blks) + b];
                    const int nib = (blk.qs[byte_idx] >> shift) & 0x0F;
                    const float kv = __half2float(blk.m) + static_cast<float>(nib) * __half2float(blk.d);
                    ks += kv;
                    ksq += kv * kv;
                }
            }
            cluster_k_sum[k_off + col] += ks;
            cluster_k_sq_sum[k_off + col] += ksq;
        }

        const size_t v_off = (static_cast<size_t>(hk) * kNumClusters + m) * v_dim;
        for (int col = tid; col < v_dim; col += static_cast<int>(blockDim.x)) {
            const int b = col >> 5;
            const int l = col & 31;
            const int byte_idx = l & 15;
            const int shift = (l & 16) >> 2;
            float vs = 0.0f;
            for (int idx = 0; idx < np; ++idx) {
                const int tok0 = s_pages[idx] * kPageTokens;
#pragma unroll
                for (int dt = 0; dt < kPageTokens; ++dt) {
                    const TestQ4Block& blk = v_q4[((static_cast<size_t>(tok0 + dt) * n_kv + hk) * v_blks) + b];
                    const int nib = (blk.qs[byte_idx] >> shift) & 0x0F;
                    vs += __half2float(blk.m) + static_cast<float>(nib) * __half2float(blk.d);
                }
            }
            cluster_v_sum[v_off + col] += vs;
        }
        __syncthreads();
    }

    if (!touched) return;
    const int tot_cnt = cluster_counts[hk * kNumClusters + m];
    if (tot_cnt <= 0) return;

    const float inv_c = 1.0f / static_cast<float>(tot_cnt);
    const float inv_tok = 1.0f / static_cast<float>(tot_cnt * kPageTokens);
    const size_t d_off = (static_cast<size_t>(hk) * kNumClusters + m) * d_idx;
    for (int i = tid; i < d_idx; i += static_cast<int>(blockDim.x)) {
        cluster_protos[d_off + i] = cluster_proto_sum[d_off + i] * inv_c;
    }
    const size_t k_off = (static_cast<size_t>(hk) * kNumClusters + m) * k_dim;
    for (int col = tid; col < k_dim; col += static_cast<int>(blockDim.x)) {
        const float km = cluster_k_sum[k_off + col] * inv_tok;
        const float kv = fmaxf(0.0f, cluster_k_sq_sum[k_off + col] * inv_tok - km * km);
        cluster_k_mean[k_off + col] = km;
        cluster_k_var[k_off + col] = kv;
    }
    const size_t v_off = (static_cast<size_t>(hk) * kNumClusters + m) * v_dim;
    for (int col = tid; col < v_dim; col += static_cast<int>(blockDim.x)) {
        cluster_v_mean[v_off + col] = cluster_v_sum[v_off + col] * inv_tok;
    }
}

__global__ void test_project_queries_kernel(
    const float* __restrict__ q_span,
    const float* __restrict__ q_proj_t,
    int n_queries_span,
    int n_head,
    int k_dim,
    int d_idx,
    float* __restrict__ out_q_idx
) {
    __shared__ float s_qr[kMaxDim];

    const int fi = static_cast<int>(blockIdx.x);
    const int hq = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int qi_rep = min(n_queries_span - 1, fi * kFineGran);
    const float* qr_src = q_span + (static_cast<size_t>(qi_rep) * n_head + hq) * k_dim;
    for (int col = tid; col < k_dim; col += 256) s_qr[col] = qr_src[col];
    __syncthreads();

    const float* qw = q_proj_t + static_cast<size_t>(hq) * d_idx * k_dim;
    float* dst = out_q_idx + (static_cast<size_t>(fi) * n_head + hq) * d_idx;
    for (int row = warp_id; row < d_idx; row += 8) {
        const float* wr = qw + static_cast<size_t>(row) * k_dim;
        float dot = 0.0f;
        for (int col = lane; col < k_dim; col += kWarp) dot += wr[col] * s_qr[col];
        dot = warp_sum(dot);
        if (lane == 0) dst[row] = dot;
    }
}

__global__ void test_route_beams_kernel(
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
    const ClsaStepParams* __restrict__ d_params,
    uint8_t* __restrict__ out_beam_mask
) {
    __shared__ float s_qidx[kMaxDIdx];
    __shared__ float s_bw[kMaxDIdx];
    __shared__ float s_scores[kNumClusters];
    __shared__ float s_red_v[8];

    if (d_params != nullptr) {
        committed_pages = d_params->committed_pages;
        beam_clusters = d_params->dyn_beam;
    }

    const int fi = static_cast<int>(blockIdx.x);
    const int hk = static_cast<int>(blockIdx.y);
    const int m = static_cast<int>(threadIdx.x);

    uint8_t* bmask = out_beam_mask + (static_cast<size_t>(fi) * n_kv + hk) * kNumClusters;
    if (committed_pages < kBootstrapPages) {
        bmask[m] = 1;
        return;
    }

    const int cnt_m = cluster_counts[hk * kNumClusters + m];
    const bool active = cnt_m > 0;
    const int n_active = static_cast<int>(block_sum256(active ? 1.0f : 0.0f, s_red_v));
    if (n_active <= beam_clusters) {
        bmask[m] = active ? 1 : 0;
        return;
    }
    bmask[m] = 0;

    const int group_size = n_head / n_kv;
    if (m < d_idx) s_bw[m] = box_weight[static_cast<size_t>(hk) * d_idx + m];
    const size_t c_off = (static_cast<size_t>(hk) * kNumClusters + m) * d_idx;
    const float* c_proto = cluster_protos + c_off;
    const float* c_min = cluster_min + c_off;
    const float* c_max = cluster_max + c_off;

    float agg_m = -INFINITY;
    float agg_l = 0.0f;

    for (int g = 0; g < group_size; ++g) {
        const int hq = hk * group_size + g;
        if (m < d_idx) s_qidx[m] = d_q_idx[(static_cast<size_t>(fi) * n_head + hq) * d_idx + m];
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

        const float max_s = block_max256(raw_s, s_red_v);
        const float sum_e = block_sum256(active ? expf(raw_s - max_s) : 0.0f, s_red_v);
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

// Sparse Q4_1 page gather + exact per-cluster Barnes-Hut C1v cumulant tail compensation (4-GQA-head coalesced).
__global__ void __launch_bounds__(kAttnWarps * kWarp) test_attend_far_c1v_kernel(
    const float* __restrict__ q_span,
    const TestQ4Block* __restrict__ k_q4,
    const TestQ4Block* __restrict__ v_q4,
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
    int k_dim,
    int v_dim,
    int k_blks,
    int v_blks,
    int anchor_pages,
    float scale,
    const long long* __restrict__ d_at,
    const ClsaStepParams* __restrict__ d_params,
    float* __restrict__ far_out_span,
    float* __restrict__ far_ml_span
) {
    constexpr int KBlks = 4;
    constexpr int VBlks = 4;
    constexpr int GqaTile = 4;
    __shared__ float sm_m[kAttnWarps];
    __shared__ float sm_l[kAttnWarps];
    __shared__ float sm_o[kAttnWarps][VBlks * kWarp];

    if (d_params != nullptr) {
        committed_pages = d_params->committed_pages;
        anchor_pages = d_params->eff_anchors;
    }
    if (d_at != nullptr) {
        span_pos0 = static_cast<int64_t>(d_at[0]);
        gpu_len = min(max_gpu_tokens, max(0, static_cast<int>(span_pos0) + n_queries_span));
    }

    const int group_size = n_head / n_kv;
    const int gqa_tiles_per_kv = (group_size + GqaTile - 1) / GqaTile;
    const int hk = static_cast<int>(blockIdx.x) / gqa_tiles_per_kv;
    const int g0 = (static_cast<int>(blockIdx.x) % gqa_tiles_per_kv) * GqaTile;
    const int n_g = min(GqaTile, group_size - g0);
    const int hq_base = hk * group_size + g0;
    const int qi = static_cast<int>(blockIdx.y);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t q_pos = span_pos0 + qi;
    const int fe_i = (q_pos + 1 > local_window) ? static_cast<int>(min<int64_t>(q_pos + 1 - local_window, gpu_len)) : 0;
    if (fe_i <= 0) return;

    float q_reg[GqaTile][KBlks];
#pragma unroll
    for (int gh = 0; gh < GqaTile; ++gh) {
        const float* qr = (gh < n_g) ? (q_span + (static_cast<size_t>(qi) * n_head + (hq_base + gh)) * k_dim) : nullptr;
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
        const TestQ4Block* kb = k_q4 + (static_cast<size_t>(tok) * n_kv + hk) * k_blks;
        float dot[GqaTile] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int b = 0; b < KBlks; ++b) {
            if (b < k_blks) {
                const TestQ4Block& blk = kb[b];
                const int nib = (blk.qs[byte_idx] >> shift) & 0x0F;
                const float kv = __half2float(blk.m) + static_cast<float>(nib) * __half2float(blk.d);
#pragma unroll
                for (int gh = 0; gh < GqaTile; ++gh) dot[gh] += q_reg[gh][b] * kv;
            }
        }
        float alpha[GqaTile];
        float beta[GqaTile];
#pragma unroll
        for (int gh = 0; gh < GqaTile; ++gh) {
            if (gh < n_g) {
                const float s = warp_sum(dot[gh]) * scale;
                const float m_new = fmaxf(m_w[gh], s);
                alpha[gh] = (m_w[gh] == -INFINITY) ? 0.0f : expf(m_w[gh] - m_new);
                beta[gh] = expf(s - m_new);
                l_w[gh] = l_w[gh] * alpha[gh] + beta[gh];
                m_w[gh] = m_new;
            }
        }
        const TestQ4Block* vb = v_q4 + (static_cast<size_t>(tok) * n_kv + hk) * v_blks;
#pragma unroll
        for (int b = 0; b < VBlks; ++b) {
            if (b < v_blks) {
                const TestQ4Block& blk = vb[b];
                const int nib = (blk.qs[byte_idx] >> shift) & 0x0F;
                const int col = b * 32 + lane;
                const float vv = (col < v_dim) ? (__half2float(blk.m) + static_cast<float>(nib) * __half2float(blk.d)) : 0.0f;
#pragma unroll
                for (int gh = 0; gh < GqaTile; ++gh) {
                    if (gh < n_g) o_w[gh][b] = o_w[gh][b] * alpha[gh] + beta[gh] * vv;
                }
            }
        }
    };

    const int fi = qi / kFineGran;
    const int ref_fi = route_ref_fi[static_cast<size_t>(fi) * n_kv + hk];
    const size_t rfhk = static_cast<size_t>(ref_fi) * n_kv + hk;
    const int horizon_pages = routed_horizon_pages[rfhk];
    const int anc_tok_end = min(anchor_pages, horizon_pages) * kPageTokens;
    const int bridge_start = horizon_pages * kPageTokens;

    for (int t = warp_id; t < anc_tok_end; t += kAttnWarps) attend_token(t);

    const int n_sel = n_sel_all[rfhk];
    const int32_t* sel_pages = sel_pages_all + rfhk * kMaxTopKPages;
    const int total_sel_toks = n_sel * kPageTokens;
    for (int idx = warp_id; idx < total_sel_toks; idx += kAttnWarps) {
        const int pid = sel_pages[idx >> 4];
        attend_token((pid << 4) + (idx & 15));
    }

    for (int t = bridge_start + warp_id; t < fe_i; t += kAttnWarps) attend_token(t);

    if (committed_pages >= kBootstrapPages) {
        const uint32_t* sel_cc = sel_cluster_counts_all + rfhk * kNumClusters;
        const float scale_sq = scale * scale;
        for (int m = warp_id; m < kNumClusters; m += kAttnWarps) {
            const int tot_p = cluster_counts[hk * kNumClusters + m];
            const int sel_p = static_cast<int>(sel_cc[m]);
            if (tot_p <= sel_p) continue;

            const float log_u = logf(static_cast<float>((tot_p - sel_p) * kPageTokens));
            const float* km = cluster_k_mean + (static_cast<size_t>(hk) * kNumClusters + m) * k_dim;
            const float* kv_var = cluster_k_var + (static_cast<size_t>(hk) * kNumClusters + m) * k_dim;
            const float* vm = cluster_v_mean + (static_cast<size_t>(hk) * kNumClusters + m) * v_dim;

            float raw_mu[GqaTile] = {0.f, 0.f, 0.f, 0.f};
            float raw_var[GqaTile] = {0.f, 0.f, 0.f, 0.f};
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
                    const float mu_s = warp_sum(raw_mu[gh]) * scale;
                    const float var_s = warp_sum(raw_var[gh]) * scale_sq;
                    const float jensen = fminf(4.5f, fmaxf(0.0f, 0.5f * var_s));
                    const float lz = log_u + mu_s + jensen;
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

        const size_t row_idx = static_cast<size_t>(qi) * n_head + (hq_base + gh);
        float* dst_out = far_out_span + row_idx * v_dim;
        float* dst_ml = far_ml_span + 2 * row_idx;

        float m_tot = -INFINITY;
#pragma unroll
        for (int w = 0; w < kAttnWarps; ++w) m_tot = fmaxf(m_tot, sm_m[w]);

        float w_sc[kAttnWarps];
        float l_tot = 0.0f;
#pragma unroll
        for (int w = 0; w < kAttnWarps; ++w) {
            w_sc[w] = (sm_m[w] == -INFINITY) ? 0.0f : expf(sm_m[w] - m_tot);
            l_tot += sm_l[w] * w_sc[w];
        }
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        for (int d = tid; d < v_dim; d += static_cast<int>(blockDim.x)) {
            float acc = 0.0f;
#pragma unroll
            for (int w = 0; w < kAttnWarps; ++w) acc += w_sc[w] * sm_o[w][d];
            dst_out[d] = acc * inv_l;
        }
        if (tid == 0) {
            dst_ml[0] = m_tot;
            dst_ml[1] = l_tot;
        }
        __syncthreads();
    }
}

// Exact full-history dense Q4_1 far-field attention reference (attends every token 0..fe_i).
__global__ void __launch_bounds__(kAttnWarps * kWarp) exact_dense_far_ref_kernel(
    const float* __restrict__ q_span,
    const TestQ4Block* __restrict__ k_q4,
    const TestQ4Block* __restrict__ v_q4,
    int64_t span_pos0,
    int local_window,
    int gpu_len,
    int n_head,
    int n_kv,
    int k_dim,
    int v_dim,
    int k_blks,
    int v_blks,
    float scale,
    float* __restrict__ far_out_span
) {
    constexpr int KBlks = 4;
    constexpr int VBlks = 4;
    __shared__ float sm_m[kAttnWarps];
    __shared__ float sm_l[kAttnWarps];
    __shared__ float sm_o[kAttnWarps][VBlks * kWarp];

    const int hq = static_cast<int>(blockIdx.x);
    const int qi = static_cast<int>(blockIdx.y);
    const int group_size = n_head / n_kv;
    const int hk = hq / group_size;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int64_t q_pos = span_pos0 + qi;
    const int fe_i = (q_pos + 1 > local_window) ? static_cast<int>(min<int64_t>(q_pos + 1 - local_window, gpu_len)) : 0;
    if (fe_i <= 0) return;

    const float* qr = q_span + (static_cast<size_t>(qi) * n_head + hq) * k_dim;
    float q_reg[KBlks];
#pragma unroll
    for (int b = 0; b < KBlks; ++b) {
        const int col = b * 32 + lane;
        q_reg[b] = (b < k_blks && col < k_dim) ? qr[col] : 0.0f;
    }

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float o_w[VBlks] = {0.f, 0.f, 0.f, 0.f};
    const int byte_idx = lane & 15;
    const int shift = (lane & 16) >> 2;

    for (int tok = warp_id; tok < fe_i; tok += kAttnWarps) {
        const TestQ4Block* kb = k_q4 + (static_cast<size_t>(tok) * n_kv + hk) * k_blks;
        float dot = 0.0f;
#pragma unroll
        for (int b = 0; b < KBlks; ++b) {
            if (b < k_blks) {
                const TestQ4Block& blk = kb[b];
                const int nib = (blk.qs[byte_idx] >> shift) & 0x0F;
                const float kv = __half2float(blk.m) + static_cast<float>(nib) * __half2float(blk.d);
                dot += q_reg[b] * kv;
            }
        }
        const float s = warp_sum(dot) * scale;
        const float m_new = fmaxf(m_w, s);
        const float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
        const float beta = expf(s - m_new);
        l_w = l_w * alpha + beta;
        m_w = m_new;

        const TestQ4Block* vb = v_q4 + (static_cast<size_t>(tok) * n_kv + hk) * v_blks;
#pragma unroll
        for (int b = 0; b < VBlks; ++b) {
            if (b < v_blks) {
                const TestQ4Block& blk = vb[b];
                const int nib = (blk.qs[byte_idx] >> shift) & 0x0F;
                const int col = b * 32 + lane;
                const float vv = (col < v_dim) ? (__half2float(blk.m) + static_cast<float>(nib) * __half2float(blk.d)) : 0.0f;
                o_w[b] = o_w[b] * alpha + beta * vv;
            }
        }
    }

    if (lane == 0) {
        sm_m[warp_id] = m_w;
        sm_l[warp_id] = l_w;
    }
#pragma unroll
    for (int b = 0; b < VBlks; ++b) {
        const int col = b * 32 + lane;
        if (b < v_blks && col < v_dim) sm_o[warp_id][col] = o_w[b];
    }
    __syncthreads();

    float m_tot = -INFINITY;
#pragma unroll
    for (int w = 0; w < kAttnWarps; ++w) m_tot = fmaxf(m_tot, sm_m[w]);

    float w_sc[kAttnWarps];
    float l_tot = 0.0f;
#pragma unroll
    for (int w = 0; w < kAttnWarps; ++w) {
        w_sc[w] = (sm_m[w] == -INFINITY) ? 0.0f : expf(sm_m[w] - m_tot);
        l_tot += sm_l[w] * w_sc[w];
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float* dst_out = far_out_span + (static_cast<size_t>(qi) * n_head + hq) * v_dim;
    for (int d = tid; d < v_dim; d += static_cast<int>(blockDim.x)) {
        float acc = 0.0f;
#pragma unroll
        for (int w = 0; w < kAttnWarps; ++w) acc += w_sc[w] * sm_o[w][d];
        dst_out[d] = acc * inv_l;
    }
}

// Generates exact Universal WHT projection matrices matching crates/strata-subquad/src/indexer.rs
// (with independent Rademacher signs per (layer_idx, hk) so layer 0 and layer 1 subspaces are uncorrelated).
void build_wht_indexer_host(
    int layer_idx,
    int n_head,
    int n_kv,
    int k_dim,
    int d_idx,
    std::vector<float>& out_k_proj_t,
    std::vector<float>& out_q_proj_t,
    std::vector<float>& out_proto_scale,
    std::vector<float>& out_box_weight
) {
    const int group_size = n_head / n_kv;
    int pad_dim = 2;
    while (pad_dim < std::max(k_dim, d_idx)) pad_dim <<= 1;

    out_k_proj_t.assign(static_cast<size_t>(n_kv) * d_idx * k_dim, 0.0f);
    out_q_proj_t.assign(static_cast<size_t>(n_head) * d_idx * k_dim, 0.0f);
    out_proto_scale.assign(static_cast<size_t>(n_head), 1.0f / std::sqrt(static_cast<float>(d_idx)));
    out_box_weight.assign(static_cast<size_t>(n_kv) * d_idx, 0.25f);

    const float scale = std::sqrt(static_cast<float>(pad_dim) / static_cast<float>(k_dim)) /
                        std::sqrt(static_cast<float>(pad_dim));
    std::vector<float> buf(static_cast<size_t>(pad_dim));

    for (int hk = 0; hk < n_kv; ++hk) {
        uint64_t z = 0x5355425155414432ULL ^
                     (static_cast<uint64_t>(layer_idx) * 0xD1B54A32D192ED03ULL) ^
                     (static_cast<uint64_t>(hk) * 0x94D049BB133111EBULL) ^
                     0x5352485449445832ULL;
        std::vector<float> signs(static_cast<size_t>(pad_dim));
        for (int i = 0; i < pad_dim; ++i) {
            z += 0x9E3779B97F4A7C15ULL;
            uint64_t x = z;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
            x = x ^ (x >> 31);
            signs[static_cast<size_t>(i)] = (x & 1ULL) ? -1.0f : 1.0f;
        }

        for (int col = 0; col < k_dim; ++col) {
            std::fill(buf.begin(), buf.end(), 0.0f);
            buf[static_cast<size_t>(col)] = signs[static_cast<size_t>(col)];
            for (int len = 1; len < pad_dim; len <<= 1) {
                for (int base = 0; base < pad_dim; base += (len << 1)) {
                    for (int j = 0; j < len; ++j) {
                        const float u = buf[static_cast<size_t>(base + j)];
                        const float v = buf[static_cast<size_t>(base + j + len)];
                        buf[static_cast<size_t>(base + j)] = u + v;
                        buf[static_cast<size_t>(base + j + len)] = u - v;
                    }
                }
            }
            for (int row = 0; row < d_idx; ++row) {
                const float val = buf[static_cast<size_t>(row)] * scale;
                out_k_proj_t[(static_cast<size_t>(hk) * d_idx + row) * k_dim + col] = val;
                for (int g = 0; g < group_size; ++g) {
                    const int hq = hk * group_size + g;
                    out_q_proj_t[(static_cast<size_t>(hq) * d_idx + row) * k_dim + col] = val;
                }
            }
        }
    }
}

float cosine_sim(const float* a, const float* b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    const double denom = std::sqrt(na * nb);
    return (denom > 1e-18) ? static_cast<float>(dot / denom) : 0.0f;
}

// ============================================================================
// TEST 1: Generalized CLSA Pair Planner & Env Parsing
// ============================================================================
void run_pair_planner_tests() {
    // 1a. Environment string parser checks (STRATA_SUBQUAD_CLSA=0|1|gap=<N>).
    {
        const ClsaConfig c_def = parse_clsa_env_str(nullptr);
        require_true(c_def.enabled && c_def.max_layer_gap == 2, "default nullptr -> enabled, gap=2");
        const ClsaConfig c_emp = parse_clsa_env_str("  ");
        require_true(c_emp.enabled && c_emp.max_layer_gap == 2, "empty -> enabled, gap=2");
        const ClsaConfig c_0 = parse_clsa_env_str("0");
        require_true(!c_0.enabled && c_0.max_layer_gap == 0, "0 -> disabled");
        const ClsaConfig c_off = parse_clsa_env_str("off");
        require_true(!c_off.enabled, "off -> disabled");
        const ClsaConfig c_1 = parse_clsa_env_str("1");
        require_true(c_1.enabled && c_1.max_layer_gap == 2, "1 -> enabled, gap=2");
        const ClsaConfig c_g1 = parse_clsa_env_str("gap=1");
        require_true(c_g1.enabled && c_g1.max_layer_gap == 1, "gap=1 -> enabled, gap=1");
        const ClsaConfig c_g4 = parse_clsa_env_str("GAP=4");
        require_true(c_g4.enabled && c_g4.max_layer_gap == 4, "GAP=4 -> enabled, gap=4");
        const ClsaConfig c_g0 = parse_clsa_env_str("gap=0");
        require_true(!c_g0.enabled && c_g0.max_layer_gap == 0, "gap=0 -> disabled");
        const ClsaConfig c_gn = parse_clsa_env_str("gap=-3");
        require_true(!c_gn.enabled && c_gn.max_layer_gap == 0, "gap=-3 -> disabled");
    }

    // 1b. Dense 6-layer model (il = 0, 1, 2, 3, 4, 5).
    {
        std::vector<ClsaLayerDesc> dense6(6);
        for (int i = 0; i < 6; ++i) dense6[static_cast<size_t>(i)] = ClsaLayerDesc{32, 8, i, false};

        const ClsaPairPlan p_on = build_clsa_pair_plan(dense6, parse_clsa_env_str("1"));
        require_true(p_on.num_pairs == 3, "dense6 num_pairs == 3");
        for (int k = 0; k < 3; ++k) {
            const size_t ld = static_cast<size_t>(2 * k);
            const size_t fl = static_cast<size_t>(2 * k + 1);
            require_true(p_on.leader_of[ld] == -1 && p_on.has_follower[ld] == 1 && p_on.follower_of[ld] == 2 * k + 1,
                         "dense6 leader metadata");
            require_true(p_on.leader_of[fl] == 2 * k && p_on.has_follower[fl] == 0 && p_on.follower_of[fl] == -1,
                         "dense6 follower metadata");
        }

        const ClsaPairPlan p_off = build_clsa_pair_plan(dense6, parse_clsa_env_str("0"));
        require_true(p_off.num_pairs == 0, "dense6 STRATA_SUBQUAD_CLSA=0 -> 0 pairs");
        for (int i = 0; i < 6; ++i) {
            require_true(p_off.leader_of[static_cast<size_t>(i)] == -1 &&
                         p_off.has_follower[static_cast<size_t>(i)] == 0,
                         "dense6 off all -1");
        }
    }

    // 1c. Hybrid interleaved 3:1 (il = 3, 7, 11, 15) and 1:1 (il = 1, 3, 5, 7).
    {
        std::vector<ClsaLayerDesc> hyb31 = {
            {32, 4, 3, false}, {32, 4, 7, false}, {32, 4, 11, false}, {32, 4, 15, false}
        };
        const ClsaPairPlan p_def = build_clsa_pair_plan(hyb31, parse_clsa_env_str("1"));
        require_true(p_def.num_pairs == 0, "hybrid 3:1 (gap=4) conservative default -> 0 pairs");

        const ClsaPairPlan p_g3 = build_clsa_pair_plan(hyb31, parse_clsa_env_str("gap=3"));
        require_true(p_g3.num_pairs == 0, "hybrid 3:1 with gap=3 -> 0 pairs");

        const ClsaPairPlan p_g4 = build_clsa_pair_plan(hyb31, parse_clsa_env_str("gap=4"));
        require_true(p_g4.num_pairs == 2, "hybrid 3:1 with gap=4 -> 2 pairs");
        require_true(p_g4.leader_of[1] == 0 && p_g4.leader_of[3] == 2, "hybrid 3:1 gap=4 pairs (0,1),(2,3)");

        std::vector<ClsaLayerDesc> hyb11 = {
            {32, 4, 1, false}, {32, 4, 3, false}, {32, 4, 5, false}, {32, 4, 7, false}
        };
        const ClsaPairPlan p11_def = build_clsa_pair_plan(hyb11, ClsaConfig{true, 2});
        require_true(p11_def.num_pairs == 2, "hybrid 1:1 (il=1,3,5,7) default gap=2 -> 2 pairs");
        const ClsaPairPlan p11_g1 = build_clsa_pair_plan(hyb11, parse_clsa_env_str("gap=1"));
        require_true(p11_g1.num_pairs == 0, "hybrid 1:1 with gap=1 -> 0 pairs");
    }

    // 1d. Mixed-GQA geometry across adjacent transformer blocks.
    {
        struct SimpleGeom { int n_head; int n_kv; };
        std::vector<SimpleGeom> geoms = {
            {32, 8},  // 0: differs from 1
            {32, 4},  // 1: matches 2 -> pair (1, 2)
            {32, 4},  // 2: follower of 1
            {16, 4},  // 3: differs from 4
            {32, 2},  // 4: matches 5 -> pair (4, 5)
            {32, 2},  // 5: follower of 4
        };
        std::vector<int> host_il = {0, 1, 2, 3, 4, 5};
        std::vector<uint8_t> is_draft = {0, 0, 0, 0, 0, 0};
        std::vector<int> leader_of;
        std::vector<uint8_t> has_foll;
        const int np = build_clsa_pair_plan_into(geoms, host_il, is_draft, ClsaConfig{true, 2}, leader_of, has_foll);
        require_true(np == 2, "mixed-GQA num_pairs == 2");
        require_true(leader_of[0] == -1 && has_foll[0] == 0, "mixed-GQA layer 0 unpaired");
        require_true(leader_of[1] == -1 && has_foll[1] == 1 && leader_of[2] == 1, "mixed-GQA pair (1,2)");
        require_true(leader_of[3] == -1 && has_foll[3] == 0, "mixed-GQA layer 3 unpaired");
        require_true(leader_of[4] == -1 && has_foll[4] == 1 && leader_of[5] == 4, "mixed-GQA pair (4,5)");
    }

    // 1e. MTP / DFlash2 draft layer NEVER paired (even with odd trunk layer count and adjacent il!).
    {
        std::vector<ClsaLayerDesc> odd_with_draft = {
            {32, 8, 0, false},
            {32, 8, 1, false},
            {32, 8, 2, false},
            {32, 8, 3, false},
            {32, 8, 4, false},  // free unpaired trunk layer right before draft layer!
            {32, 8, 5, true},   // MTP draft layer: same geometry, il=5 (gap=1), MUST NOT PAIR!
        };
        const ClsaPairPlan pd = build_clsa_pair_plan(odd_with_draft, ClsaConfig{true, 2});
        require_true(pd.num_pairs == 2, "odd trunk + MTP draft -> only 2 trunk pairs");
        require_true(pd.has_follower[4] == 0 && pd.follower_of[4] == -1, "trunk layer 4 must not lead draft layer 5");
        require_true(pd.leader_of[5] == -1 && pd.has_follower[5] == 0, "MTP draft layer 5 never paired");

        // 64-layer dense + 1 MTP draft layer = 32 pairs, draft untouched.
        std::vector<ClsaLayerDesc> dense64_mtp(65);
        for (int i = 0; i < 64; ++i) dense64_mtp[static_cast<size_t>(i)] = ClsaLayerDesc{64, 8, i, false};
        dense64_mtp[64] = ClsaLayerDesc{64, 8, 64, true};
        const ClsaPairPlan p64 = build_clsa_pair_plan(dense64_mtp, ClsaConfig{true, 2});
        require_true(p64.num_pairs == 32 && p64.leader_of[64] == -1 && p64.has_follower[64] == 0,
                     "64-layer dense + MTP draft -> 32 pairs, draft isolated");

        // Opt-in 4-layer groups (STRATA_SUBQUAD_CLSA=group=4): 1 leader + 3 followers per 4 layers.
        const ClsaConfig cfg4 = parse_clsa_env_str("group=4");
        require_true(cfg4.enabled && cfg4.max_layer_gap == 2 && cfg4.group_size == 4, "parse group=4");
        const ClsaPairPlan p64_g4 = build_clsa_pair_plan(dense64_mtp, cfg4);
        require_true(p64_g4.num_pairs == 48, "64-layer dense group=4 -> 16 leaders + 48 followers");
        require_true(p64_g4.has_follower[0] == 1 && p64_g4.leader_of[1] == 0 &&
                         p64_g4.leader_of[2] == 0 && p64_g4.leader_of[3] == 0 &&
                         p64_g4.leader_of[4] == -1 && p64_g4.has_follower[4] == 1 &&
                         p64_g4.leader_of[64] == -1 && p64_g4.has_follower[64] == 0,
                     "group=4 maps (0->{1,2,3}, 4->{5,6,7}, ...) and isolates draft layer");
        const ClsaConfig cfg4_gap = parse_clsa_env_str("group=4,gap=4");
        require_true(cfg4_gap.enabled && cfg4_gap.max_layer_gap == 4 && cfg4_gap.group_size == 4,
                     "parse group=4,gap=4");
    }

    std::printf("[PASS] Test 1: Generalized CLSA Pair Planner (dense 2L/4L, hybrid 3:1/1:1, mixed-GQA, MTP draft, env)\n");
}

// ============================================================================
// GPU Layer Buffers Helper for End-to-End 16K Validation & 8-Layer Bench
// ============================================================================
struct GpuTestLayer {
    int n_head = 32;
    int n_kv = 8;
    int k_dim = 128;
    int v_dim = 128;
    int k_blks = 4;
    int v_blks = 4;
    int d_idx = 64;
    int alloc_tokens = 0;
    int alloc_pages = 0;
    int committed_pages = 0;

    float* d_k_proj_t = nullptr;
    float* d_q_proj_t = nullptr;
    float* d_proto_scale = nullptr;
    float* d_box_weight = nullptr;

    TestQ4Block* d_k_q4 = nullptr;
    TestQ4Block* d_v_q4 = nullptr;
    float* d_page_proto = nullptr;
    float* d_page_bmin = nullptr;
    float* d_page_bmax = nullptr;
    int32_t* d_page_cluster = nullptr;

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

    void init(int layer_idx, int n_tokens, const float* h_k, const float* h_v, cudaStream_t st) {
        alloc_tokens = n_tokens;
        alloc_pages = n_tokens / kPageTokens;
        k_blks = (k_dim + 31) / 32;
        v_blks = (v_dim + 31) / 32;

        std::vector<float> hk_proj, hq_proj, h_ps, h_bw;
        build_wht_indexer_host(layer_idx, n_head, n_kv, k_dim, d_idx, hk_proj, hq_proj, h_ps, h_bw);

        auto up_vec = [&](float** dst, const std::vector<float>& src) {
            ck(cudaMalloc(dst, src.size() * sizeof(float)), "malloc idx");
            ck(cudaMemcpyAsync(*dst, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice, st), "cp idx");
        };
        up_vec(&d_k_proj_t, hk_proj);
        up_vec(&d_q_proj_t, hq_proj);
        up_vec(&d_proto_scale, h_ps);
        up_vec(&d_box_weight, h_bw);

        ck(cudaMalloc(&d_k_q4, static_cast<size_t>(alloc_tokens) * n_kv * k_blks * sizeof(TestQ4Block)), "k_q4");
        ck(cudaMalloc(&d_v_q4, static_cast<size_t>(alloc_tokens) * n_kv * v_blks * sizeof(TestQ4Block)), "v_q4");
        ck(cudaMalloc(&d_page_proto, static_cast<size_t>(alloc_pages) * n_kv * d_idx * sizeof(float)), "proto");
        ck(cudaMalloc(&d_page_bmin, static_cast<size_t>(alloc_pages) * n_kv * d_idx * sizeof(float)), "bmin");
        ck(cudaMalloc(&d_page_bmax, static_cast<size_t>(alloc_pages) * n_kv * d_idx * sizeof(float)), "bmax");
        ck(cudaMalloc(&d_page_cluster, static_cast<size_t>(alloc_pages) * n_kv * sizeof(int32_t)), "pc");
        ck(cudaMemsetAsync(d_page_cluster, 0xFF, static_cast<size_t>(alloc_pages) * n_kv * sizeof(int32_t), st), "zpc");

        const size_t hc = static_cast<size_t>(n_kv) * kNumClusters;
        ck(cudaMalloc(&d_anchor_centroids, hc * d_idx * sizeof(float)), "anch");
        ck(cudaMalloc(&d_cluster_counts, hc * sizeof(int32_t)), "cc");
        ck(cudaMalloc(&d_cluster_proto_sum, hc * d_idx * sizeof(float)), "cps");
        ck(cudaMalloc(&d_cluster_protos, hc * d_idx * sizeof(float)), "cp");
        ck(cudaMalloc(&d_cluster_min, hc * d_idx * sizeof(float)), "cmin");
        ck(cudaMalloc(&d_cluster_max, hc * d_idx * sizeof(float)), "cmax");
        ck(cudaMalloc(&d_cluster_k_sum, hc * k_dim * sizeof(float)), "cks");
        ck(cudaMalloc(&d_cluster_k_sq_sum, hc * k_dim * sizeof(float)), "ckq");
        ck(cudaMalloc(&d_cluster_v_sum, hc * v_dim * sizeof(float)), "cvs");
        ck(cudaMalloc(&d_cluster_k_mean, hc * k_dim * sizeof(float)), "ckm");
        ck(cudaMalloc(&d_cluster_k_var, hc * k_dim * sizeof(float)), "ckv");
        ck(cudaMalloc(&d_cluster_v_mean, hc * v_dim * sizeof(float)), "cvm");

        if (h_k && h_v) {
            float* d_fk = nullptr;
            float* d_fv = nullptr;
            const size_t kv_bytes = static_cast<size_t>(alloc_tokens) * n_kv * k_dim * sizeof(float);
            ck(cudaMalloc(&d_fk, kv_bytes), "fk");
            ck(cudaMalloc(&d_fv, kv_bytes), "fv");
            ck(cudaMemcpyAsync(d_fk, h_k, kv_bytes, cudaMemcpyHostToDevice, st), "cp fk");
            ck(cudaMemcpyAsync(d_fv, h_v, kv_bytes, cudaMemcpyHostToDevice, st), "cp fv");

            test_quantize_kv_q4_kernel<<<dim3(n_kv * k_blks, alloc_tokens, 2), kWarp, 0, st>>>(
                d_fk, d_fv, n_kv, k_dim, k_blks, alloc_tokens, d_k_q4, d_v_q4);
            test_build_page_summaries_kernel<<<dim3(alloc_pages, n_kv), 128, 0, st>>>(
                d_k_q4, d_k_proj_t, n_kv, k_dim, k_blks, d_idx, alloc_pages,
                d_page_proto, d_page_bmin, d_page_bmax);

            ck(cudaStreamSynchronize(st), "sync init");
            ck(cudaFree(d_fk), "free fk");
            ck(cudaFree(d_fv), "free fv");
        }
    }

    void commit_to(int target_pages, int layer_seed_shift, cudaStream_t st) {
        if (target_pages < kBootstrapPages) return;
        if (committed_pages < kBootstrapPages) {
            test_kmeans_bootstrap_kernel<<<n_kv, kNumClusters, 0, st>>>(
                d_page_proto, n_kv, d_idx, kBootstrapPages, layer_seed_shift,
                d_anchor_centroids, d_page_cluster, d_cluster_counts,
                d_cluster_proto_sum, d_cluster_protos, d_cluster_min, d_cluster_max,
                d_cluster_k_sum, d_cluster_k_sq_sum, d_cluster_v_sum,
                d_cluster_k_mean, d_cluster_k_var, d_cluster_v_mean, k_dim, v_dim);
            test_commit_assigned_range_kernel<<<dim3(kNumClusters, n_kv), 128, 0, st>>>(
                d_k_q4, d_v_q4, d_page_proto, d_page_bmin, d_page_bmax, d_page_cluster,
                n_kv, k_dim, v_dim, k_blks, v_blks, d_idx, 0, kBootstrapPages,
                d_cluster_counts, d_cluster_proto_sum, d_cluster_protos, d_cluster_min, d_cluster_max,
                d_cluster_k_sum, d_cluster_k_sq_sum, d_cluster_v_sum,
                d_cluster_k_mean, d_cluster_k_var, d_cluster_v_mean);
            committed_pages = kBootstrapPages;
        }
        while (committed_pages + kCommitBlockPages <= target_pages) {
            const int p0 = committed_pages;
            const int p1 = p0 + kCommitBlockPages;
            test_assign_online_block_kernel<<<n_kv, kNumClusters, 0, st>>>(
                d_page_proto, d_anchor_centroids, d_cluster_counts, n_kv, d_idx, p0, p1, d_page_cluster);
            test_commit_assigned_range_kernel<<<dim3(kNumClusters, n_kv), 128, 0, st>>>(
                d_k_q4, d_v_q4, d_page_proto, d_page_bmin, d_page_bmax, d_page_cluster,
                n_kv, k_dim, v_dim, k_blks, v_blks, d_idx, p0, p1,
                d_cluster_counts, d_cluster_proto_sum, d_cluster_protos, d_cluster_min, d_cluster_max,
                d_cluster_k_sum, d_cluster_k_sq_sum, d_cluster_v_sum,
                d_cluster_k_mean, d_cluster_k_var, d_cluster_v_mean);
            committed_pages = p1;
        }
    }

    ~GpuTestLayer() {
        auto fr = [](auto*& p) { if (p) { (void) cudaFree(p); p = nullptr; } };
        fr(d_k_proj_t); fr(d_q_proj_t); fr(d_proto_scale); fr(d_box_weight);
        fr(d_k_q4); fr(d_v_q4); fr(d_page_proto); fr(d_page_bmin); fr(d_page_bmax); fr(d_page_cluster);
        fr(d_anchor_centroids); fr(d_cluster_counts); fr(d_cluster_proto_sum); fr(d_cluster_protos);
        fr(d_cluster_min); fr(d_cluster_max); fr(d_cluster_k_sum); fr(d_cluster_k_sq_sum);
        fr(d_cluster_v_sum); fr(d_cluster_k_mean); fr(d_cluster_k_var); fr(d_cluster_v_mean);
    }
};

// ============================================================================
// TEST 2: 16,384-Token Multi-Needle Recall, Adaptive Split Mismatch Safety,
//         Exact Barnes-Hut C1v Mass Conservation & 0-ULP HIP Graph Parity
// ============================================================================
void run_16k_recall_c1v_and_graph_test(cudaStream_t st) {
    constexpr int kTokens = 16384;          // 1,024 pages > 256 bootstrap pages
    constexpr int kPages = kTokens / kPageTokens;
    constexpr int kLocalWindow = 256;       // 16 local pages -> 1,008 far pages
    constexpr int kCommittedPages = 960;    // 256 bootstrap + 11*64 online commit blocks; [960..1008) is causal tail!
    constexpr int kAnchors = 16;
    constexpr int kTopK = 64;
    constexpr int kNHead = 32;
    constexpr int kNKv = 8;
    constexpr int kGroup = kNHead / kNKv;
    constexpr int kDim = 128;
    constexpr int kDIdx = 64;
    constexpr int kNQueries = 64;           // 4 fine sub-blocks fi = 0, 1, 2, 3 (base_fi = 0)
    constexpr int kNFine = kNQueries / kFineGran;
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));

    std::mt19937 rng(0xC15A2026u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    auto norm_vec = [&](float* v, float target_rms) {
        double sq = 0.0;
        for (int d = 0; d < kDim; ++d) sq += static_cast<double>(v[d]) * static_cast<double>(v[d]);
        const float sc = target_rms / static_cast<float>(std::sqrt(sq / kDim + 1e-12));
        for (int d = 0; d < kDim; ++d) v[d] *= sc;
    };

    const size_t kv_elems = static_cast<size_t>(kTokens) * kNKv * kDim;
    std::vector<float> h_k0(kv_elems), h_v0(kv_elems), h_k1(kv_elems), h_v1(kv_elems);

    // Populate background keys and values across 16,384 tokens, with residual drift K_1 = K_0 + eps on layer 1.
    for (int t = 0; t < kTokens; ++t) {
        for (int hk = 0; hk < kNKv; ++hk) {
            float* k0 = h_k0.data() + (static_cast<size_t>(t) * kNKv + hk) * kDim;
            float* v0 = h_v0.data() + (static_cast<size_t>(t) * kNKv + hk) * kDim;
            float* k1 = h_k1.data() + (static_cast<size_t>(t) * kNKv + hk) * kDim;
            float* v1 = h_v1.data() + (static_cast<size_t>(t) * kNKv + hk) * kDim;
            for (int d = 0; d < kDim; ++d) {
                const float bk = nd(rng);
                const float bv = 0.4f * nd(rng);
                k0[d] = bk;
                v0[d] = bv;
                k1[d] = bk + 0.25f * nd(rng);
                v1[d] = bv + 0.20f * nd(rng);
            }
            norm_vec(k0, 1.0f);
            norm_vec(k1, 1.0f);
        }
    }

    // Plant 8 distinct distant needles per KV head (64 planted distant needle pages total!) spanning:
    //   Set 1 (for fi=0,1,3): pA (bootstrap), pB (early online block), pC (late online block), pT (uncommitted tail!)
    //   Set 2 (for fi=2):     pD (bootstrap), pE (mid online block),   pF (late online block), pU (uncommitted tail!)
    int needle_pages[kNKv][8];
    float needle_dir0[kNKv][8][kDim];
    float needle_dir1[kNKv][8][kDim];

    const int base_offsets[8] = {37, 311, 743, 969, 149, 523, 887, 991};
    for (int hk = 0; hk < kNKv; ++hk) {
        for (int ni = 0; ni < 8; ++ni) {
            int pid = base_offsets[ni] + hk * ((ni == 3 || ni == 7) ? 2 : 11);
            if (ni == 3 || ni == 7) {
                pid = 962 + ((hk * 5 + ni * 3) % 42);  // strictly inside uncommitted causal tail [960 .. 1007]
            }
            needle_pages[hk][ni] = pid;

            for (int d = 0; d < kDim; ++d) {
                const float g = nd(rng);
                needle_dir0[hk][ni][d] = g;
                needle_dir1[hk][ni][d] = g + 0.22f * nd(rng);  // adjacent-layer residual key drift K_{l+1} = K_l + eps
            }
            norm_vec(needle_dir0[hk][ni], 2.2f);
            norm_vec(needle_dir1[hk][ni], 2.2f);

            const int tok = pid * kPageTokens + ((hk * 3 + ni * 5) & 15);
            float* k0 = h_k0.data() + (static_cast<size_t>(tok) * kNKv + hk) * kDim;
            float* v0 = h_v0.data() + (static_cast<size_t>(tok) * kNKv + hk) * kDim;
            float* k1 = h_k1.data() + (static_cast<size_t>(tok) * kNKv + hk) * kDim;
            float* v1 = h_v1.data() + (static_cast<size_t>(tok) * kNKv + hk) * kDim;
            for (int d = 0; d < kDim; ++d) {
                k0[d] = needle_dir0[hk][ni][d];
                k1[d] = needle_dir1[hk][ni][d];
                const float vsig = ((d & 7) == (ni & 7)) ? 6.0f : -0.5f;
                v0[d] = vsig + 0.1f * nd(rng);
                v1[d] = vsig + 0.15f * nd(rng);
            }
        }
    }

    // Build 64 queries (n_fine = 4 fine sub-blocks fi = 0, 1, 2, 3) exercising ALL adaptive split regimes:
    //   fi = 0: multi-needle {0, 1, 2, 3} on both Leader and Follower (with residual weight shift on Follower).
    //   fi = 1: Leader MERGES fi=1 -> base_fi=0 (nearly identical to fi=0 on Leader -> overlap >= 0.90 >= 0.85),
    //           while Follower SPLITS fi=1 (Follower fi=0 focuses on {0, 2}, Follower fi=1 focuses on {1, 3} -> cos < 0.30)!
    //   fi = 2: Leader SPLITS fi=2 & Follower SPLITS fi=2 (queries disjoint multi-needle set {4, 5, 6, 7}).
    //   fi = 3: Leader MERGES fi=3 -> base_fi=0 & Follower MERGES fi=3 -> base_fi=0 (aligned on both layers).
    std::vector<float> h_q0(static_cast<size_t>(kNQueries) * kNHead * kDim, 0.0f);
    std::vector<float> h_q1(static_cast<size_t>(kNQueries) * kNHead * kDim, 0.0f);

    for (int qi = 0; qi < kNQueries; ++qi) {
        const int fi = qi / kFineGran;
        for (int hk = 0; hk < kNKv; ++hk) {
            for (int g = 0; g < kGroup; ++g) {
                const int hq = hk * kGroup + g;
                float* q0 = h_q0.data() + (static_cast<size_t>(qi) * kNHead + hq) * kDim;
                float* q1 = h_q1.data() + (static_cast<size_t>(qi) * kNHead + hq) * kDim;

                if (fi == 0 || fi == 3) {
                    const float jit = (fi == 3) ? 0.02f : 0.0f;
                    for (int d = 0; d < kDim; ++d) {
                        q0[d] = 0.58f * needle_dir0[hk][0][d] + 0.52f * needle_dir0[hk][1][d] +
                                0.48f * needle_dir0[hk][2][d] + 0.42f * needle_dir0[hk][3][d] + jit * nd(rng);
                        q1[d] = 0.72f * needle_dir1[hk][0][d] + 0.68f * needle_dir1[hk][2][d] + jit * nd(rng);
                    }
                } else if (fi == 1) {
                    // Leader sees almost identical query to fi=0 -> Leader MERGES fi=1 -> base_fi=0!
                    // Follower rotates onto needles {1, 3} -> Follower SPLITS fi=1 and MUST resolve l_ref = base_fi=0!
                    for (int d = 0; d < kDim; ++d) {
                        q0[d] = 0.57f * needle_dir0[hk][0][d] + 0.53f * needle_dir0[hk][1][d] +
                                0.47f * needle_dir0[hk][2][d] + 0.43f * needle_dir0[hk][3][d] + 0.015f * nd(rng);
                        q1[d] = 0.74f * needle_dir1[hk][1][d] + 0.66f * needle_dir1[hk][3][d] + 0.08f * nd(rng);
                    }
                } else {  // fi == 2
                    for (int d = 0; d < kDim; ++d) {
                        q0[d] = 0.60f * needle_dir0[hk][4][d] + 0.55f * needle_dir0[hk][5][d] +
                                0.48f * needle_dir0[hk][6][d] + 0.45f * needle_dir0[hk][7][d] + 0.05f * nd(rng);
                        q1[d] = 0.50f * needle_dir1[hk][4][d] + 0.65f * needle_dir1[hk][5][d] +
                                0.58f * needle_dir1[hk][6][d] + 0.52f * needle_dir1[hk][7][d] + 0.10f * nd(rng);
                    }
                }
                norm_vec(q0, 2.0f);
                norm_vec(q1, 2.0f);
            }
        }
    }

    GpuTestLayer leader, follower;
    leader.init(/*layer_idx=*/0, kTokens, h_k0.data(), h_v0.data(), st);
    follower.init(/*layer_idx=*/1, kTokens, h_k1.data(), h_v1.data(), st);
    leader.commit_to(kCommittedPages, /*layer_seed_shift=*/0, st);
    follower.commit_to(kCommittedPages, /*layer_seed_shift=*/13, st);
    ck(cudaStreamSynchronize(st), "sync commit");

    // Verify critical insight: per-layer k-means cluster IDs [0..255] are NOT aligned between layer 0 and layer 1!
    std::vector<int32_t> h_pc0(static_cast<size_t>(kPages) * kNKv);
    std::vector<int32_t> h_pc1(static_cast<size_t>(kPages) * kNKv);
    std::vector<int32_t> h_cc1(static_cast<size_t>(kNKv) * kNumClusters);
    ck(cudaMemcpy(h_pc0.data(), leader.d_page_cluster, h_pc0.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "pc0");
    ck(cudaMemcpy(h_pc1.data(), follower.d_page_cluster, h_pc1.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "pc1");
    ck(cudaMemcpy(h_cc1.data(), follower.d_cluster_counts, h_cc1.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "cc1");

    int diff_clusters = 0;
    const int total_comm_pairs = kCommittedPages * kNKv;
    for (int p = 0; p < kCommittedPages; ++p) {
        for (int hk = 0; hk < kNKv; ++hk) {
            if (h_pc0[p * kNKv + hk] != h_pc1[p * kNKv + hk]) ++diff_clusters;
        }
    }
    const float diff_pct = 100.0f * static_cast<float>(diff_clusters) / static_cast<float>(total_comm_pairs);
    require_true(diff_pct > 95.0f, "per-layer cluster IDs must be independently seeded (>95% mismatch)");

    // Allocate routing & attention workspaces.
    const size_t fhk_cnt = static_cast<size_t>(kNFine) * kNKv;
    float *d_q0 = nullptr, *d_q1 = nullptr, *d_q_idx = nullptr;
    uint8_t* d_beam_mask = nullptr;
    int32_t *d_leader_ref_fi = nullptr, *d_foll_ref_fi = nullptr, *d_ind_ref_fi = nullptr;
    int32_t *d_clsa_pages = nullptr, *d_clsa_n = nullptr;
    int32_t *d_horizon = nullptr, *d_n_sel = nullptr, *d_sel_pages = nullptr;
    int32_t *d_ind_horizon = nullptr, *d_ind_n_sel = nullptr, *d_ind_sel_pages = nullptr;
    uint32_t *d_sel_cc = nullptr, *d_ind_sel_cc = nullptr;
    int32_t* d_cand_pids = nullptr;
    float *d_cand_m = nullptr, *d_cand_l = nullptr;
    float *d_out_l0 = nullptr, *d_ml_l0 = nullptr;
    float *d_out_clsa = nullptr, *d_ml_clsa = nullptr;
    float *d_out_ind = nullptr, *d_ml_ind = nullptr;
    float* d_out_dense = nullptr;

    ck(cudaMalloc(&d_q0, h_q0.size() * sizeof(float)), "q0");
    ck(cudaMalloc(&d_q1, h_q1.size() * sizeof(float)), "q1");
    ck(cudaMemcpyAsync(d_q0, h_q0.data(), h_q0.size() * sizeof(float), cudaMemcpyHostToDevice, st), "cp q0");
    ck(cudaMemcpyAsync(d_q1, h_q1.data(), h_q1.size() * sizeof(float), cudaMemcpyHostToDevice, st), "cp q1");

    ck(cudaMalloc(&d_q_idx, static_cast<size_t>(kNFine) * kNHead * kDIdx * sizeof(float)), "q_idx");
    ck(cudaMalloc(&d_beam_mask, fhk_cnt * kNumClusters * sizeof(uint8_t)), "bmask");
    ck(cudaMalloc(&d_leader_ref_fi, fhk_cnt * sizeof(int32_t)), "lref");
    ck(cudaMalloc(&d_foll_ref_fi, fhk_cnt * sizeof(int32_t)), "fref");
    ck(cudaMalloc(&d_ind_ref_fi, fhk_cnt * sizeof(int32_t)), "iref");
    ck(cudaMalloc(&d_clsa_pages, fhk_cnt * kMaxTopKPages * sizeof(int32_t)), "cpages");
    ck(cudaMalloc(&d_clsa_n, fhk_cnt * sizeof(int32_t)), "cn");
    ck(cudaMalloc(&d_horizon, fhk_cnt * sizeof(int32_t)), "hor");
    ck(cudaMalloc(&d_n_sel, fhk_cnt * sizeof(int32_t)), "nsel");
    ck(cudaMalloc(&d_sel_pages, fhk_cnt * kMaxTopKPages * sizeof(int32_t)), "spages");
    ck(cudaMalloc(&d_sel_cc, fhk_cnt * kNumClusters * sizeof(uint32_t)), "scc");
    ck(cudaMalloc(&d_ind_horizon, fhk_cnt * sizeof(int32_t)), "ihor");
    ck(cudaMalloc(&d_ind_n_sel, fhk_cnt * sizeof(int32_t)), "insel");
    ck(cudaMalloc(&d_ind_sel_pages, fhk_cnt * kMaxTopKPages * sizeof(int32_t)), "ispages");
    ck(cudaMalloc(&d_ind_sel_cc, fhk_cnt * kNumClusters * sizeof(uint32_t)), "iscc");
    ck(cudaMalloc(&d_cand_pids, fhk_cnt * kPages * sizeof(int32_t)), "cpids");
    ck(cudaMalloc(&d_cand_m, fhk_cnt * kPages * sizeof(float)), "cm");
    ck(cudaMalloc(&d_cand_l, fhk_cnt * kPages * sizeof(float)), "cl");

    const size_t out_elems = static_cast<size_t>(kNQueries) * kNHead * kDim;
    const size_t ml_elems = 2 * static_cast<size_t>(kNQueries) * kNHead;
    ck(cudaMalloc(&d_out_l0, out_elems * sizeof(float)), "ol0");
    ck(cudaMalloc(&d_ml_l0, ml_elems * sizeof(float)), "ml0");
    ck(cudaMalloc(&d_out_clsa, out_elems * sizeof(float)), "oclsa");
    ck(cudaMalloc(&d_ml_clsa, ml_elems * sizeof(float)), "mlclsa");
    ck(cudaMalloc(&d_out_ind, out_elems * sizeof(float)), "oind");
    ck(cudaMalloc(&d_ml_ind, ml_elems * sizeof(float)), "mlind");
    ck(cudaMalloc(&d_out_dense, out_elems * sizeof(float)), "odense");

    // Deliberately POISON d_clsa_n and d_clsa_pages before running Leader so if Follower ever reads
    // an unpopulated slot fi=1 (when Leader merges fi=1 -> base_fi=0), it would get garbage/zero recall!
    std::vector<int32_t> poison_n(fhk_cnt, 0);
    std::vector<int32_t> poison_pages(fhk_cnt * kMaxTopKPages, -9999);
    ck(cudaMemcpyAsync(d_clsa_n, poison_n.data(), poison_n.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st), "pn");
    ck(cudaMemcpyAsync(d_clsa_pages, poison_pages.data(), poison_pages.size() * sizeof(int32_t),
                       cudaMemcpyHostToDevice, st), "pp");

    const int64_t span_pos0 = kTokens - kNQueries;  // queries sit at [16320 .. 16383]
    const int dyn_beam = compute_dyn_beam_host(kCommittedPages, kTopK);

    // 1. Run Leader (Layer 0) + emit CLSA shortlist.
    test_project_queries_kernel<<<dim3(kNFine, kNHead), 256, 0, st>>>(
        d_q0, leader.d_q_proj_t, kNQueries, kNHead, kDim, kDIdx, d_q_idx);
    test_route_beams_kernel<<<dim3(kNFine, kNKv), kNumClusters, 0, st>>>(
        d_q_idx, leader.d_proto_scale, leader.d_box_weight,
        leader.d_cluster_counts, leader.d_cluster_protos, leader.d_cluster_min, leader.d_cluster_max,
        kNHead, kNKv, kDIdx, kCommittedPages, dyn_beam, nullptr, d_beam_mask);
    launch_route_leaves_clsa_leader(
        kNFine, kNKv, st,
        d_q_idx, leader.d_proto_scale, leader.d_box_weight,
        leader.d_page_proto, leader.d_page_bmin, leader.d_page_bmax, leader.d_page_cluster, d_beam_mask,
        span_pos0, kNQueries, kLocalWindow, kTokens, kTokens, kCommittedPages, kPages,
        kNHead, kDIdx, kAnchors, kTopK, false, false, nullptr, nullptr,
        d_cand_pids, d_cand_m, d_cand_l,
        d_leader_ref_fi, d_horizon, d_n_sel, d_sel_pages, d_sel_cc,
        /*emit_clsa_shortlist=*/true, d_clsa_pages, d_clsa_n);
    test_attend_far_c1v_kernel<<<dim3(kNKv * (kGroup / 4), kNQueries, 1), kAttnWarps * kWarp, 0, st>>>(
        d_q0, leader.d_k_q4, leader.d_v_q4,
        leader.d_cluster_counts, leader.d_cluster_k_mean, leader.d_cluster_k_var, leader.d_cluster_v_mean,
        d_leader_ref_fi, d_horizon, d_sel_pages, d_n_sel, d_sel_cc,
        span_pos0, kNQueries, kLocalWindow, kTokens, kTokens, kCommittedPages,
        kNHead, kNKv, kDim, kDim, 4, 4, kAnchors, scale, nullptr, nullptr, d_out_l0, d_ml_l0);

    // 2. Run Follower (Layer 1) via dedicated CLSA Follower Kernel (0 beam launches, LDS shortlist re-scoring!).
    test_project_queries_kernel<<<dim3(kNFine, kNHead), 256, 0, st>>>(
        d_q1, follower.d_q_proj_t, kNQueries, kNHead, kDim, kDIdx, d_q_idx);
    launch_route_leaves_clsa_follower(
        kNFine, kNKv, st,
        d_q_idx, follower.d_proto_scale, follower.d_box_weight,
        follower.d_page_proto, follower.d_page_bmin, follower.d_page_bmax, follower.d_page_cluster,
        d_leader_ref_fi, d_clsa_pages, d_clsa_n,
        span_pos0, kNQueries, kLocalWindow, kTokens, kTokens, kCommittedPages, kPages,
        kNHead, kDIdx, kAnchors, kTopK, false, false, nullptr, nullptr,
        d_cand_pids, d_cand_m, d_cand_l,
        d_foll_ref_fi, d_horizon, d_n_sel, d_sel_pages, d_sel_cc);
    test_attend_far_c1v_kernel<<<dim3(kNKv * (kGroup / 4), kNQueries, 1), kAttnWarps * kWarp, 0, st>>>(
        d_q1, follower.d_k_q4, follower.d_v_q4,
        follower.d_cluster_counts, follower.d_cluster_k_mean, follower.d_cluster_k_var, follower.d_cluster_v_mean,
        d_foll_ref_fi, d_horizon, d_sel_pages, d_n_sel, d_sel_cc,
        span_pos0, kNQueries, kLocalWindow, kTokens, kTokens, kCommittedPages,
        kNHead, kNKv, kDim, kDim, 4, 4, kAnchors, scale, nullptr, nullptr, d_out_clsa, d_ml_clsa);

    // 3. Run Independent 2-Level Routing on Layer 1 + Exact Dense Full-History Reference on Layer 1 for comparison.
    test_route_beams_kernel<<<dim3(kNFine, kNKv), kNumClusters, 0, st>>>(
        d_q_idx, follower.d_proto_scale, follower.d_box_weight,
        follower.d_cluster_counts, follower.d_cluster_protos, follower.d_cluster_min, follower.d_cluster_max,
        kNHead, kNKv, kDIdx, kCommittedPages, dyn_beam, nullptr, d_beam_mask);
    launch_route_leaves_clsa_leader(
        kNFine, kNKv, st,
        d_q_idx, follower.d_proto_scale, follower.d_box_weight,
        follower.d_page_proto, follower.d_page_bmin, follower.d_page_bmax, follower.d_page_cluster, d_beam_mask,
        span_pos0, kNQueries, kLocalWindow, kTokens, kTokens, kCommittedPages, kPages,
        kNHead, kDIdx, kAnchors, kTopK, false, false, nullptr, nullptr,
        d_cand_pids, d_cand_m, d_cand_l,
        d_ind_ref_fi, d_ind_horizon, d_ind_n_sel, d_ind_sel_pages, d_ind_sel_cc,
        /*emit_clsa_shortlist=*/false, nullptr, nullptr);
    test_attend_far_c1v_kernel<<<dim3(kNKv * (kGroup / 4), kNQueries, 1), kAttnWarps * kWarp, 0, st>>>(
        d_q1, follower.d_k_q4, follower.d_v_q4,
        follower.d_cluster_counts, follower.d_cluster_k_mean, follower.d_cluster_k_var, follower.d_cluster_v_mean,
        d_ind_ref_fi, d_ind_horizon, d_ind_sel_pages, d_ind_n_sel, d_ind_sel_cc,
        span_pos0, kNQueries, kLocalWindow, kTokens, kTokens, kCommittedPages,
        kNHead, kNKv, kDim, kDim, 4, 4, kAnchors, scale, nullptr, nullptr, d_out_ind, d_ml_ind);
    exact_dense_far_ref_kernel<<<dim3(kNHead, kNQueries, 1), kAttnWarps * kWarp, 0, st>>>(
        d_q1, follower.d_k_q4, follower.d_v_q4,
        span_pos0, kLocalWindow, kTokens, kNHead, kNKv, kDim, kDim, 4, 4, scale, d_out_dense);

    ck(cudaStreamSynchronize(st), "sync eager");

    // Copy results back to host for rigorous verification.
    std::vector<int32_t> h_lref(fhk_cnt), h_fref(fhk_cnt), h_clsa_n(fhk_cnt), h_hor(fhk_cnt), h_nsel(fhk_cnt);
    std::vector<int32_t> h_clsa_pages(fhk_cnt * kMaxTopKPages), h_sel_pages(fhk_cnt * kMaxTopKPages);
    std::vector<uint32_t> h_sel_cc(fhk_cnt * kNumClusters);
    std::vector<float> h_out_clsa(out_elems), h_ml_clsa(ml_elems);
    std::vector<float> h_out_ind(out_elems), h_out_dense(out_elems);

    ck(cudaMemcpy(h_lref.data(), d_leader_ref_fi, h_lref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "lref");
    ck(cudaMemcpy(h_fref.data(), d_foll_ref_fi, h_fref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "fref");
    ck(cudaMemcpy(h_clsa_n.data(), d_clsa_n, h_clsa_n.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "cn");
    ck(cudaMemcpy(h_clsa_pages.data(), d_clsa_pages, h_clsa_pages.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "cp");
    ck(cudaMemcpy(h_hor.data(), d_horizon, h_hor.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "hor");
    ck(cudaMemcpy(h_nsel.data(), d_n_sel, h_nsel.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "nsel");
    ck(cudaMemcpy(h_sel_pages.data(), d_sel_pages, h_sel_pages.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "sp");
    ck(cudaMemcpy(h_sel_cc.data(), d_sel_cc, h_sel_cc.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost), "scc");
    ck(cudaMemcpy(h_out_clsa.data(), d_out_clsa, h_out_clsa.size() * sizeof(float), cudaMemcpyDeviceToHost), "oc");
    ck(cudaMemcpy(h_ml_clsa.data(), d_ml_clsa, h_ml_clsa.size() * sizeof(float), cudaMemcpyDeviceToHost), "mc");
    ck(cudaMemcpy(h_out_ind.data(), d_out_ind, h_out_ind.size() * sizeof(float), cudaMemcpyDeviceToHost), "oi");
    ck(cudaMemcpy(h_out_dense.data(), d_out_dense, h_out_dense.size() * sizeof(float), cudaMemcpyDeviceToHost), "od");

    // 2a. Verify adaptive g=64->16 split mismatch handling:
    //   fi=0: lref=0, fref=0
    //   fi=1: Leader MERGED (lref=0, leaving clsa_n[1,hk] poisoned at 0!), while Follower SPLIT (fref=1)!
    //   fi=2: Leader SPLIT (lref=2) and Follower SPLIT (fref=2)
    //   fi=3: Leader MERGED (lref=0) and Follower MERGED (fref=0)
    for (int hk = 0; hk < kNKv; ++hk) {
        require_true(h_lref[0 * kNKv + hk] == 0 && h_fref[0 * kNKv + hk] == 0, "fi=0 base_fi ref");
        require_true(h_lref[1 * kNKv + hk] == 0 && h_fref[1 * kNKv + hk] == 1,
                     "fi=1 Leader merged (lref=0) while Follower split (fref=1)!");
        require_true(h_clsa_n[1 * kNKv + hk] == 0, "fi=1 shortlist slot stayed unpopulated (poisoned=0)");
        require_true(h_lref[2 * kNKv + hk] == 2 && h_fref[2 * kNKv + hk] == 2, "fi=2 both split");
        require_true(h_lref[3 * kNKv + hk] == 0 && h_fref[3 * kNKv + hk] == 0, "fi=3 both merged");
    }

    // 2b. Verify strict ascending page-ID order & exact Barnes-Hut C1v cluster-count conservation on Follower!
    for (int fi = 0; fi < kNFine; ++fi) {
        for (int hk = 0; hk < kNKv; ++hk) {
            const size_t fhk = static_cast<size_t>(fi) * kNKv + hk;
            if (h_lref[fhk] == fi) {
                const int cn = h_clsa_n[fhk];
                require_true(cn >= kTopK && cn <= kMaxTopKPages,
                             "leader shortlist emits min(4x*top_k, nc) in [top_k, 256] pages");
                const int32_t* cp = h_clsa_pages.data() + fhk * kMaxTopKPages;
                for (int i = 1; i < cn; ++i) {
                    require_true(cp[i] > cp[i - 1], "clsa_pages strictly ascending");
                }
            }

            if (h_fref[fhk] != fi) continue;  // merged into base_fi
            const int n_sel = h_nsel[fhk];
            const int hor_p = h_hor[fhk];
            require_true(n_sel == kTopK, "follower selected exact top_k_pages");
            const int32_t* sp = h_sel_pages.data() + fhk * kMaxTopKPages;

            std::vector<uint32_t> expected_cc(kNumClusters, 0);
            const int comm_anc = std::min(std::min(kAnchors, hor_p), kCommittedPages);
            for (int p = 0; p < comm_anc; ++p) {
                const int c = h_pc1[p * kNKv + hk];
                require_true(c >= 0 && c < kNumClusters, "valid follower anchor cluster");
                expected_cc[static_cast<size_t>(c)]++;
            }

            int comm_sel = 0;
            for (int i = 0; i < n_sel; ++i) {
                require_true(sp[i] >= kAnchors && sp[i] < hor_p, "selected page in [anc_p, full_pages)");
                if (i > 0) require_true(sp[i] > sp[i - 1], "follower sel_pages strictly ascending");
                if (sp[i] < kCommittedPages) {
                    ++comm_sel;
                    const int c = h_pc1[sp[i] * kNKv + hk];
                    require_true(c >= 0 && c < kNumClusters, "valid follower selected cluster");
                    expected_cc[static_cast<size_t>(c)]++;
                }
            }

            const uint32_t* got_cc = h_sel_cc.data() + fhk * kNumClusters;
            uint32_t sum_cc = 0;
            for (int c = 0; c < kNumClusters; ++c) {
                sum_cc += got_cc[c];
                require_true(got_cc[c] == expected_cc[static_cast<size_t>(c)],
                             "per-cluster sel_cc matches follower's OWN page_cluster histogram 100%");
                require_true(static_cast<int32_t>(got_cc[c]) <= h_cc1[hk * kNumClusters + c],
                             "sel_cc never exceeds follower cluster_counts");
            }
            require_true(static_cast<int>(sum_cc) == comm_anc + comm_sel,
                         "C1v exact mass conservation: sum_c sel_cc[c] == committed_anchors + committed_selected");
        }
    }

    // 2c. Verify Multi-Needle Page Recall >= 99% across all planted needles (including fi=1 split mismatch & tail!).
    int needle_hits = 0;
    int needle_total = 0;
    auto check_needle_in_fi = [&](int fi, int hk, int ni) {
        const int ref_fi = h_fref[static_cast<size_t>(fi) * kNKv + hk];
        const size_t rfhk = static_cast<size_t>(ref_fi) * kNKv + hk;
        const int n_sel = h_nsel[rfhk];
        const int32_t* sp = h_sel_pages.data() + rfhk * kMaxTopKPages;
        const int target_p = needle_pages[hk][ni];
        ++needle_total;
        if (std::binary_search(sp, sp + n_sel, target_p)) ++needle_hits;
    };

    for (int hk = 0; hk < kNKv; ++hk) {
        // fi=0 (and merged fi=3) queried needles {0, 2} on Follower
        check_needle_in_fi(0, hk, 0);
        check_needle_in_fi(0, hk, 2);
        check_needle_in_fi(3, hk, 0);
        check_needle_in_fi(3, hk, 2);
        // fi=1 (Leader merged -> base_fi=0, Follower split -> fi=1!) queried needles {1, 3} on Follower
        check_needle_in_fi(1, hk, 1);
        check_needle_in_fi(1, hk, 3);
        // fi=2 (both split) queried all 4 needles {4, 5, 6, 7} on Follower
        check_needle_in_fi(2, hk, 4);
        check_needle_in_fi(2, hk, 5);
        check_needle_in_fi(2, hk, 6);
        check_needle_in_fi(2, hk, 7);
    }
    const float recall_pct = 100.0f * static_cast<float>(needle_hits) / static_cast<float>(needle_total);

    double sum_cos_dense = 0.0, min_cos_dense = 1.0;
    double sum_cos_ind = 0.0, min_cos_ind = 1.0;
    const int total_q_heads = kNQueries * kNHead;
    for (int row = 0; row < total_q_heads; ++row) {
        const float cd = cosine_sim(h_out_clsa.data() + static_cast<size_t>(row) * kDim,
                                    h_out_dense.data() + static_cast<size_t>(row) * kDim, kDim);
        const float ci = cosine_sim(h_out_clsa.data() + static_cast<size_t>(row) * kDim,
                                    h_out_ind.data() + static_cast<size_t>(row) * kDim, kDim);
        sum_cos_dense += cd;
        min_cos_dense = std::min<double>(min_cos_dense, cd);
        sum_cos_ind += ci;
        min_cos_ind = std::min<double>(min_cos_ind, ci);
    }
    const double mean_cos_dense = sum_cos_dense / total_q_heads;
    const double mean_cos_ind = sum_cos_ind / total_q_heads;

    std::printf(
        "[PASS] Test 2a-c (16,384 tok = 1,024 pages, cluster-ID mismatch=%.1f%%): "
        "needle recall = %d/%d (%.2f%%), cos_vs_exact_dense = %.5f (min %.5f), cos_vs_indep = %.5f (min %.5f)\n",
        diff_pct, needle_hits, needle_total, recall_pct,
        mean_cos_dense, min_cos_dense, mean_cos_ind, min_cos_ind);

    require_true(recall_pct >= 99.0f, "CLSA multi-needle recall at 16,384 tokens must be >= 99%");
    require_true(mean_cos_dense >= 0.99 && min_cos_dense >= 0.97, "CLSA output cosine vs exact dense must be >= 0.99");
    require_true(mean_cos_ind >= 0.995, "CLSA output cosine vs independent 2-level routing must be >= 0.995");

    // 2d. 0-ULP Bit-Exact CUDA/HIP Graph Capture vs Eager Execution (with device d_at & d_step_params!).
    long long* d_at = nullptr;
    ClsaStepParams* d_step_params = nullptr;
    ck(cudaMalloc(&d_at, 2 * static_cast<size_t>(kNQueries) * sizeof(long long)), "d_at");
    ck(cudaMalloc(&d_step_params, sizeof(ClsaStepParams)), "d_step_params");

    std::vector<long long> h_at(2 * static_cast<size_t>(kNQueries), 0);
    for (int qi = 0; qi < kNQueries; ++qi) {
        h_at[2 * static_cast<size_t>(qi)] = span_pos0 + qi;
        h_at[2 * static_cast<size_t>(qi) + 1] = 0;
    }
    ClsaStepParams h_sp{kCommittedPages, kAnchors, dyn_beam, kTopK};
    ck(cudaMemcpyAsync(d_at, h_at.data(), h_at.size() * sizeof(long long), cudaMemcpyHostToDevice, st), "cp at");
    ck(cudaMemcpyAsync(d_step_params, &h_sp, sizeof(h_sp), cudaMemcpyHostToDevice, st), "cp sp");

    auto run_clsa_pair_pipeline = [&](int n_q) {
        const int nf = (n_q + kFineGran - 1) / kFineGran;
        test_project_queries_kernel<<<dim3(nf, kNHead), 256, 0, st>>>(
            d_q0, leader.d_q_proj_t, n_q, kNHead, kDim, kDIdx, d_q_idx);
        test_route_beams_kernel<<<dim3(nf, kNKv), kNumClusters, 0, st>>>(
            d_q_idx, leader.d_proto_scale, leader.d_box_weight,
            leader.d_cluster_counts, leader.d_cluster_protos, leader.d_cluster_min, leader.d_cluster_max,
            kNHead, kNKv, kDIdx, 0, 0, d_step_params, d_beam_mask);
        launch_route_leaves_clsa_leader(
            nf, kNKv, st,
            d_q_idx, leader.d_proto_scale, leader.d_box_weight,
            leader.d_page_proto, leader.d_page_bmin, leader.d_page_bmax, leader.d_page_cluster, d_beam_mask,
            0, n_q, kLocalWindow, 0, kTokens, 0, kPages,
            kNHead, kDIdx, 0, 0, false, false, d_at, d_step_params,
            d_cand_pids, d_cand_m, d_cand_l,
            d_leader_ref_fi, d_horizon, d_n_sel, d_sel_pages, d_sel_cc,
            /*emit_clsa_shortlist=*/true, d_clsa_pages, d_clsa_n);
        test_attend_far_c1v_kernel<<<dim3(kNKv * (kGroup / 4), n_q, 1), kAttnWarps * kWarp, 0, st>>>(
            d_q0, leader.d_k_q4, leader.d_v_q4,
            leader.d_cluster_counts, leader.d_cluster_k_mean, leader.d_cluster_k_var, leader.d_cluster_v_mean,
            d_leader_ref_fi, d_horizon, d_sel_pages, d_n_sel, d_sel_cc,
            0, n_q, kLocalWindow, 0, kTokens, 0,
            kNHead, kNKv, kDim, kDim, 4, 4, 0, scale, d_at, d_step_params, d_out_l0, d_ml_l0);

        test_project_queries_kernel<<<dim3(nf, kNHead), 256, 0, st>>>(
            d_q1, follower.d_q_proj_t, n_q, kNHead, kDim, kDIdx, d_q_idx);
        launch_route_leaves_clsa_follower(
            nf, kNKv, st,
            d_q_idx, follower.d_proto_scale, follower.d_box_weight,
            follower.d_page_proto, follower.d_page_bmin, follower.d_page_bmax, follower.d_page_cluster,
            d_leader_ref_fi, d_clsa_pages, d_clsa_n,
            0, n_q, kLocalWindow, 0, kTokens, 0, kPages,
            kNHead, kDIdx, 0, 0, false, false, d_at, d_step_params,
            d_cand_pids, d_cand_m, d_cand_l,
            d_foll_ref_fi, d_horizon, d_n_sel, d_sel_pages, d_sel_cc);
        test_attend_far_c1v_kernel<<<dim3(kNKv * (kGroup / 4), n_q, 1), kAttnWarps * kWarp, 0, st>>>(
            d_q1, follower.d_k_q4, follower.d_v_q4,
            follower.d_cluster_counts, follower.d_cluster_k_mean, follower.d_cluster_k_var, follower.d_cluster_v_mean,
            d_foll_ref_fi, d_horizon, d_sel_pages, d_n_sel, d_sel_cc,
            0, n_q, kLocalWindow, 0, kTokens, 0,
            kNHead, kNKv, kDim, kDim, 4, 4, 0, scale, d_at, d_step_params, d_out_clsa, d_ml_clsa);
    };

    for (int n_q : {1, kNQueries}) {
        const int nf = (n_q + kFineGran - 1) / kFineGran;
        const size_t cur_fhk = static_cast<size_t>(nf) * kNKv;
        const size_t cur_out = static_cast<size_t>(n_q) * kNHead * kDim;
        const size_t cur_ml = 2 * static_cast<size_t>(n_q) * kNHead;

        // Eager run with d_at + d_step_params.
        run_clsa_pair_pipeline(n_q);
        ck(cudaStreamSynchronize(st), "sync eager d_at");

        std::vector<int32_t> e_fref(cur_fhk), e_nsel(cur_fhk), e_sp(cur_fhk * kMaxTopKPages);
        std::vector<uint32_t> e_scc(cur_fhk * kNumClusters);
        std::vector<float> e_out0(cur_out), e_ml0(cur_ml), e_out1(cur_out), e_ml1(cur_ml);
        ck(cudaMemcpy(e_fref.data(), d_foll_ref_fi, cur_fhk * 4, cudaMemcpyDeviceToHost), "efref");
        ck(cudaMemcpy(e_nsel.data(), d_n_sel, cur_fhk * 4, cudaMemcpyDeviceToHost), "ensel");
        ck(cudaMemcpy(e_sp.data(), d_sel_pages, e_sp.size() * 4, cudaMemcpyDeviceToHost), "esp");
        ck(cudaMemcpy(e_scc.data(), d_sel_cc, e_scc.size() * 4, cudaMemcpyDeviceToHost), "escc");
        ck(cudaMemcpy(e_out0.data(), d_out_l0, cur_out * 4, cudaMemcpyDeviceToHost), "eout0");
        ck(cudaMemcpy(e_ml0.data(), d_ml_l0, cur_ml * 4, cudaMemcpyDeviceToHost), "eml0");
        ck(cudaMemcpy(e_out1.data(), d_out_clsa, cur_out * 4, cudaMemcpyDeviceToHost), "eout1");
        ck(cudaMemcpy(e_ml1.data(), d_ml_clsa, cur_ml * 4, cudaMemcpyDeviceToHost), "eml1");

        // Capture HIP / CUDA Graph!
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin_capture");
        run_clsa_pair_pipeline(n_q);
        ck(cudaStreamEndCapture(st, &graph), "end_capture");
        ck(cudaGraphInstantiateWithFlags(&exec, graph, 0), "graph_instantiate");
        ck(cudaGraphDestroy(graph), "graph_destroy");

        // Wipe/poison all output & intermediate shortlist buffers before replaying captured graph!
        ck(cudaMemsetAsync(d_clsa_n, 0, fhk_cnt * 4, st), "wipe cn");
        ck(cudaMemsetAsync(d_clsa_pages, 0xFF, fhk_cnt * kMaxTopKPages * 4, st), "wipe cp");
        ck(cudaMemsetAsync(d_foll_ref_fi, 0x7F, fhk_cnt * 4, st), "wipe fref");
        ck(cudaMemsetAsync(d_n_sel, 0, fhk_cnt * 4, st), "wipe nsel");
        ck(cudaMemsetAsync(d_sel_pages, 0xFF, fhk_cnt * kMaxTopKPages * 4, st), "wipe sp");
        ck(cudaMemsetAsync(d_sel_cc, 0, fhk_cnt * kNumClusters * 4, st), "wipe scc");
        ck(cudaMemsetAsync(d_out_l0, 0, out_elems * 4, st), "wipe o0");
        ck(cudaMemsetAsync(d_ml_l0, 0, ml_elems * 4, st), "wipe m0");
        ck(cudaMemsetAsync(d_out_clsa, 0, out_elems * 4, st), "wipe o1");
        ck(cudaMemsetAsync(d_ml_clsa, 0, ml_elems * 4, st), "wipe m1");

        ck(cudaGraphLaunch(exec, st), "graph_launch");
        ck(cudaStreamSynchronize(st), "graph_sync");
        ck(cudaGraphExecDestroy(exec), "graph_exec_destroy");

        std::vector<int32_t> g_fref(cur_fhk), g_nsel(cur_fhk), g_sp(cur_fhk * kMaxTopKPages);
        std::vector<uint32_t> g_scc(cur_fhk * kNumClusters);
        std::vector<float> g_out0(cur_out), g_ml0(cur_ml), g_out1(cur_out), g_ml1(cur_ml);
        ck(cudaMemcpy(g_fref.data(), d_foll_ref_fi, cur_fhk * 4, cudaMemcpyDeviceToHost), "gfref");
        ck(cudaMemcpy(g_nsel.data(), d_n_sel, cur_fhk * 4, cudaMemcpyDeviceToHost), "gnsel");
        ck(cudaMemcpy(g_sp.data(), d_sel_pages, g_sp.size() * 4, cudaMemcpyDeviceToHost), "gsp");
        ck(cudaMemcpy(g_scc.data(), d_sel_cc, g_scc.size() * 4, cudaMemcpyDeviceToHost), "gscc");
        ck(cudaMemcpy(g_out0.data(), d_out_l0, cur_out * 4, cudaMemcpyDeviceToHost), "gout0");
        ck(cudaMemcpy(g_ml0.data(), d_ml_l0, cur_ml * 4, cudaMemcpyDeviceToHost), "gml0");
        ck(cudaMemcpy(g_out1.data(), d_out_clsa, cur_out * 4, cudaMemcpyDeviceToHost), "gout1");
        ck(cudaMemcpy(g_ml1.data(), d_ml_clsa, cur_ml * 4, cudaMemcpyDeviceToHost), "gml1");

        require_true(g_fref == e_fref, "0-ULP graph vs eager: follower route_ref_fi bit-exact");
        require_true(g_nsel == e_nsel, "0-ULP graph vs eager: follower n_sel bit-exact");
        for (size_t blk = 0; blk < cur_fhk; ++blk) {
            if (e_fref[blk] != static_cast<int32_t>(blk / kNKv)) continue;
            const int ns = e_nsel[blk];
            require_true(std::memcmp(g_sp.data() + blk * kMaxTopKPages,
                                     e_sp.data() + blk * kMaxTopKPages,
                                     static_cast<size_t>(ns) * sizeof(int32_t)) == 0,
                         "0-ULP graph vs eager: follower sel_pages bit-exact");
            require_true(std::memcmp(g_scc.data() + blk * kNumClusters,
                                     e_scc.data() + blk * kNumClusters,
                                     kNumClusters * sizeof(uint32_t)) == 0,
                         "0-ULP graph vs eager: follower sel_cluster_counts bit-exact");
        }
        require_true(std::memcmp(g_out0.data(), e_out0.data(), cur_out * sizeof(float)) == 0,
                     "0-ULP graph vs eager: leader far_out bit-exact");
        require_true(std::memcmp(g_ml0.data(), e_ml0.data(), cur_ml * sizeof(float)) == 0,
                     "0-ULP graph vs eager: leader far_ml bit-exact");
        require_true(std::memcmp(g_out1.data(), e_out1.data(), cur_out * sizeof(float)) == 0,
                     "0-ULP graph vs eager: follower far_out bit-exact");
        require_true(std::memcmp(g_ml1.data(), e_ml1.data(), cur_ml * sizeof(float)) == 0,
                     "0-ULP graph vs eager: follower far_ml bit-exact");
    }

    std::printf("[PASS] Test 2d: 0-ULP Bit-Exact HIP/CUDA Graph Capture vs Eager Execution (n_q=1 & n_q=64)\n");

    ck(cudaFree(d_at), "free"); ck(cudaFree(d_step_params), "free");
    ck(cudaFree(d_q0), "free"); ck(cudaFree(d_q1), "free"); ck(cudaFree(d_q_idx), "free");
    ck(cudaFree(d_beam_mask), "free"); ck(cudaFree(d_leader_ref_fi), "free");
    ck(cudaFree(d_foll_ref_fi), "free"); ck(cudaFree(d_ind_ref_fi), "free");
    ck(cudaFree(d_clsa_pages), "free"); ck(cudaFree(d_clsa_n), "free");
    ck(cudaFree(d_horizon), "free"); ck(cudaFree(d_n_sel), "free");
    ck(cudaFree(d_sel_pages), "free"); ck(cudaFree(d_sel_cc), "free");
    ck(cudaFree(d_ind_horizon), "free"); ck(cudaFree(d_ind_n_sel), "free");
    ck(cudaFree(d_ind_sel_pages), "free"); ck(cudaFree(d_ind_sel_cc), "free");
    ck(cudaFree(d_cand_pids), "free"); ck(cudaFree(d_cand_m), "free"); ck(cudaFree(d_cand_l), "free");
    ck(cudaFree(d_out_l0), "free"); ck(cudaFree(d_ml_l0), "free");
    ck(cudaFree(d_out_clsa), "free"); ck(cudaFree(d_ml_clsa), "free");
    ck(cudaFree(d_out_ind), "free"); ck(cudaFree(d_ml_ind), "free"); ck(cudaFree(d_out_dense), "free");
}

// Stock independent Level-1 adaptive leaf router matching subquad_gpu.cu baseline (atomicAdd candidate scan +
// 2-pass HBM page scoring + global sel_cc atomics) for apple-to-apple 8-layer routing latency comparison.
__global__ void stock_route_leaves_adaptive_kernel(
    const float* __restrict__ d_q_idx,
    const float* __restrict__ proto_scale,
    const float* __restrict__ box_weight,
    const float* __restrict__ page_proto,
    const float* __restrict__ page_bmin,
    const float* __restrict__ page_bmax,
    const int32_t* __restrict__ page_cluster,
    const uint8_t* __restrict__ beam_mask_all,
    int64_t span_pos0,
    int n_queries_span,
    int local_window,
    int gpu_len,
    int committed_pages,
    int alloc_pages,
    int n_head,
    int n_kv,
    int d_idx,
    int anchor_pages,
    int top_k_pages,
    int32_t* __restrict__ cand_pids_scratch,
    float* __restrict__ cand_agg_max_scratch,
    float* __restrict__ cand_agg_sum_scratch,
    int32_t* __restrict__ out_route_ref_fi,
    int32_t* __restrict__ out_routed_horizon_pages,
    int32_t* __restrict__ out_n_sel,
    int32_t* __restrict__ out_sel_pages,
    uint32_t* __restrict__ out_sel_cluster_counts
) {
    constexpr int kGqaRouteTile = 16;
    __shared__ float s_bw[kMaxDIdx];
    __shared__ float s_ps[kGqaRouteTile];
    __shared__ float s_qidx[kGqaRouteTile][kMaxDIdx];
    __shared__ float s_wm[8][kGqaRouteTile];
    __shared__ float s_wl[8][kGqaRouteTile];
    __shared__ float s_lse[kGqaRouteTile];
    __shared__ int s_hist[256];
    __shared__ float s_red_v[8];
    __shared__ int s_ncand;
    __shared__ int s_actual_sel;
    __shared__ uint32_t s_radix_b;
    __shared__ int s_radix_rem;

    const int fi = static_cast<int>(blockIdx.x);
    const int hk = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const size_t fhk = static_cast<size_t>(fi) * n_kv + hk;

    const int base_fi = (fi / 4) * 4;
    if (fi > base_fi && committed_pages >= kBootstrapPages) {
        const uint8_t* bm_base = beam_mask_all + (static_cast<size_t>(base_fi) * n_kv + hk) * kNumClusters;
        const uint8_t* bm_cur = beam_mask_all + fhk * kNumClusters;
        const float hit = block_sum256((bm_base[tid] && bm_cur[tid]) ? 1.0f : 0.0f, s_red_v);
        const float cnt_b = block_sum256(bm_base[tid] ? 1.0f : 0.0f, s_red_v);
        const float cnt_c = block_sum256(bm_cur[tid] ? 1.0f : 0.0f, s_red_v);
        if (hit / fmaxf(1.0f, fmaxf(cnt_b, cnt_c)) >= 0.85f) {
            if (tid == 0) out_route_ref_fi[fhk] = base_fi;
            return;
        }
    }
    if (tid == 0) out_route_ref_fi[fhk] = fi;

    const int qi_rep = min(n_queries_span - 1, fi * kFineGran);
    const int64_t qp_rep = span_pos0 + qi_rep;
    const int fe_rep = (qp_rep + 1 > local_window) ? static_cast<int>(min<int64_t>(qp_rep + 1 - local_window, gpu_len)) : 0;
    const int full_pages = fe_rep / kPageTokens;
    const int anc_p = min(anchor_pages, full_pages);
    const int avail_non_anchor = full_pages - anc_p;

    if (tid == 0) out_routed_horizon_pages[fhk] = full_pages;
    uint32_t* sel_cc = out_sel_cluster_counts + fhk * kNumClusters;
    sel_cc[tid] = 0;
    __syncthreads();

    const int comm_anc = min(anc_p, committed_pages);
    for (int p = tid; p < comm_anc; p += 256) {
        const int c = page_cluster[p * n_kv + hk];
        if (c >= 0 && c < kNumClusters) atomicAdd(&sel_cc[c], 1u);
    }
    __syncthreads();

    int32_t* sel_pages = out_sel_pages + fhk * kMaxTopKPages;
    int32_t* cands = cand_pids_scratch + fhk * static_cast<size_t>(alloc_pages);
    float* agg_m_arr = cand_agg_max_scratch + fhk * static_cast<size_t>(alloc_pages);
    float* agg_l_arr = cand_agg_sum_scratch + fhk * static_cast<size_t>(alloc_pages);
    const uint8_t* bmask = beam_mask_all + fhk * kNumClusters;

    if (tid == 0) s_ncand = 0;
    __syncthreads();

    if (committed_pages >= kBootstrapPages) {
        const int comm_end = min(committed_pages, full_pages);
        for (int p = anc_p + tid; p < comm_end; p += 256) {
            const int c = page_cluster[p * n_kv + hk];
            if (c >= 0 && c < kNumClusters && bmask[c]) {
                const int slot = atomicAdd(&s_ncand, 1);
                cands[slot] = p;
            }
        }
        const int tail_start = max(anc_p, committed_pages);
        for (int p = tail_start + tid; p < full_pages; p += 256) {
            const int slot = atomicAdd(&s_ncand, 1);
            cands[slot] = p;
        }
        __syncthreads();
    }
    if (committed_pages < kBootstrapPages || s_ncand < top_k_pages) {
        for (int i = tid; i < avail_non_anchor; i += 256) cands[i] = anc_p + i;
        if (tid == 0) s_ncand = avail_non_anchor;
        __syncthreads();
    }

    const int nc = s_ncand;
    sq_clsa_score_candidates_gqa256<kMaxDIdx>(
        d_q_idx, proto_scale, box_weight, page_proto, page_bmin, page_bmax,
        cands, nc, fi, hk, n_head, n_kv, d_idx, tid, warp_id, lane,
        s_bw, s_ps, s_qidx, s_wm, s_wl, s_lse, agg_m_arr, agg_l_arr, nullptr);

    if (tid == 0) s_actual_sel = 0;
    __syncthreads();

    const int eff_k = min(min(top_k_pages, nc), kMaxTopKPages);
    const uint32_t neg_inf_ord = sq_clsa_float_to_ord(-INFINITY);
    uint32_t prefix = 0u, mask = 0u;
    int rem_k = eff_k;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        s_hist[tid] = 0;
        __syncthreads();
        for (int ci = tid; ci < nc; ci += 256) {
            const uint32_t ord = sq_clsa_float_to_ord(agg_m_arr[ci]);
            if ((ord & mask) == prefix) atomicAdd(&s_hist[(ord >> shift) & 0xFFu], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0, chosen_b = 0;
            for (int b = 255; b >= 0; --b) {
                const int c = s_hist[b];
                if (acc + c >= rem_k) { chosen_b = b; break; }
                acc += c;
            }
            s_radix_b = static_cast<uint32_t>(chosen_b);
            s_radix_rem = rem_k - acc;
        }
        __syncthreads();
        prefix |= (s_radix_b << shift);
        mask |= (0xFFu << shift);
        rem_k = s_radix_rem;
    }
    for (int ci = tid; ci < nc; ci += 256) {
        const uint32_t ord = sq_clsa_float_to_ord(agg_m_arr[ci]);
        if (ord > prefix && ord > neg_inf_ord) {
            const int slot = atomicAdd(&s_actual_sel, 1);
            if (slot < eff_k) {
                const int pid = cands[ci];
                sel_pages[slot] = pid;
                if (pid < committed_pages) {
                    const int c = page_cluster[pid * n_kv + hk];
                    if (c >= 0 && c < kNumClusters) atomicAdd(&sel_cc[c], 1u);
                }
            }
        }
    }
    __syncthreads();
    if (s_actual_sel < eff_k && prefix > neg_inf_ord) {
        for (int base = 0; base < nc && s_actual_sel < eff_k; base += 256) {
            const int ci = base + tid;
            if (ci < nc && sq_clsa_float_to_ord(agg_m_arr[ci]) == prefix) {
                const int slot = atomicAdd(&s_actual_sel, 1);
                if (slot < eff_k) {
                    const int pid = cands[ci];
                    sel_pages[slot] = pid;
                    if (pid < committed_pages) {
                        const int c = page_cluster[pid * n_kv + hk];
                        if (c >= 0 && c < kNumClusters) atomicAdd(&sel_cc[c], 1u);
                    }
                }
            }
            __syncthreads();
        }
    }
    const int final_n = min(s_actual_sel, eff_k);
    sq_clsa_sort_pages_asc256(sel_pages, final_n, tid, s_hist);
    if (tid == 0) out_n_sel[fhk] = final_n;
}

// Lightweight device metadata initializer for 8-layer routing latency benchmark at 16K and 128K tokens
// (avoids multi-GB host KV synthesis so the benchmark finishes in < 1 second).
__global__ void init_bench_routing_metadata_kernel(
    int layer_idx,
    int n_pages,
    int committed_pages,
    int n_kv,
    int d_idx,
    float* __restrict__ page_proto,
    float* __restrict__ page_bmin,
    float* __restrict__ page_bmax,
    int32_t* __restrict__ page_cluster,
    int32_t* __restrict__ cluster_counts,
    float* __restrict__ cluster_protos,
    float* __restrict__ cluster_min,
    float* __restrict__ cluster_max
) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int hk = static_cast<int>(blockIdx.y);
    if (hk >= n_kv) return;

    if (idx < kNumClusters) {
        int cnt = 0;
        if (idx < committed_pages) {
            cnt = (committed_pages - idx + kNumClusters - 1) / kNumClusters;
        }
        cluster_counts[hk * kNumClusters + idx] = cnt;
        const size_t c_off = (static_cast<size_t>(hk) * kNumClusters + idx) * d_idx;
        for (int i = 0; i < d_idx; ++i) {
            const float s = sinf(static_cast<float>(layer_idx * 97 + hk * 13 + idx * 7 + i) * 0.17f);
            cluster_protos[c_off + i] = s;
            cluster_min[c_off + i] = s - 0.5f;
            cluster_max[c_off + i] = s + 0.5f;
        }
    }

    if (idx < n_pages) {
        const int c = (idx < committed_pages)
                          ? ((idx * 37 + layer_idx * 53 + hk * 19) & (kNumClusters - 1))
                          : -1;
        page_cluster[idx * n_kv + hk] = c;
        const size_t p_off = (static_cast<size_t>(idx) * n_kv + hk) * d_idx;
        for (int i = 0; i < d_idx; ++i) {
            const float v = cosf(static_cast<float>(layer_idx * 31 + hk * 11 + idx * 3 + i) * 0.13f);
            page_proto[p_off + i] = v;
            page_bmin[p_off + i] = v - 0.35f;
            page_bmax[p_off + i] = v + 0.35f;
        }
    }
}

// ============================================================================
// TEST 3: 8-Layer Dense Transformer Routing Latency Microbenchmark
// ============================================================================
void run_8layer_routing_microbench(cudaStream_t st) {
    constexpr int kNumLayers = 8;
    constexpr int kNHead = 32;
    constexpr int kNKv = 8;
    constexpr int kDim = 128;
    constexpr int kDIdx = 64;
    constexpr int kLocalWindow = 256;
    constexpr int kAnchors = 16;

    std::vector<ClsaLayerDesc> descs(kNumLayers);
    for (int l = 0; l < kNumLayers; ++l) descs[static_cast<size_t>(l)] = ClsaLayerDesc{kNHead, kNKv, l, false};
    const ClsaPairPlan plan = build_clsa_pair_plan(descs, ClsaConfig{true, 2, 2});
    require_true(plan.num_pairs == 4, "8 dense layers -> 4 CLSA-2 pairs");
    const ClsaPairPlan plan4 = build_clsa_pair_plan(descs, ClsaConfig{true, 2, 4});
    require_true(plan4.num_pairs == 6, "8 dense layers -> 2 CLSA-4 groups (6 followers)");

    struct BenchCase {
        int n_tokens;
        int top_k_pages;
        int n_queries;
    };
    const BenchCase cases[] = {
        {16384,  64,  1},
        {16384,  64,  64},
        {131072, 182, 1},
        {131072, 182, 64},
    };

    constexpr int kMaxBenchTokens = 131072;
    constexpr int kMaxBenchPages = kMaxBenchTokens / kPageTokens;
    constexpr int kMaxBenchQ = 64;
    constexpr int kMaxBenchFine = kMaxBenchQ / kFineGran;

    struct SlimLayerBuf {
        float* d_q_proj_t = nullptr;
        float* d_proto_scale = nullptr;
        float* d_box_weight = nullptr;
        float* d_page_proto = nullptr;
        float* d_page_bmin = nullptr;
        float* d_page_bmax = nullptr;
        int32_t* d_page_cluster = nullptr;
        int32_t* d_cluster_counts = nullptr;
        float* d_cluster_protos = nullptr;
        float* d_cluster_min = nullptr;
        float* d_cluster_max = nullptr;
    };
    std::vector<SlimLayerBuf> layers(kNumLayers);

    for (int l = 0; l < kNumLayers; ++l) {
        std::vector<float> hk_p, hq_p, h_ps, h_bw;
        build_wht_indexer_host(l, kNHead, kNKv, kDim, kDIdx, hk_p, hq_p, h_ps, h_bw);
        SlimLayerBuf& lb = layers[static_cast<size_t>(l)];
        ck(cudaMalloc(&lb.d_q_proj_t, hq_p.size() * 4), "m");
        ck(cudaMalloc(&lb.d_proto_scale, h_ps.size() * 4), "m");
        ck(cudaMalloc(&lb.d_box_weight, h_bw.size() * 4), "m");
        ck(cudaMemcpyAsync(lb.d_q_proj_t, hq_p.data(), hq_p.size() * 4, cudaMemcpyHostToDevice, st), "c");
        ck(cudaMemcpyAsync(lb.d_proto_scale, h_ps.data(), h_ps.size() * 4, cudaMemcpyHostToDevice, st), "c");
        ck(cudaMemcpyAsync(lb.d_box_weight, h_bw.data(), h_bw.size() * 4, cudaMemcpyHostToDevice, st), "c");

        const size_t pf = static_cast<size_t>(kMaxBenchPages) * kNKv * kDIdx;
        const size_t hc = static_cast<size_t>(kNKv) * kNumClusters;
        ck(cudaMalloc(&lb.d_page_proto, pf * 4), "m");
        ck(cudaMalloc(&lb.d_page_bmin, pf * 4), "m");
        ck(cudaMalloc(&lb.d_page_bmax, pf * 4), "m");
        ck(cudaMalloc(&lb.d_page_cluster, static_cast<size_t>(kMaxBenchPages) * kNKv * 4), "m");
        ck(cudaMalloc(&lb.d_cluster_counts, hc * 4), "m");
        ck(cudaMalloc(&lb.d_cluster_protos, hc * kDIdx * 4), "m");
        ck(cudaMalloc(&lb.d_cluster_min, hc * kDIdx * 4), "m");
        ck(cudaMalloc(&lb.d_cluster_max, hc * kDIdx * 4), "m");
    }

    std::mt19937 rng(0xBEEF7900u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> h_q(static_cast<size_t>(kNumLayers) * kMaxBenchQ * kNHead * kDim);
    for (float& x : h_q) x = nd(rng);
    // Keep fi=1 split vs fi=0 and fi=3 aligned so realistic adaptive g=64->16 mix runs during n_q=64 bench.
    for (int l = 0; l < kNumLayers; ++l) {
        float* ql = h_q.data() + static_cast<size_t>(l) * kMaxBenchQ * kNHead * kDim;
        std::memcpy(ql + 48 * kNHead * kDim, ql + 0 * kNHead * kDim, static_cast<size_t>(kNHead) * kDim * sizeof(float));
    }

    float* d_q_all = nullptr;
    float* d_q_idx = nullptr;
    uint8_t* d_beam_mask = nullptr;
    int32_t *d_route_ref_fi = nullptr, *d_clsa_leader_ref_fi = nullptr;
    int32_t *d_clsa_pages = nullptr, *d_clsa_n = nullptr;
    int32_t *d_horizon = nullptr, *d_n_sel = nullptr, *d_sel_pages = nullptr;
    uint32_t* d_sel_cc = nullptr;
    int32_t* d_cand_pids = nullptr;
    float *d_cand_m = nullptr, *d_cand_l = nullptr;

    const size_t fhk = static_cast<size_t>(kMaxBenchFine) * kNKv;
    ck(cudaMalloc(&d_q_all, h_q.size() * 4), "m");
    ck(cudaMemcpyAsync(d_q_all, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice, st), "c");
    ck(cudaMalloc(&d_q_idx, static_cast<size_t>(kMaxBenchFine) * kNHead * kDIdx * 4), "m");
    ck(cudaMalloc(&d_beam_mask, fhk * kNumClusters), "m");
    ck(cudaMalloc(&d_route_ref_fi, fhk * 4), "m");
    ck(cudaMalloc(&d_clsa_leader_ref_fi, fhk * 4), "m");
    ck(cudaMalloc(&d_clsa_pages, fhk * kMaxTopKPages * 4), "m");
    ck(cudaMalloc(&d_clsa_n, fhk * 4), "m");
    ck(cudaMalloc(&d_horizon, fhk * 4), "m");
    ck(cudaMalloc(&d_n_sel, fhk * 4), "m");
    ck(cudaMalloc(&d_sel_pages, fhk * kMaxTopKPages * 4), "m");
    ck(cudaMalloc(&d_sel_cc, fhk * kNumClusters * 4), "m");
    ck(cudaMalloc(&d_cand_pids, fhk * kMaxBenchPages * 4), "m");
    ck(cudaMalloc(&d_cand_m, fhk * kMaxBenchPages * 4), "m");
    ck(cudaMalloc(&d_cand_l, fhk * kMaxBenchPages * 4), "m");

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");

    std::printf("\n=== 8-Layer Dense SubQuad Routing Latency Microbenchmark (n_head=%d, n_kv=%d, d_idx=%d) ===\n",
                kNHead, kNKv, kDIdx);

    for (const BenchCase& bc : cases) {
        const int n_pages = bc.n_tokens / kPageTokens;
        const int far_pages = (bc.n_tokens - kLocalWindow) / kPageTokens;
        const int comm_pages = kBootstrapPages + ((far_pages - kBootstrapPages) / kCommitBlockPages) * kCommitBlockPages;
        const int dyn_beam = compute_dyn_beam_host(comm_pages, bc.top_k_pages);
        const int n_fine = (bc.n_queries + kFineGran - 1) / kFineGran;
        const int64_t pos0 = bc.n_tokens - bc.n_queries;

        const int init_grid = (n_pages + 255) / 256;
        for (int l = 0; l < kNumLayers; ++l) {
            SlimLayerBuf& lb = layers[static_cast<size_t>(l)];
            init_bench_routing_metadata_kernel<<<dim3(init_grid, kNKv), 256, 0, st>>>(
                l, n_pages, comm_pages, kNKv, kDIdx,
                lb.d_page_proto, lb.d_page_bmin, lb.d_page_bmax, lb.d_page_cluster,
                lb.d_cluster_counts, lb.d_cluster_protos, lb.d_cluster_min, lb.d_cluster_max);
        }
        ck(cudaStreamSynchronize(st), "sync bench init");

        auto run_indep_8 = [&](bool include_qproj) {
            for (int l = 0; l < kNumLayers; ++l) {
                const SlimLayerBuf& lb = layers[static_cast<size_t>(l)];
                const float* ql = d_q_all + static_cast<size_t>(l) * kMaxBenchQ * kNHead * kDim;
                if (include_qproj) {
                    test_project_queries_kernel<<<dim3(n_fine, kNHead), 256, 0, st>>>(
                        ql, lb.d_q_proj_t, bc.n_queries, kNHead, kDim, kDIdx, d_q_idx);
                }
                test_route_beams_kernel<<<dim3(n_fine, kNKv), kNumClusters, 0, st>>>(
                    d_q_idx, lb.d_proto_scale, lb.d_box_weight,
                    lb.d_cluster_counts, lb.d_cluster_protos, lb.d_cluster_min, lb.d_cluster_max,
                    kNHead, kNKv, kDIdx, comm_pages, dyn_beam, nullptr, d_beam_mask);
                stock_route_leaves_adaptive_kernel<<<dim3(n_fine, kNKv), 256, 0, st>>>(
                    d_q_idx, lb.d_proto_scale, lb.d_box_weight,
                    lb.d_page_proto, lb.d_page_bmin, lb.d_page_bmax, lb.d_page_cluster, d_beam_mask,
                    pos0, bc.n_queries, kLocalWindow, bc.n_tokens, comm_pages, n_pages,
                    kNHead, kNKv, kDIdx, kAnchors, bc.top_k_pages,
                    d_cand_pids, d_cand_m, d_cand_l,
                    d_route_ref_fi, d_horizon, d_n_sel, d_sel_pages, d_sel_cc);
            }
        };

        auto run_clsa_with = [&](const ClsaPairPlan& active_plan, bool include_qproj) {
            for (int l = 0; l < kNumLayers; ++l) {
                const SlimLayerBuf& lb = layers[static_cast<size_t>(l)];
                const float* ql = d_q_all + static_cast<size_t>(l) * kMaxBenchQ * kNHead * kDim;
                const bool is_follower = (active_plan.leader_of[static_cast<size_t>(l)] >= 0);
                const bool is_leader = (active_plan.has_follower[static_cast<size_t>(l)] != 0);

                if (include_qproj) {
                    test_project_queries_kernel<<<dim3(n_fine, kNHead), 256, 0, st>>>(
                        ql, lb.d_q_proj_t, bc.n_queries, kNHead, kDim, kDIdx, d_q_idx);
                }
                if (!is_follower) {
                    test_route_beams_kernel<<<dim3(n_fine, kNKv), kNumClusters, 0, st>>>(
                        d_q_idx, lb.d_proto_scale, lb.d_box_weight,
                        lb.d_cluster_counts, lb.d_cluster_protos, lb.d_cluster_min, lb.d_cluster_max,
                        kNHead, kNKv, kDIdx, comm_pages, dyn_beam, nullptr, d_beam_mask);
                    launch_route_leaves_clsa_leader(
                        n_fine, kNKv, st,
                        d_q_idx, lb.d_proto_scale, lb.d_box_weight,
                        lb.d_page_proto, lb.d_page_bmin, lb.d_page_bmax, lb.d_page_cluster, d_beam_mask,
                        pos0, bc.n_queries, kLocalWindow, bc.n_tokens, bc.n_tokens, comm_pages, n_pages,
                        kNHead, kDIdx, kAnchors, bc.top_k_pages, false, false, nullptr, nullptr,
                        d_cand_pids, d_cand_m, d_cand_l,
                        is_leader ? d_clsa_leader_ref_fi : d_route_ref_fi,
                        d_horizon, d_n_sel, d_sel_pages, d_sel_cc,
                        is_leader, d_clsa_pages, d_clsa_n);
                } else {
                    launch_route_leaves_clsa_follower(
                        n_fine, kNKv, st,
                        d_q_idx, lb.d_proto_scale, lb.d_box_weight,
                        lb.d_page_proto, lb.d_page_bmin, lb.d_page_bmax, lb.d_page_cluster,
                        d_clsa_leader_ref_fi, d_clsa_pages, d_clsa_n,
                        pos0, bc.n_queries, kLocalWindow, bc.n_tokens, bc.n_tokens, comm_pages, n_pages,
                        kNHead, kDIdx, kAnchors, bc.top_k_pages, false, false, nullptr, nullptr,
                        d_cand_pids, d_cand_m, d_cand_l,
                        d_route_ref_fi, d_horizon, d_n_sel, d_sel_pages, d_sel_cc);
                }
            }
        };

        // Pre-populate d_q_idx once so tree-only routing benchmark has valid query vectors.
        test_project_queries_kernel<<<dim3(n_fine, kNHead), 256, 0, st>>>(
            d_q_all, layers[0].d_q_proj_t, bc.n_queries, kNHead, kDim, kDIdx, d_q_idx);
        ck(cudaStreamSynchronize(st), "sync pre-qidx");

        constexpr int kWarmup = 30;
        constexpr int kIters = 200;

        auto time_eager = [&](auto&& fn) -> float {
            for (int i = 0; i < kWarmup; ++i) fn();
            ck(cudaEventRecord(ev0, st), "ev0");
            for (int i = 0; i < kIters; ++i) fn();
            ck(cudaEventRecord(ev1, st), "ev1");
            ck(cudaEventSynchronize(ev1), "sync");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
            return (ms * 1000.0f) / static_cast<float>(kIters);
        };

        auto time_graph = [&](auto&& fn) -> float {
            cudaGraph_t gr = nullptr;
            cudaGraphExec_t ex = nullptr;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "cap");
            fn();
            ck(cudaStreamEndCapture(st, &gr), "end");
            ck(cudaGraphInstantiateWithFlags(&ex, gr, 0), "inst");
            ck(cudaGraphDestroy(gr), "del gr");
            for (int i = 0; i < kWarmup; ++i) ck(cudaGraphLaunch(ex, st), "gl");
            ck(cudaEventRecord(ev0, st), "ev0");
            for (int i = 0; i < kIters; ++i) ck(cudaGraphLaunch(ex, st), "gl");
            ck(cudaEventRecord(ev1, st), "ev1");
            ck(cudaEventSynchronize(ev1), "sync");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed g");
            ck(cudaGraphExecDestroy(ex), "del ex");
            return (ms * 1000.0f) / static_cast<float>(kIters);
        };

        const float us_tree_ind_e = time_eager([&]() { run_indep_8(false); });
        const float us_tree_cls_e = time_eager([&]() { run_clsa_with(plan, false); });
        const float us_tree_c4_e  = time_eager([&]() { run_clsa_with(plan4, false); });
        const float us_tree_ind_g = time_graph([&]() { run_indep_8(false); });
        const float us_tree_cls_g = time_graph([&]() { run_clsa_with(plan, false); });
        const float us_tree_c4_g  = time_graph([&]() { run_clsa_with(plan4, false); });

        const float us_full_ind_e = time_eager([&]() { run_indep_8(true); });
        const float us_full_cls_e = time_eager([&]() { run_clsa_with(plan, true); });
        const float us_full_c4_e  = time_eager([&]() { run_clsa_with(plan4, true); });
        const float us_full_ind_g = time_graph([&]() { run_indep_8(true); });
        const float us_full_cls_g = time_graph([&]() { run_clsa_with(plan, true); });
        const float us_full_c4_g  = time_graph([&]() { run_clsa_with(plan4, true); });

        std::printf(
            "  ctx=%6d tok (%4d comm_pages, top_k=%3d, n_q=%2d):\n"
            "    Tree Routing (beam+leaves, 8L) Eager: Indep(16L)= %7.2f us | CLSA2(12L)= %7.2f us (%.2fx) | CLSA4(10L)= %7.2f us (%.2fx)\n"
            "    Tree Routing (beam+leaves, 8L) Graph: Indep(16L)= %7.2f us | CLSA2(12L)= %7.2f us (%.2fx) | CLSA4(10L)= %7.2f us (%.2fx)\n"
            "    Full Routing (+q_proj,     8L) Eager: Indep(24L)= %7.2f us | CLSA2(20L)= %7.2f us (%.2fx) | CLSA4(18L)= %7.2f us (%.2fx)\n"
            "    Full Routing (+q_proj,     8L) Graph: Indep(24L)= %7.2f us | CLSA2(20L)= %7.2f us (%.2fx) | CLSA4(18L)= %7.2f us (%.2fx)\n",
            bc.n_tokens, comm_pages, bc.top_k_pages, bc.n_queries,
            us_tree_ind_e, us_tree_cls_e, us_tree_ind_e / std::max(1e-3f, us_tree_cls_e), us_tree_c4_e, us_tree_ind_e / std::max(1e-3f, us_tree_c4_e),
            us_tree_ind_g, us_tree_cls_g, us_tree_ind_g / std::max(1e-3f, us_tree_cls_g), us_tree_c4_g, us_tree_ind_g / std::max(1e-3f, us_tree_c4_g),
            us_full_ind_e, us_full_cls_e, us_full_ind_e / std::max(1e-3f, us_full_cls_e), us_full_c4_e, us_full_ind_e / std::max(1e-3f, us_full_c4_e),
            us_full_ind_g, us_full_cls_g, us_full_ind_g / std::max(1e-3f, us_full_cls_g), us_full_c4_g, us_full_ind_g / std::max(1e-3f, us_full_c4_g));
    }

    ck(cudaEventDestroy(ev0), "ev");
    ck(cudaEventDestroy(ev1), "ev");
    for (SlimLayerBuf& lb : layers) {
        (void) cudaFree(lb.d_q_proj_t);
        (void) cudaFree(lb.d_proto_scale);
        (void) cudaFree(lb.d_box_weight);
        (void) cudaFree(lb.d_page_proto);
        (void) cudaFree(lb.d_page_bmin);
        (void) cudaFree(lb.d_page_bmax);
        (void) cudaFree(lb.d_page_cluster);
        (void) cudaFree(lb.d_cluster_counts);
        (void) cudaFree(lb.d_cluster_protos);
        (void) cudaFree(lb.d_cluster_min);
        (void) cudaFree(lb.d_cluster_max);
    }
    (void) cudaFree(d_q_all); (void) cudaFree(d_q_idx); (void) cudaFree(d_beam_mask);
    (void) cudaFree(d_route_ref_fi); (void) cudaFree(d_clsa_leader_ref_fi);
    (void) cudaFree(d_clsa_pages); (void) cudaFree(d_clsa_n);
    (void) cudaFree(d_horizon); (void) cudaFree(d_n_sel);
    (void) cudaFree(d_sel_pages); (void) cudaFree(d_sel_cc);
    (void) cudaFree(d_cand_pids); (void) cudaFree(d_cand_m); (void) cudaFree(d_cand_l);
}

}  // namespace

int main() {
    // Pure host pair planner tests always run even without a GPU.
    run_pair_planner_tests();

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        (void) cudaGetLastError();
        std::printf("SKIP GPU tests (no CUDA/HIP device detected; returning 77)\n");
        return 77;
    }

    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "getDeviceProperties");
    std::printf("GPU device 0: %s\n", prop.name);

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "streamCreate");

    run_16k_recall_c1v_and_graph_test(st);
    run_8layer_routing_microbench(st);

    ck(cudaStreamDestroy(st), "streamDestroy");
    std::printf("\nALL SUBQUAD CLSA TESTS PASSED!\n");
    return 0;
}
