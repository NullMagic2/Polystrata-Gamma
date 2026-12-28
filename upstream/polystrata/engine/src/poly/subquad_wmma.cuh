// src/poly/subquad_wmma.cuh - Phase 1 (#3a) Hardware Matrix-Core Block-Sparse Q4_1 Page Gather
// (Quest / FlashInfer 16x16 tiles) + Online Softmax + Per-Semantic-Cluster Barnes-Hut C1v Tail Compensation.
//
// Dual-backend matrix-core support:
//   - AMD RDNA3 / RDNA3.5 (gfx1100..gfx1153): __builtin_amdgcn_wmma_f32_16x16x16_f16_w32 (Wave32)
//   - NVIDIA Ampere / Ada / Blackwell (SM80+): mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
//
// Key design properties:
//   - Packs up to 16 (query, gqa_head) rows sharing fine routing block (fi, hk) into a 16x16 matrix-core tile,
//     dequantizing each 16-token Q4_1 KV page ONCE into warp-private shared memory with zero cross-warp barriers
//     inside the page loop.
//   - Coalesced multi-(token, block) 32-bit Q4_1 page loads with register prefetching (overlapping V global loads
//     with Q*K^T WMMA/MMA + online softmax), 64-bit vectorized LDS writes, and 3-shuffle 4x4 register transpose for V^T.
//   - Exact FP32 query staging for Barnes-Hut C1v 2nd-order cumulants reusing warp KV shared memory post-page-loop.
//   - Static shared memory strictly < 48 KiB across all (MaxKDim, MaxVDim) templates (64, 128, 256) with zero spill.
//   - 0-ULP bit-exact determinism across repeated runs and CUDA/HIP Graph capture & replay (zero atomics).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>

namespace strata::poly::subquad_wmma {

#if defined(__HIP_PLATFORM_AMD__) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__))
#define SQ_WMMA_GFX11 1
typedef _Float16 sq_wmma_h16 __attribute__((ext_vector_type(16)));
typedef float sq_wmma_f8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ sq_wmma_h16 sq_wmma_ld_h16(const _Float16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    struct {
        uint4 x, y;
    } t{a, b};
    return __builtin_bit_cast(sq_wmma_h16, t);
}
#else
#define SQ_WMMA_GFX11 0
#endif

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define SQ_WMMA_CUDA_SM80 1
__device__ __forceinline__ void sq_mma_f16_m16n8k16(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#else
#define SQ_WMMA_CUDA_SM80 0
#endif

#if defined(__HIP_PLATFORM_AMD__)
using SqHalf = _Float16;
__device__ __forceinline__ SqHalf sq_f2h(float x) {
    return (SqHalf) fminf(65504.0f, fmaxf(-65504.0f, x));
}
__device__ __forceinline__ float sq_h2f(SqHalf x) { return (float) x; }
__device__ __forceinline__ uint16_t sq_f2h_bits(float x) {
    return __builtin_bit_cast(uint16_t, sq_f2h(x));
}
#else
using SqHalf = half;
__device__ __forceinline__ SqHalf sq_f2h(float x) {
    return __float2half(fminf(65504.0f, fmaxf(-65504.0f, x)));
}
__device__ __forceinline__ float sq_h2f(SqHalf x) { return __half2float(x); }
__device__ __forceinline__ uint16_t sq_f2h_bits(float x) {
    return __half_as_ushort(sq_f2h(x));
}
#endif

__device__ __forceinline__ uint32_t sq_pack_f16x2(float a, float b) {
    return (uint32_t) sq_f2h_bits(a) | ((uint32_t) sq_f2h_bits(b) << 16);
}

__device__ __forceinline__ void sq_warp_lds_fence() {
#if SQ_WMMA_GFX11
    asm volatile("" ::: "memory");
#elif SQ_WMMA_CUDA_SM80
    __syncwarp(0xffffffffu);
#endif
}

constexpr int kWarp = 32;
constexpr int kPageTokens = 16;
constexpr int kFineGran = 16;
constexpr int kNumClusters = 256;
constexpr int kBootstrapPages = 256;
constexpr int kMaxTopKPages = 256;
constexpr int kTileM = 16;
constexpr int kMaxSplitK = 8;
constexpr int kMaxSplitQueries = 16;

struct alignas(16) SqDeviceStepParams {
    int32_t committed_pages;
    int32_t eff_anchors;
    int32_t dyn_beam;
    int32_t eff_top_k;
};
static_assert(sizeof(SqDeviceStepParams) == 16, "SqDeviceStepParams must be 16 bytes");

struct alignas(4) SqQ4Block {
    half d;
    half m;
    uint8_t qs[16];
};
static_assert(sizeof(SqQ4Block) == 20, "SqQ4Block must be 20 bytes");

inline bool query_subquad_wmma_supported(int dev_id = -1) noexcept {
    if (dev_id < 0) {
        if (cudaGetDevice(&dev_id) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev_id) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
#if defined(__HIP_PLATFORM_AMD__)
    const std::string arch(prop.gcnArchName);
    return (arch.rfind("gfx110", 0) == 0 || arch.rfind("gfx115", 0) == 0);
#else
    return (prop.major >= 8);
#endif
}

// 3-shuffle in-register 4x4 FP16 transpose across 4 lanes strided by 4 (dt = (lane >> 2) & 3):
// Input in lane dt (token t_base + dt): p0 = pack(c0, c1), p1 = pack(c2, c3).
// Output in lane dt (column col_base + dt): uint2(pack(t0, t1), pack(t2, t3)).
__device__ __forceinline__ uint2 sq_transpose_4x4_f16(uint32_t p0, uint32_t p1, int dt) {
    const uint32_t o0 = __shfl_xor_sync(0xffffffffu, p0, 4, kWarp);
    const uint32_t o1 = __shfl_xor_sync(0xffffffffu, p1, 4, kWarp);
    uint32_t q0, q1;
    if ((dt & 1) == 0) {
        q0 = (p0 & 0xFFFFu) | ((o0 & 0xFFFFu) << 16);
        q1 = (p1 & 0xFFFFu) | ((o1 & 0xFFFFu) << 16);
    } else {
        q0 = (o0 >> 16) | (p0 & 0xFFFF0000u);
        q1 = (o1 >> 16) | (p1 & 0xFFFF0000u);
    }
    const uint32_t send = (dt & 2) ? q0 : q1;
    const uint32_t recv = __shfl_xor_sync(0xffffffffu, send, 8, kWarp);
    const uint32_t lo = (dt & 2) ? recv : q0;
    const uint32_t hi = (dt & 2) ? q1 : recv;
    return make_uint2(lo, hi);
}

#if defined(__CUDACC__) || defined(__HIPCC__)

template <int MaxKDim, int MaxVDim, int NWmmaWarps>
__global__ void __launch_bounds__(NWmmaWarps * kWarp) subquad_attend_far_wmma_kernel(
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
    int m_tiles_per_fhk,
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
#if SQ_WMMA_GFX11 || SQ_WMMA_CUDA_SM80
    static_assert(MaxKDim == 64 || MaxKDim == 128 || MaxKDim == 256, "Unsupported MaxKDim");
    static_assert(MaxVDim == 64 || MaxVDim == 128 || MaxVDim == 256, "Unsupported MaxVDim");
    static_assert(NWmmaWarps == 4 || NWmmaWarps == 8, "Unsupported NWmmaWarps");

    constexpr int kBlockThreads = NWmmaWarps * kWarp;
    constexpr int kAStride = MaxKDim + 8;   // (MaxKDim + 8) / 2 dwords == 4 (mod 32) -> conflict-free 16-half loads
    constexpr int kPStride = 24;            // 12 dwords -> gcd(12, 32) == 4 -> conflict-free 16-half loads
    constexpr int kMaxKBlks = MaxKDim / 32;
    constexpr int kVDTiles = MaxVDim / 16;
    constexpr int kVChunkDim = (NWmmaWarps > 4 && MaxVDim > 64) ? 64 : ((MaxVDim <= 128) ? MaxVDim : 128);
    constexpr int kVChunkBlks = kVChunkDim / 32;
    constexpr int kVChunkTiles = kVChunkDim / 16;
    constexpr int kOutRedRows = (NWmmaWarps == 4 && MaxVDim <= 128) ? 4 : 2;

    struct __align__(16) WarpScratch {
        union {
            SqHalf Ks[kPageTokens * kAStride];
            SqHalf Vt[kVChunkDim * kPStride];
            SqHalf Ps[kTileM * kPStride];
            float Sc[kTileM * kPageTokens];
            float OutRed[kOutRedRows * MaxVDim];
        };
    };

    __shared__ __align__(16) SqHalf Qs[kTileM * kAStride];
    __shared__ __align__(16) WarpScratch kv_w[NWmmaWarps];
    __shared__ float m_ws[NWmmaWarps][kTileM];
    __shared__ float l_ws[NWmmaWarps][kTileM];
    __shared__ int fe_row[kTileM];
    __shared__ int qi_row[kTileM];
    __shared__ int hq_row[kTileM];
    __shared__ int s_max_fe;

    static_assert(
        sizeof(Qs) + sizeof(kv_w) + sizeof(m_ws) + sizeof(l_ws) +
            3 * sizeof(fe_row) + sizeof(s_max_fe) < 48 * 1024,
        "Static shared memory must stay strictly under 48 KiB"
    );
    static_assert(sizeof(kv_w) >= kTileM * MaxKDim * sizeof(float), "kv_w must fit FP32 Qf for C1v");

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
    const int fi = (int) blockIdx.y;
    const int hk = (int) blockIdx.x / m_tiles_per_fhk;
    const int mt = (int) blockIdx.x % m_tiles_per_fhk;
    const int sk = (int) blockIdx.z;
    const int q_base = fi * kFineGran;
    const int fi_q = min(kFineGran, n_queries_span - q_base);
    const int fi_rows = max(0, fi_q) * group_size;
    if (mt * kTileM >= fi_rows) return;

    const int tid = (int) threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int global_w = sk * NWmmaWarps + w;
    const int total_w = split_k * NWmmaWarps;
    const size_t split_rows = (size_t) n_queries_span * (size_t) n_head;

    if (tid < kTileM) {
        const int flat = mt * kTileM + tid;
        if (flat < fi_rows) {
            const int qi = q_base + flat / group_size;
            const int gh = flat % group_size;
            const int hq = hk * group_size + gh;
            const int64_t q_pos = uniform_horizon ? span_pos0 : (span_pos0 + qi);
            const int fe = (q_pos + 1 > local_window) ? (int) min<int64_t>(q_pos + 1 - local_window, gpu_len) : 0;
            qi_row[tid] = qi;
            hq_row[tid] = hq;
            fe_row[tid] = fe;
        } else {
            qi_row[tid] = -1;
            hq_row[tid] = 0;
            fe_row[tid] = 0;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int mf = 0;
#pragma unroll
        for (int r = 0; r < kTileM; ++r) mf = max(mf, fe_row[r]);
        s_max_fe = mf;
    }
    __syncthreads();

    const int max_fe_tile = s_max_fe;
    if (max_fe_tile <= 0) {
        for (int r = 0; r < kTileM; ++r) {
            if (qi_row[r] < 0) continue;
            const size_t row_idx = (size_t) sk * split_rows + (size_t) qi_row[r] * n_head + hq_row[r];
            float* dst_out = far_out_span + row_idx * (size_t) v_dim;
            float* dst_ml = far_ml_span + 2 * row_idx;
            for (int d = tid; d < v_dim; d += kBlockThreads) dst_out[d] = 0.0f;
            if (tid == 0) {
                dst_ml[0] = -INFINITY;
                dst_ml[1] = 0.0f;
            }
        }
        return;
    }

    // Vectorized float4 -> uint2 (4x FP16) query pre-scaling into Qs[16][kAStride].
    constexpr int kMaxKDim4 = MaxKDim / 4;
    for (int idx4 = tid; idx4 < kTileM * kMaxKDim4; idx4 += kBlockThreads) {
        const int r = idx4 / kMaxKDim4;
        const int col = (idx4 % kMaxKDim4) * 4;
        float4 q4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (qi_row[r] >= 0 && col < k_dim) {
            q4 = *reinterpret_cast<const float4*>(
                q_span + ((size_t) qi_row[r] * n_head + hq_row[r]) * (size_t) k_dim + col);
        }
        *reinterpret_cast<uint2*>(&Qs[r * kAStride + col]) = make_uint2(
            sq_pack_f16x2(q4.x * scale, q4.y * scale),
            sq_pack_f16x2(q4.z * scale, q4.w * scale));
    }
    __syncthreads();

    // Unified 4-lane-per-row register online softmax state across both GFX11 and CUDA SM80+:
    // q_lane = lane >> 2 (0..7) owns row q_lane (m_row0, l_row0) and row q_lane + 8 (m_row1, l_row1).
    const int q_lane = lane >> 2;
    const int sub_lane = lane & 3;
    const int dt_lane = (lane >> 2) & 3;
    const int bsel_lane = lane >> 4;
    float m_row0 = -INFINITY;
    float l_row0 = 0.0f;
    float m_row1 = -INFINITY;
    float l_row1 = 0.0f;

#if SQ_WMMA_GFX11
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    sq_wmma_f8 O[kVDTiles];
#pragma unroll
    for (int dt = 0; dt < kVDTiles; ++dt) O[dt] = sq_wmma_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    SqHalf* Ps_w = kv_w[w].Ps;
    float (&corr_ws)[NWmmaWarps][kTileM] = m_ws;
    float (&beta_ws)[NWmmaWarps][kTileM] = l_ws;
#elif SQ_WMMA_CUDA_SM80
    float O[kVDTiles][2][4];
#pragma unroll
    for (int dt = 0; dt < kVDTiles; ++dt) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            O[dt][sub][0] = O[dt][sub][1] = O[dt][sub][2] = O[dt][sub][3] = 0.0f;
        }
    }
#endif

    const int k_steps = (k_dim + 15) & ~15;
    const int v_tiles = (v_dim + 15) >> 4;
    const bool fast_k = (k_dim == MaxKDim && k_blks == kMaxKBlks);
    const bool fast_v0 = (v_dim >= kVChunkDim && v_blks >= kVChunkBlks);
    SqHalf* Ks_w = kv_w[w].Ks;
    SqHalf* Vt_w = kv_w[w].Vt;

    constexpr int kFastKSteps = 2 * kMaxKBlks;          // 8 blocks/step across 32 lanes (4, 8, or 16 steps)
    constexpr int kFastVChunkSteps = 2 * kVChunkBlks;   // 8 blocks/step (4 tokens x 2 blocks) per V chunk

    auto store_v_chunk = [&](const uint32_t (&v_dm)[kFastVChunkSteps],
                             const uint32_t (&v_qs)[kFastVChunkSteps],
                             int b_chunk_base,
                             bool full_valid_cols) {
#pragma unroll
        for (int s = 0; s < kFastVChunkSteps; ++s) {
            const int bp = s >> 2;
            const int t_base = (s & 3) * 4;
            const int b_rel = bp * 2 + bsel_lane;
            const int b_abs = b_chunk_base + b_rel;
            const float fd = __half2float(__ushort_as_half((uint16_t) (v_dm[s] & 0xFFFFu)));
            const float fm = __half2float(__ushort_as_half((uint16_t) (v_dm[s] >> 16)));
            const uint32_t pq = v_qs[s];

            uint32_t p_lo0, p_lo1, p_hi0, p_hi1;
            if (full_valid_cols) {
                p_lo0 = sq_pack_f16x2(fm + (float) ((pq >> 0) & 0x0Fu) * fd,
                                      fm + (float) ((pq >> 8) & 0x0Fu) * fd);
                p_lo1 = sq_pack_f16x2(fm + (float) ((pq >> 16) & 0x0Fu) * fd,
                                      fm + (float) ((pq >> 24) & 0x0Fu) * fd);
                p_hi0 = sq_pack_f16x2(fm + (float) ((pq >> 4) & 0x0Fu) * fd,
                                      fm + (float) ((pq >> 12) & 0x0Fu) * fd);
                p_hi1 = sq_pack_f16x2(fm + (float) ((pq >> 20) & 0x0Fu) * fd,
                                      fm + (float) ((pq >> 28) & 0x0Fu) * fd);
            } else {
                const int col_lo = b_abs * 32 + 4 * sub_lane;
                const int col_hi = col_lo + 16;
                const bool b_ok = (b_abs < v_blks);
                auto dv = [&](int c, uint32_t sh) -> float {
                    return (b_ok && c < v_dim) ? (fm + (float) ((pq >> sh) & 0x0Fu) * fd) : 0.0f;
                };
                p_lo0 = sq_pack_f16x2(dv(col_lo + 0, 0), dv(col_lo + 1, 8));
                p_lo1 = sq_pack_f16x2(dv(col_lo + 2, 16), dv(col_lo + 3, 24));
                p_hi0 = sq_pack_f16x2(dv(col_hi + 0, 4), dv(col_hi + 1, 12));
                p_hi1 = sq_pack_f16x2(dv(col_hi + 2, 20), dv(col_hi + 3, 28));
            }

            const uint2 tr_lo = sq_transpose_4x4_f16(p_lo0, p_lo1, dt_lane);
            const uint2 tr_hi = sq_transpose_4x4_f16(p_hi0, p_hi1, dt_lane);
            const int rel_col_lo = b_rel * 32 + 4 * sub_lane + dt_lane;
            *reinterpret_cast<uint2*>(&Vt_w[rel_col_lo * kPStride + t_base]) = tr_lo;
            *reinterpret_cast<uint2*>(&Vt_w[(rel_col_lo + 16) * kPStride + t_base]) = tr_hi;
        }
    };

    auto prefetch_v_chunk = [&](int tok0,
                                int b_chunk_base,
                                bool full_valid_blks,
                                uint32_t (&v_dm)[kFastVChunkSteps],
                                uint32_t (&v_qs)[kFastVChunkSteps]) {
#pragma unroll
        for (int s = 0; s < kFastVChunkSteps; ++s) {
            const int bp = s >> 2;
            const int t_base = (s & 3) * 4;
            const int tok = tok0 + t_base + dt_lane;
            const int b_abs = b_chunk_base + bp * 2 + bsel_lane;
            if (tok < max_fe_tile && (full_valid_blks || b_abs < v_blks)) {
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(
                    v_q4 + ((size_t) tok * n_kv + hk) * (size_t) v_blks + b_abs);
                v_dm[s] = p32[0];
                v_qs[s] = p32[1 + sub_lane];
            } else {
                v_dm[s] = 0u;
                v_qs[s] = 0u;
            }
        }
    };

    auto stream_v_chunk = [&](int tok0, int b_chunk_base, bool full_valid_cols) {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
        for (int s = 0; s < kFastVChunkSteps; ++s) {
            const int bp = s >> 2;
            const int t_base = (s & 3) * 4;
            const int tok = tok0 + t_base + dt_lane;
            const int b_rel = bp * 2 + bsel_lane;
            const int b_abs = b_chunk_base + b_rel;
            uint32_t dm = 0u, pq = 0u;
            if (tok < max_fe_tile && (full_valid_cols || b_abs < v_blks)) {
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(
                    v_q4 + ((size_t) tok * n_kv + hk) * (size_t) v_blks + b_abs);
                dm = p32[0];
                pq = p32[1 + sub_lane];
            }
            const float fd = __half2float(__ushort_as_half((uint16_t) (dm & 0xFFFFu)));
            const float fm = __half2float(__ushort_as_half((uint16_t) (dm >> 16)));
            uint32_t p_lo0, p_lo1, p_hi0, p_hi1;
            if (full_valid_cols) {
                p_lo0 = sq_pack_f16x2(fm + (float) ((pq >> 0) & 0x0Fu) * fd,
                                      fm + (float) ((pq >> 8) & 0x0Fu) * fd);
                p_lo1 = sq_pack_f16x2(fm + (float) ((pq >> 16) & 0x0Fu) * fd,
                                      fm + (float) ((pq >> 24) & 0x0Fu) * fd);
                p_hi0 = sq_pack_f16x2(fm + (float) ((pq >> 4) & 0x0Fu) * fd,
                                      fm + (float) ((pq >> 12) & 0x0Fu) * fd);
                p_hi1 = sq_pack_f16x2(fm + (float) ((pq >> 20) & 0x0Fu) * fd,
                                      fm + (float) ((pq >> 28) & 0x0Fu) * fd);
            } else {
                const int col_lo = b_abs * 32 + 4 * sub_lane;
                const int col_hi = col_lo + 16;
                const bool b_ok = (b_abs < v_blks);
                auto dv = [&](int c, uint32_t sh) -> float {
                    return (b_ok && c < v_dim) ? (fm + (float) ((pq >> sh) & 0x0Fu) * fd) : 0.0f;
                };
                p_lo0 = sq_pack_f16x2(dv(col_lo + 0, 0), dv(col_lo + 1, 8));
                p_lo1 = sq_pack_f16x2(dv(col_lo + 2, 16), dv(col_lo + 3, 24));
                p_hi0 = sq_pack_f16x2(dv(col_hi + 0, 4), dv(col_hi + 1, 12));
                p_hi1 = sq_pack_f16x2(dv(col_hi + 2, 20), dv(col_hi + 3, 28));
            }
            const uint2 tr_lo = sq_transpose_4x4_f16(p_lo0, p_lo1, dt_lane);
            const uint2 tr_hi = sq_transpose_4x4_f16(p_hi0, p_hi1, dt_lane);
            const int rel_col_lo = b_rel * 32 + 4 * sub_lane + dt_lane;
            *reinterpret_cast<uint2*>(&Vt_w[rel_col_lo * kPStride + t_base]) = tr_lo;
            *reinterpret_cast<uint2*>(&Vt_w[(rel_col_lo + 16) * kPStride + t_base]) = tr_hi;
        }
    };

    auto attend_page = [&](int pid) {
        const int tok0 = pid * kPageTokens;
        if (tok0 >= max_fe_tile) return;

        // 1. Burst-load & dequantize 16-token Q4_1 K page into warp-private Ks_w[16][kAStride].
        if constexpr (MaxVDim < 256) {
            if (fast_k) {
                uint32_t k_dm[kFastKSteps];
                uint32_t k_qs[kFastKSteps];
#pragma unroll
                for (int s = 0; s < kFastKSteps; ++s) {
                    const int tb = s * 8 + (lane >> 2);
                    const int t = tb / kMaxKBlks;
                    const int b = tb % kMaxKBlks;
                    const int tok = tok0 + t;
                    if (tok < max_fe_tile) {
                        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(
                            k_q4 + ((size_t) tok * n_kv + hk) * (size_t) kMaxKBlks + b);
                        k_dm[s] = p32[0];
                        k_qs[s] = p32[1 + sub_lane];
                    } else {
                        k_dm[s] = 0u;
                        k_qs[s] = 0u;
                    }
                }
#pragma unroll
                for (int s = 0; s < kFastKSteps; ++s) {
                    const int tb = s * 8 + (lane >> 2);
                    const int t = tb / kMaxKBlks;
                    const int b = tb % kMaxKBlks;
                    const float fd = __half2float(__ushort_as_half((uint16_t) (k_dm[s] & 0xFFFFu)));
                    const float fm = __half2float(__ushort_as_half((uint16_t) (k_dm[s] >> 16)));
                    const uint32_t pq = k_qs[s];
                    const uint32_t lo0 = sq_pack_f16x2(fm + (float) ((pq >> 0) & 0x0Fu) * fd,
                                                       fm + (float) ((pq >> 8) & 0x0Fu) * fd);
                    const uint32_t lo1 = sq_pack_f16x2(fm + (float) ((pq >> 16) & 0x0Fu) * fd,
                                                       fm + (float) ((pq >> 24) & 0x0Fu) * fd);
                    const uint32_t hi0 = sq_pack_f16x2(fm + (float) ((pq >> 4) & 0x0Fu) * fd,
                                                       fm + (float) ((pq >> 12) & 0x0Fu) * fd);
                    const uint32_t hi1 = sq_pack_f16x2(fm + (float) ((pq >> 20) & 0x0Fu) * fd,
                                                       fm + (float) ((pq >> 28) & 0x0Fu) * fd);
                    const int col_lo = b * 32 + 4 * sub_lane;
                    *reinterpret_cast<uint2*>(&Ks_w[t * kAStride + col_lo]) = make_uint2(lo0, lo1);
                    *reinterpret_cast<uint2*>(&Ks_w[t * kAStride + col_lo + 16]) = make_uint2(hi0, hi1);
                }
            } else {
                for (int b0 = 0; b0 < k_blks; b0 += 2) {
                    const int b = b0 + bsel_lane;
#pragma unroll
                    for (int t_base = 0; t_base < kPageTokens; t_base += 4) {
                        const int t = t_base + dt_lane;
                        const int tok = tok0 + t;
                        uint32_t dm = 0u, pq = 0u;
                        if (tok < max_fe_tile && b < k_blks) {
                            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(
                                k_q4 + ((size_t) tok * n_kv + hk) * (size_t) k_blks + b);
                            dm = p32[0];
                            pq = p32[1 + sub_lane];
                        }
                        if (b < kMaxKBlks) {
                            const float fd = __half2float(__ushort_as_half((uint16_t) (dm & 0xFFFFu)));
                            const float fm = __half2float(__ushort_as_half((uint16_t) (dm >> 16)));
                            const int col_lo = b * 32 + 4 * sub_lane;
                            const int col_hi = col_lo + 16;
                            const bool b_ok = (b < k_blks);
                            auto dk = [&](int c, uint32_t sh) -> float {
                                return (b_ok && c < k_dim) ? (fm + (float) ((pq >> sh) & 0x0Fu) * fd) : 0.0f;
                            };
                            *reinterpret_cast<uint2*>(&Ks_w[t * kAStride + col_lo]) = make_uint2(
                                sq_pack_f16x2(dk(col_lo + 0, 0), dk(col_lo + 1, 8)),
                                sq_pack_f16x2(dk(col_lo + 2, 16), dk(col_lo + 3, 24)));
                            *reinterpret_cast<uint2*>(&Ks_w[t * kAStride + col_hi]) = make_uint2(
                                sq_pack_f16x2(dk(col_hi + 0, 4), dk(col_hi + 1, 12)),
                                sq_pack_f16x2(dk(col_hi + 2, 20), dk(col_hi + 3, 28)));
                        }
                    }
                }
            }
        } else {
            for (int b0 = 0; b0 < k_blks; b0 += 2) {
                const int b = b0 + bsel_lane;
                for (int t_base = 0; t_base < kPageTokens; t_base += 4) {
                    const int t = t_base + dt_lane;
                    const int tok = tok0 + t;
                    uint32_t dm = 0u, pq = 0u;
                    if (tok < max_fe_tile && b < k_blks) {
                        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(
                            k_q4 + ((size_t) tok * n_kv + hk) * (size_t) k_blks + b);
                        dm = p32[0];
                        pq = p32[1 + sub_lane];
                    }
                    if (b < kMaxKBlks) {
                        const float fd = __half2float(__ushort_as_half((uint16_t) (dm & 0xFFFFu)));
                        const float fm = __half2float(__ushort_as_half((uint16_t) (dm >> 16)));
                        const int col_lo = b * 32 + 4 * sub_lane;
                        const int col_hi = col_lo + 16;
                        const bool b_ok = (b < k_blks);
                        auto dk = [&](int c, uint32_t sh) -> float {
                            return (b_ok && c < k_dim) ? (fm + (float) ((pq >> sh) & 0x0Fu) * fd) : 0.0f;
                        };
                        *reinterpret_cast<uint2*>(&Ks_w[t * kAStride + col_lo]) = make_uint2(
                            sq_pack_f16x2(dk(col_lo + 0, 0), dk(col_lo + 1, 8)),
                            sq_pack_f16x2(dk(col_lo + 2, 16), dk(col_lo + 3, 24)));
                        *reinterpret_cast<uint2*>(&Ks_w[t * kAStride + col_hi]) = make_uint2(
                            sq_pack_f16x2(dk(col_hi + 0, 4), dk(col_hi + 1, 12)),
                            sq_pack_f16x2(dk(col_hi + 2, 20), dk(col_hi + 3, 28)));
                    }
                }
            }
        }

        // When MaxVDim <= 128, prefetch V chunk 0 into registers before Q*K^T WMMA + Softmax to hide global memory
        // latency; when MaxVDim == 256 (O[16] = 128 VGPRs), stream V after Softmax to keep VGPRs well below 256.
        constexpr bool kEarlyPrefetchV = (MaxVDim <= 128);
        constexpr int kVPrefetchSlots = kEarlyPrefetchV ? kFastVChunkSteps : 1;
        uint32_t v_dm0[kVPrefetchSlots];
        uint32_t v_qs0[kVPrefetchSlots];
        if constexpr (kEarlyPrefetchV) {
            prefetch_v_chunk(tok0, 0, fast_v0, v_dm0, v_qs0);
        }
        sq_warp_lds_fence();

        // 2 & 3. Hardware 16x16x16 WMMA / MMA S = Qs * Ks_w^T + Online Softmax.
#if SQ_WMMA_GFX11
        sq_wmma_f8 sc_acc = sq_wmma_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int d = 0; d < k_steps; d += 16) {
            const sq_wmma_h16 qa = sq_wmma_ld_h16(&Qs[l16 * kAStride + d]);
            const sq_wmma_h16 kb = sq_wmma_ld_h16(&Ks_w[l16 * kAStride + d]);
            sc_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, kb, sc_acc);
        }
        sq_warp_lds_fence();  // ensure Ks_w reads finish before overwriting union member Sc

        float* Sc_w = kv_w[w].Sc;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = 2 * i + hi;
            const int tok = tok0 + l16;
            float s = sc_acc[i];
            if (softcap > 0.0f) s = softcap * tanhf(s / softcap);
            // (2 * i + hi) * 16 + l16 == 32 * i + lane -> 32-wide contiguous conflict-free store
            Sc_w[32 * i + lane] = (tok < fe_row[r]) ? s : -INFINITY;
        }
        sq_warp_lds_fence();

        // 4-lane-per-row vectorized float4 online softmax for rows q_lane (0..7) and q_lane + 8 (8..15).
        // Read both Sc_w vectors into registers before overwriting union member Ps_w.
        {
            const float4 v0 = reinterpret_cast<const float4*>(Sc_w)[lane];
            const float4 v1 = reinterpret_cast<const float4*>(Sc_w)[32 + lane];
            sq_warp_lds_fence();

            float rmax0 = fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1, kWarp));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2, kWarp));
            const float m_new0 = fmaxf(m_row0, rmax0);
            const float cr0 = (m_row0 == -INFINITY || !isfinite(m_new0)) ? 0.0f : expf(m_row0 - m_new0);
            const float p00 = (v0.x == -INFINITY || !isfinite(m_new0)) ? 0.0f : expf(v0.x - m_new0);
            const float p01 = (v0.y == -INFINITY || !isfinite(m_new0)) ? 0.0f : expf(v0.y - m_new0);
            const float p02 = (v0.z == -INFINITY || !isfinite(m_new0)) ? 0.0f : expf(v0.z - m_new0);
            const float p03 = (v0.w == -INFINITY || !isfinite(m_new0)) ? 0.0f : expf(v0.w - m_new0);
            float psum0 = (p00 + p01) + (p02 + p03);
            psum0 += __shfl_xor_sync(0xffffffffu, psum0, 1, kWarp);
            psum0 += __shfl_xor_sync(0xffffffffu, psum0, 2, kWarp);
            l_row0 = l_row0 * cr0 + psum0;
            m_row0 = m_new0;
            *reinterpret_cast<uint2*>(&Ps_w[q_lane * kPStride + sub_lane * 4]) =
                make_uint2(sq_pack_f16x2(p00, p01), sq_pack_f16x2(p02, p03));

            float rmax1 = fmaxf(fmaxf(v1.x, v1.y), fmaxf(v1.z, v1.w));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1, kWarp));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2, kWarp));
            const float m_new1 = fmaxf(m_row1, rmax1);
            const float cr1 = (m_row1 == -INFINITY || !isfinite(m_new1)) ? 0.0f : expf(m_row1 - m_new1);
            const float p10 = (v1.x == -INFINITY || !isfinite(m_new1)) ? 0.0f : expf(v1.x - m_new1);
            const float p11 = (v1.y == -INFINITY || !isfinite(m_new1)) ? 0.0f : expf(v1.y - m_new1);
            const float p12 = (v1.z == -INFINITY || !isfinite(m_new1)) ? 0.0f : expf(v1.z - m_new1);
            const float p13 = (v1.w == -INFINITY || !isfinite(m_new1)) ? 0.0f : expf(v1.w - m_new1);
            float psum1 = (p10 + p11) + (p12 + p13);
            psum1 += __shfl_xor_sync(0xffffffffu, psum1, 1, kWarp);
            psum1 += __shfl_xor_sync(0xffffffffu, psum1, 2, kWarp);
            l_row1 = l_row1 * cr1 + psum1;
            m_row1 = m_new1;
            *reinterpret_cast<uint2*>(&Ps_w[(q_lane + 8) * kPStride + sub_lane * 4]) =
                make_uint2(sq_pack_f16x2(p10, p11), sq_pack_f16x2(p12, p13));

            if (sub_lane == 0) {
                corr_ws[w][q_lane] = cr0;
                corr_ws[w][q_lane + 8] = cr1;
            }
        }
        sq_warp_lds_fence();

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float cr = corr_ws[w][2 * i + hi];
#pragma unroll
            for (int dt = 0; dt < kVDTiles; ++dt) O[dt][i] *= cr;
        }
        const sq_wmma_h16 pa = sq_wmma_ld_h16(&Ps_w[l16 * kPStride]);
        sq_warp_lds_fence();  // ensure Ps_w reads finish before overwriting union member Vt_w

#elif SQ_WMMA_CUDA_SM80
        float sc0[4] = {0.f, 0.f, 0.f, 0.f};
        float sc1[4] = {0.f, 0.f, 0.f, 0.f};
        for (int d = 0; d < k_steps; d += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Qs[q_lane * kAStride + d + 2 * sub_lane]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Qs[(q_lane + 8) * kAStride + d + 2 * sub_lane]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Qs[q_lane * kAStride + d + 8 + 2 * sub_lane]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Qs[(q_lane + 8) * kAStride + d + 8 + 2 * sub_lane]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Ks_w[q_lane * kAStride + d + 2 * sub_lane]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&Ks_w[q_lane * kAStride + d + 8 + 2 * sub_lane]);
            sq_mma_f16_m16n8k16(sc0, a0, a1, a2, a3, b0, b1);
            const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&Ks_w[(q_lane + 8) * kAStride + d + 2 * sub_lane]);
            const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&Ks_w[(q_lane + 8) * kAStride + d + 8 + 2 * sub_lane]);
            sq_mma_f16_m16n8k16(sc1, a0, a1, a2, a3, b2, b3);
        }
        sq_warp_lds_fence();  // ensure Ks_w reads finish before writing union member Vt_w

        // Pure in-register online softmax on SM80+: m16n8k16 fragments already align 4 threads per row!
        auto mask_sc = [&](int r, int t, float s) -> float {
            if (softcap > 0.0f) s = softcap * tanhf(s / softcap);
            return ((tok0 + t) < fe_row[r]) ? s : -INFINITY;
        };
        const int c_lo = 2 * sub_lane;
        const int c_hi = 8 + 2 * sub_lane;
        const float s0_0 = mask_sc(q_lane, c_lo, sc0[0]);
        const float s0_1 = mask_sc(q_lane, c_lo + 1, sc0[1]);
        const float s0_2 = mask_sc(q_lane, c_hi, sc1[0]);
        const float s0_3 = mask_sc(q_lane, c_hi + 1, sc1[1]);

        float rmax0 = fmaxf(fmaxf(s0_0, s0_1), fmaxf(s0_2, s0_3));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1, kWarp));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2, kWarp));
        const float m_new0 = fmaxf(m_row0, rmax0);
        const float cr0 = (m_row0 == -INFINITY || !isfinite(m_new0)) ? 0.0f : expf(m_row0 - m_new0);
        const float p0_0 = (s0_0 == -INFINITY || !isfinite(m_new0)) ? 0.0f : expf(s0_0 - m_new0);
        const float p0_1 = (s0_1 == -INFINITY || !isfinite(m_new0)) ? 0.0f : expf(s0_1 - m_new0);
        const float p0_2 = (s0_2 == -INFINITY || !isfinite(m_new0)) ? 0.0f : expf(s0_2 - m_new0);
        const float p0_3 = (s0_3 == -INFINITY || !isfinite(m_new0)) ? 0.0f : expf(s0_3 - m_new0);
        float psum0 = (p0_0 + p0_1) + (p0_2 + p0_3);
        psum0 += __shfl_xor_sync(0xffffffffu, psum0, 1, kWarp);
        psum0 += __shfl_xor_sync(0xffffffffu, psum0, 2, kWarp);
        l_row0 = l_row0 * cr0 + psum0;
        m_row0 = m_new0;

        const float s1_0 = mask_sc(q_lane + 8, c_lo, sc0[2]);
        const float s1_1 = mask_sc(q_lane + 8, c_lo + 1, sc0[3]);
        const float s1_2 = mask_sc(q_lane + 8, c_hi, sc1[2]);
        const float s1_3 = mask_sc(q_lane + 8, c_hi + 1, sc1[3]);

        float rmax1 = fmaxf(fmaxf(s1_0, s1_1), fmaxf(s1_2, s1_3));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1, kWarp));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2, kWarp));
        const float m_new1 = fmaxf(m_row1, rmax1);
        const float cr1 = (m_row1 == -INFINITY || !isfinite(m_new1)) ? 0.0f : expf(m_row1 - m_new1);
        const float p1_0 = (s1_0 == -INFINITY || !isfinite(m_new1)) ? 0.0f : expf(s1_0 - m_new1);
        const float p1_1 = (s1_1 == -INFINITY || !isfinite(m_new1)) ? 0.0f : expf(s1_1 - m_new1);
        const float p1_2 = (s1_2 == -INFINITY || !isfinite(m_new1)) ? 0.0f : expf(s1_2 - m_new1);
        const float p1_3 = (s1_3 == -INFINITY || !isfinite(m_new1)) ? 0.0f : expf(s1_3 - m_new1);
        float psum1 = (p1_0 + p1_1) + (p1_2 + p1_3);
        psum1 += __shfl_xor_sync(0xffffffffu, psum1, 1, kWarp);
        psum1 += __shfl_xor_sync(0xffffffffu, psum1, 2, kWarp);
        l_row1 = l_row1 * cr1 + psum1;
        m_row1 = m_new1;

#pragma unroll
        for (int dt = 0; dt < kVDTiles; ++dt) {
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                O[dt][sub][0] *= cr0;
                O[dt][sub][1] *= cr0;
                O[dt][sub][2] *= cr1;
                O[dt][sub][3] *= cr1;
            }
        }
        const uint32_t pa0 = sq_pack_f16x2(p0_0, p0_1);
        const uint32_t pa1 = sq_pack_f16x2(p1_0, p1_1);
        const uint32_t pa2 = sq_pack_f16x2(p0_2, p0_3);
        const uint32_t pa3 = sq_pack_f16x2(p1_2, p1_3);
#endif

        // 4 & 5. Unpack + 4x4-transpose V chunks into Vt_w and execute O += P * V with compile-time O[] indexing
        // so LLVM/NVVM SROA keeps O[0..kVDTiles-1] strictly in VGPRs (0 bytes scratch!).
        if constexpr (kEarlyPrefetchV) {
            store_v_chunk(v_dm0, v_qs0, 0, fast_v0);
        } else {
            stream_v_chunk(tok0, 0, fast_v0);
        }
        sq_warp_lds_fence();

#if SQ_WMMA_GFX11
#pragma unroll
        for (int dt = 0; dt < kVChunkTiles; ++dt) {
            if (dt < v_tiles) {
                const sq_wmma_h16 vb = sq_wmma_ld_h16(&Vt_w[(dt * 16 + l16) * kPStride]);
                O[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vb, O[dt]);
            }
        }
#elif SQ_WMMA_CUDA_SM80
#pragma unroll
        for (int dt = 0; dt < kVChunkTiles; ++dt) {
            if (dt < v_tiles) {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int col_base = dt * 16 + sub * 8;
                    const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(
                        &Vt_w[(col_base + q_lane) * kPStride + 2 * sub_lane]);
                    const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(
                        &Vt_w[(col_base + q_lane) * kPStride + 8 + 2 * sub_lane]);
                    sq_mma_f16_m16n8k16(O[dt][sub], pa0, pa1, pa2, pa3, vb0, vb1);
                }
            }
        }
#endif
        sq_warp_lds_fence();

        if constexpr (MaxVDim > kVChunkDim) {
            static_assert(MaxVDim == 2 * kVChunkDim, "Expected 2 V chunks when MaxVDim > kVChunkDim");
            constexpr int kChunkTile0 = kVChunkTiles;
            if (v_tiles > kChunkTile0) {
                constexpr int kBBase = (kChunkTile0 * 16) / 32;
                constexpr int kColBaseChunk = kChunkTile0 * 16;
                const bool full_chunk = (v_dim >= kColBaseChunk + kVChunkDim && v_blks >= kBBase + kVChunkBlks);
                if constexpr (kEarlyPrefetchV) {
                    uint32_t v_dmc[kFastVChunkSteps];
                    uint32_t v_qsc[kFastVChunkSteps];
                    prefetch_v_chunk(tok0, kBBase, full_chunk, v_dmc, v_qsc);
                    store_v_chunk(v_dmc, v_qsc, kBBase, full_chunk);
                } else {
                    stream_v_chunk(tok0, kBBase, full_chunk);
                }
                sq_warp_lds_fence();

#if SQ_WMMA_GFX11
#pragma unroll
                for (int rdt = 0; rdt < kVChunkTiles; ++rdt) {
                    if (kChunkTile0 + rdt < v_tiles) {
                        const sq_wmma_h16 vb = sq_wmma_ld_h16(&Vt_w[(rdt * 16 + l16) * kPStride]);
                        O[kChunkTile0 + rdt] =
                            __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vb, O[kChunkTile0 + rdt]);
                    }
                }
#elif SQ_WMMA_CUDA_SM80
#pragma unroll
                for (int rdt = 0; rdt < kVChunkTiles; ++rdt) {
                    if (kChunkTile0 + rdt < v_tiles) {
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            const int col_rel = rdt * 16 + sub * 8;
                            const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(
                                &Vt_w[(col_rel + q_lane) * kPStride + 2 * sub_lane]);
                            const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(
                                &Vt_w[(col_rel + q_lane) * kPStride + 8 + 2 * sub_lane]);
                            sq_mma_f16_m16n8k16(O[kChunkTile0 + rdt][sub], pa0, pa1, pa2, pa3, vb0, vb1);
                        }
                    }
                }
#endif
                sq_warp_lds_fence();
            }
        }
    };

    const int ref_fi = route_ref_fi[(size_t) fi * n_kv + hk];
    const size_t rfhk = (size_t) ref_fi * n_kv + hk;
    const int horizon_pages = routed_horizon_pages[rfhk];
    const int anc_pages = min(anchor_pages, horizon_pages);
    const int n_sel = n_sel_all[rfhk];
    const int32_t* sel_pages = sel_pages_all + rfhk * kMaxTopKPages;
    const int bridge_end_pages = (max_fe_tile + kPageTokens - 1) / kPageTokens;
    const int bridge_pages = max(0, bridge_end_pages - horizon_pages);
    const int total_gather_pages = anc_pages + n_sel + bridge_pages;

    for (int idx = global_w; idx < total_gather_pages; idx += total_w) {
        int pid;
        if (idx < anc_pages) {
            pid = idx;
        } else if (idx < anc_pages + n_sel) {
            pid = sel_pages[idx - anc_pages];
        } else {
            pid = horizon_pages + (idx - anc_pages - n_sel);
        }
        attend_page(pid);
    }

    // Per-semantic-cluster Barnes-Hut C1v 2nd-order cumulant tail compensation in exact FP32.
    if (committed_pages >= kBootstrapPages && cluster_counts != nullptr) {
        __syncthreads();
        float* Qf = reinterpret_cast<float*>(kv_w);
        for (int idx4 = tid; idx4 < kTileM * kMaxKDim4; idx4 += kBlockThreads) {
            const int r = idx4 / kMaxKDim4;
            const int col = (idx4 % kMaxKDim4) * 4;
            float4 q4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (qi_row[r] >= 0 && col < k_dim) {
                q4 = *reinterpret_cast<const float4*>(
                    q_span + ((size_t) qi_row[r] * n_head + hq_row[r]) * (size_t) k_dim + col);
                q4.x *= scale;
                q4.y *= scale;
                q4.z *= scale;
                q4.w *= scale;
            }
            *reinterpret_cast<float4*>(&Qf[r * MaxKDim + col]) = q4;
        }
        __syncthreads();

        const uint32_t* sel_cc = sel_cluster_counts_all + rfhk * kNumClusters;
        const bool valid0 = (qi_row[q_lane] >= 0 && fe_row[q_lane] > 0);
        const bool valid1 = (qi_row[q_lane + 8] >= 0 && fe_row[q_lane + 8] > 0);

        for (int m = global_w; m < kNumClusters; m += total_w) {
            const int tot_p = cluster_counts[hk * kNumClusters + m];
            const int sel_p = (int) sel_cc[m];
            if (tot_p <= sel_p) continue;

            const float log_u = logf((float) ((tot_p - sel_p) * kPageTokens));
            const float* km = cluster_k_mean + ((size_t) hk * kNumClusters + m) * k_dim;
            const float* kv_var = cluster_k_var + ((size_t) hk * kNumClusters + m) * k_dim;
            const float* vm = cluster_v_mean + ((size_t) hk * kNumClusters + m) * v_dim;

            float mu0 = 0.0f, var0 = 0.0f;
            float mu1 = 0.0f, var1 = 0.0f;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
            for (int d = sub_lane * 4; d < k_dim; d += 16) {
                const float4 km4 = *reinterpret_cast<const float4*>(&km[d]);
                const float4 kv4 = *reinterpret_cast<const float4*>(&kv_var[d]);
                if (valid0) {
                    const float4 q0 = *reinterpret_cast<const float4*>(&Qf[q_lane * MaxKDim + d]);
                    mu0 += (q0.x * km4.x + q0.y * km4.y) + (q0.z * km4.z + q0.w * km4.w);
                    var0 += ((q0.x * q0.x) * kv4.x + (q0.y * q0.y) * kv4.y) +
                            ((q0.z * q0.z) * kv4.z + (q0.w * q0.w) * kv4.w);
                }
                if (valid1) {
                    const float4 q1 = *reinterpret_cast<const float4*>(&Qf[(q_lane + 8) * MaxKDim + d]);
                    mu1 += (q1.x * km4.x + q1.y * km4.y) + (q1.z * km4.z + q1.w * km4.w);
                    var1 += ((q1.x * q1.x) * kv4.x + (q1.y * q1.y) * kv4.y) +
                            ((q1.z * q1.z) * kv4.z + (q1.w * q1.w) * kv4.w);
                }
            }
            mu0 += __shfl_xor_sync(0xffffffffu, mu0, 1, kWarp);
            mu0 += __shfl_xor_sync(0xffffffffu, mu0, 2, kWarp);
            var0 += __shfl_xor_sync(0xffffffffu, var0, 1, kWarp);
            var0 += __shfl_xor_sync(0xffffffffu, var0, 2, kWarp);

            mu1 += __shfl_xor_sync(0xffffffffu, mu1, 1, kWarp);
            mu1 += __shfl_xor_sync(0xffffffffu, mu1, 2, kWarp);
            var1 += __shfl_xor_sync(0xffffffffu, var1, 1, kWarp);
            var1 += __shfl_xor_sync(0xffffffffu, var1, 2, kWarp);

            auto c1v_step = [&](bool ok, float mu_s, float var_s, float& m_r, float& l_r, float& alpha, float& beta) {
                if (!ok) {
                    alpha = 1.0f;
                    beta = 0.0f;
                    return;
                }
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
                const float m_new = fmaxf(m_r, lz);
                alpha = (m_r == -INFINITY) ? 0.0f : expf(m_r - m_new);
                beta = expf(lz - m_new);
                l_r = l_r * alpha + beta;
                m_r = m_new;
            };

            float alpha0, beta0, alpha1, beta1;
            c1v_step(valid0, mu0, var0, m_row0, l_row0, alpha0, beta0);
            c1v_step(valid1, mu1, var1, m_row1, l_row1, alpha1, beta1);

#if SQ_WMMA_GFX11
            if (sub_lane == 0) {
                corr_ws[w][q_lane] = alpha0;
                beta_ws[w][q_lane] = beta0;
                corr_ws[w][q_lane + 8] = alpha1;
                beta_ws[w][q_lane + 8] = beta1;
            }
            sq_warp_lds_fence();
#pragma unroll
            for (int dt = 0; dt < kVDTiles; ++dt) {
                if (dt < v_tiles) {
                    const int col = dt * 16 + l16;
                    const float vv = (col < v_dim) ? vm[col] : 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int r = 2 * i + hi;
                        O[dt][i] = O[dt][i] * corr_ws[w][r] + beta_ws[w][r] * vv;
                    }
                }
            }
            sq_warp_lds_fence();
#elif SQ_WMMA_CUDA_SM80
#pragma unroll
            for (int dt = 0; dt < kVDTiles; ++dt) {
                if (dt < v_tiles) {
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int c0 = dt * 16 + sub * 8 + 2 * sub_lane;
                        const float vv0 = (c0 < v_dim) ? vm[c0] : 0.0f;
                        const float vv1 = (c0 + 1 < v_dim) ? vm[c0 + 1] : 0.0f;
                        O[dt][sub][0] = O[dt][sub][0] * alpha0 + beta0 * vv0;
                        O[dt][sub][1] = O[dt][sub][1] * alpha0 + beta0 * vv1;
                        O[dt][sub][2] = O[dt][sub][2] * alpha1 + beta1 * vv0;
                        O[dt][sub][3] = O[dt][sub][3] * alpha1 + beta1 * vv1;
                    }
                }
            }
#endif
        }
    }

    // Export warp-level (m, l) once into shared memory for cross-warp log-sum-exp reduction.
    __syncthreads();
    if (sub_lane == 0) {
        m_ws[w][q_lane] = m_row0;
        l_ws[w][q_lane] = l_row0;
        m_ws[w][q_lane + 8] = m_row1;
        l_ws[w][q_lane + 8] = l_row1;
    }
    __syncthreads();

    for (int rb = 0; rb < kTileM; rb += kOutRedRows) {
#if SQ_WMMA_GFX11
#pragma unroll
        for (int dt = 0; dt < kVDTiles; ++dt) {
            if (dt < v_tiles) {
                const int col = dt * 16 + l16;
                if (col < v_dim) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int r = 2 * i + hi;
                        if (r >= rb && r < rb + kOutRedRows) {
                            kv_w[w].OutRed[(r - rb) * MaxVDim + col] = O[dt][i];
                        }
                    }
                }
            }
        }
#elif SQ_WMMA_CUDA_SM80
#pragma unroll
        for (int dt = 0; dt < kVDTiles; ++dt) {
            if (dt < v_tiles) {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int c0 = dt * 16 + sub * 8 + 2 * sub_lane;
                    if (q_lane >= rb && q_lane < rb + kOutRedRows) {
                        if (c0 < v_dim) kv_w[w].OutRed[(q_lane - rb) * MaxVDim + c0] = O[dt][sub][0];
                        if (c0 + 1 < v_dim) kv_w[w].OutRed[(q_lane - rb) * MaxVDim + c0 + 1] = O[dt][sub][1];
                    }
                    if (q_lane + 8 >= rb && q_lane + 8 < rb + kOutRedRows) {
                        if (c0 < v_dim) kv_w[w].OutRed[(q_lane + 8 - rb) * MaxVDim + c0] = O[dt][sub][2];
                        if (c0 + 1 < v_dim) kv_w[w].OutRed[(q_lane + 8 - rb) * MaxVDim + c0 + 1] = O[dt][sub][3];
                    }
                }
            }
        }
#endif
        __syncthreads();

        for (int dr = 0; dr < kOutRedRows; ++dr) {
            const int r = rb + dr;
            if (qi_row[r] < 0) continue;
            const size_t row_idx = (size_t) sk * split_rows + (size_t) qi_row[r] * n_head + hq_row[r];
            float* dst_out = far_out_span + row_idx * (size_t) v_dim;
            float* dst_ml = far_ml_span + 2 * row_idx;

            float m_tot = -INFINITY;
#pragma unroll
            for (int wi = 0; wi < NWmmaWarps; ++wi) m_tot = fmaxf(m_tot, m_ws[wi][r]);

            if (!isfinite(m_tot)) {
                for (int d = tid; d < v_dim; d += kBlockThreads) dst_out[d] = 0.0f;
                if (tid == 0) {
                    dst_ml[0] = -INFINITY;
                    dst_ml[1] = 0.0f;
                }
            } else {
                float w_sc[NWmmaWarps];
                float l_tot = 0.0f;
#pragma unroll
                for (int wi = 0; wi < NWmmaWarps; ++wi) {
                    w_sc[wi] = (m_ws[wi][r] == -INFINITY) ? 0.0f : expf(m_ws[wi][r] - m_tot);
                    l_tot += l_ws[wi][r] * w_sc[wi];
                }
                const float norm = (split_k == 1) ? ((l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f) : 1.0f;
                for (int d = tid; d < v_dim; d += kBlockThreads) {
                    float acc = 0.0f;
#pragma unroll
                    for (int wi = 0; wi < NWmmaWarps; ++wi) {
                        acc += w_sc[wi] * kv_w[wi].OutRed[dr * MaxVDim + d];
                    }
                    dst_out[d] = acc * norm;
                }
                if (tid == 0) {
                    dst_ml[0] = m_tot;
                    dst_ml[1] = l_tot;
                }
            }
        }
        __syncthreads();
    }
#else
    (void) q_span; (void) k_q4; (void) v_q4; (void) cluster_counts; (void) cluster_k_mean;
    (void) cluster_k_var; (void) cluster_v_mean; (void) route_ref_fi; (void) routed_horizon_pages;
    (void) sel_pages_all; (void) n_sel_all; (void) sel_cluster_counts_all; (void) span_pos0;
    (void) n_queries_span; (void) local_window; (void) gpu_len; (void) max_gpu_tokens;
    (void) committed_pages; (void) n_head; (void) n_kv; (void) m_tiles_per_fhk; (void) k_dim;
    (void) v_dim; (void) k_blks; (void) v_blks; (void) anchor_pages; (void) split_k;
    (void) scale; (void) softcap; (void) uniform_horizon; (void) block_context_only;
    (void) d_at; (void) d_params; (void) far_out_span; (void) far_ml_span;
#endif
}

// Deterministic 0-ULP sequential split-K merge when optional workspace (d_split_out, d_split_ml) is supplied.
// 4 warps per CTA (1 warp per output row), vectorized float4 reads/writes.
__global__ void __launch_bounds__(4 * kWarp) subquad_wmma_reduce_splits_kernel(
    const float* __restrict__ split_out,  // unnormalized U_sk = sum_{i in sk} exp(s_i - m_sk) * v_i
    const float* __restrict__ split_ml,   // (m_sk, l_sk)
    int split_rows,
    int v_dim,
    int split_k,
    float* __restrict__ far_out,
    float* __restrict__ far_ml
) {
    const int warp_id = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int row = (int) blockIdx.x * 4 + warp_id;
    if (row >= split_rows) return;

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
    const int v_dim4 = v_dim >> 2;
    if (!isfinite(m_tot)) {
        for (int d4 = lane; d4 < v_dim4; d4 += kWarp) {
            reinterpret_cast<float4*>(dst_out)[d4] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if (lane == 0) {
            dst_ml[0] = -INFINITY;
            dst_ml[1] = 0.0f;
        }
        return;
    }

    float sc[kMaxSplitK];
    float l_tot = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        sc[sk] = (isfinite(ms[sk]) && ls[sk] > 0.0f) ? expf(ms[sk] - m_tot) : 0.0f;
        l_tot += ls[sk] * sc[sk];
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    for (int d4 = lane; d4 < v_dim4; d4 += kWarp) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int sk = 0; sk < split_k; ++sk) {
            const float w = sc[sk];
            if (w > 0.0f) {
                const float4 u = reinterpret_cast<const float4*>(
                    split_out + ((size_t) sk * split_rows + row) * v_dim)[d4];
                acc.x += w * u.x;
                acc.y += w * u.y;
                acc.z += w * u.z;
                acc.w += w * u.w;
            }
        }
        acc.x *= inv_l;
        acc.y *= inv_l;
        acc.z *= inv_l;
        acc.w *= inv_l;
        reinterpret_cast<float4*>(dst_out)[d4] = acc;
    }
    if (lane == 0) {
        dst_ml[0] = m_tot;
        dst_ml[1] = l_tot;
    }
}

namespace detail {

template <int MaxKDim, int MaxVDim>
inline void dispatch_subquad_wmma_kv(
    dim3 wgrid,
    int total_ctas,
    cudaStream_t stream,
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
    int n_queries_span,
    int local_window,
    int gpu_len,
    int max_gpu_tokens,
    int committed_pages,
    int n_head,
    int n_kv,
    int m_tiles,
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
    const long long* d_at,
    const SqDeviceStepParams* d_params,
    float* dst_out,
    float* dst_ml
) {
    if constexpr (MaxKDim <= 128 && MaxVDim <= 128) {
        if (total_ctas <= 48) {
            subquad_attend_far_wmma_kernel<MaxKDim, MaxVDim, 8><<<wgrid, 8 * kWarp, 0, stream>>>(
                q_span, k_q4, v_q4,
                cluster_counts, cluster_k_mean, cluster_k_var, cluster_v_mean,
                route_ref_fi, routed_horizon_pages,
                sel_pages_all, n_sel_all, sel_cluster_counts_all,
                span_pos0, n_queries_span, local_window, gpu_len, max_gpu_tokens, committed_pages,
                n_head, n_kv, m_tiles, k_dim, v_dim, k_blks, v_blks,
                anchor_pages, split_k, scale, softcap, uniform_horizon, block_context_only,
                d_at, d_params, dst_out, dst_ml);
            return;
        }
    }
    subquad_attend_far_wmma_kernel<MaxKDim, MaxVDim, 4><<<wgrid, 4 * kWarp, 0, stream>>>(
        q_span, k_q4, v_q4,
        cluster_counts, cluster_k_mean, cluster_k_var, cluster_v_mean,
        route_ref_fi, routed_horizon_pages,
        sel_pages_all, n_sel_all, sel_cluster_counts_all,
        span_pos0, n_queries_span, local_window, gpu_len, max_gpu_tokens, committed_pages,
        n_head, n_kv, m_tiles, k_dim, v_dim, k_blks, v_blks,
        anchor_pages, split_k, scale, softcap, uniform_horizon, block_context_only,
        d_at, d_params, dst_out, dst_ml);
}

template <int MaxKDim>
inline void dispatch_subquad_wmma_k(
    dim3 wgrid,
    int total_ctas,
    cudaStream_t stream,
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
    int n_queries_span,
    int local_window,
    int gpu_len,
    int max_gpu_tokens,
    int committed_pages,
    int n_head,
    int n_kv,
    int m_tiles,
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
    const long long* d_at,
    const SqDeviceStepParams* d_params,
    float* dst_out,
    float* dst_ml
) {
    if (v_dim <= 64) {
        dispatch_subquad_wmma_kv<MaxKDim, 64>(
            wgrid, total_ctas, stream, q_span, k_q4, v_q4,
            cluster_counts, cluster_k_mean, cluster_k_var, cluster_v_mean,
            route_ref_fi, routed_horizon_pages, sel_pages_all, n_sel_all, sel_cluster_counts_all,
            span_pos0, n_queries_span, local_window, gpu_len, max_gpu_tokens, committed_pages,
            n_head, n_kv, m_tiles, k_dim, v_dim, k_blks, v_blks,
            anchor_pages, split_k, scale, softcap, uniform_horizon, block_context_only,
            d_at, d_params, dst_out, dst_ml);
    } else if (v_dim <= 128) {
        dispatch_subquad_wmma_kv<MaxKDim, 128>(
            wgrid, total_ctas, stream, q_span, k_q4, v_q4,
            cluster_counts, cluster_k_mean, cluster_k_var, cluster_v_mean,
            route_ref_fi, routed_horizon_pages, sel_pages_all, n_sel_all, sel_cluster_counts_all,
            span_pos0, n_queries_span, local_window, gpu_len, max_gpu_tokens, committed_pages,
            n_head, n_kv, m_tiles, k_dim, v_dim, k_blks, v_blks,
            anchor_pages, split_k, scale, softcap, uniform_horizon, block_context_only,
            d_at, d_params, dst_out, dst_ml);
    } else {
        dispatch_subquad_wmma_kv<MaxKDim, 256>(
            wgrid, total_ctas, stream, q_span, k_q4, v_q4,
            cluster_counts, cluster_k_mean, cluster_k_var, cluster_v_mean,
            route_ref_fi, routed_horizon_pages, sel_pages_all, n_sel_all, sel_cluster_counts_all,
            span_pos0, n_queries_span, local_window, gpu_len, max_gpu_tokens, committed_pages,
            n_head, n_kv, m_tiles, k_dim, v_dim, k_blks, v_blks,
            anchor_pages, split_k, scale, softcap, uniform_horizon, block_context_only,
            d_at, d_params, dst_out, dst_ml);
    }
}

}  // namespace detail

// Host dispatch helper for SubQuad hardware matrix-core block-sparse Q4_1 page gather.
// Accepts any structural-equivalent Q4BlockT (20B) and StepParamsPtrT (nullptr or 16B SqDeviceStepParams*).
// Returns true when dispatched on WMMA/MMA tensor cores, or false when caller should fall back to scalar FP32.
template <typename Q4BlockT, typename StepParamsPtrT = std::nullptr_t>
inline bool launch_subquad_attend_far_wmma(
    bool wmma_supported,
    const float* q_span,
    const Q4BlockT* k_q4,
    const Q4BlockT* v_q4,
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
    float softcap,
    bool uniform_horizon,
    bool block_context_only,
    const long long* d_at,
    StepParamsPtrT d_params,
    float* far_out_span,
    float* far_ml_span,
    cudaStream_t stream = nullptr,
    float* d_split_out = nullptr,
    float* d_split_ml = nullptr
) {
    static_assert(sizeof(Q4BlockT) == sizeof(SqQ4Block), "Q4BlockT must match 20-byte SqQ4Block layout");
    if constexpr (!std::is_same_v<std::decay_t<StepParamsPtrT>, std::nullptr_t>) {
        static_assert(std::is_pointer_v<std::decay_t<StepParamsPtrT>>, "d_params must be a pointer or nullptr");
        using Pointee = std::remove_cv_t<std::remove_pointer_t<std::decay_t<StepParamsPtrT>>>;
        static_assert(sizeof(Pointee) == sizeof(SqDeviceStepParams),
                      "d_params pointee must match 16-byte SqDeviceStepParams layout");
    }

    if (!wmma_supported) return false;
    if (n_queries_span <= 0 || n_kv <= 0 || n_head <= 0 || (n_head % n_kv) != 0) return false;
    if (k_dim <= 0 || k_dim > 256 || v_dim <= 0 || v_dim > 256) return false;
    if ((k_dim % 16) != 0 || (v_dim % 16) != 0) return false;

    const int group_size = n_head / n_kv;
    if ((int64_t) n_queries_span * (int64_t) group_size < 8) return false;

    const int n_fine = (n_queries_span + kFineGran - 1) / kFineGran;
    const int max_fi_q = std::min(n_queries_span, kFineGran);
    const int m_tiles = (max_fi_q * group_size + kTileM - 1) / kTileM;
    const int base_ctas = n_kv * m_tiles * n_fine;

    const int split_cta_thresh = (k_dim <= 128 && v_dim <= 128) ? 32 : 48;
    int split_k = 1;
    if (d_split_out != nullptr && d_split_ml != nullptr &&
        n_queries_span <= kMaxSplitQueries && base_ctas < split_cta_thresh) {
        split_k = std::min(kMaxSplitK, std::max(1, 64 / std::max(1, base_ctas)));
    }

    const int total_ctas = base_ctas * split_k;
    const dim3 wgrid((unsigned) (n_kv * m_tiles), (unsigned) n_fine, (unsigned) split_k);
    float* dst_out = (split_k == 1) ? far_out_span : d_split_out;
    float* dst_ml = (split_k == 1) ? far_ml_span : d_split_ml;

    const auto* k_ptr = reinterpret_cast<const SqQ4Block*>(k_q4);
    const auto* v_ptr = reinterpret_cast<const SqQ4Block*>(v_q4);
    const SqDeviceStepParams* params_ptr = nullptr;
    if constexpr (!std::is_same_v<std::decay_t<StepParamsPtrT>, std::nullptr_t>) {
        params_ptr = reinterpret_cast<const SqDeviceStepParams*>(d_params);
    }

    if (k_dim <= 64) {
        detail::dispatch_subquad_wmma_k<64>(
            wgrid, total_ctas, stream, q_span, k_ptr, v_ptr,
            cluster_counts, cluster_k_mean, cluster_k_var, cluster_v_mean,
            route_ref_fi, routed_horizon_pages, sel_pages_all, n_sel_all, sel_cluster_counts_all,
            span_pos0, n_queries_span, local_window, gpu_len, max_gpu_tokens, committed_pages,
            n_head, n_kv, m_tiles, k_dim, v_dim, k_blks, v_blks,
            anchor_pages, split_k, scale, softcap, uniform_horizon, block_context_only,
            d_at, params_ptr, dst_out, dst_ml);
    } else if (k_dim <= 128) {
        detail::dispatch_subquad_wmma_k<128>(
            wgrid, total_ctas, stream, q_span, k_ptr, v_ptr,
            cluster_counts, cluster_k_mean, cluster_k_var, cluster_v_mean,
            route_ref_fi, routed_horizon_pages, sel_pages_all, n_sel_all, sel_cluster_counts_all,
            span_pos0, n_queries_span, local_window, gpu_len, max_gpu_tokens, committed_pages,
            n_head, n_kv, m_tiles, k_dim, v_dim, k_blks, v_blks,
            anchor_pages, split_k, scale, softcap, uniform_horizon, block_context_only,
            d_at, params_ptr, dst_out, dst_ml);
    } else {
        detail::dispatch_subquad_wmma_k<256>(
            wgrid, total_ctas, stream, q_span, k_ptr, v_ptr,
            cluster_counts, cluster_k_mean, cluster_k_var, cluster_v_mean,
            route_ref_fi, routed_horizon_pages, sel_pages_all, n_sel_all, sel_cluster_counts_all,
            span_pos0, n_queries_span, local_window, gpu_len, max_gpu_tokens, committed_pages,
            n_head, n_kv, m_tiles, k_dim, v_dim, k_blks, v_blks,
            anchor_pages, split_k, scale, softcap, uniform_horizon, block_context_only,
            d_at, params_ptr, dst_out, dst_ml);
    }

    if (split_k > 1) {
        const int split_rows = n_queries_span * n_head;
        const int red_blocks = (split_rows + 3) / 4;
        subquad_wmma_reduce_splits_kernel<<<red_blocks, 4 * kWarp, 0, stream>>>(
            d_split_out, d_split_ml, split_rows, v_dim, split_k, far_out_span, far_ml_span);
    }

    return true;
}

#endif  // defined(__CUDACC__) || defined(__HIPCC__)

}  // namespace strata::poly::subquad_wmma

namespace strata::poly {
using subquad_wmma::query_subquad_wmma_supported;
#if defined(__CUDACC__) || defined(__HIPCC__)
using subquad_wmma::launch_subquad_attend_far_wmma;
#endif
}  // namespace strata::poly
