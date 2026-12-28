// src/poly/subquad_clsa.cuh - Conservative Cross-Layer Beam & Shortlist Sharing (CLSA 2-layer pairs)
// for Polystrata's SubQuad S2 subquadratic attention engine ("You Only Index Once"):
// 1. Generalized model-agnostic 2-layer pair planner (build_clsa_pair_plan) pairing adjacent non-draft
//    SubQuad layers (2k, 2k+1) with matching (n_head, n_kv) geometry and 0 < il[2k+1] - il[2k] <= max_layer_gap
//    (default max_layer_gap = 2, overridable via STRATA_SUBQUAD_CLSA=0|1|gap=<N>).
// 2. Deterministic zero-barrier bitmask scan + leader shortlist emission (gpu_route_leaves_clsa_leader_kernel)
//    emitting a sorted 4x over-provisioned candidate page-ID shortlist (up to 256 pages = 4,096 tokens) and
//    selecting the leader's own top_k directly from shared memory with zero redundant HBM scans.
// 3. Dedicated fast LDS-resident follower leaf router (gpu_route_leaves_clsa_follower_kernel) that skips
//    Level-0 256-cluster beam search and Level-1 full-history page_cluster scanning completely, safely
//    resolves adaptive g=64->16 sub-block splits via leader_route_ref_fi, re-scores shortlisted page IDs +
//    uncommitted causal tail in a single HBM page-envelope pass with the follower's OWN projected query and
//    page envelopes, accumulates Barnes-Hut C1v cluster counts in LDS on the follower's OWN page_cluster,
//    and guarantees 0-ULP bit-exact determinism between eager execution and CUDA/HIP Graph capture.
#pragma once

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#include <cuda_runtime.h>
#endif

namespace strata::poly::clsa {

constexpr int kClsaWarp = 32;
constexpr int kClsaPageTokens = 16;
constexpr int kClsaMaxDIdx = 64;
constexpr int kClsaNumClusters = 256;
constexpr int kClsaBootstrapPages = 256;      // 4,096 tokens
constexpr int kClsaCommitBlockPages = 64;     // 1,024 tokens
constexpr int kClsaCoarseGran = 64;
constexpr int kClsaFineGran = 16;             // 4 fine sub-blocks per 64-query coarse block
constexpr float kClsaLeaderOverlapThresh = 0.85f;
constexpr float kClsaFollowerMergeCosThresh = 0.90f;
constexpr int kClsaMaxTopKPages = 256;
constexpr int kClsaSmemCandCap = 512;         // 256 shortlisted pages + up to 256 uncommitted tail pages in LDS
constexpr int kClsaRawScoreSmemCap = 4096;    // caches Pass-1 GQA scores in LDS so Pass 2 does 0 HBM page reads!
constexpr int kClsaDefaultMaxLayerGap = 2;
constexpr int kClsaDefaultGroupSize = 2;
constexpr int kClsaMaxGroupSize = 8;

struct ClsaConfig {
    bool enabled = true;
    int max_layer_gap = kClsaDefaultMaxLayerGap;
    int group_size = kClsaDefaultGroupSize;
};

struct ClsaLayerDesc {
    int n_head = 0;
    int n_kv = 0;
    int host_il = -1;      // host transformer block index (>= 0 when registered)
    bool is_draft = false; // true for MTP / DFlash2 draft layers (never paired)
};

struct ClsaPairPlan {
    std::vector<int> leader_of;        // leader sq_layer index if follower, else -1
    std::vector<int> follower_of;      // follower sq_layer index if leader, else -1
    std::vector<uint8_t> has_follower; // 1 if leader of a pair, else 0
    int num_pairs = 0;
};

// Binary-compatible with SubQuadGpuPool's SqDeviceStepParams for CUDA/HIP Graph capture & replay.
struct alignas(16) ClsaStepParams {
    int32_t committed_pages;
    int32_t eff_anchors;
    int32_t dyn_beam;
    int32_t eff_top_k;
};
static_assert(sizeof(ClsaStepParams) == 16 && alignof(ClsaStepParams) == 16,
              "ClsaStepParams must match SqDeviceStepParams layout");

// Tracks the leader call that populated d_clsa_{leader_ref_fi,pages,n} so multi-span epoch-crossing
// prefill batches neither overwrite active span slots nor falsely disable CLSA after leader sync_commits_to.
struct ClsaShortlistStamp {
    int seq_id = -1;
    int leader_sq = -1;
    int64_t pos = -1;
    int n = 0;
    int local_window = -1;
    int leader_len = -1;
    bool uniform_horizon = false;
    bool block_context_only = false;

    void reset() noexcept {
        seq_id = -1;
        leader_sq = -1;
        pos = -1;
        n = 0;
        local_window = -1;
        leader_len = -1;
        uniform_horizon = false;
        block_context_only = false;
    }

    void record_leader(
        int seq,
        int sq_layer,
        int64_t q_pos,
        int n_q,
        int win,
        int len,
        bool unif,
        bool blk_ctx
    ) noexcept {
        seq_id = seq;
        leader_sq = sq_layer;
        pos = q_pos;
        n = n_q;
        local_window = win;
        leader_len = len;
        uniform_horizon = unif;
        block_context_only = blk_ctx;
    }

    bool matches_follower(
        int seq,
        int expected_leader_sq,
        int64_t q_pos,
        int n_q,
        int win,
        int follower_len,
        bool unif,
        bool blk_ctx
    ) const noexcept {
        return seq_id == seq &&
               leader_sq == expected_leader_sq &&
               pos == q_pos &&
               n == n_q &&
               local_window == win &&
               leader_len == follower_len &&
               uniform_horizon == unif &&
               block_context_only == blk_ctx;
    }
};

inline bool clsa_ieq_ascii(const char* a, size_t n, const char* lit) noexcept {
    size_t i = 0;
    for (; i < n && lit[i] != '\0'; ++i) {
        const unsigned char ca = static_cast<unsigned char>(a[i]);
        const unsigned char cb = static_cast<unsigned char>(lit[i]);
        if (std::tolower(ca) != std::tolower(cb)) return false;
    }
    return i == n && lit[i] == '\0';
}

inline bool clsa_iprefix_ascii(const char* a, size_t n, const char* pref, size_t pref_len) noexcept {
    if (n < pref_len) return false;
    for (size_t i = 0; i < pref_len; ++i) {
        const unsigned char ca = static_cast<unsigned char>(a[i]);
        const unsigned char cb = static_cast<unsigned char>(pref[i]);
        if (std::tolower(ca) != std::tolower(cb)) return false;
    }
    return true;
}

// Parses STRATA_SUBQUAD_CLSA=0|1|gap=<N>|group=<N> (also accepts comma-separated combinations
// such as group=4,gap=2 and off/false, on/true/auto, force/all).
inline ClsaConfig parse_clsa_env_str(const char* raw) noexcept {
    ClsaConfig cfg{};
    if (!raw) return cfg;

    auto parse_pos_int = [](const char* p, const char* end, int64_t& out) noexcept -> bool {
        while (p < end && std::isspace(static_cast<unsigned char>(*p))) ++p;
        if (p == end) return false;
        bool neg = false;
        if (*p == '+' || *p == '-') {
            neg = (*p == '-');
            ++p;
        }
        if (p == end) return false;
        int64_t acc = 0;
        for (; p < end; ++p) {
            if (!std::isdigit(static_cast<unsigned char>(*p))) return false;
            acc = acc * 10 + (*p - '0');
            if (acc > static_cast<int64_t>(INT_MAX)) acc = static_cast<int64_t>(INT_MAX);
        }
        out = neg ? -acc : acc;
        return true;
    };

    const char* cur = raw;
    while (*cur != '\0') {
        const char* sep = cur;
        while (*sep != '\0' && *sep != ',') ++sep;
        const char* tok = cur;
        const char* tok_end = sep;
        while (tok < tok_end && std::isspace(static_cast<unsigned char>(*tok))) ++tok;
        while (tok_end > tok && std::isspace(static_cast<unsigned char>(tok_end[-1]))) --tok_end;
        const size_t len = static_cast<size_t>(tok_end - tok);
        if (len > 0) {
            if (clsa_ieq_ascii(tok, len, "0") || clsa_ieq_ascii(tok, len, "off") ||
                clsa_ieq_ascii(tok, len, "false") || clsa_ieq_ascii(tok, len, "no")) {
                cfg.enabled = false;
                cfg.max_layer_gap = 0;
            } else if (clsa_ieq_ascii(tok, len, "1") || clsa_ieq_ascii(tok, len, "on") ||
                       clsa_ieq_ascii(tok, len, "true") || clsa_ieq_ascii(tok, len, "yes") ||
                       clsa_ieq_ascii(tok, len, "auto") || clsa_ieq_ascii(tok, len, "default")) {
                cfg.enabled = true;
                cfg.max_layer_gap = kClsaDefaultMaxLayerGap;
                cfg.group_size = kClsaDefaultGroupSize;
            } else if (clsa_ieq_ascii(tok, len, "force") || clsa_ieq_ascii(tok, len, "all")) {
                cfg.enabled = true;
                cfg.max_layer_gap = INT_MAX;
            } else if (clsa_iprefix_ascii(tok, len, "gap=", 4)) {
                int64_t acc = 0;
                if (parse_pos_int(tok + 4, tok_end, acc)) {
                    if (acc <= 0) {
                        cfg.enabled = false;
                        cfg.max_layer_gap = 0;
                    } else {
                        cfg.enabled = true;
                        cfg.max_layer_gap = static_cast<int>(acc);
                    }
                }
            } else if (clsa_iprefix_ascii(tok, len, "group=", 6)) {
                int64_t acc = 0;
                if (parse_pos_int(tok + 6, tok_end, acc)) {
                    if (acc <= 1) {
                        cfg.enabled = false;
                        cfg.group_size = 1;
                    } else {
                        cfg.enabled = true;
                        cfg.group_size = static_cast<int>(
                            std::min<int64_t>(acc, static_cast<int64_t>(kClsaMaxGroupSize)));
                    }
                }
            }
        }
        cur = (*sep == ',') ? (sep + 1) : sep;
    }
    return cfg;
}

inline ClsaConfig parse_clsa_env() noexcept {
    return parse_clsa_env_str(std::getenv("STRATA_SUBQUAD_CLSA"));
}

// Groups consecutive non-draft SubQuad layers into disjoint (leader, follower...) groups of up to
// cfg.group_size layers (default 2 = conservative 2-layer pairs; opt-in 4 = 4-layer groups) when:
//   1. Neither layer is an MTP / DFlash2 draft layer (is_draft == false).
//   2. GQA geometry matches: n_head > 0, n_kv > 0, n_head % n_kv == 0, and (n_head, n_kv) equal.
//   3. Consecutive transformer block indices satisfy 0 < il[l] - il[l-1] <= max_layer_gap.
inline ClsaPairPlan build_clsa_pair_plan(
    const ClsaLayerDesc* layers,
    int num_layers,
    ClsaConfig cfg = parse_clsa_env()
) {
    ClsaPairPlan plan{};
    if (num_layers <= 0) return plan;
    plan.leader_of.assign(static_cast<size_t>(num_layers), -1);
    plan.follower_of.assign(static_cast<size_t>(num_layers), -1);
    plan.has_follower.assign(static_cast<size_t>(num_layers), 0);

    const int max_group = std::max(1, std::min(cfg.group_size, kClsaMaxGroupSize));
    if (!layers || !cfg.enabled || cfg.max_layer_gap <= 0 || max_group < 2 || num_layers < 2) {
        return plan;
    }

    int cur_leader = -1;
    int cur_count = 0;
    for (int l = 0; l < num_layers; ++l) {
        const ClsaLayerDesc& cur = layers[l];
        const bool cur_valid = !cur.is_draft && cur.n_head > 0 && cur.n_kv > 0 &&
                               (cur.n_head % cur.n_kv) == 0 && cur.host_il >= 0;
        if (!cur_valid) {
            cur_leader = -1;
            cur_count = 0;
            continue;
        }
        if (cur_leader >= 0 && cur_count < max_group && l > 0) {
            const ClsaLayerDesc& prev = layers[l - 1];
            const int64_t gap = static_cast<int64_t>(cur.host_il) - static_cast<int64_t>(prev.host_il);
            if (!prev.is_draft && cur.n_head == prev.n_head && cur.n_kv == prev.n_kv &&
                gap > 0 && gap <= static_cast<int64_t>(cfg.max_layer_gap)) {
                plan.leader_of[static_cast<size_t>(l)] = cur_leader;
                if (plan.follower_of[static_cast<size_t>(cur_leader)] < 0) {
                    plan.follower_of[static_cast<size_t>(cur_leader)] = l;
                }
                plan.has_follower[static_cast<size_t>(cur_leader)] = 1;
                ++cur_count;
                ++plan.num_pairs;
                continue;
            }
        }
        cur_leader = l;
        cur_count = 1;
    }
    return plan;
}

inline ClsaPairPlan build_clsa_pair_plan(
    const std::vector<ClsaLayerDesc>& layers,
    ClsaConfig cfg = parse_clsa_env()
) {
    return build_clsa_pair_plan(layers.data(), static_cast<int>(layers.size()), cfg);
}

// Drop-in helper populating SubQuadGpuPool::clsa_leader and SubQuadGpuPool::clsa_has_follower directly.
template <typename LayerGeomT>
inline int build_clsa_pair_plan_into(
    const std::vector<LayerGeomT>& layers,
    const std::vector<int>& host_layer_idx,
    const std::vector<uint8_t>& is_draft_layer,
    ClsaConfig cfg,
    std::vector<int>& out_leader_of,
    std::vector<uint8_t>& out_has_follower
) {
    const int n = static_cast<int>(layers.size());
    std::vector<ClsaLayerDesc> descs(static_cast<size_t>(std::max(0, n)));
    for (int i = 0; i < n; ++i) {
        const size_t idx = static_cast<size_t>(i);
        descs[idx].n_head = layers[idx].n_head;
        descs[idx].n_kv = layers[idx].n_kv;
        descs[idx].host_il = (idx < host_layer_idx.size()) ? host_layer_idx[idx] : -1;
        descs[idx].is_draft = (idx < is_draft_layer.size()) && (is_draft_layer[idx] != 0);
    }
    ClsaPairPlan plan = build_clsa_pair_plan(descs.data(), n, cfg);
    out_leader_of = std::move(plan.leader_of);
    out_has_follower = std::move(plan.has_follower);
    return plan.num_pairs;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
#define SQ_CLSA_HOST_DEVICE __host__ __device__ __forceinline__
#else
#define SQ_CLSA_HOST_DEVICE inline
#endif

// 4x over-provisioned shortlist size (floor 128 pages = 2,048 tok, cap 256 pages = 4,096 tok).
SQ_CLSA_HOST_DEVICE int compute_clsa_shortlist_k(int eff_k, int nc) noexcept {
    if (nc <= 0 || eff_k <= 0) return 0;
    const int over = (4 * eff_k > 128) ? (4 * eff_k) : 128;
    const int cap_nc = (over < nc) ? over : nc;
    return (cap_nc < kClsaMaxTopKPages) ? cap_nc : kClsaMaxTopKPages;
}

#undef SQ_CLSA_HOST_DEVICE

#if defined(__CUDACC__) || defined(__HIPCC__)

__device__ __forceinline__ uint32_t sq_clsa_float_to_ord(float f) {
    if (!isfinite(f)) f = -INFINITY;
    else if (f == 0.0f) f = 0.0f;
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

__device__ __forceinline__ float sq_clsa_warp_sum(float x) {
#pragma unroll
    for (int o = kClsaWarp / 2; o > 0; o >>= 1) {
        x += __shfl_xor_sync(0xffffffffu, x, o, kClsaWarp);
    }
    return x;
}

__device__ __forceinline__ float sq_clsa_block_sum256(float x, float* sm_part) {
    x = sq_clsa_warp_sum(x);
    if ((threadIdx.x & 31) == 0) sm_part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += sm_part[w];
    __syncthreads();
    return s;
}

// Warp-ballot deterministic 256-thread block stream compaction (zero cross-warp atomicAdd ordering races!).
__device__ __forceinline__ int sq_clsa_block_compact_pred256(
    bool pred,
    int warp_id,
    int lane,
    int* s_warp_cnt,
    int& out_tot
) {
    const uint32_t mask = __ballot_sync(0xffffffffu, pred ? 1 : 0);
    const uint32_t lower_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
    const int lane_prefix = __popc(mask & lower_mask);
    if (lane == 0) s_warp_cnt[warp_id] = __popc(mask);
    __syncthreads();
    int warp_prefix = 0;
    int tot = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp_id) warp_prefix += s_warp_cnt[w];
        tot += s_warp_cnt[w];
    }
    __syncthreads();
    out_tot = tot;
    return warp_prefix + lane_prefix;
}

__device__ __forceinline__ int sq_clsa_warp_excl_scan_int(int val, int lane, int& out_warp_tot) {
    int incl = val;
#pragma unroll
    for (int d = 1; d < kClsaWarp; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, incl, static_cast<unsigned>(d), kClsaWarp);
        if (lane >= d) incl += up;
    }
    out_warp_tot = __shfl_sync(0xffffffffu, incl, kClsaWarp - 1, kClsaWarp);
    return incl - val;
}

__device__ __forceinline__ int sq_clsa_block_excl_scan256(
    int val,
    int warp_id,
    int lane,
    int* s_warp_cnt,
    int& out_tot
) {
    int warp_tot = 0;
    const int lane_excl = sq_clsa_warp_excl_scan_int(val, lane, warp_tot);
    if (lane == 0) s_warp_cnt[warp_id] = warp_tot;
    __syncthreads();
    int warp_prefix = 0;
    int tot = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp_id) warp_prefix += s_warp_cnt[w];
        tot += s_warp_cnt[w];
    }
    __syncthreads();
    out_tot = tot;
    return warp_prefix + lane_excl;
}

__device__ __forceinline__ void sq_clsa_sort_pages_asc256(
    int32_t* dst_pages,
    int count,
    int tid,
    int* s_tmp256,
    float* dst_scores = nullptr,
    float* s_tmp_scores256 = nullptr
) {
    s_tmp256[tid] = (tid < count) ? dst_pages[tid] : 0x7fffffff;
    if (dst_scores != nullptr && s_tmp_scores256 != nullptr) {
        s_tmp_scores256[tid] = (tid < count) ? dst_scores[tid] : -INFINITY;
    }
    __syncthreads();
    if (tid < count) {
        const int my_p = s_tmp256[tid];
        int rank = 0;
        for (int j = 0; j < count; ++j) {
            const int other_p = s_tmp256[j];
            if (other_p < my_p || (other_p == my_p && j < tid)) ++rank;
        }
        dst_pages[rank] = my_p;
        if (dst_scores != nullptr && s_tmp_scores256 != nullptr) {
            dst_scores[rank] = s_tmp_scores256[tid];
        }
    }
    __syncthreads();
}

// Deterministic 4-pass 256-bin IEEE-754 bitwise radix Top-K + warp-ballot compaction + ascending page-ID sort.
__device__ __forceinline__ int sq_clsa_radix_topk_deterministic256(
    const int32_t* cands,
    const float* scores,
    int nc,
    int target_k,
    int tid,
    int warp_id,
    int lane,
    int* s_hist256,
    int* s_wcnt8,
    uint32_t& s_radix_b,
    int& s_radix_rem,
    int32_t* out_pages,
    float* out_sorted_scores = nullptr,
    float* s_tmp_scores256 = nullptr
) {
    if (target_k <= 0 || nc <= 0) return 0;
    const int eff_k = min(min(target_k, nc), kClsaMaxTopKPages);
    const uint32_t neg_inf_ord = sq_clsa_float_to_ord(-INFINITY);

    if (nc <= eff_k) {
        for (int ci = tid; ci < nc; ci += 256) {
            out_pages[ci] = cands[ci];
            if (out_sorted_scores != nullptr) out_sorted_scores[ci] = scores[ci];
        }
        __syncthreads();
        sq_clsa_sort_pages_asc256(out_pages, nc, tid, s_hist256, out_sorted_scores, s_tmp_scores256);
        return nc;
    }

    uint32_t prefix = 0u;
    uint32_t mask = 0u;
    int rem_k = eff_k;
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        s_hist256[tid] = 0;
        __syncthreads();
        for (int ci = tid; ci < nc; ci += 256) {
            const uint32_t ord = sq_clsa_float_to_ord(scores[ci]);
            if ((ord & mask) == prefix) {
                atomicAdd(&s_hist256[(ord >> shift) & 0xFFu], 1);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            int chosen_b = 0;
            for (int b = 255; b >= 0; --b) {
                const int c = s_hist256[b];
                if (acc + c >= rem_k) {
                    chosen_b = b;
                    break;
                }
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

    int picked = 0;
    for (int base = 0; base < nc; base += 256) {
        const int ci = base + tid;
        const float sc = (ci < nc) ? scores[ci] : -INFINITY;
        const uint32_t ord = (ci < nc) ? sq_clsa_float_to_ord(sc) : 0u;
        const bool gt = (ci < nc && ord > prefix && ord > neg_inf_ord);
        int chunk_cnt = 0;
        const int slot = sq_clsa_block_compact_pred256(gt, warp_id, lane, s_wcnt8, chunk_cnt);
        if (gt && (picked + slot) < eff_k) {
            out_pages[picked + slot] = cands[ci];
            if (out_sorted_scores != nullptr) out_sorted_scores[picked + slot] = sc;
        }
        picked = min(eff_k, picked + chunk_cnt);
    }

    if (picked < eff_k && prefix > neg_inf_ord) {
        for (int base = 0; base < nc && picked < eff_k; base += 256) {
            const int ci = base + tid;
            const float sc = (ci < nc) ? scores[ci] : -INFINITY;
            const bool eq = (ci < nc && sq_clsa_float_to_ord(sc) == prefix);
            int chunk_cnt = 0;
            const int slot = sq_clsa_block_compact_pred256(eq, warp_id, lane, s_wcnt8, chunk_cnt);
            if (eq && (picked + slot) < eff_k) {
                out_pages[picked + slot] = cands[ci];
                if (out_sorted_scores != nullptr) out_sorted_scores[picked + slot] = sc;
            }
            picked = min(eff_k, picked + chunk_cnt);
        }
    }
    __syncthreads();
    sq_clsa_sort_pages_asc256(out_pages, picked, tid, s_hist256, out_sorted_scores, s_tmp_scores256);
    return picked;
}

// Shared GQA logsumexp page candidate scorer (tiles GQA heads in groups of 16 in shared memory).
// When s_raw_sc_cache != nullptr and single_tile && nc * g_cnt <= kClsaRawScoreSmemCap, Pass 1 caches
// raw scores in LDS so Pass 2 performs ZERO HBM reads of page_proto / page_bmin / page_bmax and folds
// all nc candidates across all 256 threads in parallel!
template <int MaxDIdx = kClsaMaxDIdx>
__device__ __forceinline__ void sq_clsa_score_candidates_gqa256(
    const float* __restrict__ d_q_idx,
    const float* __restrict__ proto_scale,
    const float* __restrict__ box_weight,
    const float* __restrict__ page_proto,
    const float* __restrict__ page_bmin,
    const float* __restrict__ page_bmax,
    const int32_t* __restrict__ cands,
    int nc,
    int fi,
    int hk,
    int n_head,
    int n_kv,
    int d_idx,
    int tid,
    int warp_id,
    int lane,
    float* s_bw,
    float* s_ps,
    float (*s_qidx)[MaxDIdx],
    float (*s_wm)[16],
    float (*s_wl)[16],
    float* s_lse,
    float* agg_m_arr,
    float* agg_l_arr,
    float* s_raw_sc_cache = nullptr
) {
    constexpr int kGqaRouteTile = 16;
    const int group_size = n_head / n_kv;
    if (tid < d_idx) s_bw[tid] = box_weight[(size_t) hk * d_idx + tid];
    if (group_size > kGqaRouteTile) {
        for (int ci = tid; ci < nc; ci += 256) {
            agg_m_arr[ci] = -INFINITY;
            agg_l_arr[ci] = 0.0f;
        }
    }
    __syncthreads();

    const int i1 = lane + 32;
    const float bw0 = (lane < d_idx) ? s_bw[lane] : 0.0f;
    const float bw1 = (i1 < d_idx) ? s_bw[i1] : 0.0f;
    const bool single_tile = (group_size <= kGqaRouteTile);

    for (int g_base = 0; g_base < group_size; g_base += kGqaRouteTile) {
        const int g_cnt = min(kGqaRouteTile, group_size - g_base);
        const bool cache_raw_lds = (s_raw_sc_cache != nullptr && single_tile && (nc * g_cnt <= kClsaRawScoreSmemCap));

        for (int idx = tid; idx < g_cnt * d_idx; idx += 256) {
            const int gh = idx / d_idx;
            const int row = idx % d_idx;
            const int hq = hk * group_size + g_base + gh;
            s_qidx[gh][row] = d_q_idx[((size_t) fi * n_head + hq) * d_idx + row];
        }
        if (tid < g_cnt) {
            s_ps[tid] = proto_scale[hk * group_size + g_base + tid];
        }
        __syncthreads();

        float loc_m[kGqaRouteTile];
        float loc_l[kGqaRouteTile];
#pragma unroll
        for (int gh = 0; gh < kGqaRouteTile; ++gh) {
            loc_m[gh] = -INFINITY;
            loc_l[gh] = 0.0f;
        }

        for (int ci = warp_id; ci < nc; ci += 8) {
            const int pid = cands[ci];
            const size_t p_off = ((size_t) pid * n_kv + hk) * d_idx;
            const float p0 = (lane < d_idx) ? page_proto[p_off + lane] : 0.0f;
            const float mn0 = (lane < d_idx) ? page_bmin[p_off + lane] : 0.0f;
            const float mx0 = (lane < d_idx) ? page_bmax[p_off + lane] : 0.0f;
            const float p1 = (i1 < d_idx) ? page_proto[p_off + i1] : 0.0f;
            const float mn1 = (i1 < d_idx) ? page_bmin[p_off + i1] : 0.0f;
            const float mx1 = (i1 < d_idx) ? page_bmax[p_off + i1] : 0.0f;

            for (int gh = 0; gh < g_cnt; ++gh) {
                const float q0 = (lane < d_idx) ? s_qidx[gh][lane] : 0.0f;
                const float q1 = (i1 < d_idx) ? s_qidx[gh][i1] : 0.0f;
                const float wq0 = q0 * bw0;
                const float wq1 = q1 * bw1;
                const float dp = q0 * p0 + q1 * p1;
                const float bx = wq0 * (wq0 >= 0.0f ? mx0 : mn0) + wq1 * (wq1 >= 0.0f ? mx1 : mn1);
                const float sc = sq_clsa_warp_sum(s_ps[gh] * dp + bx);
                if (lane == 0) {
                    if (cache_raw_lds) s_raw_sc_cache[ci * g_cnt + gh] = sc;
                    const float mn = fmaxf(loc_m[gh], sc);
                    const float al = (loc_m[gh] == -INFINITY) ? 0.0f : expf(loc_m[gh] - mn);
                    loc_l[gh] = loc_l[gh] * al + expf(sc - mn);
                    loc_m[gh] = mn;
                }
            }
        }
        if (lane == 0) {
            for (int gh = 0; gh < g_cnt; ++gh) {
                s_wm[warp_id][gh] = loc_m[gh];
                s_wl[warp_id][gh] = loc_l[gh];
            }
        }
        __syncthreads();

        if (tid < g_cnt) {
            float gm = s_wm[0][tid];
#pragma unroll
            for (int w = 1; w < 8; ++w) gm = fmaxf(gm, s_wm[w][tid]);
            float gl = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (isfinite(s_wm[w][tid])) gl += s_wl[w][tid] * expf(s_wm[w][tid] - gm);
            }
            s_lse[tid] = gm + logf(fmaxf(gl, 1e-30f));
        }
        __syncthreads();

        if (cache_raw_lds) {
            for (int ci = tid; ci < nc; ci += 256) {
                float cm = -INFINITY;
                float cl = 0.0f;
                const float* row_sc = s_raw_sc_cache + ci * g_cnt;
                for (int gh = 0; gh < g_cnt; ++gh) {
                    const float norm_s = row_sc[gh] - s_lse[gh];
                    const float mn = fmaxf(cm, norm_s);
                    const float al = (cm == -INFINITY) ? 0.0f : expf(cm - mn);
                    cl = cl * al + expf(norm_s - mn);
                    cm = mn;
                }
                agg_m_arr[ci] = cm + logf(fmaxf(cl, 1e-30f));
            }
            __syncthreads();
        } else {
            for (int ci = warp_id; ci < nc; ci += 8) {
                const int pid = cands[ci];
                const size_t p_off = ((size_t) pid * n_kv + hk) * d_idx;
                const float p0 = (lane < d_idx) ? page_proto[p_off + lane] : 0.0f;
                const float mn0 = (lane < d_idx) ? page_bmin[p_off + lane] : 0.0f;
                const float mx0 = (lane < d_idx) ? page_bmax[p_off + lane] : 0.0f;
                const float p1 = (i1 < d_idx) ? page_proto[p_off + i1] : 0.0f;
                const float mn1 = (i1 < d_idx) ? page_bmin[p_off + i1] : 0.0f;
                const float mx1 = (i1 < d_idx) ? page_bmax[p_off + i1] : 0.0f;

                float cm = (!single_tile && g_base > 0 && lane == 0) ? agg_m_arr[ci] : -INFINITY;
                float cl = (!single_tile && g_base > 0 && lane == 0) ? agg_l_arr[ci] : 0.0f;
                for (int gh = 0; gh < g_cnt; ++gh) {
                    const float q0 = (lane < d_idx) ? s_qidx[gh][lane] : 0.0f;
                    const float q1 = (i1 < d_idx) ? s_qidx[gh][i1] : 0.0f;
                    const float wq0 = q0 * bw0;
                    const float wq1 = q1 * bw1;
                    const float dp = q0 * p0 + q1 * p1;
                    const float bx = wq0 * (wq0 >= 0.0f ? mx0 : mn0) + wq1 * (wq1 >= 0.0f ? mx1 : mn1);
                    const float norm_s = sq_clsa_warp_sum(s_ps[gh] * dp + bx) - s_lse[gh];
                    if (lane == 0) {
                        const float mn = fmaxf(cm, norm_s);
                        const float al = (cm == -INFINITY) ? 0.0f : expf(cm - mn);
                        cl = cl * al + expf(norm_s - mn);
                        cm = mn;
                    }
                }
                if (lane == 0) {
                    if (single_tile) {
                        agg_m_arr[ci] = cm + logf(fmaxf(cl, 1e-30f));
                    } else {
                        agg_m_arr[ci] = cm;
                        agg_l_arr[ci] = cl;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (group_size > kGqaRouteTile) {
        for (int ci = tid; ci < nc; ci += 256) {
            agg_m_arr[ci] = agg_m_arr[ci] + logf(fmaxf(agg_l_arr[ci], 1e-30f));
        }
        __syncthreads();
    }
}

// Accumulates committed anchor + committed selected page cluster counts in fast on-chip LDS (ds_add_u32)
// and flushes once with a single coalesced 256-thread store (0 global HBM atomics!).
__device__ __forceinline__ void sq_clsa_accumulate_cluster_counts_lds256(
    const int32_t* __restrict__ page_cluster,
    const int32_t* __restrict__ sel_pages,
    int comm_anc,
    int n_sel,
    int committed_pages,
    int n_kv,
    int hk,
    int tid,
    uint32_t* s_cc256,
    uint32_t* __restrict__ out_sel_cc
) {
    s_cc256[tid] = 0u;
    __syncthreads();
    for (int p = tid; p < comm_anc; p += 256) {
        const int c = page_cluster[p * n_kv + hk];
        if (c >= 0 && c < kClsaNumClusters) atomicAdd(&s_cc256[c], 1u);
    }
    for (int i = tid; i < n_sel; i += 256) {
        const int pid = sel_pages[i];
        if (pid < committed_pages) {
            const int c = page_cluster[pid * n_kv + hk];
            if (c >= 0 && c < kClsaNumClusters) atomicAdd(&s_cc256[c], 1u);
        }
    }
    __syncthreads();
    out_sel_cc[tid] = s_cc256[tid];
}

// Leader / standalone Level-1 adaptive leaf router with zero-barrier 8,192-page bitmask scan and
// sorted 4x over-provisioned CLSA page-ID shortlist emission (up to 256 pages = 4,096 tokens).
// Grid: dim3(n_fine, n_kv), Block: 256.
template <int MaxDIdx = kClsaMaxDIdx>
__global__ void __launch_bounds__(256) gpu_route_leaves_clsa_leader_kernel(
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
    int max_gpu_tokens,
    int committed_pages,
    int alloc_pages,
    int n_head,
    int n_kv,
    int d_idx,
    int anchor_pages,
    int top_k_pages,
    bool uniform_horizon,
    bool block_context_only,
    const long long* __restrict__ d_at,
    const void* __restrict__ d_params_raw,
    int32_t* __restrict__ cand_pids_scratch,
    float* __restrict__ cand_agg_max_scratch,
    float* __restrict__ cand_agg_sum_scratch,
    int32_t* __restrict__ out_route_ref_fi,
    int32_t* __restrict__ out_routed_horizon_pages,
    int32_t* __restrict__ out_n_sel,
    int32_t* __restrict__ out_sel_pages,
    uint32_t* __restrict__ out_sel_cluster_counts,
    bool emit_clsa_shortlist = true,
    int32_t* __restrict__ out_clsa_pages = nullptr,
    int32_t* __restrict__ out_clsa_n = nullptr
) {
    constexpr int kGqaRouteTile = 16;
    __shared__ float s_bw[MaxDIdx];
    __shared__ float s_ps[kGqaRouteTile];
    __shared__ float s_qidx[kGqaRouteTile][MaxDIdx];
    __shared__ float s_wm[8][kGqaRouteTile];
    __shared__ float s_wl[8][kGqaRouteTile];
    __shared__ float s_lse[kGqaRouteTile];
    __shared__ int s_hist[256];
    __shared__ float s_short_sc[256];
    __shared__ float s_tmp_sc[256];
    __shared__ int32_t s_short_pids[256];
    __shared__ uint8_t s_bmask[kClsaNumClusters];
    __shared__ float s_red_v[8];
    __shared__ int s_wcnt[8];
    __shared__ uint32_t s_radix_b;
    __shared__ int s_radix_rem;

    if (d_params_raw != nullptr) {
        const auto* dp = static_cast<const ClsaStepParams*>(d_params_raw);
        committed_pages = dp->committed_pages;
        anchor_pages = dp->eff_anchors;
        top_k_pages = dp->eff_top_k;
    }
    if (d_at != nullptr) {
        span_pos0 = static_cast<int64_t>(d_at[0]);
        gpu_len = min(max_gpu_tokens, max(0, static_cast<int>(span_pos0) + (block_context_only ? 0 : n_queries_span)));
    }

    const int fi = static_cast<int>(blockIdx.x);
    const int hk = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const size_t fhk = static_cast<size_t>(fi) * n_kv + hk;

    // Adaptive g=64->16 beam overlap check against base_fi = (fi / 4) * 4.
    const int base_fi = (fi / 4) * 4;
    if (fi > base_fi && committed_pages >= kClsaBootstrapPages && beam_mask_all != nullptr) {
        const uint8_t* bm_base = beam_mask_all + (static_cast<size_t>(base_fi) * n_kv + hk) * kClsaNumClusters;
        const uint8_t* bm_cur = beam_mask_all + fhk * kClsaNumClusters;
        const float hit = sq_clsa_block_sum256((bm_base[tid] && bm_cur[tid]) ? 1.0f : 0.0f, s_red_v);
        const float cnt_b = sq_clsa_block_sum256(bm_base[tid] ? 1.0f : 0.0f, s_red_v);
        const float cnt_c = sq_clsa_block_sum256(bm_cur[tid] ? 1.0f : 0.0f, s_red_v);
        const float denom = fmaxf(1.0f, fmaxf(cnt_b, cnt_c));
        if (hit / denom >= kClsaLeaderOverlapThresh) {
            if (tid == 0) out_route_ref_fi[fhk] = base_fi;
            return;
        }
    }
    if (tid == 0) out_route_ref_fi[fhk] = fi;

    const int qi_rep = min(n_queries_span - 1, fi * kClsaFineGran);
    const int64_t qp_rep = uniform_horizon ? span_pos0 : (span_pos0 + qi_rep);
    const int fe_rep = (qp_rep + 1 > local_window)
                           ? static_cast<int>(min<int64_t>(qp_rep + 1 - local_window, gpu_len))
                           : 0;
    const int full_pages = fe_rep / kClsaPageTokens;
    const int anc_p = min(anchor_pages, full_pages);
    const int avail_non_anchor = full_pages - anc_p;
    const int comm_anc = min(anc_p, committed_pages);

    if (tid == 0) out_routed_horizon_pages[fhk] = full_pages;
    uint32_t* sel_cc = out_sel_cluster_counts + fhk * kClsaNumClusters;
    int32_t* sel_pages = out_sel_pages + fhk * kClsaMaxTopKPages;
    const bool do_emit = emit_clsa_shortlist && (out_clsa_pages != nullptr) && (out_clsa_n != nullptr);
    uint32_t* s_cc_u32 = reinterpret_cast<uint32_t*>(s_hist);

    if (avail_non_anchor <= 0 || top_k_pages <= 0) {
        sq_clsa_accumulate_cluster_counts_lds256(
            page_cluster, sel_pages, comm_anc, 0, committed_pages, n_kv, hk, tid, s_cc_u32, sel_cc);
        if (tid == 0) {
            out_n_sel[fhk] = 0;
            if (do_emit) out_clsa_n[fhk] = 0;
        }
        return;
    }

    if (avail_non_anchor <= top_k_pages) {
        const int take_a = min(avail_non_anchor, kClsaMaxTopKPages);
        for (int i = tid; i < take_a; i += 256) {
            const int pid = anc_p + i;
            sel_pages[i] = pid;
            if (do_emit) out_clsa_pages[fhk * kClsaMaxTopKPages + i] = pid;
        }
        __syncthreads();
        sq_clsa_accumulate_cluster_counts_lds256(
            page_cluster, sel_pages, comm_anc, take_a, committed_pages, n_kv, hk, tid, s_cc_u32, sel_cc);
        if (tid == 0) {
            out_n_sel[fhk] = take_a;
            if (do_emit) out_clsa_n[fhk] = take_a;
        }
        return;
    }

    int32_t* cands = cand_pids_scratch + fhk * static_cast<size_t>(alloc_pages);
    float* agg_m_arr = cand_agg_max_scratch + fhk * static_cast<size_t>(alloc_pages);
    float* agg_l_arr = cand_agg_sum_scratch + fhk * static_cast<size_t>(alloc_pages);
    const uint8_t* bmask = (beam_mask_all != nullptr) ? (beam_mask_all + fhk * kClsaNumClusters) : nullptr;

    int nc = 0;
    if (committed_pages >= kClsaBootstrapPages && bmask != nullptr) {
        s_bmask[tid] = bmask[tid];
        __syncthreads();
        const int comm_end = min(committed_pages, full_pages);
        for (int stripe = anc_p; stripe < comm_end; stripe += 8192) {
            uint32_t my_hits = 0u;
            for (int k = 0; k < 32; ++k) {
                const int p = stripe + k * 256 + tid;
                if (p >= comm_end) break;
                const int c = page_cluster[p * n_kv + hk];
                if (c >= 0 && c < kClsaNumClusters && s_bmask[c] != 0) {
                    my_hits |= (1u << k);
                }
            }
            const int my_cnt = __popc(my_hits);
            int stripe_cnt = 0;
            int my_off = nc + sq_clsa_block_excl_scan256(my_cnt, warp_id, lane, s_wcnt, stripe_cnt);
            while (my_hits != 0u) {
                const int k = __ffs(static_cast<int>(my_hits)) - 1;
                cands[my_off++] = stripe + k * 256 + tid;
                my_hits &= (my_hits - 1u);
            }
            nc += stripe_cnt;
        }
        const int tail_start = max(anc_p, committed_pages);
        const int n_tail = max(0, full_pages - tail_start);
        for (int j = tid; j < n_tail; j += 256) {
            cands[nc + j] = tail_start + j;
        }
        nc += n_tail;
        __syncthreads();
    }

    if (committed_pages < kClsaBootstrapPages || nc < top_k_pages) {
        for (int i = tid; i < avail_non_anchor; i += 256) {
            cands[i] = anc_p + i;
        }
        nc = avail_non_anchor;
        __syncthreads();
    }

    if (nc <= top_k_pages) {
        const int take_c = min(nc, kClsaMaxTopKPages);
        for (int i = tid; i < take_c; i += 256) sel_pages[i] = cands[i];
        __syncthreads();
        sq_clsa_sort_pages_asc256(sel_pages, take_c, tid, s_hist);
        if (do_emit) {
            int32_t* dst_clsa = out_clsa_pages + fhk * kClsaMaxTopKPages;
            for (int i = tid; i < take_c; i += 256) dst_clsa[i] = sel_pages[i];
        }
        sq_clsa_accumulate_cluster_counts_lds256(
            page_cluster, sel_pages, comm_anc, take_c, committed_pages, n_kv, hk, tid, s_cc_u32, sel_cc);
        if (tid == 0) {
            out_n_sel[fhk] = take_c;
            if (do_emit) out_clsa_n[fhk] = take_c;
        }
        return;
    }

    sq_clsa_score_candidates_gqa256<MaxDIdx>(
        d_q_idx, proto_scale, box_weight, page_proto, page_bmin, page_bmax,
        cands, nc, fi, hk, n_head, n_kv, d_idx, tid, warp_id, lane,
        s_bw, s_ps, s_qidx, s_wm, s_wl, s_lse, agg_m_arr, agg_l_arr, nullptr);

    const int eff_k = min(min(top_k_pages, nc), kClsaMaxTopKPages);
    int final_n = 0;
    if (do_emit) {
        int32_t* dst_clsa = out_clsa_pages + fhk * kClsaMaxTopKPages;
        const int short_k = compute_clsa_shortlist_k(eff_k, nc);
        const int short_n = sq_clsa_radix_topk_deterministic256(
            cands, agg_m_arr, nc, short_k, tid, warp_id, lane,
            s_hist, s_wcnt, s_radix_b, s_radix_rem, s_short_pids, s_short_sc, s_tmp_sc);
        for (int i = tid; i < short_n; i += 256) dst_clsa[i] = s_short_pids[i];
        if (tid == 0) out_clsa_n[fhk] = short_n;
        __syncthreads();

        const uint32_t neg_inf_ord = sq_clsa_float_to_ord(-INFINITY);
        bool win = false;
        if (tid < short_n) {
            const uint32_t my_ord = sq_clsa_float_to_ord(s_short_sc[tid]);
            if (my_ord > neg_inf_ord) {
                int better = 0;
                for (int j = 0; j < short_n; ++j) {
                    const uint32_t o_ord = sq_clsa_float_to_ord(s_short_sc[j]);
                    if (o_ord > my_ord || (o_ord == my_ord && j < tid)) ++better;
                }
                win = (better < eff_k);
            }
        }
        const int slot = sq_clsa_block_compact_pred256(win, warp_id, lane, s_wcnt, final_n);
        if (win) sel_pages[slot] = s_short_pids[tid];
        __syncthreads();
    } else {
        final_n = sq_clsa_radix_topk_deterministic256(
            cands, agg_m_arr, nc, eff_k, tid, warp_id, lane,
            s_hist, s_wcnt, s_radix_b, s_radix_rem, sel_pages);
    }

    sq_clsa_accumulate_cluster_counts_lds256(
        page_cluster, sel_pages, comm_anc, final_n, committed_pages, n_kv, hk, tid, s_cc_u32, sel_cc);
    if (tid == 0) out_n_sel[fhk] = final_n;
}

// Dedicated Fast CLSA Follower Leaf Router Kernel:
// - Skips Level-0 256-cluster beam search completely (0 beam launches on follower layers).
// - Skips scanning 0..committed_pages across page_cluster & beam_mask; compacts ONLY the leader's
//   <=256-page shortlist (resolved safely through l_ref = in_clsa_leader_ref_fi[fhk]) + the follower's
//   uncommitted causal tail [max(anc_p, committed_pages) .. full_pages) directly in on-chip LDS!
// - Re-scores shortlisted pages in a single HBM page-envelope pass using the FOLLOWER's own d_q_idx
//   and page_proto / page_bmin / page_bmax.
// - Accumulates sel_cluster_counts in LDS on the FOLLOWER's own page_cluster for exact Barnes-Hut C1v conservation.
// - 0-ULP deterministic across eager execution and CUDA/HIP Graph capture.
// Grid: dim3(n_fine, n_kv), Block: 256.
template <int MaxDIdx = kClsaMaxDIdx>
__global__ void __launch_bounds__(256) gpu_route_leaves_clsa_follower_kernel(
    const float* __restrict__ d_q_idx,
    const float* __restrict__ proto_scale,
    const float* __restrict__ box_weight,
    const float* __restrict__ page_proto,
    const float* __restrict__ page_bmin,
    const float* __restrict__ page_bmax,
    const int32_t* __restrict__ page_cluster,
    const int32_t* __restrict__ in_clsa_leader_ref_fi,
    const int32_t* __restrict__ clsa_pages,
    const int32_t* __restrict__ clsa_n,
    int64_t span_pos0,
    int n_queries_span,
    int local_window,
    int gpu_len,
    int max_gpu_tokens,
    int committed_pages,
    int alloc_pages,
    int n_head,
    int n_kv,
    int d_idx,
    int anchor_pages,
    int top_k_pages,
    bool uniform_horizon,
    bool block_context_only,
    const long long* __restrict__ d_at,
    const void* __restrict__ d_params_raw,
    int32_t* __restrict__ cand_pids_scratch,
    float* __restrict__ cand_agg_max_scratch,
    float* __restrict__ cand_agg_sum_scratch,
    int32_t* __restrict__ out_route_ref_fi,
    int32_t* __restrict__ out_routed_horizon_pages,
    int32_t* __restrict__ out_n_sel,
    int32_t* __restrict__ out_sel_pages,
    uint32_t* __restrict__ out_sel_cluster_counts,
    float follower_merge_cos_thresh = kClsaFollowerMergeCosThresh
) {
    constexpr int kGqaRouteTile = 16;
    __shared__ float s_bw[MaxDIdx];
    __shared__ float s_ps[kGqaRouteTile];
    __shared__ float s_qidx[kGqaRouteTile][MaxDIdx];
    __shared__ float s_wm[8][kGqaRouteTile];
    __shared__ float s_wl[8][kGqaRouteTile];
    __shared__ float s_lse[kGqaRouteTile];
    __shared__ int s_hist[256];
    __shared__ float s_red_v[8];
    __shared__ int s_wcnt[8];
    __shared__ int32_t s_cands[kClsaSmemCandCap];
    __shared__ float s_agg_m[kClsaSmemCandCap];
    __shared__ float s_agg_l[kClsaSmemCandCap];
    __shared__ float s_raw_sc[kClsaRawScoreSmemCap];
    __shared__ uint32_t s_radix_b;
    __shared__ int s_radix_rem;

    if (d_params_raw != nullptr) {
        const auto* dp = static_cast<const ClsaStepParams*>(d_params_raw);
        committed_pages = dp->committed_pages;
        anchor_pages = dp->eff_anchors;
        top_k_pages = dp->eff_top_k;
    }
    if (d_at != nullptr) {
        span_pos0 = static_cast<int64_t>(d_at[0]);
        gpu_len = min(max_gpu_tokens, max(0, static_cast<int>(span_pos0) + (block_context_only ? 0 : n_queries_span)));
    }

    const int n_fine = static_cast<int>(gridDim.x);
    const int fi = static_cast<int>(blockIdx.x);
    const int hk = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const size_t fhk = static_cast<size_t>(fi) * n_kv + hk;
    const int base_fi = (fi / 4) * 4;
    const int group_size = n_head / n_kv;

    // Resolve the leader's populated shortlist reference fi FIRST so fi NEVER reads an unpopulated
    // clsa_n[fi * n_kv + hk] when the leader merged fi -> base_fi!
    int l_ref = (in_clsa_leader_ref_fi != nullptr) ? in_clsa_leader_ref_fi[fhk] : base_fi;
    if (l_ref < 0 || l_ref >= n_fine) {
        l_ref = (fi > base_fi) ? base_fi : fi;
    }

    if (fi > base_fi && committed_pages >= kClsaBootstrapPages &&
        l_ref == base_fi && follower_merge_cos_thresh <= 1.0f) {
        // Leader merged fi -> base_fi. Check whether the follower's OWN projected queries d_q_idx[fi]
        // remain aligned with d_q_idx[base_fi] across every GQA head of KV head hk.
        // If any GQA head diverged (< follower_merge_cos_thresh), the follower SPLITS and evaluates fi
        // directly against base_fi's populated shortlist (l_ref == base_fi)!
        bool all_aligned = true;
        for (int g_base = 0; g_base < group_size && all_aligned; g_base += 8) {
            const int gh = g_base + warp_id;
            float cos_g = 1.0f;
            if (gh < group_size) {
                const int hq = hk * group_size + gh;
                const float* qb = d_q_idx + (static_cast<size_t>(base_fi) * n_head + hq) * d_idx;
                const float* qc = d_q_idx + (static_cast<size_t>(fi) * n_head + hq) * d_idx;
                float dot = 0.0f;
                float nb = 0.0f;
                float nc_sq = 0.0f;
                for (int i = lane; i < d_idx; i += kClsaWarp) {
                    const float vb = qb[i];
                    const float vc = qc[i];
                    dot += vb * vc;
                    nb += vb * vb;
                    nc_sq += vc * vc;
                }
                dot = sq_clsa_warp_sum(dot);
                nb = sq_clsa_warp_sum(nb);
                nc_sq = sq_clsa_warp_sum(nc_sq);
                const float denom = sqrtf(nb * nc_sq);
                cos_g = (denom > 1e-12f) ? (dot / denom) : 1.0f;
            }
            if (lane == 0) s_red_v[warp_id] = cos_g;
            __syncthreads();
            float min_cos = s_red_v[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) min_cos = fminf(min_cos, s_red_v[w]);
            __syncthreads();
            if (min_cos < follower_merge_cos_thresh) all_aligned = false;
        }
        if (all_aligned) {
            if (tid == 0) out_route_ref_fi[fhk] = base_fi;
            return;
        }
    }
    if (tid == 0) out_route_ref_fi[fhk] = fi;

    const int qi_rep = min(n_queries_span - 1, fi * kClsaFineGran);
    const int64_t qp_rep = uniform_horizon ? span_pos0 : (span_pos0 + qi_rep);
    const int fe_rep = (qp_rep + 1 > local_window)
                           ? static_cast<int>(min<int64_t>(qp_rep + 1 - local_window, gpu_len))
                           : 0;
    const int full_pages = fe_rep / kClsaPageTokens;
    const int anc_p = min(anchor_pages, full_pages);
    const int avail_non_anchor = full_pages - anc_p;
    const int comm_anc = min(anc_p, committed_pages);

    if (tid == 0) out_routed_horizon_pages[fhk] = full_pages;
    uint32_t* sel_cc = out_sel_cluster_counts + fhk * kClsaNumClusters;
    int32_t* sel_pages = out_sel_pages + fhk * kClsaMaxTopKPages;
    uint32_t* s_cc_u32 = reinterpret_cast<uint32_t*>(s_hist);

    if (avail_non_anchor <= 0 || top_k_pages <= 0) {
        sq_clsa_accumulate_cluster_counts_lds256(
            page_cluster, sel_pages, comm_anc, 0, committed_pages, n_kv, hk, tid, s_cc_u32, sel_cc);
        if (tid == 0) out_n_sel[fhk] = 0;
        return;
    }

    if (avail_non_anchor <= top_k_pages) {
        const int take_a = min(avail_non_anchor, kClsaMaxTopKPages);
        for (int i = tid; i < take_a; i += 256) sel_pages[i] = anc_p + i;
        __syncthreads();
        sq_clsa_accumulate_cluster_counts_lds256(
            page_cluster, sel_pages, comm_anc, take_a, committed_pages, n_kv, hk, tid, s_cc_u32, sel_cc);
        if (tid == 0) out_n_sel[fhk] = take_a;
        return;
    }

    const bool have_global_scratch = (cand_pids_scratch != nullptr &&
                                      cand_agg_max_scratch != nullptr &&
                                      cand_agg_sum_scratch != nullptr &&
                                      alloc_pages > 0);
    int nc = 0;
    bool use_global_scratch = false;

    if (committed_pages >= kClsaBootstrapPages && clsa_pages != nullptr && clsa_n != nullptr) {
        const int comm_end = min(committed_pages, full_pages);
        const size_t lfhk = static_cast<size_t>(l_ref) * n_kv + hk;
        const int n_short = min(max(0, clsa_n[lfhk]), kClsaMaxTopKPages);
        const int32_t* sp = clsa_pages + lfhk * kClsaMaxTopKPages;

        const int p_cand = (tid < n_short) ? sp[tid] : -1;
        const bool keep = (p_cand >= anc_p && p_cand < comm_end && (tid == 0 || p_cand != sp[tid - 1]));
        int n_short_kept = 0;
        const int slot = sq_clsa_block_compact_pred256(keep, warp_id, lane, s_wcnt, n_short_kept);
        if (keep) s_cands[slot] = p_cand;
        __syncthreads();

        const int tail_start = max(anc_p, committed_pages);
        const int n_tail = max(0, full_pages - tail_start);
        const int total_nc = n_short_kept + n_tail;
        if (total_nc <= kClsaSmemCandCap || !have_global_scratch) {
            const int fit_tail = min(n_tail, kClsaSmemCandCap - n_short_kept);
            for (int j = tid; j < fit_tail; j += 256) {
                s_cands[n_short_kept + j] = tail_start + j;
            }
            nc = n_short_kept + fit_tail;
        } else {
            use_global_scratch = true;
            int32_t* gc = cand_pids_scratch + fhk * static_cast<size_t>(alloc_pages);
            for (int j = tid; j < n_short_kept; j += 256) gc[j] = s_cands[j];
            for (int j = tid; j < n_tail; j += 256) gc[n_short_kept + j] = tail_start + j;
            nc = total_nc;
        }
        __syncthreads();
    }

    if (committed_pages < kClsaBootstrapPages || nc < top_k_pages) {
        if (avail_non_anchor <= kClsaSmemCandCap || !have_global_scratch) {
            use_global_scratch = false;
            nc = min(avail_non_anchor, kClsaSmemCandCap);
            for (int i = tid; i < nc; i += 256) s_cands[i] = anc_p + i;
        } else {
            use_global_scratch = true;
            nc = avail_non_anchor;
            int32_t* gc = cand_pids_scratch + fhk * static_cast<size_t>(alloc_pages);
            for (int i = tid; i < nc; i += 256) gc[i] = anc_p + i;
        }
        __syncthreads();
    }

    int32_t* cands = use_global_scratch ? (cand_pids_scratch + fhk * static_cast<size_t>(alloc_pages)) : s_cands;
    float* agg_m_arr = use_global_scratch ? (cand_agg_max_scratch + fhk * static_cast<size_t>(alloc_pages)) : s_agg_m;
    float* agg_l_arr = use_global_scratch ? (cand_agg_sum_scratch + fhk * static_cast<size_t>(alloc_pages)) : s_agg_l;

    if (nc <= top_k_pages) {
        const int take_c = min(nc, kClsaMaxTopKPages);
        for (int i = tid; i < take_c; i += 256) sel_pages[i] = cands[i];
        __syncthreads();
        sq_clsa_sort_pages_asc256(sel_pages, take_c, tid, s_hist);
        sq_clsa_accumulate_cluster_counts_lds256(
            page_cluster, sel_pages, comm_anc, take_c, committed_pages, n_kv, hk, tid, s_cc_u32, sel_cc);
        if (tid == 0) out_n_sel[fhk] = take_c;
        return;
    }

    sq_clsa_score_candidates_gqa256<MaxDIdx>(
        d_q_idx, proto_scale, box_weight, page_proto, page_bmin, page_bmax,
        cands, nc, fi, hk, n_head, n_kv, d_idx, tid, warp_id, lane,
        s_bw, s_ps, s_qidx, s_wm, s_wl, s_lse, agg_m_arr, agg_l_arr, s_raw_sc);

    const int eff_k = min(min(top_k_pages, nc), kClsaMaxTopKPages);
    const int final_n = sq_clsa_radix_topk_deterministic256(
        cands, agg_m_arr, nc, eff_k, tid, warp_id, lane,
        s_hist, s_wcnt, s_radix_b, s_radix_rem, sel_pages);

    sq_clsa_accumulate_cluster_counts_lds256(
        page_cluster, sel_pages, comm_anc, final_n, committed_pages, n_kv, hk, tid, s_cc_u32, sel_cc);
    if (tid == 0) out_n_sel[fhk] = final_n;
}

inline void launch_route_leaves_clsa_leader(
    int n_fine,
    int n_kv,
    cudaStream_t st,
    const float* d_q_idx,
    const float* proto_scale,
    const float* box_weight,
    const float* page_proto,
    const float* page_bmin,
    const float* page_bmax,
    const int32_t* page_cluster,
    const uint8_t* beam_mask_all,
    int64_t span_pos0,
    int n_queries_span,
    int local_window,
    int gpu_len,
    int max_gpu_tokens,
    int committed_pages,
    int alloc_pages,
    int n_head,
    int d_idx,
    int anchor_pages,
    int top_k_pages,
    bool uniform_horizon,
    bool block_context_only,
    const long long* d_at,
    const void* d_params_raw,
    int32_t* cand_pids_scratch,
    float* cand_agg_max_scratch,
    float* cand_agg_sum_scratch,
    int32_t* out_route_ref_fi,
    int32_t* out_routed_horizon_pages,
    int32_t* out_n_sel,
    int32_t* out_sel_pages,
    uint32_t* out_sel_cluster_counts,
    bool emit_clsa_shortlist,
    int32_t* out_clsa_pages,
    int32_t* out_clsa_n
) {
    if (n_fine <= 0 || n_kv <= 0) return;
    gpu_route_leaves_clsa_leader_kernel<kClsaMaxDIdx><<<dim3(n_fine, n_kv), 256, 0, st>>>(
        d_q_idx, proto_scale, box_weight,
        page_proto, page_bmin, page_bmax, page_cluster, beam_mask_all,
        span_pos0, n_queries_span, local_window, gpu_len, max_gpu_tokens, committed_pages, alloc_pages,
        n_head, n_kv, d_idx, anchor_pages, top_k_pages, uniform_horizon, block_context_only,
        d_at, d_params_raw, cand_pids_scratch, cand_agg_max_scratch, cand_agg_sum_scratch,
        out_route_ref_fi, out_routed_horizon_pages, out_n_sel, out_sel_pages, out_sel_cluster_counts,
        emit_clsa_shortlist, out_clsa_pages, out_clsa_n);
}

inline void launch_route_leaves_clsa_follower(
    int n_fine,
    int n_kv,
    cudaStream_t st,
    const float* d_q_idx,
    const float* proto_scale,
    const float* box_weight,
    const float* page_proto,
    const float* page_bmin,
    const float* page_bmax,
    const int32_t* page_cluster,
    const int32_t* in_clsa_leader_ref_fi,
    const int32_t* clsa_pages,
    const int32_t* clsa_n,
    int64_t span_pos0,
    int n_queries_span,
    int local_window,
    int gpu_len,
    int max_gpu_tokens,
    int committed_pages,
    int alloc_pages,
    int n_head,
    int d_idx,
    int anchor_pages,
    int top_k_pages,
    bool uniform_horizon,
    bool block_context_only,
    const long long* d_at,
    const void* d_params_raw,
    int32_t* cand_pids_scratch,
    float* cand_agg_max_scratch,
    float* cand_agg_sum_scratch,
    int32_t* out_route_ref_fi,
    int32_t* out_routed_horizon_pages,
    int32_t* out_n_sel,
    int32_t* out_sel_pages,
    uint32_t* out_sel_cluster_counts,
    float follower_merge_cos_thresh = kClsaFollowerMergeCosThresh
) {
    if (n_fine <= 0 || n_kv <= 0) return;
    gpu_route_leaves_clsa_follower_kernel<kClsaMaxDIdx><<<dim3(n_fine, n_kv), 256, 0, st>>>(
        d_q_idx, proto_scale, box_weight,
        page_proto, page_bmin, page_bmax, page_cluster,
        in_clsa_leader_ref_fi, clsa_pages, clsa_n,
        span_pos0, n_queries_span, local_window, gpu_len, max_gpu_tokens, committed_pages, alloc_pages,
        n_head, n_kv, d_idx, anchor_pages, top_k_pages, uniform_horizon, block_context_only,
        d_at, d_params_raw, cand_pids_scratch, cand_agg_max_scratch, cand_agg_sum_scratch,
        out_route_ref_fi, out_routed_horizon_pages, out_n_sel, out_sel_pages, out_sel_cluster_counts,
        follower_merge_cos_thresh);
}

#endif  // defined(__CUDACC__) || defined(__HIPCC__)

}  // namespace strata::poly::clsa

namespace strata::poly {

using clsa::ClsaConfig;
using clsa::ClsaLayerDesc;
using clsa::ClsaPairPlan;
using clsa::ClsaShortlistStamp;
using clsa::ClsaStepParams;
using clsa::build_clsa_pair_plan;
using clsa::build_clsa_pair_plan_into;
using clsa::compute_clsa_shortlist_k;
using clsa::parse_clsa_env;
using clsa::parse_clsa_env_str;

#if defined(__CUDACC__) || defined(__HIPCC__)
using clsa::gpu_route_leaves_clsa_follower_kernel;
using clsa::gpu_route_leaves_clsa_leader_kernel;
using clsa::launch_route_leaves_clsa_follower;
using clsa::launch_route_leaves_clsa_leader;
#endif

}  // namespace strata::poly
