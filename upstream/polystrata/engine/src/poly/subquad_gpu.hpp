// src/poly/subquad_gpu.hpp - GPU-resident SubQuad S2 engine: exact Rust-exported d_idx=64 Distilled Visit / WHT page
// indexer, causal 2-level online semantic k-means tree (M=256, beam=48, 64-page online causal commits, adaptive
// g=64->16 prefill splitting), per-cluster Barnes-Hut C1v compensation, and min_subq_seq_len dense bypass.
#pragma once

#include <cstddef>
#include <cstdint>

struct SubQuadEngine;
struct SubQuadLayerSpecEx;

namespace strata::poly {

struct SubQuadGpuPool;

SubQuadGpuPool* subquad_gpu_create(
    const SubQuadEngine* rust_eng,
    const SubQuadLayerSpecEx* specs,
    int num_layers,
    int max_seqs,
    int max_batch_rows,
    int max_context_tokens,
    int min_subq_seq_len
);

void subquad_gpu_destroy(SubQuadGpuPool* pool) noexcept;

int subquad_gpu_max_tokens(const SubQuadGpuPool* pool) noexcept;
int subquad_gpu_min_seq_len(const SubQuadGpuPool* pool) noexcept;
int subquad_gpu_seq_len(const SubQuadGpuPool* pool, int seq_id, int sq_layer) noexcept;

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
    const long long* d_at = nullptr
);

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
    const long long* d_at = nullptr,
    bool uniform_horizon = false,
    bool block_context_only = false
);

void subquad_gpu_mark_draft_layer(SubQuadGpuPool* pool, int sq_layer) noexcept;
void subquad_gpu_set_host_layer(SubQuadGpuPool* pool, int sq_layer, int host_il) noexcept;

bool subquad_gpu_preallocate(
    SubQuadGpuPool* pool,
    int seq_id,
    int want_tokens,
    size_t max_vram_bytes,
    void* stream
);

void subquad_gpu_note_written(
    SubQuadGpuPool* pool,
    int seq_id,
    int64_t pos,
    int n
) noexcept;

void subquad_gpu_sync_drafter(
    SubQuadGpuPool* pool,
    const SubQuadEngine* rust_eng,
    int seq_id,
    int64_t anchor_pos,
    int local_window,
    int user_top_k_pages,
    int anchor_pages,
    void* stream
);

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
);

void subquad_gpu_advance_graph_step(
    SubQuadGpuPool* pool,
    int seq_id,
    int64_t pos,
    int n
) noexcept;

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
);

void subquad_gpu_truncate(SubQuadGpuPool* pool, int seq_id, int new_len) noexcept;
void subquad_gpu_truncate_trunk(SubQuadGpuPool* pool, int seq_id, int new_len) noexcept;
void subquad_gpu_truncate_layer(SubQuadGpuPool* pool, int seq_id, int sq_layer, int new_len) noexcept;
void subquad_gpu_reset(SubQuadGpuPool* pool, int seq_id) noexcept;
void subquad_gpu_copy_seq(SubQuadGpuPool* pool, int src_seq, int dst_seq, int max_len, void* stream);

}  // namespace strata::poly
