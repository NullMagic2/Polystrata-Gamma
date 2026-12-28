#ifndef STRATA_SUBQUAD_H
#define STRATA_SUBQUAD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SubQuadEngine SubQuadEngine;

enum {
    STRATA_SUBQUAD_QUANT_AUTO = -1,
    STRATA_SUBQUAD_QUANT_FP16 = 0,
    STRATA_SUBQUAD_QUANT_INT8 = 1,
    STRATA_SUBQUAD_QUANT_WHT_INT4 = 2,
};

enum {
    STRATA_SUBQUAD_BH_OFF = 0,
    STRATA_SUBQUAD_BH_C1Z = 1,
    STRATA_SUBQUAD_BH_C1V = 2,
};

typedef struct SubQuadLayerSpec {
    int32_t num_q_heads;
    int32_t num_kv_heads;
    int32_t head_dim;
    float logit_softcap; /* 0.0f if none; >0 for tanh(score / softcap) * softcap */
} SubQuadLayerSpec;

typedef struct SubQuadLayerSpecEx {
    int32_t num_q_heads;
    int32_t num_kv_heads;
    int32_t k_dim;
    int32_t v_dim;       /* <= 0 defaults to k_dim; >0 supports asymmetric MLA/Gemma K vs V dims */
    float logit_softcap; /* 0.0f if none; >0 for tanh(score / softcap) * softcap */
} SubQuadLayerSpecEx;

typedef struct SubQuadConfig {
    int32_t num_layers;
    int32_t max_seqs;
    int32_t page_size;                  /* default 16 */
    int32_t d_idx;                      /* default 64 */
    int32_t num_clusters;               /* default 256 */
    int32_t bootstrap_pages;            /* default 256 (4096 tokens) */
    int32_t commit_block_pages;         /* default 64 (1024 tokens) */
    int32_t beam_clusters;              /* default 48 */
    int32_t top_k_pages;                /* default 256 (4096 far tokens) */
    int32_t anchor_pages;               /* default 16 (256 sink tokens) */
    int32_t prefill_granularity;        /* default 64 */
    int32_t adaptive_split_granularity; /* default 16 */
    int32_t barnes_hut_mode;            /* default STRATA_SUBQUAD_BH_C1V (2) */
    int32_t host_quant;                 /* AUTO (-1), FP16 (0), INT8 (1), or WHT_INT4 (2) */
    int32_t num_threads;                /* 0 = auto */
    uint64_t min_free_ram_bytes;        /* 0 = auto dynamic OS telemetry; >0 = explicit floor */
    uint64_t seed;                      /* default 0x5355425155414432ULL */
} SubQuadConfig;

typedef struct SubQuadStats {
    uint64_t host_slab_bytes;
    uint64_t total_pages_stored;
    uint64_t queries_routed;
    uint64_t pages_scored;
    uint64_t adaptive_splits;
    uint32_t bootstrapped_layers;
    uint32_t host_quant_used;
} SubQuadStats;

void strata_subquad_default_config(SubQuadConfig* out_cfg);

SubQuadEngine* strata_subquad_create(
    const SubQuadConfig* cfg,
    const SubQuadLayerSpec* layers
);

SubQuadEngine* strata_subquad_create_ex(
    const SubQuadConfig* cfg,
    const SubQuadLayerSpecEx* layers
);

void strata_subquad_destroy(SubQuadEngine* engine);

int32_t strata_subquad_load_distilled_indexer(SubQuadEngine* engine, const char* path);

int32_t strata_subquad_append_kv_f32(
    SubQuadEngine* engine,
    int32_t seq_id,
    int32_t layer,
    int32_t pos,
    int32_t n_tokens,
    const float* k_f32,
    const float* v_f32
);

int32_t strata_subquad_append_kv_f16(
    SubQuadEngine* engine,
    int32_t seq_id,
    int32_t layer,
    int32_t pos,
    int32_t n_tokens,
    const uint16_t* k_f16,
    const uint16_t* v_f16
);

int32_t strata_subquad_attend_far_f32(
    SubQuadEngine* engine,
    int32_t seq_id,
    int32_t layer,
    int32_t q_pos_start,
    int32_t n_queries,
    int32_t local_window,
    float scale,
    const float* q_f32,
    float* out_far_f32,
    float* lse_far_f32
);

int32_t strata_subquad_route_pages_f32(
    SubQuadEngine* engine,
    int32_t seq_id,
    int32_t layer,
    int32_t q_pos,
    int32_t far_end,
    float scale,
    const float* q_f32,
    int32_t* out_pages,
    int32_t max_out_pages,
    float* out_bg_f32,
    float* lse_bg_f32
);

int32_t strata_subquad_seq_len(const SubQuadEngine* engine, int32_t seq_id, int32_t layer);
int32_t strata_subquad_truncate(SubQuadEngine* engine, int32_t seq_id, int32_t new_len);
int32_t strata_subquad_reset(SubQuadEngine* engine, int32_t seq_id);
int32_t strata_subquad_copy_seq(SubQuadEngine* engine, int32_t src_seq, int32_t dst_seq, int32_t max_len);

int64_t strata_subquad_export_rows(
    const SubQuadEngine* engine,
    int32_t seq_id,
    int32_t row_start,
    int32_t row_end,
    uint8_t* out_buf,
    uint64_t buf_cap
);

int32_t strata_subquad_import_rows(
    SubQuadEngine* engine,
    int32_t seq_id,
    int32_t row_start,
    int32_t row_end,
    const uint8_t* buf,
    uint64_t buf_len
);

void strata_subquad_get_stats(const SubQuadEngine* engine, SubQuadStats* out_stats);

/* Generalized, hardware-agnostic GPU hierarchical compressed KV tier planner (zero hardcoded byte limits). */
int32_t strata_subquad_plan_gpu_tier(
    const SubQuadEngine* engine,
    uint64_t free_vram_bytes,
    uint64_t total_vram_bytes,
    int32_t max_context_tokens,
    int32_t* out_gpu_cap_tokens
);

/* Sublinear O(sqrt(L)) hierarchical lookup budget planner for far-field tokens. */
int32_t strata_subquad_plan_lookup(
    const SubQuadEngine* engine,
    int32_t far_tokens,
    int32_t* out_anchor_pages,
    int32_t* out_beam_supers,
    int32_t* out_top_k_pages
);

typedef struct SubQuadExportedIndexer {
    int32_t d_idx;
    int32_t is_distilled;
    int32_t num_salience_protos;
    float rms_eps;
} SubQuadExportedIndexer;

/* Exports a layer's exact d_idx=64 Distilled Visit or Universal WHT indexer tensors for GPU execution.
 * Pass NULL for out_k_proj_t to query out_meta dimensions first. */
int32_t strata_subquad_export_gpu_indexer(
    const SubQuadEngine* engine,
    int32_t layer,
    SubQuadExportedIndexer* out_meta,
    float* out_k_proj_t,
    float* out_k_proj_bias,
    float* out_k_norm_weight,
    float* out_salience_q,
    float* out_salience_scale,
    float* out_q_proj_t,
    float* out_q_proj_bias,
    float* out_proto_scale,
    float* out_box_weight
);

#ifdef __cplusplus
}
#endif

#endif /* STRATA_SUBQUAD_H */
