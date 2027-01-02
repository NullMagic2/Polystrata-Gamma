// src/poly/muse_glimmer.hpp - Meta Muse Glimmer (1.0 / 1.5 30B) dense hybrid SWA/Full attention architecture
// (llama.cpp architecture "muse-glimmer").
//
// Pure dense transformer with Gemma-2-style sandwich RMSNorms and optional external DFlash2 speculative drafter:
//   * Token embeddings pass through a weightless RMSNorm (eps = rms_eps_) before layer 0.
//   * Pre-attention RMSNorm (weight+1 baked at GGUF conversion, eps = rms_eps_)
//     -> fused attn_qkv (or split attn_q/attn_k/attn_v) + elementwise attn_gate ([n_embd, n_head * head_dim])
//     -> QK-norm (attn_q_norm absorbs qk_scale_factor; attn_k_norm is ones, eps = rms_eps_)
//     -> NORM (interleaved) RoPE on SWA layers, NoPE on Full layers
//     -> GQA SDPA (scale = 1/sqrt(head_dim); SWA ring buffer vs Full KV cache; FP16 or Q8_0)
//     -> elementwise sigmoid(gate) * attn_out -> attn_output
//     -> post-attention RMSNorm (eps = 1e-8f) + residual.
//   * Pre-FFN RMSNorm (eps = rms_eps_) -> bias-free SwiGLU dense FFN (ffn_gate, ffn_up, ffn_down)
//     -> post-FFN RMSNorm (eps = 1e-8f) + residual.
//   * Output RMSNorm (eps = rms_eps_) -> output.weight -> * logit_scale -> tanh softcap (if > 0).
//
// Full attention layers persist rows via save_card_rows()/load_card_rows(); SWA layers persist their live sliding
// window [max(0, pos - keep_), pos) via extra_bytes()/save_layer()/save_extra_only()/load_extra().
#pragma once

#include "dflash2_poly.hpp"
#include "engine.hpp"
#include "strata/poly/kernels.hpp"
#include "swa_ring_watermark.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace strata::poly {

class MuseGlimmer final : public Engine {
public:
    ~MuseGlimmer() override;

    size_t card_row_bytes() const override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;
    // Muse Glimmer 1.0/1.5 vision: causal 1D attention over strata-vision-muse .sve rows, with the
    // same weightless pre-layer-0 RMSNorm applied by Engine::embed_rows() (llama.cpp muse-glimmer.cpp:69).
    bool sees() const override { return true; }

    DFlash2Drafter* dflash2_drafter() noexcept { return df2_.get(); }
    const DFlash2Drafter* dflash2_drafter() const noexcept { return df2_.get(); }
    bool df2_needs_seed() const override;
    int draft_block_cap() const override { return df2_ ? std::min(opt_.window, df2_->block_size()) : opt_.window; }

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    void load_block_drafter() override;
    bool own_blocks() const override { return df2_ != nullptr; }
    void guess_block(int32_t token) override;
    bool embed_rms_norm() const override { return true; }
    size_t recurrent_floats() const override { return 0; }
    void alloc_caches() override;
    void assign_scratch() override;
    int widest() const override;
    int streams() const override { return 1; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer&, int, int) override {}
    void output_rows(int first, int rows, float* h) override;
    const void* output_rows_q8(int first, int rows, float* h, void* xq_out) override;
    void finish_logits(float* logits, int rows) override;
    void route(int, const float*, int32_t, int*, float*, float*) const override {}
    void moe_shared(const Layer&, int, int) override {}
    size_t extra_bytes() const override;
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void save_extra_only(uint8_t* dst) override;
    void restore_extra_only(const uint8_t* src, int64_t pos) override;
    void load_extra(const uint8_t* src, int64_t pos) override;
    void begin_step(const int32_t* tokens, int n) override;
    void on_reset() override;
    void on_copy_seq(int from, int to) override;
    void on_trunk_done(int64_t pos0, int n) override;
    void on_eval_done(int64_t pos0, int n) override;
    void on_read_done(int64_t pos0, int n) override;
    void on_keep(int64_t pos0, int n) override;
    void on_keep_replay(bool active) override;
    int head_key(int il, int n) const override;
    bool batch_heads() const override { return true; }

private:
    static constexpr float kPostNormEps = 1e-8f;
    static constexpr int kDf2Ring = DFlash2Drafter::kRing;
    static constexpr int kDf2StageRows = 256;

    struct Block {
        bool swa = false;
        int n_rot = 0;
        float theta = 1.f;
        Dev wqkv;
        Dev wq, wk, wv, wg, wo;
        Dev q_norm, k_norm;
        Dev post_attn, post_ffn;
        Dev ffn_gate, ffn_up, ffn_down;
        uint16_t* keys = nullptr;
        uint16_t* vals = nullptr;
        int8_t* k_codes = nullptr;
        uint16_t* k_scales = nullptr;
        int8_t* v_codes = nullptr;
        uint16_t* v_scales = nullptr;
    };

    bool q8() const { return opt_.kv_format == KvFmt::kQ8_0; }
    void attn(Block& B, int64_t pos, int n, const void* xq_in);
    void attn_rows(Block& B, int n, const void* xq_in);
    void store(const float* x, const Block& B, int64_t pos, int n, bool value);
    void save_ring(int il, int64_t pos, uint8_t* rings);
    template <class F>
    void window_runs(int64_t pos, F&& f) const;

    void record_df2_tap(int slot, int n);
    void flush_df2_pending();
    void upload_df2_ring(int64_t pos0, int64_t n);
    void ensure_df2_owner_for_pos(int64_t pos0);
    void invalidate_df2();

    std::vector<Block> blocks_;
    std::vector<uint8_t> swa_;
    int n_full_ = 0;
    int n_swa_ = 0;
    int n_head_ = 0, n_kv_ = 0, head_dim_ = 0;
    int n_rot_swa_ = 0;
    float theta_swa_ = 1.f;
    float logit_scale_ = 1.f;
    float softcap_ = 0.f;
    int window_ = 0;
    int ring_ = 0;
    int keep_ = 0;
    SwaRingWatermark swa_wm_;
    int chunk_ = 1;

    // device scratch
    float *qraw_ = nullptr, *q_ = nullptr, *kraw_ = nullptr, *k_ = nullptr, *v_ = nullptr, *qkv_ = nullptr,
          *att_ = nullptr, *gate_ = nullptr, *score_ = nullptr;
    size_t score_n_ = 0;
    float* awork_ = nullptr;
    float* q8w_ = nullptr;
    size_t work_halves_ = 0;

    // Optional external DFlash2 speculative drafter
    std::unique_ptr<DFlash2Drafter> df2_;
    std::vector<int> df2_tap_slot_;
    void* ev_df2_tap_ = nullptr;
    float* h_df2_ring_ = nullptr;
    float* d_df2_stage_ = nullptr;
    float* d_df2_backup_ = nullptr;
    int df2_owner_seq_ = -1;
    int64_t df2_synced_pos_ = 0;
    int64_t df2_warm_tokens_ = 0;
    int64_t df2_pending_pos0_ = 0;
    int df2_pending_n_ = 0;
    int64_t df2_early_pos0_ = 0;
    int df2_early_n_ = 0;
    int64_t df2_ring_lo_ = 0;
    int64_t df2_ring_hi_ = 0;
    bool df2_early_commit_ = false;
    bool df2_ring_dirty_ = false;
    bool df2_in_replay_ = false;
    bool h_df2_ring_pageable_ = false;
};

}  // namespace strata::poly
