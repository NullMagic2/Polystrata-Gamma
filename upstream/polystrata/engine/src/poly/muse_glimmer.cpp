// src/poly/muse_glimmer.cpp - Meta Muse Glimmer (1.0 / 1.5 30B) dense hybrid SWA/Full attention architecture.
// The reference for the math is llama.cpp's muse-glimmer graph
// (engine/third_party/strata-llama/src/models/muse-glimmer.cpp, LLAMA_ROPE_TYPE_NORM, LLM_FFN_SILU).
#include "muse_glimmer.hpp"

#include "draft_head_q4.hpp"
#include "gguf_types.hpp"
#include "runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace strata::poly {
namespace {

constexpr size_t kScoreFloats = size_t(16) << 20;
constexpr size_t kQ8WorkRows = 2048;

bool is_int_or_bool(MetaType t) {
    switch (t) {
    case MetaType::BOOL:
    case MetaType::U8:
    case MetaType::I8:
    case MetaType::U16:
    case MetaType::I16:
    case MetaType::U32:
    case MetaType::I32:
    case MetaType::U64:
    case MetaType::I64:
        return true;
    default:
        return false;
    }
}

}  // namespace

MuseGlimmer::~MuseGlimmer() {
    if (ev_df2_tap_) {
        (void) cudaEventDestroy((cudaEvent_t) ev_df2_tap_);
        ev_df2_tap_ = nullptr;
    }
    if (d_df2_backup_) {
        (void) cudaFree(d_df2_backup_);
        d_df2_backup_ = nullptr;
    }
    if (d_df2_stage_) {
        (void) cudaFree(d_df2_stage_);
        d_df2_stage_ = nullptr;
    }
    if (h_df2_ring_) {
        if (h_df2_ring_pageable_) std::free(h_df2_ring_);
        else (void) cudaFreeHost(h_df2_ring_);
        h_df2_ring_ = nullptr;
        h_df2_ring_pageable_ = false;
    }
    df2_.reset();
}

void MuseGlimmer::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    n_full_ = 0;
    n_swa_ = 0;
    swa_wm_.clear();
}

void MuseGlimmer::load_geometry() {
    check_tu_abi("muse_glimmer");
    // External DFlash2 directory (--draft-model pointing to HF config.json + model.safetensors) is loaded in
    // load_block_drafter(), not as an embedded GGUF draft layer in load_shape().
    load_shape();
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };

    n_head_ = shape_i("attention.head_count");
    n_kv_ = shape_i("attention.head_count_kv");
    if (const MetaValue* kl = find("attention.key_length")) {
        head_dim_ = (int) kl->u;
    } else {
        need(n_head_ > 0 && n_embd_ % n_head_ == 0, "bad attention.head_count");
        head_dim_ = n_embd_ / n_head_;
    }
    need(n_head_ > 0 && n_head_ <= 256, "bad attention.head_count");
    need(n_kv_ > 0 && n_head_ % n_kv_ == 0, "bad attention.head_count_kv");
    need(head_dim_ > 0 && head_dim_ % 8 == 0 && head_dim_ <= 256, "bad attention.key_length");
    if (const MetaValue* vl = find("attention.value_length"))
        need((int) vl->u == head_dim_, "the attention's keys and values differ in length");

    // SWA pattern: array of booleans/ints, or integer stride (default 4, matching llama.cpp load_swa_pattern(ml, 4)).
    swa_.assign((size_t) n_layer_, 0);
    bool any_swa = false;
    const MetaValue* pattern = find("attention.sliding_window_pattern");
    if (pattern && pattern->type == MetaType::ARRAY) {
        need(pattern->count == (uint64_t) n_layer_ && pattern->items.size() == (size_t) n_layer_ &&
                 is_int_or_bool(pattern->elem),
             "bad attention.sliding_window_pattern");
        for (int il = 0; il < n_layer_; ++il) {
            const MetaValue& item = pattern->items[(size_t) il];
            need(is_int_or_bool(item.type), "bad attention.sliding_window_pattern element");
            swa_[(size_t) il] = item.u != 0 ? 1 : 0;
            any_swa = any_swa || swa_[(size_t) il] != 0;
        }
    } else {
        const uint32_t stride = (pattern && is_int_or_bool(pattern->type)) ? (uint32_t) pattern->u : 4u;
        for (int il = 0; il < n_layer_; ++il) {
            swa_[(size_t) il] = (stride == 0u || ((uint32_t) il % stride < (stride - 1u))) ? 1 : 0;
            any_swa = any_swa || swa_[(size_t) il] != 0;
        }
    }

    const MetaValue* sw = find("attention.sliding_window");
    window_ = sw ? (int) sw->u : 0;
    need(!any_swa || window_ > 0, "bad attention.sliding_window");

    // Muse Glimmer applies NORM (interleaved) RoPE on SWA layers and NoPE on full layers.
    const MetaValue* rot = find("rope.dimension_count");
    n_rot_swa_ = rot ? (int) rot->u : head_dim_;
    need(n_rot_swa_ >= 0 && n_rot_swa_ <= head_dim_ && n_rot_swa_ % 2 == 0, "bad rope.dimension_count");

    const MetaValue* b_swa = find("rope.freq_base_swa");
    const MetaValue* b_main = find("rope.freq_base");
    const float base_swa = b_swa ? (float) b_swa->num() : (b_main ? (float) b_main->num() : 10000.f);
    need(base_swa > 0.f, "bad rope.freq_base");
    if (const MetaValue* rscale = find("rope.scaling.factor"))
        need(std::fabs((float) rscale->num() - 1.f) < 1e-6f, "rope.scaling.factor is not supported for muse-glimmer");
    theta_swa_ = n_rot_swa_ > 0 ? std::pow(base_swa, -2.f / (float) n_rot_swa_) : 1.f;

    const MetaValue* lscale = find("logit_scale");
    logit_scale_ = lscale ? (float) lscale->num() : 1.f;
    need(std::isfinite(logit_scale_) && logit_scale_ > 0.f, "bad logit_scale");
    const MetaValue* cap = find("final_logit_softcapping");
    softcap_ = cap ? (float) cap->num() : 0.f;
    need(std::isfinite(softcap_) && softcap_ >= 0.f, "bad final_logit_softcapping");

    need(!q8() || head_dim_ % 32 == 0, "--kv q8_0 needs head_dim to be a multiple of 32");
    if (q8()) {
        const size_t row_bytes = (size_t) n_kv_ * head_dim_ + (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
        std::fprintf(stderr, "strata-poly: muse-glimmer q8_0 KV cache: %zu bytes a row\n", row_bytes);
    }
}

void MuseGlimmer::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a) { return upload(tensor(il, n), blk(il, n), a, 1, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };

    L.moe = false;
    L.fixed = true;
    B.swa = swa_[(size_t) il] != 0;
    B.n_rot = B.swa ? n_rot_swa_ : 0;   // SWA layers use interleaved RoPE; Full layers use NoPE.
    B.theta = B.swa ? theta_swa_ : 1.f;
    if (B.swa) ++n_swa_;
    else ++n_full_;

    L.attn_norm = f32("attn_norm.weight", n_embd_);
    B.post_attn = f32("post_attention_norm.weight", n_embd_);
    for (const char* bname : {"attn_qkv.bias", "attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_output.bias"}) {
        if (tensor(il, bname))
            throw std::runtime_error("unsupported model: unexpected bias tensor " + blk(il, bname));
    }

    const int64_t n_q = (int64_t) n_head_ * head_dim_;
    const int64_t n_k = (int64_t) n_kv_ * head_dim_;
    if (const TensorInfo* qkv = tensor(il, "attn_qkv.weight")) {
        B.wqkv = upload(qkv, blk(il, "attn_qkv.weight"), n_embd_, n_q + 2 * n_k, kAnyMat);
        if (B.wqkv.planar)
            throw std::logic_error(blk(il, "attn_qkv.weight") + ": planar repack is unsupported for sliced QKV");
        const size_t row_b = B.wqkv.type == kTypeF32                                       ? (size_t) n_embd_ * sizeof(float)
                             : (B.wqkv.type == kTypeBF16 || B.wqkv.type == kTypeF16) ? (size_t) n_embd_ * sizeof(uint16_t)
                                                                                     : strata::quant::row_bytes((int) B.wqkv.type, n_embd_);
        if (row_b == 0) throw std::runtime_error(blk(il, "attn_qkv.weight") + ": unknown row size");
        uint8_t* base = (uint8_t*) B.wqkv.p;
        B.wq = {base, B.wqkv.type, n_embd_, (int) n_q, B.wqkv.scale, B.wqkv.planar};
        B.wk = {base ? base + (size_t) n_q * row_b : nullptr, B.wqkv.type, n_embd_, (int) n_k, B.wqkv.scale,
                B.wqkv.planar};
        B.wv = {base ? base + (size_t) (n_q + n_k) * row_b : nullptr, B.wqkv.type, n_embd_, (int) n_k, B.wqkv.scale,
                B.wqkv.planar};
    } else {
        B.wq = mat("attn_q.weight", n_embd_, n_q);
        B.wk = mat("attn_k.weight", n_embd_, n_k);
        B.wv = mat("attn_v.weight", n_embd_, n_k);
    }
    B.q_norm = f32("attn_q_norm.weight", head_dim_);
    B.k_norm = f32("attn_k_norm.weight", head_dim_);
    B.wg = mat("attn_gate.weight", n_embd_, n_q);
    B.wo = mat("attn_output.weight", n_q, n_embd_);

    L.ffn_norm = f32("ffn_norm.weight", n_embd_);
    B.post_ffn = f32("post_ffw_norm.weight", n_embd_);
    B.ffn_gate = mat("ffn_gate.weight", n_embd_, n_ff_);
    B.ffn_up = mat("ffn_up.weight", n_embd_, n_ff_);
    B.ffn_down = mat("ffn_down.weight", n_ff_, n_embd_);
}

void MuseGlimmer::load_block_drafter() {
    if (opt_.draft_model.empty() || !opt_.draft || opt_.window <= 1 || dg_) return;
    if (split_ || next_) {
        std::fprintf(stderr, "strata-poly: Muse Glimmer DFlash2 drafter disabled (--layer-split is active)\n");
        return;
    }
    ck(cudaStreamSynchronize(cs(st_)), "muse_glimmer dflash2 load sync");

    DFlash2Drafter::LoadOptions opts;
    opts.target_n_layer = n_layer_;
    opts.target_n_embd = n_embd_;
    opts.target_n_vocab = n_vocab_;
    opts.default_output_multiplier = logit_scale_;
    opts.default_logit_softcap = softcap_;
    opts.ring_window_fallback = true;
    opts.subquad = subquad_requested();
    opts.subquad_max_context = (int) opt_.max_context;
    opts.subquad_top_k = opt_.subquad_top_k;
    // Muse Glimmer's 5-layer hidden=6656 DFlash2 drafter is ~2.9 GiB in Q8_0 vs ~1.6 GiB in Q4_0;
    // default to Q4_0 so 24 GiB GPUs keep ample room for the 30B model + KV cache (STRATA_POLY_DF2_QUANT overrides).
    opts.quant = DFlash2Drafter::WeightQuant::kQ4_0;
    if (const char* eq = std::getenv("STRATA_POLY_DF2_QUANT"); eq && *eq) {
        opts.quant = DFlash2Drafter::WeightQuant::kAuto;
    }
    // Keep the 202K x 256 predecessor/successor selector codebooks in BF16 (+141 MiB vs Q4_0):
    // measured on RX 7900 XTX with Muse-Glimmer-1.5-30B-UD-Q4_K_XL, Q4_0 codebooks drop DFlash2
    // acceptance by >2x (62 vs 140 accepted tokens) whereas Q4_0 weights + BF16 codebooks match Q8_0.
    // STRATA_POLY_DF2_CB_Q4=1 opts back into Q4_0 codebooks.
    opts.codebook_q4 = false;
    opts.head_q4 = opt_.draft_head_q4;
    // Measured on RX 7900 XTX (N=6656, V=202048, Q4_K, nc=7): planar Q4_0 draft head GEMV is 1.40 ms vs 3.27 ms native
    // (2.3x faster) while leaving target output.weight untouched for 100% lossless verification. Auto-enable when free
    // VRAM has headroom after the drafter body (~1.75 GiB) + Q4 head (~721 MiB) + >= 1.0 GiB KV cache margin.
    // Override with STRATA_POLY_DF2_HEAD_Q4=0 (native head) or STRATA_POLY_DRAFT_SCREEN=1 (2-bit shortlist head).
    {
        const char* hq4_env = std::getenv("STRATA_POLY_DF2_HEAD_Q4");
        const char* sc_env = std::getenv("STRATA_POLY_DRAFT_SCREEN");
        const bool want_screen = (sc_env && sc_env[0] == '1');
        const bool hq4_off = (hq4_env && hq4_env[0] == '0');
        const bool hq4_on = (hq4_env && hq4_env[0] == '1');
        if (!opts.head_q4 && !hq4_off && !want_screen &&
            q4_draft_head_type_supported(output_.type) &&
            (n_embd_ % q4_draft_head_type_align(output_.type)) == 0) {
            if (hq4_on) {
                opts.head_q4 = true;
            } else if (!subquad_requested()) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
                    const size_t q4_b = q4_draft_head_bytes(n_embd_, n_vocab_);
                    // Auto-enable planar Q4_0 draft head only when its copy fits within 1/32 of total VRAM
                    // and at least 1/4 of total VRAM remains free for drafter body + KV cache + desktop.
                    // On tighter cards, use the zero-VRAM native head (gfx11 WMMA hip_q6k_head_mul for Q6_K).
                    if (q4_b <= (total_b / 32) && free_b >= q4_b + (total_b / 4)) opts.head_q4 = true;
                } else {
                    (void) cudaGetLastError();
                }
#endif
            }
        }
        opts.head_screen = !opts.head_q4 && want_screen;
    }

    auto d = std::make_unique<DFlash2Drafter>();
    std::string err;
    if (!d->load(opt_.draft_model, device_, err, opts)) {
        std::fprintf(stderr, "strata-poly: Muse Glimmer DFlash2 drafter skipped (%s)\n", err.c_str());
        return;
    }
    // DFlash2 reads raw target token embeddings (no target embedding RMSNorm: see llama.cpp dflash.cpp:675).
    if (!d->bind_host_embed([this](int32_t tok, float* out) { embed(tok, out); }, err)) {
        std::fprintf(stderr, "strata-poly: Muse Glimmer DFlash2 embed bind failed (%s)\n", err.c_str());
        return;
    }
    std::vector<int32_t> draft_vocab;
    if (!d->bind_head(output_.p, output_.type, output_.n_out, draft_vocab, err, output_.scale)) {
        std::fprintf(stderr, "strata-poly: Muse Glimmer DFlash2 head bind failed (%s)\n", err.c_str());
        return;
    }

    const int nt = d->n_taps();
    const size_t tap_floats = (size_t) nt * (size_t) n_embd_;
    const size_t ring_bytes = (size_t) kDf2Ring * tap_floats * sizeof(float);
    const size_t stage_bytes = (size_t) kDf2StageRows * tap_floats * sizeof(float);
    const size_t backup_bytes = (size_t) DFlash2Drafter::kMaxRows * tap_floats * sizeof(float);
    h_df2_ring_pageable_ = false;
    const char* lock_env = std::getenv("STRATA_ARENA_LOCK");
    const bool allow_pin = !(lock_env && lock_env[0] == '0');
    if (!allow_pin || cudaHostAlloc((void**) &h_df2_ring_, ring_bytes, cudaHostAllocDefault) != cudaSuccess) {
        if (allow_pin) (void) cudaGetLastError();
        h_df2_ring_ = (float*) std::malloc(ring_bytes);
        h_df2_ring_pageable_ = (h_df2_ring_ != nullptr);
    }
    if (!h_df2_ring_ ||
        cudaMalloc((void**) &d_df2_stage_, stage_bytes) != cudaSuccess ||
        cudaMalloc((void**) &d_df2_backup_, backup_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "strata-poly: Muse Glimmer DFlash2 ring/stage alloc failed; disabling drafter\n");
        if (d_df2_backup_) {
            (void) cudaFree(d_df2_backup_);
            d_df2_backup_ = nullptr;
        }
        if (d_df2_stage_) {
            (void) cudaFree(d_df2_stage_);
            d_df2_stage_ = nullptr;
        }
        if (h_df2_ring_) {
            if (h_df2_ring_pageable_) std::free(h_df2_ring_);
            else (void) cudaFreeHost(h_df2_ring_);
            h_df2_ring_ = nullptr;
            h_df2_ring_pageable_ = false;
        }
        return;
    }
    cudaEvent_t ev = nullptr;
    ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "muse_glimmer df2 event");
    ev_df2_tap_ = ev;

    df2_tap_slot_.assign((size_t) n_layer_, -1);
    const auto& taps = d->tap_layers();
    for (int s = 0; s < (int) taps.size(); ++s) {
        if (taps[(size_t) s] >= 0 && taps[(size_t) s] < n_layer_) {
            df2_tap_slot_[(size_t) taps[(size_t) s]] = s;
        }
    }

    if (!d->prepare(d->landing(), err)) {
        std::fprintf(stderr, "strata-poly: Muse Glimmer DFlash2 prepare note (%s); running eager\n", err.c_str());
    }
    df2_early_commit_ = false;
    if (const char* ec = std::getenv("STRATA_POLY_DF2_EARLY_COMMIT"); ec && ec[0] == '1') {
        std::string werr;
        if (d->warm_commit(werr)) {
            df2_early_commit_ = true;
        } else {
            std::fprintf(stderr, "strata-poly: Muse Glimmer DFlash2 early commit warm failed (%s)\n", werr.c_str());
        }
    }
    df2_ = std::move(d);
    invalidate_df2();
    std::fprintf(stderr,
                 "strata-poly: Muse Glimmer DFlash2 drafter active (%d layers, %d taps, block=%d, quant=%s, cb=%s, "
                 "head=%s%s%s, %.1f MiB VRAM)\n",
                 df2_->config().num_layers, df2_->n_taps(), df2_->block_size(), df2_->weight_quant_name(),
                 df2_->codebook_q4() ? "q4_0" : "bf16",
                 df2_->head_screen() ? "screen2" : (opts.head_q4 ? "q4_0" : "native"),
                 df2_->subquad_enabled() ? ", subquad=1" : "",
                 df2_early_commit_ ? ", early_commit=1" : "", (double) df2_->vram_bytes() / 1048576.0);
}

void MuseGlimmer::alloc_caches() {
    if (subquad_requested() && !subquad_on()) {
        std::vector<SubQuadLayerDesc> sq;
        for (int il = 0; il < (int) blocks_.size(); ++il)
            if (runs(il) && !blocks_[(size_t) il].swa)
                sq.push_back({il, n_head_, n_kv_, head_dim_, head_dim_, 0.0f});
        init_subquad(sq);
    }
    ring_ = window_ > 0 ? std::min(opt_.max_context, window_ + rows_) : 0;
    keep_ = window_ > 0 ? std::min(window_, ring_) : 0;
    swa_wm_.ensure(std::max<int>({opt_.batch + 1, bound_ + 1, 1}));
    const bool sq = subquad_on();
    const int sq_ring = sq ? subquad_ring() : 0;
    const int score_ctx = sq ? std::min(opt_.max_context, std::max({ring_, sq_ring, 1})) : opt_.max_context;
    const size_t row = (size_t) n_kv_ * head_dim_;
    const size_t scales = (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t);
    if (q8()) {
        size_t codes = 0, all_scales = 0;
        for (int il = 0; il < (int) blocks_.size(); ++il) {
            if (!runs(il)) continue;
            if (blocks_[(size_t) il].swa) {
                codes += 2 * (size_t) ring_ * row;
                all_scales += 2 * (size_t) ring_ * scales;
            } else if (sq) {
                codes += 2 * (size_t) sq_ring * row;
                all_scales += 2 * (size_t) sq_ring * scales;
            }
        }
        uint8_t* rc = codes ? (uint8_t*) seq_alloc(codes, "the attention cache") : nullptr;
        uint8_t* rs = all_scales ? (uint8_t*) seq_alloc(all_scales, "the attention cache") : nullptr;
        for (int il = 0; il < (int) blocks_.size(); ++il) {
            Block& B = blocks_[(size_t) il];
            if (!runs(il)) continue;
            if (B.swa || sq) {
                const size_t rlen = (size_t) (B.swa ? ring_ : sq_ring);
                B.k_codes = (int8_t*) rc;
                rc += rlen * row;
                B.k_scales = (uint16_t*) rs;
                rs += rlen * scales;
                B.v_codes = (int8_t*) rc;
                rc += rlen * row;
                B.v_scales = (uint16_t*) rs;
                rs += rlen * scales;
            } else {
                B.k_codes = (int8_t*) kv_alloc(row, 1);
                B.k_scales = (uint16_t*) kv_alloc(scales, 1);
                B.v_codes = (int8_t*) kv_alloc(row, 1);
                B.v_scales = (uint16_t*) kv_alloc(scales, 1);
            }
        }
        chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * score_ctx), 1, (size_t) rows_);
        return;
    }
    size_t rings = 0;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        if (!runs(il)) continue;
        if (blocks_[(size_t) il].swa) rings += 2 * (size_t) ring_ * row;
        else if (sq) rings += 2 * (size_t) sq_ring * row;
    }
    uint16_t* kv = rings ? (uint16_t*) seq_alloc(rings * sizeof(uint16_t), "the attention cache") : nullptr;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        if (B.swa || sq) {
            const size_t rlen = (size_t) (B.swa ? ring_ : sq_ring);
            B.keys = kv;
            kv += rlen * row;
            B.vals = kv;
            kv += rlen * row;
        } else {
            B.keys = (uint16_t*) kv_alloc(row * sizeof(uint16_t), 1);
            B.vals = (uint16_t*) kv_alloc(row * sizeof(uint16_t), 1);
        }
    }
    chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * score_ctx), 1, (size_t) rows_);
}

void MuseGlimmer::assign_scratch() {
    const size_t n = (size_t) buf_rows_, heads = n * n_head_ * head_dim_, kv = n * n_kv_ * head_dim_;
    const int score_ctx = subquad_on()
                              ? std::min(opt_.max_context, std::max({window_ + buf_rows_, subquad_ring(), 1}))
                              : opt_.max_context;
    qraw_ = fbuf(heads);
    q_ = fbuf(heads);
    kraw_ = fbuf(kv);
    k_ = fbuf(kv);
    v_ = fbuf(kv);
    qkv_ = fbuf((size_t) (n_head_ + 2 * n_kv_) * head_dim_);
    att_ = fbuf(heads);
    gate_ = fbuf(heads);   // elementwise attention output gate: [n, n_head * head_dim]
#if defined(STRATA_GPU_SYCL)
    score_n_ = (size_t) chunk_ * n_head_ * score_ctx;
#else
    score_n_ = std::max((size_t) chunk_ * n_head_ * score_ctx,
                        attend_split_floats(chunk_, n_head_, score_ctx, head_dim_));
#endif
    score_ = fbuf(score_n_);
    if (buf_rows_ >= kStageRows) awork_ = fbuf(heads + heads / 2 + 1 + 3 * n * n_head_);
    if (buf_rows_ >= kStageRows && q8()) {
        work_halves_ = kQ8WorkRows * (size_t) n_kv_ * head_dim_;
        q8w_ = fbuf((2 * work_halves_ + 1) / 2);
    }
}

int MuseGlimmer::widest() const { return std::max({n_head_ * head_dim_, n_ff_, 256}); }

int MuseGlimmer::head_key(int il, int n) const {
    if (blocks_[(size_t) il].swa) return 0;
    if (subquad_on()) return (pos_ + n > subquad_window_at(pos_ + n)) ? 31 : room_key(n);
    return room_key(n);
}

size_t MuseGlimmer::card_row_bytes() const {
    if (subquad_on()) return 0;
    const bool is_q8 = q8();
    const size_t code_row = (size_t) n_kv_ * head_dim_ * (is_q8 ? 1 : sizeof(uint16_t));
    const size_t scale_row = is_q8 ? (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t) : 0;
    return (size_t) n_full_ * 2 * (code_row + scale_row);
}

void MuseGlimmer::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    if (n == 0 || subquad_on()) {
        sync_st("save rows");
        return;
    }
    const bool is_q8 = q8();
    const size_t code_row = (size_t) n_kv_ * head_dim_ * (is_q8 ? 1 : sizeof(uint16_t));
    const size_t scale_row = is_q8 ? (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t) : 0;
    const size_t at_c = (size_t) first * code_row, at_s = (size_t) first * scale_row;
    const size_t n_c = (size_t) n * code_row, n_s = (size_t) n * scale_row;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        const Block& B = blocks_[(size_t) il];
        if (!runs(il) || B.swa || !(is_q8 ? B.k_codes != nullptr : B.keys != nullptr)) continue;
        if (is_q8) {
            ck(cudaMemcpyAsync(dst, (const uint8_t*) B.k_codes + at_c, n_c, cudaMemcpyDeviceToHost, cs(st_)),
               "save rows");
            dst += n_c;
            ck(cudaMemcpyAsync(dst, (const uint8_t*) B.k_scales + at_s, n_s, cudaMemcpyDeviceToHost, cs(st_)),
               "save rows");
            dst += n_s;
            ck(cudaMemcpyAsync(dst, (const uint8_t*) B.v_codes + at_c, n_c, cudaMemcpyDeviceToHost, cs(st_)),
               "save rows");
            dst += n_c;
            ck(cudaMemcpyAsync(dst, (const uint8_t*) B.v_scales + at_s, n_s, cudaMemcpyDeviceToHost, cs(st_)),
               "save rows");
            dst += n_s;
        } else {
            for (const uint16_t* cache : {B.keys, B.vals}) {
                ck(cudaMemcpyAsync(dst, (const uint8_t*) cache + at_c, n_c, cudaMemcpyDeviceToHost, cs(st_)),
                   "save rows");
                dst += n_c;
            }
        }
    }
    sync_st("save rows");
}

void MuseGlimmer::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    if (subquad_on()) return;
    cover(first + n);
    if (n == 0) return;
    const bool is_q8 = q8();
    const size_t code_row = (size_t) n_kv_ * head_dim_ * (is_q8 ? 1 : sizeof(uint16_t));
    const size_t scale_row = is_q8 ? (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t) : 0;
    const size_t at_c = (size_t) first * code_row, at_s = (size_t) first * scale_row;
    const size_t n_c = (size_t) n * code_row, n_s = (size_t) n * scale_row;
    const size_t sk_c = (size_t) (first - from) * code_row, sk_s = (size_t) (first - from) * scale_row;
    const size_t all_c = (size_t) count * code_row, all_s = (size_t) count * scale_row;
    bool copied = false;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        const Block& B = blocks_[(size_t) il];
        if (!runs(il) || B.swa || !(is_q8 ? B.k_codes != nullptr : B.keys != nullptr)) continue;
        if (is_q8) {
            h2d((uint8_t*) B.k_codes + at_c, src + sk_c, n_c);
            src += all_c;
            h2d((uint8_t*) B.k_scales + at_s, src + sk_s, n_s);
            src += all_s;
            h2d((uint8_t*) B.v_codes + at_c, src + sk_c, n_c);
            src += all_c;
            h2d((uint8_t*) B.v_scales + at_s, src + sk_s, n_s);
            src += all_s;
            copied = true;
        } else {
            for (uint16_t* cache : {B.keys, B.vals}) {
                h2d((uint8_t*) cache + at_c, src + sk_c, n_c);
                src += all_c;
            }
            copied = true;
        }
    }
    if (copied) sync_st("load rows");
}

template <class F>
void MuseGlimmer::window_runs(int64_t pos, F&& f) const {
    if (keep_ <= 0 || ring_ <= 0) return;
    for (int64_t p = std::max<int64_t>(0, pos - keep_); p < pos;) {
        const int64_t at = p % ring_, m = std::min<int64_t>(pos - p, ring_ - at);
        f((size_t) (p - (pos - keep_)), (size_t) at, (size_t) m);
        p += m;
    }
}

size_t MuseGlimmer::extra_bytes() const {
    if (n_swa_ == 0 || keep_ <= 0) return 0;
    const bool is_q8 = q8();
    const size_t code_row = (size_t) n_kv_ * head_dim_ * (is_q8 ? 1 : sizeof(uint16_t));
    const size_t scale_row = is_q8 ? (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t) : 0;
    return (size_t) n_swa_ * 2 * (size_t) keep_ * (code_row + scale_row);
}

void MuseGlimmer::save_ring(int il, int64_t pos, uint8_t* rings) {
    const bool is_q8 = q8();
    const size_t code_row = (size_t) n_kv_ * head_dim_ * (is_q8 ? 1 : sizeof(uint16_t));
    const size_t scale_row = is_q8 ? (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t) : 0;
    const size_t whole = 2 * (size_t) keep_ * (code_row + scale_row);
    uint8_t* dst = rings;
    for (int j = 0; j < il; ++j)
        if (runs(j) && blocks_[(size_t) j].swa) dst += whole;
    const Block& B = blocks_[(size_t) il];
    const auto copy_side = [&](const uint8_t* cache, size_t one_row) {
        std::memset(dst, 0, (size_t) keep_ * one_row);
        window_runs(pos, [&](size_t slot, size_t at, size_t m) {
            ck(cudaMemcpyAsync(dst + slot * one_row, cache + at * one_row, m * one_row, cudaMemcpyDeviceToHost,
                               cs(st_)),
               "save state");
        });
        dst += (size_t) keep_ * one_row;
    };
    if (is_q8) {
        copy_side((const uint8_t*) B.k_codes, code_row);
        copy_side((const uint8_t*) B.k_scales, scale_row);
        copy_side((const uint8_t*) B.v_codes, code_row);
        copy_side((const uint8_t*) B.v_scales, scale_row);
        return;
    }
    copy_side((const uint8_t*) B.keys, code_row);
    copy_side((const uint8_t*) B.vals, code_row);
}

void MuseGlimmer::save_layer(int il, int64_t pos, uint8_t* dst) {
    if (!runs(il) || !blocks_[(size_t) il].swa) return;
    save_ring(il, pos, dst + state_n_ * sizeof(float));
}

void MuseGlimmer::save_extra_only(uint8_t* dst) {
    if (!dst || n_swa_ <= 0 || keep_ <= 0) return;
    for (int il = 0; il < (int) blocks_.size(); ++il)
        if (runs(il) && blocks_[(size_t) il].swa) save_ring(il, pos_, dst);
    ck(cudaStreamSynchronize(cs(st_)), "save state");
}

void MuseGlimmer::restore_extra_only(const uint8_t* src, int64_t pos) {
    if (!src || n_swa_ <= 0 || keep_ <= 0) return;
    const bool is_q8 = q8();
    const size_t code_row = (size_t) n_kv_ * head_dim_ * (is_q8 ? 1 : sizeof(uint16_t));
    const size_t scale_row = is_q8 ? (size_t) n_kv_ * (head_dim_ / 32) * sizeof(uint16_t) : 0;
    bool copied = false;
    const auto load_ring = [&](uint8_t* cache, size_t one_row) {
        window_runs(pos, [&](size_t slot, size_t at, size_t m) {
            h2d(cache + at * one_row, src + slot * one_row, m * one_row);
            copied = true;
        });
        src += (size_t) keep_ * one_row;
    };
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        const Block& B = blocks_[(size_t) il];
        if (!runs(il) || !B.swa) continue;
        if (is_q8) {
            load_ring((uint8_t*) B.k_codes, code_row);
            load_ring((uint8_t*) B.k_scales, scale_row);
            load_ring((uint8_t*) B.v_codes, code_row);
            load_ring((uint8_t*) B.v_scales, scale_row);
        } else {
            load_ring((uint8_t*) B.keys, code_row);
            load_ring((uint8_t*) B.vals, code_row);
        }
    }
    if (copied) sync_st("load state");
}

void MuseGlimmer::load_extra(const uint8_t* src, int64_t pos) {
    if (df2_ && df2_owner_seq_ == bound_) invalidate_df2();
    if (!src) return;
    restore_extra_only(src, pos);
    if (ring_ > 0 && n_swa_ > 0) swa_wm_.note_load(bound_, pos, keep_);
}

void MuseGlimmer::begin_step(const int32_t*, int) {
    if (df2_) {
        if (df2_pending_n_ > 0 && !df2_in_replay_) flush_df2_pending();
        df2_->wait_early_commit(st_);
        if (!df2_in_replay_) df2_early_n_ = 0;
    }
}

void MuseGlimmer::on_reset() {
    swa_wm_.reset(bound_);
    if (df2_ && df2_owner_seq_ == bound_) invalidate_df2();
}

void MuseGlimmer::on_copy_seq(int from, int to) {
    swa_wm_.copy(to, from);
    if (df2_ && df2_owner_seq_ == to) invalidate_df2();
}

void MuseGlimmer::invalidate_df2() {
    if (df2_) {
        std::string err;
        (void) df2_->early_commit_sync(err);
        df2_->reset();
    }
    df2_owner_seq_ = -1;
    df2_synced_pos_ = 0;
    df2_warm_tokens_ = 0;
    df2_pending_pos0_ = 0;
    df2_pending_n_ = 0;
    df2_early_pos0_ = 0;
    df2_early_n_ = 0;
    df2_ring_lo_ = 0;
    df2_ring_hi_ = 0;
    df2_ring_dirty_ = false;
}

bool MuseGlimmer::df2_needs_seed() const {
    if (!df2_) return false;
    return df2_owner_seq_ != bound_ || df2_synced_pos_ != pos_ || df2_warm_tokens_ <= 0;
}

void MuseGlimmer::ensure_df2_owner_for_pos(int64_t pos0) {
    if (!df2_) return;
    if (df2_owner_seq_ == bound_ && pos0 <= df2_synced_pos_) {
        if (pos0 < df2_synced_pos_) {
            if (df2_early_n_ > 0) {
                std::string err;
                (void) df2_->early_commit_sync(err);
                df2_early_n_ = 0;
            }
            df2_pending_n_ = 0;
            df2_synced_pos_ = pos0;
            df2_warm_tokens_ = std::min(df2_warm_tokens_, pos0);
        }
        return;
    }
    std::string err;
    (void) df2_->early_commit_sync(err);
    df2_->reset();
    df2_owner_seq_ = bound_;
    df2_synced_pos_ = pos0;
    df2_warm_tokens_ = 0;
    df2_pending_n_ = 0;
    df2_early_n_ = 0;
}

void MuseGlimmer::flush_df2_pending() {
    if (!df2_ || df2_pending_n_ <= 0) return;
    ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "muse_glimmer df2 pending wait");
    std::string err;
    if (!df2_->context(df2_->landing(), df2_pending_n_, df2_pending_pos0_, err)) {
        throw std::runtime_error("Muse Glimmer DFlash2 context failed: " + err);
    }
    df2_pending_n_ = 0;
}

void MuseGlimmer::on_keep_replay(bool active) {
    if (!df2_ || !d_df2_backup_) {
        df2_in_replay_ = active;
        return;
    }
    const size_t bytes =
        (size_t) DFlash2Drafter::kMaxRows * (size_t) df2_->n_taps() * (size_t) n_embd_ * sizeof(float);
    if (active) {
        df2_in_replay_ = true;
        df2_->wait_early_commit(st_);
        ck(cudaMemcpyAsync(d_df2_backup_, df2_->landing(), bytes, cudaMemcpyDeviceToDevice, cs(st_)),
           "muse_glimmer df2 backup");
    } else {
        ck(cudaMemcpyAsync(df2_->landing(), d_df2_backup_, bytes, cudaMemcpyDeviceToDevice, cs(st_)),
           "muse_glimmer df2 restore");
        df2_in_replay_ = false;
    }
}

void MuseGlimmer::record_df2_tap(int slot, int n) {
    const int nt = df2_->n_taps();
    if (!in_read_ && (!df2_in_replay_ || d_df2_backup_ != nullptr) && n <= DFlash2Drafter::kMaxRows) {
        float* dst = df2_->landing() + (size_t) slot * (size_t) n_embd_;
        DFlash2Drafter::tap_copy_rows(r_, n_embd_, dst, (int64_t) nt * n_embd_, n_embd_, n, st_);
        return;
    }
    if (recording_ || df2_in_replay_ || !h_df2_ring_) return;

    const size_t dpitch = (size_t) nt * (size_t) n_embd_ * sizeof(float);
    const size_t spitch = (size_t) n_embd_ * sizeof(float);
    const int64_t p0 = pos_;
    int off = 0;
    while (off < n) {
        const int rslot = (int) ((p0 + off) % kDf2Ring);
        const int m = std::min(n - off, kDf2Ring - rslot);
        float* hdst = h_df2_ring_ + ((size_t) rslot * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
        const float* dsrc = r_ + (size_t) off * (size_t) n_embd_;
        ck(cudaMemcpy2DAsync(hdst, dpitch, dsrc, spitch, spitch, (size_t) m, cudaMemcpyDeviceToHost, cs(st_)),
           "muse_glimmer df2 tap d2h");
        off += m;
    }
    df2_ring_dirty_ = true;
}

void MuseGlimmer::upload_df2_ring(int64_t pos0, int64_t n) {
    if (!df2_ || n <= 0 || !h_df2_ring_ || !d_df2_stage_) {
        df2_ring_dirty_ = false;
        return;
    }
    ck(cudaStreamSynchronize(cs(st_)), "muse_glimmer df2 ring flush sync");
    const int64_t keep = (df2_->config().use_sliding_window && !df2_->subquad_enabled())
                             ? std::min<int64_t>(df2_->config().sliding_window, kDf2Ring)
                             : kDf2Ring;
    const int64_t start = std::max(pos0, pos0 + n - keep);
    const int64_t cnt = (pos0 + n) - start;
    const int nt = df2_->n_taps();
    const size_t row_floats = (size_t) nt * (size_t) n_embd_;
    int64_t done = 0;
    while (done < cnt) {
        const int64_t cur = start + done;
        const int rslot = (int) (cur % kDf2Ring);
        const int m = (int) std::min<int64_t>({(int64_t) kDf2StageRows, cnt - done, (int64_t) (kDf2Ring - rslot)});
        const float* hsrc = h_df2_ring_ + (size_t) rslot * row_floats;
        ck(cudaMemcpyAsync(d_df2_stage_, hsrc, (size_t) m * row_floats * sizeof(float), cudaMemcpyHostToDevice,
                           cs(st_)),
           "muse_glimmer df2 ring h2d");
        ck(cudaStreamSynchronize(cs(st_)), "muse_glimmer df2 ring sync");
        std::string err;
        if (!df2_->context(d_df2_stage_, m, cur, err)) {
            throw std::runtime_error("Muse Glimmer DFlash2 context failed: " + err);
        }
        done += m;
    }
    df2_ring_dirty_ = false;
}

void MuseGlimmer::on_trunk_done(int64_t pos0, int n) {
    if (!df2_ || !df2_early_commit_ || in_read_ || df2_in_replay_ || df2_ring_dirty_ || n < 1 ||
        n > DFlash2Drafter::kMaxRows || rows_of_ || in_step_ || block_pass_) {
        return;
    }
    if (df2_owner_seq_ != bound_ || df2_synced_pos_ != pos0) return;
    ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "muse_glimmer df2 tap event");
    std::string err;
    if (df2_->commit_after(ev_df2_tap_, df2_->landing(), n, pos0, err)) {
        df2_early_pos0_ = pos0;
        df2_early_n_ = n;
    } else {
        df2_early_n_ = 0;
    }
}

void MuseGlimmer::on_eval_done(int64_t pos0, int n) {
    if (!df2_ || n <= 0) return;
    df2_early_n_ = 0;
    ensure_df2_owner_for_pos(pos0);
    if (df2_ring_dirty_) {
        if (df2_pending_n_ > 0) flush_df2_pending();
        upload_df2_ring(pos0, n);
    } else {
        ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "muse_glimmer df2 tap event");
        df2_pending_pos0_ = pos0;
        df2_pending_n_ = n;
    }
    df2_synced_pos_ = pos0 + n;
    df2_warm_tokens_ += n;
}

void MuseGlimmer::on_read_done(int64_t pos0, int n) {
    if (!df2_ || n <= 0) return;
    df2_early_n_ = 0;
    ensure_df2_owner_for_pos(pos0);
    if (df2_pending_n_ > 0) flush_df2_pending();
    if (df2_ring_dirty_) upload_df2_ring(pos0, n);
    df2_synced_pos_ = pos0 + n;
    df2_warm_tokens_ += n;
}

void MuseGlimmer::on_keep(int64_t pos0, int n) {
    if (!df2_ || n <= 0) return;
    if (df2_early_n_ > 0 && df2_early_pos0_ == pos0 && n <= df2_early_n_) {
        df2_early_n_ = 0;
        df2_pending_n_ = 0;
        df2_synced_pos_ = pos0 + n;
        df2_warm_tokens_ += n;
        return;
    }
    df2_early_n_ = 0;
    ensure_df2_owner_for_pos(pos0);
    ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "muse_glimmer df2 tap event");
    df2_pending_pos0_ = pos0;
    df2_pending_n_ = n;
    df2_synced_pos_ = pos0 + n;
    df2_warm_tokens_ += n;
}

void MuseGlimmer::guess_block(int32_t token) {
    block_n_ = 0;
    if (!df2_) return;
    ensure_df2_owner_for_pos(pos_);
    const int room = (int) std::min<int64_t>(opt_.window - 1, opt_.max_context - pos_ - 1);
    const int nd = std::min(room, df2_->block_size() - 1);
    if (nd < 1) return;
    if (nd != df2_->max_drafts()) df2_->set_max_drafts(nd);

    int n_new = 0;
    int64_t pos0 = pos_;
    const float* taps = nullptr;
    if (df2_pending_n_ > 0) {
        if (df2_pending_pos0_ + df2_pending_n_ == pos_) {
            ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "muse_glimmer df2 wait tap");
            n_new = df2_pending_n_;
            pos0 = df2_pending_pos0_;
            taps = df2_->landing();
        }
        df2_pending_n_ = 0;
    }

    int32_t toks[DFlash2Drafter::kMaxDrafts] = {};
    float probs[DFlash2Drafter::kMaxDrafts] = {};
    std::string err;
    if (!df2_->draft(taps, n_new, pos0, token, toks, probs, err)) {
        throw std::runtime_error("Muse Glimmer DFlash2 draft failed: " + err);
    }
    for (int i = 0; i < nd; ++i) {
        h_block_[i] = {toks[i], probs[i]};
    }
    block_n_ = nd;
}

void MuseGlimmer::store(const float* x, const Block& B, int64_t pos, int n, bool value) {
    const int width = n_kv_ * head_dim_;
    const int rlen = B.swa ? ring_ : (subquad_on() ? subquad_ring() : 0);
    if (q8()) {
        int8_t* codes = value ? B.v_codes : B.k_codes;
        uint16_t* scales = value ? B.v_scales : B.k_scales;
        if (recording_) return store_q8_at(x, codes, scales, width, at_, n, rlen, st_);
        if (rlen <= 0) return store_q8(x, codes, scales, width, pos, n, st_);
        for (int off = 0; off < n;) {
            const int at = (int) ((pos + off) % rlen), head = std::min(n - off, rlen - at);
            store_q8(x + (size_t) off * width, codes, scales, width, at, head, st_);
            off += head;
        }
        return;
    }
    uint16_t* cache = value ? B.vals : B.keys;
    if (recording_) return store_f16_at(x, cache, width, at_, n, rlen, st_);
    if (rlen <= 0) return store_f16(x, cache, width, pos, n, st_);
    for (int off = 0; off < n;) {
        const int at = (int) ((pos + off) % rlen), head = std::min(n - off, rlen - at);
        store_f16(x + (size_t) off * width, cache, width, at, head, st_);
        off += head;
    }
}

void MuseGlimmer::attn(Block& B, int64_t pos, int n, const void* xq_in) {
    if (rows_of_) return attn_rows(B, n, xq_in);
    const int il = (int) (&B - blocks_.data());
    const int sq_slot = (!B.swa && subquad_on()) ? subquad_slot(il) : -1;
    const size_t hq = (size_t) n_head_ * head_dim_, kv = (size_t) n_kv_ * head_dim_;
    const bool fused_one = (n == 1 && B.wqkv.p != nullptr);
    {
        SameX same(*this);
        if (fused_one) {
            lin(B.wqkv, xn_, qkv_, 1, xq_in);
            lin(B.wg, xn_, gate_, 1, xq_in);
        } else {
            lin_pair(B.wq, B.wg, xn_, qraw_, gate_, n, xq_in);
            lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_in);
        }
    }
    const float* qsrc = fused_one ? qkv_ : qraw_;
    const float* ksrc = fused_one ? qkv_ + hq : kraw_;
    const float* vsrc = fused_one ? qkv_ + hq + kv : v_;

    const long long* at = recording_ ? at_ : nullptr;
    const long long* rot = at ? at + 1 : nullptr;
    // QK-norm (attn_q_norm absorbs qk_scale_factor; attn_k_norm is ones) + interleaved RoPE on SWA / NoPE on Full.
    head_norm_rope(qsrc, head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, B.n_rot, B.theta, pos, n, rms_eps_, st_,
                   nullptr, nullptr, 1, rot, /*interleaved=*/true);
    head_norm_rope(ksrc, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, B.n_rot, B.theta, pos, n, rms_eps_, st_,
                   nullptr, nullptr, 1, rot, /*interleaved=*/true);
    store(k_, B, pos, n, false);
    store(vsrc, B, pos, n, true);
    if (sq_slot >= 0) subquad_append_d2h(bound_, sq_slot, pos, n, k_, (int) kv, vsrc, (int) kv);

    const float scale = 1.f / std::sqrt((float) head_dim_);
    const int window = B.swa ? window_ : (sq_slot >= 0 ? subquad_window_at(pos + n) : 0);
    const int ring = B.swa ? ring_ : (sq_slot >= 0 ? subquad_ring() : 0);
    float* near_ml = (sq_slot >= 0 && pos + n > window) ? subquad_near_ml() : nullptr;
    const bool is_q8 = q8();
    const Kvq8 kq = is_q8 ? Kvq8{B.k_codes, B.k_scales} : Kvq8{};
    const Kvq8 vq = is_q8 ? Kvq8{B.v_codes, B.v_scales} : Kvq8{};
    if (n >= kStageRows) {
        uint16_t* kw = is_q8 ? (uint16_t*) q8w_ : nullptr;
        uint16_t* vw = is_q8 ? kw + work_halves_ : nullptr;
        attend_batch(blas_, q_, is_q8 ? nullptr : B.keys, is_q8 ? nullptr : B.vals, pos, n, score_, score_n_, awork_,
                     att_, head_dim_, n_head_, n_kv_, scale, st_, window, ring, false, kq, vq, kw, vw,
                     is_q8 ? work_halves_ : 0, nullptr, near_ml);
    } else {
        attend(q_, is_q8 ? nullptr : B.keys, is_q8 ? nullptr : B.vals, pos, n, score_, chunk_, att_, head_dim_, n_head_,
               n_kv_, scale, st_, window, ring, false, at,
               !at ? 0 : window > 0 ? std::min({window + n - 1, room(n), opt_.max_context}) : room(n), score_n_, kq, vq,
               nullptr, 0, near_ml);
    }
    if (near_ml) subquad_merge_far(bound_, sq_slot, pos, n, n_head_, head_dim_, head_dim_, scale, q_, att_, near_ml);
    // Elementwise attention output gate: att_ *= sigmoid(gate_) before o_proj (fused with Q8_1 quant on decode/verify).
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (!opt_.dump && n < kStageRows && (hq % 32) == 0 && q8_ != nullptr &&
        B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 && B.wo.type != kTypeF16) {
        mul_sigmoid_q8(att_, gate_, q8_, (int) hq, n, st_);
        lin(B.wo, att_, ao_, n, q8_);
        return;
    }
#endif
    mul_sigmoid(att_, gate_, (int) hq, n, (int) hq, /*one_gate=*/false, st_);
    lin(B.wo, att_, ao_, n);
}

void MuseGlimmer::attn_rows(Block& B, int n, const void* xq_in) {
    {
        SameX same(*this);
        lin_pair(B.wq, B.wg, xn_, qraw_, gate_, n, xq_in);
        lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_in);
    }
    const size_t hq = (size_t) n_head_ * head_dim_, kv = (size_t) n_kv_ * head_dim_;
#if !defined(STRATA_GPU_SYCL)
    head_norm_rope_rows(qraw_, head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, B.n_rot, B.theta, n, rms_eps_, st_, 1,
                        at_ + 1, /*interleaved=*/true);
    head_norm_rope_rows(kraw_, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, B.n_rot, B.theta, n, rms_eps_, st_, 1,
                        at_ + 1, /*interleaved=*/true);
#else
    for (int i = 0; i < n; ++i) {
        const long long* ai = at_ + 2 * i;
        head_norm_rope(qraw_ + i * hq, head_dim_, fp(B.q_norm), q_ + i * hq, head_dim_, n_head_, B.n_rot, B.theta, 0, 1,
                       rms_eps_, st_, nullptr, nullptr, 1, ai + 1, /*interleaved=*/true);
        head_norm_rope(kraw_ + i * kv, head_dim_, fp(B.k_norm), k_ + i * kv, head_dim_, n_kv_, B.n_rot, B.theta, 0, 1,
                       rms_eps_, st_, nullptr, nullptr, 1, ai + 1, /*interleaved=*/true);
    }
#endif
    const int il = (int) (&B - blocks_.data());
    const int sq_slot = (!B.swa && subquad_on()) ? subquad_slot(il) : -1;
    const float scale = 1.f / std::sqrt((float) head_dim_);
    const int window = B.swa ? window_ : (sq_slot >= 0 ? subquad_window() : 0);
    const int ring = B.swa ? ring_ : (sq_slot >= 0 ? subquad_ring() : 0);
    const bool is_q8 = q8();
    for (int i = 0; i < n; ++i) {
        const Row& r = rows_of_[i];
        const long long* ai = at_ + 2 * i;
        uint16_t* kch = is_q8 ? nullptr : (uint16_t*) seq_buf(r.seq, B.keys);
        uint16_t* vch = is_q8 ? nullptr : (uint16_t*) seq_buf(r.seq, B.vals);
        const Kvq8 kq = is_q8 ? Kvq8{(int8_t*) seq_buf(r.seq, B.k_codes), (uint16_t*) seq_buf(r.seq, B.k_scales)}
                              : Kvq8{};
        const Kvq8 vq = is_q8 ? Kvq8{(int8_t*) seq_buf(r.seq, B.v_codes), (uint16_t*) seq_buf(r.seq, B.v_scales)}
                              : Kvq8{};
        if (is_q8) {
            store_q8_at(k_ + i * kv, (int8_t*) kq.codes, (uint16_t*) kq.scales, (int) kv, ai, 1, ring, st_);
            store_q8_at(v_ + i * kv, (int8_t*) vq.codes, (uint16_t*) vq.scales, (int) kv, ai, 1, ring, st_);
        } else {
            store_f16_at(k_ + i * kv, kch, (int) kv, ai, 1, ring, st_);
            store_f16_at(v_ + i * kv, vch, (int) kv, ai, 1, ring, st_);
        }
        if (sq_slot >= 0) subquad_append_d2h(r.seq, sq_slot, r.pos, 1, k_ + i * kv, (int) kv, v_ + i * kv, (int) kv);
        const int r_win = B.swa ? window : (sq_slot >= 0 ? subquad_window_at(r.pos + 1) : 0);
        const int64_t keep = pos_;
        pos_ = r.pos;
        const int sized = r_win > 0 ? std::min(r_win, opt_.max_context) : room(1);
        pos_ = keep;
        float* near_ml = (sq_slot >= 0 && r.pos + 1 > r_win) ? subquad_near_ml() : nullptr;
        attend(q_ + i * hq, kch, vch, r.pos, 1, score_, chunk_, att_ + i * hq, head_dim_, n_head_, n_kv_, scale, st_,
               r_win, ring, false, ai, sized, score_n_, kq, vq, nullptr, 0, near_ml);
        if (near_ml) subquad_merge_far(r.seq, sq_slot, r.pos, 1, n_head_, head_dim_, head_dim_, scale,
                                       q_ + i * hq, att_ + i * hq, near_ml);
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (!opt_.dump && n < kStageRows && (hq % 32) == 0 && q8_ != nullptr &&
        B.wo.type != kTypeF32 && B.wo.type != kTypeBF16 && B.wo.type != kTypeF16) {
        mul_sigmoid_q8(att_, gate_, q8_, (int) hq, n, st_);
        lin(B.wo, att_, ao_, n, q8_);
        return;
    }
#endif
    mul_sigmoid(att_, gate_, (int) hq, n, (int) hq, /*one_gate=*/false, st_);
    lin(B.wo, att_, ao_, n);
}

void MuseGlimmer::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    const int all = n * n_embd_;

    // Pre-attention norm -> gated attention -> post-attention norm (eps = 1e-8) -> residual add -> pre-FFN norm.
    const void* attn_xq = nullptr;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    const bool fuse_q8 = !opt_.dump && n < kStageRows && xq_ != nullptr && (n_embd_ % 32) == 0;
    if (fuse_q8) {
        rms_norm_q8(r_, fp(L.attn_norm), xn_, xq_, n_embd_, n, rms_eps_, st_);
        attn_xq = xq_;
    } else
#endif
    {
        rms_norm(r_, fp(L.attn_norm), xn_, n_embd_, n, rms_eps_, st_);
        if (n < kStageRows && xq_) {
            kernels::native_quantize_q8_1(xn_, xq_, all, 1, st_);
            attn_xq = xq_;
        }
    }
    dbg("attn_in", il, xn_, n_embd_);
    attn(B, pos_, n, attn_xq);
    dbg("attn", il, ao_, n_embd_);

    const void* ffn_xq = nullptr;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (fuse_q8) {
        post_rms_add_rms_q8(ao_, fp(B.post_attn), r_, fp(L.ffn_norm), xn_, xq_, n_embd_, n, kPostNormEps, rms_eps_,
                            st_);
        ffn_xq = xq_;
    } else
#endif
    {
        rms_norm(ao_, fp(B.post_attn), cur_, n_embd_, n, kPostNormEps, st_);
        axpy(cur_, 1.f, r_, all, true, st_);
        rms_norm(r_, fp(L.ffn_norm), xn_, n_embd_, n, rms_eps_, st_);
        if (n < kStageRows && xq_) {
            kernels::native_quantize_q8_1(xn_, xq_, all, 1, st_);
            ffn_xq = xq_;
        }
    }
    dbg("ffn_in", il, xn_, n_embd_);

    // Bias-free SwiGLU dense FFN -> post-FFN norm (eps = 1e-8) -> residual add.
    {
        SameX same(*this);
        lin_pair(B.ffn_gate, B.ffn_up, xn_, g_, u_, n, ffn_xq);
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (!opt_.dump && n < kStageRows && (n_ff_ % 32) == 0 && q8_ != nullptr &&
        B.ffn_down.type != kTypeF32 && B.ffn_down.type != kTypeBF16 && B.ffn_down.type != kTypeF16) {
        swiglu_q8(g_, u_, q8_, n_ff_, n, st_);
        lin(B.ffn_down, h_, fo_, n, q8_);
    } else
#endif
    {
        swiglu_clamp(g_, u_, h_, n * n_ff_, INFINITY, st_);
        lin(B.ffn_down, h_, fo_, n);
    }
    dbg("ffn", il, fo_, n_embd_);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (!opt_.dump) {
        post_rms_add(fo_, fp(B.post_ffn), r_, n_embd_, n, kPostNormEps, st_);
    } else
#endif
    {
        rms_norm(fo_, fp(B.post_ffn), cur_, n_embd_, n, kPostNormEps, st_);
        axpy(cur_, 1.f, r_, all, true, st_);
    }

    // DFlash2 target_layer_ids (e.g. [1, 13, 25, 37, 49]) capture the residual output of layer `il`
    // (equivalently the block input to layer `il + 1`, matching Qwen4 DFlash2 / vLLM aux_hidden_state_layers).
    if (df2_ && !rows_of_ && !in_step_ && !block_pass_ && il < (int) df2_tap_slot_.size()) {
        const int slot = df2_tap_slot_[(size_t) il];
        if (slot >= 0) record_df2_tap(slot, n);
    }
}

void MuseGlimmer::output_rows(int first, int rows, float* h) {
    rms_norm(r_ + (size_t) first * n_embd_, fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
}

const void* MuseGlimmer::output_rows_q8(int first, int rows, float* h, void* xq_out) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (!opt_.dump && xq_out && (n_embd_ % 32) == 0 &&
        output_.type != kTypeF32 && output_.type != kTypeBF16 && output_.type != kTypeF16) {
        rms_norm_q8(r_ + (size_t) first * n_embd_, fp(out_norm_), h, xq_out, n_embd_, rows, rms_eps_, st_);
        return xq_out;
    }
#endif
    output_rows(first, rows, h);
    return nullptr;
}

void MuseGlimmer::finish_logits(float* logits, int rows) {
    const size_t total = (size_t) rows * (size_t) n_vocab_;
    if (logit_scale_ != 1.f) {
        axpy(logits, logit_scale_, logits, (int) total, false, st_);
    }
    if (softcap_ > 0.f) {
        softcap(logits, total, softcap_, st_);
    }
}

}  // namespace strata::poly
