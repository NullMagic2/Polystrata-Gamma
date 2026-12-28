//! C99/C++20 `extern "C"` FFI entry points matching `include/strata_subquad.h`.
//! Every entry point validates pointers/bounds and wraps execution in `std::panic::catch_unwind`
//! so no panic can ever unwind across the FFI boundary.

use crate::config::{SubQuadConfig, SubQuadLayerSpec, SubQuadLayerSpecEx, SubQuadStats};
use crate::SubQuadEngine;
use std::ffi::CStr;
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

#[no_mangle]
pub unsafe extern "C" fn strata_subquad_default_config(out_cfg: *mut SubQuadConfig) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !out_cfg.is_null() {
            *out_cfg = SubQuadConfig::default();
        }
    }));
}

#[no_mangle]
pub unsafe extern "C" fn strata_subquad_create(
    cfg: *const SubQuadConfig,
    layers: *const SubQuadLayerSpec,
) -> *mut SubQuadEngine {
    catch_unwind(AssertUnwindSafe(|| {
        if cfg.is_null() || layers.is_null() {
            return core::ptr::null_mut();
        }
        let cfg_ref = &*cfg;
        if cfg_ref.num_layers <= 0 {
            return core::ptr::null_mut();
        }
        let layer_slice = core::slice::from_raw_parts(layers, cfg_ref.num_layers as usize);
        match SubQuadEngine::new(cfg_ref, layer_slice) {
            Ok(eng) => Box::into_raw(Box::new(eng)),
            Err(_) => core::ptr::null_mut(),
        }
    }))
    .unwrap_or(core::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn strata_subquad_create_ex(
    cfg: *const SubQuadConfig,
    layers: *const SubQuadLayerSpecEx,
) -> *mut SubQuadEngine {
    catch_unwind(AssertUnwindSafe(|| {
        if cfg.is_null() || layers.is_null() {
            return core::ptr::null_mut();
        }
        let cfg_ref = &*cfg;
        if cfg_ref.num_layers <= 0 {
            return core::ptr::null_mut();
        }
        let layer_slice = core::slice::from_raw_parts(layers, cfg_ref.num_layers as usize);
        match SubQuadEngine::new_ex(cfg_ref, layer_slice) {
            Ok(eng) => Box::into_raw(Box::new(eng)),
            Err(_) => core::ptr::null_mut(),
        }
    }))
    .unwrap_or(core::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn strata_subquad_destroy(engine: *mut SubQuadEngine) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !engine.is_null() {
            drop(Box::from_raw(engine));
        }
    }));
}

#[no_mangle]
pub unsafe extern "C" fn strata_subquad_load_distilled_indexer(
    engine: *mut SubQuadEngine,
    path: *const c_char,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() || path.is_null() {
            return -1;
        }
        let Ok(c_str) = CStr::from_ptr(path).to_str() else {
            return -1;
        };
        let eng = &mut *engine;
        match eng.load_distilled_indexer(Path::new(c_str)) {
            Ok(()) => 0,
            Err(code) => code,
        }
    }))
    .unwrap_or(-4)
}

#[no_mangle]
pub unsafe extern "C" fn strata_subquad_append_kv_f32(
    engine: *mut SubQuadEngine,
    seq_id: i32,
    layer: i32,
    pos: i32,
    n_tokens: i32,
    k_f32: *const f32,
    v_f32: *const f32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() || seq_id < 0 || layer < 0 || pos < 0 || n_tokens < 0 {
            return -1;
        }
        let eng = &mut *engine;
        let Some(spec) = eng.layer_spec(layer as usize) else {
            return -1;
        };
        if n_tokens == 0 {
            return eng
                .append_kv_f32(seq_id as usize, layer as usize, pos as usize, 0, &[], &[])
                .err()
                .unwrap_or(0);
        }
        if k_f32.is_null() || v_f32.is_null() {
            return -1;
        }
        let Some(k_len) = (n_tokens as usize)
            .checked_mul(spec.num_kv_heads)
            .and_then(|n| n.checked_mul(spec.k_dim))
        else {
            return -1;
        };
        let Some(v_len) = (n_tokens as usize)
            .checked_mul(spec.num_kv_heads)
            .and_then(|n| n.checked_mul(spec.v_dim))
        else {
            return -1;
        };
        let k_slice = core::slice::from_raw_parts(k_f32, k_len);
        let v_slice = core::slice::from_raw_parts(v_f32, v_len);
        match eng.append_kv_f32(seq_id as usize, layer as usize, pos as usize, n_tokens as usize, k_slice, v_slice) {
            Ok(()) => 0,
            Err(code) => code,
        }
    }))
    .unwrap_or(-4)
}

#[no_mangle]
pub unsafe extern "C" fn strata_subquad_append_kv_f16(
    engine: *mut SubQuadEngine,
    seq_id: i32,
    layer: i32,
    pos: i32,
    n_tokens: i32,
    k_f16: *const u16,
    v_f16: *const u16,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() || seq_id < 0 || layer < 0 || pos < 0 || n_tokens < 0 {
            return -1;
        }
        let eng = &mut *engine;
        let Some(spec) = eng.layer_spec(layer as usize) else {
            return -1;
        };
        if n_tokens == 0 {
            return eng
                .append_kv_f16(seq_id as usize, layer as usize, pos as usize, 0, &[], &[])
                .err()
                .unwrap_or(0);
        }
        if k_f16.is_null() || v_f16.is_null() {
            return -1;
        }
        let Some(k_len) = (n_tokens as usize)
            .checked_mul(spec.num_kv_heads)
            .and_then(|n| n.checked_mul(spec.k_dim))
        else {
            return -1;
        };
        let Some(v_len) = (n_tokens as usize)
            .checked_mul(spec.num_kv_heads)
            .and_then(|n| n.checked_mul(spec.v_dim))
        else {
            return -1;
        };
        let k_slice = core::slice::from_raw_parts(k_f16, k_len);
        let v_slice = core::slice::from_raw_parts(v_f16, v_len);
        match eng.append_kv_f16(seq_id as usize, layer as usize, pos as usize, n_tokens as usize, k_slice, v_slice) {
            Ok(()) => 0,
            Err(code) => code,
        }
    }))
    .unwrap_or(-4)
}

#[no_mangle]
pub unsafe extern "C" fn strata_subquad_attend_far_f32(
    engine: *mut SubQuadEngine,
    seq_id: i32,
    layer: i32,
    q_pos_start: i32,
    n_queries: i32,
    local_window: i32,
    scale: f32,
    q_f32: *const f32,
    out_far_f32: *mut f32,
    lse_far_f32: *mut f32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() || seq_id < 0 || layer < 0 || n_queries < 0 || !scale.is_finite() {
            return -1;
        }
        if n_queries == 0 {
            return 0;
        }
        if q_f32.is_null() || out_far_f32.is_null() || lse_far_f32.is_null() {
            return -1;
        }
        let eng = &mut *engine;
        let Some(spec) = eng.layer_spec(layer as usize).cloned() else {
            return -1;
        };
        let nq = n_queries as usize;
        let Some(q_len) = nq.checked_mul(spec.num_q_heads).and_then(|n| n.checked_mul(spec.k_dim)) else {
            return -1;
        };
        let Some(out_len) = nq.checked_mul(spec.num_q_heads).and_then(|n| n.checked_mul(spec.v_dim)) else {
            return -1;
        };
        let Some(lse_len) = nq.checked_mul(spec.num_q_heads) else {
            return -1;
        };
        let q_slice = core::slice::from_raw_parts(q_f32, q_len);
        let out_slice = core::slice::from_raw_parts_mut(out_far_f32, out_len);
        let lse_slice = core::slice::from_raw_parts_mut(lse_far_f32, lse_len);
        match eng.attend_far_f32(
            seq_id as usize,
            layer as usize,
            q_pos_start,
            nq,
            local_window,
            scale,
            q_slice,
            out_slice,
            lse_slice,
        ) {
            Ok(()) => 0,
            Err(code) => code,
        }
    }))
    .unwrap_or(-4)
}

#[no_mangle]
pub unsafe extern "C" fn strata_subquad_route_pages_f32(
    engine: *mut SubQuadEngine,
    seq_id: i32,
    layer: i32,
    q_pos: i32,
    far_end: i32,
    scale: f32,
    q_f32: *const f32,
    out_pages: *mut i32,
    max_out_pages: i32,
    out_bg_f32: *mut f32,
    lse_bg_f32: *mut f32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() || seq_id < 0 || layer < 0 || max_out_pages < 0 || q_f32.is_null() || !scale.is_finite() {
            return -1;
        }
        if max_out_pages > 0 && out_pages.is_null() {
            return -1;
        }
        let eng = &mut *engine;
        let Some(spec) = eng.layer_spec(layer as usize).cloned() else {
            return -1;
        };
        let q_slice = core::slice::from_raw_parts(q_f32, spec.num_q_heads * spec.k_dim);
        let pages_slice = if max_out_pages == 0 {
            &mut [][..]
        } else {
            core::slice::from_raw_parts_mut(out_pages, max_out_pages as usize)
        };
        let bg_pair = if !out_bg_f32.is_null() && !lse_bg_f32.is_null() {
            Some((
                core::slice::from_raw_parts_mut(out_bg_f32, spec.num_q_heads * spec.v_dim),
                core::slice::from_raw_parts_mut(lse_bg_f32, spec.num_q_heads),
            ))
        } else if out_bg_f32.is_null() && lse_bg_f32.is_null() {
            None
        } else {
            return -1;
        };
        match eng.route_pages_f32(seq_id as usize, layer as usize, q_pos, far_end, scale, q_slice, pages_slice, bg_pair)
        {
            Ok(n) => n as i32,
            Err(code) => code,
        }
    }))
    .unwrap_or(-4)
}

#[no_mangle]
pub unsafe extern "C" fn strata_subquad_seq_len(
    engine: *const SubQuadEngine,
    seq_id: i32,
    layer: i32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() || seq_id < 0 || layer < 0 {
            return -1;
        }
        (&*engine)
            .seq_len(seq_id as usize, layer as usize)
            .map(|n| n as i32)
            .unwrap_or(-1)
    }))
    .unwrap_or(-4)
}

#[no_mangle]
pub unsafe extern "C" fn strata_subquad_truncate(
    engine: *mut SubQuadEngine,
    seq_id: i32,
    new_len: i32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() || seq_id < 0 || new_len < 0 {
            return -1;
        }
        match (&mut *engine).truncate(seq_id as usize, new_len as usize) {
            Ok(()) => 0,
            Err(code) => code,
        }
    }))
    .unwrap_or(-4)
}

#[no_mangle]
pub unsafe extern "C" fn strata_subquad_reset(engine: *mut SubQuadEngine, seq_id: i32) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() || seq_id < 0 {
            return -1;
        }
        match (&mut *engine).reset(seq_id as usize) {
            Ok(()) => 0,
            Err(code) => code,
        }
    }))
    .unwrap_or(-4)
}

#[no_mangle]
pub unsafe extern "C" fn strata_subquad_copy_seq(
    engine: *mut SubQuadEngine,
    src_seq: i32,
    dst_seq: i32,
    max_len: i32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() || src_seq < 0 || dst_seq < 0 {
            return -1;
        }
        let cap = if max_len < 0 { None } else { Some(max_len as usize) };
        match (&mut *engine).copy_seq(src_seq as usize, dst_seq as usize, cap) {
            Ok(()) => 0,
            Err(code) => code,
        }
    }))
    .unwrap_or(-4)
}

#[no_mangle]
pub unsafe extern "C" fn strata_subquad_export_rows(
    engine: *const SubQuadEngine,
    seq_id: i32,
    row_start: i32,
    row_end: i32,
    out_buf: *mut u8,
    buf_cap: u64,
) -> i64 {
    catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() || seq_id < 0 || row_start < 0 || row_end < row_start {
            return -1;
        }
        let eng = &*engine;
        if out_buf.is_null() {
            if buf_cap != 0 {
                return -1;
            }
            return eng
                .export_rows_size(seq_id as usize, row_start as usize, row_end as usize)
                .map(|n| n as i64)
                .unwrap_or(-1);
        }
        let dst = core::slice::from_raw_parts_mut(out_buf, buf_cap as usize);
        match eng.export_rows(seq_id as usize, row_start as usize, row_end as usize, dst) {
            Ok(n) => n as i64,
            Err(code) => code as i64,
        }
    }))
    .unwrap_or(-4)
}

#[no_mangle]
pub unsafe extern "C" fn strata_subquad_import_rows(
    engine: *mut SubQuadEngine,
    seq_id: i32,
    row_start: i32,
    row_end: i32,
    buf: *const u8,
    buf_len: u64,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() || seq_id < 0 || row_start < 0 || row_end < row_start || buf.is_null() {
            return -1;
        }
        let src = core::slice::from_raw_parts(buf, buf_len as usize);
        match (&mut *engine).import_rows(seq_id as usize, row_start as usize, row_end as usize, src) {
            Ok(()) => 0,
            Err(code) => code,
        }
    }))
    .unwrap_or(-4)
}

#[no_mangle]
pub unsafe extern "C" fn strata_subquad_get_stats(
    engine: *const SubQuadEngine,
    out_stats: *mut SubQuadStats,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !engine.is_null() && !out_stats.is_null() {
            *out_stats = (&*engine).stats();
        }
    }));
}

#[no_mangle]
pub unsafe extern "C" fn strata_subquad_plan_gpu_tier(
    engine: *const SubQuadEngine,
    free_vram_bytes: u64,
    total_vram_bytes: u64,
    max_context_tokens: i32,
    out_gpu_cap_tokens: *mut i32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() || out_gpu_cap_tokens.is_null() || max_context_tokens < 0 {
            return -1;
        }
        let cap = (&*engine).plan_gpu_tier(
            free_vram_bytes,
            total_vram_bytes,
            max_context_tokens as usize,
        );
        *out_gpu_cap_tokens = cap.min(i32::MAX as usize) as i32;
        0
    }))
    .unwrap_or(-4)
}

#[no_mangle]
pub unsafe extern "C" fn strata_subquad_plan_lookup(
    engine: *const SubQuadEngine,
    far_tokens: i32,
    out_anchor_pages: *mut i32,
    out_beam_supers: *mut i32,
    out_top_k_pages: *mut i32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null()
            || out_anchor_pages.is_null()
            || out_beam_supers.is_null()
            || out_top_k_pages.is_null()
        {
            return -1;
        }
        let ft = if far_tokens <= 0 { 0usize } else { far_tokens as usize };
        let (anchors, beam_s, top_k) = (&*engine).plan_lookup(ft);
        *out_anchor_pages = anchors as i32;
        *out_beam_supers = beam_s as i32;
        *out_top_k_pages = top_k as i32;
        0
    }))
    .unwrap_or(-4)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SubQuadExportedIndexer {
    pub d_idx: i32,
    pub is_distilled: i32,
    pub num_salience_protos: i32,
    pub rms_eps: f32,
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn strata_subquad_export_gpu_indexer(
    engine: *const SubQuadEngine,
    layer: i32,
    out_meta: *mut SubQuadExportedIndexer,
    out_k_proj_t: *mut f32,
    out_k_proj_bias: *mut f32,
    out_k_norm_weight: *mut f32,
    out_salience_q: *mut f32,
    out_salience_scale: *mut f32,
    out_q_proj_t: *mut f32,
    out_q_proj_bias: *mut f32,
    out_proto_scale: *mut f32,
    out_box_weight: *mut f32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() || layer < 0 || out_meta.is_null() {
            return -1;
        }
        let eng = &*engine;
        let idx_l = layer as usize;
        let (Some(spec), Some(indexer)) = (eng.layer_spec(idx_l), eng.indexer(idx_l)) else {
            return -1;
        };
        let (d_idx, is_dist, s_cnt, eps) = indexer.export_meta();
        *out_meta = SubQuadExportedIndexer {
            d_idx: d_idx as i32,
            is_distilled: i32::from(is_dist),
            num_salience_protos: s_cnt as i32,
            rms_eps: eps,
        };
        if out_k_proj_t.is_null() {
            return 0;
        }
        if out_k_proj_bias.is_null()
            || out_k_norm_weight.is_null()
            || out_salience_q.is_null()
            || out_salience_scale.is_null()
            || out_q_proj_t.is_null()
            || out_q_proj_bias.is_null()
            || out_proto_scale.is_null()
            || out_box_weight.is_null()
        {
            return -1;
        }
        let hk = spec.num_kv_heads;
        let hq = spec.num_q_heads;
        let kd = spec.k_dim;
        indexer.export_gpu_tensors(
            core::slice::from_raw_parts_mut(out_k_proj_t, hk * d_idx * kd),
            core::slice::from_raw_parts_mut(out_k_proj_bias, hk * d_idx),
            core::slice::from_raw_parts_mut(out_k_norm_weight, hk * d_idx),
            core::slice::from_raw_parts_mut(out_salience_q, hk * s_cnt * d_idx),
            core::slice::from_raw_parts_mut(out_salience_scale, hk * s_cnt),
            core::slice::from_raw_parts_mut(out_q_proj_t, hq * d_idx * kd),
            core::slice::from_raw_parts_mut(out_q_proj_bias, hq * d_idx),
            core::slice::from_raw_parts_mut(out_proto_scale, hq),
            core::slice::from_raw_parts_mut(out_box_weight, hk * d_idx),
        );
        0
    }))
    .unwrap_or(-4)
}
