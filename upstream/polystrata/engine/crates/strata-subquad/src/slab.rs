//! Generalized, hardware-agnostic demand-paged host KV slab storage.
//!
//! - Zero hardcoded byte ceilings or fixed chunk constants: chunk sizes and automatic quantization
//!   adapt dynamically from model KV row geometry (`num_kv_heads * (k_dim + v_dim)`) and live OS
//!   memory telemetry (`crate::memory::probe_host_memory`).
//! - Supports arbitrary symmetric or asymmetric `(k_dim, v_dim)` and even, odd, or non-power-of-two
//!   dimensions via zero-padded power-of-two WHT lift.
//! - Demand-allocates pageable `Box<[u8]>` chunks without `mlock` or GTT pinning, releasing physical
//!   pages back to the OS immediately on `truncate` / `reset`.

use crate::config::{QuantKind, ValidatedConfig, ValidatedLayerSpec};
use crate::memory::{dynamic_chunk_tokens, kv_vec_bytes, layer_token_bytes, probe_host_memory};
use crate::simd::{
    apply_softcap, axpy_f16_to_f32, axpy_i8_to_f32, axpy_wht4_rotated, dequantize_int8,
    dequantize_wht4, dot_f32_f16, dot_f32_i8, dot_f32_wht4_rotated, f16_to_f32, f32_to_f16,
    generate_rademacher_signs, quantize_int8, quantize_wht4, wht_forward_padded,
    wht_inverse_padded,
};

#[derive(Clone)]
pub struct KvChunk {
    pub start_pos: usize,
    pub cap_tokens: usize,
    pub quant: QuantKind,
    pub num_kv_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub k_wht_pad: usize,
    pub v_wht_pad: usize,
    pub k_vec_bytes: usize,
    pub v_vec_bytes: usize,
    pub k_data: Box<[u8]>,
    pub v_data: Box<[u8]>,
    pub k_scales: Box<[f32]>,
    pub v_scales: Box<[f32]>,
}

impl KvChunk {
    pub fn try_new(
        start_pos: usize,
        cap_tokens: usize,
        quant: QuantKind,
        spec: &ValidatedLayerSpec,
    ) -> Result<Self, i32> {
        let kb = kv_vec_bytes(quant, spec.k_dim, spec.k_wht_pad);
        let vb = kv_vec_bytes(quant, spec.v_dim, spec.v_wht_pad);
        let k_len = cap_tokens
            .checked_mul(spec.num_kv_heads)
            .and_then(|n| n.checked_mul(kb))
            .ok_or(-2)?;
        let v_len = cap_tokens
            .checked_mul(spec.num_kv_heads)
            .and_then(|n| n.checked_mul(vb))
            .ok_or(-2)?;
        let sc_len = if quant == QuantKind::Fp16 {
            0
        } else {
            cap_tokens.checked_mul(spec.num_kv_heads).ok_or(-2)?
        };

        let fill_byte = if quant == QuantKind::WhtInt4 { 0x88u8 } else { 0u8 };
        let mut k_vec = Vec::new();
        k_vec.try_reserve_exact(k_len).map_err(|_| -2)?;
        k_vec.resize(k_len, fill_byte);

        let mut v_vec = Vec::new();
        v_vec.try_reserve_exact(v_len).map_err(|_| -2)?;
        v_vec.resize(v_len, fill_byte);

        let mut ks_vec = Vec::new();
        let mut vs_vec = Vec::new();
        if sc_len > 0 {
            ks_vec.try_reserve_exact(sc_len).map_err(|_| -2)?;
            ks_vec.resize(sc_len, 0.0f32);
            vs_vec.try_reserve_exact(sc_len).map_err(|_| -2)?;
            vs_vec.resize(sc_len, 0.0f32);
        }

        Ok(Self {
            start_pos,
            cap_tokens,
            quant,
            num_kv_heads: spec.num_kv_heads,
            k_dim: spec.k_dim,
            v_dim: spec.v_dim,
            k_wht_pad: spec.k_wht_pad,
            v_wht_pad: spec.v_wht_pad,
            k_vec_bytes: kb,
            v_vec_bytes: vb,
            k_data: k_vec.into_boxed_slice(),
            v_data: v_vec.into_boxed_slice(),
            k_scales: ks_vec.into_boxed_slice(),
            v_scales: vs_vec.into_boxed_slice(),
        })
    }

    #[inline]
    pub fn heap_bytes(&self) -> usize {
        self.k_data.len()
            + self.v_data.len()
            + (self.k_scales.len() + self.v_scales.len()) * core::mem::size_of::<f32>()
    }

    pub fn write_row(
        &mut self,
        slot: usize,
        k_nhd: &[f32],
        v_nhd: &[f32],
        k_signs: &[Vec<f32>],
        v_signs: &[Vec<f32>],
        scratch_p: &mut [f32],
    ) {
        let hk_cnt = self.num_kv_heads;
        let kd = self.k_dim;
        let vd = self.v_dim;
        let kb = self.k_vec_bytes;
        let vb = self.v_vec_bytes;

        for hk in 0..hk_cnt {
            let ks = &k_nhd[hk * kd..(hk + 1) * kd];
            let vs = &v_nhd[hk * vd..(hk + 1) * vd];
            let vec_idx = slot * hk_cnt + hk;
            let k_off = vec_idx * kb;
            let v_off = vec_idx * vb;

            match self.quant {
                QuantKind::Fp16 => {
                    for d in 0..kd {
                        let b = f32_to_f16(ks[d]).to_le_bytes();
                        self.k_data[k_off + 2 * d] = b[0];
                        self.k_data[k_off + 2 * d + 1] = b[1];
                    }
                    for d in 0..vd {
                        let b = f32_to_f16(vs[d]).to_le_bytes();
                        self.v_data[v_off + 2 * d] = b[0];
                        self.v_data[v_off + 2 * d + 1] = b[1];
                    }
                }
                QuantKind::Int8 => {
                    let k_dst = &mut self.k_data[k_off..k_off + kb];
                    let v_dst = &mut self.v_data[v_off..v_off + vb];
                    let k_i8 = unsafe { core::slice::from_raw_parts_mut(k_dst.as_mut_ptr() as *mut i8, kb) };
                    let v_i8 = unsafe { core::slice::from_raw_parts_mut(v_dst.as_mut_ptr() as *mut i8, vb) };
                    self.k_scales[vec_idx] = quantize_int8(ks, k_i8);
                    self.v_scales[vec_idx] = quantize_int8(vs, v_i8);
                }
                QuantKind::WhtInt4 => {
                    self.k_scales[vec_idx] = quantize_wht4(
                        ks,
                        &k_signs[hk],
                        &mut scratch_p[..self.k_wht_pad],
                        &mut self.k_data[k_off..k_off + kb],
                    );
                    self.v_scales[vec_idx] = quantize_wht4(
                        vs,
                        &v_signs[hk],
                        &mut scratch_p[..self.v_wht_pad],
                        &mut self.v_data[v_off..v_off + vb],
                    );
                }
            }
        }
    }

    pub fn read_head_f32(
        &self,
        slot: usize,
        hk: usize,
        k_signs: &[f32],
        v_signs: &[f32],
        scratch_a: &mut [f32],
        scratch_b: &mut [f32],
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) {
        let kd = self.k_dim;
        let vd = self.v_dim;
        let kb = self.k_vec_bytes;
        let vb = self.v_vec_bytes;
        let vec_idx = slot * self.num_kv_heads + hk;
        let k_bytes = &self.k_data[vec_idx * kb..(vec_idx + 1) * kb];
        let v_bytes = &self.v_data[vec_idx * vb..(vec_idx + 1) * vb];

        match self.quant {
            QuantKind::Fp16 => {
                for d in 0..kd {
                    k_out[d] = f16_to_f32(u16::from_le_bytes([k_bytes[2 * d], k_bytes[2 * d + 1]]));
                }
                for d in 0..vd {
                    v_out[d] = f16_to_f32(u16::from_le_bytes([v_bytes[2 * d], v_bytes[2 * d + 1]]));
                }
            }
            QuantKind::Int8 => {
                let ki8 = unsafe { core::slice::from_raw_parts(k_bytes.as_ptr() as *const i8, kb) };
                let vi8 = unsafe { core::slice::from_raw_parts(v_bytes.as_ptr() as *const i8, vb) };
                dequantize_int8(ki8, self.k_scales[vec_idx], k_out);
                dequantize_int8(vi8, self.v_scales[vec_idx], v_out);
            }
            QuantKind::WhtInt4 => {
                dequantize_wht4(
                    k_bytes,
                    self.k_scales[vec_idx],
                    k_signs,
                    &mut scratch_a[..self.k_wht_pad],
                    &mut scratch_b[..self.k_wht_pad],
                    k_out,
                );
                dequantize_wht4(
                    v_bytes,
                    self.v_scales[vec_idx],
                    v_signs,
                    &mut scratch_a[..self.v_wht_pad],
                    &mut scratch_b[..self.v_wht_pad],
                    v_out,
                );
            }
        }
    }

    #[inline]
    pub fn dot_key(&self, slot: usize, hk: usize, q_raw: &[f32], q_rot: &[f32], f16_buf: &mut [u16]) -> f32 {
        let kd = self.k_dim;
        let kb = self.k_vec_bytes;
        let vec_idx = slot * self.num_kv_heads + hk;
        let k_bytes = &self.k_data[vec_idx * kb..(vec_idx + 1) * kb];
        match self.quant {
            QuantKind::Fp16 => {
                #[cfg(target_endian = "little")]
                {
                    if (k_bytes.as_ptr() as usize) % 2 == 0 {
                        let kh = unsafe { core::slice::from_raw_parts(k_bytes.as_ptr() as *const u16, kd) };
                        return dot_f32_f16(q_raw, kh);
                    }
                }
                for d in 0..kd {
                    f16_buf[d] = u16::from_le_bytes([k_bytes[2 * d], k_bytes[2 * d + 1]]);
                }
                dot_f32_f16(q_raw, &f16_buf[..kd])
            }
            QuantKind::Int8 => {
                let ki8 = unsafe { core::slice::from_raw_parts(k_bytes.as_ptr() as *const i8, kb) };
                dot_f32_i8(q_raw, ki8, self.k_scales[vec_idx])
            }
            QuantKind::WhtInt4 => dot_f32_wht4_rotated(q_rot, k_bytes, self.k_scales[vec_idx]),
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn accum_val(
        &self,
        slot: usize,
        hk: usize,
        weight: f32,
        out_raw: &mut [f32],
        out_rot: &mut [f32],
        used_raw: &mut bool,
        used_rot: &mut bool,
        f16_buf: &mut [u16],
    ) {
        let vd = self.v_dim;
        let vb = self.v_vec_bytes;
        let vec_idx = slot * self.num_kv_heads + hk;
        let v_bytes = &self.v_data[vec_idx * vb..(vec_idx + 1) * vb];
        match self.quant {
            QuantKind::Fp16 => {
                *used_raw = true;
                #[cfg(target_endian = "little")]
                {
                    if (v_bytes.as_ptr() as usize) % 2 == 0 {
                        let vh = unsafe { core::slice::from_raw_parts(v_bytes.as_ptr() as *const u16, vd) };
                        axpy_f16_to_f32(weight, vh, out_raw);
                        return;
                    }
                }
                for d in 0..vd {
                    f16_buf[d] = u16::from_le_bytes([v_bytes[2 * d], v_bytes[2 * d + 1]]);
                }
                axpy_f16_to_f32(weight, &f16_buf[..vd], out_raw);
            }
            QuantKind::Int8 => {
                *used_raw = true;
                let vi8 = unsafe { core::slice::from_raw_parts(v_bytes.as_ptr() as *const i8, vb) };
                axpy_i8_to_f32(weight, vi8, self.v_scales[vec_idx], out_raw);
            }
            QuantKind::WhtInt4 => {
                *used_rot = true;
                axpy_wht4_rotated(weight, v_bytes, self.v_scales[vec_idx], out_rot);
            }
        }
    }
}

pub struct OnlineSoftmaxAcc {
    pub m: f32,
    pub l: f32,
    pub out_raw: Vec<f32>,
    pub out_rot: Vec<f32>,
    pub q_rot: Vec<f32>,
    pub inv_scratch: Vec<f32>,
    pub inv_tmp: Vec<f32>,
    pub f16_buf: Vec<u16>,
    pub used_raw: bool,
    pub used_rot: bool,
}

impl OnlineSoftmaxAcc {
    pub fn new(spec: &ValidatedLayerSpec) -> Self {
        Self {
            m: f32::NEG_INFINITY,
            l: 0.0,
            out_raw: vec![0.0; spec.v_dim],
            out_rot: vec![0.0; spec.v_wht_pad],
            q_rot: vec![0.0; spec.k_wht_pad],
            inv_scratch: vec![0.0; spec.v_wht_pad],
            inv_tmp: vec![0.0; spec.v_dim],
            f16_buf: vec![0u16; spec.k_dim.max(spec.v_dim)],
            used_raw: false,
            used_rot: false,
        }
    }

    pub fn begin_query(&mut self, q_raw: &[f32], k_wht_signs: &[f32], has_wht4: bool) {
        self.m = f32::NEG_INFINITY;
        self.l = 0.0;
        self.out_raw.fill(0.0);
        self.out_rot.fill(0.0);
        self.used_raw = false;
        self.used_rot = false;
        if has_wht4 {
            wht_forward_padded(q_raw, k_wht_signs, &mut self.q_rot);
        }
    }

    #[inline]
    pub fn observe_token(
        &mut self,
        chunk: &KvChunk,
        slot: usize,
        hk: usize,
        q_raw: &[f32],
        scale: f32,
        softcap: f32,
    ) {
        let dot = chunk.dot_key(slot, hk, q_raw, &self.q_rot, &mut self.f16_buf);
        let s = apply_softcap(dot * scale, softcap);
        if s > self.m {
            let rescale = if self.m.is_finite() { (self.m - s).exp() } else { 0.0 };
            if rescale != 1.0 {
                self.l *= rescale;
                if self.used_raw {
                    for x in self.out_raw.iter_mut() {
                        *x *= rescale;
                    }
                }
                if self.used_rot {
                    for x in self.out_rot.iter_mut() {
                        *x *= rescale;
                    }
                }
            }
            self.m = s;
            self.l += 1.0;
            chunk.accum_val(
                slot,
                hk,
                1.0,
                &mut self.out_raw,
                &mut self.out_rot,
                &mut self.used_raw,
                &mut self.used_rot,
                &mut self.f16_buf,
            );
        } else {
            let w = (s - self.m).exp();
            self.l += w;
            chunk.accum_val(
                slot,
                hk,
                w,
                &mut self.out_raw,
                &mut self.out_rot,
                &mut self.used_raw,
                &mut self.used_rot,
                &mut self.f16_buf,
            );
        }
    }

    pub fn finish(&mut self, v_wht_signs: &[f32], dst_out: &mut [f32]) -> f32 {
        if self.l <= 0.0 || !self.m.is_finite() {
            dst_out.fill(0.0);
            return f32::NEG_INFINITY;
        }
        let inv_l = 1.0 / self.l;
        if self.used_rot {
            for x in self.out_rot.iter_mut() {
                *x *= inv_l;
            }
            wht_inverse_padded(&self.out_rot, v_wht_signs, &mut self.inv_scratch, &mut self.inv_tmp);
            if self.used_raw {
                for i in 0..dst_out.len() {
                    dst_out[i] = self.out_raw[i] * inv_l + self.inv_tmp[i];
                }
            } else {
                dst_out.copy_from_slice(&self.inv_tmp);
            }
        } else {
            for i in 0..dst_out.len() {
                dst_out[i] = self.out_raw[i] * inv_l;
            }
        }
        self.m + self.l.ln()
    }
}

pub struct LayerKvSlab {
    pub spec: ValidatedLayerSpec,
    pub configured_quant: QuantKind,
    pub last_quant_used: QuantKind,
    pub page_size: usize,
    pub commit_block_pages: usize,
    pub num_layers: usize,
    pub len: usize,
    pub capacity: usize,
    pub has_wht4_chunks: bool,
    pub k_wht_signs: Vec<Vec<f32>>,
    pub v_wht_signs: Vec<Vec<f32>>,
    pub chunks: Vec<KvChunk>,
}

impl LayerKvSlab {
    pub fn new(cfg: &ValidatedConfig, spec: ValidatedLayerSpec, layer_idx: usize) -> Self {
        let mut k_wht_signs = Vec::with_capacity(spec.num_kv_heads);
        let mut v_wht_signs = Vec::with_capacity(spec.num_kv_heads);
        for hk in 0..spec.num_kv_heads {
            let ks = cfg.seed
                ^ ((layer_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                ^ ((hk as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                ^ 0x5748_5434_4B45_5953;
            let vs = ks ^ 0x5641_4C55_4553_3432;
            k_wht_signs.push(generate_rademacher_signs(spec.k_wht_pad, ks));
            v_wht_signs.push(generate_rademacher_signs(spec.v_wht_pad, vs));
        }

        Self {
            spec,
            configured_quant: cfg.host_quant,
            last_quant_used: cfg.host_quant,
            page_size: cfg.page_size,
            commit_block_pages: cfg.commit_block_pages,
            num_layers: cfg.num_layers,
            len: 0,
            capacity: 0,
            has_wht4_chunks: cfg.host_quant == QuantKind::WhtInt4,
            k_wht_signs,
            v_wht_signs,
            chunks: Vec::new(),
        }
    }

    #[inline]
    pub fn scratch_len(&self) -> usize {
        self.spec.k_wht_pad.max(self.spec.v_wht_pad)
    }

    pub fn heap_bytes(&self) -> u64 {
        self.chunks.iter().map(|c| c.heap_bytes() as u64).sum()
    }

    #[inline]
    fn find_chunk(&self, pos: usize) -> usize {
        if let Some(first) = self.chunks.first() {
            let idx_est = pos / first.cap_tokens.max(1);
            if let Some(c) = self.chunks.get(idx_est) {
                if pos >= c.start_pos && pos < c.start_pos + c.cap_tokens {
                    return idx_est;
                }
            }
        }
        self.chunks
            .binary_search_by(|c| {
                if pos < c.start_pos {
                    core::cmp::Ordering::Greater
                } else if pos >= c.start_pos + c.cap_tokens {
                    core::cmp::Ordering::Less
                } else {
                    core::cmp::Ordering::Equal
                }
            })
            .expect("pos within allocated slab capacity")
    }

    fn plan_next_chunk(&self, min_free_ram_bytes: u64) -> Result<(QuantKind, usize), i32> {
        let snap = probe_host_memory();
        let mut q = self.configured_quant;

        if let Some(avail) = snap.available_bytes {
            let floor = snap.effective_reserve_floor(min_free_ram_bytes);
            let min_wht_chunk = (self.page_size as u64)
                .saturating_mul(layer_token_bytes(&self.spec, QuantKind::WhtInt4) as u64)
                .saturating_mul(self.num_layers as u64);

            // Hard safety guard when an explicit or dynamic reserve cannot even hold 1 page at WhtInt4
            if min_free_ram_bytes > 0 && avail < (floor / 2).saturating_add(min_wht_chunk) {
                return Err(-2);
            }

            let want_tokens = dynamic_chunk_tokens(
                &self.spec,
                q,
                self.page_size,
                self.commit_block_pages,
                self.num_layers,
                min_free_ram_bytes,
                &snap,
            );
            let est_burst = (want_tokens as u64)
                .saturating_mul(layer_token_bytes(&self.spec, q) as u64)
                .saturating_mul(self.num_layers as u64);

            if avail < floor.saturating_add(est_burst.saturating_mul(2)) {
                q = match q {
                    QuantKind::Fp16 => {
                        let int8_burst = (want_tokens as u64)
                            .saturating_mul(layer_token_bytes(&self.spec, QuantKind::Int8) as u64)
                            .saturating_mul(self.num_layers as u64);
                        if avail >= floor.saturating_add(int8_burst.saturating_mul(2)) {
                            QuantKind::Int8
                        } else {
                            QuantKind::WhtInt4
                        }
                    }
                    QuantKind::Int8 | QuantKind::WhtInt4 => QuantKind::WhtInt4,
                };
            }
        }

        let cap_tokens = dynamic_chunk_tokens(
            &self.spec,
            q,
            self.page_size,
            self.commit_block_pages,
            self.num_layers,
            min_free_ram_bytes,
            &snap,
        );
        Ok((q, cap_tokens))
    }

    pub fn ensure_chunk_for(&mut self, pos: usize, min_free_ram_bytes: u64) -> Result<usize, i32> {
        while pos >= self.capacity {
            let (q, cap_tokens) = self.plan_next_chunk(min_free_ram_bytes)?;
            let chunk = KvChunk::try_new(self.capacity, cap_tokens, q, &self.spec)?;
            self.capacity += cap_tokens;
            if q == QuantKind::WhtInt4 {
                self.has_wht4_chunks = true;
            }
            self.last_quant_used = q;
            self.chunks.push(chunk);
        }
        Ok(self.find_chunk(pos))
    }

    pub fn append_row_f32(
        &mut self,
        pos: usize,
        k_nhd: &[f32],
        v_nhd: &[f32],
        scratch_p: &mut [f32],
        min_free_ram_bytes: u64,
    ) -> Result<(), i32> {
        if pos > self.len {
            return Err(-1);
        }
        if pos < self.len {
            self.truncate(pos);
        }
        let c_idx = self.ensure_chunk_for(pos, min_free_ram_bytes)?;
        let slot = pos - self.chunks[c_idx].start_pos;
        let k_signs = &self.k_wht_signs;
        let v_signs = &self.v_wht_signs;
        self.chunks[c_idx].write_row(slot, k_nhd, v_nhd, k_signs, v_signs, scratch_p);
        self.len = pos + 1;
        Ok(())
    }

    #[inline]
    pub fn read_head_f32(
        &self,
        pos: usize,
        hk: usize,
        scratch_a: &mut [f32],
        scratch_b: &mut [f32],
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) {
        debug_assert!(pos < self.len);
        let c_idx = self.find_chunk(pos);
        let chunk = &self.chunks[c_idx];
        chunk.read_head_f32(
            pos - chunk.start_pos,
            hk,
            &self.k_wht_signs[hk],
            &self.v_wht_signs[hk],
            scratch_a,
            scratch_b,
            k_out,
            v_out,
        );
    }

    pub fn attend_token_span(
        &self,
        t_start: usize,
        t_end: usize,
        hk: usize,
        q_raw: &[f32],
        scale: f32,
        acc: &mut OnlineSoftmaxAcc,
    ) {
        let end = t_end.min(self.len);
        if t_start >= end {
            return;
        }
        let softcap = self.spec.logit_softcap;
        let mut c_idx = self.find_chunk(t_start);
        let mut t = t_start;
        while t < end {
            let chunk = &self.chunks[c_idx];
            let slot_start = t - chunk.start_pos;
            let cnt = (end - t).min(chunk.cap_tokens - slot_start);
            for s in slot_start..(slot_start + cnt) {
                acc.observe_token(chunk, s, hk, q_raw, scale, softcap);
            }
            t += cnt;
            c_idx += 1;
        }
    }

    pub fn truncate(&mut self, new_len: usize) {
        if new_len >= self.len {
            return;
        }
        self.len = new_len;
        while let Some(last) = self.chunks.last() {
            if last.start_pos >= new_len {
                self.capacity = last.start_pos;
                self.chunks.pop();
            } else {
                break;
            }
        }
        self.chunks.shrink_to_fit();
        self.has_wht4_chunks = self.chunks.iter().any(|c| c.quant == QuantKind::WhtInt4);
    }

    pub fn reset(&mut self) {
        self.len = 0;
        self.capacity = 0;
        self.chunks = Vec::new();
        self.has_wht4_chunks = self.configured_quant == QuantKind::WhtInt4;
        self.last_quant_used = self.configured_quant;
    }

    pub fn clone_prefix(&self, max_len: usize, dst: &mut Self) -> Result<(), i32> {
        let target = max_len.min(self.len);
        dst.reset();
        if target == 0 {
            return Ok(());
        }
        let mut n_chunks = 0usize;
        for c in &self.chunks {
            if c.start_pos < target {
                n_chunks += 1;
            } else {
                break;
            }
        }
        dst.chunks.try_reserve_exact(n_chunks).map_err(|_| -2)?;
        let mut cap = 0usize;
        for c in &self.chunks[..n_chunks] {
            if c.quant == QuantKind::WhtInt4 {
                dst.has_wht4_chunks = true;
            }
            dst.last_quant_used = c.quant;
            cap += c.cap_tokens;
            dst.chunks.push(c.clone());
        }
        dst.capacity = cap;
        dst.len = target;
        Ok(())
    }

    pub fn exported_bytes(&self, row_start: usize, row_end: usize) -> Result<usize, i32> {
        if row_start > row_end || row_end > self.len {
            return Err(-1);
        }
        if row_start == row_end {
            return Ok(0);
        }
        let mut total = 0usize;
        let mut c_idx = self.find_chunk(row_start);
        let mut t = row_start;
        while t < row_end {
            let chunk = &self.chunks[c_idx];
            let slot_start = t - chunk.start_pos;
            let cnt = (row_end - t).min(chunk.cap_tokens - slot_start);
            let row_b = 1 + layer_token_bytes(&self.spec, chunk.quant);
            total = total.checked_add(cnt * row_b).ok_or(-1)?;
            t += cnt;
            c_idx += 1;
        }
        Ok(total)
    }

    pub fn export_rows_into(&self, row_start: usize, row_end: usize, out: &mut Vec<u8>) -> Result<(), i32> {
        if row_start > row_end || row_end > self.len {
            return Err(-1);
        }
        if row_start == row_end {
            return Ok(());
        }
        let hk = self.spec.num_kv_heads;
        let mut c_idx = self.find_chunk(row_start);
        for pos in row_start..row_end {
            while pos >= self.chunks[c_idx].start_pos + self.chunks[c_idx].cap_tokens {
                c_idx += 1;
            }
            let chunk = &self.chunks[c_idx];
            let slot = pos - chunk.start_pos;
            let row_kb = hk * chunk.k_vec_bytes;
            let row_vb = hk * chunk.v_vec_bytes;
            out.push(chunk.quant as u8);
            out.extend_from_slice(&chunk.k_data[slot * row_kb..(slot + 1) * row_kb]);
            out.extend_from_slice(&chunk.v_data[slot * row_vb..(slot + 1) * row_vb]);
            if chunk.quant != QuantKind::Fp16 {
                let sc_off = slot * hk;
                for &s in &chunk.k_scales[sc_off..sc_off + hk] {
                    out.extend_from_slice(&s.to_le_bytes());
                }
                for &s in &chunk.v_scales[sc_off..sc_off + hk] {
                    out.extend_from_slice(&s.to_le_bytes());
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn import_row_raw(
        &mut self,
        pos: usize,
        buf: &[u8],
        cursor: &mut usize,
        k_nhd_out: &mut [f32],
        v_nhd_out: &mut [f32],
        scratch_a: &mut [f32],
        scratch_b: &mut [f32],
        min_free_ram_bytes: u64,
    ) -> Result<(), i32> {
        if pos > self.len || *cursor >= buf.len() {
            return Err(-1);
        }
        if pos < self.len {
            self.truncate(pos);
        }
        let q = QuantKind::from_i32(buf[*cursor] as i32).ok_or(-3)?;
        *cursor += 1;

        let hk_cnt = self.spec.num_kv_heads;
        let kd = self.spec.k_dim;
        let vd = self.spec.v_dim;
        let kb = kv_vec_bytes(q, kd, self.spec.k_wht_pad);
        let vb = kv_vec_bytes(q, vd, self.spec.v_wht_pad);
        let row_kb = hk_cnt * kb;
        let row_vb = hk_cnt * vb;
        let sc_bytes = if q == QuantKind::Fp16 { 0 } else { hk_cnt * 4 };
        let need = row_kb + row_vb + 2 * sc_bytes;
        if buf.len().saturating_sub(*cursor) < need {
            return Err(-3);
        }

        let k_bytes = &buf[*cursor..*cursor + row_kb];
        *cursor += row_kb;
        let v_bytes = &buf[*cursor..*cursor + row_vb];
        *cursor += row_vb;
        let ks_bytes = &buf[*cursor..*cursor + sc_bytes];
        *cursor += sc_bytes;
        let vs_bytes = &buf[*cursor..*cursor + sc_bytes];
        *cursor += sc_bytes;

        let c_idx = self.ensure_chunk_for(pos, min_free_ram_bytes)?;
        let slot = pos - self.chunks[c_idx].start_pos;

        if self.chunks[c_idx].quant == q {
            self.chunks[c_idx].k_data[slot * row_kb..(slot + 1) * row_kb].copy_from_slice(k_bytes);
            self.chunks[c_idx].v_data[slot * row_vb..(slot + 1) * row_vb].copy_from_slice(v_bytes);
            if q != QuantKind::Fp16 {
                let sc_off = slot * hk_cnt;
                for hk in 0..hk_cnt {
                    let ks = f32::from_le_bytes(ks_bytes[4 * hk..4 * hk + 4].try_into().unwrap());
                    let vs = f32::from_le_bytes(vs_bytes[4 * hk..4 * hk + 4].try_into().unwrap());
                    if !ks.is_finite() || !vs.is_finite() {
                        return Err(-3);
                    }
                    self.chunks[c_idx].k_scales[sc_off + hk] = ks;
                    self.chunks[c_idx].v_scales[sc_off + hk] = vs;
                }
            }
            self.len = pos + 1;
            return Ok(());
        }

        // Cross-quant import: decode into FP32 then quantize into destination chunk
        for hk in 0..hk_cnt {
            let k_src = &k_bytes[hk * kb..(hk + 1) * kb];
            let v_src = &v_bytes[hk * vb..(hk + 1) * vb];
            let k_dst = &mut k_nhd_out[hk * kd..(hk + 1) * kd];
            let v_dst = &mut v_nhd_out[hk * vd..(hk + 1) * vd];
            match q {
                QuantKind::Fp16 => {
                    for d in 0..kd {
                        k_dst[d] = f16_to_f32(u16::from_le_bytes([k_src[2 * d], k_src[2 * d + 1]]));
                    }
                    for d in 0..vd {
                        v_dst[d] = f16_to_f32(u16::from_le_bytes([v_src[2 * d], v_src[2 * d + 1]]));
                    }
                }
                QuantKind::Int8 => {
                    let ks = f32::from_le_bytes(ks_bytes[4 * hk..4 * hk + 4].try_into().unwrap());
                    let vs = f32::from_le_bytes(vs_bytes[4 * hk..4 * hk + 4].try_into().unwrap());
                    if !ks.is_finite() || !vs.is_finite() {
                        return Err(-3);
                    }
                    let ki8 = unsafe { core::slice::from_raw_parts(k_src.as_ptr() as *const i8, kb) };
                    let vi8 = unsafe { core::slice::from_raw_parts(v_src.as_ptr() as *const i8, vb) };
                    dequantize_int8(ki8, ks, k_dst);
                    dequantize_int8(vi8, vs, v_dst);
                }
                QuantKind::WhtInt4 => {
                    let ks = f32::from_le_bytes(ks_bytes[4 * hk..4 * hk + 4].try_into().unwrap());
                    let vs = f32::from_le_bytes(vs_bytes[4 * hk..4 * hk + 4].try_into().unwrap());
                    if !ks.is_finite() || !vs.is_finite() {
                        return Err(-3);
                    }
                    dequantize_wht4(
                        k_src,
                        ks,
                        &self.k_wht_signs[hk],
                        &mut scratch_a[..self.spec.k_wht_pad],
                        &mut scratch_b[..self.spec.k_wht_pad],
                        k_dst,
                    );
                    dequantize_wht4(
                        v_src,
                        vs,
                        &self.v_wht_signs[hk],
                        &mut scratch_a[..self.spec.v_wht_pad],
                        &mut scratch_b[..self.spec.v_wht_pad],
                        v_dst,
                    );
                }
            }
        }
        let k_signs = &self.k_wht_signs;
        let v_signs = &self.v_wht_signs;
        self.chunks[c_idx].write_row(slot, k_nhd_out, v_nhd_out, k_signs, v_signs, scratch_a);
        self.len = pos + 1;
        Ok(())
    }
}
