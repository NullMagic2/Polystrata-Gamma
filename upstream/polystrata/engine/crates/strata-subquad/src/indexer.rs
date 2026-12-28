//! Dual-mode SubQuad page/query indexer:
//! 1. `UniversalWhtIndexer` (default, zero weights, works across ALL model families and arbitrary
//!    `k_dim` — including odd/non-power-of-two dimensions — via zero-padded Subsampled Randomized
//!    Hadamard Transform + `[p_min, p_max]` bounding-box upper bound).
//! 2. `DistilledVisitIndexer` (`VisitLearnedPageIndexer` from `ZelligeAI/SubQuad-Inkling-2-Mini-4M`,
//!    loaded from `.safetensors` with zero external dependencies).

use crate::config::ValidatedLayerSpec;
use crate::simd::{dot_f32, f16_to_f32, generate_rademacher_signs, wht_forward_padded};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[derive(Clone)]
pub struct UniversalWhtIndexer {
    pub num_kv_heads: usize,
    pub group_size: usize,
    pub k_dim: usize,
    pub d_idx: usize,
    pub pad_dim: usize,
    pub signs: Vec<Vec<f32>>,
    pub proto_scale: f32,
    pub box_weight: f32,
}

impl UniversalWhtIndexer {
    pub fn new(spec: &ValidatedLayerSpec, d_idx: usize, seed: u64, layer_idx: usize) -> Self {
        let pad_dim = spec.k_dim.max(d_idx).next_power_of_two().max(2);
        let mut signs = Vec::with_capacity(spec.num_kv_heads);
        for hk in 0..spec.num_kv_heads {
            let s = seed
                ^ ((layer_idx as u64).wrapping_mul(0xD1B5_4A32_D192_ED03))
                ^ ((hk as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
                ^ 0x5352_4854_4944_5832;
            signs.push(generate_rademacher_signs(pad_dim, s));
        }
        Self {
            num_kv_heads: spec.num_kv_heads,
            group_size: spec.group_size,
            k_dim: spec.k_dim,
            d_idx,
            pad_dim,
            signs,
            proto_scale: 1.0 / (d_idx as f32).sqrt(),
            box_weight: 0.25,
        }
    }

    #[inline]
    pub fn project_vec(&self, hk: usize, x: &[f32], pad_out: &mut [f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.k_dim);
        debug_assert_eq!(out.len(), self.d_idx);
        wht_forward_padded(x, &self.signs[hk], &mut pad_out[..self.pad_dim]);
        let scale = (self.pad_dim as f32 / self.k_dim as f32).sqrt();
        for i in 0..self.d_idx {
            out[i] = pad_out[i] * scale;
        }
    }
}

#[derive(Clone)]
pub struct DistilledVisitIndexer {
    pub num_kv_heads: usize,
    pub group_size: usize,
    pub k_dim: usize,
    pub d_idx: usize,
    pub num_prototypes: usize,
    pub share_q_proj_across_group: bool,
    pub use_box_envelope: bool,
    pub eps: f32,
    pub k_proj_t: Vec<f32>,
    pub k_proj_bias: Vec<f32>,
    pub k_norm_weight: Vec<f32>,
    pub q_proj_t: Vec<f32>,
    pub q_proj_bias: Vec<f32>,
    pub q_group_scale: Option<Vec<f32>>,
    pub salience_q: Vec<f32>,
    pub salience_scale: Vec<f32>,
    pub proto_scale: Vec<f32>,
    pub box_weight: Option<Vec<f32>>,
}

impl DistilledVisitIndexer {
    pub fn project_key(&self, hk: usize, k: &[f32], out: &mut [f32]) {
        let d = self.d_idx;
        let kd = self.k_dim;
        let w_base = hk * d * kd;
        let b_base = hk * d;
        let mut mean_sq = 0.0f32;
        for i in 0..d {
            let row = &self.k_proj_t[w_base + i * kd..w_base + (i + 1) * kd];
            let v = dot_f32(k, row) + self.k_proj_bias[b_base + i];
            out[i] = v;
            mean_sq += v * v;
        }
        let rms = 1.0 / (mean_sq / (d as f32) + self.eps).sqrt();
        for i in 0..d {
            out[i] = out[i] * rms * self.k_norm_weight[b_base + i];
        }
    }

    pub fn project_query(&self, hk: usize, g: usize, q: &[f32], out: &mut [f32]) {
        let d = self.d_idx;
        let kd = self.k_dim;
        if self.share_q_proj_across_group {
            let w_base = hk * d * kd;
            let b_base = hk * d;
            let gs_base = (hk * self.group_size + g) * d;
            for i in 0..d {
                let row = &self.q_proj_t[w_base + i * kd..w_base + (i + 1) * kd];
                let mut v = dot_f32(q, row) + self.q_proj_bias[b_base + i];
                if let Some(ref gs) = self.q_group_scale {
                    v *= gs[gs_base + i];
                }
                out[i] = v;
            }
        } else {
            let hg = hk * self.group_size + g;
            let w_base = hg * d * kd;
            let b_base = hg * d;
            for i in 0..d {
                let row = &self.q_proj_t[w_base + i * kd..w_base + (i + 1) * kd];
                out[i] = dot_f32(q, row) + self.q_proj_bias[b_base + i];
            }
        }
    }
}

#[derive(Clone)]
pub enum LayerIndexer {
    Universal(UniversalWhtIndexer),
    Distilled(DistilledVisitIndexer),
}

impl LayerIndexer {
    pub fn d_idx(&self) -> usize {
        match self {
            Self::Universal(u) => u.d_idx,
            Self::Distilled(d) => d.d_idx,
        }
    }

    pub fn pad_dim(&self) -> usize {
        match self {
            Self::Universal(u) => u.pad_dim,
            Self::Distilled(d) => d.k_dim.max(d.d_idx),
        }
    }

    #[inline]
    pub fn proto_scale(&self, hk: usize, g: usize) -> f32 {
        match self {
            Self::Universal(u) => u.proto_scale,
            Self::Distilled(d) => d.proto_scale[hk * d.group_size + g],
        }
    }

    pub fn export_meta(&self) -> (usize, bool, usize, f32) {
        match self {
            Self::Universal(u) => (u.d_idx, false, 1, 1e-6),
            Self::Distilled(d) => (d.d_idx, true, d.num_prototypes.max(1), d.eps),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn export_gpu_tensors(
        &self,
        k_proj_t: &mut [f32],
        k_proj_bias: &mut [f32],
        k_norm_weight: &mut [f32],
        salience_q: &mut [f32],
        salience_scale: &mut [f32],
        q_proj_t: &mut [f32],
        q_proj_bias: &mut [f32],
        proto_scale: &mut [f32],
        box_weight: &mut [f32],
    ) {
        match self {
            Self::Universal(u) => {
                let d = u.d_idx;
                let kd = u.k_dim;
                let g_cnt = u.group_size;
                let mut basis = vec![0.0f32; kd];
                let mut pad_buf = vec![0.0f32; u.pad_dim];
                let mut col_out = vec![0.0f32; d];

                k_proj_bias.fill(0.0);
                k_norm_weight.fill(1.0);
                salience_q.fill(0.0);
                salience_scale.fill(0.0);
                q_proj_bias.fill(0.0);
                proto_scale.fill(u.proto_scale);
                box_weight.fill(u.box_weight);

                for hk in 0..u.num_kv_heads {
                    let k_base = hk * d * kd;
                    for col in 0..kd {
                        basis[col] = 1.0;
                        u.project_vec(hk, &basis, &mut pad_buf, &mut col_out);
                        basis[col] = 0.0;
                        for row in 0..d {
                            k_proj_t[k_base + row * kd + col] = col_out[row];
                        }
                    }
                    let k_mat = &k_proj_t[k_base..k_base + d * kd];
                    for g in 0..g_cnt {
                        let hq = hk * g_cnt + g;
                        let q_base = hq * d * kd;
                        q_proj_t[q_base..q_base + d * kd].copy_from_slice(k_mat);
                    }
                }
            }
            Self::Distilled(dist) => {
                let d = dist.d_idx;
                let kd = dist.k_dim;
                let hk_cnt = dist.num_kv_heads;
                let g_cnt = dist.group_size;
                let s_cnt = dist.num_prototypes.max(1);

                k_proj_t[..hk_cnt * d * kd].copy_from_slice(&dist.k_proj_t[..hk_cnt * d * kd]);
                k_proj_bias[..hk_cnt * d].copy_from_slice(&dist.k_proj_bias[..hk_cnt * d]);
                k_norm_weight[..hk_cnt * d].copy_from_slice(&dist.k_norm_weight[..hk_cnt * d]);
                salience_q[..hk_cnt * s_cnt * d].copy_from_slice(&dist.salience_q[..hk_cnt * s_cnt * d]);
                salience_scale[..hk_cnt * s_cnt].copy_from_slice(&dist.salience_scale[..hk_cnt * s_cnt]);
                proto_scale[..hk_cnt * g_cnt].copy_from_slice(&dist.proto_scale[..hk_cnt * g_cnt]);

                if dist.use_box_envelope {
                    if let Some(ref bw) = dist.box_weight {
                        box_weight[..hk_cnt * d].copy_from_slice(&bw[..hk_cnt * d]);
                    } else {
                        box_weight.fill(0.0);
                    }
                } else {
                    box_weight.fill(0.0);
                }

                for hk in 0..hk_cnt {
                    for g in 0..g_cnt {
                        let hq = hk * g_cnt + g;
                        let dst_w = &mut q_proj_t[hq * d * kd..(hq + 1) * d * kd];
                        let dst_b = &mut q_proj_bias[hq * d..(hq + 1) * d];
                        if dist.share_q_proj_across_group {
                            let src_w = &dist.q_proj_t[hk * d * kd..(hk + 1) * d * kd];
                            let src_b = &dist.q_proj_bias[hk * d..(hk + 1) * d];
                            for row in 0..d {
                                let gs = dist
                                    .q_group_scale
                                    .as_ref()
                                    .map(|v| v[hq * d + row])
                                    .unwrap_or(1.0);
                                dst_b[row] = src_b[row] * gs;
                                for col in 0..kd {
                                    dst_w[row * kd + col] = src_w[row * kd + col] * gs;
                                }
                            }
                        } else {
                            dst_w.copy_from_slice(&dist.q_proj_t[hq * d * kd..(hq + 1) * d * kd]);
                            dst_b.copy_from_slice(&dist.q_proj_bias[hq * d..(hq + 1) * d]);
                        }
                    }
                }
            }
        }
    }

    #[inline]
    pub fn prepare_query_head(
        &self,
        hk: usize,
        g: usize,
        q_raw: &[f32],
        pad_out: &mut [f32],
        q_idx: &mut [f32],
        q_box_pos: &mut [f32],
        q_box_neg: &mut [f32],
    ) {
        match self {
            Self::Universal(u) => {
                u.project_vec(hk, q_raw, pad_out, q_idx);
                let bw = u.box_weight;
                for i in 0..u.d_idx {
                    let wq = q_idx[i] * bw;
                    q_box_pos[i] = wq.max(0.0);
                    q_box_neg[i] = wq.min(0.0);
                }
            }
            Self::Distilled(d) => {
                d.project_query(hk, g, q_raw, q_idx);
                if d.use_box_envelope {
                    if let Some(ref bw_vec) = d.box_weight {
                        let base = hk * d.d_idx;
                        for i in 0..d.d_idx {
                            let wq = q_idx[i] * bw_vec[base + i];
                            q_box_pos[i] = wq.max(0.0);
                            q_box_neg[i] = wq.min(0.0);
                        }
                    } else {
                        q_box_pos.fill(0.0);
                        q_box_neg.fill(0.0);
                    }
                } else {
                    q_box_pos.fill(0.0);
                    q_box_neg.fill(0.0);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn summarize_page(
        &self,
        hk: usize,
        k_page: &[f32],
        page_size: usize,
        k_idx_buf: &mut [f32],
        pad_out: &mut [f32],
        proto_out: &mut [f32],
        min_out: &mut [f32],
        max_out: &mut [f32],
    ) {
        let d = self.d_idx();
        min_out.fill(f32::INFINITY);
        max_out.fill(f32::NEG_INFINITY);

        match self {
            Self::Universal(u) => {
                proto_out.fill(0.0);
                let kd = u.k_dim;
                for t in 0..page_size {
                    let kt = &k_page[t * kd..(t + 1) * kd];
                    let ki = &mut k_idx_buf[t * d..(t + 1) * d];
                    u.project_vec(hk, kt, pad_out, ki);
                    for i in 0..d {
                        let v = ki[i];
                        proto_out[i] += v;
                        if v < min_out[i] {
                            min_out[i] = v;
                        }
                        if v > max_out[i] {
                            max_out[i] = v;
                        }
                    }
                }
                let inv_ps = 1.0 / (page_size as f32);
                for x in proto_out.iter_mut() {
                    *x *= inv_ps;
                }
            }
            Self::Distilled(dist) => {
                let kd = dist.k_dim;
                for t in 0..page_size {
                    let kt = &k_page[t * kd..(t + 1) * kd];
                    let ki = &mut k_idx_buf[t * d..(t + 1) * d];
                    dist.project_key(hk, kt, ki);
                    for i in 0..d {
                        let v = ki[i];
                        if v < min_out[i] {
                            min_out[i] = v;
                        }
                        if v > max_out[i] {
                            max_out[i] = v;
                        }
                    }
                }
                proto_out.fill(0.0);
                let s_cnt = dist.num_prototypes.max(1);
                let inv_s = 1.0 / (s_cnt as f32);
                let mut logits = vec![0.0f32; page_size];
                for s_idx in 0..s_cnt {
                    let sq_off = (hk * s_cnt + s_idx) * d;
                    let sq = &dist.salience_q[sq_off..sq_off + d];
                    let sc = dist.salience_scale[hk * s_cnt + s_idx];
                    let mut max_l = f32::NEG_INFINITY;
                    for t in 0..page_size {
                        let ki = &k_idx_buf[t * d..(t + 1) * d];
                        let l = dot_f32(ki, sq) * sc;
                        logits[t] = l;
                        if l > max_l {
                            max_l = l;
                        }
                    }
                    let mut sum_w = 0.0f32;
                    for l in logits.iter_mut() {
                        *l = (*l - max_l).exp();
                        sum_w += *l;
                    }
                    let inv_w = if sum_w > 0.0 { inv_s / sum_w } else { 0.0 };
                    for t in 0..page_size {
                        let w = logits[t] * inv_w;
                        let ki = &k_idx_buf[t * d..(t + 1) * d];
                        for i in 0..d {
                            proto_out[i] += w * ki[i];
                        }
                    }
                }
            }
        }
    }
}

#[derive(Debug)]
struct StTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

fn transpose_last2(src: &[f32], outer: usize, rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; outer * cols * rows];
    for o in 0..outer {
        let s_base = o * rows * cols;
        let d_base = o * cols * rows;
        for r in 0..rows {
            for c in 0..cols {
                dst[d_base + c * rows + r] = src[s_base + r * cols + c];
            }
        }
    }
    dst
}

fn decode_tensor_f32(data: &[u8], entry: &StTensorEntry) -> Result<Vec<f32>, i32> {
    if entry.end < entry.start || entry.end > data.len() {
        return Err(-3);
    }
    let slice = &data[entry.start..entry.end];
    let numel: usize = entry
        .shape
        .iter()
        .try_fold(1usize, |acc, &x| acc.checked_mul(x))
        .ok_or(-3)?;
    let mut out = Vec::with_capacity(numel);
    match entry.dtype.as_str() {
        "F32" => {
            if slice.len() != numel * 4 {
                return Err(-3);
            }
            for chunk in slice.chunks_exact(4) {
                let v = f32::from_le_bytes(chunk.try_into().unwrap());
                if !v.is_finite() {
                    return Err(-3);
                }
                out.push(v);
            }
        }
        "BF16" => {
            if slice.len() != numel * 2 {
                return Err(-3);
            }
            for chunk in slice.chunks_exact(2) {
                let b = u16::from_le_bytes([chunk[0], chunk[1]]);
                let v = f32::from_bits((b as u32) << 16);
                if !v.is_finite() {
                    return Err(-3);
                }
                out.push(v);
            }
        }
        "F16" => {
            if slice.len() != numel * 2 {
                return Err(-3);
            }
            for chunk in slice.chunks_exact(2) {
                let h = u16::from_le_bytes([chunk[0], chunk[1]]);
                let v = f16_to_f32(h);
                if !v.is_finite() {
                    return Err(-3);
                }
                out.push(v);
            }
        }
        _ => return Err(-3),
    }
    Ok(out)
}

struct JsonScanner<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonScanner<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, i: 0 }
    }
    fn ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn eat(&mut self, ch: u8) -> Result<(), i32> {
        self.ws();
        if self.i < self.b.len() && self.b[self.i] == ch {
            self.i += 1;
            Ok(())
        } else {
            Err(-3)
        }
    }
    fn peek(&mut self) -> Result<u8, i32> {
        self.ws();
        self.b.get(self.i).copied().ok_or(-3)
    }
    fn parse_string(&mut self) -> Result<String, i32> {
        self.eat(b'"')?;
        let mut s = Vec::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' {
                return String::from_utf8(s).map_err(|_| -3);
            }
            if c == b'\\' {
                if self.i >= self.b.len() {
                    return Err(-3);
                }
                let esc = self.b[self.i];
                self.i += 1;
                s.push(match esc {
                    b'"' | b'\\' | b'/' => esc,
                    b'n' => b'\n',
                    b'r' => b'\r',
                    b't' => b'\t',
                    _ => return Err(-3),
                });
            } else {
                s.push(c);
            }
        }
        Err(-3)
    }
    fn parse_usize(&mut self) -> Result<usize, i32> {
        self.ws();
        let start = self.i;
        while self.i < self.b.len() && self.b[self.i].is_ascii_digit() {
            self.i += 1;
        }
        if self.i == start {
            return Err(-3);
        }
        std::str::from_utf8(&self.b[start..self.i])
            .map_err(|_| -3)?
            .parse::<usize>()
            .map_err(|_| -3)
    }
    fn skip_value(&mut self) -> Result<(), i32> {
        match self.peek()? {
            b'"' => {
                let _ = self.parse_string()?;
                Ok(())
            }
            b'{' => {
                self.eat(b'{')?;
                if self.peek()? == b'}' {
                    self.i += 1;
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.eat(b':')?;
                    self.skip_value()?;
                    match self.peek()? {
                        b',' => self.i += 1,
                        b'}' => {
                            self.i += 1;
                            return Ok(());
                        }
                        _ => return Err(-3),
                    }
                }
            }
            b'[' => {
                self.eat(b'[')?;
                if self.peek()? == b']' {
                    self.i += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value()?;
                    match self.peek()? {
                        b',' => self.i += 1,
                        b']' => {
                            self.i += 1;
                            return Ok(());
                        }
                        _ => return Err(-3),
                    }
                }
            }
            _ => {
                let start = self.i;
                while self.i < self.b.len() {
                    let c = self.b[self.i];
                    if c == b',' || c == b'}' || c == b']' || c.is_ascii_whitespace() {
                        break;
                    }
                    self.i += 1;
                }
                if self.i == start {
                    Err(-3)
                } else {
                    Ok(())
                }
            }
        }
    }
    fn parse_tensor_entry(&mut self) -> Result<StTensorEntry, i32> {
        self.eat(b'{')?;
        let mut dtype = None;
        let mut shape = None;
        let mut offsets = None;
        if self.peek()? != b'}' {
            loop {
                let key = self.parse_string()?;
                self.eat(b':')?;
                match key.as_str() {
                    "dtype" => dtype = Some(self.parse_string()?),
                    "shape" => {
                        self.eat(b'[')?;
                        let mut dims = Vec::new();
                        if self.peek()? != b']' {
                            loop {
                                dims.push(self.parse_usize()?);
                                match self.peek()? {
                                    b',' => self.i += 1,
                                    b']' => break,
                                    _ => return Err(-3),
                                }
                            }
                        }
                        self.eat(b']')?;
                        shape = Some(dims);
                    }
                    "data_offsets" => {
                        self.eat(b'[')?;
                        let s = self.parse_usize()?;
                        self.eat(b',')?;
                        let e = self.parse_usize()?;
                        self.eat(b']')?;
                        offsets = Some((s, e));
                    }
                    _ => self.skip_value()?,
                }
                match self.peek()? {
                    b',' => self.i += 1,
                    b'}' => break,
                    _ => return Err(-3),
                }
            }
        }
        self.eat(b'}')?;
        let (start, end) = offsets.ok_or(-3)?;
        Ok(StTensorEntry {
            dtype: dtype.ok_or(-3)?,
            shape: shape.ok_or(-3)?,
            start,
            end,
        })
    }
}

fn parse_safetensors_header(header: &[u8]) -> Result<HashMap<String, StTensorEntry>, i32> {
    let mut sc = JsonScanner::new(header);
    sc.eat(b'{')?;
    let mut map = HashMap::new();
    if sc.peek()? != b'}' {
        loop {
            let name = sc.parse_string()?;
            sc.eat(b':')?;
            if name == "__metadata__" {
                sc.skip_value()?;
            } else {
                map.insert(name, sc.parse_tensor_entry()?);
            }
            match sc.peek()? {
                b',' => sc.i += 1,
                b'}' => break,
                _ => return Err(-3),
            }
        }
    }
    sc.eat(b'}')?;
    Ok(map)
}

pub fn load_distilled_safetensors(
    path: &Path,
    specs: &[ValidatedLayerSpec],
    d_idx: usize,
) -> Result<Vec<Option<DistilledVisitIndexer>>, i32> {
    let bytes = fs::read(path).map_err(|_| -3)?;
    if bytes.len() < 16 {
        return Err(-3);
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    if 8usize.checked_add(header_len).map_or(true, |end| end > bytes.len()) {
        return Err(-3);
    }
    let tensors = parse_safetensors_header(&bytes[8..8 + header_len])?;
    let data = &bytes[8 + header_len..];

    let mut out = Vec::with_capacity(specs.len());
    let mut matched_layers = 0usize;

    for (l, spec) in specs.iter().enumerate() {
        let candidates = [
            format!("visits.{l}"),
            format!("layers.{l}"),
            format!("indexer.layers.{l}"),
            format!("model.layers.{l}.self_attn.subquad_indexer"),
        ];
        let mut found_prefix: Option<String> = None;
        for cand in &candidates {
            if tensors.contains_key(&format!("{cand}.k_proj_weight")) {
                found_prefix = Some(cand.clone());
                break;
            }
        }
        if found_prefix.is_none() && specs.len() == 1 && tensors.contains_key("k_proj_weight") {
            found_prefix = Some(String::new());
        }

        let Some(prefix) = found_prefix else {
            out.push(None);
            continue;
        };
        matched_layers += 1;

        let key_of = |suffix: &str| {
            if prefix.is_empty() {
                suffix.to_string()
            } else {
                format!("{prefix}.{suffix}")
            }
        };

        let h_kv = spec.num_kv_heads;
        let g = spec.group_size;
        let kd = spec.k_dim;

        let kw_e = tensors.get(&key_of("k_proj_weight")).ok_or(-3)?;
        if kw_e.shape != [h_kv, kd, d_idx] {
            return Err(-3);
        }
        let k_proj_t = transpose_last2(&decode_tensor_f32(data, kw_e)?, h_kv, kd, d_idx);

        let kb_e = tensors.get(&key_of("k_proj_bias")).ok_or(-3)?;
        if kb_e.shape != [h_kv, d_idx] {
            return Err(-3);
        }
        let k_proj_bias = decode_tensor_f32(data, kb_e)?;

        let kn_e = tensors.get(&key_of("k_norm_weight")).ok_or(-3)?;
        if kn_e.shape != [h_kv, d_idx] {
            return Err(-3);
        }
        let k_norm_weight = decode_tensor_f32(data, kn_e)?;

        let qw_e = tensors.get(&key_of("q_proj_weight")).ok_or(-3)?;
        let (share_q, q_proj_t) = if qw_e.shape == [h_kv, kd, d_idx] {
            (true, transpose_last2(&decode_tensor_f32(data, qw_e)?, h_kv, kd, d_idx))
        } else if qw_e.shape == [h_kv, g, kd, d_idx] {
            (false, transpose_last2(&decode_tensor_f32(data, qw_e)?, h_kv * g, kd, d_idx))
        } else {
            return Err(-3);
        };

        let qb_e = tensors.get(&key_of("q_proj_bias")).ok_or(-3)?;
        let expected_qb = if share_q { vec![h_kv, d_idx] } else { vec![h_kv, g, d_idx] };
        if qb_e.shape != expected_qb {
            return Err(-3);
        }
        let q_proj_bias = decode_tensor_f32(data, qb_e)?;

        let q_group_scale = if let Some(qgs_e) = tensors.get(&key_of("q_group_scale")) {
            if qgs_e.shape != [h_kv, g, d_idx] {
                return Err(-3);
            }
            Some(decode_tensor_f32(data, qgs_e)?)
        } else {
            None
        };

        let sq_e = tensors.get(&key_of("salience_q")).ok_or(-3)?;
        if sq_e.shape.len() != 3 || sq_e.shape[0] != h_kv || sq_e.shape[2] != d_idx || sq_e.shape[1] == 0 {
            return Err(-3);
        }
        let num_prototypes = sq_e.shape[1];
        let salience_q = decode_tensor_f32(data, sq_e)?;

        let ss_e = tensors.get(&key_of("salience_scale_raw")).ok_or(-3)?;
        if ss_e.shape != [h_kv, num_prototypes] {
            return Err(-3);
        }
        let salience_scale: Vec<f32> = decode_tensor_f32(data, ss_e)?.into_iter().map(softplus_f32).collect();

        let ps_e = tensors.get(&key_of("proto_scale_raw")).ok_or(-3)?;
        if ps_e.shape != [h_kv, g] {
            return Err(-3);
        }
        let proto_scale: Vec<f32> = decode_tensor_f32(data, ps_e)?.into_iter().map(softplus_f32).collect();

        let (use_box_envelope, box_weight) = if let Some(bw_e) = tensors.get(&key_of("box_weight_raw")) {
            if bw_e.shape != [h_kv, d_idx] {
                return Err(-3);
            }
            let bw: Vec<f32> = decode_tensor_f32(data, bw_e)?.into_iter().map(softplus_f32).collect();
            (true, Some(bw))
        } else {
            (false, None)
        };

        out.push(Some(DistilledVisitIndexer {
            num_kv_heads: h_kv,
            group_size: g,
            k_dim: kd,
            d_idx,
            num_prototypes,
            share_q_proj_across_group: share_q,
            use_box_envelope,
            eps: 1e-6,
            k_proj_t,
            k_proj_bias,
            k_norm_weight,
            q_proj_t,
            q_proj_bias,
            q_group_scale,
            salience_q,
            salience_scale,
            proto_scale,
            box_weight,
        }));
    }

    if matched_layers == 0 {
        return Err(-3);
    }
    Ok(out)
}
