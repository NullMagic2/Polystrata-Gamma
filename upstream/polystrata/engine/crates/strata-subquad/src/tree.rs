//! Strictly causal 2-level online semantic tree (`CausalStreamingSubQIndex`) + Barnes-Hut `C1v`
//! second-order cumulant tail compensation, supporting arbitrary symmetric or asymmetric `(k_dim, v_dim)`.

use crate::config::{
    BarnesHutMode, ValidatedConfig, ValidatedLayerSpec, DEFAULT_ADAPTIVE_OVERLAP_THRESH,
    DEFAULT_BH_MAX_VAR_NATS, DEFAULT_BH_VAR_SCALE,
};
use crate::indexer::LayerIndexer;
use crate::simd::{dot_f32, online_lse_merge_in_place, score_summary_with_box_f32};
use crate::slab::{LayerKvSlab, OnlineSoftmaxAcc};

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
fn f32_to_bf16_nearest(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7F80_0000) == 0x7F80_0000 {
        return ((bits >> 16) as u16) | if (bits & 0x007F_FFFF) != 0 { 0x0040 } else { 0 };
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x0000_7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

#[inline]
fn f32_to_bf16_floor(x: f32) -> u16 {
    let bits = x.to_bits();
    if !x.is_finite() || (bits & 0x0000_FFFF) == 0 {
        return (bits >> 16) as u16;
    }
    if x < 0.0 {
        ((bits >> 16) as u16).saturating_add(1)
    } else {
        (bits >> 16) as u16
    }
}

#[inline]
fn f32_to_bf16_ceil(x: f32) -> u16 {
    let bits = x.to_bits();
    if !x.is_finite() || (bits & 0x0000_FFFF) == 0 {
        return (bits >> 16) as u16;
    }
    if x > 0.0 {
        ((bits >> 16) as u16).saturating_add(1)
    } else {
        (bits >> 16) as u16
    }
}

#[derive(Clone)]
struct SummaryChunk {
    d_idx: usize,
    protos: Box<[u16]>,
    mins: Box<[u16]>,
    maxs: Box<[u16]>,
}

impl SummaryChunk {
    fn new(cap_pages: usize, d_idx: usize) -> Self {
        let len = cap_pages * d_idx;
        Self {
            d_idx,
            protos: vec![0u16; len].into_boxed_slice(),
            mins: vec![0u16; len].into_boxed_slice(),
            maxs: vec![0u16; len].into_boxed_slice(),
        }
    }

    #[inline]
    fn write(&mut self, slot: usize, proto: &[f32], p_min: &[f32], p_max: &[f32]) {
        let off = slot * self.d_idx;
        for i in 0..self.d_idx {
            self.protos[off + i] = f32_to_bf16_nearest(proto[i]);
            self.mins[off + i] = f32_to_bf16_floor(p_min[i]);
            self.maxs[off + i] = f32_to_bf16_ceil(p_max[i]);
        }
    }

    #[inline]
    fn read_into(&self, slot: usize, proto: &mut [f32], p_min: &mut [f32], p_max: &mut [f32]) {
        let off = slot * self.d_idx;
        for i in 0..self.d_idx {
            proto[i] = bf16_to_f32(self.protos[off + i]);
            p_min[i] = bf16_to_f32(self.mins[off + i]);
            p_max[i] = bf16_to_f32(self.maxs[off + i]);
        }
    }

    #[inline]
    fn read_proto(&self, slot: usize, proto: &mut [f32]) {
        let off = slot * self.d_idx;
        for i in 0..self.d_idx {
            proto[i] = bf16_to_f32(self.protos[off + i]);
        }
    }

    fn heap_bytes(&self) -> u64 {
        ((self.protos.len() + self.mins.len() + self.maxs.len()) * 2) as u64
    }
}

#[derive(Clone)]
struct HeadTreeState {
    d_idx: usize,
    k_dim: usize,
    v_dim: usize,
    num_clusters: usize,
    summary_chunk_pages: usize,
    summary_chunks: Vec<SummaryChunk>,
    anchor_centroids: Vec<f32>,
    page_cluster: Vec<i32>,
    cluster_members: Vec<Vec<u32>>,
    cluster_counts: Vec<u32>,
    cluster_proto_sum: Vec<f32>,
    cluster_protos: Vec<f32>,
    cluster_min: Vec<f32>,
    cluster_max: Vec<f32>,
    cluster_k_sum: Vec<f32>,
    cluster_k_sq_sum: Vec<f32>,
    cluster_v_sum: Vec<f32>,
    cluster_k_mean: Vec<f32>,
    cluster_k_var: Vec<f32>,
    cluster_v_mean: Vec<f32>,
}

impl HeadTreeState {
    fn new(d_idx: usize, k_dim: usize, v_dim: usize, num_clusters: usize, summary_chunk_pages: usize) -> Self {
        let cd = num_clusters * d_idx;
        let ckd = num_clusters * k_dim;
        let cvd = num_clusters * v_dim;
        Self {
            d_idx,
            k_dim,
            v_dim,
            num_clusters,
            summary_chunk_pages: summary_chunk_pages.max(1),
            summary_chunks: Vec::new(),
            anchor_centroids: Vec::new(),
            page_cluster: Vec::new(),
            cluster_members: vec![Vec::new(); num_clusters],
            cluster_counts: vec![0u32; num_clusters],
            cluster_proto_sum: vec![0.0; cd],
            cluster_protos: vec![0.0; cd],
            cluster_min: vec![f32::INFINITY; cd],
            cluster_max: vec![f32::NEG_INFINITY; cd],
            cluster_k_sum: vec![0.0; ckd],
            cluster_k_sq_sum: vec![0.0; ckd],
            cluster_v_sum: vec![0.0; cvd],
            cluster_k_mean: vec![0.0; ckd],
            cluster_k_var: vec![0.0; ckd],
            cluster_v_mean: vec![0.0; cvd],
        }
    }

    fn heap_bytes(&self) -> u64 {
        let sum_b: u64 = self.summary_chunks.iter().map(|c| c.heap_bytes()).sum();
        let mem_b: u64 = self.cluster_members.iter().map(|v| (v.capacity() * 4) as u64).sum();
        sum_b + mem_b + (self.page_cluster.capacity() * 4) as u64
    }

    fn write_summary(&mut self, page_id: usize, proto: &[f32], p_min: &[f32], p_max: &[f32]) {
        let cp = self.summary_chunk_pages;
        let c_idx = page_id / cp;
        while self.summary_chunks.len() <= c_idx {
            self.summary_chunks.push(SummaryChunk::new(cp, self.d_idx));
        }
        self.summary_chunks[c_idx].write(page_id % cp, proto, p_min, p_max);
        if self.page_cluster.len() <= page_id {
            self.page_cluster.resize(page_id + 1, -1);
        }
    }

    #[inline]
    fn read_summary(&self, page_id: usize, proto: &mut [f32], p_min: &mut [f32], p_max: &mut [f32]) {
        let cp = self.summary_chunk_pages;
        self.summary_chunks[page_id / cp].read_into(page_id % cp, proto, p_min, p_max);
    }

    #[inline]
    fn read_proto(&self, page_id: usize, proto: &mut [f32]) {
        let cp = self.summary_chunk_pages;
        self.summary_chunks[page_id / cp].read_proto(page_id % cp, proto);
    }

    fn clear_cluster_accumulators(&mut self) {
        for m in 0..self.num_clusters {
            self.cluster_members[m].clear();
            self.cluster_counts[m] = 0;
        }
        self.cluster_proto_sum.fill(0.0);
        self.cluster_protos.fill(0.0);
        self.cluster_min.fill(f32::INFINITY);
        self.cluster_max.fill(f32::NEG_INFINITY);
        self.cluster_k_sum.fill(0.0);
        self.cluster_k_sq_sum.fill(0.0);
        self.cluster_v_sum.fill(0.0);
        self.cluster_k_mean.fill(0.0);
        self.cluster_k_var.fill(0.0);
        self.cluster_v_mean.fill(0.0);
    }

    fn refresh_cluster_derived(&mut self, m: usize, page_size: usize, bh_on: bool) {
        let cnt = self.cluster_counts[m];
        let d = self.d_idx;
        let kd = self.k_dim;
        let vd = self.v_dim;
        let c_off = m * d;
        if cnt == 0 {
            self.cluster_protos[c_off..c_off + d].fill(0.0);
            self.cluster_min[c_off..c_off + d].fill(f32::INFINITY);
            self.cluster_max[c_off..c_off + d].fill(f32::NEG_INFINITY);
            if bh_on {
                self.cluster_k_mean[m * kd..(m + 1) * kd].fill(0.0);
                self.cluster_k_var[m * kd..(m + 1) * kd].fill(0.0);
                self.cluster_v_mean[m * vd..(m + 1) * vd].fill(0.0);
            }
            return;
        }
        let inv_c = 1.0 / (cnt as f32);
        for i in 0..d {
            self.cluster_protos[c_off + i] = self.cluster_proto_sum[c_off + i] * inv_c;
        }
        if bh_on {
            let inv_tok = 1.0 / ((cnt as usize * page_size) as f32);
            let k_off = m * kd;
            let v_off = m * vd;
            for j in 0..kd {
                let km = self.cluster_k_sum[k_off + j] * inv_tok;
                let kv = (self.cluster_k_sq_sum[k_off + j] * inv_tok - km * km).max(0.0);
                self.cluster_k_mean[k_off + j] = km;
                self.cluster_k_var[k_off + j] = kv;
            }
            for j in 0..vd {
                self.cluster_v_mean[v_off + j] = self.cluster_v_sum[v_off + j] * inv_tok;
            }
        }
    }
}

fn kmeans_pages_single_head(feats: &[f32], n_pages: usize, d_idx: usize, n_clusters: usize, n_iters: usize) -> Vec<usize> {
    let m = n_clusters.min(n_pages).max(1);
    if m == 1 {
        return vec![0; n_pages];
    }
    if m == n_pages {
        return (0..n_pages).collect();
    }
    let mut centroids = vec![0.0f32; m * d_idx];
    for c in 0..m {
        let idx = (((c as f64) * ((n_pages - 1) as f64)) / ((m - 1) as f64)).round() as usize;
        let idx = idx.min(n_pages - 1);
        centroids[c * d_idx..(c + 1) * d_idx].copy_from_slice(&feats[idx * d_idx..(idx + 1) * d_idx]);
    }

    let mut assign = vec![0usize; n_pages];
    let mut c_norm_sq = vec![0.0f32; m];
    let mut new_c = vec![0.0f32; m * d_idx];
    let mut counts = vec![0usize; m];

    for _ in 0..n_iters.max(1) {
        for c in 0..m {
            let cent = &centroids[c * d_idx..(c + 1) * d_idx];
            c_norm_sq[c] = dot_f32(cent, cent);
        }
        for p in 0..n_pages {
            let pt = &feats[p * d_idx..(p + 1) * d_idx];
            let mut best_c = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for c in 0..m {
                let cent = &centroids[c * d_idx..(c + 1) * d_idx];
                let s = 2.0 * dot_f32(pt, cent) - c_norm_sq[c];
                if s > best_s {
                    best_s = s;
                    best_c = c;
                }
            }
            assign[p] = best_c;
        }
        new_c.fill(0.0);
        counts.fill(0);
        for p in 0..n_pages {
            let c = assign[p];
            counts[c] += 1;
            let pt = &feats[p * d_idx..(p + 1) * d_idx];
            let dst = &mut new_c[c * d_idx..(c + 1) * d_idx];
            for i in 0..d_idx {
                dst[i] += pt[i];
            }
        }
        let mut empty_ord = 0usize;
        for c in 0..m {
            let dst = &mut centroids[c * d_idx..(c + 1) * d_idx];
            if counts[c] > 0 {
                let inv = 1.0 / (counts[c] as f32);
                let src = &new_c[c * d_idx..(c + 1) * d_idx];
                for i in 0..d_idx {
                    dst[i] = src[i] * inv;
                }
            } else {
                let pick = (c * 997 + empty_ord * 31) % n_pages;
                empty_ord += 1;
                dst.copy_from_slice(&feats[pick * d_idx..(pick + 1) * d_idx]);
            }
        }
    }
    assign
}

fn rebalance_cluster_assignments(
    feats: &[f32],
    mut assign: Vec<usize>,
    n_pages: usize,
    d_idx: usize,
    n_clusters: usize,
    cap: usize,
) -> Vec<usize> {
    if n_clusters <= 1 || n_pages == 0 || n_clusters * cap < n_pages {
        return assign;
    }
    let mut counts = vec![0usize; n_clusters];
    for &c in &assign {
        counts[c] += 1;
    }
    if counts.iter().copied().max().unwrap_or(0) <= cap {
        return assign;
    }

    let mut centroids = vec![0.0f32; n_clusters * d_idx];
    for p in 0..n_pages {
        let c = assign[p];
        let pt = &feats[p * d_idx..(p + 1) * d_idx];
        let dst = &mut centroids[c * d_idx..(c + 1) * d_idx];
        for i in 0..d_idx {
            dst[i] += pt[i];
        }
    }
    let mut empty_ord = 0usize;
    for c in 0..n_clusters {
        let dst = &mut centroids[c * d_idx..(c + 1) * d_idx];
        if counts[c] > 0 {
            let inv = 1.0 / (counts[c] as f32);
            for x in dst.iter_mut() {
                *x *= inv;
            }
        } else {
            let pick = (c * 997 + empty_ord * 31) % n_pages;
            empty_ord += 1;
            dst.copy_from_slice(&feats[pick * d_idx..(pick + 1) * d_idx]);
        }
    }

    let pt_norm_sq: Vec<f32> = (0..n_pages)
        .map(|p| {
            let pt = &feats[p * d_idx..(p + 1) * d_idx];
            dot_f32(pt, pt)
        })
        .collect();
    let c_norm_sq: Vec<f32> = (0..n_clusters)
        .map(|c| {
            let ct = &centroids[c * d_idx..(c + 1) * d_idx];
            dot_f32(ct, ct)
        })
        .collect();

    let mut rem_counts = counts.clone();
    let mut overflow = Vec::new();
    for cid in 0..n_clusters {
        if counts[cid] <= cap {
            continue;
        }
        let ct = &centroids[cid * d_idx..(cid + 1) * d_idx];
        let mut members: Vec<(usize, f32)> = (0..n_pages)
            .filter(|&p| assign[p] == cid)
            .map(|p| {
                let pt = &feats[p * d_idx..(p + 1) * d_idx];
                let d = pt_norm_sq[p] + c_norm_sq[cid] - 2.0 * dot_f32(pt, ct);
                (p, d)
            })
            .collect();
        members.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let n_over = members.len() - cap;
        for &(p, _) in &members[..n_over] {
            overflow.push(p);
        }
        rem_counts[cid] = cap;
    }
    overflow.sort_unstable();

    while !overflow.is_empty() {
        let open: Vec<usize> = (0..n_clusters).filter(|&c| rem_counts[c] < cap).collect();
        if open.is_empty() {
            break;
        }
        let mut proposals: Vec<(usize, usize, f32)> = Vec::with_capacity(overflow.len());
        for &p in &overflow {
            let pt = &feats[p * d_idx..(p + 1) * d_idx];
            let mut best_c = open[0];
            let mut best_d = f32::INFINITY;
            for &c in &open {
                let ct = &centroids[c * d_idx..(c + 1) * d_idx];
                let d = pt_norm_sq[p] + c_norm_sq[c] - 2.0 * dot_f32(pt, ct);
                if d < best_d {
                    best_d = d;
                    best_c = c;
                }
            }
            proposals.push((best_c, p, best_d));
        }
        proposals.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.2.total_cmp(&b.2)).then_with(|| a.1.cmp(&b.1)));

        let mut next_overflow = Vec::new();
        for (target_c, p, _) in proposals {
            if rem_counts[target_c] < cap {
                assign[p] = target_c;
                rem_counts[target_c] += 1;
            } else {
                next_overflow.push(p);
            }
        }
        next_overflow.sort_unstable();
        overflow = next_overflow;
    }
    assign
}

fn l2_normalize_in_place(v: &mut [f32]) {
    let norm = dot_f32(v, v).sqrt();
    if norm > 1e-12 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

pub struct LayerSequenceState {
    pub slab: LayerKvSlab,
    heads: Vec<HeadTreeState>,
    summary_chunk_pages: usize,
    pub sealed_pages: usize,
    pub committed_pages: usize,
    pub bootstrapped: bool,
}

#[derive(Default, Clone, Copy)]
pub struct CallStatsDelta {
    pub queries_routed: u64,
    pub pages_scored: u64,
    pub adaptive_splits: u64,
}

impl LayerSequenceState {
    pub fn new(cfg: &ValidatedConfig, spec: ValidatedLayerSpec, layer_idx: usize) -> Self {
        let hk_cnt = spec.num_kv_heads;
        let kd = spec.k_dim;
        let vd = spec.v_dim;
        // Allocate summary chunks in units of `commit_block_pages` (geometry-proportional, no fixed constant)
        let summary_chunk_pages = cfg.commit_block_pages.max(1);
        let slab = LayerKvSlab::new(cfg, spec, layer_idx);
        let heads = (0..hk_cnt)
            .map(|_| HeadTreeState::new(cfg.d_idx, kd, vd, cfg.num_clusters, summary_chunk_pages))
            .collect();
        Self {
            slab,
            heads,
            summary_chunk_pages,
            sealed_pages: 0,
            committed_pages: 0,
            bootstrapped: false,
        }
    }

    pub fn total_heap_bytes(&self) -> u64 {
        self.slab.heap_bytes() + self.heads.iter().map(|h| h.heap_bytes()).sum::<u64>()
    }

    pub fn reset(&mut self) {
        self.slab.reset();
        for h in &mut self.heads {
            h.summary_chunks = Vec::new();
            h.anchor_centroids = Vec::new();
            h.page_cluster = Vec::new();
            h.clear_cluster_accumulators();
        }
        self.sealed_pages = 0;
        self.committed_pages = 0;
        self.bootstrapped = false;
    }

    pub fn truncate(&mut self, cfg: &ValidatedConfig, new_len: usize) {
        if new_len >= self.slab.len {
            return;
        }
        self.slab.truncate(new_len);
        let new_sealed = new_len / cfg.page_size;
        if new_sealed < self.sealed_pages {
            self.sealed_pages = new_sealed;
            let cp = self.summary_chunk_pages;
            let needed_sum_chunks = if new_sealed == 0 {
                0
            } else {
                (new_sealed + cp - 1) / cp
            };
            for h in &mut self.heads {
                h.summary_chunks.truncate(needed_sum_chunks);
                h.summary_chunks.shrink_to_fit();
                h.page_cluster.truncate(new_sealed);
                h.page_cluster.shrink_to_fit();
            }
            if new_sealed < cfg.bootstrap_pages {
                self.bootstrapped = false;
                self.committed_pages = 0;
                for h in &mut self.heads {
                    h.anchor_centroids.clear();
                    h.page_cluster.fill(-1);
                    h.clear_cluster_accumulators();
                }
            } else if self.committed_pages > new_sealed {
                self.rewind_commits_to(cfg, new_sealed);
            }
        }
    }

    pub fn clone_prefix(&self, cfg: &ValidatedConfig, max_len: usize, dst: &mut Self) -> Result<(), i32> {
        let target_len = max_len.min(self.slab.len);
        self.slab.clone_prefix(target_len, &mut dst.slab)?;
        let target_sealed = target_len / cfg.page_size;
        let cp = self.summary_chunk_pages;
        let needed_sum = if target_sealed == 0 {
            0
        } else {
            (target_sealed + cp - 1) / cp
        };

        dst.sealed_pages = target_sealed;
        dst.committed_pages = 0;
        dst.bootstrapped = self.bootstrapped && target_sealed >= cfg.bootstrap_pages;

        for (sh, dh) in self.heads.iter().zip(dst.heads.iter_mut()) {
            dh.summary_chunks.clear();
            dh.summary_chunks.extend(sh.summary_chunks[..needed_sum].iter().cloned());
            dh.page_cluster.clear();
            dh.page_cluster.extend_from_slice(&sh.page_cluster[..target_sealed]);
            dh.clear_cluster_accumulators();
            if dst.bootstrapped {
                dh.anchor_centroids = sh.anchor_centroids.clone();
            } else {
                dh.anchor_centroids.clear();
                dh.page_cluster.fill(-1);
            }
        }
        if dst.bootstrapped {
            let target_commit = self.committed_pages.min(
                cfg.bootstrap_pages
                    + ((target_sealed - cfg.bootstrap_pages) / cfg.commit_block_pages) * cfg.commit_block_pages,
            );
            for p in target_commit..target_sealed {
                for dh in &mut dst.heads {
                    dh.page_cluster[p] = -1;
                }
            }
            dst.rebuild_committed_accumulators(cfg, target_commit);
        }
        Ok(())
    }

    pub fn seal_completed_pages(&mut self, cfg: &ValidatedConfig, indexer: &LayerIndexer) {
        let ps = cfg.page_size;
        let total_complete = self.slab.len / ps;
        if total_complete <= self.sealed_pages {
            return;
        }
        let hk_cnt = self.slab.spec.num_kv_heads;
        let kd = self.slab.spec.k_dim;
        let vd = self.slab.spec.v_dim;
        let d_idx = cfg.d_idx;
        let pad_dim = indexer.pad_dim();
        let sc_len = self.slab.scratch_len();

        let mut k_page = vec![0.0f32; ps * kd];
        let mut v_unused = vec![0.0f32; vd];
        let mut scratch_a = vec![0.0f32; sc_len];
        let mut scratch_b = vec![0.0f32; sc_len];
        let mut k_idx_buf = vec![0.0f32; ps * d_idx];
        let mut pad_out = vec![0.0f32; pad_dim];
        let mut proto = vec![0.0f32; d_idx];
        let mut p_min = vec![0.0f32; d_idx];
        let mut p_max = vec![0.0f32; d_idx];

        for p in self.sealed_pages..total_complete {
            let t0 = p * ps;
            for hk in 0..hk_cnt {
                for off in 0..ps {
                    self.slab.read_head_f32(
                        t0 + off,
                        hk,
                        &mut scratch_a,
                        &mut scratch_b,
                        &mut k_page[off * kd..(off + 1) * kd],
                        &mut v_unused,
                    );
                }
                indexer.summarize_page(
                    hk,
                    &k_page,
                    ps,
                    &mut k_idx_buf,
                    &mut pad_out,
                    &mut proto,
                    &mut p_min,
                    &mut p_max,
                );
                self.heads[hk].write_summary(p, &proto, &p_min, &p_max);
                self.heads[hk].page_cluster[p] = -1;
            }
        }
        self.sealed_pages = total_complete;
    }

    pub fn sync_commits_to(&mut self, cfg: &ValidatedConfig, max_available_pages: usize) {
        let avail = max_available_pages.min(self.sealed_pages);
        if avail < cfg.bootstrap_pages {
            if self.committed_pages > 0 {
                self.rewind_commits_to(cfg, 0);
            }
            return;
        }
        let target = cfg.bootstrap_pages
            + ((avail - cfg.bootstrap_pages) / cfg.commit_block_pages) * cfg.commit_block_pages;
        if target < self.committed_pages {
            self.rewind_commits_to(cfg, target);
        } else if target > self.committed_pages {
            self.advance_commits_to(cfg, target);
        }
    }

    fn commit_assigned_range(&mut self, cfg: &ValidatedConfig, p0: usize, p1: usize) {
        let ps = cfg.page_size;
        let d_idx = cfg.d_idx;
        let kd = self.slab.spec.k_dim;
        let vd = self.slab.spec.v_dim;
        let sc_len = self.slab.scratch_len();
        let bh_on = cfg.barnes_hut_mode != BarnesHutMode::Off;
        let mut proto = vec![0.0f32; d_idx];
        let mut p_min = vec![0.0f32; d_idx];
        let mut p_max = vec![0.0f32; d_idx];
        let mut k_tok = vec![0.0f32; kd];
        let mut v_tok = vec![0.0f32; vd];
        let mut scratch_a = vec![0.0f32; sc_len];
        let mut scratch_b = vec![0.0f32; sc_len];
        let mut touched = vec![false; cfg.num_clusters];

        for hk in 0..self.heads.len() {
            touched.fill(false);
            for p in p0..p1 {
                let m = self.heads[hk].page_cluster[p] as usize;
                touched[m] = true;
                self.heads[hk].read_summary(p, &mut proto, &mut p_min, &mut p_max);
                self.heads[hk].cluster_members[m].push(p as u32);
                self.heads[hk].cluster_counts[m] += 1;
                let c_off = m * d_idx;
                for i in 0..d_idx {
                    self.heads[hk].cluster_proto_sum[c_off + i] += proto[i];
                    if p_min[i] < self.heads[hk].cluster_min[c_off + i] {
                        self.heads[hk].cluster_min[c_off + i] = p_min[i];
                    }
                    if p_max[i] > self.heads[hk].cluster_max[c_off + i] {
                        self.heads[hk].cluster_max[c_off + i] = p_max[i];
                    }
                }
                if bh_on {
                    let k_off = m * kd;
                    let v_off = m * vd;
                    let t_base = p * ps;
                    for off in 0..ps {
                        self.slab.read_head_f32(
                            t_base + off,
                            hk,
                            &mut scratch_a,
                            &mut scratch_b,
                            &mut k_tok,
                            &mut v_tok,
                        );
                        for j in 0..kd {
                            let kv = k_tok[j];
                            self.heads[hk].cluster_k_sum[k_off + j] += kv;
                            self.heads[hk].cluster_k_sq_sum[k_off + j] += kv * kv;
                        }
                        for j in 0..vd {
                            self.heads[hk].cluster_v_sum[v_off + j] += v_tok[j];
                        }
                    }
                }
            }
            for m in 0..cfg.num_clusters {
                if touched[m] {
                    self.heads[hk].refresh_cluster_derived(m, ps, bh_on);
                }
            }
        }
    }

    fn rebuild_committed_accumulators(&mut self, cfg: &ValidatedConfig, target: usize) {
        for h in &mut self.heads {
            h.clear_cluster_accumulators();
        }
        if target > 0 {
            self.commit_assigned_range(cfg, 0, target);
        }
        self.committed_pages = target;
    }

    fn rewind_commits_to(&mut self, cfg: &ValidatedConfig, target_raw: usize) {
        if target_raw < cfg.bootstrap_pages {
            for h in &mut self.heads {
                h.clear_cluster_accumulators();
            }
            self.committed_pages = 0;
            return;
        }
        let target = cfg.bootstrap_pages
            + ((target_raw - cfg.bootstrap_pages) / cfg.commit_block_pages) * cfg.commit_block_pages;
        self.rebuild_committed_accumulators(cfg, target);
    }

    fn advance_commits_to(&mut self, cfg: &ValidatedConfig, target: usize) {
        let bp = cfg.bootstrap_pages;
        let m_cnt = cfg.num_clusters;
        let d_idx = cfg.d_idx;
        if target < bp {
            return;
        }

        if self.committed_pages == 0 {
            if !self.bootstrapped {
                let boot_cap = ((1.5 * (bp as f64) / (m_cnt as f64)).ceil() as usize).max(1);
                let mut feats = vec![0.0f32; bp * d_idx];
                let mut fn_buf = vec![0.0f32; d_idx];
                for hk in 0..self.heads.len() {
                    for p in 0..bp {
                        self.heads[hk].read_proto(p, &mut feats[p * d_idx..(p + 1) * d_idx]);
                    }
                    let asg = kmeans_pages_single_head(&feats, bp, d_idx, m_cnt, 8);
                    let asg = if m_cnt > 1 {
                        rebalance_cluster_assignments(&feats, asg, bp, d_idx, m_cnt, boot_cap)
                    } else {
                        asg
                    };
                    let mut c_sum = vec![0.0f32; m_cnt * d_idx];
                    let mut cnt = vec![0usize; m_cnt];
                    for p in 0..bp {
                        let c = asg[p];
                        self.heads[hk].page_cluster[p] = c as i32;
                        cnt[c] += 1;
                        fn_buf.copy_from_slice(&feats[p * d_idx..(p + 1) * d_idx]);
                        l2_normalize_in_place(&mut fn_buf);
                        let dst = &mut c_sum[c * d_idx..(c + 1) * d_idx];
                        for i in 0..d_idx {
                            dst[i] += fn_buf[i];
                        }
                    }
                    for c in 0..m_cnt {
                        let dst = &mut c_sum[c * d_idx..(c + 1) * d_idx];
                        if cnt[c] == 0 {
                            let pick = c % bp;
                            dst.copy_from_slice(&feats[pick * d_idx..(pick + 1) * d_idx]);
                        }
                        l2_normalize_in_place(dst);
                    }
                    self.heads[hk].anchor_centroids = c_sum;
                }
                self.bootstrapped = true;
            }
            self.commit_assigned_range(cfg, 0, bp);
            self.committed_pages = bp;
        }

        let blk = cfg.commit_block_pages;
        let mut p0 = self.committed_pages;
        let mut proto = vec![0.0f32; d_idx];
        while p0 + blk <= target {
            let p1 = p0 + blk;
            let target_avg = ((p0 as f32) / (m_cnt as f32)).max(1.0);
            for hk in 0..self.heads.len() {
                for p in p0..p1 {
                    if self.heads[hk].page_cluster[p] < 0 {
                        self.heads[hk].read_proto(p, &mut proto);
                        l2_normalize_in_place(&mut proto);
                        let mut best_m = 0usize;
                        let mut best_adj = f32::NEG_INFINITY;
                        for m in 0..m_cnt {
                            let anch = &self.heads[hk].anchor_centroids[m * d_idx..(m + 1) * d_idx];
                            let sim = dot_f32(&proto, anch);
                            let pen = 0.05 * ((self.heads[hk].cluster_counts[m] as f32) / target_avg).min(4.0);
                            let adj = sim - pen;
                            if adj > best_adj {
                                best_adj = adj;
                                best_m = m;
                            }
                        }
                        self.heads[hk].page_cluster[p] = best_m as i32;
                    }
                }
            }
            self.commit_assigned_range(cfg, p0, p1);
            p0 = p1;
            self.committed_pages = p0;
        }
    }

    pub fn route_beam_clusters_for_head(
        &self,
        cfg: &ValidatedConfig,
        indexer: &LayerIndexer,
        hk: usize,
        q_head_raw: &[f32], // [num_q_heads * k_dim]
        beam_out: &mut Vec<usize>,
    ) {
        beam_out.clear();
        let h_state = &self.heads[hk];
        let m_cnt = cfg.num_clusters;
        let g_cnt = self.slab.spec.group_size;
        let kd = self.slab.spec.k_dim;
        let d_idx = cfg.d_idx;
        let pad_dim = indexer.pad_dim();

        let active_clusters: Vec<usize> = (0..m_cnt).filter(|&m| h_state.cluster_counts[m] > 0).collect();
        if active_clusters.len() <= cfg.beam_clusters {
            beam_out.extend(active_clusters);
            return;
        }

        let na = active_clusters.len();
        let mut g_scores = vec![0.0f32; g_cnt * na];
        let mut pad_out = vec![0.0f32; pad_dim];
        let mut q_idx = vec![0.0f32; d_idx];
        let mut q_pos = vec![0.0f32; d_idx];
        let mut q_neg = vec![0.0f32; d_idx];

        for g in 0..g_cnt {
            let hq = hk * g_cnt + g;
            let qr = &q_head_raw[hq * kd..(hq + 1) * kd];
            indexer.prepare_query_head(hk, g, qr, &mut pad_out, &mut q_idx, &mut q_pos, &mut q_neg);
            let p_scale = indexer.proto_scale(hk, g);

            let row = &mut g_scores[g * na..(g + 1) * na];
            let mut max_s = f32::NEG_INFINITY;
            for (ci, &m) in active_clusters.iter().enumerate() {
                let off = m * d_idx;
                let s = score_summary_with_box_f32(
                    &q_idx,
                    &q_pos,
                    &q_neg,
                    &h_state.cluster_protos[off..off + d_idx],
                    &h_state.cluster_min[off..off + d_idx],
                    &h_state.cluster_max[off..off + d_idx],
                    p_scale,
                );
                row[ci] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_e = 0.0f32;
            for s in row.iter() {
                sum_e += (*s - max_s).exp();
            }
            let lse = max_s + sum_e.max(1e-30).ln();
            for s in row.iter_mut() {
                *s -= lse;
            }
        }

        let mut agg: Vec<(usize, f32)> = Vec::with_capacity(na);
        for (ci, &m) in active_clusters.iter().enumerate() {
            let mut mx = f32::NEG_INFINITY;
            for g in 0..g_cnt {
                let v = g_scores[g * na + ci];
                if v > mx {
                    mx = v;
                }
            }
            let mut sum_e = 0.0f32;
            for g in 0..g_cnt {
                sum_e += (g_scores[g * na + ci] - mx).exp();
            }
            agg.push((m, mx + sum_e.max(1e-30).ln()));
        }
        agg.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for &(m, _) in &agg[..cfg.beam_clusters.min(agg.len())] {
            beam_out.push(m);
        }
        beam_out.sort_unstable();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn route_leaf_pages_for_head(
        &self,
        cfg: &ValidatedConfig,
        indexer: &LayerIndexer,
        hk: usize,
        q_head_raw: &[f32],
        full_far_pages: usize,
        precomputed_beam: Option<&[usize]>,
        top_k_budget: usize,
        selected_pages_out: &mut Vec<(usize, f32)>,
    ) -> u64 {
        selected_pages_out.clear();
        let anchor_p = cfg.anchor_pages.min(full_far_pages);
        if top_k_budget == 0 || full_far_pages <= anchor_p {
            return 0;
        }
        let avail_non_anchor = full_far_pages - anchor_p;
        if avail_non_anchor <= top_k_budget {
            for p in anchor_p..full_far_pages {
                selected_pages_out.push((p, 0.0));
            }
            return 0;
        }

        let h_state = &self.heads[hk];
        let mut candidates: Vec<usize> = Vec::new();

        if self.committed_pages >= cfg.bootstrap_pages {
            let mut local_beam = Vec::new();
            let beam = if let Some(b) = precomputed_beam {
                b
            } else {
                self.route_beam_clusters_for_head(cfg, indexer, hk, q_head_raw, &mut local_beam);
                &local_beam
            };
            for &m in beam {
                for &pid_u32 in &h_state.cluster_members[m] {
                    let pid = pid_u32 as usize;
                    if pid >= full_far_pages {
                        break;
                    }
                    if pid >= anchor_p {
                        candidates.push(pid);
                    }
                }
            }
            let tail_start = self.committed_pages.max(anchor_p);
            for p in tail_start..full_far_pages {
                candidates.push(p);
            }
            if candidates.len() < top_k_budget {
                candidates.clear();
                for p in anchor_p..full_far_pages {
                    candidates.push(p);
                }
            }
        } else {
            for p in anchor_p..full_far_pages {
                candidates.push(p);
            }
        }

        let nc = candidates.len();
        if nc <= top_k_budget {
            candidates.sort_unstable();
            for p in candidates {
                selected_pages_out.push((p, 0.0));
            }
            return 0;
        }

        let g_cnt = self.slab.spec.group_size;
        let kd = self.slab.spec.k_dim;
        let d_idx = cfg.d_idx;
        let pad_dim = indexer.pad_dim();
        let mut g_scores = vec![0.0f32; g_cnt * nc];

        let mut pad_out = vec![0.0f32; pad_dim];
        let mut q_idx = vec![0.0f32; d_idx];
        let mut q_pos_all = vec![0.0f32; g_cnt * d_idx];
        let mut q_neg_all = vec![0.0f32; g_cnt * d_idx];
        let mut q_idx_all = vec![0.0f32; g_cnt * d_idx];
        let mut p_scales = vec![0.0f32; g_cnt];

        for g in 0..g_cnt {
            let hq = hk * g_cnt + g;
            let qr = &q_head_raw[hq * kd..(hq + 1) * kd];
            indexer.prepare_query_head(
                hk,
                g,
                qr,
                &mut pad_out,
                &mut q_idx,
                &mut q_pos_all[g * d_idx..(g + 1) * d_idx],
                &mut q_neg_all[g * d_idx..(g + 1) * d_idx],
            );
            q_idx_all[g * d_idx..(g + 1) * d_idx].copy_from_slice(&q_idx);
            p_scales[g] = indexer.proto_scale(hk, g);
        }

        let mut proto = vec![0.0f32; d_idx];
        let mut p_min = vec![0.0f32; d_idx];
        let mut p_max = vec![0.0f32; d_idx];

        for (ci, &pid) in candidates.iter().enumerate() {
            h_state.read_summary(pid, &mut proto, &mut p_min, &mut p_max);
            for g in 0..g_cnt {
                let s = score_summary_with_box_f32(
                    &q_idx_all[g * d_idx..(g + 1) * d_idx],
                    &q_pos_all[g * d_idx..(g + 1) * d_idx],
                    &q_neg_all[g * d_idx..(g + 1) * d_idx],
                    &proto,
                    &p_min,
                    &p_max,
                    p_scales[g],
                );
                g_scores[g * nc + ci] = s;
            }
        }

        for g in 0..g_cnt {
            let row = &mut g_scores[g * nc..(g + 1) * nc];
            let mut mx = f32::NEG_INFINITY;
            for &s in row.iter() {
                if s > mx {
                    mx = s;
                }
            }
            let mut sum_e = 0.0f32;
            for s in row.iter() {
                sum_e += (*s - mx).exp();
            }
            let lse = mx + sum_e.max(1e-30).ln();
            for s in row.iter_mut() {
                *s -= lse;
            }
        }

        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(nc);
        for (ci, &pid) in candidates.iter().enumerate() {
            let mut mx = f32::NEG_INFINITY;
            for g in 0..g_cnt {
                let v = g_scores[g * nc + ci];
                if v > mx {
                    mx = v;
                }
            }
            let mut sum_e = 0.0f32;
            for g in 0..g_cnt {
                sum_e += (g_scores[g * nc + ci] - mx).exp();
            }
            scored.push((pid, mx + sum_e.max(1e-30).ln()));
        }

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(top_k_budget);
        scored.sort_by_key(|&(pid, _)| pid);
        *selected_pages_out = scored;
        nc as u64
    }

    pub fn compute_barnes_hut_for_qhead(
        &self,
        cfg: &ValidatedConfig,
        hk: usize,
        q_raw: &[f32], // [k_dim]
        scale: f32,
        sel_cluster_counts: &[u32],
        out_bg: &mut [f32], // [v_dim]
    ) -> f32 {
        let kd = self.slab.spec.k_dim;
        let vd = self.slab.spec.v_dim;
        debug_assert_eq!(q_raw.len(), kd);
        debug_assert_eq!(out_bg.len(), vd);
        out_bg.fill(0.0);
        if cfg.barnes_hut_mode == BarnesHutMode::Off || self.committed_pages < cfg.bootstrap_pages {
            return f32::NEG_INFINITY;
        }
        let h_state = &self.heads[hk];
        let m_cnt = cfg.num_clusters;
        let ps = cfg.page_size;
        let softcap = self.slab.spec.logit_softcap;
        let scale_sq = scale * scale;

        let mut q_sq = vec![0.0f32; kd];
        for j in 0..kd {
            q_sq[j] = q_raw[j] * q_raw[j];
        }

        let mut log_z = vec![f32::NEG_INFINITY; m_cnt];
        let mut max_lz = f32::NEG_INFINITY;
        let mut any_valid = false;

        for m in 0..m_cnt {
            let tot_p = h_state.cluster_counts[m];
            let sel_p = sel_cluster_counts[m];
            if tot_p <= sel_p {
                continue;
            }
            let u_tokens = ((tot_p - sel_p) as usize) * ps;
            let k_off = m * kd;
            let k_mean = &h_state.cluster_k_mean[k_off..k_off + kd];
            let k_var = &h_state.cluster_k_var[k_off..k_off + kd];

            let raw_mu = dot_f32(q_raw, k_mean) * scale;
            let (mu_dot, deriv_sq) = if softcap > 0.0 {
                let th = (raw_mu / softcap).tanh();
                let sech2 = 1.0 - th * th;
                (softcap * th, sech2 * sech2)
            } else {
                (raw_mu, 1.0)
            };
            let var_s = dot_f32(&q_sq, k_var) * scale_sq * deriv_sq;
            let jensen = (DEFAULT_BH_VAR_SCALE * var_s).clamp(0.0, DEFAULT_BH_MAX_VAR_NATS);
            let lz = (u_tokens as f32).ln() + mu_dot + jensen;
            log_z[m] = lz;
            if lz > max_lz {
                max_lz = lz;
            }
            any_valid = true;
        }

        if !any_valid || !max_lz.is_finite() {
            return f32::NEG_INFINITY;
        }

        let mut sum_exp = 0.0f32;
        for &lz in &log_z {
            if lz.is_finite() {
                sum_exp += (lz - max_lz).exp();
            }
        }
        if sum_exp <= 0.0 {
            return f32::NEG_INFINITY;
        }
        let lse_bg = max_lz + sum_exp.ln();

        if cfg.barnes_hut_mode == BarnesHutMode::C1v {
            let inv_sum = 1.0 / sum_exp;
            for m in 0..m_cnt {
                let lz = log_z[m];
                if !lz.is_finite() {
                    continue;
                }
                let w = (lz - max_lz).exp() * inv_sum;
                let v_off = m * vd;
                let v_mean = &h_state.cluster_v_mean[v_off..v_off + vd];
                for j in 0..vd {
                    out_bg[j] += w * v_mean[j];
                }
            }
        }
        lse_bg
    }

    pub fn count_selected_per_cluster(
        &self,
        hk: usize,
        anchor_pages: usize,
        routed_pages: &[(usize, f32)],
        counts_out: &mut [u32],
    ) {
        counts_out.fill(0);
        if self.committed_pages == 0 {
            return;
        }
        let h_state = &self.heads[hk];
        let anchor_end = anchor_pages.min(self.committed_pages);
        for p in 0..anchor_end {
            let c = h_state.page_cluster[p];
            if c >= 0 {
                counts_out[c as usize] += 1;
            }
        }
        for &(p, _) in routed_pages {
            if p < self.committed_pages {
                let c = h_state.page_cluster[p];
                if c >= 0 {
                    counts_out[c as usize] += 1;
                }
            }
        }
    }

    pub fn count_explicit_pages_per_cluster(&self, hk: usize, pages: &[i32], counts_out: &mut [u32]) {
        counts_out.fill(0);
        if self.committed_pages == 0 {
            return;
        }
        let h_state = &self.heads[hk];
        for &pid in pages {
            if pid >= 0 && (pid as usize) < self.committed_pages {
                let c = h_state.page_cluster[pid as usize];
                if c >= 0 {
                    counts_out[c as usize] += 1;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attend_epoch_slice(
        &self,
        cfg: &ValidatedConfig,
        indexer: &LayerIndexer,
        q_pos_start: i32,
        q_idx_start: usize,
        q_idx_end: usize,
        local_window: i32,
        scale: f32,
        q_all_f32: &[f32],
        out_slice: &mut [f32],
        lse_slice: &mut [f32],
    ) -> CallStatsDelta {
        let mut stats = CallStatsDelta::default();
        let n_slice = q_idx_end - q_idx_start;
        if n_slice == 0 {
            return stats;
        }
        let hq_cnt = self.slab.spec.num_q_heads;
        let hk_cnt = self.slab.spec.num_kv_heads;
        let g_cnt = self.slab.spec.group_size;
        let kd = self.slab.spec.k_dim;
        let vd = self.slab.spec.v_dim;
        let q_stride = hq_cnt * kd;
        let out_stride = hq_cnt * vd;
        let ps = cfg.page_size;
        let exact_budget_tokens = (cfg.anchor_pages + cfg.top_k_pages) * ps;
        let loc_win = local_window.max(0) as i64;
        let stored_len = self.slab.len;

        let far_end_of = |qi: usize| -> usize {
            let qp = (q_pos_start as i64) + (qi as i64);
            let fe = qp + 1 - loc_win;
            if fe <= 0 {
                0
            } else {
                (fe as usize).min(stored_len)
            }
        };

        let mut acc = OnlineSoftmaxAcc::new(&self.slab.spec);
        let mut out_bg = vec![0.0f32; vd];
        let mut sel_cluster_counts = vec![0u32; cfg.num_clusters];

        let g_coarse = cfg.prefill_granularity.max(1);
        let g_fine = if cfg.adaptive_split_granularity > 0 && cfg.adaptive_split_granularity < g_coarse {
            cfg.adaptive_split_granularity
        } else {
            0
        };

        let mut b0 = q_idx_start;
        while b0 < q_idx_end {
            let b1 = (b0 + g_coarse).min(q_idx_end);
            let fe_b0 = far_end_of(b0);
            let fe_last = far_end_of(b1 - 1);

            if fe_last <= exact_budget_tokens {
                let exact_head_workers = if (q_idx_end - q_idx_start) <= g_coarse && cfg.num_threads > 1 && hq_cnt >= 4 {
                    cfg.num_threads.min(hq_cnt)
                } else {
                    1
                };
                for qi in b0..b1 {
                    let local_i = qi - q_idx_start;
                    let fe = far_end_of(qi);
                    let out_q = &mut out_slice[local_i * out_stride..(local_i + 1) * out_stride];
                    let lse_q = &mut lse_slice[local_i * hq_cnt..(local_i + 1) * hq_cnt];
                    if fe == 0 {
                        out_q.fill(0.0);
                        lse_q.fill(f32::NEG_INFINITY);
                        continue;
                    }
                    let q_row = &q_all_f32[qi * q_stride..(qi + 1) * q_stride];
                    if exact_head_workers > 1 {
                        let heads_per_worker = (hq_cnt + exact_head_workers - 1) / exact_head_workers;
                        std::thread::scope(|scope| {
                            let mut rem_out = out_q;
                            let mut rem_lse = lse_q;
                            let mut h0 = 0usize;
                            while h0 < hq_cnt {
                                let take = heads_per_worker.min(hq_cnt - h0);
                                let (my_out, rest_out) = rem_out.split_at_mut(take * vd);
                                let (my_lse, rest_lse) = rem_lse.split_at_mut(take);
                                rem_out = rest_out;
                                rem_lse = rest_lse;
                                let h_start = h0;
                                let h_end = h0 + take;
                                h0 = h_end;
                                scope.spawn(move || {
                                    let mut w_acc = OnlineSoftmaxAcc::new(&self.slab.spec);
                                    for hq in h_start..h_end {
                                        let hk = hq / g_cnt;
                                        let k_signs = &self.slab.k_wht_signs[hk];
                                        let v_signs = &self.slab.v_wht_signs[hk];
                                        let qr = &q_row[hq * kd..(hq + 1) * kd];
                                        w_acc.begin_query(qr, k_signs, self.slab.has_wht4_chunks);
                                        self.slab.attend_token_span(0, fe, hk, qr, scale, &mut w_acc);
                                        let local_h = hq - h_start;
                                        my_lse[local_h] =
                                            w_acc.finish(v_signs, &mut my_out[local_h * vd..(local_h + 1) * vd]);
                                    }
                                });
                            }
                        });
                    } else {
                        for hk in 0..hk_cnt {
                            let k_signs = &self.slab.k_wht_signs[hk];
                            let v_signs = &self.slab.v_wht_signs[hk];
                            for g in 0..g_cnt {
                                let hq = hk * g_cnt + g;
                                let qr = &q_row[hq * kd..(hq + 1) * kd];
                                acc.begin_query(qr, k_signs, self.slab.has_wht4_chunks);
                                self.slab.attend_token_span(0, fe, hk, qr, scale, &mut acc);
                                lse_q[hq] = acc.finish(v_signs, &mut out_q[hq * vd..(hq + 1) * vd]);
                            }
                        }
                    }
                }
                b0 = b1;
                continue;
            }

            let step = if g_fine > 0 && (b1 - b0) > g_fine && fe_b0 > exact_budget_tokens {
                g_fine
            } else {
                b1 - b0
            };

            let mut base_beams: Vec<Vec<usize>> = vec![Vec::new(); hk_cnt];
            let mut base_routed: Vec<Vec<(usize, f32)>> = vec![Vec::new(); hk_cnt];
            let mut base_horizon_pages = 0usize;
            let mut have_base = false;

            let mut sq0 = b0;
            while sq0 < b1 {
                let sq1 = (sq0 + step).min(b1);
                let fe_rep = far_end_of(sq0);

                if fe_rep <= exact_budget_tokens {
                    for qi in sq0..sq1 {
                        let local_i = qi - q_idx_start;
                        let fe = far_end_of(qi);
                        let out_q = &mut out_slice[local_i * out_stride..(local_i + 1) * out_stride];
                        let lse_q = &mut lse_slice[local_i * hq_cnt..(local_i + 1) * hq_cnt];
                        if fe == 0 {
                            out_q.fill(0.0);
                            lse_q.fill(f32::NEG_INFINITY);
                            continue;
                        }
                        let q_row = &q_all_f32[qi * q_stride..(qi + 1) * q_stride];
                        if fe <= exact_budget_tokens {
                            for hk in 0..hk_cnt {
                                let k_signs = &self.slab.k_wht_signs[hk];
                                let v_signs = &self.slab.v_wht_signs[hk];
                                for g in 0..g_cnt {
                                    let hq = hk * g_cnt + g;
                                    let qr = &q_row[hq * kd..(hq + 1) * kd];
                                    acc.begin_query(qr, k_signs, self.slab.has_wht4_chunks);
                                    self.slab.attend_token_span(0, fe, hk, qr, scale, &mut acc);
                                    lse_q[hq] = acc.finish(v_signs, &mut out_q[hq * vd..(hq + 1) * vd]);
                                }
                            }
                        } else {
                            self.attend_single_sparse_query(
                                cfg,
                                indexer,
                                q_row,
                                fe,
                                scale,
                                &mut acc,
                                &mut out_bg,
                                &mut sel_cluster_counts,
                                out_q,
                                lse_q,
                                &mut stats,
                            );
                        }
                    }
                    sq0 = sq1;
                    continue;
                }

                let q_rep = &q_all_f32[sq0 * q_stride..(sq0 + 1) * q_stride];
                let rep_full_pages = fe_rep / ps;
                let mut cur_routed: Vec<Vec<(usize, f32)>> = vec![Vec::new(); hk_cnt];
                let mut reuse_base = false;

                if !have_base {
                    stats.queries_routed += 1;
                    for hk in 0..hk_cnt {
                        if self.committed_pages >= cfg.bootstrap_pages {
                            self.route_beam_clusters_for_head(cfg, indexer, hk, q_rep, &mut base_beams[hk]);
                        }
                        stats.pages_scored += self.route_leaf_pages_for_head(
                            cfg,
                            indexer,
                            hk,
                            q_rep,
                            rep_full_pages,
                            if self.committed_pages >= cfg.bootstrap_pages {
                                Some(&base_beams[hk])
                            } else {
                                None
                            },
                            cfg.top_k_pages,
                            &mut base_routed[hk],
                        );
                    }
                    base_horizon_pages = rep_full_pages;
                    have_base = true;
                    reuse_base = true;
                } else if self.committed_pages >= cfg.bootstrap_pages {
                    let mut sub_beams = vec![Vec::new(); hk_cnt];
                    let mut min_overlap = 1.0f32;
                    for hk in 0..hk_cnt {
                        self.route_beam_clusters_for_head(cfg, indexer, hk, q_rep, &mut sub_beams[hk]);
                        let ov = sorted_overlap_ratio(&base_beams[hk], &sub_beams[hk]);
                        if ov < min_overlap {
                            min_overlap = ov;
                        }
                    }
                    if min_overlap >= DEFAULT_ADAPTIVE_OVERLAP_THRESH {
                        reuse_base = true;
                    } else {
                        stats.adaptive_splits += 1;
                        stats.queries_routed += 1;
                        for hk in 0..hk_cnt {
                            stats.pages_scored += self.route_leaf_pages_for_head(
                                cfg,
                                indexer,
                                hk,
                                q_rep,
                                rep_full_pages,
                                Some(&sub_beams[hk]),
                                cfg.top_k_pages,
                                &mut cur_routed[hk],
                            );
                        }
                    }
                } else {
                    stats.queries_routed += 1;
                    for hk in 0..hk_cnt {
                        stats.pages_scored += self.route_leaf_pages_for_head(
                            cfg,
                            indexer,
                            hk,
                            q_rep,
                            rep_full_pages,
                            None,
                            cfg.top_k_pages,
                            &mut cur_routed[hk],
                        );
                    }
                }

                let (routed_ref, routed_horizon_pages) = if reuse_base {
                    (&base_routed, base_horizon_pages)
                } else {
                    (&cur_routed, rep_full_pages)
                };
                let bridge_start = routed_horizon_pages * ps;
                let anchor_tok_end = cfg.anchor_pages.min(routed_horizon_pages) * ps;

                let head_workers = if (q_idx_end - q_idx_start) <= g_coarse && cfg.num_threads > 1 && hq_cnt >= 4 {
                    cfg.num_threads.min(hq_cnt)
                } else {
                    1
                };

                if head_workers > 1 {
                    let mut all_sel_counts: Vec<Vec<u32>> = vec![vec![0u32; cfg.num_clusters]; hk_cnt];
                    for hk in 0..hk_cnt {
                        self.count_selected_per_cluster(
                            hk,
                            cfg.anchor_pages.min(routed_horizon_pages),
                            &routed_ref[hk],
                            &mut all_sel_counts[hk],
                        );
                    }
                    let all_sel_ref = &all_sel_counts;
                    for qi in sq0..sq1 {
                        let local_i = qi - q_idx_start;
                        let fe_i = far_end_of(qi);
                        let q_row = &q_all_f32[qi * q_stride..(qi + 1) * q_stride];
                        let out_q = &mut out_slice[local_i * out_stride..(local_i + 1) * out_stride];
                        let lse_q = &mut lse_slice[local_i * hq_cnt..(local_i + 1) * hq_cnt];
                        let heads_per_worker = (hq_cnt + head_workers - 1) / head_workers;

                        std::thread::scope(|scope| {
                            let mut rem_out = out_q;
                            let mut rem_lse = lse_q;
                            let mut h0 = 0usize;
                            while h0 < hq_cnt {
                                let take = heads_per_worker.min(hq_cnt - h0);
                                let (my_out, rest_out) = rem_out.split_at_mut(take * vd);
                                let (my_lse, rest_lse) = rem_lse.split_at_mut(take);
                                rem_out = rest_out;
                                rem_lse = rest_lse;
                                let h_start = h0;
                                let h_end = h0 + take;
                                h0 = h_end;

                                scope.spawn(move || {
                                    let mut w_acc = OnlineSoftmaxAcc::new(&self.slab.spec);
                                    let mut w_bg = vec![0.0f32; vd];
                                    for hq in h_start..h_end {
                                        let hk = hq / g_cnt;
                                        let k_signs = &self.slab.k_wht_signs[hk];
                                        let v_signs = &self.slab.v_wht_signs[hk];
                                        let qr = &q_row[hq * kd..(hq + 1) * kd];
                                        w_acc.begin_query(qr, k_signs, self.slab.has_wht4_chunks);
                                        if anchor_tok_end > 0 {
                                            self.slab.attend_token_span(0, anchor_tok_end, hk, qr, scale, &mut w_acc);
                                        }
                                        for &(pid, _) in &routed_ref[hk] {
                                            let t0 = pid * ps;
                                            self.slab.attend_token_span(t0, t0 + ps, hk, qr, scale, &mut w_acc);
                                        }
                                        if fe_i > bridge_start {
                                            self.slab.attend_token_span(bridge_start, fe_i, hk, qr, scale, &mut w_acc);
                                        }
                                        let local_h = hq - h_start;
                                        let dst_out = &mut my_out[local_h * vd..(local_h + 1) * vd];
                                        let mut lse_sel = w_acc.finish(v_signs, dst_out);
                                        let lse_bg = self.compute_barnes_hut_for_qhead(
                                            cfg,
                                            hk,
                                            qr,
                                            scale,
                                            &all_sel_ref[hk],
                                            &mut w_bg,
                                        );
                                        online_lse_merge_in_place(dst_out, &mut lse_sel, &w_bg, lse_bg);
                                        my_lse[local_h] = lse_sel;
                                    }
                                });
                            }
                        });
                    }
                } else {
                    for hk in 0..hk_cnt {
                        self.count_selected_per_cluster(
                            hk,
                            cfg.anchor_pages.min(routed_horizon_pages),
                            &routed_ref[hk],
                            &mut sel_cluster_counts,
                        );
                        let k_signs = &self.slab.k_wht_signs[hk];
                        let v_signs = &self.slab.v_wht_signs[hk];

                        for qi in sq0..sq1 {
                            let local_i = qi - q_idx_start;
                            let fe_i = far_end_of(qi);
                            let q_row = &q_all_f32[qi * q_stride..(qi + 1) * q_stride];
                            let out_q = &mut out_slice[local_i * out_stride..(local_i + 1) * out_stride];
                            let lse_q = &mut lse_slice[local_i * hq_cnt..(local_i + 1) * hq_cnt];

                            for g in 0..g_cnt {
                                let hq = hk * g_cnt + g;
                                let qr = &q_row[hq * kd..(hq + 1) * kd];
                                acc.begin_query(qr, k_signs, self.slab.has_wht4_chunks);

                                if anchor_tok_end > 0 {
                                    self.slab.attend_token_span(0, anchor_tok_end, hk, qr, scale, &mut acc);
                                }
                                for &(pid, _) in &routed_ref[hk] {
                                    let t0 = pid * ps;
                                    self.slab.attend_token_span(t0, t0 + ps, hk, qr, scale, &mut acc);
                                }
                                if fe_i > bridge_start {
                                    self.slab.attend_token_span(bridge_start, fe_i, hk, qr, scale, &mut acc);
                                }

                                let dst_out = &mut out_q[hq * vd..(hq + 1) * vd];
                                let mut lse_sel = acc.finish(v_signs, dst_out);
                                let lse_bg = self.compute_barnes_hut_for_qhead(
                                    cfg,
                                    hk,
                                    qr,
                                    scale,
                                    &sel_cluster_counts,
                                    &mut out_bg,
                                );
                                online_lse_merge_in_place(dst_out, &mut lse_sel, &out_bg, lse_bg);
                                lse_q[hq] = lse_sel;
                            }
                        }
                    }
                }

                sq0 = sq1;
            }
            b0 = b1;
        }

        stats
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_single_sparse_query(
        &self,
        cfg: &ValidatedConfig,
        indexer: &LayerIndexer,
        q_row: &[f32],
        fe: usize,
        scale: f32,
        acc: &mut OnlineSoftmaxAcc,
        out_bg: &mut [f32],
        sel_cluster_counts: &mut [u32],
        out_q: &mut [f32],
        lse_q: &mut [f32],
        stats: &mut CallStatsDelta,
    ) {
        let hk_cnt = self.slab.spec.num_kv_heads;
        let g_cnt = self.slab.spec.group_size;
        let kd = self.slab.spec.k_dim;
        let vd = self.slab.spec.v_dim;
        let ps = cfg.page_size;
        let full_pages = fe / ps;
        let anchor_tok_end = cfg.anchor_pages.min(full_pages) * ps;
        let tail_start = full_pages * ps;
        let mut routed = Vec::new();

        stats.queries_routed += 1;
        for hk in 0..hk_cnt {
            stats.pages_scored += self.route_leaf_pages_for_head(
                cfg,
                indexer,
                hk,
                q_row,
                full_pages,
                None,
                cfg.top_k_pages,
                &mut routed,
            );
            self.count_selected_per_cluster(hk, cfg.anchor_pages.min(full_pages), &routed, sel_cluster_counts);
            let k_signs = &self.slab.k_wht_signs[hk];
            let v_signs = &self.slab.v_wht_signs[hk];

            for g in 0..g_cnt {
                let hq = hk * g_cnt + g;
                let qr = &q_row[hq * kd..(hq + 1) * kd];
                acc.begin_query(qr, k_signs, self.slab.has_wht4_chunks);
                if anchor_tok_end > 0 {
                    self.slab.attend_token_span(0, anchor_tok_end, hk, qr, scale, acc);
                }
                for &(pid, _) in &routed {
                    let t0 = pid * ps;
                    self.slab.attend_token_span(t0, t0 + ps, hk, qr, scale, acc);
                }
                if fe > tail_start {
                    self.slab.attend_token_span(tail_start, fe, hk, qr, scale, acc);
                }
                let dst_out = &mut out_q[hq * vd..(hq + 1) * vd];
                let mut lse_sel = acc.finish(v_signs, dst_out);
                let lse_bg = self.compute_barnes_hut_for_qhead(cfg, hk, qr, scale, sel_cluster_counts, out_bg);
                online_lse_merge_in_place(dst_out, &mut lse_sel, out_bg, lse_bg);
                lse_q[hq] = lse_sel;
            }
        }
    }
}

fn sorted_overlap_ratio(a: &[usize], b: &[usize]) -> f32 {
    let denom = a.len().max(b.len());
    if denom == 0 {
        return 1.0;
    }
    let mut i = 0usize;
    let mut j = 0usize;
    let mut hit = 0usize;
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            hit += 1;
            i += 1;
            j += 1;
        } else if a[i] < b[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    (hit as f32) / (denom as f32)
}
