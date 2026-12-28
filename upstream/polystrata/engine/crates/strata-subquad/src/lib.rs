//! `strata-subquad`: Generalized, hardware-agnostic causal 2-level online semantic subquadratic
//! attention engine with Barnes-Hut `C1v` tail compensation and demand-paged KV slabs.

pub mod config;
pub mod ffi;
pub mod indexer;
pub mod memory;
pub mod simd;
pub mod slab;
pub mod tree;

use crate::config::{
    SubQuadConfig, SubQuadLayerSpec, SubQuadLayerSpecEx, SubQuadStats, ValidatedConfig,
    ValidatedLayerSpec,
};
use crate::indexer::{load_distilled_safetensors, LayerIndexer, UniversalWhtIndexer};
use crate::simd::f16_slice_to_f32;
use crate::tree::{CallStatsDelta, LayerSequenceState};
use std::path::Path;

const EXPORT_MAGIC: &[u8; 8] = b"SQSLAB02";

pub struct SubQuadEngine {
    cfg: ValidatedConfig,
    specs: Vec<ValidatedLayerSpec>,
    indexers: Vec<LayerIndexer>,
    /// `[max_seqs][num_layers]`
    seqs: Vec<Vec<LayerSequenceState>>,
    queries_routed: u64,
    pages_scored: u64,
    adaptive_splits: u64,
}

impl SubQuadEngine {
    pub fn new(raw_cfg: &SubQuadConfig, raw_layers: &[SubQuadLayerSpec]) -> Result<Self, &'static str> {
        let (cfg, specs) = raw_cfg.validate(raw_layers)?;
        Ok(Self::from_validated(cfg, specs))
    }

    pub fn new_ex(raw_cfg: &SubQuadConfig, raw_layers: &[SubQuadLayerSpecEx]) -> Result<Self, &'static str> {
        let (cfg, specs) = raw_cfg.validate_ex(raw_layers)?;
        Ok(Self::from_validated(cfg, specs))
    }

    fn from_validated(cfg: ValidatedConfig, specs: Vec<ValidatedLayerSpec>) -> Self {
        let indexers: Vec<LayerIndexer> = specs
            .iter()
            .enumerate()
            .map(|(l, spec)| LayerIndexer::Universal(UniversalWhtIndexer::new(spec, cfg.d_idx, cfg.seed, l)))
            .collect();

        let mut seqs = Vec::with_capacity(cfg.max_seqs);
        for _ in 0..cfg.max_seqs {
            let layers = specs
                .iter()
                .enumerate()
                .map(|(l, spec)| LayerSequenceState::new(&cfg, spec.clone(), l))
                .collect();
            seqs.push(layers);
        }

        Self {
            cfg,
            specs,
            indexers,
            seqs,
            queries_routed: 0,
            pages_scored: 0,
            adaptive_splits: 0,
        }
    }

    #[inline]
    pub fn layer_spec(&self, layer: usize) -> Option<&ValidatedLayerSpec> {
        self.specs.get(layer)
    }

    #[inline]
    pub fn plan_gpu_tier(&self, free_vram_bytes: u64, total_vram_bytes: u64, max_context_tokens: usize) -> usize {
        crate::memory::plan_gpu_tier_tokens(
            &self.specs,
            self.cfg.max_seqs,
            free_vram_bytes,
            total_vram_bytes,
            max_context_tokens,
        )
    }

    #[inline]
    pub fn plan_lookup(&self, far_tokens: usize) -> (usize, usize, usize) {
        crate::memory::plan_sublinear_lookup(
            far_tokens,
            self.cfg.page_size,
            self.cfg.anchor_pages,
            self.cfg.top_k_pages,
        )
    }

    #[inline]
    pub fn indexer(&self, layer: usize) -> Option<&LayerIndexer> {
        self.indexers.get(layer)
    }

    pub fn load_distilled_indexer(&mut self, path: &Path) -> Result<(), i32> {
        let loaded = load_distilled_safetensors(path, &self.specs, self.cfg.d_idx)?;
        for (l, maybe_dist) in loaded.into_iter().enumerate() {
            if let Some(dist) = maybe_dist {
                self.indexers[l] = LayerIndexer::Distilled(dist);
                for seq in &mut self.seqs {
                    let st = &mut seq[l];
                    if st.sealed_pages > 0 {
                        st.sealed_pages = 0;
                        st.committed_pages = 0;
                        st.bootstrapped = false;
                        st.seal_completed_pages(&self.cfg, &self.indexers[l]);
                    }
                }
            }
        }
        Ok(())
    }

    pub fn append_kv_f32(
        &mut self,
        seq_id: usize,
        layer: usize,
        pos: usize,
        n_tokens: usize,
        k_f32: &[f32],
        v_f32: &[f32],
    ) -> Result<(), i32> {
        if seq_id >= self.cfg.max_seqs || layer >= self.cfg.num_layers {
            return Err(-1);
        }
        let spec = &self.specs[layer];
        let k_row = spec.num_kv_heads * spec.k_dim;
        let v_row = spec.num_kv_heads * spec.v_dim;
        if k_f32.len() != n_tokens * k_row || v_f32.len() != n_tokens * v_row {
            return Err(-1);
        }

        let st = &mut self.seqs[seq_id][layer];
        if pos > st.slab.len {
            return Err(-1);
        }
        if pos < st.slab.len {
            st.truncate(&self.cfg, pos);
        }
        if n_tokens == 0 {
            return Ok(());
        }

        let mut scratch = vec![0.0f32; st.slab.scratch_len()];
        for t in 0..n_tokens {
            st.slab.append_row_f32(
                pos + t,
                &k_f32[t * k_row..(t + 1) * k_row],
                &v_f32[t * v_row..(t + 1) * v_row],
                &mut scratch,
                self.cfg.min_free_ram_bytes,
            )?;
        }
        st.seal_completed_pages(&self.cfg, &self.indexers[layer]);
        Ok(())
    }

    pub fn append_kv_f16(
        &mut self,
        seq_id: usize,
        layer: usize,
        pos: usize,
        n_tokens: usize,
        k_f16: &[u16],
        v_f16: &[u16],
    ) -> Result<(), i32> {
        if seq_id >= self.cfg.max_seqs || layer >= self.cfg.num_layers {
            return Err(-1);
        }
        let spec = &self.specs[layer];
        let k_row = spec.num_kv_heads * spec.k_dim;
        let v_row = spec.num_kv_heads * spec.v_dim;
        if k_f16.len() != n_tokens * k_row || v_f16.len() != n_tokens * v_row {
            return Err(-1);
        }

        let st = &mut self.seqs[seq_id][layer];
        if pos > st.slab.len {
            return Err(-1);
        }
        if pos < st.slab.len {
            st.truncate(&self.cfg, pos);
        }
        if n_tokens == 0 {
            return Ok(());
        }

        let mut k_row_f32 = vec![0.0f32; k_row];
        let mut v_row_f32 = vec![0.0f32; v_row];
        let mut scratch = vec![0.0f32; st.slab.scratch_len()];
        for t in 0..n_tokens {
            f16_slice_to_f32(&k_f16[t * k_row..(t + 1) * k_row], &mut k_row_f32);
            f16_slice_to_f32(&v_f16[t * v_row..(t + 1) * v_row], &mut v_row_f32);
            st.slab.append_row_f32(
                pos + t,
                &k_row_f32,
                &v_row_f32,
                &mut scratch,
                self.cfg.min_free_ram_bytes,
            )?;
        }
        st.seal_completed_pages(&self.cfg, &self.indexers[layer]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attend_far_f32(
        &mut self,
        seq_id: usize,
        layer: usize,
        q_pos_start: i32,
        n_queries: usize,
        local_window: i32,
        scale: f32,
        q_f32: &[f32],
        out_far_f32: &mut [f32],
        lse_far_f32: &mut [f32],
    ) -> Result<(), i32> {
        if seq_id >= self.cfg.max_seqs || layer >= self.cfg.num_layers {
            return Err(-1);
        }
        if n_queries == 0 {
            return Ok(());
        }
        let spec = &self.specs[layer];
        let hq = spec.num_q_heads;
        let out_stride = hq * spec.v_dim;
        if q_f32.len() != n_queries * hq * spec.k_dim
            || out_far_f32.len() != n_queries * out_stride
            || lse_far_f32.len() != n_queries * hq
        {
            return Err(-1);
        }

        let cfg = &self.cfg;
        let indexer = &self.indexers[layer];
        let st = &mut self.seqs[seq_id][layer];

        let ps = cfg.page_size;
        let bp = cfg.bootstrap_pages;
        let blk = cfg.commit_block_pages;
        let g_coarse = cfg.prefill_granularity.max(1);
        let loc_win = local_window.max(0) as i64;
        let stored_len = st.slab.len;

        // Compute causal commit target (aligned to `commit_block_pages`) for coarse block starting at `b0`.
        let epoch_for_block = |b0: usize| -> usize {
            let qp = (q_pos_start as i64) + (b0 as i64);
            let fe = (qp + 1 - loc_win).max(0) as usize;
            let full_pages = fe.min(stored_len) / ps;
            if full_pages < bp {
                0
            } else {
                bp + ((full_pages - bp) / blk) * blk
            }
        };

        // Partition `[0, n_queries)` into coarse-block-aligned spans sharing identical causal `epoch`.
        // Inside each span, `&*st` is 100% immutable and safe to parallelize across OS threads
        // with BIT-IDENTICAL output to single-threaded execution!
        let mut span_start = 0usize;
        while span_start < n_queries {
            let epoch = epoch_for_block(span_start);
            let mut span_end = (span_start + g_coarse).min(n_queries);
            while span_end < n_queries && epoch_for_block(span_end) == epoch {
                span_end = (span_end + g_coarse).min(n_queries);
            }

            st.sync_commits_to(cfg, epoch);

            let span_queries = span_end - span_start;
            let n_blocks = (span_queries + g_coarse - 1) / g_coarse;
            let eff_workers = cfg.num_threads.min(n_blocks).max(1);

            let delta = if eff_workers <= 1 || span_queries <= g_coarse {
                st.attend_epoch_slice(
                    cfg,
                    indexer,
                    q_pos_start,
                    span_start,
                    span_end,
                    local_window,
                    scale,
                    q_f32,
                    &mut out_far_f32[span_start * out_stride..span_end * out_stride],
                    &mut lse_far_f32[span_start * hq..span_end * hq],
                )
            } else {
                let st_ref: &LayerSequenceState = &*st;
                let blocks_per_worker = (n_blocks + eff_workers - 1) / eff_workers;
                let chunk_q = blocks_per_worker * g_coarse;

                let out_span = &mut out_far_f32[span_start * out_stride..span_end * out_stride];
                let lse_span = &mut lse_far_f32[span_start * hq..span_end * hq];

                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(eff_workers);
                    let mut rem_out = out_span;
                    let mut rem_lse = lse_span;
                    let mut cur = span_start;

                    while cur < span_end {
                        let take = chunk_q.min(span_end - cur);
                        let (my_out, rest_out) = rem_out.split_at_mut(take * out_stride);
                        let (my_lse, rest_lse) = rem_lse.split_at_mut(take * hq);
                        rem_out = rest_out;
                        rem_lse = rest_lse;
                        let q0 = cur;
                        let q1 = cur + take;
                        cur = q1;

                        handles.push(scope.spawn(move || {
                            st_ref.attend_epoch_slice(
                                cfg,
                                indexer,
                                q_pos_start,
                                q0,
                                q1,
                                local_window,
                                scale,
                                q_f32,
                                my_out,
                                my_lse,
                            )
                        }));
                    }

                    let mut sum = CallStatsDelta::default();
                    for h in handles {
                        if let Ok(d) = h.join() {
                            sum.queries_routed += d.queries_routed;
                            sum.pages_scored += d.pages_scored;
                            sum.adaptive_splits += d.adaptive_splits;
                        }
                    }
                    sum
                })
            };

            self.queries_routed += delta.queries_routed;
            self.pages_scored += delta.pages_scored;
            self.adaptive_splits += delta.adaptive_splits;
            span_start = span_end;
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn route_pages_f32(
        &mut self,
        seq_id: usize,
        layer: usize,
        _q_pos: i32,
        far_end: i32,
        scale: f32,
        q_f32: &[f32],
        out_pages: &mut [i32],
        bg_out: Option<(&mut [f32], &mut [f32])>,
    ) -> Result<usize, i32> {
        if seq_id >= self.cfg.max_seqs || layer >= self.cfg.num_layers {
            return Err(-1);
        }
        let spec = &self.specs[layer];
        if q_f32.len() != spec.num_q_heads * spec.k_dim {
            return Err(-1);
        }

        let cfg = &self.cfg;
        let indexer = &self.indexers[layer];
        let st = &mut self.seqs[seq_id][layer];
        let eff_fe = if far_end <= 0 {
            0
        } else {
            (far_end as usize).min(st.slab.len)
        };

        if eff_fe == 0 || out_pages.is_empty() {
            if let Some((obg, lbg)) = bg_out {
                obg.fill(0.0);
                lbg.fill(f32::NEG_INFINITY);
            }
            return Ok(0);
        }

        let ps = cfg.page_size;
        let full_pages = eff_fe / ps;
        let has_partial = (eff_fe % ps) != 0;
        st.sync_commits_to(cfg, full_pages);

        let max_cap = out_pages.len();
        let total_needed_pages = full_pages + usize::from(has_partial);

        let mut chosen: Vec<i32> = Vec::with_capacity(max_cap.min(total_needed_pages));
        if total_needed_pages <= max_cap {
            for p in 0..total_needed_pages {
                chosen.push(p as i32);
            }
        } else {
            let mut mandatory: Vec<usize> = Vec::new();
            let anchor_end = cfg.anchor_pages.min(full_pages);
            for p in 0..anchor_end {
                if mandatory.len() < max_cap {
                    mandatory.push(p);
                }
            }
            if has_partial && mandatory.len() < max_cap {
                mandatory.push(full_pages);
            }

            let rem_budget = max_cap.saturating_sub(mandatory.len());
            if rem_budget > 0 && full_pages > anchor_end {
                self.queries_routed += 1;
                let hk_cnt = spec.num_kv_heads;
                let mut per_head = Vec::new();
                let mut merged_scores: std::collections::HashMap<usize, f32> = std::collections::HashMap::new();
                for hk in 0..hk_cnt {
                    self.pages_scored += st.route_leaf_pages_for_head(
                        cfg,
                        indexer,
                        hk,
                        q_f32,
                        full_pages,
                        None,
                        cfg.top_k_pages.max(rem_budget),
                        &mut per_head,
                    );
                    for &(pid, sc) in &per_head {
                        merged_scores
                            .entry(pid)
                            .and_modify(|cur| {
                                if sc > *cur {
                                    *cur = sc;
                                }
                            })
                            .or_insert(sc);
                    }
                }
                let mut ranked: Vec<(usize, f32)> = merged_scores.into_iter().collect();
                ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                for &(pid, _) in ranked.iter().take(rem_budget) {
                    mandatory.push(pid);
                }
            }
            mandatory.sort_unstable();
            mandatory.dedup();
            for p in mandatory {
                chosen.push(p as i32);
            }
        }

        let n_written = chosen.len();
        out_pages[..n_written].copy_from_slice(&chosen);

        if let Some((out_bg_all, lse_bg_all)) = bg_out {
            if out_bg_all.len() != spec.num_q_heads * spec.v_dim || lse_bg_all.len() != spec.num_q_heads {
                return Err(-1);
            }
            let mut sel_counts = vec![0u32; cfg.num_clusters];
            let g_cnt = spec.group_size;
            let kd = spec.k_dim;
            let vd = spec.v_dim;
            for hk in 0..spec.num_kv_heads {
                st.count_explicit_pages_per_cluster(hk, &out_pages[..n_written], &mut sel_counts);
                for g in 0..g_cnt {
                    let hq = hk * g_cnt + g;
                    let qr = &q_f32[hq * kd..(hq + 1) * kd];
                    lse_bg_all[hq] = st.compute_barnes_hut_for_qhead(
                        cfg,
                        hk,
                        qr,
                        scale,
                        &sel_counts,
                        &mut out_bg_all[hq * vd..(hq + 1) * vd],
                    );
                }
            }
        }

        Ok(n_written)
    }

    pub fn seq_len(&self, seq_id: usize, layer: usize) -> Result<usize, i32> {
        if seq_id >= self.cfg.max_seqs || layer >= self.cfg.num_layers {
            return Err(-1);
        }
        Ok(self.seqs[seq_id][layer].slab.len)
    }

    pub fn truncate(&mut self, seq_id: usize, new_len: usize) -> Result<(), i32> {
        if seq_id >= self.cfg.max_seqs {
            return Err(-1);
        }
        for st in &mut self.seqs[seq_id] {
            st.truncate(&self.cfg, new_len);
        }
        Ok(())
    }

    pub fn reset(&mut self, seq_id: usize) -> Result<(), i32> {
        if seq_id >= self.cfg.max_seqs {
            return Err(-1);
        }
        for st in &mut self.seqs[seq_id] {
            st.reset();
        }
        Ok(())
    }

    pub fn copy_seq(&mut self, src_seq: usize, dst_seq: usize, max_len: Option<usize>) -> Result<(), i32> {
        if src_seq >= self.cfg.max_seqs || dst_seq >= self.cfg.max_seqs {
            return Err(-1);
        }
        if src_seq == dst_seq {
            if let Some(cap) = max_len {
                return self.truncate(src_seq, cap);
            }
            return Ok(());
        }
        let (first, second) = if src_seq < dst_seq {
            let (a, b) = self.seqs.split_at_mut(dst_seq);
            (&a[src_seq], &mut b[0])
        } else {
            let (a, b) = self.seqs.split_at_mut(src_seq);
            (&b[0], &mut a[dst_seq])
        };
        for l in 0..self.cfg.num_layers {
            let cap = max_len.unwrap_or(first[l].slab.len);
            first[l].clone_prefix(&self.cfg, cap, &mut second[l])?;
        }
        Ok(())
    }

    /// Header: `[8B magic "SQSLAB02" | u32 num_layers | u32 row_start | u32 row_end | u32 reserved]` = 24 bytes.
    pub fn export_rows_size(&self, seq_id: usize, row_start: usize, row_end: usize) -> Result<usize, i32> {
        if seq_id >= self.cfg.max_seqs || row_start > row_end {
            return Err(-1);
        }
        let mut total = 24usize;
        for st in &self.seqs[seq_id] {
            let lb = st.slab.exported_bytes(row_start, row_end)?;
            total = total.checked_add(lb).ok_or(-1)?;
        }
        Ok(total)
    }

    pub fn export_rows(&self, seq_id: usize, row_start: usize, row_end: usize, dst: &mut [u8]) -> Result<usize, i32> {
        let needed = self.export_rows_size(seq_id, row_start, row_end)?;
        if dst.len() < needed {
            return Err(-1);
        }
        let mut buf = Vec::with_capacity(needed);
        buf.extend_from_slice(EXPORT_MAGIC);
        buf.extend_from_slice(&(self.cfg.num_layers as u32).to_le_bytes());
        buf.extend_from_slice(&(row_start as u32).to_le_bytes());
        buf.extend_from_slice(&(row_end as u32).to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());

        for st in &self.seqs[seq_id] {
            st.slab.export_rows_into(row_start, row_end, &mut buf)?;
        }
        debug_assert_eq!(buf.len(), needed);
        dst[..needed].copy_from_slice(&buf);
        Ok(needed)
    }

    pub fn import_rows(&mut self, seq_id: usize, row_start: usize, row_end: usize, buf: &[u8]) -> Result<(), i32> {
        if seq_id >= self.cfg.max_seqs || row_start > row_end || buf.len() < 24 {
            return Err(-1);
        }
        if &buf[0..8] != EXPORT_MAGIC {
            return Err(-3);
        }
        let n_layers = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
        let hdr_start = u32::from_le_bytes(buf[12..16].try_into().unwrap()) as usize;
        let hdr_end = u32::from_le_bytes(buf[16..20].try_into().unwrap()) as usize;
        if n_layers != self.cfg.num_layers || (hdr_end - hdr_start) != (row_end - row_start) {
            return Err(-3);
        }

        for st in &self.seqs[seq_id] {
            if row_start > st.slab.len {
                return Err(-1);
            }
        }

        let mut cursor = 24usize;
        for l in 0..self.cfg.num_layers {
            let st = &mut self.seqs[seq_id][l];
            if row_start < st.slab.len {
                st.truncate(&self.cfg, row_start);
            }
            let spec = &self.specs[l];
            let mut k_nhd = vec![0.0f32; spec.num_kv_heads * spec.k_dim];
            let mut v_nhd = vec![0.0f32; spec.num_kv_heads * spec.v_dim];
            let sc_len = st.slab.scratch_len();
            let mut scratch_a = vec![0.0f32; sc_len];
            let mut scratch_b = vec![0.0f32; sc_len];

            for pos in row_start..row_end {
                st.slab.import_row_raw(
                    pos,
                    buf,
                    &mut cursor,
                    &mut k_nhd,
                    &mut v_nhd,
                    &mut scratch_a,
                    &mut scratch_b,
                    self.cfg.min_free_ram_bytes,
                )?;
            }
            st.seal_completed_pages(&self.cfg, &self.indexers[l]);
        }
        if cursor != buf.len() {
            return Err(-3);
        }
        Ok(())
    }

    pub fn stats(&self) -> SubQuadStats {
        let mut host_slab_bytes = 0u64;
        let mut total_pages_stored = 0u64;
        let mut bootstrapped_layers = 0u32;
        let mut host_quant_used = self.cfg.host_quant.to_u32();

        for seq in &self.seqs {
            for st in seq {
                host_slab_bytes += st.total_heap_bytes();
                total_pages_stored += st.sealed_pages as u64;
                if st.bootstrapped {
                    bootstrapped_layers += 1;
                }
                if st.slab.len > 0 {
                    host_quant_used = st.slab.last_quant_used.to_u32();
                }
            }
        }

        SubQuadStats {
            host_slab_bytes,
            total_pages_stored,
            queries_routed: self.queries_routed,
            pages_scored: self.pages_scored,
            adaptive_splits: self.adaptive_splits,
            bootstrapped_layers,
            host_quant_used,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{
        STRATA_SUBQUAD_BH_C1V, STRATA_SUBQUAD_BH_OFF, STRATA_SUBQUAD_QUANT_AUTO,
        STRATA_SUBQUAD_QUANT_FP16, STRATA_SUBQUAD_QUANT_INT8, STRATA_SUBQUAD_QUANT_WHT_INT4,
    };
    use crate::ffi::*;
    use crate::simd::{apply_softcap, dot_f32, f32_to_f16};

    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn next_f32(&mut self) -> f32 {
            let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
            u * 2.0 - 1.0
        }
    }

    fn exact_dense_far_ref(
        k_all: &[f32],
        v_all: &[f32],
        q: &[f32],
        far_end: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        k_dim: usize,
        v_dim: usize,
        scale: f32,
        softcap: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut out = vec![0.0f32; num_q_heads * v_dim];
        let mut lse = vec![f32::NEG_INFINITY; num_q_heads];
        if far_end == 0 {
            return (out, lse);
        }
        let g = num_q_heads / num_kv_heads;
        for hq in 0..num_q_heads {
            let hk = hq / g;
            let qr = &q[hq * k_dim..(hq + 1) * k_dim];
            let mut mx = f32::NEG_INFINITY;
            let mut scores = Vec::with_capacity(far_end);
            for t in 0..far_end {
                let kt = &k_all[(t * num_kv_heads + hk) * k_dim..(t * num_kv_heads + hk + 1) * k_dim];
                let s = apply_softcap(dot_f32(qr, kt) * scale, softcap);
                if s > mx {
                    mx = s;
                }
                scores.push(s);
            }
            let mut sum_e = 0.0f32;
            for &s in &scores {
                let w = (s - mx).exp();
                sum_e += w;
            }
            lse[hq] = mx + sum_e.ln();
            for (t, &s) in scores.iter().enumerate() {
                let w = (s - mx).exp() / sum_e;
                let vt = &v_all[(t * num_kv_heads + hk) * v_dim..(t * num_kv_heads + hk + 1) * v_dim];
                for j in 0..v_dim {
                    out[hq * v_dim + j] += w * vt[j];
                }
            }
        }
        (out, lse)
    }

    #[test]
    fn test_far_end_zero_and_short_context_exact_parity() {
        let mut cfg = SubQuadConfig::default();
        cfg.num_layers = 1;
        cfg.host_quant = STRATA_SUBQUAD_QUANT_FP16;
        cfg.page_size = 16;
        cfg.anchor_pages = 4;
        cfg.top_k_pages = 8; // exact budget = 192 tokens
        let spec = SubQuadLayerSpec {
            num_q_heads: 6,
            num_kv_heads: 2,
            head_dim: 64,
            logit_softcap: 0.0,
        };

        let mut rng = Rng(12345);
        let n_tok = 160usize;
        let k_f16: Vec<u16> = (0..n_tok * 2 * 64).map(|_| f32_to_f16(rng.next_f32())).collect();
        let v_f16: Vec<u16> = (0..n_tok * 2 * 64).map(|_| f32_to_f16(rng.next_f32())).collect();
        let mut k_f32 = vec![0.0f32; k_f16.len()];
        let mut v_f32 = vec![0.0f32; v_f16.len()];
        f16_slice_to_f32(&k_f16, &mut k_f32);
        f16_slice_to_f32(&v_f16, &mut v_f32);

        unsafe {
            let eng = strata_subquad_create(&cfg, &spec);
            assert!(!eng.is_null());
            assert_eq!(
                strata_subquad_append_kv_f16(eng, 0, 0, 0, n_tok as i32, k_f16.as_ptr(), v_f16.as_ptr()),
                0
            );
            assert_eq!(strata_subquad_seq_len(eng, 0, 0), n_tok as i32);

            let q: Vec<f32> = (0..4 * 6 * 64).map(|_| rng.next_f32()).collect();
            let mut out = vec![99.0f32; 4 * 6 * 64];
            let mut lse = vec![99.0f32; 4 * 6];
            let local_win = 32;
            let scale = 1.0 / (64.0f32).sqrt();

            // Queries at q_pos_start = 30..34 with local_window = 32:
            // i=0 (pos 30): far_end = 0 -> out=0, lse=-inf
            // i=1 (pos 31): far_end = 0 -> out=0, lse=-inf
            // i=2 (pos 32): far_end = 1 -> exact match on token 0
            // i=3 (pos 33): far_end = 2 -> exact match on tokens 0..2
            assert_eq!(
                strata_subquad_attend_far_f32(
                    eng,
                    0,
                    0,
                    30,
                    4,
                    local_win,
                    scale,
                    q.as_ptr(),
                    out.as_mut_ptr(),
                    lse.as_mut_ptr()
                ),
                0
            );

            for h in 0..6 {
                assert!(lse[h].is_infinite() && lse[h].is_sign_negative());
                assert!(lse[6 + h].is_infinite() && lse[6 + h].is_sign_negative());
                assert!(out[..12 * 64].iter().all(|&x| x == 0.0));
            }
            for qi in 2..4 {
                let fe = 30 + qi + 1 - (local_win as usize);
                let (ref_o, ref_l) = exact_dense_far_ref(
                    &k_f32,
                    &v_f32,
                    &q[qi * 6 * 64..(qi + 1) * 6 * 64],
                    fe,
                    6,
                    2,
                    64,
                    64,
                    scale,
                    0.0,
                );
                for h in 0..6 {
                    assert!((lse[qi * 6 + h] - ref_l[h]).abs() < 1e-5);
                }
                for j in 0..6 * 64 {
                    assert!((out[qi * 6 * 64 + j] - ref_o[j]).abs() < 1e-5);
                }
            }

            // Full 160-token exact continuity check
            let q_tail: Vec<f32> = (0..6 * 64).map(|_| rng.next_f32()).collect();
            let mut out_tail = vec![0.0f32; 6 * 64];
            let mut lse_tail = vec![0.0f32; 6];
            assert_eq!(
                strata_subquad_attend_far_f32(
                    eng,
                    0,
                    0,
                    191,
                    1,
                    32,
                    scale,
                    q_tail.as_ptr(),
                    out_tail.as_mut_ptr(),
                    lse_tail.as_mut_ptr()
                ),
                0
            );
            let (ref_o, ref_l) = exact_dense_far_ref(&k_f32, &v_f32, &q_tail, 160, 6, 2, 64, 64, scale, 0.0);
            for h in 0..6 {
                assert!((lse_tail[h] - ref_l[h]).abs() < 1e-4);
            }
            for j in 0..6 * 64 {
                assert!((out_tail[j] - ref_o[j]).abs() < 1e-4);
            }

            strata_subquad_destroy(eng);
        }
    }

    #[test]
    fn test_zero_future_leakage_adaptive_prefill_and_speculative_rollback() {
        let mut cfg = SubQuadConfig::default();
        cfg.num_layers = 1;
        cfg.page_size = 8;
        cfg.d_idx = 32;
        cfg.num_clusters = 16;
        cfg.bootstrap_pages = 32; // 256 tokens
        cfg.commit_block_pages = 16; // 128 tokens
        cfg.beam_clusters = 6;
        cfg.anchor_pages = 2;
        cfg.top_k_pages = 12;
        cfg.prefill_granularity = 32;
        cfg.adaptive_split_granularity = 8;
        cfg.barnes_hut_mode = STRATA_SUBQUAD_BH_C1V;
        cfg.host_quant = STRATA_SUBQUAD_QUANT_WHT_INT4;
        cfg.num_threads = 4;

        let spec = SubQuadLayerSpec {
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            logit_softcap: 30.0,
        };

        let mut rng = Rng(0xCAFE_BABE);
        let total = 768usize;
        let k_base: Vec<f32> = (0..total * 2 * 64).map(|_| rng.next_f32()).collect();
        let v_base: Vec<f32> = (0..total * 2 * 64).map(|_| rng.next_f32()).collect();
        let q_base: Vec<f32> = (0..total * 4 * 64).map(|_| rng.next_f32()).collect();

        let cut = 540usize; // Crosses bootstrap (256) + multiple 128-token commit blocks + mid-coarse-block!
        let mut k_mut = k_base.clone();
        let mut v_mut = v_base.clone();
        let mut q_mut = q_base.clone();
        for x in &mut k_mut[cut * 2 * 64..] {
            *x = rng.next_f32() * 5.0;
        }
        for x in &mut v_mut[cut * 2 * 64..] {
            *x = rng.next_f32() * 5.0;
        }
        for x in &mut q_mut[cut * 4 * 64..] {
            *x = rng.next_f32() * 5.0;
        }

        let mut eng_a = SubQuadEngine::new(&cfg, &[spec]).unwrap();
        let mut eng_b = SubQuadEngine::new(&cfg, &[spec]).unwrap();

        eng_a.append_kv_f32(0, 0, 0, total, &k_base, &v_base).unwrap();
        eng_b.append_kv_f32(0, 0, 0, total, &k_mut, &v_mut).unwrap();

        let scale = 1.0 / 8.0;
        let mut out_a = vec![0.0f32; total * 4 * 64];
        let mut lse_a = vec![0.0f32; total * 4];
        let mut out_b = vec![0.0f32; total * 4 * 64];
        let mut lse_b = vec![0.0f32; total * 4];

        eng_a
            .attend_far_f32(0, 0, 0, total, 16, scale, &q_base, &mut out_a, &mut lse_a)
            .unwrap();
        eng_b
            .attend_far_f32(0, 0, 0, total, 16, scale, &q_mut, &mut out_b, &mut lse_b)
            .unwrap();

        // Exact 0.0 future-key and future-query leakage for all queries strictly before the sub-block containing `cut`!
        let safe_q_cut = (cut / 8) * 8;
        assert_eq!(&lse_a[..safe_q_cut * 4], &lse_b[..safe_q_cut * 4]);
        assert_eq!(&out_a[..safe_q_cut * 4 * 64], &out_b[..safe_q_cut * 4 * 64]);

        // Speculative rollback test: roll `eng_b` back to `cut`, overwrite `[cut..total)` with `k_base`/`v_base`,
        // and verify bit-identical parity with `eng_a` across ALL `total` positions!
        eng_b
            .append_kv_f32(
                0,
                0,
                cut,
                total - cut,
                &k_base[cut * 2 * 64..],
                &v_base[cut * 2 * 64..],
            )
            .unwrap();
        let mut out_rb = vec![0.0f32; total * 4 * 64];
        let mut lse_rb = vec![0.0f32; total * 4];
        eng_b
            .attend_far_f32(0, 0, 0, total, 16, scale, &q_base, &mut out_rb, &mut lse_rb)
            .unwrap();
        assert_eq!(lse_a, lse_rb);
        assert_eq!(out_a, out_rb);
    }

    #[test]
    fn test_barnes_hut_c1v_improves_long_context_accuracy_16k_tokens() {
        // 16,512-token synthetic long sequence with planted needle + background clusters:
        // Verify Barnes-Hut C1v dramatically reduces LSE & output L2 error vs Barnes-Hut Off!
        let n_tokens = 16_512usize;
        let hq = 4usize;
        let hkv = 2usize;
        let dim = 64usize;
        let scale = 1.0 / (dim as f32).sqrt();

        let mut rng = Rng(2026_1228);
        // Generate 32 semantic topic directions so clusters capture meaningful structure
        let topics: Vec<Vec<f32>> = (0..32)
            .map(|_| (0..dim).map(|_| rng.next_f32() * 0.8).collect())
            .collect();

        let mut k_all = vec![0.0f32; n_tokens * hkv * dim];
        let mut v_all = vec![0.0f32; n_tokens * hkv * dim];
        for t in 0..n_tokens {
            let topic = (t / 16) % 32;
            for hk in 0..hkv {
                for d in 0..dim {
                    k_all[(t * hkv + hk) * dim + d] = topics[topic][d] + rng.next_f32() * 0.25;
                    v_all[(t * hkv + hk) * dim + d] = topics[(topic + 7) % 32][d] * 0.6 + rng.next_f32() * 0.15;
                }
            }
        }
        // Plant distinct high-salience needle page at token 4,800..4,816
        let needle_dir: Vec<f32> = (0..dim).map(|i| if i % 2 == 0 { 1.35 } else { -1.35 }).collect();
        let needle_val: Vec<f32> = (0..dim).map(|i| ((i as f32) * 0.1).sin() * 3.0).collect();
        for t in 4800..4816 {
            for hk in 0..hkv {
                k_all[(t * hkv + hk) * dim..(t * hkv + hk + 1) * dim].copy_from_slice(&needle_dir);
                v_all[(t * hkv + hk) * dim..(t * hkv + hk + 1) * dim].copy_from_slice(&needle_val);
            }
        }

        let mut q = vec![0.0f32; hq * dim];
        for h in 0..hq {
            for d in 0..dim {
                // Mix needle query with moderate background alignment so dropped mass rho > 0.3
                q[h * dim + d] = 0.55 * needle_dir[d] + 0.45 * topics[3][d];
            }
        }

        let (dense_out, dense_lse) = exact_dense_far_ref(&k_all, &v_all, &q, 16_000, hq, hkv, dim, dim, scale, 0.0);

        let make_cfg = |bh_mode: i32| {
            let mut c = SubQuadConfig::default();
            c.num_layers = 1;
            c.page_size = 16;
            c.d_idx = 64;
            c.num_clusters = 64;
            c.bootstrap_pages = 128; // 2,048 tokens
            c.commit_block_pages = 64;
            c.beam_clusters = 16;
            c.anchor_pages = 4;
            c.top_k_pages = 32; // Reads only 36 / 1000 pages (3.6% of far KV!)
            c.barnes_hut_mode = bh_mode;
            c.host_quant = STRATA_SUBQUAD_QUANT_INT8;
            c
        };
        let spec = SubQuadLayerSpec {
            num_q_heads: hq as i32,
            num_kv_heads: hkv as i32,
            head_dim: dim as i32,
            logit_softcap: 0.0,
        };

        let mut eng_off = SubQuadEngine::new(&make_cfg(STRATA_SUBQUAD_BH_OFF), &[spec]).unwrap();
        let mut eng_c1v = SubQuadEngine::new(&make_cfg(STRATA_SUBQUAD_BH_C1V), &[spec]).unwrap();
        eng_off.append_kv_f32(0, 0, 0, n_tokens, &k_all, &v_all).unwrap();
        eng_c1v.append_kv_f32(0, 0, 0, n_tokens, &k_all, &v_all).unwrap();

        let mut out_off = vec![0.0f32; hq * dim];
        let mut lse_off = vec![0.0f32; hq];
        let mut out_c1v = vec![0.0f32; hq * dim];
        let mut lse_c1v = vec![0.0f32; hq];

        eng_off
            .attend_far_f32(0, 0, 16_511, 1, 512, scale, &q, &mut out_off, &mut lse_off)
            .unwrap();
        eng_c1v
            .attend_far_f32(0, 0, 16_511, 1, 512, scale, &q, &mut out_c1v, &mut lse_c1v)
            .unwrap();

        let lse_err_off: f32 = (0..hq).map(|h| (lse_off[h] - dense_lse[h]).abs()).sum::<f32>() / (hq as f32);
        let lse_err_c1v: f32 = (0..hq).map(|h| (lse_c1v[h] - dense_lse[h]).abs()).sum::<f32>() / (hq as f32);
        let out_l2_off: f32 = out_off
            .iter()
            .zip(dense_out.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt();
        let out_l2_c1v: f32 = out_c1v
            .iter()
            .zip(dense_out.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt();

        assert!(
            lse_err_c1v < lse_err_off * 0.35,
            "expected C1v LSE error ({lse_err_c1v}) << BH-Off LSE error ({lse_err_off})"
        );
        assert!(
            out_l2_c1v < out_l2_off,
            "expected C1v output L2 error ({out_l2_c1v}) < BH-Off output L2 error ({out_l2_off})"
        );

        let st = eng_c1v.stats();
        assert_eq!(st.bootstrapped_layers, 1);
        assert!(st.host_slab_bytes > 0);
        assert!(st.queries_routed >= 1);
    }

    #[test]
    fn test_asymmetric_non_pow2_dims_export_import_copy_seq_and_route_pages() {
        // Test asymmetric MLA-like dims: k_dim = 96 (non-power-of-two!), v_dim = 65 (odd non-power-of-two!),
        // GQA 3:1 (6 Q heads, 2 KV heads), 2 layers, 2 sequences, WHT-INT4 + AUTO quant!
        let mut cfg = SubQuadConfig::default();
        cfg.num_layers = 2;
        cfg.max_seqs = 2;
        cfg.page_size = 8;
        cfg.d_idx = 48; // non-power-of-two index width!
        cfg.num_clusters = 8;
        cfg.bootstrap_pages = 16;
        cfg.commit_block_pages = 8;
        cfg.beam_clusters = 4;
        cfg.anchor_pages = 2;
        cfg.top_k_pages = 6;
        cfg.host_quant = STRATA_SUBQUAD_QUANT_WHT_INT4;

        let specs = [
            SubQuadLayerSpecEx {
                num_q_heads: 6,
                num_kv_heads: 2,
                k_dim: 96,
                v_dim: 65,
                logit_softcap: 0.0,
            },
            SubQuadLayerSpecEx {
                num_q_heads: 4,
                num_kv_heads: 1,
                k_dim: 80,
                v_dim: 48,
                logit_softcap: 15.0,
            },
        ];

        let mut rng = Rng(998877);
        let n_tok = 260usize;
        let k0: Vec<f32> = (0..n_tok * 2 * 96).map(|_| rng.next_f32()).collect();
        let v0: Vec<f32> = (0..n_tok * 2 * 65).map(|_| rng.next_f32()).collect();
        let k1: Vec<f32> = (0..n_tok * 80).map(|_| rng.next_f32()).collect();
        let v1: Vec<f32> = (0..n_tok * 48).map(|_| rng.next_f32()).collect();

        unsafe {
            let eng = strata_subquad_create_ex(&cfg, specs.as_ptr());
            assert!(!eng.is_null());

            assert_eq!(strata_subquad_append_kv_f32(eng, 0, 0, 0, n_tok as i32, k0.as_ptr(), v0.as_ptr()), 0);
            assert_eq!(strata_subquad_append_kv_f32(eng, 0, 1, 0, n_tok as i32, k1.as_ptr(), v1.as_ptr()), 0);

            // Test route_pages_f32
            let q0: Vec<f32> = (0..6 * 96).map(|_| rng.next_f32()).collect();
            let mut pages = vec![-1i32; 8];
            let mut out_bg = vec![0.0f32; 6 * 65];
            let mut lse_bg = vec![0.0f32; 6];
            let n_routed = strata_subquad_route_pages_f32(
                eng,
                0,
                0,
                259,
                250,
                0.1,
                q0.as_ptr(),
                pages.as_mut_ptr(),
                pages.len() as i32,
                out_bg.as_mut_ptr(),
                lse_bg.as_mut_ptr(),
            );
            assert_eq!(n_routed, 8);
            // Sorted ascending & contains anchor pages 0, 1 + partial page 31 (250 / 8 = 31, 250 % 8 = 2)
            assert_eq!(pages[0], 0);
            assert_eq!(pages[1], 1);
            assert!(pages.contains(&31));
            assert!(pages.windows(2).all(|w| w[0] < w[1]));
            assert!(lse_bg.iter().all(|x| x.is_finite()));

            // Copy seq 0 -> seq 1 (prefix 200) and verify export/import roundtrip
            assert_eq!(strata_subquad_copy_seq(eng, 0, 1, 200), 0);
            assert_eq!(strata_subquad_seq_len(eng, 1, 0), 200);
            assert_eq!(strata_subquad_seq_len(eng, 1, 1), 200);

            let req_bytes = strata_subquad_export_rows(eng, 0, 0, n_tok as i32, core::ptr::null_mut(), 0);
            assert!(req_bytes > 24);
            let mut exported = vec![0u8; req_bytes as usize];
            assert_eq!(
                strata_subquad_export_rows(
                    eng,
                    0,
                    0,
                    n_tok as i32,
                    exported.as_mut_ptr(),
                    exported.len() as u64
                ),
                req_bytes
            );

            assert_eq!(strata_subquad_reset(eng, 1), 0);
            assert_eq!(strata_subquad_seq_len(eng, 1, 0), 0);
            assert_eq!(
                strata_subquad_import_rows(
                    eng,
                    1,
                    0,
                    n_tok as i32,
                    exported.as_ptr(),
                    exported.len() as u64
                ),
                0
            );

            let mut out_s0 = vec![0.0f32; 6 * 65];
            let mut lse_s0 = vec![0.0f32; 6];
            let mut out_s1 = vec![0.0f32; 6 * 65];
            let mut lse_s1 = vec![0.0f32; 6];
            assert_eq!(
                strata_subquad_attend_far_f32(
                    eng,
                    0,
                    0,
                    259,
                    1,
                    16,
                    0.1,
                    q0.as_ptr(),
                    out_s0.as_mut_ptr(),
                    lse_s0.as_mut_ptr()
                ),
                0
            );
            assert_eq!(
                strata_subquad_attend_far_f32(
                    eng,
                    1,
                    0,
                    259,
                    1,
                    16,
                    0.1,
                    q0.as_ptr(),
                    out_s1.as_mut_ptr(),
                    lse_s1.as_mut_ptr()
                ),
                0
            );
            assert_eq!(lse_s0, lse_s1);
            assert_eq!(out_s0, out_s1);

            strata_subquad_destroy(eng);
        }

        // Also verify AUTO quantization selection creates and runs cleanly
        cfg.host_quant = STRATA_SUBQUAD_QUANT_AUTO;
        let eng_auto = SubQuadEngine::new_ex(&cfg, &specs).unwrap();
        assert!(eng_auto.stats().host_quant_used <= 2);
    }

    #[test]
    fn test_distilled_visit_indexer_safetensors_f32_bf16_and_hybrid_layers() {
        use std::ffi::CString;

        let mut cfg = SubQuadConfig::default();
        unsafe {
            strata_subquad_default_config(&mut cfg);
        }
        cfg.num_layers = 2; // Hybrid model: layer 0 = Universal fallback, layer 1 = Distilled SafeTensors!
        cfg.page_size = 8;
        cfg.d_idx = 16;
        cfg.num_clusters = 8;
        cfg.bootstrap_pages = 8;
        cfg.commit_block_pages = 4;
        cfg.beam_clusters = 4;
        cfg.anchor_pages = 1;
        cfg.top_k_pages = 3;
        cfg.host_quant = STRATA_SUBQUAD_QUANT_INT8;

        let specs = [
            SubQuadLayerSpec {
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 32,
                logit_softcap: 0.0,
            },
            SubQuadLayerSpec {
                num_q_heads: 4,
                num_kv_heads: 2,
                head_dim: 32,
                logit_softcap: 0.0,
            },
        ];

        // Construct a valid SafeTensors binary for `layers.1.*` mixing F32, BF16, and F16 tensors
        let mut data = Vec::<u8>::new();
        let mut entries = Vec::<String>::new();
        let mut push_tensor = |name: &str, dtype: &str, shape: &[usize], vals: &[f32]| {
            let start = data.len();
            match dtype {
                "F32" => {
                    for &v in vals {
                        data.extend_from_slice(&v.to_le_bytes());
                    }
                }
                "BF16" => {
                    for &v in vals {
                        let b = (v.to_bits() >> 16) as u16;
                        data.extend_from_slice(&b.to_le_bytes());
                    }
                }
                "F16" => {
                    for &v in vals {
                        data.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                    }
                }
                _ => unreachable!(),
            }
            let end = data.len();
            let sh: Vec<String> = shape.iter().map(|s| s.to_string()).collect();
            entries.push(format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{start},{end}]}}",
                sh.join(",")
            ));
        };

        let mut rng = Rng(777);
        let h_kv = 2usize;
        let g = 2usize;
        let kd = 32usize;
        let d_idx = 16usize;
        let s_proto = 2usize;

        let mk = |n: usize, r: &mut Rng| -> Vec<f32> { (0..n).map(|_| r.next_f32() * 0.25).collect() };
        push_tensor("layers.1.k_proj_weight", "BF16", &[h_kv, kd, d_idx], &mk(h_kv * kd * d_idx, &mut rng));
        push_tensor("layers.1.k_proj_bias", "F16", &[h_kv, d_idx], &mk(h_kv * d_idx, &mut rng));
        push_tensor("layers.1.k_norm_weight", "F32", &[h_kv, d_idx], &vec![1.0f32; h_kv * d_idx]);
        push_tensor("layers.1.q_proj_weight", "BF16", &[h_kv, kd, d_idx], &mk(h_kv * kd * d_idx, &mut rng));
        push_tensor("layers.1.q_proj_bias", "F32", &[h_kv, d_idx], &mk(h_kv * d_idx, &mut rng));
        push_tensor("layers.1.q_group_scale", "F16", &[h_kv, g, d_idx], &vec![1.0f32; h_kv * g * d_idx]);
        push_tensor("layers.1.salience_q", "F32", &[h_kv, s_proto, d_idx], &mk(h_kv * s_proto * d_idx, &mut rng));
        push_tensor("layers.1.salience_scale_raw", "F32", &[h_kv, s_proto], &vec![0.5f32; h_kv * s_proto]);
        push_tensor("layers.1.proto_scale_raw", "F32", &[h_kv, g], &vec![0.5f32; h_kv * g]);
        push_tensor("layers.1.box_weight_raw", "F32", &[h_kv, d_idx], &vec![-0.5f32; h_kv * d_idx]);

        let header_json = format!(
            "{{\"__metadata__\":{{\"format\":\"pt\",\"arch\":\"subquad_s2\"}},{}}}",
            entries.join(",")
        );
        let mut st_bytes = Vec::with_capacity(8 + header_json.len() + data.len());
        st_bytes.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(header_json.as_bytes());
        st_bytes.extend_from_slice(&data);

        let st_path = std::env::temp_dir().join(format!("strata_subquad_test_idx_{}.safetensors", std::process::id()));
        std::fs::write(&st_path, &st_bytes).unwrap();

        unsafe {
            let eng = strata_subquad_create(&cfg, specs.as_ptr());
            assert!(!eng.is_null());

            let n_tok = 128usize;
            let k: Vec<f32> = (0..n_tok * 2 * 32).map(|_| rng.next_f32()).collect();
            let v: Vec<f32> = (0..n_tok * 2 * 32).map(|_| rng.next_f32()).collect();
            assert_eq!(strata_subquad_append_kv_f32(eng, 0, 0, 0, n_tok as i32, k.as_ptr(), v.as_ptr()), 0);
            assert_eq!(strata_subquad_append_kv_f32(eng, 0, 1, 0, n_tok as i32, k.as_ptr(), v.as_ptr()), 0);

            let c_path = CString::new(st_path.to_str().unwrap()).unwrap();
            assert_eq!(strata_subquad_load_distilled_indexer(eng, c_path.as_ptr()), 0);

            // Missing file must return -3 cleanly without crashing
            let bad_path = CString::new("/tmp/nonexistent_subquad_indexer_999999.safetensors").unwrap();
            assert_eq!(strata_subquad_load_distilled_indexer(eng, bad_path.as_ptr()), -3);

            let q: Vec<f32> = (0..4 * 32).map(|_| rng.next_f32()).collect();
            let mut out0 = vec![0.0f32; 4 * 32];
            let mut lse0 = vec![0.0f32; 4];
            let mut out1 = vec![0.0f32; 4 * 32];
            let mut lse1 = vec![0.0f32; 4];
            assert_eq!(
                strata_subquad_attend_far_f32(eng, 0, 0, 127, 1, 16, 0.17, q.as_ptr(), out0.as_mut_ptr(), lse0.as_mut_ptr()),
                0
            );
            assert_eq!(
                strata_subquad_attend_far_f32(eng, 0, 1, 127, 1, 16, 0.17, q.as_ptr(), out1.as_mut_ptr(), lse1.as_mut_ptr()),
                0
            );
            assert!(lse0.iter().all(|x| x.is_finite()));
            assert!(lse1.iter().all(|x| x.is_finite()));

            strata_subquad_destroy(eng);
        }

        let _ = std::fs::remove_file(&st_path);
    }

    #[test]
    fn test_int8_and_wht4_quant_roundtrip_and_multithread_parity() {
        use crate::simd::{dequantize_int8, dequantize_wht4, generate_rademacher_signs, quantize_int8, quantize_wht4};

        let mut rng = Rng(424242);
        let dim = 96usize; // Non-power-of-two!
        let pad = 128usize;
        let x: Vec<f32> = (0..dim).map(|_| rng.next_f32() * 2.5).collect();

        // Int8 roundtrip check
        let mut qi8 = vec![0i8; dim];
        let mut rec_i8 = vec![0.0f32; dim];
        let sc_i8 = quantize_int8(&x, &mut qi8);
        dequantize_int8(&qi8, sc_i8, &mut rec_i8);
        let max_err_i8 = x.iter().zip(&rec_i8).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err_i8 < 0.025, "Int8 max roundtrip err too high: {max_err_i8}");

        // WhtInt4 roundtrip check on non-power-of-two vector with outlier spike
        let mut x_spike = x.clone();
        x_spike[7] = 12.0; // Outlier spike smoothed by randomized WHT!
        let signs = generate_rademacher_signs(pad, 0xABCD_1234);
        let mut scratch_a = vec![0.0f32; pad];
        let mut scratch_b = vec![0.0f32; pad];
        let mut packed = vec![0u8; pad / 2];
        let mut rec_w4 = vec![0.0f32; dim];
        let sc_w4 = quantize_wht4(&x_spike, &signs, &mut scratch_a, &mut packed);
        dequantize_wht4(&packed, sc_w4, &signs, &mut scratch_a, &mut scratch_b, &mut rec_w4);
        let norm_x: f32 = x_spike.iter().map(|v| v * v).sum::<f32>().sqrt();
        let err_w4: f32 = x_spike
            .iter()
            .zip(&rec_w4)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .sqrt();
        assert!(err_w4 / norm_x < 0.16, "WhtInt4 relative L2 err too high: {}", err_w4 / norm_x);

        // Single-thread vs 4-thread prefill bit-identical output check
        let mut cfg1 = SubQuadConfig::default();
        cfg1.num_layers = 1;
        cfg1.page_size = 8;
        cfg1.bootstrap_pages = 16;
        cfg1.commit_block_pages = 8;
        cfg1.num_clusters = 8;
        cfg1.beam_clusters = 4;
        cfg1.anchor_pages = 2;
        cfg1.top_k_pages = 6;
        cfg1.prefill_granularity = 16;
        cfg1.adaptive_split_granularity = 4;
        cfg1.host_quant = STRATA_SUBQUAD_QUANT_INT8;
        cfg1.num_threads = 1;

        let mut cfg4 = cfg1;
        cfg4.num_threads = 4;

        let spec = SubQuadLayerSpec {
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            logit_softcap: 0.0,
        };

        let n_tok = 384usize;
        let k: Vec<f32> = (0..n_tok * 2 * 64).map(|_| rng.next_f32()).collect();
        let v: Vec<f32> = (0..n_tok * 2 * 64).map(|_| rng.next_f32()).collect();
        let q: Vec<f32> = (0..n_tok * 4 * 64).map(|_| rng.next_f32()).collect();

        let mut e1 = SubQuadEngine::new(&cfg1, &[spec]).unwrap();
        let mut e4 = SubQuadEngine::new(&cfg4, &[spec]).unwrap();
        e1.append_kv_f32(0, 0, 0, n_tok, &k, &v).unwrap();
        e4.append_kv_f32(0, 0, 0, n_tok, &k, &v).unwrap();

        let mut o1 = vec![0.0f32; n_tok * 4 * 64];
        let mut l1 = vec![0.0f32; n_tok * 4];
        let mut o4 = vec![0.0f32; n_tok * 4 * 64];
        let mut l4 = vec![0.0f32; n_tok * 4];
        e1.attend_far_f32(0, 0, 0, n_tok, 16, 0.125, &q, &mut o1, &mut l1).unwrap();
        e4.attend_far_f32(0, 0, 0, n_tok, 16, 0.125, &q, &mut o4, &mut l4).unwrap();
        assert_eq!(l1, l4);
        assert_eq!(o1, o4);
    }

    #[test]
    fn test_dynamic_memory_pressure_stepdown_and_null_ffi_safety() {
        let snap = crate::memory::probe_host_memory();
        let spec = SubQuadLayerSpec {
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 64,
            logit_softcap: 0.0,
        };

        if let Some(avail) = snap.available_bytes {
            // Soft pressure floor slightly above current MemAvailable: must automatically step FP16 -> WHT_INT4
            // and shrink demand-paged slab chunk size to 1 page without panicking!
            let mut cfg_soft = SubQuadConfig::default();
            cfg_soft.num_layers = 1;
            cfg_soft.host_quant = STRATA_SUBQUAD_QUANT_FP16;
            cfg_soft.min_free_ram_bytes = avail.saturating_add(64 * 1024 * 1024);

            let mut eng_soft = SubQuadEngine::new(&cfg_soft, &[spec]).unwrap();
            let k = vec![0.25f32; 16 * 2 * 64];
            let v = vec![0.5f32; 16 * 2 * 64];
            eng_soft.append_kv_f32(0, 0, 0, 16, &k, &v).unwrap();
            assert_eq!(eng_soft.stats().host_quant_used, STRATA_SUBQUAD_QUANT_WHT_INT4 as u32);

            // Extreme impossible floor (4x MemAvailable): must cap growth gracefully with Err(-2), never panic!
            let mut cfg_hard = SubQuadConfig::default();
            cfg_hard.num_layers = 1;
            cfg_hard.min_free_ram_bytes = avail.saturating_mul(4).max(1 << 40);
            let mut eng_hard = SubQuadEngine::new(&cfg_hard, &[spec]).unwrap();
            assert_eq!(eng_hard.append_kv_f32(0, 0, 0, 16, &k, &v), Err(-2));
        }

        // Null-pointer FFI safety across all extern "C" entry points
        unsafe {
            strata_subquad_default_config(core::ptr::null_mut());
            assert!(strata_subquad_create(core::ptr::null(), &spec).is_null());
            strata_subquad_destroy(core::ptr::null_mut());
            assert_eq!(strata_subquad_load_distilled_indexer(core::ptr::null_mut(), core::ptr::null()), -1);
            assert_eq!(strata_subquad_append_kv_f32(core::ptr::null_mut(), 0, 0, 0, 1, core::ptr::null(), core::ptr::null()), -1);
            assert_eq!(strata_subquad_append_kv_f16(core::ptr::null_mut(), 0, 0, 0, 1, core::ptr::null(), core::ptr::null()), -1);
            assert_eq!(
                strata_subquad_attend_far_f32(
                    core::ptr::null_mut(),
                    0,
                    0,
                    0,
                    1,
                    16,
                    0.1,
                    core::ptr::null(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut()
                ),
                -1
            );
            assert_eq!(
                strata_subquad_route_pages_f32(
                    core::ptr::null_mut(),
                    0,
                    0,
                    0,
                    16,
                    0.1,
                    core::ptr::null(),
                    core::ptr::null_mut(),
                    4,
                    core::ptr::null_mut(),
                    core::ptr::null_mut()
                ),
                -1
            );
            assert_eq!(strata_subquad_seq_len(core::ptr::null(), 0, 0), -1);
            assert_eq!(strata_subquad_truncate(core::ptr::null_mut(), 0, 0), -1);
            assert_eq!(strata_subquad_reset(core::ptr::null_mut(), 0), -1);
            assert_eq!(strata_subquad_copy_seq(core::ptr::null_mut(), 0, 1, 0), -1);
            assert_eq!(strata_subquad_export_rows(core::ptr::null(), 0, 0, 0, core::ptr::null_mut(), 0), -1);
            assert_eq!(strata_subquad_import_rows(core::ptr::null_mut(), 0, 0, 0, core::ptr::null(), 0), -1);
            strata_subquad_get_stats(core::ptr::null(), core::ptr::null_mut());
            assert_eq!(strata_subquad_plan_gpu_tier(core::ptr::null(), 0, 0, 0, core::ptr::null_mut()), -1);
            assert_eq!(
                strata_subquad_plan_lookup(
                    core::ptr::null(),
                    0,
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut()
                ),
                -1
            );
        }
    }

    #[test]
    fn test_sublinear_lookup_planner_and_parallel_gqa_decode_parity() {
        let spec = SubQuadLayerSpecEx {
            num_q_heads: 32,
            num_kv_heads: 1,
            k_dim: 64,
            v_dim: 64,
            logit_softcap: 0.0,
        };
        let mut cfg1 = SubQuadConfig::default();
        cfg1.num_layers = 1;
        cfg1.top_k_pages = 256;
        cfg1.num_threads = 1;

        let mut cfg8 = cfg1;
        cfg8.num_threads = 8;

        let mut eng1 = SubQuadEngine::new_ex(&cfg1, &[spec]).unwrap();
        let mut eng8 = SubQuadEngine::new_ex(&cfg8, &[spec]).unwrap();

        // Sublinear O(sqrt(L)) lookup check across 16K, 64K, and 1M tokens.
        let (_, _, k16) = eng1.plan_lookup(15_360);
        let (_, _, k64) = eng1.plan_lookup(64_512);
        let (_, _, k1m) = eng1.plan_lookup(1_048_576);
        assert!(k16 < 80, "16K sublinear pages {} must be << 960 total pages", k16);
        assert!(k64 > k16 && k64 < 160, "64K sublinear pages {} must grow as O(sqrt(L))", k64);
        assert_eq!(k1m, 256);

        // Generalized VRAM tier planner check (zero hardcoded limits).
        let cap_small = eng1.plan_gpu_tier(16 * 1024 * 1024, 64 * 1024 * 1024, 1_048_576);
        let cap_large = eng1.plan_gpu_tier(8 * 1024 * 1024 * 1024, 24 * 1024 * 1024 * 1024, 1_048_576);
        assert!(cap_small > 0 && cap_small < 1_048_576);
        assert_eq!(cap_large, 1_048_576);

        // Bit-identical 1-thread vs 8-thread single-query 32:1 GQA decode check.
        let n_tok = 5120usize;
        let k: Vec<f32> = (0..n_tok * 64).map(|i| ((i as f32) * 0.013).sin()).collect();
        let v: Vec<f32> = (0..n_tok * 64).map(|i| ((i as f32) * 0.017).cos()).collect();
        eng1.append_kv_f32(0, 0, 0, n_tok, &k, &v).unwrap();
        eng8.append_kv_f32(0, 0, 0, n_tok, &k, &v).unwrap();

        let q: Vec<f32> = (0..32 * 64).map(|i| ((i as f32) * 0.029).sin()).collect();
        let mut out1 = vec![0.0f32; 32 * 64];
        let mut lse1 = vec![0.0f32; 32];
        let mut out8 = vec![0.0f32; 32 * 64];
        let mut lse8 = vec![0.0f32; 32];

        eng1.attend_far_f32(0, 0, n_tok as i32, 1, 512, 0.125, &q, &mut out1, &mut lse1).unwrap();
        eng8.attend_far_f32(0, 0, n_tok as i32, 1, 512, 0.125, &q, &mut out8, &mut lse8).unwrap();

        assert_eq!(lse1, lse8);
        assert_eq!(out1, out8);
    }
}
