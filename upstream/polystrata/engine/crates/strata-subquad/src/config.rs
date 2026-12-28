use crate::memory::{probe_host_memory, resolve_auto_quant};

pub const STRATA_SUBQUAD_QUANT_AUTO: i32 = -1;
pub const STRATA_SUBQUAD_QUANT_FP16: i32 = 0;
pub const STRATA_SUBQUAD_QUANT_INT8: i32 = 1;
pub const STRATA_SUBQUAD_QUANT_WHT_INT4: i32 = 2;

pub const STRATA_SUBQUAD_BH_OFF: i32 = 0;
pub const STRATA_SUBQUAD_BH_C1Z: i32 = 1;
pub const STRATA_SUBQUAD_BH_C1V: i32 = 2;

pub const DEFAULT_SEED: u64 = 0x5355_4251_5541_4432;
pub const DEFAULT_BH_VAR_SCALE: f32 = 0.5;
pub const DEFAULT_BH_MAX_VAR_NATS: f32 = 4.5;
pub const DEFAULT_ADAPTIVE_OVERLAP_THRESH: f32 = 0.85;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SubQuadLayerSpec {
    pub num_q_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub logit_softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SubQuadLayerSpecEx {
    pub num_q_heads: i32,
    pub num_kv_heads: i32,
    pub k_dim: i32,
    pub v_dim: i32,
    pub logit_softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SubQuadConfig {
    pub num_layers: i32,
    pub max_seqs: i32,
    pub page_size: i32,
    pub d_idx: i32,
    pub num_clusters: i32,
    pub bootstrap_pages: i32,
    pub commit_block_pages: i32,
    pub beam_clusters: i32,
    pub top_k_pages: i32,
    pub anchor_pages: i32,
    pub prefill_granularity: i32,
    pub adaptive_split_granularity: i32,
    pub barnes_hut_mode: i32,
    pub host_quant: i32,
    pub num_threads: i32,
    pub min_free_ram_bytes: u64,
    pub seed: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SubQuadStats {
    pub host_slab_bytes: u64,
    pub total_pages_stored: u64,
    pub queries_routed: u64,
    pub pages_scored: u64,
    pub adaptive_splits: u64,
    pub bootstrapped_layers: u32,
    pub host_quant_used: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantKind {
    Fp16 = 0,
    Int8 = 1,
    WhtInt4 = 2,
}

impl QuantKind {
    pub fn from_i32(v: i32) -> Option<Self> {
        match v {
            STRATA_SUBQUAD_QUANT_FP16 => Some(Self::Fp16),
            STRATA_SUBQUAD_QUANT_INT8 => Some(Self::Int8),
            STRATA_SUBQUAD_QUANT_WHT_INT4 => Some(Self::WhtInt4),
            _ => None,
        }
    }

    pub fn to_u32(self) -> u32 {
        self as u32
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BarnesHutMode {
    Off = 0,
    C1z = 1,
    C1v = 2,
}

impl BarnesHutMode {
    pub fn from_i32(v: i32) -> Option<Self> {
        match v {
            STRATA_SUBQUAD_BH_OFF => Some(Self::Off),
            STRATA_SUBQUAD_BH_C1Z => Some(Self::C1z),
            STRATA_SUBQUAD_BH_C1V => Some(Self::C1v),
            _ => None,
        }
    }
}

impl Default for SubQuadConfig {
    fn default() -> Self {
        Self {
            num_layers: 1,
            max_seqs: 1,
            page_size: 16,
            d_idx: 64,
            num_clusters: 256,
            bootstrap_pages: 256,
            commit_block_pages: 64,
            beam_clusters: 48,
            top_k_pages: 256,
            anchor_pages: 16,
            prefill_granularity: 64,
            adaptive_split_granularity: 16,
            barnes_hut_mode: STRATA_SUBQUAD_BH_C1V,
            host_quant: STRATA_SUBQUAD_QUANT_INT8,
            num_threads: 0,
            min_free_ram_bytes: 0,
            seed: DEFAULT_SEED,
        }
    }
}

/// Power-of-two WHT lift dimension for arbitrary `dim >= 1`:
/// - If `dim` is already a multiple of a power-of-two block >= 16, we can transform in power-of-two blocks
///   when `dim` is exact, or lift `dim` to `dim.next_power_of_two().max(2)` so ANY dimension (including odd
///   or non-power-of-two dims like 65, 80, 96, 112, 192, 576) has an exact orthogonal WHT lift!
#[inline]
pub fn wht_padded_dim(dim: usize) -> usize {
    dim.next_power_of_two().max(2)
}

#[derive(Clone, Debug)]
pub struct ValidatedLayerSpec {
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub group_size: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub k_wht_pad: usize,
    pub v_wht_pad: usize,
    pub logit_softcap: f32,
}

#[derive(Clone, Debug)]
pub struct ValidatedConfig {
    pub num_layers: usize,
    pub max_seqs: usize,
    pub page_size: usize,
    pub d_idx: usize,
    pub num_clusters: usize,
    pub bootstrap_pages: usize,
    pub commit_block_pages: usize,
    pub beam_clusters: usize,
    pub top_k_pages: usize,
    pub anchor_pages: usize,
    pub prefill_granularity: usize,
    pub adaptive_split_granularity: usize,
    pub barnes_hut_mode: BarnesHutMode,
    pub host_quant: QuantKind,
    pub auto_quant_policy: bool,
    pub num_threads: usize,
    pub min_free_ram_bytes: u64,
    pub seed: u64,
}

impl SubQuadConfig {
    pub fn validate(&self, raw_layers: &[SubQuadLayerSpec]) -> Result<(ValidatedConfig, Vec<ValidatedLayerSpec>), &'static str> {
        let ex: Vec<SubQuadLayerSpecEx> = raw_layers
            .iter()
            .map(|s| SubQuadLayerSpecEx {
                num_q_heads: s.num_q_heads,
                num_kv_heads: s.num_kv_heads,
                k_dim: s.head_dim,
                v_dim: s.head_dim,
                logit_softcap: s.logit_softcap,
            })
            .collect();
        self.validate_ex(&ex)
    }

    pub fn validate_ex(
        &self,
        raw_layers: &[SubQuadLayerSpecEx],
    ) -> Result<(ValidatedConfig, Vec<ValidatedLayerSpec>), &'static str> {
        if self.num_layers <= 0 {
            return Err("num_layers must be >= 1");
        }
        if raw_layers.len() != self.num_layers as usize {
            return Err("layers slice length mismatch");
        }
        if self.max_seqs <= 0 {
            return Err("max_seqs must be >= 1");
        }
        if self.page_size <= 0 {
            return Err("page_size must be >= 1");
        }
        if self.d_idx <= 0 {
            return Err("d_idx must be >= 1");
        }
        if self.num_clusters <= 0 {
            return Err("num_clusters must be >= 1");
        }
        if self.bootstrap_pages <= 0 {
            return Err("bootstrap_pages must be >= 1");
        }
        if self.commit_block_pages <= 0 {
            return Err("commit_block_pages must be >= 1");
        }
        if self.beam_clusters <= 0 {
            return Err("beam_clusters must be >= 1");
        }
        if self.top_k_pages < 0 || self.anchor_pages < 0 {
            return Err("top_k_pages and anchor_pages must be >= 0");
        }
        if self.top_k_pages == 0 && self.anchor_pages == 0 {
            return Err("at least one of top_k_pages or anchor_pages must be > 0");
        }

        let p_gran = self.prefill_granularity.max(1) as usize;
        let a_gran = if self.adaptive_split_granularity < 0 {
            return Err("adaptive_split_granularity must be >= 0");
        } else {
            self.adaptive_split_granularity as usize
        };
        if a_gran > 0 && p_gran > 1 && (a_gran >= p_gran || p_gran % a_gran != 0) {
            return Err("adaptive_split_granularity must be < prefill_granularity and divide it evenly");
        }

        let bh_mode = BarnesHutMode::from_i32(self.barnes_hut_mode).ok_or("invalid barnes_hut_mode")?;

        let mut layers = Vec::with_capacity(raw_layers.len());
        for spec in raw_layers {
            if spec.num_q_heads <= 0 || spec.num_kv_heads <= 0 || spec.num_q_heads % spec.num_kv_heads != 0 {
                return Err("invalid head counts in layer spec");
            }
            if spec.k_dim <= 0 {
                return Err("k_dim must be >= 1");
            }
            let vd = if spec.v_dim <= 0 { spec.k_dim } else { spec.v_dim };
            if !spec.logit_softcap.is_finite() || spec.logit_softcap < 0.0 {
                return Err("logit_softcap must be finite and >= 0");
            }
            let kd_u = spec.k_dim as usize;
            let vd_u = vd as usize;
            layers.push(ValidatedLayerSpec {
                num_q_heads: spec.num_q_heads as usize,
                num_kv_heads: spec.num_kv_heads as usize,
                group_size: (spec.num_q_heads / spec.num_kv_heads) as usize,
                k_dim: kd_u,
                v_dim: vd_u,
                k_wht_pad: wht_padded_dim(kd_u),
                v_wht_pad: wht_padded_dim(vd_u),
                logit_softcap: spec.logit_softcap,
            });
        }

        let mem_snap = probe_host_memory();
        let working_horizon_tokens = (self.bootstrap_pages as usize)
            .saturating_add(self.anchor_pages as usize)
            .saturating_add(self.top_k_pages as usize)
            .saturating_mul(self.page_size as usize)
            .saturating_mul(self.max_seqs as usize);

        let (auto_quant_policy, host_quant) = if self.host_quant == STRATA_SUBQUAD_QUANT_AUTO {
            (
                true,
                resolve_auto_quant(&layers, working_horizon_tokens, self.min_free_ram_bytes, &mem_snap),
            )
        } else {
            (false, QuantKind::from_i32(self.host_quant).ok_or("invalid host_quant")?)
        };

        let num_threads = if self.num_threads > 0 {
            self.num_threads as usize
        } else {
            let avail = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1);
            if mem_snap.overcommitted {
                (avail / 2).max(1)
            } else {
                avail.max(1)
            }
        };

        let num_clusters = self.num_clusters as usize;
        let beam_clusters = (self.beam_clusters as usize).min(num_clusters).max(1);

        let cfg = ValidatedConfig {
            num_layers: self.num_layers as usize,
            max_seqs: self.max_seqs as usize,
            page_size: self.page_size as usize,
            d_idx: self.d_idx as usize,
            num_clusters,
            bootstrap_pages: self.bootstrap_pages as usize,
            commit_block_pages: self.commit_block_pages as usize,
            beam_clusters,
            top_k_pages: self.top_k_pages as usize,
            anchor_pages: self.anchor_pages as usize,
            prefill_granularity: p_gran,
            adaptive_split_granularity: if p_gran <= 1 { 0 } else { a_gran },
            barnes_hut_mode: bh_mode,
            host_quant,
            auto_quant_policy,
            num_threads,
            min_free_ram_bytes: self.min_free_ram_bytes,
            seed: if self.seed == 0 { DEFAULT_SEED } else { self.seed },
        };

        Ok((cfg, layers))
    }
}
