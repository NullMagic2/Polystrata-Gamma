//! Cross-platform live OS memory telemetry and geometry-proportional dynamic memory policy.
//!
//! Zero hardcoded byte limits or hardware constants:
//! - Probes live physical/virtual memory headroom on Linux (`/proc/meminfo`), macOS (Mach VM + `sysctl`),
//!   and Windows (`GlobalMemoryStatusEx`), with graceful fallback on other targets.
//! - Sizes demand-allocated slab chunks and selects automatic KV quantization (`Fp16` / `Int8` / `WhtInt4`)
//!   purely from the model's actual per-token KV geometry vs. live available OS headroom.

use crate::config::{QuantKind, ValidatedLayerSpec};

#[derive(Clone, Copy, Debug, Default)]
pub struct HostMemorySnapshot {
    pub available_bytes: Option<u64>,
    pub total_bytes: Option<u64>,
    pub overcommitted: bool,
    pub swap_exhausted: bool,
}

impl HostMemorySnapshot {
    /// Dimensionless dynamic safety reserve derived solely from the host's own total memory
    /// and live virtual-memory overcommit / swap pressure when `user_floor == 0`.
    pub fn effective_reserve_floor(&self, user_floor: u64) -> u64 {
        if user_floor > 0 {
            return user_floor;
        }
        match self.total_bytes {
            Some(total) if total > 0 => {
                // Keep 10% headroom when host VMs/processes overcommit memory or exhaust swap, else 5%.
                if self.overcommitted || self.swap_exhausted {
                    total / 10
                } else {
                    total / 20
                }
            }
            _ => 0,
        }
    }
}

pub fn probe_host_memory() -> HostMemorySnapshot {
    probe_platform_memory()
}

#[cfg(target_os = "linux")]
fn probe_platform_memory() -> HostMemorySnapshot {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return HostMemorySnapshot::default();
    };
    let mut mem_total_kb: Option<u64> = None;
    let mut mem_avail_kb: Option<u64> = None;
    let mut mem_free_kb: u64 = 0;
    let mut buffers_kb: u64 = 0;
    let mut cached_kb: u64 = 0;
    let mut swap_total_kb: u64 = 0;
    let mut swap_free_kb: u64 = 0;
    let mut commit_limit_kb: u64 = 0;
    let mut committed_as_kb: u64 = 0;

    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else { continue };
        let Some(val_str) = parts.next() else { continue };
        let Ok(val) = val_str.parse::<u64>() else { continue };
        match key {
            "MemTotal:" => mem_total_kb = Some(val),
            "MemAvailable:" => mem_avail_kb = Some(val),
            "MemFree:" => mem_free_kb = val,
            "Buffers:" => buffers_kb = val,
            "Cached:" => cached_kb = val,
            "SwapTotal:" => swap_total_kb = val,
            "SwapFree:" => swap_free_kb = val,
            "CommitLimit:" => commit_limit_kb = val,
            "Committed_AS:" => committed_as_kb = val,
            _ => {}
        }
    }

    let avail_kb = mem_avail_kb.or_else(|| {
        mem_total_kb.map(|_| mem_free_kb.saturating_add(buffers_kb).saturating_add(cached_kb))
    });

    HostMemorySnapshot {
        available_bytes: avail_kb.map(|k| k.saturating_mul(1024)),
        total_bytes: mem_total_kb.map(|k| k.saturating_mul(1024)),
        overcommitted: commit_limit_kb > 0 && committed_as_kb > commit_limit_kb,
        swap_exhausted: swap_total_kb > 0 && swap_free_kb.saturating_mul(20) < swap_total_kb,
    }
}

#[cfg(target_os = "macos")]
fn probe_platform_memory() -> HostMemorySnapshot {
    #[repr(C)]
    #[derive(Default)]
    struct VmStatistics64 {
        free_count: u32,
        active_count: u32,
        inactive_count: u32,
        wire_count: u32,
        zero_fill_count: u64,
        reactivations: u64,
        pageins: u64,
        pageouts: u64,
        faults: u64,
        cow_faults: u64,
        lookups: u64,
        hits: u64,
        purges: u64,
        purgeable_count: u32,
        speculative_count: u32,
        decompressions: u64,
        compressions: u64,
        swapins: u64,
        swapouts: u64,
        compressor_page_count: u32,
        throttled_count: u32,
        external_page_count: u32,
        internal_page_count: u32,
        total_uncompressed_pages_in_compressor: u64,
    }

    extern "C" {
        fn sysctlbyname(
            name: *const core::ffi::c_char,
            oldp: *mut core::ffi::c_void,
            oldlenp: *mut usize,
            newp: *const core::ffi::c_void,
            newlen: usize,
        ) -> i32;
        fn mach_host_self() -> u32;
        fn host_page_size(host: u32, out_page_size: *mut usize) -> i32;
        fn host_statistics64(host: u32, flavor: i32, host_info_out: *mut VmStatistics64, count: *mut u32) -> i32;
    }

    const HOST_VM_INFO64: i32 = 4;
    let mut total: u64 = 0;
    let mut size = core::mem::size_of::<u64>();
    let total_bytes = unsafe {
        if sysctlbyname(
            b"hw.memsize\0".as_ptr() as *const core::ffi::c_char,
            (&mut total as *mut u64) as *mut core::ffi::c_void,
            &mut size,
            core::ptr::null(),
            0,
        ) == 0
            && total > 0
        {
            Some(total)
        } else {
            None
        }
    };

    let available_bytes = unsafe {
        let host = mach_host_self();
        let mut page_size: usize = 0;
        let mut vm = VmStatistics64::default();
        let mut count = (core::mem::size_of::<VmStatistics64>() / core::mem::size_of::<u32>()) as u32;
        if host_page_size(host, &mut page_size) == 0
            && page_size > 0
            && host_statistics64(host, HOST_VM_INFO64, &mut vm, &mut count) == 0
        {
            let reclaimable_pages = (vm.free_count as u64)
                .saturating_add(vm.inactive_count as u64)
                .saturating_add(vm.purgeable_count as u64)
                .saturating_add(vm.speculative_count as u64);
            Some(reclaimable_pages.saturating_mul(page_size as u64))
        } else {
            None
        }
    };

    HostMemorySnapshot {
        available_bytes,
        total_bytes,
        overcommitted: false,
        swap_exhausted: false,
    }
}

#[cfg(target_os = "windows")]
fn probe_platform_memory() -> HostMemorySnapshot {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }

    let mut st = MemoryStatusEx {
        dw_length: core::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };

    let ok = unsafe { GlobalMemoryStatusEx(&mut st) != 0 };
    if !ok {
        return HostMemorySnapshot::default();
    }
    HostMemorySnapshot {
        available_bytes: Some(st.ull_avail_phys),
        total_bytes: Some(st.ull_total_phys),
        overcommitted: false,
        swap_exhausted: st.ull_total_page_file > 0
            && st.ull_avail_page_file.saturating_mul(20) < st.ull_total_page_file,
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
fn probe_platform_memory() -> HostMemorySnapshot {
    HostMemorySnapshot::default()
}

/// Exact packed byte size of one KV vector of dimension `dim` (with power-of-2 padded dim `wht_pad` for `WhtInt4`).
#[inline]
pub fn kv_vec_bytes(quant: QuantKind, dim: usize, wht_pad: usize) -> usize {
    match quant {
        QuantKind::Fp16 => dim * 2,
        QuantKind::Int8 => dim,
        QuantKind::WhtInt4 => wht_pad / 2,
    }
}

/// Per-token KV byte footprint of one layer under `quant`.
#[inline]
pub fn layer_token_bytes(spec: &ValidatedLayerSpec, quant: QuantKind) -> usize {
    let kb = kv_vec_bytes(quant, spec.k_dim, spec.k_wht_pad);
    let vb = kv_vec_bytes(quant, spec.v_dim, spec.v_wht_pad);
    let sb = if quant == QuantKind::Fp16 { 0 } else { 8 }; // 2 * sizeof(f32)
    spec.num_kv_heads * (kb + vb + sb)
}

/// Total per-token KV byte footprint across all managed layers under `quant`.
pub fn model_token_bytes(layers: &[ValidatedLayerSpec], quant: QuantKind) -> usize {
    layers.iter().map(|s| layer_token_bytes(s, quant)).sum::<usize>().max(1)
}

/// Resolve initial `QuantKind` when `Auto` is requested: compares the model's active subquadratic
/// horizon KV footprint (`(bootstrap + anchor + top_k) * page_size`) against live OS memory headroom.
pub fn resolve_auto_quant(
    layers: &[ValidatedLayerSpec],
    working_horizon_tokens: usize,
    user_min_free_bytes: u64,
    snap: &HostMemorySnapshot,
) -> QuantKind {
    let Some(avail) = snap.available_bytes else {
        return QuantKind::Int8;
    };
    let floor = snap.effective_reserve_floor(user_min_free_bytes);
    let usable = avail.saturating_sub(floor);
    let fp16_horizon = (working_horizon_tokens as u64)
        .saturating_mul(model_token_bytes(layers, QuantKind::Fp16) as u64);
    let int8_horizon = (working_horizon_tokens as u64)
        .saturating_mul(model_token_bytes(layers, QuantKind::Int8) as u64);

    if !snap.overcommitted && !snap.swap_exhausted && usable >= fp16_horizon.saturating_mul(16) {
        QuantKind::Fp16
    } else if usable >= int8_horizon.saturating_mul(4) {
        QuantKind::Int8
    } else {
        QuantKind::WhtInt4
    }
}

/// Compute demand-allocated chunk capacity (in tokens, always a multiple of `page_size`)
/// dynamically from causal commit block geometry (`commit_block_pages * page_size`) and
/// live OS available memory across `num_layers` (no fixed MiB constants!).
pub fn dynamic_chunk_tokens(
    spec: &ValidatedLayerSpec,
    quant: QuantKind,
    page_size: usize,
    commit_block_pages: usize,
    num_layers: usize,
    user_min_free_bytes: u64,
    snap: &HostMemorySnapshot,
) -> usize {
    let natural_pages = commit_block_pages.max(1);
    let Some(avail) = snap.available_bytes else {
        return natural_pages * page_size;
    };
    let floor = snap.effective_reserve_floor(user_min_free_bytes);
    let usable = avail.saturating_sub(floor);
    let row_b = layer_token_bytes(spec, quant).max(1) as u64;
    let page_b = row_b.saturating_mul(page_size as u64).max(1);
    // Bound a single chunk burst across all layers to at most 1/16th of current usable headroom.
    let per_layer_budget = usable / ((num_layers.max(1) as u64) * 16);
    let max_pages_by_mem = (per_layer_budget / page_b) as usize;
    if max_pages_by_mem == 0 {
        page_size
    } else {
        natural_pages.min(max_pages_by_mem).max(1) * page_size
    }
}

/// Exact per-token GPU hierarchical compressed KV footprint (bytes across all managed layers & sequences):
/// - Tier 1A: Group-32 Q4_1 compressed K and V (`20` bytes per 32 elements = 5.0 bits/elem)
/// - Tier 1B: 16-token Level-1 FP16 page key prototype (`2 * k_dim / 16` bytes/tok)
/// - Tier 2:  256-token Level-2 FP32 super-page C1v summary (`4 * (2 * k_dim + v_dim) / 256` bytes/tok)
pub fn gpu_hierarchical_token_bytes(layers: &[ValidatedLayerSpec], max_seqs: usize) -> u64 {
    let mut per_seq_256: u64 = 0;
    for s in layers {
        let hk = s.num_kv_heads as u64;
        let kb = ((s.k_dim + 31) / 32) as u64 * 20;
        let vb = ((s.v_dim + 31) / 32) as u64 * 20;
        let leaf_256 = 256u64 * hk * (kb + vb);
        let page_256 = 16u64 * hk * (3 * 64 * 4 + 4); // FP32 d_idx=64 (proto, bmin, bmax) + page_cluster
        let super_256 = hk * (((2 * s.k_dim + s.v_dim) as u64) * 4);
        per_seq_256 = per_seq_256.saturating_add(leaf_256 + page_256 + super_256);
    }
    let total_256 = per_seq_256.saturating_mul(max_seqs.max(1) as u64).max(256);
    (total_256 + 255) / 256
}

/// Hardware-agnostic GPU compressed KV capacity planner (zero hardcoded MiB/GiB constants):
/// Allocates from a dimensionless fraction of live `free_vram_bytes` while preserving generous
/// GPU headroom for compute workspaces, speculative drafters, desktop compositors, and host VMs.
pub fn plan_gpu_tier_tokens(
    layers: &[ValidatedLayerSpec],
    max_seqs: usize,
    free_vram_bytes: u64,
    total_vram_bytes: u64,
    max_context_tokens: usize,
) -> usize {
    if layers.is_empty() || free_vram_bytes == 0 || max_context_tokens == 0 {
        return 0;
    }
    let _ = total_vram_bytes;
    // init_subquad runs after model weights and near-ring buffers are allocated (and alongside any active host VMs),
    // so free_vram_bytes is pure remaining free VRAM. Keep 30% of remaining free VRAM untouched as runtime headroom.
    let min_keep = free_vram_bytes * 3 / 10;
    let budget_bytes = free_vram_bytes.saturating_sub(min_keep);
    let tok_bytes = gpu_hierarchical_token_bytes(layers, max_seqs).max(1);
    let max_fit_tokens = (budget_bytes / tok_bytes) as usize;
    let aligned_ctx = ((max_context_tokens + 255) / 256) * 256;
    let aligned_fit = (max_fit_tokens / 256) * 256;
    aligned_fit.min(aligned_ctx)
}

/// Sublinear `O(sqrt(L))` hierarchical lookup schedule `(anchor_pages, beam_supers, top_k_pages)`.
pub fn plan_sublinear_lookup(
    far_tokens: usize,
    page_size: usize,
    cfg_anchor_pages: usize,
    max_top_k_pages: usize,
) -> (usize, usize, usize) {
    let ps = page_size.max(1);
    let n_pages = far_tokens / ps;
    if n_pages == 0 {
        return (0, 0, 0);
    }
    let dyn_anchors = if n_pages <= 1024 {
        cfg_anchor_pages.min(4)
    } else if n_pages <= 4096 {
        cfg_anchor_pages.min(8)
    } else {
        cfg_anchor_pages
    };
    let anchor_pages = dyn_anchors.min(n_pages);
    let rem_pages = n_pages.saturating_sub(anchor_pages);
    if rem_pages == 0 || max_top_k_pages == 0 {
        return (anchor_pages, 0, 0);
    }

    let sqrt_pages = ((n_pages as f64).sqrt().ceil() as usize).max(1);
    let sublinear_k = (2 * sqrt_pages).max(16).min(max_top_k_pages).min(rem_pages);

    let n_supers = n_pages / 16;
    let beam_supers = if n_supers == 0 {
        0
    } else {
        let sqrt_supers = ((n_supers as f64).sqrt().ceil() as usize).max(1);
        let min_for_k = (sublinear_k + 7) / 8;
        (2 * sqrt_supers)
            .max(min_for_k)
            .max(8)
            .min(64)
            .min(n_supers)
    };

    (anchor_pages, beam_supers, sublinear_k)
}
