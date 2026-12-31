//! Hardware probing (AMD ROCm KFD/sysfs, NVIDIA nvidia-smi, CPU physical cores, RAM & available RAM).

use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuDevice {
    pub index: usize,
    pub name: String,
    pub vendor: String,
    pub arch: String,
    pub vram_gb: f64,
    pub usable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uma: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub integrated: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drives_display: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reservation_driver: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speed: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpuInfo {
    pub name: String,
    pub cores: usize,
    pub threads: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareReport {
    pub ram_gb: f64,
    pub avail_ram_mib: u64,
    pub cpu: CpuInfo,
    pub engine_vendor: String,
    pub backend: String,
    pub gpus: Vec<GpuDevice>,
}

pub fn host_memory_mib() -> (u64, u64) {
    #[cfg(target_os = "linux")]
    {
        if let Ok(meminfo) = fs::read_to_string("/proc/meminfo") {
            let mut total_kib = 0u64;
            let mut avail_kib = 0u64;
            let mut free_kib = 0u64;
            let mut cached_kib = 0u64;
            for line in meminfo.lines() {
                let mut parts = line.split_whitespace();
                let Some(key) = parts.next() else { continue };
                let val: u64 = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
                match key {
                    "MemTotal:" => total_kib = val,
                    "MemAvailable:" => avail_kib = val,
                    "MemFree:" => free_kib = val,
                    "Cached:" => cached_kib = val,
                    _ => {}
                }
            }
            if avail_kib == 0 {
                avail_kib = free_kib + cached_kib;
            }
            if total_kib > 0 {
                return (total_kib / 1024, avail_kib / 1024);
            }
        }
    }
    (16384, 8192)
}

pub fn host_avail_ram_mib() -> u64 {
    host_memory_mib().1
}

pub fn probe_cpu() -> CpuInfo {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let mut name = String::from("x86_64 CPU");
    let mut physical_pairs = HashSet::new();

    #[cfg(target_os = "linux")]
    {
        if let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") {
            let mut cur_phys = 0usize;
            let mut cur_core: Option<usize> = None;
            for line in cpuinfo.lines() {
                if line.trim().is_empty() {
                    if let Some(c) = cur_core.take() {
                        physical_pairs.insert((cur_phys, c));
                    }
                    cur_phys = 0;
                    continue;
                }
                if let Some((k, v)) = line.split_once(':') {
                    let k = k.trim();
                    let v = v.trim();
                    match k {
                        "model name" if name == "x86_64 CPU" && !v.is_empty() => {
                            name = v.to_string();
                        }
                        "physical id" => cur_phys = v.parse().unwrap_or(0),
                        "core id" => cur_core = v.parse().ok(),
                        _ => {}
                    }
                }
            }
            if let Some(c) = cur_core {
                physical_pairs.insert((cur_phys, c));
            }
        }
    }

    let cores = if !physical_pairs.is_empty() {
        physical_pairs.len()
    } else {
        (threads / 2).max(1)
    };
    CpuInfo {
        name,
        cores,
        threads,
    }
}

fn format_gfx_arch(gfx_target_version: u64) -> String {
    if gfx_target_version == 0 {
        return String::new();
    }
    let major = gfx_target_version / 10000;
    let minor = (gfx_target_version / 100) % 100;
    let step = gfx_target_version % 100;
    format!("gfx{major}{minor:01}{step:01}")
}

fn probe_linux_amd_kfd(sysfs_root: &Path, total_ram_mib: u64) -> Vec<GpuDevice> {
    let nodes_dir = sysfs_root.join("class/kfd/kfd/topology/nodes");
    let Ok(entries) = fs::read_dir(&nodes_dir) else {
        return Vec::new();
    };
    let mut raw_nodes: Vec<(usize, std::path::PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        if let Ok(node_id) = entry.file_name().to_string_lossy().parse::<usize>() {
            raw_nodes.push((node_id, entry.path()));
        }
    }
    raw_nodes.sort_by_key(|(id, _)| *id);

    let mut out = Vec::new();
    let mut gpu_index = 0usize;
    for (_, node_path) in raw_nodes {
        let Ok(props) = fs::read_to_string(node_path.join("properties")) else {
            continue;
        };
        let mut simd_count = 0u64;
        let mut gfx_ver = 0u64;
        let mut max_clk = 0u64;
        let mut render_minor: Option<u32> = None;
        for line in props.lines() {
            let mut it = line.split_whitespace();
            let Some(k) = it.next() else { continue };
            let val: u64 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
            match k {
                "simd_count" => simd_count = val,
                "gfx_target_version" => gfx_ver = val,
                "max_engine_clk_fcompute" => max_clk = val,
                "drm_render_minor" if val > 0 => render_minor = Some(val as u32),
                _ => {}
            }
        }
        if simd_count == 0 || gfx_ver == 0 {
            continue;
        }
        let arch = format_gfx_arch(gfx_ver);
        let mut vram_bytes = 0u64;
        let mut heap_types = Vec::new();
        if let Ok(banks) = fs::read_dir(node_path.join("mem_banks")) {
            for bank in banks.flatten() {
                if let Ok(bprops) = fs::read_to_string(bank.path().join("properties")) {
                    let mut size_bytes = 0u64;
                    let mut heap_type = 0u64;
                    for line in bprops.lines() {
                        let mut it = line.split_whitespace();
                        let Some(k) = it.next() else { continue };
                        let val: u64 = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
                        match k {
                            "size_in_bytes" => size_bytes = val,
                            "heap_type" => heap_type = val,
                            _ => {}
                        }
                    }
                    if size_bytes > 0 {
                        vram_bytes = vram_bytes.max(size_bytes);
                        heap_types.push(heap_type);
                    }
                }
            }
        }

        let mut reservation_driver = None;
        let mut drm_name = None;
        if let Some(minor) = render_minor {
            let dev_dir = sysfs_root.join(format!("class/drm/renderD{minor}/device"));
            if vram_bytes == 0 {
                if let Ok(s) = fs::read_to_string(dev_dir.join("mem_info_vram_total")) {
                    vram_bytes = s.trim().parse().unwrap_or(0);
                }
            }
            let drv_link = dev_dir.join("driver");
            if let Ok(resolved) = fs::canonicalize(&drv_link).or_else(|_| fs::read_link(&drv_link)) {
                reservation_driver = resolved
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string());
            }
            if let Ok(p_name) = fs::read_to_string(dev_dir.join("product_name")) {
                let trimmed = p_name.trim();
                if !trimmed.is_empty() {
                    drm_name = Some(trimmed.to_string());
                }
            }
        }

        let is_apu_arch = matches!(
            arch.as_str(),
            "gfx1103" | "gfx1150" | "gfx1151" | "gfx1035" | "gfx1036"
        );
        let dedicated_gib = (vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
        let uma = is_apu_arch && (dedicated_gib < 4.0 || arch == "gfx1151");
        let vram_gb = if uma && dedicated_gib < 2.0 {
            ((total_ram_mib as f64) / 1024.0 * 0.75 * 10.0).round() / 10.0
        } else {
            (dedicated_gib * 10.0).round() / 10.0
        };

        let name = drm_name.unwrap_or_else(|| format!("AMD Radeon ({arch})"));
        let usable = vram_gb >= 4.0;
        let integrated = Some(is_apu_arch && arch != "gfx1151");
        out.push(GpuDevice {
            index: gpu_index,
            name,
            vendor: "amd".to_string(),
            arch,
            vram_gb,
            usable,
            uma: Some(uma),
            integrated,
            drives_display: None,
            reservation_driver,
            speed: if max_clk > 0 {
                Some(simd_count * max_clk)
            } else {
                None
            },
        });
        gpu_index += 1;
    }
    out
}

fn probe_nvidia_smi() -> Vec<GpuDevice> {
    let Ok(output) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.total,compute_cap",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut out = Vec::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() < 3 {
            continue;
        }
        let Ok(index) = parts[0].parse::<usize>() else {
            continue;
        };
        let name = parts[1].to_string();
        let mib: f64 = parts[2].parse().unwrap_or(0.0);
        let vram_gb = ((mib / 1024.0) * 10.0).round() / 10.0;
        let cc = parts.get(3).copied().unwrap_or("").replace('.', "");
        let arch = if cc.is_empty() {
            "sm_80".to_string()
        } else {
            format!("sm_{cc}")
        };
        out.push(GpuDevice {
            index,
            name,
            vendor: "nvidia".to_string(),
            arch,
            vram_gb,
            usable: vram_gb >= 4.0,
            uma: Some(false),
            integrated: Some(false),
            drives_display: None,
            reservation_driver: None,
            speed: None,
        });
    }
    out
}

pub fn probe_hardware() -> HardwareReport {
    let (total_mib, avail_mib) = host_memory_mib();
    let ram_gb = ((total_mib as f64 / 1024.0) * 10.0).round() / 10.0;
    let cpu = probe_cpu();

    let forced = env::var("STRATA_ENGINE_BACKEND")
        .unwrap_or_default()
        .trim()
        .to_lowercase();

    let mut nvidia = probe_nvidia_smi();
    let mut amd = probe_linux_amd_kfd(Path::new("/sys"), total_mib);

    // Filter out tiny integrated iGPUs when a discrete >8 GB card of the same vendor is present.
    if amd.iter().any(|g| g.vram_gb >= 8.0 && g.integrated != Some(true)) {
        for g in &mut amd {
            if g.integrated == Some(true) && g.vram_gb < 4.0 {
                g.usable = false;
            }
        }
    }

    let (engine_vendor, backend, gpus) = if forced == "cuda" || (!nvidia.is_empty() && forced != "hip") {
        ("nvidia".to_string(), "cuda".to_string(), {
            nvidia.extend(amd);
            nvidia
        })
    } else if !amd.is_empty() || forced == "hip" {
        ("amd".to_string(), "hip".to_string(), {
            amd.extend(nvidia);
            amd
        })
    } else {
        ("cpu".to_string(), "cpu".to_string(), Vec::new())
    };

    HardwareReport {
        ram_gb,
        avail_ram_mib: avail_mib,
        cpu,
        engine_vendor,
        backend,
        gpus,
    }
}
