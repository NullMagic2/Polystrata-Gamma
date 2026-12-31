//! Cross-platform hardware probing:
//! - Linux: AMD ROCm KFD/sysfs, NVIDIA `nvidia-smi`, Intel DRM/SYCL, `/proc/meminfo`, `/proc/cpuinfo`
//! - Windows: `nvidia-smi`, `hipInfo`/`rocminfo`, PowerShell `Win32_VideoController` + registry `qwMemorySize`
//!   + AMD PCI Device ID -> `gfxXXXX` mapping (RDNA1/2/3/4 including RX 6600 `gfx1032`), `Win32_OperatingSystem`, `Win32_Processor`
//! - macOS: Apple Silicon Metal unified memory GPU, `sysctl`, `vm_stat`

#[cfg(target_os = "linux")]
use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};

/// Canonical generic HIP architecture list spanning RDNA2, RDNA3, and RDNA4 (wave32).
pub const GENERIC_HIP_ARCHS: &str =
    "gfx1030;gfx1031;gfx1032;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1200;gfx1201";

/// Canonical generic CUDA architecture list spanning Turing through Hopper/Ada.
pub const GENERIC_CUDA_ARCHS: &str = "75-real;80-real;86-real;89-real;90-real;89-virtual";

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

/// Returns true if `arch` (e.g. `gfx1032`, `gfx1100:xnack-`, `gfx1201`) is a supported
/// wave32 AMD RDNA architecture for HIP engines.
pub fn is_supported_hip_arch(arch: &str) -> bool {
    let base = arch.split(':').next().unwrap_or("").trim().to_ascii_lowercase();
    matches!(
        base.as_str(),
        "gfx1010"
            | "gfx1011"
            | "gfx1012"
            | "gfx1030"
            | "gfx1031"
            | "gfx1032"
            | "gfx1034"
            | "gfx1035"
            | "gfx1036"
            | "gfx1100"
            | "gfx1101"
            | "gfx1102"
            | "gfx1103"
            | "gfx1150"
            | "gfx1151"
            | "gfx1152"
            | "gfx1153"
            | "gfx1200"
            | "gfx1201"
            | "gfx1250"
    )
}

/// Map an AMD PCI Device ID (e.g. `"DEV_73FF"`, `"0x73ff"`, `"PCI\\VEN_1002&DEV_73FF..."`)
/// or adapter product name (e.g. `"AMD Radeon RX 6600"`) to its ROCm/HIP `gfxXXXX` target.
pub fn amd_pci_or_name_to_gfx(pnp_or_hex: &str, name: &str) -> Option<&'static str> {
    let upper = pnp_or_hex.to_ascii_uppercase();
    // Extract 4-hex PCI device ID from `DEV_XXXX` or `0xXXXX` or bare `XXXX`.
    let dev_hex = if let Some(idx) = upper.find("DEV_") {
        upper.get(idx + 4..idx + 8)
    } else if let Some(rest) = upper.strip_prefix("0X") {
        rest.get(0..4)
    } else if upper.len() == 4 && upper.chars().all(|c| c.is_ascii_hexdigit()) {
        Some(upper.as_str())
    } else {
        None
    };

    if let Some(hex) = dev_hex {
        let mapped = match hex {
            // RDNA1 (Navi 10 / 12 / 14)
            "7310" | "7312" | "7318" | "7319" | "731A" | "731B" | "731E" | "731F" => Some("gfx1010"),
            "7360" | "7362" => Some("gfx1011"),
            "7340" | "7341" | "7347" | "734F" => Some("gfx1012"),
            // RDNA2 (Navi 21: RX 6800 / 6900 / W6800)
            "73A0" | "73A1" | "73A2" | "73A3" | "73A5" | "73AB" | "73AE" | "73AF" | "73BF" => {
                Some("gfx1030")
            }
            // RDNA2 (Navi 22: RX 6700 / 6750 / 6800M)
            "73C0" | "73C1" | "73C3" | "73DF" => Some("gfx1031"),
            // RDNA2 (Navi 23: RX 6600 / 6600 XT / 6650 XT / W6600)
            "73E0" | "73E1" | "73E3" | "73EF" | "73FF" => Some("gfx1032"),
            // RDNA2 (Navi 24: RX 6400 / 6500 XT)
            "7420" | "7421" | "7422" | "7423" | "7424" | "743F" => Some("gfx1034"),
            // RDNA2 APUs (Rembrandt / Raphael)
            "1681" => Some("gfx1035"),
            "164E" => Some("gfx1036"),
            // RDNA3 (Navi 31: RX 7900 XT / XTX / GRE / W7900)
            "7448" | "7449" | "744A" | "744C" | "745E" => Some("gfx1100"),
            // RDNA3 (Navi 32: RX 7700 XT / 7800 XT / W7700)
            "7460" | "7461" | "7470" | "747E" | "747F" => Some("gfx1101"),
            // RDNA3 (Navi 33: RX 7600 / 7600 XT / 7700S)
            "7480" | "7483" | "7489" => Some("gfx1102"),
            // RDNA3 APUs (Phoenix / Hawk Point / Strix Point / Strix Halo)
            "15BF" | "15C8" | "1900" => Some("gfx1103"),
            "150E" => Some("gfx1150"),
            "1586" => Some("gfx1151"),
            // RDNA4 (Navi 48: RX 9070 / 9070 XT; Navi 44: RX 9060 / 9060 XT)
            "7550" | "7551" => Some("gfx1201"),
            "7590" | "7591" => Some("gfx1200"),
            _ => None,
        };
        if mapped.is_some() {
            return mapped;
        }
    }

    let lower = name.to_ascii_lowercase();
    if !lower.contains("radeon") && !lower.contains("amd") && !lower.contains("instinct") {
        return None;
    }
    if lower.contains("9070") {
        Some("gfx1201")
    } else if lower.contains("9060") {
        Some("gfx1200")
    } else if lower.contains("7900") || lower.contains("w7900") || lower.contains("w7800") {
        Some("gfx1100")
    } else if lower.contains("7800") || lower.contains("7700") || lower.contains("w7700") {
        Some("gfx1101")
    } else if lower.contains("7600") || lower.contains("w7600") || lower.contains("w7500") {
        Some("gfx1102")
    } else if lower.contains("8060s") || lower.contains("8050s") || lower.contains("strix halo") {
        Some("gfx1151")
    } else if lower.contains("890m") || lower.contains("880m") {
        Some("gfx1150")
    } else if lower.contains("780m") || lower.contains("760m") || lower.contains("740m") {
        Some("gfx1103")
    } else if lower.contains("6950") || lower.contains("6900") || lower.contains("6800") || lower.contains("w6800") {
        Some("gfx1030")
    } else if lower.contains("6750") || lower.contains("6700") {
        Some("gfx1031")
    } else if lower.contains("6650") || lower.contains("6600") || lower.contains("w6600") {
        Some("gfx1032")
    } else if lower.contains("6500") || lower.contains("6400") || lower.contains("w6400") {
        Some("gfx1034")
    } else if lower.contains("5700") || lower.contains("5600") {
        Some("gfx1010")
    } else if lower.contains("5500") || lower.contains("5300") {
        Some("gfx1012")
    } else {
        None
    }
}

/// Parse PowerShell `TotalVisibleMemorySize,FreePhysicalMemory` (KiB) output into `(total_mib, avail_mib)`.
pub fn parse_windows_memory_output(text: &str) -> Option<(u64, u64)> {
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || !trimmed.chars().next()?.is_ascii_digit() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split(',').map(|s| s.trim()).collect();
        if parts.len() >= 2 {
            let total_kib: u64 = parts[0].parse().ok()?;
            let free_kib: u64 = parts[1].parse().ok()?;
            if total_kib > 0 {
                return Some((total_kib / 1024, free_kib / 1024));
            }
        }
    }
    None
}

/// Parse `vm_stat` output on macOS to compute available RAM in MiB given `total_bytes`.
pub fn parse_macos_vm_stat(text: &str, total_bytes: u64) -> (u64, u64) {
    let total_mib = total_bytes / (1024 * 1024);
    let mut page_size = 16384u64;
    let mut free_pages = 0u64;
    let mut inactive_pages = 0u64;
    let mut speculative_pages = 0u64;
    let mut purgeable_pages = 0u64;

    for line in text.lines() {
        if let Some(idx) = line.find("page size of ") {
            let rest = &line[idx + "page size of ".len()..];
            if let Some(num_str) = rest.split_whitespace().next() {
                if let Ok(ps) = num_str.parse::<u64>() {
                    page_size = ps;
                }
            }
            continue;
        }
        let Some((k, v)) = line.split_once(':') else {
            continue;
        };
        let val = v.trim().trim_end_matches('.').parse::<u64>().unwrap_or(0);
        match k.trim() {
            "Pages free" => free_pages = val,
            "Pages inactive" => inactive_pages = val,
            "Pages speculative" => speculative_pages = val,
            "Pages purgeable" => purgeable_pages = val,
            _ => {}
        }
    }
    let avail_bytes = (free_pages + inactive_pages + speculative_pages + purgeable_pages)
        .saturating_mul(page_size);
    let avail_mib = if avail_bytes > 0 {
        (avail_bytes / (1024 * 1024)).min(total_mib)
    } else {
        total_mib / 2
    };
    (total_mib, avail_mib)
}

/// Parse `hipInfo` output (Windows HIP SDK / Linux ROCm) into AMD `GpuDevice` entries.
pub fn parse_hipinfo_output(text: &str) -> Vec<GpuDevice> {
    let mut out = Vec::new();
    let mut cur_idx: Option<usize> = None;
    let mut cur_name = String::new();
    let mut cur_arch = String::new();
    let mut cur_vram_gb = 0.0f64;

    let flush = |out: &mut Vec<GpuDevice>,
                 cur_idx: &mut Option<usize>,
                 cur_name: &mut String,
                 cur_arch: &mut String,
                 cur_vram_gb: &mut f64| {
        if let Some(idx) = cur_idx.take() {
            let arch = cur_arch
                .split(':')
                .next()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            let name = if cur_name.trim().is_empty() {
                if arch.is_empty() {
                    "AMD Radeon GPU".to_string()
                } else {
                    format!("AMD Radeon ({arch})")
                }
            } else {
                cur_name.trim().to_string()
            };
            let vram = (*cur_vram_gb * 10.0).round() / 10.0;
            if !arch.is_empty() || vram > 0.0 {
                let is_apu = matches!(
                    arch.as_str(),
                    "gfx1103" | "gfx1150" | "gfx1151" | "gfx1035" | "gfx1036"
                );
                out.push(GpuDevice {
                    index: idx,
                    name,
                    vendor: "amd".to_string(),
                    arch,
                    vram_gb: vram,
                    usable: vram >= 4.0,
                    uma: Some(is_apu),
                    integrated: Some(is_apu && *cur_vram_gb < 8.0),
                    drives_display: None,
                    reservation_driver: None,
                    speed: None,
                });
            }
            cur_name.clear();
            cur_arch.clear();
            *cur_vram_gb = 0.0;
        }
    };

    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("device#") {
            flush(
                &mut out,
                &mut cur_idx,
                &mut cur_name,
                &mut cur_arch,
                &mut cur_vram_gb,
            );
            cur_idx = rest.trim().parse::<usize>().ok();
            continue;
        }
        let Some((k, v)) = trimmed.split_once(':') else {
            continue;
        };
        let key = k.trim().to_ascii_lowercase();
        let val = v.trim();
        match key.as_str() {
            "name" => cur_name = val.to_string(),
            "gcnarchname" => cur_arch = val.to_string(),
            "totalglobalmem" => {
                let num = val
                    .split_whitespace()
                    .next()
                    .and_then(|n| n.parse::<f64>().ok())
                    .unwrap_or(0.0);
                let upper = val.to_ascii_uppercase();
                cur_vram_gb = if upper.contains("GB") || upper.contains("GIB") {
                    num
                } else if upper.contains("MB") || upper.contains("MIB") {
                    num / 1024.0
                } else if num > 1_000_000.0 {
                    num / (1024.0 * 1024.0 * 1024.0)
                } else {
                    num
                };
            }
            _ => {}
        }
    }
    flush(
        &mut out,
        &mut cur_idx,
        &mut cur_name,
        &mut cur_arch,
        &mut cur_vram_gb,
    );
    out
}

/// Parse pipe-delimited Windows PowerShell `Win32_VideoController` lines:
/// `Name|PNPDeviceID|Bytes`
pub fn parse_windows_gpu_lines(text: &str) -> Vec<GpuDevice> {
    let mut out = Vec::new();
    let mut idx = 0usize;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parts: Vec<&str> = trimmed.split('|').map(|s| s.trim()).collect();
        if parts.len() < 3 {
            continue;
        }
        let name = parts[0];
        let pnp = parts[1];
        let bytes: u64 = parts[2].parse().unwrap_or(0);
        if name.is_empty() {
            continue;
        }
        let upper_pnp = pnp.to_ascii_uppercase();
        let lower_name = name.to_ascii_lowercase();
        if lower_name.contains("microsoft basic") || lower_name.contains("virtual") {
            continue;
        }
        let vram_gb = ((bytes as f64 / (1024.0 * 1024.0 * 1024.0)) * 10.0).round() / 10.0;
        let (vendor, arch) = if upper_pnp.contains("VEN_1002") || lower_name.contains("amd") || lower_name.contains("radeon") {
            let gfx = amd_pci_or_name_to_gfx(pnp, name).unwrap_or("");
            ("amd".to_string(), gfx.to_string())
        } else if upper_pnp.contains("VEN_10DE") || lower_name.contains("nvidia") || lower_name.contains("geforce") || lower_name.contains("rtx") {
            ("nvidia".to_string(), "sm_86".to_string())
        } else if upper_pnp.contains("VEN_8086") || lower_name.contains("intel") {
            ("intel".to_string(), "sycl".to_string())
        } else {
            continue;
        };
        let is_apu = vendor == "amd"
            && matches!(
                arch.as_str(),
                "gfx1103" | "gfx1150" | "gfx1151" | "gfx1035" | "gfx1036"
            );
        out.push(GpuDevice {
            index: idx,
            name: name.to_string(),
            vendor,
            arch,
            vram_gb,
            usable: vram_gb >= 4.0,
            uma: Some(is_apu),
            integrated: Some(is_apu && vram_gb < 8.0),
            drives_display: None,
            reservation_driver: None,
            speed: None,
        });
        idx += 1;
    }
    out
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
    #[cfg(windows)]
    {
        if let Ok(out) = Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "$o = Get-CimInstance Win32_OperatingSystem; Write-Output \"$($o.TotalVisibleMemorySize),$($o.FreePhysicalMemory)\"",
            ])
            .output()
        {
            if out.status.success() {
                if let Some(pair) = parse_windows_memory_output(&String::from_utf8_lossy(&out.stdout)) {
                    return pair;
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(mem_out) = Command::new("sysctl").args(["-n", "hw.memsize"]).output() {
            if mem_out.status.success() {
                if let Ok(total_bytes) = String::from_utf8_lossy(&mem_out.stdout).trim().parse::<u64>() {
                    if total_bytes > 0 {
                        let vm_text = Command::new("vm_stat")
                            .output()
                            .ok()
                            .filter(|o| o.status.success())
                            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
                            .unwrap_or_default();
                        return parse_macos_vm_stat(&vm_text, total_bytes);
                    }
                }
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
    let mut name = String::from(if cfg!(target_arch = "aarch64") {
        "ARM64 CPU"
    } else {
        "x86_64 CPU"
    });
    let mut physical_cores: Option<usize> = None;

    #[cfg(target_os = "linux")]
    {
        let mut physical_pairs = HashSet::new();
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
                        "model name" if !v.is_empty() && name == "x86_64 CPU" => {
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
        if !physical_pairs.is_empty() {
            physical_cores = Some(physical_pairs.len());
        }
    }

    #[cfg(windows)]
    {
        if let Ok(out) = Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "$p = Get-CimInstance Win32_Processor | Select-Object -First 1; Write-Output \"$($p.Name)|$($p.NumberOfCores)\"",
            ])
            .output()
        {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout);
                if let Some((n, c)) = text.trim().split_once('|') {
                    if !n.trim().is_empty() {
                        name = n.trim().to_string();
                    }
                    if let Ok(cores) = c.trim().parse::<usize>() {
                        if cores > 0 {
                            physical_cores = Some(cores);
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
        {
            if out.status.success() {
                let brand = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !brand.is_empty() {
                    name = brand;
                }
            }
        }
        if let Ok(out) = Command::new("sysctl").args(["-n", "hw.physicalcpu"]).output() {
            if out.status.success() {
                if let Ok(cores) = String::from_utf8_lossy(&out.stdout).trim().parse::<usize>() {
                    if cores > 0 {
                        physical_cores = Some(cores);
                    }
                }
            }
        }
    }

    let cores = physical_cores.unwrap_or_else(|| (threads / 2).max(1));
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

fn probe_hipinfo() -> Vec<GpuDevice> {
    let bin = if cfg!(windows) { "hipInfo.exe" } else { "hipInfo" };
    let Ok(output) = Command::new(bin).output() else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    parse_hipinfo_output(&String::from_utf8_lossy(&output.stdout))
}

#[cfg(windows)]
fn probe_windows_gpus() -> Vec<GpuDevice> {
    // Query Win32_VideoController and also read 64-bit HardwareInformation.qwMemorySize
    // from the display class registry key so >4 GiB cards (RX 6600 8GB, RX 7900 XTX 24GB)
    // report true VRAM instead of the 32-bit AdapterRAM overflow.
    let ps = r#"
$reg = @{}
Get-ItemProperty 'HKLM:\SYSTEM\ControlSet001\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\0*' -ErrorAction SilentlyContinue | ForEach-Object {
  $desc = $_.DriverDesc
  $qw = $_.'HardwareInformation.qwMemorySize'
  if ($desc -and $qw) { $reg[$desc] = [uint64]$qw }
}
Get-CimInstance Win32_VideoController | ForEach-Object {
  $bytes = [uint64]$_.AdapterRAM
  if ($reg.ContainsKey($_.Name) -and $reg[$_.Name] -gt $bytes) { $bytes = $reg[$_.Name] }
  Write-Output "$($_.Name)|$($_.PNPDeviceID)|$bytes"
}
"#;
    let Ok(out) = Command::new("powershell")
        .args(["-NoProfile", "-Command", ps])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    parse_windows_gpu_lines(&String::from_utf8_lossy(&out.stdout))
}

#[cfg(target_os = "macos")]
fn probe_macos_metal_gpus(total_ram_mib: u64, cpu_name: &str) -> Vec<GpuDevice> {
    if !cfg!(target_arch = "aarch64") && !cpu_name.to_ascii_lowercase().contains("apple") {
        return Vec::new();
    }
    let vram_gb = ((total_ram_mib as f64 / 1024.0) * 0.75 * 10.0).round() / 10.0;
    vec![GpuDevice {
        index: 0,
        name: if cpu_name.to_ascii_lowercase().contains("apple") {
            format!("{cpu_name} GPU")
        } else {
            "Apple Silicon GPU".to_string()
        },
        vendor: "apple".to_string(),
        arch: "metal".to_string(),
        vram_gb,
        usable: vram_gb >= 4.0,
        uma: Some(true),
        integrated: Some(false),
        drives_display: Some(true),
        reservation_driver: None,
        speed: None,
    }]
}

#[cfg(target_os = "linux")]
fn probe_linux_intel_drm(sysfs_root: &Path) -> Vec<GpuDevice> {
    let drm_dir = sysfs_root.join("class/drm");
    let Ok(entries) = fs::read_dir(&drm_dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut idx = 0usize;
    for entry in entries.flatten() {
        let fname = entry.file_name().to_string_lossy().to_string();
        if !fname.starts_with("renderD") {
            continue;
        }
        let dev = entry.path().join("device");
        let vendor = fs::read_to_string(dev.join("vendor"))
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase();
        if vendor != "0x8086" {
            continue;
        }
        let vram_bytes: u64 = fs::read_to_string(dev.join("lmem_total_bytes"))
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0);
        let vram_gb = ((vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) * 10.0).round() / 10.0;
        let name = fs::read_to_string(dev.join("product_name"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Intel Arc / Xe GPU".to_string());
        out.push(GpuDevice {
            index: idx,
            name,
            vendor: "intel".to_string(),
            arch: "sycl".to_string(),
            vram_gb,
            usable: vram_gb >= 4.0,
            uma: Some(vram_bytes == 0),
            integrated: Some(vram_bytes == 0),
            drives_display: None,
            reservation_driver: None,
            speed: None,
        });
        idx += 1;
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

    #[allow(unused_mut)]
    let mut nvidia = probe_nvidia_smi();
    let mut amd = probe_linux_amd_kfd(Path::new("/sys"), total_mib);
    #[allow(unused_mut)]
    let mut intel: Vec<GpuDevice> = Vec::new();
    #[allow(unused_mut)]
    let mut apple: Vec<GpuDevice> = Vec::new();

    if amd.is_empty() {
        amd = probe_hipinfo();
    }

    #[cfg(windows)]
    {
        let win_gpus = probe_windows_gpus();
        for g in win_gpus {
            match g.vendor.as_str() {
                "amd" if amd.is_empty() => amd.push(g),
                "nvidia" if nvidia.is_empty() => nvidia.push(g),
                "intel" => intel.push(g),
                _ => {}
            }
        }
        // Re-index each vendor bucket cleanly.
        for (i, g) in amd.iter_mut().enumerate() {
            g.index = i;
        }
        for (i, g) in nvidia.iter_mut().enumerate() {
            g.index = i;
        }
        for (i, g) in intel.iter_mut().enumerate() {
            g.index = i;
        }
    }

    #[cfg(target_os = "macos")]
    {
        apple = probe_macos_metal_gpus(total_mib, &cpu.name);
    }

    #[cfg(target_os = "linux")]
    {
        if nvidia.is_empty() && amd.is_empty() {
            intel = probe_linux_intel_drm(Path::new("/sys"));
        }
    }

    // Filter out tiny integrated iGPUs when a discrete >8 GB card of the same vendor is present.
    if amd.iter().any(|g| g.vram_gb >= 8.0 && g.integrated != Some(true)) {
        for g in &mut amd {
            if g.integrated == Some(true) && g.vram_gb < 4.0 {
                g.usable = false;
            }
        }
    }

    let (engine_vendor, backend, gpus) = if forced == "cpu" {
        ("cpu".to_string(), "cpu".to_string(), Vec::new())
    } else if forced == "metal" || (!apple.is_empty() && forced.is_empty()) {
        ("apple".to_string(), "metal".to_string(), apple)
    } else if forced == "cuda" || (!nvidia.is_empty() && !matches!(forced.as_str(), "hip" | "sycl")) {
        ("nvidia".to_string(), "cuda".to_string(), {
            nvidia.extend(amd);
            nvidia.extend(intel);
            nvidia
        })
    } else if !amd.is_empty() || forced == "hip" {
        ("amd".to_string(), "hip".to_string(), {
            amd.extend(nvidia);
            amd.extend(intel);
            amd
        })
    } else if !intel.is_empty() || forced == "sycl" {
        ("intel".to_string(), "sycl".to_string(), intel)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_rx_6600_and_rdna_pci_ids_to_gfx_targets() {
        assert_eq!(
            amd_pci_or_name_to_gfx("PCI\\VEN_1002&DEV_73FF&SUBSYS_00001002", "AMD Radeon RX 6600"),
            Some("gfx1032")
        );
        assert_eq!(
            amd_pci_or_name_to_gfx("", "AMD Radeon RX 6600"),
            Some("gfx1032")
        );
        assert_eq!(
            amd_pci_or_name_to_gfx("PCI\\VEN_1002&DEV_744C", "AMD Radeon RX 7900 XTX"),
            Some("gfx1100")
        );
        assert_eq!(
            amd_pci_or_name_to_gfx("PCI\\VEN_1002&DEV_7550", "AMD Radeon RX 9070 XT"),
            Some("gfx1201")
        );
        assert!(is_supported_hip_arch("gfx1032"));
        assert!(is_supported_hip_arch("gfx1100:xnack-"));
        assert!(is_supported_hip_arch("gfx1201"));
    }

    #[test]
    fn parses_windows_gpu_and_memory_outputs() {
        let gpus = parse_windows_gpu_lines(
            "AMD Radeon RX 6600|PCI\\VEN_1002&DEV_73FF&REV_C7|8589934592\nMicrosoft Basic Render Driver|ROOT\\BASIC|0\n",
        );
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].vendor, "amd");
        assert_eq!(gpus[0].arch, "gfx1032");
        assert_eq!(gpus[0].vram_gb, 8.0);
        assert!(gpus[0].usable);

        let mem = parse_windows_memory_output("33554432,16777216\n").unwrap();
        assert_eq!(mem, (32768, 16384));
    }

    #[test]
    fn parses_hipinfo_rx_6600_output() {
        let sample = "\
device#0
Name:                   AMD Radeon RX 6600
totalGlobalMem:         7.98 GB
gcnArchName:            gfx1032
";
        let gpus = parse_hipinfo_output(sample);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].arch, "gfx1032");
        assert_eq!(gpus[0].vram_gb, 8.0);
        assert!(gpus[0].usable);
    }
}
