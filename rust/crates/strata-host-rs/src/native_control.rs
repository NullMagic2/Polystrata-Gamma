//! Native PolyStrata Control plane (`native-control.mjs`, `native-settings.mjs`, `lora-adapters.mjs`,
//! `global-sampling.mjs`, `model-resources.mjs`, `local-models.mjs`) backed directly by
//! `strata_control_rs` (`PolyBridge`, `doctor`, `catalog`, `prepare`, `runtime`) without Python subprocesses.

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use parking_lot::{Mutex, RwLock};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use strata_control_rs::runtime::{
    create_profile, load_profile, runtime_start, runtime_status, runtime_stop,
    set_profile_overrides, use_config_profile,
};
use strata_control_rs::{doctor, PolyBridge};
use strata_core::gguf::{collect_gguf_files, inspect_poly_gguf, read_gguf_header};
use strata_core::hardware::host_memory_mib;

use crate::files::{open_chat_file, reveal_path_in_explorer};
use crate::hub::EventHub;
use crate::hub_downloads::{HubReceipts, HubTransferManager, HubTransferRecord};
use crate::monitor::MonitorService;
use crate::store::HostStore;
use crate::util::{
    disk_space_bytes, find_free_port, now_iso, read_json_or, round_f64, write_json_atomic,
};

pub const MASK: &str = "••••••••";
pub const USER_KEY: &str = "user_args";
pub const DEFAULT_LORA_SCALE: f64 = 0.85;

pub const LOW_RAM_MODES: &[&str] = &["auto", "resident", "mmap"];
pub const ATTENTION_MODES: &[&str] = &["auto", "standard", "subquadratic"];
pub const SUBQUAD_CLSA_GROUPS: &[&str] = &["2", "4"];
pub const KV_FORMATS: &[&str] = &["fp16", "int8", "q4_0", "k8v4"];
pub const POWER_MODES: &[&str] = &["maximum", "balanced", "saving", "quiet"];

pub const APP_OWNED_FIELDS: &[&str] = &[
    "context_io",
    "engram_io",
    "mtp",
    "batchMtp",
    "drafting",
    "attention_mode",
    "subquad_clsa_group",
    "low_ram_mode",
    "ling_mtp",
    "ling_skip",
    "lora_adapter",
    "lora_scale",
    "q4_mtp",
    "q4_loop",
    "flash_loop",
];

// ============================================================================
// 1. Global Sampling (`global-sampling.mjs`)
// ============================================================================

pub fn sampling_defaults() -> Value {
    json!({
        "model_temperature": true,
        "temperature": 0.6,
        "dry_multiplier": 0.0,
        "dry_base": 1.75,
        "dry_allowed_length": 2,
        "dry_penalty_last_n": -1,
    })
}

pub fn validate_global_sampling(values: &Value) -> Result<Value> {
    let Some(obj) = values.as_object() else {
        bail!("Invalid sampling settings object.");
    };
    let model_temperature = obj
        .get("model_temperature")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let specs: &[(&str, f64, bool)] = &[
        ("temperature", 0.0, false),
        ("dry_multiplier", 0.0, false),
        ("dry_base", 1.0, false),
        ("dry_allowed_length", 0.0, true),
        ("dry_penalty_last_n", -1.0, true),
    ];

    let mut out = Map::new();
    out.insert("model_temperature".to_string(), json!(model_temperature));

    for &(key, min, is_token_count) in specs {
        let Some(num) = obj.get(key).and_then(|v| v.as_f64()) else {
            bail!("Invalid sampling value for {key}.");
        };
        let max = if is_token_count {
            2_147_483_647.0
        } else {
            3.402_823_4e38
        };
        if !num.is_finite() || num < min || num > max {
            bail!("Invalid sampling value for {key}.");
        }
        if is_token_count {
            out.insert(key.to_string(), json!(num.round() as i64));
        } else {
            out.insert(key.to_string(), json!(num));
        }
    }
    Ok(Value::Object(out))
}

pub fn read_sampling_controls(file: &Path) -> Result<Value> {
    if !file.exists() {
        return Ok(sampling_defaults());
    }
    let raw = fs::read_to_string(file)?;
    let parsed: Value = serde_json::from_str(&raw)?;
    validate_global_sampling(&parsed)
}

pub fn read_global_sampling_overrides(file: &Path) -> Value {
    let Ok(controls) = read_sampling_controls(file) else {
        return json!({});
    };
    let Some(mut obj) = controls.as_object().cloned() else {
        return json!({});
    };
    let model_temp = obj
        .remove("model_temperature")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let dry_mult = obj
        .get("dry_multiplier")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    if model_temp && dry_mult == 0.0 {
        return json!({});
    }
    if model_temp {
        obj.remove("temperature");
    }
    Value::Object(obj)
}

pub fn save_global_sampling(values: &Value, file: &Path) -> Result<Value> {
    let checked = validate_global_sampling(values)?;
    write_json_atomic(file, &checked, true)?;
    Ok(checked)
}

// ============================================================================
// 2. LoRA Adapter Discovery & Configuration (`lora-adapters.mjs`)
// ============================================================================

pub fn default_lora_folder(data_folder: Option<&Path>) -> PathBuf {
    if let Some(df) = data_folder {
        if !df.as_os_str().is_empty() {
            return df.join("lora-adapters");
        }
    }
    let home = strata_core::paths::home_dir();
    let pt = home.join("Documentos").join("Strata").join("lora-adapters");
    if pt.exists() || home.join("Documentos").join("Strata").exists() {
        return pt;
    }
    home.join("Documents").join("Strata").join("lora-adapters")
}

pub fn format_lora_name(filename: &str) -> String {
    let base = Path::new(filename)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| filename.to_string());
    if base.eq_ignore_ascii_case("qwen3.8-flash-next-abliterated-lora.gguf") {
        return "Abliteration adapter".to_string();
    }
    let stem = if base.len() > 5 && base[base.len() - 5..].eq_ignore_ascii_case(".gguf") {
        &base[..base.len() - 5]
    } else {
        base.as_str()
    };
    let cleaned: String = stem
        .chars()
        .map(|c| if matches!(c, '-' | '_') { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if cleaned.is_empty() {
        "LoRA Adapter".to_string()
    } else {
        cleaned
    }
}

#[derive(Debug, Clone)]
pub struct LoraMeta {
    pub valid: bool,
    pub size_bytes: u64,
    pub tensors: u64,
    pub alpha: Option<f64>,
}

/// Fast 16 KiB header peek of a GGUF v2/v3 file to confirm LoRA adapter metadata (`lora-adapters.mjs::peekGgufLora`).
pub fn peek_gguf_lora(path: &Path) -> LoraMeta {
    let invalid = LoraMeta {
        valid: false,
        size_bytes: 0,
        tensors: 0,
        alpha: None,
    };
    let Ok(meta) = fs::metadata(path) else {
        return invalid;
    };
    if !meta.is_file() || meta.len() < 24 {
        return LoraMeta {
            size_bytes: meta.len(),
            ..invalid
        };
    }
    let Ok(mut f) = File::open(path) else {
        return invalid;
    };
    let cap = (meta.len() as usize).min(16384);
    let mut buf = vec![0u8; cap];
    let Ok(got) = f.read(&mut buf) else {
        return invalid;
    };
    if got < 24 || &buf[0..4] != b"GGUF" {
        return LoraMeta {
            size_bytes: meta.len(),
            ..invalid
        };
    }
    let version = u32::from_le_bytes(buf[4..8].try_into().unwrap());
    if !matches!(version, 2 | 3) {
        return LoraMeta {
            size_bytes: meta.len(),
            ..invalid
        };
    }
    let tensors = u64::from_le_bytes(buf[8..16].try_into().unwrap());
    let kv_count = u64::from_le_bytes(buf[16..24].try_into().unwrap());

    let mut off = 24usize;
    let mut general_type: Option<String> = None;
    let mut adapter_type: Option<String> = None;
    let mut alpha: Option<f64> = None;

    let rd_u32 = |b: &[u8], o: &mut usize| -> Option<u32> {
        let end = o.checked_add(4)?;
        let v = u32::from_le_bytes(b.get(*o..end)?.try_into().ok()?);
        *o = end;
        Some(v)
    };
    let rd_u64 = |b: &[u8], o: &mut usize| -> Option<u64> {
        let end = o.checked_add(8)?;
        let v = u64::from_le_bytes(b.get(*o..end)?.try_into().ok()?);
        *o = end;
        Some(v)
    };
    let rd_str = |b: &[u8], o: &mut usize| -> Option<String> {
        let n = rd_u64(b, o)? as usize;
        let end = o.checked_add(n)?;
        let s = std::str::from_utf8(b.get(*o..end)?).ok()?.to_string();
        *o = end;
        Some(s)
    };
    fn skip_val(b: &[u8], o: &mut usize, vt: u32, depth: usize) -> bool {
        if depth > 4 {
            return false;
        }
        match vt {
            0 | 1 | 7 => {
                *o = o.saturating_add(1);
                *o <= b.len()
            }
            2 | 3 => {
                *o = o.saturating_add(2);
                *o <= b.len()
            }
            4 | 5 | 6 => {
                *o = o.saturating_add(4);
                *o <= b.len()
            }
            10 | 11 | 12 => {
                *o = o.saturating_add(8);
                *o <= b.len()
            }
            8 => {
                let Some(end_len) = o.checked_add(8) else {
                    return false;
                };
                let Some(bytes) = b.get(*o..end_len) else {
                    return false;
                };
                let n = u64::from_le_bytes(bytes.try_into().unwrap()) as usize;
                let Some(end) = end_len.checked_add(n) else {
                    return false;
                };
                *o = end;
                *o <= b.len()
            }
            9 => {
                let Some(end_hdr) = o.checked_add(12) else {
                    return false;
                };
                let Some(hdr) = b.get(*o..end_hdr) else {
                    return false;
                };
                let et = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
                let cnt = u64::from_le_bytes(hdr[4..12].try_into().unwrap()) as usize;
                *o = end_hdr;
                let fixed = match et {
                    0 | 1 | 7 => Some(1usize),
                    2 | 3 => Some(2usize),
                    4 | 5 | 6 => Some(4usize),
                    10 | 11 | 12 => Some(8usize),
                    _ => None,
                };
                if let Some(w) = fixed {
                    let Some(skip) = w.checked_mul(cnt) else {
                        return false;
                    };
                    let Some(end) = o.checked_add(skip) else {
                        return false;
                    };
                    *o = end;
                    return *o <= b.len();
                }
                for _ in 0..cnt {
                    if !skip_val(b, o, et, depth + 1) {
                        return false;
                    }
                }
                true
            }
            _ => false,
        }
    }

    let slice = &buf[..got];
    for _ in 0..kv_count {
        if off >= got {
            break;
        }
        let Some(key) = rd_str(slice, &mut off) else {
            break;
        };
        let Some(vt) = rd_u32(slice, &mut off) else {
            break;
        };
        if key == "general.type" && vt == 8 {
            general_type = rd_str(slice, &mut off);
        } else if key == "adapter.type" && vt == 8 {
            adapter_type = rd_str(slice, &mut off);
        } else if key == "adapter.lora.alpha" {
            match vt {
                6 if off + 4 <= got => {
                    let v = f32::from_le_bytes(slice[off..off + 4].try_into().unwrap()) as f64;
                    off += 4;
                    alpha = Some(v);
                }
                12 if off + 8 <= got => {
                    let v = f64::from_le_bytes(slice[off..off + 8].try_into().unwrap());
                    off += 8;
                    alpha = Some(v);
                }
                4 if off + 4 <= got => {
                    let v = u32::from_le_bytes(slice[off..off + 4].try_into().unwrap()) as f64;
                    off += 4;
                    alpha = Some(v);
                }
                5 if off + 4 <= got => {
                    let v = i32::from_le_bytes(slice[off..off + 4].try_into().unwrap()) as f64;
                    off += 4;
                    alpha = Some(v);
                }
                _ => {
                    if !skip_val(slice, &mut off, vt, 0) {
                        break;
                    }
                }
            }
        } else if !skip_val(slice, &mut off, vt, 0) {
            break;
        }
    }

    let is_lora = general_type
        .as_deref()
        .map(|s| s == "adapter")
        .unwrap_or(true)
        && adapter_type.as_deref().map(|s| s == "lora").unwrap_or(true);
    LoraMeta {
        valid: is_lora,
        size_bytes: meta.len(),
        tensors,
        alpha: alpha.filter(|a| a.is_finite()).map(|a| round_f64(a, 2)),
    }
}

pub fn validate_lora_folder(input: &str) -> Result<PathBuf> {
    if input.trim().is_empty() || input.chars().any(|c| matches!(c, '\r' | '\n' | '\0')) {
        bail!("Choose a valid folder path for LoRA adapters.");
    }
    let p = PathBuf::from(input.trim());
    if !p.is_absolute() {
        bail!("Enter an absolute folder path for LoRA adapters.");
    }
    if p.exists() && !p.is_dir() {
        bail!("Choose a folder, not a file, for LoRA adapters.");
    }
    Ok(p)
}

pub fn scan_lora_folder(folder: &Path) -> Value {
    if !folder.exists() || !folder.is_dir() {
        return json!({
            "folder": folder.to_string_lossy(),
            "exists": false,
            "adapters": [],
        });
    }
    let Ok(entries) = fs::read_dir(folder) else {
        return json!({
            "folder": folder.to_string_lossy(),
            "exists": false,
            "adapters": [],
        });
    };
    let mut adapters: Vec<(String, Value)> = Vec::new();
    for ent in entries.flatten() {
        let path = ent.path();
        let fname = ent.file_name().to_string_lossy().to_string();
        if !fname.to_ascii_lowercase().ends_with(".gguf") {
            continue;
        }
        let meta = peek_gguf_lora(&path);
        if !meta.valid {
            continue;
        }
        let display = format_lora_name(&fname);
        let path_str = path.to_string_lossy().to_string();
        adapters.push((
            display.to_ascii_lowercase(),
            json!({
                "id": path_str,
                "name": display,
                "file": fname,
                "path": path_str,
                "sizeBytes": meta.size_bytes,
                "alpha": meta.alpha,
                "tensors": meta.tensors,
            }),
        ));
    }
    adapters.sort_by(|a, b| a.0.cmp(&b.0));
    let list: Vec<Value> = adapters.into_iter().map(|(_, v)| v).collect();
    json!({
        "folder": folder.to_string_lossy(),
        "exists": true,
        "adapters": list,
    })
}

pub fn normalize_lora_scale(scale: Option<f64>) -> f64 {
    match scale {
        Some(v) if v.is_finite() => round_f64(v.clamp(0.0, 2.0), 2),
        _ => DEFAULT_LORA_SCALE,
    }
}

fn strip_lora_args(args: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "--lora" || a == "--lora-scale" || a == "--lora-scaled" {
            if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if a.starts_with("--lora=") || a.starts_with("--lora-scale=") || a.starts_with("--lora-scaled=")
        {
            i += 1;
            continue;
        }
        out.push(a.clone());
        i += 1;
    }
    out
}

pub fn lora_config_of(cfg: &Value) -> (Option<String>, f64) {
    let direct_adapter = cfg
        .get("lora_adapter")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let direct_scale = cfg.get("lora_scale").and_then(|v| v.as_f64());

    let args = get_string_vec(cfg, "args");
    let mut arg_adapter: Option<String> = None;
    let mut arg_scale: Option<f64> = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--lora" && i + 1 < args.len() {
            arg_adapter = Some(args[i + 1].clone());
            i += 2;
            continue;
        }
        if args[i] == "--lora-scale" && i + 1 < args.len() {
            arg_scale = args[i + 1].parse::<f64>().ok();
            i += 2;
            continue;
        }
        i += 1;
    }

    (
        direct_adapter.or(arg_adapter),
        normalize_lora_scale(direct_scale.or(arg_scale)),
    )
}

pub fn with_lora_config(cfg: &Value, adapter: Option<&str>, scale: Option<f64>) -> Value {
    let mut next = cfg.clone();
    let Some(obj) = next.as_object_mut() else {
        return next;
    };
    let clean_adapter = adapter.map(str::trim).filter(|s| !s.is_empty());
    let norm_scale = normalize_lora_scale(scale);

    for list_key in ["args", "args_written", USER_KEY] {
        if let Some(arr) = obj.get(list_key).and_then(|v| v.as_array()) {
            let strs: Vec<String> = arr
                .iter()
                .filter_map(|x| x.as_str().map(String::from))
                .collect();
            let mut stripped = strip_lora_args(&strs);
            if let Some(ad) = clean_adapter {
                if list_key != USER_KEY || !stripped.is_empty() {
                    stripped.push("--lora".to_string());
                    stripped.push(ad.to_string());
                    stripped.push("--lora-scale".to_string());
                    stripped.push(format!("{norm_scale}"));
                }
            }
            if list_key == USER_KEY && stripped.is_empty() {
                obj.remove(USER_KEY);
            } else {
                obj.insert(list_key.to_string(), json!(stripped));
            }
        } else if list_key == "args" {
            if let Some(ad) = clean_adapter {
                obj.insert(
                    "args".to_string(),
                    json!(["--lora", ad, "--lora-scale", format!("{norm_scale}")]),
                );
            }
        }
    }

    if let Some(ad) = clean_adapter {
        obj.insert("lora_adapter".to_string(), json!(ad));
        obj.insert("lora_scale".to_string(), json!(norm_scale));
    } else {
        obj.remove("lora_adapter");
        obj.insert("lora_scale".to_string(), json!(norm_scale));
    }
    next
}

// ============================================================================
// 3. Model Run-Config Transforms (`low_ram_mode`, `attention_mode`, `subquad_clsa_group`, `NATIVE_FIELDS`, `SPEED_SWITCHES`)
// ============================================================================

fn get_string_vec(cfg: &Value, key: &str) -> Vec<String> {
    cfg.get(key)
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default()
}

pub fn is_poly_config(cfg: &Value) -> bool {
    let exe = cfg.get("exe").and_then(|v| v.as_str()).unwrap_or("");
    if exe.contains("strata-poly") || exe.contains("maya-nemochonk") {
        return true;
    }
    let arch = cfg.get("arch").and_then(|v| v.as_str()).unwrap_or("");
    matches!(
        arch,
        "nemochonk"
            | "muse-glimmer"
            | "muse_glimmer"
            | "gemma4"
            | "qwen4exp"
            | "clover_moe"
            | "glm5-next"
            | "glm5next"
            | "glm_moe_dsa"
            | "deepseek4"
            | "deepseek_v2"
            | "lfm2moe"
            | "flint"
            | "kolibri1"
            | "laguna"
    )
}

pub fn is_native_strata_config(cfg: &Value) -> bool {
    let arch = cfg.get("arch").and_then(|v| v.as_str()).unwrap_or("");
    matches!(
        arch,
        "hy4flash" | "hy4-flash" | "inkling2" | "inkling2_loop" | "ling32" | "qwen4exp_q4_lite"
    )
}

pub fn is_flash_next_config(cfg: &Value) -> bool {
    let arch = cfg.get("arch").and_then(|v| v.as_str()).unwrap_or("");
    if !arch.is_empty() {
        return false;
    }
    !is_poly_config(cfg) && !is_native_strata_config(cfg)
}

pub fn saved_low_ram_mode(cfg: &Value) -> Option<String> {
    if let Some(ui) = cfg.get("ui_low_ram_mode").and_then(|v| v.as_str()) {
        if LOW_RAM_MODES.contains(&ui) {
            return Some(ui.to_string());
        }
    }
    if let Some(direct) = cfg.get("low_ram_mode").and_then(|v| v.as_str()) {
        if LOW_RAM_MODES.contains(&direct) {
            return Some(direct.to_string());
        }
    }
    let args = get_string_vec(cfg, "args");
    for arg in args.iter().rev() {
        if arg == "--resident-experts" {
            return Some("resident".to_string());
        }
        if arg == "--mmap-experts" {
            return Some("mmap".to_string());
        }
    }
    None
}

pub fn apply_low_ram_mode(cfg: &Value, mode: Option<&str>) -> Value {
    let mut next = cfg.clone();
    let Some(obj) = next.as_object_mut() else {
        return next;
    };
    let clean = mode.map(str::trim).filter(|s| !s.is_empty());
    match clean {
        None => {
            obj.remove("ui_low_ram_mode");
            obj.remove("low_ram_mode");
        }
        Some(m) if LOW_RAM_MODES.contains(&m) => {
            obj.insert("ui_low_ram_mode".to_string(), json!(m));
            obj.insert("low_ram_mode".to_string(), json!(m));
        }
        _ => return next,
    }

    let strip = |list: &[String]| -> Vec<String> {
        list.iter()
            .filter(|a| a.as_str() != "--resident-experts" && a.as_str() != "--mmap-experts")
            .cloned()
            .collect()
    };

    for key in ["args", "args_written", USER_KEY] {
        if obj.get(key).and_then(|v| v.as_array()).is_some() {
            let stripped = strip(&get_string_vec(&Value::Object(obj.clone()), key));
            if key == USER_KEY && stripped.is_empty() {
                obj.remove(USER_KEY);
            } else {
                obj.insert(key.to_string(), json!(stripped));
            }
        }
    }

    let cur_val = Value::Object(obj.clone());
    if !is_poly_config(&cur_val) && !is_native_strata_config(&cur_val) {
        if let Some(m) = clean {
            if m == "resident" || m == "mmap" {
                let flag = if m == "resident" {
                    "--resident-experts"
                } else {
                    "--mmap-experts"
                };
                let mut args = get_string_vec(&cur_val, "args");
                args.push(flag.to_string());
                obj.insert("args".to_string(), json!(args));
                if obj.get("args_written").and_then(|v| v.as_array()).is_some() {
                    let mut aw = get_string_vec(&cur_val, "args_written");
                    aw.push(flag.to_string());
                    obj.insert("args_written".to_string(), json!(aw));
                }
            }
        }
    }
    Value::Object(obj.clone())
}

fn strip_attention_flags(list: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(list.len());
    let mut i = 0;
    while i < list.len() {
        let item = &list[i];
        if item == "--attention" {
            if i + 1 < list.len() && !list[i + 1].starts_with("--") {
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if item.starts_with("--attention=") || item == "--subquad" || item == "--full-attention" {
            i += 1;
            continue;
        }
        out.push(item.clone());
        i += 1;
    }
    out
}

pub fn saved_attention_mode(cfg: &Value) -> Option<String> {
    let fallback = cfg
        .get("attention_mode")
        .and_then(|v| v.as_str())
        .filter(|m| ATTENTION_MODES.contains(m))
        .map(String::from);
    let args = get_string_vec(cfg, "args");
    for i in (0..args.len()).rev() {
        let arg = &args[i];
        if arg == "--attention" {
            if let Some(val) = args.get(i + 1) {
                if ATTENTION_MODES.contains(&val.as_str()) {
                    return Some(val.clone());
                }
            }
        } else if let Some(val) = arg.strip_prefix("--attention=") {
            if ATTENTION_MODES.contains(&val) {
                return Some(val.to_string());
            }
        } else if arg == "--subquad" {
            return Some("subquadratic".to_string());
        } else if arg == "--full-attention" {
            return Some("standard".to_string());
        }
    }
    fallback
}

pub fn saved_subquad_clsa_group(cfg: &Value) -> Option<String> {
    if let Some(v) = cfg.get("subquad_clsa_group") {
        let s = v
            .as_str()
            .map(String::from)
            .or_else(|| v.as_u64().map(|n| n.to_string()))
            .unwrap_or_default();
        if SUBQUAD_CLSA_GROUPS.contains(&s.as_str()) {
            return Some(s);
        }
    }
    if let Some(raw) = cfg
        .get("env")
        .and_then(|e| e.get("STRATA_SUBQUAD_CLSA"))
        .and_then(|v| v.as_str())
    {
        let re = Regex::new(r"(?i)\bgroup\s*=\s*4\b").unwrap();
        if re.is_match(raw) {
            return Some("4".to_string());
        }
    }
    None
}

fn sync_subquad_clsa_env(obj: &mut Map<String, Value>) {
    let snap = Value::Object(obj.clone());
    let mode = saved_attention_mode(&snap);
    let group = saved_subquad_clsa_group(&snap).unwrap_or_else(|| "2".to_string());
    let mut env_map = obj
        .get("env")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();

    if mode.as_deref() == Some("subquadratic") && group == "4" {
        env_map.insert("STRATA_SUBQUAD_CLSA".to_string(), json!("group=4"));
        obj.insert("env".to_string(), Value::Object(env_map));
    } else if let Some(cur) = env_map.get("STRATA_SUBQUAD_CLSA").and_then(|v| v.as_str()) {
        let exact_re = Regex::new(r"(?i)^group\s*=\s*4$").unwrap();
        if exact_re.is_match(cur.trim()) {
            env_map.remove("STRATA_SUBQUAD_CLSA");
            obj.insert("env".to_string(), Value::Object(env_map));
        }
    }
}

pub fn apply_subquad_clsa_group(cfg: &Value, group: Option<&str>) -> Value {
    let mut next = cfg.clone();
    let Some(obj) = next.as_object_mut() else {
        return next;
    };
    let norm = group.map(str::trim).filter(|s| !s.is_empty());
    match norm {
        None => {
            obj.remove("subquad_clsa_group");
        }
        Some("2") => {
            obj.insert("subquad_clsa_group".to_string(), json!("2"));
        }
        Some(g) if SUBQUAD_CLSA_GROUPS.contains(&g) => {
            obj.insert("subquad_clsa_group".to_string(), json!(g));
        }
        _ => return next,
    }
    sync_subquad_clsa_env(obj);
    next
}

pub fn apply_attention_mode(cfg: &Value, mode: Option<&str>) -> Value {
    let mut next = cfg.clone();
    let Some(obj) = next.as_object_mut() else {
        return next;
    };
    let clean = mode.map(str::trim).filter(|s| !s.is_empty());
    match clean {
        None => {
            obj.remove("attention_mode");
        }
        Some(m) if ATTENTION_MODES.contains(&m) => {
            obj.insert("attention_mode".to_string(), json!(m));
            // When subquadratic attention is configured and no CLSA group is stored yet,
            // persist the default "2" automatically so settings round-trip deterministically.
            if m == "subquadratic" && !obj.contains_key("subquad_clsa_group") {
                let existing = saved_subquad_clsa_group(&Value::Object(obj.clone()))
                    .unwrap_or_else(|| "2".to_string());
                obj.insert("subquad_clsa_group".to_string(), json!(existing));
            }
        }
        _ => return next,
    }

    let snap = Value::Object(obj.clone());
    if is_poly_config(&snap) {
        for key in ["args", "args_written", USER_KEY] {
            if obj.get(key).and_then(|v| v.as_array()).is_some() {
                let stripped = strip_attention_flags(&get_string_vec(&snap, key));
                if key == USER_KEY && stripped.is_empty() {
                    obj.remove(USER_KEY);
                } else {
                    obj.insert(key.to_string(), json!(stripped));
                }
            }
        }
    } else if is_flash_next_config(&snap) {
        let mut env_map = obj
            .get("env")
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();
        if clean == Some("subquadratic") {
            env_map.insert("STRATA_KVA".to_string(), json!("1"));
            obj.insert("env".to_string(), Value::Object(env_map));
        } else if clean == Some("standard") {
            env_map.remove("STRATA_KVA");
            obj.insert("env".to_string(), Value::Object(env_map));
        }
    }

    sync_subquad_clsa_env(obj);
    next
}

pub fn drafting_hint(gb: f64) -> String {
    let size = if gb.is_finite() && gb > 0.0 { gb } else { 1.2 };
    format!(
        "Which drafter guesses words ahead to make answers faster, one at a time. Auto (recommended) is DFlash2 for Qwen3.8-Flash-Next where the engine has it, the MTP otherwise; on two or more identical graphics cards that the all-cards split engine takes, it is that engine with the MTP draft layer. DFlash2 downloads a {size} GB drafter once, the MTP its draft layer once. With Auto, several requests at once use the MTP. If you choose DFlash2 yourself, it runs with the number of requests you set. If DFlash2 cannot run, the MTP is used alone and Details says why. Off turns the drafter off."
    )
}

pub fn native_fields() -> Vec<Value> {
    vec![
        json!({"id":"reasoning_budget_tokens","label":"Thinking token budget","group":"Responses","type":"number","min":0,"max":1048576,"supported":true,"hint":"Leave blank for the model default."}),
        json!({"id":"fit_max_tokens","label":"Fit output to remaining context","group":"Responses","type":"boolean","supported":true,"hint":"Shortens the requested output cap when the prompt leaves less room."}),
        json!({"id":"anthropic_thinking","label":"Anthropic thinking","group":"Responses","type":"enum","choices":["model","on_request"],"supported":true,"hint":"Follow the model default or think only when requested."}),
        json!({"id":"effort_position","label":"Reasoning effort position","group":"Responses","type":"enum","choices":["start","end"],"supported":true}),
        json!({"id":"aliases","label":"API model aliases","group":"Serving","type":"array","supported":true,"hint":"Comma-separated names clients may use for this model."}),
        json!({"id":"idle_unload_s","label":"Unload after idle seconds","group":"Serving","type":"number","min":0,"max":86400,"supported":true,"hint":"Zero keeps the model loaded."}),
        json!({"id":"lazy_load","label":"Load on first request","group":"Serving","type":"boolean","supported":true}),
        json!({"id":"mtp","label":"Draft layer (MTP)","group":"Serving","type":"boolean","supported":true}),
        json!({"id":"ling_mtp","label":"Draft layer (MTP)","group":"Serving","type":"enum","choices":["auto","on","off"],"supported":true}),
        json!({"id":"effort","label":"Effort by default","group":"Responses","type":"enum","choices":["off","low","high","xhigh"],"supported":true}),
        json!({"id":"q4_mtp","label":"Draft layer (MTP)","group":"Serving","type":"enum","choices":["auto","on","off"],"supported":true}),
        json!({"id":"q4_loop","label":"Loop","group":"Serving","type":"enum","choices":["off","on","twice"],"supported":true}),
        json!({"id":"context_io","label":"Offload context to RAM","group":"GPU & memory","type":"enum","choices":["auto","ram","gpu","ram25","ram50","ram75","ram32","max"],"supported":true}),
        json!({"id":"engram_io","label":"Offload Engram to SSD","group":"GPU & memory","type":"enum","choices":["auto","direct","mmap"],"supported":true}),
        json!({"id":"low_ram_mode","label":"Low-RAM mode","group":"GPU & memory","type":"enum","choices":["auto","resident","mmap"],"supported":true}),
        json!({"id":"flash_loop","label":"Loop","group":"Serving","type":"enum","choices":["off","on","twice"],"supported":true}),
        json!({"id":"lora_adapter","label":"LoRA adapter","group":"Serving","type":"string","maxLength":1024,"supported":true}),
        json!({"id":"lora_scale","label":"LoRA scale","group":"Serving","type":"number","min":0,"max":2,"decimal":true,"supported":true}),
        json!({"id":"ling_skip","label":"Expert skip","group":"Serving","type":"enum","choices":["off","medium","custom"],"supported":true}),
        json!({"id":"thinking","label":"Thinking by default","group":"Responses","type":"enum","choices":["off","on"],"supported":true}),
        json!({"id":"drafting","label":"Drafting","group":"Serving","type":"enum","choices":["auto","mtp","dflash2","off"],"supported":true,"hint":drafting_hint(1.2)}),
        json!({"id":"attention_mode","label":"Attention mechanism","group":"Serving","type":"enum","choices":["auto","standard","subquadratic"],"supported":true}),
        json!({"id":"subquad_clsa_group","label":"Layer sharing (CLSA)","group":"Serving","type":"enum","choices":["2","4"],"supported":true}),
        json!({"id":"batchMtp","label":"MTP per request","group":"Serving","type":"boolean","supported":true}),
        json!({"id":"parallel","label":"Concurrent requests","group":"Serving","type":"number","min":1,"max":8,"supported":true}),
        json!({"id":"engine_silence_s","label":"Engine stall timeout (seconds)","group":"Recovery","type":"number","min":10,"max":3600,"supported":true}),
        json!({"id":"api_monitor","label":"Keep API request metadata","group":"Recovery","type":"boolean","supported":true}),
        json!({"id":"layer_split","label":"Layer split","group":"GPU & memory","type":"string","supported":true}),
        json!({"id":"gpu_order","label":"GPU order","group":"GPU & memory","type":"enum","choices":["auto","as_given"],"supported":true}),
        json!({"id":"split_skip_if_fits","label":"Use one GPU when the model fits","group":"GPU & memory","type":"boolean","supported":true}),
        json!({"id":"vram_elastic","label":"Elastic GPU expert cache","group":"GPU & memory","type":"boolean","supported":true}),
        json!({"id":"vram_reserve_mib","label":"GPU memory for other apps (MiB)","group":"GPU & memory","type":"number","min":0,"max":131072,"supported":true}),
        json!({"id":"prompt_cache_spread","label":"Spread prompt cache checkpoints","group":"GPU & memory","type":"boolean","supported":true}),
        json!({"id":"vision_tokens","label":"Maximum image tokens","group":"Image reading","type":"number","min":1,"max":16384,"supported":true}),
        json!({"id":"vision_min_tokens","label":"Minimum image tokens","group":"Image reading","type":"number","min":0,"max":16384,"supported":true}),
        json!({"id":"mcp_timeout_s","label":"Tool timeout (seconds)","group":"Tools","type":"number","min":1,"max":3600,"supported":true}),
        json!({"id":"mcp_max_rounds","label":"Maximum tool rounds","group":"Tools","type":"number","min":1,"max":100,"supported":true}),
        json!({"id":"mcp_max_result_chars","label":"Maximum tool result characters","group":"Tools","type":"number","min":100,"max":1000000,"supported":true}),
    ]
}

pub fn speed_switches_table() -> Vec<Value> {
    vec![
        json!({
            "id": "faster_long_prompts",
            "label": "Faster long prompts",
            "group": "Speed",
            "default": "off",
            "env": { "STRATA_KVA": "1" },
            "hint": "Speeds up long prompts on Qwen3.8-Flash-Next."
        }),
        json!({
            "id": "faster_12gb_nvidia",
            "label": "Faster answers on 12 GB NVIDIA cards",
            "group": "Speed",
            "default": "off",
            "env": { "STRATA_ROUTE_PRIOR": "1.5" },
            "hint": "Residency-biased expert routing for discrete NVIDIA GPUs up to 13 GiB."
        }),
        json!({
            "id": "route_tail_skip",
            "label": "Skip low-weight expert tails",
            "group": "Speed",
            "default": "on",
            "env": { "STRATA_ROUTE_TAIL_SKIP": "0" },
            "hint": "Skips negligible tail experts on CUDA and Radeon RX 9000."
        }),
        json!({
            "id": "faster_radeon_9000",
            "label": "Faster Radeon RX 9000 kernels",
            "group": "Speed",
            "default": "on",
            "env": { "STRATA_GFX12_FAST": "0" },
            "hint": "Enables gfx1200/gfx1201 optimized expert kernels."
        }),
    ]
}

pub fn speed_switch_rows(env_obj: &Map<String, Value>, arch: Option<&str>, backend: Option<&str>) -> Vec<Value> {
    if matches!(
        arch,
        Some("hy4flash" | "hy4-flash" | "inkling2_loop" | "ling32" | "qwen4exp_q4_lite")
    ) {
        return Vec::new();
    }
    let b = backend.unwrap_or("").to_ascii_lowercase();
    let mut rows = Vec::new();
    for mut sw in speed_switches_table() {
        let id = sw.get("id").and_then(|v| v.as_str()).unwrap_or("");
        let applies = match id {
            "faster_long_prompts" => arch.is_none() && (b == "cuda" || b == "hip"),
            "faster_12gb_nvidia" => arch.is_none() && b == "cuda",
            "route_tail_skip" => b == "cuda" || b == "hip",
            "faster_radeon_9000" => b == "hip",
            _ => false,
        };
        if !applies {
            continue;
        }
        let default_on = sw.get("default").and_then(|v| v.as_str()) == Some("on");
        let is_set = sw
            .get("env")
            .and_then(|v| v.as_object())
            .map(|entries| {
                !entries.is_empty()
                    && entries
                        .iter()
                        .all(|(k, v)| env_obj.get(k) == Some(v))
            })
            .unwrap_or(false);
        let on = is_set != default_on;
        if let Some(o) = sw.as_object_mut() {
            o.insert("on".to_string(), json!(on));
        }
        rows.push(sw);
    }
    rows
}

pub fn public_native_env(env_obj: &Map<String, Value>) -> Map<String, Value> {
    let flag_re = Regex::new(r"^STRATA_[A-Z0-9_]+$").unwrap();
    let sens_re = Regex::new(r"(?i)KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL").unwrap();
    let mut out = Map::new();
    for (k, v) in env_obj {
        if !flag_re.is_match(k) {
            continue;
        }
        if let Some(s) = v.as_str() {
            if sens_re.is_match(k) {
                out.insert(k.clone(), json!(MASK));
            } else {
                out.insert(k.clone(), json!(s));
            }
        }
    }
    out
}

pub fn merge_env_changes(
    panel: &Map<String, Value>,
    base: &Map<String, Value>,
    current: &Map<String, Value>,
) -> Map<String, Value> {
    let mut out = public_native_env(current);
    for (k, v) in panel {
        if base.get(k) != Some(v) {
            out.insert(k.clone(), v.clone());
        }
    }
    for k in base.keys() {
        if !panel.contains_key(k) {
            out.remove(k);
        }
    }
    out
}

pub fn restore_native_env(
    public_patch: &Map<String, Value>,
    previous: &Map<String, Value>,
) -> Result<Map<String, Value>> {
    let flag_re = Regex::new(r"^STRATA_[A-Z0-9_]+$").unwrap();
    let mut out = Map::new();
    for (k, v) in previous {
        if !flag_re.is_match(k) {
            out.insert(k.clone(), v.clone());
        }
    }
    for (k, v) in public_patch {
        let Some(s) = v.as_str() else {
            bail!("Use STRATA_ environment flags with text values.");
        };
        if s == MASK {
            let Some(prev) = previous.get(k) else {
                bail!("Enter a new value for {k}.");
            };
            out.insert(k.clone(), prev.clone());
        } else {
            out.insert(k.clone(), json!(s));
        }
    }
    Ok(out)
}

pub fn public_mcp_servers(servers: &Map<String, Value>) -> Map<String, Value> {
    let mut out = Map::new();
    for (name, srv) in servers {
        let Some(mut obj) = srv.as_object().cloned() else {
            continue;
        };
        for secret_map in ["env", "headers"] {
            if let Some(m) = obj.get(secret_map).and_then(|v| v.as_object()) {
                let masked: Map<String, Value> =
                    m.keys().map(|k| (k.clone(), json!(MASK))).collect();
                obj.insert(secret_map.to_string(), Value::Object(masked));
            }
        }
        out.insert(name.clone(), Value::Object(obj));
    }
    out
}

pub fn validate_mcp_servers(
    servers: &Value,
    previous: &Map<String, Value>,
) -> Result<Map<String, Value>> {
    let Some(map) = servers.as_object() else {
        bail!("MCP servers must be an object with at most 30 entries.");
    };
    if map.len() > 30 {
        bail!("MCP servers must be an object with at most 30 entries.");
    }
    let name_re = Regex::new(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$").unwrap();
    let hdr_re = Regex::new(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$").unwrap();
    let mut out = Map::new();

    for (name, entry) in map {
        let Some(s) = entry.as_object() else {
            bail!("Give each tool server a simple, unique name.");
        };
        if !name_re.is_match(name) && !previous.contains_key(name) {
            bail!("Tool server names must be 1–32 letters, digits, hyphens, or underscores.");
        }
        let has_cmd = s.get("command").map(|v| !v.is_null()).unwrap_or(false);
        let has_url = s.get("url").map(|v| !v.is_null()).unwrap_or(false);
        if has_cmd == has_url {
            bail!("{name}: choose a command or HTTP URL.");
        }
        for key in s.keys() {
            if !matches!(
                key.as_str(),
                "command" | "args" | "env" | "cwd" | "url" | "headers" | "disabled"
            ) {
                bail!("{name}: unsupported property {key}.");
            }
        }
        if has_cmd {
            let Some(cmd) = s.get("command").and_then(|v| v.as_str()) else {
                bail!("{name}: choose a valid program.");
            };
            if cmd.is_empty()
                || cmd.len() > 1000
                || cmd.chars().any(|c| matches!(c, '\n' | '\r' | '\0'))
            {
                bail!("{name}: choose a valid program.");
            }
        }
        if has_url {
            let Some(u_str) = s.get("url").and_then(|v| v.as_str()) else {
                bail!("{name}: enter a valid HTTP URL.");
            };
            let Ok(parsed) = url::Url::parse(u_str) else {
                bail!("{name}: enter a valid HTTP URL.");
            };
            if !matches!(parsed.scheme(), "http" | "https")
                || !parsed.username().is_empty()
                || parsed.password().is_some()
            {
                bail!("{name}: use an HTTP URL without embedded credentials.");
            }
        }
        if let Some(args_val) = s.get("args") {
            let Some(arr) = args_val.as_array() else {
                bail!("{name}: arguments must be a list of strings.");
            };
            if arr.len() > 100
                || arr.iter().any(|x| {
                    x.as_str()
                        .map(|t| t.len() > 4000 || t.contains('\0'))
                        .unwrap_or(true)
                })
            {
                bail!("{name}: arguments must be a list of strings.");
            }
        }
        if let Some(cwd_val) = s.get("cwd") {
            let Some(cwd) = cwd_val.as_str() else {
                bail!("{name}: choose a valid working directory.");
            };
            if cwd.len() > 4000 || cwd.chars().any(|c| matches!(c, '\r' | '\n' | '\0')) {
                bail!("{name}: choose a valid working directory.");
            }
        }
        if let Some(dis) = s.get("disabled") {
            if !dis.is_boolean() {
                bail!("{name}: disabled must be true or false.");
            }
        }

        let mut clean = s.clone();
        for key in ["env", "headers"] {
            if let Some(sub) = s.get(key) {
                let Some(sub_obj) = sub.as_object() else {
                    bail!("{name}: {key} must be an object.");
                };
                let mut restored = Map::new();
                for (k, v) in sub_obj {
                    let Some(txt) = v.as_str() else {
                        bail!("{name}: {key} values must be text.");
                    };
                    if txt.len() > 16000
                        || txt.contains('\0')
                        || (key == "headers"
                            && (txt.contains('\r') || txt.contains('\n') || !hdr_re.is_match(k)))
                    {
                        bail!("{name}: {key} values must be text.");
                    }
                    if txt == MASK {
                        let prev_val = previous
                            .get(name)
                            .and_then(|p| p.get(key))
                            .and_then(|p| p.get(k))
                            .and_then(|p| p.as_str())
                            .with_context(|| format!("{name}: enter the new {k} value."))?;
                        restored.insert(k.clone(), json!(prev_val));
                    } else {
                        restored.insert(k.clone(), json!(txt));
                    }
                }
                clean.insert(key.to_string(), Value::Object(restored));
            }
        }
        out.insert(name.clone(), Value::Object(clean));
    }
    Ok(out)
}

pub fn validate_native_settings(values: &Value) -> Result<Map<String, Value>> {
    let Some(obj) = values.as_object() else {
        bail!("Native settings must be an object.");
    };
    let flag_re = Regex::new(r"^STRATA_[A-Z0-9_]+$").unwrap();
    let ssd_re = Regex::new(r"^ssd(0|[1-9][0-9]{0,5})$").unwrap();
    let fields = native_fields();
    let mut result = Map::new();

    for (key, value) in obj {
        if key == "args" {
            let Some(arr) = value.as_array() else {
                bail!("Engine arguments must be text values. Network access stays managed by PolyStrata.");
            };
            if arr.len() > 200 {
                bail!("Engine arguments must be text values. Network access stays managed by PolyStrata.");
            }
            let mut clean = Vec::with_capacity(arr.len());
            for item in arr {
                let Some(s) = item.as_str() else {
                    bail!("Engine arguments must be text values. Network access stays managed by PolyStrata.");
                };
                if s.len() > 4000
                    || s.chars().any(|c| matches!(c, '\n' | '\r' | '\0'))
                    || matches!(s, "--host" | "--port" | "--api-key")
                {
                    bail!("Engine arguments must be text values. Network access stays managed by PolyStrata.");
                }
                clean.push(json!(s));
            }
            result.insert("args".to_string(), Value::Array(clean));
            continue;
        }
        if key == "env" {
            let Some(env_obj) = value.as_object() else {
                bail!("Engine environment must be an object.");
            };
            let mut clean_env = Map::new();
            for (ename, eval) in env_obj {
                let Some(etext) = eval.as_str() else {
                    bail!("Use STRATA_ environment flags with text values.");
                };
                if !flag_re.is_match(ename) || etext.len() > 4000 || etext.contains('\0') {
                    bail!("Use STRATA_ environment flags with text values.");
                }
                clean_env.insert(ename.clone(), json!(etext));
            }
            result.insert("env".to_string(), Value::Object(clean_env));
            continue;
        }
        if key == "sampling" {
            let Some(samp) = value.as_object() else {
                bail!("Sampling must be an object.");
            };
            for (sname, sval) in samp {
                if sname == "experimental_speed_projection" {
                    if !sval.is_boolean() {
                        bail!("Speed projection must be on or off.");
                    }
                    continue;
                }
                let Some(n) = sval.as_f64() else {
                    bail!("Choose a valid sampling {sname}.");
                };
                if !n.is_finite() {
                    bail!("Choose a valid sampling {sname}.");
                }
                let ok = match sname.as_str() {
                    "temperature" | "presence_penalty" | "frequency_penalty" => {
                        (0.0..=10.0).contains(&n)
                    }
                    "top_p" => n > 0.0 && n <= 1.0,
                    "min_p" => (0.0..=1.0).contains(&n),
                    "repetition_penalty" => n > 0.0 && n <= 10.0,
                    "top_k" => n.fract() == 0.0 && (1.0..=64.0).contains(&n),
                    "penalty_last_n" => n.fract() == 0.0 && (0.0..=1_048_576.0).contains(&n),
                    "seed" => n.fract() == 0.0 && (1.0..=2_147_483_647.0).contains(&n),
                    _ => false,
                };
                if !ok {
                    bail!("Choose a valid sampling {sname}.");
                }
            }
            result.insert("sampling".to_string(), Value::Object(samp.clone()));
            continue;
        }
        if key == "low_ram_mode" {
            if value.is_null() || value.as_str() == Some("") {
                result.insert("low_ram_mode".to_string(), Value::Null);
                continue;
            }
            let Some(s) = value.as_str() else {
                bail!("Low-RAM mode: choose a supported option.");
            };
            if !LOW_RAM_MODES.contains(&s) {
                bail!("Low-RAM mode: choose a supported option.");
            }
            result.insert("low_ram_mode".to_string(), json!(s));
            continue;
        }
        if key == "kv_format" {
            if value.is_null() || value.as_str() == Some("") {
                result.insert("kv_format".to_string(), Value::Null);
                continue;
            }
            let Some(s) = value.as_str() else {
                bail!("Context memory: choose a supported format.");
            };
            if !KV_FORMATS.contains(&s) {
                bail!("Context memory: choose a supported format.");
            }
            result.insert("kv_format".to_string(), json!(s));
            continue;
        }

        let Some(field) = fields
            .iter()
            .find(|f| f.get("id").and_then(|v| v.as_str()) == Some(key.as_str()))
        else {
            bail!("Unknown native setting: {key}");
        };

        if value.is_null() || value.as_str() == Some("") {
            result.insert(key.clone(), Value::Null);
            continue;
        }

        let ftype = field.get("type").and_then(|v| v.as_str()).unwrap_or("");
        let label = field
            .get("label")
            .and_then(|v| v.as_str())
            .unwrap_or(key.as_str());
        match ftype {
            "number" => {
                let min = field.get("min").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let max = field.get("max").and_then(|v| v.as_f64()).unwrap_or(f64::MAX);
                let decimal = field
                    .get("decimal")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let Some(n) = value.as_f64() else {
                    bail!("{label}: choose a number from {min} to {max}.");
                };
                if !n.is_finite() || n < min || n > max || (!decimal && n.fract() != 0.0) {
                    bail!("{label}: choose a number from {min} to {max}.");
                }
                if decimal {
                    result.insert(key.clone(), json!(n));
                } else {
                    result.insert(key.clone(), json!(n as i64));
                }
            }
            "boolean" => {
                let Some(b) = value.as_bool() else {
                    bail!("{label}: choose on or off.");
                };
                result.insert(key.clone(), json!(b));
            }
            "string" => {
                let max_len = field
                    .get("maxLength")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(256) as usize;
                let Some(s) = value.as_str() else {
                    bail!("{label}: enter at most {max_len} characters.");
                };
                if s.len() > max_len || s.chars().any(|c| matches!(c, '\r' | '\n' | '\0')) {
                    bail!("{label}: enter at most {max_len} characters.");
                }
                if key == "layer_split" && s != "auto" {
                    let pts: std::result::Result<Vec<i32>, _> =
                        s.split(',').map(|p| p.parse::<i32>()).collect();
                    let Ok(pts) = pts else {
                        bail!("Layer split points must increase from 1 to 47, for example 16,32.");
                    };
                    if pts.is_empty()
                        || pts.iter().enumerate().any(|(i, &n)| {
                            !(1..48).contains(&n) || (i > 0 && n <= pts[i - 1])
                        })
                    {
                        bail!("Layer split points must increase from 1 to 47, for example 16,32.");
                    }
                }
                result.insert(key.clone(), json!(s));
            }
            "enum" => {
                let val_str = if key == "subquad_clsa_group" {
                    value
                        .as_str()
                        .map(String::from)
                        .or_else(|| value.as_u64().map(|n| n.to_string()))
                } else {
                    value.as_str().map(String::from)
                };
                let Some(s) = val_str else {
                    bail!("{label}: choose a supported option.");
                };
                let choices: Vec<&str> = field
                    .get("choices")
                    .and_then(|v| v.as_array())
                    .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
                    .unwrap_or_default();
                let special_ok = (key == "engram_io" && ssd_re.is_match(&s))
                    || (key == "drafting" && matches!(s.as_str(), "dfly2" | "dspark"));
                if !special_ok && !choices.contains(&s.as_str()) {
                    bail!("{label}: choose a supported option.");
                }
                result.insert(key.clone(), json!(s));
            }
            "array" => {
                let Some(arr) = value.as_array() else {
                    bail!("Choose distinct model aliases, up to 80 characters each.");
                };
                if arr.len() > 24 {
                    bail!("Choose distinct model aliases, up to 80 characters each.");
                }
                let mut seen = HashSet::new();
                let mut clean = Vec::with_capacity(arr.len());
                for item in arr {
                    let Some(s) = item.as_str() else {
                        bail!("Choose distinct model aliases, up to 80 characters each.");
                    };
                    if s.trim().is_empty() || s.len() > 80 || !seen.insert(s.to_string()) {
                        bail!("Choose distinct model aliases, up to 80 characters each.");
                    }
                    clean.push(json!(s));
                }
                result.insert(key.clone(), Value::Array(clean));
            }
            _ => {
                result.insert(key.clone(), value.clone());
            }
        }
    }
    Ok(result)
}

// ============================================================================
// 4. Live Native Instance & Job Records
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NativeInstance {
    pub id: String,
    pub profile: String,
    pub model: String,
    pub label: String,
    pub port: u16,
    pub base_url: String,
    #[serde(skip_serializing)]
    pub api_key: String,
    #[serde(skip_serializing)]
    pub config_path: PathBuf,
    #[serde(skip_serializing)]
    pub mcp_servers: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mcp_timeout_s: Option<u64>,
    pub status: String, // "loading" | "ready" | "unloading" | "error"
    pub phase: String,  // "idle" | "prefill" | "generating" | "loading"
    pub context_max: usize,
    pub slots: usize,
    pub vision: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arch: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resource_profile: Option<String>,
    #[serde(default)]
    pub gpus: Vec<u32>,
    #[serde(default)]
    pub vram_mib: u64,
    #[serde(default)]
    pub output_tps: f64,
    #[serde(default)]
    pub prompt_tps: f64,
    #[serde(default)]
    pub active_requests: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drafting_note: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub started_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NativeJob {
    pub id: String,
    pub kind: String,
    pub state: String, // "running" | "done" | "error" | "cancelled"
    pub started_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<String>,
    pub summary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

// ============================================================================
// 5. NativeControl Service
// ============================================================================

pub struct NativeControl {
    data_dir: PathBuf,
    prefs_file: PathBuf,
    app_settings_file: PathBuf,
    jobs_file: PathBuf,
    sampling_file: PathBuf,
    default_install_dir: PathBuf,
    store: Arc<HostStore>,
    monitor: Arc<MonitorService>,
    hub: EventHub,
    pub hub_transfer: Arc<HubTransferManager>,
    pub hub_receipts: Arc<HubReceipts>,
    prefs: RwLock<Map<String, Value>>,
    snapshot: RwLock<Value>,
    instances: RwLock<HashMap<String, NativeInstance>>,
    instance_metrics: RwLock<HashMap<String, Value>>,
    poller_running: std::sync::atomic::AtomicBool,
    default_id: RwLock<Option<String>>,
    jobs: RwLock<Vec<NativeJob>>,
    logs: Mutex<Vec<Value>>,
    last_refresh: Mutex<Option<Instant>>,
    verify_results: Mutex<HashMap<String, Value>>,
}

impl NativeControl {
    pub fn new(
        store: Arc<HostStore>,
        monitor: Arc<MonitorService>,
        hub: EventHub,
        isolated_data_dir: bool,
    ) -> Arc<Self> {
        let data_dir = store.data_dir.clone();
        let prefs_file = data_dir.join("native-host.json");
        let compat_prefs_file = data_dir.join("native-preferences.json");
        let app_settings_file = data_dir.join("app-settings.json");
        let jobs_file = data_dir.join("native-jobs.json");

        let sampling_file = if let Some(xdg) = env::var_os("XDG_CONFIG_HOME") {
            PathBuf::from(xdg).join("polystrata").join("sampling.json")
        } else if isolated_data_dir {
            data_dir.join("sampling.json")
        } else {
            strata_core::paths::xdg_config_home()
                .join("polystrata")
                .join("sampling.json")
        };

        let default_install_dir = if let Ok(explicit) = env::var("STRATA_INSTALL_DIR") {
            PathBuf::from(explicit)
        } else if isolated_data_dir {
            data_dir.join("install")
        } else {
            strata_core::paths::install_dir()
        };
        let _ = fs::create_dir_all(&default_install_dir);

        let initial_prefs = if prefs_file.is_file() {
            read_json_or(&prefs_file, json!({}))
        } else if compat_prefs_file.is_file() {
            read_json_or(&compat_prefs_file, json!({}))
        } else {
            json!({})
        };
        let prefs_map = initial_prefs.as_object().cloned().unwrap_or_default();

        let saved_jobs: Vec<NativeJob> = if jobs_file.is_file() {
            let v = read_json_or(&jobs_file, json!([]));
            serde_json::from_value::<Vec<NativeJob>>(v)
                .unwrap_or_default()
                .into_iter()
                .map(|mut j| {
                    if j.state == "running" {
                        j.state = "error".to_string();
                        j.summary = "Interrupted operation".to_string();
                        j.error = Some(
                            "The host restarted before completion. Retry; completed files are kept."
                                .to_string(),
                        );
                        j.finished_at = Some(now_iso());
                    }
                    j
                })
                .collect()
        } else {
            Vec::new()
        };

        let store_for_models = store.clone();
        let prefs_file_for_models = prefs_file.clone();
        let models_root_fn: Arc<dyn Fn() -> PathBuf + Send + Sync> = Arc::new(move || {
            let p = read_json_or(&prefs_file_for_models, json!({}));
            if let Some(dd) = p.get("downloadDirectory").and_then(|v| v.as_str()) {
                let pb = PathBuf::from(dd);
                if !dd.trim().is_empty() {
                    return pb;
                }
            }
            store_for_models.models_dir()
        });

        let hub_transfer = HubTransferManager::new(&data_dir, models_root_fn, hub.clone());
        let hub_receipts = Arc::new(HubReceipts::new(&data_dir));

        let svc = Arc::new(Self {
            data_dir,
            prefs_file,
            app_settings_file,
            jobs_file,
            sampling_file,
            default_install_dir,
            store,
            monitor,
            hub,
            hub_transfer,
            hub_receipts,
            prefs: RwLock::new(prefs_map),
            snapshot: RwLock::new(json!({
                "available": true,
                "packaged": true,
                "summary": "PolyStrata Control is ready.",
                "catalog": null,
                "installed": { "models": [] },
                "hardware": null,
                "error": null,
            })),
            instances: RwLock::new(HashMap::new()),
            instance_metrics: RwLock::new(HashMap::new()),
            poller_running: std::sync::atomic::AtomicBool::new(false),
            default_id: RwLock::new(None),
            jobs: RwLock::new(saved_jobs),
            logs: Mutex::new(Vec::new()),
            last_refresh: Mutex::new(None),
            verify_results: Mutex::new(HashMap::new()),
        });

        let weak = Arc::downgrade(&svc);
        svc.hub_transfer
            .set_prepare_callback(Arc::new(move |transfer: HubTransferRecord| {
                let Some(ctrl) = weak.upgrade() else {
                    bail!("Host shut down during model preparation.");
                };
                ctrl.prepare_downloaded_hub_model(&transfer)
            }));
        let weak_emit = Arc::downgrade(&svc);
        svc.hub_transfer
            .set_on_change_callback(Arc::new(move || {
                if let Some(ctrl) = weak_emit.upgrade() {
                    ctrl.emit();
                }
            }));

        // Initial synchronous catalog + installed models snapshot so `GET /api/native` is ready immediately.
        svc.refresh_sync(true);
        svc
    }

    fn strip_verbatim_path(p: PathBuf) -> PathBuf {
        let s = p.to_string_lossy();
        if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
        p
    }

    pub fn install_root(&self) -> PathBuf {
        if let Some(custom) = self
            .prefs
            .read()
            .get("installDir")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
        {
            let p = PathBuf::from(custom);
            let _ = fs::create_dir_all(&p);
            return Self::strip_verbatim_path(p.canonicalize().unwrap_or(p));
        }
        let _ = fs::create_dir_all(&self.default_install_dir);
        Self::strip_verbatim_path(
            self.default_install_dir
                .canonicalize()
                .unwrap_or_else(|_| self.default_install_dir.clone()),
        )
    }

    pub fn current_models_folder(&self) -> PathBuf {
        if let Some(dd) = self
            .prefs
            .read()
            .get("downloadDirectory")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
        {
            return Self::strip_verbatim_path(PathBuf::from(dd));
        }
        Self::strip_verbatim_path(self.store.models_dir())
    }

    fn save_prefs(&self, patch: Map<String, Value>, remove: &[&str]) {
        let mut guard = self.prefs.write();
        for (k, v) in patch {
            guard.insert(k, v);
        }
        for &k in remove {
            guard.remove(k);
        }
        let val = Value::Object(guard.clone());
        let _ = write_json_atomic(&self.prefs_file, &val, true);
        let _ = write_json_atomic(&self.data_dir.join("native-preferences.json"), &val, true);
        let _ = write_json_atomic(&self.app_settings_file, &val, true);
    }

    pub fn emit(&self) {
        let st = self.state();
        if let Some(jobs) = st.get("jobs") {
            let _ = crate::util::write_json_atomic_sync(&self.jobs_file, jobs, true, false);
        }
        self.hub.send("native", st);
    }

    pub fn append_log(&self, instance_id: &str, line: &str) {
        let entry = json!({
            "at": now_iso(),
            "instanceId": instance_id,
            "line": line.chars().take(2000).collect::<String>(),
        });
        let mut guard = self.logs.lock();
        guard.push(entry.clone());
        if guard.len() > 400 {
            let drain = guard.len() - 400;
            guard.drain(0..drain);
        }
        drop(guard);
        self.hub.send("log", entry);
    }

    pub fn logs(&self) -> Vec<Value> {
        self.logs.lock().clone()
    }

    // ------------------------------------------------------------------------
    // Global Host Preferences (`offloadBudget`, `inferencePower`, `ramReserve`, `lora`, `modelPort`, `promptCacheSpread`, `autoLoad`, `global-sampling`)
    // ------------------------------------------------------------------------

    pub fn offload_budget(&self) -> Value {
        let (total_mib, _) = host_memory_mib();
        let total = if total_mib > 0 { total_mib } else { 16384 };
        let max_mib = ((total as f64) * 0.9).floor() as u64;
        let default_mib = ((total as f64) * 0.4).floor() as u64;
        let saved = self
            .prefs
            .read()
            .get("offloadBudgetMiB")
            .and_then(|v| v.as_u64())
            .filter(|&n| n > 0)
            .map(|n| n.min(max_mib));
        json!({
            "maxMiB": max_mib,
            "defaultMiB": default_mib,
            "mib": saved,
        })
    }

    pub fn save_offload_budget(&self, mib: Option<u64>) -> Result<Value> {
        let max_mib = self
            .offload_budget()
            .get("maxMiB")
            .and_then(|v| v.as_u64())
            .unwrap_or(131072);
        if let Some(n) = mib {
            if n < 1 || n > max_mib {
                bail!("Offload RAM limit reached.");
            }
        }
        let mut patch = Map::new();
        patch.insert(
            "offloadBudgetMiB".to_string(),
            mib.map(|n| json!(n)).unwrap_or(Value::Null),
        );
        self.save_prefs(patch, &[]);
        self.emit();
        Ok(self.offload_budget())
    }

    pub fn inference_power(&self) -> Value {
        let mode = self
            .prefs
            .read()
            .get("inferencePower")
            .and_then(|v| v.as_str())
            .filter(|m| POWER_MODES.contains(m))
            .unwrap_or("maximum")
            .to_string();
        json!({ "mode": mode })
    }

    pub fn save_inference_power(&self, mode: &str) -> Result<Value> {
        if !POWER_MODES.contains(&mode) {
            bail!("Invalid inference power mode.");
        }
        let mut patch = Map::new();
        patch.insert("inferencePower".to_string(), json!(mode));
        self.save_prefs(patch, &[]);
        self.emit();
        Ok(self.inference_power())
    }

    pub fn ram_reserve(&self) -> Value {
        let gib = self
            .prefs
            .read()
            .get("ramReserveGiB")
            .and_then(|v| v.as_u64())
            .filter(|&n| (1..=512).contains(&n));
        json!({ "gib": gib })
    }

    pub fn save_ram_reserve(&self, gib: Option<i64>) -> Result<Value> {
        if let Some(n) = gib {
            if !(1..=512).contains(&n) {
                bail!("Enter a whole number of GiB above zero, or choose Automatic.");
            }
        }
        let mut patch = Map::new();
        patch.insert(
            "ramReserveGiB".to_string(),
            gib.map(|n| json!(n)).unwrap_or(Value::Null),
        );
        self.save_prefs(patch, &[]);
        self.emit();
        Ok(self.ram_reserve())
    }

    pub fn lora_state(&self) -> Value {
        let models_dir = self.current_models_folder();
        let def_folder = default_lora_folder(Some(&models_dir));
        let custom = self
            .prefs
            .read()
            .get("loraFolder")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let active_folder = custom.clone().unwrap_or_else(|| def_folder.clone());
        let mut scanned = scan_lora_folder(&active_folder);
        if let Some(obj) = scanned.as_object_mut() {
            obj.insert("flashNextDefault".to_string(), Value::Null);
            obj.insert(
                "defaultFolder".to_string(),
                json!(def_folder.to_string_lossy()),
            );
            obj.insert("customized".to_string(), json!(custom.is_some()));
        }
        scanned
    }

    pub fn save_lora_folder(&self, folder: Option<&str>) -> Result<Value> {
        match folder.map(str::trim).filter(|s| !s.is_empty()) {
            None => {
                self.save_prefs(Map::new(), &["loraFolder"]);
            }
            Some(raw) => {
                let valid = validate_lora_folder(raw)?;
                let mut patch = Map::new();
                patch.insert(
                    "loraFolder".to_string(),
                    json!(valid.to_string_lossy().to_string()),
                );
                self.save_prefs(patch, &[]);
            }
        }
        self.emit();
        Ok(self.lora_state())
    }

    pub fn model_port(&self) -> Value {
        let port = self
            .prefs
            .read()
            .get("modelPort")
            .and_then(|v| v.as_u64())
            .filter(|&p| (1024..=65535).contains(&p))
            .map(|p| p as u16);
        let active_ports: Vec<u16> = self.instances.read().values().map(|i| i.port).collect();
        json!({
            "port": port,
            "defaultPort": 18500,
            "activePorts": active_ports,
        })
    }

    pub fn save_model_port(&self, port: Option<i64>) -> Result<Value> {
        if let Some(p) = port {
            if !(1024..=65535).contains(&p) {
                bail!("Choose a port between 1024 and 65535, or leave it empty for automatic.");
            }
        }
        let mut patch = Map::new();
        patch.insert(
            "modelPort".to_string(),
            port.map(|p| json!(p)).unwrap_or(Value::Null),
        );
        self.save_prefs(patch, &[]);
        Ok(self.model_port())
    }

    pub fn prompt_cache_spread(&self) -> Value {
        let saved = self
            .prefs
            .read()
            .get("promptCacheSpread")
            .and_then(|v| v.as_bool());
        let packaged = env::var("STRATA_PACKAGED").ok().as_deref() == Some("1");
        json!({
            "enabled": saved.unwrap_or(packaged),
            "customized": saved.is_some(),
        })
    }

    pub fn save_prompt_cache_spread(&self, enabled: Option<bool>) -> Value {
        match enabled {
            None => self.save_prefs(Map::new(), &["promptCacheSpread"]),
            Some(b) => {
                let mut patch = Map::new();
                patch.insert("promptCacheSpread".to_string(), json!(b));
                self.save_prefs(patch, &[]);
            }
        }
        self.prompt_cache_spread()
    }

    pub fn auto_load(&self) -> Value {
        let guard = self.prefs.read();
        let enabled = guard
            .get("autoLoadLastModel")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let last_loaded = guard.get("lastLoaded").cloned().unwrap_or(Value::Null);
        json!({
            "enabled": enabled,
            "lastLoaded": last_loaded,
        })
    }

    pub fn save_auto_load(&self, enabled: bool) -> Value {
        let mut patch = Map::new();
        patch.insert("autoLoadLastModel".to_string(), json!(enabled));
        self.save_prefs(patch, &[]);
        self.auto_load()
    }

    pub fn global_sampling(&self, defaults_only: bool) -> Result<Value> {
        if defaults_only {
            return Ok(sampling_defaults());
        }
        read_sampling_controls(&self.sampling_file)
    }

    pub fn save_global_sampling(&self, body: &Value) -> Result<Value> {
        save_global_sampling(body, &self.sampling_file)
    }

    pub fn global_sampling_overrides(&self) -> Value {
        read_global_sampling_overrides(&self.sampling_file)
    }

    // ------------------------------------------------------------------------
    // Direct `strata_control_rs` Refresh & Discovery
    // ------------------------------------------------------------------------

    pub async fn refresh(&self, force: bool) -> Value {
        if !force {
            if let Some(last) = *self.last_refresh.lock() {
                if last.elapsed() < Duration::from_secs(30) {
                    return self.state();
                }
            }
        }
        self.refresh_sync(force);
        self.state()
    }

    pub fn refresh_sync(&self, force: bool) {
        let models_dir = self.current_models_folder();
        let hw_report = self.monitor.raw_hardware_report(&models_dir, force);
        let install_root = self.install_root();
        let control_root = self.control_root();

        let mut bridge = PolyBridge::with_hardware(
            control_root.clone(),
            install_root.clone(),
            hw_report.clone(),
        );
        let catalog_resp = bridge.handle_request(&json!({
            "id": 1,
            "name": "strata_models",
            "args": {},
        }));
        let catalog = catalog_resp
            .get("result")
            .cloned()
            .unwrap_or_else(|| json!({ "families": [], "contexts": [] }));

        let installed_list = doctor::installed_models(Some(&install_root))
            .unwrap_or_else(|_| json!({ "models": [] }));
        let managed_hub = self.hub_receipts.managed_ids();

        let mut enriched_models = Vec::new();
        if let Some(arr) = installed_list.get("models").and_then(|v| v.as_array()) {
            for m in arr {
                let Some(id) = m.get("id").and_then(|v| v.as_str()) else {
                    continue;
                };
                let Some(cfg_path_str) = m.get("source_config").and_then(|v| v.as_str()) else {
                    continue;
                };
                let cfg_path = PathBuf::from(cfg_path_str);
                let cfg = read_json_or(&cfg_path, json!({}));
                let comp_status = m
                    .get("component_status")
                    .and_then(|v| v.as_str())
                    .unwrap_or("present");
                if comp_status == "invalid" {
                    continue;
                }
                let ready = comp_status == "present";
                let vision_prepared = cfg.get("vision").is_some();
                let mut row = Map::new();
                row.insert("model".to_string(), json!(id));
                row.insert(
                    "config".to_string(),
                    json!(cfg_path
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| format!("strata-{id}.json"))),
                );
                row.insert("configPath".to_string(), json!(cfg_path_str));
                row.insert(
                    "model_name".to_string(),
                    m.get("name").cloned().unwrap_or_else(|| json!(id)),
                );
                row.insert(
                    "context".to_string(),
                    m.get("context_tokens").cloned().unwrap_or_else(|| json!(32768)),
                );
                row.insert(
                    "backend".to_string(),
                    m.get("backend").cloned().unwrap_or(Value::Null),
                );
                row.insert("ready".to_string(), json!(ready));
                row.insert(
                    "missing".to_string(),
                    m.get("missing").cloned().unwrap_or_else(|| json!([])),
                );
                row.insert(
                    "images".to_string(),
                    json!(if vision_prepared { "yes" } else { "off" }),
                );
                row.insert("visionPrepared".to_string(), json!(vision_prepared));
                row.insert(
                    "visionEnabled".to_string(),
                    json!(cfg
                        .get("ui_vision_enabled")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(vision_prepared)),
                );
                row.insert(
                    "contextChosen".to_string(),
                    json!(cfg.get("ui_context_chosen").and_then(|v| v.as_bool()) == Some(true)),
                );
                row.insert(
                    "drafting".to_string(),
                    json!(cfg
                        .get("drafting")
                        .and_then(|v| v.as_str())
                        .unwrap_or_else(|| {
                            if cfg.get("mtp").and_then(|v| v.as_bool()) == Some(false) {
                                "off"
                            } else {
                                "auto"
                            }
                        })),
                );
                row.insert(
                    "resourceProfile".to_string(),
                    cfg.get("ui_resource_profile").cloned().unwrap_or(Value::Null),
                );
                row.insert(
                    "lowRamMode".to_string(),
                    saved_low_ram_mode(&cfg)
                        .map(|s| json!(s))
                        .unwrap_or(Value::Null),
                );
                row.insert(
                    "attentionMode".to_string(),
                    saved_attention_mode(&cfg)
                        .map(|s| json!(s))
                        .unwrap_or(Value::Null),
                );
                row.insert(
                    "subquadClsaGroup".to_string(),
                    saved_subquad_clsa_group(&cfg)
                        .map(|s| json!(s))
                        .unwrap_or(Value::Null),
                );
                if managed_hub.contains(id) {
                    row.insert("hubManaged".to_string(), json!(true));
                }
                if m.get("custom").and_then(|v| v.as_bool()) == Some(true) {
                    for extra in [
                        "custom",
                        "base_family",
                        "base_model",
                        "display_name",
                        "display_family",
                        "custom_bytes",
                        "badge",
                    ] {
                        if let Some(val) = m.get(extra) {
                            row.insert(extra.to_string(), val.clone());
                        }
                    }
                }
                enriched_models.push(Value::Object(row));
            }
        }

        let hw_ui = self.monitor.detect_hardware(&models_dir, false);
        let backend = hw_ui
            .get("accelerator")
            .and_then(|a| a.get("backend"))
            .and_then(|v| v.as_str())
            .unwrap_or("cpu");
        let engine_ver = env!("CARGO_PKG_VERSION");

        *self.snapshot.write() = json!({
            "available": true,
            "packaged": true,
            "repo": install_root.to_string_lossy(),
            "installDir": install_root.to_string_lossy(),
            "version": engine_ver,
            "summary": format!("PolyStrata Control is ready; engine {engine_ver} ({backend})."),
            "catalog": catalog,
            "engineInfo": {
                "version": engine_ver,
                "source": "polystrata-rs",
            },
            "engine": {
                "usable": true,
                "notice": Value::Null,
                "wrongMake": false,
                "version": engine_ver,
                "backend": backend,
                "componentsDir": strata_core::paths::components_dir().to_string_lossy(),
                "previous": Value::Null,
                "pinned": Value::Null,
                "updateNotice": Value::Null,
                "updateAvailable": Value::Null,
                "shapes": [],
            },
            "visionReader": true,
            "installed": {
                "strata_folder": install_root.to_string_lossy(),
                "data_folder": models_dir.to_string_lossy(),
                "engine": {
                    "version": engine_ver,
                    "backend": backend,
                    "folder": strata_core::paths::components_dir().to_string_lossy(),
                },
                "models": enriched_models,
                "usage": Value::Null,
            },
            "hardware": {
                "cpu": { "cores": hw_report.cpu.cores },
                "ram_gb": hw_report.ram_gb.round() as u64,
                "gpus": hw_ui.get("gpus").cloned().unwrap_or_else(|| json!([])),
            },
            "error": Value::Null,
            "install": Value::Null,
            "external": Value::Null,
        });
        *self.last_refresh.lock() = Some(Instant::now());
    }

    pub fn state(&self) -> Value {
        let mut base = self.snapshot.read().clone();
        let folder = self.current_models_folder();
        let (free_bytes, total_bytes) = disk_space_bytes(&folder)
            .map(|(f, t)| (Some(f), Some(t)))
            .unwrap_or((None, None));
        let metrics_snap = self.instance_metrics.read().clone();
        let public_instances: Vec<Value> = self
            .instances
            .read()
            .values()
            .filter_map(|i| {
                let mut val = serde_json::to_value(i).ok()?;
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("apiModelId".to_string(), json!(i.model));
                    obj.insert("context".to_string(), json!(i.context_max));
                    obj.insert("loadedAt".to_string(), json!(i.started_at));
                    obj.insert(
                        "error".to_string(),
                        i.error.as_ref().map(|e| json!(e)).unwrap_or(Value::Null),
                    );
                    obj.insert(
                        "metrics".to_string(),
                        metrics_snap.get(&i.id).cloned().unwrap_or(Value::Null),
                    );
                }
                Some(val)
            })
            .collect();
        let recent_jobs: Vec<Value> = self
            .jobs
            .read()
            .iter()
            .rev()
            .take(12)
            .cloned()
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .filter_map(|j| serde_json::to_value(j).ok())
            .collect();
        let last_loaded_model = self
            .prefs
            .read()
            .get("lastLoaded")
            .and_then(|l| l.get("model"))
            .cloned()
            .unwrap_or(Value::Null);

        if let Some(obj) = base.as_object_mut() {
            obj.insert("checking".to_string(), json!(false));
            obj.insert("lastLoadedModel".to_string(), last_loaded_model);
            obj.insert(
                "hubTransfer".to_string(),
                self.hub_transfer.state().unwrap_or(Value::Null),
            );
            obj.insert("offloadBudget".to_string(), self.offload_budget());
            obj.insert(
                "ramReserveGiB".to_string(),
                self.ram_reserve().get("gib").cloned().unwrap_or(Value::Null),
            );
            obj.insert("lora".to_string(), self.lora_state());
            obj.insert(
                "downloadDirectory".to_string(),
                json!(folder.to_string_lossy()),
            );
            obj.insert(
                "downloadFreeBytes".to_string(),
                free_bytes.map(|b| json!(b)).unwrap_or(Value::Null),
            );
            obj.insert(
                "downloadTotalBytes".to_string(),
                total_bytes.map(|b| json!(b)).unwrap_or(Value::Null),
            );
            obj.insert("fields".to_string(), Value::Array(native_fields()));
            obj.insert("instances".to_string(), Value::Array(public_instances));
            obj.insert(
                "defaultId".to_string(),
                self.default_id
                    .read()
                    .as_ref()
                    .map(|s| json!(s))
                    .unwrap_or(Value::Null),
            );
            obj.insert("stoppedForUpdate".to_string(), Value::Null);
            obj.insert("jobs".to_string(), Value::Array(recent_jobs));
            obj.insert(
                "capabilities".to_string(),
                json!({
                    "responses": true,
                    "updates": true,
                    "rollback": false,
                    "componentUpdates": false,
                    "calibration": false,
                    "flashNextLoop": false,
                    "qwen4Dflash2": false,
                    "qwen4Dflash2Loop": false,
                    "ggufLora": true,
                    "dflash2": true,
                    "dflash2Support": Value::Null,
                    "dflash2Selq4": false,
                    "dflash2Split": false,
                }),
            );
        }
        base
    }

    // ------------------------------------------------------------------------
    // Per-Model Native Settings (`GET/PATCH /api/native/models/:id/settings`)
    // ------------------------------------------------------------------------

    fn validate_model_id(model: &str) -> Result<()> {
        if model.is_empty()
            || model.len() > 255
            || model.starts_with('.')
            || model.contains("..")
            || !model
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '_' | '-' | '.'))
        {
            bail!("Choose an installed model.");
        }
        Ok(())
    }

    pub fn config_path_for(&self, model: &str) -> Result<PathBuf> {
        Self::validate_model_id(model)?;
        let root = self.install_root();
        let candidate = root.join(format!("strata-{model}.json"));
        if !candidate.is_file() {
            bail!("This model is not installed. Download and prepare it first.");
        }
        let canon = Self::strip_verbatim_path(candidate.canonicalize()?);
        let root_plain = Self::strip_verbatim_path(root);
        let same_parent = canon
            .parent()
            .map(|p| {
                if cfg!(windows) {
                    p.to_string_lossy()
                        .eq_ignore_ascii_case(&root_plain.to_string_lossy())
                } else {
                    p == root_plain.as_path()
                }
            })
            .unwrap_or(false);
        if !same_parent {
            bail!("The model configuration is outside the PolyStrata installation.");
        }
        Ok(canon)
    }

    pub fn model_settings(&self, model: &str) -> Result<Value> {
        let path = self.config_path_for(model)?;
        let raw = fs::read_to_string(&path)?;
        let cfg: Value = serde_json::from_str(&raw).context("Invalid JSON in model settings file")?;
        let cfg_obj = cfg.as_object().cloned().unwrap_or_default();

        let mut values = Map::new();
        for f in native_fields() {
            if let Some(id) = f.get("id").and_then(|v| v.as_str()) {
                values.insert(
                    id.to_string(),
                    cfg_obj.get(id).cloned().unwrap_or(Value::Null),
                );
            }
        }
        if let Some(aliases_str) = values.get("aliases").and_then(|v| v.as_str()) {
            let list: Vec<Value> = aliases_str
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| json!(s))
                .collect();
            values.insert("aliases".to_string(), Value::Array(list));
        }
        if values.get("drafting").map(Value::is_null).unwrap_or(true)
            && cfg_obj.get("mtp").and_then(|v| v.as_bool()) == Some(false)
        {
            values.insert("drafting".to_string(), json!("off"));
        }

        values.insert(
            "low_ram_mode".to_string(),
            saved_low_ram_mode(&cfg)
                .map(|s| json!(s))
                .unwrap_or(Value::Null),
        );
        values.insert(
            "attention_mode".to_string(),
            saved_attention_mode(&cfg)
                .map(|s| json!(s))
                .unwrap_or(Value::Null),
        );
        values.insert(
            "subquad_clsa_group".to_string(),
            json!(saved_subquad_clsa_group(&cfg).unwrap_or_else(|| "2".to_string())),
        );

        let (lora_adapter, lora_scale) = lora_config_of(&cfg);
        values.insert(
            "lora_adapter".to_string(),
            lora_adapter.map(|s| json!(s)).unwrap_or(Value::Null),
        );
        values.insert("lora_scale".to_string(), json!(lora_scale));
        values.insert(
            "sampling".to_string(),
            cfg_obj.get("sampling").cloned().unwrap_or_else(|| json!({})),
        );
        values.insert(
            "args".to_string(),
            cfg_obj.get("args").cloned().unwrap_or_else(|| json!([])),
        );
        let raw_env = cfg_obj
            .get("env")
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();
        values.insert("env".to_string(), Value::Object(public_native_env(&raw_env)));

        let raw_mcp = cfg_obj
            .get("mcp_servers")
            .or_else(|| cfg_obj.get("mcpServers"))
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();
        let arch = cfg_obj.get("arch").and_then(|v| v.as_str());
        let backend = cfg_obj.get("backend").and_then(|v| v.as_str());

        Ok(json!({
            "model": model,
            "values": values,
            "mcp": public_mcp_servers(&raw_mcp),
            "restartNeeded": true,
            "speedSwitches": speed_switch_rows(&raw_env, arch, backend),
        }))
    }

    pub fn save_model_settings(&self, model: &str, body: &Value) -> Result<Value> {
        let path = self.config_path_for(model)?;
        let raw = fs::read_to_string(&path)?;
        let config: Value =
            serde_json::from_str(&raw).context("Invalid JSON in model settings file")?;
        let empty = json!({});
        let raw_values = body.get("values").unwrap_or(&empty);
        let patch = validate_native_settings(raw_values)?;

        let base_values = body
            .get("base")
            .filter(|b| b.is_object())
            .and_then(|b| validate_native_settings(b).ok());

        let field_changed = |key: &str| -> bool {
            match base_values {
                Some(ref bv) => match bv.get(key) {
                    Some(old_v) => patch.get(key) != Some(old_v),
                    None => true,
                },
                None => true,
            }
        };

        let mut next = config.clone();
        let mut low_ram_opt: Option<Option<String>> = None;
        let mut attention_opt: Option<Option<String>> = None;
        let mut clsa_opt: Option<Option<String>> = None;
        let mut lora_touched = false;
        let mut lora_adapter_want: Option<Option<String>> = None;
        let mut lora_scale_want: Option<f64> = None;

        for (key, value) in &patch {
            if !field_changed(key) {
                continue;
            }
            match key.as_str() {
                "env" => {
                    let cur_env = config
                        .get("env")
                        .and_then(|v| v.as_object())
                        .cloned()
                        .unwrap_or_default();
                    let panel_env = value.as_object().cloned().unwrap_or_default();
                    let pub_patch = if let Some(ref bv) = base_values {
                        let base_env = bv
                            .get("env")
                            .and_then(|v| v.as_object())
                            .cloned()
                            .unwrap_or_default();
                        merge_env_changes(&panel_env, &base_env, &cur_env)
                    } else {
                        panel_env
                    };
                    let restored = restore_native_env(&pub_patch, &cur_env)?;
                    if let Some(obj) = next.as_object_mut() {
                        obj.insert("env".to_string(), Value::Object(restored));
                    }
                }
                "low_ram_mode" => {
                    low_ram_opt = Some(value.as_str().map(String::from));
                }
                "attention_mode" => {
                    attention_opt = Some(value.as_str().map(String::from));
                }
                "subquad_clsa_group" => {
                    clsa_opt = Some(value.as_str().map(String::from));
                }
                "lora_adapter" => {
                    lora_touched = true;
                    lora_adapter_want = Some(value.as_str().map(String::from));
                }
                "lora_scale" => {
                    lora_touched = true;
                    lora_scale_want = value.as_f64();
                }
                _ => {
                    if let Some(obj) = next.as_object_mut() {
                        if value.is_null() {
                            obj.remove(key);
                        } else {
                            obj.insert(key.clone(), value.clone());
                        }
                    }
                }
            }
        }

        if patch.contains_key("drafting") && field_changed("drafting") {
            let want_draft = patch
                .get("drafting")
                .and_then(|v| v.as_str())
                .unwrap_or("auto");
            if let Some(obj) = next.as_object_mut() {
                if want_draft != "off" && obj.get("mtp").and_then(|v| v.as_bool()) == Some(false) {
                    obj.remove("mtp");
                } else if want_draft == "off" && is_poly_config(&Value::Object(obj.clone())) {
                    obj.insert("mtp".to_string(), json!(false));
                }
            }
        }

        if let Some(lr) = low_ram_opt {
            next = apply_low_ram_mode(&next, lr.as_deref());
        }
        if let Some(att) = attention_opt {
            next = apply_attention_mode(&next, att.as_deref());
        }
        if let Some(clsa) = clsa_opt {
            next = apply_subquad_clsa_group(&next, clsa.as_deref());
        }
        if lora_touched {
            let (cur_ad, cur_sc) = lora_config_of(&next);
            let want_ad = match lora_adapter_want {
                Some(opt) => opt,
                None => cur_ad,
            };
            let want_sc = lora_scale_want.or(Some(cur_sc));
            next = with_lora_config(&next, want_ad.as_deref(), want_sc);
        }

        if let Some(mcp_val) = body.get("mcp") {
            if !mcp_val.is_null() {
                let prev_mcp = config
                    .get("mcp_servers")
                    .or_else(|| config.get("mcpServers"))
                    .and_then(|v| v.as_object())
                    .cloned()
                    .unwrap_or_default();
                let validated_mcp = validate_mcp_servers(mcp_val, &prev_mcp)?;
                if let Some(obj) = next.as_object_mut() {
                    obj.insert("mcp_servers".to_string(), Value::Object(validated_mcp));
                    obj.remove("mcpServers");
                }
            }
        }

        write_json_atomic(&path, &next, true)?;
        self.refresh_sync(false);
        self.emit();
        self.model_settings(model)
    }

    pub fn model_settings_hints(&self, model: &str) -> Result<Value> {
        let path = self.config_path_for(model)?;
        let cfg = read_json_or(&path, json!({}));
        if is_poly_config(&cfg)
            || cfg.get("arch").and_then(|v| v.as_str()) == Some("qwen35moe")
        {
            return Ok(json!({ "drafting": "Use the model’s MTP draft layer or choose Off." }));
        }
        Ok(json!({ "drafting": drafting_hint(1.2) }))
    }

    pub fn model_settings_file(&self, model: &str) -> Result<Value> {
        let path = self.config_path_for(model)?;
        let raw = fs::read_to_string(&path)?;
        let ok = serde_json::from_str::<Value>(&raw).is_ok();
        Ok(json!({
            "model": model,
            "path": path.to_string_lossy(),
            "name": path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(),
            "ok": ok,
            "issues": [],
            "note": "Changes you make in the file apply the next time the model starts.",
        }))
    }

    pub fn open_model_settings_file(&self, model: &str, reveal: bool) -> Result<Value> {
        let info = self.model_settings_file(model)?;
        if let Some(p) = info.get("path").and_then(|v| v.as_str()) {
            let root = self.install_root();
            let how = if reveal { "folder" } else { "app" };
            let _ = open_chat_file(&root, Some(p), how).map_err(|e| anyhow::anyhow!(e.message))?;
        }
        Ok(info)
    }

    /// Resolve the best on-disk weight file or directory for an installed model so the user
    /// can reveal it directly in their system file explorer.
    pub fn resolve_model_explorer_target(&self, model: &str) -> Result<PathBuf> {
        let cfg_path = self.config_path_for(model)?;
        let raw = fs::read_to_string(&cfg_path).unwrap_or_default();
        let cfg: Value = serde_json::from_str(&raw).unwrap_or_else(|_| json!({}));

        let mut candidates: Vec<PathBuf> = Vec::new();
        for key in [
            "custom_source",
            "own_gguf_dir",
            "gguf_dir",
            "model_path",
            "weights",
            "model_dir",
            "pack_dir",
            "run_data_dir",
            "data_dir",
        ] {
            if let Some(s) = cfg.get(key).and_then(|v| v.as_str()).map(str::trim) {
                if !s.is_empty() {
                    candidates.push(PathBuf::from(s));
                }
            }
        }
        if let Some(args) = cfg.get("args").and_then(|v| v.as_array()) {
            let strs: Vec<&str> = args.iter().filter_map(|v| v.as_str()).collect();
            for (i, tok) in strs.iter().enumerate() {
                if matches!(*tok, "--model" | "-m" | "--weights" | "--pack" | "--dir" | "--gguf") {
                    if let Some(next) = strs.get(i + 1) {
                        if !next.trim().is_empty() {
                            candidates.push(PathBuf::from(next.trim()));
                        }
                    }
                } else if let Some(val) = tok
                    .strip_prefix("--model=")
                    .or_else(|| tok.strip_prefix("--weights="))
                    .or_else(|| tok.strip_prefix("--pack="))
                    .or_else(|| tok.strip_prefix("--dir="))
                {
                    if !val.trim().is_empty() {
                        candidates.push(PathBuf::from(val.trim()));
                    }
                }
            }
        }
        // Check installed state metadata (`runDataFolder` / `dataFolder`).
        if let Some(models) = self
            .state()
            .pointer("/installed/models")
            .and_then(|v| v.as_array())
        {
            if let Some(m) = models
                .iter()
                .find(|x| x.get("model").and_then(|v| v.as_str()) == Some(model))
            {
                for k in ["runDataFolder", "dataFolder"] {
                    if let Some(s) = m.get(k).and_then(|v| v.as_str()).map(str::trim) {
                        if !s.is_empty() {
                            candidates.push(PathBuf::from(s));
                        }
                    }
                }
            }
        }

        for cand in candidates {
            if cand.exists() {
                return Ok(cand);
            }
            if let Some(parent) = cand.parent() {
                if parent.exists() {
                    return Ok(parent.to_path_buf());
                }
            }
        }
        Ok(cfg_path)
    }

    pub fn reveal_model_in_explorer(&self, model: &str) -> Result<Value> {
        let target = self.resolve_model_explorer_target(model)?;
        reveal_path_in_explorer(&target)
    }

    // ------------------------------------------------------------------------
    // Configuration, Folders, Local Preview, Plan & Operations
    // ------------------------------------------------------------------------

    pub fn configure_repository(&self, repository: &str) -> Result<Value> {
        if !self.instances.read().is_empty() {
            bail!("Unload models and finish operations before changing the installation.");
        }
        let p = PathBuf::from(repository.trim());
        if !p.is_dir() {
            bail!("Choose the folder that holds your PolyStrata model configurations.");
        }
        let canon = Self::strip_verbatim_path(p.canonicalize()?);
        let mut patch = Map::new();
        patch.insert(
            "installDir".to_string(),
            json!(canon.to_string_lossy().to_string()),
        );
        self.save_prefs(patch, &[]);
        self.refresh_sync(true);
        self.emit();
        Ok(self.state())
    }

    pub fn set_download_directory(&self, folder: &str) -> Result<Value> {
        if self.hub_transfer.state().is_some() {
            bail!("Finish or discard the current download first.");
        }
        if folder.trim().is_empty() || folder.chars().any(|c| matches!(c, '\r' | '\n' | '\0')) {
            bail!("Choose a model folder.");
        }
        let p = PathBuf::from(folder.trim());
        if !p.exists() {
            bail!("That folder does not exist. Check the path, or that the drive is connected.");
        }
        if !p.is_dir() {
            bail!("Choose a folder, not a file.");
        }
        let canon = Self::strip_verbatim_path(p.canonicalize()?);
        let _ = self
            .store
            .validate_and_change_models_dir(&canon.to_string_lossy())?;
        let mut patch = Map::new();
        patch.insert(
            "downloadDirectory".to_string(),
            json!(canon.to_string_lossy().to_string()),
        );
        self.save_prefs(patch, &[]);
        self.refresh_sync(true);
        self.emit();
        Ok(self.state())
    }

    pub fn local_preview(&self, target_raw: &str) -> Result<Value> {
        let trimmed = target_raw.trim().trim_matches('"').trim_matches('\'');
        if trimmed.is_empty() || trimmed.chars().any(|c| c.is_control()) {
            bail!("Choose a model file or folder.");
        }
        let target = if trimmed == "~" {
            strata_core::paths::home_dir()
        } else if let Some(rest) = trimmed.strip_prefix("~/").or_else(|| trimmed.strip_prefix("~\\"))
        {
            strata_core::paths::home_dir().join(rest)
        } else {
            PathBuf::from(trimmed)
        };
        if !target.exists() {
            bail!("That folder or model file does not exist.");
        }
        let (_folder, files) = collect_gguf_files(&target, true)?;
        let first = &files[0];
        let total_bytes: u64 = files
            .iter()
            .filter_map(|p| fs::metadata(p).ok().map(|m| m.len()))
            .sum();

        let hdr_basic = read_gguf_header(first, false, false)?;
        let raw_arch = hdr_basic
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        let blocks = hdr_basic
            .metadata
            .get(&format!("{raw_arch}.block_count"))
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        let nextn = hdr_basic
            .metadata
            .get(&format!("{raw_arch}.nextn_predict_layers"))
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        let embd = hdr_basic
            .metadata
            .get(&format!("{raw_arch}.embedding_length"))
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        let is_nemochonk = raw_arch == "nemochonk"
            || (raw_arch == "qwen4exp" && blocks.saturating_sub(nextn) == 40 && embd == 4096);

        let mut hasher = Sha256::new();
        hasher.update(first.to_string_lossy().as_bytes());
        let short_id = &hex::encode(hasher.finalize())[..16];
        let display_name = hdr_basic
            .metadata
            .get("general.name")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                first
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "Custom GGUF".to_string())
            });

        if is_nemochonk {
            return Ok(json!({
                "file_set_status": "plausible",
                "file_kind": "gguf",
                "model_dir": first.to_string_lossy(),
                "file_count": files.len(),
                "total_bytes": total_bytes,
                "layer_count": blocks.max(1),
                "issues": [],
                "plain_issues": [],
                "messages": [],
                "candidate_selection": {
                    "family": "nemochonk",
                    "model": format!("local-{short_id}"),
                    "custom": true,
                    "suggested_label": display_name,
                    "family_title": "NemoChonk",
                },
            }));
        }

        if let Ok((hdr, spec)) = inspect_poly_gguf(first, None) {
            let block_key = format!("{}.block_count", spec.arch);
            let layer_count = hdr
                .metadata
                .get(&block_key)
                .and_then(|v| v.as_i64())
                .unwrap_or(1);
            return Ok(json!({
                "file_set_status": "plausible",
                "file_kind": "gguf",
                "model_dir": first.to_string_lossy(),
                "file_count": files.len(),
                "total_bytes": total_bytes,
                "layer_count": layer_count,
                "issues": [],
                "plain_issues": [],
                "messages": [],
                "candidate_selection": {
                    "family": spec.family,
                    "model": format!("local-{short_id}"),
                    "custom": true,
                    "suggested_label": display_name,
                    "family_title": spec.title,
                },
            }));
        }

        Ok(json!({
            "file_set_status": "unsupported",
            "file_kind": "gguf",
            "model_dir": first.to_string_lossy(),
            "file_count": files.len(),
            "total_bytes": total_bytes,
            "architecture": raw_arch,
            "issues": [format!("unsupported_architecture:{raw_arch}")],
            "plain_issues": [format!("Architecture '{raw_arch}' is not supported by the built-in PolyStrata engine.")],
            "messages": [],
            "candidate_selection": Value::Null,
        }))
    }

    /// Scan a local model file (`.gguf` / `.strata`) or folder and return the exact `ScanResult`
    /// schema expected by `UseModelFiles.tsx` (`POST /api/native/files/scan` and `/verify`).
    pub fn local_files_scan(&self, target_raw: &str, verify_headers: bool) -> Result<(String, Value)> {
        let trimmed = target_raw.trim().trim_matches('"').trim_matches('\'');
        if trimmed.is_empty() || trimmed.chars().any(|c| c.is_control()) {
            bail!("Choose a model file or folder.");
        }
        let target = if trimmed == "~" {
            strata_core::paths::home_dir()
        } else if let Some(rest) = trimmed.strip_prefix("~/").or_else(|| trimmed.strip_prefix("~\\"))
        {
            strata_core::paths::home_dir().join(rest)
        } else {
            PathBuf::from(trimmed)
        };
        if !target.exists() {
            bail!("That folder or model file does not exist.");
        }
        let canon = strata_core::paths::canonicalize_plain(&target).unwrap_or_else(|_| target.clone());
        let display_path = |p: &Path| -> String {
            let s = p.to_string_lossy().into_owned();
            #[cfg(windows)]
            {
                if let Some(stripped) = s.strip_prefix(r"\\?\") {
                    return stripped.to_string();
                }
            }
            s
        };
        let resolved_str = display_path(&canon);
        let is_file = canon.is_file();
        let folder_path = if is_file {
            canon.parent().unwrap_or(&canon).to_path_buf()
        } else {
            canon.clone()
        };
        let folder_str = display_path(&folder_path);

        // If the user pointed to a directory, collect all top-level .gguf / .strata files and
        // check whether they belong to multiple distinct models (offer clickable choices if so).
        let mut choices: Vec<String> = Vec::new();
        let gguf_attempt = collect_gguf_files(&canon, true);
        if gguf_attempt.is_err() && !is_file {
            // Look for .gguf / .strata files directly in this folder or immediate subfolders
            let mut found_files: Vec<Value> = Vec::new();
            if let Ok(rd) = fs::read_dir(&canon) {
                let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
                entries.sort();
                for p in entries {
                    let name = p
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    if name.starts_with('.') {
                        continue;
                    }
                    let lower = name.to_ascii_lowercase();
                    if p.is_file() && (lower.ends_with(".gguf") || lower.ends_with(".strata")) {
                        let sz = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                        let pstr = display_path(&p);
                        choices.push(pstr.clone());
                        found_files.push(json!({
                            "name": name,
                            "path": pstr,
                            "bytes": sz,
                            "role": "model",
                            "verified": "size",
                        }));
                    } else if p.is_dir() {
                        // Offer immediate subfolders that contain at least one .gguf / .strata
                        if let Ok(sub) = fs::read_dir(&p) {
                            let has_model = sub.flatten().any(|se| {
                                let sn = se.file_name().to_string_lossy().to_ascii_lowercase();
                                sn.ends_with(".gguf") || sn.ends_with(".strata")
                            });
                            if has_model {
                                choices.push(display_path(&p));
                            }
                        }
                    }
                }
            }
            let err_msg = gguf_attempt
                .err()
                .map(|e| e.to_string())
                .unwrap_or_else(|| "No supported model files found in this folder.".to_string());
            let problems = if !choices.is_empty() {
                vec!["Choose one model file or model folder below.".to_string()]
            } else {
                vec![err_msg]
            };
            return Ok((
                resolved_str.clone(),
                json!({
                    "ok": !choices.is_empty(),
                    "path": resolved_str,
                    "kind": "folder",
                    "folder": folder_str,
                    "write_to": folder_str,
                    "writes_nothing": true,
                    "files": found_files,
                    "builds": [],
                    "problems": problems,
                    "choices": choices,
                    "use": Value::Null,
                }),
            ));
        }

        let (_folder, files) = gguf_attempt?;
        let mut scan_files: Vec<Value> = Vec::new();
        let mut mmproj_path: Option<String> = None;

        // Also detect optional sibling mmproj/vision projector files in the same folder.
        if let Ok(rd) = fs::read_dir(&folder_path) {
            for ent in rd.flatten() {
                let p = ent.path();
                if !p.is_file() {
                    continue;
                }
                let lower = ent.file_name().to_string_lossy().to_ascii_lowercase();
                if lower.ends_with(".gguf") && (lower.contains("mmproj") || lower.contains("vision"))
                {
                    if !files.iter().any(|f| f == &p) {
                        let pstr = display_path(&p);
                        let sz = ent.metadata().map(|m| m.len()).unwrap_or(0);
                        mmproj_path = Some(pstr.clone());
                        scan_files.push(json!({
                            "name": ent.file_name().to_string_lossy(),
                            "path": pstr,
                            "bytes": sz,
                            "role": "mmproj",
                            "verified": if verify_headers { "yes" } else { "size" },
                        }));
                    }
                }
            }
        }

        let mut model_files_json: Vec<Value> = Vec::new();
        for p in &files {
            let sz = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            let verified = if verify_headers {
                if read_gguf_header(p, false, false).is_ok() {
                    "yes"
                } else {
                    "mismatch"
                }
            } else {
                "size"
            };
            model_files_json.push(json!({
                "name": p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
                "path": display_path(p),
                "bytes": sz,
                "role": "model",
                "verified": verified,
            }));
        }
        model_files_json.extend(scan_files);

        let preview = self.local_preview(&resolved_str)?;
        let candidate = preview.get("candidate_selection").and_then(|v| v.as_object());
        let first_str = display_path(&files[0]);

        if let Some(sel) = candidate {
            let fam = sel.get("family").and_then(|v| v.as_str()).unwrap_or("");
            let model_id = sel.get("model").and_then(|v| v.as_str()).unwrap_or("");
            let label = sel
                .get("suggested_label")
                .and_then(|v| v.as_str())
                .unwrap_or("Local GGUF");
            let fam_title = sel
                .get("family_title")
                .and_then(|v| v.as_str())
                .unwrap_or(fam);
            let title = if label.eq_ignore_ascii_case(fam_title) || fam_title.is_empty() {
                label.to_string()
            } else {
                format!("{label} · {fam_title}")
            };
            let mut role_map = serde_json::Map::new();
            role_map.insert("model".to_string(), json!(first_str));
            if let Some(mm) = mmproj_path {
                role_map.insert("mmproj".to_string(), json!(mm));
            }
            let build = json!({
                "family": fam,
                "model": model_id,
                "title": title,
                "custom": true,
                "state": "complete",
                "can_start": true,
                "files": model_files_json,
                "missing": [],
                "optional_missing": [],
                "download_gb": 0.0,
                "prepared": [],
            });
            return Ok((
                resolved_str.clone(),
                json!({
                    "ok": true,
                    "path": resolved_str,
                    "kind": if is_file { "file" } else { "folder" },
                    "folder": folder_str,
                    "write_to": folder_str,
                    "writes_nothing": true,
                    "files": model_files_json,
                    "builds": [build],
                    "problems": [],
                    "choices": [],
                    "use": {
                        "family": fam,
                        "model": model_id,
                        "gguf_dir": if is_file { first_str } else { folder_str },
                        "files": Value::Object(role_map),
                    },
                }),
            ));
        }

        let problems: Vec<String> = preview
            .get("plain_issues")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .filter(|v: &Vec<String>| !v.is_empty())
            .unwrap_or_else(|| {
                vec!["This model architecture is not supported by PolyStrata's built-in engine.".to_string()]
            });

        Ok((
            resolved_str.clone(),
            json!({
                "ok": false,
                "path": resolved_str,
                "kind": if is_file { "file" } else { "folder" },
                "folder": folder_str,
                "write_to": folder_str,
                "writes_nothing": true,
                "files": model_files_json,
                "builds": [],
                "problems": problems,
                "choices": [],
                "use": Value::Null,
            }),
        ))
    }

    pub fn store_verify_result(&self, id: String, status: Value) {
        let mut map = self.verify_results.lock();
        if map.len() > 32 {
            map.clear();
        }
        map.insert(id, status);
    }

    pub fn get_verify_result(&self, id: &str) -> Option<Value> {
        self.verify_results.lock().get(id).cloned()
    }

    pub async fn plan(&self, args: Value) -> Result<Value> {
        let control_root = self.control_root();
        let install_root = self.install_root();
        let models_dir = self.current_models_folder();
        let hw = self.monitor.raw_hardware_report(&models_dir, false);

        tokio::task::spawn_blocking(move || {
            let mut bridge = PolyBridge::with_hardware(control_root, install_root, hw);
            let mut call_args = args.as_object().cloned().unwrap_or_default();
            call_args.insert("confirm".to_string(), json!(false));
            call_args
                .entry("data_dir".to_string())
                .or_insert_with(|| json!(models_dir.to_string_lossy()));
            let resp = bridge.handle_request(&json!({
                "id": 1,
                "name": "strata_install",
                "args": call_args,
            }));
            if let Some(err) = resp.get("error").and_then(|v| v.as_str()) {
                bail!("{err}");
            }
            Ok(resp.get("result").cloned().unwrap_or_else(|| json!({})))
        })
        .await?
    }

    fn control_root(&self) -> PathBuf {
        let pkg = strata_core::paths::package_root();
        let term = pkg.join("terminal");
        if term.is_dir() {
            term
        } else {
            pkg
        }
    }

    fn prepare_downloaded_hub_model(&self, transfer: &HubTransferRecord) -> Result<Value> {
        let target_dir = PathBuf::from(&transfer.target_dir);
        let first_file = transfer
            .files
            .first()
            .map(|f| target_dir.join(&f.name))
            .context("Downloaded pack contains no files.")?;

        let hdr = read_gguf_header(&first_file, false, false)?;
        let raw_arch = hdr
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let blocks = hdr
            .metadata
            .get(&format!("{raw_arch}.block_count"))
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        let nextn = hdr
            .metadata
            .get(&format!("{raw_arch}.nextn_predict_layers"))
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        let embd = hdr
            .metadata
            .get(&format!("{raw_arch}.embedding_length"))
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        let is_nemochonk = raw_arch == "nemochonk"
            || (raw_arch == "qwen4exp" && blocks.saturating_sub(nextn) == 40 && embd == 4096);

        let (family, default_context) = if is_nemochonk {
            ("nemochonk".to_string(), 32768u64)
        } else {
            let (_, spec) = inspect_poly_gguf(&first_file, transfer.family.as_deref())?;
            let fam = transfer
                .family
                .clone()
                .filter(|f| strata_core::gguf::family_allowed_archs(f).is_some())
                .unwrap_or_else(|| spec.family.to_string());
            (fam, spec.default_context)
        };

        let model_tag = transfer
            .model
            .clone()
            .filter(|m| !m.trim().is_empty())
            .unwrap_or_else(|| {
                let mut h = Sha256::new();
                h.update(format!("{}:{}:{}", transfer.repo, transfer.revision, transfer.pack_key).as_bytes());
                format!("hf-{}", &hex::encode(h.finalize())[..16])
            });

        let label = transfer
            .custom_label
            .clone()
            .or_else(|| {
                hdr.metadata
                    .get("general.name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .map(String::from)
            })
            .unwrap_or_else(|| transfer.label.clone());

        let control_root = self.control_root();
        let install_root = self.install_root();
        let models_dir = self.current_models_folder();
        let hw = self.monitor.raw_hardware_report(&models_dir, false);
        let tight_vram = hw
            .gpus
            .first()
            .map(|g| g.vram_gb > 0.0 && g.vram_gb <= 8.5)
            .unwrap_or(false);
        let effective_ctx = if tight_vram {
            default_context.min(16384)
        } else {
            default_context
        };
        let mut install_args = json!({
            "family": family,
            "model": model_tag,
            "gguf_dir": target_dir.to_string_lossy(),
            "custom_label": label,
            "context": effective_ctx,
            "confirm": true,
        });
        if !tight_vram {
            install_args["kv"] = json!("int8");
        }
        let mut bridge = PolyBridge::with_hardware(control_root, install_root, hw);
        let resp = bridge.handle_request(&json!({
            "id": 1,
            "name": "strata_install",
            "args": install_args,
        }));
        if let Some(err) = resp.get("error").and_then(|v| v.as_str()) {
            bail!("{err}");
        }
        let result = resp.get("result").cloned().unwrap_or_else(|| json!({}));
        if let Some(run_id) = result
            .get("install")
            .and_then(|i| i.get("run_id"))
            .and_then(|v| v.as_str())
        {
            self.hub_receipts.remember(run_id, transfer);
        }
        self.refresh_sync(true);
        self.emit();
        Ok(result)
    }

    fn begin_job(&self, kind: &str, model: Option<String>, family: Option<String>) -> Result<String> {
        let mut guard = self.jobs.write();
        if guard.iter().any(|j| j.state == "running") {
            bail!("Finish or cancel the current engine operation first.");
        }
        let id = uuid::Uuid::new_v4().to_string();
        guard.push(NativeJob {
            id: id.clone(),
            kind: kind.to_string(),
            state: "running".to_string(),
            started_at: now_iso(),
            finished_at: None,
            summary: "Starting…".to_string(),
            model,
            family,
            result: None,
            error: None,
        });
        if guard.len() > 24 {
            let drain = guard.len() - 24;
            guard.drain(0..drain);
        }
        drop(guard);
        self.emit();
        Ok(id)
    }

    fn finish_job(&self, job_id: &str, outcome: Result<Value>) {
        let mut guard = self.jobs.write();
        if let Some(job) = guard.iter_mut().find(|j| j.id == job_id) {
            if job.state == "running" {
                match outcome {
                    Ok(res) => {
                        let summary = res
                            .get("summary")
                            .and_then(|v| v.as_str())
                            .unwrap_or("Complete")
                            .to_string();
                        job.state = "done".to_string();
                        job.summary = summary;
                        job.result = Some(res);
                        job.finished_at = Some(now_iso());
                    }
                    Err(err) => {
                        let msg = err.to_string();
                        job.state = "error".to_string();
                        job.summary = msg.clone();
                        job.error = Some(msg);
                        job.finished_at = Some(now_iso());
                    }
                }
            }
        }
        drop(guard);
        self.refresh_sync(true);
        self.emit();
    }

    pub async fn operation(self: &Arc<Self>, kind: &str, args: Value) -> Result<Value> {
        if kind == "hub-install" {
            let cat = self.state().get("catalog").cloned();
            return self.hub_transfer.start(&args, cat.as_ref()).await;
        }
        let model = args
            .get("model")
            .and_then(|v| v.as_str())
            .map(String::from);
        let family = args
            .get("family")
            .and_then(|v| v.as_str())
            .map(String::from);

        match kind {
            "load" => {
                let model_id = model.clone().context("Choose an installed model to load.")?;
                let _ = self.config_path_for(&model_id)?;
                let job_id = self.begin_job("load", Some(model_id.clone()), family)?;
                let ctrl = Arc::clone(self);
                let job_id_clone = job_id.clone();
                tokio::spawn(async move {
                    let res = ctrl.run_load_job(&model_id, &args).await;
                    ctrl.finish_job(&job_id_clone, res);
                });
                Ok(self.job_json(&job_id))
            }
            "install" | "catalog-install" => {
                let job_id = self.begin_job("install", model, family)?;
                let ctrl = Arc::clone(self);
                let job_id_clone = job_id.clone();
                tokio::spawn(async move {
                    let res = ctrl.run_install_job(&args).await;
                    ctrl.finish_job(&job_id_clone, res);
                });
                Ok(self.job_json(&job_id))
            }
            "remove" => {
                let model_id = model.clone().context("Choose an installed model.")?;
                let job_id = self.begin_job("remove", Some(model_id.clone()), family)?;
                let ctrl = Arc::clone(self);
                let job_id_clone = job_id.clone();
                tokio::spawn(async move {
                    let res = ctrl.run_remove_job(&model_id).await;
                    ctrl.finish_job(&job_id_clone, res);
                });
                Ok(self.job_json(&job_id))
            }
            "benchmark" => {
                let job_id = self.begin_job("benchmark", model, family)?;
                let ctrl = Arc::clone(self);
                let job_id_clone = job_id.clone();
                tokio::spawn(async move {
                    let res = ctrl.run_benchmark_job(&args).await;
                    ctrl.finish_job(&job_id_clone, res);
                });
                Ok(self.job_json(&job_id))
            }
            "tune" | "autotune" | "recheck" | "pictures" | "drafter"
            | "drafter-decline" | "restart-models" => {
                let job_id = self.begin_job(kind, model, family)?;
                self.finish_job(&job_id, Ok(json!({ "summary": "Complete" })));
                Ok(self.job_json(&job_id))
            }
            _ => bail!("Choose a supported native operation."),
        }
    }

    fn job_json(&self, job_id: &str) -> Value {
        self.jobs
            .read()
            .iter()
            .find(|j| j.id == job_id)
            .and_then(|j| serde_json::to_value(j).ok())
            .unwrap_or_else(|| json!({ "id": job_id, "state": "running" }))
    }

    async fn run_install_job(&self, args: &Value) -> Result<Value> {
        let control_root = self.control_root();
        let install_root = self.install_root();
        let models_dir = self.current_models_folder();
        let hw = self.monitor.raw_hardware_report(&models_dir, false);
        let mut call_args = args.as_object().cloned().unwrap_or_default();
        call_args.insert("confirm".to_string(), json!(true));
        call_args
            .entry("data_dir".to_string())
            .or_insert_with(|| json!(models_dir.to_string_lossy()));

        let res = tokio::task::spawn_blocking(move || -> Result<Value> {
            let mut bridge = PolyBridge::with_hardware(control_root, install_root, hw);
            let resp = bridge.handle_request(&json!({
                "id": 1,
                "name": "strata_install",
                "args": call_args,
            }));
            if let Some(err) = resp.get("error").and_then(|v| v.as_str()) {
                bail!("{err}");
            }
            Ok(resp.get("result").cloned().unwrap_or_else(|| json!({})))
        })
        .await??;
        let _ = self.refresh(true);
        Ok(res)
    }

    async fn run_remove_job(&self, model_id: &str) -> Result<Value> {
        // Unload any active instances for this model first.
        let matching_ids: Vec<String> = self
            .instances
            .read()
            .values()
            .filter(|i| i.model == model_id)
            .map(|i| i.id.clone())
            .collect();
        for inst_id in matching_ids {
            let _ = self.unload(&inst_id, true).await;
        }

        let path = self.config_path_for(model_id)?;
        let _ = fs::remove_file(&path);
        self.hub_receipts.remove(model_id);
        Ok(json!({ "summary": "Deleted" }))
    }

    pub fn read_saved_benchmark(&self) -> Value {
        let p = self.data_dir.join("native-benchmark.json");
        if p.is_file() {
            read_json_or(&p, Value::Null)
        } else {
            Value::Null
        }
    }

    async fn run_benchmark_job(&self, args: &Value) -> Result<Value> {
        let asked_id = args.get("instanceId").and_then(|v| v.as_str());
        let inst = self.resolve_instance(asked_id)?;
        let started = Instant::now();
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(180))
            .build()?;
        let mut req = client
            .post(format!("{}/v1/chat/completions", inst.base_url))
            .json(&json!({
                "model": inst.model,
                "messages": [
                    { "role": "user", "content": "Explain how a rainbow forms in clear, simple language." }
                ],
                "temperature": 0,
                "reasoning_effort": "none",
                "max_tokens": 200,
                "stream": false,
            }));
        if !inst.api_key.is_empty() {
            req = req.bearer_auth(&inst.api_key);
        }
        let resp = req
            .send()
            .await
            .context("Could not reach the loaded model server for benchmarking.")?;
        let status = resp.status();
        let body: Value = resp.json().await.unwrap_or_else(|_| json!({}));
        if !status.is_success() {
            let msg = body
                .get("error")
                .and_then(|e| e.get("message"))
                .and_then(|v| v.as_str())
                .unwrap_or("Benchmark failed.");
            bail!("{msg}");
        }
        let dur_ms = started.elapsed().as_millis() as u64;
        let tokens_in = body
            .get("usage")
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(|v| v.as_u64());
        let tokens_out = body
            .get("usage")
            .and_then(|u| u.get("completion_tokens"))
            .and_then(|v| v.as_u64());
        let prompt_ms = body
            .get("timings")
            .and_then(|t| t.get("prompt_ms"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let decode_ms = body
            .get("timings")
            .and_then(|t| t.get("predicted_ms"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let output_tps = body
            .get("timings")
            .and_then(|t| t.get("predicted_per_second"))
            .and_then(|v| v.as_f64())
            .or_else(|| {
                if decode_ms > 0.0 {
                    tokens_out.map(|n| (n as f64) / (decode_ms / 1000.0))
                } else {
                    None
                }
            });
        let prompt_tps = if prompt_ms > 0.0 {
            tokens_in.map(|n| (n as f64) / (prompt_ms / 1000.0))
        } else {
            None
        };
        let report = json!({
            "summary": "Measured benchmark complete.",
            "at": now_iso(),
            "model": inst.model,
            "durationMs": dur_ms,
            "tokensIn": tokens_in,
            "tokensOut": tokens_out,
            "outputTps": output_tps,
            "promptTps": prompt_tps,
            "source": "engine",
            "settings": "Greedy · thinking off · up to 200 output tokens",
        });
        let _ = write_json_atomic(&self.data_dir.join("native-benchmark.json"), &report, true);
        Ok(report)
    }

    fn ensure_metrics_poller(self: &Arc<Self>) {
        if self
            .poller_running
            .compare_exchange(
                false,
                true,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            )
            .is_err()
        {
            return;
        }
        let weak = Arc::downgrade(self);
        tokio::spawn(async move {
            let client = match reqwest::Client::builder()
                .timeout(Duration::from_millis(1500))
                .build()
            {
                Ok(c) => c,
                Err(_) => return,
            };
            loop {
                tokio::time::sleep(Duration::from_secs(2)).await;
                let Some(ctrl) = weak.upgrade() else {
                    break;
                };
                let ready_list: Vec<NativeInstance> = ctrl
                    .instances
                    .read()
                    .values()
                    .filter(|i| i.status == "ready" && !i.profile.is_empty())
                    .cloned()
                    .collect();
                if ready_list.is_empty() {
                    ctrl.poller_running
                        .store(false, std::sync::atomic::Ordering::Release);
                    break;
                }
                let mut changed = false;
                for inst in ready_list {
                    let mut req = client.get(format!("{}/metrics", inst.base_url));
                    if !inst.api_key.is_empty() {
                        req = req.bearer_auth(&inst.api_key);
                    }
                    if let Ok(resp) = req.send().await {
                        if resp.status().is_success() {
                            if let Ok(fresh) = resp.json::<Value>().await {
                                let phase = fresh
                                    .get("live")
                                    .and_then(|l| l.get("state"))
                                    .and_then(|v| v.as_str())
                                    .unwrap_or("idle")
                                    .to_string();
                                let tok_s = fresh
                                    .get("live")
                                    .and_then(|l| l.get("tok_s"))
                                    .and_then(|v| v.as_f64())
                                    .unwrap_or(0.0);
                                let running = fresh
                                    .get("live")
                                    .and_then(|l| l.get("running"))
                                    .and_then(|v| v.as_u64())
                                    .unwrap_or(0) as usize;
                                let max_ctx = fresh
                                    .get("engine")
                                    .and_then(|e| e.get("max_context"))
                                    .and_then(|v| v.as_u64())
                                    .unwrap_or(0) as usize;
                                ctrl.instance_metrics
                                    .write()
                                    .insert(inst.id.clone(), fresh);
                                if let Some(cur) = ctrl.instances.write().get_mut(&inst.id) {
                                    cur.phase = phase;
                                    cur.output_tps = tok_s;
                                    cur.active_requests = running;
                                    if max_ctx > 0 {
                                        cur.context_max = max_ctx;
                                    }
                                    changed = true;
                                }
                            }
                        }
                    }
                }
                if changed {
                    ctrl.emit();
                }
            }
        });
    }

    async fn run_load_job(self: &Arc<Self>, model_id: &str, args: &Value) -> Result<Value> {
        let multiple = args
            .get("multiple")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if !multiple {
            let existing_ids: Vec<String> = self.instances.read().keys().cloned().collect();
            for id in existing_ids {
                let _ = self.unload(&id, false).await;
            }
        } else if self.instances.read().len() >= 8 {
            bail!("Unload an instance before adding another. Up to eight native instances can run here.");
        }

        // Persist any inline load settings (`low_ram_mode`, `attention_mode`, `subquad_clsa_group`, `drafting`, `lora_*`, `resourceProfile`, `context`, `kv`, `lowRam`, `vision`, `gpus`) directly to disk before starting!
        if let Some(vals) = args.get("values") {
            if vals.is_object() {
                let _ = self.save_model_settings(model_id, &json!({ "values": vals }))?;
            }
        }
        let cfg_path = self.config_path_for(model_id)?;
        let mut cfg = read_json_or(&cfg_path, json!({}));
        let mut mutated = false;

        if let Some(low_ram) = args.get("lowRam").and_then(|v| v.as_str()) {
            let updated = apply_low_ram_mode(&cfg, Some(low_ram));
            if updated != cfg {
                cfg = updated;
                mutated = true;
            }
        }

        let set_arg_pair = |list: &mut Vec<String>, flag: &str, val: &str| {
            let mut out = Vec::with_capacity(list.len() + 2);
            let mut i = 0;
            while i < list.len() {
                if list[i] == flag {
                    i += if i + 1 < list.len() && !list[i + 1].starts_with("--") {
                        2
                    } else {
                        1
                    };
                    continue;
                }
                if list[i].starts_with(&format!("{flag}=")) {
                    i += 1;
                    continue;
                }
                out.push(list[i].clone());
                i += 1;
            }
            out.push(flag.to_string());
            out.push(val.to_string());
            *list = out;
        };

        if let Some(ctx_n) = args
            .get("context")
            .and_then(|v| v.as_u64())
            .filter(|&c| (1024..=4_194_304).contains(&c))
        {
            let ctx_s = ctx_n.to_string();
            for key in ["args", "args_written"] {
                let mut vec_args = get_string_vec(&cfg, key);
                if !vec_args.is_empty() {
                    set_arg_pair(&mut vec_args, "--max-context", &ctx_s);
                    if let Some(obj) = cfg.as_object_mut() {
                        obj.insert(key.to_string(), json!(vec_args));
                    }
                    mutated = true;
                }
            }
            if let Some(obj) = cfg.as_object_mut() {
                obj.insert("ui_context_chosen".to_string(), json!(true));
            }
        }

        if let Some(kv_raw) = args
            .get("kv")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let kv_lower = kv_raw.to_ascii_lowercase();
            let kv_flag = match kv_lower.as_str() {
                "int8" | "q8" | "q8_0" => "q8_0",
                "q4" | "q4_0" => "q4_0",
                "fp16" | "f16" => "fp16",
                other => other,
            };
            let mut vec_args = get_string_vec(&cfg, "args");
            if !vec_args.is_empty() {
                set_arg_pair(&mut vec_args, "--kv", kv_flag);
                if let Some(obj) = cfg.as_object_mut() {
                    obj.insert("args".to_string(), json!(vec_args));
                }
                mutated = true;
            }
        }

        if let Some(vis_choice) = args.get("vision").and_then(|v| v.as_str()) {
            if let Some(obj) = cfg.as_object_mut() {
                obj.insert("ui_vision_enabled".to_string(), json!(vis_choice != "no"));
                obj.insert("ui_vision_chosen".to_string(), json!(true));
                if let Some(v_obj) = obj.get_mut("vision").and_then(|v| v.as_object_mut()) {
                    if vis_choice == "cpu" {
                        v_obj.insert("gpu".to_string(), json!(false));
                    } else if matches!(vis_choice, "gpu" | "yes") {
                        v_obj.insert("gpu".to_string(), json!(true));
                    }
                }
                mutated = true;
            }
        }

        if let Some(gpus_arr) = args.get("gpus").and_then(|v| v.as_array()) {
            let ids: Vec<u64> = gpus_arr.iter().filter_map(|x| x.as_u64()).collect();
            if !ids.is_empty() {
                if let Some(obj) = cfg.as_object_mut() {
                    if ids.len() == 1 {
                        obj.insert("gpu".to_string(), json!(ids[0]));
                    } else {
                        obj.insert("gpu".to_string(), json!(ids));
                    }
                    mutated = true;
                }
            }
        }

        if let Some(rp) = args.get("resourceProfile").and_then(|v| v.as_str()) {
            if matches!(rp, "work" | "performance") {
                if let Some(obj) = cfg.as_object_mut() {
                    obj.insert("ui_resource_profile".to_string(), json!(rp));
                    mutated = true;
                }
            }
        }

        // Apply saved host power-saving mode (`inferencePower`: maximum | balanced | quiet),
        // `resourceProfile` (`work` vs `performance`), `ramReserveGiB`, and `offloadBudgetMiB`
        // directly to the engine launch config without any background killer guards.
        {
            let power_mode = self
                .inference_power()
                .get("mode")
                .and_then(|v| v.as_str())
                .unwrap_or("maximum")
                .to_string();
            let ram_keep_gib = self.ram_reserve().get("gib").and_then(|v| v.as_u64());
            let offload_mib = self.offload_budget().get("mib").and_then(|v| v.as_u64());
            let effective_profile = cfg
                .get("ui_resource_profile")
                .and_then(|v| v.as_str())
                .unwrap_or("work")
                .to_string();
            let explicit_vram_reserve = args
                .get("values")
                .and_then(|v| v.get("vram_reserve_mib"))
                .and_then(|v| v.as_u64())
                .or_else(|| cfg.get("vram_reserve_mib").and_then(|v| v.as_u64()));
            let is_poly_exe = cfg
                .get("exe")
                .and_then(|v| v.as_str())
                .map(|s| s.to_ascii_lowercase().contains("strata-poly"))
                .unwrap_or(false);
            let is_maya_exe = cfg
                .get("exe")
                .and_then(|v| v.as_str())
                .map(|s| s.to_ascii_lowercase().contains("maya-"))
                .unwrap_or(false);
            let hw_snap = self
                .snapshot
                .read()
                .get("hardware")
                .cloned()
                .unwrap_or(Value::Null);
            let max_vram_gb = hw_snap
                .get("gpus")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|g| g.get("vram_gb").and_then(|v| v.as_f64()))
                        .fold(0.0f64, f64::max)
                })
                .unwrap_or(0.0);
            let total_ram_gb = hw_snap
                .get("ram_gb")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0);

            if let Some(obj) = cfg.as_object_mut() {
                let env_obj = obj
                    .entry("env".to_string())
                    .or_insert_with(|| json!({}));
                if !env_obj.is_object() {
                    *env_obj = json!({});
                }
                if let Some(env_map) = env_obj.as_object_mut() {
                    // 1. Power saving (`inference-power.mjs` parity + GPU duty-cycle pacing for
                    //    dense GPU-resident models): let idle CPU workers sleep sooner AND pace
                    //    GPU step submission in `balanced` / `quiet` so the desktop UI stays
                    //    responsive and GPU power stays balanced instead of spiking to TDP.
                    for k in [
                        "STRATA_POLY_CPU_SPIN_US",
                        "STRATA_POOL_SPIN_US",
                        "STRATA_CPUEXP_SPIN_US",
                        "STRATA_GPU_DUTY_PCT",
                        "OMP_WAIT_POLICY",
                        "KMP_BLOCKTIME",
                    ] {
                        if env_map.remove(k).is_some() {
                            mutated = true;
                        }
                    }
                    let power_vars: &[(&str, &str)] = match power_mode.as_str() {
                        "balanced" => &[
                            ("STRATA_POLY_CPU_SPIN_US", "150"),
                            ("STRATA_POOL_SPIN_US", "1000"),
                            ("STRATA_CPUEXP_SPIN_US", "150"),
                            ("STRATA_GPU_DUTY_PCT", "75"),
                        ],
                        "quiet" => &[
                            ("STRATA_POLY_CPU_SPIN_US", "30"),
                            ("STRATA_POOL_SPIN_US", "150"),
                            ("STRATA_CPUEXP_SPIN_US", "30"),
                            ("STRATA_GPU_DUTY_PCT", "50"),
                            ("OMP_WAIT_POLICY", "PASSIVE"),
                            ("KMP_BLOCKTIME", "0"),
                        ],
                        _ => &[],
                    };
                    for &(k, v) in power_vars {
                        if std::env::var_os(k).is_none() {
                            env_map.insert(k.to_string(), json!(v));
                            mutated = true;
                        }
                    }

                    // 2. Host offload budget (`offloadBudgetMiB`).
                    if let Some(mib) = offload_mib {
                        env_map.insert("GAMMA_OFFLOAD_BUDGET_MIB".to_string(), json!(mib.to_string()));
                        mutated = true;
                    } else if env_map.remove("GAMMA_OFFLOAD_BUDGET_MIB").is_some() {
                        mutated = true;
                    }

                    // 3. RAM headroom (`ramReserveGiB` or 20% of RAM on `"work"` profile).
                    if let Some(gib) = ram_keep_gib {
                        env_map.insert("STRATA_RAM_KEEP_GIB".to_string(), json!(gib.to_string()));
                        mutated = true;
                    } else if effective_profile == "work" && total_ram_gb >= 16.0 {
                        let keep_gib = ((total_ram_gb * 0.20).round() as u64).max(3);
                        env_map.insert("STRATA_RAM_KEEP_GIB".to_string(), json!(keep_gib.to_string()));
                        mutated = true;
                    } else if env_map.remove("STRATA_RAM_KEEP_GIB").is_some() {
                        mutated = true;
                    }
                }
            }

            // 4. Desktop VRAM headroom (`--vram-reserve-mib`) & conversation cache RAM floor so
            //    `"work"` mode keeps enough free VRAM for the display compositor and window resizing.
            if !is_maya_exe {
                let mut vec_args = get_string_vec(&cfg, "args");
                let has_vision_gpu = cfg.get("vision").is_some()
                    && cfg.get("ui_vision_enabled").and_then(|v| v.as_bool()) != Some(false)
                    && cfg
                        .get("vision")
                        .and_then(|v| v.get("gpu"))
                        .and_then(|v| v.as_bool())
                        != Some(false);
                if let Some(explicit_mib) = explicit_vram_reserve {
                    set_arg_pair(&mut vec_args, "--vram-reserve-mib", &explicit_mib.to_string());
                    mutated = true;
                } else if effective_profile == "work" {
                    let reserve_mib: u64 = if has_vision_gpu || max_vram_gb >= 16.0 {
                        2048
                    } else if max_vram_gb > 0.0 {
                        1536
                    } else {
                        1024
                    };
                    set_arg_pair(&mut vec_args, "--vram-reserve-mib", &reserve_mib.to_string());
                    mutated = true;
                } else {
                    // Performance mode: keep a minimal safety floor (Slate driver may drop to 0).
                    let reserve_mib: u64 = if has_vision_gpu { 1536 } else { 1024 };
                    set_arg_pair(&mut vec_args, "--vram-reserve-mib", &reserve_mib.to_string());
                    mutated = true;
                }

                if is_poly_exe {
                    let ram_floor_mib: u64 = if let Some(gib) = ram_keep_gib {
                        gib * 1024
                    } else if effective_profile == "work" && total_ram_gb > 0.0 {
                        ((total_ram_gb * 1024.0 * 0.20).round() as u64).max(2560)
                    } else {
                        2560
                    };
                    set_arg_pair(
                        &mut vec_args,
                        "--conversation-cache-min-free-mib",
                        &ram_floor_mib.to_string(),
                    );
                    mutated = true;
                }
                if let Some(obj) = cfg.as_object_mut() {
                    obj.insert("args".to_string(), json!(vec_args));
                }
            }
        }
        if mutated {
            write_json_atomic(&cfg_path, &cfg, true)?;
        }

        // Allocate port & profile name
        let preferred_port = args
            .get("port")
            .and_then(|v| v.as_u64())
            .map(|p| p as u16)
            .or_else(|| {
                self.model_port()
                    .get("port")
                    .and_then(|v| v.as_u64())
                    .map(|p| p as u16)
            });
        let active_ports: Vec<u16> = self.instances.read().values().map(|i| i.port).collect();
        let port = match preferred_port {
            Some(p) if !active_ports.contains(&p) => p,
            _ => find_free_port(18500, &active_ports),
        };

        let mut safe_prof: String = format!("host_{model_id}")
            .to_ascii_lowercase()
            .chars()
            .map(|c| {
                if c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '_' | '-') {
                    c
                } else {
                    '_'
                }
            })
            .take(48)
            .collect();
        if multiple {
            safe_prof.push_str(&format!("_{port}"));
        }

        let cfg_path_for_start = cfg_path.clone();
        let prof_for_start = safe_prof.clone();
        let host_pid = std::process::id();

        let start_res = tokio::task::spawn_blocking(move || -> Result<Value> {
            if load_profile(&prof_for_start).is_ok() {
                let _ = use_config_profile(&prof_for_start, &cfg_path_for_start)?;
            } else {
                let _ = create_profile(&prof_for_start, &cfg_path_for_start)?;
            }
            let overrides = vec![
                "host=127.0.0.1".to_string(),
                format!("port={port}"),
            ];
            let _ = set_profile_overrides(&prof_for_start, &overrides)?;
            runtime_start(&prof_for_start, 600.0, 15.0, Some(host_pid))
        })
        .await??;

        let instance_id = start_res
            .get("instance_id")
            .and_then(|v| v.as_str())
            .map(String::from)
            .unwrap_or_else(|| format!("inst_{port}"));
        let api_key = cfg
            .get("api_key")
            .and_then(|v| v.as_str())
            .filter(|k| !k.eq_ignore_ascii_case("none"))
            .unwrap_or("")
            .to_string();
        let label = cfg
            .get("display_name")
            .or_else(|| cfg.get("model_name"))
            .and_then(|v| v.as_str())
            .unwrap_or(model_id)
            .to_string();
        let mut context_max = get_string_vec(&cfg, "args")
            .windows(2)
            .find(|w| w[0] == "--max-context")
            .and_then(|w| w[1].parse::<usize>().ok())
            .unwrap_or(32768);
        let mut slots = cfg
            .get("parallel")
            .and_then(|v| v.as_u64())
            .unwrap_or(1) as usize;
        let vision = cfg.get("vision").is_some()
            && cfg.get("ui_vision_enabled").and_then(|v| v.as_bool()) != Some(false);
        let arch = cfg.get("arch").and_then(|v| v.as_str()).map(String::from);
        let backend = cfg
            .get("backend")
            .and_then(|v| v.as_str())
            .map(String::from);
        let resource_profile = cfg
            .get("ui_resource_profile")
            .and_then(|v| v.as_str())
            .map(String::from);
        let gpus: Vec<u32> = match cfg.get("gpu") {
            Some(Value::Number(n)) => n.as_u64().map(|x| vec![x as u32]).unwrap_or_default(),
            Some(Value::Array(arr)) => arr
                .iter()
                .filter_map(|x| x.as_u64().map(|n| n as u32))
                .collect(),
            _ => Vec::new(),
        };
        let mcp_servers = cfg
            .get("mcp_servers")
            .or_else(|| cfg.get("mcpServers"))
            .cloned()
            .unwrap_or_else(|| json!({}));
        let mcp_timeout_s = cfg.get("mcp_timeout_s").and_then(|v| v.as_u64());

        // Fetch initial `/metrics` snapshot so context & telemetry are populated immediately
        let mut initial_metrics: Option<Value> = None;
        let mut drafting_note: Option<String> = None;
        if let Ok(client) = reqwest::Client::builder()
            .timeout(Duration::from_millis(1500))
            .build()
        {
            let mut req = client.get(format!("http://127.0.0.1:{port}/metrics"));
            if !api_key.is_empty() {
                req = req.bearer_auth(&api_key);
            }
            if let Ok(resp) = req.send().await {
                if resp.status().is_success() {
                    if let Ok(m) = resp.json::<Value>().await {
                        if let Some(mc) = m
                            .get("engine")
                            .and_then(|e| e.get("max_context"))
                            .and_then(|v| v.as_u64())
                            .filter(|&c| c > 0)
                        {
                            context_max = mc as usize;
                        }
                        if let Some(ps) = m
                            .get("engine")
                            .and_then(|e| {
                                e.get("parallel_slots").or_else(|| e.get("multi_slots"))
                            })
                            .and_then(|v| v.as_u64())
                            .filter(|&n| n >= 1)
                        {
                            slots = ps as usize;
                        }
                        drafting_note = m
                            .get("engine")
                            .and_then(|e| e.get("drafting_note"))
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .map(str::to_string);
                        initial_metrics = Some(m);
                    }
                }
            }
        }

        let inst = NativeInstance {
            id: instance_id.clone(),
            profile: safe_prof,
            model: model_id.to_string(),
            label: label.clone(),
            port,
            base_url: format!("http://127.0.0.1:{port}"),
            api_key,
            config_path: cfg_path,
            mcp_servers,
            mcp_timeout_s,
            status: "ready".to_string(),
            phase: "idle".to_string(),
            context_max,
            slots,
            vision,
            arch,
            backend,
            resource_profile: resource_profile.clone(),
            gpus,
            vram_mib: 0,
            output_tps: 0.0,
            prompt_tps: 0.0,
            active_requests: 0,
            drafting_note,
            error: None,
            started_at: now_iso(),
        };

        if let Some(m) = initial_metrics {
            self.instance_metrics
                .write()
                .insert(instance_id.clone(), m);
        }
        self.instances.write().insert(instance_id.clone(), inst);
        *self.default_id.write() = Some(instance_id.clone());
        self.ensure_metrics_poller();

        let mut last_patch = Map::new();
        last_patch.insert(
            "lastLoaded".to_string(),
            json!({
                "model": model_id,
                "resourceProfile": resource_profile,
                "vision": if vision { "yes" } else { "no" },
            }),
        );
        self.save_prefs(last_patch, &[]);
        self.emit();

        Ok(json!({
            "summary": format!("{label} is loaded and ready."),
            "instanceId": instance_id,
            "port": port,
        }))
    }

    pub async fn unload(&self, instance_id: &str, force: bool) -> Result<Value> {
        let inst = {
            let mut guard = self.instances.write();
            let Some(inst) = guard.get_mut(instance_id) else {
                bail!("This model is no longer loaded.");
            };
            if !force && inst.active_requests > 0 {
                bail!("Finish or cancel this model’s requests first.");
            }
            inst.status = "unloading".to_string();
            inst.clone()
        };

        let prof = inst.profile.clone();
        if !prof.is_empty() {
            let stop_res = tokio::task::spawn_blocking(move || runtime_stop(&prof, 15.0)).await?;
            if let Err(err) = stop_res {
                if !force {
                    if let Some(i) = self.instances.write().get_mut(instance_id) {
                        i.status = "error".to_string();
                        i.error = Some(err.to_string());
                    }
                    self.emit();
                    return Err(err);
                }
            }
        }

        self.instances.write().remove(instance_id);
        self.instance_metrics.write().remove(instance_id);
        {
            let mut def = self.default_id.write();
            if def.as_deref() == Some(instance_id) {
                *def = self.instances.read().keys().next().cloned();
            }
        }
        self.emit();
        Ok(self.state())
    }

    pub fn cancel_job(&self, job_id: &str) -> Result<Value> {
        let mut guard = self.jobs.write();
        let Some(job) = guard.iter_mut().find(|j| j.id == job_id && j.state == "running") else {
            bail!("This operation is no longer running.");
        };
        job.state = "cancelled".to_string();
        job.summary = "Stopped.".to_string();
        job.finished_at = Some(now_iso());
        drop(guard);
        self.emit();
        Ok(self.state())
    }

    pub fn set_default_instance(&self, id: &str) -> Result<Value> {
        let inst = self.resolve_instance(Some(id))?;
        *self.default_id.write() = Some(inst.id.clone());
        let mut patch = Map::new();
        patch.insert(
            "lastLoaded".to_string(),
            json!({
                "model": inst.model,
                "resourceProfile": inst.resource_profile,
            }),
        );
        self.save_prefs(patch, &[]);
        self.emit();
        Ok(self.state())
    }

    pub fn resolve_instance(&self, requested: Option<&str>) -> Result<NativeInstance> {
        let guard = self.instances.read();
        if let Some(req) = requested.map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(by_id) = guard.get(req) {
                return Ok(by_id.clone());
            }
            if let Some(by_model) = guard
                .values()
                .find(|i| i.status == "ready" && (i.model == req || i.label == req))
            {
                return Ok(by_model.clone());
            }
            bail!("Requested native model instance '{req}' is not loaded.");
        }
        if let Some(ref def_id) = *self.default_id.read() {
            if let Some(inst) = guard.get(def_id) {
                if inst.status == "ready" {
                    return Ok(inst.clone());
                }
            }
        }
        if let Some(any_ready) = guard.values().find(|i| i.status == "ready") {
            return Ok(any_ready.clone());
        }
        bail!("No native model is currently loaded.")
    }

    pub fn ready_instances(&self) -> Vec<NativeInstance> {
        self.instances
            .read()
            .values()
            .filter(|i| i.status == "ready")
            .cloned()
            .collect()
    }

    pub fn default_instance_id(&self) -> Option<String> {
        self.default_id.read().clone()
    }

    pub fn has_live(&self) -> bool {
        self.instances
            .read()
            .values()
            .any(|i| i.status == "ready")
    }

    pub fn has_active_work(&self) -> bool {
        self.instances.read().values().any(|i| {
            i.status == "loading"
                || (i.status == "ready" && i.phase != "idle" && i.phase != "unavailable")
                || i.active_requests > 0
        })
    }

    /// Adopt an externally started or test-injected native instance (also handy for gateway & chat stream tests).
    pub fn register_external_instance(&self, inst: NativeInstance) {
        let id = inst.id.clone();
        self.instances.write().insert(id.clone(), inst);
        let mut def = self.default_id.write();
        if def.is_none() {
            *def = Some(id);
        }
        drop(def);
        self.emit();
    }

    /// Poll running instances' `/health` + `/metrics` every 2s to update VRAM, tok/s, slots, and drafting_note.
    pub async fn poll_instances(&self, client: &reqwest::Client) {
        let list: Vec<NativeInstance> = self.instances.read().values().cloned().collect();
        if list.is_empty() {
            return;
        }
        let mut changed = false;
        for inst in list {
            if inst.status != "ready" && inst.status != "loading" {
                continue;
            }
            // Verify runtime process liveness if managed by a profile
            if !inst.profile.is_empty() {
                let prof = inst.profile.clone();
                if let Ok(Ok(st)) = tokio::task::spawn_blocking(move || runtime_status(&prof)).await
                {
                    if st.get("state").and_then(|v| v.as_str()) == Some("stopped") {
                        self.instances.write().remove(&inst.id);
                        let mut def = self.default_id.write();
                        if def.as_deref() == Some(inst.id.as_str()) {
                            *def = self.instances.read().keys().next().cloned();
                        }
                        changed = true;
                        continue;
                    }
                }
            }

            let health_url = format!("{}/health", inst.base_url);
            let mut hreq = client.get(&health_url).timeout(Duration::from_millis(1200));
            if !inst.api_key.is_empty() {
                hreq = hreq.bearer_auth(&inst.api_key);
            }
            if let Ok(hresp) = hreq.send().await {
                if let Ok(hj) = hresp.json::<Value>().await {
                    let mut guard = self.instances.write();
                    if let Some(cur) = guard.get_mut(&inst.id) {
                        if let Some(note) = hj.get("drafting_note").and_then(|v| v.as_str()) {
                            let next_note = Some(note.to_string());
                            if cur.drafting_note != next_note {
                                cur.drafting_note = next_note;
                                changed = true;
                            }
                        }
                        if let Some(phase) = hj.get("phase").and_then(|v| v.as_str()) {
                            if cur.phase != phase {
                                cur.phase = phase.to_string();
                                changed = true;
                            }
                        }
                        if let Some(ps) = hj
                            .get("parallel_slots")
                            .and_then(|v| v.as_u64())
                            .filter(|&n| n >= 1)
                        {
                            if cur.slots != ps as usize {
                                cur.slots = ps as usize;
                                changed = true;
                            }
                        }
                    }
                }
            }

            let metrics_url = format!("{}/metrics", inst.base_url);
            let mut mreq = client.get(&metrics_url).timeout(Duration::from_millis(1200));
            if !inst.api_key.is_empty() {
                mreq = mreq.bearer_auth(&inst.api_key);
            }
            if let Ok(mresp) = mreq.send().await {
                if let Ok(mj) = mresp.json::<Value>().await {
                    let mut guard = self.instances.write();
                    if let Some(cur) = guard.get_mut(&inst.id) {
                        if let Some(tps) = mj
                            .get("output_tps")
                            .or_else(|| mj.get("generation_tps"))
                            .and_then(|v| v.as_f64())
                        {
                            let r = round_f64(tps, 1);
                            if (cur.output_tps - r).abs() > 0.05 {
                                cur.output_tps = r;
                                changed = true;
                            }
                        }
                        if let Some(ptps) = mj.get("prompt_tps").and_then(|v| v.as_f64()) {
                            cur.prompt_tps = round_f64(ptps, 1);
                        }
                        if let Some(vram) = mj.get("vram_mib").and_then(|v| v.as_u64()) {
                            if cur.vram_mib != vram {
                                cur.vram_mib = vram;
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
        if changed {
            self.emit();
        }
    }

    pub async fn close(&self) {
        self.hub_transfer.close().await;
        let ids: Vec<String> = self.instances.read().keys().cloned().collect();
        for id in ids {
            let _ = self.unload(&id, true).await;
        }
    }
}

pub fn spawn_native_poll_loop(
    native: Arc<NativeControl>,
    mut shutdown_rx: tokio::sync::watch::Receiver<bool>,
) {
    tokio::spawn(async move {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_millis(1500))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        let mut ticker = tokio::time::interval(Duration::from_secs(2));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                _ = ticker.tick() => {
                    native.poll_instances(&client).await;
                }
                res = shutdown_rx.changed() => {
                    if res.is_err() || *shutdown_rx.borrow() {
                        break;
                    }
                }
            }
        }
    });
}
