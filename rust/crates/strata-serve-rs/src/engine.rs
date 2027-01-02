//! Resident `StrataEngine` (`[exe, "--serve", *args]`) subprocess driver, Maya-L & Slate-XTX 7900
//! environment guards, HIP runtime & discrete memory-guard `LD_PRELOAD` setup, `INFO` / `READY`
//! startup handshake with transient GPU, `kv_pin_refused`, and VRAM-short drafter retries,
//! thread-safe FIFO `GEN` / `GENI` (`bin=N` binary int32 LE tokens) streaming, prompt-stall
//! single reload retry, and instant `STOP\n` cancellation on client disconnect.
//! Port of `StrataEngine`, `_apply_maya_cache_env`, `hip_env_guard`, and `strip_kv_resident_args`
//! from `serve/server.py` and `app/host/server/hip-memory-guard.mjs`.

use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use strata_core::hardware::host_avail_ram_mib;
use strata_core::slate;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{mpsc, Mutex as AsyncMutex};
use tokio_util::sync::CancellationToken;

use crate::sampling::{logit_bias_engine_key, wire_keys, SamplingParams};
use crate::vision::VisionConfig;

/// Strip `--kv-resident N` and `--kv-resident=N` arguments when host RAM pinning is refused.
pub fn strip_kv_resident_args(args: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let mut skip_next = false;
    for arg in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if arg == "--kv-resident" {
            skip_next = true;
            continue;
        }
        if arg.starts_with("--kv-resident=") {
            continue;
        }
        out.push(arg.clone());
    }
    out
}

/// Detect whether startup output indicates `--kv-resident` host RAM pinning was refused.
pub fn kv_pin_refused(log_text: &str) -> bool {
    log_text.contains("KV streaming: cannot pin")
        || log_text.contains("or run without --kv-resident")
        || log_text.contains("cannot pin host RAM")
}

/// Detect whether startup output indicates GPU VRAM exhaustion during load (eligible for no-drafter retry).
pub fn is_vram_short_failure(log_text: &str) -> bool {
    let lower = log_text.to_ascii_lowercase();
    lower.contains("out of memory")
        || lower.contains("hip_error_out_of_memory")
        || lower.contains("cudaerroroutofmemory")
        || lower.contains("draft head does not fit")
        || lower.contains("short of memory")
        || lower.contains("not enough free vram")
}

/// Detect transient GPU queue teardown / ROCm HSA startup failures eligible for backoff retry.
pub fn is_transient_gpu_failure(log_text: &str, elapsed: Duration, exit_code: Option<i32>) -> bool {
    if log_text.contains("hsa_exception")
        || log_text.contains("HSA_STATUS_ERROR")
        || log_text.contains("hsaKmt")
    {
        return true;
    }
    // Empty engine log within 30s with non-argument-error exit code
    let non_launcher_lines = log_text
        .lines()
        .any(|l| !l.trim().is_empty() && !l.trim_start().starts_with("[strata]"));
    !non_launcher_lines && elapsed < Duration::from_secs(30) && exit_code != Some(1) && exit_code != Some(2)
}

/// Exact port of `_apply_maya_cache_env` (`server.py` lines 6482–6503):
/// configures multi-chat RAM slot parking and proportional restore-point budgets on `maya-nemochonk`.
pub fn apply_maya_cache_env(
    exe: &str,
    env: &mut HashMap<String, String>,
    avail_mib_override: Option<u64>,
) {
    let exe_name = Path::new(exe)
        .file_name()
        .map(|s| s.to_string_lossy())
        .unwrap_or_default();
    if exe_name != "maya-nemochonk" && exe_name != "maya-nemochonk.exe" {
        return;
    }
    let ram_mib = avail_mib_override.unwrap_or_else(host_avail_ram_mib);
    if ram_mib < 4096 {
        return;
    }
    if !env.contains_key("MAYA_NC_SLOT_KEEP") && !env.contains_key("MAYA_Q4_SLOT_KEEP") {
        env.insert("MAYA_NC_SLOT_KEEP".into(), "1".into());
    }
    if !env.contains_key("MAYA_NC_SLOT_CAP") && !env.contains_key("MAYA_Q4_SLOT_CAP") {
        env.insert(
            "MAYA_NC_SLOT_CAP".into(),
            if ram_mib >= 32768 { "6" } else { "4" }.into(),
        );
    }
    if !env.contains_key("MAYA_NC_SLOT_MIB") && !env.contains_key("MAYA_Q4_SLOT_MIB") {
        let slot_mib = (ram_mib / 8).clamp(1536, 12288);
        env.insert("MAYA_NC_SLOT_MIB".into(), slot_mib.to_string());
    }
    env.entry("MAYA_NC_SLOT_POINTS".into())
        .or_insert_with(|| "3".into());
    env.entry("MAYA_Q4_SNAPSHOTS".into()).or_insert_with(|| {
        if ram_mib >= 24576 { "16" } else { "10" }.into()
    });
    env.entry("MAYA_Q4_SNAPSHOT_MIB".into()).or_insert_with(|| {
        let snap_mib = (ram_mib / 16).clamp(1536, 6144);
        snap_mib.to_string()
    });
    env.entry("MAYA_NC_VISION_CACHE_MIB".into())
        .or_insert_with(|| "1024".into());
}

fn dir_is_writable(p: &Path) -> bool {
    if !p.is_dir() {
        return false;
    }
    let probe = p.join(format!(".strata-probe-{}", std::process::id()));
    match OpenOptions::new().write(true).create(true).truncate(true).open(&probe) {
        Ok(_) => {
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

/// Exact port of `hip_env_guard` (`server.py` lines 6505–6535).
pub fn hip_env_guard(
    env: &mut HashMap<String, String>,
    backend: &str,
    fallback_base: Option<&Path>,
) -> Vec<String> {
    let mut notes = Vec::new();
    if !backend.eq_ignore_ascii_case("hip") {
        return notes;
    }
    for key in ["HIP_PATH", "HIP_DEVICE_LIB_PATH", "LLVM_PATH"] {
        if let Some(val) = env.get(key).cloned() {
            if !val.is_empty() && !Path::new(&val).exists() {
                env.remove(key);
                notes.push(format!("{key}={val} does not exist: not passed to the engine"));
            }
        }
    }
    let bad_tmp: Vec<&str> = ["TEMP", "TMP", "TMPDIR"]
        .into_iter()
        .filter(|&k| {
            env.get(k)
                .filter(|v| !v.is_empty())
                .map(|v| !dir_is_writable(Path::new(v)))
                .unwrap_or(false)
        })
        .collect();
    if !bad_tmp.is_empty() {
        let mut candidates = Vec::new();
        if let Some(base) = fallback_base {
            candidates.push(base.join("tmp"));
        }
        candidates.push(std::env::temp_dir().join("strata-hip-tmp"));
        for cand in candidates {
            let _ = fs::create_dir_all(&cand);
            if dir_is_writable(&cand) {
                let s = cand.to_string_lossy().into_owned();
                for k in &bad_tmp {
                    notes.push(format!("{k} is not writable: using {s}"));
                    env.insert((*k).to_string(), s.clone());
                }
                break;
            }
        }
    }
    notes
}

/// Apply `LD_LIBRARY_PATH` (`lib_dirs` + `BUILD.json` `lib_dirs` + `POLYSTRATA_GPU_RUNTIME_DIR`)
/// and `POLYSTRATA_MEMORY_GUARD_LIBRARY` (`LD_PRELOAD` on Linux HIP discrete non-UMA GPUs).
pub fn apply_runtime_library_env(
    exe: &str,
    backend: &str,
    is_uma_gpu: bool,
    cfg_lib_dirs: &[String],
    env: &mut HashMap<String, String>,
) {
    let mut dirs: Vec<String> = Vec::new();
    let mut push_unique = |d: String| {
        if !d.is_empty() && Path::new(&d).is_dir() && !dirs.contains(&d) {
            dirs.push(d);
        }
    };
    for d in cfg_lib_dirs {
        push_unique(d.clone());
    }
    if let Some(parent) = Path::new(exe).parent() {
        let build_json = parent.join("BUILD.json");
        if let Ok(raw) = fs::read_to_string(&build_json) {
            if let Ok(val) = serde_json::from_str::<Value>(&raw) {
                if let Some(arr) = val.get("lib_dirs").and_then(|v| v.as_array()) {
                    for item in arr {
                        if let Some(s) = item.as_str() {
                            let resolved = if Path::new(s).is_absolute() {
                                PathBuf::from(s)
                            } else {
                                parent.join(s)
                            };
                            push_unique(resolved.to_string_lossy().into_owned());
                        }
                    }
                }
            }
        }
    }
    if let Some(rt_dir) = env
        .get("POLYSTRATA_GPU_RUNTIME_DIR")
        .cloned()
        .or_else(|| std::env::var("POLYSTRATA_GPU_RUNTIME_DIR").ok())
    {
        push_unique(rt_dir);
    }

    if !dirs.is_empty() {
        let var_name = if cfg!(windows) { "PATH" } else { "LD_LIBRARY_PATH" };
        let sep = if cfg!(windows) { ";" } else { ":" };
        let inherited = if cfg!(windows) {
            let existing_key = env
                .keys()
                .find(|k| k.eq_ignore_ascii_case("path"))
                .cloned();
            let val = existing_key
                .as_ref()
                .and_then(|k| env.get(k))
                .cloned()
                .or_else(|| std::env::var("PATH").ok())
                .unwrap_or_default();
            env.retain(|k, _| !k.eq_ignore_ascii_case("path"));
            val
        } else {
            env.get(var_name)
                .cloned()
                .or_else(|| std::env::var(var_name).ok())
                .unwrap_or_default()
        };
        if !inherited.is_empty() {
            dirs.push(inherited);
        }
        env.insert(var_name.to_string(), dirs.join(sep));
    }

    // Discrete HIP memory guard (`POLYSTRATA_MEMORY_GUARD_LIBRARY` -> `LD_PRELOAD`)
    if cfg!(target_os = "linux") && backend.eq_ignore_ascii_case("hip") && !is_uma_gpu {
        let guard_lib = env
            .get("POLYSTRATA_MEMORY_GUARD_LIBRARY")
            .cloned()
            .or_else(|| std::env::var("POLYSTRATA_MEMORY_GUARD_LIBRARY").ok());
        if let Some(lib_path) = guard_lib {
            if !lib_path.is_empty() && Path::new(&lib_path).is_file() {
                let existing = env
                    .get("LD_PRELOAD")
                    .cloned()
                    .or_else(|| std::env::var("LD_PRELOAD").ok())
                    .unwrap_or_default();
                let mut entries: Vec<&str> = existing
                    .split([':', ' '])
                    .filter(|s| !s.is_empty())
                    .collect();
                if !entries.contains(&lib_path.as_str()) {
                    entries.insert(0, lib_path.as_str());
                    env.insert("LD_PRELOAD".to_string(), entries.join(":"));
                }
            }
        }
    }
}

/// Apply `--attention` (`attention_mode`) + `STRATA_SUBQUAD_CLSA` (`subquad_clsa_group`)
/// and embedded `--mmproj` (`vision.embedded == true` on `strata-poly`) to engine launch args & env.
pub fn apply_attention_and_vision_args(
    args: &mut Vec<String>,
    env: &mut HashMap<String, String>,
    attention_mode: Option<&str>,
    subquad_clsa_group: Option<&str>,
    vision: Option<&VisionConfig>,
) {
    if let Some(mode_raw) = attention_mode {
        let mode = mode_raw.trim().to_ascii_lowercase();
        if matches!(mode.as_str(), "standard" | "subquadratic") {
            let has_attn = args
                .iter()
                .any(|a| a == "--attention" || a.starts_with("--attention="));
            if !has_attn {
                args.push("--attention".into());
                args.push(mode.clone());
            }
            if mode == "subquadratic" && subquad_clsa_group.map(str::trim) == Some("4") {
                env.entry("STRATA_SUBQUAD_CLSA".into())
                    .or_insert_with(|| "group=4".into());
            }
        }
    }
    if let Some(v) = vision {
        if v.is_embedded_mmproj() {
            let has_mmproj = args
                .iter()
                .any(|a| a == "--mmproj" || a.starts_with("--mmproj="));
            if !has_mmproj {
                if let Some(ref mp) = v.mmproj {
                    args.push("--mmproj".into());
                    args.push(mp.clone());
                }
            }
        }
    }
}

fn is_maya_nemochonk_exe(exe: &str) -> bool {
    let name = Path::new(exe)
        .file_name()
        .map(|s| s.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    matches!(name.as_str(), "maya-nemochonk" | "maya-nemochonk.exe")
}

fn is_poly_exe(exe: &str) -> bool {
    let stem = Path::new(exe)
        .file_stem()
        .map(|s| s.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    matches!(stem.as_str(), "strata-poly" | "strata-glm")
}

fn strip_flag_with_val(args: &[String], flag: &str) -> Vec<String> {
    let mut out = Vec::with_capacity(args.len());
    let eq_pfx = format!("{flag}=");
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag {
            i += if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                2
            } else {
                1
            };
            continue;
        }
        if args[i].starts_with(&eq_pfx) {
            i += 1;
            continue;
        }
        out.push(args[i].clone());
        i += 1;
    }
    out
}

fn extract_arg_str<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    let eq_pfx = format!("{flag}=");
    for (i, a) in args.iter().enumerate() {
        if a == flag {
            return args.get(i + 1).map(String::as_str);
        }
        if let Some(rest) = a.strip_prefix(&eq_pfx) {
            return Some(rest);
        }
    }
    None
}

/// Port of `http_api.py::split_joined_args`: splits `"--ple-io mmap"` or `"--ple-io=mmap"` into `["--ple-io", "mmap"]`.
pub fn split_joined_args(args: Vec<String>) -> Vec<String> {
    let flag_only_re = regex::Regex::new(r"^--[A-Za-z0-9][A-Za-z0-9-]*$").unwrap();
    let joined_re = regex::Regex::new(r"^(--[A-Za-z0-9][A-Za-z0-9-]*)(?:\s+|=)(\S.*)$").unwrap();
    let mut out: Vec<String> = Vec::with_capacity(args.len());
    for a in args {
        let in_val_place = out
            .last()
            .map(|prev| flag_only_re.is_match(prev))
            .unwrap_or(false);
        if !in_val_place {
            if let Some(caps) = joined_re.captures(&a) {
                out.push(caps[1].to_string());
                out.push(caps[2].trim().to_string());
                continue;
            }
        }
        out.push(a);
    }
    out
}

/// Merge `user_args` overrides onto `args` and strip non-engine `--reasoning-effort`.
pub fn merge_user_and_clean_args(base: Vec<String>, user_args: &[String]) -> Vec<String> {
    let mut out = split_joined_args(base);
    let clean_user = split_joined_args(user_args.to_vec());
    let mut i = 0;
    while i < clean_user.len() {
        let cur = &clean_user[i];
        if cur.starts_with("--") {
            let has_val = i + 1 < clean_user.len() && !clean_user[i + 1].starts_with("--");
            out = strip_flag_with_val(&out, cur);
            out.push(cur.clone());
            if has_val {
                out.push(clean_user[i + 1].clone());
                i += 2;
                continue;
            }
        }
        i += 1;
    }
    strip_flag_with_val(&out, "--reasoning-effort")
}

fn physical_cpu_cores() -> usize {
    if let Ok(entries) = fs::read_dir("/sys/devices/system/cpu") {
        let mut seen = HashSet::new();
        for entry in entries.flatten() {
            let name = entry.file_name();
            let s = name.to_string_lossy();
            if let Some(rest) = s.strip_prefix("cpu") {
                if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                    let topo = entry.path().join("topology");
                    if let (Ok(pkg), Ok(core)) = (
                        fs::read_to_string(topo.join("physical_package_id")),
                        fs::read_to_string(topo.join("core_id")),
                    ) {
                        seen.insert((pkg.trim().to_string(), core.trim().to_string()));
                    }
                }
            }
        }
        if !seen.is_empty() {
            return seen.len();
        }
    }
    std::thread::available_parallelism()
        .map(|n| (n.get() / 2).max(1))
        .unwrap_or(4)
}

fn resolve_component_exe(comp_ref: &str, prefer_backend: &str) -> Option<PathBuf> {
    let comp_name = comp_ref.strip_prefix("component:")?;
    let comp_base = strata_core::paths::components_dir();
    let engine_root = if comp_name.is_empty() || comp_name == "strata-engine" {
        comp_base.join("engine")
    } else if let Some(shape) = comp_name.strip_prefix("strata-engine-") {
        comp_base.join("shapes").join(shape).join("engine")
    } else {
        comp_base.join("engine")
    };
    let exe_name = if cfg!(windows) { "strata.exe" } else { "strata" };
    if engine_root.is_dir() {
        let mut dirs: Vec<PathBuf> = fs::read_dir(&engine_root)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        let b_low = prefer_backend.to_ascii_lowercase();
        dirs.sort_by(|a, b| {
            let an = a
                .file_name()
                .map(|s| s.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            let bn = b
                .file_name()
                .map(|s| s.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            let am = !b_low.is_empty() && an.contains(&b_low);
            let bm = !b_low.is_empty() && bn.contains(&b_low);
            bm.cmp(&am).then_with(|| bn.cmp(&an))
        });
        for d in dirs {
            let cand = d.join(exe_name);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    if let Ok(res_dir) = std::env::var("POLYSTRATA_QWEN4_DFLASH2_DIR") {
        let cand = PathBuf::from(res_dir).join(exe_name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    let pkg = strata_core::paths::package_root();
    if let Ok(res_home) = strata_core::paths::resource_home(&pkg) {
        let cand = res_home.join(exe_name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    let bundled = pkg.join("engines/qwen4-dflash2").join(exe_name);
    if bundled.is_file() {
        return Some(bundled);
    }
    None
}

fn relocate_resource_path(raw: &str) -> String {
    if let Ok(res_root) = std::env::var("POLYSTRATA_QWEN4_DFLASH2_DIR") {
        if !res_root.is_empty() {
            if let Some((_, tail)) = raw.split_once("engines/qwen4-dflash2/") {
                let candidate = Path::new(&res_root).join(tail);
                if candidate.exists() {
                    return candidate.to_string_lossy().into_owned();
                }
            }
        }
    }
    raw.to_string()
}

fn detect_nemo_k(obj: &Map<String, Value>, args: &[String], cwd: Option<&Path>) -> bool {
    if obj.get("nemo_k").and_then(|v| v.as_bool()) == Some(true) {
        return true;
    }
    if obj
        .get("model_name")
        .and_then(|v| v.as_str())
        .map(|s| s.to_ascii_lowercase().starts_with("nemochonk-maya-"))
        .unwrap_or(false)
    {
        return true;
    }
    if obj.get("arch").and_then(|v| v.as_str()) != Some("nemochonk") {
        return false;
    }
    let Some(model_raw) = extract_arg_str(args, "--model") else {
        return false;
    };
    let model_path = {
        let p = Path::new(model_raw);
        if p.is_absolute() {
            p.to_path_buf()
        } else if let Some(c) = cwd {
            c.join(p)
        } else {
            p.to_path_buf()
        }
    };
    let fname = model_path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let k_re =
        regex::Regex::new(r"(?i)(?:^|[-_.])(?:Q(?:4_K(?:_[MS])?|6_K)|UD-Q[48]_K_XL)(?:[.-]|$)")
            .unwrap();
    if k_re.is_match(&fname) {
        return true;
    }
    if model_path.is_file() {
        let (ok, _) = strata_core::gguf::inspect_maya_l_gguf(&[model_path]);
        if ok {
            return true;
        }
    }
    false
}

fn resolve_engine_executable(
    raw_exe: &str,
    obj: &Map<String, Value>,
    args: &[String],
    cwd: Option<&Path>,
) -> Result<String> {
    let backend = obj.get("backend").and_then(|v| v.as_str()).unwrap_or("");
    let mut resolved = if raw_exe.starts_with("component:") {
        resolve_component_exe(raw_exe, backend)
            .with_context(|| format!("No installed engine component found for '{raw_exe}'"))?
    } else {
        let reloc = relocate_resource_path(raw_exe);
        let p = Path::new(&reloc);
        if p.is_absolute() {
            p.to_path_buf()
        } else if let Some(base) = cwd {
            base.join(p)
        } else {
            p.to_path_buf()
        }
    };

    // Rebase `<old-app-copy>/terminal/engine-poly/<rest>` to packaged `<package_root>/terminal/engine-poly/<rest>`
    // so upgraded `/usr/lib/polystrata` engines are always picked up immediately.
    let norm_slash = resolved.to_string_lossy().replace('\\', "/");
    if let Some((_, rest)) = norm_slash.split_once("/terminal/engine-poly/") {
        let pkg_cand = strata_core::paths::package_root()
            .join("terminal/engine-poly")
            .join(rest);
        if pkg_cand.is_file() {
            resolved = pkg_cand;
        }
    }

    // If the recorded engine binary path does not exist (e.g. model registered before installing
    // the GPU engine or portable Windows folder moved), auto-resolve by executable basename.
    if !resolved.is_file() {
        let base_name = resolved
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if !base_name.is_empty() {
            let mut candidates: Vec<PathBuf> = Vec::new();
            for var in ["STRATA_POLY_ENGINE", "STRATA_ENGINE_BIN"] {
                if let Ok(raw) = std::env::var(var) {
                    let p = PathBuf::from(raw.trim());
                    if p.is_file() {
                        candidates.push(p);
                    }
                }
            }
            let pkg_root = strata_core::paths::package_root();
            candidates.push(pkg_root.join("engines").join("qwen4-dflash2").join(&base_name));
            candidates.push(pkg_root.join("terminal").join("engine-poly").join(&base_name));
            candidates.push(pkg_root.join("engine-poly").join(&base_name));
            if let Ok(cur_exe) = std::env::current_exe() {
                if let Some(dir) = cur_exe.parent() {
                    candidates.push(dir.join("engines").join("qwen4-dflash2").join(&base_name));
                    candidates.push(dir.join("terminal").join("engine-poly").join(&base_name));
                    candidates.push(dir.join("engine-poly").join(&base_name));
                    candidates.push(dir.join(&base_name));
                }
            }
            let comp_engine = strata_core::paths::components_dir().join("engine");
            if let Ok(entries) = fs::read_dir(&comp_engine) {
                let mut dirs: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.is_dir())
                    .collect();
                dirs.sort();
                dirs.reverse();
                for d in dirs {
                    candidates.push(d.join(&base_name));
                }
            }
            if let Some(found) = candidates.into_iter().find(|p| p.is_file()) {
                resolved = found;
            }
        }
    }

    // Auto-select `maya-l/maya-nemochonk` for K-quant / Maya-L NemoChonk models (`configureNemoK`).
    if is_maya_nemochonk_exe(&resolved.to_string_lossy()) {
        let in_maya_l = resolved
            .parent()
            .and_then(Path::file_name)
            .map(|n| n == "maya-l")
            .unwrap_or(false);
        if !in_maya_l && detect_nemo_k(obj, args, cwd) {
            if let Some(parent) = resolved.parent() {
                let maya_l_cand = parent.join("maya-l").join(
                    resolved
                        .file_name()
                        .unwrap_or_else(|| std::ffi::OsStr::new("maya-nemochonk")),
                );
                if maya_l_cand.is_file() {
                    resolved = maya_l_cand;
                }
            }
        }
    }

    Ok(resolved.to_string_lossy().into_owned())
}

/// Pure VRAM-aware parallel slot calculation given `vram_mib`, `avail_ram_mib`, `context`, and `reserve_mib`.
/// Preserves >= 16.5 GiB + `reserve_mib` for non-expert weights and the hot MoE VRAM expert cache (`expert_slots`),
/// caps total sequence state footprint to <= 15% of GPU VRAM, and caps auto-parallelism to 2 slots on <= 28 GiB GPUs
/// (up to 4 slots on 32+ GiB GPUs) so single-agent tool decode never loses resident MoE experts.
pub fn compute_auto_maya_parallel_slots(
    vram_mib: usize,
    avail_ram_mib: u64,
    context: usize,
    reserve_mib: usize,
) -> usize {
    if avail_ram_mib < 24_576 || vram_mib < 20_480 {
        return 1;
    }
    // NemoChonk hybrid Mamba-2 + GQA state costs ~11.4 KiB/token (~12 MiB per 1K tokens at q8 KV).
    let per_conv_mib = ((context / 1024).max(1) * 12).max(192);
    let budget_mib = vram_mib
        .saturating_sub(reserve_mib + 16_896)
        .min((vram_mib * 3) / 20);
    let max_auto = if vram_mib <= 28_672 { 2 } else { 4 };
    (budget_mib / per_conv_mib).clamp(1, max_auto)
}

/// Generalized hardware-aware default parallel conversation slots for Maya-L NemoChonk
/// when `parallel` is not explicitly configured by the user.
pub fn auto_maya_parallel_slots(context: usize, reserve_mib: usize) -> usize {
    let avail_ram_mib = host_avail_ram_mib();
    let hw = strata_core::hardware::probe_hardware();
    let vram_mib = hw
        .gpus
        .iter()
        .filter(|g| g.usable)
        .map(|g| (g.vram_gb * 1024.0) as usize)
        .max()
        .unwrap_or(0);
    compute_auto_maya_parallel_slots(vram_mib, avail_ram_mib, context, reserve_mib)
}

/// Exact port of `server.py:5675-5728` (`engine_args` for `maya-nemochonk` / `maya-l/maya-nemochonk`),
/// extended with Maya-L v1.2.48 `--parallel N` multi-conversation GPU batching.
pub fn build_maya_nemochonk_args(
    exe: &str,
    raw_args: &[String],
    obj: &Map<String, Value>,
    cwd: Option<&Path>,
) -> Result<Vec<String>> {
    let model = extract_arg_str(raw_args, "--model").unwrap_or("").to_string();
    let context: usize = extract_arg_str(raw_args, "--max-context")
        .and_then(|s| s.parse().ok())
        .unwrap_or(32768);
    if !(1024..=1_048_576).contains(&context) {
        bail!("Invalid NemoChonk context length: {context}");
    }
    let reserve_mib: usize = extract_arg_str(raw_args, "--vram-reserve-mib")
        .and_then(|s| s.parse().ok())
        .or_else(|| {
            obj.get("vram_reserve_mib")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize)
        })
        .unwrap_or(0);

    let mut launch = vec![
        "--model".into(),
        model.clone(),
        "--max-context".into(),
        context.to_string(),
    ];

    let is_maya_l = Path::new(exe)
        .parent()
        .and_then(Path::file_name)
        .map(|n| n == "maya-l")
        .unwrap_or(false)
        || detect_nemo_k(obj, raw_args, cwd);

    if is_maya_l {
        let mtp_disabled = obj.get("mtp").and_then(|v| v.as_bool()) == Some(false);
        let raw_draft = obj
            .get("drafting")
            .and_then(|v| v.as_str())
            .unwrap_or(if mtp_disabled { "off" } else { "auto" });
        let mode = match raw_draft {
            "off" => "off",
            _ if mtp_disabled && !matches!(raw_draft, "mtp" | "lookup" | "mtp+lookup") => "off",
            "mtp" => "mtp",
            "lookup" => "lookup",
            "mtp+lookup" => "mtp+lookup",
            "on" => "on",
            "auto" => "auto",
            other => bail!("Maya-L supports Auto, MTP, Lookup, MTP+Lookup or Off, not '{other}'."),
        };
        launch.extend([
            "--backend".into(),
            "hip".into(),
            "--gpus".into(),
            "0".into(),
            "--drafting".into(),
            mode.into(),
        ]);

        // Default to `--parallel 1` unless `parallel` / `--parallel` is explicitly configured:
        // `--parallel 1` preserves `GENI` vision image prompts, explicit slot SAVE/RESTORE, and
        // +300-600 resident VRAM MoE `expert_slots` on 24 GiB GPUs, while `nc_convo.cpp` RAM slot
        // parking (`MAYA_NC_SLOT_KEEP=1`) swaps concurrent subagent turns in < 50 ms.
        let parallel_n = extract_arg_usize(raw_args, "--parallel")
            .or_else(|| {
                obj.get("parallel")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as usize)
            })
            .unwrap_or(1)
            .clamp(1, 8);
        if parallel_n > 1 {
            launch.extend(["--parallel".into(), parallel_n.to_string()]);
        }

        if let Some(raw_kv) = extract_arg_str(raw_args, "--kv") {
            let kv_norm = match raw_kv.trim().to_ascii_lowercase().as_str() {
                "fp16" | "f16" => "f16",
                "f32" => "f32",
                "auto" => "auto",
                _ => "q8",
            };
            launch.extend(["--kv".into(), kv_norm.into()]);
        } else if context > 32768 {
            launch.extend(["--kv".into(), "q8".into()]);
        }

        if mode != "off" {
            let builtin_mtp = obj
                .get("nemo_builtin_mtp")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
                || obj
                    .get("model_name")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_ascii_lowercase().starts_with("nemochonk-maya-"))
                    .unwrap_or(false)
                || {
                    let mp = Path::new(&model);
                    let resolved_mp = if mp.is_absolute() {
                        mp.to_path_buf()
                    } else if let Some(c) = cwd {
                        c.join(mp)
                    } else {
                        mp.to_path_buf()
                    };
                    resolved_mp.is_file()
                        && strata_core::gguf::inspect_maya_l_gguf(&[resolved_mp]).1
                };

            let explicit_mtp = obj
                .get("nemo_mtp")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .or_else(|| {
                    if builtin_mtp {
                        None
                    } else {
                        obj.get("studio_mtp")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty() && Path::new(s).is_file())
                            .map(str::to_string)
                            .or_else(|| {
                                std::env::var("POLYSTRATA_QWEN4_DFLASH2_DIR")
                                    .ok()
                                    .map(|r| {
                                        Path::new(&r).join("mtp-nemochonk-preview-07bc6cda.gguf")
                                    })
                                    .filter(|p| p.is_file())
                                    .map(|p| p.to_string_lossy().into_owned())
                            })
                    }
                });
            if let Some(mtp_path) = explicit_mtp {
                launch.extend(["--mtp".into(), mtp_path]);
            }
        }

        let ui_vis_on = obj
            .get("ui_vision_enabled")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        if ui_vis_on {
            if let Some(v_obj) = obj.get("vision").and_then(|v| v.as_object()) {
                if let Some(mmproj) = v_obj.get("mmproj").and_then(|v| v.as_str()) {
                    if !mmproj.is_empty() {
                        launch.extend(["--mmproj".into(), relocate_resource_path(mmproj)]);
                        if v_obj.get("gpu").and_then(|v| v.as_bool()) == Some(false) {
                            launch.push("--vision-cpu".into());
                        }
                    }
                }
            }
        }

        if let Some(explicit_threads) = extract_arg_str(raw_args, "--cpu-threads") {
            launch.extend(["--cpu-threads".into(), explicit_threads.to_string()]);
        } else {
            let phys = physical_cpu_cores();
            let perf = obj.get("ui_resource_profile").and_then(|v| v.as_str()) == Some("performance");
            let nc_threads = if perf {
                if phys >= 6 {
                    (phys - 1).max(2)
                } else {
                    phys.max(1)
                }
            } else if phys >= 6 {
                (phys - 2).max(2)
            } else {
                phys.saturating_sub(1).max(1)
            };
            launch.extend(["--cpu-threads".into(), nc_threads.to_string()]);
        }
    }

    if reserve_mib > 0 {
        launch.extend([
            "--reserve-gb".into(),
            format!("{}", (reserve_mib as f64) / 1024.0),
        ]);
    }
    Ok(launch)
}

fn apply_gpu_visibility_env(obj: &Map<String, Value>, backend: &str, env: &mut HashMap<String, String>) {
    if obj.get("gpu_none").and_then(|v| v.as_bool()) == Some(true) {
        env.insert("CUDA_VISIBLE_DEVICES".into(), String::new());
        env.insert("HIP_VISIBLE_DEVICES".into(), String::new());
        if backend.eq_ignore_ascii_case("sycl") {
            env.insert("ZE_AFFINITY_MASK".into(), String::new());
            env.insert("ONEAPI_DEVICE_SELECTOR".into(), String::new());
        }
        return;
    }

    let mut gpus: Vec<String> = Vec::new();
    if let Some(g) = obj.get("gpu") {
        if let Some(n) = g.as_u64() {
            gpus.push(n.to_string());
        } else if let Some(arr) = g.as_array() {
            for item in arr {
                if let Some(n) = item.as_u64() {
                    gpus.push(n.to_string());
                } else if let Some(s) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                    gpus.push(s.to_string());
                }
            }
        } else if let Some(s) = g.as_str() {
            for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
                gpus.push(part.to_string());
            }
        }
    }
    if gpus.is_empty() {
        return;
    }
    let joined = gpus.join(",");
    if backend.eq_ignore_ascii_case("hip") {
        env.insert("HIP_VISIBLE_DEVICES".into(), joined);
    } else if backend.eq_ignore_ascii_case("sycl") {
        env.insert("ZE_AFFINITY_MASK".into(), joined);
        env.entry("ONEAPI_DEVICE_SELECTOR".into())
            .or_insert_with(|| "level_zero:gpu".into());
    } else if backend.eq_ignore_ascii_case("cuda") || !backend.eq_ignore_ascii_case("metal") {
        env.insert("CUDA_DEVICE_ORDER".into(), "PCI_BUS_ID".into());
        env.insert("CUDA_VISIBLE_DEVICES".into(), joined);
    }
}

/// Parsed statistics from an engine `DONE` line.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DoneStats {
    pub generated: usize,
    pub prompt_tokens: usize,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub finish: String,
    pub drafts_accepted: Option<usize>,
    pub drafts_offered: Option<usize>,
    pub reused: Option<usize>,
    pub hits: Option<usize>,
    pub lookups: Option<usize>,
    pub ram_blobs: Option<usize>,
    pub file_blobs: Option<usize>,
    pub file_mb: Option<f64>,
    pub prompt_read: Option<usize>,
    pub offloaded: Option<usize>,
    pub chunk: Option<usize>,
    pub experts_streamed: Option<usize>,
}

impl DoneStats {
    pub fn parse_line(line: &str) -> Result<Self> {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 6 || f[0] != "DONE" {
            bail!("Malformed DONE line: {line:?}");
        }
        let mut stats = Self {
            generated: f[1].parse().unwrap_or(0),
            prompt_tokens: f[2].parse().unwrap_or(0),
            prompt_ms: f[3].parse().unwrap_or(0.0),
            decode_ms: f[4].parse().unwrap_or(0.0),
            finish: f[5].to_string(),
            ..Default::default()
        };
        if f.len() >= 9 {
            stats.drafts_accepted = f[6].parse().ok();
            stats.drafts_offered = f[7].parse().ok();
            stats.reused = f[8].parse().ok();
        }
        if f.len() >= 11 {
            stats.hits = f[9].parse().ok();
            stats.lookups = f[10].parse().ok();
        }
        if f.len() >= 14 {
            stats.ram_blobs = f[11].parse().ok();
            stats.file_blobs = f[12].parse().ok();
            stats.file_mb = f[13].parse().ok();
        }
        if f.len() >= 15 {
            stats.prompt_read = f[14].parse().ok();
        }
        if f.len() >= 16 {
            stats.offloaded = f[15].parse().ok();
        }
        for tok in f.iter().skip(16) {
            if let Some((k, v)) = tok.split_once('=') {
                match k {
                    "chunk" => stats.chunk = v.parse().ok(),
                    "experts_streamed" => stats.experts_streamed = v.parse().ok(),
                    _ => {}
                }
            }
        }
        Ok(stats)
    }
}

/// Streaming events emitted by `StrataEngine` during a `GEN` / `GENI` turn.
#[derive(Debug, Clone)]
pub enum EngineEvent {
    PrefillProgress {
        read: usize,
        total: usize,
        ms: f64,
        tok_s: Option<f64>,
    },
    Reused(usize),
    Token(i32),
    Logprob(String),
    Done(DoneStats),
}

/// Full configuration for launching and supervising a resident `StrataEngine` subprocess.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub exe: String,
    pub args: Vec<String>,
    pub retry_args: Option<Vec<String>>,
    pub retry_vram_args: Option<Vec<String>>,
    pub cwd: Option<PathBuf>,
    pub log_path: Option<PathBuf>,
    pub env: HashMap<String, String>,
    pub lib_dirs: Vec<String>,
    pub backend: String,
    pub is_uma_gpu: bool,
    pub attention_mode: Option<String>,
    pub subquad_clsa_group: Option<String>,
    pub vision: Option<VisionConfig>,
    pub ready_timeout: Duration,
    pub prefill_stall_timeout: Option<Duration>,
    pub drain_timeout: Duration,
    pub max_start_retries: usize,
    pub retry_base_delay: Duration,
    pub sysfs_path: PathBuf,
    pub parallel_slots: usize,
    /// When `true` (e.g. `ui_resource_profile == "work"`), keep the configured `--vram-reserve-mib`
    /// even on Slate so the display compositor and desktop windows never starve for VRAM.
    pub preserve_vram_reserve: bool,
    pub mock_mode: bool,
    pub mock_scripts: Vec<Vec<i32>>,
    pub mock_cycle: bool,
    pub mock_delay: Duration,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            exe: String::new(),
            args: Vec::new(),
            retry_args: None,
            retry_vram_args: None,
            cwd: None,
            log_path: None,
            env: HashMap::new(),
            lib_dirs: Vec::new(),
            backend: String::new(),
            is_uma_gpu: false,
            attention_mode: None,
            subquad_clsa_group: None,
            vision: None,
            ready_timeout: Duration::from_secs(900),
            prefill_stall_timeout: None,
            drain_timeout: Duration::from_secs(30),
            max_start_retries: 3,
            retry_base_delay: Duration::from_secs(2),
            sysfs_path: PathBuf::from("/sys"),
            parallel_slots: 1,
            preserve_vram_reserve: false,
            mock_mode: false,
            mock_scripts: Vec::new(),
            mock_cycle: false,
            mock_delay: Duration::ZERO,
        }
    }
}

impl EngineConfig {
    pub fn new_mock(scripts: Vec<Vec<i32>>, cycle: bool, delay: Duration) -> Self {
        Self {
            mock_mode: true,
            mock_scripts: scripts,
            mock_cycle: cycle,
            mock_delay: delay,
            ..Default::default()
        }
    }

    pub fn from_run_config(cfg: &Value) -> Result<Self> {
        let obj = cfg
            .as_object()
            .context("run config must be a JSON object")?;
        let raw_exe = obj
            .get("exe")
            .and_then(|v| v.as_str())
            .context("run config is missing 'exe'")?;
        let mut cwd = obj
            .get("cwd")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| strata_core::paths::strip_verbatim_path(PathBuf::from(s)));
        let raw_args: Vec<String> = obj
            .get("args")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| {
                        x.as_str()
                            .map(str::to_string)
                            .or_else(|| x.as_i64().map(|n| n.to_string()))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let user_args: Vec<String> = obj
            .get("user_args")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| {
                        x.as_str()
                            .map(str::to_string)
                            .or_else(|| x.as_i64().map(|n| n.to_string()))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let mut args = merge_user_and_clean_args(raw_args, &user_args);
        let exe = resolve_engine_executable(raw_exe, obj, &args, cwd.as_deref())?;
        if !cwd.as_ref().map(|p| p.is_dir()).unwrap_or(false) {
            cwd = Path::new(&exe)
                .parent()
                .filter(|p| p.is_dir())
                .map(|p| strata_core::paths::strip_verbatim_path(p.to_path_buf()));
        }

        let parse_opt_args = |key: &str| -> Option<Vec<String>> {
            obj.get(key).and_then(|v| v.as_array()).map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect()
            })
        };

        let backend = obj
            .get("backend")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let mut env = HashMap::new();
        for (k, v) in std::env::vars() {
            env.insert(k, v);
        }
        apply_gpu_visibility_env(obj, &backend, &mut env);
        if let Some(e_obj) = obj.get("env").and_then(|v| v.as_object()) {
            for (k, v) in e_obj {
                if let Some(s) = v.as_str() {
                    env.insert(k.clone(), s.to_string());
                } else if let Some(n) = v.as_i64() {
                    env.insert(k.clone(), n.to_string());
                }
            }
        }

        let mut lib_dirs: Vec<String> = obj
            .get("lib_dirs")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(relocate_resource_path))
                    .collect()
            })
            .unwrap_or_default();
        if let Some(exe_parent) = Path::new(&exe).parent() {
            let parent_str = exe_parent.to_string_lossy().into_owned();
            if !parent_str.is_empty() && !lib_dirs.contains(&parent_str) {
                lib_dirs.insert(0, parent_str);
            }
        }
        if backend.eq_ignore_ascii_case("hip") {
            if let Ok(res_dir) = std::env::var("POLYSTRATA_QWEN4_DFLASH2_DIR") {
                let rocm_lib = Path::new(&res_dir).join("rocm/lib");
                if rocm_lib.is_dir() {
                    let s = rocm_lib.to_string_lossy().into_owned();
                    if !lib_dirs.contains(&s) {
                        lib_dirs.push(s);
                    }
                }
            }
        }

        let is_uma_gpu = obj.get("uma").and_then(|v| v.as_bool()).unwrap_or(false)
            || obj
                .get("unified_memory")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
        let attention_mode = obj
            .get("attention_mode")
            .or_else(|| obj.get("attention"))
            .and_then(|v| v.as_str())
            .map(str::to_string);
        let subquad_clsa_group = obj.get("subquad_clsa_group").and_then(|v| {
            v.as_str()
                .map(str::to_string)
                .or_else(|| v.as_i64().map(|n| n.to_string()))
        });
        let ui_vision_enabled = obj
            .get("ui_vision_enabled")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let mut vision = if ui_vision_enabled {
            VisionConfig::from_json(obj.get("vision"))
        } else {
            None
        };
        if let Some(ref mut vc) = vision {
            if let Some(ref ve) = vc.exe {
                if ve.starts_with("component:") {
                    if let Some(resolved_ve) = resolve_component_exe(ve, &backend) {
                        vc.exe = Some(resolved_ve.to_string_lossy().into_owned());
                    }
                } else {
                    vc.exe = Some(relocate_resource_path(ve));
                }
            }
            if let Some(ref mp) = vc.mmproj {
                vc.mmproj = Some(relocate_resource_path(mp));
            }
        }

        let is_maya = is_maya_nemochonk_exe(&exe);
        let is_poly = is_poly_exe(&exe);
        let arch = obj.get("arch").and_then(|v| v.as_str()).unwrap_or("");

        let mut auto_maya_single_retry: Option<Vec<String>> = None;
        if is_maya {
            // NemoChonk staged HIP / low-RAM environment guards (`poly-resources.mjs:176-188`).
            let low_ram = obj
                .get("ui_low_ram_mode")
                .or_else(|| obj.get("low_ram_mode"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if low_ram == "mmap" {
                env.insert("MAYA_NC_CPU_MMAP".into(), "1".into());
            } else if low_ram == "resident" {
                env.insert("MAYA_NC_CPU_MMAP".into(), "0".into());
                env.insert("MAYA_NC_CPU_COPY".into(), "1".into());
            }
            if let Some(model_raw) = extract_arg_str(&args, "--model") {
                let is_split = regex::Regex::new(r"(?i)-00001-of-\d{5}\.gguf$")
                    .unwrap()
                    .is_match(model_raw);
                let mp = {
                    let p = Path::new(model_raw);
                    if p.is_absolute() {
                        p.to_path_buf()
                    } else if let Some(ref c) = cwd {
                        c.join(p)
                    } else {
                        p.to_path_buf()
                    }
                };
                let file_mib = fs::metadata(&mp).map(|m| m.len() / (1024 * 1024)).unwrap_or(0);
                let avail_mib = host_avail_ram_mib();
                if is_split || file_mib + 2560 > avail_mib {
                    env.entry("NC_REGISTER".into()).or_insert_with(|| "0".into());
                    if detect_nemo_k(obj, &args, cwd.as_deref()) {
                        env.entry("MAYA_NC_DIRECT_IO".into())
                            .or_insert_with(|| "0".into());
                    }
                }
            }
            let explicit_par =
                obj.get("parallel").is_some() || extract_arg_usize(&args, "--parallel").is_some();
            args = build_maya_nemochonk_args(&exe, &args, obj, cwd.as_deref())?;
            let chosen_par = extract_arg_usize(&args, "--parallel").unwrap_or(1);
            if chosen_par > 1 {
                env.entry("MAYA_NC_BATCH_FIT_CONVS".into())
                    .or_insert_with(|| "1".into());
                env.entry("MAYA_NC_BATCH_DRAFT".into())
                    .or_insert_with(|| "mtp".into());
                env.entry("MAYA_NC_PREFIX_SHARE".into())
                    .or_insert_with(|| "1".into());
                if !explicit_par {
                    auto_maya_single_retry = Some(strip_flag_with_val(&args, "--parallel"));
                }
            }
        } else if is_poly {
            // `strata-poly` argument and environment translations (`server.py:5733-5890`).
            args.retain(|x| x != "--prompt-cache-spread");
            let mtp_off = obj.get("mtp").and_then(|v| v.as_bool()) == Some(false);
            let draft_choice = obj
                .get("drafting")
                .and_then(|v| v.as_str())
                .unwrap_or("auto")
                .trim()
                .to_ascii_lowercase();
            if draft_choice == "off" || mtp_off {
                args = strip_flag_with_val(&args, "--draft-model");
                args = strip_flag_with_val(&args, "--dflash2");
                if !args.iter().any(|a| a == "--no-draft") {
                    args.push("--no-draft".into());
                }
            } else if draft_choice == "mtp" {
                if let Some(dm) = extract_arg_str(&args, "--draft-model").map(str::to_string) {
                    let dl = dm.to_ascii_lowercase();
                    if dl.ends_with(".safetensors")
                        || (matches!(arch, "qwen4exp" | "muse-glimmer" | "muse_glimmer")
                            && !dl.ends_with(".gguf"))
                    {
                        args = strip_flag_with_val(&args, "--draft-model");
                        args = strip_flag_with_val(&args, "--dflash2");
                    }
                }
                args.retain(|a| a != "--no-draft");
            } else if matches!(arch, "muse-glimmer" | "muse_glimmer") {
                if backend.eq_ignore_ascii_case("hip") {
                    env.entry("STRATA_HIP_FAST_DEC".into())
                        .or_insert_with(|| "1".into());
                    env.entry("STRATA_RDNA_KQ_ALL".into())
                        .or_insert_with(|| "1".into());
                }
                if extract_arg_str(&args, "--draft-model").is_none() {
                    if let Ok(res_dir) = std::env::var("POLYSTRATA_QWEN4_DFLASH2_DIR") {
                        let df2 = Path::new(&res_dir)
                            .join("muse-glimmer-dflash2")
                            .join("model.safetensors");
                        if df2.is_file() && df2.parent().unwrap().join("config.json").is_file() {
                            args.retain(|a| a != "--no-draft");
                            args.push("--draft-model".into());
                            args.push(df2.to_string_lossy().into_owned());
                        }
                    }
                }
            }

            if let Some(par) = obj.get("parallel").and_then(|v| v.as_u64()) {
                if par > 1
                    && !args
                        .iter()
                        .any(|a| matches!(a.as_str(), "--batch" | "--parallel" | "--slots"))
                {
                    args.push("--batch".into());
                    args.push(par.to_string());
                }
            }
            if let Some(bg) = obj.get("batch_groups") {
                let s = bg
                    .as_str()
                    .map(str::to_string)
                    .or_else(|| bg.as_u64().map(|n| n.to_string()));
                if let Some(val) = s {
                    if extract_arg_str(&args, "--batch-groups").is_none() {
                        args.push("--batch-groups".into());
                        args.push(val);
                    }
                }
            }

            // Pin / shared-prefix / conversation-cache flags
            let pin_dir = obj
                .get("pin_dir")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .map(str::to_string)
                .or_else(|| {
                    obj.get("cache_dir")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .map(|d| Path::new(d).join("pins").to_string_lossy().into_owned())
                })
                .or_else(|| {
                    obj.get("_existing_pin_dir")
                        .and_then(|v| v.as_str())
                        .map(str::to_string)
                });
            if let Some(pd) = pin_dir {
                if extract_arg_str(&args, "--pin-dir").is_none() {
                    args.push("--pin-dir".into());
                    args.push(pd);
                }
            }
            if let Some(pm) = obj
                .get("pin_cache_mib")
                .and_then(|v| v.as_i64())
                .filter(|&n| n > 0)
            {
                if extract_arg_str(&args, "--pin-cache-mib").is_none() {
                    args.push("--pin-cache-mib".into());
                    args.push(pm.to_string());
                }
            }
            if let Some(sp_mib) = obj.get("shared_prefix_mib").and_then(|v| v.as_i64()) {
                args = strip_flag_with_val(&args, "--shared-prefix-mib");
                if sp_mib > 0 {
                    args.push("--shared-prefix-mib".into());
                    args.push(sp_mib.to_string());
                }
            }
            if let Some(sp_dir) = obj
                .get("shared_prefix_dir")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                args = strip_flag_with_val(&args, "--shared-prefix-dir");
                args.push("--shared-prefix-dir".into());
                args.push(sp_dir.to_string());
            }
            if let Some(conv_dir) = obj
                .get("conversation_cache_dir")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let abs = strata_core::paths::canonicalize_plain(Path::new(conv_dir))
                    .unwrap_or_else(|_| strata_core::paths::strip_verbatim_path(PathBuf::from(conv_dir)))
                    .to_string_lossy()
                    .into_owned();
                args = strip_flag_with_val(&args, "--conversation-cache-dir");
                args.push("--conversation-cache-dir".into());
                args.push(abs);
                if let Some(dm) = obj
                    .get("conversation_cache_disk_mib")
                    .and_then(|v| v.as_i64())
                    .filter(|&n| n > 0)
                {
                    args = strip_flag_with_val(&args, "--conversation-cache-disk-mib");
                    args.push("--conversation-cache-disk-mib".into());
                    args.push(dm.to_string());
                }
            }
            if let Some(cc_mib) = extract_arg_str(&args, "--conversation-cache-mib")
                .and_then(|s| s.parse::<i64>().ok())
            {
                if cc_mib > 0 && extract_arg_str(&args, "--conversation-cache-min-tokens").is_none()
                {
                    let min_tok = obj
                        .get("conversation_cache_min_tokens")
                        .and_then(|v| v.as_i64())
                        .filter(|&n| n > 0)
                        .unwrap_or(1024);
                    args.push("--conversation-cache-min-tokens".into());
                    args.push(min_tok.to_string());
                }
            }
            if let Some(re_mib) = obj
                .get("ram_experts_mib")
                .and_then(|v| v.as_i64())
                .filter(|&n| n >= -1)
            {
                if extract_arg_str(&args, "--ram-experts-mib").is_none() {
                    args.push("--ram-experts-mib".into());
                    args.push(re_mib.to_string());
                }
            }
            if obj.get("pool_uncached").and_then(|v| v.as_bool()) == Some(true)
                && !args
                    .iter()
                    .any(|a| a == "--pool-uncached" || a == "--no-pool-uncached")
            {
                args.push("--pool-uncached".into());
            }

            // BasinKV opt-in flags (`poly_basinkv_args`)
            if obj.get("basinkv").and_then(|v| v.as_bool()) == Some(true) {
                if !args
                    .iter()
                    .any(|a| a == "--basinkv" || a == "--kv-sparse")
                {
                    args.push("--basinkv".into());
                }
                for (key, flag) in [
                    ("basinkv_resident", "--basinkv-resident"),
                    ("basinkv_cap", "--basinkv-cap"),
                    ("basinkv_index", "--basinkv-index"),
                    ("basinkv_kv_quant", "--basinkv-kv-quant"),
                    ("basinkv_alpha", "--basinkv-alpha"),
                    ("basinkv_beta", "--basinkv-beta"),
                ] {
                    if let Some(v) = obj.get(key) {
                        if !v.is_null() && extract_arg_str(&args, flag).is_none() {
                            let sv = v
                                .as_str()
                                .map(str::to_string)
                                .unwrap_or_else(|| v.to_string());
                            args.push(flag.into());
                            args.push(sv);
                        }
                    }
                }
            }

            // Prefill TTFT opt-in flags (`poly_prefill_ttft_args`)
            if let Some(bias) = obj
                .get("prefill_cache_bias")
                .and_then(|v| v.as_f64())
                .filter(|&b| b.is_finite() && b > 0.0 && b <= 16.0)
            {
                if extract_arg_str(&args, "--prefill-cache-bias").is_none() {
                    args.push("--prefill-cache-bias".into());
                    args.push(bias.to_string());
                }
                if let Some(bmax) = obj
                    .get("prefill_cache_bias_max")
                    .and_then(|v| v.as_i64())
                    .filter(|&m| m == 0 || (32..=1_048_576).contains(&m))
                {
                    if extract_arg_str(&args, "--prefill-cache-bias-max").is_none() {
                        args.push("--prefill-cache-bias-max".into());
                        args.push(bmax.to_string());
                    }
                }
            }
            if obj.get("prefill_prefetch").and_then(|v| v.as_bool()) == Some(true)
                && !args.iter().any(|a| a == "--prefill-prefetch")
            {
                args.push("--prefill-prefetch".into());
            }

            // Conversation disk-tier env (`CONV_DISK_ENV_MAP`)
            if let Some(s) = obj
                .get("conversation_cache_disk_dir")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                env.insert("STRATA_POLY_CONV_DISK_DIR".into(), s.to_string());
            }
            for (key, env_name) in [
                ("conversation_cache_disk_mib", "STRATA_POLY_CONV_DISK_MIB"),
                (
                    "conversation_cache_disk_queue_mib",
                    "STRATA_POLY_CONV_DISK_QUEUE_MIB",
                ),
                (
                    "conversation_cache_disk_min_tokens",
                    "STRATA_POLY_CONV_DISK_MIN_TOKENS",
                ),
                (
                    "conversation_cache_prefault_mib",
                    "STRATA_POLY_CONV_PREFAULT_MIB",
                ),
            ] {
                if let Some(n) = obj.get(key).and_then(|v| v.as_i64()).filter(|&n| n >= 0) {
                    env.insert(env_name.into(), n.to_string());
                }
            }
        } else {
            // Native `strata` / `strata-flash-next` flags (`server.py:5810-5850`).
            if vision.is_some() && !args.iter().any(|a| a == "--vision") {
                args.push("--vision".into());
            }
            if let Some(ls) = obj
                .get("layer_split")
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let multi_gpu = obj
                    .get("gpu")
                    .and_then(|v| v.as_array())
                    .map(|a| a.len() > 1)
                    .unwrap_or(false)
                    || obj
                        .get("gpu")
                        .and_then(|v| v.as_str())
                        .map(|s| s.contains(','))
                        .unwrap_or(false);
                if multi_gpu && extract_arg_str(&args, "--layer-split").is_none() {
                    args.push("--layer-split".into());
                    args.push(ls.to_string());
                    if obj.get("split_skip_if_fits").and_then(|v| v.as_bool()) == Some(true)
                        && !args.iter().any(|a| a == "--split-skip-if-fits")
                    {
                        args.push("--split-skip-if-fits".into());
                    }
                }
            }
            if obj.get("vram_elastic").and_then(|v| v.as_bool()) == Some(true)
                && !args.iter().any(|a| a == "--vram-elastic")
            {
                args.push("--vram-elastic".into());
                if let Some(seg) = obj
                    .get("vram_segment_mib")
                    .and_then(|v| v.as_i64())
                    .filter(|&n| n > 0)
                {
                    if extract_arg_str(&args, "--vram-segment-mib").is_none() {
                        args.push("--vram-segment-mib".into());
                        args.push(seg.to_string());
                    }
                }
            }
            if let Some(par) = obj.get("parallel").and_then(|v| v.as_u64()) {
                if par > 1
                    && !args
                        .iter()
                        .any(|a| matches!(a.as_str(), "--batch" | "--parallel" | "--slots"))
                {
                    args.push("--batch".into());
                    args.push(par.to_string());
                }
            }
            if let Some(bg) = obj.get("batch_groups") {
                let s = bg
                    .as_str()
                    .map(str::to_string)
                    .or_else(|| bg.as_u64().map(|n| n.to_string()));
                if let Some(val) = s {
                    if extract_arg_str(&args, "--batch-groups").is_none() {
                        args.push("--batch-groups".into());
                        args.push(val);
                    }
                }
            }
            env.entry("STRATA_ROUTE_TAIL_SKIP".into())
                .or_insert_with(|| "0".into());
        }

        // Common environment overrides (`batch_telemetry`, `max_active_decode`, `decode_quantum`, `OMP_NUM_THREADS`, `offline`)
        if let Some(bt) = obj.get("batch_telemetry").and_then(|v| v.as_bool()) {
            if bt {
                env.insert("STRATA_BATCH_TELEMETRY".into(), "1".into());
            } else {
                env.remove("STRATA_BATCH_TELEMETRY");
            }
        }
        if let Some(mad) = obj.get("max_active_decode") {
            let s = mad
                .as_str()
                .map(str::to_string)
                .or_else(|| mad.as_i64().map(|n| n.to_string()));
            if let Some(val) = s {
                env.insert("STRATA_MAX_ACTIVE_DECODE".into(), val);
            }
        }
        if let Some(dq) = obj.get("decode_quantum").and_then(|v| v.as_i64()) {
            env.insert("STRATA_DECODE_QUANTUM".into(), dq.to_string());
        }
        if let Some(pw) = extract_arg_str(&args, "--pool-workers")
            .and_then(|s| s.parse::<usize>().ok())
            .or_else(|| {
                obj.get("threads")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as usize)
            })
        {
            if pw > 0 {
                env.entry("OMP_NUM_THREADS".into())
                    .or_insert_with(|| pw.to_string());
            }
        }
        if obj.get("offline").and_then(|v| v.as_bool()) == Some(true) {
            for (k, v) in [
                ("HF_HUB_OFFLINE", "1"),
                ("TRANSFORMERS_OFFLINE", "1"),
                ("HF_DATASETS_OFFLINE", "1"),
                ("STRATA_OFFLINE", "1"),
                ("NO_PROXY", "*"),
                ("no_proxy", "*"),
                ("HTTP_PROXY", ""),
                ("HTTPS_PROXY", ""),
                ("ALL_PROXY", ""),
                ("http_proxy", ""),
                ("https_proxy", ""),
                ("all_proxy", ""),
            ] {
                env.insert(k.into(), v.into());
            }
        }

        let log_path = obj.get("log").and_then(|v| v.as_str()).map(PathBuf::from);
        let ready_s = obj
            .get("engine_ready_s")
            .and_then(|v| v.as_f64())
            .filter(|&s| s.is_finite() && s > 0.0)
            .unwrap_or(900.0);
        let stall_s = obj
            .get("engine_stall_s")
            .or_else(|| obj.get("engine_silence_s"))
            .and_then(|v| v.as_f64())
            .filter(|&s| s > 0.0);

        let parallel_slots = extract_arg_usize(&args, "--parallel")
            .or_else(|| extract_arg_usize(&args, "--batch"))
            .or_else(|| extract_arg_usize(&args, "--slots"))
            .or_else(|| {
                obj.get("parallel")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as usize)
            })
            .unwrap_or(1)
            .max(1);

        let preserve_vram_reserve = obj
            .get("ui_resource_profile")
            .and_then(|v| v.as_str())
            == Some("work")
            && extract_arg_usize(&args, "--vram-reserve-mib").unwrap_or(0) > 0;

        Ok(Self {
            exe,
            args,
            retry_args: parse_opt_args("mtp_retry_args")
                .or_else(|| parse_opt_args("retry_args"))
                .or(auto_maya_single_retry),
            retry_vram_args: parse_opt_args("nodraft_retry_args")
                .or_else(|| parse_opt_args("retry_vram_args")),
            cwd,
            log_path,
            env,
            lib_dirs,
            backend,
            is_uma_gpu,
            attention_mode,
            subquad_clsa_group,
            vision,
            ready_timeout: Duration::from_secs_f64(ready_s),
            prefill_stall_timeout: stall_s.map(Duration::from_secs_f64),
            parallel_slots,
            preserve_vram_reserve,
            ..Default::default()
        })
    }

    /// Prepare the final `(args, env)` applying Maya-L cache env, Slate-XTX 7900 env/args,
    /// `hip_env_guard`, `LD_LIBRARY_PATH` + `POLYSTRATA_MEMORY_GUARD_LIBRARY`, and `--attention` / `--mmproj`.
    pub fn resolved_launch(&self, base_args: &[String]) -> (Vec<String>, HashMap<String, String>) {
        let mut env = self.env.clone();
        let mut args = base_args.to_vec();
        let is_maya = is_maya_nemochonk_exe(&self.exe);

        apply_maya_cache_env(&self.exe, &mut env, None);

        let slate_cfg = json!({
            "backend": self.backend,
            "gpu_none": false,
        });
        slate::apply_env(&slate_cfg, &mut env, &self.sysfs_path);
        if env.get("POLYSTRATA_DRIVER_RESERVE").map(String::as_str) == Some("1") {
            if is_maya {
                env.entry("NC_REGISTER".into()).or_insert_with(|| "0".into());
                env.entry("MAYA_NC_DIRECT_IO".into())
                    .or_insert_with(|| "0".into());
            } else if !self.preserve_vram_reserve {
                args = slate::launch_args(&self.exe, &args);
            }
        }

        let fallback_base = self
            .log_path
            .as_deref()
            .and_then(Path::parent)
            .or(self.cwd.as_deref());
        hip_env_guard(&mut env, &self.backend, fallback_base);

        apply_runtime_library_env(
            &self.exe,
            &self.backend,
            self.is_uma_gpu,
            &self.lib_dirs,
            &mut env,
        );

        if !is_maya {
            apply_attention_and_vision_args(
                &mut args,
                &mut env,
                self.attention_mode.as_deref(),
                self.subquad_clsa_group.as_deref(),
                self.vision.as_ref(),
            );
        }

        (args, env)
    }
}

struct InflightMultiEntry {
    tx: mpsc::UnboundedSender<Result<EngineEvent>>,
    last_err: Option<String>,
    done_tx: Option<tokio::sync::oneshot::Sender<()>>,
}

struct MultiSessionMux {
    stdin: AsyncMutex<ChildStdin>,
    next_rid: std::sync::atomic::AtomicU64,
    inflight: parking_lot::Mutex<HashMap<u64, InflightMultiEntry>>,
    alive: AtomicBool,
    reader_task: parking_lot::Mutex<Option<tokio::task::JoinHandle<()>>>,
}

enum ProcessIo {
    Solo {
        stdin: ChildStdin,
        stdout: BufReader<ChildStdout>,
    },
    Multi(Arc<MultiSessionMux>),
}

struct RunningProcess {
    child: Child,
    io: ProcessIo,
}

#[derive(Debug, Clone, Default)]
pub struct EngineSnapshot {
    pub loaded: bool,
    pub starting: bool,
    pub max_context: usize,
    pub known_ctx: usize,
    pub can_stop: bool,
    pub can_hold: bool,
    pub can_hold_batch: bool,
    pub info: HashMap<String, Value>,
    pub last_done: Option<DoneStats>,
    pub progress: Option<(usize, usize, f64, Option<f64>)>,
    pub reused: usize,
    pub last_err: Option<String>,
}

/// Request arguments for a single `GEN` / `GENI` turn on `StrataEngine`.
#[derive(Debug, Clone)]
pub struct GenRequest {
    pub prompt: Vec<i32>,
    pub max_new: usize,
    pub sampling: SamplingParams,
    pub embeddings_path: Option<PathBuf>,
    pub pin_tokens: Option<usize>,
    pub turn_at: Option<usize>,
}

/// Resident `StrataEngine` process supervisor and FIFO / multi-session generation driver.
pub struct StrataEngine {
    cfg: RwLock<EngineConfig>,
    turn_ids: RwLock<HashSet<i32>>,
    state: Arc<RwLock<EngineSnapshot>>,
    fifo: AsyncMutex<Option<RunningProcess>>,
    mock_turn: std::sync::atomic::AtomicUsize,
}

impl StrataEngine {
    pub fn new(cfg: EngineConfig) -> Arc<Self> {
        let default_ctx = if cfg.mock_mode {
            32768
        } else {
            extract_arg_usize(&cfg.args, "--max-context")
                .or_else(|| extract_arg_usize(&cfg.args, "--ctx"))
                .unwrap_or(0)
        };
        let mut snap = EngineSnapshot::default();
        snap.known_ctx = default_ctx;
        if cfg.mock_mode {
            snap.loaded = true;
            snap.max_context = default_ctx;
            snap.info
                .insert("version".into(), Value::String("mock".to_string()));
        }
        Arc::new(Self {
            cfg: RwLock::new(cfg),
            turn_ids: RwLock::new(HashSet::new()),
            state: Arc::new(RwLock::new(snap)),
            fifo: AsyncMutex::new(None),
            mock_turn: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    pub fn set_turn_ids(&self, ids: impl IntoIterator<Item = i32>) {
        *self.turn_ids.write() = ids.into_iter().collect();
    }

    pub fn snapshot(&self) -> EngineSnapshot {
        self.state.read().clone()
    }

    pub fn config(&self) -> EngineConfig {
        self.cfg.read().clone()
    }

    pub fn update_config(&self, new_cfg: EngineConfig) {
        *self.cfg.write() = new_cfg;
    }

    pub fn is_loaded(&self) -> bool {
        self.state.read().loaded
    }

    pub fn reported_ctx(&self) -> usize {
        let s = self.state.read();
        if s.max_context > 0 {
            s.max_context
        } else {
            s.known_ctx
        }
    }

    /// Ensure the resident engine process is started and has completed its `READY` handshake.
    pub async fn ensure_started(&self) -> Result<()> {
        if self.cfg.read().mock_mode {
            let mut st = self.state.write();
            st.loaded = true;
            st.max_context = 32768;
            return Ok(());
        }
        let mut guard = self.fifo.lock().await;
        if let Some(ref mut proc) = *guard {
            if proc.child.try_wait()?.is_none() && self.state.read().loaded {
                return Ok(());
            }
        }
        *guard = None;
        self.state.write().loaded = false;
        let proc = self.spawn_with_retries().await?;
        *guard = Some(proc);
        Ok(())
    }

    /// Cleanly stop and unload the resident engine process (`STOP\nQUIT\n` + bounded wait/kill).
    pub async fn unload(&self) {
        let mut guard = self.fifo.lock().await;
        self.state.write().loaded = false;
        self.state.write().max_context = 0;
        self.state.write().progress = None;
        if let Some(mut proc) = guard.take() {
            match proc.io {
                ProcessIo::Solo { mut stdin, .. } => {
                    let _ = stdin.write_all(b"STOP\nQUIT\n").await;
                    let _ = stdin.flush().await;
                    drop(stdin);
                }
                ProcessIo::Multi(mux) => {
                    mux.alive.store(false, Ordering::Release);
                    {
                        let mut s = mux.stdin.lock().await;
                        let _ = s.write_all(b"STOP\nQUIT\n").await;
                        let _ = s.flush().await;
                    }
                    if let Some(handle) = mux.reader_task.lock().take() {
                        handle.abort();
                    }
                }
            }
            if tokio::time::timeout(Duration::from_secs(12), proc.child.wait())
                .await
                .is_err()
            {
                let _ = proc.child.kill().await;
                let _ = proc.child.wait().await;
            }
        }
    }

    async fn spawn_with_retries(&self) -> Result<RunningProcess> {
        let cfg = self.cfg.read().clone();
        if cfg.exe.trim().is_empty() {
            bail!("Engine executable is not configured");
        }
        self.state.write().starting = true;
        let res = self.spawn_loop(cfg).await;
        self.state.write().starting = false;
        res
    }

    async fn spawn_loop(&self, cfg: EngineConfig) -> Result<RunningProcess> {
        let mut current_args = cfg.args.clone();
        let mut retry_args = cfg.retry_args.clone();
        let mut retry_vram_args = cfg.retry_vram_args.clone();
        let mut transient_attempt = 0usize;

        loop {
            let (launch_args, launch_env) = cfg.resolved_launch(&current_args);
            let log_offset = cfg
                .log_path
                .as_ref()
                .and_then(|p| fs::metadata(p).ok())
                .map(|m| m.len())
                .unwrap_or(0);

            let spawned_at = Instant::now();
            match self
                .spawn_single_attempt(&cfg, &launch_args, &launch_env)
                .await
            {
                Ok(proc) => return Ok(proc),
                Err((err_msg, timed_out, exit_code, captured_stderr)) => {
                    let log_tail = read_log_since(cfg.log_path.as_deref(), log_offset);
                    let combined_diag = if captured_stderr.is_empty() {
                        format!("{err_msg}\n{log_tail}")
                    } else {
                        format!("{err_msg}\n{captured_stderr}\n{log_tail}")
                    };

                    if !timed_out {
                        // 1. `--kv-resident` host RAM pin refused -> strip & retry
                        if kv_pin_refused(&combined_diag) {
                            let stripped = strip_kv_resident_args(&current_args);
                            if stripped != current_args {
                                current_args = stripped;
                                retry_args = retry_args.map(|a| strip_kv_resident_args(&a));
                                retry_vram_args =
                                    retry_vram_args.map(|a| strip_kv_resident_args(&a));
                                transient_attempt = 0;
                                continue;
                            }
                        }

                        // 2. VRAM-short failure -> retry without drafter (`retry_vram_args`)
                        if is_vram_short_failure(&combined_diag) {
                            if let Some(vram_fallback) = retry_vram_args.take() {
                                if vram_fallback != current_args {
                                    current_args = vram_fallback;
                                    retry_args = None;
                                    transient_attempt = 0;
                                    continue;
                                }
                            }
                        }

                        // 3. DFlash2 -> MTP fallback (`retry_args`)
                        if let Some(fallback) = retry_args.take() {
                            if fallback != current_args {
                                current_args = fallback;
                                transient_attempt = 0;
                                continue;
                            }
                        }

                        // 4. Transient GPU runtime startup failure -> exponential backoff retry
                        if transient_attempt < cfg.max_start_retries
                            && is_transient_gpu_failure(
                                &combined_diag,
                                spawned_at.elapsed(),
                                exit_code,
                            )
                        {
                            let delay = cfg.retry_base_delay * (1u32 << transient_attempt);
                            transient_attempt += 1;
                            tokio::time::sleep(delay).await;
                            continue;
                        }
                    }

                    let mut st = self.state.write();
                    st.loaded = false;
                    st.last_err = Some(combined_diag.trim().to_string());
                    bail!("Engine failed to reach READY: {}", combined_diag.trim());
                }
            }
        }
    }

    async fn spawn_single_attempt(
        &self,
        cfg: &EngineConfig,
        launch_args: &[String],
        launch_env: &HashMap<String, String>,
    ) -> std::result::Result<RunningProcess, (String, bool, Option<i32>, String)> {
        let mut cmd = Command::new(&cfg.exe);
        cmd.arg("--serve").args(launch_args);
        #[cfg(windows)]
        cmd.creation_flags(strata_core::process::win::CREATE_NO_WINDOW);
        cmd.env_clear();
        for (k, v) in launch_env {
            cmd.env(k, v);
        }
        if let Some(ref cwd) = cfg.cwd {
            let clean_cwd = strata_core::paths::strip_verbatim_path(cwd.clone());
            if clean_cwd.is_dir() {
                cmd.current_dir(&clean_cwd);
            } else if let Some(parent) = Path::new(&cfg.exe).parent().filter(|p| p.is_dir()) {
                cmd.current_dir(strata_core::paths::strip_verbatim_path(parent.to_path_buf()));
            }
        } else if let Some(parent) = Path::new(&cfg.exe).parent().filter(|p| p.is_dir()) {
            cmd.current_dir(strata_core::paths::strip_verbatim_path(parent.to_path_buf()));
        }
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped());

        // If `log_path` is provided, append stderr directly to it; otherwise capture stderr pipe for diagnostics.
        let mut stderr_piped = false;
        if let Some(ref lp) = cfg.log_path {
            if let Some(parent) = lp.parent() {
                let _ = fs::create_dir_all(parent);
            }
            if let Ok(file) = OpenOptions::new().create(true).append(true).open(lp) {
                cmd.stderr(Stdio::from(file));
            } else {
                cmd.stderr(Stdio::piped());
                stderr_piped = true;
            }
        } else {
            cmd.stderr(Stdio::piped());
            stderr_piped = true;
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| (format!("spawn {}: {e}", cfg.exe), false, None, String::new()))?;
        let stdin = child.stdin.take().unwrap();
        let stdout_raw = child.stdout.take().unwrap();
        let mut stdout = BufReader::new(stdout_raw);
        let mut stderr_reader = if stderr_piped {
            child.stderr.take().map(BufReader::new)
        } else {
            None
        };

        let mut info: HashMap<String, Value> = HashMap::new();
        // Check BUILD.json next to executable for version fallback
        if let Some(parent) = Path::new(&cfg.exe).parent() {
            if let Ok(raw) = fs::read_to_string(parent.join("BUILD.json")) {
                if let Ok(val) = serde_json::from_str::<Value>(&raw) {
                    if let Some(ver) = val.get("version").and_then(|v| v.as_str()) {
                        info.insert("version".into(), Value::String(ver.to_string()));
                    }
                }
            }
        }

        let deadline = Instant::now() + cfg.ready_timeout;
        let mut line = String::new();
        loop {
            let now = Instant::now();
            if now >= deadline {
                let _ = child.kill().await;
                let _ = child.wait().await;
                return Err(("Timed out waiting for READY".into(), true, None, String::new()));
            }
            line.clear();
            let read_res =
                tokio::time::timeout(deadline - now, stdout.read_line(&mut line)).await;
            match read_res {
                Err(_) => {
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    return Err(("Timed out waiting for READY".into(), true, None, String::new()));
                }
                Ok(Err(e)) => {
                    let _ = child.kill().await;
                    let status = child.wait().await.ok();
                    return Err((
                        format!("stdout read error: {e}"),
                        false,
                        status.and_then(|s| s.code()),
                        collect_stderr(&mut stderr_reader).await,
                    ));
                }
                Ok(Ok(0)) => {
                    let status = child.wait().await.ok();
                    return Err((
                        "Engine exited before READY".into(),
                        false,
                        status.and_then(|s| s.code()),
                        collect_stderr(&mut stderr_reader).await,
                    ));
                }
                Ok(Ok(_)) => {
                    let trimmed = line.trim();
                    if let Some(rest) = trimmed.strip_prefix("INFO ") {
                        for kv in rest.split_whitespace() {
                            if let Some((k, v)) = kv.split_once('=') {
                                if let Ok(iv) = v.parse::<i64>() {
                                    info.insert(k.to_string(), json!(iv));
                                } else {
                                    info.insert(k.to_string(), Value::String(v.to_string()));
                                }
                            }
                        }
                    } else if trimmed.starts_with("READY") {
                        let parts: Vec<&str> = trimmed.split_whitespace().collect();
                        let max_ctx = parts
                            .get(1)
                            .and_then(|s| s.parse::<usize>().ok())
                            .unwrap_or(0);
                        if max_ctx == 0 {
                            let _ = child.kill().await;
                            let _ = child.wait().await;
                            return Err((
                                format!("Invalid READY max_context: {trimmed}"),
                                false,
                                None,
                                collect_stderr(&mut stderr_reader).await,
                            ));
                        }
                        if let Some(eng_ver) = info.get("engine").cloned() {
                            if let Some(s) = eng_ver.as_str() {
                                info.insert("version".into(), Value::String(s.to_string()));
                            }
                        }
                        let caps = &parts[2..];
                        let can_stop = caps.contains(&"stop");
                        let can_hold = caps.contains(&"hold");
                        let can_hold_batch = caps.contains(&"holdb");
                        let mut multi_slots = 1usize;
                        for cap in caps {
                            if let Some(val) = cap.strip_prefix("multi=") {
                                if let Ok(n) = val.parse::<usize>() {
                                    multi_slots = n.max(1);
                                }
                            }
                        }
                        if multi_slots > 1 {
                            info.insert("multi_slots".into(), json!(multi_slots));
                        }

                        // Keep draining stderr in background if piped so child never blocks on stderr pipe buffer
                        if let Some(mut sr) = stderr_reader {
                            tokio::spawn(async move {
                                let mut sink = String::new();
                                while let Ok(n) = sr.read_line(&mut sink).await {
                                    if n == 0 {
                                        break;
                                    }
                                    sink.clear();
                                }
                            });
                        }

                        {
                            let mut st = self.state.write();
                            st.loaded = true;
                            st.max_context = max_ctx;
                            st.known_ctx = max_ctx;
                            st.can_stop = can_stop;
                            st.can_hold = can_hold;
                            st.can_hold_batch = can_hold_batch;
                            st.info = info;
                            st.last_err = None;
                            st.progress = None;
                        }

                        if multi_slots > 1 {
                            let mux = Arc::new(MultiSessionMux {
                                stdin: AsyncMutex::new(stdin),
                                next_rid: std::sync::atomic::AtomicU64::new(1),
                                inflight: parking_lot::Mutex::new(HashMap::new()),
                                alive: AtomicBool::new(true),
                                reader_task: parking_lot::Mutex::new(None),
                            });
                            let mux_reader = Arc::clone(&mux);
                            let state_reader = Arc::clone(&self.state);
                            let handle = tokio::spawn(async move {
                                let mut rline = String::new();
                                loop {
                                    rline.clear();
                                    match stdout.read_line(&mut rline).await {
                                        Ok(0) | Err(_) => break,
                                        Ok(_) => {}
                                    }
                                    let t = rline.trim();
                                    if t.is_empty() {
                                        continue;
                                    }
                                    if let Some(tok_rest) = t.strip_prefix("T ") {
                                        let mut it = tok_rest.split_whitespace();
                                        if let (Some(rs), Some(ts)) = (it.next(), it.next()) {
                                            if let (Ok(rid), Ok(tok_id)) =
                                                (rs.parse::<u64>(), ts.parse::<i32>())
                                            {
                                                if let Some(ent) = mux_reader.inflight.lock().get(&rid)
                                                {
                                                    let _ = ent.tx.send(Ok(EngineEvent::Token(tok_id)));
                                                }
                                            }
                                        }
                                    } else if let Some(lp_rest) = t.strip_prefix("LP ") {
                                        if let Some((rs, body)) =
                                            lp_rest.trim_start().split_once(char::is_whitespace)
                                        {
                                            if let Ok(rid) = rs.parse::<u64>() {
                                                if let Some(ent) = mux_reader.inflight.lock().get(&rid)
                                                {
                                                    let _ = ent.tx.send(Ok(EngineEvent::Logprob(
                                                        format!("LP {}", body.trim()),
                                                    )));
                                                }
                                            }
                                        }
                                    } else if let Some(pp_rest) = t.strip_prefix("PP ") {
                                        let p: Vec<&str> = pp_rest.split_whitespace().collect();
                                        if p.len() >= 3 {
                                            if let (Ok(rid), Ok(read), Ok(total)) = (
                                                p[0].parse::<u64>(),
                                                p[1].parse::<usize>(),
                                                p[2].parse::<usize>(),
                                            ) {
                                                let ms = p
                                                    .get(3)
                                                    .and_then(|s| s.parse().ok())
                                                    .unwrap_or(0.0);
                                                let tok_s = p.get(4).and_then(|s| s.parse().ok());
                                                let reused = p
                                                    .get(5)
                                                    .and_then(|s| s.parse::<usize>().ok())
                                                    .unwrap_or(0);
                                                state_reader.write().progress =
                                                    Some((read, total, ms, tok_s));
                                                if let Some(ent) = mux_reader.inflight.lock().get(&rid)
                                                {
                                                    if reused > 0 {
                                                        let _ = ent
                                                            .tx
                                                            .send(Ok(EngineEvent::Reused(reused)));
                                                    }
                                                    let _ = ent.tx.send(Ok(
                                                        EngineEvent::PrefillProgress {
                                                            read,
                                                            total,
                                                            ms,
                                                            tok_s,
                                                        },
                                                    ));
                                                }
                                            }
                                        }
                                    } else if let Some(err_rest) = t.strip_prefix("ERR ") {
                                        if let Some((rs, msg)) =
                                            err_rest.trim().split_once(char::is_whitespace)
                                        {
                                            if let Ok(rid) = rs.parse::<u64>() {
                                                if let Some(ent) =
                                                    mux_reader.inflight.lock().get_mut(&rid)
                                                {
                                                    ent.last_err = Some(msg.trim().to_string());
                                                }
                                            }
                                        }
                                    } else if let Some(done_rest) = t.strip_prefix("DONE ") {
                                        if let Some((rs, tail)) =
                                            done_rest.trim_start().split_once(char::is_whitespace)
                                        {
                                            if let Ok(rid) = rs.parse::<u64>() {
                                                let untagged = format!("DONE {}", tail.trim());
                                                let stats = DoneStats::parse_line(&untagged)
                                                    .unwrap_or_default();
                                                {
                                                    let mut st = state_reader.write();
                                                    st.last_done = Some(stats.clone());
                                                    st.progress = None;
                                                    if let Some(r) = stats.reused {
                                                        st.reused = r;
                                                    }
                                                }
                                                if let Some(mut ent) =
                                                    mux_reader.inflight.lock().remove(&rid)
                                                {
                                                    if let Some(err_msg) = ent.last_err.take() {
                                                        let _ = ent
                                                            .tx
                                                            .send(Err(anyhow::anyhow!("{err_msg}")));
                                                    } else {
                                                        let _ =
                                                            ent.tx.send(Ok(EngineEvent::Done(stats)));
                                                    }
                                                    if let Some(sig) = ent.done_tx.take() {
                                                        let _ = sig.send(());
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                mux_reader.alive.store(false, Ordering::Release);
                                state_reader.write().loaded = false;
                                let drained: Vec<InflightMultiEntry> = mux_reader
                                    .inflight
                                    .lock()
                                    .drain()
                                    .map(|(_, v)| v)
                                    .collect();
                                for mut ent in drained {
                                    let _ = ent.tx.send(Err(anyhow::anyhow!(
                                        "Engine exited unexpectedly during generation"
                                    )));
                                    if let Some(sig) = ent.done_tx.take() {
                                        let _ = sig.send(());
                                    }
                                }
                            });
                            *mux.reader_task.lock() = Some(handle);
                            return Ok(RunningProcess {
                                child,
                                io: ProcessIo::Multi(mux),
                            });
                        }

                        return Ok(RunningProcess {
                            child,
                            io: ProcessIo::Solo { stdin, stdout },
                        });
                    } else if let Some(err_rest) = trimmed.strip_prefix("ERR") {
                        let _ = child.kill().await;
                        let status = child.wait().await.ok();
                        return Err((
                            format!("Engine ERR during startup: {}", err_rest.trim()),
                            false,
                            status.and_then(|s| s.code()),
                            collect_stderr(&mut stderr_reader).await,
                        ));
                    }
                }
            }
        }
    }

    /// Query or adjust elastic VRAM reservation (`VRAM [reserve_mib] [device=N]`) on engines advertising `vram_elastic`.
    pub async fn vram(&self, reserve_mib: Option<usize>, device: Option<usize>) -> Result<Value> {
        self.ensure_started().await?;
        let mut guard = self.fifo.lock().await;
        let proc = guard.as_mut().context("engine is not loaded")?;
        let ProcessIo::Solo {
            ref mut stdin,
            ref mut stdout,
        } = proc.io
        else {
            bail!("VRAM command is only supported on single-pipe elastic VRAM engines");
        };
        let cmd_line = match (reserve_mib, device) {
            (Some(r), Some(d)) => format!("VRAM {r} device={d}\n"),
            (Some(r), None) => format!("VRAM {r}\n"),
            (None, Some(d)) => format!("VRAM status device={d}\n"),
            (None, None) => "VRAM status\n".to_string(),
        };
        stdin.write_all(cmd_line.as_bytes()).await?;
        stdin.flush().await?;

        let mut line = String::new();
        let n = tokio::time::timeout(Duration::from_secs(30), stdout.read_line(&mut line))
            .await
            .context("engine timed out answering VRAM command")??;
        if n == 0 {
            *guard = None;
            self.state.write().loaded = false;
            bail!("engine exited during VRAM command");
        }
        let trimmed = line.trim();
        if let Some(err) = trimmed.strip_prefix("ERR") {
            bail!("{}", err.trim());
        }
        let mut out = serde_json::Map::new();
        for tok in trimmed.split_whitespace().skip(1) {
            if let Some((k, v)) = tok.split_once('=') {
                if let Ok(iv) = v.parse::<i64>() {
                    out.insert(k.to_string(), json!(iv));
                } else {
                    out.insert(k.to_string(), Value::String(v.to_string()));
                }
            }
        }
        Ok(Value::Object(out))
    }

    /// Save or restore a conversation slot (`SAVE <path>` / `RESTORE <path>`) when `--slot-save-path` is enabled.
    pub async fn slot_action(&self, action: &str, filepath: &Path) -> Result<Value> {
        let wire_verb = match action {
            "save" => "SAVE",
            "restore" => "RESTORE",
            other => bail!("unsupported slot action '{other}' (expected save or restore)"),
        };
        if self.cfg.read().mock_mode {
            if action == "save" {
                if let Some(p) = filepath.parent() {
                    fs::create_dir_all(p)?;
                }
                fs::write(filepath, b"mock-slot")?;
            } else if !filepath.is_file() {
                bail!("slot file not found: {}", filepath.display());
            }
            return Ok(json!({
                "id_slot": 0,
                "filename": filepath.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default(),
                "n_saved": 1,
                "n_restored": 1
            }));
        }
        self.ensure_started().await?;
        let mut guard = self.fifo.lock().await;
        let proc = guard.as_mut().context("engine is not loaded")?;
        let ProcessIo::Solo {
            ref mut stdin,
            ref mut stdout,
        } = proc.io
        else {
            bail!("explicit slot save/restore requires --parallel 1");
        };
        let cmd_line = format!("{wire_verb} {}\n", filepath.display());
        stdin.write_all(cmd_line.as_bytes()).await?;
        stdin.flush().await?;

        let mut line = String::new();
        let n = tokio::time::timeout(Duration::from_secs(60), stdout.read_line(&mut line))
            .await
            .context("engine timed out answering slot command")??;
        if n == 0 {
            *guard = None;
            self.state.write().loaded = false;
            bail!("engine exited during slot command");
        }
        let trimmed = line.trim();
        if let Some(err) = trimmed.strip_prefix("ERR") {
            bail!("{}", err.trim());
        }
        let mut out = serde_json::Map::new();
        out.insert("id_slot".into(), json!(0));
        out.insert(
            "filename".into(),
            json!(filepath
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_default()),
        );
        for tok in trimmed.split_whitespace().skip(1) {
            if let Some((k, v)) = tok.split_once('=') {
                if let Ok(iv) = v.parse::<i64>() {
                    out.insert(k.to_string(), json!(iv));
                } else {
                    out.insert(k.to_string(), Value::String(v.to_string()));
                }
            }
        }
        Ok(Value::Object(out))
    }

    /// Run a single FIFO-serialized `GEN` / `GENI` turn, streaming `EngineEvent`s onto `tx`.
    /// - Automatically performs a single transparent engine reload & retry if prefill stalls or
    ///   the engine process dies before emitting any token.
    /// - Immediately writes `STOP\n` to engine stdin when `cancel` or `cancel_flag` fires.
    pub async fn generate_into_channel(
        &self,
        req: GenRequest,
        cancel: CancellationToken,
        cancel_flag: Arc<AtomicBool>,
        tx: mpsc::UnboundedSender<Result<EngineEvent>>,
    ) {
        let res = self
            .generate_inner(req, cancel, cancel_flag, &tx)
            .await;
        if let Err(err) = res {
            let _ = tx.send(Err(err));
        }
    }

    /// Convenience wrapper returning an `UnboundedReceiver<Result<EngineEvent>>` for `Arc<Self>`.
    pub fn generate_stream(
        self: &Arc<Self>,
        req: GenRequest,
        cancel: CancellationToken,
        cancel_flag: Arc<AtomicBool>,
    ) -> mpsc::UnboundedReceiver<Result<EngineEvent>> {
        let (tx, rx) = mpsc::unbounded_channel();
        let engine = Arc::clone(self);
        tokio::spawn(async move {
            engine
                .generate_into_channel(req, cancel, cancel_flag, tx)
                .await;
        });
        rx
    }

    async fn generate_inner(
        &self,
        req: GenRequest,
        cancel: CancellationToken,
        cancel_flag: Arc<AtomicBool>,
        tx: &mpsc::UnboundedSender<Result<EngineEvent>>,
    ) -> Result<()> {
        if cancel.is_cancelled() || cancel_flag.load(Ordering::Acquire) {
            return Ok(());
        }

        let mock_opt = {
            let cfg = self.cfg.read();
            if cfg.mock_mode {
                Some((
                    cfg.mock_scripts.clone(),
                    cfg.mock_cycle,
                    cfg.mock_delay,
                ))
            } else {
                None
            }
        };
        if let Some((scripts, cycle, delay)) = mock_opt {
            self.ensure_started().await?;
            let _guard = self.fifo.lock().await;
            let idx = self.mock_turn.fetch_add(1, Ordering::AcqRel);
            let chosen = if scripts.is_empty() {
                Vec::new()
            } else if cycle {
                scripts[idx % scripts.len()].clone()
            } else {
                scripts[idx.min(scripts.len() - 1)].clone()
            };
            let cap = req.max_new.min(chosen.len());
            let mut emitted = 0usize;
            for &tok in chosen.iter().take(cap) {
                if cancel.is_cancelled() || cancel_flag.load(Ordering::Acquire) {
                    break;
                }
                if !delay.is_zero() {
                    tokio::select! {
                        _ = cancel.cancelled() => break,
                        _ = tokio::time::sleep(delay) => {}
                    }
                }
                let _ = tx.send(Ok(EngineEvent::Token(tok)));
                emitted += 1;
            }
            let finish = if emitted >= req.max_new && chosen.len() > req.max_new {
                "length"
            } else {
                "stop"
            };
            let stats = DoneStats {
                generated: emitted,
                prompt_tokens: req.prompt.len(),
                prompt_ms: 1.0,
                decode_ms: (emitted.max(1) as f64) * 1.0,
                finish: finish.to_string(),
                ..Default::default()
            };
            {
                let mut st = self.state.write();
                st.last_done = Some(stats.clone());
                st.progress = None;
            }
            let _ = tx.send(Ok(EngineEvent::Done(stats)));
            return Ok(());
        }

        let mut retried_prefill_stall = false;
        loop {
            self.ensure_started().await?;
            let mut guard = self.fifo.lock().await;
            if cancel.is_cancelled() || cancel_flag.load(Ordering::Acquire) {
                return Ok(());
            }
            if guard.is_none() {
                drop(guard);
                self.ensure_started().await?;
                guard = self.fifo.lock().await;
            }
            // If the engine is running in multi-conversation parallel mode (`READY ... multi=N`),
            // clone the `Arc<MultiSessionMux>` and IMMEDIATELY release `self.fifo` so concurrent
            // subagent requests multiplex on the GPU simultaneously via `rid=<id>`.
            if let Some(RunningProcess {
                io: ProcessIo::Multi(ref mux),
                ..
            }) = *guard
            {
                if mux.alive.load(Ordering::Acquire) {
                    let mux_clone = Arc::clone(mux);
                    drop(guard);
                    return self
                        .run_multi_exchange(mux_clone, &req, &cancel, &cancel_flag, tx)
                        .await;
                }
            }

            let Some(proc) = guard.as_mut() else {
                bail!("Engine failed to start");
            };

            match self
                .run_single_exchange(proc, &req, &cancel, &cancel_flag, tx)
                .await
            {
                Ok(()) => return Ok(()),
                Err(ExchangeError::PrefillStallOrEof(reason)) => {
                    // Kill & clear dead/stalled engine process
                    if let Some(mut dead) = guard.take() {
                        let _ = dead.child.kill().await;
                        let _ = dead.child.wait().await;
                    }
                    {
                        let mut st = self.state.write();
                        st.loaded = false;
                        st.max_context = 0;
                        st.progress = None;
                        st.last_err = Some(reason.clone());
                    }
                    drop(guard);

                    if !retried_prefill_stall
                        && !cancel.is_cancelled()
                        && !cancel_flag.load(Ordering::Acquire)
                    {
                        retried_prefill_stall = true;
                        continue;
                    }
                    bail!("Engine failed during prefill: {reason}");
                }
                Err(ExchangeError::Fatal(err)) => {
                    if let Some(mut dead) = guard.take() {
                        let _ = dead.child.kill().await;
                        let _ = dead.child.wait().await;
                    }
                    let mut st = self.state.write();
                    st.loaded = false;
                    st.max_context = 0;
                    st.progress = None;
                    return Err(err);
                }
                Err(ExchangeError::Refused(msg)) => {
                    self.state.write().progress = None;
                    bail!("{msg}");
                }
            }
        }
    }

    async fn run_multi_exchange(
        &self,
        mux: Arc<MultiSessionMux>,
        req: &GenRequest,
        cancel: &CancellationToken,
        cancel_flag: &AtomicBool,
        tx: &mpsc::UnboundedSender<Result<EngineEvent>>,
    ) -> Result<()> {
        let (exe_name, drain_timeout) = {
            let cfg = self.cfg.read();
            let name = Path::new(&cfg.exe)
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            (name, cfg.drain_timeout)
        };
        let split_engine = exe_name.starts_with("strata-split");
        let hy4_engine = exe_name.contains("strata-hy4");
        let is_maya = is_maya_nemochonk_exe(&exe_name);

        let mut keys = format_sampling_keys(&req.sampling, req.pin_tokens, split_engine, hy4_engine);
        if !split_engine && !hy4_engine && !is_maya {
            if let Some(pos) = req.turn_at.or_else(|| self.compute_turn_at(&req.prompt)) {
                keys.push_str(&format!(" turn_at={pos}"));
            }
        }

        let rid = mux.next_rid.fetch_add(1, Ordering::Relaxed);
        let (done_tx, mut done_rx) = tokio::sync::oneshot::channel::<()>();
        mux.inflight.lock().insert(
            rid,
            InflightMultiEntry {
                tx: tx.clone(),
                last_err: None,
                done_tx: Some(done_tx),
            },
        );

        struct MultiInflightGuard {
            mux: Arc<MultiSessionMux>,
            rid: u64,
        }
        impl Drop for MultiInflightGuard {
            fn drop(&mut self) {
                self.mux.inflight.lock().remove(&self.rid);
            }
        }
        let _guard = MultiInflightGuard {
            mux: Arc::clone(&mux),
            rid,
        };

        let cmd_name = if req.embeddings_path.is_some() {
            "GENI"
        } else {
            "GEN"
        };
        let mut header = format!("{cmd_name} {} rid={rid}{keys}", req.max_new);
        if let Some(ref emb) = req.embeddings_path {
            header.push(' ');
            header.push_str(&emb.to_string_lossy());
        }
        let csv: Vec<String> = req.prompt.iter().map(|t| t.to_string()).collect();
        let full_line = format!("{header} {}\n", csv.join(","));

        {
            let mut stdin = mux.stdin.lock().await;
            stdin
                .write_all(full_line.as_bytes())
                .await
                .context("multi-session stdin write failed")?;
            stdin
                .flush()
                .await
                .context("multi-session stdin flush failed")?;
        }

        if cancel.is_cancelled() || cancel_flag.load(Ordering::Acquire) {
            let stop_cmd = format!("STOP {rid}\n");
            let mut stdin = mux.stdin.lock().await;
            let _ = stdin.write_all(stop_cmd.as_bytes()).await;
            let _ = stdin.flush().await;
            drop(stdin);
            let _ = tokio::time::timeout(drain_timeout, &mut done_rx).await;
            return Ok(());
        }

        tokio::select! {
            biased;
            _ = &mut done_rx => Ok(()),
            _ = cancel.cancelled() => {
                let stop_cmd = format!("STOP {rid}\n");
                {
                    let mut stdin = mux.stdin.lock().await;
                    let _ = stdin.write_all(stop_cmd.as_bytes()).await;
                    let _ = stdin.flush().await;
                }
                let _ = tokio::time::timeout(drain_timeout, &mut done_rx).await;
                Ok(())
            }
        }
    }

    async fn run_single_exchange(
        &self,
        proc: &mut RunningProcess,
        req: &GenRequest,
        cancel: &CancellationToken,
        cancel_flag: &AtomicBool,
        tx: &mpsc::UnboundedSender<Result<EngineEvent>>,
    ) -> std::result::Result<(), ExchangeError> {
        let ProcessIo::Solo {
            ref mut stdin,
            ref mut stdout,
        } = proc.io
        else {
            return Err(ExchangeError::Fatal(anyhow::anyhow!(
                "run_single_exchange called on multi-session engine"
            )));
        };
        let (exe_name, prefill_stall_timeout, drain_timeout) = {
            let cfg = self.cfg.read();
            let name = Path::new(&cfg.exe)
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            (name, cfg.prefill_stall_timeout, cfg.drain_timeout)
        };
        let split_engine = exe_name.starts_with("strata-split");
        let hy4_engine = exe_name.contains("strata-hy4");
        let is_maya = is_maya_nemochonk_exe(&exe_name);

        let can_bin_tok = {
            let st = self.state.read();
            std::env::var("STRATA_BIN_TOK").unwrap_or_else(|_| "1".into()) != "0"
                && st.info.get("bin_tok").and_then(|v| v.as_i64()) == Some(1)
        };

        let mut keys = format_sampling_keys(&req.sampling, req.pin_tokens, split_engine, hy4_engine);
        let turn_at = req.turn_at.or_else(|| self.compute_turn_at(&req.prompt));
        if !split_engine && !hy4_engine && !is_maya {
            if let Some(pos) = turn_at {
                keys.push_str(&format!(" turn_at={pos}"));
            }
        }

        let cmd_name = if req.embeddings_path.is_some() {
            "GENI"
        } else {
            "GEN"
        };
        let mut header = format!("{cmd_name} {}{keys}", req.max_new);
        if let Some(ref emb) = req.embeddings_path {
            header.push(' ');
            header.push_str(&emb.to_string_lossy());
        }

        // Write `GEN` / `GENI` request (binary `bin=N` + LE int32 payload or comma-separated ASCII)
        let write_res: std::io::Result<()> = async {
            if can_bin_tok && !req.prompt.is_empty() {
                let head = format!("{header} bin={}\n", req.prompt.len());
                let mut payload = Vec::with_capacity(head.len() + req.prompt.len() * 4);
                payload.extend_from_slice(head.as_bytes());
                for &tok in &req.prompt {
                    payload.extend_from_slice(&tok.to_le_bytes());
                }
                stdin.write_all(&payload).await?;
            } else {
                let csv: Vec<String> = req.prompt.iter().map(|t| t.to_string()).collect();
                let full_line = format!("{header} {}\n", csv.join(","));
                stdin.write_all(full_line.as_bytes()).await?;
            }
            stdin.flush().await
        }
        .await;

        if let Err(e) = write_res {
            return Err(ExchangeError::PrefillStallOrEof(format!(
                "stdin write failed: {e}"
            )));
        }

        {
            let mut st = self.state.write();
            st.progress = Some((0, req.prompt.len(), 0.0, None));
            st.reused = 0;
        }

        let want_lp = req.sampling.get_i64("top_logprobs").is_some()
            || req.sampling.fields.get("logprobs") == Some(&Value::Bool(true));

        let mut emitted_any_token = false;
        let mut sent_stop = false;
        let mut line = String::new();

        loop {
            line.clear();
            let is_cancelled =
                || cancel.is_cancelled() || cancel_flag.load(Ordering::Acquire);

            if !sent_stop && is_cancelled() {
                let _ = stdin.write_all(b"STOP\n").await;
                let _ = stdin.flush().await;
                sent_stop = true;
            }

            let step_timeout = if sent_stop {
                Some(drain_timeout)
            } else if !emitted_any_token {
                prefill_stall_timeout
            } else {
                None
            };

            let read_outcome = if !sent_stop {
                if let Some(dur) = step_timeout {
                    tokio::select! {
                        biased;
                        _ = cancel.cancelled() => ReadStep::Cancelled,
                        res = tokio::time::timeout(dur, stdout.read_line(&mut line)) => {
                            match res {
                                Ok(io_res) => ReadStep::Line(io_res),
                                Err(_) => ReadStep::Timeout,
                            }
                        }
                    }
                } else {
                    tokio::select! {
                        biased;
                        _ = cancel.cancelled() => ReadStep::Cancelled,
                        io_res = stdout.read_line(&mut line) => ReadStep::Line(io_res),
                    }
                }
            } else {
                match tokio::time::timeout(drain_timeout, stdout.read_line(&mut line)).await {
                    Ok(io_res) => ReadStep::Line(io_res),
                    Err(_) => ReadStep::Timeout,
                }
            };

            match read_outcome {
                ReadStep::Cancelled => {
                    if !sent_stop {
                        let _ = stdin.write_all(b"STOP\n").await;
                        let _ = stdin.flush().await;
                        sent_stop = true;
                    }
                    continue;
                }
                ReadStep::Timeout => {
                    if !emitted_any_token && !sent_stop {
                        return Err(ExchangeError::PrefillStallOrEof(
                            "prefill stalled before emitting first token".into(),
                        ));
                    }
                    return Err(ExchangeError::Fatal(anyhow::anyhow!(
                        "engine did not finish draining after STOP within {:?}",
                        drain_timeout
                    )));
                }
                ReadStep::Line(Err(e)) => {
                    if !emitted_any_token && !sent_stop {
                        return Err(ExchangeError::PrefillStallOrEof(format!(
                            "stdout read error during prefill: {e}"
                        )));
                    }
                    return Err(ExchangeError::Fatal(e.into()));
                }
                ReadStep::Line(Ok(0)) => {
                    if !emitted_any_token && !sent_stop {
                        return Err(ExchangeError::PrefillStallOrEof(
                            "engine exited unexpectedly during prefill".into(),
                        ));
                    }
                    return Err(ExchangeError::Fatal(anyhow::anyhow!(
                        "engine exited unexpectedly mid-generation"
                    )));
                }
                ReadStep::Line(Ok(_)) => {}
            }

            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(tok_str) = trimmed.strip_prefix("T ") {
                emitted_any_token = true;
                if let Ok(tok_id) = tok_str.trim().parse::<i32>() {
                    if !sent_stop {
                        let _ = tx.send(Ok(EngineEvent::Token(tok_id)));
                    }
                }
                if want_lp {
                    let mut lp_line = String::new();
                    if let Ok(Ok(n)) = tokio::time::timeout(
                        Duration::from_millis(500),
                        stdout.read_line(&mut lp_line),
                    )
                    .await
                    {
                        if n > 0 && lp_line.starts_with("LP ") && !sent_stop {
                            let _ = tx.send(Ok(EngineEvent::Logprob(lp_line.trim().to_string())));
                        } else if n > 0 && lp_line.starts_with("DONE") {
                            let stats = DoneStats::parse_line(lp_line.trim())
                                .unwrap_or_default();
                            {
                                let mut st = self.state.write();
                                st.last_done = Some(stats.clone());
                                st.progress = None;
                            }
                            let _ = tx.send(Ok(EngineEvent::Done(stats)));
                            return Ok(());
                        }
                    }
                }
                if !sent_stop && is_cancelled() {
                    let _ = stdin.write_all(b"STOP\n").await;
                    let _ = stdin.flush().await;
                    sent_stop = true;
                }
            } else if let Some(pp_rest) = trimmed.strip_prefix("PP ") {
                let parts: Vec<&str> = pp_rest.split_whitespace().collect();
                if parts.len() >= 2 {
                    if let (Ok(read), Ok(total)) =
                        (parts[0].parse::<usize>(), parts[1].parse::<usize>())
                    {
                        let ms = parts.get(2).and_then(|s| s.parse().ok()).unwrap_or(0.0);
                        let tok_s = parts.get(3).and_then(|s| s.parse().ok());
                        self.state.write().progress = Some((read, total, ms, tok_s));
                        if !sent_stop {
                            let _ = tx.send(Ok(EngineEvent::PrefillProgress {
                                read,
                                total,
                                ms,
                                tok_s,
                            }));
                        }
                    }
                }
                if !sent_stop && is_cancelled() {
                    let _ = stdin.write_all(b"STOP\n").await;
                    let _ = stdin.flush().await;
                    sent_stop = true;
                }
            } else if let Some(res_rest) = trimmed.strip_prefix("RESUME ") {
                if let Ok(reused) = res_rest.trim().parse::<usize>() {
                    self.state.write().reused = reused;
                    if !sent_stop {
                        let _ = tx.send(Ok(EngineEvent::Reused(reused)));
                    }
                }
            } else if trimmed.starts_with("DONE") {
                let stats = DoneStats::parse_line(trimmed).unwrap_or_default();
                {
                    let mut st = self.state.write();
                    st.last_done = Some(stats.clone());
                    st.progress = None;
                }
                let _ = tx.send(Ok(EngineEvent::Done(stats)));
                return Ok(());
            } else if let Some(err_rest) = trimmed.strip_prefix("ERR") {
                let msg = err_rest.trim().to_string();
                if msg.starts_with("fatal GPU error") {
                    return Err(ExchangeError::Fatal(anyhow::anyhow!("{msg}")));
                }
                return Err(ExchangeError::Refused(msg));
            }
        }
    }

    fn compute_turn_at(&self, prompt: &[i32]) -> Option<usize> {
        let tids = self.turn_ids.read();
        if tids.is_empty() || prompt.len() < 2 {
            return None;
        }
        (1..prompt.len()).rev().find(|&i| tids.contains(&prompt[i]))
    }
}

enum ReadStep {
    Cancelled,
    Timeout,
    Line(std::io::Result<usize>),
}

enum ExchangeError {
    PrefillStallOrEof(String),
    Refused(String),
    Fatal(anyhow::Error),
}

/// Format per-request `GEN` / `GENI` sampling wire keys matching `StrataEngine.sampling_keys`.
pub fn format_sampling_keys(
    sampling: &SamplingParams,
    pin_tokens: Option<usize>,
    split_engine: bool,
    hy4_engine: bool,
) -> String {
    let mut keys = String::new();
    if let Some(t) = sampling.get_f64("temperature") {
        if t > 0.0 && t.is_finite() {
            keys.push_str(&format!(" temperature={t}"));
        }
    }
    if let Some(tp) = sampling.get_f64("top_p") {
        if tp < 1.0 && tp > 0.0 && tp.is_finite() {
            keys.push_str(&format!(" top_p={tp}"));
        }
    }
    if let Some(tk) = sampling.get_i64("top_k") {
        if tk >= 0 {
            let clamped = if (1..=64).contains(&tk) { tk } else { 64 };
            keys.push_str(&format!(" top_k={clamped}"));
        }
    }
    if let Some(mp) = sampling.get_f64("min_p") {
        if mp > 0.0 && mp <= 1.0 && mp.is_finite() {
            keys.push_str(&format!(" min_p={mp}"));
        }
    }

    let rp = sampling.get_f64("repetition_penalty").filter(|&v| (v - 1.0).abs() > f64::EPSILON);
    let pf = sampling.get_f64("frequency_penalty").filter(|&v| v.abs() > f64::EPSILON);
    let pp = sampling.get_f64("presence_penalty").filter(|&v| v.abs() > f64::EPSILON);
    if let Some(v) = rp {
        keys.push_str(&format!(" penalty_repeat={v}"));
    }
    if let Some(v) = pf {
        keys.push_str(&format!(" penalty_freq={v}"));
    }
    if let Some(v) = pp {
        keys.push_str(&format!(" penalty_present={v}"));
    }
    if rp.is_some() || pf.is_some() || pp.is_some() {
        let pln = sampling
            .get_i64("penalty_last_n")
            .filter(|&n| n > 0)
            .unwrap_or(64);
        keys.push_str(&format!(" penalty_last_n={pln}"));
    }
    if let Some(seed) = sampling.get_i64("seed") {
        if seed > 0 {
            keys.push_str(&format!(" seed={seed}"));
        }
    }
    if hy4_engine {
        return keys;
    }

    if let Some(pad) = sampling.get_i64("image_pad") {
        keys.push_str(&format!(" image_pad={pad}"));
    }
    if !split_engine {
        if let Some((hold_n, hold_id)) = sampling.hold {
            if hold_n > 0 && hold_id >= 0 {
                keys.push_str(&format!(" hold={hold_n}:{hold_id}"));
            }
        }
        if sampling.fields.get("strata_checkpoint") == Some(&Value::Bool(false)) {
            keys.push_str(" ckpt=0");
        }
        if let Some(ik_arr) = sampling
            .fields
            .get("strata_img_keys")
            .and_then(|v| v.as_array())
        {
            let hex_keys: Vec<&str> = ik_arr
                .iter()
                .filter_map(|v| v.as_str())
                .filter(|s| {
                    !s.is_empty()
                        && s.bytes()
                            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                })
                .collect();
            if !hex_keys.is_empty() {
                keys.push_str(" img_keys=");
                keys.push_str(&hex_keys.join(","));
            }
        }
        if let Some(pn) = pin_tokens {
            if pn > 0 {
                keys.push_str(&format!(" pin={pn}"));
            }
        }
        if let Some(tlp) = sampling.get_i64("top_logprobs") {
            if tlp > 0 {
                keys.push_str(&format!(" logprobs={tlp}"));
            }
        } else if sampling.fields.get("logprobs") == Some(&Value::Bool(true)) {
            keys.push_str(" logprobs=1");
        }
        if let Some(cvec) = sampling
            .fields
            .get("cvec")
            .or_else(|| sampling.fields.get("experimental_speed_projection"))
            .and_then(|v| v.as_bool())
        {
            keys.push_str(&format!(" cvec={}", i32::from(cvec)));
        }
        if let Some(ref lb) = sampling.normalized_logit_bias {
            keys.push_str(&logit_bias_engine_key(lb));
        }
        keys.push_str(wire_keys(sampling));
    }
    keys
}

fn extract_arg_usize(args: &[String], flag: &str) -> Option<usize> {
    let eq_prefix = format!("{flag}=");
    for (i, a) in args.iter().enumerate() {
        if a == flag {
            return args.get(i + 1)?.parse().ok();
        }
        if let Some(rest) = a.strip_prefix(&eq_prefix) {
            return rest.parse().ok();
        }
    }
    None
}

fn read_log_since(log_path: Option<&Path>, offset: u64) -> String {
    let Some(p) = log_path else {
        return String::new();
    };
    let Ok(bytes) = fs::read(p) else {
        return String::new();
    };
    let start = (offset as usize).min(bytes.len());
    String::from_utf8_lossy(&bytes[start..]).into_owned()
}

async fn collect_stderr(reader: &mut Option<BufReader<tokio::process::ChildStderr>>) -> String {
    let Some(r) = reader.as_mut() else {
        return String::new();
    };
    let mut out = String::new();
    let _ = tokio::time::timeout(Duration::from_millis(250), async {
        let mut line = String::new();
        while let Ok(n) = r.read_line(&mut line).await {
            if n == 0 || out.len() > 8192 {
                break;
            }
            out.push_str(&line);
            line.clear();
        }
    })
    .await;
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn test_maya_cache_env_hip_guard_and_kv_strip() {
        let mut env = HashMap::new();
        apply_maya_cache_env("/opt/polystrata/maya-nemochonk", &mut env, Some(65536));
        assert_eq!(env["MAYA_NC_SLOT_KEEP"], "1");
        assert_eq!(env["MAYA_NC_SLOT_CAP"], "6");
        assert_eq!(env["MAYA_NC_SLOT_MIB"], "8192");
        assert_eq!(env["MAYA_NC_SLOT_POINTS"], "3");
        assert_eq!(env["MAYA_Q4_SNAPSHOTS"], "16");
        assert_eq!(env["MAYA_Q4_SNAPSHOT_MIB"], "4096");
        assert_eq!(env["MAYA_NC_VISION_CACHE_MIB"], "1024");

        // strip_kv_resident_args
        let raw_args: Vec<String> = ["--ctx", "65536", "--kv-resident", "1", "--kv-resident=2", "--mtp"]
            .into_iter()
            .map(String::from)
            .collect();
        assert_eq!(
            strip_kv_resident_args(&raw_args),
            vec!["--ctx", "65536", "--mtp"]
        );

        // hip_env_guard + POLYSTRATA_MEMORY_GUARD_LIBRARY + --attention
        let tmp = tempfile::tempdir().unwrap();
        let guard_so = tmp.path().join("libhip_guard.so");
        fs::write(&guard_so, b"fake").unwrap();
        let mut hip_env = HashMap::from([
            ("HIP_PATH".into(), "/nonexistent/rocm-deleted".into()),
            (
                "POLYSTRATA_MEMORY_GUARD_LIBRARY".into(),
                guard_so.to_string_lossy().into_owned(),
            ),
        ]);
        hip_env_guard(&mut hip_env, "hip", Some(tmp.path()));
        assert!(!hip_env.contains_key("HIP_PATH"));
        apply_runtime_library_env(
            "/opt/polystrata/strata-poly",
            "hip",
            false,
            &[tmp.path().to_string_lossy().into_owned()],
            &mut hip_env,
        );
        assert!(hip_env["LD_PRELOAD"].contains("libhip_guard.so"));
        assert!(hip_env["LD_LIBRARY_PATH"].contains(&*tmp.path().to_string_lossy()));

        let mut attn_args = Vec::new();
        apply_attention_and_vision_args(
            &mut attn_args,
            &mut hip_env,
            Some("subquadratic"),
            Some("4"),
            Some(&VisionConfig {
                embedded: true,
                mmproj: Some("/models/mmproj.gguf".into()),
                ..Default::default()
            }),
        );
        assert_eq!(
            attn_args,
            vec!["--attention", "subquadratic", "--mmproj", "/models/mmproj.gguf"]
        );
        assert_eq!(hip_env["STRATA_SUBQUAD_CLSA"], "group=4");
    }

    #[tokio::test]
    async fn test_mock_engine_kv_retry_streaming_and_instant_cancel() {
        let tmp = tempfile::tempdir().unwrap();
        let script = tmp.path().join("mock-engine.sh");
        let stop_marker = tmp.path().join("saw-stop");
        fs::write(
            &script,
            format!(
                r#"#!/bin/sh
for arg in "$@"; do
  if [ "$arg" = "--kv-resident" ]; then
    echo "KV streaming: cannot pin host RAM, or run without --kv-resident" >&2
    exit 1
  fi
done
echo "INFO engine=0.1.74 dry_sampling=1"
echo "READY 32768 stop hold"
while IFS= read -r line; do
  case "$line" in
    GEN\ 99*)
      echo "PP 4 8 1.5 2666.0"
      # Wait for STOP line!
      while IFS= read -r sline; do
        if [ "$sline" = "STOP" ]; then
          touch "{}"
          echo "DONE 0 8 2.0 0.0 cancel"
          break
        fi
      done
      ;;
    GEN*)
      echo "PP 4 4 1.0 4000.0"
      echo "RESUME 2"
      echo "T 72"
      echo "T 105"
      echo "DONE 2 4 1.0 5.0 stop 1 1 2"
      ;;
    QUIT*)
      exit 0
      ;;
  esac
done
"#,
                stop_marker.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

        let cfg = EngineConfig {
            exe: script.to_string_lossy().into_owned(),
            args: vec!["--kv-resident".into(), "1".into()],
            ready_timeout: Duration::from_secs(5),
            max_start_retries: 0,
            ..Default::default()
        };
        let engine = StrataEngine::new(cfg);
        engine.ensure_started().await.unwrap();
        let snap = engine.snapshot();
        assert!(snap.loaded);
        assert_eq!(snap.max_context, 32768);
        assert!(snap.can_stop);
        assert_eq!(snap.info.get("version"), Some(&json!("0.1.74")));

        // 1. Normal generation turn
        let mut rx = engine.generate_stream(
            GenRequest {
                prompt: vec![1, 2, 3, 4],
                max_new: 16,
                sampling: SamplingParams::new(),
                embeddings_path: None,
                pin_tokens: Some(2),
                turn_at: None,
            },
            CancellationToken::new(),
            Arc::new(AtomicBool::new(false)),
        );
        let mut tokens = Vec::new();
        let mut done_stats = None;
        while let Some(ev) = rx.recv().await {
            match ev.unwrap() {
                EngineEvent::Token(t) => tokens.push(t),
                EngineEvent::Done(d) => done_stats = Some(d),
                _ => {}
            }
        }
        assert_eq!(tokens, vec![72, 105]);
        assert_eq!(done_stats.unwrap().finish, "stop");

        // 2. Instant STOP cancellation turn
        let cancel_tok = CancellationToken::new();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let mut rx_cancel = engine.generate_stream(
            GenRequest {
                prompt: vec![1, 2, 3, 4, 5, 6, 7, 8],
                max_new: 99,
                sampling: SamplingParams::new(),
                embeddings_path: None,
                pin_tokens: None,
                turn_at: None,
            },
            cancel_tok.clone(),
            Arc::clone(&cancel_flag),
        );
        // Wait for PP event then fire cancel!
        let first = rx_cancel.recv().await.unwrap().unwrap();
        assert!(matches!(first, EngineEvent::PrefillProgress { read: 4, total: 8, .. }));
        cancel_flag.store(true, Ordering::Release);
        cancel_tok.cancel();

        let after_cancel = tokio::time::timeout(Duration::from_secs(2), rx_cancel.recv())
            .await
            .expect("should drain DONE promptly after STOP")
            .unwrap()
            .unwrap();
        assert!(matches!(after_cancel, EngineEvent::Done(ref d) if d.finish == "cancel"));
        assert!(stop_marker.exists());

        engine.unload().await;
    }

    #[tokio::test]
    async fn test_binary_tokens_and_prefill_stall_single_reload_retry() {
        let tmp = tempfile::tempdir().unwrap();
        let attempt_file = tmp.path().join("attempts");
        let script = tmp.path().join("mock-bin-stall-engine.sh");
        fs::write(
            &script,
            format!(
                r#"#!/bin/sh
count=0
if [ -f "{0}" ]; then
  count=$(cat "{0}")
fi
count=$((count + 1))
echo "$count" > "{0}"
echo "INFO engine=0.1.74 bin_tok=1"
echo "READY 16384 stop"
while IFS= read -r line; do
  case "$line" in
    GEN*bin=3*)
      # Read 12 raw binary bytes (3 x int32 LE) from stdin
      dd bs=1 count=12 of=/dev/null 2>/dev/null
      if [ "$count" = "1" ]; then
        # Simulate prefill stall / crash before emitting any token on attempt 1
        exit 1
      fi
      echo "T 65"
      echo "DONE 1 3 0.5 1.0 stop"
      ;;
    QUIT*)
      exit 0
      ;;
  esac
done
"#,
                attempt_file.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

        let cfg = EngineConfig {
            exe: script.to_string_lossy().into_owned(),
            ready_timeout: Duration::from_secs(5),
            prefill_stall_timeout: Some(Duration::from_secs(2)),
            max_start_retries: 0,
            ..Default::default()
        };
        let engine = StrataEngine::new(cfg);
        let mut rx = engine.generate_stream(
            GenRequest {
                prompt: vec![101, 102, 103],
                max_new: 8,
                sampling: SamplingParams::new(),
                embeddings_path: None,
                pin_tokens: None,
                turn_at: None,
            },
            CancellationToken::new(),
            Arc::new(AtomicBool::new(false)),
        );
        let mut got = Vec::new();
        while let Some(ev) = rx.recv().await {
            if let EngineEvent::Token(t) = ev.unwrap() {
                got.push(t);
            }
        }
        assert_eq!(got, vec![65]);
        assert_eq!(fs::read_to_string(&attempt_file).unwrap().trim(), "2");
        engine.unload().await;
    }

    #[test]
    fn test_maya_nemochonk_launch_args_and_env() {
        let tmp = tempfile::tempdir().unwrap();
        let maya_dir = tmp.path().join("maya-l");
        fs::create_dir_all(&maya_dir).unwrap();
        let maya_exe = maya_dir.join("maya-nemochonk");
        fs::write(&maya_exe, "#!/bin/sh\n").unwrap();
        let model_path = tmp
            .path()
            .join("NemoChonk-Nano-95B-A7B-Abliterated-APEX-Quality-Q4_K_M.gguf");
        fs::write(&model_path, b"GGUF").unwrap();

        let run_cfg = json!({
            "exe": maya_exe.to_string_lossy(),
            "arch": "nemochonk",
            "nemo_k": true,
            "nemo_builtin_mtp": true,
            "backend": "hip",
            "parallel": 4,
            "gpu": [0],
            "ui_low_ram_mode": "mmap",
            "ui_resource_profile": "performance",
            "attention_mode": "subquadratic",
            "vision": {
                "mmproj": "/tmp/nemochonk-mmproj.gguf",
                "gpu": false
            },
            "args": [
                "--model", model_path.to_string_lossy(),
                "--max-context", "65536",
                "--kv", "q8_0",
                "--vram-reserve-mib", "2048",
                "--prompt-cache-spread"
            ]
        });

        let eng_cfg = EngineConfig::from_run_config(&run_cfg).unwrap();
        assert_eq!(eng_cfg.parallel_slots, 4);
        let (launch_args, launch_env) = eng_cfg.resolved_launch(&eng_cfg.args);

        assert!(launch_args.starts_with(&[
            "--model".to_string(),
            model_path.to_string_lossy().into_owned(),
            "--max-context".to_string(),
            "65536".to_string(),
            "--backend".to_string(),
            "hip".to_string(),
            "--gpus".to_string(),
            "0".to_string(),
            "--drafting".to_string(),
            "auto".to_string(),
            "--parallel".to_string(),
            "4".to_string(),
            "--kv".to_string(),
            "q8".to_string(),
        ]));
        assert!(launch_args.contains(&"--mmproj".to_string()));
        assert!(launch_args.contains(&"--vision-cpu".to_string()));
        assert!(launch_args.contains(&"--cpu-threads".to_string()));
        assert!(launch_args.contains(&"--reserve-gb".to_string()));
        assert!(launch_args.contains(&"2".to_string()));
        // Unsupported flags must never leak to maya-nemochonk!
        assert!(!launch_args.iter().any(|a| a.starts_with("--attention")));
        assert!(!launch_args.contains(&"--vram-reserve-mib".to_string()));
        assert!(!launch_args.contains(&"--prompt-cache-spread".to_string()));
        assert_eq!(launch_env.get("HIP_VISIBLE_DEVICES").map(String::as_str), Some("0"));
        assert_eq!(launch_env.get("MAYA_NC_CPU_MMAP").map(String::as_str), Some("1"));
        assert_eq!(
            launch_env.get("MAYA_NC_BATCH_FIT_CONVS").map(String::as_str),
            Some("1")
        );
    }

    #[tokio::test]
    async fn test_multi_session_mux_parallel_streaming_and_per_rid_stop() {
        let tmp = tempfile::tempdir().unwrap();
        let stop1_marker = tmp.path().join("stopped_rid_1");
        let script = tmp.path().join("mock-multi-maya.sh");
        // Python mock engine exercising `READY 65536 stop pause multi=4`, interleaved `T <rid> <tok>`
        // across concurrent requests, and per-request `STOP <rid>` cancellation!
        fs::write(
            &script,
            format!(
                r#"#!/usr/bin/env python3
import sys, threading, time

sys.stdout.write("INFO engine=1.2.48-gamma engine_kind=nemochonk\n")
sys.stdout.write("READY 65536 stop pause multi=4\n")
sys.stdout.flush()

lock = threading.Lock()
stopped = set()

def emit(line):
    with lock:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()

def run_req(rid, slow):
    emit(f"PP {{rid}} 8 8 1.0 8000.0 6")
    for tok in ([65, 66, 67, 68] if slow else [79, 75]):
        if slow:
            for _ in range(20):
                if rid in stopped:
                    emit(f"DONE {{rid}} 1 8 1.0 2.0 cancel 0 0 6 0 0")
                    return
                time.sleep(0.02)
        else:
            time.sleep(0.02)
        if rid in stopped:
            emit(f"DONE {{rid}} 1 8 1.0 2.0 cancel 0 0 6 0 0")
            return
        emit(f"T {{rid}} {{tok}}")
    emit(f"DONE {{rid}} 2 8 1.0 2.0 stop 1 1 6 0 0")

for raw in sys.stdin:
    line = raw.strip()
    if line.startswith("GEN "):
        parts = line.split()
        max_new = int(parts[1])
        rid = None
        for p in parts[2:]:
            if p.startswith("rid="):
                rid = int(p.split("=", 1)[1])
                break
        t = threading.Thread(target=run_req, args=(rid, max_new == 99), daemon=True)
        t.start()
    elif line.startswith("STOP "):
        s_rid = int(line.split()[1])
        stopped.add(s_rid)
        if s_rid == 1:
            open("{0}", "w").close()
    elif line.startswith("QUIT"):
        sys.exit(0)
"#,
                stop1_marker.display()
            ),
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();

        let cfg = EngineConfig {
            exe: script.to_string_lossy().into_owned(),
            ready_timeout: Duration::from_secs(5),
            parallel_slots: 4,
            ..Default::default()
        };
        let engine = StrataEngine::new(cfg);
        engine.ensure_started().await.unwrap();
        assert_eq!(
            engine.snapshot().info.get("multi_slots"),
            Some(&json!(4))
        );

        // Launch slow request 1 (`rid=1`, `max_new=99`) and fast request 2 (`rid=2`, `max_new=16`) concurrently!
        let cancel1 = CancellationToken::new();
        let flag1 = Arc::new(AtomicBool::new(false));
        let mut rx1 = engine.generate_stream(
            GenRequest {
                prompt: vec![1, 2, 3],
                max_new: 99,
                sampling: SamplingParams::new(),
                embeddings_path: None,
                pin_tokens: None,
                turn_at: None,
            },
            cancel1.clone(),
            Arc::clone(&flag1),
        );

        // Wait until request 1 receives its `PP` event so we know `rid=1` is actively running on the engine
        let ev1 = rx1.recv().await.unwrap().unwrap();
        assert!(matches!(ev1, EngineEvent::Reused(6)));

        // Now start request 2 WHILE request 1 is still running — must NOT block behind request 1!
        let mut rx2 = engine.generate_stream(
            GenRequest {
                prompt: vec![1, 2, 4],
                max_new: 16,
                sampling: SamplingParams::new(),
                embeddings_path: None,
                pin_tokens: None,
                turn_at: None,
            },
            CancellationToken::new(),
            Arc::new(AtomicBool::new(false)),
        );

        let mut toks2 = Vec::new();
        while let Some(ev) = tokio::time::timeout(Duration::from_secs(3), rx2.recv())
            .await
            .expect("concurrent request 2 must complete without waiting on request 1")
        {
            if let EngineEvent::Token(t) = ev.unwrap() {
                toks2.push(t);
            }
        }
        assert_eq!(toks2, vec![79, 75]);

        // Cancel request 1 (`STOP 1`) and verify it cleanly drains `DONE 1 ... cancel`
        flag1.store(true, Ordering::Release);
        cancel1.cancel();
        let mut saw_cancel_done = false;
        while let Some(ev) = tokio::time::timeout(Duration::from_secs(3), rx1.recv())
            .await
            .unwrap()
        {
            if let EngineEvent::Done(d) = ev.unwrap() {
                assert_eq!(d.finish, "cancel");
                saw_cancel_done = true;
            }
        }
        assert!(saw_cancel_done);
        assert!(stop1_marker.exists());

        engine.unload().await;
    }

    #[test]
    fn test_strata_poly_launch_args_and_env() {
        let tmp = tempfile::tempdir().unwrap();
        let poly_exe = tmp.path().join("strata-poly");
        fs::write(&poly_exe, "#!/bin/sh\n").unwrap();
        let model_path = tmp.path().join("Muse-Glimmer-30B.gguf");
        fs::write(&model_path, b"GGUF").unwrap();

        let run_cfg = json!({
            "exe": poly_exe.to_string_lossy(),
            "arch": "muse-glimmer",
            "backend": "hip",
            "parallel": 4,
            "batch_groups": "auto",
            "batch_telemetry": true,
            "max_active_decode": "auto",
            "decode_quantum": 16,
            "basinkv": true,
            "basinkv_cap": 16384,
            "prefill_cache_bias": 2.5,
            "prefill_prefetch": true,
            "pool_uncached": true,
            "conversation_cache_disk_mib": 4096,
            "args": [
                "--model", model_path.to_string_lossy(),
                "--max-context", "32768",
                "--conversation-cache-mib", "512",
                "--prompt-cache-spread"
            ]
        });

        let eng_cfg = EngineConfig::from_run_config(&run_cfg).unwrap();
        let (launch_args, launch_env) = eng_cfg.resolved_launch(&eng_cfg.args);

        assert!(!launch_args.contains(&"--prompt-cache-spread".to_string()));
        assert!(launch_args.windows(2).any(|w| w == ["--conversation-cache-min-tokens", "1024"]));
        assert!(launch_args.windows(2).any(|w| w == ["--batch", "4"]));
        assert!(launch_args.windows(2).any(|w| w == ["--batch-groups", "auto"]));
        assert!(launch_args.contains(&"--basinkv".to_string()));
        assert!(launch_args.windows(2).any(|w| w == ["--basinkv-cap", "16384"]));
        assert!(launch_args.windows(2).any(|w| w == ["--prefill-cache-bias", "2.5"]));
        assert!(launch_args.contains(&"--prefill-prefetch".to_string()));
        assert!(launch_args.contains(&"--pool-uncached".to_string()));
        assert_eq!(launch_env.get("STRATA_BATCH_TELEMETRY").map(String::as_str), Some("1"));
        assert_eq!(launch_env.get("STRATA_MAX_ACTIVE_DECODE").map(String::as_str), Some("auto"));
        assert_eq!(launch_env.get("STRATA_DECODE_QUANTUM").map(String::as_str), Some("16"));
        assert_eq!(launch_env.get("STRATA_POLY_CONV_DISK_MIB").map(String::as_str), Some("4096"));
    }

    #[test]
    fn test_maya_l_default_single_slot_and_explicit_parallel_slots() {
        assert_eq!(
            compute_auto_maya_parallel_slots(24_576, 122_880, 131_072, 0),
            2
        );
        assert_eq!(
            compute_auto_maya_parallel_slots(49_152, 122_880, 65_536, 0),
            4
        );

        let tmp = tempfile::tempdir().unwrap();
        let maya_dir = tmp.path().join("maya-l");
        fs::create_dir_all(&maya_dir).unwrap();
        let maya_exe = maya_dir.join("maya-nemochonk");
        fs::write(&maya_exe, "#!/bin/sh\n").unwrap();
        let model_path = tmp.path().join("NemoChonk-Nano-95B-A7B.gguf");
        fs::write(&model_path, b"GGUF").unwrap();

        // 1. Default launch (no explicit `parallel`) must stay on `--parallel 1` (preserving GENI vision,
        //    SAVE/RESTORE, and full VRAM MoE `expert_slots`) with `MAYA_NC_SLOT_KEEP=1` RAM slot parking.
        let default_cfg = json!({
            "exe": maya_exe.to_string_lossy(),
            "arch": "nemochonk",
            "backend": "hip",
            "args": [
                "--model", model_path.to_string_lossy(),
                "--max-context", "131072"
            ]
        });
        let def_eng = EngineConfig::from_run_config(&default_cfg).unwrap();
        let (def_args, def_env) = def_eng.resolved_launch(&def_eng.args);
        assert!(
            !def_args.iter().any(|a| a == "--parallel"),
            "default Maya-L launch must not auto-inject --parallel > 1"
        );
        assert!(def_args.windows(2).any(|w| w == ["--kv", "q8"]));
        assert!(!def_env.contains_key("MAYA_NC_LOOKUP_JSON"));
        assert_eq!(
            def_env.get("MAYA_NC_SLOT_KEEP").map(String::as_str),
            Some("1")
        );

        // 2. Explicit `parallel: 2` must enable `--parallel 2` and batched MTP / prefix-share env vars,
        //    and NEVER send `[INST]` prompt offsets as `starts=` forced opening token IDs!
        let run_cfg = json!({
            "exe": maya_exe.to_string_lossy(),
            "arch": "nemochonk",
            "backend": "hip",
            "parallel": 2,
            "args": [
                "--model", model_path.to_string_lossy(),
                "--max-context", "131072"
            ]
        });

        let eng_cfg = EngineConfig::from_run_config(&run_cfg).unwrap();
        let (launch_args, launch_env) = eng_cfg.resolved_launch(&eng_cfg.args);

        assert!(launch_args.windows(2).any(|w| w == ["--parallel", "2"]));
        assert!(launch_args.windows(2).any(|w| w == ["--kv", "q8"]));
        assert_eq!(
            launch_env.get("MAYA_NC_BATCH_DRAFT").map(String::as_str),
            Some("mtp")
        );
        assert_eq!(
            launch_env.get("MAYA_NC_PREFIX_SHARE").map(String::as_str),
            Some("1")
        );
        assert_eq!(
            launch_env.get("MAYA_NC_BATCH_FIT_CONVS").map(String::as_str),
            Some("1")
        );
    }
}
