//! Read-only component inventory for `strata-*.json` run configs (`doctor.py::inspect`)
//! and local installed-model discovery (`models.py::list_installed` + `custom_models.py`).

use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use regex::Regex;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

use crate::catalog::{is_dflash2_supported_model, normalize_drafting_mode};

const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
const MAX_CONFIGS: usize = 128;

fn display_family_for(base_family: &str) -> Option<&'static str> {
    Some(match base_family {
        "qwen" | "swift" | "coder" | "unsloth" | "gyro" => "Qwen3.8-Flash-Next",
        "qwen36" => "Qwen3.6-35B-A3B",
        "ornith" => "Ornith-1.5-35B-A3B",
        "hy4-flash" => "HY-4 Flash",
        "inkling-2-mini" | "inkling-poly" => "Inkling-2-Mini",
        "ling-3.2-air" => "Ling-3.2-Air",
        "qwen4-35b-a3b" | "qwen4-gsq" | "thinkingcap-qwen4" => "Qwen4-35B-A3B",
        "muse-glimmer" => "Muse Glimmer 1.5",
        "nemochonk" | "nemochonk-uncensored" | "nemochonk-maya" => "NemoChonk Nano 95B A7B",
        "gemma4" => "Gemma 4",
        "glm" => "GLM 5.3 Flash",
        _ => return None,
    })
}

fn clean_label(raw: Option<&str>, fallback: &str) -> String {
    let s = raw.unwrap_or("");
    let cleaned: String = s
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    let truncated: String = collapsed.chars().take(255).collect();
    let trimmed = truncated.trim();
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.to_string()
    }
}

fn short_printable(raw: Option<&str>) -> Option<String> {
    let s = raw?;
    let out: String = s
        .chars()
        .map(|c| {
            if !c.is_control() && c != '\x7f' {
                c
            } else {
                ' '
            }
        })
        .take(120)
        .collect();
    Some(out)
}

fn expand_tilde(raw: &str) -> PathBuf {
    if raw == "~" {
        return strata_core::paths::home_dir();
    }
    if let Some(rest) = raw.strip_prefix("~/") {
        return strata_core::paths::home_dir().join(rest);
    }
    PathBuf::from(raw)
}

fn active_component_folder(root: &Path) -> Option<PathBuf> {
    let active_json = root.join("active.json");
    let raw = fs::read_to_string(active_json).ok()?;
    let val: Value = serde_json::from_str(raw.trim_start_matches('\u{feff}')).ok()?;
    for key in ["version", "active", "current", "primary", "folder"] {
        if let Some(s) = val.get(key).and_then(|v| v.as_str()) {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                let cand = root.join(trimmed);
                if cand.is_dir() {
                    return Some(cand);
                }
            }
        }
    }
    None
}

fn newest_component_folders(root: &Path, prefer_backend: Option<&str>) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(root) else {
        return Vec::new();
    };
    let backend = prefer_backend.unwrap_or("").trim().to_lowercase();
    let mut dirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && !p
                    .file_name()
                    .map(|n| n.to_string_lossy().starts_with('.'))
                    .unwrap_or(true)
        })
        .collect();
    dirs.sort_by(|a, b| {
        let an = a
            .file_name()
            .map(|s| s.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        let bn = b
            .file_name()
            .map(|s| s.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        let a_match = !backend.is_empty() && an.contains(&backend);
        let b_match = !backend.is_empty() && bn.contains(&backend);
        b_match.cmp(&a_match).then_with(|| bn.cmp(&an))
    });
    dirs
}

pub fn resolve_component_reference(raw: &str, cfg: &Value) -> Option<PathBuf> {
    let comp_name = raw.strip_prefix("component:")?;
    let comp_base = strata_core::paths::components_dir();
    let prefer_backend = cfg.get("backend").and_then(|v| v.as_str());

    let engine_root = if comp_name.is_empty() || comp_name == "strata-engine" {
        comp_base.join("engine")
    } else if let Some(shape) = comp_name.strip_prefix("strata-engine-") {
        comp_base.join("shapes").join(shape).join("engine")
    } else {
        return None;
    };

    let exe_name = if cfg!(windows) { "strata.exe" } else { "strata" };
    if let Some(active) = active_component_folder(&engine_root) {
        let cand = active.join(exe_name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    for folder in newest_component_folders(&engine_root, prefer_backend) {
        let cand = folder.join(exe_name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    // Fallback to packaged Gamma engines directory if present.
    let pkg = strata_core::paths::package_root();
    let bundled = pkg.join("engines/qwen4-dflash2").join(exe_name);
    if bundled.is_file() {
        return Some(bundled);
    }
    None
}

fn rebase_component_path(
    raw: &str,
    cfg: &Value,
    active_engine_dir: Option<&Path>,
) -> Option<PathBuf> {
    let patterns = [
        Regex::new(r"(?i)^(?P<root>.+?[/\\]components[/\\]shapes[/\\][^/\\]+[/\\]engine)[/\\](?P<ver>[^/\\]+)(?:[/\\](?P<rest>.*))?$").unwrap(),
        Regex::new(r"(?i)^(?P<root>.+?[/\\]components[/\\]engine)[/\\](?P<ver>[^/\\]+)(?:[/\\](?P<rest>.*))?$").unwrap(),
        Regex::new(r"(?i)^(?P<root>.+?[/\\]components[/\\]control)[/\\](?P<ver>[^/\\]+)(?:[/\\](?P<rest>.*))?$").unwrap(),
    ];
    for (idx, pat) in patterns.iter().enumerate() {
        let Some(caps) = pat.captures(raw) else {
            continue;
        };
        let root = PathBuf::from(&caps["root"]);
        let rest = caps
            .name("rest")
            .map(|m| m.as_str().trim_start_matches(['/', '\\']))
            .unwrap_or("");
        let mut candidates = Vec::new();
        if idx == 0 || idx == 1 {
            if let Some(dir) = active_engine_dir {
                if dir.is_dir() {
                    candidates.push(dir.to_path_buf());
                }
            }
            if let Some(active) = active_component_folder(&root) {
                candidates.push(active);
            }
            candidates.extend(newest_component_folders(
                &root,
                cfg.get("backend").and_then(|v| v.as_str()),
            ));
        } else {
            if let Some(active) = active_component_folder(&root) {
                candidates.push(active);
            }
            candidates.extend(newest_component_folders(&root, None));
            if let Ok(ctl) = env::var("STRATA_CONTROL_DIR") {
                let p = PathBuf::from(ctl);
                if p.is_dir() {
                    candidates.push(p);
                }
            }
        }
        let mut seen = HashSet::new();
        for base in candidates {
            if !seen.insert(base.clone()) {
                continue;
            }
            let target = if rest.is_empty() {
                base
            } else {
                base.join(rest)
            };
            if target.exists() {
                return Some(target);
            }
        }
    }
    None
}

pub fn resolve_config_location(
    raw: &str,
    cfg: &Value,
    config_path: &Path,
    active_engine_dir: Option<&Path>,
) -> PathBuf {
    if raw.starts_with("component:") {
        if let Some(p) = resolve_component_reference(raw, cfg) {
            return p;
        }
        return strata_core::paths::components_dir()
            .join("engine")
            .join("(no engine for this PC)");
    }
    let val = expand_tilde(raw);
    if val.is_absolute() {
        if !val.exists() {
            if let Some(rebased) = rebase_component_path(raw, cfg, active_engine_dir) {
                return rebased;
            }
        }
        return val;
    }
    let base = if let Some(cwd) = cfg.get("cwd").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
        let cwd_path = PathBuf::from(cwd);
        if !cwd_path.exists() {
            rebase_component_path(cwd, cfg, active_engine_dir).unwrap_or(cwd_path)
        } else {
            cwd_path
        }
    } else {
        config_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."))
    };
    let joined = base.join(&val);
    if !joined.exists() {
        if let Some(rebased) =
            rebase_component_path(&joined.to_string_lossy(), cfg, active_engine_dir)
        {
            return rebased;
        }
    }
    joined
}

fn drafter_needs_mtp(cfg: &Value) -> bool {
    if cfg.get("mtp") == Some(&Value::Bool(false)) {
        return false;
    }
    let mode = normalize_drafting_mode(cfg.get("drafting").and_then(|v| v.as_str()));
    if mode == "off" || mode == "dflash2" {
        return false;
    }
    if mode == "auto" {
        let backend = cfg
            .get("backend")
            .and_then(|v| v.as_str())
            .unwrap_or("hip");
        let model_name = cfg.get("model_name").and_then(|v| v.as_str());
        if matches!(backend, "cuda" | "hip" | "metal" | "sycl")
            && is_dflash2_supported_model(model_name, None, false)
        {
            return false;
        }
    }
    true
}

fn check_item(name: &str, path: &Path, kind: &str, required: bool) -> Value {
    let valid = match kind {
        "file" => path
            .metadata()
            .map(|m| m.is_file() && m.len() > 0)
            .unwrap_or(false),
        "directory_or_file" => path
            .metadata()
            .map(|m| m.is_dir() || (m.is_file() && m.len() > 0))
            .unwrap_or(false),
        _ => path.is_dir(),
    };
    let reported_kind = if kind == "directory_or_file" {
        "directory"
    } else {
        kind
    };
    let status = if valid {
        "ok"
    } else if required {
        "missing"
    } else {
        "optional_missing"
    };
    json!({
        "name": name,
        "status": status,
        "path": path.to_string_lossy(),
        "kind": reported_kind,
        "required": required,
    })
}

pub fn read_run_config(path: &Path) -> Result<(Vec<u8>, Value)> {
    let meta = fs::symlink_metadata(path)
        .with_context(|| format!("cannot read run config: {}", path.display()))?;
    if meta.file_type().is_symlink() {
        bail!("run config must not be a symlink");
    }
    if !meta.is_file() || meta.len() > MAX_CONFIG_BYTES {
        bail!("run config must be a regular file under 1 MiB");
    }
    let raw = fs::read(path)?;
    if raw.len() as u64 > MAX_CONFIG_BYTES {
        bail!("run config exceeds 1 MiB");
    }
    let text = std::str::from_utf8(&raw)
        .context("run config is not valid UTF-8")?
        .trim_start_matches('\u{feff}');
    let cfg: Value = serde_json::from_str(text).context("run config is invalid JSON")?;
    let Some(obj) = cfg.as_object() else {
        bail!("run config must be a JSON object");
    };
    for key in ["exe", "tokenizer"] {
        if obj
            .get(key)
            .and_then(|v| v.as_str())
            .map(|s| s.is_empty())
            .unwrap_or(true)
        {
            bail!("run config needs a nonempty {key} path");
        }
    }
    let Some(args) = obj.get("args").and_then(|v| v.as_array()) else {
        bail!("run config needs an args array of strings");
    };
    if !args.iter().all(|a| a.is_string()) {
        bail!("run config needs an args array of strings");
    }
    Ok((raw, cfg))
}

fn find_tool_in_path(name: &str) -> Option<String> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let cand = dir.join(name);
        if cand.is_file() {
            return Some(cand.to_string_lossy().to_string());
        }
    }
    None
}

/// Full port of `packaging/linux/control/strata_control/doctor.py::inspect(config_path, profile_id, live)`.
pub fn inspect(
    config_path: Option<&Path>,
    profile_id: Option<&str>,
    live: bool,
) -> Result<Value> {
    let mut components: Vec<Value> = Vec::new();
    let mut issues: Vec<Value> = Vec::new();

    let Some(config_path) = config_path else {
        issues.push(json!({
            "code": "PROFILE_NOT_SELECTED",
            "severity": "info",
            "message": "select a run config or saved profile for model-specific checks",
        }));
        components.push(json!({
            "name": "terminal_cli",
            "status": "ok",
            "kind": "native_binary",
            "required": true,
        }));
        if live {
            issues.push(json!({
                "code": "PROFILE_NOT_SELECTED_FOR_LIVE_PROBE",
                "severity": "error",
                "message": "select a profile to compare its chosen devices with the host",
            }));
        }
        return Ok(json!({
            "schema_version": 1,
            "profile": profile_id,
            "source_config": Value::Null,
            "components": components,
            "issues": issues,
            "backend": Value::Null,
            "devices_selected": Value::Null,
            "live_gpu_probe": Value::Null,
            "ok": !live,
        }));
    };

    let (_, cfg) = read_run_config(config_path)?;
    let backend = cfg
        .get("backend")
        .and_then(|v| v.as_str())
        .unwrap_or("cuda_or_cpu_unverified")
        .to_string();
    let devices_selected = cfg.get("gpu").cloned().unwrap_or(Value::Null);

    let exe_raw = cfg.get("exe").and_then(|v| v.as_str()).unwrap_or("");
    let mut exe = resolve_config_location(exe_raw, &cfg, config_path, None);
    if !exe.is_file() {
        let base_name = exe
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if !base_name.is_empty() {
            let mut candidates: Vec<PathBuf> = Vec::new();
            for var in ["STRATA_POLY_ENGINE", "STRATA_ENGINE_BIN"] {
                if let Ok(raw) = env::var(var) {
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
            if let Ok(cur_exe) = env::current_exe() {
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
                exe = found;
            } else if let Some(in_path) = find_tool_in_path(&base_name) {
                exe = PathBuf::from(in_path);
            }
        }
    }
    let active_engine_dir = if exe.is_file() { exe.parent() } else { None };

    let mut engine_item = check_item("engine", &exe, "file", true);
    if engine_item.get("status").and_then(|v| v.as_str()) == Some("ok") {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Ok(meta) = exe.metadata() {
                if (meta.permissions().mode() & 0o111) == 0 {
                    if let Some(obj) = engine_item.as_object_mut() {
                        obj.insert("status".to_string(), json!("invalid"));
                        obj.insert(
                            "reason".to_string(),
                            json!("engine file is not executable"),
                        );
                    }
                }
            }
        }
    }
    if let Some(parent) = exe.parent() {
        let build_json = parent.join("BUILD.json");
        if build_json.is_file() {
            match fs::read_to_string(&build_json)
                .ok()
                .and_then(|s| serde_json::from_str::<Value>(&s).ok())
            {
                Some(Value::Object(b)) => {
                    if let Some(ver) = b.get("version") {
                        engine_item["version"] = ver.clone();
                    }
                }
                _ => {
                    engine_item["build_metadata"] = json!("invalid");
                }
            }
        } else {
            engine_item["build_metadata"] = json!("unavailable");
        }
    }
    components.push(engine_item);

    let tok_raw = cfg.get("tokenizer").and_then(|v| v.as_str()).unwrap_or("");
    let tokenizer = resolve_config_location(tok_raw, &cfg, config_path, active_engine_dir);
    components.push(check_item(
        "tokenizer/vocab.json",
        &tokenizer.join("vocab.json"),
        "file",
        true,
    ));
    // Gemma 4 raw tokenizers write merges.json instead of merges.txt; support merges.json when present!
    let merges_file = if !tokenizer.join("merges.txt").is_file()
        && tokenizer.join("merges.json").is_file()
    {
        tokenizer.join("merges.json")
    } else {
        tokenizer.join("merges.txt")
    };
    components.push(check_item("tokenizer/merges.txt", &merges_file, "file", true));
    components.push(check_item(
        "tokenizer/token_type.json",
        &tokenizer.join("token_type.json"),
        "file",
        true,
    ));

    let args: Vec<String> = cfg
        .get("args")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();

    let exe_name_low = exe
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let poly = matches!(
        exe_name_low.as_str(),
        "strata-poly" | "strata-poly.exe" | "maya-nemochonk" | "maya-nemochonk.exe"
    );
    let has_ple_gguf = args.iter().any(|a| a == "--ple-gguf");
    let split_first_re = Regex::new(r"(?i)^(.+)-00001-of-([0-9]{5})\.gguf$").unwrap();

    for (index, arg) in args.iter().enumerate() {
        if arg == "--model" && index + 1 < args.len() {
            let first =
                resolve_config_location(&args[index + 1], &cfg, config_path, active_engine_dir);
            components.push(check_item("model", &first, "file", true));
            let first_fname = first
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_default();
            if let Some(caps) = split_first_re.captures(&first_fname) {
                let count: usize = caps[2].parse().unwrap_or(0);
                if !has_ple_gguf && (2..=1024).contains(&count) {
                    let prefix = &caps[1];
                    let count_str = &caps[2];
                    for n in 2..=count {
                        let shard =
                            first.with_file_name(format!("{prefix}-{n:05}-of-{count_str}.gguf"));
                        components.push(check_item(
                            &format!("model/{n}"),
                            &shard,
                            "file",
                            true,
                        ));
                    }
                }
            }
            continue;
        }

        let flag_kind = match arg.as_str() {
            "--pack" => Some("directory"),
            "--native" => Some("file"),
            "--ple-gguf" => Some("file"),
            "--expert-profile" => Some("file"),
            "--mtp" => Some("directory_or_file"),
            "--control-vector-scaled" => Some("file_with_scale"),
            "--loop-adapter" => Some("file"),
            _ => None,
        };
        let Some(mut kind) = flag_kind else {
            continue;
        };

        if index + 1 >= args.len() {
            components.push(json!({
                "name": arg,
                "status": "invalid",
                "kind": if kind == "directory_or_file" { "directory" } else { kind },
                "required": true,
                "reason": "missing argument value",
            }));
            continue;
        }

        let mut raw_val = args[index + 1].as_str();
        if arg == "--mtp"
            && (raw_val.chars().all(|c| c.is_ascii_digit()) || raw_val.starts_with("--"))
        {
            continue;
        }
        if kind == "file_with_scale" {
            if let Some((cand, scale_str)) = raw_val.rsplit_once(':') {
                if !cand.is_empty() && scale_str.parse::<f64>().is_ok() {
                    raw_val = cand;
                }
            }
            kind = "file";
        }

        let optional =
            (poly && arg == "--expert-profile") || (arg == "--mtp" && !drafter_needs_mtp(&cfg));
        let loc = resolve_config_location(raw_val, &cfg, config_path, active_engine_dir);
        components.push(check_item(
            arg.trim_start_matches('-'),
            &loc,
            kind,
            !optional,
        ));
    }

    if let Some(vision_obj) = cfg.get("vision").and_then(|v| v.as_object()) {
        // Always check `mmproj`. Also check `exe` and `model` whenever present in `vision` (or when `vision` is empty).
        for key in ["exe", "mmproj", "model"] {
            if key != "mmproj" && !vision_obj.contains_key(key) {
                continue;
            }
            match vision_obj.get(key).and_then(|v| v.as_str()) {
                Some(raw) if !raw.is_empty() => {
                    let loc = resolve_config_location(raw, &cfg, config_path, active_engine_dir);
                    components.push(check_item(&format!("vision/{key}"), &loc, "file", true));
                }
                _ => {
                    components.push(json!({
                        "name": format!("vision/{key}"),
                        "status": "invalid",
                        "kind": "file",
                        "required": true,
                        "reason": "missing path",
                    }));
                }
            }
        }
    } else {
        let arch_low = cfg
            .get("arch")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_lowercase();
        if matches!(arch_low.as_str(), "hy4flash" | "inkling2_loop") {
            if let Some(vi) = args.iter().position(|a| a == "--vision") {
                if let Some(v_arg) = args.get(vi + 1) {
                    if !v_arg.is_empty() && !v_arg.starts_with("--") {
                        let loc =
                            resolve_config_location(v_arg, &cfg, config_path, active_engine_dir);
                        components.push(check_item("vision/mmproj", &loc, "file", true));
                    }
                }
            }
        }
    }

    let driver_tool = if backend == "hip" {
        "rocminfo"
    } else {
        "nvidia-smi"
    };
    components.push(json!({
        "name": "gpu_driver_probe",
        "status": "unverified",
        "kind": "external_tool",
        "required": false,
        "tool": find_tool_in_path(driver_tool),
        "reason": "device/driver compatibility needs a live probe on the target host",
    }));

    for item in &components {
        let st = item.get("status").and_then(|v| v.as_str()).unwrap_or("");
        let req = item
            .get("required")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if req && matches!(st, "missing" | "invalid") {
            let code = format!("COMPONENT_{}", st.to_uppercase());
            let msg = item
                .get("reason")
                .and_then(|v| v.as_str())
                .unwrap_or("required component unavailable");
            issues.push(json!({
                "code": code,
                "severity": "error",
                "component": item.get("name").cloned().unwrap_or(Value::Null),
                "message": msg,
            }));
        }
    }

    let ok = !issues
        .iter()
        .any(|iss| iss.get("severity").and_then(|v| v.as_str()) == Some("error"));

    Ok(json!({
        "schema_version": 1,
        "profile": profile_id,
        "source_config": config_path.to_string_lossy(),
        "components": components,
        "issues": issues,
        "backend": backend,
        "devices_selected": devices_selected,
        "live_gpu_probe": Value::Null,
        "ok": ok,
        "integrity": "unverified_no_manifest_hashes",
    }))
}

fn parse_model_id(path: &Path) -> Option<String> {
    let fname = path.file_name()?.to_str()?;
    if !fname.starts_with("strata-")
        || !fname.ends_with(".json")
        || fname.ends_with(".shared-settings.json")
    {
        return None;
    }
    let id = &fname["strata-".len()..fname.len() - ".json".len()];
    if id.is_empty() || id.len() > 255 || id.starts_with('.') || id.contains("..") {
        return None;
    }
    let valid = id
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '_' | '-' | '.'));
    if valid && (id.as_bytes()[0].is_ascii_lowercase() || id.as_bytes()[0].is_ascii_digit()) {
        Some(id.to_string())
    } else {
        None
    }
}

fn missing_parts(report: &Value) -> Vec<Value> {
    let mut out = Vec::new();
    let Some(comps) = report.get("components").and_then(|v| v.as_array()) else {
        return out;
    };
    for item in comps {
        let req = item
            .get("required")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let st = item.get("status").and_then(|v| v.as_str()).unwrap_or("");
        if req && matches!(st, "missing" | "invalid") {
            let part = short_printable(item.get("name").and_then(|v| v.as_str()));
            let file = item
                .get("path")
                .and_then(|v| v.as_str())
                .and_then(|p| Path::new(p.trim_end_matches(['/', '\\'])).file_name())
                .and_then(|n| short_printable(Some(&n.to_string_lossy())));
            out.push(json!({
                "part": part,
                "file": file,
                "status": st,
            }));
            if out.len() >= 12 {
                break;
            }
        }
    }
    out
}

fn summarize_config(model_id: &str, path: &Path, raw: &[u8], cfg: &Value, report: &Value) -> Value {
    let args: Vec<&str> = cfg
        .get("args")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_str()).collect())
        .unwrap_or_default();
    let context_tokens = args
        .iter()
        .position(|&a| a == "--max-context")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&v| (1..=16_777_216).contains(&v));

    let backend = short_printable(cfg.get("backend").and_then(|v| v.as_str()));
    let name =
        short_printable(cfg.get("model_name").and_then(|v| v.as_str())).unwrap_or_else(|| model_id.to_string());
    let mut hasher = Sha256::new();
    hasher.update(raw);
    let sha = hex::encode(hasher.finalize());

    let ok = report.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
    let issue_codes: Vec<Value> = report
        .get("issues")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .take(32)
                .filter_map(|i| i.get("code").cloned())
                .collect()
        })
        .unwrap_or_default();

    let mut summary = Map::new();
    summary.insert("id".to_string(), json!(model_id));
    summary.insert("name".to_string(), json!(name));
    summary.insert("source_config".to_string(), json!(path.to_string_lossy()));
    summary.insert("source_sha256".to_string(), json!(sha));
    summary.insert("backend".to_string(), json!(backend));
    summary.insert("context_tokens".to_string(), json!(context_tokens));
    summary.insert(
        "component_status".to_string(),
        json!(if ok { "present" } else { "missing_or_invalid" }),
    );
    summary.insert("issue_codes".to_string(), Value::Array(issue_codes));
    summary.insert("missing".to_string(), Value::Array(missing_parts(report)));
    summary.insert("execution_compatibility".to_string(), json!("unverified"));

    // Custom model fields (`custom_models.py::summary_fields`)
    if cfg.get("custom").and_then(|v| v.as_bool()) == Some(true) {
        if let Some(base_fam) = cfg.get("base_family").and_then(|v| v.as_str()) {
            let disp = clean_label(
                cfg.get("display_name").and_then(|v| v.as_str()),
                "Custom build",
            );
            let base_mod = cfg
                .get("base_model")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty());
            let cbytes = cfg.get("custom_bytes").and_then(|v| v.as_u64());
            summary.insert("custom".to_string(), json!(true));
            summary.insert("display_name".to_string(), json!(disp));
            summary.insert("base_family".to_string(), json!(base_fam));
            summary.insert("base_model".to_string(), json!(base_mod));
            summary.insert("custom_bytes".to_string(), json!(cbytes));
            summary.insert(
                "display_family".to_string(),
                json!(display_family_for(base_fam)),
            );
            summary.insert("badge".to_string(), json!("Custom"));
        }
    }

    Value::Object(summary)
}

/// Full port of `models.py::list_installed(override)` (`models list --installed`).
pub fn installed_models(install_dir_override: Option<&Path>) -> Result<Value> {
    let (directory, source) = if let Some(ov) = install_dir_override {
        if !ov.is_absolute() || !ov.is_dir() {
            bail!("install directory must be an existing absolute directory");
        }
        (ov.canonicalize()?, "explicit")
    } else if let Ok(env_dir) = env::var("STRATA_INSTALL_DIR") {
        let p = PathBuf::from(env_dir);
        if p.is_dir() {
            (p.canonicalize()?, "explicit")
        } else {
            (p, "explicit")
        }
    } else {
        (strata_core::paths::install_dir(), "default")
    };

    let mut entries: Vec<(String, PathBuf)> = Vec::new();
    if directory.is_dir() {
        for entry in fs::read_dir(&directory)? {
            let entry = entry?;
            let path = entry.path();
            if let Some(id) = parse_model_id(&path) {
                entries.push((id, path));
            }
        }
    }
    if entries.len() > MAX_CONFIGS {
        bail!("more than 128 model configs need inspection");
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut models = Vec::with_capacity(entries.len());
    for (model_id, path) in entries {
        let mut item = match read_run_config(&path)
            .and_then(|(raw, cfg)| inspect(Some(&path), None, false).map(|rep| (raw, cfg, rep)))
        {
            Ok((raw, cfg, report)) => summarize_config(&model_id, &path, &raw, &cfg, &report),
            Err(err) => json!({
                "id": model_id,
                "source_config": path.to_string_lossy(),
                "component_status": "invalid",
                "error": err.to_string(),
                "execution_compatibility": "unverified",
            }),
        };
        if let Some(obj) = item.as_object_mut() {
            obj.insert("install_dir".to_string(), json!(directory.to_string_lossy()));
            obj.insert("install_dir_source".to_string(), json!(source));
        }
        models.push(item);
    }

    let count = models.len();
    let dir_str = directory.to_string_lossy().to_string();
    Ok(json!({
        "scope": "local_run_configs",
        "install_dir": dir_str,
        "install_dir_source": source,
        "install_dirs": [dir_str],
        "models": models,
        "model_count": count,
        "discovery_limit": MAX_CONFIGS,
    }))
}
