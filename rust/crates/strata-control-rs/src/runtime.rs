//! Managed serving profiles (`profile list|create|use-config|set`), Linux `/proc` + AMD KFD
//! queue release barrier (`release_memory.py`), and background server supervisor
//! (`runtime start|stop|status|cleanup`).

use std::fs::{self, OpenOptions};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use regex::Regex;
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use strata_core::paths::{atomic_write_private, profiles_dir, runtime_dir, FileLock};
use uuid::Uuid;

use crate::doctor::read_run_config;

pub const MAX_START_WAIT_SECS: f64 = 1800.0;

pub fn validate_profile_name(name: &str) -> Result<String> {
    let re = Regex::new(r"^[a-z][a-z0-9_-]{0,63}$").unwrap();
    if !re.is_match(name) {
        bail!("profile name must start with a lowercase letter and use only a-z, 0-9, _ or -");
    }
    Ok(name.to_string())
}

fn profile_bytes_and_revision(profile: &Value) -> Result<(Vec<u8>, String)> {
    let mut bytes = serde_json::to_vec_pretty(profile)?;
    bytes.push(b'\n');
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    let rev = hex::encode(hasher.finalize())[..16].to_string();
    Ok((bytes, rev))
}

pub fn validate_overrides(overrides: &Map<String, Value>) -> Result<()> {
    let allowed = [
        "host",
        "port",
        "parallel",
        "batch_groups",
        "max_queue",
        "queue_timeout",
        "offline",
        "batch_telemetry",
    ];
    for (k, v) in overrides {
        if !allowed.contains(&k.as_str()) {
            bail!("overrides must contain only supported serving settings (unexpected {k})");
        }
        match k.as_str() {
            "host" => {
                let Some(s) = v.as_str() else {
                    bail!("host must be a nonempty address without whitespace");
                };
                if s.is_empty() || s.chars().any(char::is_whitespace) {
                    bail!("host must be a nonempty address without whitespace");
                }
            }
            "port" => {
                let Some(p) = v.as_u64() else {
                    bail!("port must be in 0..65535");
                };
                if p > 65535 {
                    bail!("port must be in 0..65535");
                }
            }
            "parallel" => {
                let Some(p) = v.as_u64() else {
                    bail!("parallel must be in 1..1024");
                };
                if !(1..=1024).contains(&p) {
                    bail!("parallel must be in 1..1024");
                }
            }
            "max_queue" => {
                let Some(q) = v.as_u64() else {
                    bail!("max_queue must be in 0..4096");
                };
                if q > 4096 {
                    bail!("max_queue must be in 0..4096");
                }
            }
            "queue_timeout" => {
                let Some(t) = v.as_f64() else {
                    bail!("queue_timeout must be finite seconds in 0.1..600");
                };
                if !t.is_finite() || !(0.1..=600.0).contains(&t) {
                    bail!("queue_timeout must be finite seconds in 0.1..600");
                }
            }
            "batch_groups" => {
                if v.as_str() != Some("auto") {
                    let Some(n) = v.as_u64() else {
                        bail!("batch_groups must be auto or in 1..1024");
                    };
                    if !(1..=1024).contains(&n) {
                        bail!("batch_groups must be auto or in 1..1024");
                    }
                }
            }
            "offline" | "batch_telemetry" => {
                if !v.is_boolean() {
                    bail!("{k} must be true or false");
                }
            }
            _ => {}
        }
    }
    Ok(())
}

pub fn load_profile(name: &str) -> Result<(Value, String)> {
    validate_profile_name(name)?;
    let dir = profiles_dir()?;
    let path = dir.join(format!("{name}.json"));
    let meta = fs::symlink_metadata(&path)
        .with_context(|| format!("profile {name:?} is not saved; use strata profile create"))?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        bail!("profile must be a regular file");
    }
    let raw = fs::read(&path)?;
    if raw.len() > 1024 * 1024 {
        bail!("profile is larger than 1 MiB");
    }
    let mut hasher = Sha256::new();
    hasher.update(&raw);
    let rev = hex::encode(hasher.finalize())[..16].to_string();

    let text = std::str::from_utf8(&raw)?.trim_start_matches('\u{feff}');
    let val: Value = serde_json::from_str(text)?;
    let Some(obj) = val.as_object() else {
        bail!("profile must be a JSON object");
    };
    if obj.get("schema_version").and_then(|v| v.as_u64()) != Some(1) {
        bail!("unsupported profile schema version");
    }
    if obj.get("id").and_then(|v| v.as_str()) != Some(name) {
        bail!("profile ID does not match its filename");
    }
    let Some(src) = obj.get("source_config").and_then(|v| v.as_str()) else {
        bail!("source_config must be an absolute path");
    };
    if !Path::new(src).is_absolute() {
        bail!("source_config must be an absolute path");
    }
    let Some(ov) = obj.get("overrides").and_then(|v| v.as_object()) else {
        bail!("profile needs an overrides object");
    };
    validate_overrides(ov)?;
    Ok((val, rev))
}

pub fn list_profiles() -> Result<Vec<Value>> {
    let dir = profiles_dir()?;
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let id_re = Regex::new(r"^[a-z][a-z0-9_-]{0,63}$").unwrap();
    let mut names: Vec<String> = Vec::new();
    for entry in fs::read_dir(&dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        if id_re.is_match(stem) {
            names.push(stem.to_string());
        }
    }
    names.sort();
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        match load_profile(&name) {
            Ok((prof, rev)) => {
                out.push(json!({
                    "id": name,
                    "revision": rev,
                    "source_config": prof.get("source_config").cloned().unwrap_or(Value::Null),
                }));
            }
            Err(err) => {
                out.push(json!({
                    "id": name,
                    "error": err.to_string(),
                }));
            }
        }
    }
    Ok(out)
}

pub fn create_profile(name: &str, source_config: &Path) -> Result<(Value, String)> {
    validate_profile_name(name)?;
    let canonical = strata_core::paths::canonicalize_plain(source_config)
        .with_context(|| format!("run config is unavailable ({})", source_config.display()))?;
    read_run_config(&canonical)?;

    let dir = profiles_dir()?;
    let _lock = FileLock::acquire_exclusive(&dir.join(format!(".{name}.lock")))?;
    let target = dir.join(format!("{name}.json"));
    if target.exists() || fs::symlink_metadata(&target).is_ok() {
        bail!("profile {name:?} already exists");
    }

    let profile = json!({
        "schema_version": 1,
        "id": name,
        "source_config": canonical.to_string_lossy(),
        "overrides": {},
    });
    let (bytes, _) = profile_bytes_and_revision(&profile)?;
    atomic_write_private(&target, &bytes)?;
    load_profile(name)
}

pub fn use_config_profile(
    name: &str,
    source_config: &Path,
) -> Result<(Value, String, String, Value)> {
    validate_profile_name(name)?;
    let canonical = strata_core::paths::canonicalize_plain(source_config)
        .with_context(|| format!("run config is unavailable ({})", source_config.display()))?;
    read_run_config(&canonical)?;

    let dir = profiles_dir()?;
    let _lock = FileLock::acquire_exclusive(&dir.join(format!(".{name}.lock")))?;
    let target = dir.join(format!("{name}.json"));
    let old_bytes = fs::read(&target)
        .with_context(|| format!("profile {name:?} is not saved; use strata profile create"))?;
    let (mut current, prev_rev) = load_profile(name)?;
    let before = current
        .get("source_config")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let after = canonical.to_string_lossy().to_string();
    let change = json!({ "before": before, "after": after });

    if before != after {
        let hist_dir = dir.join(".history").join(name);
        strata_core::paths::private_mkdir(&hist_dir)?;
        let hist_file = hist_dir.join(format!("{prev_rev}.json"));
        if !hist_file.exists() {
            atomic_write_private(&hist_file, &old_bytes)?;
        }
        if let Some(obj) = current.as_object_mut() {
            obj.insert("source_config".to_string(), json!(after));
        }
        let (new_bytes, _) = profile_bytes_and_revision(&current)?;
        atomic_write_private(&target, &new_bytes)?;
    }

    let (saved, new_rev) = load_profile(name)?;
    Ok((saved, prev_rev, new_rev, change))
}

pub fn set_profile_overrides(
    name: &str,
    assignments: &[String],
) -> Result<(Value, String, String, Value)> {
    validate_profile_name(name)?;
    let dir = profiles_dir()?;
    let _lock = FileLock::acquire_exclusive(&dir.join(format!(".{name}.lock")))?;
    let target = dir.join(format!("{name}.json"));
    let old_bytes = fs::read(&target)?;
    let (mut current, prev_rev) = load_profile(name)?;

    let mut new_ov = current
        .get("overrides")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    let mut changes = Map::new();

    for item in assignments {
        let Some((k, raw_v)) = item.split_once('=') else {
            bail!("expected KEY=VALUE assignment, got {item:?}");
        };
        let parsed_v: Value = match k {
            "port" | "parallel" | "max_queue" => json!(raw_v
                .parse::<u64>()
                .with_context(|| format!("{k} must be a whole number"))?),
            "queue_timeout" => json!(raw_v
                .parse::<f64>()
                .context("queue_timeout must be a number of seconds")?),
            "batch_groups" => {
                if raw_v == "auto" {
                    json!("auto")
                } else {
                    json!(raw_v
                        .parse::<u64>()
                        .context("batch_groups must be auto or a positive whole number")?)
                }
            }
            "offline" | "batch_telemetry" => match raw_v {
                "true" => json!(true),
                "false" => json!(false),
                _ => bail!("{k} must be true or false"),
            },
            _ => json!(raw_v),
        };
        let before = new_ov.get(k).cloned().unwrap_or(Value::Null);
        if before != parsed_v {
            changes.insert(k.to_string(), json!({ "before": before, "after": parsed_v }));
        }
        new_ov.insert(k.to_string(), parsed_v);
    }
    validate_overrides(&new_ov)?;

    if !changes.is_empty() {
        let hist_dir = dir.join(".history").join(name);
        strata_core::paths::private_mkdir(&hist_dir)?;
        let hist_file = hist_dir.join(format!("{prev_rev}.json"));
        if !hist_file.exists() {
            atomic_write_private(&hist_file, &old_bytes)?;
        }
        if let Some(obj) = current.as_object_mut() {
            obj.insert("overrides".to_string(), Value::Object(new_ov));
        }
        let (new_bytes, _) = profile_bytes_and_revision(&current)?;
        atomic_write_private(&target, &new_bytes)?;
    }
    let (saved, new_rev) = load_profile(name)?;
    Ok((saved, prev_rev, new_rev, Value::Object(changes)))
}

// ---------------------------------------------------------------------------
// Process identity & Linux KFD compute queue release barrier
// ---------------------------------------------------------------------------

pub fn proc_start_token(pid: u32) -> Option<String> {
    if pid == 0 {
        return None;
    }
    #[cfg(target_os = "linux")]
    {
        let stat_path = format!("/proc/{pid}/stat");
        let text = fs::read_to_string(stat_path).ok()?;
        let (_, after_comm) = text.rsplit_once(')')?;
        let fields: Vec<&str> = after_comm.split_whitespace().collect();
        if fields.len() <= 19 {
            return None;
        }
        if matches!(fields[0], "Z" | "X") {
            return None;
        }
        return Some(format!("linux:{}", fields[19]));
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        let rc = unsafe { libc::kill(pid as i32, 0) };
        if rc == 0 {
            return Some("pid".to_string());
        }
        return None;
    }
    #[cfg(windows)]
    {
        strata_core::process::win::proc_start_token(pid)
    }
    #[cfg(not(any(unix, windows)))]
    {
        None
    }
}

pub fn proc_alive(pid: u32, expected_token: Option<&str>) -> bool {
    let Some(cur) = proc_start_token(pid) else {
        return false;
    };
    match expected_token {
        Some(exp) if !exp.is_empty() => cur == exp,
        _ => true,
    }
}

pub fn proc_holds_kfd(pid: u32) -> bool {
    #[cfg(target_os = "linux")]
    {
        if Path::new(&format!("/sys/class/kfd/kfd/proc/{pid}")).exists() {
            return true;
        }
        let queues_dir = Path::new("/sys/class/kfd/kfd/queues");
        if let Ok(entries) = fs::read_dir(queues_dir) {
            let prefix = format!("{pid}");
            for e in entries.flatten() {
                if e.file_name().to_string_lossy().contains(&prefix) {
                    if let Ok(p) = fs::read_to_string(e.path().join("pid")) {
                        if p.trim() == prefix {
                            return true;
                        }
                    }
                }
            }
        }
        let fd_dir = format!("/proc/{pid}/fd");
        if let Ok(fds) = fs::read_dir(fd_dir) {
            for fd in fds.flatten() {
                if let Ok(target) = fs::read_link(fd.path()) {
                    if target == Path::new("/dev/kfd") {
                        return true;
                    }
                }
            }
        }
    }
    let _ = pid;
    false
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReleasingRecord {
    pub pid: u32,
    pub token: Option<String>,
}

pub fn remember_releasing(marker: &Path, records: &[ReleasingRecord]) -> Result<()> {
    if records.is_empty() {
        return Ok(());
    }
    let payload = serde_json::to_vec(records)?;
    atomic_write_private(marker, &payload)?;
    Ok(())
}

/// Exact port of `release_memory.py::wait(profile, marker, timeout)`.
pub fn wait_kfd_release(profile: &str, marker: &Path, timeout_secs: f64) -> Result<()> {
    if !marker.is_file() {
        return Ok(());
    }
    let raw = match fs::read(marker) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.into()),
    };
    let records: Vec<ReleasingRecord> = serde_json::from_slice(&raw).unwrap_or_default();
    let deadline = Instant::now() + Duration::from_secs_f64(timeout_secs.max(0.1));

    for rec in &records {
        loop {
            let cur_tok = proc_start_token(rec.pid);
            if let (Some(ref cur), Some(ref exp)) = (&cur_tok, &rec.token) {
                if cur != exp {
                    // PID was reused by an unrelated process.
                    break;
                }
            }
            if cur_tok.is_none() && !proc_holds_kfd(rec.pid) {
                break;
            }
            if Instant::now() >= deadline {
                bail!(
                    "{profile} is still releasing memory (PID {}). Wait before loading again.",
                    rec.pid
                );
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    let _ = fs::remove_file(marker);
    Ok(())
}

// ---------------------------------------------------------------------------
// Managed server runtime state & supervisor
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManagedRuntimeState {
    pub schema_version: u32,
    pub profile: String,
    pub instance_id: String,
    pub owner_id: String,
    pub pid: u32,
    pub pgid: u32,
    pub start_token: Option<String>,
    pub started_at: u64,
    pub host: String,
    pub port: u16,
    pub api_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    pub source_config: String,
    pub log_path: String,
    pub shutdown_timeout: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub die_with_pid: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub die_with_token: Option<String>,
}

fn read_runtime_state(rt_dir: &Path, profile: &str) -> Option<ManagedRuntimeState> {
    let p = rt_dir.join(format!("{profile}.json"));
    let bytes = fs::read(p).ok()?;
    serde_json::from_slice(&bytes).ok()
}

fn connect_host_for(bind_host: &str) -> String {
    match bind_host {
        "0.0.0.0" | "::" | "[::]" | "" => "127.0.0.1".to_string(),
        h if h.contains(':') && !h.starts_with('[') => format!("[{h}]"),
        h => h.to_string(),
    }
}

fn extract_usable_api_key(cfg: &Value) -> Option<String> {
    let raw = std::env::var("STRATA_API_KEY")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| cfg.get("api_key").and_then(|v| v.as_str()).map(String::from))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") {
        return None;
    }
    Some(trimmed.split(',').next().unwrap_or(trimmed).trim().to_string())
}

fn poll_health(host: &str, port: u16, api_key: Option<&str>, timeout_ms: u64) -> Option<Value> {
    let client = Client::builder()
        .connect_timeout(Duration::from_millis(timeout_ms))
        .timeout(Duration::from_millis(timeout_ms))
        .build()
        .ok()?;
    let url = format!("http://{}:{port}/health", connect_host_for(host));
    let mut req = client.get(url);
    if let Some(k) = api_key {
        req = req.header("Authorization", format!("Bearer {k}"));
    }
    let resp = req.send().ok()?;
    if !resp.status().is_success() {
        return None;
    }
    resp.json::<Value>().ok()
}

fn tail_lines(path: &Path, max_lines: usize) -> Vec<String> {
    let Ok(text) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let lines: Vec<String> = text
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].to_vec()
}

#[allow(dead_code)]
fn signal_process_group(pid: u32, sig: i32) {
    #[cfg(unix)]
    unsafe {
        if libc::kill(-(pid as i32), sig) != 0 {
            let _ = libc::kill(pid as i32, sig);
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (pid, sig);
    }
}

pub fn runtime_status(profile: &str) -> Result<Value> {
    validate_profile_name(profile)?;
    let rt_dir = runtime_dir()?;
    let Some(st) = read_runtime_state(&rt_dir, profile) else {
        let releasing = rt_dir.join(format!("{profile}.releasing"));
        if releasing.is_file() {
            if wait_kfd_release(profile, &releasing, 0.1).is_err() {
                return Ok(json!({
                    "schema_version": 1,
                    "ok": true,
                    "profile": profile,
                    "state": "stopping",
                    "phase": "releasing_memory",
                }));
            }
        }
        return Ok(json!({
            "schema_version": 1,
            "ok": true,
            "profile": profile,
            "state": "stopped",
        }));
    };

    if !proc_alive(st.pid, st.start_token.as_deref()) {
        let _ = fs::remove_file(rt_dir.join(format!("{profile}.json")));
        return Ok(json!({
            "schema_version": 1,
            "ok": true,
            "profile": profile,
            "state": "stopped",
        }));
    }

    if let Some(health) = poll_health(&st.host, st.port, st.api_key.as_deref(), 1500) {
        let status_ok = health.get("status").and_then(|v| v.as_str()) == Some("ok")
            || health.get("service").and_then(|v| v.as_str()) == Some("strata");
        let loaded = health.get("loaded").and_then(|v| v.as_bool()).unwrap_or(true);
        if status_ok && loaded {
            return Ok(json!({
                "schema_version": 1,
                "ok": true,
                "profile": profile,
                "state": "ready",
                "readiness_state": "generation_ready",
                "model_state": "loaded",
                "pid": st.pid,
                "port": st.port,
                "bound_host": st.host,
                "bound_port": st.port,
                "api_url": st.api_url,
                "instance_id": st.instance_id,
                "owner_id": st.owner_id,
                "model_id": health.get("model").cloned().unwrap_or(Value::Null),
                "launch_attested": true,
            }));
        } else if status_ok {
            return Ok(json!({
                "schema_version": 1,
                "ok": true,
                "profile": profile,
                "state": "ready",
                "readiness_state": "unloaded",
                "model_state": "unloaded",
                "pid": st.pid,
                "port": st.port,
                "bound_host": st.host,
                "bound_port": st.port,
                "api_url": st.api_url,
                "instance_id": st.instance_id,
                "owner_id": st.owner_id,
                "model_id": health.get("model").cloned().unwrap_or(Value::Null),
                "launch_attested": true,
            }));
        }
    }

    Ok(json!({
        "schema_version": 1,
        "ok": true,
        "profile": profile,
        "state": "starting",
        "phase": "loading",
        "pid": st.pid,
        "port": st.port,
        "api_url": st.api_url,
        "instance_id": st.instance_id,
        "owner_id": st.owner_id,
    }))
}

pub fn runtime_start(
    profile: &str,
    wait_secs: f64,
    shutdown_timeout: f64,
    die_with_pid: Option<u32>,
) -> Result<Value> {
    validate_profile_name(profile)?;
    if !(0.0..=MAX_START_WAIT_SECS).contains(&wait_secs)
        || !(0.0..=300.0).contains(&shutdown_timeout)
    {
        bail!("start wait must be 0..{MAX_START_WAIT_SECS} and shutdown timeout 0..300 seconds");
    }

    let die_with_token = if let Some(dpid) = die_with_pid {
        let Some(tok) = proc_start_token(dpid) else {
            bail!("the process to follow with --die-with-pid ({dpid}) is not running");
        };
        Some(tok)
    } else {
        None
    };

    let (prof_val, _rev) = load_profile(profile)?;
    let source_cfg_str = prof_val
        .get("source_config")
        .and_then(|v| v.as_str())
        .context("profile missing source_config")?;
    let source_cfg_path = PathBuf::from(source_cfg_str);
    let (_, cfg) = read_run_config(&source_cfg_path)?;

    let overrides = prof_val
        .get("overrides")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();

    let host = overrides
        .get("host")
        .and_then(|v| v.as_str())
        .or_else(|| cfg.get("host").and_then(|v| v.as_str()))
        .unwrap_or("127.0.0.1")
        .to_string();
    let port = overrides
        .get("port")
        .and_then(|v| v.as_u64())
        .or_else(|| cfg.get("port").and_then(|v| v.as_u64()))
        .unwrap_or(8080) as u16;
    let api_key = extract_usable_api_key(&cfg);
    let api_url = format!("http://{}:{port}", connect_host_for(&host));

    let rt_dir = runtime_dir()?;
    let _lock = FileLock::acquire_exclusive(&rt_dir.join(format!(".{profile}.lock")))?;

    // Wait for any previous instance's KFD compute queues to teardown first.
    let releasing_marker = rt_dir.join(format!("{profile}.releasing"));
    wait_kfd_release(profile, &releasing_marker, wait_secs.clamp(5.0, 30.0))?;

    if let Some(existing) = read_runtime_state(&rt_dir, profile) {
        if proc_alive(existing.pid, existing.start_token.as_deref()) {
            return runtime_status(profile);
        }
        let _ = fs::remove_file(rt_dir.join(format!("{profile}.json")));
    }

    let log_path = rt_dir.join(format!("{profile}.server.log"));
    let mut log_opts = OpenOptions::new();
    log_opts.create(true).append(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        log_opts.mode(0o600);
    }
    let log_file = log_opts.open(&log_path)?;
    let log_file_err = log_file.try_clone()?;

    let current_exe = match std::env::var_os("POLYSTRATA_BIN_EXE") {
        Some(p) if !p.is_empty() => PathBuf::from(p),
        _ => std::env::current_exe().context("cannot determine current executable")?,
    };
    let mut cmd = Command::new(&current_exe);
    cmd.arg("serve")
        .arg("--config")
        .arg(&source_cfg_path)
        .arg("--host")
        .arg(&host)
        .arg("--port")
        .arg(port.to_string())
        .arg("--shutdown-timeout")
        .arg(shutdown_timeout.to_string());

    if let Some(p) = overrides.get("parallel").and_then(|v| v.as_u64()) {
        cmd.arg("--parallel").arg(p.to_string());
    }
    if let Some(bg) = overrides.get("batch_groups") {
        let s = bg
            .as_str()
            .map(String::from)
            .or_else(|| bg.as_u64().map(|n| n.to_string()));
        if let Some(val) = s {
            cmd.arg("--batch-groups").arg(val);
        }
    }
    if let Some(mq) = overrides.get("max_queue").and_then(|v| v.as_u64()) {
        cmd.arg("--max-queue").arg(mq.to_string());
    }
    if let Some(qt) = overrides.get("queue_timeout").and_then(|v| v.as_f64()) {
        cmd.arg("--queue-timeout").arg(qt.to_string());
    }
    if let Some(bt) = overrides.get("batch_telemetry").and_then(|v| v.as_bool()) {
        cmd.arg(if bt {
            "--batch-telemetry"
        } else {
            "--no-batch-telemetry"
        });
    }
    if overrides.get("offline").and_then(|v| v.as_bool()) == Some(true) {
        cmd.arg("--offline");
    }
    if let Some(dpid) = die_with_pid {
        cmd.arg("--die-with-pid").arg(dpid.to_string());
    }

    cmd.stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_file_err))
        .env("STRATA_INKLING_SHARED_PREFIX", "1");
    if std::env::var("STRATA_API_KEY")
        .map(|s| s.is_empty())
        .unwrap_or(false)
    {
        cmd.env_remove("STRATA_API_KEY");
    }

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(strata_core::process::win::CREATE_NO_WINDOW);
    }

    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed to spawn server via {}", current_exe.display()))?;
    let pid = child.id();
    let start_token = proc_start_token(pid);
    let started_at = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let instance_id = Uuid::new_v4().simple().to_string();
    let owner_id = Uuid::new_v4().simple().to_string();

    let state = ManagedRuntimeState {
        schema_version: 1,
        profile: profile.to_string(),
        instance_id: instance_id.clone(),
        owner_id: owner_id.clone(),
        pid,
        pgid: pid,
        start_token: start_token.clone(),
        started_at,
        host: host.clone(),
        port,
        api_url: api_url.clone(),
        api_key: api_key.clone(),
        source_config: source_cfg_path.to_string_lossy().to_string(),
        log_path: log_path.to_string_lossy().to_string(),
        shutdown_timeout,
        die_with_pid,
        die_with_token,
    };
    let state_path = rt_dir.join(format!("{profile}.json"));
    atomic_write_private(&state_path, &serde_json::to_vec_pretty(&state)?)?;

    if wait_secs == 0.0 {
        return Ok(json!({
            "schema_version": 1,
            "ok": true,
            "profile": profile,
            "state": "starting",
            "pid": pid,
            "port": port,
            "api_url": api_url,
            "instance_id": instance_id,
            "owner_id": owner_id,
        }));
    }

    let deadline = Instant::now() + Duration::from_secs_f64(wait_secs);
    loop {
        if let Some(exit_status) = child.try_wait()? {
            let _ = fs::remove_file(&state_path);
            let mut lines = tail_lines(&log_path, 15);
            if let Some(eng_log) = cfg.get("log").and_then(|v| v.as_str()) {
                let eng_tail = tail_lines(Path::new(eng_log), 6);
                if !eng_tail.is_empty() {
                    lines.push(format!("engine log ({eng_log}):"));
                    lines.extend(eng_tail);
                }
            }
            let detail = if lines.is_empty() {
                format!("server exited early with {exit_status}")
            } else {
                format!("server exited early ({exit_status}): {}", lines.join(" | "))
            };
            bail!("{detail}");
        }

        if let Some(health) = poll_health(&host, port, api_key.as_deref(), 1500) {
            let status_ok = health.get("status").and_then(|v| v.as_str()) == Some("ok")
                || health.get("service").and_then(|v| v.as_str()) == Some("strata");
            let loaded = health.get("loaded").and_then(|v| v.as_bool()).unwrap_or(true);
            if status_ok && loaded {
                let model_id = health
                    .get("model")
                    .cloned()
                    .or_else(|| cfg.get("model_name").cloned())
                    .unwrap_or(Value::Null);
                return Ok(json!({
                    "schema_version": 1,
                    "ok": true,
                    "profile": profile,
                    "state": "ready",
                    "readiness_state": "generation_ready",
                    "model_state": "loaded",
                    "pid": pid,
                    "port": port,
                    "bound_host": host,
                    "bound_port": port,
                    "api_url": api_url,
                    "instance_id": instance_id,
                    "owner_id": owner_id,
                    "model_id": model_id,
                    "launch_attested": true,
                }));
            }
        }

        if Instant::now() >= deadline {
            bail!(
                "runtime startup timed out after {:.0} s waiting for {api_url}/health",
                wait_secs
            );
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

pub fn runtime_stop(profile: &str, wait_secs: f64) -> Result<Value> {
    validate_profile_name(profile)?;
    let rt_dir = runtime_dir()?;
    let _lock = FileLock::acquire_exclusive(&rt_dir.join(format!(".{profile}.lock")))?;
    let state_path = rt_dir.join(format!("{profile}.json"));
    let releasing_marker = rt_dir.join(format!("{profile}.releasing"));

    let Some(st) = read_runtime_state(&rt_dir, profile) else {
        wait_kfd_release(profile, &releasing_marker, wait_secs.clamp(1.0, 30.0))?;
        return Ok(json!({
            "schema_version": 1,
            "ok": true,
            "profile": profile,
            "state": "stopped",
            "note": "not running",
        }));
    };

    if !proc_alive(st.pid, st.start_token.as_deref()) {
        if proc_holds_kfd(st.pid) {
            remember_releasing(
                &releasing_marker,
                &[ReleasingRecord {
                    pid: st.pid,
                    token: st.start_token.clone(),
                }],
            )?;
            wait_kfd_release(profile, &releasing_marker, wait_secs.clamp(1.0, 30.0))?;
        }
        let _ = fs::remove_file(&state_path);
        return Ok(json!({
            "schema_version": 1,
            "ok": true,
            "profile": profile,
            "state": "stopped",
        }));
    }

    remember_releasing(
        &releasing_marker,
        &[ReleasingRecord {
            pid: st.pid,
            token: st.start_token.clone(),
        }],
    )?;

    // Send SIGTERM to the server leader PID (NOT the entire process group!) so `polystrata-rs serve`
    // can drain active requests up to `--shutdown-timeout` and cleanly send `STOP\nQUIT\n` to its
    // child engine (`maya-nemochonk` `.ncslots` save / ROCm KFD teardown) before exiting.
    #[cfg(unix)]
    unsafe {
        let _ = libc::kill(st.pid as i32, libc::SIGTERM);
    }
    #[cfg(windows)]
    {
        strata_core::process::win::terminate_pid_tree(st.pid);
    }

    let term_budget = (wait_secs * 0.8).clamp(1.0, wait_secs.max(1.0));
    let term_deadline = Instant::now() + Duration::from_secs_f64(term_budget);
    let mut escalated = false;
    while proc_alive(st.pid, st.start_token.as_deref()) {
        if Instant::now() >= term_deadline {
            escalated = true;
            #[cfg(unix)]
            signal_process_group(st.pid, libc::SIGKILL);
            #[cfg(windows)]
            strata_core::process::win::terminate_pid_tree(st.pid);
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    // Sweep any leftover descendants in the server's process group after leader exit.
    #[cfg(unix)]
    if !escalated {
        signal_process_group(st.pid, libc::SIGKILL);
    }

    let kfd_budget = (wait_secs - term_budget).max(5.0);
    wait_kfd_release(profile, &releasing_marker, kfd_budget)?;
    let _ = fs::remove_file(&state_path);

    Ok(json!({
        "schema_version": 1,
        "ok": true,
        "profile": profile,
        "state": "stopped",
        "instance_id": st.instance_id,
        "owner_id": st.owner_id,
        "drained": !escalated,
    }))
}

pub fn runtime_cleanup(profile_filter: Option<&str>) -> Result<Value> {
    if let Some(pf) = profile_filter {
        validate_profile_name(pf)?;
    }
    let rt_dir = runtime_dir()?;
    let id_re = Regex::new(r"^[a-z][a-z0-9_-]{0,63}$").unwrap();
    let mut ended: Vec<Value> = Vec::new();
    let mut stuck: Vec<Value> = Vec::new();

    if rt_dir.is_dir() {
        for entry in fs::read_dir(&rt_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            if !id_re.is_match(stem) {
                continue;
            }
            if let Some(pf) = profile_filter {
                if stem != pf {
                    continue;
                }
            }
            let Some(st) = read_runtime_state(&rt_dir, stem) else {
                continue;
            };
            if !proc_alive(st.pid, st.start_token.as_deref()) {
                let _ = fs::remove_file(&path);
                continue;
            }
            // Only end a live server when its recorded owner (`die_with_pid`) is gone.
            let owner_gone = match st.die_with_pid {
                Some(dpid) => !proc_alive(dpid, st.die_with_token.as_deref()),
                None => false,
            };
            if !owner_gone {
                continue;
            }

            let releasing = rt_dir.join(format!("{stem}.releasing"));
            let _ = remember_releasing(
                &releasing,
                &[ReleasingRecord {
                    pid: st.pid,
                    token: st.start_token.clone(),
                }],
            );
            #[cfg(unix)]
            unsafe {
                let _ = libc::kill(st.pid as i32, libc::SIGTERM);
            }
            #[cfg(windows)]
            strata_core::process::win::terminate_pid_tree(st.pid);
            let deadline = Instant::now() + Duration::from_secs(5);
            while proc_alive(st.pid, st.start_token.as_deref()) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(100));
            }
            #[cfg(unix)]
            signal_process_group(st.pid, libc::SIGKILL);
            #[cfg(windows)]
            if proc_alive(st.pid, st.start_token.as_deref()) {
                strata_core::process::win::terminate_pid_tree(st.pid);
            }
            if proc_alive(st.pid, st.start_token.as_deref()) {
                std::thread::sleep(Duration::from_millis(200));
            }
            let _ = wait_kfd_release(stem, &releasing, 5.0);
            if proc_alive(st.pid, st.start_token.as_deref()) {
                stuck.push(json!({ "profile": stem, "pid": st.pid }));
            } else {
                let _ = fs::remove_file(&path);
                ended.push(json!({ "profile": stem, "pid": st.pid }));
            }
        }
    }

    let ok = stuck.is_empty();
    Ok(json!({
        "schema_version": 1,
        "ok": ok,
        "ended": ended,
        "stuck": stuck,
        "unverifiable": [],
        "exit_code": if ok { 0 } else { 6 },
    }))
}
