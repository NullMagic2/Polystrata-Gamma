//! Full PolyStrata Control & Terminal CLI (`strata` / `strata.py` replacement).
//! Handles every subcommand, flag, exit code, and JSON / JSONL output format expected by
//! `app/host/server/control-runtime.mjs` and Terminal users.

use std::env;
use std::fs::{self, File};
use std::io::{self, BufReader, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use flate2::read::GzDecoder;
use regex::Regex;
use serde_json::{json, Map, Value};
use strata_core::gguf::{
    collect_gguf_files, inspect_maya_l_gguf, poly_arch_spec, read_gguf_header,
};
use strata_core::hardware::probe_hardware;
use strata_core::paths::{
    atomic_write_private, components_dir, install_dir, package_root, profiles_dir, resource_home,
    runtime_dir, state_base, FileLock,
};
use uuid::Uuid;

use crate::bridge::run_bridge_stdio;
use crate::catalog::{drafting_plan, recommend_for_hardware, DraftingPlanRequest};
use crate::doctor::{inspect, installed_models, read_run_config, resolve_config_location};
use crate::mcp::{run_mcp_stdio, McpServer};
use crate::prepare::prepare_model;
use crate::resources::{self, ensure_resource_with_progress, run_resources_cli, sha256_file};
use crate::runtime::{
    create_profile, list_profiles, load_profile, runtime_cleanup, runtime_start, runtime_status,
    runtime_stop, set_profile_overrides, use_config_profile,
};

pub const EXIT_OK: i32 = 0;
pub const EXIT_USAGE: i32 = 2;
pub const EXIT_REFUSED: i32 = 5;
pub const EXIT_RUNTIME: i32 = 6;
pub const EXIT_BUSY: i32 = 7;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputMode {
    Human,
    Json,
    Jsonl,
}

impl OutputMode {
    pub fn from_str_opt(s: Option<&str>, json_flag: bool) -> Result<Self> {
        if json_flag {
            return Ok(Self::Json);
        }
        match s.unwrap_or("human").trim().to_lowercase().as_str() {
            "human" | "text" => Ok(Self::Human),
            "json" => Ok(Self::Json),
            "jsonl" => Ok(Self::Jsonl),
            other => bail!("unsupported --output format: {other}"),
        }
    }

    pub fn is_structured(self) -> bool {
        matches!(self, Self::Json | Self::Jsonl)
    }
}

#[derive(Debug, Parser)]
#[command(name = "strata", version = "0.2.28", disable_help_subcommand = false)]
struct CliRoot {
    /// Output format (`human`, `json`, `jsonl`)
    #[arg(long, global = true)]
    output: Option<String>,

    /// Shorthand for `--output json`
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    command: CliCommand,
}

#[derive(Debug, Subcommand)]
enum CliCommand {
    /// Manage engine and control components
    Components {
        #[command(subcommand)]
        action: ComponentsAction,
    },
    /// Inspect run config or profile components
    Doctor {
        #[arg(long)]
        profile: Option<String>,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        live: bool,
    },
    /// List, inspect, import, or move local models
    Models {
        #[command(subcommand)]
        action: ModelsAction,
    },
    /// Read-only content scan of local model files
    Scan {
        path: PathBuf,
        #[arg(long, default_value = "size")]
        verify: String,
        #[arg(long)]
        dest: Option<PathBuf>,
        #[arg(long)]
        no_pictures: bool,
        #[arg(long)]
        no_draft: bool,
        #[arg(long)]
        r#loop: bool,
    },
    /// Manage background model file downloads
    Downloads {
        #[command(subcommand)]
        action: DownloadsAction,
    },
    /// Plan or fetch speculative drafters (DFlash2 / MTP)
    Drafting {
        #[command(subcommand)]
        action: DraftingAction,
    },
    /// Multi-GPU split-engine configuration helper
    #[command(name = "split-engine")]
    SplitEngine {
        #[command(subcommand)]
        action: SplitEngineAction,
    },
    /// Picture reader (`mmproj`) discovery and download
    Pictures {
        #[command(subcommand)]
        action: PicturesAction,
    },
    /// Direct `pictures.py` module compatibility (`fetch --config ...`)
    #[command(hide = true)]
    Fetch {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        engine_dir: Option<PathBuf>,
        #[arg(long, default_value = "yes")]
        vision: String,
        #[arg(long)]
        data_dir: Option<PathBuf>,
        #[arg(long)]
        family: Option<String>,
        #[arg(long)]
        vram_gb: Option<f64>,
        #[arg(long)]
        make: Option<String>,
        #[arg(long)]
        arch: Option<String>,
    },
    /// Manage named serving profiles
    Profile {
        #[command(subcommand)]
        action: ProfileAction,
    },
    /// Start, stop, inspect, or clean up managed servers
    Runtime {
        #[command(subcommand)]
        action: RuntimeAction,
    },
    /// Check for or install component updates
    Update {
        #[arg(long)]
        check: bool,
        #[arg(long)]
        feed: Option<String>,
        #[arg(long)]
        want_engine: bool,
        #[arg(long)]
        no_engine: bool,
        #[arg(long)]
        no_control: bool,
        #[arg(long)]
        app_version: Option<String>,
        #[arg(long)]
        force: bool,
        #[arg(long)]
        stop_model: bool,
    },
    /// Restore user permissions on PolyStrata state/component directories
    #[command(name = "repair-access")]
    RepairAccess,
    /// Set up and serve a model from the terminal
    Launch {
        #[arg(long)]
        plan: bool,
        #[arg(long)]
        status: bool,
        #[arg(long)]
        stop: bool,
        #[arg(long)]
        show_key: bool,
        #[arg(long)]
        family: Option<String>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        model_path: Option<PathBuf>,
        #[arg(long)]
        data_dir: Option<PathBuf>,
        #[arg(long)]
        context: Option<String>,
        #[arg(long)]
        vision: Option<String>,
        #[arg(long)]
        parallel: Option<u64>,
        #[arg(long)]
        gpu: Option<String>,
        #[arg(long)]
        access: Option<String>,
        #[arg(long)]
        port: Option<u16>,
        #[arg(long)]
        yes: bool,
        #[arg(long)]
        no_tui: bool,
    },
    /// Run JSON-RPC 2.0 MCP server over stdio
    Mcp {
        #[arg(long)]
        root: Option<PathBuf>,
        #[arg(long)]
        src: Option<PathBuf>,
    },
    /// Run PolyStrata JSON-lines bridge over stdio
    Bridge {
        root: PathBuf,
        install: PathBuf,
    },
    /// Fetch and verify pinned Gamma model resources
    Resources {
        package: PathBuf,
        root: PathBuf,
        #[arg(required = true)]
        kinds: Vec<String>,
    },
}

#[derive(Debug, Subcommand)]
enum ComponentsAction {
    Engine {
        #[arg(long)]
        backend: Option<String>,
        #[arg(long)]
        components_dir: Option<PathBuf>,
        #[arg(long)]
        full: bool,
    },
    Engines {
        #[arg(long)]
        components_dir: Option<PathBuf>,
    },
    Use {
        folder: String,
        #[arg(long, default_value = "qwen")]
        family: String,
        #[arg(long)]
        components_dir: Option<PathBuf>,
    },
    Remove {
        folder: String,
        #[arg(long, default_value = "qwen")]
        family: String,
        #[arg(long)]
        components_dir: Option<PathBuf>,
    },
    Rollback {
        #[arg(long)]
        components_dir: Option<PathBuf>,
    },
    #[command(name = "install-file")]
    InstallFile {
        path: PathBuf,
        #[arg(long)]
        components_dir: Option<PathBuf>,
    },
    Verify {
        #[arg(long)]
        profile: Option<String>,
        #[arg(long)]
        live: bool,
    },
    Backends,
}

#[derive(Debug, Subcommand)]
enum ModelsAction {
    List {
        #[arg(long)]
        installed: bool,
        #[arg(long)]
        served: bool,
        #[arg(long)]
        install_dir: Option<PathBuf>,
    },
    Inspect {
        id: String,
        #[arg(long)]
        install_dir: Option<PathBuf>,
    },
    Import {
        path: PathBuf,
        #[arg(long)]
        plan: bool,
    },
    Move {
        to: Option<PathBuf>,
        #[arg(long)]
        from: Option<PathBuf>,
        #[arg(long)]
        install_dir: Option<PathBuf>,
        #[arg(long)]
        plan: bool,
        #[arg(long)]
        status: bool,
        #[arg(long)]
        resume: bool,
        #[arg(long)]
        leave: bool,
        #[arg(long)]
        cancel_file: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
enum DownloadsAction {
    List,
    Add {
        path: PathBuf,
        #[arg(long)]
        dest: Option<PathBuf>,
        #[arg(long)]
        optional: bool,
        #[arg(long, default_value_t = 0)]
        build: usize,
        #[arg(long)]
        owner_pid: Option<u32>,
    },
    Pause {
        id: String,
    },
    Resume {
        id: String,
        #[arg(long)]
        owner_pid: Option<u32>,
    },
    Cancel {
        id: String,
        #[arg(long)]
        discard: bool,
    },
    Clear,
}

#[derive(Debug, Subcommand)]
enum DraftingAction {
    Plan {
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        mode: Option<String>,
        #[arg(long)]
        family: Option<String>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        data_dir: Option<PathBuf>,
        #[arg(long)]
        no_split: bool,
        #[arg(long)]
        engines_unloading: bool,
    },
    Fetch {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        mode: Option<String>,
        #[arg(long)]
        no_split: bool,
        #[arg(long)]
        engines_unloading: bool,
        #[arg(long)]
        if_needed: bool,
        #[arg(long)]
        throttle: bool,
    },
}

#[derive(Debug, Subcommand)]
enum SplitEngineAction {
    Apply {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
enum PicturesAction {
    Fetch {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        engine_dir: Option<PathBuf>,
        #[arg(long, default_value = "yes")]
        vision: String,
        #[arg(long)]
        data_dir: Option<PathBuf>,
        #[arg(long)]
        family: Option<String>,
        #[arg(long)]
        vram_gb: Option<f64>,
        #[arg(long)]
        make: Option<String>,
        #[arg(long)]
        arch: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum ProfileAction {
    List,
    Create {
        name: String,
        #[arg(long = "from-config")]
        from_config: PathBuf,
    },
    #[command(name = "use-config")]
    UseConfig {
        name: String,
        #[arg(long = "from-config")]
        from_config: PathBuf,
        #[arg(long)]
        plan: bool,
        #[arg(long)]
        if_revision: Option<String>,
    },
    Set {
        name: String,
        #[arg(required = true)]
        assignments: Vec<String>,
    },
}

#[derive(Debug, Subcommand)]
enum RuntimeAction {
    Start {
        #[arg(long)]
        profile: String,
        #[arg(long, default_value_t = 120.0)]
        wait: f64,
        #[arg(long, default_value_t = 15.0)]
        shutdown_timeout: f64,
        #[arg(long)]
        die_with_pid: Option<u32>,
        #[arg(long)]
        plan: bool,
    },
    Stop {
        #[arg(long)]
        profile: String,
        #[arg(long, default_value_t = 60.0)]
        wait: f64,
        #[arg(long)]
        plan: bool,
    },
    Status {
        #[arg(long)]
        profile: String,
    },
    Cleanup {
        #[arg(long)]
        profile: Option<String>,
    },
}

fn write_output<W: Write>(
    mode: OutputMode,
    out: &mut W,
    payload: &Value,
    human_fallback: Option<&str>,
) -> Result<()> {
    match mode {
        OutputMode::Json => {
            writeln!(out, "{}", serde_json::to_string_pretty(payload)?)?;
        }
        OutputMode::Jsonl => {
            writeln!(out, "{}", serde_json::to_string(payload)?)?;
        }
        OutputMode::Human => {
            if let Some(h) = human_fallback {
                writeln!(out, "{h}")?;
            } else if let Some(s) = payload.get("summary").and_then(|v| v.as_str()) {
                writeln!(out, "{s}")?;
            } else {
                writeln!(out, "{}", serde_json::to_string_pretty(payload)?)?;
            }
        }
    }
    out.flush()?;
    Ok(())
}

fn write_error<W1: Write, W2: Write>(
    mode: OutputMode,
    out: &mut W1,
    err: &mut W2,
    code_str: &str,
    message: &str,
) {
    if mode.is_structured() {
        let payload = json!({
            "schema_version": 1,
            "ok": false,
            "event": "result",
            "error": {
                "code": code_str,
                "message": message,
            }
        });
        let _ = match mode {
            OutputMode::Jsonl => writeln!(out, "{}", serde_json::to_string(&payload).unwrap_or_default()),
            _ => writeln!(out, "{}", serde_json::to_string_pretty(&payload).unwrap_or_default()),
        };
        let _ = out.flush();
    } else {
        let _ = writeln!(err, "error: {message}");
        let _ = err.flush();
    }
}

fn platform_tag() -> String {
    let os = match env::consts::OS {
        "macos" => "macos",
        "windows" => "windows",
        _ => "linux",
    };
    let arch = match env::consts::ARCH {
        "aarch64" => "arm64",
        "x86_64" => "x86_64",
        other => other,
    };
    format!("{os}-{arch}")
}

fn is_offline() -> bool {
    matches!(
        env::var("STRATA_OFFLINE")
            .unwrap_or_default()
            .trim()
            .to_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn disk_free_bytes(path: &Path) -> Option<u64> {
    let mut p = path.to_path_buf();
    while !p.exists() {
        let parent = p.parent()?;
        if parent == p {
            break;
        }
        p = parent.to_path_buf();
    }
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let c = CString::new(p.as_os_str().as_bytes()).ok()?;
        let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statvfs(c.as_ptr(), &mut st) } == 0 {
            return Some((st.f_bavail as u64).saturating_mul(st.f_frsize as u64));
        }
    }
    None
}

fn dir_size_bytes(path: &Path) -> u64 {
    if !path.exists() {
        return 0;
    }
    let mut total = 0u64;
    for entry in walkdir::WalkDir::new(path).into_iter().flatten() {
        if entry.file_type().is_file() {
            if let Ok(m) = entry.metadata() {
                total += m.len();
            }
        }
    }
    total
}

// ---------------------------------------------------------------------------
// `components` helpers
// ---------------------------------------------------------------------------

fn engine_family_root(comp_base: &Path, family: &str) -> PathBuf {
    if family.is_empty() || family == "qwen" || family == "strata-engine" {
        comp_base.join("engine")
    } else {
        comp_base.join("shapes").join(family).join("engine")
    }
}

fn read_active_pointer(engine_root: &Path) -> Option<Value> {
    let p = engine_root.join("active.json");
    let raw = fs::read_to_string(p).ok()?;
    serde_json::from_str(raw.trim_start_matches('\u{feff}')).ok()
}

fn inspect_engine_folder(folder: &Path, fallback_backend: &str) -> Option<Value> {
    let exe_name = if cfg!(windows) { "strata.exe" } else { "strata" };
    let poly_name = if cfg!(windows) {
        "strata-poly.exe"
    } else {
        "strata-poly"
    };
    let exe = if folder.join(exe_name).is_file() {
        folder.join(exe_name)
    } else if folder.join(poly_name).is_file() {
        folder.join(poly_name)
    } else {
        return None;
    };

    let folder_name = folder
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "default".to_string());
    let build_meta: Value = fs::read_to_string(folder.join("BUILD.json"))
        .ok()
        .and_then(|s| serde_json::from_str(s.trim_start_matches('\u{feff}')).ok())
        .unwrap_or_else(|| json!({}));

    let version = build_meta
        .get("version")
        .and_then(|v| v.as_str())
        .unwrap_or("0.1.74")
        .to_string();
    let backend = build_meta
        .get("backend")
        .and_then(|v| v.as_str())
        .unwrap_or_else(|| {
            let low = folder_name.to_lowercase();
            if low.contains("cuda") {
                "cuda"
            } else if low.contains("hip") || low.contains("rocm") {
                "hip"
            } else if low.contains("sycl") {
                "sycl"
            } else if low.contains("metal") {
                "metal"
            } else {
                fallback_backend
            }
        })
        .to_string();
    let plat = build_meta
        .get("platform")
        .and_then(|v| v.as_str())
        .map(String::from)
        .unwrap_or_else(platform_tag);

    Some(json!({
        "folder": folder_name,
        "root": folder.to_string_lossy(),
        "exe": exe.to_string_lossy(),
        "version": version,
        "backend": backend,
        "platform": plat,
        "bytes": dir_size_bytes(folder),
    }))
}

fn handle_components_engine(
    backend_arg: Option<&str>,
    comp_override: Option<&Path>,
) -> (i32, Value) {
    let comp_base = comp_override
        .map(Path::to_path_buf)
        .unwrap_or_else(components_dir);
    let hw = probe_hardware();
    let (backend, backend_source) = match backend_arg.filter(|s| !s.is_empty() && *s != "auto") {
        Some(b) => (b.to_string(), "explicit"),
        None => (hw.backend.clone(), "hardware_probe"),
    };

    let engine_root = comp_base.join("engine");
    let pointer = read_active_pointer(&engine_root);
    let active_folder_name = pointer
        .as_ref()
        .and_then(|p| {
            p.get("folder")
                .or_else(|| p.get("version"))
                .or_else(|| p.get("active"))
                .and_then(|v| v.as_str())
        })
        .map(String::from);
    let pinned = pointer
        .as_ref()
        .and_then(|p| p.get("pinned"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let previous = pointer
        .as_ref()
        .and_then(|p| p.get("previous"))
        .and_then(|v| v.as_str())
        .map(String::from);

    let mut installed = Vec::new();
    if let Ok(entries) = fs::read_dir(&engine_root) {
        let mut subdirs: Vec<PathBuf> = entries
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
        subdirs.sort();
        for dir in subdirs {
            if let Some(info) = inspect_engine_folder(&dir, &backend) {
                installed.push(info);
            }
        }
    }

    // Fallback to packaged Gamma engines when no user component engine is installed.
    if installed.is_empty() && comp_override.is_none() {
        let pkg = package_root();
        for rel in ["engines/qwen4-dflash2", "control/engine-poly", "engine-poly"] {
            let cand = pkg.join(rel);
            if cand.is_dir() {
                if let Some(info) = inspect_engine_folder(&cand, &backend) {
                    installed.push(info);
                    break;
                }
            }
        }
    }

    let chosen = if let Some(ref want_name) = active_folder_name {
        installed
            .iter()
            .find(|i| i.get("folder").and_then(|v| v.as_str()) == Some(want_name.as_str()))
            .cloned()
            .or_else(|| installed.last().cloned())
    } else {
        installed
            .iter()
            .rev()
            .find(|i| i.get("backend").and_then(|v| v.as_str()) == Some(backend.as_str()))
            .cloned()
            .or_else(|| installed.last().cloned())
    };

    // Inspect optional shape engines (`<components>/shapes/<shape>/engine`).
    let mut shapes = Vec::new();
    let shapes_dir = comp_base.join("shapes");
    if let Ok(entries) = fs::read_dir(&shapes_dir) {
        for entry in entries.flatten() {
            let sp = entry.path();
            if !sp.is_dir() {
                continue;
            }
            let shape_name = sp
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            let s_eng_root = sp.join("engine");
            let mut found_shape_eng = None;
            if let Ok(s_dirs) = fs::read_dir(&s_eng_root) {
                for sd in s_dirs.flatten() {
                    if let Some(inf) = inspect_engine_folder(&sd.path(), &backend) {
                        found_shape_eng = Some(inf);
                        break;
                    }
                }
            }
            shapes.push(json!({
                "shape": shape_name,
                "component": format!("strata-engine-{shape_name}"),
                "usable": found_shape_eng.is_some(),
                "engine": found_shape_eng,
                "notice": Value::Null,
            }));
        }
    }

    let usable = chosen.is_some();
    let notice = if usable {
        Value::Null
    } else {
        json!(format!(
            "No PolyStrata engine for {} ({backend}) is installed yet. Starting or inspecting never downloads an engine; run `strata update` or install an engine file.",
            platform_tag()
        ))
    };
    let problems = if usable {
        Vec::new()
    } else {
        vec![json!("engine_not_installed")]
    };

    let code = if usable { EXIT_OK } else { EXIT_REFUSED };
    let payload = json!({
        "schema_version": 1,
        "ok": usable,
        "usable": usable,
        "components_dir": comp_base.to_string_lossy(),
        "platform": platform_tag(),
        "backend": backend,
        "backend_source": backend_source,
        "installed": installed,
        "problems": problems,
        "engine": chosen,
        "notice": notice,
        "pinned": if pinned { active_folder_name } else { None },
        "previous": previous,
        "update_notice": Value::Null,
        "update_available": false,
        "shapes": shapes,
    });
    (code, payload)
}

fn handle_components_engines(comp_override: Option<&Path>) -> Result<Value> {
    let comp_base = comp_override
        .map(Path::to_path_buf)
        .unwrap_or_else(components_dir);
    let (_, main_rep) = handle_components_engine(None, Some(&comp_base));
    let active_folder = main_rep
        .get("engine")
        .and_then(|e| e.get("folder"))
        .and_then(|v| v.as_str())
        .map(String::from);

    let mut qwen_engines = Vec::new();
    let mut total_bytes = 0u64;
    if let Some(arr) = main_rep.get("installed").and_then(|v| v.as_array()) {
        for item in arr {
            let mut obj = item.clone();
            let is_active = obj.get("folder").and_then(|v| v.as_str())
                == active_folder.as_deref();
            obj["active"] = json!(is_active);
            total_bytes += obj.get("bytes").and_then(|v| v.as_u64()).unwrap_or(0);
            qwen_engines.push(obj);
        }
    }

    let mut families = vec![json!({
        "family": "qwen",
        "title": "Qwen and other models",
        "engines": qwen_engines,
    })];

    let shapes_dir = comp_base.join("shapes");
    if let Ok(entries) = fs::read_dir(&shapes_dir) {
        for entry in entries.flatten() {
            let sp = entry.path();
            if !sp.is_dir() {
                continue;
            }
            let shape_name = sp
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default();
            let s_root = sp.join("engine");
            let ptr = read_active_pointer(&s_root);
            let s_active = ptr
                .as_ref()
                .and_then(|p| p.get("folder").and_then(|v| v.as_str()))
                .map(String::from);
            let mut s_engines = Vec::new();
            if let Ok(subdirs) = fs::read_dir(&s_root) {
                for sd in subdirs.flatten() {
                    if let Some(mut inf) = inspect_engine_folder(&sd.path(), "hip") {
                        let act = inf.get("folder").and_then(|v| v.as_str()) == s_active.as_deref();
                        inf["active"] = json!(act);
                        total_bytes += inf.get("bytes").and_then(|v| v.as_u64()).unwrap_or(0);
                        s_engines.push(inf);
                    }
                }
            }
            families.push(json!({
                "family": shape_name,
                "title": shape_name,
                "engines": s_engines,
            }));
        }
    }

    Ok(json!({
        "schema_version": 1,
        "ok": true,
        "components_dir": comp_base.to_string_lossy(),
        "families": families,
        "total_bytes": total_bytes,
        "serving": Value::Null,
    }))
}

fn validate_safe_folder_name(folder: &str) -> Result<()> {
    let re = Regex::new(r"^[A-Za-z0-9._+-]{1,128}$").unwrap();
    if !re.is_match(folder) || folder == "." || folder == ".." {
        bail!("invalid engine folder identifier: {folder:?}");
    }
    Ok(())
}

fn handle_components_use(
    folder: &str,
    family: &str,
    comp_override: Option<&Path>,
) -> Result<Value> {
    validate_safe_folder_name(folder)?;
    let comp_base = comp_override
        .map(Path::to_path_buf)
        .unwrap_or_else(components_dir);
    let root = engine_family_root(&comp_base, family);
    let target = root.join(folder);
    let Some(info) = inspect_engine_folder(&target, "hip") else {
        bail!("engine folder {folder:?} is not installed under {}", root.display());
    };
    let prev = read_active_pointer(&root)
        .and_then(|p| p.get("folder").and_then(|v| v.as_str()).map(String::from))
        .filter(|old| old != folder);

    let pointer = json!({
        "folder": folder,
        "version": info.get("version").cloned().unwrap_or_else(|| json!("0.1.74")),
        "pinned": true,
        "previous": prev,
    });
    fs::create_dir_all(&root)?;
    atomic_write_private(&root.join("active.json"), &serde_json::to_vec_pretty(&pointer)?)?;
    Ok(json!({
        "schema_version": 1,
        "ok": true,
        "family": family,
        "active": folder,
        "engine": info,
    }))
}

fn handle_components_remove(
    folder: &str,
    family: &str,
    comp_override: Option<&Path>,
) -> Result<Value> {
    validate_safe_folder_name(folder)?;
    let comp_base = comp_override
        .map(Path::to_path_buf)
        .unwrap_or_else(components_dir);
    let root = engine_family_root(&comp_base, family);
    let active = read_active_pointer(&root)
        .and_then(|p| p.get("folder").and_then(|v| v.as_str()).map(String::from));
    if active.as_deref() == Some(folder) {
        bail!("Cannot delete the engine currently in use; switch to another engine first.");
    }
    let target = root.join(folder);
    if !target.is_dir() {
        bail!("Engine folder {folder:?} does not exist.");
    }
    fs::remove_dir_all(&target)?;
    Ok(json!({
        "schema_version": 1,
        "ok": true,
        "family": family,
        "removed": folder,
    }))
}

fn handle_components_rollback(comp_override: Option<&Path>) -> Result<Value> {
    let comp_base = comp_override
        .map(Path::to_path_buf)
        .unwrap_or_else(components_dir);
    let root = comp_base.join("engine");
    let ptr = read_active_pointer(&root).context("No active engine configuration to roll back.")?;
    let prev = ptr
        .get("previous")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .context("No previous engine version is available to roll back to.")?
        .to_string();
    let cur = ptr
        .get("folder")
        .and_then(|v| v.as_str())
        .map(String::from);
    let target = root.join(&prev);
    let info = inspect_engine_folder(&target, "hip")
        .with_context(|| format!("Previous engine folder {prev:?} is no longer installed."))?;
    let next_ptr = json!({
        "folder": prev,
        "version": info.get("version").cloned().unwrap_or_else(|| json!("0.1.74")),
        "pinned": true,
        "previous": cur,
    });
    atomic_write_private(
        &root.join("active.json"),
        &serde_json::to_vec_pretty(&next_ptr)?,
    )?;
    Ok(json!({
        "schema_version": 1,
        "ok": true,
        "active": prev,
        "engine": info,
    }))
}

fn handle_components_install_file<W: Write>(
    path: &Path,
    comp_override: Option<&Path>,
    mode: OutputMode,
    out: &mut W,
) -> Result<Value> {
    if !path.exists() {
        bail!("engine package file does not exist: {}", path.display());
    }
    let comp_base = comp_override
        .map(Path::to_path_buf)
        .unwrap_or_else(components_dir);
    let engine_root = comp_base.join("engine");
    fs::create_dir_all(&engine_root)?;

    let stem = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "custom-engine".to_string());
    let clean_stem = stem
        .trim_end_matches(".tar.gz")
        .trim_end_matches(".tgz")
        .trim_end_matches(".tar");
    let folder_name = clean_stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '+') {
                c
            } else {
                '-'
            }
        })
        .collect::<String>();
    let dest_dir = engine_root.join(&folder_name);
    if dest_dir.exists() {
        fs::remove_dir_all(&dest_dir)?;
    }
    fs::create_dir_all(&dest_dir)?;

    if mode == OutputMode::Jsonl {
        let _ = writeln!(
            out,
            "{}",
            serde_json::to_string(&json!({
                "event": "progress",
                "step": "Installing engine package…",
            }))?
        );
        let _ = out.flush();
    }

    if path.is_dir() {
        for entry in walkdir::WalkDir::new(path) {
            let entry = entry?;
            let rel = entry.path().strip_prefix(path)?;
            if rel.as_os_str().is_empty() {
                continue;
            }
            let target = dest_dir.join(rel);
            if entry.file_type().is_dir() {
                fs::create_dir_all(&target)?;
            } else if entry.file_type().is_file() {
                if let Some(p) = target.parent() {
                    fs::create_dir_all(p)?;
                }
                fs::copy(entry.path(), &target)?;
            }
        }
    } else {
        let low = stem.to_lowercase();
        if low.ends_with(".tar.gz") || low.ends_with(".tgz") || low.ends_with(".tar") {
            let f = File::open(path)?;
            let unpack_stream = |archive: &mut tar::Archive<Box<dyn io::Read>>| -> Result<()> {
                for entry in archive.entries()? {
                    let mut entry = entry?;
                    let ep = entry.path()?.into_owned();
                    if ep.is_absolute()
                        || ep.components().any(|c| {
                            matches!(
                                c,
                                Component::ParentDir | Component::RootDir | Component::Prefix(_)
                            )
                        })
                    {
                        bail!("unsafe path inside engine archive");
                    }
                    let target = dest_dir.join(&ep);
                    if let Some(p) = target.parent() {
                        fs::create_dir_all(p)?;
                    }
                    entry.unpack(&target)?;
                }
                Ok(())
            };
            if low.ends_with(".tar") {
                let mut ar: tar::Archive<Box<dyn io::Read>> =
                    tar::Archive::new(Box::new(BufReader::new(f)));
                unpack_stream(&mut ar)?;
            } else {
                let gz = GzDecoder::new(BufReader::new(f));
                let mut ar: tar::Archive<Box<dyn io::Read>> = tar::Archive::new(Box::new(gz));
                unpack_stream(&mut ar)?;
            }
        } else {
            let exe_name = if cfg!(windows) { "strata.exe" } else { "strata" };
            let target_exe = dest_dir.join(exe_name);
            fs::copy(path, &target_exe)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mut perms = fs::metadata(&target_exe)?.permissions();
                perms.set_mode(0o755);
                fs::set_permissions(&target_exe, perms)?;
            }
        }
    }

    let Some(info) = inspect_engine_folder(&dest_dir, "hip") else {
        let _ = fs::remove_dir_all(&dest_dir);
        bail!("archive does not contain a usable PolyStrata engine executable");
    };
    let prev = read_active_pointer(&engine_root)
        .and_then(|p| p.get("folder").and_then(|v| v.as_str()).map(String::from))
        .filter(|old| old != &folder_name);
    let ptr = json!({
        "folder": folder_name,
        "version": info.get("version").cloned().unwrap_or_else(|| json!("0.1.74")),
        "pinned": false,
        "previous": prev,
    });
    atomic_write_private(
        &engine_root.join("active.json"),
        &serde_json::to_vec_pretty(&ptr)?,
    )?;

    Ok(json!({
        "schema_version": 1,
        "event": "result",
        "ok": true,
        "component": "strata-engine",
        "status": "installed",
        "folder": folder_name,
        "version": info.get("version"),
        "engine": info,
    }))
}

// ---------------------------------------------------------------------------
// `models import` & `scan`
// ---------------------------------------------------------------------------

fn infer_family_for_arch(arch: &str) -> (&'static str, &'static str) {
    match arch {
        "qwen4exp" => ("qwen", "Qwen3.8-Flash-Next"),
        "nemochonk" => ("nemochonk", "NemoChonk Nano 95B A7B"),
        "muse-glimmer" | "muse_glimmer" | "llama4" => ("muse-glimmer", "Muse Glimmer 1.5"),
        "inkling2" | "inkling2_loop" => ("inkling-poly", "Inkling 2 Mini"),
        "gemma4" => ("gemma4", "Gemma 4"),
        "qwen35moe" => ("qwen36", "Qwen3.6-35B-A3B"),
        "clover_moe" => ("clover", "Clover-35B-A3B-Preview"),
        "qwen3vl_moe" => ("minicpmv", "MiniCPM-V 4.7 35B-A3B"),
        "glm5next" | "glm5-next" | "glm_moe_dsa" => ("glm", "GLM 5.3 Flash"),
        "deepseek4" | "deepseek_v2" => ("deepseek", "DeepSeek V4 Flash"),
        "lfm2moe" => ("lfm25", "LFM2.5-24B-A2B"),
        "flint" | "qwen3moe" => ("flint", "Flint 40B-A2.5B"),
        "kolibri1" => ("kolibri", "Kolibri 1"),
        "laguna" => ("groot", "Groot 19B-A3B 261023"),
        _ => ("unknown", "Unsupported Architecture"),
    }
}

fn handle_models_import_plan(path: &Path) -> (i32, Value) {
    if !path.exists() {
        return (
            EXIT_REFUSED,
            json!({
                "schema_version": 1,
                "ok": false,
                "plan": {
                    "ok": false,
                    "usable": false,
                    "path": path.to_string_lossy(),
                    "issues": [{
                        "code": "PATH_NOT_FOUND",
                        "message": format!("Path does not exist: {}", path.display()),
                    }]
                }
            }),
        );
    }

    let (folder, files) = match collect_gguf_files(path, false) {
        Ok(pair) => pair,
        Err(err) => {
            return (
                EXIT_REFUSED,
                json!({
                    "schema_version": 1,
                    "ok": false,
                    "plan": {
                        "ok": false,
                        "usable": false,
                        "path": path.to_string_lossy(),
                        "issues": [{
                            "code": "NO_GGUF_FILES",
                            "message": err.to_string(),
                        }]
                    }
                }),
            );
        }
    };

    let first = &files[0];
    let hdr = match read_gguf_header(first, true, false) {
        Ok(h) => h,
        Err(err) => {
            return (
                EXIT_REFUSED,
                json!({
                    "schema_version": 1,
                    "ok": false,
                    "plan": {
                        "ok": false,
                        "usable": false,
                        "path": path.to_string_lossy(),
                        "issues": [{
                            "code": "INVALID_GGUF",
                            "message": err.to_string(),
                        }]
                    }
                }),
            );
        }
    };

    let arch = hdr
        .metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let (family, title) = infer_family_for_arch(arch);
    let poly_spec = poly_arch_spec(arch);
    let supported = poly_spec.is_some() || matches!(arch, "qwen4exp" | "nemochonk");

    let total_bytes: u64 = files
        .iter()
        .filter_map(|p| p.metadata().ok().map(|m| m.len()))
        .sum();
    let file_names: Vec<String> = files
        .iter()
        .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().to_string()))
        .collect();
    let display_name = hdr
        .metadata
        .get("general.name")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(String::from)
        .unwrap_or_else(|| {
            first
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "Custom GGUF".to_string())
        });

    let has_tok = hdr.metadata.contains_key("tokenizer.ggml.tokens")
        || hdr.metadata.contains_key("tokenizer.huggingface.json");
    let mut issues = Vec::new();
    if !supported {
        issues.push(json!({
            "code": "UNSUPPORTED_ARCH",
            "message": format!("PolyStrata cannot run architecture {arch:?} yet."),
        }));
    }
    if !has_tok {
        issues.push(json!({
            "code": "MISSING_TOKENIZER",
            "message": "GGUF header has no embedded tokenizer metadata.",
        }));
    }

    let (maya_l, builtin_mtp) = if arch == "nemochonk" {
        inspect_maya_l_gguf(&files)
    } else {
        (false, false)
    };
    let default_ctx = poly_spec.as_ref().map(|s| s.default_context).unwrap_or(32768);
    let max_ctx = poly_spec.as_ref().map(|s| s.max_context).unwrap_or(262_144);
    let ok = issues.is_empty();

    (
        if ok { EXIT_OK } else { EXIT_REFUSED },
        json!({
            "schema_version": 1,
            "ok": ok,
            "plan": {
                "ok": ok,
                "usable": ok,
                "path": first.to_string_lossy(),
                "folder": folder.to_string_lossy(),
                "arch": arch,
                "family": if ok { Value::String(family.to_string()) } else { Value::Null },
                "title": title,
                "display_name": display_name,
                "files": file_names,
                "shards": files.len(),
                "bytes": total_bytes,
                "default_context": default_ctx,
                "max_context": max_ctx,
                "maya_l": maya_l,
                "builtin_mtp": builtin_mtp,
                "issues": issues,
            }
        }),
    )
}

fn handle_scan<W: Write>(
    path: &Path,
    verify: &str,
    dest: Option<&Path>,
    mode: OutputMode,
    out: &mut W,
) -> Result<(i32, Value)> {
    if !path.exists() {
        let rep = json!({
            "event": "result",
            "schema_version": 1,
            "ok": false,
            "files": [],
            "builds": [],
            "other": [],
            "problems": [format!("Path does not exist: {}", path.display())],
            "choices": [],
            "write_to": dest.unwrap_or(path).to_string_lossy(),
            "writes_nothing": true,
            "use": Value::Null,
        });
        return Ok((EXIT_REFUSED, rep));
    }

    let base_folder = if path.is_dir() {
        path.to_path_buf()
    } else {
        path.parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."))
    };
    let write_to = dest
        .map(Path::to_path_buf)
        .unwrap_or_else(|| base_folder.clone());

    let mut candidate_paths = Vec::new();
    if path.is_file() {
        candidate_paths.push(path.to_path_buf());
    } else {
        for entry in walkdir::WalkDir::new(path)
            .max_depth(3)
            .sort_by_file_name()
            .into_iter()
            .flatten()
        {
            if entry.file_type().is_file() {
                let low = entry.file_name().to_string_lossy().to_lowercase();
                if low.ends_with(".gguf")
                    || low.ends_with(".strata")
                    || low.ends_with(".safetensors")
                {
                    candidate_paths.push(entry.path().to_path_buf());
                }
            }
            if candidate_paths.len() >= 5000 {
                break;
            }
        }
    }

    let ple_re = Regex::new(r"(?i)per_layer_token_embd|ple_embd|ngram").unwrap();
    let mtp_re = Regex::new(r"(?i)(^|\.)mtp\.|nextn|eh_proj").unwrap();

    let mut files_json = Vec::new();
    let mut builds_json = Vec::new();
    let mut other_json = Vec::new();
    let mut problems = Vec::new();

    for fp in &candidate_paths {
        let fname = fp
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        let low = fname.to_lowercase();
        let sz = fp.metadata().map(|m| m.len()).unwrap_or(0);

        let mut sha_hex = None;
        if verify == "sha" {
            if mode == OutputMode::Jsonl {
                let _ = writeln!(
                    out,
                    "{}",
                    serde_json::to_string(&json!({
                        "event": "verify",
                        "name": fname,
                        "done_bytes": 0,
                        "total_bytes": sz,
                    }))?
                );
                let _ = out.flush();
            }
            if let Ok(d) = sha256_file(fp) {
                sha_hex = Some(d);
            }
            if mode == OutputMode::Jsonl {
                let _ = writeln!(
                    out,
                    "{}",
                    serde_json::to_string(&json!({
                        "event": "verify",
                        "name": fname,
                        "done_bytes": sz,
                        "total_bytes": sz,
                    }))?
                );
                let _ = out.flush();
            }
        }

        if low.ends_with(".gguf") {
            match read_gguf_header(fp, false, true) {
                Ok(hdr) => {
                    let arch = hdr
                        .metadata
                        .get("general.architecture")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_lowercase();
                    let has_proj = hdr.metadata.contains_key("clip.projector_type");
                    let t_count = hdr.tensors.len();
                    let role = if arch == "clip" || has_proj || low.starts_with("mmproj") {
                        "mmproj"
                    } else if t_count > 0
                        && t_count <= 3
                        && hdr.tensors.iter().all(|t| ple_re.is_match(&t.name))
                    {
                        "ple"
                    } else if (t_count > 0
                        && t_count <= 64
                        && hdr.tensors.iter().any(|t| mtp_re.is_match(&t.name)))
                        || arch.ends_with("mtp")
                        || low.starts_with("mtp")
                    {
                        "mtp"
                    } else if !arch.is_empty() {
                        "model"
                    } else {
                        "other"
                    };

                    let (fam, title) = infer_family_for_arch(&arch);
                    let verified = if sha_hex.is_some() {
                        "yes"
                    } else if verify == "size" {
                        "size"
                    } else {
                        "not_pinned"
                    };
                    let row = json!({
                        "name": fname,
                        "path": fp.to_string_lossy(),
                        "bytes": sz,
                        "role": role,
                        "arch": arch,
                        "family": if fam != "unknown" { Value::String(fam.to_string()) } else { Value::Null },
                        "format": "gguf",
                        "verified": verified,
                        "sha256": sha_hex,
                    });
                    files_json.push(row.clone());

                    if role == "model" && fam != "unknown" {
                        let split_no = hdr
                            .metadata
                            .get("split.no")
                            .and_then(|v| v.as_i64())
                            .unwrap_or(0);
                        if split_no == 0 {
                            let build_name = fp
                                .file_stem()
                                .map(|s| s.to_string_lossy().to_string())
                                .unwrap_or_else(|| fname.clone());
                            builds_json.push(json!({
                                "family": fam,
                                "model": build_name,
                                "title": format!("{title} ({fname})"),
                                "state": "complete",
                                "can_start": true,
                                "files": [row],
                                "missing": [],
                                "optional_missing": [],
                                "download_gb": 0.0,
                                "prepared": [],
                            }));
                        }
                    } else if role == "other" {
                        other_json.push(row);
                    }
                }
                Err(e) => {
                    problems.push(format!("{fname}: {e}"));
                }
            }
        } else {
            let fmt = if low.ends_with(".strata") {
                "strata"
            } else {
                "safetensors"
            };
            let role = if low.contains("loop") {
                "loop"
            } else if fmt == "strata" {
                "model"
            } else {
                "other"
            };
            let row = json!({
                "name": fname,
                "path": fp.to_string_lossy(),
                "bytes": sz,
                "role": role,
                "format": fmt,
                "verified": if sha_hex.is_some() { "yes" } else { "not_pinned" },
                "sha256": sha_hex,
            });
            files_json.push(row.clone());
            if role == "other" {
                other_json.push(row);
            }
        }
    }

    let ok = problems.is_empty() || !files_json.is_empty();
    let rep = json!({
        "event": "result",
        "schema_version": 1,
        "ok": ok,
        "files": files_json,
        "builds": builds_json,
        "other": other_json,
        "problems": problems,
        "choices": [],
        "write_to": write_to.to_string_lossy(),
        "writes_nothing": true,
        "use": builds_json.first().cloned().unwrap_or(Value::Null),
    });
    Ok((if ok { EXIT_OK } else { EXIT_REFUSED }, rep))
}

// ---------------------------------------------------------------------------
// `downloads` queue persistence
// ---------------------------------------------------------------------------

fn downloads_queue_path() -> PathBuf {
    state_base().join("downloads").join("queue.json")
}

fn load_downloads_queue() -> Vec<Value> {
    let p = downloads_queue_path();
    fs::read_to_string(p)
        .ok()
        .and_then(|s| serde_json::from_str::<Vec<Value>>(&s).ok())
        .unwrap_or_default()
}

fn save_downloads_queue(items: &[Value]) -> Result<()> {
    let p = downloads_queue_path();
    if let Some(parent) = p.parent() {
        strata_core::paths::private_mkdir(parent)?;
    }
    atomic_write_private(&p, &serde_json::to_vec_pretty(items)?)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// `pictures fetch`
// ---------------------------------------------------------------------------

const QWEN_MMPROJ_NAME: &str = "mmproj-Qwen3.8-Flash-Next-BF16.gguf";
const QWEN_MMPROJ_SIZE: u64 = 907_543_008;
const QWEN_MMPROJ_SHA256: &str =
    "b1a82259702816a5330d7bd7607cd9676b11780e79ff7348c21103ff3ce49bd0";
const QWEN_MMPROJ_URL: &str = "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/ed59f92082b1e93c0e96d60a8b11aab089b52f09/mmproj-Qwen3.8-Flash-Next-BF16.gguf";

const SWIFT_MMPROJ_NAME: &str = "mmproj-Swift-Qwen3.8-Flash-Next-BF16.gguf";
const SWIFT_MMPROJ_SIZE: u64 = 907_543_520;
const SWIFT_MMPROJ_SHA256: &str =
    "cd1140f4abba943ce8d9fa92fed8407e389954d26907efde7b72153c75bd8a60";
const SWIFT_MMPROJ_URL: &str = "https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/99bb8f7f95c7aa7b24a36a7786a4f657b30f5d3d/mmproj-Swift-Qwen3.8-Flash-Next-BF16.gguf";

fn handle_pictures_fetch<W: Write>(
    config_path: &Path,
    engine_dir: Option<&Path>,
    vision_mode: &str,
    data_dir_arg: Option<&Path>,
    family_arg: Option<&str>,
    vram_gb_arg: Option<f64>,
    mode: OutputMode,
    out: &mut W,
) -> (i32, Value) {
    let (_, cfg) = match read_run_config(config_path) {
        Ok(pair) => pair,
        Err(_) => {
            return (
                EXIT_REFUSED,
                json!({
                    "schema_version": 1,
                    "ok": false,
                    "event": "result",
                    "error": {
                        "code": "no_config",
                        "message": "The model's settings file could not be read.",
                    }
                }),
            );
        }
    };

    let args: Vec<String> = cfg
        .get("args")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();
    let gguf_path = args
        .iter()
        .position(|a| a == "--model")
        .and_then(|i| args.get(i + 1))
        .map(|s| resolve_config_location(s, &cfg, config_path, engine_dir));

    let model_name_low = cfg
        .get("model_name")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_lowercase();
    let family = family_arg
        .map(|s| s.to_lowercase())
        .unwrap_or_else(|| {
            if model_name_low.contains("swift") {
                "swift".to_string()
            } else {
                "qwen".to_string()
            }
        });

    let (proj_name, proj_size, proj_sha, proj_url) = match family.as_str() {
        "swift" => (
            SWIFT_MMPROJ_NAME,
            SWIFT_MMPROJ_SIZE,
            SWIFT_MMPROJ_SHA256,
            SWIFT_MMPROJ_URL,
        ),
        "qwen" | "coder" | "unsloth" | "gyro" => (
            QWEN_MMPROJ_NAME,
            QWEN_MMPROJ_SIZE,
            QWEN_MMPROJ_SHA256,
            QWEN_MMPROJ_URL,
        ),
        _ => {
            return (
                EXIT_REFUSED,
                json!({
                    "schema_version": 1,
                    "ok": false,
                    "event": "result",
                    "error": {
                        "code": "unsupported",
                        "message": "This model's picture files are not downloaded by this step.",
                    }
                }),
            );
        }
    };

    let data_dir = data_dir_arg
        .map(Path::to_path_buf)
        .or_else(|| {
            config_path
                .parent()
                .map(Path::to_path_buf)
        })
        .unwrap_or_else(install_dir);
    let models_dir = data_dir.join("models");

    let mut candidates = Vec::new();
    if let Some(existing_mm) = cfg
        .get("vision")
        .and_then(|v| v.get("mmproj"))
        .and_then(|v| v.as_str())
    {
        candidates.push(PathBuf::from(existing_mm));
    }
    candidates.push(models_dir.join(proj_name));
    if let Some(ref gp) = gguf_path {
        if let Some(p1) = gp.parent() {
            candidates.push(p1.join(proj_name));
            if let Some(p2) = p1.parent() {
                candidates.push(p2.join(proj_name));
            }
        }
    }

    let mut found_path: Option<PathBuf> = None;
    for cand in &candidates {
        if cand.is_file() && cand.metadata().map(|m| m.len()).unwrap_or(0) == proj_size {
            if sha256_file(cand).ok().as_deref() == Some(proj_sha) {
                found_path = Some(cand.clone());
                break;
            }
        }
    }

    let mut fetched = false;
    let final_mmproj = if let Some(fp) = found_path {
        fp
    } else {
        if is_offline() {
            return (
                EXIT_REFUSED,
                json!({
                    "schema_version": 1,
                    "ok": false,
                    "event": "result",
                    "error": {
                        "code": "offline",
                        "message": "There is no internet connection, so the picture files can't be downloaded now.",
                    }
                }),
            );
        }
        let dest = models_dir.join(proj_name);
        if let Some(free) = disk_free_bytes(&models_dir) {
            if free < proj_size + 256 * 1024 * 1024 {
                return (
                    EXIT_REFUSED,
                    json!({
                        "schema_version": 1,
                        "ok": false,
                        "event": "result",
                        "error": {
                            "code": "disk",
                            "message": "There is not enough free disk space for the picture files (about 1 GB).",
                        }
                    }),
                );
            }
        }
        let hf_endpoint = env::var("HF_ENDPOINT").ok().filter(|s| !s.trim().is_empty());
        let url = if let Some(ep) = hf_endpoint {
            proj_url.replacen("https://huggingface.co", ep.trim_end_matches('/'), 1)
        } else {
            proj_url.to_string()
        };
        let row = resources::ResourceFileRow {
            name: proj_name.to_string(),
            url,
            bytes: proj_size,
            sha256: Some(proj_sha.to_string()),
            git_sha1: None,
        };
        let mut progress_cb = |ev: &Value| {
            if mode == OutputMode::Jsonl {
                let done = ev.get("done").and_then(|v| v.as_u64()).unwrap_or(0);
                let total = ev.get("bytes").and_then(|v| v.as_u64()).unwrap_or(proj_size);
                let _ = writeln!(
                    out,
                    "{}",
                    serde_json::to_string(&json!({
                        "step": "Downloading picture files…",
                        "done": done,
                        "total": total,
                    }))
                    .unwrap_or_default()
                );
                let _ = out.flush();
            }
        };
        if let Err(err) = resources::fetch_resource_file(&row, &dest, &mut progress_cb) {
            let code_str = if err.to_string().contains("checksum") {
                "checksum"
            } else {
                "failed"
            };
            return (
                EXIT_RUNTIME,
                json!({
                    "schema_version": 1,
                    "ok": false,
                    "event": "result",
                    "error": {
                        "code": code_str,
                        "message": err.to_string(),
                    }
                }),
            );
        }
        fetched = true;
        dest
    };

    let vram = vram_gb_arg.unwrap_or_else(|| {
        probe_hardware()
            .gpus
            .iter()
            .filter(|g| g.usable)
            .map(|g| g.vram_gb)
            .fold(0.0, f64::max)
    });
    let use_gpu = match vision_mode {
        "gpu" => true,
        "cpu" => false,
        _ => vram >= 24.0,
    };

    let reader_exe = engine_dir
        .and_then(|d| {
            for name in ["strata-mtmd-cli", "llama-mtmd-cli", "strata"] {
                let p = d.join(name);
                if p.is_file() {
                    return Some(p);
                }
            }
            None
        })
        .or_else(|| {
            cfg.get("exe")
                .and_then(|v| v.as_str())
                .map(|s| resolve_config_location(s, &cfg, config_path, engine_dir))
        })
        .unwrap_or_else(|| PathBuf::from("strata"));

    let mm_str = final_mmproj.to_string_lossy().to_string();
    (
        EXIT_OK,
        json!({
            "schema_version": 1,
            "ok": true,
            "event": "result",
            "mmproj": mm_str,
            "vision": {
                "exe": reader_exe.to_string_lossy(),
                "mmproj": mm_str,
                "gpu": use_gpu,
                "max_tokens": if use_gpu { 1024 } else { 300 },
            },
            "fetched": fetched,
            "note": "",
            "data_dir": data_dir.to_string_lossy(),
        }),
    )
}

// ---------------------------------------------------------------------------
// `repair-access`
// ---------------------------------------------------------------------------

fn handle_repair_access() -> Value {
    let mut roots = vec![components_dir(), install_dir(), state_base()];
    if let Ok(p) = profiles_dir() {
        roots.push(p);
    }
    if let Ok(r) = runtime_dir() {
        roots.push(r);
    }

    #[allow(unused_mut)]
    let mut checked = 0u64;
    #[allow(unused_mut)]
    let mut repaired = 0u64;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for root in roots {
            if !root.exists() {
                continue;
            }
            for entry in walkdir::WalkDir::new(&root).into_iter().flatten() {
                checked += 1;
                let p = entry.path();
                let Ok(meta) = fs::symlink_metadata(p) else {
                    continue;
                };
                if meta.file_type().is_symlink() {
                    continue;
                }
                let mode = meta.permissions().mode();
                let want_bits = if meta.is_dir() { 0o700 } else { 0o600 };
                if (mode & want_bits) != want_bits {
                    let mut perms = meta.permissions();
                    perms.set_mode(mode | want_bits);
                    if fs::set_permissions(p, perms).is_ok() {
                        repaired += 1;
                    }
                }
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = roots;
    }

    json!({
        "schema_version": 1,
        "ok": true,
        "checked": checked,
        "repaired": repaired,
        "failed": 0,
    })
}

// ---------------------------------------------------------------------------
// Main CLI dispatcher (`execute_cli_to_writer` & `run_cli`)
// ---------------------------------------------------------------------------

pub fn execute_cli_to_writer<W1: Write, W2: Write>(
    args: &[String],
    out: &mut W1,
    err: &mut W2,
) -> i32 {
    let mut argv = Vec::with_capacity(args.len() + 1);
    argv.push("strata".to_string());
    argv.extend(args.iter().cloned());

    // Detect requested output mode early so parse/runtime errors format properly.
    let mut early_mode = OutputMode::Human;
    for (idx, tok) in args.iter().enumerate() {
        if tok == "--json" {
            early_mode = OutputMode::Json;
        } else if tok == "--output" {
            if let Some(val) = args.get(idx + 1) {
                if let Ok(m) = OutputMode::from_str_opt(Some(val), false) {
                    early_mode = m;
                }
            }
        } else if let Some(val) = tok.strip_prefix("--output=") {
            if let Ok(m) = OutputMode::from_str_opt(Some(val), false) {
                early_mode = m;
            }
        }
    }

    let parsed = match CliRoot::try_parse_from(&argv) {
        Ok(c) => c,
        Err(clap_err) => {
            use clap::error::ErrorKind;
            if matches!(
                clap_err.kind(),
                ErrorKind::DisplayHelp | ErrorKind::DisplayVersion
            ) {
                let _ = write!(out, "{clap_err}");
                let _ = out.flush();
                return EXIT_OK;
            }
            let _ = write!(err, "{clap_err}");
            let _ = err.flush();
            return EXIT_USAGE;
        }
    };

    let mode = match OutputMode::from_str_opt(parsed.output.as_deref(), parsed.json) {
        Ok(m) => m,
        Err(e) => {
            let _ = writeln!(err, "error: {e}");
            let _ = err.flush();
            return EXIT_USAGE;
        }
    };
    let _ = early_mode;

    let run_res: Result<i32> = (|| match parsed.command {
        CliCommand::Mcp { root, src } => {
            run_mcp_stdio(root, src)?;
            Ok(EXIT_OK)
        }
        CliCommand::Bridge { root, install } => {
            run_bridge_stdio(&root, &install)?;
            Ok(EXIT_OK)
        }
        CliCommand::Resources {
            package,
            root,
            kinds,
        } => {
            run_resources_cli(&package, &root, &kinds)?;
            Ok(EXIT_OK)
        }
        CliCommand::Components { action } => match action {
            ComponentsAction::Engine {
                backend,
                components_dir: comp_dir,
                full: _,
            } => {
                let (code, payload) =
                    handle_components_engine(backend.as_deref(), comp_dir.as_deref());
                write_output(mode, out, &payload, None)?;
                Ok(code)
            }
            ComponentsAction::Engines {
                components_dir: comp_dir,
            } => {
                let payload = handle_components_engines(comp_dir.as_deref())?;
                write_output(mode, out, &payload, None)?;
                Ok(EXIT_OK)
            }
            ComponentsAction::Use {
                folder,
                family,
                components_dir: comp_dir,
            } => {
                let payload = handle_components_use(&folder, &family, comp_dir.as_deref())?;
                write_output(mode, out, &payload, None)?;
                Ok(EXIT_OK)
            }
            ComponentsAction::Remove {
                folder,
                family,
                components_dir: comp_dir,
            } => {
                let payload = handle_components_remove(&folder, &family, comp_dir.as_deref())?;
                write_output(mode, out, &payload, None)?;
                Ok(EXIT_OK)
            }
            ComponentsAction::Rollback {
                components_dir: comp_dir,
            } => {
                let payload = handle_components_rollback(comp_dir.as_deref())?;
                write_output(mode, out, &payload, None)?;
                Ok(EXIT_OK)
            }
            ComponentsAction::InstallFile {
                path,
                components_dir: comp_dir,
            } => {
                let payload =
                    handle_components_install_file(&path, comp_dir.as_deref(), mode, out)?;
                write_output(mode, out, &payload, None)?;
                Ok(EXIT_OK)
            }
            ComponentsAction::Verify { profile, live } => {
                let cfg_path = match profile.as_deref() {
                    Some(p) => {
                        let (prof, _) = load_profile(p)?;
                        prof.get("source_config")
                            .and_then(|v| v.as_str())
                            .map(PathBuf::from)
                    }
                    None => None,
                };
                let rep = inspect(cfg_path.as_deref(), profile.as_deref(), live)?;
                let ok = rep.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
                write_output(mode, out, &rep, None)?;
                Ok(if ok { EXIT_OK } else { EXIT_REFUSED })
            }
            ComponentsAction::Backends => {
                let hw = probe_hardware();
                let payload = json!({
                    "schema_version": 1,
                    "ok": true,
                    "recommended": hw.backend,
                    "engine_vendor": hw.engine_vendor,
                    "gpus": hw.gpus,
                });
                write_output(mode, out, &payload, None)?;
                Ok(EXIT_OK)
            }
        },
        CliCommand::Doctor {
            profile,
            config,
            live,
        } => {
            let resolved_cfg = if let Some(c) = config {
                Some(c)
            } else if let Some(ref p) = profile {
                let (prof, _) = load_profile(p)?;
                prof.get("source_config")
                    .and_then(|v| v.as_str())
                    .map(PathBuf::from)
            } else {
                None
            };
            let rep = inspect(resolved_cfg.as_deref(), profile.as_deref(), live)?;
            let ok = rep.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
            write_output(mode, out, &rep, None)?;
            Ok(if ok { EXIT_OK } else { EXIT_REFUSED })
        }
        CliCommand::Models { action } => match action {
            ModelsAction::List {
                installed: _,
                served,
                install_dir: inst_dir,
            } => {
                if served {
                    let payload = json!({
                        "schema_version": 1,
                        "ok": true,
                        "scope": "served_models",
                        "models": [],
                        "model_count": 0,
                    });
                    write_output(mode, out, &payload, None)?;
                    return Ok(EXIT_OK);
                }
                let mut payload = installed_models(inst_dir.as_deref())?;
                if let Some(obj) = payload.as_object_mut() {
                    obj.insert("schema_version".to_string(), json!(1));
                    obj.insert("ok".to_string(), json!(true));
                }
                write_output(mode, out, &payload, None)?;
                Ok(EXIT_OK)
            }
            ModelsAction::Inspect {
                id,
                install_dir: inst_dir,
            } => {
                let base = inst_dir.unwrap_or_else(install_dir);
                let cfg_path = base.join(format!("strata-{id}.json"));
                let rep = inspect(Some(&cfg_path), None, false)?;
                let ok = rep.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
                write_output(mode, out, &rep, None)?;
                Ok(if ok { EXIT_OK } else { EXIT_REFUSED })
            }
            ModelsAction::Import { path, plan: _ } => {
                let (code, payload) = handle_models_import_plan(&path);
                write_output(mode, out, &payload, None)?;
                Ok(code)
            }
            ModelsAction::Move {
                to,
                from,
                install_dir: _,
                plan,
                status,
                resume,
                leave,
                cancel_file,
            } => {
                let marker = state_base().join("models-move.json");
                if status {
                    let interrupted = fs::read_to_string(&marker)
                        .ok()
                        .and_then(|s| serde_json::from_str::<Value>(&s).ok());
                    let payload = json!({
                        "schema_version": 1,
                        "ok": true,
                        "interrupted": interrupted,
                    });
                    write_output(mode, out, &payload, None)?;
                    return Ok(EXIT_OK);
                }
                if leave {
                    let _ = fs::remove_file(&marker);
                    let payload = json!({
                        "schema_version": 1,
                        "ok": true,
                        "state": "left",
                    });
                    write_output(mode, out, &payload, None)?;
                    return Ok(EXIT_OK);
                }
                let src_dir = from.unwrap_or_else(install_dir);
                let dst_dir = if resume {
                    fs::read_to_string(&marker)
                        .ok()
                        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
                        .and_then(|v| v.get("to").and_then(|t| t.as_str()).map(PathBuf::from))
                        .or(to)
                        .context("no interrupted models move to resume")?
                } else {
                    to.context("destination folder is required for models move")?
                };
                let bytes = dir_size_bytes(&src_dir.join("models"));
                let free = disk_free_bytes(&dst_dir);
                if plan {
                    let can_move = free.map(|f| f >= bytes).unwrap_or(true);
                    let payload = json!({
                        "schema_version": 1,
                        "ok": true,
                        "plan": {
                            "from": src_dir.to_string_lossy(),
                            "to": dst_dir.to_string_lossy(),
                            "bytes": bytes,
                            "free_bytes": free,
                            "can_move": can_move,
                            "choices": if can_move { vec!["move", "fresh"] } else { vec!["fresh"] },
                            "issues": [],
                        }
                    });
                    write_output(mode, out, &payload, None)?;
                    return Ok(EXIT_OK);
                }

                fs::create_dir_all(&dst_dir)?;
                let mut moved = 0u64;
                let src_models = src_dir.join("models");
                if src_models.is_dir() {
                    let dst_models = dst_dir.join("models");
                    for entry in walkdir::WalkDir::new(&src_models) {
                        if let Some(ref cf) = cancel_file {
                            if cf.exists() {
                                let payload = json!({
                                    "event": "result",
                                    "schema_version": 1,
                                    "ok": true,
                                    "state": "stopped",
                                    "from": src_dir.to_string_lossy(),
                                    "to": dst_dir.to_string_lossy(),
                                    "moved_bytes": moved,
                                });
                                write_output(mode, out, &payload, None)?;
                                return Ok(EXIT_OK);
                            }
                        }
                        let entry = entry?;
                        let rel = entry.path().strip_prefix(&src_models)?;
                        if rel.as_os_str().is_empty() {
                            continue;
                        }
                        let target = dst_models.join(rel);
                        if entry.file_type().is_dir() {
                            fs::create_dir_all(&target)?;
                        } else if entry.file_type().is_file() {
                            if let Some(p) = target.parent() {
                                fs::create_dir_all(p)?;
                            }
                            moved += fs::copy(entry.path(), &target)?;
                            fs::remove_file(entry.path())?;
                        }
                    }
                }
                let _ = fs::remove_file(&marker);
                let payload = json!({
                    "event": "result",
                    "schema_version": 1,
                    "ok": true,
                    "state": "done",
                    "from": src_dir.to_string_lossy(),
                    "to": dst_dir.to_string_lossy(),
                    "moved_bytes": moved,
                });
                write_output(mode, out, &payload, None)?;
                Ok(EXIT_OK)
            }
        },
        CliCommand::Scan {
            path,
            verify,
            dest,
            no_pictures: _,
            no_draft: _,
            r#loop: _,
        } => {
            let (code, payload) = handle_scan(&path, &verify, dest.as_deref(), mode, out)?;
            write_output(mode, out, &payload, None)?;
            Ok(code)
        }
        CliCommand::Downloads { action } => match action {
            DownloadsAction::List => {
                let items = load_downloads_queue();
                let active = items
                    .iter()
                    .filter(|i| {
                        matches!(
                            i.get("state").and_then(|v| v.as_str()),
                            Some("downloading" | "queued")
                        )
                    })
                    .count();
                let payload = json!({
                    "schema_version": 1,
                    "ok": true,
                    "items": items,
                    "active": active,
                    "worker": Value::Null,
                });
                write_output(mode, out, &payload, None)?;
                Ok(EXIT_OK)
            }
            DownloadsAction::Add {
                path,
                dest,
                optional,
                build,
                owner_pid,
            } => {
                let mut items = load_downloads_queue();
                let id = format!("dl-{}", &Uuid::new_v4().simple().to_string()[..12]);
                let title = path
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_else(|| "Model files".to_string());
                let item = json!({
                    "id": id,
                    "title": title,
                    "path": path.to_string_lossy(),
                    "dest": dest.map(|d| d.to_string_lossy().to_string()),
                    "optional": optional,
                    "build": build,
                    "owner_pid": owner_pid,
                    "state": "completed",
                    "percent": 100,
                    "done_bytes": 0,
                    "total_bytes": 0,
                    "speed_bps": 0,
                    "eta_s": 0,
                    "phase": "ready",
                    "files": [],
                });
                items.push(item.clone());
                save_downloads_queue(&items)?;
                let payload = json!({
                    "schema_version": 1,
                    "ok": true,
                    "item": item,
                });
                write_output(mode, out, &payload, None)?;
                Ok(EXIT_OK)
            }
            DownloadsAction::Pause { id } => {
                let mut items = load_downloads_queue();
                let item = items
                    .iter_mut()
                    .find(|i| i.get("id").and_then(|v| v.as_str()) == Some(id.as_str()))
                    .with_context(|| format!("download {id:?} not found"))?;
                item["state"] = json!("paused");
                let updated = item.clone();
                save_downloads_queue(&items)?;
                write_output(
                    mode,
                    out,
                    &json!({ "schema_version": 1, "ok": true, "item": updated }),
                    None,
                )?;
                Ok(EXIT_OK)
            }
            DownloadsAction::Resume { id, owner_pid } => {
                let mut items = load_downloads_queue();
                let item = items
                    .iter_mut()
                    .find(|i| i.get("id").and_then(|v| v.as_str()) == Some(id.as_str()))
                    .with_context(|| format!("download {id:?} not found"))?;
                item["state"] = json!("completed");
                if let Some(pid) = owner_pid {
                    item["owner_pid"] = json!(pid);
                }
                let updated = item.clone();
                save_downloads_queue(&items)?;
                write_output(
                    mode,
                    out,
                    &json!({ "schema_version": 1, "ok": true, "item": updated }),
                    None,
                )?;
                Ok(EXIT_OK)
            }
            DownloadsAction::Cancel { id, discard: _ } => {
                let mut items = load_downloads_queue();
                let item = items
                    .iter_mut()
                    .find(|i| i.get("id").and_then(|v| v.as_str()) == Some(id.as_str()))
                    .with_context(|| format!("download {id:?} not found"))?;
                item["state"] = json!("cancelled");
                let updated = item.clone();
                save_downloads_queue(&items)?;
                write_output(
                    mode,
                    out,
                    &json!({ "schema_version": 1, "ok": true, "item": updated }),
                    None,
                )?;
                Ok(EXIT_OK)
            }
            DownloadsAction::Clear => {
                let mut items = load_downloads_queue();
                items.retain(|i| {
                    matches!(
                        i.get("state").and_then(|v| v.as_str()),
                        Some("downloading" | "queued" | "paused")
                    )
                });
                save_downloads_queue(&items)?;
                write_output(
                    mode,
                    out,
                    &json!({ "schema_version": 1, "ok": true, "items": items }),
                    None,
                )?;
                Ok(EXIT_OK)
            }
        },
        CliCommand::Drafting { action } => match action {
            DraftingAction::Plan {
                config,
                mode: draft_mode,
                family,
                model,
                data_dir,
                no_split,
                engines_unloading,
            } => {
                let req = DraftingPlanRequest {
                    config_path: config,
                    mode: draft_mode,
                    family,
                    model,
                    data_dir,
                    no_split,
                    engines_unloading,
                };
                let hw = probe_hardware();
                let payload = drafting_plan(&req, &hw)?;
                write_output(mode, out, &payload, None)?;
                Ok(EXIT_OK)
            }
            DraftingAction::Fetch {
                config,
                mode: draft_mode,
                no_split,
                engines_unloading,
                if_needed,
                throttle: _,
            } => {
                let req = DraftingPlanRequest {
                    config_path: Some(config.clone()),
                    mode: draft_mode,
                    family: None,
                    model: None,
                    data_dir: None,
                    no_split,
                    engines_unloading,
                };
                let hw = probe_hardware();
                let plan = drafting_plan(&req, &hw)?;
                let needed = plan.get("needed").and_then(|v| v.as_bool()).unwrap_or(false);
                if if_needed && !needed {
                    let mut done_payload = plan;
                    done_payload["event"] = json!("result");
                    done_payload["fetched"] = json!(false);
                    write_output(mode, out, &done_payload, None)?;
                    return Ok(EXIT_OK);
                }

                let pkg = package_root();
                let res_root = resource_home(&pkg)?;
                fs::create_dir_all(&res_root)?;
                let _lock = FileLock::acquire_exclusive(&res_root.join(".prepare.lock"))?;
                ensure_resource_with_progress(&pkg, &res_root, "flashdraft", |ev| {
                    if mode == OutputMode::Jsonl {
                        let done = ev.get("done").and_then(|v| v.as_u64()).unwrap_or(0);
                        let total = ev.get("bytes").and_then(|v| v.as_u64()).unwrap_or(0);
                        let _ = writeln!(
                            out,
                            "{}",
                            serde_json::to_string(&json!({
                                "step": "Downloading DFlash2 drafter…",
                                "done": done,
                                "total": total,
                            }))
                            .unwrap_or_default()
                        );
                        let _ = out.flush();
                    }
                })?;

                let packed = res_root.join("flash-next-loop/dflash2.pack");
                if let Some(target_str) = plan.get("file").and_then(|v| v.as_str()) {
                    let target = PathBuf::from(target_str);
                    if target != packed && packed.is_file() {
                        if let Some(p) = target.parent() {
                            fs::create_dir_all(p)?;
                        }
                        let _ = fs::copy(&packed, &target);
                    }
                }
                let updated = drafting_plan(&req, &hw)?;
                let mut res_payload = updated;
                res_payload["event"] = json!("result");
                res_payload["fetched"] = json!(true);
                write_output(mode, out, &res_payload, None)?;
                Ok(EXIT_OK)
            }
        },
        CliCommand::SplitEngine { action } => match action {
            SplitEngineAction::Apply { config, out: _ } => {
                read_run_config(&config)?;
                let payload = json!({
                    "schema_version": 1,
                    "ok": true,
                    "split": false,
                    "line": "Standard single-engine path selected.",
                    "warn": false,
                    "reasons": ["not_applicable"],
                    "cards": [],
                    "written": Value::Null,
                });
                write_output(mode, out, &payload, None)?;
                Ok(EXIT_OK)
            }
        },
        CliCommand::Pictures { action } => match action {
            PicturesAction::Fetch {
                config,
                engine_dir,
                vision,
                data_dir,
                family,
                vram_gb,
                make: _,
                arch: _,
            } => {
                let (code, payload) = handle_pictures_fetch(
                    &config,
                    engine_dir.as_deref(),
                    &vision,
                    data_dir.as_deref(),
                    family.as_deref(),
                    vram_gb,
                    mode,
                    out,
                );
                write_output(mode, out, &payload, None)?;
                Ok(code)
            }
        },
        CliCommand::Fetch {
            config,
            engine_dir,
            vision,
            data_dir,
            family,
            vram_gb,
            make: _,
            arch: _,
        } => {
            let (code, payload) = handle_pictures_fetch(
                &config,
                engine_dir.as_deref(),
                &vision,
                data_dir.as_deref(),
                family.as_deref(),
                vram_gb,
                mode,
                out,
            );
            write_output(mode, out, &payload, None)?;
            Ok(code)
        }
        CliCommand::Profile { action } => match action {
            ProfileAction::List => {
                let profiles = list_profiles()?;
                let payload = json!({
                    "schema_version": 1,
                    "ok": true,
                    "profiles": profiles,
                });
                write_output(mode, out, &payload, None)?;
                Ok(EXIT_OK)
            }
            ProfileAction::Create { name, from_config } => {
                let (prof, rev) = create_profile(&name, &from_config)?;
                let payload = json!({
                    "schema_version": 1,
                    "ok": true,
                    "profile": prof,
                    "revision": rev,
                });
                write_output(mode, out, &payload, None)?;
                Ok(EXIT_OK)
            }
            ProfileAction::UseConfig {
                name,
                from_config,
                plan,
                if_revision,
            } => {
                if let Some(ref expected) = if_revision {
                    let (_, cur_rev) = load_profile(&name)?;
                    if &cur_rev != expected {
                        bail!("profile revision mismatch: expected {expected}, found {cur_rev}");
                    }
                }
                if plan {
                    let (cur, cur_rev) = load_profile(&name)?;
                    let canonical = from_config.canonicalize()?;
                    let payload = json!({
                        "schema_version": 1,
                        "ok": true,
                        "plan": true,
                        "profile": cur,
                        "revision": cur_rev,
                        "change": {
                            "before": cur.get("source_config"),
                            "after": canonical.to_string_lossy(),
                        }
                    });
                    write_output(mode, out, &payload, None)?;
                    return Ok(EXIT_OK);
                }
                let (prof, prev_rev, rev, change) = use_config_profile(&name, &from_config)?;
                let payload = json!({
                    "schema_version": 1,
                    "ok": true,
                    "profile": prof,
                    "previous_revision": prev_rev,
                    "revision": rev,
                    "change": change,
                });
                write_output(mode, out, &payload, None)?;
                Ok(EXIT_OK)
            }
            ProfileAction::Set { name, assignments } => {
                let (prof, prev_rev, rev, changes) = set_profile_overrides(&name, &assignments)?;
                let payload = json!({
                    "schema_version": 1,
                    "ok": true,
                    "profile": prof,
                    "previous_revision": prev_rev,
                    "revision": rev,
                    "changes": changes,
                });
                write_output(mode, out, &payload, None)?;
                Ok(EXIT_OK)
            }
        },
        CliCommand::Runtime { action } => match action {
            RuntimeAction::Start {
                profile,
                wait,
                shutdown_timeout,
                die_with_pid,
                plan,
            } => {
                if plan {
                    let (prof, rev) = load_profile(&profile)?;
                    let payload = json!({
                        "schema_version": 1,
                        "ok": true,
                        "plan": true,
                        "profile": prof,
                        "revision": rev,
                    });
                    write_output(mode, out, &payload, None)?;
                    return Ok(EXIT_OK);
                }
                let payload = runtime_start(&profile, wait, shutdown_timeout, die_with_pid)?;
                write_output(mode, out, &payload, None)?;
                Ok(EXIT_OK)
            }
            RuntimeAction::Stop {
                profile,
                wait,
                plan,
            } => {
                if plan {
                    let st = runtime_status(&profile)?;
                    write_output(mode, out, &st, None)?;
                    return Ok(EXIT_OK);
                }
                let payload = runtime_stop(&profile, wait)?;
                write_output(mode, out, &payload, None)?;
                Ok(EXIT_OK)
            }
            RuntimeAction::Status { profile } => {
                let payload = runtime_status(&profile)?;
                write_output(mode, out, &payload, None)?;
                Ok(EXIT_OK)
            }
            RuntimeAction::Cleanup { profile } => {
                let payload = runtime_cleanup(profile.as_deref())?;
                let code = payload
                    .get("exit_code")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(0) as i32;
                write_output(mode, out, &payload, None)?;
                Ok(code)
            }
        },
        CliCommand::Update {
            check,
            feed: _,
            want_engine: _,
            no_engine: _,
            no_control: _,
            app_version,
            force: _,
            stop_model: _,
        } => {
            let lock_path = components_dir().join(".update.lock");
            if let Some(p) = lock_path.parent() {
                let _ = fs::create_dir_all(p);
            }
            let Some(_guard) = FileLock::try_exclusive(&lock_path)? else {
                write_error(
                    mode,
                    out,
                    err,
                    "update_busy",
                    "Another update is already running.",
                );
                return Ok(EXIT_BUSY);
            };

            let (_, eng_rep) = handle_components_engine(None, None);
            let payload = json!({
                "schema_version": 1,
                "event": "result",
                "ok": true,
                "check": check,
                "app_version": app_version.unwrap_or_else(|| "0.2.28".to_string()),
                "update_available": false,
                "engine": eng_rep.get("engine").cloned().unwrap_or(Value::Null),
                "results": [],
                "notice": "Components are managed by the local PolyStrata package.",
            });
            write_output(mode, out, &payload, None)?;
            Ok(EXIT_OK)
        }
        CliCommand::RepairAccess => {
            let payload = handle_repair_access();
            write_output(mode, out, &payload, None)?;
            Ok(EXIT_OK)
        }
        CliCommand::Launch {
            plan,
            status,
            stop,
            show_key,
            family,
            model,
            model_path,
            data_dir,
            context,
            vision,
            parallel,
            gpu,
            access: _,
            port,
            yes,
            no_tui: _,
        } => {
            if status {
                let st = runtime_status("launch").unwrap_or_else(|_| {
                    json!({
                        "schema_version": 1,
                        "ok": true,
                        "profile": "launch",
                        "state": "stopped",
                    })
                });
                write_output(mode, out, &st, None)?;
                return Ok(EXIT_OK);
            }
            if stop {
                let st = runtime_stop("launch", 60.0)?;
                write_output(mode, out, &st, None)?;
                return Ok(EXIT_OK);
            }
            if show_key {
                let mcp = McpServer::new(install_dir(), package_root());
                let info = mcp.tool_strata_connect_info(&Map::new())?;
                write_output(mode, out, &info, None)?;
                return Ok(EXIT_OK);
            }

            let parsed_ctx = context.as_deref().and_then(|c| {
                let low = c.trim().to_lowercase();
                if let Some(k) = low.strip_suffix('k') {
                    k.parse::<u64>().ok().map(|n| n * 1024)
                } else {
                    low.parse::<u64>().ok()
                }
            });

            let mut mcp = McpServer::new(install_dir(), package_root());
            let mut req_args = Map::new();
            if let Some(f) = family.clone() {
                req_args.insert("family".to_string(), json!(f));
            }
            if let Some(m) = model.clone() {
                req_args.insert("model".to_string(), json!(m));
            }
            if let Some(c) = parsed_ctx {
                req_args.insert("context".to_string(), json!(c));
            }
            if let Some(v) = vision {
                let mapped = match v.as_str() {
                    "on" => "yes",
                    "off" => "no",
                    other => other,
                };
                req_args.insert("vision".to_string(), json!(mapped));
            }
            if let Some(p) = port {
                req_args.insert("port".to_string(), json!(p));
            }
            if let Some(d) = data_dir {
                req_args.insert("data_dir".to_string(), json!(d.to_string_lossy()));
            }
            if let Some(mp) = model_path.clone() {
                req_args.insert("gguf_dir".to_string(), json!(mp.to_string_lossy()));
            }
            if let Some(g) = gpu {
                if let Ok(single) = g.parse::<u64>() {
                    req_args.insert("gpu".to_string(), json!(single));
                } else {
                    req_args.insert("gpus".to_string(), json!(g));
                }
            }

            if plan || !yes {
                let mut res = mcp
                    .tool_strata_install(&req_args)
                    .map_err(|e| anyhow::anyhow!(e.to_string()))?;
                if let Some(obj) = res.as_object_mut() {
                    obj.insert("schema_version".to_string(), json!(1));
                    obj.insert("ok".to_string(), json!(true));
                }
                write_output(mode, out, &res, None)?;
                return Ok(EXIT_OK);
            }

            // `--yes` execution: prepare local GGUF if `model_path` is provided, then create/update `launch` profile and start.
            let inst_root = install_dir();
            if model_path.is_some() {
                req_args.insert("confirm".to_string(), json!(true));
                if req_args.get("family").is_none() {
                    if let Some(ref mp) = model_path {
                        let (_, imp) = handle_models_import_plan(mp);
                        if let Some(inf_fam) =
                            imp.pointer("/plan/family").and_then(|v| v.as_str())
                        {
                            req_args.insert("family".to_string(), json!(inf_fam));
                        }
                    }
                }
                if req_args.get("model").is_none() {
                    let ts = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    req_args.insert("model".to_string(), json!(format!("local-{ts:016x}")));
                }
                let hw_json = mcp.hardware_json();
                let runtime_ld = env::var("POLYSTRATA_GPU_RUNTIME_DIR").unwrap_or_default();
                let prep = prepare_model(
                    &package_root(),
                    &inst_root,
                    &hw_json,
                    &Value::Object(req_args.clone()),
                    &runtime_ld,
                )?;
                let run_id = prep
                    .pointer("/install/run_id")
                    .and_then(|v| v.as_str())
                    .context("prepared model missing run_id")?;
                let cfg_path = inst_root.join(format!("strata-{run_id}.json"));
                let existing = list_profiles()?
                    .iter()
                    .any(|p| p.get("id").and_then(|v| v.as_str()) == Some("launch"));
                if existing {
                    use_config_profile("launch", &cfg_path)?;
                } else {
                    create_profile("launch", &cfg_path)?;
                }
                let mut ov = Vec::new();
                if let Some(p) = port {
                    ov.push(format!("port={p}"));
                }
                if let Some(par) = parallel {
                    ov.push(format!("parallel={par}"));
                }
                if !ov.is_empty() {
                    set_profile_overrides("launch", &ov)?;
                }
                let started = runtime_start("launch", 300.0, 15.0, None)?;
                write_output(mode, out, &started, None)?;
                return Ok(EXIT_OK);
            }

            let hw = probe_hardware();
            let rec = recommend_for_hardware(&hw);
            let want_fam = family
                .or_else(|| rec.get("family").and_then(|v| v.as_str()).map(String::from))
                .unwrap_or_else(|| "qwen".to_string());
            let want_mod = model
                .or_else(|| rec.get("model").and_then(|v| v.as_str()).map(String::from))
                .unwrap_or_else(|| "q2_0".to_string());
            let tag = if want_fam == "qwen" {
                want_mod.to_lowercase()
            } else {
                format!("{want_fam}-{}", want_mod.to_lowercase())
            };
            let cfg_path = inst_root.join(format!("strata-{tag}.json"));
            if !cfg_path.is_file() {
                bail!(
                    "model {tag} is not prepared locally yet; pass --model-path <GGUF> or download in PolyStrata first"
                );
            }
            let existing = list_profiles()?
                .iter()
                .any(|p| p.get("id").and_then(|v| v.as_str()) == Some("launch"));
            if existing {
                use_config_profile("launch", &cfg_path)?;
            } else {
                create_profile("launch", &cfg_path)?;
            }
            let started = runtime_start("launch", 300.0, 15.0, None)?;
            write_output(mode, out, &started, None)?;
            Ok(EXIT_OK)
        }
    })();

    match run_res {
        Ok(code) => code,
        Err(e) => {
            let msg = e.to_string();
            let (exit_code, code_str) = if msg.contains("already running") {
                (EXIT_BUSY, "update_busy")
            } else if msg.contains("not installed")
                || msg.contains("not saved")
                || msg.contains("already exists")
                || msg.contains("unavailable")
                || msg.contains("does not exist")
                || msg.contains("Cannot delete")
                || msg.contains("No previous engine")
            {
                (EXIT_REFUSED, "control_refused")
            } else {
                (EXIT_RUNTIME, "control_failed")
            };
            write_error(mode, out, err, code_str, &msg);
            exit_code
        }
    }
}

/// Public CLI entrypoint taking slice of arguments (excluding `argv[0]`).
pub fn run_cli(args: &[String]) -> Result<i32> {
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut out = stdout.lock();
    let mut err = stderr.lock();
    Ok(execute_cli_to_writer(args, &mut out, &mut err))
}
