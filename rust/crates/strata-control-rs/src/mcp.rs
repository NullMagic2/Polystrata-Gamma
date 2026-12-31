//! Native Rust JSON-RPC 2.0 MCP server over stdio (`tools/strata_mcp.py` replacement).
//! Implements `initialize`, `notifications/initialized`, `ping`, `tools/list`, and `tools/call`
//! for `strata_status`, `strata_models`, `strata_remove`, `strata_install`, `strata_start`,
//! `strata_stop`, `strata_logs`, `strata_benchmark`, and `strata_connect_info`.

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use regex::Regex;
use reqwest::blocking::Client;
use serde_json::{json, Map, Value};
use strata_core::hardware::{probe_hardware, HardwareReport};
use strata_core::paths::{atomic_write_private, install_dir, package_root, state_base, FileLock};

use crate::catalog::{
    build_strata_models_response, builtin_families, fit_verdict, recommend_for_hardware,
    FALLBACK_CONTEXTS,
};
use crate::doctor::{inspect, read_run_config, resolve_config_location};
use crate::prepare::{handles_custom_install, prepare_model, NEMOCHONK_FAMILIES};
use crate::resources;
use crate::runtime::{proc_alive, proc_start_token};

pub const VERSION: &str = "0.2.28";
pub const PROTOCOL_DEFAULT: &str = "2025-06-18";
pub const PROTOCOLS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];

pub const GPUS_PATTERN: &str = r"all|\d{1,2}(,\d{1,2}){1,7}";
pub const MODEL_ID_PATTERN: &str = r"[A-Za-z0-9](?:[A-Za-z0-9_-]|\.(?!\.)){0,254}";

pub const BENCH_PROMPT: &str = "Write a short story (about 300 words) about a lighthouse keeper who finds a message in a bottle. Plain prose, no title.";

pub const INSTRUCTIONS: &str = "PolyStrata runs a large AI model (Qwen3.8-Flash-Next, a mixture of experts) locally on this PC's GPU and RAM, with an OpenAI- and Anthropic-compatible server on http://127.0.0.1:8080. Call strata_status first. To install: strata_install (it returns a plan; get the user's OK for the 58-111 GB download, then call it with confirm=true; it runs in the background - call it again for progress). Then strata_start, strata_stop, strata_logs for problems, strata_connect_info to point other apps at it.";

#[derive(Debug, thiserror::Error)]
pub enum McpToolError {
    #[error("unknown tool: {0}")]
    UnknownTool(String),
    #[error("{0}")]
    InvalidParams(String),
    #[error("{0}")]
    Tool(String),
}

pub fn tool_definitions() -> Vec<Value> {
    let port_schema = json!({
        "type": "integer",
        "minimum": 1024,
        "maximum": 65535,
        "description": "the server's port (default: the installed model's port, usually 8080)"
    });
    let installed_model_schema = json!({
        "type": "string",
        "pattern": MODEL_ID_PATTERN,
        "maxLength": 255,
        "description": "an installed model's id as strata_status lists it (e.g. 'q2_0', 'coder-iq1_m', 'swift-iq3_xxs'); default: the most recently used one"
    });
    let ro = json!({
        "readOnlyHint": true,
        "destructiveHint": false,
        "openWorldHint": false
    });

    vec![
        json!({
            "name": "strata_status",
            "title": "PolyStrata status",
            "description": "Is PolyStrata (the local AI model server) running, and what is installed? Reports the running server (model, engine version, context, busy or idle, VRAM/RAM in use), the installed models and data folder, an install in progress, this PC's hardware (OS, CPU, RAM, GPUs, free disk) and the model size setup recommends for this PC. Read-only; call it first.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "port": port_schema,
                    "hardware": {
                        "type": "boolean",
                        "description": "include the hardware check and the recommendation (default true; takes a second or two)"
                    }
                }
            },
            "annotations": ro
        }),
        json!({
            "name": "strata_models",
            "title": "PolyStrata models",
            "description": "The models and sizes PolyStrata's setup offers, with download size, RAM needed, whether each fits this PC, which are installed, the context lengths, and the recommendation. Read-only.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {}
            },
            "annotations": ro
        }),
        json!({
            "name": "strata_remove",
            "title": "Delete an installed model",
            "description": "Delete an installed model's own files (its model GGUFs, its pack folder, its run config) and nothing another installed model still uses. Without confirm=true it only returns the plan.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "required": ["model"],
                "properties": {
                    "model": installed_model_schema,
                    "confirm": { "type": "boolean" }
                }
            },
            "annotations": {
                "readOnlyHint": false,
                "destructiveHint": true
            }
        }),
        json!({
            "name": "strata_install",
            "title": "Install PolyStrata",
            "description": "Install or prepare a PolyStrata model on this PC. Without confirm=true it only returns the plan (what would be downloaded, disk space): show it to the user and call again with confirm=true once they agree.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "family": {
                        "type": "string",
                        "maxLength": 120,
                        "description": "model family identifier (see strata_models)"
                    },
                    "model": {
                        "type": "string",
                        "pattern": MODEL_ID_PATTERN,
                        "maxLength": 255,
                        "description": "the size (quantization): see strata_models"
                    },
                    "context": {
                        "type": "integer",
                        "minimum": 1024,
                        "maximum": 2097152,
                        "examples": FALLBACK_CONTEXTS,
                        "description": "context length in tokens"
                    },
                    "vision": {
                        "type": "string",
                        "enum": ["no", "yes", "gpu", "cpu"],
                        "description": "let the model read images (~0.9 GB more download)"
                    },
                    "kv": {
                        "type": "string",
                        "enum": ["int8", "q4_0", "k8v4", "fp16", "turboquant", "q4_0_4"],
                        "description": "KV cache precision above 8K context (default int8)"
                    },
                    "gpu": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 63,
                        "description": "one GPU index"
                    },
                    "gpus": {
                        "type": "string",
                        "pattern": GPUS_PATTERN,
                        "maxLength": 40,
                        "description": "several GPUs sharing the model: '0,2' or 'all'"
                    },
                    "backend": {
                        "type": "string",
                        "enum": ["auto", "cuda", "hip", "sycl", "metal"],
                        "description": "compute backend"
                    },
                    "low_ram": {
                        "type": "string",
                        "enum": ["auto", "on", "off", "resident", "mmap"],
                        "description": "low-RAM mode (default auto)"
                    },
                    "port": {
                        "type": "integer",
                        "minimum": 1024,
                        "maximum": 65535,
                        "description": "the port the model will listen on (default 8080)"
                    },
                    "data_dir": {
                        "type": "string",
                        "maxLength": 512,
                        "description": "where the model files go"
                    },
                    "drafter": {
                        "type": "string",
                        "enum": ["mtp", "dflash2"],
                        "description": "which drafter this model will use"
                    },
                    "mtp": {
                        "type": "string",
                        "enum": ["on", "off", "mtp"],
                        "description": "off = Drafting Off"
                    },
                    "drafting": {
                        "type": "string",
                        "enum": ["auto", "mtp", "dflash2", "off"],
                        "description": "speculative drafting policy"
                    },
                    "attention_mode": {
                        "type": "string",
                        "enum": ["standard", "subquadratic"],
                        "description": "attention kernel policy"
                    },
                    "custom_label": {
                        "type": "string",
                        "maxLength": 255,
                        "description": "display label for custom/imported GGUF builds"
                    },
                    "gguf_dir": {
                        "type": "string",
                        "maxLength": 1024,
                        "description": "a folder or .gguf file already on this computer"
                    },
                    "confirm": {
                        "type": "boolean",
                        "description": "true = really start the install"
                    },
                    "cancel": {
                        "type": "boolean",
                        "description": "true = stop the install in progress"
                    }
                }
            },
            "annotations": {
                "readOnlyHint": false,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": true
            }
        }),
        json!({
            "name": "strata_start",
            "title": "Start PolyStrata",
            "description": "Start an installed PolyStrata model in the background and wait until it answers.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "model": installed_model_schema,
                    "port": port_schema,
                    "gpu": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 63,
                        "description": "run on this GPU for this start"
                    },
                    "wait_seconds": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 600,
                        "description": "how long to wait for it to be ready (default 50)"
                    }
                }
            },
            "annotations": {
                "readOnlyHint": false,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            }
        }),
        json!({
            "name": "strata_stop",
            "title": "Stop PolyStrata",
            "description": "Stop the PolyStrata model: unload the engine and terminate the managed server.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "port": port_schema,
                    "force": {
                        "type": "boolean",
                        "description": "stop even while a request is running"
                    }
                }
            },
            "annotations": {
                "readOnlyHint": false,
                "destructiveHint": true,
                "idempotentHint": true,
                "openWorldHint": false
            }
        }),
        json!({
            "name": "strata_logs",
            "title": "PolyStrata logs",
            "description": "The last lines of a PolyStrata log: 'server', 'engine', or 'setup'. Read-only.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "source": {
                        "type": "string",
                        "enum": ["server", "engine", "setup"]
                    },
                    "model": installed_model_schema,
                    "lines": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 500,
                        "description": "default 80"
                    }
                }
            },
            "annotations": ro
        }),
        json!({
            "name": "strata_benchmark",
            "title": "PolyStrata speed test",
            "description": "A short fixed request (greedy, thinking off) through the running PolyStrata server; reports output tokens/s and prompt tokens/s.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "port": port_schema,
                    "max_tokens": {
                        "type": "integer",
                        "minimum": 16,
                        "maximum": 512,
                        "description": "default 200"
                    }
                }
            },
            "annotations": ro
        }),
        json!({
            "name": "strata_connect_info",
            "title": "Connect to PolyStrata",
            "description": "How to point other apps at the local PolyStrata server: OpenAI and Anthropic base URLs, model id, API key, and examples. Read-only.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "port": port_schema
                }
            },
            "annotations": ro
        }),
    ]
}

fn validate_against_schema(schema: &Value, raw_args: Option<&Value>) -> Result<Map<String, Value>, McpToolError> {
    let args_obj = match raw_args {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(m)) => m.clone(),
        _ => return Err(McpToolError::Tool("arguments must be a JSON object".to_string())),
    };

    if let Some(req) = schema.get("required").and_then(|v| v.as_array()) {
        for r in req {
            if let Some(rk) = r.as_str() {
                if !args_obj.contains_key(rk) || args_obj.get(rk) == Some(&Value::Null) {
                    return Err(McpToolError::Tool(format!("missing required argument: {rk}")));
                }
            }
        }
    }

    let props = schema
        .get("properties")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    let allow_additional = schema
        .get("additionalProperties")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let mut clean = Map::new();
    for (k, v) in args_obj {
        if v.is_null() {
            continue;
        }
        let Some(prop) = props.get(&k) else {
            if !allow_additional {
                return Err(McpToolError::Tool(format!("unknown argument: {k}")));
            }
            clean.insert(k, v);
            continue;
        };

        if let Some(ty) = prop.get("type").and_then(|t| t.as_str()) {
            match ty {
                "string" => {
                    let Some(s) = v.as_str() else {
                        return Err(McpToolError::Tool(format!("{k} must be a string")));
                    };
                    if let Some(max_len) = prop.get("maxLength").and_then(|m| m.as_u64()) {
                        if s.chars().count() > max_len as usize {
                            return Err(McpToolError::Tool(format!(
                                "{k} exceeds maximum length of {max_len}"
                            )));
                        }
                    }
                    if let Some(pat) = prop.get("pattern").and_then(|p| p.as_str()) {
                        let anchored = format!("^(?:{pat})$");
                        if let Ok(re) = Regex::new(&anchored) {
                            if !re.is_match(s) {
                                return Err(McpToolError::Tool(format!("{k} has an invalid format")));
                            }
                        }
                    }
                    if let Some(enums) = prop.get("enum").and_then(|e| e.as_array()) {
                        if !enums.iter().any(|ev| ev.as_str() == Some(s)) {
                            let allowed: Vec<&str> =
                                enums.iter().filter_map(|x| x.as_str()).collect();
                            return Err(McpToolError::Tool(format!(
                                "{k} must be one of: {}",
                                allowed.join(", ")
                            )));
                        }
                    }
                }
                "integer" => {
                    let Some(n) = v.as_i64() else {
                        return Err(McpToolError::Tool(format!("{k} must be an integer")));
                    };
                    if v.is_boolean() {
                        return Err(McpToolError::Tool(format!("{k} must be an integer")));
                    }
                    if let Some(min) = prop.get("minimum").and_then(|m| m.as_i64()) {
                        if n < min {
                            return Err(McpToolError::Tool(format!("{k} must be >= {min}")));
                        }
                    }
                    if let Some(max) = prop.get("maximum").and_then(|m| m.as_i64()) {
                        if n > max {
                            return Err(McpToolError::Tool(format!("{k} must be <= {max}")));
                        }
                    }
                }
                "boolean" => {
                    if !v.is_boolean() {
                        return Err(McpToolError::Tool(format!("{k} must be a boolean")));
                    }
                }
                _ => {}
            }
        }
        clean.insert(k, v);
    }

    Ok(clean)
}

fn disk_free_gb(path: &Path) -> Option<f64> {
    let mut probe = path.to_path_buf();
    while !probe.exists() {
        let Some(parent) = probe.parent() else {
            break;
        };
        if parent == probe {
            break;
        }
        probe = parent.to_path_buf();
    }
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let c_path = CString::new(probe.as_os_str().as_bytes()).ok()?;
        let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) } == 0 {
            let free_bytes = (stat.f_bavail as u128) * (stat.f_frsize as u128);
            let gb = (free_bytes as f64) / 1e9;
            return Some((gb * 10.0).round() / 10.0);
        }
    }
    None
}

fn dir_or_file_bytes(path: &Path) -> u64 {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return 0;
    };
    if meta.is_file() {
        return meta.len();
    }
    if meta.is_dir() && !meta.file_type().is_symlink() {
        let mut sum = 0u64;
        for entry in walkdir::WalkDir::new(path).into_iter().flatten() {
            if entry.file_type().is_file() {
                if let Ok(m) = entry.metadata() {
                    sum += m.len();
                }
            }
        }
        return sum;
    }
    0
}

fn read_tail_lines(path: &Path, max_lines: usize) -> Vec<String> {
    let Ok(content) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let all: Vec<String> = content.lines().map(String::from).collect();
    let start = all.len().saturating_sub(max_lines);
    all[start..].to_vec()
}

fn port_is_free(port: u16) -> bool {
    TcpListener::bind(("127.0.0.1", port)).is_ok()
}

fn http_request_json(
    method: &str,
    url: &str,
    body: Option<&Value>,
    api_key: Option<&str>,
    timeout_ms: u64,
) -> (u16, Option<Value>) {
    let Ok(client) = Client::builder()
        .connect_timeout(Duration::from_millis(timeout_ms.min(5000)))
        .timeout(Duration::from_millis(timeout_ms))
        .build()
    else {
        return (0, None);
    };
    let mut req = match method {
        "POST" => client.post(url),
        _ => client.get(url),
    };
    if let Some(k) = api_key.filter(|s| !s.is_empty()) {
        req = req.header("Authorization", format!("Bearer {k}"));
    }
    if let Some(b) = body {
        req = req.json(b);
    }
    match req.send() {
        Ok(resp) => {
            let code = resp.status().as_u16();
            let parsed = resp.json::<Value>().ok();
            (code, parsed)
        }
        Err(_) => (0, None),
    }
}

pub struct McpServer {
    pub root: PathBuf,
    pub src: PathBuf,
    pub state_dir: PathBuf,
    pub protocol: String,
    pub hw_override: Option<HardwareReport>,
    pub last_direct_install: Option<Value>,
    children: Vec<Child>,
}

impl McpServer {
    pub fn new(root: PathBuf, src: PathBuf) -> Self {
        let state_dir = if env::var("STRATA_CONTROL_INSTALL").ok().as_deref() == Some("1") {
            state_base().join("mcp-state")
        } else {
            root.join(".strata-mcp")
        };
        Self {
            root,
            src,
            state_dir,
            protocol: PROTOCOL_DEFAULT.to_string(),
            hw_override: None,
            last_direct_install: None,
            children: Vec::new(),
        }
    }

    pub fn with_hardware(mut self, hw: HardwareReport) -> Self {
        self.hw_override = Some(hw);
        self
    }

    pub fn hardware(&self) -> HardwareReport {
        self.hw_override.clone().unwrap_or_else(probe_hardware)
    }

    pub fn hardware_json(&self) -> Value {
        let hw = self.hardware();
        let mut val = serde_json::to_value(&hw).unwrap_or_else(|_| json!({}));
        if let Some(obj) = val.as_object_mut() {
            obj.insert("os".to_string(), json!(std::env::consts::OS));
            obj.insert("arch".to_string(), json!(std::env::consts::ARCH));
            if let Some(free) = disk_free_gb(&self.data_dir()) {
                obj.insert("disk_free_gb".to_string(), json!(free));
            }
        }
        val
    }

    pub fn data_dir(&self) -> PathBuf {
        if let Ok(m) = env::var("STRATA_MODELS_DIR") {
            if !m.trim().is_empty() {
                return PathBuf::from(m);
            }
        }
        let adj = self
            .root
            .parent()
            .map(|p| p.join("PolyStrata-data"))
            .unwrap_or_else(|| self.root.join("data"));
        if adj.is_dir() {
            adj
        } else {
            self.root.clone()
        }
    }

    fn default_port(&self) -> u16 {
        env::var("STRATA_MODEL_PORT")
            .ok()
            .and_then(|s| s.parse::<u16>().ok())
            .filter(|&p| p >= 1024)
            .unwrap_or(8080)
    }

    fn config_files(&self) -> Vec<PathBuf> {
        let Ok(entries) = fs::read_dir(&self.root) else {
            return Vec::new();
        };
        let mut list: Vec<(SystemTime, PathBuf)> = Vec::new();
        for entry in entries.flatten() {
            let p = entry.path();
            let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if name.starts_with("strata-")
                && name.ends_with(".json")
                && !name.ends_with(".shared-settings.json")
                && p.is_file()
            {
                let mtime = p
                    .metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(UNIX_EPOCH);
                list.push((mtime, p));
            }
        }
        // Most recently modified first.
        list.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        list.into_iter().map(|(_, p)| p).collect()
    }

    fn find_config(&self, model: Option<&str>) -> Result<PathBuf, McpToolError> {
        let cfgs = self.config_files();
        if cfgs.is_empty() {
            return Err(McpToolError::Tool(
                "no model is installed yet: run strata_install first".to_string(),
            ));
        }
        let Some(want) = model.filter(|s| !s.trim().is_empty()) else {
            return Ok(cfgs[0].clone());
        };
        let want_low = want.trim().to_lowercase();
        let exact = self.root.join(format!("strata-{want_low}.json"));
        if exact.is_file() {
            return Ok(exact);
        }
        for c in &cfgs {
            if let Ok((_, val)) = read_run_config(c) {
                let mname = val
                    .get("model_name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_lowercase();
                if mname == want_low {
                    return Ok(c.clone());
                }
            }
        }
        let ids: Vec<String> = cfgs
            .iter()
            .filter_map(|p| {
                let n = p.file_name()?.to_str()?;
                Some(n["strata-".len()..n.len() - ".json".len()].to_string())
            })
            .collect();
        Err(McpToolError::Tool(format!(
            "model {want:?} is not installed (installed: {})",
            ids.join(", ")
        )))
    }

    fn candidate_ports(&self, explicit_port: Option<u16>) -> Vec<u16> {
        if let Some(p) = explicit_port {
            return vec![p];
        }
        let mut ports = Vec::new();
        let def_port = self.default_port();
        ports.push(def_port);
        if let Some(st) = self.read_state("server") {
            if let Some(p) = st.get("port").and_then(|v| v.as_u64()) {
                let pu = p as u16;
                if !ports.contains(&pu) {
                    ports.push(pu);
                }
            }
        }
        for cfg_path in self.config_files() {
            if let Ok((_, cfg)) = read_run_config(&cfg_path) {
                if let Some(p) = cfg.get("port").and_then(|v| v.as_u64()) {
                    let pu = p as u16;
                    if pu >= 1024 && !ports.contains(&pu) {
                        ports.push(pu);
                    }
                }
            }
        }
        let skip_8080 = env::var("STRATA_NO_DEFAULT_PORT").ok().as_deref() == Some("1");
        if !skip_8080 && !ports.contains(&8080) {
            ports.push(8080);
        }
        ports
    }

    fn api_key_for(&self, port: u16) -> Option<String> {
        if let Ok(k) = env::var("STRATA_API_KEY") {
            let t = k.trim();
            if !t.is_empty() && !t.eq_ignore_ascii_case("none") {
                return Some(t.split(',').next().unwrap_or(t).trim().to_string());
            }
        }
        for cfg_path in self.config_files() {
            if let Ok((_, cfg)) = read_run_config(&cfg_path) {
                let cp = cfg.get("port").and_then(|v| v.as_u64()).unwrap_or(8080) as u16;
                if cp == port {
                    if let Some(k) = cfg.get("api_key").and_then(|v| v.as_str()) {
                        let t = k.trim();
                        if !t.is_empty() && !t.eq_ignore_ascii_case("none") {
                            return Some(t.split(',').next().unwrap_or(t).trim().to_string());
                        }
                    }
                }
            }
        }
        None
    }

    fn probe_port(&self, port: u16) -> Option<Value> {
        let key = self.api_key_for(port);
        let (code, health) = http_request_json(
            "GET",
            &format!("http://127.0.0.1:{port}/health"),
            None,
            key.as_deref(),
            1200,
        );
        if code == 0 {
            return None;
        }
        if let Some(ref h) = health {
            let is_strata = h.get("status").and_then(|v| v.as_str()) == Some("ok")
                || h.get("service").and_then(|v| v.as_str()) == Some("strata");
            if is_strata {
                let (_, st) = http_request_json(
                    "GET",
                    &format!("http://127.0.0.1:{port}/status"),
                    None,
                    key.as_deref(),
                    1200,
                );
                let busy = st
                    .as_ref()
                    .and_then(|s| s.get("busy"))
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let loaded = h
                    .get("loaded")
                    .and_then(|v| v.as_bool())
                    .or_else(|| {
                        st.as_ref()
                            .and_then(|s| s.get("loaded"))
                            .and_then(|v| v.as_bool())
                    })
                    .unwrap_or(true);
                let model = h
                    .get("model")
                    .or_else(|| st.as_ref().and_then(|s| s.get("model")))
                    .and_then(|v| v.as_str())
                    .unwrap_or("strata");
                return Some(json!({
                    "port": port,
                    "model": model,
                    "loaded": loaded,
                    "busy": busy,
                    "api_key_required": key.is_some(),
                    "openai_base_url": format!("http://127.0.0.1:{port}/v1"),
                }));
            }
        }
        if code == 401 || code == 403 {
            return Some(json!({
                "port": port,
                "model": "strata",
                "loaded": true,
                "busy": false,
                "api_key_required": true,
                "openai_base_url": format!("http://127.0.0.1:{port}/v1"),
            }));
        }
        Some(json!({
            "port": port,
            "other": true,
            "http_status": code,
        }))
    }

    fn read_state(&self, name: &str) -> Option<Value> {
        let p = self.state_dir.join(format!("{name}.json"));
        let raw = fs::read_to_string(p).ok()?;
        serde_json::from_str(&raw).ok()
    }

    fn write_state(&self, name: &str, val: Option<&Value>) {
        let p = self.state_dir.join(format!("{name}.json"));
        match val {
            Some(v) => {
                let _ = fs::create_dir_all(&self.state_dir);
                if let Ok(bytes) = serde_json::to_vec_pretty(v) {
                    let _ = atomic_write_private(&p, &bytes);
                }
            }
            None => {
                let _ = fs::remove_file(p);
            }
        }
    }

    fn reap_children(&mut self) {
        self.children
            .retain_mut(|c| matches!(c.try_wait(), Ok(None)));
    }

    fn tracked_server(&self) -> Option<Value> {
        let mut s = self.read_state("server")?;
        let pid = s.get("pid").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
        let ident = s.get("ident").and_then(|v| v.as_str());
        if pid > 0 && proc_alive(pid, ident) {
            Some(s)
        } else {
            if let Some(obj) = s.as_object_mut() {
                obj.insert("ended".to_string(), json!(true));
            }
            Some(s)
        }
    }

    fn model_owned_paths(&self, cfg_path: &Path, cfg: &Value) -> Vec<PathBuf> {
        let mut paths = Vec::new();
        let args: Vec<String> = cfg
            .get("args")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        let split_re = Regex::new(r"(?i)^(.+)-00001-of-([0-9]{5})\.gguf$").unwrap();

        let mut i = 0;
        while i + 1 < args.len() {
            let flag = args[i].as_str();
            let val = args[i + 1].as_str();
            match flag {
                "--model" => {
                    let first = resolve_config_location(val, cfg, cfg_path, None);
                    let fname = first
                        .file_name()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_default();
                    if let Some(caps) = split_re.captures(&fname) {
                        let count: usize = caps[2].parse().unwrap_or(1);
                        let pfx = &caps[1];
                        let count_s = &caps[2];
                        for idx in 1..=count {
                            paths.push(
                                first.with_file_name(format!("{pfx}-{idx:05}-of-{count_s}.gguf")),
                            );
                        }
                    } else {
                        paths.push(first);
                    }
                }
                "--pack" | "--ple-gguf" | "--expert-profile" | "--native" => {
                    paths.push(resolve_config_location(val, cfg, cfg_path, None));
                }
                "--mtp" => {
                    if !val.chars().all(|c| c.is_ascii_digit()) && !val.starts_with("--") {
                        paths.push(resolve_config_location(val, cfg, cfg_path, None));
                    }
                }
                _ => {}
            }
            i += 1;
        }
        if let Some(mmproj) = cfg
            .get("vision")
            .and_then(|v| v.get("mmproj"))
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
        {
            paths.push(resolve_config_location(mmproj, cfg, cfg_path, None));
        }
        if let Some(tok) = cfg.get("tokenizer").and_then(|v| v.as_str()) {
            let tok_path = resolve_config_location(tok, cfg, cfg_path, None);
            if let Some(pack_parent) = tok_path.parent() {
                if pack_parent
                    .parent()
                    .and_then(|p| p.file_name())
                    .map(|n| n == "packs")
                    .unwrap_or(false)
                {
                    if !paths.contains(&pack_parent.to_path_buf()) {
                        paths.push(pack_parent.to_path_buf());
                    }
                }
            }
        }
        paths
    }

    fn build_installed_summary(&self) -> Value {
        let mut models_out = Vec::new();
        let cfgs = self.config_files();
        let mut path_ref_counts: HashMap<PathBuf, usize> = HashMap::new();
        let mut per_cfg_paths: Vec<(PathBuf, Value, Vec<PathBuf>)> = Vec::new();

        for cp in &cfgs {
            if let Ok((_, cfg)) = read_run_config(cp) {
                let owned = self.model_owned_paths(cp, &cfg);
                let mut uniq = HashSet::new();
                for p in &owned {
                    if uniq.insert(p.clone()) {
                        *path_ref_counts.entry(p.clone()).or_insert(0) += 1;
                    }
                }
                per_cfg_paths.push((cp.clone(), cfg, owned));
            }
        }

        let mut total_unique_bytes = 0u64;
        let mut counted_global = HashSet::new();

        for (cp, cfg, owned) in per_cfg_paths {
            let fname = cp
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("strata-model.json");
            let id = fname
                .strip_prefix("strata-")
                .and_then(|s| s.strip_suffix(".json"))
                .unwrap_or(fname)
                .to_string();

            let report = inspect(Some(&cp), None, false).unwrap_or_else(|_| json!({"ok": false}));
            let mut missing_files = Vec::new();
            if let Some(comps) = report.get("components").and_then(|v| v.as_array()) {
                for comp in comps {
                    let req = comp
                        .get("required")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let st = comp.get("status").and_then(|v| v.as_str()).unwrap_or("");
                    if req && matches!(st, "missing" | "invalid") {
                        let label = comp
                            .get("path")
                            .and_then(|v| v.as_str())
                            .and_then(|p| Path::new(p).file_name())
                            .map(|n| n.to_string_lossy().to_string())
                            .or_else(|| {
                                comp.get("name")
                                    .and_then(|v| v.as_str())
                                    .map(String::from)
                            })
                            .unwrap_or_else(|| "component".to_string());
                        missing_files.push(label);
                    }
                }
            }

            let mut disk_bytes = 0u64;
            let mut shared_bytes = 0u64;
            let mut seen_local = HashSet::new();
            for p in &owned {
                if !seen_local.insert(p.clone()) {
                    continue;
                }
                let b = dir_or_file_bytes(p);
                disk_bytes += b;
                if path_ref_counts.get(p).copied().unwrap_or(0) > 1 {
                    shared_bytes += b;
                }
                if counted_global.insert(p.clone()) {
                    total_unique_bytes += b;
                }
            }

            let removable_bytes = disk_bytes.saturating_sub(shared_bytes);
            let disk_gb = ((disk_bytes as f64) / 1e8).round() / 10.0;
            let removable_gb = ((removable_bytes as f64) / 1e8).round() / 10.0;
            let args: Vec<&str> = cfg
                .get("args")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str()).collect())
                .unwrap_or_default();
            let context = args
                .iter()
                .position(|&x| x == "--max-context")
                .and_then(|i| args.get(i + 1))
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);

            models_out.push(json!({
                "model": id,
                "config": fname,
                "model_name": cfg.get("model_name").and_then(|v| v.as_str()).unwrap_or(&id),
                "context": context,
                "backend": cfg.get("backend").cloned().unwrap_or(Value::Null),
                "port": cfg.get("port").and_then(|v| v.as_u64()).unwrap_or(8080),
                "ready": missing_files.is_empty(),
                "parts_missing": missing_files.len(),
                "missing_files": missing_files,
                "disk_bytes": disk_bytes,
                "disk_gb": disk_gb,
                "shared_bytes": shared_bytes,
                "removable_gb": removable_gb,
            }));
        }

        let data = self.data_dir();
        json!({
            "strata_folder": self.root.to_string_lossy(),
            "data_folder": data.to_string_lossy(),
            "models": models_out,
            "usage": {
                "models_bytes": total_unique_bytes,
                "models_gb": ((total_unique_bytes as f64) / 1e8).round() / 10.0,
            }
        })
    }

    pub fn tool_strata_status(&mut self, args: &Map<String, Value>) -> Result<Value, McpToolError> {
        self.reap_children();
        let explicit_port = args
            .get("port")
            .and_then(|v| v.as_u64())
            .map(|p| p as u16);
        let include_hw = args
            .get("hardware")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let ports = self.candidate_ports(explicit_port);
        let mut running = Vec::new();
        let mut others = Vec::new();
        for p in ports {
            if let Some(info) = self.probe_port(p) {
                if info.get("other").and_then(|v| v.as_bool()) == Some(true) {
                    others.push(info);
                } else {
                    running.push(info);
                }
            }
        }

        let mut out = Map::new();
        let tracked = self.tracked_server();
        if let Some(ref tr) = tracked {
            let ended = tr.get("ended").and_then(|v| v.as_bool()) == Some(true);
            let tr_port = tr.get("port").and_then(|v| v.as_u64()).unwrap_or(0) as u16;
            let tr_pid = tr.get("pid").and_then(|v| v.as_u64()).unwrap_or(0);
            if !ended {
                if let Some(mine) = running
                    .iter_mut()
                    .find(|x| x.get("port").and_then(|v| v.as_u64()) == Some(tr_port as u64))
                {
                    mine["started_by"] = json!(format!("this MCP server (pid {tr_pid})"));
                } else {
                    let log_p = tr
                        .get("log")
                        .and_then(|v| v.as_str())
                        .map(PathBuf::from)
                        .unwrap_or_default();
                    let last_line = read_tail_lines(&log_p, 1).into_iter().last();
                    out.insert(
                        "loading".to_string(),
                        json!({
                            "model": tr.get("model"),
                            "port": tr_port,
                            "pid": tr_pid,
                            "since": tr.get("started"),
                            "last_log_line": last_line,
                        }),
                    );
                }
            } else {
                let log_p = tr
                    .get("log")
                    .and_then(|v| v.as_str())
                    .map(PathBuf::from)
                    .unwrap_or_default();
                out.insert(
                    "last_start".to_string(),
                    json!({
                        "model": tr.get("model"),
                        "ended": true,
                        "last_log_lines": read_tail_lines(&log_p, 6),
                    }),
                );
            }
        }

        for r in &mut running {
            if r.get("started_by").is_none() {
                r["started_by"] = json!(
                    "outside this MCP server (its own window, a start script or a service)"
                );
            }
        }

        let mut summary = if let Some(first) = running.first() {
            let p = first.get("port").and_then(|v| v.as_u64()).unwrap_or(8080);
            let m = first
                .get("model")
                .and_then(|v| v.as_str())
                .unwrap_or("strata");
            let busy = first
                .get("busy")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let loaded = first
                .get("loaded")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            format!(
                "PolyStrata is running on port {p}: {m}, {}{}",
                if busy { "busy" } else { "idle" },
                if loaded {
                    ""
                } else {
                    " (model unloaded; the next request loads it)"
                }
            )
        } else if let Some(ld) = out.get("loading") {
            format!(
                "PolyStrata is loading {} (port {})",
                ld.get("model").and_then(|v| v.as_str()).unwrap_or("strata"),
                ld.get("port").and_then(|v| v.as_u64()).unwrap_or(8080)
            )
        } else {
            "PolyStrata is not running".to_string()
        };

        out.insert("running".to_string(), Value::Array(running));
        if !others.is_empty() {
            out.insert(
                "ports_used_by_other_programs".to_string(),
                Value::Array(others),
            );
        }

        let inst = self.build_installed_summary();
        let model_names: Vec<String> = inst
            .get("models")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|m| m.get("model").and_then(|x| x.as_str()).map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        if model_names.is_empty() {
            summary.push_str("; no model is installed yet");
        } else {
            summary.push_str(&format!("; installed: {}", model_names.join(", ")));
        }
        out.insert("installed".to_string(), inst);

        if let Some(ref direct) = self.last_direct_install {
            if let Some(inst_state) = direct.get("install") {
                out.insert("install".to_string(), inst_state.clone());
            }
        }

        if include_hw {
            let hw = self.hardware();
            out.insert("hardware".to_string(), self.hardware_json());
            out.insert("recommendation".to_string(), recommend_for_hardware(&hw));
        }

        let mut top = Map::new();
        top.insert("summary".to_string(), json!(summary));
        for (k, v) in out {
            top.insert(k, v);
        }
        Ok(Value::Object(top))
    }

    pub fn tool_strata_models(&self) -> Result<Value, McpToolError> {
        let hw = self.hardware();
        Ok(build_strata_models_response(
            &self.src,
            &self.root,
            &hw,
            true,
            self.src.parent(),
        ))
    }

    pub fn tool_strata_remove(&mut self, args: &Map<String, Value>) -> Result<Value, McpToolError> {
        let model = args
            .get("model")
            .and_then(|v| v.as_str())
            .ok_or_else(|| McpToolError::Tool("missing required argument: model".to_string()))?;
        let confirm = args
            .get("confirm")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let target_cfg = self.find_config(Some(model))?;
        let (_, cfg) =
            read_run_config(&target_cfg).map_err(|e| McpToolError::Tool(e.to_string()))?;
        let fname = target_cfg
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("strata.json");
        let model_id = fname
            .strip_prefix("strata-")
            .and_then(|s| s.strip_suffix(".json"))
            .unwrap_or(model)
            .to_string();

        // Collect all paths used by OTHER installed models so shared resources are preserved.
        let mut shared_with_others = HashSet::new();
        for other_cp in self.config_files() {
            if other_cp == target_cfg {
                continue;
            }
            if let Ok((_, ocfg)) = read_run_config(&other_cp) {
                for p in self.model_owned_paths(&other_cp, &ocfg) {
                    shared_with_others.insert(p);
                }
            }
        }

        let mut remove_items = Vec::new();
        let mut keep_items = Vec::new();
        let mut remove_bytes = 0u64;
        let mut seen = HashSet::new();

        for p in self.model_owned_paths(&target_cfg, &cfg) {
            if !seen.insert(p.clone()) {
                continue;
            }
            let sz = dir_or_file_bytes(&p);
            if shared_with_others.contains(&p) {
                keep_items.push(json!({
                    "path": p.to_string_lossy(),
                    "bytes": sz,
                    "reason": "shared with another installed model",
                }));
            } else {
                remove_bytes += sz;
                remove_items.push(json!({
                    "path": p.to_string_lossy(),
                    "bytes": sz,
                }));
            }
        }

        if let Some(log_str) = cfg.get("log").and_then(|v| v.as_str()) {
            let lp = PathBuf::from(log_str);
            if lp.exists() && seen.insert(lp.clone()) {
                let sz = dir_or_file_bytes(&lp);
                remove_bytes += sz;
                remove_items.push(json!({
                    "path": lp.to_string_lossy(),
                    "bytes": sz,
                }));
            }
        }

        let cfg_sz = dir_or_file_bytes(&target_cfg);
        remove_bytes += cfg_sz;
        remove_items.push(json!({
            "path": target_cfg.to_string_lossy(),
            "bytes": cfg_sz,
        }));

        let gb = ((remove_bytes as f64) / 1e8).round() / 10.0;
        let plan = json!({
            "model": model_id,
            "bytes": remove_bytes,
            "gb": gb,
            "remove": remove_items,
            "keep": keep_items,
        });

        if !confirm {
            return Ok(json!({
                "summary": format!("Plan: delete {model_id} ({gb:.1} GB). Nothing was done yet."),
                "plan": plan,
            }));
        }

        if let Some(tr) = self.tracked_server() {
            let ended = tr.get("ended").and_then(|v| v.as_bool()) == Some(true);
            if !ended && tr.get("model").and_then(|v| v.as_str()) == Some(model_id.as_str()) {
                return Err(McpToolError::Tool(
                    "this model is running: stop it first".to_string(),
                ));
            }
        }

        let mut failed = Vec::new();
        let mut gguf_parents = HashSet::new();
        if let Some(arr) = plan.get("remove").and_then(|v| v.as_array()) {
            for item in arr {
                let Some(ps) = item.get("path").and_then(|v| v.as_str()) else {
                    continue;
                };
                let p = PathBuf::from(ps);
                if p.extension().and_then(|e| e.to_str()) == Some("gguf") {
                    if let Some(parent) = p.parent() {
                        gguf_parents.insert(parent.to_path_buf());
                    }
                }
                let res = if p.is_dir() && !fs::symlink_metadata(&p).map(|m| m.file_type().is_symlink()).unwrap_or(false) {
                    fs::remove_dir_all(&p)
                } else {
                    match fs::remove_file(&p) {
                        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
                        other => other,
                    }
                };
                if let Err(e) = res {
                    if p.exists() {
                        failed.push(format!(
                            "{}: {e}",
                            p.file_name().unwrap_or_default().to_string_lossy()
                        ));
                    }
                }
            }
        }
        for gp in gguf_parents {
            let _ = fs::remove_dir(&gp);
        }

        let suffix = if failed.is_empty() {
            String::new()
        } else {
            format!("; could not remove {} item(s)", failed.len())
        };
        Ok(json!({
            "summary": format!("Deleted {model_id} ({gb:.1} GB){suffix}"),
            "plan": plan,
            "failed": failed,
        }))
    }

    pub fn tool_strata_install(&mut self, args: &Map<String, Value>) -> Result<Value, McpToolError> {
        let raw_val = Value::Object(args.clone());
        let cancel = args
            .get("cancel")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if cancel {
            return Ok(json!({
                "summary": "no install is running",
                "install": Value::Null,
            }));
        }

        let confirm = args
            .get("confirm")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        if args.is_empty() {
            if let Some(ref last) = self.last_direct_install {
                return Ok(last.clone());
            }
        }

        let family_opt = args.get("family").and_then(|v| v.as_str());
        let is_nemo = family_opt
            .map(|f| NEMOCHONK_FAMILIES.contains(&f))
            .unwrap_or(false);
        let is_poly_custom = handles_custom_install(&raw_val);

        if is_nemo || is_poly_custom {
            let hw_json = self.hardware_json();
            if confirm && env::var("POLYSTRATA_LOCAL_PACKAGE").is_ok() {
                let backend = args.get("backend").and_then(|v| v.as_str());
                let is_hip = is_nemo
                    || is_poly_custom
                    || backend == Some("hip")
                    || (backend.is_none()
                        && hw_json
                            .get("engine_vendor")
                            .and_then(|v| v.as_str())
                            .map(|s| s.eq_ignore_ascii_case("amd"))
                            .unwrap_or(false));
                if is_hip {
                    if let Some(pkg) = self.src.parent() {
                        if let Ok(cache) = strata_core::paths::resource_home(pkg) {
                            let _ = fs::create_dir_all(&cache);
                            if let Ok(_lock) =
                                FileLock::acquire_exclusive(&cache.join(".prepare.lock"))
                            {
                                resources::ensure_resource(pkg, &cache, "gpu")
                                    .map_err(|e| McpToolError::Tool(e.to_string()))?;
                            }
                        }
                    }
                }
            }
            let runtime = env::var("POLYSTRATA_GPU_RUNTIME_DIR").unwrap_or_default();
            let res = prepare_model(&self.src, &self.root, &hw_json, &raw_val, &runtime)
                .map_err(|e| McpToolError::Tool(e.to_string()))?;
            if confirm {
                self.last_direct_install = Some(res.clone());
            }
            return Ok(res);
        }

        if args.get("gpu").is_some() && args.get("gpus").is_some() {
            return Err(McpToolError::Tool(
                "give gpu (one card) or gpus (several), not both".to_string(),
            ));
        }

        let hw = self.hardware();
        let rec = recommend_for_hardware(&hw);
        let families = builtin_families();

        let (family, model) = match (
            family_opt,
            args.get("model").and_then(|v| v.as_str()),
        ) {
            (None, None) => {
                let Some(rf) = rec.get("family").and_then(|v| v.as_str()) else {
                    let why = rec
                        .get("why")
                        .and_then(|v| v.as_str())
                        .unwrap_or("insufficient memory");
                    return Err(McpToolError::Tool(format!(
                        "no model was given and none fits this PC: {why}"
                    )));
                };
                let rm = rec.get("model").and_then(|v| v.as_str()).unwrap_or("Q2_0");
                (rf.to_string(), rm.to_string())
            }
            (Some(f), None) => {
                let spec = families.iter().find(|s| s.family == f).ok_or_else(|| {
                    McpToolError::Tool(format!("unknown family {f}"))
                })?;
                let default_m = if rec.get("family").and_then(|v| v.as_str()) == Some(f) {
                    rec.get("model")
                        .and_then(|v| v.as_str())
                        .unwrap_or(&spec.models[0].model)
                        .to_string()
                } else {
                    spec.models[0].model.clone()
                };
                (f.to_string(), default_m)
            }
            (None, Some(m)) => {
                let matching: Vec<&crate::catalog::FamilySpec> = families
                    .iter()
                    .filter(|f| f.models.iter().any(|b| b.model == m))
                    .collect();
                if matching.is_empty() {
                    return Err(McpToolError::Tool(format!("unknown model size {m}")));
                }
                let chosen = matching
                    .iter()
                    .find(|f| f.family == "qwen")
                    .copied()
                    .unwrap_or(matching[0]);
                (chosen.family.clone(), m.to_string())
            }
            (Some(f), Some(m)) => (f.to_string(), m.to_string()),
        };

        let fam_spec = families
            .iter()
            .find(|s| s.family == family)
            .ok_or_else(|| McpToolError::Tool(format!("unknown family {family}")))?;
        let build_spec = fam_spec
            .models
            .iter()
            .find(|b| b.model == model)
            .ok_or_else(|| {
                let avail: Vec<&str> = fam_spec.models.iter().map(|b| b.model.as_str()).collect();
                McpToolError::Tool(format!(
                    "{} has no {model}; its sizes: {}",
                    fam_spec.title,
                    avail.join(", ")
                ))
            })?;

        let context = args
            .get("context")
            .and_then(|v| v.as_u64())
            .unwrap_or_else(|| {
                if fam_spec.engine.as_deref() == Some("poly") {
                    32768
                } else {
                    rec.get("context").and_then(|v| v.as_u64()).unwrap_or(131072)
                }
            });

        let can_vision = build_spec.vision.unwrap_or(fam_spec.vision);
        let vision = match args.get("vision").and_then(|v| v.as_str()) {
            Some(v) if matches!(v, "yes" | "gpu" | "cpu") && !can_vision => {
                return Err(McpToolError::Tool(format!(
                    "images are not available with {} {model} yet: use vision=no",
                    fam_spec.title
                )));
            }
            Some(v) => v.to_string(),
            None => {
                if can_vision && fam_spec.engine.as_deref() != Some("poly") {
                    "yes".to_string()
                } else {
                    "no".to_string()
                }
            }
        };

        let target = if let Some(dd) = args.get("data_dir").and_then(|v| v.as_str()) {
            let p = PathBuf::from(dd);
            if !p.is_absolute() || dd.contains("..") {
                return Err(McpToolError::Tool(
                    "data_dir must be an absolute path without '..'".to_string(),
                ));
            }
            p
        } else {
            self.data_dir()
        };

        let tag = format!("{}{}", fam_spec.tag, model);
        let have_dir = target.join("models").join(&tag);
        let gguf_dir = args.get("gguf_dir").and_then(|v| v.as_str());
        let partly = gguf_dir.is_some()
            || (have_dir.is_dir()
                && fs::read_dir(&have_dir)
                    .ok()
                    .map(|it| {
                        it.flatten().any(|e| {
                            e.file_name().to_string_lossy().contains(".gguf")
                        })
                    })
                    .unwrap_or(false));

        let vision_extra = if matches!(vision.as_str(), "yes" | "gpu" | "cpu") {
            1.0
        } else {
            0.0
        };
        let need_gb = (if partly { 8.0 } else { build_spec.download_gb + 8.0 }) + vision_extra;
        let free_gb = disk_free_gb(&target);
        let disk_short = match free_gb {
            Some(f) if f < need_gb => Some(format!(
                "not enough free disk space for {model}: about {need_gb:.0} GB needed at {}, {f:.0} GB free",
                target.display()
            )),
            _ => None,
        };

        let usable_gpus: Vec<_> = hw.gpus.iter().filter(|g| g.usable).collect();
        let room = crate::catalog::card_room_gb(&usable_gpus);
        let files_gb = if build_spec.mem_total {
            build_spec.ram_gb
        } else {
            build_spec.arena_gb.unwrap_or(build_spec.ram_gb) + 1.0
        };
        let fit = fit_verdict(files_gb, hw.ram_gb, room);
        let installed = self
            .root
            .join(format!("strata-{}.json", tag.to_lowercase()))
            .is_file();

        let setup_cmd = format!(
            "./setup.sh --yes --no-start --family {family} --model {model} --context {context} --vision {vision}"
        );
        let mut plan = Map::new();
        plan.insert("title".to_string(), json!(format!("{} {model}", fam_spec.title)));
        plan.insert("family".to_string(), json!(family));
        plan.insert("model".to_string(), json!(model));
        plan.insert("context".to_string(), json!(context));
        plan.insert("images".to_string(), json!(vision));
        plan.insert("download_gb".to_string(), json!(build_spec.download_gb));
        plan.insert("partly_downloaded".to_string(), json!(partly));
        plan.insert("files_complete".to_string(), Value::Null);
        plan.insert("download_left_gb".to_string(), Value::Null);
        plan.insert("ram".to_string(), json!(fit));
        plan.insert("data_folder".to_string(), json!(target.to_string_lossy()));
        plan.insert("model_folder".to_string(), json!(have_dir.to_string_lossy()));
        plan.insert("disk_free_gb".to_string(), json!(free_gb));
        plan.insert("disk_needed_gb".to_string(), json!(need_gb.round() as i64));
        plan.insert("disk_short".to_string(), json!(disk_short));
        plan.insert("already_installed".to_string(), json!(installed));
        plan.insert("setup_command".to_string(), json!(setup_cmd));
        plan.insert(
            "takes".to_string(),
            json!("about 20-90 minutes, mostly the download; the PC stays usable"),
        );
        plan.insert(
            "recommended_for_this_pc".to_string(),
            if rec.get("model").and_then(|v| v.as_str()).is_some() {
                rec
            } else {
                Value::Null
            },
        );
        if installed {
            plan.insert(
                "note".to_string(),
                json!("this model is already installed: running setup again updates the engine and applies the options (finished steps are skipped)"),
            );
        }
        if fam_spec.experimental || build_spec.experimental {
            plan.insert("experimental".to_string(), json!(true));
        }
        let plan_val = Value::Object(plan);

        if !confirm {
            let dl = build_spec.download_gb;
            let partly_note = if partly {
                " at most; part of it is already here"
            } else {
                ""
            };
            return Ok(json!({
                "summary": format!(
                    "Plan: install {} {model} ({dl:.0} GB download{partly_note}). Nothing was done yet: ask the user, then call strata_install again with the same arguments and confirm=true.",
                    fam_spec.title
                ),
                "plan": plan_val,
            }));
        }

        if let Some(short) = disk_short {
            return Err(McpToolError::Tool(short));
        }

        // If gguf_dir is supplied and family is a strata-poly or nemochonk family, prepare directly in pure Rust!
        if gguf_dir.is_some()
            && (strata_core::gguf::family_allowed_archs(&family).is_some()
                || crate::prepare::NEMOCHONK_FAMILIES.contains(&family.as_str()))
        {
            let hw_json = self.hardware_json();
            let runtime = env::var("POLYSTRATA_GPU_RUNTIME_DIR").unwrap_or_default();
            let res = prepare_model(&self.src, &self.root, &hw_json, &raw_val, &runtime)
                .map_err(|e| McpToolError::Tool(e.to_string()))?;
            self.last_direct_install = Some(res.clone());
            return Ok(res);
        }

        Err(McpToolError::Tool(
            "Download this model in the PolyStrata model manager or pass gguf_dir pointing to local GGUF files.".to_string(),
        ))
    }

    pub fn tool_strata_start(&mut self, args: &Map<String, Value>) -> Result<Value, McpToolError> {
        let model = args.get("model").and_then(|v| v.as_str());
        let wait_seconds = args
            .get("wait_seconds")
            .and_then(|v| v.as_u64())
            .unwrap_or(50);

        let cfg_path = self.find_config(model)?;
        let (_, cfg) =
            read_run_config(&cfg_path).map_err(|e| McpToolError::Tool(e.to_string()))?;
        let report =
            inspect(Some(&cfg_path), None, false).map_err(|e| McpToolError::Tool(e.to_string()))?;
        if report.get("ok").and_then(|v| v.as_bool()) != Some(true) {
            return Err(McpToolError::Tool(format!(
                "{} refers to missing files: repair or reinstall the model first",
                cfg_path.file_name().unwrap_or_default().to_string_lossy()
            )));
        }

        let port = args
            .get("port")
            .and_then(|v| v.as_u64())
            .or_else(|| cfg.get("port").and_then(|v| v.as_u64()))
            .map(|p| p as u16)
            .unwrap_or_else(|| self.default_port());

        if let Some(tr) = self.tracked_server() {
            if tr.get("ended").and_then(|v| v.as_bool()) != Some(true) {
                let tr_port = tr.get("port").and_then(|v| v.as_u64()).unwrap_or(port as u64) as u16;
                let info = self.probe_port(tr_port);
                return Ok(json!({
                    "summary": format!(
                        "PolyStrata is already {} ({}, port {tr_port}, started by this MCP server)",
                        if info.is_some() { "running" } else { "loading" },
                        tr.get("model").and_then(|v| v.as_str()).unwrap_or("strata")
                    ),
                    "server": info,
                }));
            }
        }

        if let Some(info) = self.probe_port(port) {
            if info.get("other").and_then(|v| v.as_bool()) != Some(true) {
                return Ok(json!({
                    "summary": format!(
                        "a PolyStrata server already runs on port {port} ({}), started outside this MCP server",
                        info.get("model").and_then(|v| v.as_str()).unwrap_or("strata")
                    ),
                    "server": info,
                }));
            }
            return Err(McpToolError::Tool(format!(
                "port {port} is used by another program; choose another port"
            )));
        }
        if !port_is_free(port) {
            return Err(McpToolError::Tool(format!(
                "port {port} is used by another program; choose another port"
            )));
        }

        let exe = env::current_exe().map_err(|e| McpToolError::Tool(e.to_string()))?;
        let _ = fs::create_dir_all(&self.state_dir);
        let log_path = self.state_dir.join("server.log");
        let log_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .map_err(|e| McpToolError::Tool(e.to_string()))?;
        let log_err = log_file
            .try_clone()
            .map_err(|e| McpToolError::Tool(e.to_string()))?;

        let mut cmd = Command::new(exe);
        cmd.arg("serve")
            .arg("--config")
            .arg(&cfg_path)
            .arg("--port")
            .arg(port.to_string())
            .stdin(Stdio::null())
            .stdout(Stdio::from(log_file))
            .stderr(Stdio::from(log_err));
        if let Some(g) = args.get("gpu").and_then(|v| v.as_u64()) {
            cmd.arg("--gpu").arg(g.to_string());
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| McpToolError::Tool(format!("failed to spawn server: {e}")))?;
        let pid = child.id();
        let ident = proc_start_token(pid);
        let model_name = cfg
            .get("model_name")
            .and_then(|v| v.as_str())
            .unwrap_or("strata")
            .to_string();
        let now_ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        self.write_state(
            "server",
            Some(&json!({
                "pid": pid,
                "ident": ident,
                "port": port,
                "model": model_name,
                "config": cfg_path.file_name().unwrap_or_default().to_string_lossy(),
                "log": log_path.to_string_lossy(),
                "started": now_ts.to_string(),
            })),
        );

        let deadline = Instant::now() + Duration::from_secs(wait_seconds);
        loop {
            if let Ok(Some(status)) = child.try_wait() {
                self.write_state("server", None);
                let tail = read_tail_lines(&log_path, 15);
                return Err(McpToolError::Tool(format!(
                    "PolyStrata stopped while starting ({status}). Its last output:\n{}",
                    tail.join("\n")
                )));
            }
            if let Some(mut info) = self.probe_port(port) {
                if info.get("other").and_then(|v| v.as_bool()) != Some(true) {
                    info["pid"] = json!(pid);
                    self.children.push(child);
                    return Ok(json!({
                        "summary": format!(
                            "PolyStrata is running: {} on http://127.0.0.1:{port}/v1",
                            info.get("model").and_then(|v| v.as_str()).unwrap_or(&model_name)
                        ),
                        "server": info,
                    }));
                }
            }
            if Instant::now() >= deadline {
                self.children.push(child);
                let last_line = read_tail_lines(&log_path, 1).into_iter().last();
                return Ok(json!({
                    "summary": format!(
                        "PolyStrata is loading {model_name} (this takes 1-3 minutes). Check with strata_status in a minute."
                    ),
                    "loading": {
                        "pid": pid,
                        "port": port,
                        "last_log_line": last_line,
                    }
                }));
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    }

    pub fn tool_strata_stop(&mut self, args: &Map<String, Value>) -> Result<Value, McpToolError> {
        let explicit_port = args
            .get("port")
            .and_then(|v| v.as_u64())
            .map(|p| p as u16);
        let force = args.get("force").and_then(|v| v.as_bool()).unwrap_or(false);

        let mut tracked = self.tracked_server();
        if tracked
            .as_ref()
            .and_then(|t| t.get("ended"))
            .and_then(|v| v.as_bool())
            == Some(true)
        {
            self.write_state("server", None);
            tracked = None;
        }

        if let Some(tr) = tracked {
            let port = tr.get("port").and_then(|v| v.as_u64()).unwrap_or(8080) as u16;
            let pid = tr.get("pid").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            let ident = tr.get("ident").and_then(|v| v.as_str());
            let key = self.api_key_for(port);

            let (st_code, st_body) = http_request_json(
                "GET",
                &format!("http://127.0.0.1:{port}/status"),
                None,
                key.as_deref(),
                3000,
            );
            if st_code == 200
                && st_body
                    .as_ref()
                    .and_then(|b| b.get("busy"))
                    .and_then(|v| v.as_bool())
                    == Some(true)
                && !force
            {
                return Err(McpToolError::Tool(
                    "a request is running on PolyStrata right now; wait for it, or call strata_stop with force=true to stop anyway".to_string(),
                ));
            }

            let (un_code, un_body) = http_request_json(
                "POST",
                &format!("http://127.0.0.1:{port}/unload"),
                None,
                key.as_deref(),
                120_000,
            );
            if un_code == 409 && !force {
                return Err(McpToolError::Tool(
                    "PolyStrata is busy (a request is running or queued); call again with force=true to stop anyway".to_string(),
                ));
            }
            let unloaded = un_body
                .as_ref()
                .and_then(|b| b.get("status"))
                .cloned()
                .unwrap_or(Value::Null);

            #[cfg(unix)]
            if pid > 0 && proc_alive(pid, ident) {
                unsafe {
                    if libc::kill(-(pid as i32), libc::SIGTERM) != 0 {
                        let _ = libc::kill(pid as i32, libc::SIGTERM);
                    }
                }
            }
            let deadline = Instant::now() + Duration::from_secs(10);
            while pid > 0 && proc_alive(pid, ident) && Instant::now() < deadline {
                self.reap_children();
                std::thread::sleep(Duration::from_millis(100));
            }
            let clean = !(pid > 0 && proc_alive(pid, ident));
            #[cfg(unix)]
            if !clean {
                unsafe {
                    let _ = libc::kill(-(pid as i32), libc::SIGKILL);
                    let _ = libc::kill(pid as i32, libc::SIGKILL);
                }
                std::thread::sleep(Duration::from_millis(200));
            }
            self.reap_children();
            self.write_state("server", None);
            return Ok(json!({
                "summary": "PolyStrata stopped",
                "model": tr.get("model"),
                "port": port,
                "engine_unloaded": unloaded,
                "ended_cleanly": clean,
            }));
        }

        for p in self.candidate_ports(explicit_port) {
            if let Some(info) = self.probe_port(p) {
                if info.get("other").and_then(|v| v.as_bool()) != Some(true) {
                    let key = self.api_key_for(p);
                    let (code, body) = http_request_json(
                        "POST",
                        &format!("http://127.0.0.1:{p}/unload"),
                        None,
                        key.as_deref(),
                        120_000,
                    );
                    if code == 409 && !force {
                        return Err(McpToolError::Tool(
                            "PolyStrata is busy (a request is running); try again when it is done"
                                .to_string(),
                        ));
                    }
                    if code == 401 {
                        return Err(McpToolError::Tool(
                            "PolyStrata (started outside this MCP server) wants an API key this folder's configs do not have"
                                .to_string(),
                        ));
                    }
                    let r = body
                        .as_ref()
                        .and_then(|b| b.get("status"))
                        .cloned()
                        .unwrap_or(Value::Null);
                    return Ok(json!({
                        "summary": format!(
                            "PolyStrata on port {p} was started outside this MCP server, so only its model was unloaded"
                        ),
                        "port": p,
                        "engine_unloaded": r,
                    }));
                }
            }
        }

        Ok(json!({ "summary": "PolyStrata is not running" }))
    }

    pub fn tool_strata_logs(&self, args: &Map<String, Value>) -> Result<Value, McpToolError> {
        let source = args
            .get("source")
            .and_then(|v| v.as_str())
            .unwrap_or("server");
        let lines = args
            .get("lines")
            .and_then(|v| v.as_u64())
            .unwrap_or(80)
            .clamp(1, 500) as usize;

        let path = match source {
            "setup" => self.state_dir.join("setup.log"),
            "server" => self.state_dir.join("server.log"),
            "engine" => {
                let model = args.get("model").and_then(|v| v.as_str());
                let cfg_path = self.find_config(model)?;
                let (_, cfg) =
                    read_run_config(&cfg_path).map_err(|e| McpToolError::Tool(e.to_string()))?;
                let raw = cfg
                    .get("log")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        McpToolError::Tool(format!(
                            "{} names no engine log",
                            cfg_path.file_name().unwrap_or_default().to_string_lossy()
                        ))
                    })?;
                let lp = PathBuf::from(raw);
                let allowed_roots = [
                    self.root.canonicalize().unwrap_or_else(|_| self.root.clone()),
                    self.data_dir()
                        .canonicalize()
                        .unwrap_or_else(|_| self.data_dir()),
                ];
                let check_dir = lp
                    .parent()
                    .and_then(|p| p.canonicalize().ok())
                    .unwrap_or_else(|| lp.clone());
                if !allowed_roots.iter().any(|r| check_dir.starts_with(r)) {
                    return Err(McpToolError::Tool(format!(
                        "log {raw} is outside the PolyStrata folder and its data folder: not shown"
                    )));
                }
                lp
            }
            other => return Err(McpToolError::Tool(format!("unknown log source: {other}"))),
        };

        if !path.is_file() {
            return Ok(json!({
                "summary": format!("no {source} log yet ({})", path.display()),
                "log": path.to_string_lossy(),
                "lines": [],
            }));
        }
        let tail = read_tail_lines(&path, lines);
        Ok(json!({
            "summary": format!("last {} lines of the {source} log", tail.len()),
            "log": path.to_string_lossy(),
            "lines": tail,
        }))
    }

    pub fn tool_strata_benchmark(&self, args: &Map<String, Value>) -> Result<Value, McpToolError> {
        let explicit_port = args
            .get("port")
            .and_then(|v| v.as_u64())
            .map(|p| p as u16);
        let max_tokens = args
            .get("max_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(200)
            .clamp(16, 512);

        let mut target = None;
        for p in self.candidate_ports(explicit_port) {
            if let Some(info) = self.probe_port(p) {
                if info.get("other").and_then(|v| v.as_bool()) != Some(true) {
                    target = Some(info);
                    break;
                }
            }
        }
        let Some(target) = target else {
            return Err(McpToolError::Tool(
                "PolyStrata is not running: start it first (strata_start)".to_string(),
            ));
        };

        let port = target.get("port").and_then(|v| v.as_u64()).unwrap_or(8080) as u16;
        let key = self.api_key_for(port);
        let (st_code, st_val) = http_request_json(
            "GET",
            &format!("http://127.0.0.1:{port}/status"),
            None,
            key.as_deref(),
            3000,
        );
        if st_code == 200 {
            if let Some(ref st) = st_val {
                let busy = st.get("busy").and_then(|v| v.as_bool()).unwrap_or(false);
                let queued = st.get("queued").and_then(|v| v.as_u64()).unwrap_or(0) > 0;
                if busy || queued {
                    return Err(McpToolError::Tool(
                        "PolyStrata is busy with a request; run the speed test when it is idle"
                            .to_string(),
                    ));
                }
            }
        }

        let body = json!({
            "model": target.get("model").and_then(|v| v.as_str()).unwrap_or("strata"),
            "max_tokens": max_tokens,
            "temperature": 0,
            "reasoning_effort": "none",
            "stream": false,
            "messages": [{ "role": "user", "content": BENCH_PROMPT }],
        });

        let t0 = Instant::now();
        let (code, resp) = http_request_json(
            "POST",
            &format!("http://127.0.0.1:{port}/v1/chat/completions"),
            Some(&body),
            key.as_deref(),
            600_000,
        );
        let wall = t0.elapsed().as_secs_f64();
        let Some(r) = resp.filter(|_| code == 200) else {
            return Err(McpToolError::Tool(format!(
                "the request failed (HTTP {code})"
            )));
        };

        let usage = r.get("usage").cloned().unwrap_or_else(|| json!({}));
        let tm = r.get("timings").cloned().unwrap_or_else(|| json!({}));
        let n = usage
            .get("completion_tokens")
            .and_then(|v| v.as_u64())
            .or_else(|| tm.get("predicted_n").and_then(|v| v.as_u64()))
            .unwrap_or(0);
        let out_tok_s = tm
            .get("predicted_per_second")
            .and_then(|v| v.as_f64())
            .map(|x| (x * 10.0).round() / 10.0);
        let prompt_tok_s = tm
            .get("prompt_per_second")
            .and_then(|v| v.as_f64())
            .map(|x| (x * 10.0).round() / 10.0);
        let wall_tok_s = if wall > 0.0 && n > 0 {
            Some(((n as f64 / wall) * 10.0).round() / 10.0)
        } else {
            None
        };
        let speed = out_tok_s.or(wall_tok_s).unwrap_or(0.0);
        let finish_reason = r
            .get("choices")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
            .and_then(|c| c.get("finish_reason"))
            .cloned()
            .unwrap_or(Value::Null);

        Ok(json!({
            "model": r.get("model"),
            "port": port,
            "prompt_tokens": usage.get("prompt_tokens"),
            "output_tokens": n,
            "wall_s": (wall * 100.0).round() / 100.0,
            "output_tok_s": out_tok_s,
            "prompt_tok_s": prompt_tok_s,
            "wall_tok_s": wall_tok_s,
            "finish_reason": finish_reason,
            "settings": format!("greedy (temperature 0), thinking off, max_tokens {max_tokens}, a fixed story prompt"),
            "summary": format!("{n} tokens at {speed:.1} tokens/s, {wall:.1} s in total"),
            "note": "output speed depends on the context length, the GPU's free VRAM and what else the PC does; the first request after a start is slower",
        }))
    }

    pub fn tool_strata_connect_info(&self, args: &Map<String, Value>) -> Result<Value, McpToolError> {
        let explicit_port = args
            .get("port")
            .and_then(|v| v.as_u64())
            .map(|p| p as u16);

        let mut target = None;
        for p in self.candidate_ports(explicit_port) {
            if let Some(info) = self.probe_port(p) {
                if info.get("other").and_then(|v| v.as_bool()) != Some(true) {
                    target = Some(info);
                    break;
                }
            }
        }

        let cfgs = self.config_files();
        let port = explicit_port
            .or_else(|| {
                target
                    .as_ref()
                    .and_then(|t| t.get("port"))
                    .and_then(|v| v.as_u64())
                    .map(|p| p as u16)
            })
            .or_else(|| {
                cfgs.first()
                    .and_then(|c| read_run_config(c).ok())
                    .and_then(|(_, v)| v.get("port").and_then(|x| x.as_u64()))
                    .map(|p| p as u16)
            })
            .unwrap_or_else(|| self.default_port());

        let model = target
            .as_ref()
            .and_then(|t| t.get("model"))
            .and_then(|v| v.as_str())
            .unwrap_or("strata");
        let key_needed = target
            .as_ref()
            .and_then(|t| t.get("api_key_required"))
            .and_then(|v| v.as_bool())
            .unwrap_or_else(|| self.api_key_for(port).is_some());
        let key = if key_needed {
            "<your api_key from strata-<model>.json>"
        } else {
            "none"
        };
        let base = format!("http://127.0.0.1:{port}");
        let auth_part = if key_needed {
            format!("-H \"Authorization: Bearer {key}\" ")
        } else {
            String::new()
        };

        Ok(json!({
            "summary": format!(
                "PolyStrata {} at {base}: OpenAI base URL {base}/v1, Anthropic base URL {base} ({})",
                if target.is_some() { "runs" } else { "will run" },
                if key_needed { "an API key is required" } else { "any API key works" }
            ),
            "running": target.is_some(),
            "openai_base_url": format!("{base}/v1"),
            "anthropic_base_url": base,
            "anthropic_messages_endpoint": format!("{base}/v1/messages"),
            "chat_page": format!("{base}/"),
            "model": model,
            "api_key": if key_needed {
                "required: the \"api_key\" value in the PolyStrata folder's strata-<model>.json"
            } else {
                "not required (send any value)"
            },
            "examples": {
                "claude_code": {
                    "env": {
                        "ANTHROPIC_BASE_URL": base,
                        "ANTHROPIC_AUTH_TOKEN": key,
                        "ANTHROPIC_MODEL": "claude-sonnet-4-5",
                    },
                    "note": "Claude Code needs a Claude model name it knows; PolyStrata ignores the name",
                },
                "codex_cli": {
                    "file": "~/.codex/config.toml",
                    "toml": format!(
                        "model = \"{model}\"\nmodel_provider = \"strata\"\n\n[model_providers.strata]\nname = \"PolyStrata\"\nbase_url = \"{base}/v1\"\nwire_api = \"chat\""
                    ),
                },
                "openai_python": format!(
                    "from openai import OpenAI\nclient = OpenAI(base_url=\"{base}/v1\", api_key=\"{key}\")\nr = client.chat.completions.create(model=\"{model}\", messages=[{{\"role\": \"user\", \"content\": \"Hello!\"}}])\nprint(r.choices[0].message.content)"
                ),
                "curl": format!(
                    "curl {base}/v1/chat/completions -H \"Content-Type: application/json\" {auth_part}-d '{{\"model\": \"{model}\", \"messages\": [{{\"role\": \"user\", \"content\": \"Hello!\"}}]}}'"
                ),
                "openai_compatible_apps": {
                    "base_url": format!("{base}/v1"),
                    "api_key": key,
                    "model": model,
                    "apps": format!(
                        "Cursor (Settings > Models > OpenAI base URL override), Continue, Open WebUI, LM Studio clients, aider (--openai-api-base {base}/v1)"
                    ),
                },
            },
            "other_devices": "the server listens on this PC only; to reach it from your network, run setup with --host 0.0.0.0 --api-key <secret> (docs/DETAILS.md, 'Using it')",
        }))
    }

    pub fn call_tool(&mut self, name: &str, raw_args: Option<&Value>) -> Result<Value, McpToolError> {
        let defs = tool_definitions();
        let def = defs
            .iter()
            .find(|d| d.get("name").and_then(|v| v.as_str()) == Some(name))
            .ok_or_else(|| McpToolError::UnknownTool(name.to_string()))?;
        let clean = validate_against_schema(&def["inputSchema"], raw_args)?;

        match name {
            "strata_status" => self.tool_strata_status(&clean),
            "strata_models" => self.tool_strata_models(),
            "strata_remove" => self.tool_strata_remove(&clean),
            "strata_install" => self.tool_strata_install(&clean),
            "strata_start" => self.tool_strata_start(&clean),
            "strata_stop" => self.tool_strata_stop(&clean),
            "strata_logs" => self.tool_strata_logs(&clean),
            "strata_benchmark" => self.tool_strata_benchmark(&clean),
            "strata_connect_info" => self.tool_strata_connect_info(&clean),
            other => Err(McpToolError::UnknownTool(other.to_string())),
        }
    }

    fn wrap_tool_content(&self, res: Value, is_error: bool) -> Value {
        let text = serde_json::to_string_pretty(&res).unwrap_or_else(|_| "{}".to_string());
        let mut out = Map::new();
        out.insert(
            "content".to_string(),
            json!([{ "type": "text", "text": text }]),
        );
        out.insert("isError".to_string(), json!(is_error));
        if self.protocol.as_str() >= "2025-06-18" {
            out.insert("structuredContent".to_string(), res);
        }
        Value::Object(out)
    }

    pub fn handle_message(&mut self, msg: &Value) -> Option<Value> {
        let Some(obj) = msg.as_object() else {
            return Some(json!({
                "jsonrpc": "2.0",
                "id": Value::Null,
                "error": { "code": -32600, "message": "invalid request" }
            }));
        };
        if obj.get("jsonrpc").and_then(|v| v.as_str()) != Some("2.0") {
            let id = obj.get("id").cloned().unwrap_or(Value::Null);
            return Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32600, "message": "invalid request" }
            }));
        }
        let Some(method) = obj.get("method").and_then(|v| v.as_str()) else {
            // Response message; ignore.
            return None;
        };
        if !obj.contains_key("id") {
            // JSON-RPC notification (e.g. `notifications/initialized`): never emit a response.
            return None;
        }
        let id = obj.get("id").cloned().unwrap_or(Value::Null);
        let params_val = obj.get("params").cloned().unwrap_or_else(|| json!({}));
        let Some(params) = params_val.as_object() else {
            return Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32602, "message": "params must be an object" }
            }));
        };

        match method {
            "initialize" => {
                let asked = params
                    .get("protocolVersion")
                    .and_then(|v| v.as_str())
                    .unwrap_or(PROTOCOL_DEFAULT);
                self.protocol = if PROTOCOLS.contains(&asked) {
                    asked.to_string()
                } else {
                    PROTOCOL_DEFAULT.to_string()
                };
                Some(json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "protocolVersion": self.protocol,
                        "capabilities": { "tools": { "listChanged": false } },
                        "serverInfo": {
                            "name": "strata",
                            "title": "PolyStrata",
                            "version": VERSION,
                        },
                        "instructions": INSTRUCTIONS,
                    }
                }))
            }
            "ping" => Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {}
            })),
            "tools/list" => Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "tools": tool_definitions() }
            })),
            "resources/list" => Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "resources": [] }
            })),
            "prompts/list" => Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": { "prompts": [] }
            })),
            "tools/call" => {
                let Some(name) = params.get("name").and_then(|v| v.as_str()) else {
                    return Some(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32602, "message": "unknown tool: None" }
                    }));
                };
                match self.call_tool(name, params.get("arguments")) {
                    Ok(res) => Some(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": self.wrap_tool_content(res, false),
                    })),
                    Err(McpToolError::UnknownTool(t)) => Some(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32602, "message": format!("unknown tool: {t}") }
                    })),
                    Err(McpToolError::InvalidParams(msg)) => Some(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "error": { "code": -32602, "message": msg }
                    })),
                    Err(McpToolError::Tool(err_msg)) => Some(json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": self.wrap_tool_content(json!({ "error": err_msg }), true),
                    })),
                }
            }
            _ => Some(json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("method not found: {method}") }
            })),
        }
    }

    pub fn serve_streams<R: BufRead, W: Write>(
        &mut self,
        reader: R,
        mut writer: W,
    ) -> Result<()> {
        for line_res in reader.lines() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let parsed: Result<Value, _> = serde_json::from_str(trimmed);
            match parsed {
                Err(_) => {
                    let err = json!({
                        "jsonrpc": "2.0",
                        "id": Value::Null,
                        "error": { "code": -32700, "message": "parse error" }
                    });
                    writeln!(writer, "{}", serde_json::to_string(&err)?)?;
                    writer.flush()?;
                }
                Ok(Value::Array(batch)) => {
                    let mut responses = Vec::new();
                    for item in &batch {
                        if let Some(r) = self.handle_message(item) {
                            responses.push(r);
                        }
                    }
                    if !responses.is_empty() {
                        writeln!(writer, "{}", serde_json::to_string(&responses)?)?;
                        writer.flush()?;
                    }
                }
                Ok(msg) => {
                    if let Some(resp) = self.handle_message(&msg) {
                        writeln!(writer, "{}", serde_json::to_string(&resp)?)?;
                        writer.flush()?;
                    }
                }
            }
        }
        Ok(())
    }
}

impl Drop for McpServer {
    fn drop(&mut self) {
        for child in &mut self.children {
            if matches!(child.try_wait(), Ok(None)) {
                let _ = child.kill();
            }
        }
    }
}

/// Run the JSON-RPC 2.0 MCP server over stdin/stdout (`tools/strata_mcp.py` entrypoint).
pub fn run_mcp_stdio(root: Option<PathBuf>, src: Option<PathBuf>) -> Result<()> {
    let resolved_root = root.unwrap_or_else(install_dir);
    let resolved_src = src.unwrap_or_else(package_root);
    let mut server = McpServer::new(resolved_root, resolved_src);
    let stdin = io::stdin();
    let stdout = io::stdout();
    let reader = stdin.lock();
    let writer = stdout.lock();
    server.serve_streams(reader, writer).context("MCP stdio loop failed")
}
