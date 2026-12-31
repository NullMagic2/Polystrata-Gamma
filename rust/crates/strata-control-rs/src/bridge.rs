//! Isolated JSON-lines bridge to PolyStrata's installer and catalog (`polystrata_bridge.py`).
//! Reads `{"id": ..., "name": ..., "args": ...}` lines from stdin and writes
//! `{"id": ..., "result": ...}` or `{"id": ..., "error": ...}` lines to stdout.

use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde_json::{json, Map, Value};
use strata_core::hardware::HardwareReport;
use strata_core::paths::{resource_home, FileLock};

use crate::catalog::build_strata_models_response;
use crate::mcp::{tool_definitions, McpServer};
use crate::prepare::{
    handles_custom_install, prepare_nemochonk, prepare_poly_gguf, NEMOCHONK_FAMILIES,
};
use crate::resources;

pub struct PolyBridge {
    pub root: PathBuf,
    pub install: PathBuf,
    pub mcp: McpServer,
    pub nemo_result: Option<Value>,
}

impl PolyBridge {
    pub fn new(root: PathBuf, install: PathBuf) -> Self {
        let mcp = McpServer::new(install.clone(), root.clone());
        Self {
            root,
            install,
            mcp,
            nemo_result: None,
        }
    }

    pub fn with_hardware(root: PathBuf, install: PathBuf, hw: HardwareReport) -> Self {
        let mcp = McpServer::new(install.clone(), root.clone()).with_hardware(hw);
        Self {
            root,
            install,
            mcp,
            nemo_result: None,
        }
    }

    fn execute_inner(&mut self, request: &Value) -> Result<Value> {
        let Some(req_obj) = request.as_object() else {
            bail!("request must be a JSON object");
        };
        let name = req_obj
            .get("name")
            .and_then(|v| v.as_str())
            .context("missing tool name")?;

        let defs = tool_definitions();
        let def = defs
            .iter()
            .find(|d| d.get("name").and_then(|v| v.as_str()) == Some(name))
            .with_context(|| format!("unknown tool: {name}"))?;

        let allowed_props = def
            .get("inputSchema")
            .and_then(|s| s.get("properties"))
            .and_then(|p| p.as_object())
            .cloned()
            .unwrap_or_default();

        let raw_args = req_obj
            .get("args")
            .cloned()
            .unwrap_or_else(|| Value::Object(Map::new()));
        let raw_map = raw_args.as_object().cloned().unwrap_or_default();

        let mut args = Map::new();
        for (k, v) in &raw_map {
            if allowed_props.contains_key(k) && !v.is_null() {
                args.insert(k.clone(), v.clone());
            }
        }

        let poly_custom = name == "strata_install" && handles_custom_install(&raw_args);
        let raw_family = raw_map
            .get("family")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if name == "strata_install" && (poly_custom || NEMOCHONK_FAMILIES.contains(&raw_family)) {
            for extra_key in ["custom_label", "attention_mode", "drafting", "low_ram"] {
                if let Some(val) = raw_map.get(extra_key) {
                    if !val.is_null() {
                        args.insert(extra_key.to_string(), val.clone());
                    }
                }
            }
        }

        let arg_family = args
            .get("family")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let is_nemo = NEMOCHONK_FAMILIES.contains(&arg_family);
        let direct_family = is_nemo || poly_custom;
        let confirm = args.get("confirm") == Some(&Value::Bool(true));

        let hw = self.mcp.hardware();
        let hw_json = self.mcp.hardware_json();

        if env::var("POLYSTRATA_LOCAL_PACKAGE").is_ok() && name == "strata_install" && confirm {
            let backend = args.get("backend").and_then(|v| v.as_str());
            let hip = direct_family
                || backend == Some("hip")
                || (backend.is_none() && hw.engine_vendor.eq_ignore_ascii_case("amd"));
            if hip && direct_family {
                if let Some(pkg) = self.root.parent() {
                    let cache = resource_home(pkg)?;
                    fs::create_dir_all(&cache)?;
                    let _lock = FileLock::acquire_exclusive(&cache.join(".prepare.lock"))?;
                    resources::ensure_resource(pkg, &cache, "gpu")?;
                }
            }
        }

        let args_val = Value::Object(args.clone());
        let mut result = if name == "strata_install" && is_nemo {
            let runtime = env::var("POLYSTRATA_GPU_RUNTIME_DIR").unwrap_or_default();
            let res = prepare_nemochonk(&self.root, &self.install, &hw_json, &args_val, &runtime)?;
            if confirm {
                self.nemo_result = Some(res.clone());
            }
            res
        } else if name == "strata_install" && poly_custom {
            let runtime = env::var("POLYSTRATA_GPU_RUNTIME_DIR").unwrap_or_default();
            let res = prepare_poly_gguf(&self.root, &self.install, &hw_json, &args_val, &runtime)?;
            if confirm {
                self.nemo_result = Some(res.clone());
            }
            res
        } else if name == "strata_install" && args.is_empty() && self.nemo_result.is_some() {
            self.nemo_result.clone().unwrap()
        } else if name == "strata_models" {
            build_strata_models_response(&self.root, &self.install, &hw, true, self.root.parent())
        } else {
            if name == "strata_install" && confirm {
                self.nemo_result = None;
            }
            self.mcp
                .call_tool(name, Some(&args_val))
                .map_err(|e| anyhow::anyhow!(e.to_string()))?
        };

        if name == "strata_status" {
            if let Some(ref nr) = self.nemo_result {
                if let (Some(res_obj), Some(inst)) = (result.as_object_mut(), nr.get("install")) {
                    res_obj.insert("install".to_string(), inst.clone());
                }
            }
        }

        Ok(result)
    }

    pub fn handle_request(&mut self, request: &Value) -> Value {
        let id = request
            .as_object()
            .and_then(|o| o.get("id"))
            .cloned()
            .unwrap_or(Value::Null);
        match self.execute_inner(request) {
            Ok(result) => json!({
                "id": id,
                "result": result,
            }),
            Err(err) => json!({
                "id": id,
                "error": err.to_string(),
            }),
        }
    }

    pub fn handle_line(&mut self, line: &str) -> Option<String> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return None;
        }
        let resp = match serde_json::from_str::<Value>(trimmed) {
            Ok(req) => self.handle_request(&req),
            Err(err) => json!({
                "id": Value::Null,
                "error": err.to_string(),
            }),
        };
        serde_json::to_string(&resp).ok()
    }

    pub fn serve_streams<R: BufRead, W: Write>(
        &mut self,
        reader: R,
        mut writer: W,
    ) -> Result<()> {
        for line_res in reader.lines() {
            let line = line_res?;
            if let Some(out_line) = self.handle_line(&line) {
                writeln!(writer, "{out_line}")?;
                writer.flush()?;
            }
        }
        Ok(())
    }
}

/// Run the PolyStrata JSON-lines bridge over stdin/stdout (`polystrata_bridge.py` entrypoint).
pub fn run_bridge_stdio(root: &Path, install: &Path) -> Result<()> {
    let mut bridge = PolyBridge::new(root.to_path_buf(), install.to_path_buf());
    let stdin = io::stdin();
    let stdout = io::stdout();
    let reader = stdin.lock();
    let writer = stdout.lock();
    bridge
        .serve_streams(reader, writer)
        .context("PolyStrata bridge stdio loop failed")
}
