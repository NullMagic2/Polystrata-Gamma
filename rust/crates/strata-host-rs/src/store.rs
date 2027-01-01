//! Host state persistence (`store.mjs`), workspaces registry, image models library,
//! agent tools settings (`agent/tools-settings.mjs`), compaction settings (`agent/profile.mjs`),
//! and legacy design/starter engine/models endpoints.

use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Result};
use parking_lot::RwLock;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use strata_core::paths::{home_dir, private_mkdir};
use url::Url;

use crate::hub::EventHub;
use crate::util::{
    disk_space_bytes, expand_tilde_path, now_iso, read_json_or, round_f64, system_time_to_iso,
    uid, write_json_atomic,
};

const IMAGE_CATALOG_JSON: &str =
    include_str!("../data/image-catalog.json");

pub const DEFAULT_THRESHOLD_RATIO: f64 = 0.8;
pub const DEFAULT_HEADROOM_FRACTION: f64 = 0.05;
pub const DEFAULT_RAM_RAG_ACTIVE_TOKENS: i64 = 24000;
pub const RAM_RAG_ACTIVE_MIN: i64 = 8192;
pub const RAM_RAG_ACTIVE_MAX: i64 = 131072;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceEntry {
    pub id: String,
    pub name: String,
    pub path: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
}

pub struct HostStore {
    pub home_dir: PathBuf,
    pub data_dir: PathBuf,
    state_file: PathBuf,
    workspaces_file: PathBuf,
    image_models_file: PathBuf,
    custom_tools_file: PathBuf,
    models_dir: RwLock<PathBuf>,
    pub models_dir_notice: String,
    pub default_workspace: PathBuf,
    state: RwLock<Value>,
    workspaces: RwLock<Vec<WorkspaceEntry>>,
    image_models: RwLock<Value>,
}

impl HostStore {
    pub fn new(
        explicit_data_dir: Option<PathBuf>,
        explicit_models_dir: Option<PathBuf>,
        explicit_workspace_dir: Option<PathBuf>,
    ) -> Result<Self> {
        let (home, data_dir) = resolve_home_and_data(explicit_data_dir)?;
        let _ = private_mkdir(&data_dir);

        let state_file = data_dir.join("state.json");
        let mut state = read_json_or(&state_file, default_state());
        ensure_state_defaults(&mut state);

        let saved_models = state
            .get("modelsDir")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from);
        let (models_dir, models_dir_notice) =
            pick_models_dir(explicit_models_dir, saved_models, &home);
        let _ = fs::create_dir_all(&models_dir);

        let default_workspace = pick_default_workspace(explicit_workspace_dir);
        let _ = fs::create_dir_all(&default_workspace);

        let workspaces_file = data_dir.join("workspaces.json");
        let workspaces = load_workspaces(&workspaces_file, &default_workspace);

        let image_models_file = data_dir.join("image-models.json");
        let image_models = read_json_or(
            &image_models_file,
            json!({
                "schema": 2,
                "selected": "off",
                "applied": "off",
                "installed": {},
                "installedByDirectory": {},
            }),
        );

        let custom_tools_file = data_dir.join("agent").join("custom-tools.json");

        let store = Self {
            home_dir: home,
            data_dir,
            state_file,
            workspaces_file,
            image_models_file,
            custom_tools_file,
            models_dir: RwLock::new(models_dir),
            models_dir_notice,
            default_workspace,
            state: RwLock::new(state),
            workspaces: RwLock::new(workspaces),
            image_models: RwLock::new(image_models),
        };
        store.ensure_custom_tools_file();
        Ok(store)
    }

    pub fn models_dir(&self) -> PathBuf {
        let p = self.models_dir.read().clone();
        let s = p.to_string_lossy();
        if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
        p
    }

    pub fn get_state(&self) -> Value {
        self.state.read().clone()
    }

    pub fn update_state(&self, patch: Map<String, Value>) -> Value {
        let mut guard = self.state.write();
        if let Some(obj) = guard.as_object_mut() {
            for (k, v) in patch {
                obj.insert(k, v);
            }
        }
        let _ = write_json_atomic(&self.state_file, &guard, false);
        guard.clone()
    }

    pub fn app_version(&self) -> String {
        env::var("STRATA_APP_VERSION")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string())
    }

    pub fn setup_state(&self) -> Value {
        let st = self.state.read();
        let setup = st.get("setup").cloned().unwrap_or_else(|| json!({}));
        let mdir = self.models_dir();
        json!({
            "complete": setup.get("complete").and_then(|v| v.as_bool()).unwrap_or(false),
            "dismissed": setup.get("dismissed").and_then(|v| v.as_bool()).unwrap_or(false),
            "choices": setup.get("choices").cloned().unwrap_or_else(|| json!({})),
            "step": setup.get("step").and_then(|v| v.as_u64()).unwrap_or(1),
            "flowVersion": 2,
            "completedAt": setup.get("completedAt").cloned().unwrap_or(Value::Null),
            "history": setup.get("history").cloned().unwrap_or_else(|| json!([])),
            "app": {
                "version": self.app_version(),
                "modelsDir": mdir.to_string_lossy(),
                "dataDir": self.data_dir.to_string_lossy(),
                "modelsDirNotice": self.models_dir_notice,
            }
        })
    }

    pub fn advance_setup_step(&self, body: &Value, hub: &EventHub) -> Value {
        let raw_step = body.get("step").and_then(|v| v.as_i64()).unwrap_or(1);
        let step = raw_step.clamp(1, 4);
        let dismissed = body
            .get("dismissed")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let st = self.get_state();
        let prev_setup = st.get("setup").cloned().unwrap_or_else(|| json!({}));
        let mut choices = prev_setup
            .get("choices")
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();
        if let Some(new_choices) = body.get("choices").and_then(|v| v.as_object()) {
            for (k, v) in new_choices {
                choices.insert(k.clone(), v.clone());
            }
        }
        let mut history = prev_setup
            .get("history")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        history.push(json!({ "step": step, "at": now_iso() }));

        let mut patch = Map::new();
        patch.insert(
            "setup".to_string(),
            json!({
                "flowVersion": 2,
                "complete": false,
                "step": step,
                "dismissed": dismissed,
                "choices": choices,
                "history": history,
                "completedAt": prev_setup.get("completedAt").cloned().unwrap_or(Value::Null),
            }),
        );
        self.update_state(patch);
        let next = self.setup_state();
        hub.send("setup", next.clone());
        next
    }

    pub fn complete_setup(&self, has_loaded_model: bool, hub: &EventHub) -> Result<Value> {
        if !has_loaded_model {
            bail!("Load a model before completing setup.");
        }
        let st = self.get_state();
        let prev_setup = st.get("setup").cloned().unwrap_or_else(|| json!({}));
        let mut next_setup = prev_setup.as_object().cloned().unwrap_or_default();
        next_setup.insert("dismissed".to_string(), Value::Bool(false));
        next_setup.insert("complete".to_string(), Value::Bool(true));
        next_setup.insert("flowVersion".to_string(), json!(2));
        next_setup.insert("step".to_string(), json!(4));
        next_setup.insert("completedAt".to_string(), Value::String(now_iso()));

        let mut patch = Map::new();
        patch.insert("setup".to_string(), Value::Object(next_setup));
        self.update_state(patch);
        let out = self.setup_state();
        hub.send("setup", out.clone());
        Ok(out)
    }

    pub fn validate_and_change_models_dir(&self, raw_dir: &str) -> Result<(PathBuf, bool)> {
        let trimmed = raw_dir.trim();
        if trimmed.is_empty() || trimmed.contains('\0') {
            bail!("Enter a model directory.");
        }
        let expanded = expand_tilde_path(trimmed);
        if !expanded.is_absolute() {
            bail!("Enter the full path to an existing folder.");
        }
        let canon_raw = strata_core::paths::canonicalize_plain(&expanded).map_err(|_| {
            anyhow::anyhow!(
                "This folder is unavailable or not writable. Check the path and folder permissions."
            )
        })?;
        let canon = {
            let s = canon_raw.to_string_lossy();
            if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
                PathBuf::from(format!(r"\\{rest}"))
            } else if let Some(rest) = s.strip_prefix(r"\\?\") {
                PathBuf::from(rest)
            } else {
                canon_raw
            }
        };
        if !canon.is_dir() {
            bail!("This folder is unavailable or not writable. Check the path and folder permissions.");
        }
        if canon.parent().is_none() {
            bail!("Choose a separate folder for models, outside PolyStrata’s app data.");
        }
        if let Ok(canon_data) = strata_core::paths::canonicalize_plain(&self.data_dir) {
            if canon.starts_with(&canon_data) || canon_data.starts_with(&canon) {
                bail!("Choose a separate folder for models, outside PolyStrata’s app data.");
            }
        }
        let prev = self.models_dir();
        let changed = canon != prev;
        if changed {
            *self.models_dir.write() = canon.clone();
            let mut patch = Map::new();
            patch.insert(
                "modelsDir".to_string(),
                Value::String(canon.to_string_lossy().into_owned()),
            );
            self.update_state(patch);
        }
        Ok((canon, changed))
    }

    // ---- Workspaces ----

    pub fn workspaces_list(&self) -> Vec<WorkspaceEntry> {
        self.workspaces.read().clone()
    }

    pub fn primary_workspace(&self) -> PathBuf {
        self.workspaces
            .read()
            .first()
            .map(|w| PathBuf::from(&w.path))
            .unwrap_or_else(|| self.default_workspace.clone())
    }

    pub fn workspace_path_for(&self, workspace_id: Option<&str>) -> PathBuf {
        if let Some(id) = workspace_id {
            if let Some(w) = self.workspaces.read().iter().find(|w| w.id == id) {
                return PathBuf::from(&w.path);
            }
        }
        self.primary_workspace()
    }

    pub fn resolve_known_workspace(
        &self,
        workspace_id: Option<&str>,
        workspace_path: Option<&str>,
    ) -> Option<PathBuf> {
        if let Some(id) = workspace_id.filter(|s| !s.is_empty()) {
            return Some(self.workspace_path_for(Some(id)));
        }
        if let Some(raw_p) = workspace_path.map(str::trim).filter(|s| !s.is_empty()) {
            let target = strata_core::paths::canonicalize_plain(raw_p).unwrap_or_else(|_| PathBuf::from(raw_p));
            let mut allowed = vec![self.default_workspace.clone()];
            for w in self.workspaces.read().iter() {
                allowed.push(PathBuf::from(&w.path));
            }
            for base in allowed {
                let cbase = strata_core::paths::canonicalize_plain(&base).unwrap_or(base);
                if target == cbase || target.starts_with(&cbase) {
                    return Some(target);
                }
            }
            return None;
        }
        Some(self.primary_workspace())
    }

    pub fn add_workspace(&self, raw_path: &str) -> Result<WorkspaceEntry> {
        let trimmed = raw_path.trim();
        if trimmed.is_empty() {
            bail!("Choose a folder first.");
        }
        let expanded = expand_tilde_path(trimmed);
        let meta = fs::metadata(&expanded).map_err(|_| anyhow::anyhow!("That folder doesn't exist."))?;
        if !meta.is_dir() {
            bail!("That's a file, not a folder.");
        }
        let target = strata_core::paths::canonicalize_plain(&expanded).unwrap_or(expanded);
        let target_str = target.to_string_lossy().into_owned();

        let mut guard = self.workspaces.write();
        if guard.iter().any(|w| w.path == target_str) {
            bail!("That folder is already in your workspaces.");
        }
        let name = target
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| target_str.clone());
        let ws = WorkspaceEntry {
            id: uid("ws"),
            name,
            path: target_str,
            aliases: Vec::new(),
        };
        guard.push(ws.clone());
        let val = serde_json::to_value(&*guard)?;
        let _ = write_json_atomic(&self.workspaces_file, &val, false);
        Ok(ws)
    }

    pub fn rename_workspace(&self, id: &str, raw_name: &str) -> Result<Option<WorkspaceEntry>> {
        let name: String = raw_name.trim().chars().take(80).collect();
        if name.is_empty() {
            bail!("Type a name for this workspace.");
        }
        let mut guard = self.workspaces.write();
        let Some(entry) = guard.iter_mut().find(|w| w.id == id) else {
            return Ok(None);
        };
        entry.name = name;
        let updated = entry.clone();
        let val = serde_json::to_value(&*guard)?;
        let _ = write_json_atomic(&self.workspaces_file, &val, false);
        Ok(Some(updated))
    }

    pub fn remove_workspace(&self, id: &str) -> Result<Option<String>> {
        let mut guard = self.workspaces.write();
        if guard.first().map(|w| w.id.as_str()) == Some(id) {
            bail!("The first workspace cannot be removed.");
        }
        let removed_path = guard.iter().find(|w| w.id == id).map(|w| w.path.clone());
        guard.retain(|w| w.id != id);
        let val = serde_json::to_value(&*guard)?;
        let _ = write_json_atomic(&self.workspaces_file, &val, false);
        Ok(removed_path)
    }

    pub fn workspace_listing(&self, root_id: Option<&str>) -> Value {
        let root = self.workspace_path_for(root_id);
        let skip: HashSet<&str> = [
            "node_modules",
            ".git",
            ".npm-cache",
            ".strata",
            ".shots",
            "dist",
            ".vite",
            "__pycache__",
            ".cache",
        ]
        .into_iter()
        .collect();

        let mut entries: Vec<Value> = Vec::new();
        fn walk(dir: &Path, prefix: &str, depth: usize, skip: &HashSet<&str>, out: &mut Vec<Value>) {
            if depth > 2 {
                return;
            }
            let Ok(rd) = fs::read_dir(dir) else { return };
            let mut names: Vec<_> = rd.flatten().take(60).collect();
            names.sort_by_key(|e| e.file_name());
            for ent in names {
                let name = ent.file_name().to_string_lossy().into_owned();
                if skip.contains(name.as_str()) || name.starts_with(".DS") {
                    continue;
                }
                let full = ent.path();
                let Ok(meta) = fs::metadata(&full) else {
                    continue;
                };
                let rel = if prefix.is_empty() {
                    name.clone()
                } else {
                    format!("{prefix}/{name}")
                };
                if meta.is_dir() {
                    out.push(json!({ "path": rel, "kind": "dir" }));
                    walk(&full, &rel, depth + 1, skip, out);
                } else {
                    let updated_at = meta
                        .modified()
                        .map(system_time_to_iso)
                        .unwrap_or_else(|_| now_iso());
                    out.push(json!({
                        "path": rel,
                        "kind": "file",
                        "sizeKb": meta.len() as f64 / 1024.0,
                        "updatedAt": updated_at,
                    }));
                }
            }
        }
        walk(&root, "", 0, &skip, &mut entries);
        entries.sort_by(|a, b| {
            let ka = a.get("kind").and_then(|v| v.as_str()).unwrap_or("");
            let kb = b.get("kind").and_then(|v| v.as_str()).unwrap_or("");
            if ka == kb {
                let pa = a.get("path").and_then(|v| v.as_str()).unwrap_or("");
                let pb = b.get("path").and_then(|v| v.as_str()).unwrap_or("");
                pa.cmp(pb)
            } else if ka == "dir" {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            }
        });
        json!({
            "path": root.to_string_lossy(),
            "entries": entries,
        })
    }

    pub fn workspace_file_preview(&self, root_id: Option<&str>, rel_path: &str) -> Result<(u16, Value)> {
        let root = self.workspace_path_for(root_id);
        let canon_root = strata_core::paths::canonicalize_plain(&root).unwrap_or_else(|_| root.clone());
        let candidate = root.join(rel_path);
        if !candidate.exists() {
            return Ok((404, json!({ "error": "That file doesn't exist any more." })));
        }
        let canon_target = strata_core::paths::canonicalize_plain(&candidate).unwrap_or(candidate);
        if canon_target != canon_root && !canon_target.starts_with(&canon_root) {
            return Ok((400, json!({ "error": "That file is outside the workspace." })));
        }
        let Ok(meta) = fs::metadata(&canon_target) else {
            return Ok((404, json!({ "error": "That file doesn't exist any more." })));
        };
        if !meta.is_file() {
            return Ok((400, json!({ "error": "That's a folder, not a file." })));
        }
        let size_kb = meta.len() as f64 / 1024.0;
        if meta.len() > 200 * 1024 {
            return Ok((
                200,
                json!({ "path": rel_path, "tooLarge": true, "sizeKb": size_kb, "text": "" }),
            ));
        }
        let Ok(bytes) = fs::read(&canon_target) else {
            return Ok((
                200,
                json!({ "path": rel_path, "binary": true, "sizeKb": size_kb, "text": "" }),
            ));
        };
        let check_len = bytes.len().min(1024);
        if bytes[..check_len].contains(&0) {
            return Ok((
                200,
                json!({ "path": rel_path, "binary": true, "sizeKb": size_kb, "text": "" }),
            ));
        }
        let Ok(text) = String::from_utf8(bytes) else {
            return Ok((
                200,
                json!({ "path": rel_path, "binary": true, "sizeKb": size_kb, "text": "" }),
            ));
        };
        let updated_at = meta
            .modified()
            .map(system_time_to_iso)
            .unwrap_or_else(|_| now_iso());
        Ok((
            200,
            json!({
                "path": rel_path,
                "text": text,
                "sizeKb": size_kb,
                "updatedAt": updated_at,
            }),
        ))
    }

    // ---- Image Models ----

    pub fn is_real_mode(&self) -> bool {
        env::var("STRATA_REAL_ENGINE").ok().as_deref() == Some("1")
            || env::var("STRATA_PACKAGED").ok().as_deref() == Some("1")
    }

    pub fn image_models_library(&self) -> Value {
        let catalog: Value = serde_json::from_str(IMAGE_CATALOG_JSON).unwrap_or_else(|_| json!({}));
        let saved = self.image_models.read().clone();
        let real = env::var("STRATA_REAL_ENGINE").ok().as_deref() == Some("1")
            || env::var("STRATA_PACKAGED").ok().as_deref() == Some("1");
        let selected = saved
            .get("selected")
            .and_then(|v| v.as_str())
            .unwrap_or("off");
        let applied = if real {
            "off"
        } else {
            saved
                .get("applied")
                .and_then(|v| v.as_str())
                .unwrap_or("off")
        };
        let repo = catalog
            .get("repo")
            .and_then(|v| v.as_str())
            .unwrap_or("unsloth/Qwen-Image-2.1-Turbo-GGUF");
        let revision = catalog
            .get("revision")
            .and_then(|v| v.as_str())
            .unwrap_or("main");
        let hf_base = env::var("HF_ENDPOINT")
            .ok()
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "https://huggingface.co".to_string());

        let variants: Vec<Value> = catalog
            .get("variants")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .map(|mut v| {
                let bytes = v.get("bytes").and_then(|b| b.as_f64()).unwrap_or(0.0);
                let file = v
                    .get("file")
                    .and_then(|f| f.as_str())
                    .unwrap_or("")
                    .to_string();
                let id = v.get("id").and_then(|i| i.as_str()).unwrap_or("").to_string();
                let mdir = self.models_dir();
                let on_disk = mdir.join("image").join(&id).join(&file).is_file();
                if let Some(obj) = v.as_object_mut() {
                    obj.insert("downloadGb".to_string(), json!(bytes / 1e9));
                    obj.insert(
                        "state".to_string(),
                        json!(if on_disk { "installed" } else { "available" }),
                    );
                    obj.insert(
                        "downloadUrl".to_string(),
                        json!(format!("{hf_base}/{repo}/resolve/{revision}/{file}")),
                    );
                }
                v
            })
            .collect();

        json!({
            "mode": if real { "real" } else { "simulated" },
            "family": catalog.get("family").and_then(|v| v.as_str()).unwrap_or("Qwen-Image-2.1-Turbo"),
            "sourceUrl": format!("https://huggingface.co/{repo}"),
            "revision": revision,
            "selected": selected,
            "applied": applied,
            "generationAvailable": !real,
            "variants": variants,
        })
    }

    pub fn image_models_select(&self, selected: &str, hub: &EventHub) -> Result<Value> {
        if !matches!(selected, "off" | "q4" | "q5" | "q6" | "q8") {
            bail!("Choose Off, Q4, Q5, Q6 or Q8.");
        }
        {
            let mut guard = self.image_models.write();
            if let Some(obj) = guard.as_object_mut() {
                obj.insert("selected".to_string(), Value::String(selected.to_string()));
            }
            let _ = write_json_atomic(&self.image_models_file, &guard, false);
        }
        let lib = self.image_models_library();
        hub.send("image-models", lib.clone());
        Ok(lib)
    }

    pub fn image_models_apply(&self, hub: &EventHub) -> Result<Value> {
        let lib = self.image_models_library();
        let selected = lib
            .get("selected")
            .and_then(|v| v.as_str())
            .unwrap_or("off")
            .to_string();
        if selected != "off" {
            let is_installed = lib
                .get("variants")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter().any(|item| {
                        item.get("id").and_then(|v| v.as_str()) == Some(selected.as_str())
                            && item.get("state").and_then(|v| v.as_str()) == Some("installed")
                    })
                })
                .unwrap_or(false);
            if !is_installed {
                bail!("Download the selected image model version first.");
            }
            bail!("Image generation requires a compatible image engine, text encoder and VAE.");
        }
        {
            let mut guard = self.image_models.write();
            if let Some(obj) = guard.as_object_mut() {
                obj.insert("applied".to_string(), Value::String("off".to_string()));
            }
            let _ = write_json_atomic(&self.image_models_file, &guard, false);
        }
        let out = self.image_models_library();
        hub.send("image-models", out.clone());
        Ok(out)
    }

    // ---- Agent Tools Settings (`Settings -> Tools`) ----

    fn normalized_agent_tools(&self) -> Value {
        let st = self.get_state();
        let raw = st.get("agentTools").cloned().unwrap_or_else(|| json!({}));
        normalize_agent_tools(&raw)
    }

    pub fn ensure_custom_tools_file(&self) {
        let norm = self.normalized_agent_tools();
        let _ = write_custom_tools_file(&self.custom_tools_file, &norm);
    }

    pub fn agent_tools_view(&self, browser_found: bool, browser_name: Option<String>) -> Value {
        let s = self.normalized_agent_tools();
        let off: HashSet<String> = s
            .get("off")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();

        let groups: Vec<Value> = tool_groups_catalog()
            .into_iter()
            .map(|g| {
                let id = g.get("id").and_then(|v| v.as_str()).unwrap_or("");
                json!({
                    "id": id,
                    "name": g.get("name"),
                    "about": g.get("about"),
                    "area": g.get("area"),
                    "asks": g.get("asks"),
                    "enabled": !off.contains(id),
                })
            })
            .collect();

        let search_provider = s
            .pointer("/search/provider")
            .and_then(|v| v.as_str())
            .unwrap_or("builtin");
        let search_key = s
            .pointer("/search/key")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let search_url = s
            .pointer("/search/url")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let mut search_obj = Map::new();
        search_obj.insert(
            "provider".to_string(),
            Value::String(search_provider.to_string()),
        );
        search_obj.insert("keySet".to_string(), Value::Bool(!search_key.is_empty()));
        if search_provider == "searxng" && !search_url.is_empty() {
            search_obj.insert("url".to_string(), Value::String(search_url.to_string()));
        }

        let custom_view: Vec<Value> = s
            .get("custom")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .map(|t| {
                let kind = t.get("kind").and_then(|v| v.as_str()).unwrap_or("instructions");
                let summary: String = match kind {
                    "instructions" => t
                        .get("instructions")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .chars()
                        .take(80)
                        .collect(),
                    "command" => t
                        .get("command")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    _ => t
                        .get("address")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                };
                let mut row = json!({
                    "id": t.get("id"),
                    "name": t.get("name"),
                    "about": t.get("about"),
                    "kind": kind,
                    "enabled": t.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true),
                    "summary": summary,
                    "instructions": t.get("instructions").and_then(|v| v.as_str()).unwrap_or(""),
                    "command": t.get("command").and_then(|v| v.as_str()).unwrap_or(""),
                    "address": t.get("address").and_then(|v| v.as_str()).unwrap_or(""),
                    "args": t.get("args").cloned().unwrap_or_else(|| json!([])),
                });
                if let Some(obj) = row.as_object_mut() {
                    if matches!(kind, "command" | "server") {
                        obj.insert(
                            "timeoutSec".to_string(),
                            t.get("timeoutSec").cloned().unwrap_or_else(|| json!(120)),
                        );
                    }
                    if kind == "command" {
                        obj.insert(
                            "cwd".to_string(),
                            t.get("cwd").cloned().unwrap_or_else(|| json!("")),
                        );
                        obj.insert(
                            "shell".to_string(),
                            t.get("shell").cloned().unwrap_or_else(|| json!("auto")),
                        );
                    }
                }
                row
            })
            .collect();

        json!({
            "groups": groups,
            "search": Value::Object(search_obj),
            "webWithoutAsking": s.get("webWithoutAsking").and_then(|v| v.as_bool()).unwrap_or(false),
            "runAsAdmin": {
                "enabled": s.get("runAsAdmin").and_then(|v| v.as_bool()).unwrap_or(false),
                "available": cfg!(windows),
            },
            "blockedFolders": s.get("blockedFolders").cloned().unwrap_or_else(|| json!([])),
            "browser": {
                "enabled": s.pointer("/browser/enabled").and_then(|v| v.as_bool()).unwrap_or(false),
                "found": browser_found,
                "name": browser_name,
            },
            "custom": custom_view,
        })
    }

    /// Profile settings (including secrets) passed internally to `AgentBackend::run_turn`.
    pub fn agent_tools_profile(&self) -> Value {
        let mut s = self.normalized_agent_tools();
        if let Some(obj) = s.as_object_mut() {
            obj.insert(
                "toolFile".to_string(),
                Value::String(self.custom_tools_file.to_string_lossy().into_owned()),
            );
        }
        s
    }

    pub fn update_agent_tools(
        &self,
        change: &Value,
        browser_found: bool,
        browser_name: Option<String>,
    ) -> Result<Value> {
        let mut s = self.normalized_agent_tools();
        let valid_group_ids: HashSet<&str> = [
            "shell", "files", "find", "jobs", "fetch", "search", "helpers", "goals", "questions",
            "todo", "skills", "present",
        ]
        .into_iter()
        .collect();
        let valid_providers = [
            "builtin",
            "tavily",
            "brave",
            "searxng",
            "exa",
            "perplexity",
            "deepseek",
        ];

        if let Some(groups) = change.get("groups").and_then(|v| v.as_object()) {
            let mut off: Vec<String> = s
                .get("off")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            for (id, on_val) in groups {
                if !valid_group_ids.contains(id.as_str()) {
                    bail!("That tool is not known.");
                }
                if on_val.as_bool() == Some(false) {
                    if !off.contains(id) {
                        off.push(id.clone());
                    }
                } else {
                    off.retain(|x| x != id);
                }
            }
            s["off"] = json!(off);
        }

        if let Some(search) = change.get("search").and_then(|v| v.as_object()) {
            let cur_provider = s
                .pointer("/search/provider")
                .and_then(|v| v.as_str())
                .unwrap_or("builtin")
                .to_string();
            if let Some(prov) = search.get("provider").and_then(|v| v.as_str()) {
                if !valid_providers.contains(&prov) {
                    bail!("Choose one of the listed search services.");
                }
                if prov != cur_provider {
                    let cur_url = s
                        .pointer("/search/url")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let next_url = if prov == "searxng" && cur_url.is_empty() {
                        "http://127.0.0.1:8888".to_string()
                    } else {
                        cur_url
                    };
                    s["search"] = json!({ "provider": prov, "key": "", "url": next_url });
                }
            }
            if let Some(k_val) = search.get("key") {
                let k = k_val.as_str().unwrap_or("").trim();
                if k.is_empty() || k.len() > 500 || k.chars().any(|c| c.is_whitespace() || c == '\0') {
                    bail!("That key does not look right. Paste it again without spaces.");
                }
                s["search"]["key"] = Value::String(k.to_string());
            }
            if let Some(u_val) = search.get("url") {
                let raw_u = u_val.as_str().unwrap_or("").trim();
                let cleaned = if raw_u.is_empty() {
                    "http://127.0.0.1:8888".to_string()
                } else {
                    let parsed = Url::parse(raw_u).map_err(|_| {
                        anyhow::anyhow!("Enter a valid http:// or https:// address for SearXNG.")
                    })?;
                    if !matches!(parsed.scheme(), "http" | "https") {
                        bail!("Enter a valid http:// or https:// address for SearXNG.");
                    }
                    parsed.as_str().trim_end_matches('/').to_string()
                };
                s["search"]["url"] = Value::String(cleaned);
            }
        }

        if let Some(wwa) = change.get("webWithoutAsking").and_then(|v| v.as_bool()) {
            s["webWithoutAsking"] = Value::Bool(wwa);
        }
        if let Some(raa) = change.pointer("/runAsAdmin/enabled").and_then(|v| v.as_bool()) {
            s["runAsAdmin"] = Value::Bool(raa);
        }
        if let Some(bf) = change.get("blockedFolders").and_then(|v| v.as_object()) {
            let mut list: Vec<String> = s
                .get("blockedFolders")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            if let Some(add_raw) = bf.get("add").and_then(|v| v.as_str()) {
                let expanded = expand_tilde_path(add_raw.trim());
                if !expanded.is_absolute() {
                    bail!("Enter an absolute folder path to block.");
                }
                let s_folder = expanded.to_string_lossy().into_owned();
                if !list.iter().any(|f| f.eq_ignore_ascii_case(&s_folder)) {
                    if list.len() >= 40 {
                        bail!("You can block up to 40 folders.");
                    }
                    list.push(s_folder);
                }
            }
            if let Some(rem) = bf.get("remove").and_then(|v| v.as_str()) {
                list.retain(|f| f != rem);
            }
            s["blockedFolders"] = json!(list);
        }
        if let Some(br) = change.pointer("/browser/enabled").and_then(|v| v.as_bool()) {
            s["browser"] = json!({ "enabled": br });
        }
        if let Some(cust_toggle) = change.get("custom").and_then(|v| v.as_object()) {
            if let Some(arr) = s.get_mut("custom").and_then(|v| v.as_array_mut()) {
                for (id, on_val) in cust_toggle {
                    let Some(item) = arr
                        .iter_mut()
                        .find(|x| x.get("id").and_then(|v| v.as_str()) == Some(id.as_str()))
                    else {
                        bail!("That tool is not in your list.");
                    };
                    item["enabled"] = Value::Bool(on_val.as_bool() != Some(false));
                }
            }
        }

        self.persist_agent_tools(&s);
        Ok(self.agent_tools_view(browser_found, browser_name))
    }

    pub fn add_custom_tool(
        &self,
        body: &Value,
        browser_found: bool,
        browser_name: Option<String>,
    ) -> Result<Value> {
        let mut s = self.normalized_agent_tools();
        let mut list = s
            .get("custom")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        if list.len() >= 40 {
            bail!("You can have up to 40 tools of your own.");
        }
        let mut validated = validate_custom_tool(body, &list, None)?;
        let base_slug: String = validated
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("tool")
            .to_ascii_lowercase()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect::<String>()
            .trim_matches('_')
            .chars()
            .take(40)
            .collect();
        let base = if base_slug.is_empty() {
            "tool".to_string()
        } else {
            base_slug
        };
        let mut id = base.clone();
        let mut n = 2usize;
        while list
            .iter()
            .any(|t| t.get("id").and_then(|v| v.as_str()) == Some(id.as_str()))
        {
            id = format!("{base}_{n}");
            n += 1;
        }
        validated["id"] = Value::String(id);
        validated["enabled"] = Value::Bool(true);
        list.push(validated);
        s["custom"] = Value::Array(list);
        self.persist_agent_tools(&s);
        Ok(self.agent_tools_view(browser_found, browser_name))
    }

    pub fn edit_custom_tool(
        &self,
        id: &str,
        body: &Value,
        browser_found: bool,
        browser_name: Option<String>,
    ) -> Result<Value> {
        let mut s = self.normalized_agent_tools();
        let mut list = s
            .get("custom")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let Some(pos) = list
            .iter()
            .position(|t| t.get("id").and_then(|v| v.as_str()) == Some(id))
        else {
            bail!("That tool is not in your list.");
        };
        let enabled = list[pos]
            .get("enabled")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let mut validated = validate_custom_tool(body, &list, Some(id))?;
        validated["id"] = Value::String(id.to_string());
        validated["enabled"] = Value::Bool(enabled);
        list[pos] = validated;
        s["custom"] = Value::Array(list);
        self.persist_agent_tools(&s);
        Ok(self.agent_tools_view(browser_found, browser_name))
    }

    pub fn remove_custom_tool(
        &self,
        id: &str,
        browser_found: bool,
        browser_name: Option<String>,
    ) -> Result<Value> {
        let mut s = self.normalized_agent_tools();
        let mut list = s
            .get("custom")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let before = list.len();
        list.retain(|t| t.get("id").and_then(|v| v.as_str()) != Some(id));
        if list.len() == before {
            bail!("That tool is not in your list.");
        }
        s["custom"] = Value::Array(list);
        self.persist_agent_tools(&s);
        Ok(self.agent_tools_view(browser_found, browser_name))
    }

    fn persist_agent_tools(&self, tools: &Value) {
        let mut patch = Map::new();
        patch.insert("agentTools".to_string(), tools.clone());
        self.update_state(patch);
        let _ = write_custom_tools_file(&self.custom_tools_file, tools);
    }

    // ---- Compaction, Context Optimizer & Helper Limit ----

    pub fn helper_limit_min(&self) -> Option<u64> {
        let st = self.get_state();
        let val = st.pointer("/agentChat/helperLimitMin")?;
        parse_helper_limit_min(val)
    }

    pub fn set_helper_limit_min(&self, body: &Value) -> Result<Option<u64>> {
        let raw = body.get("helperLimitMin").unwrap_or(&Value::Null);
        let next = if raw.is_null() {
            None
        } else {
            Some(parse_helper_limit_min(raw).ok_or_else(|| {
                anyhow::anyhow!("helperLimitMin is 30, 60 or 120 (minutes), or null for Off.")
            })?)
        };
        let st = self.get_state();
        let mut agent_chat = st
            .get("agentChat")
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();
        agent_chat.insert(
            "helperLimitMin".to_string(),
            next.map(Value::from).unwrap_or(Value::Null),
        );
        let mut patch = Map::new();
        patch.insert("agentChat".to_string(), Value::Object(agent_chat));
        self.update_state(patch);
        Ok(next)
    }

    pub fn context_optimizer_settings(&self) -> Value {
        let st = self.get_state();
        if let Some(raw) = st.pointer("/agentChat/contextOptimizer") {
            if let Ok(cfg) = validate_context_optimizer(raw) {
                return cfg;
            }
        }
        json!({
            "enabled": false,
            "baseUrl": "",
            "model": "",
            "timeoutMs": 15000,
        })
    }

    pub fn save_context_optimizer(&self, body: &Value) -> Result<Value> {
        let cfg = validate_context_optimizer(body)?;
        let st = self.get_state();
        let mut agent_chat = st
            .get("agentChat")
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();
        agent_chat.insert("contextOptimizer".to_string(), cfg.clone());
        let mut patch = Map::new();
        patch.insert("agentChat".to_string(), Value::Object(agent_chat));
        self.update_state(patch);
        Ok(cfg)
    }

    pub fn compaction_view(&self, active_model: Option<(String, usize)>) -> Value {
        let st = self.get_state();
        let saved = st
            .get("agentChat")
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();

        let saved_tr = saved
            .get("thresholdRatio")
            .and_then(|v| v.as_f64())
            .filter(|v| (0.1..=0.99).contains(v));
        let env_tr = env::var("STRATA_COMPACTION_THRESHOLD_RATIO")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| (0.1..=0.99).contains(v));
        let eff_tr = saved_tr.or(env_tr).unwrap_or(DEFAULT_THRESHOLD_RATIO);
        let src_tr = if saved_tr.is_some() {
            "setting"
        } else if env_tr.is_some() {
            "environment"
        } else {
            "default"
        };

        let saved_hf = saved
            .get("headroomFraction")
            .and_then(|v| v.as_f64())
            .filter(|v| (0.0..=0.5).contains(v));
        let env_hf = env::var("STRATA_COMPACTION_HEADROOM_FRACTION")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| (0.0..=0.5).contains(v));
        let eff_hf = saved_hf.or(env_hf).unwrap_or(DEFAULT_HEADROOM_FRACTION);
        let src_hf = if saved_hf.is_some() {
            "setting"
        } else if env_hf.is_some() {
            "environment"
        } else {
            "default"
        };

        let threshold_tokens = saved
            .get("thresholdTokens")
            .and_then(|v| v.as_i64())
            .filter(|v| *v >= 16384);
        let retain_tokens = saved
            .get("retainTokens")
            .and_then(|v| v.as_i64())
            .filter(|v| *v >= 1);

        let saved_rr_en = saved.get("ramRagEnabled").and_then(|v| v.as_bool());
        let rr_enabled = saved_rr_en
            .unwrap_or_else(|| env::var("STRATA_RAM_RAG_COMPACTION").ok().as_deref() != Some("0"));
        let saved_rr_tok = saved
            .get("ramRagActiveTokens")
            .and_then(|v| v.as_i64())
            .filter(|v| *v == 0 || (RAM_RAG_ACTIVE_MIN..=RAM_RAG_ACTIVE_MAX).contains(v));
        let env_rr_tok = env::var("STRATA_RAM_RAG_MAX_ACTIVE_TOKENS")
            .ok()
            .and_then(|s| s.parse::<i64>().ok())
            .filter(|v| *v == 0 || (RAM_RAG_ACTIVE_MIN..=RAM_RAG_ACTIVE_MAX).contains(v));
        let rr_active = saved_rr_tok
            .or(env_rr_tok)
            .unwrap_or(DEFAULT_RAM_RAG_ACTIVE_TOKENS);

        let model_line = active_model.and_then(|(name, ctx)| {
            if ctx == 0 {
                return None;
            }
            let out_budget = ((ctx as f64 * 0.15).floor() as usize).clamp(4096, 16384);
            let room = ctx.saturating_sub(out_budget);
            let headroom = ((room as f64 * eff_hf).floor() as usize).clamp(512, 65536);
            let target = threshold_tokens
                .map(|t| t as f64)
                .unwrap_or(ctx as f64 * eff_tr);
            let eff_thresh = (target.min(room.saturating_sub(headroom) as f64)).floor() as usize;
            let auto_retain = (room as f64 * 0.16).floor() as usize;
            let eff_retain = retain_tokens
                .map(|r| r as usize)
                .unwrap_or(auto_retain)
                .min(eff_thresh.saturating_sub(1));
            let pct = ((eff_thresh as f64 / ctx as f64) * 100.0).round() as usize;
            Some(json!({
                "name": name,
                "context": ctx,
                "thresholdTokens": eff_thresh,
                "retainTokens": eff_retain,
                "percent": pct,
            }))
        });

        json!({
            "choice": {
                "thresholdTokens": threshold_tokens,
                "retainTokens": retain_tokens,
                "thresholdRatio": saved_tr,
                "headroomFraction": saved_hf,
                "ramRagEnabled": saved_rr_en,
                "ramRagActiveTokens": saved_rr_tok,
            },
            "tokenMinimum": {
                "thresholdTokens": 16384,
                "retainTokens": 1,
            },
            "effective": {
                "thresholdRatio": eff_tr,
                "headroomFraction": eff_hf,
            },
            "defaults": {
                "thresholdRatio": DEFAULT_THRESHOLD_RATIO,
                "headroomFraction": DEFAULT_HEADROOM_FRACTION,
            },
            "source": {
                "thresholdRatio": src_tr,
                "headroomFraction": src_hf,
            },
            "ramRag": {
                "enabled": rr_enabled,
                "activeTokens": rr_active,
                "savedEnabled": saved_rr_en,
                "savedActiveTokens": saved_rr_tok,
                "defaultActiveTokens": DEFAULT_RAM_RAG_ACTIVE_TOKENS,
                "minActiveTokens": RAM_RAG_ACTIVE_MIN,
                "maxActiveTokens": RAM_RAG_ACTIVE_MAX,
            },
            "contextOptimizer": self.context_optimizer_settings(),
            "model": model_line,
        })
    }

    pub fn update_compaction(
        &self,
        body: &Value,
        active_model: Option<(String, usize)>,
    ) -> Result<Value> {
        let Some(obj) = body.as_object() else {
            bail!("Body must be a JSON object.");
        };
        let st = self.get_state();
        let mut next = st
            .get("agentChat")
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();

        for (name, min, max) in [
            ("thresholdRatio", 0.1f64, 0.99f64),
            ("headroomFraction", 0.0f64, 0.5f64),
        ] {
            if let Some(val) = obj.get(name) {
                if val.is_null() {
                    next.insert(name.to_string(), Value::Null);
                } else {
                    let Some(num) = val.as_f64().filter(|n| n.is_finite() && *n >= min && *n <= max) else {
                        bail!("{name} is a fraction between {min} and {max}, or null for automatic.");
                    };
                    next.insert(name.to_string(), json!(num));
                }
            }
        }

        let ctx_limit = active_model.as_ref().map(|(_, c)| *c as i64).unwrap_or(i64::MAX);
        for (name, min_tok) in [("thresholdTokens", 16384i64), ("retainTokens", 1i64)] {
            if let Some(val) = obj.get(name) {
                if val.is_null() {
                    next.insert(name.to_string(), Value::Null);
                } else {
                    let Some(num) = val.as_i64().filter(|n| *n >= min_tok && *n <= ctx_limit) else {
                        bail!("{name} must be a whole number from {min_tok} to {ctx_limit}, or null.");
                    };
                    next.insert(name.to_string(), json!(num));
                }
            }
        }

        if let Some(val) = obj.get("ramRagEnabled") {
            if !val.is_null() && !val.is_boolean() {
                bail!("ramRagEnabled must be true, false, or null.");
            }
            next.insert("ramRagEnabled".to_string(), val.clone());
        }

        if let Some(val) = obj.get("ramRagActiveTokens") {
            if val.is_null() {
                next.insert("ramRagActiveTokens".to_string(), Value::Null);
            } else {
                let parsed = val
                    .as_i64()
                    .or_else(|| val.as_str().and_then(|s| s.parse::<i64>().ok()));
                let Some(num) = parsed.filter(|n| *n == 0 || (RAM_RAG_ACTIVE_MIN..=RAM_RAG_ACTIVE_MAX).contains(n)) else {
                    bail!(
                        "ramRagActiveTokens must be 0 (off), a whole number from {} to {}, or null for automatic.",
                        RAM_RAG_ACTIVE_MIN,
                        RAM_RAG_ACTIVE_MAX
                    );
                };
                next.insert("ramRagActiveTokens".to_string(), json!(num));
            }
        }

        if let (Some(tt), Some(rt)) = (
            next.get("thresholdTokens").and_then(|v| v.as_i64()),
            next.get("retainTokens").and_then(|v| v.as_i64()),
        ) {
            if rt >= tt {
                bail!("Keep fewer tokens than the summarization threshold.");
            }
        }

        let mut patch = Map::new();
        patch.insert("agentChat".to_string(), Value::Object(next));
        self.update_state(patch);
        Ok(self.compaction_view(active_model))
    }

    // ---- Starter / Legacy `/api/models`, `/api/runtime`, `/api/engine` views ----

    pub fn legacy_models_library(&self) -> Value {
        let mdir = self.models_dir();
        let (free_b, _) = disk_space_bytes(&mdir).unwrap_or((0, 0));
        let free_gb = (free_b as f64 / (1024.0 * 1024.0 * 1024.0)).round();
        json!({
            "mode": "real",
            "current": Value::Null,
            "loaded": Value::Null,
            "variants": [],
            "downloads": { "active": 0, "queued": 0, "totalGbToday": 0 },
            "disk": { "modelsDir": mdir.to_string_lossy(), "usedGb": 0, "freeGb": free_gb },
            "engine": { "status": "stopped", "binary": Value::Null, "port": 8080, "modelId": Value::Null },
        })
    }

    pub fn legacy_runtime_state(&self, total_ram_gb: f64) -> Value {
        let reserve_gb = (total_ram_gb * 0.25).max(4.0);
        json!({
            "revision": 1,
            "mode": "real",
            "capabilities": { "multipleModels": false, "deviceAssignment": false },
            "defaultId": Value::Null,
            "instances": [],
            "memory": {
                "ramGb": 0,
                "budgetGb": round_f64((total_ram_gb - reserve_gb).max(0.0), 1),
                "reserveGb": round_f64(reserve_gb, 1),
                "totalGb": total_ram_gb,
                "devices": [],
                "fits": true,
            }
        })
    }

    pub fn legacy_engine_config(&self, backend: &str) -> Value {
        let st = self.get_state();
        let beginner = st.get("beginner").cloned().unwrap_or_else(|| {
            json!({
                "priority": "balanced",
                "contextLength": "recommended",
                "readImages": false,
                "gpuIdle": "never",
            })
        });
        json!({
            "extra": st.get("configExtra").cloned().unwrap_or_else(|| json!({})),
            "variantId": Value::Null,
            "beginner": beginner,
            "expert": [],
            "predicted": {
                "responseSpeed": "Balanced",
                "memory": "Recommended",
                "restartNeeded": true,
                "notes": ["Keeping the model loaded avoids a model reload between requests. Prompt reading still takes time."],
            },
            "footprint": Value::Null,
            "dirty": false,
            "engine": {
                "running": false,
                "status": "stopped",
                "uptimeSec": 0,
                "version": "strata-engine 0.1.74",
                "backend": backend,
                "port": 8080,
                "command": "",
                "args": [],
                "error": Value::Null,
            }
        })
    }
}

fn default_state() -> Value {
    json!({
        "version": 1,
        "setup": { "complete": false, "flowVersion": 2, "step": 1, "history": [] },
        "installed": {},
        "current": Value::Null,
        "loaded": Value::Null,
        "beginner": {
            "priority": "balanced",
            "contextLength": "recommended",
            "readImages": false,
            "gpuIdle": "never",
        },
        "expert": {},
        "serving": { "otherDevices": false, "apiKey": Value::Null, "pauseServing": false },
        "agentChat": { "thresholdRatio": Value::Null, "headroomFraction": Value::Null, "helperLimitMin": Value::Null },
    })
}

fn ensure_state_defaults(state: &mut Value) {
    let defaults = default_state();
    let (Some(obj), Some(def_obj)) = (state.as_object_mut(), defaults.as_object()) else {
        *state = defaults;
        return;
    };
    for (k, v) in def_obj {
        if !obj.contains_key(k) {
            obj.insert(k.clone(), v.clone());
        }
    }
}

fn resolve_home_and_data(explicit_data_dir: Option<PathBuf>) -> Result<(PathBuf, PathBuf)> {
    if let Some(dd) = explicit_data_dir {
        fs::create_dir_all(&dd)?;
        let home = dd
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| dd.clone());
        return Ok((home, dd));
    }

    let mut candidates = Vec::new();
    if let Some(sh) = env::var_os("STRATA_HOME") {
        let p = PathBuf::from(sh);
        if !p.as_os_str().is_empty() {
            candidates.push(p);
        }
    }
    candidates.push(home_dir().join(".strata"));
    if let Ok(cwd) = env::current_dir() {
        candidates.push(cwd.join(".strata"));
    }
    candidates.push(env::temp_dir().join("polystrata-home"));

    for cand in candidates {
        let data = cand.join("data");
        let models = cand.join("models");
        if fs::create_dir_all(&data).is_ok() && fs::create_dir_all(&models).is_ok() {
            return Ok((cand, data));
        }
    }
    bail!("No writable data directory found — set STRATA_HOME to a writable path")
}

fn workspace_bases(user_home: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let pt = user_home.join("Documentos");
    if pt.is_dir() {
        out.push(pt);
    }
    out.push(user_home.join("Documents"));
    out
}

fn pick_models_dir(
    explicit: Option<PathBuf>,
    saved: Option<PathBuf>,
    home: &Path,
) -> (PathBuf, String) {
    if let Some(exp) = explicit {
        let _ = fs::create_dir_all(&exp);
        return (exp, String::new());
    }
    if let Some(env_m) = env::var_os("STRATA_MODELS_DIR").filter(|s| !s.is_empty()) {
        let p = PathBuf::from(env_m);
        let _ = fs::create_dir_all(&p);
        return (p, String::new());
    }
    if let Some(sv) = saved {
        return (sv, String::new());
    }
    let fallback = home.join("models");
    let user = home_dir();
    for base in workspace_bases(&user) {
        let pref = base.join("Strata").join("Models");
        if fs::create_dir_all(&pref).is_ok() {
            return (pref, String::new());
        }
    }
    let _ = fs::create_dir_all(&fallback);
    (fallback, String::new())
}

fn pick_default_workspace(explicit: Option<PathBuf>) -> PathBuf {
    if let Some(exp) = explicit {
        return exp;
    }
    if let Some(env_w) = env::var_os("STRATA_WORKSPACE").filter(|s| !s.is_empty()) {
        return PathBuf::from(env_w);
    }
    let user = home_dir();
    for base in workspace_bases(&user) {
        let dir = base.join("Strata").join("Workspace");
        if fs::create_dir_all(&dir).is_ok() {
            return dir;
        }
    }
    user
}

fn load_workspaces(file: &Path, default_workspace: &Path) -> Vec<WorkspaceEntry> {
    if let Ok(raw) = fs::read_to_string(file) {
        if let Ok(parsed) = serde_json::from_str::<Vec<WorkspaceEntry>>(&raw) {
            if !parsed.is_empty() {
                return parsed;
            }
        }
    }
    let name = if env::var_os("STRATA_WORKSPACE").is_some() {
        default_workspace
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "PolyStrata".to_string())
    } else {
        "PolyStrata".to_string()
    };
    vec![WorkspaceEntry {
        id: "root".to_string(),
        name,
        path: default_workspace.to_string_lossy().into_owned(),
        aliases: Vec::new(),
    }]
}

pub fn tool_groups_catalog() -> Vec<Value> {
    vec![
        json!({ "id": "shell", "area": "computer", "name": "Run commands", "about": "Lets the assistant run commands, for example to open a folder or start a program.", "asks": true }),
        json!({ "id": "files", "area": "computer", "name": "Read and change files", "about": "Lets the assistant read, create and edit files in your chat folder.", "asks": true }),
        json!({ "id": "find", "area": "computer", "name": "Find files and text", "about": "Lets the assistant look for files by name and search inside them. It only reads.", "asks": false }),
        json!({ "id": "jobs", "area": "computer", "name": "Long-running jobs", "about": "Lets the assistant start a slow command in the background and check on it later.", "asks": true }),
        json!({ "id": "fetch", "area": "web", "name": "Open web pages", "about": "Lets the assistant read a web page you point it to.", "asks": true }),
        json!({ "id": "search", "area": "web", "name": "Search the web", "about": "Lets the assistant search the web when it needs fresh information.", "asks": true }),
        json!({ "id": "helpers", "area": "together", "name": "Helper assistants", "about": "Lets the assistant start helpers that work on parts of a task at the same time.", "asks": false }),
        json!({ "id": "goals", "area": "together", "name": "Goals", "about": "Lets you give a goal with /goal. The assistant keeps working until it is done.", "asks": false }),
        json!({ "id": "questions", "area": "together", "name": "Questions for you", "about": "Lets the assistant stop and ask you a question, with answers to pick from, when it needs your decision.", "asks": false }),
        json!({ "id": "todo", "area": "together", "name": "To-do list", "about": "Lets the assistant keep a checklist while it works on a big task.", "asks": false }),
        json!({ "id": "skills", "area": "together", "name": "Skills", "about": "Lets the assistant use your saved skills when they fit the task.", "asks": false }),
        json!({ "id": "present", "area": "together", "name": "Show results", "about": "Lets the assistant show a page or file in the preview next to the chat.", "asks": false }),
    ]
}

fn normalize_agent_tools(raw: &Value) -> Value {
    let valid_group_ids: HashSet<&str> = [
        "shell", "files", "find", "jobs", "fetch", "search", "helpers", "goals", "questions",
        "todo", "skills", "present",
    ]
    .into_iter()
    .collect();
    let valid_providers = [
        "builtin",
        "tavily",
        "brave",
        "searxng",
        "exa",
        "perplexity",
        "deepseek",
    ];

    let off: Vec<String> = raw
        .get("off")
        .and_then(|v| v.as_array())
        .map(|arr| {
            let mut seen = HashSet::new();
            arr.iter()
                .filter_map(|x| x.as_str())
                .filter(|id| valid_group_ids.contains(*id) && seen.insert(*id))
                .map(String::from)
                .collect()
        })
        .unwrap_or_default();

    let prov = raw
        .pointer("/search/provider")
        .and_then(|v| v.as_str())
        .filter(|p| valid_providers.contains(p))
        .unwrap_or("builtin");
    let key = raw
        .pointer("/search/key")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let url = raw
        .pointer("/search/url")
        .and_then(|v| v.as_str())
        .unwrap_or("");

    let blocked: Vec<String> = raw
        .get("blockedFolders")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(String::from))
                .take(40)
                .collect()
        })
        .unwrap_or_default();

    let custom: Vec<Value> = raw
        .get("custom")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .take(40)
        .collect();

    json!({
        "off": off,
        "search": {
            "provider": prov,
            "key": key,
            "url": url,
        },
        "browser": {
            "enabled": raw.pointer("/browser/enabled").and_then(|v| v.as_bool()).unwrap_or(false),
        },
        "webWithoutAsking": raw.get("webWithoutAsking").and_then(|v| v.as_bool()).unwrap_or(false),
        "runAsAdmin": raw.get("runAsAdmin").and_then(|v| v.as_bool()).unwrap_or(false),
        "blockedFolders": blocked,
        "custom": custom,
    })
}

fn validate_custom_tool(body: &Value, existing: &[Value], edit_id: Option<&str>) -> Result<Value> {
    let name = body
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let name_re = Regex::new(r"^[A-Za-z][A-Za-z0-9 _-]{0,39}$").unwrap();
    if !name_re.is_match(name) {
        bail!("Give the tool a short name: letters, numbers, spaces or hyphens.");
    }
    let about: String = body
        .get("about")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .replace('\0', "")
        .chars()
        .take(300)
        .collect::<String>()
        .trim()
        .to_string();
    if about.is_empty() {
        bail!("Say what the tool does, in a sentence. The assistant reads this to decide when to use it.");
    }
    let kind = body.get("kind").and_then(|v| v.as_str()).unwrap_or("");
    if !matches!(kind, "instructions" | "command" | "server") {
        bail!("Choose how the tool works.");
    }

    if existing.iter().any(|t| {
        let tid = t.get("id").and_then(|v| v.as_str()).unwrap_or("");
        let tname = t.get("name").and_then(|v| v.as_str()).unwrap_or("");
        Some(tid) != edit_id && tname.eq_ignore_ascii_case(name)
    }) {
        bail!("You already have a tool with that name.");
    }

    let mut instructions = String::new();
    let mut command = String::new();
    let mut address = String::new();
    let mut args_out: Vec<String> = Vec::new();
    let mut cwd = String::new();
    let mut shell = "auto".to_string();
    let mut timeout_sec = 120u64;

    let before = edit_id.and_then(|eid| {
        existing
            .iter()
            .find(|t| t.get("id").and_then(|v| v.as_str()) == Some(eid))
    });

    match kind {
        "instructions" => {
            instructions = body
                .get("instructions")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .replace('\0', "")
                .chars()
                .take(20000)
                .collect::<String>()
                .trim()
                .to_string();
            if instructions.is_empty() {
                bail!("Write the instructions the assistant should follow when it uses this tool.");
            }
        }
        "command" => {
            command = body
                .get("command")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .replace('\0', "")
                .chars()
                .take(2000)
                .collect::<String>()
                .trim()
                .to_string();
            if command.is_empty() {
                bail!("Enter the command to run.");
            }
            if command.contains('\r') || command.contains('\n') {
                bail!("Put the command on one line.");
            }
            cwd = body
                .get("cwd")
                .and_then(|v| v.as_str())
                .or_else(|| before.and_then(|b| b.get("cwd")).and_then(|v| v.as_str()))
                .unwrap_or("")
                .trim()
                .to_string();
            if cwd.contains('\r') || cwd.contains('\n') {
                bail!("Put the folder on one line.");
            }
            if let Some(sh) = body.get("shell").and_then(|v| v.as_str()) {
                if !matches!(sh, "auto" | "cmd" | "powershell" | "bash" | "sh") {
                    bail!("Choose how the command runs: automatic, cmd, PowerShell, bash or sh.");
                }
                shell = sh.to_string();
            } else if let Some(prev_sh) = before.and_then(|b| b.get("shell")).and_then(|v| v.as_str()) {
                shell = prev_sh.to_string();
            }
            if let Some(ts) = body.get("timeoutSec") {
                let Some(n) = ts.as_u64().filter(|n| (1..=3600).contains(n)) else {
                    bail!("Give the time allowed in seconds, from 1 to 3600.");
                };
                timeout_sec = n;
            } else if let Some(prev_ts) = before.and_then(|b| b.get("timeoutSec")).and_then(|v| v.as_u64()) {
                timeout_sec = prev_ts;
            }
        }
        "server" => {
            address = body
                .get("address")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .replace('\0', "")
                .chars()
                .take(2000)
                .collect::<String>()
                .trim()
                .to_string();
            if address.is_empty() {
                bail!("Enter the tool server’s web address, or the program that starts it.");
            }
            if address.contains('\r') || address.contains('\n') {
                bail!("Put the address or program on one line.");
            }
            if address.starts_with("http://") || address.starts_with("https://") {
                let u = Url::parse(&address).map_err(|_| anyhow::anyhow!("That web address is not valid."))?;
                if !u.username().is_empty() || u.password().is_some() {
                    bail!("Use a web address without a user name or password in it.");
                }
            }
            if let Some(arr) = body.get("args").and_then(|v| v.as_array()) {
                args_out = arr
                    .iter()
                    .take(50)
                    .filter_map(|v| v.as_str())
                    .map(|s| s.replace('\0', "").chars().take(1000).collect::<String>())
                    .filter(|s| !s.is_empty())
                    .collect();
            }
            if let Some(ts) = body.get("timeoutSec") {
                let Some(n) = ts.as_u64().filter(|n| (1..=3600).contains(n)) else {
                    bail!("Give the time allowed in seconds, from 1 to 3600.");
                };
                timeout_sec = n;
            }
        }
        _ => {}
    }

    Ok(json!({
        "name": name,
        "about": about,
        "kind": kind,
        "instructions": instructions,
        "command": command,
        "address": address,
        "args": args_out,
        "cwd": cwd,
        "shell": shell,
        "timeoutSec": timeout_sec,
    }))
}

fn write_custom_tools_file(path: &Path, tools: &Value) -> std::io::Result<()> {
    let mut instructions = Map::new();
    let mut commands = Map::new();
    if let Some(arr) = tools.get("custom").and_then(|v| v.as_array()) {
        for t in arr {
            if t.get("enabled").and_then(|v| v.as_bool()) == Some(false) {
                continue;
            }
            let Some(id) = t.get("id").and_then(|v| v.as_str()) else {
                continue;
            };
            let kind = t.get("kind").and_then(|v| v.as_str()).unwrap_or("");
            if kind == "instructions" {
                instructions.insert(
                    id.to_string(),
                    json!({
                        "description": t.get("about").and_then(|v| v.as_str()).unwrap_or(""),
                        "text": t.get("instructions").and_then(|v| v.as_str()).unwrap_or(""),
                    }),
                );
            } else if kind == "command" {
                commands.insert(
                    id.to_string(),
                    json!({
                        "description": t.get("about").and_then(|v| v.as_str()).unwrap_or(""),
                        "command": t.get("command").and_then(|v| v.as_str()).unwrap_or(""),
                        "cwd": t.get("cwd").and_then(|v| v.as_str()).unwrap_or(""),
                        "shell": t.get("shell").and_then(|v| v.as_str()).unwrap_or("auto"),
                        "timeoutSec": t.get("timeoutSec").and_then(|v| v.as_u64()).unwrap_or(120),
                    }),
                );
            }
        }
    }
    write_json_atomic(
        path,
        &json!({
            "instructions": instructions,
            "commands": commands,
        }),
        false,
    )
}

fn parse_helper_limit_min(val: &Value) -> Option<u64> {
    let n = val.as_u64()?;
    if matches!(n, 30 | 60 | 120) {
        Some(n)
    } else {
        None
    }
}

pub fn validate_context_optimizer(value: &Value) -> Result<Value> {
    let Some(obj) = value.as_object() else {
        bail!("Invalid Context Optimizer settings.");
    };
    for key in obj.keys() {
        if !matches!(key.as_str(), "enabled" | "baseUrl" | "model" | "timeoutMs") {
            bail!("Invalid Context Optimizer settings.");
        }
    }
    let enabled = obj
        .get("enabled")
        .map(|v| {
            v.as_bool()
                .ok_or_else(|| anyhow::anyhow!("Choose whether to enable Context Optimizer."))
        })
        .transpose()?
        .unwrap_or(false);

    let mut base_url = obj
        .get("baseUrl")
        .map(|v| {
            v.as_str()
                .ok_or_else(|| anyhow::anyhow!("Enter a loopback HTTP address ending in /v1."))
                .map(String::from)
        })
        .transpose()?
        .unwrap_or_default();
    if base_url.len() > 256 {
        bail!("Enter a loopback HTTP address ending in /v1.");
    }

    let model = obj
        .get("model")
        .map(|v| {
            v.as_str()
                .ok_or_else(|| anyhow::anyhow!("Enter the model ID reported by the local server."))
                .map(String::from)
        })
        .transpose()?
        .unwrap_or_default();
    let model_re = Regex::new(r"^[A-Za-z0-9._:/-]{1,200}$").unwrap();
    if !model.is_empty() && !model_re.is_match(&model) {
        bail!("Enter the model ID reported by the local server.");
    }

    let timeout_ms = obj
        .get("timeoutMs")
        .map(|v| {
            v.as_u64()
                .filter(|n| (1_000..=60_000).contains(n))
                .ok_or_else(|| {
                    anyhow::anyhow!("Set the Context Optimizer timeout between 1 and 60 seconds.")
                })
        })
        .transpose()?
        .unwrap_or(15_000);

    if !base_url.is_empty() {
        let mut parsed = Url::parse(&base_url)
            .map_err(|_| anyhow::anyhow!("Enter a loopback HTTP address ending in /v1."))?;
        let host = parsed.host_str().unwrap_or("").to_ascii_lowercase();
        if parsed.scheme() != "http"
            || !matches!(host.as_str(), "127.0.0.1" | "[::1]" | "localhost")
            || !parsed.username().is_empty()
            || parsed.password().is_some()
            || parsed.query().is_some()
            || parsed.fragment().is_some()
            || (parsed.path() != "/v1" && parsed.path() != "/v1/")
        {
            bail!("Enter a loopback HTTP address ending in /v1.");
        }
        if host == "localhost" {
            let _ = parsed.set_host(Some("127.0.0.1"));
        }
        base_url = format!("{}/v1", parsed.origin().ascii_serialization());
    }

    if enabled && (base_url.is_empty() || model.is_empty()) {
        bail!("Enter a local server address and model ID to enable Context Optimizer.");
    }

    Ok(json!({
        "enabled": enabled,
        "baseUrl": base_url,
        "model": model,
        "timeoutMs": timeout_ms,
    }))
}
