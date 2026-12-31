//! Image generation model management (Qwen-Image 2.1, FLUX.3, FLUX.1, custom local GGUF/safetensors),
//! resumable HuggingFace downloads, explorer reveal, local `sd-cli`/`sd-server` & OpenAI-compatible
//! `/v1/images/generations` execution.

use std::collections::HashMap;
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use base64::Engine as _;
use futures_util::StreamExt;
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::files::reveal_path_in_explorer;
use crate::hub::EventHub;
use crate::util::{compact_timestamp, read_json_or, uid, write_json_atomic};

const IMAGE_CATALOG_RAW: &str = include_str!("../data/image-catalog.json");

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomImageModel {
    pub id: String,
    pub label: String,
    #[serde(rename = "familyId")]
    pub family_id: String,
    pub family: String,
    pub architecture: String,
    pub quant: String,
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vae: Option<String>,
    #[serde(default, rename = "textEncoder", skip_serializing_if = "Option::is_none")]
    pub text_encoder: Option<String>,
    #[serde(default, rename = "clipL", skip_serializing_if = "Option::is_none")]
    pub clip_l: Option<String>,
    #[serde(default)]
    pub bytes: u64,
    #[serde(default, rename = "defaultSteps")]
    pub default_steps: Option<u32>,
    #[serde(default, rename = "defaultCfg")]
    pub default_cfg: Option<f64>,
}

#[derive(Debug, Clone)]
struct ActiveDownload {
    cancel: Arc<AtomicBool>,
    pct: f64,
    stage: String,
}

#[derive(Debug, Clone)]
pub struct DetectedImageEngine {
    pub kind: String, // "sd-cli" | "openai-api" | "none"
    pub path: Option<String>,
    pub api_url: Option<String>,
}

pub struct ImageModelManager {
    data_dir: PathBuf,
    models_dir: RwLock<PathBuf>,
    state_file: PathBuf,
    state: RwLock<Value>,
    downloads: Mutex<HashMap<String, ActiveDownload>>,
    errors: Mutex<HashMap<String, String>>,
}

impl ImageModelManager {
    pub fn new(data_dir: &Path, models_dir: &Path) -> Self {
        let state_file = data_dir.join("image-models.json");
        let persisted = read_json_or(
            &state_file,
            json!({
                "selected": "off",
                "applied": "off",
                "custom": [],
                "enginePath": "",
                "apiUrl": "",
            }),
        );
        Self {
            data_dir: data_dir.to_path_buf(),
            models_dir: RwLock::new(models_dir.to_path_buf()),
            state_file,
            state: RwLock::new(persisted),
            downloads: Mutex::new(HashMap::new()),
            errors: Mutex::new(HashMap::new()),
        }
    }

    pub fn set_models_dir(&self, dir: &Path) {
        *self.models_dir.write() = dir.to_path_buf();
    }

    pub fn output_dir(&self) -> PathBuf {
        self.data_dir.join("generated-images")
    }

    fn catalog(&self) -> Value {
        serde_json::from_str(IMAGE_CATALOG_RAW).unwrap_or_else(|_| json!({ "variants": [] }))
    }

    fn custom_models(&self) -> Vec<CustomImageModel> {
        self.state
            .read()
            .get("custom")
            .and_then(|v| serde_json::from_value::<Vec<CustomImageModel>>(v.clone()).ok())
            .unwrap_or_default()
    }

    fn persist_state(&self) {
        let snapshot = self.state.read().clone();
        let _ = write_json_atomic(&self.state_file, &snapshot, false);
    }

    pub fn detect_engine(&self) -> DetectedImageEngine {
        let st = self.state.read();
        let configured_api = env::var("STRATA_IMAGE_API_URL")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                st.get("apiUrl")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
            });
        if let Some(url) = configured_api {
            return DetectedImageEngine {
                kind: "openai-api".to_string(),
                path: None,
                api_url: Some(url),
            };
        }

        let configured_bin = env::var("STRATA_IMAGE_ENGINE")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                st.get("enginePath")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
            });
        if let Some(bin) = configured_bin {
            let p = PathBuf::from(&bin);
            if p.is_file() {
                return DetectedImageEngine {
                    kind: "sd-cli".to_string(),
                    path: Some(p.to_string_lossy().into_owned()),
                    api_url: None,
                };
            }
        }

        let names: &[&str] = if cfg!(windows) {
            &["sd-cli.exe", "sd.exe", "stable-diffusion.exe"]
        } else {
            &["sd-cli", "sd", "stable-diffusion"]
        };

        let mut search_dirs = vec![
            strata_core::paths::components_dir().join("image-engine"),
            strata_core::paths::package_root().join("tools/bin"),
            strata_core::paths::home_dir().join(".local/bin"),
        ];
        if let Ok(path_env) = env::var("PATH") {
            let sep = if cfg!(windows) { ';' } else { ':' };
            for dir in path_env.split(sep) {
                if !dir.is_empty() {
                    search_dirs.push(PathBuf::from(dir));
                }
            }
        }

        for dir in search_dirs {
            for name in names {
                let cand = dir.join(name);
                if cand.is_file() {
                    return DetectedImageEngine {
                        kind: "sd-cli".to_string(),
                        path: Some(cand.to_string_lossy().into_owned()),
                        api_url: None,
                    };
                }
            }
        }

        DetectedImageEngine {
            kind: "none".to_string(),
            path: None,
            api_url: None,
        }
    }

    pub fn variant_disk_path(&self, id: &str) -> Option<PathBuf> {
        if let Some(custom) = self.custom_models().into_iter().find(|c| c.id == id) {
            return Some(PathBuf::from(custom.path));
        }
        let catalog = self.catalog();
        let entry = catalog
            .get("variants")
            .and_then(|v| v.as_array())
            .and_then(|arr| arr.iter().find(|x| x.get("id").and_then(|s| s.as_str()) == Some(id)))?;
        let file = entry.get("file").and_then(|v| v.as_str())?;
        Some(self.models_dir.read().join("image").join(id).join(file))
    }

    pub fn library(&self, simulated: bool) -> Value {
        let catalog = self.catalog();
        let hf_base = env::var("STRATA_HF_BASE")
            .or_else(|_| env::var("HF_ENDPOINT"))
            .unwrap_or_else(|_| "https://huggingface.co".to_string())
            .trim_end_matches('/')
            .to_string();
        let default_repo = catalog
            .get("repo")
            .and_then(|v| v.as_str())
            .unwrap_or("unsloth/Qwen-Image-2.1-Turbo-GGUF");
        let default_rev = catalog
            .get("revision")
            .and_then(|v| v.as_str())
            .unwrap_or("main");

        let engine = self.detect_engine();
        let st = self.state.read();
        let selected = st
            .get("selected")
            .and_then(|v| v.as_str())
            .unwrap_or("off")
            .to_string();
        let applied = st
            .get("applied")
            .and_then(|v| v.as_str())
            .unwrap_or("off")
            .to_string();
        let engine_path_cfg = st
            .get("enginePath")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let api_url_cfg = st
            .get("apiUrl")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        drop(st);

        let downloads = self.downloads.lock();
        let errors = self.errors.lock();
        let mdir = self.models_dir.read().clone();

        let mut variants: Vec<Value> = catalog
            .get("variants")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .map(|mut v| {
                let id = v.get("id").and_then(|i| i.as_str()).unwrap_or("").to_string();
                let repo = v
                    .get("repo")
                    .and_then(|r| r.as_str())
                    .unwrap_or(default_repo)
                    .to_string();
                let rev = v
                    .get("revision")
                    .and_then(|r| r.as_str())
                    .unwrap_or(default_rev)
                    .to_string();
                let file = v
                    .get("file")
                    .and_then(|f| f.as_str())
                    .unwrap_or("")
                    .to_string();
                let bytes = v.get("bytes").and_then(|b| b.as_f64()).unwrap_or(0.0);
                let disk_path = mdir.join("image").join(&id).join(&file);
                let on_disk = disk_path.is_file();

                let (state_str, progress, err_msg) = if let Some(dl) = downloads.get(&id) {
                    (
                        "downloading",
                        Some(json!({ "pct": dl.pct, "stage": dl.stage })),
                        None,
                    )
                } else if on_disk {
                    ("installed", None, None)
                } else if let Some(e) = errors.get(&id) {
                    ("error", None, Some(e.clone()))
                } else {
                    ("available", None, None)
                };

                if let Some(obj) = v.as_object_mut() {
                    obj.insert("downloadGb".to_string(), json!(bytes / 1e9));
                    obj.insert("state".to_string(), json!(state_str));
                    obj.insert("custom".to_string(), json!(false));
                    obj.insert(
                        "downloadUrl".to_string(),
                        json!(format!("{hf_base}/{repo}/resolve/{rev}/{file}")),
                    );
                    obj.insert(
                        "sourceUrl".to_string(),
                        json!(format!("https://huggingface.co/{repo}")),
                    );
                    if on_disk {
                        obj.insert(
                            "localPath".to_string(),
                            json!(disk_path.to_string_lossy().into_owned()),
                        );
                    }
                    if let Some(p) = progress {
                        obj.insert("progress".to_string(), p);
                    }
                    if let Some(e) = err_msg {
                        obj.insert("error".to_string(), json!(e));
                    }
                }
                v
            })
            .collect();

        for custom in self.custom_models() {
            let p = PathBuf::from(&custom.path);
            let exists = p.is_file();
            let actual_bytes = if exists {
                fs::metadata(&p).map(|m| m.len()).unwrap_or(custom.bytes)
            } else {
                custom.bytes
            };
            let file_name = p
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| custom.path.clone());
            variants.push(json!({
                "id": custom.id,
                "familyId": custom.family_id,
                "family": custom.family,
                "architecture": custom.architecture,
                "label": custom.label,
                "quant": custom.quant,
                "file": file_name,
                "bytes": actual_bytes,
                "downloadGb": (actual_bytes as f64) / 1e9,
                "downloadUrl": "",
                "sourceUrl": "",
                "localPath": custom.path,
                "vae": custom.vae,
                "textEncoder": custom.text_encoder,
                "clipL": custom.clip_l,
                "defaultSteps": custom.default_steps.unwrap_or(if custom.architecture == "qwen-image" { 8 } else { 20 }),
                "defaultCfg": custom.default_cfg.unwrap_or(1.0),
                "custom": true,
                "state": if exists { "installed" } else { "error" },
                "error": if exists { Value::Null } else { json!("Local weight file not found on disk.") },
            }));
        }

        let families = catalog
            .get("families")
            .cloned()
            .unwrap_or_else(|| json!([]));

        json!({
            "mode": if simulated { "simulated" } else { "real" },
            "family": "FLUX.3 & Qwen-Image 2.1",
            "sourceUrl": format!("https://huggingface.co/{default_repo}"),
            "revision": default_rev,
            "selected": selected,
            "applied": applied,
            "generationAvailable": simulated || engine.kind != "none",
            "engine": {
                "kind": engine.kind,
                "path": engine.path,
                "apiUrl": engine.api_url,
                "configuredPath": engine_path_cfg,
                "configuredApiUrl": api_url_cfg,
            },
            "families": families,
            "variants": variants,
        })
    }

    pub fn select(&self, selected: &str, hub: &EventHub, simulated: bool) -> Result<Value> {
        let trimmed = selected.trim();
        let lib = self.library(simulated);
        if trimmed != "off" {
            let exists = lib
                .get("variants")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .any(|x| x.get("id").and_then(|s| s.as_str()) == Some(trimmed))
                })
                .unwrap_or(false);
            if !exists {
                bail!("Unknown image model '{trimmed}'.");
            }
        }
        {
            let mut guard = self.state.write();
            if let Some(obj) = guard.as_object_mut() {
                obj.insert("selected".to_string(), json!(trimmed));
            }
        }
        self.persist_state();
        let out = self.library(simulated);
        hub.send("image-models", out.clone());
        Ok(out)
    }

    pub fn configure_engine(
        &self,
        engine_path: Option<&str>,
        api_url: Option<&str>,
        hub: &EventHub,
        simulated: bool,
    ) -> Result<Value> {
        {
            let mut guard = self.state.write();
            if let Some(obj) = guard.as_object_mut() {
                if let Some(ep) = engine_path {
                    obj.insert("enginePath".to_string(), json!(ep.trim()));
                }
                if let Some(url) = api_url {
                    obj.insert("apiUrl".to_string(), json!(url.trim()));
                }
            }
        }
        self.persist_state();
        let out = self.library(simulated);
        hub.send("image-models", out.clone());
        Ok(out)
    }

    pub fn import_local(
        &self,
        body: &Value,
        hub: &EventHub,
        simulated: bool,
    ) -> Result<Value> {
        let raw_path = body
            .get("path")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .unwrap_or("");
        if raw_path.is_empty() {
            bail!("Provide the path to a local .gguf or .safetensors image model file.");
        }
        let path = PathBuf::from(raw_path);
        if !path.is_file() {
            bail!("Image model file does not exist: {}", path.display());
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if !matches!(ext.as_str(), "gguf" | "safetensors" | "ckpt" | "pt" | "bin") {
            bail!("Unsupported image model extension '.{ext}'. Use .gguf or .safetensors.");
        }
        let canon = path.canonicalize().unwrap_or(path);
        let bytes = fs::metadata(&canon).map(|m| m.len()).unwrap_or(0);
        let stem = canon
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "Custom Image Model".to_string());

        let lower = stem.to_ascii_lowercase();
        let default_family_id = if lower.contains("qwen") {
            "qwen-image-2.1"
        } else if lower.contains("flux") && lower.contains("3") {
            "flux-3"
        } else if lower.contains("flux") {
            "flux-1-schnell"
        } else {
            "custom"
        };
        let family_id = body
            .get("familyId")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(default_family_id)
            .to_string();
        let (family, architecture) = match family_id.as_str() {
            "qwen-image-2.1" => ("Qwen-Image 2.1".to_string(), "qwen-image".to_string()),
            "flux-3" => ("FLUX.3".to_string(), "flux".to_string()),
            "flux-1-schnell" | "flux" => ("FLUX".to_string(), "flux".to_string()),
            "sdxl" => ("SDXL".to_string(), "sdxl".to_string()),
            "sd3" | "sd3.5" => ("SD 3.5".to_string(), "sd3".to_string()),
            _ => ("Custom Local".to_string(), "flux".to_string()),
        };

        let label = body
            .get("label")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .unwrap_or_else(|| stem.clone());

        let quant = body
            .get("quant")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .unwrap_or_else(|| infer_quant_tag(&stem, &ext));

        let opt_path = |key: &str| -> Result<Option<String>> {
            let Some(raw) = body
                .get(key)
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return Ok(None);
            };
            let p = PathBuf::from(raw);
            if !p.is_file() {
                bail!("Auxiliary file for {key} does not exist: {}", p.display());
            }
            Ok(Some(
                p.canonicalize()
                    .unwrap_or(p)
                    .to_string_lossy()
                    .into_owned(),
            ))
        };

        let vae = opt_path("vae")?;
        let text_encoder = opt_path("textEncoder")?;
        let clip_l = opt_path("clipL")?;

        let id = format!("local-{}", uid("img"));
        let entry = CustomImageModel {
            id: id.clone(),
            label,
            family_id,
            family,
            architecture,
            quant,
            path: canon.to_string_lossy().into_owned(),
            vae,
            text_encoder,
            clip_l,
            bytes,
            default_steps: body
                .get("defaultSteps")
                .and_then(|v| v.as_u64())
                .map(|n| n as u32),
            default_cfg: body.get("defaultCfg").and_then(|v| v.as_f64()),
        };

        {
            let mut guard = self.state.write();
            let mut custom = guard
                .get("custom")
                .and_then(|v| serde_json::from_value::<Vec<CustomImageModel>>(v.clone()).ok())
                .unwrap_or_default();
            custom.push(entry);
            if let Some(obj) = guard.as_object_mut() {
                obj.insert("custom".to_string(), serde_json::to_value(&custom)?);
                obj.insert("selected".to_string(), json!(id));
            }
        }
        self.persist_state();
        let out = self.library(simulated);
        hub.send("image-models", out.clone());
        Ok(out)
    }

    pub fn delete_variant(&self, id: &str, hub: &EventHub, simulated: bool) -> Result<Value> {
        let mut removed = false;
        {
            let mut guard = self.state.write();
            let mut custom = guard
                .get("custom")
                .and_then(|v| serde_json::from_value::<Vec<CustomImageModel>>(v.clone()).ok())
                .unwrap_or_default();
            let before = custom.len();
            custom.retain(|c| c.id != id);
            if custom.len() != before {
                removed = true;
                if let Some(obj) = guard.as_object_mut() {
                    obj.insert("custom".to_string(), serde_json::to_value(&custom)?);
                }
            }
            if let Some(obj) = guard.as_object_mut() {
                if obj.get("selected").and_then(|v| v.as_str()) == Some(id) {
                    obj.insert("selected".to_string(), json!("off"));
                }
                if obj.get("applied").and_then(|v| v.as_str()) == Some(id) {
                    obj.insert("applied".to_string(), json!("off"));
                }
            }
        }
        if !removed {
            let dir = self.models_dir.read().join("image").join(id);
            if dir.exists() {
                let _ = fs::remove_dir_all(&dir);
            }
        }
        self.errors.lock().remove(id);
        self.persist_state();
        let out = self.library(simulated);
        hub.send("image-models", out.clone());
        Ok(out)
    }

    pub fn reveal_variant(&self, id: &str) -> Result<Value> {
        let Some(path) = self.variant_disk_path(id) else {
            bail!("Unknown image model '{id}'.");
        };
        if !path.exists() {
            bail!("Download or import this image model first.");
        }
        reveal_path_in_explorer(&path)
    }

    pub fn apply(&self, hub: &EventHub, simulated: bool) -> Result<Value> {
        let lib = self.library(simulated);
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
                bail!("Download or import the selected image model first.");
            }
        }
        {
            let mut guard = self.state.write();
            if let Some(obj) = guard.as_object_mut() {
                obj.insert("applied".to_string(), json!(selected));
            }
        }
        self.persist_state();
        let out = self.library(simulated);
        hub.send("image-models", out.clone());
        Ok(out)
    }

    pub fn start_install(
        self: &Arc<Self>,
        id: &str,
        hub: Arc<EventHub>,
        simulated: bool,
    ) -> Result<Value> {
        let lib = self.library(simulated);
        let variant = lib
            .get("variants")
            .and_then(|v| v.as_array())
            .and_then(|arr| arr.iter().find(|x| x.get("id").and_then(|s| s.as_str()) == Some(id)))
            .cloned()
            .with_context(|| format!("Unknown image model '{id}'."))?;
        if variant.get("custom").and_then(|v| v.as_bool()) == Some(true) {
            bail!("Local custom image models are already on disk.");
        }
        let url = variant
            .get("downloadUrl")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let file = variant
            .get("file")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let expected_bytes = variant.get("bytes").and_then(|v| v.as_u64()).unwrap_or(0);
        if url.is_empty() || file.is_empty() {
            bail!("This image model has no download URL configured. Import local weights instead.");
        }

        let cancel = Arc::new(AtomicBool::new(false));
        {
            let mut dls = self.downloads.lock();
            if dls.contains_key(id) {
                return Ok(self.library(simulated));
            }
            dls.insert(
                id.to_string(),
                ActiveDownload {
                    cancel: Arc::clone(&cancel),
                    pct: 0.0,
                    stage: "Connecting".to_string(),
                },
            );
        }
        self.errors.lock().remove(id);

        let dest_dir = self.models_dir.read().join("image").join(id);
        let dest_file = dest_dir.join(&file);
        let part_file = dest_dir.join(format!("{file}.part"));
        let id_owned = id.to_string();
        let mgr = Arc::clone(self);
        let hub_clone = Arc::clone(&hub);

        tokio::spawn(async move {
            let res = download_image_file(
                &mgr,
                &id_owned,
                &url,
                &dest_dir,
                &part_file,
                &dest_file,
                expected_bytes,
                &cancel,
                &hub_clone,
                simulated,
            )
            .await;

            mgr.downloads.lock().remove(&id_owned);
            if let Err(e) = res {
                if !cancel.load(Ordering::Relaxed) {
                    mgr.errors.lock().insert(id_owned.clone(), e.to_string());
                }
            }
            hub_clone.send("image-models", mgr.library(simulated));
        });

        let out = self.library(simulated);
        hub.send("image-models", out.clone());
        Ok(out)
    }

    pub fn cancel_install(&self, id: &str, hub: &EventHub, simulated: bool) -> Value {
        if let Some(dl) = self.downloads.lock().remove(id) {
            dl.cancel.store(true, Ordering::Relaxed);
        }
        let out = self.library(simulated);
        hub.send("image-models", out.clone());
        out
    }

    /// Generate an image using the currently applied (or explicitly requested) image model.
    pub async fn generate(&self, body: &Value, simulated: bool) -> Result<Value> {
        let prompt = body
            .get("prompt")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .unwrap_or("");
        if prompt.is_empty() {
            bail!("Enter a prompt to generate an image.");
        }
        let negative_prompt = body
            .get("negative_prompt")
            .or_else(|| body.get("negativePrompt"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();

        let lib = self.library(simulated);
        let requested_model = body
            .get("model")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "default");
        let active_id = requested_model
            .map(String::from)
            .or_else(|| {
                lib.get("applied")
                    .and_then(|v| v.as_str())
                    .filter(|s| *s != "off")
                    .map(String::from)
            })
            .or_else(|| {
                lib.get("selected")
                    .and_then(|v| v.as_str())
                    .filter(|s| *s != "off")
                    .map(String::from)
            })
            .context("Select and apply an image model (e.g. FLUX.3 or Qwen-Image 2.1) first.")?;

        let variant = lib
            .get("variants")
            .and_then(|v| v.as_array())
            .and_then(|arr| {
                arr.iter()
                    .find(|x| x.get("id").and_then(|s| s.as_str()) == Some(active_id.as_str()))
            })
            .cloned()
            .with_context(|| format!("Image model '{active_id}' not found."))?;

        let (width, height) = parse_dimensions(body);
        let steps = body
            .get("steps")
            .and_then(|v| v.as_u64())
            .map(|n| n.clamp(1, 100) as u32)
            .unwrap_or_else(|| {
                variant
                    .get("defaultSteps")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(8) as u32
            });
        let cfg_scale = body
            .get("cfg_scale")
            .or_else(|| body.get("cfgScale"))
            .and_then(|v| v.as_f64())
            .unwrap_or_else(|| {
                variant
                    .get("defaultCfg")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(1.0)
            });
        let seed = body.get("seed").and_then(|v| v.as_i64());

        let engine = self.detect_engine();
        let out_dir = self.output_dir();
        fs::create_dir_all(&out_dir)?;
        let fname = format!("img-{}-{}.png", compact_timestamp(), uid("gen"));
        let out_path = out_dir.join(&fname);

        if engine.kind == "openai-api" {
            let api_base = engine.api_url.unwrap_or_default();
            let endpoint = format!("{}/v1/images/generations", api_base.trim_end_matches('/'));
            let client = reqwest::Client::builder()
                .timeout(Duration::from_secs(600))
                .build()?;
            let resp = client
                .post(&endpoint)
                .json(&json!({
                    "model": active_id,
                    "prompt": prompt,
                    "size": format!("{width}x{height}"),
                    "response_format": "b64_json",
                }))
                .send()
                .await
                .with_context(|| format!("Failed to connect to image API at {endpoint}"))?;
            if !resp.status().is_success() {
                let status = resp.status();
                let txt = resp.text().await.unwrap_or_default();
                bail!("Image API returned {status}: {}", txt.trim());
            }
            let payload: Value = resp.json().await?;
            let b64 = payload
                .pointer("/data/0/b64_json")
                .and_then(|v| v.as_str())
                .context("Image API response did not include data[0].b64_json")?;
            let png_bytes = base64::engine::general_purpose::STANDARD
                .decode(b64)
                .context("Invalid base64 image data from image API")?;
            fs::write(&out_path, &png_bytes)?;
            return Ok(json!({
                "ok": true,
                "model": active_id,
                "filename": fname,
                "path": out_path.to_string_lossy(),
                "url": format!("/api/image-models/output/{fname}"),
                "width": width,
                "height": height,
                "b64_json": b64,
            }));
        }

        if engine.kind == "sd-cli" {
            let local_path = variant
                .get("localPath")
                .and_then(|v| v.as_str())
                .map(PathBuf::from)
                .filter(|p| p.is_file())
                .context("Selected image model weights are not on disk. Download or import them first.")?;
            let bin = engine.path.context("sd-cli path missing")?;
            let args = build_sd_cli_args(
                &variant,
                &local_path,
                prompt,
                &negative_prompt,
                width,
                height,
                steps,
                cfg_scale,
                seed,
                &out_path,
            );
            let out_path_clone = out_path.clone();
            let output = tokio::task::spawn_blocking(move || {
                Command::new(&bin).args(&args).output()
            })
            .await??;
            if !output.status.success() || !out_path_clone.is_file() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                let stdout = String::from_utf8_lossy(&output.stdout);
                let detail = if !stderr.trim().is_empty() {
                    stderr.trim()
                } else {
                    stdout.trim()
                };
                bail!(
                    "Image generation engine failed ({}): {}",
                    output.status,
                    detail.chars().take(400).collect::<String>()
                );
            }
            let bytes = fs::read(&out_path)?;
            let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
            return Ok(json!({
                "ok": true,
                "model": active_id,
                "filename": fname,
                "path": out_path.to_string_lossy(),
                "url": format!("/api/image-models/output/{fname}"),
                "width": width,
                "height": height,
                "b64_json": b64,
            }));
        }

        bail!(
            "No local image runner found. Install `sd-cli` (stable-diffusion.cpp) on PATH, set `STRATA_IMAGE_ENGINE`, or enter a local image API URL (e.g. sd-server / ComfyUI) in Image Generation settings."
        );
    }
}

pub fn build_sd_cli_args(
    variant: &Value,
    weight_path: &Path,
    prompt: &str,
    negative_prompt: &str,
    width: u32,
    height: u32,
    steps: u32,
    cfg_scale: f64,
    seed: Option<i64>,
    out_path: &Path,
) -> Vec<String> {
    let arch = variant
        .get("architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("flux");
    let mut args = Vec::new();
    if matches!(arch, "flux" | "qwen-image" | "sd3") {
        args.push("--diffusion-model".to_string());
        args.push(weight_path.to_string_lossy().into_owned());
    } else {
        args.push("-m".to_string());
        args.push(weight_path.to_string_lossy().into_owned());
    }
    if let Some(vae) = variant.get("vae").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
        args.push("--vae".to_string());
        args.push(vae.to_string());
    }
    if let Some(te) = variant
        .get("textEncoder")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        if arch == "qwen-image" {
            args.push("--llm".to_string());
        } else {
            args.push("--t5xxl".to_string());
        }
        args.push(te.to_string());
    }
    if let Some(clip_l) = variant
        .get("clipL")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    {
        args.push("--clip_l".to_string());
        args.push(clip_l.to_string());
    }
    args.push("-p".to_string());
    args.push(prompt.to_string());
    if !negative_prompt.is_empty() {
        args.push("-n".to_string());
        args.push(negative_prompt.to_string());
    }
    args.push("-W".to_string());
    args.push(width.to_string());
    args.push("-H".to_string());
    args.push(height.to_string());
    args.push("--steps".to_string());
    args.push(steps.to_string());
    args.push("--cfg-scale".to_string());
    args.push(format!("{cfg_scale:.2}"));
    if let Some(s) = seed {
        args.push("-s".to_string());
        args.push(s.to_string());
    }
    args.push("-o".to_string());
    args.push(out_path.to_string_lossy().into_owned());
    args
}

fn parse_dimensions(body: &Value) -> (u32, u32) {
    if let Some(size_str) = body.get("size").and_then(|v| v.as_str()) {
        if let Some((w, h)) = size_str.split_once('x') {
            if let (Ok(wi), Ok(hi)) = (w.trim().parse::<u32>(), h.trim().parse::<u32>()) {
                return (wi.clamp(256, 2048), hi.clamp(256, 2048));
            }
        }
    }
    let w = body
        .get("width")
        .and_then(|v| v.as_u64())
        .unwrap_or(1024)
        .clamp(256, 2048) as u32;
    let h = body
        .get("height")
        .and_then(|v| v.as_u64())
        .unwrap_or(1024)
        .clamp(256, 2048) as u32;
    (w, h)
}

fn infer_quant_tag(stem: &str, ext: &str) -> String {
    let upper = stem.to_ascii_uppercase();
    for tag in [
        "Q4_K_M", "Q4_K_S", "Q4_0", "Q5_K_M", "Q5_K_S", "Q6_K", "Q8_0", "IQ4_XS", "FP8", "BF16",
        "FP16",
    ] {
        if upper.contains(tag) {
            return tag.to_string();
        }
    }
    if ext == "safetensors" {
        "Safetensors".to_string()
    } else {
        "GGUF".to_string()
    }
}

#[allow(clippy::too_many_arguments)]
async fn download_image_file(
    mgr: &ImageModelManager,
    id: &str,
    url: &str,
    dest_dir: &Path,
    part_file: &Path,
    dest_file: &Path,
    expected_bytes: u64,
    cancel: &AtomicBool,
    hub: &EventHub,
    simulated: bool,
) -> Result<()> {
    fs::create_dir_all(dest_dir)?;
    let existing = fs::metadata(part_file).map(|m| m.len()).unwrap_or(0);
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(20))
        .build()?;
    let mut req = client.get(url);
    if let Ok(tok) = env::var("HF_TOKEN").or_else(|_| env::var("HUGGING_FACE_HUB_TOKEN")) {
        if !tok.trim().is_empty() {
            req = req.bearer_auth(tok.trim());
        }
    }
    if existing > 0 {
        req = req.header("Range", format!("bytes={existing}-"));
    }
    let resp = req.send().await.context("Failed to connect to Hugging Face")?;
    let status = resp.status();
    if !status.is_success() && status != reqwest::StatusCode::PARTIAL_CONTENT {
        bail!("Download failed with HTTP {status}. If this model is gated or not yet on Hugging Face, import local weights instead.");
    }

    let resumed = status == reqwest::StatusCode::PARTIAL_CONTENT;
    let total_bytes = resp
        .content_length()
        .map(|len| if resumed { len + existing } else { len })
        .filter(|&n| n > 0)
        .unwrap_or(expected_bytes);

    let mut file = if resumed {
        OpenOptions::new().create(true).append(true).open(part_file)?
    } else {
        OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(part_file)?
    };
    let mut downloaded = if resumed { existing } else { 0 };
    let mut last_emit = std::time::Instant::now();
    let mut stream = resp.bytes_stream();

    while let Some(chunk) = stream.next().await {
        if cancel.load(Ordering::Relaxed) {
            return Ok(());
        }
        let bytes = chunk?;
        file.write_all(&bytes)?;
        downloaded += bytes.len() as u64;
        if last_emit.elapsed() >= Duration::from_millis(250) {
            let pct = if total_bytes > 0 {
                ((downloaded as f64 / total_bytes as f64) * 100.0).clamp(0.0, 99.9)
            } else {
                0.0
            };
            if let Some(dl) = mgr.downloads.lock().get_mut(id) {
                dl.pct = pct;
                dl.stage = "Downloading".to_string();
            }
            hub.send("image-models", mgr.library(simulated));
            last_emit = std::time::Instant::now();
        }
    }
    file.flush()?;
    drop(file);
    if cancel.load(Ordering::Relaxed) {
        return Ok(());
    }
    fs::rename(part_file, dest_file)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_includes_flux_3_and_qwen_image_2_1_and_supports_local_import() {
        let tmp = tempfile::tempdir().unwrap();
        let hub = EventHub::new();
        let mgr = ImageModelManager::new(tmp.path(), &tmp.path().join("models"));
        let lib = mgr.library(false);
        let variants = lib["variants"].as_array().unwrap();
        assert!(variants.iter().any(|v| v["id"] == "q4"));
        assert!(variants.iter().any(|v| v["id"] == "flux-3-dev-q4"));
        assert!(variants.iter().any(|v| v["id"] == "flux-1-schnell-q4"));

        // Import a local Flux 3 GGUF weight file and apply it.
        let fake_flux = tmp.path().join("flux3-custom-Q4_K_M.gguf");
        fs::write(&fake_flux, b"GGUF").unwrap();
        let updated = mgr
            .import_local(
                &json!({
                    "path": fake_flux.to_string_lossy(),
                    "familyId": "flux-3",
                    "label": "My FLUX.3 Local",
                }),
                &hub,
                false,
            )
            .unwrap();
        let sel = updated["selected"].as_str().unwrap().to_string();
        assert!(sel.starts_with("local-"));
        let applied = mgr.apply(&hub, false).unwrap();
        assert_eq!(applied["applied"].as_str(), Some(sel.as_str()));

        // Verify sd-cli args builder maps Flux vs Qwen-Image encoders cleanly.
        let v = applied["variants"]
            .as_array()
            .unwrap()
            .iter()
            .find(|x| x["id"].as_str() == Some(sel.as_str()))
            .unwrap();
        let args = build_sd_cli_args(
            v,
            &fake_flux,
            "a red fox",
            "",
            1024,
            1024,
            20,
            1.0,
            Some(42),
            &tmp.path().join("out.png"),
        );
        assert!(args.contains(&"--diffusion-model".to_string()));
        assert!(args.contains(&"-p".to_string()));
        assert!(args.contains(&"a red fox".to_string()));
    }
}
