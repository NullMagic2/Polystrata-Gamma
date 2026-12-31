//! Saved remote & custom model API connections (`model-providers.mjs`).
//! Secrets are stored privately in `<data_dir>/model-providers.json` (`0600`) and never serialized to clients.

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use futures_util::StreamExt;
use parking_lot::RwLock;
use regex::Regex;
use reqwest::redirect::Policy;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use strata_core::agent_api::{AgentFrameSink, CancelToken};
use url::Url;
use uuid::Uuid;

use crate::files::validate_chat_images;
use crate::hub::EventHub;
use crate::util::{round_f64, write_json_atomic};

pub const HISTORY_PICTURES_MAX: usize = 4;
const PROTOCOLS: &[&str] = &["openai-chat", "openai-responses", "anthropic"];
const REASONING_FORMATS: &[&str] = &["auto", "openai", "openrouter", "deepseek", "strata", "none"];

pub fn provider_catalog() -> Vec<Value> {
    vec![
        json!({ "id": "openai", "name": "OpenAI", "baseUrl": "https://api.openai.com/v1", "protocol": "openai-responses" }),
        json!({ "id": "anthropic", "name": "Anthropic", "baseUrl": "https://api.anthropic.com/v1", "protocol": "anthropic" }),
        json!({ "id": "deepseek", "name": "DeepSeek", "baseUrl": "https://api.deepseek.com", "protocol": "openai-chat" }),
        json!({ "id": "openrouter", "name": "OpenRouter", "baseUrl": "https://openrouter.ai/api/v1", "protocol": "openai-chat" }),
        json!({ "id": "baseten", "name": "Baseten", "baseUrl": "https://inference.baseten.co/v1", "protocol": "openai-chat" }),
        json!({ "id": "cerebras", "name": "Cerebras", "baseUrl": "https://api.cerebras.ai/v1", "protocol": "openai-chat" }),
        json!({ "id": "fireworks", "name": "Fireworks", "baseUrl": "https://api.fireworks.ai/inference/v1", "protocol": "openai-chat" }),
        json!({ "id": "google", "name": "Google Gemini", "baseUrl": "https://generativelanguage.googleapis.com/v1beta/openai", "protocol": "openai-chat" }),
        json!({ "id": "groq", "name": "Groq", "baseUrl": "https://api.groq.com/openai/v1", "protocol": "openai-chat" }),
        json!({ "id": "huggingface", "name": "Hugging Face", "baseUrl": "https://router.huggingface.co/v1", "protocol": "openai-chat" }),
        json!({ "id": "minimax", "name": "MiniMax", "baseUrl": "https://api.minimax.io/v1", "protocol": "openai-chat" }),
        json!({ "id": "mistral", "name": "Mistral", "baseUrl": "https://api.mistral.ai/v1", "protocol": "openai-chat" }),
        json!({ "id": "moonshotai", "name": "Moonshot AI · Kimi", "baseUrl": "https://api.moonshot.ai/v1", "protocol": "openai-chat" }),
        json!({ "id": "nvidia", "name": "NVIDIA", "baseUrl": "https://integrate.api.nvidia.com/v1", "protocol": "openai-chat" }),
        json!({ "id": "qwen", "name": "Qwen · Model Studio", "baseUrl": "", "protocol": "openai-chat", "baseUrlHint": "Paste the OpenAI compatible base URL for your workspace and region from Model Studio." }),
        json!({ "id": "qwen-us", "name": "Qwen · US", "baseUrl": "https://dashscope-us.aliyuncs.com/compatible-mode/v1", "protocol": "openai-chat" }),
        json!({ "id": "together", "name": "Together AI", "baseUrl": "https://api.together.ai/v1", "protocol": "openai-chat" }),
        json!({ "id": "vercel-ai-gateway", "name": "Vercel AI Gateway", "baseUrl": "https://ai-gateway.vercel.sh/v1", "protocol": "openai-chat" }),
        json!({ "id": "xai", "name": "xAI", "baseUrl": "https://api.x.ai/v1", "protocol": "openai-responses" }),
        json!({ "id": "zai", "name": "Z.AI", "baseUrl": "https://api.z.ai/api/paas/v4", "protocol": "openai-chat" }),
    ]
}

pub fn answer_speed(
    tokens_out: Option<u64>,
    duration_ms: u64,
    first_token_ms: Option<u64>,
) -> Option<f64> {
    let out = tokens_out?;
    if out == 0 {
        return None;
    }
    let decode_ms = first_token_ms.map(|ft| duration_ms.saturating_sub(ft));
    let ms = match decode_ms {
        Some(d) if d >= 250 => d,
        _ => duration_ms,
    };
    let secs = (ms as f64 / 1000.0).max(0.001);
    Some(round_f64(out as f64 / secs, 1))
}

pub fn normalize_base_url(raw: &str) -> Result<String> {
    let trimmed: String = raw.trim().chars().take(2048).collect();
    let Ok(url) = Url::parse(&trimmed) else {
        bail!("Enter a full http:// or https:// API address.");
    };
    if !matches!(url.scheme(), "http" | "https")
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        bail!("Use an HTTP or HTTPS base URL without credentials, a query, or a fragment.");
    }
    let endpoint_re = Regex::new(r"/(chat/completions|responses|messages|models)/?$").unwrap();
    if endpoint_re.is_match(url.path()) {
        bail!("Enter the API base URL, without /chat/completions, /responses, /messages, or /models.");
    }
    Ok(url.as_str().trim_end_matches('/').to_string())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProviderModel {
    pub id: String,
    pub name: String,
    pub context_max: Option<u64>,
    pub max_output: Option<u64>,
    pub vision: Option<bool>,
    pub reasoning: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProviderConnection {
    pub id: String,
    pub kind: String, // "provider" | "custom"
    pub provider: Option<String>,
    pub name: String,
    pub base_url: String,
    pub protocol: String, // "openai-chat" | "openai-responses" | "anthropic"
    #[serde(default)]
    pub api_key: String,
    pub models: Vec<ProviderModel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_format: Option<String>,
}

impl ProviderConnection {
    pub fn to_public(&self) -> Value {
        let mut obj = Map::new();
        obj.insert("id".to_string(), json!(self.id));
        obj.insert("kind".to_string(), json!(self.kind));
        obj.insert(
            "provider".to_string(),
            self.provider
                .as_ref()
                .map(|p| json!(p))
                .unwrap_or(Value::Null),
        );
        obj.insert("name".to_string(), json!(self.name));
        obj.insert("baseUrl".to_string(), json!(self.base_url));
        obj.insert("protocol".to_string(), json!(self.protocol));
        obj.insert("apiKeySet".to_string(), json!(!self.api_key.is_empty()));
        obj.insert(
            "models".to_string(),
            serde_json::to_value(&self.models).unwrap_or_else(|_| json!([])),
        );
        if let Some(ref rf) = self.reasoning_format {
            if rf != "auto" {
                obj.insert("reasoningFormat".to_string(), json!(rf));
            }
        }
        Value::Object(obj)
    }
}

fn trim_text(v: Option<&Value>, max_chars: usize) -> String {
    v.and_then(|x| x.as_str())
        .map(|s| s.trim().chars().take(max_chars).collect())
        .unwrap_or_default()
}

fn opt_u64(v: Option<&Value>) -> Option<u64> {
    v.and_then(|x| {
        x.as_u64()
            .or_else(|| x.as_f64().filter(|f| f.is_finite() && *f >= 0.0).map(|f| f as u64))
    })
}

fn infer_model_vision(row: &Value) -> Option<bool> {
    if let Some(b) = row.get("vision").and_then(|v| v.as_bool()) {
        return Some(b);
    }
    if let Some(arch) = row.get("architecture") {
        if let Some(mods) = arch.get("input_modalities").and_then(|v| v.as_array()) {
            return Some(mods.iter().any(|m| m.as_str() == Some("image")));
        }
    }
    let id = row
        .get("id")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if id.contains("vision")
        || id.contains("-vl")
        || id.starts_with("gpt-4o")
        || id.starts_with("gpt-4.1")
        || id.starts_with("claude-3")
        || id.starts_with("claude-sonnet-4")
        || id.starts_with("claude-opus-4")
        || id.starts_with("gemini-")
    {
        return Some(true);
    }
    None
}

fn infer_model_reasoning(row: &Value) -> Option<bool> {
    if let Some(b) = row.get("reasoning").and_then(|v| v.as_bool()) {
        return Some(b);
    }
    if let Some(params) = row.get("supported_parameters").and_then(|v| v.as_array()) {
        if params.iter().any(|p| {
            matches!(
                p.as_str(),
                Some("reasoning" | "include_reasoning" | "reasoning_effort")
            )
        }) {
            return Some(true);
        }
    }
    let id = row
        .get("id")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if id.contains("reasoner")
        || id.contains("thinking")
        || id.starts_with("o1")
        || id.starts_with("o3")
        || id.starts_with("o4")
        || id.contains("deepseek-r1")
        || id.contains("qwq")
    {
        return Some(true);
    }
    None
}

fn build_provider_history(
    history: &[Value],
    protocol: &str,
    vision_enabled: bool,
    current_pictures: usize,
) -> Vec<Value> {
    let pictures_allowed = protocol == "openai-chat" && vision_enabled;
    struct HistRow {
        role: String,
        parts: Vec<Value>,
        plain: bool,
    }
    let mut rows: Vec<HistRow> = Vec::new();
    for m in history {
        let Some(role) = m.get("role").and_then(|v| v.as_str()) else {
            continue;
        };
        if !matches!(role, "user" | "assistant") {
            continue;
        }
        if let Some(s) = m.get("content").and_then(|v| v.as_str()) {
            rows.push(HistRow {
                role: role.to_string(),
                parts: vec![json!({ "type": "text", "text": s })],
                plain: true,
            });
            continue;
        }
        let Some(arr) = m.get("content").and_then(|v| v.as_array()) else {
            continue;
        };
        let mut parts = Vec::new();
        for part in arr {
            let Some(ptype) = part.get("type").and_then(|v| v.as_str()) else {
                continue;
            };
            if ptype == "text" {
                if let Some(txt) = part.get("text").and_then(|v| v.as_str()) {
                    parts.push(json!({ "type": "text", "text": txt }));
                }
            } else if ptype == "image_url" && pictures_allowed && role == "user" {
                if let Some(u) = part
                    .get("image_url")
                    .and_then(|iu| iu.get("url"))
                    .and_then(|v| v.as_str())
                {
                    if let Ok(valid) = validate_chat_images(&[json!({ "url": u })]) {
                        if let Some(first) = valid.first() {
                            if let Some(clean_url) = first.get("url").and_then(|v| v.as_str()) {
                                parts.push(json!({
                                    "type": "image_url",
                                    "image_url": { "url": clean_url },
                                }));
                            }
                        }
                    }
                }
            }
        }
        if !parts.is_empty() {
            rows.push(HistRow {
                role: role.to_string(),
                parts,
                plain: false,
            });
        }
    }

    if rows.len() > 40 {
        let skip = rows.len() - 40;
        rows.drain(0..skip);
    }

    let mut room = HISTORY_PICTURES_MAX.saturating_sub(current_pictures);
    for row in rows.iter_mut().rev() {
        let mut kept = Vec::with_capacity(row.parts.len());
        for part in row.parts.iter().rev() {
            if part.get("type").and_then(|v| v.as_str()) != Some("image_url") {
                kept.push(part.clone());
            } else if room > 0 {
                room -= 1;
                kept.push(part.clone());
            }
        }
        kept.reverse();
        row.parts = kept;
    }

    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        if row.plain {
            let txt = row
                .parts
                .first()
                .and_then(|p| p.get("text"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            out.push(json!({ "role": row.role, "content": txt }));
        } else if row
            .parts
            .iter()
            .any(|p| p.get("type").and_then(|v| v.as_str()) == Some("image_url"))
        {
            out.push(json!({ "role": row.role, "content": row.parts }));
        } else {
            let words: Vec<&str> = row
                .parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|v| v.as_str()))
                .collect();
            let joined = words.join("\n");
            if !joined.is_empty() {
                out.push(json!({ "role": row.role, "content": joined }));
            }
        }
    }
    out
}

pub struct ModelProviders {
    file: PathBuf,
    hub: EventHub,
    connections: RwLock<Vec<ProviderConnection>>,
}

impl ModelProviders {
    pub fn new(data_dir: &std::path::Path, hub: EventHub) -> Result<Self> {
        fs::create_dir_all(data_dir)?;
        let file = data_dir.join("model-providers.json");
        let connections = if file.exists() {
            let raw = fs::read_to_string(&file)?;
            let parsed: Value = serde_json::from_str(&raw)
                .map_err(|_| anyhow::anyhow!("The model connections file is invalid."))?;
            if !parsed.is_array() {
                bail!("The model connections file is invalid.");
            }
            serde_json::from_value::<Vec<ProviderConnection>>(parsed)
                .map_err(|_| anyhow::anyhow!("The model connections file is invalid."))?
        } else {
            Vec::new()
        };
        Ok(Self {
            file,
            hub,
            connections: RwLock::new(connections),
        })
    }

    pub fn list(&self) -> Value {
        let conns: Vec<Value> = self
            .connections
            .read()
            .iter()
            .map(ProviderConnection::to_public)
            .collect();
        json!({
            "catalog": provider_catalog(),
            "connections": conns,
        })
    }

    pub fn with_secrets(&self) -> Vec<ProviderConnection> {
        self.connections.read().clone()
    }

    fn persist(&self, next: Vec<ProviderConnection>) -> Result<Value> {
        let val = serde_json::to_value(&next)?;
        write_json_atomic(&self.file, &val, true)?;
        *self.connections.write() = next;
        let view = self.list();
        self.hub.send("providers", view.clone());
        Ok(view)
    }

    fn draft(&self, body: &Value) -> Result<ProviderConnection> {
        let existing_id = trim_text(body.get("id"), 128);
        let guard = self.connections.read();
        let existing = if !existing_id.is_empty() {
            let Some(found) = guard.iter().find(|c| c.id == existing_id) else {
                bail!("This connection no longer exists. Close the editor and try again.");
            };
            Some(found.clone())
        } else {
            None
        };
        drop(guard);

        let kind = if body.get("kind").and_then(|v| v.as_str()) == Some("custom") {
            "custom"
        } else {
            "provider"
        };

        let catalog_list = provider_catalog();
        let provider_id = trim_text(body.get("provider"), 64);
        let cat_entry = if kind == "provider" {
            let Some(c) = catalog_list
                .into_iter()
                .find(|p| p.get("id").and_then(|v| v.as_str()) == Some(provider_id.as_str()))
            else {
                bail!("Choose a model provider.");
            };
            Some(c)
        } else {
            None
        };

        let protocol = body
            .get("protocol")
            .and_then(|v| v.as_str())
            .map(String::from)
            .or_else(|| {
                cat_entry
                    .as_ref()
                    .and_then(|c| c.get("protocol").and_then(|v| v.as_str()).map(String::from))
            })
            .unwrap_or_default();
        if !PROTOCOLS.contains(&protocol.as_str()) {
            bail!("Choose a supported API protocol.");
        }

        let reasoning_format = if protocol == "openai-chat" {
            body.get("reasoningFormat")
                .and_then(|v| v.as_str())
                .map(String::from)
                .or_else(|| existing.as_ref().and_then(|e| e.reasoning_format.clone()))
                .unwrap_or_else(|| "auto".to_string())
        } else {
            "auto".to_string()
        };
        if !REASONING_FORMATS.contains(&reasoning_format.as_str()) {
            bail!("Choose a supported reasoning format.");
        }

        let mut name = trim_text(body.get("name"), 160);
        if name.is_empty() {
            if let Some(ref c) = cat_entry {
                name = trim_text(c.get("name"), 160);
            }
        }
        if name.is_empty() {
            bail!("Give this connection a display name.");
        }

        let raw_base = {
            let b = trim_text(body.get("baseUrl"), 2048);
            if b.is_empty() {
                cat_entry
                    .as_ref()
                    .map(|c| trim_text(c.get("baseUrl"), 2048))
                    .unwrap_or_default()
            } else {
                b
            }
        };
        let base_url = normalize_base_url(&raw_base)?;

        let same_dest = existing
            .as_ref()
            .map(|e| e.base_url == base_url && e.protocol == protocol)
            .unwrap_or(false);
        let clear_key = body
            .get("clearKey")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let given_key = trim_text(body.get("apiKey"), 4096);
        let api_key = if clear_key {
            String::new()
        } else if !given_key.is_empty() {
            given_key
        } else if same_dest {
            existing
                .as_ref()
                .map(|e| e.api_key.clone())
                .unwrap_or_default()
        } else {
            String::new()
        };
        if api_key.contains('\r') || api_key.contains('\n') {
            bail!("The API key contains an invalid character.");
        }
        if kind == "provider" && api_key.is_empty() {
            bail!("Enter this provider’s API key.");
        }

        let rows = body
            .get("models")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        if rows.len() > 100 {
            bail!("Add up to 100 models to one connection.");
        }
        let mut seen_ids = HashSet::new();
        let mut models = Vec::with_capacity(rows.len());
        for row in rows {
            let mid = trim_text(row.get("id"), 256);
            if mid.is_empty() || mid.contains('\r') || mid.contains('\n') {
                bail!("Every model needs a model ID.");
            }
            if !seen_ids.insert(mid.clone()) {
                bail!("Each model ID must be unique within this connection.");
            }
            let mname = {
                let n = trim_text(row.get("name"), 160);
                if n.is_empty() {
                    mid.clone()
                } else {
                    n
                }
            };
            models.push(ProviderModel {
                id: mid,
                name: mname,
                context_max: opt_u64(row.get("contextMax")),
                max_output: opt_u64(row.get("maxOutput")),
                vision: row.get("vision").and_then(|v| v.as_bool()),
                reasoning: row.get("reasoning").and_then(|v| v.as_bool()),
            });
        }

        Ok(ProviderConnection {
            id: existing
                .map(|e| e.id)
                .unwrap_or_else(|| Uuid::new_v4().to_string()),
            kind: kind.to_string(),
            provider: cat_entry
                .and_then(|c| c.get("id").and_then(|v| v.as_str()).map(String::from)),
            name,
            base_url,
            protocol,
            api_key,
            models,
            reasoning_format: if reasoning_format == "auto" {
                None
            } else {
                Some(reasoning_format)
            },
        })
    }

    pub fn save(&self, body: &Value) -> Result<Value> {
        let conn = self.draft(body)?;
        if conn.models.is_empty() {
            bail!("Choose at least one model or add its ID.");
        }
        let mut list = self.connections.read().clone();
        if let Some(slot) = list.iter_mut().find(|c| c.id == conn.id) {
            *slot = conn;
        } else {
            list.push(conn);
        }
        self.persist(list)
    }

    pub fn remove(&self, id: &str) -> Result<Value> {
        let mut list = self.connections.read().clone();
        list.retain(|c| c.id != id);
        self.persist(list)
    }

    pub fn resolve(&self, selection: &Value) -> Result<(ProviderConnection, ProviderModel)> {
        let cid = selection
            .get("connectionId")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let mid = selection
            .get("modelId")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let guard = self.connections.read();
        let Some(conn) = guard.iter().find(|c| c.id == cid) else {
            bail!("This API model is no longer available. Choose another model in the chat picker.");
        };
        let Some(model) = conn.models.iter().find(|m| m.id == mid) else {
            bail!("This API model is no longer available. Choose another model in the chat picker.");
        };
        Ok((conn.clone(), model.clone()))
    }

    fn build_http_client(timeout: Duration) -> Result<reqwest::Client> {
        Ok(reqwest::Client::builder()
            .redirect(Policy::none())
            .timeout(timeout)
            .build()?)
    }

    fn apply_conn_headers(
        req: reqwest::RequestBuilder,
        conn: &ProviderConnection,
    ) -> reqwest::RequestBuilder {
        let req = req.header("content-type", "application/json");
        if conn.protocol == "anthropic" {
            let req = req.header("anthropic-version", "2023-06-01");
            if !conn.api_key.is_empty() {
                req.header("x-api-key", &conn.api_key)
            } else {
                req
            }
        } else if !conn.api_key.is_empty() {
            req.header("authorization", format!("Bearer {}", conn.api_key))
        } else {
            req
        }
    }

    fn map_upstream_status(status: u16) -> anyhow::Error {
        match status {
            401 | 403 => {
                anyhow::anyhow!("The model API rejected the credentials. Check the API key.")
            }
            404 => anyhow::anyhow!(
                "The model API could not find this endpoint or model. Check the base URL and model ID."
            ),
            429 => anyhow::anyhow!(
                "The model API is rate limited or out of credit. Try again later."
            ),
            _ => anyhow::anyhow!(
                "The model API returned HTTP {status}. Check the connection and try again."
            ),
        }
    }

    pub async fn discover(&self, body: &Value) -> Result<Value> {
        let conn = self.draft(body)?;
        let client = Self::build_http_client(Duration::from_secs(20))?;
        let mut rows: Vec<Value> = Vec::new();
        let mut after: Option<String> = None;

        for _page in 0..20 {
            let path = if conn.protocol == "anthropic" {
                match after {
                    Some(ref aid) => {
                        format!("models?limit=100&after_id={}", urlencoding::encode(aid))
                    }
                    None => "models?limit=100".to_string(),
                }
            } else {
                "models".to_string()
            };
            let url = format!("{}/{path}", conn.base_url);
            let req = Self::apply_conn_headers(client.get(&url), &conn);
            let resp = req.send().await.map_err(|_| {
                anyhow::anyhow!(
                    "Could not reach the model API. Check the address and whether the server is running."
                )
            })?;
            if !resp.status().is_success() {
                return Err(Self::map_upstream_status(resp.status().as_u16()));
            }
            let data: Value = resp.json().await.map_err(|_| {
                anyhow::anyhow!(
                    "The API did not return a model list. You can add a model ID manually."
                )
            })?;
            let Some(arr) = data.get("data").and_then(|v| v.as_array()) else {
                bail!("The API did not return a model list. You can add a model ID manually.");
            };
            rows.extend(arr.iter().cloned());
            if conn.protocol != "anthropic"
                || data.get("has_more").and_then(|v| v.as_bool()) != Some(true)
            {
                break;
            }
            after = data
                .get("last_id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(String::from);
            if after.is_none() {
                break;
            }
        }

        let mut dedup: HashSet<String> = HashSet::new();
        let mut models: Vec<(String, Value)> = Vec::new();
        for m in rows {
            let id = trim_text(m.get("id"), 256);
            if id.is_empty() || !dedup.insert(id.clone()) {
                continue;
            }
            let name = {
                let d = trim_text(m.get("display_name").or_else(|| m.get("name")), 160);
                if d.is_empty() {
                    id.clone()
                } else {
                    d
                }
            };
            let ctx = opt_u64(
                m.get("context_length")
                    .or_else(|| m.get("max_context_length"))
                    .or_else(|| m.get("context_window")),
            );
            let max_out = opt_u64(
                m.get("max_output_tokens")
                    .or_else(|| m.get("max_completion_tokens"))
                    .or_else(|| {
                        m.get("top_provider")
                            .and_then(|tp| tp.get("max_completion_tokens"))
                    }),
            );
            models.push((
                name.to_ascii_lowercase(),
                json!({
                    "id": id,
                    "name": name,
                    "contextMax": ctx,
                    "maxOutput": max_out,
                    "vision": infer_model_vision(&m),
                    "reasoning": infer_model_reasoning(&m),
                }),
            ));
        }
        models.sort_by(|a, b| a.0.cmp(&b.0));
        let sorted: Vec<Value> = models.into_iter().map(|(_, v)| v).collect();
        Ok(json!({ "models": sorted }))
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn stream_completion(
        &self,
        selection: &Value,
        message: &str,
        history: &[Value],
        system_prompt: &str,
        images: &[Value],
        thinking: Option<&str>,
        cancel: &CancelToken,
        on_frame: &AgentFrameSink,
    ) -> Result<Value> {
        let (conn, model) = self.resolve(selection)?;
        let started = Instant::now();
        let pics: &[Value] = if conn.protocol == "openai-chat" {
            images
        } else {
            &[]
        };
        let mut messages = build_provider_history(
            history,
            &conn.protocol,
            model.vision != Some(false),
            pics.len(),
        );

        let user_content = if !pics.is_empty() {
            let mut parts = vec![json!({ "type": "text", "text": message })];
            for img in pics {
                if let Some(u) = img.get("url").and_then(|v| v.as_str()) {
                    parts.push(json!({
                        "type": "image_url",
                        "image_url": { "url": u },
                    }));
                }
            }
            Value::Array(parts)
        } else {
            json!(message)
        };
        messages.push(json!({ "role": "user", "content": user_content }));

        let protocol = conn.protocol.as_str();
        let mut payload = if protocol == "anthropic" {
            json!({
                "model": model.id,
                "messages": messages,
                "system": system_prompt,
                "max_tokens": 8192,
                "stream": true,
            })
        } else if protocol == "openai-responses" {
            json!({
                "model": model.id,
                "input": messages,
                "instructions": system_prompt,
                "stream": true,
                "store": false,
            })
        } else {
            let mut full_msgs = Vec::with_capacity(messages.len() + 1);
            if !system_prompt.is_empty() {
                full_msgs.push(json!({ "role": "system", "content": system_prompt }));
            }
            full_msgs.extend(messages);
            let mut base = json!({
                "model": model.id,
                "messages": full_msgs,
                "stream": true,
            });
            if matches!(
                conn.provider.as_deref(),
                Some("openai" | "deepseek" | "openrouter" | "google" | "moonshotai")
            ) {
                base["stream_options"] = json!({ "include_usage": true });
            }
            base
        };

        if let Some(choice) = thinking.map(|t| t.trim().to_ascii_lowercase()) {
            if matches!(choice.as_str(), "off" | "low" | "medium" | "high" | "xhigh")
                && protocol == "openai-chat"
                && model.reasoning == Some(true)
            {
                let effort = match choice.as_str() {
                    "off" => "none",
                    "xhigh" => "high",
                    other => other,
                };
                match conn.reasoning_format.as_deref().unwrap_or("auto") {
                    "strata" => {
                        payload["chat_template_kwargs"] = json!({
                            "enable_thinking": choice != "off",
                            "reasoning_effort": effort,
                        });
                    }
                    "openrouter" => {
                        payload["reasoning"] = json!({ "effort": effort });
                    }
                    "deepseek" => {
                        payload["thinking"] = json!({
                            "type": if choice == "off" { "disabled" } else { "enabled" }
                        });
                        if choice != "off" {
                            payload["reasoning_effort"] = json!(effort);
                        }
                    }
                    "none" => {}
                    _ => {
                        payload["reasoning_effort"] = json!(effort);
                    }
                }
            }
        }

        let endpoint_path = match protocol {
            "anthropic" => "messages",
            "openai-responses" => "responses",
            _ => "chat/completions",
        };
        let url = format!("{}/{endpoint_path}", conn.base_url);
        let client = Self::build_http_client(Duration::from_secs(600))?;
        let req = Self::apply_conn_headers(client.post(&url), &conn).json(&payload);

        let resp = tokio::select! {
            _ = cancel.cancelled() => bail!("Request cancelled."),
            r = req.send() => r.map_err(|_| anyhow::anyhow!("Could not reach the model API. Check the address and whether the server is running."))?,
        };
        if !resp.status().is_success() {
            return Err(Self::map_upstream_status(resp.status().as_u16()));
        }

        on_frame(json!({
            "type": "start",
            "model": model.name,
            "contextMax": model.context_max,
            "demo": false,
        }));

        let mut tokens_in: Option<u64> = None;
        let mut tokens_out: Option<u64> = None;
        let mut text_len: usize = 0;
        let mut first_token_ms: Option<u64> = None;
        let mut finished = false;
        let mut terminal = false;
        let mut buffer = String::new();
        let mut event_data: Vec<String> = Vec::new();

        let mut emit_tok = |kind: &str, val: Option<&str>| {
            let Some(txt) = val.filter(|s| !s.is_empty()) else {
                return;
            };
            if first_token_ms.is_none() {
                first_token_ms = Some(started.elapsed().as_millis() as u64);
            }
            if kind == "delta" {
                text_len += txt.len();
            }
            on_frame(json!({
                "type": kind,
                "text": txt,
            }));
        };

        let mut record_usage = |u: Option<&Value>| {
            let Some(u) = u else {
                return;
            };
            if let Some(tin) = opt_u64(u.get("prompt_tokens").or_else(|| u.get("input_tokens"))) {
                tokens_in = Some(tin);
            }
            if let Some(tout) =
                opt_u64(u.get("completion_tokens").or_else(|| u.get("output_tokens")))
            {
                tokens_out = Some(tout);
            }
        };

        let mut process_line = |line_str: &str| -> Result<bool> {
            if line_str.is_empty() {
                if event_data.is_empty() {
                    return Ok(false);
                }
                let raw = event_data.join("\n");
                event_data.clear();
                if raw == "[DONE]" {
                    finished = true;
                    return Ok(true);
                }
                let data: Value = serde_json::from_str(&raw).map_err(|_| {
                    anyhow::anyhow!(
                        "The model API sent an invalid stream event. Partial output is preserved."
                    )
                })?;
                if data.get("error").is_some()
                    || matches!(
                        data.get("type").and_then(|v| v.as_str()),
                        Some("error" | "response.failed")
                    )
                {
                    bail!(
                        "The model API could not complete this response. Check the provider and try again."
                    );
                }
                match protocol {
                    "anthropic" => {
                        match data.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                            "message_start" => {
                                record_usage(data.get("message").and_then(|m| m.get("usage")));
                            }
                            "content_block_delta" => {
                                let d = data.get("delta");
                                emit_tok(
                                    "delta",
                                    d.and_then(|x| x.get("text")).and_then(|v| v.as_str()),
                                );
                                emit_tok(
                                    "reasoning",
                                    d.and_then(|x| x.get("thinking")).and_then(|v| v.as_str()),
                                );
                            }
                            "message_delta" => {
                                record_usage(data.get("usage"));
                            }
                            "message_stop" => {
                                finished = true;
                            }
                            _ => {}
                        }
                    }
                    "openai-responses" => {
                        match data.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                            "response.output_text.delta" | "response.refusal.delta" => {
                                emit_tok("delta", data.get("delta").and_then(|v| v.as_str()));
                            }
                            "response.reasoning_summary_text.delta" => {
                                emit_tok("reasoning", data.get("delta").and_then(|v| v.as_str()));
                            }
                            "response.completed" => {
                                record_usage(data.get("response").and_then(|r| r.get("usage")));
                                finished = true;
                            }
                            "response.incomplete" => {
                                bail!(
                                    "The API stopped before completing the response. Partial output is preserved."
                                );
                            }
                            _ => {}
                        }
                    }
                    _ => {
                        let choice = data
                            .get("choices")
                            .and_then(|v| v.as_array())
                            .and_then(|arr| {
                                arr.iter()
                                    .find(|c| c.get("index").and_then(|i| i.as_u64()) == Some(0))
                                    .or_else(|| arr.first())
                            });
                        if let Some(ch) = choice {
                            let d = ch.get("delta");
                            let content = d
                                .and_then(|x| x.get("content").or_else(|| x.get("refusal")))
                                .and_then(|v| v.as_str());
                            let reasoning = d
                                .and_then(|x| {
                                    x.get("reasoning_content").or_else(|| x.get("reasoning"))
                                })
                                .and_then(|v| v.as_str());
                            emit_tok("delta", content);
                            emit_tok("reasoning", reasoning);
                            if ch
                                .get("finish_reason")
                                .map(|v| !v.is_null())
                                .unwrap_or(false)
                            {
                                finished = true;
                            }
                        }
                        record_usage(data.get("usage"));
                    }
                }
                if finished && protocol != "openai-chat" {
                    return Ok(true);
                }
            } else if let Some(rest) = line_str.strip_prefix("data:") {
                event_data.push(rest.trim_start().to_string());
            }
            Ok(false)
        };

        let mut stream = resp.bytes_stream();
        while !terminal {
            let next_chunk = tokio::select! {
                _ = cancel.cancelled() => bail!("Request cancelled."),
                ch = stream.next() => ch,
            };
            let Some(chunk_res) = next_chunk else {
                break;
            };
            let chunk = chunk_res.map_err(|_| {
                anyhow::anyhow!("The API connection ended early. Partial output is preserved; try again.")
            })?;
            buffer.push_str(&String::from_utf8_lossy(&chunk));
            if buffer.len() > 4 * 1024 * 1024 {
                bail!("The model API sent an oversized stream event.");
            }
            while !terminal {
                let Some(pos) = buffer.find('\n') else {
                    break;
                };
                let mut line = buffer[..pos].to_string();
                if line.ends_with('\r') {
                    line.pop();
                }
                buffer.drain(..=pos);
                if process_line(&line)? {
                    terminal = true;
                }
            }
        }

        if !terminal {
            if !buffer.is_empty() {
                let tail = buffer.trim_end_matches('\r').to_string();
                buffer.clear();
                if process_line(&tail)? {
                    terminal = true;
                }
            }
            if !terminal {
                let _ = process_line("")?;
            }
        }
        if cancel.is_cancelled() {
            bail!("Request cancelled.");
        }
        if !finished {
            bail!("The API connection ended early. Partial output is preserved; try again.");
        }
        if text_len == 0 {
            bail!("The model returned no text. Choose a model that supports text chat.");
        }

        let duration_ms = started.elapsed().as_millis() as u64;
        let tps = answer_speed(tokens_out, duration_ms, first_token_ms);
        let usage_source = if tokens_in.is_some() && tokens_out.is_some() {
            "reported"
        } else {
            "unavailable"
        };
        let result = json!({
            "tokensIn": tokens_in,
            "tokensOut": tokens_out,
            "usageSource": usage_source,
            "durationMs": duration_ms,
            "ttftMs": first_token_ms,
            "tps": tps,
        });
        on_frame(json!({
            "type": "done",
            "tokensIn": tokens_in,
            "tokensOut": tokens_out,
            "usageSource": usage_source,
            "durationMs": duration_ms,
            "ttftMs": first_token_ms,
            "tps": tps,
        }));
        Ok(result)
    }
}
