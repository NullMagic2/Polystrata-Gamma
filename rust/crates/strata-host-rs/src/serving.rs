//! OpenAI / Anthropic / Responses serving surface (`serving.mjs`, `native-gateway.mjs`),
//! separate LAN inference-only listener (`local-share.mjs`), and supervised Cloudflare tunnel (`cloudflare.mjs`).

use std::collections::HashMap;
use std::env;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::response::Response;
use axum::routing::{get, post};
use axum::Router;
use bytes::Bytes;
use futures_util::StreamExt;
use parking_lot::Mutex;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use strata_core::agent_api::CancelToken;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::oneshot;
use url::Url;

use crate::guard::is_loopback_bind;
use crate::hub::EventHub;
use crate::monitor::MonitorService;
use crate::native_control::{NativeControl, NativeInstance};
use crate::store::HostStore;
use crate::util::{
    err_resp, find_free_port, json_resp, local_lan_ipv4, now_iso, now_ms, random_hex, round_f64,
    same_secret, uid,
};

const MAX_REQUESTS: usize = 60;
pub const MCP_TOOL_MODELS_MAX: usize = 64;
pub const NO_KEY_WARNING: &str =
    "No API key is set, so any device on this network can use your model. Create an API key to protect it.";
pub const NO_KEY_TUNNEL_WARNING: &str =
    "No API key is set, so anyone who finds this link can use your model from the internet. Create an API key to protect it.";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ServingRequestEntry {
    pub id: String,
    pub at: String,
    pub client: String,
    pub endpoint: String,
    pub state: String, // "queued" | "generating" | "done" | "error"
    pub tokens_in: Option<u64>,
    pub tokens_out: Option<u64>,
    pub duration_ms: u64,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instance_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpu_ids: Vec<String>,
    pub cancellable: bool,
    pub cancel_requested: bool,
    pub usage_source: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tps: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tps: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

struct ServingInner {
    revision: u64,
    requests: Vec<ServingRequestEntry>,
    cancellations: HashMap<String, CancelToken>,
    sharing: Value,
    tunnel: Value,
}

pub struct ServingService {
    bind_host: String,
    port: u16,
    store: Arc<HostStore>,
    hub: EventHub,
    inner: Mutex<ServingInner>,
}

impl ServingService {
    pub fn new(bind_host: String, port: u16, store: Arc<HostStore>, hub: EventHub) -> Arc<Self> {
        Arc::new(Self {
            bind_host,
            port,
            store,
            hub,
            inner: Mutex::new(ServingInner {
                revision: now_ms(),
                requests: Vec::new(),
                cancellations: HashMap::new(),
                sharing: json!({ "active": false, "url": Value::Null, "warning": Value::Null }),
                tunnel: json!({
                    "status": "idle",
                    "mode": Value::Null,
                    "url": Value::Null,
                    "error": Value::Null,
                    "installed": false,
                    "originUrl": Value::Null,
                }),
            }),
        })
    }

    pub fn is_local_bind(&self) -> bool {
        is_loopback_bind(&self.bind_host)
    }

    pub fn local_base_url(&self) -> String {
        let host = if self.is_local_bind() {
            "127.0.0.1".to_string()
        } else {
            local_lan_ipv4()
        };
        format!("http://{host}:{}/v1", self.port)
    }

    fn serving_prefs(&self) -> Map<String, Value> {
        self.store
            .get_state()
            .get("serving")
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default()
    }

    pub fn api_key(&self) -> Option<String> {
        self.serving_prefs()
            .get("apiKey")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
    }

    pub fn is_paused(&self) -> bool {
        self.serving_prefs()
            .get("pauseServing")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
    }

    pub fn set_sharing(&self, sharing: Value) {
        {
            let mut guard = self.inner.lock();
            guard.sharing = sharing;
            guard.revision = guard.revision.max(now_ms()) + 1;
        }
        self.hub.send("serving", self.state());
    }

    pub fn set_tunnel(&self, tunnel: Value) {
        {
            let mut guard = self.inner.lock();
            guard.tunnel = tunnel;
            guard.revision = guard.revision.max(now_ms()) + 1;
        }
        self.hub.send("serving", self.state());
    }

    fn emit(&self) {
        let st = {
            let mut guard = self.inner.lock();
            guard.revision = guard.revision.max(now_ms()) + 1;
            self.build_state(&guard)
        };
        self.hub.send("serving", st);
    }

    fn build_state(&self, guard: &ServingInner) -> Value {
        let prefs = self.serving_prefs();
        let api_key = prefs
            .get("apiKey")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty());
        let api_key_hint = api_key.map(|k| {
            let tail: String = k
                .chars()
                .rev()
                .take(4)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            format!("Ends in {tail}")
        });

        let sharing_active = guard
            .sharing
            .get("active")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let sharing_url = guard
            .sharing
            .get("url")
            .and_then(|v| v.as_str())
            .map(String::from);
        let tunnel_status = guard
            .tunnel
            .get("status")
            .and_then(|v| v.as_str())
            .unwrap_or("idle");
        let tunnel_active = matches!(tunnel_status, "starting" | "connected" | "stopping");

        let local_url = self.local_base_url();
        let base_url = if sharing_active {
            sharing_url.unwrap_or_else(|| local_url.clone())
        } else {
            local_url.clone()
        };

        let running_cnt = guard
            .requests
            .iter()
            .filter(|r| r.state == "generating")
            .count();
        let waiting_cnt = guard
            .requests
            .iter()
            .filter(|r| r.state == "queued")
            .count();
        let completed_cnt = guard.requests.iter().filter(|r| r.state == "done").count();
        let failed_cnt = guard.requests.iter().filter(|r| r.state == "error").count();
        let tokens_out_sum: u64 = guard
            .requests
            .iter()
            .map(|r| r.tokens_out.unwrap_or(0))
            .sum();

        let reversed_reqs: Vec<Value> = guard
            .requests
            .iter()
            .rev()
            .filter_map(|r| serde_json::to_value(r).ok())
            .collect();

        let mcp_tools = prefs
            .get("mcpTools")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let trusted_origins = prefs
            .get("trustedOrigins")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let pause_serving = prefs
            .get("pauseServing")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        json!({
            "revision": guard.revision,
            "running": true,
            "baseUrl": base_url,
            "localUrl": local_url,
            "sharing": guard.sharing,
            "tunnel": guard.tunnel,
            "port": self.port,
            "endpoints": {
                "openai": "/chat/completions",
                "anthropic": "/messages",
                "models": "/models",
            },
            "access": {
                "otherDevices": !self.is_local_bind() || sharing_active || tunnel_active,
                "apiKeySet": api_key.is_some(),
                "apiKeyHint": api_key_hint,
                "allowOrigin": "*",
            },
            "stats": {
                "running": running_cnt,
                "waiting": waiting_cnt,
                "completed": completed_cnt,
                "failed": failed_cnt,
                "tokensOut": tokens_out_sum,
            },
            "requests": reversed_reqs,
            "pauseServing": pause_serving,
            "mcpTools": mcp_tools,
            "trustedOrigins": trusted_origins,
        })
    }

    pub fn state(&self) -> Value {
        let guard = self.inner.lock();
        self.build_state(&guard)
    }

    pub fn patch(&self, body: &Value) -> Result<Value> {
        let Some(obj) = body.as_object() else {
            bail!("Invalid serving patch object.");
        };
        if let Some(other_dev) = obj.get("otherDevices").and_then(|v| v.as_bool()) {
            if other_dev != !self.is_local_bind() {
                bail!("Change the host listen address and restart to update network access.");
            }
        }

        let mut serving = self.serving_prefs();
        if obj.get("apiKey") == Some(&Value::Null) {
            serving.insert("apiKey".to_string(), Value::Null);
        } else if let Some(k) = obj
            .get("apiKey")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            serving.insert("apiKey".to_string(), json!(k));
        } else if obj.get("generateKey").and_then(|v| v.as_bool()) == Some(true) {
            serving.insert(
                "apiKey".to_string(),
                json!(format!("sk-strata-{}", random_hex(12))),
            );
        }

        if let Some(pause) = obj.get("pauseServing").and_then(|v| v.as_bool()) {
            serving.insert("pauseServing".to_string(), json!(pause));
        }

        if let Some(origins) = obj.get("trustedOrigins").and_then(|v| v.as_array()) {
            let mut clean: Vec<String> = Vec::new();
            for item in origins {
                if let Some(s) = item.as_str() {
                    if let Some(norm) = normalize_trusted_origin(s) {
                        if !clean.contains(&norm) {
                            clean.push(norm);
                        }
                    }
                }
            }
            clean.truncate(32);
            serving.insert("trustedOrigins".to_string(), json!(clean));
        }

        if let Some(choice) = obj.get("mcpTools").and_then(|v| v.as_object()) {
            if let (Some(model), Some(on)) = (
                choice
                    .get("model")
                    .and_then(|v| v.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty() && s.len() <= 256),
                choice.get("on").and_then(|v| v.as_bool()),
            ) {
                let mut list: Vec<String> = serving
                    .get("mcpTools")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(String::from))
                            .filter(|m| m != model)
                            .collect()
                    })
                    .unwrap_or_default();
                if on {
                    list.push(model.to_string());
                    if list.len() > MCP_TOOL_MODELS_MAX {
                        let skip = list.len() - MCP_TOOL_MODELS_MAX;
                        list.drain(0..skip);
                    }
                }
                serving.insert("mcpTools".to_string(), json!(list));
            }
        }

        let mut root_patch = Map::new();
        root_patch.insert("serving".to_string(), Value::Object(serving));
        let _ = self.store.update_state(root_patch);
        self.emit();
        Ok(self.state())
    }

    pub fn authorized(&self, headers: &HeaderMap) -> bool {
        let Some(wanted) = self.api_key() else {
            return true;
        };
        let auth = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        let bearer = auth.strip_prefix("Bearer ").unwrap_or("");
        let alt = headers
            .get("x-api-key")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        let via_bearer = same_secret(bearer, &wanted);
        let via_header = same_secret(alt, &wanted);
        via_bearer || via_header
    }

    pub fn v1_origin_refused(&self, headers: &HeaderMap, via: &str) -> bool {
        if self.api_key().is_some() {
            return false;
        }
        let Some(origin_val) = headers.get(header::ORIGIN) else {
            return false;
        };
        let Ok(origin_str) = origin_val.to_str() else {
            return true;
        };
        let Ok(url) = Url::parse(origin_str.trim()) else {
            return true;
        };
        if !matches!(url.scheme(), "http" | "https") {
            return false;
        }
        let host = url.host_str().unwrap_or("").to_ascii_lowercase();
        if matches!(host.as_str(), "localhost" | "127.0.0.1" | "[::1]")
            || host.ends_with(".localhost")
        {
            return false;
        }
        let origin_host_port = match url.port() {
            Some(p) => format!("{host}:{p}"),
            None => host.clone(),
        };
        if via == "app" {
            let req_host = headers
                .get(header::HOST)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_ascii_lowercase();
            if !origin_host_port.is_empty() && origin_host_port == req_host {
                return false;
            }
        }
        let normalized = format!("{}://{origin_host_port}", url.scheme());
        let prefs = self.serving_prefs();
        let trusted = prefs
            .get("trustedOrigins")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().any(|x| x.as_str() == Some(normalized.as_str())))
            .unwrap_or(false);
        !trusted
    }

    pub fn mcp_tools_allowed(
        &self,
        headers: &HeaderMap,
        remote_loopback: bool,
        via: &str,
        model: &str,
    ) -> bool {
        if via != "app" || !remote_loopback {
            return false;
        }
        if let Some(origin_val) = headers.get(header::ORIGIN) {
            let Ok(s) = origin_val.to_str() else {
                return false;
            };
            let Ok(u) = Url::parse(s) else {
                return false;
            };
            let h = u.host_str().unwrap_or("").to_ascii_lowercase();
            if !matches!(h.as_str(), "localhost" | "127.0.0.1" | "[::1]") {
                return false;
            }
        }
        if self.api_key().is_none() || !self.authorized(headers) {
            return false;
        }
        self.serving_prefs()
            .get("mcpTools")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().any(|x| x.as_str() == Some(model)))
            .unwrap_or(false)
    }

    pub fn open_request(
        &self,
        client: &str,
        endpoint: &str,
        tokens_in: Option<u64>,
        model: &str,
        instance_id: Option<String>,
        gpu_ids: Vec<String>,
        cancel: Option<CancelToken>,
    ) -> String {
        let id = uid("req");
        let entry = ServingRequestEntry {
            id: id.clone(),
            at: now_iso(),
            client: client.chars().take(100).collect(),
            endpoint: endpoint.to_string(),
            state: "queued".to_string(),
            tokens_in,
            tokens_out: None,
            duration_ms: 0,
            model: model.to_string(),
            instance_id,
            gpu_ids,
            cancellable: cancel.is_some(),
            cancel_requested: false,
            usage_source: "unavailable".to_string(),
            tps: None,
            prompt_tps: None,
            error: None,
        };
        {
            let mut guard = self.inner.lock();
            if let Some(c) = cancel {
                guard.cancellations.insert(id.clone(), c);
            }
            guard.requests.push(entry);
            if guard.requests.len() > MAX_REQUESTS {
                if let Some(idx) = guard
                    .requests
                    .iter()
                    .position(|r| !matches!(r.state.as_str(), "generating" | "queued"))
                {
                    guard.requests.remove(idx);
                }
            }
        }
        self.emit();
        id
    }

    pub fn mark_generating(&self, id: &str) {
        {
            let mut guard = self.inner.lock();
            if let Some(r) = guard.requests.iter_mut().find(|r| r.id == id) {
                r.state = "generating".to_string();
            }
        }
        self.emit();
    }

    pub fn mark_usage(
        &self,
        id: &str,
        tokens_in: Option<u64>,
        tokens_out: Option<u64>,
        tps: Option<f64>,
        prompt_tps: Option<f64>,
    ) {
        {
            let mut guard = self.inner.lock();
            if let Some(r) = guard.requests.iter_mut().find(|r| r.id == id) {
                if tokens_in.is_some() {
                    r.tokens_in = tokens_in;
                }
                if tokens_out.is_some() {
                    r.tokens_out = tokens_out;
                }
                if tps.is_some() {
                    r.tps = tps;
                }
                if prompt_tps.is_some() {
                    r.prompt_tps = prompt_tps;
                }
                r.usage_source = if r.tokens_in.is_some() && r.tokens_out.is_some() {
                    "reported".to_string()
                } else {
                    "unavailable".to_string()
                };
            }
        }
        self.emit();
    }

    pub fn finish_request(
        &self,
        id: &str,
        tokens_out: Option<u64>,
        duration_ms: u64,
        error: Option<String>,
    ) {
        {
            let mut guard = self.inner.lock();
            if let Some(r) = guard.requests.iter_mut().find(|r| r.id == id) {
                r.state = if error.is_some() {
                    "error".to_string()
                } else {
                    "done".to_string()
                };
                if tokens_out.is_some() {
                    r.tokens_out = tokens_out;
                }
                r.duration_ms = duration_ms;
                r.error = error;
                r.cancellable = false;
            }
            guard.cancellations.remove(id);
        }
        self.emit();
    }

    pub fn cancel_request(&self, id: &str) -> Result<Value> {
        let cancel_opt = {
            let mut guard = self.inner.lock();
            let Some(idx) = guard.requests.iter().position(|r| r.id == id) else {
                bail!("This request is no longer retained.");
            };
            if !matches!(guard.requests[idx].state.as_str(), "generating" | "queued") {
                return Ok(self.build_state(&guard));
            }
            let Some(tok) = guard.cancellations.get(id).cloned() else {
                bail!("This request cannot be cancelled by this host.");
            };
            let should_fire = !guard.requests[idx].cancel_requested;
            guard.requests[idx].cancel_requested = true;
            if should_fire {
                Some(tok)
            } else {
                None
            }
        };
        if let Some(tok) = cancel_opt {
            tok.cancel();
        }
        self.emit();
        Ok(self.state())
    }

    pub fn rate_sample(&self) -> f64 {
        let guard = self.inner.lock();
        let speeds: Vec<f64> = guard
            .requests
            .iter()
            .filter(|r| r.state == "done" && r.tokens_out.unwrap_or(0) > 0)
            .filter_map(|r| r.tps.filter(|&v| v > 0.0))
            .collect();
        if speeds.is_empty() {
            return 0.0;
        }
        let sum: f64 = speeds.iter().sum();
        round_f64(sum / speeds.len() as f64, 1)
    }
}

fn normalize_trusted_origin(raw: &str) -> Option<String> {
    let u = Url::parse(raw.trim()).ok()?;
    if !matches!(u.scheme(), "http" | "https") {
        return None;
    }
    let host = u.host_str()?.to_ascii_lowercase();
    match u.port() {
        Some(p) => Some(format!("{}://{host}:{p}", u.scheme())),
        None => Some(format!("{}://{host}", u.scheme())),
    }
}

fn looks_like_strata_model_id(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    let quant_re = Regex::new(
        r"^(?:qwen|swift|coder|unsloth|gyro|ornith|inkling|ling|hy4|nemochonk|gemma4|muse|glm|iq[1-4]_|q[2-8]_)",
    )
    .unwrap();
    quant_re.is_match(&lower)
}

// ============================================================================
// `/v1/*` Inference Gateway (`native-gateway.mjs`)
// ============================================================================

#[derive(Clone)]
pub struct GatewayContext {
    pub native: Arc<NativeControl>,
    pub serving: Arc<ServingService>,
    pub monitor: Arc<MonitorService>,
    pub via: &'static str, // "app" | "share" | "tunnel"
}

fn check_v1_gate(ctx: &GatewayContext, headers: &HeaderMap) -> Option<Response> {
    if ctx.serving.v1_origin_refused(headers, ctx.via) {
        return Some(json_resp(
            StatusCode::FORBIDDEN,
            json!({
                "error": {
                    "message": "Other websites can't use this API while no API key is set. Set an API key in Serving to allow it.",
                    "type": "permission_error",
                }
            }),
        ));
    }
    if !ctx.serving.authorized(headers) {
        let mut resp = json_resp(
            StatusCode::UNAUTHORIZED,
            json!({
                "error": {
                    "message": "Invalid or missing API key.",
                    "type": "authentication_error",
                }
            }),
        );
        resp.headers_mut().insert(
            header::WWW_AUTHENTICATE,
            HeaderValue::from_static("Bearer realm=\"PolyStrata\""),
        );
        return Some(resp);
    }
    if ctx.serving.is_paused() {
        return Some(json_resp(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({
                "error": {
                    "message": "API serving is currently paused in PolyStrata.",
                    "type": "service_unavailable",
                }
            }),
        ));
    }
    None
}

pub async fn handle_v1_models(ctx: &GatewayContext, headers: &HeaderMap) -> Response {
    if let Some(refusal) = check_v1_gate(ctx, headers) {
        return refusal;
    }
    let ready = ctx.native.ready_instances();
    let created = (now_ms() / 1000) as u64;
    let data: Vec<Value> = ready
        .into_iter()
        .map(|inst| {
            json!({
                "id": inst.model,
                "object": "model",
                "created": created,
                "owned_by": "polystrata",
                "context_window": inst.context_max,
                "vision": inst.vision,
            })
        })
        .collect();
    json_resp(
        StatusCode::OK,
        json!({
            "object": "list",
            "data": data,
        }),
    )
}

fn resolve_gateway_instance(native: &NativeControl, asked_model: Option<&str>) -> std::result::Result<NativeInstance, Response> {
    if let Ok(inst) = native.resolve_instance(asked_model) {
        return Ok(inst);
    }
    let ready = native.ready_instances();
    if ready.is_empty() {
        return Err(json_resp(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({
                "error": {
                    "message": "No local model is currently loaded in PolyStrata.",
                    "type": "invalid_request_error",
                    "param": "model",
                    "code": "model_not_found",
                }
            }),
        ));
    }
    if let Some(asked) = asked_model.map(str::trim).filter(|s| !s.is_empty()) {
        if looks_like_strata_model_id(asked) {
            let loaded_names: Vec<String> = ready.iter().map(|i| i.model.clone()).collect();
            return Err(json_resp(
                StatusCode::NOT_FOUND,
                json!({
                    "error": {
                        "message": format!("Model '{asked}' is not loaded. Loaded models: {}.", loaded_names.join(", ")),
                        "type": "invalid_request_error",
                        "param": "model",
                        "code": "model_not_found",
                    }
                }),
            ));
        }
        // Single loaded model answers foreign placeholder names (e.g. `claude-*`, `gpt-4o`).
        if ready.len() == 1 {
            return Ok(ready[0].clone());
        }
        let loaded_names: Vec<String> = ready.iter().map(|i| i.model.clone()).collect();
        return Err(json_resp(
            StatusCode::BAD_REQUEST,
            json!({
                "error": {
                    "message": format!("The model \"{asked}\" is not loaded. Loaded models: {}. Use one of these names as \"model\".", loaded_names.join(", ")),
                    "type": "invalid_request_error",
                    "param": "model",
                    "code": Value::Null,
                }
            }),
        ));
    }
    Ok(ready[0].clone())
}

fn observe_gateway_usage(
    val: &Value,
    tokens_in: &mut Option<u64>,
    tokens_out: &mut Option<u64>,
    tps: &mut Option<f64>,
    prompt_tps: &mut Option<f64>,
) {
    for u_opt in [
        val.get("message").and_then(|m| m.get("usage")),
        val.get("usage"),
        val.get("response").and_then(|r| r.get("usage")),
    ] {
        if let Some(u) = u_opt {
            if let Some(p) = u
                .get("prompt_tokens")
                .or_else(|| u.get("input_tokens"))
                .and_then(|v| v.as_u64())
            {
                *tokens_in = Some(p);
            }
            if let Some(c) = u
                .get("completion_tokens")
                .or_else(|| u.get("output_tokens"))
                .and_then(|v| v.as_u64())
            {
                *tokens_out = Some(c);
            }
        }
    }
    if let Some(timings) = val.get("timings") {
        if let Some(pred) = timings.get("predicted_per_second").and_then(|v| v.as_f64()) {
            *tps = Some(round_f64(pred, 1));
        }
        if let Some(pr) = timings.get("prompt_per_second").and_then(|v| v.as_f64()) {
            *prompt_tps = Some(round_f64(pr, 1));
        }
    }
}

pub async fn handle_v1_proxy(
    ctx: GatewayContext,
    path: &str,
    headers: HeaderMap,
    remote_loopback: bool,
    body_bytes: Bytes,
) -> Response {
    if let Some(refusal) = check_v1_gate(&ctx, &headers) {
        return refusal;
    }
    let Ok(mut body_json) = serde_json::from_slice::<Value>(&body_bytes) else {
        return err_resp(StatusCode::BAD_REQUEST, "Request body must be valid JSON.");
    };
    let Some(obj) = body_json.as_object_mut() else {
        return err_resp(StatusCode::BAD_REQUEST, "Request body must be a JSON object.");
    };

    let asked_model = obj
        .get("model")
        .and_then(|v| v.as_str())
        .map(String::from);
    let inst = match resolve_gateway_instance(&ctx.native, asked_model.as_deref()) {
        Ok(i) => i,
        Err(resp) => return resp,
    };

    let is_stream = obj.get("stream").and_then(|v| v.as_bool()) == Some(true);
    let wants_mcp = obj.get("strata_mcp").and_then(|v| v.as_bool()) == Some(true);
    let mcp_allowed = wants_mcp
        && ctx
            .serving
            .mcp_tools_allowed(&headers, remote_loopback, ctx.via, &inst.model);
    obj.insert("model".to_string(), json!(inst.model));
    obj.insert("strata_mcp".to_string(), json!(mcp_allowed));

    let cancel = CancelToken::new();
    let client_ua = headers
        .get(header::USER_AGENT)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("API client");
    let endpoint_short = path.strip_prefix("/v1").unwrap_or(path);
    let gpu_ids: Vec<String> = inst.gpus.iter().map(|g| g.to_string()).collect();
    let req_id = ctx.serving.open_request(
        client_ua,
        endpoint_short,
        None,
        &inst.model,
        Some(inst.id.clone()),
        gpu_ids,
        Some(cancel.clone()),
    );

    let started = Instant::now();
    let target_url = format!("{}{path}", inst.base_url);
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());
    let mut upstream_req = client
        .post(&target_url)
        .header("content-type", "application/json")
        .json(&body_json);
    if !inst.api_key.is_empty() {
        upstream_req = upstream_req.bearer_auth(&inst.api_key);
    }

    let upstream_resp = tokio::select! {
        _ = cancel.cancelled() => {
            ctx.serving.finish_request(&req_id, None, started.elapsed().as_millis() as u64, Some("Request cancelled.".to_string()));
            return json_resp(StatusCode::BAD_GATEWAY, json!({ "error": { "message": "Request cancelled.", "type": "server_error" } }));
        }
        res = upstream_req.send() => match res {
            Ok(r) => r,
            Err(e) => {
                let msg = e.to_string();
                ctx.serving.finish_request(&req_id, None, started.elapsed().as_millis() as u64, Some(msg.clone()));
                return json_resp(StatusCode::BAD_GATEWAY, json!({ "error": { "message": msg, "type": "server_error" } }));
            }
        }
    };

    let status_u16 = upstream_resp.status().as_u16();
    let axum_status = StatusCode::from_u16(status_u16).unwrap_or(StatusCode::BAD_GATEWAY);
    let content_type = upstream_resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();

    if !upstream_resp.status().is_success() {
        let text = upstream_resp.text().await.unwrap_or_default();
        ctx.serving.finish_request(
            &req_id,
            None,
            started.elapsed().as_millis() as u64,
            Some(format!("Engine returned {status_u16}")),
        );
        let mut resp = Response::new(Body::from(text));
        *resp.status_mut() = axum_status;
        if let Ok(hv) = HeaderValue::from_str(&content_type) {
            resp.headers_mut().insert(header::CONTENT_TYPE, hv);
        }
        return resp;
    }

    ctx.serving.mark_generating(&req_id);

    if !is_stream {
        let text = upstream_resp.text().await.unwrap_or_default();
        let mut tin = None;
        let mut tout = None;
        let mut tps = None;
        let mut ptps = None;
        if let Ok(parsed) = serde_json::from_str::<Value>(&text) {
            observe_gateway_usage(&parsed, &mut tin, &mut tout, &mut tps, &mut ptps);
        }
        let dur = started.elapsed().as_millis() as u64;
        ctx.serving.mark_usage(&req_id, tin, tout, tps, ptps);
        ctx.serving.finish_request(&req_id, tout, dur, None);
        ctx.monitor.record_request(tin, tout, tps, None, None);

        let mut resp = Response::new(Body::from(text));
        *resp.status_mut() = axum_status;
        if let Ok(hv) = HeaderValue::from_str(&content_type) {
            resp.headers_mut().insert(header::CONTENT_TYPE, hv);
        }
        if let Ok(hv) = HeaderValue::from_str(&req_id) {
            resp.headers_mut()
                .insert(HeaderName::from_static("x-strata-request-id"), hv);
        }
        return resp;
    }

    // Streaming SSE pass-through
    let serving_for_stream = ctx.serving.clone();
    let monitor_for_stream = ctx.monitor.clone();
    let req_id_for_stream = req_id.clone();
    let mut byte_stream = upstream_resp.bytes_stream();

    let out_stream = async_stream_channel(move |tx| async move {
        let mut line_buf = String::new();
        let mut tin = None;
        let mut tout = None;
        let mut tps = None;
        let mut ptps = None;
        let mut first_tok_ms: Option<u64> = None;

        loop {
            let next_item = tokio::select! {
                _ = cancel.cancelled() => {
                    serving_for_stream.finish_request(
                        &req_id_for_stream,
                        tout,
                        started.elapsed().as_millis() as u64,
                        Some("Request cancelled.".to_string()),
                    );
                    return;
                }
                item = byte_stream.next() => item,
            };
            let Some(chunk_res) = next_item else {
                break;
            };
            match chunk_res {
                Ok(chunk) => {
                    if first_tok_ms.is_none() {
                        first_tok_ms = Some(started.elapsed().as_millis() as u64);
                    }
                    line_buf.push_str(&String::from_utf8_lossy(&chunk));
                    while let Some(pos) = line_buf.find('\n') {
                        let line = line_buf[..pos].trim_end_matches('\r').to_string();
                        line_buf.drain(..=pos);
                        if let Some(rest) = line.strip_prefix("data:") {
                            let trimmed = rest.trim();
                            if trimmed != "[DONE]" {
                                if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
                                    observe_gateway_usage(
                                        &val, &mut tin, &mut tout, &mut tps, &mut ptps,
                                    );
                                }
                            }
                        }
                    }
                    if tx.send(Ok::<Bytes, std::io::Error>(chunk)).await.is_err() {
                        break;
                    }
                }
                Err(err) => {
                    serving_for_stream.finish_request(
                        &req_id_for_stream,
                        tout,
                        started.elapsed().as_millis() as u64,
                        Some(err.to_string()),
                    );
                    return;
                }
            }
        }

        let dur = started.elapsed().as_millis() as u64;
        serving_for_stream.mark_usage(&req_id_for_stream, tin, tout, tps, ptps);
        serving_for_stream.finish_request(&req_id_for_stream, tout, dur, None);
        monitor_for_stream.record_request(tin, tout, tps, first_tok_ms, None);
    });

    let mut resp = Response::new(Body::from_stream(out_stream));
    *resp.status_mut() = axum_status;
    if let Ok(hv) = HeaderValue::from_str(&content_type) {
        resp.headers_mut().insert(header::CONTENT_TYPE, hv);
    }
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    resp.headers_mut().insert(
        HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
    if let Ok(hv) = HeaderValue::from_str(&req_id) {
        resp.headers_mut()
            .insert(HeaderName::from_static("x-strata-request-id"), hv);
    }
    resp
}

fn async_stream_channel<F, Fut>(
    producer: F,
) -> tokio_stream::wrappers::ReceiverStream<std::result::Result<Bytes, std::io::Error>>
where
    F: FnOnce(tokio::sync::mpsc::Sender<std::result::Result<Bytes, std::io::Error>>) -> Fut
        + Send
        + 'static,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let (tx, rx) = tokio::sync::mpsc::channel(64);
    tokio::spawn(producer(tx));
    tokio_stream::wrappers::ReceiverStream::new(rx)
}

// ============================================================================
// Separate Inference-Only LAN Share Listener (`local-share.mjs`)
// ============================================================================

struct ActiveListener {
    port: u16,
    bind_host: String,
    stop_tx: oneshot::Sender<()>,
}

pub struct LocalShareService {
    ctx: GatewayContext,
    active: Mutex<Option<ActiveListener>>,
}

impl LocalShareService {
    pub fn new(native: Arc<NativeControl>, serving: Arc<ServingService>, monitor: Arc<MonitorService>) -> Arc<Self> {
        Arc::new(Self {
            ctx: GatewayContext {
                native,
                serving,
                monitor,
                via: "share",
            },
            active: Mutex::new(None),
        })
    }

    pub fn state(&self) -> Value {
        let guard = self.active.lock();
        let has_key = self.ctx.serving.api_key().is_some();
        if let Some(ref act) = *guard {
            let ip = if act.bind_host == "127.0.0.1" {
                "127.0.0.1".to_string()
            } else {
                local_lan_ipv4()
            };
            json!({
                "active": true,
                "url": format!("http://{ip}:{}/v1", act.port),
                "warning": if has_key { Value::Null } else { json!(NO_KEY_WARNING) },
            })
        } else {
            json!({
                "active": false,
                "url": Value::Null,
                "warning": Value::Null,
            })
        }
    }

    pub async fn start(&self) -> Result<Value> {
        if self.active.lock().is_some() {
            return Ok(self.state());
        }
        let bind_host = env::var("STRATA_SHARE_HOST").unwrap_or_else(|_| "0.0.0.0".to_string());
        let bind_port: u16 = env::var("STRATA_SHARE_PORT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0); // 0 picks a clean available port if 8792 is busy; try 8792 first when unset
        let listener = if bind_port != 0 {
            tokio::net::TcpListener::bind((bind_host.as_str(), bind_port)).await?
        } else {
            match tokio::net::TcpListener::bind((bind_host.as_str(), 8792u16)).await {
                Ok(l) => l,
                Err(_) => tokio::net::TcpListener::bind((bind_host.as_str(), 0u16)).await?,
            }
        };
        let actual_port = listener.local_addr()?.port();
        let (stop_tx, stop_rx) = oneshot::channel::<()>();

        let app = build_inference_only_router(self.ctx.clone());
        tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = stop_rx.await;
                })
                .await;
        });

        *self.active.lock() = Some(ActiveListener {
            port: actual_port,
            bind_host,
            stop_tx,
        });
        let st = self.state();
        self.ctx.serving.set_sharing(st.clone());
        Ok(st)
    }

    pub async fn stop(&self) -> Value {
        let taken = self.active.lock().take();
        if let Some(act) = taken {
            let _ = act.stop_tx.send(());
        }
        let st = self.state();
        self.ctx.serving.set_sharing(st.clone());
        st
    }
}

fn build_inference_only_router(ctx: GatewayContext) -> Router {
    Router::new()
        .route(
            "/v1/models",
            get(|State(c): State<GatewayContext>, headers: HeaderMap| async move {
                with_share_cors(&c, &Method::GET, &headers, handle_v1_models(&c, &headers).await)
            })
            .options(|State(c): State<GatewayContext>, headers: HeaderMap| async move {
                share_preflight(&c, &headers)
            }),
        )
        .route(
            "/v1/chat/completions",
            post(
                |State(c): State<GatewayContext>, headers: HeaderMap, body: Bytes| async move {
                    let resp =
                        handle_v1_proxy(c.clone(), "/v1/chat/completions", headers.clone(), false, body)
                            .await;
                    with_share_cors(&c, &Method::POST, &headers, resp)
                },
            )
            .options(|State(c): State<GatewayContext>, headers: HeaderMap| async move {
                share_preflight(&c, &headers)
            }),
        )
        .route(
            "/v1/messages",
            post(
                |State(c): State<GatewayContext>, headers: HeaderMap, body: Bytes| async move {
                    let resp =
                        handle_v1_proxy(c.clone(), "/v1/messages", headers.clone(), false, body)
                            .await;
                    with_share_cors(&c, &Method::POST, &headers, resp)
                },
            )
            .options(|State(c): State<GatewayContext>, headers: HeaderMap| async move {
                share_preflight(&c, &headers)
            }),
        )
        .route(
            "/v1/responses",
            post(
                |State(c): State<GatewayContext>, headers: HeaderMap, body: Bytes| async move {
                    let resp =
                        handle_v1_proxy(c.clone(), "/v1/responses", headers.clone(), false, body)
                            .await;
                    with_share_cors(&c, &Method::POST, &headers, resp)
                },
            )
            .options(|State(c): State<GatewayContext>, headers: HeaderMap| async move {
                share_preflight(&c, &headers)
            }),
        )
        .with_state(ctx)
}

fn share_preflight(ctx: &GatewayContext, req_headers: &HeaderMap) -> Response {
    if ctx.serving.api_key().is_none() {
        return err_resp(StatusCode::NOT_FOUND, "Not found");
    }
    let mut resp = Response::new(Body::empty());
    *resp.status_mut() = StatusCode::NO_CONTENT;
    apply_share_cors_headers(req_headers, resp.headers_mut());
    resp
}

fn with_share_cors(
    ctx: &GatewayContext,
    _method: &Method,
    req_headers: &HeaderMap,
    mut resp: Response,
) -> Response {
    if ctx.serving.api_key().is_some() {
        apply_share_cors_headers(req_headers, resp.headers_mut());
    }
    resp
}

fn apply_share_cors_headers(req_headers: &HeaderMap, out: &mut HeaderMap) {
    out.insert(
        header::ACCESS_CONTROL_ALLOW_ORIGIN,
        HeaderValue::from_static("*"),
    );
    out.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, POST, OPTIONS"),
    );
    let allow_hdrs = req_headers
        .get(header::ACCESS_CONTROL_REQUEST_HEADERS)
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
        .unwrap_or("authorization, content-type, x-api-key, x-strata-client, anthropic-version, anthropic-beta");
    if let Ok(hv) = HeaderValue::from_str(allow_hdrs) {
        out.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, hv);
    }
    out.insert(
        header::ACCESS_CONTROL_MAX_AGE,
        HeaderValue::from_static("600"),
    );
}

// ============================================================================
// Supervised Cloudflare Tunnel (`cloudflare.mjs`)
// ============================================================================

pub fn validate_tunnel_hostname(raw: &str) -> Result<String> {
    let host = raw.trim().to_ascii_lowercase();
    let re = Regex::new(r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$").unwrap();
    if host.len() > 253 || !re.is_match(&host) {
        bail!("Enter a hostname such as ai.example.com, without https:// or a path.");
    }
    Ok(host)
}

fn locate_cloudflared() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("STRATA_CLOUDFLARED_BIN") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }
    let exe_name = if cfg!(windows) {
        "cloudflared.exe"
    } else {
        "cloudflared"
    };
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let cand = dir.join(exe_name);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

struct CloudflareInner {
    status: String, // "idle" | "starting" | "connected" | "stopping" | "error"
    mode: Option<String>,
    url: Option<String>,
    error: Option<String>,
    installed: bool,
    binary: Option<PathBuf>,
    origin_port: u16,
    origin_stop: Option<oneshot::Sender<()>>,
    child: Option<Child>,
}

pub struct CloudflareService {
    ctx: GatewayContext,
    inner: Mutex<CloudflareInner>,
}

impl CloudflareService {
    pub fn new(
        native: Arc<NativeControl>,
        serving: Arc<ServingService>,
        monitor: Arc<MonitorService>,
    ) -> Arc<Self> {
        let bin = locate_cloudflared();
        let origin_port = find_free_port(18793, &[]);
        let svc = Arc::new(Self {
            ctx: GatewayContext {
                native,
                serving,
                monitor,
                via: "tunnel",
            },
            inner: Mutex::new(CloudflareInner {
                status: "idle".to_string(),
                mode: None,
                url: None,
                error: None,
                installed: bin.is_some(),
                binary: bin,
                origin_port,
                origin_stop: None,
                child: None,
            }),
        });
        svc.ctx.serving.set_tunnel(svc.state());
        svc
    }

    pub fn state(&self) -> Value {
        let guard = self.inner.lock();
        let has_key = self.ctx.serving.api_key().is_some();
        let warning = if guard.status == "connected" && !has_key {
            Some(NO_KEY_TUNNEL_WARNING)
        } else {
            None
        };
        json!({
            "status": guard.status,
            "mode": guard.mode,
            "url": guard.url,
            "error": guard.error,
            "warning": warning,
            "installed": guard.installed,
            "originUrl": format!("http://127.0.0.1:{}", guard.origin_port),
            "connector": guard.binary.as_ref().map(|p| json!({
                "path": p.to_string_lossy(),
                "source": "system",
                "label": "cloudflared",
            })),
            "external": Value::Null,
        })
    }

    pub fn inspect(&self) -> Value {
        {
            let mut guard = self.inner.lock();
            let bin = locate_cloudflared();
            guard.installed = bin.is_some();
            guard.binary = bin;
        }
        let st = self.state();
        self.ctx.serving.set_tunnel(st.clone());
        st
    }

    pub fn prepare(&self) -> Result<Value> {
        let bin = locate_cloudflared()
            .context("The connector could not be prepared automatically. Install cloudflared and try again.")?;
        {
            let mut guard = self.inner.lock();
            guard.installed = true;
            guard.binary = Some(bin);
            guard.error = None;
        }
        let st = self.state();
        self.ctx.serving.set_tunnel(st.clone());
        Ok(st)
    }

    pub async fn start(self: &Arc<Self>, body: &Value) -> Result<Value> {
        let mode = body
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if !matches!(mode, "quick" | "domain") {
            bail!("Choose a temporary URL or your own domain.");
        }
        let hostname = if mode == "domain" {
            let h = body
                .get("hostname")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            Some(validate_tunnel_hostname(h)?)
        } else {
            None
        };
        let token = if mode == "domain" {
            let t = body
                .get("token")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let tok_re = Regex::new(r"^[A-Za-z0-9+/=_-]{20,8192}$").unwrap();
            if !tok_re.is_match(&t) {
                bail!("Paste the tunnel token from Cloudflare, not the full installation command.");
            }
            t
        } else {
            String::new()
        };

        {
            let guard = self.inner.lock();
            if matches!(guard.status.as_str(), "starting" | "connected" | "stopping") {
                bail!("Stop the current tunnel before starting another.");
            }
        }

        let bin = locate_cloudflared().context(
            "The connector could not be prepared automatically. Retry connector setup.",
        )?;

        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0u16)).await?;
        let origin_port = listener.local_addr()?.port();
        let origin_url = format!("http://127.0.0.1:{origin_port}");
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let app = build_inference_only_router(self.ctx.clone());
        tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = stop_rx.await;
                })
                .await;
        });

        let mut cmd = Command::new(&bin);
        cmd.arg("tunnel")
            .arg("--no-autoupdate")
            .arg("--loglevel")
            .arg("info")
            .arg("--grace-period")
            .arg("1s");
        if hostname.is_some() {
            cmd.arg("run");
        } else {
            cmd.arg("--url").arg(&origin_url);
        }
        for (k, _) in env::vars() {
            if k.starts_with("TUNNEL_") {
                cmd.env_remove(k);
            }
        }
        if !token.is_empty() {
            cmd.env("TUNNEL_TOKEN", &token);
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .context("Cloudflared could not start. Check the installation and try again.")?;

        let stderr = child.stderr.take();
        {
            let mut guard = self.inner.lock();
            guard.status = "starting".to_string();
            guard.mode = Some(mode.to_string());
            guard.url = None;
            guard.error = None;
            guard.installed = true;
            guard.binary = Some(bin);
            guard.origin_port = origin_port;
            guard.origin_stop = Some(stop_tx);
            guard.child = Some(child);
        }
        let st = self.state();
        self.ctx.serving.set_tunnel(st.clone());

        if let Some(err_pipe) = stderr {
            let svc = Arc::clone(self);
            let fixed_url = hostname.map(|h| format!("https://{h}"));
            tokio::spawn(async move {
                let mut reader = BufReader::new(err_pipe).lines();
                let url_re = Regex::new(r"https://[a-z0-9-]+\.trycloudflare\.com\b").unwrap();
                let mut public_url = fixed_url;
                let mut registered = false;
                while let Ok(Some(line)) = reader.next_line().await {
                    if public_url.is_none() {
                        if let Some(m) = url_re.find(&line) {
                            public_url = Some(m.as_str().to_string());
                        }
                    }
                    if line.to_ascii_lowercase().contains("registered tunnel connection") {
                        registered = true;
                    }
                    if registered {
                        if let Some(ref pub_u) = public_url {
                            let mut guard = svc.inner.lock();
                            if guard.status == "starting" {
                                guard.status = "connected".to_string();
                                guard.url = Some(format!("{pub_u}/v1"));
                                drop(guard);
                                svc.ctx.serving.set_tunnel(svc.state());
                            }
                        }
                    }
                }
            });
        }

        Ok(st)
    }

    pub async fn stop(&self) -> Value {
        let (mut child_opt, stop_opt) = {
            let mut guard = self.inner.lock();
            guard.status = "idle".to_string();
            guard.mode = None;
            guard.url = None;
            guard.error = None;
            (guard.child.take(), guard.origin_stop.take())
        };
        if let Some(tx) = stop_opt {
            let _ = tx.send(());
        }
        if let Some(ref mut ch) = child_opt {
            let _ = ch.kill().await;
        }
        let st = self.state();
        self.ctx.serving.set_tunnel(st.clone());
        st
    }
}

pub fn remote_addr_is_loopback(addr: Option<SocketAddr>) -> bool {
    addr.map(|a| a.ip().is_loopback()).unwrap_or(true)
}
