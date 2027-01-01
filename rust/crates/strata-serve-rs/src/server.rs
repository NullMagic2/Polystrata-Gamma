//! Native `axum` HTTP & SSE inference server replacing `terminal/serve/server.py`.
//! Implements OpenAI Chat Completions (`/v1/chat/completions`), Completions (`/v1/completions`),
//! Responses (`/v1/responses`), Anthropic Messages (`/v1/messages`, `/v1/messages/count_tokens`),
//! Gamma live steering (`/v1/gamma/steer`), Prometheus & JSON `/metrics`, `/health`, `/status`,
//! `/v1/status`, `/v1/telemetry`, `/slots`, `/props`, `/config`, `/settings`, `/load`, `/unload`,
//! `/v1/vram`, `/v1/models`, `/tokenize`, and `/detokenize` with instant RAII disconnect `STOP`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::convert::Infallible;
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use axum::body::Body;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{HeaderMap, HeaderValue, Method, Request, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use futures_util::Stream;
use parking_lot::{Mutex, RwLock};
use serde_json::{json, Map, Value};
use strata_core::hardware::host_memory_mib;
use strata_core::paths::atomic_write_private;
use strata_core::tokenizer::{bytes_to_unicode_tables, Detokenizer, PromptEncoder, Tokenizer};
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_util::sync::CancellationToken;
use tower_http::cors::CorsLayer;
use uuid::Uuid;

use crate::engine::{EngineConfig, EngineEvent, GenRequest, StrataEngine};
use crate::parser::{
    create_parser, DegenerateContentGuard, ParseEvent, ParserConfig, ParserDialect,
    ReasoningTracker, ToolSchema,
};
use crate::sampling::{
    build_wire_dry, dry_breakers, merge_dry_into_logit_bias, model_card_sampling,
    normalize_logit_bias, read_defaults, strip_card_penalties_if_greedy, validate_map, DryHistory,
    SamplingDefaults, SamplingParams, DEFAULTS,
};
use crate::steering::{GammaFollowUpEvent, LiveSteeringRegistry};
use crate::template::{
    anthropic_to_messages, collect_message_images, effective_preserve_thinking, openai_to_messages,
    responses_to_messages, ChatTemplate, NormalizedPromptRequest, TemplateError,
};
use crate::vision::{
    base64_encode, expand_maya_tokens, load_image_source, prepare_maya_picture, write_mmi1_staged,
    ExternalVisionEncoder, MayaVisionGeometry, StagedVisionFile, VisionConfig,
};

const CTX_SLACK: usize = 8;
const PROMETHEUS_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";
const LATENCY_BUCKETS: &[f64] = &[
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0,
    20.0, 40.0, 80.0, 160.0, 640.0, 2560.0,
];

/// CLI and programmatic options for starting the `strata-serve-rs` HTTP server.
/// Supports all 42 CLI arguments of `serve/server.py`.
#[derive(Debug, Clone)]
pub struct ServeOptions {
    pub engine_kind: Option<String>,
    pub config_path: Option<PathBuf>,
    pub config_json: Option<Value>,
    pub host: String,
    pub host_explicit: bool,
    pub port: u16,
    pub mock_scripts: Vec<String>,
    pub mock_script_cycle: bool,
    pub mock_script_delay_s: f64,
    pub ready_file: Option<PathBuf>,
    pub owner_fd: Option<i32>,
    pub die_with_pid: Option<u32>,
    pub shutdown_timeout_s: Option<f64>,
    pub parallel: Option<usize>,
    pub max_active_decode: Option<Value>,
    pub decode_quantum: Option<usize>,
    pub batch_groups: Option<String>,
    pub max_queue: Option<usize>,
    pub queue_timeout_s: Option<f64>,
    pub batch_telemetry: Option<bool>,
    pub offline: bool,
    pub gpu: Option<String>,
    pub tokenizer_dir: Option<PathBuf>,
    pub open_browser: bool,
    pub fit_max_tokens: Option<bool>,
    pub api_key: Option<String>,
    pub no_api_key: bool,
    pub mcp_config: Option<PathBuf>,
    pub lazy: bool,
    pub api_monitor: Option<bool>,
    pub strict_model: bool,
    pub idle_unload_s: Option<f64>,
    pub min_free_vram_mib: Option<u64>,
    pub before_load: Option<String>,
    pub slot_save_path: Option<PathBuf>,
    pub pin_dir: Option<PathBuf>,
    pub cache_dir: Option<PathBuf>,
    pub pin_cache_mib: Option<i64>,
    pub conversation_cache_dir: Option<PathBuf>,
    pub conversation_cache_disk_dir: Option<PathBuf>,
    pub conversation_cache_disk_mib: Option<i64>,
    pub conversation_cache_disk_queue_mib: Option<i64>,
    pub conversation_cache_disk_min_tokens: Option<i64>,
    pub conversation_cache_prefault_mib: Option<i64>,
    pub script_filter: Option<String>,
    pub thinking_max_codeblocks: Option<usize>,
    pub shared_prefix_mib: Option<i64>,
    pub shared_prefix_dir: Option<PathBuf>,
    pub prefill_cache_bias: Option<f64>,
    pub prefill_cache_bias_max: Option<i64>,
    pub prefill_prefetch: bool,
    pub reasoning_budget_tokens: Option<usize>,
    pub replicas: Option<usize>,
    pub switch_on_request: bool,
    pub split_serve: Option<String>,
}

impl Default for ServeOptions {
    fn default() -> Self {
        Self {
            engine_kind: None,
            config_path: None,
            config_json: None,
            host: "127.0.0.1".to_string(),
            host_explicit: false,
            port: 8095,
            mock_scripts: Vec::new(),
            mock_script_cycle: false,
            mock_script_delay_s: 0.0,
            ready_file: None,
            owner_fd: None,
            die_with_pid: None,
            shutdown_timeout_s: None,
            parallel: None,
            max_active_decode: None,
            decode_quantum: None,
            batch_groups: None,
            max_queue: None,
            queue_timeout_s: None,
            batch_telemetry: None,
            offline: false,
            gpu: None,
            tokenizer_dir: None,
            open_browser: false,
            fit_max_tokens: None,
            api_key: None,
            no_api_key: false,
            mcp_config: None,
            lazy: false,
            api_monitor: None,
            strict_model: false,
            idle_unload_s: None,
            min_free_vram_mib: None,
            before_load: None,
            slot_save_path: None,
            pin_dir: None,
            cache_dir: None,
            pin_cache_mib: None,
            conversation_cache_dir: None,
            conversation_cache_disk_dir: None,
            conversation_cache_disk_mib: None,
            conversation_cache_disk_queue_mib: None,
            conversation_cache_disk_min_tokens: None,
            conversation_cache_prefault_mib: None,
            script_filter: None,
            thinking_max_codeblocks: None,
            shared_prefix_mib: None,
            shared_prefix_dir: None,
            prefill_cache_bias: None,
            prefill_cache_bias_max: None,
            prefill_prefetch: false,
            reasoning_budget_tokens: None,
            replicas: None,
            switch_on_request: false,
            split_serve: None,
        }
    }
}

#[derive(Debug, Clone)]
struct Histogram {
    counts: Vec<u64>,
    sum: f64,
    n: u64,
}

impl Default for Histogram {
    fn default() -> Self {
        Self {
            counts: vec![0; LATENCY_BUCKETS.len()],
            sum: 0.0,
            n: 0,
        }
    }
}

impl Histogram {
    fn observe(&mut self, val: f64, times: u64) {
        if !val.is_finite() || val < 0.0 || times == 0 {
            return;
        }
        for (i, &b) in LATENCY_BUCKETS.iter().enumerate() {
            if val <= b {
                self.counts[i] += times;
            }
        }
        self.sum += val * (times as f64);
        self.n += times;
    }
}

#[derive(Debug, Default)]
struct MetricsStore {
    requests: u64,
    prompt_tokens: u64,
    output_tokens: u64,
    reused_tokens: u64,
    drafts_offered: u64,
    drafts_accepted: u64,
    prompt_ms_total: f64,
    decode_ms_total: f64,
    busy: bool,
    phase: String,
    queued: usize,
    live_prompt_tokens: usize,
    live_generated: usize,
    live_started_at: Option<Instant>,
    live_first_token_at: Option<Instant>,
    last_request_unix: Option<u64>,
    last_timings: Option<Value>,
    recent_requests: VecDeque<Value>,
    ttft: Histogram,
    itl: Histogram,
    e2e: Histogram,
}

/// RAII guard tracking an active inference execution slot and registering its cancellation handles
/// for bounded `--shutdown-timeout` draining on `SIGTERM` / `SIGHUP` / `SIGINT`.
pub struct ActiveRequestGuard {
    state: Arc<ServiceState>,
    req_id: u64,
    _permit: tokio::sync::OwnedSemaphorePermit,
}

impl Drop for ActiveRequestGuard {
    fn drop(&mut self) {
        self.state.active_cancels.lock().remove(&self.req_id);
        self.state.active_requests.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Shared application state held by all `axum` handlers.
pub struct ServiceState {
    pub instance_id: String,
    pub started_unix: u64,
    pub started_instant: Instant,
    pub config_path: Option<PathBuf>,
    pub raw_config: RwLock<Value>,
    pub model_name: RwLock<String>,
    pub aliases: RwLock<Vec<String>>,
    pub arch: String,
    pub family: String,
    pub api_key: Option<String>,
    pub api_keys: Vec<String>,
    pub telemetry_keys: Vec<String>,
    pub api_monitor: bool,
    pub strict_model: bool,
    pub offline: bool,
    pub fit_max_tokens: bool,
    pub anthropic_think_unasked: bool,
    pub cfg_preserve_thinking: Option<bool>,
    pub default_reasoning_budget: Option<usize>,
    pub reasoning_loop_recovery: String,
    pub thinking_max_codeblocks: Option<usize>,
    pub script_filter: String,
    pub parallel_slots: usize,
    pub max_queue: Option<usize>,
    pub queue_timeout: Option<Duration>,
    pub exec_semaphore: Arc<tokio::sync::Semaphore>,
    pub waiting_requests: AtomicU64,
    pub active_requests: AtomicU64,
    pub next_req_id: AtomicU64,
    pub active_cancels: Mutex<HashMap<u64, (CancellationToken, Arc<AtomicBool>)>>,
    pub draining: AtomicBool,
    pub min_free_vram_mib: Option<u64>,
    pub before_load: Option<Vec<String>>,
    pub slot_save_path: Option<PathBuf>,
    pub mcp_info: Value,
    pub cfg_sampling_defaults: Map<String, Value>,
    pub launch_attestation: Option<String>,
    pub switch_on_request: bool,
    pub tokenizer: Arc<Tokenizer>,
    pub prompt_encoder: Arc<PromptEncoder>,
    pub template: Arc<ChatTemplate>,
    pub engine: Arc<StrataEngine>,
    pub vision_cfg: Option<VisionConfig>,
    pub ext_vision: Option<Arc<ExternalVisionEncoder>>,
    pub steering: Arc<LiveSteeringRegistry>,
    pub shared_settings: RwLock<Map<String, Value>>,
    pub shared_settings_path: Option<PathBuf>,
    pub cvec_loaded: AtomicBool,
    pub cvec_enabled: AtomicBool,
    pub client_disconnect_cancels: AtomicU64,
    pub last_activity_unix: AtomicU64,
    metrics: Mutex<MetricsStore>,
}

impl ServiceState {
    pub fn touch_activity(&self) {
        let now = unix_now();
        self.last_activity_unix.store(now, Ordering::Release);
    }

    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::Acquire)
    }

    pub fn begin_drain(&self) -> u64 {
        self.draining.store(true, Ordering::Release);
        self.active_requests.load(Ordering::Acquire)
    }

    pub fn cancel_owned_requests(&self) -> usize {
        let handles: Vec<(CancellationToken, Arc<AtomicBool>)> =
            self.active_cancels.lock().values().cloned().collect();
        let n = handles.len();
        for (tok, flag) in handles {
            flag.store(true, Ordering::Release);
            tok.cancel();
        }
        n
    }

    /// Acquire an inference execution slot respecting `draining`, `max_queue`, and `queue_timeout`.
    pub async fn acquire_inference_slot(
        self: &Arc<Self>,
    ) -> std::result::Result<tokio::sync::OwnedSemaphorePermit, (StatusCode, String)> {
        if self.is_draining() {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                "server_draining: server is shutting down".into(),
            ));
        }
        if let Ok(permit) = Arc::clone(&self.exec_semaphore).try_acquire_owned() {
            if self.is_draining() {
                return Err((
                    StatusCode::SERVICE_UNAVAILABLE,
                    "server_draining: server is shutting down".into(),
                ));
            }
            return Ok(permit);
        }

        if let Some(mq) = self.max_queue {
            let cur_waiting = self.waiting_requests.load(Ordering::Acquire) as usize;
            if cur_waiting >= mq {
                return Err((
                    StatusCode::TOO_MANY_REQUESTS,
                    format!("queue_full: server queue is full (max_queue={mq})"),
                ));
            }
        }

        self.waiting_requests.fetch_add(1, Ordering::AcqRel);
        self.metrics.lock().queued = self.waiting_requests.load(Ordering::Acquire) as usize;
        struct WaitDrop<'a>(&'a ServiceState);
        impl<'a> Drop for WaitDrop<'a> {
            fn drop(&mut self) {
                let prev = self.0.waiting_requests.fetch_sub(1, Ordering::AcqRel);
                self.0.metrics.lock().queued = prev.saturating_sub(1) as usize;
            }
        }
        let _wd = WaitDrop(self);

        let fut = Arc::clone(&self.exec_semaphore).acquire_owned();
        let permit_res = if let Some(qt) = self.queue_timeout {
            match tokio::time::timeout(qt, fut).await {
                Ok(res) => res,
                Err(_) => {
                    return Err((
                        StatusCode::SERVICE_UNAVAILABLE,
                        format!(
                            "queue_timeout: request timed out waiting in queue after {:.1} s",
                            qt.as_secs_f64()
                        ),
                    ))
                }
            }
        } else {
            fut.await
        };

        let permit = permit_res.map_err(|_| {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                "server is shutting down".into(),
            )
        })?;
        if self.is_draining() {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                "server_draining: server is shutting down".into(),
            ));
        }
        Ok(permit)
    }

    pub fn activate_request_guard(
        self: &Arc<Self>,
        permit: tokio::sync::OwnedSemaphorePermit,
        cancel_tok: CancellationToken,
        cancel_flag: Arc<AtomicBool>,
    ) -> ActiveRequestGuard {
        let req_id = self.next_req_id.fetch_add(1, Ordering::AcqRel);
        self.active_requests.fetch_add(1, Ordering::AcqRel);
        self.active_cancels
            .lock()
            .insert(req_id, (cancel_tok, cancel_flag));
        ActiveRequestGuard {
            state: Arc::clone(self),
            req_id,
            _permit: permit,
        }
    }

    /// Ensure the resident engine is started, running optional `before_load` and `min_free_vram_mib` checks when unloaded.
    pub async fn ensure_engine_ready(&self) -> Result<()> {
        if self.engine.is_loaded() {
            return self.engine.ensure_started().await;
        }
        if let Some(ref cmd_parts) = self.before_load {
            if !cmd_parts.is_empty() {
                let status = if cmd_parts.len() == 1 {
                    let shell = if cfg!(windows) { "cmd" } else { "sh" };
                    let flag = if cfg!(windows) { "/C" } else { "-c" };
                    tokio::process::Command::new(shell)
                        .arg(flag)
                        .arg(&cmd_parts[0])
                        .status()
                        .await
                        .context("failed to spawn before_load hook")?
                } else {
                    tokio::process::Command::new(&cmd_parts[0])
                        .args(&cmd_parts[1..])
                        .status()
                        .await
                        .context("failed to spawn before_load hook")?
                };
                if !status.success() {
                    bail!("before_load command exited with {status}");
                }
            }
        }
        if let Some(min_mib) = self.min_free_vram_mib {
            if min_mib > 0 {
                if let Some(free_mib) = probe_free_vram_mib() {
                    if free_mib < min_mib {
                        bail!(
                            "insufficient free VRAM to load model ({free_mib} MiB free, {min_mib} MiB required)"
                        );
                    }
                }
            }
        }
        self.engine.ensure_started().await
    }

    pub fn has_vision(&self) -> bool {
        if let Some(ref vc) = self.vision_cfg {
            if vc.is_embedded_mmproj() || vc.has_external_encoder() {
                return true;
            }
        }
        let snap = self.engine.snapshot();
        snap.info.get("images").and_then(|v| v.as_i64()) == Some(1)
            || snap.info.get("vision").is_some()
    }

    pub fn model_id(&self) -> String {
        self.model_name.read().clone()
    }

    pub fn model_for_request(&self, req: &Value) -> String {
        let cur = self.model_id();
        if let Some(asked) = req.get("model").and_then(|v| v.as_str()) {
            let aliases = self.aliases.read();
            if aliases.iter().any(|a| a == asked) {
                return asked.to_string();
            }
        }
        cur
    }

    pub fn check_model(&self, req: &Value) -> Option<Value> {
        let asked = req.get("model").and_then(|v| v.as_str())?.trim();
        if asked.is_empty() {
            return None;
        }
        let cur = self.model_id();
        let aliases = self.aliases.read().clone();
        if asked.eq_ignore_ascii_case(&cur)
            || aliases.iter().any(|a| a.eq_ignore_ascii_case(asked))
            || cur
                .to_ascii_lowercase()
                .starts_with(&format!("{}-", asked.to_ascii_lowercase()))
        {
            return None;
        }
        let asked_l = asked.to_ascii_lowercase();
        let is_catalog_id = [
            "inkling-2-mini",
            "hy4-flash",
            "qwen3.8-flash-next",
            "qwen3.6-",
            "qwen3.5-",
            "qwen4-",
            "nemochonk",
        ]
        .iter()
        .any(|p| asked_l.starts_with(p));
        if !self.strict_model && !is_catalog_id {
            return None;
        }
        Some(json!({
            "message": format!("The model '{asked}' is not loaded; currently serving '{cur}'"),
            "type": "invalid_request_error",
            "param": "model",
            "code": "model_not_found"
        }))
    }

    pub fn v1_status_json(&self) -> Value {
        let snap = self.engine.snapshot();
        let ctx = self.engine.reported_ctx();
        let model = self.model_id();
        let images = self.has_vision();
        let (total_mib, avail_mib) = host_memory_mib();
        let used_gib = ((total_mib.saturating_sub(avail_mib)) as f64 / 1024.0 * 10.0).round() / 10.0;
        let total_gib = (total_mib as f64 / 1024.0 * 10.0).round() / 10.0;
        let m = self.metrics.lock();
        json!({
            "service": "strata",
            "model": model,
            "loaded": snap.loaded,
            "auto_load": true,
            "structured_output": {
                "formats": ["json_object", "json_schema"],
                "method": "prompt_and_validate",
                "constrained_decoding": false,
                "stream_buffered": true
            },
            "engine": snap.info.get("version").cloned().unwrap_or(Value::Null),
            "started": self.started_unix,
            "uptime_s": self.started_instant.elapsed().as_secs(),
            "cache_max_tokens": ctx,
            "context": {
                "native": ctx,
                "max_positions": ctx
            },
            "concurrency": {
                "serving": self.parallel_slots,
                "requested": self.parallel_slots
            },
            "dialects": ["/v1/chat/completions", "/v1/messages", "/v1/responses"],
            "vision": {
                "enabled": images,
                "available": images,
                "error": Value::Null
            },
            "image_generation": { "enabled": false },
            "activity": {
                "requests": m.requests + self.active_requests.load(Ordering::Acquire),
                "in_flight": (self.active_requests.load(Ordering::Acquire) as usize) + (self.waiting_requests.load(Ordering::Acquire) as usize),
                "last_request_at": m.last_request_unix
            },
            "last_timings": m.last_timings,
            "vram": {
                "elastic": snap.info.get("vram_elastic").and_then(|v| v.as_i64()).unwrap_or(0) != 0
            },
            "machine": {
                "at": unix_now(),
                "gpu": Value::Null,
                "ram": {
                    "used_gib": used_gib,
                    "total_gib": total_gib
                }
            }
        })
    }

    pub fn metrics_json(&self, all_requests: bool) -> Value {
        let snap = self.engine.snapshot();
        let ctx = self.engine.reported_ctx();
        let model = self.model_id();
        let (total_mib, avail_mib) = host_memory_mib();
        let m = self.metrics.lock();
        let active_now = self.active_requests.load(Ordering::Acquire) as usize;
        let is_busy = m.busy || active_now > 0;
        let state_str = if !snap.loaded {
            "unloaded"
        } else if !is_busy {
            "idle"
        } else if m.live_first_token_at.is_none() {
            "reading"
        } else {
            "generating"
        };
        let tok_s = if is_busy {
            if let Some(ft) = m.live_first_token_at {
                let dt = ft.elapsed().as_secs_f64().max(1e-3);
                (m.live_generated as f64) / dt
            } else {
                0.0
            }
        } else if let Some(ref d) = snap.last_done {
            if d.decode_ms > 0.0 {
                (d.generated as f64) / (d.decode_ms / 1000.0)
            } else {
                0.0
            }
        } else {
            0.0
        };
        let req_list: Vec<Value> = if all_requests {
            m.recent_requests.iter().cloned().collect()
        } else {
            m.recent_requests.iter().rev().take(12).rev().cloned().collect()
        };
        let mut eng_obj = Map::new();
        eng_obj.insert("model".into(), json!(model));
        eng_obj.insert("loaded".into(), json!(snap.loaded));
        eng_obj.insert("max_context".into(), json!(ctx));
        eng_obj.insert("parallel_slots".into(), json!(self.parallel_slots));
        for (k, v) in &snap.info {
            eng_obj.insert(k.clone(), v.clone());
        }
        json!({
            "engine": Value::Object(eng_obj),
            "live": {
                "state": state_str,
                "busy": is_busy,
                "running": active_now.max(usize::from(m.busy)),
                "queued": m.queued,
                "waiting": 0,
                "prompt_tokens": m.live_prompt_tokens,
                "generated": m.live_generated,
                "reused": snap.reused,
                "tok_s": (tok_s * 10.0).round() / 10.0,
                "progress": snap.progress.map(|(r, t, ms, ts)| json!({
                    "read": r,
                    "total": t,
                    "ms": ms,
                    "tok_s": ts
                }))
            },
            "totals": {
                "requests": m.requests,
                "prompt_tokens": m.prompt_tokens,
                "output_tokens": m.output_tokens,
                "reused": m.reused_tokens,
                "drafts_offered": m.drafts_offered,
                "drafts_accepted": m.drafts_accepted,
                "prompt_ms": m.prompt_ms_total,
                "decode_ms": m.decode_ms_total,
                "client_disconnect_cancels": self.client_disconnect_cancels.load(Ordering::Acquire)
            },
            "hardware": {
                "ram_total": total_mib * 1024 * 1024,
                "ram_used": total_mib.saturating_sub(avail_mib) * 1024 * 1024
            },
            "requests": req_list
        })
    }

    pub fn render_prometheus(&self, prefix: &str) -> String {
        let model = self
            .model_id()
            .replace('\\', "\\\\")
            .replace('"', "\\\"");
        let lab = format!("model_name=\"{model}\"");
        let ctx = self.engine.reported_ctx();
        let m = self.metrics.lock();
        let running = usize::from(m.busy);
        let used = if m.busy {
            m.live_prompt_tokens + m.live_generated
        } else {
            0
        };
        let kv_perc = if ctx > 0 {
            ((used as f64 / ctx as f64).min(1.0) * 10000.0).round() / 10000.0
        } else {
            0.0
        };

        let mut out = Vec::new();
        let mut push_metric = |name: &str, kind: &str, help: &str, val: f64| {
            out.push(format!(
                "# HELP {name} {help}\n# TYPE {name} {kind}\n{name}{{{lab}}} {val}"
            ));
        };

        push_metric(
            &format!("{prefix}:num_requests_running"),
            "gauge",
            "Requests reading their prompt or generating.",
            running as f64,
        );
        push_metric(
            &format!("{prefix}:num_requests_waiting"),
            "gauge",
            "Requests waiting for their turn.",
            m.queued as f64,
        );
        push_metric(
            &format!("{prefix}:kv_cache_usage_perc"),
            "gauge",
            "The running request's share of the context (1 = full).",
            kv_perc,
        );
        push_metric(
            &format!("{prefix}:prompt_tokens_total"),
            "counter",
            "Prompt tokens of the finished requests.",
            m.prompt_tokens as f64,
        );
        push_metric(
            &format!("{prefix}:generation_tokens_total"),
            "counter",
            "Generated tokens.",
            m.output_tokens as f64,
        );
        push_metric(
            &format!("{prefix}:request_success_total"),
            "counter",
            "Finished requests.",
            m.requests as f64,
        );
        push_metric(
            &format!("{prefix}:prefix_cache_hits_total"),
            "counter",
            "Prompt tokens the prompt cache already held.",
            m.reused_tokens as f64,
        );
        push_metric(
            "strata:client_disconnect_cancels_total",
            "counter",
            "Streaming requests cancelled due to client TCP disconnect.",
            self.client_disconnect_cancels.load(Ordering::Acquire) as f64,
        );

        for (h_name, hist, help) in [
            (
                format!("{prefix}:time_to_first_token_seconds"),
                &m.ttft,
                "Time to the first token.",
            ),
            (
                format!("{prefix}:inter_token_latency_seconds"),
                &m.itl,
                "Time between two tokens.",
            ),
            (
                format!("{prefix}:e2e_request_latency_seconds"),
                &m.e2e,
                "A request from start to end.",
            ),
        ] {
            out.push(format!("# HELP {h_name} {help}\n# TYPE {h_name} histogram"));
            for (b, c) in LATENCY_BUCKETS.iter().zip(hist.counts.iter()) {
                out.push(format!("{h_name}_bucket{{{lab},le=\"{b}\"}} {c}"));
            }
            out.push(format!("{h_name}_bucket{{{lab},le=\"+Inf\"}} {}", hist.n));
            out.push(format!(
                "{h_name}_sum{{{lab}}} {:.6}\n{h_name}_count{{{lab}}} {}",
                hist.sum, hist.n
            ));
        }
        out.join("\n") + "\n"
    }
}

fn parse_api_keys(raw: Option<&str>) -> Vec<String> {
    let Some(s) = raw else {
        return Vec::new();
    };
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") {
        return Vec::new();
    }
    trimmed
        .split(',')
        .map(str::trim)
        .filter(|k| !k.is_empty() && !k.eq_ignore_ascii_case("none"))
        .map(str::to_string)
        .collect()
}

fn probe_free_vram_mib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        if let Ok(entries) = fs::read_dir("/sys/class/drm") {
            let mut best_free: Option<u64> = None;
            for entry in entries.flatten() {
                let fname = entry.file_name();
                let name = fname.to_string_lossy();
                if !name.starts_with("card") || name.contains('-') {
                    continue;
                }
                let dev = entry.path().join("device");
                let tot = fs::read_to_string(dev.join("mem_info_vram_total"))
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok());
                let used = fs::read_to_string(dev.join("mem_info_vram_used"))
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok());
                if let (Some(t), Some(u)) = (tot, used) {
                    if t > 0 {
                        let free_mib = t.saturating_sub(u) / (1024 * 1024);
                        best_free = Some(best_free.map_or(free_mib, |cur| cur.max(free_mib)));
                    }
                }
            }
            if best_free.is_some() {
                return best_free;
            }
        }
    }
    let hw = strata_core::hardware::probe_hardware();
    hw.gpus
        .iter()
        .filter(|g| g.usable)
        .map(|g| (g.vram_gb * 1024.0) as u64)
        .max()
}

fn parse_max_active_decode_cli(raw: &str) -> Result<Value> {
    let s = raw.trim().to_ascii_lowercase();
    if matches!(s.as_str(), "" | "0" | "off" | "none") {
        return Ok(Value::Null);
    }
    if s == "auto" {
        return Ok(json!("auto"));
    }
    if let Ok(n) = s.parse::<u64>() {
        if (1..=1024).contains(&n) {
            return Ok(json!(n));
        }
    }
    bail!("--max-active-decode must be 'auto', 0/off/none, or 1..1024, not '{raw}'")
}

fn parse_decode_quantum_cli(raw: &str) -> Result<usize> {
    let s = raw.trim().to_ascii_lowercase();
    if matches!(s.as_str(), "" | "0" | "off" | "none") {
        return Ok(0);
    }
    if let Ok(n) = s.parse::<usize>() {
        if n == 0 || (8..=4096).contains(&n) {
            return Ok(n);
        }
    }
    bail!("--decode-quantum must be 0/off/none or 8..4096, not '{raw}'")
}

/// Apply CLI overrides onto the parsed run config JSON object (`cfg_overrides` in `server.py`).
fn apply_cli_overrides_to_config(cfg_val: &mut Value, opts: &ServeOptions) -> Result<()> {
    let obj = cfg_val
        .as_object_mut()
        .context("Run config must be a JSON object")?;

    if let Some(par) = opts.parallel {
        if !(1..=1024).contains(&par) {
            bail!("--parallel must be in 1..1024");
        }
        obj.insert("parallel".into(), json!(par));
    }
    if let Some(ref mad) = opts.max_active_decode {
        if mad.is_null() {
            obj.remove("max_active_decode");
        } else {
            obj.insert("max_active_decode".into(), mad.clone());
        }
    }
    if let Some(dq) = opts.decode_quantum {
        obj.insert("decode_quantum".into(), json!(dq));
    }
    if let Some(ref bg) = opts.batch_groups {
        obj.insert("batch_groups".into(), json!(bg));
    }
    if let Some(bt) = opts.batch_telemetry {
        obj.insert("batch_telemetry".into(), json!(bt));
    }
    if opts.offline {
        obj.insert("offline".into(), json!(true));
    }
    if let Some(ref g) = opts.gpu {
        let trimmed = g.trim();
        if !trimmed.is_empty() && trimmed.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(n) = trimmed.parse::<u64>() {
                obj.insert("gpu".into(), json!(n));
            } else {
                obj.insert("gpu".into(), json!(trimmed));
            }
        } else {
            obj.insert("gpu".into(), json!(trimmed));
        }
    }
    if let Some(ref pd) = opts.pin_dir {
        obj.insert("pin_dir".into(), json!(pd.to_string_lossy()));
    }
    if let Some(ref cd) = opts.cache_dir {
        obj.insert("cache_dir".into(), json!(cd.to_string_lossy()));
    }
    if let Some(pm) = opts.pin_cache_mib {
        if pm < 0 {
            bail!("--pin-cache-mib must be 0 or more");
        }
        obj.insert("pin_cache_mib".into(), json!(pm));
    }
    if let Some(ref cdir) = opts.conversation_cache_dir {
        let s = cdir.to_string_lossy();
        if s.trim().is_empty() {
            bail!("--conversation-cache-dir must be a non-empty directory path");
        }
        obj.insert("conversation_cache_dir".into(), json!(s));
    }
    if let Some(ref ddir) = opts.conversation_cache_disk_dir {
        obj.insert(
            "conversation_cache_disk_dir".into(),
            json!(ddir.to_string_lossy()),
        );
    }
    for (flag, val, key) in [
        (
            "--conversation-cache-disk-mib",
            opts.conversation_cache_disk_mib,
            "conversation_cache_disk_mib",
        ),
        (
            "--conversation-cache-disk-queue-mib",
            opts.conversation_cache_disk_queue_mib,
            "conversation_cache_disk_queue_mib",
        ),
        (
            "--conversation-cache-disk-min-tokens",
            opts.conversation_cache_disk_min_tokens,
            "conversation_cache_disk_min_tokens",
        ),
        (
            "--conversation-cache-prefault-mib",
            opts.conversation_cache_prefault_mib,
            "conversation_cache_prefault_mib",
        ),
    ] {
        if let Some(n) = val {
            if n < 0 {
                bail!("{flag} must be 0 or more");
            }
            obj.insert(key.into(), json!(n));
        }
    }
    if let Some(sp_mib) = opts.shared_prefix_mib {
        if sp_mib < 0 {
            bail!("--shared-prefix-mib must be 0 or more");
        }
        obj.insert("shared_prefix_mib".into(), json!(sp_mib));
    }
    if let Some(ref sp_dir) = opts.shared_prefix_dir {
        let s = sp_dir.to_string_lossy();
        if s.trim().is_empty() {
            bail!("--shared-prefix-dir must be a non-empty directory path");
        }
        obj.insert("shared_prefix_dir".into(), json!(s));
    }
    if let Some(bias) = opts.prefill_cache_bias {
        if !bias.is_finite() || !(0.0..=16.0).contains(&bias) {
            bail!("--prefill-cache-bias must be a finite number in [0, 16]");
        }
        obj.insert("prefill_cache_bias".into(), json!(bias));
    }
    if let Some(bmax) = opts.prefill_cache_bias_max {
        if bmax != 0 && !(32..=1_048_576).contains(&bmax) {
            bail!("--prefill-cache-bias-max must be 0 (unlimited) or in 32..1048576");
        }
        obj.insert("prefill_cache_bias_max".into(), json!(bmax));
    }
    if opts.prefill_prefetch {
        obj.insert("prefill_prefetch".into(), json!(true));
    }
    if let Some(rep) = opts.replicas {
        obj.insert("replicas".into(), json!(rep));
    }
    if let Some(ref ss) = opts.split_serve {
        let pair: Vec<&str> = ss.split(',').map(str::trim).collect();
        if pair.len() != 2 || !pair.iter().all(|x| !x.is_empty() && x.bytes().all(|b| b.is_ascii_digit())) {
            bail!("--split-serve takes two card numbers: PREFILL,DECODE (for example 0,1)");
        }
        let pg: u64 = pair[0].parse()?;
        let dg: u64 = pair[1].parse()?;
        obj.insert(
            "split_serve".into(),
            json!({ "prefill_gpu": pg, "decode_gpu": dg }),
        );
    }

    // Check `--shared-prefix-dir` requires `shared_prefix_mib > 0`
    let has_sp_dir = obj
        .get("shared_prefix_dir")
        .and_then(|v| v.as_str())
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false);
    if has_sp_dir {
        let sp_mib = obj
            .get("shared_prefix_mib")
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        if sp_mib <= 0 {
            bail!("--shared-prefix-dir requires --shared-prefix-mib > 0");
        }
    }

    // Default `<stem>.pins` auto-detection if `*.bin` pin files exist next to config
    if let Some(ref cfg_path) = opts.config_path {
        if obj.get("pin_dir").is_none() && obj.get("cache_dir").is_none() {
            if let Some(stem) = cfg_path.file_stem() {
                let default_pins =
                    cfg_path.with_file_name(format!("{}.pins", stem.to_string_lossy()));
                if default_pins.is_dir() {
                    let has_bins = fs::read_dir(&default_pins)
                        .ok()
                        .map(|rd| {
                            rd.flatten().any(|e| {
                                e.path().extension().and_then(|x| x.to_str()) == Some("bin")
                            })
                        })
                        .unwrap_or(false);
                    if has_bins {
                        obj.insert(
                            "_existing_pin_dir".into(),
                            json!(default_pins.to_string_lossy()),
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

/// Build an `Arc<ServiceState>` from `ServeOptions`.
pub async fn build_service_state(opts: &ServeOptions) -> Result<Arc<ServiceState>> {
    if let Some(st) = opts.shutdown_timeout_s {
        if !st.is_finite() || !(0.0..=300.0).contains(&st) {
            bail!("--shutdown-timeout must be in 0..300 seconds");
        }
    }

    let is_mock_engine = match opts.engine_kind.as_deref() {
        Some("mock") => true,
        Some("strata") => false,
        Some(other) => bail!("--engine must be 'mock' or 'strata', not '{other}'"),
        None => opts.config_path.is_none() && opts.config_json.is_none(),
    };

    let mut raw_cfg_bytes = Vec::new();
    let mut cfg_val: Value = if let Some(ref v) = opts.config_json {
        v.clone()
    } else if let Some(ref p) = opts.config_path {
        raw_cfg_bytes = fs::read(p)
            .with_context(|| format!("Failed to read config file {}", p.display()))?;
        let raw_text = std::str::from_utf8(&raw_cfg_bytes)
            .with_context(|| format!("Config file {} is not valid UTF-8", p.display()))?;
        // Strip UTF-8 BOM (`\u{feff}`) matching `utf-8-sig` in `server.py`.
        let clean_text = raw_text.strip_prefix('\u{feff}').unwrap_or(raw_text);
        serde_json::from_str(clean_text)
            .with_context(|| format!("Invalid JSON in config file {}", p.display()))?
    } else if is_mock_engine {
        json!({ "model_name": "mock" })
    } else {
        bail!("ServeOptions requires either --config <path> or config_json (or --engine mock)");
    };

    apply_cli_overrides_to_config(&mut cfg_val, opts)?;
    let cfg_obj = cfg_val
        .as_object()
        .context("Run config must be a JSON object")?;

    // Queue bounds validation (`--max-queue` & `--queue-timeout`)
    let max_queue: Option<usize> = match opts.max_queue {
        Some(mq) => Some(mq),
        None => match cfg_obj.get("max_queue") {
            Some(v) if !v.is_null() => {
                if v.is_boolean() {
                    bail!("max_queue must be an integer in 0..4096");
                }
                let n = v
                    .as_i64()
                    .context("max_queue must be an integer in 0..4096")?;
                if !(0..=4096).contains(&n) {
                    bail!("max_queue must be in 0..4096");
                }
                Some(n as usize)
            }
            _ => None,
        },
    };
    if let Some(mq) = max_queue {
        if mq > 4096 {
            bail!("--max-queue / max_queue must be in 0..4096");
        }
    }
    let queue_timeout_s: Option<f64> = opts.queue_timeout_s.or_else(|| {
        cfg_obj
            .get("queue_timeout")
            .filter(|v| !v.is_boolean())
            .and_then(|v| v.as_f64())
    });
    if let Some(qt) = queue_timeout_s {
        if !qt.is_finite() || !(0.1..=600.0).contains(&qt) {
            bail!("--queue-timeout / queue_timeout must be finite seconds in 0.1..600");
        }
        if max_queue.is_none() {
            bail!("--queue-timeout requires --max-queue / max_queue to bound pending calls");
        }
    }

    let model_name = cfg_obj
        .get("model_name")
        .or_else(|| cfg_obj.get("model"))
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .or_else(|| {
            opts.config_path
                .as_ref()
                .and_then(|p| p.file_stem())
                .map(|s| {
                    let st = s.to_string_lossy();
                    st.strip_prefix("strata-").unwrap_or(&st).to_string()
                })
        })
        .unwrap_or_else(|| {
            if is_mock_engine {
                "mock".to_string()
            } else {
                "strata".to_string()
            }
        });

    let aliases: Vec<String> = match cfg_obj.get("aliases") {
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .filter(|a| a != &model_name)
            .collect(),
        Some(Value::String(s)) => s
            .split(',')
            .map(str::trim)
            .filter(|a| !a.is_empty() && *a != model_name)
            .map(str::to_string)
            .collect(),
        _ => Vec::new(),
    };

    let arch = cfg_obj
        .get("arch")
        .or_else(|| cfg_obj.get("architecture"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let family = cfg_obj
        .get("family")
        .and_then(|v| v.as_str())
        .unwrap_or(if !arch.is_empty() { &arch } else { &model_name })
        .to_string();

    let (tokenizer, tpl_path) = load_tokenizer_from_config(
        cfg_obj,
        opts.config_path.as_deref(),
        opts.tokenizer_dir.as_deref(),
    )?;
    let template = ChatTemplate::from_file_or_fallback(
        tpl_path.as_deref(),
        tokenizer.chat_template.as_deref(),
        &arch,
        &family,
        &model_name,
    );

    let eng_cfg = if is_mock_engine {
        let raw_scripts = if opts.mock_scripts.is_empty() {
            vec!["Thinking about it.</think>\n\nHello from the mock engine.".to_string()]
        } else {
            opts.mock_scripts.clone()
        };
        let encoded: Vec<Vec<i32>> = raw_scripts
            .iter()
            .map(|s| tokenizer.encode(s, true, &[]))
            .collect();
        EngineConfig::new_mock(
            encoded,
            opts.mock_script_cycle,
            Duration::from_secs_f64(opts.mock_script_delay_s.max(0.0)),
        )
    } else {
        EngineConfig::from_run_config(&cfg_val)?
    };

    // API key resolution (supports comma-separated keys, `STRATA_API_KEY`, `"none"`, and `--no-api-key`)
    let api_keys: Vec<String> = if opts.no_api_key {
        Vec::new()
    } else {
        let raw_key = opts
            .api_key
            .clone()
            .or_else(|| std::env::var("STRATA_API_KEY").ok().filter(|s| !s.trim().is_empty()))
            .or_else(|| {
                cfg_obj
                    .get("api_key")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
            })
            .or_else(|| {
                cfg_obj
                    .get("api_key_env")
                    .and_then(|v| v.as_str())
                    .and_then(|env_name| std::env::var(env_name).ok())
            });
        parse_api_keys(raw_key.as_deref())
    };
    let api_key = api_keys.first().cloned();

    let raw_tel_key = std::env::var("STRATA_TELEMETRY_KEY")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            cfg_obj
                .get("telemetry_read_key")
                .and_then(|v| v.as_str())
                .map(str::to_string)
        });
    let telemetry_keys = parse_api_keys(raw_tel_key.as_deref());
    if telemetry_keys.iter().any(|tk| api_keys.contains(tk)) {
        bail!("telemetry_read_key must differ from every inference API key");
    }

    let api_monitor = opts
        .api_monitor
        .or_else(|| cfg_obj.get("api_monitor").and_then(|v| v.as_bool()))
        .unwrap_or(false);
    let fit_max_tokens = opts
        .fit_max_tokens
        .or_else(|| cfg_obj.get("fit_max_tokens").and_then(|v| v.as_bool()))
        .unwrap_or(true);
    let strict_model = opts.strict_model
        || cfg_obj
            .get("strict_model")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        || std::env::var("STRATA_STRICT_MODEL").ok().as_deref() == Some("1");
    let offline =
        opts.offline || cfg_obj.get("offline").and_then(|v| v.as_bool()).unwrap_or(false);
    let anthropic_think_unasked = cfg_obj
        .get("anthropic_thinking")
        .and_then(|v| v.as_str())
        != Some("on_request");
    let cfg_preserve_thinking = cfg_obj.get("preserve_thinking").and_then(|v| v.as_bool());
    let default_reasoning_budget = opts
        .reasoning_budget_tokens
        .filter(|&n| n > 0)
        .or_else(|| {
            cfg_obj
                .get("reasoning_budget_tokens")
                .and_then(|v| v.as_u64())
                .filter(|&n| n > 0)
                .map(|n| n as usize)
        });
    let reasoning_loop_recovery = match cfg_obj.get("reasoning_loop_recovery") {
        Some(Value::Bool(true)) => "recover".to_string(),
        Some(Value::Bool(false)) => "off".to_string(),
        Some(Value::String(s)) => s.clone(),
        _ => "wrap".to_string(),
    };
    let thinking_max_codeblocks = opts
        .thinking_max_codeblocks
        .filter(|&n| n > 0)
        .or_else(|| {
            cfg_obj
                .get("thinking_max_codeblocks")
                .and_then(|v| v.as_u64())
                .filter(|&n| n > 0)
                .map(|n| n as usize)
        });
    let script_filter = opts
        .script_filter
        .clone()
        .or_else(|| {
            cfg_obj
                .get("script_filter")
                .and_then(|v| v.as_str())
                .map(str::to_string)
        })
        .unwrap_or_else(|| "off".to_string());
    if !matches!(script_filter.as_str(), "off" | "auto" | "ban-cjk") {
        bail!("script_filter must be 'off', 'auto', or 'ban-cjk', not '{script_filter}'");
    }

    let parallel_slots = opts
        .parallel
        .or_else(|| {
            cfg_obj
                .get("parallel")
                .and_then(|v| v.as_u64())
                .map(|n| n as usize)
        })
        .unwrap_or(eng_cfg.parallel_slots)
        .max(1);

    let min_free_vram_mib = opts.min_free_vram_mib.or_else(|| {
        cfg_obj
            .get("min_free_vram_mib")
            .and_then(|v| v.as_u64())
    });
    let before_load: Option<Vec<String>> = if let Some(ref cmd) = opts.before_load {
        Some(vec![cmd.clone()])
    } else {
        match cfg_obj.get("before_load") {
            Some(Value::String(s)) if !s.trim().is_empty() => Some(vec![s.clone()]),
            Some(Value::Array(arr)) => {
                let v: Vec<String> = arr
                    .iter()
                    .filter_map(|x| x.as_str().map(str::to_string))
                    .collect();
                (!v.is_empty()).then_some(v)
            }
            _ => None,
        }
    };

    let mcp_info = if let Some(ref mp) = opts.mcp_config {
        let raw = fs::read_to_string(mp)
            .with_context(|| format!("Failed to read --mcp-config {}", mp.display()))?;
        let parsed: Value = serde_json::from_str(&raw)
            .with_context(|| format!("Invalid JSON in --mcp-config {}", mp.display()))?;
        let servers = parsed
            .get("mcpServers")
            .or_else(|| parsed.get("mcp_servers"))
            .and_then(|v| v.as_object())
            .map(|o| o.keys().cloned().collect::<Vec<_>>())
            .unwrap_or_default();
        json!({ "enabled": !servers.is_empty(), "servers": servers, "tools": [] })
    } else {
        let servers = cfg_obj
            .get("mcp_servers")
            .or_else(|| cfg_obj.get("mcpServers"))
            .and_then(|v| v.as_object())
            .map(|o| o.keys().cloned().collect::<Vec<_>>())
            .unwrap_or_default();
        json!({ "enabled": !servers.is_empty(), "servers": servers, "tools": [] })
    };

    if offline && (before_load.is_some() || mcp_info["enabled"] == Value::Bool(true)) {
        bail!("--offline requires MCP servers and before_load commands to be disabled");
    }

    let slot_save_path = opts
        .slot_save_path
        .clone()
        .or_else(|| {
            cfg_obj
                .get("slot_save_path")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .map(|s| {
                    let p = Path::new(s);
                    if p.is_absolute() {
                        p.to_path_buf()
                    } else if let Some(cwd) = cfg_obj.get("cwd").and_then(|v| v.as_str()) {
                        Path::new(cwd).join(p)
                    } else {
                        p.to_path_buf()
                    }
                })
        });
    if let Some(ref sp) = slot_save_path {
        fs::create_dir_all(sp)
            .with_context(|| format!("Failed to create slot_save_path {}", sp.display()))?;
    }

    let cfg_sampling_defaults = cfg_obj
        .get("sampling")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();

    let launch_attestation = if opts.owner_fd.is_some() {
        let key_hex = std::env::var("STRATA_OWNER_ATTEST_KEY")
            .ok()
            .unwrap_or_default();
        std::env::remove_var("STRATA_OWNER_ATTEST_KEY");
        if key_hex.len() == 64 && key_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            use sha2::{Digest, Sha256};
            let mut hasher = Sha256::new();
            hasher.update(key_hex.as_bytes());
            hasher.update(&raw_cfg_bytes);
            Some(hex::encode(hasher.finalize()))
        } else {
            None
        }
    } else {
        None
    };

    let switch_on_request = opts.switch_on_request
        || cfg_obj
            .get("switch_on_request")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

    let vision_cfg = eng_cfg.vision.clone();
    let ext_vision = if let Some(ref vc) = vision_cfg {
        if vc.has_external_encoder() {
            let lib_paths = eng_cfg.lib_dirs.iter().map(PathBuf::from).collect();
            Some(Arc::new(ExternalVisionEncoder::new(vc.clone(), lib_paths)?))
        } else {
            None
        }
    } else {
        None
    };

    let engine = StrataEngine::new(eng_cfg);
    engine.set_turn_ids(tokenizer.turn_ids());

    let shared_settings_path = opts.config_path.as_ref().map(|p| {
        let stem = p.with_extension("");
        PathBuf::from(format!("{}.shared-settings.json", stem.display()))
    });
    let shared_settings: Map<String, Value> = shared_settings_path
        .as_ref()
        .and_then(|p| fs::read_to_string(p).ok())
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default();

    let has_cvec = cfg_obj
        .get("args")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter().any(|a| {
                a.as_str()
                    .map(|s| {
                        s.contains("--cvec")
                            || s == "--control-vector"
                            || s == "--control-vector-scaled"
                    })
                    .unwrap_or(false)
            })
        })
        .unwrap_or(false);

    let lazy = opts.lazy
        || cfg_obj
            .get("lazy_load")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

    let now_u = unix_now();
    let state = Arc::new(ServiceState {
        instance_id: Uuid::new_v4().simple().to_string()[..16].to_string(),
        started_unix: now_u,
        started_instant: Instant::now(),
        config_path: opts.config_path.clone(),
        raw_config: RwLock::new(cfg_val),
        model_name: RwLock::new(model_name),
        aliases: RwLock::new(aliases),
        arch,
        family,
        api_key,
        api_keys,
        telemetry_keys,
        api_monitor,
        strict_model,
        offline,
        fit_max_tokens,
        anthropic_think_unasked,
        cfg_preserve_thinking,
        default_reasoning_budget,
        reasoning_loop_recovery,
        thinking_max_codeblocks,
        script_filter,
        parallel_slots,
        max_queue,
        queue_timeout: queue_timeout_s.map(Duration::from_secs_f64),
        exec_semaphore: Arc::new(tokio::sync::Semaphore::new(parallel_slots)),
        waiting_requests: AtomicU64::new(0),
        active_requests: AtomicU64::new(0),
        next_req_id: AtomicU64::new(1),
        active_cancels: Mutex::new(HashMap::new()),
        draining: AtomicBool::new(false),
        min_free_vram_mib,
        before_load,
        slot_save_path,
        mcp_info,
        cfg_sampling_defaults,
        launch_attestation,
        switch_on_request,
        tokenizer: Arc::new(tokenizer),
        prompt_encoder: Arc::new(PromptEncoder::new(16)),
        template: Arc::new(template),
        engine,
        vision_cfg,
        ext_vision,
        steering: LiveSteeringRegistry::new(),
        shared_settings: RwLock::new(shared_settings),
        shared_settings_path,
        cvec_loaded: AtomicBool::new(has_cvec),
        cvec_enabled: AtomicBool::new(has_cvec),
        client_disconnect_cancels: AtomicU64::new(0),
        last_activity_unix: AtomicU64::new(now_u),
        metrics: Mutex::new(MetricsStore::default()),
    });

    if !lazy {
        state.ensure_engine_ready().await?;
    }

    Ok(state)
}

fn load_tokenizer_from_config(
    cfg_obj: &Map<String, Value>,
    config_path: Option<&Path>,
    cli_tokenizer_dir: Option<&Path>,
) -> Result<(Tokenizer, Option<PathBuf>)> {
    let resolve_rel = |raw: &str| -> PathBuf {
        let p = Path::new(raw);
        if p.is_absolute() {
            p.to_path_buf()
        } else if let Some(base) = config_path.and_then(Path::parent) {
            base.join(p)
        } else {
            p.to_path_buf()
        }
    };

    if let Some(tok_str) = cfg_obj.get("tokenizer").and_then(|v| v.as_str()) {
        if !tok_str.is_empty() {
            let tp = resolve_rel(tok_str);
            if tp.is_dir() {
                let jinja = tp.join("chat_template.jinja");
                let tk = Tokenizer::from_dir(&tp)?;
                return Ok((tk, jinja.is_file().then_some(jinja)));
            } else if tp.is_file() {
                let tk = Tokenizer::from_gguf(&tp)?;
                return Ok((tk, None));
            }
        }
    }

    if let Some(cli_tp) = cli_tokenizer_dir {
        if cli_tp.is_dir() && cli_tp.join("vocab.json").is_file() {
            let jinja = cli_tp.join("chat_template.jinja");
            let tk = Tokenizer::from_dir(cli_tp)?;
            return Ok((tk, jinja.is_file().then_some(jinja)));
        } else if cli_tp.is_file() {
            let tk = Tokenizer::from_gguf(cli_tp)?;
            return Ok((tk, None));
        }
    }

    // Check `--model` or `--native` GGUF in `args`
    if let Some(args) = cfg_obj.get("args").and_then(|v| v.as_array()) {
        let strs: Vec<&str> = args.iter().filter_map(|v| v.as_str()).collect();
        for win in strs.windows(2) {
            if matches!(win[0], "--model" | "--native") {
                let mp = resolve_rel(win[1]);
                if mp.is_file() {
                    if let Ok(tk) = Tokenizer::from_gguf(&mp) {
                        return Ok((tk, None));
                    }
                }
            }
        }
    }

    // Fallback byte-level BPE tokenizer (allows mock `--serve` engine scripts & tests without multi-GB GGUF)
    Ok((build_fallback_byte_tokenizer(), None))
}

/// Construct a self-contained 256-byte + standard ChatML/Tekken/Muse/Gemma special-token BPE tokenizer.
pub fn build_fallback_byte_tokenizer() -> Tokenizer {
    let (b2u, _) = bytes_to_unicode_tables();
    let mut tokens: Vec<String> = (0..256).map(|b| b2u[b].to_string()).collect();
    let mut types = vec![1i32; 256];
    for special in [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<s>",
        "</s>",
        "[INST]",
        "[/INST]",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[AVAILABLE_TOOLS]",
        "[/AVAILABLE_TOOLS]",
        "[MODEL_SETTINGS]",
        "[/MODEL_SETTINGS]",
        "[THINK]",
        "[/THINK]",
        "[TOOL_CALLS]",
        "[ARGS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
        "[IMG]",
        "[IMG_BREAK]",
        "[IMG_END]",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
        "<|begin_of_text|>",
        "<|start|>",
        "<|message|>",
        "<|eot|>",
        "<|eom|>",
        "<|thought|>",
        "<|end_of_thought|>",
        "<|tool_call|>",
        "<|tool_call_end|>",
        "<bos>",
        "<|turn>",
        "<turn|>",
        "<|channel>thought",
        "<channel|>",
    ] {
        tokens.push(special.to_string());
        types.push(3);
    }
    let mut special_ids = HashMap::new();
    if let Some(pos) = tokens.iter().position(|t| t == "<|im_end|>") {
        special_ids.insert("tokenizer.ggml.eos_token_id".into(), pos as i32);
    }
    Tokenizer::new(tokens, vec![], Some(types), "qwen35", special_ids, None)
        .expect("fallback byte tokenizer is always valid")
}

/// Build the full `axum::Router` wired to `state`.
pub fn build_router(state: Arc<ServiceState>) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(tower_http::cors::Any)
        .allow_methods([Method::GET, Method::POST, Method::DELETE, Method::OPTIONS])
        .allow_headers(tower_http::cors::Any);

    Router::new()
        .route("/", get(handle_root_page))
        .route("/api-monitor", get(handle_api_monitor_page))
        .route("/api/requests", get(handle_api_requests))
        .route("/api/expert-heat", get(handle_api_expert_heat))
        .route("/mcp", get(handle_mcp_get))
        .route("/health", get(handle_health))
        .route("/api/health", get(handle_health))
        .route("/status", get(handle_status))
        .route("/v1/status", get(handle_v1_status))
        .route("/metrics", get(handle_metrics))
        .route("/metrics/prometheus", get(handle_metrics_prometheus))
        .route("/v1/telemetry", get(handle_v1_telemetry))
        .route("/v1/trace", get(handle_v1_trace))
        .route("/slots", get(handle_slots))
        .route("/slots/{id}", post(handle_slot_post))
        .route("/props", get(handle_props))
        .route("/config", get(handle_config_get).post(handle_config_post))
        .route(
            "/settings",
            get(handle_settings_get).post(handle_settings_post),
        )
        .route("/api/cvec", post(handle_cvec_post))
        .route("/load", post(handle_load))
        .route("/unload", post(handle_unload))
        .route("/v1/load", post(handle_v1_load))
        .route("/v1/unload", post(handle_v1_unload))
        .route("/api/models", get(handle_api_models))
        .route("/api/models/current", get(handle_api_models_current))
        .route("/api/models/load", post(handle_v1_load))
        .route("/api/models/unload", post(handle_v1_unload))
        .route("/v1/vram", post(handle_v1_vram))
        .route("/v1/models", get(handle_v1_models))
        .route("/models", get(handle_v1_models))
        .route("/v1/models/{id}", get(handle_v1_model_by_id))
        .route("/models/{id}", get(handle_v1_model_by_id))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/chat/completions", post(handle_chat_completions))
        .route("/v1/completions", post(handle_completions))
        .route("/completions", post(handle_completions))
        .route("/v1/messages", post(handle_anthropic_messages))
        .route("/v1/v1/messages", post(handle_anthropic_messages))
        .route(
            "/v1/messages/count_tokens",
            post(handle_anthropic_count_tokens),
        )
        .route(
            "/v1/v1/messages/count_tokens",
            post(handle_anthropic_count_tokens),
        )
        .route("/v1/responses", post(handle_responses))
        .route(
            "/v1/responses/{id}",
            get(handle_responses_unsupported)
                .post(handle_responses_unsupported)
                .delete(handle_responses_unsupported),
        )
        .route("/v1/gamma/steer", post(handle_gamma_steer))
        .route("/tokenize", post(handle_tokenize))
        .route("/detokenize", post(handle_detokenize))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            auth_middleware,
        ))
        .layer(cors)
        .with_state(state)
}

/// Start the `axum` inference server and run until shutdown signal (`SIGINT`/`SIGTERM`/`SIGHUP`),
/// `--owner-fd` EOF, or `--die-with-pid` exit, draining active inference requests up to `--shutdown-timeout`.
pub async fn run_server(opts: ServeOptions) -> Result<()> {
    let state = build_service_state(&opts).await?;
    let bind_host = if opts.host_explicit {
        opts.host.clone()
    } else {
        state
            .raw_config
            .read()
            .get("host")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(&opts.host)
            .to_string()
    };
    let addr_str = format!("{bind_host}:{}", opts.port);
    let listener = TcpListener::bind(&addr_str)
        .await
        .with_context(|| format!("Failed to bind {addr_str}"))?;
    let local_addr: SocketAddr = listener.local_addr()?;
    let bound_port = local_addr.port();

    let here = match bind_host.as_str() {
        "::" => "[::1]".to_string(),
        "0.0.0.0" | "" => "127.0.0.1".to_string(),
        h if h.contains(':') && !h.starts_with('[') => format!("[{h}]"),
        h => h.to_string(),
    };
    println!(
        "ready: http://{here}:{bound_port}/v1  (OpenAI: /v1/chat/completions, Anthropic: /v1/messages, context {} tokens{}{})",
        state.engine.reported_ctx(),
        if state.has_vision() { ", images on" } else { "" },
        if !state.api_keys.is_empty() { ", API key required" } else { "" }
    );

    if opts.open_browser
        && state.raw_config.read().get("open_browser") != Some(&Value::Bool(false))
    {
        let url = format!("http://{here}:{bound_port}/");
        std::thread::spawn(move || {
            #[cfg(target_os = "linux")]
            let _ = std::process::Command::new("xdg-open").arg(&url).status();
            #[cfg(target_os = "macos")]
            let _ = std::process::Command::new("open").arg(&url).status();
            #[cfg(target_os = "windows")]
            let _ = std::process::Command::new("cmd")
                .args(["/C", "start", "", &url])
                .status();
        });
    }

    if let Some(ref rf) = opts.ready_file {
        let model_state = if state.engine.is_loaded() {
            "ready"
        } else {
            "unloaded"
        };
        let payload = serde_json::to_vec_pretty(&json!({
            "schema_version": 1,
            "instance_id": state.instance_id,
            "pid": std::process::id(),
            "api_url": format!("http://{here}:{bound_port}"),
            "bound_host": bind_host,
            "bound_port": bound_port,
            "host": bind_host,
            "port": bound_port,
            "model_id": state.model_id(),
            "model": state.model_id(),
            "model_state": model_state,
            "api_state": "ready",
            "service": "strata",
            "created_at": unix_now(),
        }))?;
        atomic_write_private(rf, &payload)?;
    }

    let stop_requested = CancellationToken::new();
    let axum_stop = CancellationToken::new();

    // Optional `--die-with-pid` parent process lifeline watchdog
    if let Some(parent_pid) = opts.die_with_pid {
        let tok = stop_requested.clone();
        #[cfg(windows)]
        let initial_token = strata_core::process::win::proc_start_token(parent_pid);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_millis(500)).await;
                #[cfg(windows)]
                let alive = match initial_token.as_deref() {
                    Some(exp) => {
                        strata_core::process::win::proc_start_token(parent_pid).as_deref()
                            == Some(exp)
                    }
                    None => pid_is_alive(parent_pid),
                };
                #[cfg(not(windows))]
                let alive = pid_is_alive(parent_pid);
                if !alive {
                    tok.cancel();
                    break;
                }
            }
        });
    }

    // Optional `--owner-fd` lifeline pipe EOF watchdog
    #[cfg(unix)]
    if let Some(fd) = opts.owner_fd {
        if fd >= 0 {
            let tok = stop_requested.clone();
            std::thread::spawn(move || {
                let mut buf = [0u8; 16];
                loop {
                    let n = unsafe {
                        libc::read(fd, buf.as_mut_ptr() as *mut libc::c_void, buf.len())
                    };
                    if n == 0 {
                        tok.cancel();
                        break;
                    }
                    if n < 0 {
                        let err = std::io::Error::last_os_error().raw_os_error();
                        if err == Some(libc::EINTR) {
                            continue;
                        }
                        tok.cancel();
                        break;
                    }
                }
            });
        }
    }

    // Optional `--idle-unload` background loop
    let idle_s = opts.idle_unload_s.or_else(|| {
        state
            .raw_config
            .read()
            .get("idle_unload_s")
            .and_then(|v| v.as_f64())
    });
    if let Some(sec) = idle_s.filter(|&s| s > 0.0) {
        let st = Arc::clone(&state);
        let tok = stop_requested.clone();
        tokio::spawn(async move {
            let max_idle = sec.ceil() as u64;
            loop {
                tokio::select! {
                    _ = tok.cancelled() => break,
                    _ = tokio::time::sleep(Duration::from_secs(5)) => {
                        if st.active_requests.load(Ordering::Acquire) == 0 && st.engine.is_loaded() {
                            let elapsed = unix_now().saturating_sub(st.last_activity_unix.load(Ordering::Acquire));
                            if elapsed >= max_idle {
                                st.engine.unload().await;
                                if let Some(ref ev) = st.ext_vision {
                                    ev.unload();
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    // Install `SIGINT` (`Ctrl+C`), `SIGTERM`, and `SIGHUP` listeners so `runtime_stop` (`SIGTERM`)
    // always drains active calls within `--shutdown-timeout` and cleanly sends `STOP\nQUIT\n` to the engine!
    {
        let tok = stop_requested.clone();
        tokio::spawn(async move {
            #[cfg(unix)]
            {
                use tokio::signal::unix::{signal, SignalKind};
                let mut sigterm = signal(SignalKind::terminate()).ok();
                let mut sighup = signal(SignalKind::hangup()).ok();
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = async {
                        match sigterm.as_mut() {
                            Some(s) => { let _ = s.recv().await; }
                            None => std::future::pending::<()>().await,
                        }
                    } => {}
                    _ = async {
                        match sighup.as_mut() {
                            Some(s) => { let _ = s.recv().await; }
                            None => std::future::pending::<()>().await,
                        }
                    } => {}
                }
            }
            #[cfg(not(unix))]
            {
                let _ = tokio::signal::ctrl_c().await;
            }
            tok.cancel();
        });
    }

    // Coordinate bounded `--shutdown-timeout` draining before closing `axum` & unloading the engine.
    {
        let st = Arc::clone(&state);
        let stop_rx = stop_requested.clone();
        let ax_stop = axum_stop.clone();
        let drain_s = opts.shutdown_timeout_s;
        tokio::spawn(async move {
            stop_rx.cancelled().await;
            let pending = st.begin_drain();
            if let Some(sec) = drain_s.filter(|&s| s > 0.0) {
                if pending > 0 {
                    println!(
                        "[strata] draining {pending} inference call(s) for up to {sec} s ..."
                    );
                    let deadline = Instant::now() + Duration::from_secs_f64(sec);
                    while st.active_requests.load(Ordering::Acquire) > 0
                        && Instant::now() < deadline
                    {
                        tokio::time::sleep(Duration::from_millis(50)).await;
                    }
                }
            }
            if st.active_requests.load(Ordering::Acquire) > 0 {
                let cancelled = st.cancel_owned_requests();
                if cancelled > 0 {
                    println!(
                        "[strata] drain deadline expired; cancelling {cancelled} owned request(s) ..."
                    );
                    let force_deadline = Instant::now() + Duration::from_secs(3);
                    while st.active_requests.load(Ordering::Acquire) > 0
                        && Instant::now() < force_deadline
                    {
                        tokio::time::sleep(Duration::from_millis(50)).await;
                    }
                }
            }
            ax_stop.cancel();
        });
    }

    let router = build_router(Arc::clone(&state));
    let shut_wait = axum_stop.clone();
    let shut_force = axum_stop.clone();
    let server = axum::serve(listener, router).with_graceful_shutdown(async move {
        shut_wait.cancelled().await;
    });
    tokio::select! {
        res = server => { res?; }
        _ = async move {
            shut_force.cancelled().await;
            tokio::time::sleep(Duration::from_secs(3)).await;
        } => {}
    }

    state.engine.unload().await;
    if let Some(ref ev) = state.ext_vision {
        ev.unload();
    }
    if let Some(ref rf) = opts.ready_file {
        let _ = fs::remove_file(rf);
    }
    Ok(())
}

/// Normalize `--flag=value` tokens into `["--flag", "value"]` so every CLI option accepts both forms.
fn normalize_cli_tokens(raw: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(raw.len() * 2);
    let mut passthrough = false;
    for tok in raw {
        if passthrough {
            out.push(tok.clone());
            continue;
        }
        if tok == "--" {
            passthrough = true;
            out.push(tok.clone());
            continue;
        }
        if tok.starts_with("--") {
            if let Some((flag, val)) = tok.split_once('=') {
                out.push(flag.to_string());
                out.push(val.to_string());
                continue;
            }
        }
        out.push(tok.clone());
    }
    out
}

/// Parse all 42 `serve/server.py` CLI flags into `ServeOptions` (`Ok(None)` when `--help` was printed).
pub fn parse_server_cli_args(raw_args: &[String]) -> Result<Option<ServeOptions>> {
    let args = normalize_cli_tokens(raw_args);
    let mut opts = ServeOptions::default();
    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        let next_val = |idx: &mut usize, flag: &str| -> Result<String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .with_context(|| format!("{flag} requires a value"))
        };
        match arg {
            "-h" | "--help" => {
                println!(
                    "Usage: polystrata server --config <path> [--engine strata|mock] [--host <ip>] [--port <u16>] [--shutdown-timeout <sec>] [--parallel <N>] [--batch-groups <auto|N>] [--max-queue <N>] [--queue-timeout <sec>] [--batch-telemetry|--no-batch-telemetry] [--max-active-decode <auto|0|N>] [--decode-quantum <0|8..4096>] [--gpu <ids>] [--api-key <key>] [--no-api-key] [--lazy] [--die-with-pid <pid>] [--owner-fd <fd>] [--ready-file <path>] [--offline] [--strict-model] [--fit-max-tokens|--no-fit-max-tokens] [--idle-unload <sec>] [--min-free-vram-mib <MiB>] [--before-load <cmd>] [--slot-save-path <dir>] [--pin-dir <dir>] [--cache-dir <dir>] [--pin-cache-mib <MiB>] [--conversation-cache-dir <dir>] [--conversation-cache-disk-dir <dir>] [--conversation-cache-disk-mib <MiB>] [--conversation-cache-disk-queue-mib <MiB>] [--conversation-cache-disk-min-tokens <N>] [--conversation-cache-prefault-mib <MiB>] [--script-filter <off|auto|ban-cjk>] [--thinking-max-codeblocks <N>] [--shared-prefix-mib <MiB>] [--shared-prefix-dir <dir>] [--prefill-cache-bias <F>] [--prefill-cache-bias-max <N>] [--prefill-prefetch] [--reasoning-budget-tokens <N>] [--replicas <N>] [--switch-on-request] [--split-serve <PREFILL,DECODE>] [--mcp-config <path>] [--tokenizer <dir>] [--api-monitor|--no-api-monitor] [--open]"
                );
                return Ok(None);
            }
            "--config" | "-c" => opts.config_path = Some(PathBuf::from(next_val(&mut i, arg)?)),
            "--engine" => {
                let kind = next_val(&mut i, arg)?;
                if !matches!(kind.as_str(), "mock" | "strata") {
                    bail!("--engine must be 'mock' or 'strata', not '{kind}'");
                }
                opts.engine_kind = Some(kind);
            }
            "--host" => {
                opts.host = next_val(&mut i, arg)?;
                opts.host_explicit = true;
            }
            "--port" | "-p" => opts.port = next_val(&mut i, arg)?.parse()?,
            "--script" => opts.mock_scripts.push(next_val(&mut i, arg)?),
            "--script-cycle" => opts.mock_script_cycle = true,
            "--script-delay" => opts.mock_script_delay_s = next_val(&mut i, arg)?.parse()?,
            "--ready-file" => opts.ready_file = Some(PathBuf::from(next_val(&mut i, arg)?)),
            "--owner-fd" => opts.owner_fd = Some(next_val(&mut i, arg)?.parse()?),
            "--die-with-pid" => opts.die_with_pid = Some(next_val(&mut i, arg)?.parse()?),
            "--shutdown-timeout" => {
                let st: f64 = next_val(&mut i, arg)?.parse()?;
                if !st.is_finite() || !(0.0..=300.0).contains(&st) {
                    bail!("--shutdown-timeout must be in 0..300 seconds");
                }
                opts.shutdown_timeout_s = Some(st);
            }
            "--parallel" => {
                let p: usize = next_val(&mut i, arg)?.parse()?;
                if !(1..=1024).contains(&p) {
                    bail!("--parallel must be in 1..1024");
                }
                opts.parallel = Some(p);
            }
            "--max-active-decode" => {
                let raw = next_val(&mut i, arg)?;
                opts.max_active_decode = Some(parse_max_active_decode_cli(&raw)?);
            }
            "--decode-quantum" => {
                let raw = next_val(&mut i, arg)?;
                opts.decode_quantum = Some(parse_decode_quantum_cli(&raw)?);
            }
            "--batch-groups" => {
                let bg = next_val(&mut i, arg)?;
                if bg != "auto" {
                    let n: usize = bg
                        .parse()
                        .map_err(|_| anyhow::anyhow!("--batch-groups must be auto or a positive integer"))?;
                    if n < 1 {
                        bail!("--batch-groups must be auto or a positive integer");
                    }
                }
                opts.batch_groups = Some(bg);
            }
            "--max-queue" => {
                let mq: usize = next_val(&mut i, arg)?.parse()?;
                if mq > 4096 {
                    bail!("--max-queue must be in 0..4096");
                }
                opts.max_queue = Some(mq);
            }
            "--queue-timeout" => {
                let qt: f64 = next_val(&mut i, arg)?.parse()?;
                if !qt.is_finite() || !(0.1..=600.0).contains(&qt) {
                    bail!("--queue-timeout must be finite seconds in 0.1..600");
                }
                opts.queue_timeout_s = Some(qt);
            }
            "--batch-telemetry" => opts.batch_telemetry = Some(true),
            "--no-batch-telemetry" => opts.batch_telemetry = Some(false),
            "--offline" => opts.offline = true,
            "--gpu" => opts.gpu = Some(next_val(&mut i, arg)?),
            "--tokenizer" => opts.tokenizer_dir = Some(PathBuf::from(next_val(&mut i, arg)?)),
            "--open" => opts.open_browser = true,
            "--fit-max-tokens" => opts.fit_max_tokens = Some(true),
            "--no-fit-max-tokens" => opts.fit_max_tokens = Some(false),
            "--api-key" => {
                let key = next_val(&mut i, arg)?;
                if key.trim().is_empty() {
                    bail!("an API key was given to --api-key but it is empty");
                }
                opts.api_key = Some(key);
            }
            "--no-api-key" => opts.no_api_key = true,
            "--mcp-config" => opts.mcp_config = Some(PathBuf::from(next_val(&mut i, arg)?)),
            "--lazy" => opts.lazy = true,
            "--api-monitor" => opts.api_monitor = Some(true),
            "--no-api-monitor" => opts.api_monitor = Some(false),
            "--strict-model" => opts.strict_model = true,
            "--idle-unload" => opts.idle_unload_s = Some(next_val(&mut i, arg)?.parse()?),
            "--min-free-vram-mib" => {
                opts.min_free_vram_mib = Some(next_val(&mut i, arg)?.parse()?)
            }
            "--before-load" => opts.before_load = Some(next_val(&mut i, arg)?),
            "--slot-save-path" => {
                opts.slot_save_path = Some(PathBuf::from(next_val(&mut i, arg)?))
            }
            "--pin-dir" => opts.pin_dir = Some(PathBuf::from(next_val(&mut i, arg)?)),
            "--cache-dir" => opts.cache_dir = Some(PathBuf::from(next_val(&mut i, arg)?)),
            "--pin-cache-mib" => {
                let m: i64 = next_val(&mut i, arg)?.parse()?;
                if m < 0 {
                    bail!("--pin-cache-mib must be 0 or more");
                }
                opts.pin_cache_mib = Some(m);
            }
            "--conversation-cache-dir" => {
                let d = next_val(&mut i, arg)?;
                if d.trim().is_empty() {
                    bail!("--conversation-cache-dir must be a non-empty directory path");
                }
                opts.conversation_cache_dir = Some(PathBuf::from(d));
            }
            "--conversation-cache-disk-dir" => {
                opts.conversation_cache_disk_dir = Some(PathBuf::from(next_val(&mut i, arg)?))
            }
            "--conversation-cache-disk-mib" => {
                let m: i64 = next_val(&mut i, arg)?.parse()?;
                if m < 0 {
                    bail!("--conversation-cache-disk-mib must be 0 or more");
                }
                opts.conversation_cache_disk_mib = Some(m);
            }
            "--conversation-cache-disk-queue-mib" => {
                let m: i64 = next_val(&mut i, arg)?.parse()?;
                if m < 0 {
                    bail!("--conversation-cache-disk-queue-mib must be 0 or more");
                }
                opts.conversation_cache_disk_queue_mib = Some(m);
            }
            "--conversation-cache-disk-min-tokens" => {
                let n: i64 = next_val(&mut i, arg)?.parse()?;
                if n < 0 {
                    bail!("--conversation-cache-disk-min-tokens must be 0 or more");
                }
                opts.conversation_cache_disk_min_tokens = Some(n);
            }
            "--conversation-cache-prefault-mib" => {
                let m: i64 = next_val(&mut i, arg)?.parse()?;
                if m < 0 {
                    bail!("--conversation-cache-prefault-mib must be 0 or more");
                }
                opts.conversation_cache_prefault_mib = Some(m);
            }
            "--script-filter" => {
                let sf = next_val(&mut i, arg)?;
                if !matches!(sf.as_str(), "off" | "auto" | "ban-cjk") {
                    bail!("--script-filter must be off, auto, or ban-cjk, not '{sf}'");
                }
                opts.script_filter = Some(sf);
            }
            "--thinking-max-codeblocks" => {
                opts.thinking_max_codeblocks = Some(next_val(&mut i, arg)?.parse()?)
            }
            "--shared-prefix-mib" => {
                let m: i64 = next_val(&mut i, arg)?.parse()?;
                if m < 0 {
                    bail!("--shared-prefix-mib must be 0 or more");
                }
                opts.shared_prefix_mib = Some(m);
            }
            "--shared-prefix-dir" => {
                let d = next_val(&mut i, arg)?;
                if d.trim().is_empty() {
                    bail!("--shared-prefix-dir must be a non-empty directory path");
                }
                opts.shared_prefix_dir = Some(PathBuf::from(d));
            }
            "--prefill-cache-bias" => {
                let f: f64 = next_val(&mut i, arg)?.parse()?;
                if !f.is_finite() || !(0.0..=16.0).contains(&f) {
                    bail!("--prefill-cache-bias must be a finite number in [0, 16]");
                }
                opts.prefill_cache_bias = Some(f);
            }
            "--prefill-cache-bias-max" => {
                let m: i64 = next_val(&mut i, arg)?.parse()?;
                if m != 0 && !(32..=1_048_576).contains(&m) {
                    bail!("--prefill-cache-bias-max must be 0 (unlimited) or in 32..1048576");
                }
                opts.prefill_cache_bias_max = Some(m);
            }
            "--prefill-prefetch" => opts.prefill_prefetch = true,
            "--reasoning-budget-tokens" => {
                opts.reasoning_budget_tokens = Some(next_val(&mut i, arg)?.parse()?)
            }
            "--replicas" => opts.replicas = Some(next_val(&mut i, arg)?.parse()?),
            "--switch-on-request" => opts.switch_on_request = true,
            "--split-serve" => {
                let ss = next_val(&mut i, arg)?;
                let pair: Vec<&str> = ss.split(',').map(str::trim).collect();
                if pair.len() != 2
                    || !pair
                        .iter()
                        .all(|x| !x.is_empty() && x.bytes().all(|b| b.is_ascii_digit()))
                {
                    bail!("--split-serve takes two card numbers: PREFILL,DECODE (for example 0,1)");
                }
                opts.split_serve = Some(ss);
            }
            other => bail!("Unrecognized server argument: {other}"),
        }
        i += 1;
    }
    if opts.queue_timeout_s.is_some() && opts.max_queue.is_none() && opts.config_path.is_none() && opts.config_json.is_none() {
        bail!("--queue-timeout requires --max-queue");
    }
    Ok(Some(opts))
}

/// CLI entrypoint (`strata-serve` / `polystrata serve`) parsing command-line flags and running `run_server`.
pub fn run_server_cli(args: &[String]) -> Result<i32> {
    let Some(opts) = parse_server_cli_args(args)? else {
        return Ok(0);
    };
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let res = rt.block_on(run_server(opts));
    rt.shutdown_timeout(Duration::from_secs(2));
    res?;
    Ok(0)
}

fn pid_is_alive(pid: u32) -> bool {
    #[cfg(unix)]
    {
        if pid == 0 {
            return false;
        }
        let rc = unsafe { libc::kill(pid as i32, 0) };
        if rc == 0 {
            return true;
        }
        std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
    }
    #[cfg(windows)]
    {
        strata_core::process::win::pid_is_alive(pid)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = pid;
        true
    }
}

// ============================================================================
// Authentication Middleware & Error Formatting
// ============================================================================

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn key_in_list(provided: &str, allowed: &[String]) -> bool {
    let mut matched = false;
    for k in allowed {
        if constant_time_eq(provided.as_bytes(), k.as_bytes()) {
            matched = true;
        }
    }
    matched
}

async fn auth_middleware(
    State(state): State<Arc<ServiceState>>,
    req: Request<Body>,
    next: Next,
) -> Response {
    if req.method() == Method::OPTIONS {
        return next.run(req).await;
    }
    let path = req.uri().path();
    if matches!(path, "/" | "/health" | "/api/health") {
        return next.run(req).await;
    }
    if !state.api_keys.is_empty() {
        let headers = req.headers();
        let provided = headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| {
                s.strip_prefix("Bearer ")
                    .or_else(|| s.strip_prefix("bearer "))
            })
            .map(str::trim)
            .or_else(|| {
                headers
                    .get("x-api-key")
                    .and_then(|v| v.to_str().ok())
                    .map(str::trim)
            });

        let is_telemetry_read = req.method() == Method::GET
            && matches!(
                path,
                "/metrics" | "/metrics/prometheus" | "/v1/telemetry" | "/v1/status" | "/status"
            );

        let ok = provided
            .map(|p| {
                key_in_list(p, &state.api_keys)
                    || (is_telemetry_read && key_in_list(p, &state.telemetry_keys))
            })
            .unwrap_or(false);
        if !ok {
            return json_error(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "Invalid or missing API key",
            );
        }
    }
    next.run(req).await
}

fn json_error(status: StatusCode, err_type: &str, message: impl Into<String>) -> Response {
    let raw = message.into();
    let (code_val, clean_msg) = if let Some(rest) = raw.strip_prefix("server_draining: ") {
        (json!("server_draining"), rest.to_string())
    } else if let Some(rest) = raw.strip_prefix("queue_full: ") {
        (json!("queue_full"), rest.to_string())
    } else if let Some(rest) = raw.strip_prefix("queue_timeout: ") {
        (json!("queue_timeout"), rest.to_string())
    } else {
        (json!(status.as_u16()), raw)
    };
    (
        status,
        Json(json!({
            "error": {
                "type": err_type,
                "message": clean_msg,
                "code": code_val
            }
        })),
    )
        .into_response()
}

fn anthropic_error(status: StatusCode, err_type: &str, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": message.into()
            }
        })),
    )
        .into_response()
}

// ============================================================================
// Health, Status, Metrics, Models, Config, Settings, Load/Unload, Tokenize
// ============================================================================

async fn handle_root_page(State(state): State<Arc<ServiceState>>) -> Response {
    let model = state.model_id();
    let ctx = state.engine.reported_ctx();
    let loaded = state.engine.is_loaded();
    let html = format!(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>PolyStrata Server — {model}</title>\
        <style>body{{font-family:system-ui,sans-serif;max-width:720px;margin:2.5rem auto;padding:0 1rem;color:#111827;line-height:1.5}}\
        code{{background:#f3f4f6;padding:.15rem .35rem;border-radius:4px}}</style></head>\
        <body><h1>PolyStrata Inference Server</h1>\
        <p><strong>Model:</strong> <code>{model}</code> ({state_label}, context <code>{ctx}</code> tokens)</p>\
        <ul><li>OpenAI Chat Completions: <code>POST /v1/chat/completions</code></li>\
        <li>Anthropic Messages: <code>POST /v1/messages</code></li>\
        <li>OpenAI Responses: <code>POST /v1/responses</code></li>\
        <li>Health &amp; Metrics: <code>GET /health</code>, <code>GET /v1/status</code>, <code>GET /metrics</code></li></ul></body></html>",
        state_label = if loaded { "loaded" } else { "unloaded" }
    );
    (
        StatusCode::OK,
        [(
            axum::http::header::CONTENT_TYPE,
            HeaderValue::from_static("text/html; charset=utf-8"),
        )],
        html,
    )
        .into_response()
}

async fn handle_api_monitor_page(State(state): State<Arc<ServiceState>>) -> Response {
    if !state.api_monitor {
        return json_error(
            StatusCode::NOT_FOUND,
            "not_found_error",
            "API request monitor is disabled (start with --api-monitor)",
        );
    }
    handle_root_page(State(state)).await
}

async fn handle_api_requests(State(state): State<Arc<ServiceState>>) -> Response {
    if !state.api_monitor {
        return json_error(
            StatusCode::NOT_FOUND,
            "not_found_error",
            "API request monitor is disabled",
        );
    }
    let reqs: Vec<Value> = state
        .metrics
        .lock()
        .recent_requests
        .iter()
        .rev()
        .take(100)
        .cloned()
        .collect();
    Json(json!({ "requests": reqs })).into_response()
}

async fn handle_api_expert_heat() -> impl IntoResponse {
    Json(json!({ "layers": [], "supported": false }))
}

async fn handle_mcp_get(State(state): State<Arc<ServiceState>>) -> impl IntoResponse {
    Json(state.mcp_info.clone())
}

async fn handle_slot_post(
    State(state): State<Arc<ServiceState>>,
    AxumPath(slot_id): AxumPath<usize>,
    Query(query): Query<HashMap<String, String>>,
    Json(body): Json<Value>,
) -> Response {
    let Some(ref save_dir) = state.slot_save_path else {
        return json_error(
            StatusCode::FORBIDDEN,
            "permission_error",
            "slot save/restore is disabled (start with --slot-save-path <dir>)",
        );
    };
    if slot_id != 0 {
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "only slot 0 is supported",
        );
    }
    let action = query.get("action").map(String::as_str).unwrap_or("");
    if !matches!(action, "save" | "restore") {
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "query parameter action=save or action=restore is required",
        );
    }
    let Some(filename) = body.get("filename").and_then(|v| v.as_str()) else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "filename is required",
        );
    };
    let clean = filename.trim();
    if clean.is_empty()
        || clean.starts_with('.')
        || clean.contains("..")
        || clean.contains('/')
        || clean.contains('\\')
    {
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "filename must be a plain file name inside slot_save_path",
        );
    }
    let target = save_dir.join(clean);
    match state.engine.slot_action(action, &target).await {
        Ok(res) => Json(res).into_response(),
        Err(e) => json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            e.to_string(),
        ),
    }
}

async fn handle_responses_unsupported() -> Response {
    json_error(
        StatusCode::NOT_FOUND,
        "not_found_error",
        "responses are stateless on this local server and are not stored by ID",
    )
}

async fn handle_health(State(state): State<Arc<ServiceState>>) -> impl IntoResponse {
    let snap = state.engine.snapshot();
    Json(json!({
        "status": "ok",
        "max_context": state.engine.reported_ctx(),
        "parallel_slots": state.parallel_slots,
        "model": state.model_id(),
        "images": state.has_vision(),
        "api_key": !state.api_keys.is_empty(),
        "image_generation": false,
        "api_monitor": state.api_monitor,
        "cvec": {
            "loaded": state.cvec_loaded.load(Ordering::Acquire),
            "enabled": state.cvec_enabled.load(Ordering::Acquire)
        },
        "loaded": snap.loaded,
        "service": "strata"
    }))
}

async fn handle_status(State(state): State<Arc<ServiceState>>) -> impl IntoResponse {
    let snap = state.engine.snapshot();
    let m = state.metrics.lock();
    let mut out = Map::new();
    out.insert("busy".into(), json!(m.busy));
    out.insert("phase".into(), json!(if m.busy { &m.phase } else { "idle" }));
    out.insert("queued".into(), json!(m.queued));
    out.insert("prompt_tokens".into(), json!(m.live_prompt_tokens));
    out.insert("generated".into(), json!(m.live_generated));
    out.insert("loaded".into(), json!(snap.loaded));
    out.insert("model".into(), json!(state.model_id()));
    out.insert("max_context".into(), json!(state.engine.reported_ctx()));
    if m.busy {
        if let Some(st) = m.live_started_at {
            out.insert(
                "elapsed_s".into(),
                json!((st.elapsed().as_secs_f64() * 10.0).round() / 10.0),
            );
        }
        if let Some(ft) = m.live_first_token_at {
            let dt = ft.elapsed().as_secs_f64().max(1e-3);
            let tps = ((m.live_generated as f64 / dt) * 10.0).round() / 10.0;
            out.insert("tokens_per_s".into(), json!(tps));
            out.insert("tokens_per_s_mean".into(), json!(tps));
        }
    }
    out.insert("bottleneck".into(), json!("idle"));
    Json(Value::Object(out))
}

async fn handle_v1_status(State(state): State<Arc<ServiceState>>) -> impl IntoResponse {
    Json(state.v1_status_json())
}

async fn handle_metrics(
    State(state): State<Arc<ServiceState>>,
    headers: HeaderMap,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    let accept = headers
        .get("accept")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let wants_prom = query
        .get("format")
        .map(|f| f == "prometheus")
        .unwrap_or(false)
        || accept.contains("text/plain")
        || accept.contains("openmetrics");
    if wants_prom {
        let body = state.render_prometheus("vllm");
        return (
            StatusCode::OK,
            [(
                axum::http::header::CONTENT_TYPE,
                HeaderValue::from_static(PROMETHEUS_CONTENT_TYPE),
            )],
            body,
        )
            .into_response();
    }
    let all = query.get("requests").map(|v| v == "all").unwrap_or(false);
    Json(state.metrics_json(all)).into_response()
}

async fn handle_metrics_prometheus(State(state): State<Arc<ServiceState>>) -> Response {
    let body = state.render_prometheus("llamacpp");
    (
        StatusCode::OK,
        [(
            axum::http::header::CONTENT_TYPE,
            HeaderValue::from_static(PROMETHEUS_CONTENT_TYPE),
        )],
        body,
    )
        .into_response()
}

async fn handle_v1_telemetry(State(state): State<Arc<ServiceState>>) -> impl IntoResponse {
    let metrics = state.metrics_json(false);
    let status = state.v1_status_json();
    let m = state.metrics.lock();
    let in_flight_tokens = if m.busy { m.live_generated as u64 } else { 0 };
    let out_counter = m.output_tokens + in_flight_tokens;
    drop(m);
    Json(json!({
        "source": "server-v1",
        "instance": {
            "id": state.instance_id,
            "state": "ready"
        },
        "status": status,
        "metrics": metrics,
        "rates": {
            "output_tokens_server_counter": out_counter
        },
        "work": {
            "slots": [{
                "slot": 0,
                "state": metrics["live"]["state"]
            }],
            "requests": [],
            "requests_omitted": 0,
            "client_disconnect_cancels": state.client_disconnect_cancels.load(Ordering::Acquire)
        },
        "topology": {
            "selected_devices": [],
            "stages": [],
            "resolved": false
        },
        "devices": [],
        "quality": {
            "request_correlation": "reported",
            "placement": "unavailable"
        }
    }))
}

async fn handle_v1_trace() -> impl IntoResponse {
    Json(json!({
        "events": [],
        "dropped": 0
    }))
}

async fn handle_slots(State(state): State<Arc<ServiceState>>) -> impl IntoResponse {
    if !state.engine.is_loaded() {
        return Json(json!([]));
    }
    let m = state.metrics.lock();
    Json(json!([{
        "id": 0,
        "n_ctx": state.engine.reported_ctx(),
        "is_processing": m.busy,
        "n_prompt_tokens": m.live_prompt_tokens
    }]))
}

async fn handle_props(State(state): State<Arc<ServiceState>>) -> impl IntoResponse {
    let ctx = state.engine.reported_ctx();
    let images = state.has_vision();
    Json(json!({
        "default_generation_settings": {
            "n_ctx": ctx,
            "params": DEFAULTS.to_json_map()
        },
        "total_slots": state.parallel_slots,
        "model_alias": state.model_id(),
        "chat_template": state.template.source,
        "chat_template_caps": state.template.capabilities(),
        "modalities": {
            "vision": images,
            "audio": false
        },
        "is_sleeping": !state.engine.is_loaded()
    }))
}

async fn handle_config_get(State(state): State<Arc<ServiceState>>) -> impl IntoResponse {
    let cfg = state.raw_config.read().clone();
    Json(json!({
        "path": state.config_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
        "writable": state.config_path.is_some(),
        "config": cfg
    }))
}

async fn handle_config_post(
    State(state): State<Arc<ServiceState>>,
    Json(patch): Json<Value>,
) -> Response {
    let Some(patch_obj) = patch.as_object() else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "config update must be a JSON object",
        );
    };
    let mut cfg = state.raw_config.write();
    let Some(cfg_obj) = cfg.as_object_mut() else {
        return json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "current config is not an object",
        );
    };
    for (k, v) in patch_obj {
        if matches!(
            k.as_str(),
            "aliases"
                | "fit_max_tokens"
                | "idle_unload_s"
                | "preserve_thinking"
                | "reasoning_budget_tokens"
                | "reasoning_loop_recovery"
                | "attention_mode"
                | "subquad_clsa_group"
                | "strict_model"
        ) {
            if v.is_null() {
                cfg_obj.remove(k);
            } else {
                cfg_obj.insert(k.clone(), v.clone());
            }
        }
    }
    let updated = cfg.clone();
    drop(cfg);

    if let Some(ref path) = state.config_path {
        let bak = PathBuf::from(format!("{}.bak", path.display()));
        if path.is_file() {
            let _ = fs::copy(path, &bak);
        }
        if let Ok(bytes) = serde_json::to_vec_pretty(&updated) {
            if let Err(e) = atomic_write_private(path, &bytes) {
                return json_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "server_error",
                    format!("failed to write config: {e}"),
                );
            }
        }
    }
    Json(json!({"saved": true, "config": updated})).into_response()
}

async fn handle_settings_get(State(state): State<Arc<ServiceState>>) -> impl IntoResponse {
    let shared = state.shared_settings.read().clone();
    Json(json!({
        "shared": !shared.is_empty(),
        "defaults": shared
    }))
}

async fn handle_settings_post(
    State(state): State<Arc<ServiceState>>,
    Json(body): Json<Value>,
) -> Response {
    let Some(obj) = body.as_object() else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "settings body must be a JSON object",
        );
    };
    let mut shared = state.shared_settings.write();
    for (k, v) in obj {
        if v.is_null() {
            shared.remove(k);
        } else {
            shared.insert(k.clone(), v.clone());
        }
    }
    let snap = shared.clone();
    drop(shared);

    if let Some(ref p) = state.shared_settings_path {
        if let Ok(bytes) = serde_json::to_vec_pretty(&snap) {
            let _ = atomic_write_private(p, &bytes);
        }
    }
    Json(json!({
        "shared": !snap.is_empty(),
        "defaults": snap
    }))
    .into_response()
}

async fn handle_cvec_post(
    State(state): State<Arc<ServiceState>>,
    Json(body): Json<Value>,
) -> Response {
    if !state.cvec_loaded.load(Ordering::Acquire) {
        return Json(json!({"loaded": false, "enabled": false, "ignored": true})).into_response();
    }
    let Some(on) = body.get("on").and_then(|v| v.as_bool()) else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "'on' must be true or false",
        );
    };
    state.cvec_enabled.store(on, Ordering::Release);
    Json(json!({"loaded": true, "enabled": on})).into_response()
}

async fn handle_load(State(state): State<Arc<ServiceState>>) -> Response {
    match state.ensure_engine_ready().await {
        Ok(()) => {
            state.touch_activity();
            Json(json!({"status": "loaded"})).into_response()
        }
        Err(e) => json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            e.to_string(),
        ),
    }
}

async fn handle_unload(State(state): State<Arc<ServiceState>>) -> Response {
    if state.active_requests.load(Ordering::Acquire) > 0 || state.metrics.lock().busy {
        return (StatusCode::CONFLICT, Json(json!({"status": "busy"}))).into_response();
    }
    state.engine.unload().await;
    if let Some(ref ev) = state.ext_vision {
        ev.unload();
    }
    Json(json!({"status": "unloaded"})).into_response()
}

async fn handle_v1_load(State(state): State<Arc<ServiceState>>) -> Response {
    if state.active_requests.load(Ordering::Acquire) > 0 || state.metrics.lock().busy {
        return json_error(
            StatusCode::CONFLICT,
            "invalid_request_error",
            "a request is running or queued",
        );
    }
    match state.ensure_engine_ready().await {
        Ok(()) => {
            state.touch_activity();
            let mut st = state.v1_status_json();
            if let Some(o) = st.as_object_mut() {
                o.insert("status".into(), json!("loaded"));
            }
            Json(st).into_response()
        }
        Err(e) => json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            e.to_string(),
        ),
    }
}

async fn handle_v1_unload(State(state): State<Arc<ServiceState>>) -> Response {
    if state.metrics.lock().busy {
        return json_error(
            StatusCode::CONFLICT,
            "invalid_request_error",
            "a request is running or queued",
        );
    }
    state.engine.unload().await;
    if let Some(ref ev) = state.ext_vision {
        ev.unload();
    }
    let mut st = state.v1_status_json();
    if let Some(o) = st.as_object_mut() {
        o.insert("status".into(), json!("unloaded"));
    }
    Json(st).into_response()
}

async fn handle_api_models(State(state): State<Arc<ServiceState>>) -> impl IntoResponse {
    let id = state.model_id();
    let loaded = state.engine.is_loaded();
    Json(json!({
        "current": id,
        "models": [{
            "id": id,
            "current": true,
            "status": if loaded { "loaded" } else { "unloaded" },
            "context": state.engine.reported_ctx(),
            "multimodal": state.has_vision()
        }]
    }))
}

async fn handle_api_models_current(State(state): State<Arc<ServiceState>>) -> impl IntoResponse {
    let id = state.model_id();
    let loaded = state.engine.is_loaded();
    Json(json!({
        "name": id,
        "loaded": loaded,
        "model": {
            "id": id,
            "current": true,
            "status": if loaded { "loaded" } else { "unloaded" }
        }
    }))
}

async fn handle_v1_vram(
    State(state): State<Arc<ServiceState>>,
    Json(req): Json<Value>,
) -> Response {
    let parse_opt_usize = |key: &str| -> Result<Option<usize>, String> {
        let Some(v) = req.get(key) else {
            return Ok(None);
        };
        if v.is_null() {
            return Ok(None);
        }
        if v.is_boolean() {
            return Err(format!("{key} must be a non-negative integer or null"));
        }
        let Some(n) = v.as_i64().filter(|&x| x >= 0) else {
            return Err(format!("{key} must be a non-negative integer or null"));
        };
        Ok(Some(n as usize))
    };
    let reserve = match parse_opt_usize("reserve_mib") {
        Ok(r) => r,
        Err(msg) => return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };
    let device = match parse_opt_usize("device") {
        Ok(d) => d,
        Err(msg) => return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };
    if device.is_some() && reserve.is_none() {
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "device needs an explicit reserve_mib to free",
        );
    }
    match state.engine.vram(reserve, device).await {
        Ok(out) => Json(out).into_response(),
        Err(e) => json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            e.to_string(),
        ),
    }
}

fn v1_models_list(state: &ServiceState) -> Vec<Value> {
    let id = state.model_id();
    let ctx = state.engine.reported_ctx();
    let loaded = state.engine.is_loaded();
    let modalities = if state.has_vision() {
        json!(["text", "image"])
    } else {
        json!(["text"])
    };
    let aliases = state.aliases.read().clone();
    let mut base = json!({
        "id": id,
        "object": "model",
        "owned_by": "polystrata",
        "status": { "value": if loaded { "loaded" } else { "unloaded" } },
        "max_model_len": ctx,
        "context_length": ctx,
        "max_context_length": ctx,
        "meta": { "n_ctx": ctx },
        "architecture": {
            "input_modalities": modalities,
            "output_modalities": ["text"]
        }
    });
    if !aliases.is_empty() {
        base["aliases"] = json!(aliases);
    }
    let mut list = vec![base.clone()];
    for alias in aliases {
        let mut entry = base.clone();
        entry["id"] = json!(alias);
        entry["alias_of"] = json!(id);
        list.push(entry);
    }
    list
}

async fn handle_v1_models(State(state): State<Arc<ServiceState>>) -> impl IntoResponse {
    Json(json!({
        "object": "list",
        "data": v1_models_list(&state)
    }))
}

async fn handle_v1_model_by_id(
    State(state): State<Arc<ServiceState>>,
    AxumPath(asked): AxumPath<String>,
) -> Response {
    let list = v1_models_list(&state);
    if let Some(found) = list
        .into_iter()
        .find(|m| m.get("id").and_then(|v| v.as_str()) == Some(asked.as_str()))
    {
        Json(found).into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(json!({
                "error": {
                    "message": format!("The model '{asked}' does not exist"),
                    "type": "invalid_request_error",
                    "param": "model",
                    "code": "model_not_found"
                }
            })),
        )
            .into_response()
    }
}

async fn handle_gamma_steer(
    State(state): State<Arc<ServiceState>>,
    Json(req): Json<Value>,
) -> Response {
    let Some(id) = req
        .get("id")
        .or_else(|| req.get("gamma_live_id"))
        .and_then(|v| v.as_str())
    else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"delivered": false, "error": "missing id"})),
        )
            .into_response();
    };
    let Some(text) = req
        .get("text")
        .or_else(|| req.get("message"))
        .and_then(|v| v.as_str())
    else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"delivered": false, "error": "missing text"})),
        )
            .into_response();
    };
    let delivered = state
        .steering
        .submit(id, text, Duration::from_secs(8))
        .await;
    if delivered {
        (StatusCode::OK, Json(json!({"delivered": true}))).into_response()
    } else {
        (
            StatusCode::CONFLICT,
            Json(json!({
                "delivered": false,
                "error": "live turn is not active or did not accept follow-up"
            })),
        )
            .into_response()
    }
}

async fn handle_tokenize(
    State(state): State<Arc<ServiceState>>,
    Json(req): Json<Value>,
) -> Response {
    let Some(content) = req.get("content").and_then(|v| v.as_str()) else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "content must be a string",
        );
    };
    let add_special = req
        .get("add_special")
        .or_else(|| req.get("parse_special"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let with_pieces = req
        .get("with_pieces")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let ids = state.tokenizer.encode(content, add_special, &[]);
    if with_pieces {
        let items: Vec<Value> = ids
            .into_iter()
            .map(|id| {
                let bytes = state.tokenizer.token_bytes(id);
                let piece = match std::str::from_utf8(bytes) {
                    Ok(s) => Value::String(s.to_string()),
                    Err(_) => Value::Array(bytes.iter().map(|&b| json!(b)).collect()),
                };
                json!({"id": id, "piece": piece})
            })
            .collect();
        Json(json!({"tokens": items})).into_response()
    } else {
        Json(json!({"tokens": ids})).into_response()
    }
}

async fn handle_detokenize(
    State(state): State<Arc<ServiceState>>,
    Json(req): Json<Value>,
) -> Response {
    let Some(arr) = req.get("tokens").and_then(|v| v.as_array()) else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "tokens must be an array of integers",
        );
    };
    let mut ids = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(id) = item.as_i64() else {
            return json_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "tokens must contain integers",
            );
        };
        ids.push(id as i32);
    }
    let content = state.tokenizer.decode(&ids);
    Json(json!({"content": content})).into_response()
}

// ============================================================================
// Shared Prompt Preparation & Multi-Leg Inference Pipeline
// ============================================================================

struct PreparedInference {
    model: String,
    prompt_ids: Vec<i32>,
    max_new: usize,
    thinking_on: bool,
    allow_tools: bool,
    tool_schemas: Option<HashMap<String, ToolSchema>>,
    reasoning_budget: Option<usize>,
    stop_strings: Vec<String>,
    sampling_defaults: SamplingDefaults,
    sampling_params: SamplingParams,
    pin_tokens: Option<usize>,
    staged_vision: Option<StagedVisionFile>,
    live_id: Option<String>,
    ban_cjk: bool,
    permit: tokio::sync::OwnedSemaphorePermit,
}

enum HighLevelDelta {
    PrefillProgress {
        read: usize,
        total: usize,
        ms: f64,
        tok_s: Option<f64>,
    },
    DecodeProgress {
        completion_tokens: usize,
        decode_ms: f64,
        tok_s: f64,
    },
    Parse(ParseEvent),
    FollowUp(GammaFollowUpEvent),
    Finished {
        finish_reason: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_tokens: usize,
        thought_tokens: usize,
        prompt_ms: f64,
        decode_ms: f64,
    },
    Error(String),
}

/// RAII drop guard embedded inside every streaming SSE `Stream` response.
/// When an HTTP client closes the TCP connection before generation finishes,
/// `axum`/`hyper` drops the response stream immediately, firing `cancel` -> `STOP\n`!
struct SseDropCancelGuard {
    state: Arc<ServiceState>,
    cancel_tok: CancellationToken,
    cancel_flag: Arc<AtomicBool>,
    completed: Arc<AtomicBool>,
}

impl Drop for SseDropCancelGuard {
    fn drop(&mut self) {
        if !self.completed.load(Ordering::Acquire) {
            if !self.cancel_flag.swap(true, Ordering::AcqRel) {
                self.state
                    .client_disconnect_cancels
                    .fetch_add(1, Ordering::AcqRel);
            }
            self.cancel_tok.cancel();
        }
    }
}

/// Stream wrapper tying `SseDropCancelGuard` to the lifetime of the HTTP response body stream.
struct GuardedSseStream<S> {
    inner: S,
    _guard: SseDropCancelGuard,
}

impl<S: Stream<Item = Result<Bytes, Infallible>> + Unpin> Stream for GuardedSseStream<S> {
    type Item = Result<Bytes, Infallible>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        std::pin::Pin::new(&mut self.inner).poll_next(cx)
    }
}

fn build_sse_response<S>(stream: S, guard: SseDropCancelGuard) -> Response
where
    S: Stream<Item = Result<Bytes, Infallible>> + Send + Unpin + 'static,
{
    let guarded = GuardedSseStream {
        inner: stream,
        _guard: guard,
    };
    let body = Body::from_stream(guarded);
    Response::builder()
        .status(StatusCode::OK)
        .header(
            axum::http::header::CONTENT_TYPE,
            "text/event-stream; charset=utf-8",
        )
        .header(axum::http::header::CACHE_CONTROL, "no-cache")
        .header(axum::http::header::CONNECTION, "keep-alive")
        .header("X-Accel-Buffering", "no")
        .body(body)
        .unwrap()
}

fn extract_stop_strings(req: &Value) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for key in ["stop", "stop_sequences"] {
        let Some(val) = req.get(key) else { continue };
        if val.is_null() {
            continue;
        }
        if let Some(s) = val.as_str() {
            if !s.is_empty() {
                out.push(s.to_string());
            }
        } else if let Some(arr) = val.as_array() {
            for item in arr {
                let Some(s) = item.as_str() else {
                    bail!("{key} entries must be strings");
                };
                if !s.is_empty() {
                    out.push(s.to_string());
                }
            }
        } else {
            bail!("{key} must be a string or array of strings");
        }
    }
    Ok(out)
}

fn extract_max_new_tokens(state: &ServiceState, req: &Value, default_fallback: usize) -> Result<usize> {
    for key in ["max_completion_tokens", "max_tokens", "max_output_tokens"] {
        if let Some(v) = req.get(key) {
            if v.is_null() {
                continue;
            }
            if v.is_boolean() {
                bail!("{key} must be a positive integer");
            }
            let Some(iv) = v.as_i64() else {
                bail!("{key} must be an integer");
            };
            if iv < 1 {
                bail!("{key} must be >= 1");
            }
            return Ok(iv as usize);
        }
    }
    if let Some(shared_max) = state
        .shared_settings
        .read()
        .get("max_tokens")
        .and_then(|v| v.as_u64())
    {
        if shared_max >= 1 {
            return Ok(shared_max as usize);
        }
    }
    Ok(default_fallback)
}

fn is_cjk_char(ch: char) -> bool {
    let cp = ch as u32;
    (0x3400..=0x4DBF).contains(&cp)
        || (0x4E00..=0x9FFF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x20000..=0x2CEAF).contains(&cp)
        || (0x3040..=0x30FF).contains(&cp)
        || (0xAC00..=0xD7AF).contains(&cp)
}

fn filter_cjk_piece(piece: &str, ban_cjk: bool) -> String {
    if !ban_cjk || !piece.chars().any(is_cjk_char) {
        return piece.to_string();
    }
    piece.chars().filter(|&c| !is_cjk_char(c)).collect()
}

async fn prepare_chat_like_inference(
    state: &Arc<ServiceState>,
    req: &Value,
    norm: NormalizedPromptRequest,
    default_max_tokens: usize,
) -> std::result::Result<PreparedInference, (StatusCode, String)> {
    let permit = state.acquire_inference_slot().await?;
    state.touch_activity();
    if let Err(e) = state.ensure_engine_ready().await {
        return Err((StatusCode::SERVICE_UNAVAILABLE, e.to_string()));
    }

    let (mut prompt_ids, closed) = state
        .template
        .encode_prompt(
            &state.tokenizer,
            Some(&state.prompt_encoder),
            &norm.messages,
            norm.tools.as_deref(),
            &norm.template_kwargs,
            true,
        )
        .map_err(|e| match e {
            TemplateError::BadRequest(m) => (StatusCode::BAD_REQUEST, m),
            TemplateError::Internal(m) => (StatusCode::INTERNAL_SERVER_ERROR, m),
        })?;

    let mut thinking_on = norm.template_kwargs.get("enable_thinking") != Some(&Value::Bool(false))
        && !matches!(
            norm.template_kwargs
                .get("reasoning_effort")
                .and_then(|v| v.as_str()),
            Some("off") | Some("none")
        );
    if thinking_on && closed {
        thinking_on = false;
    }
    // NemoChonk opens its own `[THINK]` block inside assistant output unless prompt already opened it
    if state.template.dialect == ParserDialect::NemoChonk {
        thinking_on = false;
    }

    let image_sources = collect_message_images(&norm.messages);
    let has_images = !image_sources.is_empty();
    let mut staged_vision: Option<StagedVisionFile> = None;

    if has_images {
        if !state.has_vision() {
            return Err((
                StatusCode::BAD_REQUEST,
                "this model was started without a vision encoder".into(),
            ));
        }
        let mut raw_images = Vec::with_capacity(image_sources.len());
        for src in &image_sources {
            let bytes = load_image_source(src, state.offline)
                .await
                .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
            raw_images.push(bytes);
        }

        if let Some(ref ext) = state.ext_vision {
            let (expanded, staged) = ext
                .encode_and_stage(&state.tokenizer, &prompt_ids, &raw_images)
                .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
            prompt_ids = expanded;
            staged_vision = Some(staged);
        } else {
            let snap = state.engine.snapshot();
            let mut g = MayaVisionGeometry::from_engine_info(&snap.info);
            if let Some(&img_id) = state.tokenizer.ids.get("[IMG]") {
                if !snap.info.contains_key("image_token") {
                    g.image_token = img_id;
                }
            }
            if let Some(&brk_id) = state.tokenizer.ids.get("[IMG_BREAK]") {
                if !snap.info.contains_key("image_break") {
                    g.image_break = brk_id;
                }
            }
            if let Some(&end_id) = state.tokenizer.ids.get("[IMG_END]") {
                if !snap.info.contains_key("image_end") {
                    g.image_end = end_id;
                }
            }
            let mut pics = Vec::with_capacity(raw_images.len());
            for raw in &raw_images {
                pics.push(
                    prepare_maya_picture(raw, &g)
                        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?,
                );
            }
            let (expanded, starts) = expand_maya_tokens(&prompt_ids, &pics, &g)
                .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
            let tmp_root = std::env::temp_dir().join("strata-mmi1");
            let staged = write_mmi1_staged(&tmp_root, &pics, &starts, g.image_token)
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            prompt_ids = expanded;
            staged_vision = Some(staged);
        }
    }

    let ctx = state.engine.reported_ctx();
    let max_asked = extract_max_new_tokens(state, req, default_max_tokens)
        .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    if ctx > 0 && prompt_ids.len() + CTX_SLACK >= ctx {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "request exceeds the context window: prompt ({} tokens) leaves no room in context ({ctx})",
                prompt_ids.len()
            ),
        ));
    }
    let room = if ctx > 0 {
        ctx.saturating_sub(CTX_SLACK).saturating_sub(prompt_ids.len()).max(1)
    } else {
        max_asked
    };
    let max_new = if max_asked > room {
        if state.fit_max_tokens {
            room
        } else {
            return Err((
                StatusCode::BAD_REQUEST,
                format!(
                    "request max_tokens ({max_asked}) + prompt ({}) exceeds context ({ctx})",
                    prompt_ids.len()
                ),
            ));
        }
    } else {
        max_asked
    };

    let pin_tokens = if let Some(prefix_spec) = req.get("strata_prefix") {
        if prefix_spec.is_null() {
            None
        } else {
            state
                .template
                .resolve_prefix(
                    prefix_spec,
                    &state.tokenizer,
                    &norm.messages,
                    norm.tools.as_deref(),
                    &norm.template_kwargs,
                    &prompt_ids,
                    has_images,
                )
                .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?
        }
    } else {
        None
    };

    let stop_strings =
        extract_stop_strings(req).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;

    let (sampling_defaults, mut sampling_params) =
        build_request_sampling(state, req, thinking_on)
            .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;

    if let Some(ref sv) = staged_vision {
        if let Some(pad) = sv.pad_token {
            sampling_params.fields.insert("image_pad".into(), json!(pad));
        }
        if !sv.img_keys.is_empty() {
            sampling_params
                .fields
                .insert("strata_img_keys".into(), json!(sv.img_keys));
        }
    }

    let allow_tools = norm.tools.is_some();
    let tool_schemas = ToolSchema::map_from_tools(norm.tools.as_deref());
    let live_id = req
        .get("gamma_live_id")
        .and_then(|v| v.as_str())
        .map(str::to_string);

    let ban_cjk = match state.script_filter.as_str() {
        "ban-cjk" => true,
        "auto" => {
            let prompt_text = serde_json::to_string(&norm.messages).unwrap_or_default();
            !prompt_text.chars().any(is_cjk_char)
        }
        _ => false,
    };

    Ok(PreparedInference {
        model: state.model_for_request(req),
        prompt_ids,
        max_new,
        thinking_on,
        allow_tools,
        tool_schemas,
        reasoning_budget: norm.reasoning_budget_tokens.or(state.default_reasoning_budget),
        stop_strings,
        sampling_defaults,
        sampling_params,
        pin_tokens,
        staged_vision,
        live_id,
        ban_cjk,
        permit,
    })
}

fn build_request_sampling(
    state: &ServiceState,
    req: &Value,
    thinking_on: bool,
) -> Result<(SamplingDefaults, SamplingParams)> {
    let global = read_defaults().unwrap_or(DEFAULTS);
    let card_key = if !state.arch.is_empty() {
        &state.arch
    } else {
        &state.family
    };
    let mut merged = model_card_sampling(card_key, thinking_on);

    // Determine whether highest-precedence explicit temperature requests greedy decoding (`temperature <= 0`)
    let shared_snap = state.shared_settings.read().clone();
    let explicit_temp = req
        .get("temperature")
        .and_then(|v| v.as_f64())
        .or_else(|| shared_snap.get("temperature").and_then(|v| v.as_f64()))
        .or_else(|| {
            state
                .cfg_sampling_defaults
                .get("temperature")
                .and_then(|v| v.as_f64())
        })
        .or(global.temperature);
    let greedy = explicit_temp.map(|t| t <= 0.0).unwrap_or(false);
    strip_card_penalties_if_greedy(&mut merged, greedy);

    if let Some(gt) = global.temperature {
        merged.insert("temperature".into(), json!(gt));
    }
    merged.insert("dry_multiplier".into(), json!(global.dry_multiplier));
    merged.insert("dry_base".into(), json!(global.dry_base));
    merged.insert("dry_allowed_length".into(), json!(global.dry_allowed_length));
    merged.insert("dry_penalty_last_n".into(), json!(global.dry_penalty_last_n));

    for layer in [&state.cfg_sampling_defaults, &shared_snap] {
        for (k, v) in layer {
            if !v.is_null() {
                merged.insert(k.clone(), v.clone());
            }
        }
    }

    if let Some(obj) = req.as_object() {
        // llama.cpp compatibility aliases (`repeat_penalty` -> `repetition_penalty`, `repeat_last_n` -> `penalty_last_n`)
        if obj.get("repetition_penalty").is_none() {
            if let Some(rp) = obj.get("repeat_penalty").filter(|v| !v.is_null()) {
                merged.insert("repetition_penalty".into(), rp.clone());
            }
        }
        if obj.get("penalty_last_n").is_none() {
            if let Some(rl) = obj
                .get("repeat_last_n")
                .and_then(|v| v.as_i64())
                .filter(|&n| n > 0)
            {
                merged.insert("penalty_last_n".into(), json!(rl));
            }
        }
        for key in [
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "frequency_penalty",
            "presence_penalty",
            "penalty_last_n",
            "seed",
            "logprobs",
            "top_logprobs",
            "cvec",
            "experimental_speed_projection",
            "strata_checkpoint",
            "dry_multiplier",
            "dry_base",
            "dry_allowed_length",
            "dry_penalty_last_n",
        ] {
            if let Some(v) = obj.get(key) {
                if !v.is_null() {
                    merged.insert(key.to_string(), v.clone());
                }
            }
        }
    }

    // Validate any DRY / temperature overrides
    let validated_dry = validate_map(&Value::Object(merged.clone()), true)?;
    for (k, v) in &validated_dry {
        merged.insert(k.clone(), v.clone());
    }

    let eff_defaults = SamplingDefaults {
        temperature: merged.get("temperature").and_then(|v| v.as_f64()),
        dry_multiplier: merged
            .get("dry_multiplier")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0),
        dry_base: merged
            .get("dry_base")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.75),
        dry_allowed_length: merged
            .get("dry_allowed_length")
            .and_then(|v| v.as_i64())
            .unwrap_or(2) as i32,
        dry_penalty_last_n: merged
            .get("dry_penalty_last_n")
            .and_then(|v| v.as_i64())
            .unwrap_or(-1) as i32,
    };

    let fixed_lb = normalize_logit_bias(req.get("logit_bias"), Some(state.tokenizer.tokens.len()))?;
    let mut params = SamplingParams::from_map(merged);
    if !fixed_lb.is_empty() {
        params.normalized_logit_bias = Some(fixed_lb);
    }

    // Configure native `wire_keys` when engine advertises `dry_sampling=1`
    let snap = state.engine.snapshot();
    if snap.info.get("dry_sampling").and_then(|v| v.as_i64()) == Some(1) {
        let breakers = dry_breakers(&state.tokenizer);
        params.wire_dry = build_wire_dry(&eff_defaults, &breakers);
    }

    if state.cvec_loaded.load(Ordering::Acquire)
        && !state.cvec_enabled.load(Ordering::Acquire)
        && !params.fields.contains_key("cvec")
    {
        params.fields.insert("cvec".into(), json!(false));
    }

    Ok((eff_defaults, params))
}

/// Spawn the streaming inference driver task emitting `HighLevelDelta` items.
fn spawn_high_level_inference(
    state: Arc<ServiceState>,
    prep: PreparedInference,
    stream_mode: bool,
    cancel_tok: CancellationToken,
    cancel_flag: Arc<AtomicBool>,
) -> Result<mpsc::UnboundedReceiver<HighLevelDelta>> {
    let live_guard = if stream_mode && !prep.allow_tools {
        state.steering.listen(prep.live_id.as_deref())?
    } else {
        None
    };

    let active_guard = state.activate_request_guard(
        prep.permit,
        cancel_tok.clone(),
        Arc::clone(&cancel_flag),
    );
    let ban_cjk = prep.ban_cjk;

    let (tx, rx) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        let _keep_active = active_guard;
        let _keep_vision = prep.staged_vision;
        let _keep_live = live_guard;
        let started_at = Instant::now();
        let mut first_token_at: Option<Instant> = None;
        let mut last_decode_progress_at: Option<Instant> = None;

        {
            let mut m = state.metrics.lock();
            m.busy = true;
            m.phase = "reading".to_string();
            m.live_prompt_tokens = prep.prompt_ids.len();
            m.live_generated = 0;
            m.live_started_at = Some(started_at);
            m.live_first_token_at = None;
            m.last_request_unix = Some(unix_now());
        }

        let eos_set: HashSet<i32> = state.tokenizer.eos_ids().into_iter().collect();
        let mut parser = create_parser(ParserConfig {
            dialect: state.template.dialect,
            start_in_thinking: prep.thinking_on,
            compact_think: state.template.compact_think,
            allow_tools: prep.allow_tools,
            tool_schemas: prep.tool_schemas.clone(),
        });
        let mut detok = Detokenizer::new();
        let mut tracker = ReasoningTracker::new(
            prep.reasoning_budget,
            state.reasoning_loop_recovery.clone(),
            state.thinking_max_codeblocks,
        );
        let mut degen_guard = DegenerateContentGuard::new();
        let mut stop_filter = StopStringBuffer::new(prep.stop_strings.clone());

        let snap = state.engine.snapshot();
        let native_dry = snap.info.get("dry_sampling").and_then(|v| v.as_i64()) == Some(1);
        let logit_bias_dry = !native_dry
            && prep.sampling_defaults.dry_multiplier > 0.0
            && prep.sampling_defaults.dry_penalty_last_n != 0
            && snap.info.get("logit_bias").and_then(|v| v.as_i64()) == Some(1);
        let breakers = dry_breakers(&state.tokenizer);
        let fixed_lb = prep
            .sampling_params
            .normalized_logit_bias
            .clone()
            .unwrap_or_default();
        let mut dry_hist = DryHistory::new(&prep.prompt_ids, &prep.sampling_defaults, breakers);

        let mut running_tokens = prep.prompt_ids.clone();
        let orig_prompt_len = prep.prompt_ids.len();
        let mut total_completion_tokens = 0usize;
        let mut cached_tokens = 0usize;
        let mut total_prompt_ms = 0.0;
        let mut total_decode_ms = 0.0;
        let mut total_drafts_acc = 0u64;
        let mut total_drafts_off = 0u64;
        let mut saw_tool_call = false;
        let mut finish_reason = String::from("stop");
        let embeddings_path = _keep_vision.as_ref().map(|sv| sv.path.clone());

        'legs: while total_completion_tokens < prep.max_new
            && !cancel_tok.is_cancelled()
            && !cancel_flag.load(Ordering::Acquire)
        {
            let remaining = prep.max_new - total_completion_tokens;
            let mut leg_sampling = prep.sampling_params.clone();
            let mut leg_steps = remaining;

            if logit_bias_dry {
                let delta = dry_hist.penalties();
                if delta.values().any(|&v| v <= -0.75) {
                    leg_sampling.normalized_logit_bias =
                        Some(merge_dry_into_logit_bias(&fixed_lb, &delta));
                    leg_steps = 1;
                }
            }

            let leg_cancel = cancel_tok.child_token();
            let leg_flag = Arc::new(AtomicBool::new(false));
            let mut eng_rx = state.engine.generate_stream(
                GenRequest {
                    prompt: running_tokens.clone(),
                    max_new: leg_steps,
                    sampling: leg_sampling,
                    embeddings_path: embeddings_path.clone(),
                    pin_tokens: prep.pin_tokens,
                    turn_at: None,
                },
                leg_cancel.clone(),
                Arc::clone(&leg_flag),
            );

            let mut restart_next_leg = false;
            let mut hit_stop_this_leg = false;

            while let Some(ev_res) = eng_rx.recv().await {
                let ev = match ev_res {
                    Ok(e) => e,
                    Err(err) => {
                        let _ = tx.send(HighLevelDelta::Error(err.to_string()));
                        finish_metrics_error(&state);
                        return;
                    }
                };

                match ev {
                    EngineEvent::PrefillProgress {
                        read,
                        total,
                        ms,
                        tok_s,
                    } => {
                        let _ = tx.send(HighLevelDelta::PrefillProgress {
                            read,
                            total,
                            ms,
                            tok_s,
                        });
                    }
                    EngineEvent::Reused(r) => {
                        cached_tokens = cached_tokens.max(r);
                    }
                    EngineEvent::Logprob(_) => {}
                    EngineEvent::Token(tok_id) => {
                        if first_token_at.is_none() {
                            let now = Instant::now();
                            first_token_at = Some(now);
                            let mut m = state.metrics.lock();
                            m.phase = "generating".to_string();
                            m.live_first_token_at = Some(now);
                        }

                        if eos_set.contains(&tok_id) {
                            hit_stop_this_leg = true;
                            finish_reason = "stop".to_string();
                            leg_flag.store(true, Ordering::Release);
                            leg_cancel.cancel();
                            continue;
                        }

                        total_completion_tokens += 1;
                        running_tokens.push(tok_id);
                        if logit_bias_dry {
                            dry_hist.append(tok_id);
                        }
                        state.metrics.lock().live_generated = total_completion_tokens;

                        // Emit live decode progress (`timings`) every ~250ms so streaming clients and the
                        // agent UI see real-time GPU decode `tok/s` even while buffering JSON tool arguments.
                        if let Some(ft) = first_token_at {
                            let now = Instant::now();
                            let decode_s = now.duration_since(ft).as_secs_f64();
                            let due = last_decode_progress_at
                                .map(|prev| now.duration_since(prev) >= Duration::from_millis(250))
                                .unwrap_or(decode_s >= 0.15);
                            if due && total_completion_tokens >= 2 && decode_s >= 0.10 {
                                last_decode_progress_at = Some(now);
                                let _ = tx.send(HighLevelDelta::DecodeProgress {
                                    completion_tokens: total_completion_tokens,
                                    decode_ms: (decode_s * 1000.0 * 10.0).round() / 10.0,
                                    tok_s: ((total_completion_tokens as f64 / decode_s) * 100.0)
                                        .round()
                                        / 100.0,
                                });
                            }
                        }

                        let raw_piece = detok.push(&state.tokenizer, tok_id);
                        let piece = filter_cjk_piece(&raw_piece, ban_cjk);
                        let events = parser.feed(&piece);
                        tracker.observe_token(
                            tok_id,
                            &events,
                            parser.live_state() == crate::steering::LiveParserState::Reasoning,
                        );

                        if emit_parsed_events(
                            events,
                            &mut stop_filter,
                            &mut saw_tool_call,
                            &tx,
                        ) {
                            hit_stop_this_leg = true;
                            finish_reason = "stop".to_string();
                            leg_flag.store(true, Ordering::Release);
                            leg_cancel.cancel();
                            continue;
                        }

                        if parser.live_state() == crate::steering::LiveParserState::Content
                            && degen_guard.push_and_check(tok_id)
                        {
                            hit_stop_this_leg = true;
                            finish_reason = "stop".to_string();
                            leg_flag.store(true, Ordering::Release);
                            leg_cancel.cancel();
                            continue;
                        }

                        // Reasoning budget or n-gram loop wrap-up recovery!
                        if tracker
                            .should_wrap(parser.as_ref(), detok.pending(), Some(&state.tokenizer))
                            .is_some()
                        {
                            let (wrap_evs, wrap_toks) =
                                tracker.apply_wrap(parser.as_mut(), Some(&state.tokenizer));
                            let _ = emit_parsed_events(
                                wrap_evs,
                                &mut stop_filter,
                                &mut saw_tool_call,
                                &tx,
                            );
                            for &wt in &wrap_toks {
                                running_tokens.push(wt);
                                if logit_bias_dry {
                                    dry_hist.append(wt);
                                }
                            }
                            if total_completion_tokens < prep.max_new {
                                restart_next_leg = true;
                                leg_flag.store(true, Ordering::Release);
                                leg_cancel.cancel();
                                continue;
                            }
                        }

                        // Mid-stream Gamma live steering (`POST /v1/gamma/steer`)!
                        if let Some(ref lg) = _keep_live {
                            if lg.turn().has_pending() && !detok.pending() {
                                let rem_after = prep.max_new.saturating_sub(total_completion_tokens);
                                if let Some(accepted) = lg.turn().take(
                                    &state.tokenizer,
                                    parser.live_state(),
                                    parser.live_dialect(),
                                    rem_after,
                                ) {
                                    if accepted.reset_reply_parser {
                                        for ev in parser.finish() {
                                            let _ = emit_parsed_events(
                                                vec![ev],
                                                &mut stop_filter,
                                                &mut saw_tool_call,
                                                &tx,
                                            );
                                        }
                                        parser.start_reply();
                                    }
                                    for &et in &accepted.extra_tokens {
                                        running_tokens.push(et);
                                        if logit_bias_dry {
                                            dry_hist.append(et);
                                        }
                                    }
                                    let _ = tx.send(HighLevelDelta::FollowUp(accepted.event));
                                    restart_next_leg = true;
                                    leg_flag.store(true, Ordering::Release);
                                    leg_cancel.cancel();
                                    continue;
                                }
                            }
                        }

                        // Dynamic `logit_bias` DRY recomputation check
                        if logit_bias_dry
                            && leg_steps > 1
                            && dry_hist.penalties().values().any(|&v| v <= -0.75)
                        {
                            restart_next_leg = true;
                            leg_flag.store(true, Ordering::Release);
                            leg_cancel.cancel();
                        }
                    }
                    EngineEvent::Done(stats) => {
                        total_prompt_ms += stats.prompt_ms;
                        total_decode_ms += stats.decode_ms;
                        if let Some(r) = stats.reused {
                            cached_tokens = cached_tokens.max(r);
                        }
                        total_drafts_acc += stats.drafts_accepted.unwrap_or(0) as u64;
                        total_drafts_off += stats.drafts_offered.unwrap_or(0) as u64;
                        if !restart_next_leg && !hit_stop_this_leg {
                            finish_reason = if stats.finish == "length"
                                || total_completion_tokens >= prep.max_new
                            {
                                "length".to_string()
                            } else {
                                "stop".to_string()
                            };
                        }
                        break;
                    }
                }
            }

            if hit_stop_this_leg {
                break 'legs;
            }
            if logit_bias_dry && leg_steps == 1 && total_completion_tokens < prep.max_new {
                restart_next_leg = true;
            }
            if !restart_next_leg {
                break 'legs;
            }
        }

        // Flush detokenizer, parser, and stop-string buffer
        let tail_utf8 = detok.finish();
        let mut tail_evs = Vec::new();
        if !tail_utf8.is_empty() {
            tail_evs.extend(parser.feed(&tail_utf8));
        }
        tail_evs.extend(parser.finish());
        let _ = emit_parsed_events(tail_evs, &mut stop_filter, &mut saw_tool_call, &tx);
        let trailing_content = stop_filter.flush();
        if !trailing_content.is_empty() {
            let _ = tx.send(HighLevelDelta::Parse(ParseEvent::Content(trailing_content)));
        }

        if saw_tool_call && finish_reason != "length" {
            finish_reason = "tool_calls".to_string();
        }

        let total_s = started_at.elapsed().as_secs_f64();
        let ttft_s = first_token_at
            .map(|ft| ft.duration_since(started_at).as_secs_f64())
            .unwrap_or(total_s);

        record_finished_metrics(
            &state,
            &prep.model,
            orig_prompt_len,
            total_completion_tokens,
            cached_tokens,
            total_drafts_off,
            total_drafts_acc,
            total_prompt_ms,
            total_decode_ms,
            ttft_s,
            total_s,
            &finish_reason,
        );

        let _ = tx.send(HighLevelDelta::Finished {
            finish_reason,
            prompt_tokens: orig_prompt_len,
            completion_tokens: total_completion_tokens,
            cached_tokens,
            thought_tokens: tracker.thought_tokens,
            prompt_ms: total_prompt_ms,
            decode_ms: total_decode_ms,
        });
    });

    Ok(rx)
}

fn emit_parsed_events(
    events: Vec<ParseEvent>,
    stop_filter: &mut StopStringBuffer,
    saw_tool_call: &mut bool,
    tx: &mpsc::UnboundedSender<HighLevelDelta>,
) -> bool {
    for ev in events {
        match ev {
            ParseEvent::Content(c) => {
                let (safe, matched_stop) = stop_filter.push(&c);
                if !safe.is_empty() {
                    let _ = tx.send(HighLevelDelta::Parse(ParseEvent::Content(safe)));
                }
                if matched_stop {
                    return true;
                }
            }
            ParseEvent::ToolCall { .. } => {
                *saw_tool_call = true;
                let _ = tx.send(HighLevelDelta::Parse(ev));
            }
            other => {
                let _ = tx.send(HighLevelDelta::Parse(other));
            }
        }
    }
    false
}

struct StopStringBuffer {
    stops: Vec<String>,
    max_len: usize,
    buf: String,
}

impl StopStringBuffer {
    fn new(stops: Vec<String>) -> Self {
        let max_len = stops.iter().map(String::len).max().unwrap_or(0);
        Self {
            stops,
            max_len,
            buf: String::new(),
        }
    }

    fn push(&mut self, text: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (text.to_string(), false);
        }
        self.buf.push_str(text);
        let mut earliest: Option<usize> = None;
        for st in &self.stops {
            if let Some(pos) = self.buf.find(st.as_str()) {
                if earliest.map(|e| pos < e).unwrap_or(true) {
                    earliest = Some(pos);
                }
            }
        }
        if let Some(cut) = earliest {
            let out = self.buf[..cut].to_string();
            self.buf.clear();
            return (out, true);
        }
        let hold = self.max_len.saturating_sub(1);
        if self.buf.len() <= hold {
            return (String::new(), false);
        }
        let mut split = self.buf.len() - hold;
        while split > 0 && !self.buf.is_char_boundary(split) {
            split -= 1;
        }
        let out = self.buf[..split].to_string();
        self.buf.drain(..split);
        (out, false)
    }

    fn flush(&mut self) -> String {
        std::mem::take(&mut self.buf)
    }
}

fn finish_metrics_error(state: &ServiceState) {
    let mut m = state.metrics.lock();
    m.busy = false;
    m.phase = "idle".to_string();
    m.live_started_at = None;
    m.live_first_token_at = None;
}

#[allow(clippy::too_many_arguments)]
fn record_finished_metrics(
    state: &ServiceState,
    model: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
    drafts_off: u64,
    drafts_acc: u64,
    prompt_ms: f64,
    decode_ms: f64,
    ttft_s: f64,
    total_s: f64,
    finish_reason: &str,
) {
    state.touch_activity();
    let tok_s = if decode_ms > 0.0 {
        (completion_tokens as f64) / (decode_ms / 1000.0)
    } else {
        0.0
    };
    let timings = json!({
        "prompt_n": prompt_tokens,
        "cache_n": cached_tokens,
        "prompt_ms": prompt_ms,
        "predicted_n": completion_tokens,
        "predicted_ms": decode_ms,
        "predicted_per_second": (tok_s * 100.0).round() / 100.0
    });
    let mut m = state.metrics.lock();
    m.busy = false;
    m.phase = "idle".to_string();
    m.live_started_at = None;
    m.live_first_token_at = None;
    m.requests += 1;
    m.prompt_tokens += prompt_tokens as u64;
    m.output_tokens += completion_tokens as u64;
    m.reused_tokens += cached_tokens as u64;
    m.drafts_offered += drafts_off;
    m.drafts_accepted += drafts_acc;
    m.prompt_ms_total += prompt_ms;
    m.decode_ms_total += decode_ms;
    m.last_timings = Some(timings);
    m.ttft.observe(ttft_s, 1);
    if completion_tokens > 1 && decode_ms > 0.0 {
        m.itl.observe(
            (decode_ms / 1000.0) / ((completion_tokens - 1) as f64),
            (completion_tokens - 1) as u64,
        );
    }
    m.e2e.observe(total_s, 1);
    m.recent_requests.push_back(json!({
        "at": unix_now(),
        "model": model,
        "prompt_tokens": prompt_tokens,
        "output_tokens": completion_tokens,
        "reused": cached_tokens,
        "prompt_ms": prompt_ms,
        "decode_ms": decode_ms,
        "tok_s": (tok_s * 10.0).round() / 10.0,
        "finish": finish_reason
    }));
    while m.recent_requests.len() > 200 {
        m.recent_requests.pop_front();
    }
}

// ============================================================================
// 1. OpenAI Chat Completions (`POST /v1/chat/completions`)
// ============================================================================

async fn handle_chat_completions(
    State(state): State<Arc<ServiceState>>,
    Json(req): Json<Value>,
) -> Response {
    if let Some(err) = state.check_model(&req) {
        return (StatusCode::NOT_FOUND, Json(json!({"error": err}))).into_response();
    }
    let req_preserve = req
        .get("preserve_thinking")
        .and_then(|v| v.as_bool())
        .or_else(|| {
            req.get("chat_template_kwargs")
                .and_then(|v| v.get("preserve_thinking"))
                .and_then(|v| v.as_bool())
        });
    let default_pt = effective_preserve_thinking(
        &state.arch,
        &state.family,
        &state.model_id(),
        state.cfg_preserve_thinking,
        req_preserve,
    );

    let norm = match openai_to_messages(
        &req,
        state.template.is_qwen4,
        state.template.is_nemochonk,
        state.template.is_muse,
        default_pt,
    ) {
        Ok(n) => n,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };

    let stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let include_usage = req
        .get("stream_options")
        .and_then(|v| v.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let prep = match prepare_chat_like_inference(&state, &req, norm, 4096).await {
        Ok(p) => p,
        Err((code, msg)) => {
            let et = if code.is_client_error() {
                "invalid_request_error"
            } else {
                "server_error"
            };
            return json_error(code, et, msg);
        }
    };

    let cancel_tok = CancellationToken::new();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let completed = Arc::new(AtomicBool::new(false));
    let model = prep.model.clone();
    let mut delta_rx = match spawn_high_level_inference(
        Arc::clone(&state),
        prep,
        stream,
        cancel_tok.clone(),
        Arc::clone(&cancel_flag),
    ) {
        Ok(rx) => rx,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };

    let cmpl_id = format!("chatcmpl-{}", &Uuid::new_v4().simple().to_string()[..24]);
    let created = unix_now();

    if !stream {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls = Vec::new();
        let mut finish_reason = String::from("stop");
        let mut usage = json!({});
        let mut timings = json!({});

        while let Some(d) = delta_rx.recv().await {
            match d {
                HighLevelDelta::Parse(ParseEvent::Reasoning(r)) => reasoning.push_str(&r),
                HighLevelDelta::Parse(ParseEvent::Content(c)) => content.push_str(&c),
                HighLevelDelta::Parse(ParseEvent::ToolCall {
                    id,
                    name,
                    arguments,
                }) => {
                    let arg_str =
                        serde_json::to_string(&arguments).unwrap_or_else(|_| "{}".to_string());
                    tool_calls.push(json!({
                        "id": id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": arg_str
                        }
                    }));
                }
                HighLevelDelta::Finished {
                    finish_reason: fr,
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                    thought_tokens,
                    prompt_ms,
                    decode_ms,
                } => {
                    finish_reason = fr;
                    usage = json!({
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                        "prompt_tokens_details": { "cached_tokens": cached_tokens },
                        "completion_tokens_details": { "reasoning_tokens": thought_tokens }
                    });
                    let pred_tps = if decode_ms > 0.0 {
                        (((completion_tokens as f64) / (decode_ms / 1000.0)) * 100.0).round()
                            / 100.0
                    } else {
                        0.0
                    };
                    let prompt_read = prompt_tokens.saturating_sub(cached_tokens);
                    let prompt_tps = if prompt_ms > 0.0 && prompt_read > 0 {
                        (((prompt_read as f64) / (prompt_ms / 1000.0)) * 100.0).round() / 100.0
                    } else {
                        0.0
                    };
                    timings = json!({
                        "prompt_n": prompt_tokens,
                        "cache_n": cached_tokens,
                        "prompt_ms": prompt_ms,
                        "prompt_per_second": prompt_tps,
                        "predicted_n": completion_tokens,
                        "predicted_ms": decode_ms,
                        "predicted_per_second": pred_tps
                    });
                }
                HighLevelDelta::Error(msg) => {
                    return json_error(StatusCode::SERVICE_UNAVAILABLE, "server_error", msg);
                }
                _ => {}
            }
        }
        completed.store(true, Ordering::Release);

        let mut msg_obj = Map::new();
        msg_obj.insert("role".into(), json!("assistant"));
        if !tool_calls.is_empty() && content.is_empty() {
            msg_obj.insert("content".into(), Value::Null);
        } else {
            msg_obj.insert("content".into(), Value::String(content));
        }
        if !reasoning.is_empty() {
            msg_obj.insert("reasoning_content".into(), Value::String(reasoning));
        }
        if !tool_calls.is_empty() {
            msg_obj.insert("tool_calls".into(), Value::Array(tool_calls));
        }

        return Json(json!({
            "id": cmpl_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": Value::Object(msg_obj),
                "finish_reason": finish_reason
            }],
            "usage": usage,
            "timings": timings
        }))
        .into_response();
    }

    // Streaming SSE response with RAII disconnect drop guard!
    let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Bytes, Infallible>>();
    let completed_clone = Arc::clone(&completed);
    tokio::spawn(async move {
        let send_chunk = |payload: &Value| -> bool {
            let line = format!("data: {}\n\n", serde_json::to_string(payload).unwrap_or_default());
            sse_tx.send(Ok(Bytes::from(line))).is_ok()
        };

        // Initial assistant role chunk
        if !send_chunk(&json!({
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": { "role": "assistant" },
                "finish_reason": Value::Null
            }]
        })) {
            return;
        }

        let mut tool_idx: usize = 0;
        let mut tool_indices: HashMap<String, usize> = HashMap::new();

        while let Some(d) = delta_rx.recv().await {
            match d {
                HighLevelDelta::PrefillProgress {
                    read,
                    total,
                    ms,
                    tok_s,
                } => {
                    if !send_chunk(&json!({
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [],
                        "prompt_progress": {
                            "processed": read,
                            "total": total,
                            "time_ms": ms,
                            "tok_s": tok_s
                        }
                    })) {
                        return;
                    }
                }
                HighLevelDelta::DecodeProgress {
                    completion_tokens,
                    decode_ms,
                    tok_s,
                } => {
                    if !send_chunk(&json!({
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [],
                        "timings": {
                            "predicted_n": completion_tokens,
                            "predicted_ms": decode_ms,
                            "predicted_per_second": tok_s
                        }
                    })) {
                        return;
                    }
                }
                HighLevelDelta::Parse(ParseEvent::Reasoning(r)) => {
                    if !send_chunk(&json!({
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": { "reasoning_content": r },
                            "finish_reason": Value::Null
                        }]
                    })) {
                        return;
                    }
                }
                HighLevelDelta::Parse(ParseEvent::Content(c)) => {
                    if !send_chunk(&json!({
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": { "content": c },
                            "finish_reason": Value::Null
                        }]
                    })) {
                        return;
                    }
                }
                HighLevelDelta::Parse(ParseEvent::ToolStart { id, name }) => {
                    let idx = tool_idx;
                    tool_idx += 1;
                    tool_indices.insert(id.clone(), idx);
                    if !send_chunk(&json!({
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": idx,
                                    "id": id,
                                    "type": "function",
                                    "function": { "name": name, "arguments": "" }
                                }]
                            },
                            "finish_reason": Value::Null
                        }]
                    })) {
                        return;
                    }
                }
                HighLevelDelta::Parse(ParseEvent::ToolArgs { id, delta }) => {
                    let idx = tool_indices.get(&id).copied().unwrap_or(0);
                    if !send_chunk(&json!({
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": idx,
                                    "function": { "arguments": delta }
                                }]
                            },
                            "finish_reason": Value::Null
                        }]
                    })) {
                        return;
                    }
                }
                HighLevelDelta::Parse(ParseEvent::ToolCall { .. }) => {}
                HighLevelDelta::FollowUp(ev) => {
                    if !send_chunk(&json!({
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": Value::Null
                        }],
                        "gamma_follow_up": ev
                    })) {
                        return;
                    }
                }
                HighLevelDelta::Finished {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                    thought_tokens,
                    prompt_ms,
                    decode_ms,
                } => {
                    completed_clone.store(true, Ordering::Release);
                    let _ = send_chunk(&json!({
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish_reason
                        }]
                    }));
                    if include_usage {
                        let pred_tps = if decode_ms > 0.0 {
                            (((completion_tokens as f64) / (decode_ms / 1000.0)) * 100.0).round()
                                / 100.0
                        } else {
                            0.0
                        };
                        let prompt_read = prompt_tokens.saturating_sub(cached_tokens);
                        let prompt_tps = if prompt_ms > 0.0 && prompt_read > 0 {
                            (((prompt_read as f64) / (prompt_ms / 1000.0)) * 100.0).round() / 100.0
                        } else {
                            0.0
                        };
                        let _ = send_chunk(&json!({
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": prompt_tokens + completion_tokens,
                                "prompt_tokens_details": { "cached_tokens": cached_tokens },
                                "completion_tokens_details": { "reasoning_tokens": thought_tokens }
                            },
                            "timings": {
                                "prompt_n": prompt_tokens,
                                "cache_n": cached_tokens,
                                "prompt_ms": prompt_ms,
                                "prompt_per_second": prompt_tps,
                                "predicted_n": completion_tokens,
                                "predicted_ms": decode_ms,
                                "predicted_per_second": pred_tps
                            }
                        }));
                    }
                    let _ = sse_tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n")));
                    break;
                }
                HighLevelDelta::Error(err_msg) => {
                    completed_clone.store(true, Ordering::Release);
                    let _ = send_chunk(&json!({
                        "error": { "type": "server_error", "message": err_msg }
                    }));
                    let _ = sse_tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n")));
                    break;
                }
            }
        }
    });

    let guard = SseDropCancelGuard {
        state,
        cancel_tok,
        cancel_flag,
        completed,
    };
    build_sse_response(UnboundedReceiverStream::new(sse_rx), guard)
}

// ============================================================================
// 2. Legacy OpenAI Text Completions (`POST /v1/completions`)
// ============================================================================

async fn handle_completions(
    State(state): State<Arc<ServiceState>>,
    Json(req): Json<Value>,
) -> Response {
    if let Some(err) = state.check_model(&req) {
        return (StatusCode::NOT_FOUND, Json(json!({"error": err}))).into_response();
    }
    let permit = match state.acquire_inference_slot().await {
        Ok(p) => p,
        Err((code, msg)) => {
            let et = if code == StatusCode::TOO_MANY_REQUESTS {
                "rate_limit_error"
            } else {
                "server_error"
            };
            return json_error(code, et, msg);
        }
    };
    state.touch_activity();
    if let Err(e) = state.ensure_engine_ready().await {
        return json_error(StatusCode::SERVICE_UNAVAILABLE, "server_error", e.to_string());
    }

    let prompt_ids: Vec<i32> = match req.get("prompt") {
        Some(Value::String(s)) => state.tokenizer.encode(s, false, &[]),
        Some(Value::Array(arr)) if arr.iter().all(|v| v.is_i64()) => {
            arr.iter().filter_map(|v| v.as_i64().map(|n| n as i32)).collect()
        }
        _ => {
            return json_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "prompt must be a string or array of token IDs",
            )
        }
    };
    if prompt_ids.is_empty() {
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "prompt must not be empty",
        );
    }

    let max_new = match extract_max_new_tokens(&state, &req, 256) {
        Ok(m) => m,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };
    let stop_strings = match extract_stop_strings(&req) {
        Ok(s) => s,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };
    let (_, sampling) = match build_request_sampling(&state, &req, false) {
        Ok(s) => s,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };

    let stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let model = state.model_for_request(&req);
    let cmpl_id = format!("cmpl-{}", &Uuid::new_v4().simple().to_string()[..24]);
    let created = unix_now();
    let cancel_tok = CancellationToken::new();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let completed = Arc::new(AtomicBool::new(false));
    let active_guard = state.activate_request_guard(
        permit,
        cancel_tok.clone(),
        Arc::clone(&cancel_flag),
    );

    let orig_prompt_len = prompt_ids.len();
    let mut eng_rx = state.engine.generate_stream(
        GenRequest {
            prompt: prompt_ids,
            max_new,
            sampling,
            embeddings_path: None,
            pin_tokens: None,
            turn_at: None,
        },
        cancel_tok.clone(),
        Arc::clone(&cancel_flag),
    );

    let eos_set: HashSet<i32> = state.tokenizer.eos_ids().into_iter().collect();

    if !stream {
        let mut detok = Detokenizer::new();
        let mut stop_buf = StopStringBuffer::new(stop_strings);
        let mut text = String::new();
        let mut comp_tokens = 0usize;
        let mut finish_reason = String::from("stop");

        while let Some(ev_res) = eng_rx.recv().await {
            match ev_res {
                Ok(EngineEvent::Token(t)) => {
                    if eos_set.contains(&t) {
                        cancel_flag.store(true, Ordering::Release);
                        cancel_tok.cancel();
                        continue;
                    }
                    comp_tokens += 1;
                    let piece = detok.push(&state.tokenizer, t);
                    let (safe, matched) = stop_buf.push(&piece);
                    text.push_str(&safe);
                    if matched {
                        cancel_flag.store(true, Ordering::Release);
                        cancel_tok.cancel();
                    }
                }
                Ok(EngineEvent::Done(d)) => {
                    if d.finish == "length" || comp_tokens >= max_new {
                        finish_reason = "length".to_string();
                    }
                    break;
                }
                Err(e) => {
                    return json_error(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "server_error",
                        e.to_string(),
                    )
                }
                _ => {}
            }
        }
        let rem = detok.finish();
        if !rem.is_empty() {
            let (safe, _) = stop_buf.push(&rem);
            text.push_str(&safe);
        }
        text.push_str(&stop_buf.flush());
        completed.store(true, Ordering::Release);

        return Json(json!({
            "id": cmpl_id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "text": text,
                "logprobs": Value::Null,
                "finish_reason": finish_reason
            }],
            "usage": {
                "prompt_tokens": orig_prompt_len,
                "completion_tokens": comp_tokens,
                "total_tokens": orig_prompt_len + comp_tokens
            }
        }))
        .into_response();
    }

    let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Bytes, Infallible>>();
    let tok_arc = Arc::clone(&state.tokenizer);
    let completed_clone = Arc::clone(&completed);
    let c_tok = cancel_tok.clone();
    let c_flag = Arc::clone(&cancel_flag);
    tokio::spawn(async move {
        let _keep_active = active_guard;
        let mut detok = Detokenizer::new();
        let mut stop_buf = StopStringBuffer::new(stop_strings);
        let mut comp_tokens = 0usize;
        let mut finish_reason = String::from("stop");

        let send_chunk = |txt: &str, fr: Value| -> bool {
            let payload = json!({
                "id": cmpl_id,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "text": txt,
                    "logprobs": Value::Null,
                    "finish_reason": fr
                }]
            });
            let line = format!("data: {}\n\n", serde_json::to_string(&payload).unwrap_or_default());
            sse_tx.send(Ok(Bytes::from(line))).is_ok()
        };

        while let Some(Ok(ev)) = eng_rx.recv().await {
            match ev {
                EngineEvent::Token(t) => {
                    if eos_set.contains(&t) {
                        c_flag.store(true, Ordering::Release);
                        c_tok.cancel();
                        continue;
                    }
                    comp_tokens += 1;
                    let piece = detok.push(&tok_arc, t);
                    let (safe, matched) = stop_buf.push(&piece);
                    if !safe.is_empty() && !send_chunk(&safe, Value::Null) {
                        return;
                    }
                    if matched {
                        c_flag.store(true, Ordering::Release);
                        c_tok.cancel();
                    }
                }
                EngineEvent::Done(d) => {
                    if d.finish == "length" || comp_tokens >= max_new {
                        finish_reason = "length".to_string();
                    }
                    break;
                }
                _ => {}
            }
        }
        let rem = detok.finish();
        if !rem.is_empty() {
            let (safe, _) = stop_buf.push(&rem);
            if !safe.is_empty() {
                let _ = send_chunk(&safe, Value::Null);
            }
        }
        let tail = stop_buf.flush();
        if !tail.is_empty() {
            let _ = send_chunk(&tail, Value::Null);
        }
        completed_clone.store(true, Ordering::Release);
        let _ = send_chunk("", json!(finish_reason));
        let _ = sse_tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n")));
    });

    let guard = SseDropCancelGuard {
        state,
        cancel_tok,
        cancel_flag,
        completed,
    };
    build_sse_response(UnboundedReceiverStream::new(sse_rx), guard)
}

// ============================================================================
// 3. Anthropic Messages API (`POST /v1/messages` & `POST /v1/messages/count_tokens`)
// ============================================================================

async fn handle_anthropic_count_tokens(
    State(state): State<Arc<ServiceState>>,
    Json(req): Json<Value>,
) -> Response {
    let default_pt = effective_preserve_thinking(
        &state.arch,
        &state.family,
        &state.model_id(),
        state.cfg_preserve_thinking,
        None,
    );
    let norm = match anthropic_to_messages(
        &req,
        state.anthropic_think_unasked,
        state.template.is_qwen4,
        state.template.is_nemochonk,
        state.template.is_muse,
        default_pt,
    ) {
        Ok(n) => n,
        Err(e) => {
            return anthropic_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                e.to_string(),
            )
        }
    };
    match state.template.encode_prompt(
        &state.tokenizer,
        Some(&state.prompt_encoder),
        &norm.messages,
        norm.tools.as_deref(),
        &norm.template_kwargs,
        false,
    ) {
        Ok((ids, _)) => Json(json!({ "input_tokens": ids.len() })).into_response(),
        Err(e) => anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            e.to_string(),
        ),
    }
}

async fn handle_anthropic_messages(
    State(state): State<Arc<ServiceState>>,
    Json(req): Json<Value>,
) -> Response {
    if let Some(err) = state.check_model(&req) {
        let msg = err
            .get("message")
            .and_then(|v| v.as_str())
            .unwrap_or("model not found");
        return anthropic_error(StatusCode::NOT_FOUND, "not_found_error", msg);
    }
    let default_pt = effective_preserve_thinking(
        &state.arch,
        &state.family,
        &state.model_id(),
        state.cfg_preserve_thinking,
        None,
    );
    let norm = match anthropic_to_messages(
        &req,
        state.anthropic_think_unasked,
        state.template.is_qwen4,
        state.template.is_nemochonk,
        state.template.is_muse,
        default_pt,
    ) {
        Ok(n) => n,
        Err(e) => {
            return anthropic_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                e.to_string(),
            )
        }
    };

    let stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let prep = match prepare_chat_like_inference(&state, &req, norm, 4096).await {
        Ok(p) => p,
        Err((code, msg)) => {
            let et = if code.is_client_error() {
                "invalid_request_error"
            } else {
                "api_error"
            };
            return anthropic_error(code, et, msg);
        }
    };

    let cancel_tok = CancellationToken::new();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let completed = Arc::new(AtomicBool::new(false));
    let model = prep.model.clone();
    let prompt_tok_len = prep.prompt_ids.len();

    let mut delta_rx = match spawn_high_level_inference(
        Arc::clone(&state),
        prep,
        stream,
        cancel_tok.clone(),
        Arc::clone(&cancel_flag),
    ) {
        Ok(rx) => rx,
        Err(e) => {
            return anthropic_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                e.to_string(),
            )
        }
    };

    let msg_id = format!("msg_{}", &Uuid::new_v4().simple().to_string()[..24]);

    if !stream {
        let mut thinking = String::new();
        let mut text = String::new();
        let mut tool_blocks = Vec::new();
        let mut stop_reason = "end_turn";
        let mut out_tokens = 0usize;
        let mut cached_tokens = 0usize;

        while let Some(d) = delta_rx.recv().await {
            match d {
                HighLevelDelta::Parse(ParseEvent::Reasoning(r)) => thinking.push_str(&r),
                HighLevelDelta::Parse(ParseEvent::Content(c)) => text.push_str(&c),
                HighLevelDelta::Parse(ParseEvent::ToolCall {
                    id,
                    name,
                    arguments,
                }) => {
                    let anth_id = if let Some(rest) = id.strip_prefix("call_") {
                        format!("toolu_{rest}")
                    } else {
                        id
                    };
                    tool_blocks.push(json!({
                        "type": "tool_use",
                        "id": anth_id,
                        "name": name,
                        "input": arguments
                    }));
                }
                HighLevelDelta::Finished {
                    finish_reason,
                    completion_tokens,
                    cached_tokens: ct,
                    ..
                } => {
                    out_tokens = completion_tokens;
                    cached_tokens = ct;
                    stop_reason = match finish_reason.as_str() {
                        "tool_calls" => "tool_use",
                        "length" => "max_tokens",
                        _ => "end_turn",
                    };
                }
                HighLevelDelta::Error(err) => {
                    return anthropic_error(StatusCode::SERVICE_UNAVAILABLE, "api_error", err);
                }
                _ => {}
            }
        }
        completed.store(true, Ordering::Release);

        let mut content_blocks = Vec::new();
        if !thinking.is_empty() {
            content_blocks.push(json!({
                "type": "thinking",
                "thinking": thinking,
                "signature": "strata"
            }));
        }
        if !text.is_empty() || (content_blocks.is_empty() && tool_blocks.is_empty()) {
            content_blocks.push(json!({
                "type": "text",
                "text": text
            }));
        }
        content_blocks.extend(tool_blocks);

        return Json(json!({
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content_blocks,
            "stop_reason": stop_reason,
            "stop_sequence": Value::Null,
            "usage": {
                "input_tokens": prompt_tok_len,
                "output_tokens": out_tokens,
                "cache_read_input_tokens": cached_tokens
            }
        }))
        .into_response();
    }

    // Streaming Anthropic SSE (`message_start` -> `content_block_start/delta/stop` -> `message_delta` -> `message_stop`)
    let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Bytes, Infallible>>();
    let completed_clone = Arc::clone(&completed);
    tokio::spawn(async move {
        let send_event = |ev_name: &str, payload: &Value| -> bool {
            let chunk = format!(
                "event: {ev_name}\ndata: {}\n\n",
                serde_json::to_string(payload).unwrap_or_default()
            );
            sse_tx.send(Ok(Bytes::from(chunk))).is_ok()
        };

        if !send_event(
            "message_start",
            &json!({
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    "usage": {
                        "input_tokens": prompt_tok_len,
                        "output_tokens": 0
                    }
                }
            }),
        ) {
            return;
        }

        #[derive(PartialEq, Eq, Clone, Copy)]
        enum BlockKind {
            None,
            Thinking,
            Text,
            Tool,
        }

        let mut cur_kind = BlockKind::None;
        let mut next_block_idx = 0usize;
        let mut cur_block_idx = 0usize;

        let close_cur = |kind: &mut BlockKind, idx: usize| -> bool {
            if *kind != BlockKind::None {
                *kind = BlockKind::None;
                send_event(
                    "content_block_stop",
                    &json!({
                        "type": "content_block_stop",
                        "index": idx
                    }),
                )
            } else {
                true
            }
        };

        while let Some(d) = delta_rx.recv().await {
            match d {
                HighLevelDelta::DecodeProgress { .. } => {
                    let _ = send_event("ping", &json!({ "type": "ping" }));
                }
                HighLevelDelta::Parse(ParseEvent::Reasoning(r)) => {
                    if cur_kind != BlockKind::Thinking {
                        if !close_cur(&mut cur_kind, cur_block_idx) {
                            return;
                        }
                        cur_block_idx = next_block_idx;
                        next_block_idx += 1;
                        cur_kind = BlockKind::Thinking;
                        if !send_event(
                            "content_block_start",
                            &json!({
                                "type": "content_block_start",
                                "index": cur_block_idx,
                                "content_block": {
                                    "type": "thinking",
                                    "thinking": "",
                                    "signature": "strata"
                                }
                            }),
                        ) {
                            return;
                        }
                    }
                    if !send_event(
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": cur_block_idx,
                            "delta": {
                                "type": "thinking_delta",
                                "thinking": r
                            }
                        }),
                    ) {
                        return;
                    }
                }
                HighLevelDelta::Parse(ParseEvent::Content(c)) => {
                    if cur_kind != BlockKind::Text {
                        if !close_cur(&mut cur_kind, cur_block_idx) {
                            return;
                        }
                        cur_block_idx = next_block_idx;
                        next_block_idx += 1;
                        cur_kind = BlockKind::Text;
                        if !send_event(
                            "content_block_start",
                            &json!({
                                "type": "content_block_start",
                                "index": cur_block_idx,
                                "content_block": {
                                    "type": "text",
                                    "text": ""
                                }
                            }),
                        ) {
                            return;
                        }
                    }
                    if !send_event(
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": cur_block_idx,
                            "delta": {
                                "type": "text_delta",
                                "text": c
                            }
                        }),
                    ) {
                        return;
                    }
                }
                HighLevelDelta::Parse(ParseEvent::ToolStart { id, name }) => {
                    if !close_cur(&mut cur_kind, cur_block_idx) {
                        return;
                    }
                    cur_block_idx = next_block_idx;
                    next_block_idx += 1;
                    cur_kind = BlockKind::Tool;
                    let anth_id = if let Some(rest) = id.strip_prefix("call_") {
                        format!("toolu_{rest}")
                    } else {
                        id
                    };
                    if !send_event(
                        "content_block_start",
                        &json!({
                            "type": "content_block_start",
                            "index": cur_block_idx,
                            "content_block": {
                                "type": "tool_use",
                                "id": anth_id,
                                "name": name,
                                "input": {}
                            }
                        }),
                    ) {
                        return;
                    }
                }
                HighLevelDelta::Parse(ParseEvent::ToolArgs { delta, .. }) => {
                    if !send_event(
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": cur_block_idx,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": delta
                            }
                        }),
                    ) {
                        return;
                    }
                }
                HighLevelDelta::Parse(ParseEvent::ToolCall { .. }) => {
                    if !close_cur(&mut cur_kind, cur_block_idx) {
                        return;
                    }
                }
                HighLevelDelta::Finished {
                    finish_reason,
                    completion_tokens,
                    cached_tokens,
                    ..
                } => {
                    completed_clone.store(true, Ordering::Release);
                    let _ = close_cur(&mut cur_kind, cur_block_idx);
                    let stop_reason = match finish_reason.as_str() {
                        "tool_calls" => "tool_use",
                        "length" => "max_tokens",
                        _ => "end_turn",
                    };
                    let _ = send_event(
                        "message_delta",
                        &json!({
                            "type": "message_delta",
                            "delta": {
                                "stop_reason": stop_reason,
                                "stop_sequence": Value::Null
                            },
                            "usage": {
                                "output_tokens": completion_tokens,
                                "cache_read_input_tokens": cached_tokens
                            }
                        }),
                    );
                    let _ = send_event("message_stop", &json!({ "type": "message_stop" }));
                    break;
                }
                HighLevelDelta::Error(err) => {
                    completed_clone.store(true, Ordering::Release);
                    let _ = send_event(
                        "error",
                        &json!({
                            "type": "error",
                            "error": { "type": "api_error", "message": err }
                        }),
                    );
                    break;
                }
                _ => {}
            }
        }
    });

    let guard = SseDropCancelGuard {
        state,
        cancel_tok,
        cancel_flag,
        completed,
    };
    build_sse_response(UnboundedReceiverStream::new(sse_rx), guard)
}

// ============================================================================
// 4. OpenAI Responses API (`POST /v1/responses`)
// ============================================================================

async fn handle_responses(
    State(state): State<Arc<ServiceState>>,
    Json(req): Json<Value>,
) -> Response {
    if let Some(err) = state.check_model(&req) {
        return (StatusCode::NOT_FOUND, Json(json!({"error": err}))).into_response();
    }
    let default_pt = effective_preserve_thinking(
        &state.arch,
        &state.family,
        &state.model_id(),
        state.cfg_preserve_thinking,
        None,
    );
    let norm = match responses_to_messages(
        &req,
        state.template.is_qwen4,
        state.template.is_nemochonk,
        state.template.is_muse,
        default_pt,
    ) {
        Ok(n) => n,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };

    let stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let prep = match prepare_chat_like_inference(&state, &req, norm, 4096).await {
        Ok(p) => p,
        Err((code, msg)) => {
            let et = if code.is_client_error() {
                "invalid_request_error"
            } else {
                "server_error"
            };
            return json_error(code, et, msg);
        }
    };

    let cancel_tok = CancellationToken::new();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let completed = Arc::new(AtomicBool::new(false));
    let model = prep.model.clone();
    let mut delta_rx = match spawn_high_level_inference(
        Arc::clone(&state),
        prep,
        stream,
        cancel_tok.clone(),
        Arc::clone(&cancel_flag),
    ) {
        Ok(rx) => rx,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };

    let resp_id = format!("resp_{}", &Uuid::new_v4().simple().to_string()[..24]);
    let created = unix_now();

    if !stream {
        let mut reasoning = String::new();
        let mut text = String::new();
        let mut fn_items = Vec::new();
        let mut usage = json!({});
        let mut status = "completed";

        while let Some(d) = delta_rx.recv().await {
            match d {
                HighLevelDelta::Parse(ParseEvent::Reasoning(r)) => reasoning.push_str(&r),
                HighLevelDelta::Parse(ParseEvent::Content(c)) => text.push_str(&c),
                HighLevelDelta::Parse(ParseEvent::ToolCall {
                    id,
                    name,
                    arguments,
                }) => {
                    fn_items.push(json!({
                        "id": format!("fc_{}", &Uuid::new_v4().simple().to_string()[..16]),
                        "type": "function_call",
                        "status": "completed",
                        "call_id": id,
                        "name": name,
                        "arguments": serde_json::to_string(&arguments).unwrap_or_else(|_| "{}".into())
                    }));
                }
                HighLevelDelta::Finished {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                    thought_tokens,
                    ..
                } => {
                    if finish_reason == "length" {
                        status = "incomplete";
                    }
                    usage = json!({
                        "input_tokens": prompt_tokens,
                        "input_tokens_details": { "cached_tokens": cached_tokens },
                        "output_tokens": completion_tokens,
                        "output_tokens_details": { "reasoning_tokens": thought_tokens },
                        "total_tokens": prompt_tokens + completion_tokens
                    });
                }
                HighLevelDelta::Error(msg) => {
                    return json_error(StatusCode::SERVICE_UNAVAILABLE, "server_error", msg);
                }
                _ => {}
            }
        }
        completed.store(true, Ordering::Release);

        let output = build_responses_output_items(&reasoning, &text, fn_items);
        return Json(json!({
            "id": resp_id,
            "object": "response",
            "created_at": created,
            "status": status,
            "model": model,
            "output": output,
            "usage": usage
        }))
        .into_response();
    }

    let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<Bytes, Infallible>>();
    let completed_clone = Arc::clone(&completed);
    tokio::spawn(async move {
        let mut seq = 0u64;
        let mut send_ev = |ev_type: &str, mut payload: Value| -> bool {
            if let Some(o) = payload.as_object_mut() {
                o.insert("type".into(), json!(ev_type));
                o.insert("sequence_number".into(), json!(seq));
            }
            seq += 1;
            let chunk = format!(
                "event: {ev_type}\ndata: {}\n\n",
                serde_json::to_string(&payload).unwrap_or_default()
            );
            sse_tx.send(Ok(Bytes::from(chunk))).is_ok()
        };

        if !send_ev(
            "response.created",
            json!({
                "response": {
                    "id": resp_id,
                    "object": "response",
                    "created_at": created,
                    "status": "in_progress",
                    "model": model,
                    "output": []
                }
            }),
        ) {
            return;
        }

        let mut reasoning = String::new();
        let mut text = String::new();
        let mut fn_items = Vec::new();

        while let Some(d) = delta_rx.recv().await {
            match d {
                HighLevelDelta::DecodeProgress { .. } => {}
                HighLevelDelta::Parse(ParseEvent::Reasoning(r)) => {
                    reasoning.push_str(&r);
                    if !send_ev(
                        "response.reasoning_summary_text.delta",
                        json!({ "delta": r }),
                    ) {
                        return;
                    }
                }
                HighLevelDelta::Parse(ParseEvent::Content(c)) => {
                    text.push_str(&c);
                    if !send_ev("response.output_text.delta", json!({ "delta": c })) {
                        return;
                    }
                }
                HighLevelDelta::Parse(ParseEvent::ToolArgs { id, delta }) => {
                    if !send_ev(
                        "response.function_call_arguments.delta",
                        json!({ "call_id": id, "delta": delta }),
                    ) {
                        return;
                    }
                }
                HighLevelDelta::Parse(ParseEvent::ToolCall {
                    id,
                    name,
                    arguments,
                }) => {
                    fn_items.push(json!({
                        "id": format!("fc_{}", &Uuid::new_v4().simple().to_string()[..16]),
                        "type": "function_call",
                        "status": "completed",
                        "call_id": id,
                        "name": name,
                        "arguments": serde_json::to_string(&arguments).unwrap_or_else(|_| "{}".into())
                    }));
                }
                HighLevelDelta::Finished {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                    thought_tokens,
                    ..
                } => {
                    completed_clone.store(true, Ordering::Release);
                    let status = if finish_reason == "length" {
                        "incomplete"
                    } else {
                        "completed"
                    };
                    let output =
                        build_responses_output_items(&reasoning, &text, std::mem::take(&mut fn_items));
                    let _ = send_ev(
                        "response.completed",
                        json!({
                            "response": {
                                "id": resp_id,
                                "object": "response",
                                "created_at": created,
                                "status": status,
                                "model": model,
                                "output": output,
                                "usage": {
                                    "input_tokens": prompt_tokens,
                                    "input_tokens_details": { "cached_tokens": cached_tokens },
                                    "output_tokens": completion_tokens,
                                    "output_tokens_details": { "reasoning_tokens": thought_tokens },
                                    "total_tokens": prompt_tokens + completion_tokens
                                }
                            }
                        }),
                    );
                    break;
                }
                HighLevelDelta::Error(msg) => {
                    completed_clone.store(true, Ordering::Release);
                    let _ = send_ev(
                        "error",
                        json!({
                            "error": { "type": "server_error", "message": msg }
                        }),
                    );
                    break;
                }
                _ => {}
            }
        }
    });

    let guard = SseDropCancelGuard {
        state,
        cancel_tok,
        cancel_flag,
        completed,
    };
    build_sse_response(UnboundedReceiverStream::new(sse_rx), guard)
}

fn build_responses_output_items(reasoning: &str, text: &str, fn_items: Vec<Value>) -> Vec<Value> {
    let mut output = Vec::new();
    if !reasoning.is_empty() {
        output.push(json!({
            "id": format!("rs_{}", &Uuid::new_v4().simple().to_string()[..16]),
            "type": "reasoning",
            "summary": [{
                "type": "summary_text",
                "text": reasoning
            }],
            "encrypted_content": format!("strata.r1:{}", base64_encode(reasoning.as_bytes()))
        }));
    }
    if !text.is_empty() || fn_items.is_empty() {
        output.push(json!({
            "id": format!("msg_{}", &Uuid::new_v4().simple().to_string()[..16]),
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": text,
                "annotations": []
            }]
        }));
    }
    output.extend(fn_items);
    output
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test]
    async fn test_full_http_sse_server_endpoints_and_client_disconnect_stop() {
        let tmp = tempfile::tempdir().unwrap();
        let stop_marker = tmp.path().join("disconnect-stopped");
        let mock_engine = tmp.path().join("mock-nemochonk-engine.sh");

        // Build fallback byte tokenizer IDs for a NemoChonk response:
        // `[THINK]plan[/THINK]Hello! [TOOL_CALLS]web_search[ARGS]{"queries": "rust"}`
        let tok = build_fallback_byte_tokenizer();
        let reply_ids = tok.encode(
            "[THINK]plan[/THINK]Hello! [TOOL_CALLS]web_search[ARGS]{\"queries\": \"rust\"}",
            true,
            &[],
        );
        let t_lines: String = reply_ids
            .iter()
            .map(|id| format!("      echo \"T {id}\"\n"))
            .collect();

        fs::write(
            &mock_engine,
            format!(
                r#"#!/bin/sh
echo "INFO engine=0.1.74 dry_sampling=1 vram_elastic=1"
echo "READY 65536 stop hold"
while IFS= read -r line; do
  case "$line" in
    VRAM*)
      echo "VRAM reserve_mib=1024 vram_free_mib=12000"
      ;;
    GEN\ 77*)
      echo "PP 4 8 1.0 4000.0"
      while IFS= read -r sline; do
        if [ "$sline" = "STOP" ]; then
          touch "{}"
          echo "DONE 0 8 2.0 0.0 cancel"
          break
        fi
      done
      ;;
    GEN*)
      echo "PP 6 6 1.2 5000.0"
      echo "RESUME 3"
{}      echo "DONE {} 6 1.2 4.5 stop 2 2 3"
      ;;
    QUIT*)
      exit 0
      ;;
  esac
done
"#,
                stop_marker.display(),
                t_lines,
                reply_ids.len()
            ),
        )
        .unwrap();
        fs::set_permissions(&mock_engine, fs::Permissions::from_mode(0o755)).unwrap();

        let opts = ServeOptions {
            config_json: Some(json!({
                "exe": mock_engine.to_string_lossy(),
                "args": [],
                "model_name": "nemochonk-95b",
                "arch": "nemochonk",
                "family": "nemochonk",
                "aliases": ["nemochonk-default"]
            })),
            host: "127.0.0.1".into(),
            port: 0,
            api_key: Some("test-secret-key".into()),
            ..Default::default()
        };

        let state = build_service_state(&opts).await.unwrap();
        let router = build_router(Arc::clone(&state));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base_url = format!("http://{addr}");

        let srv_task = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        let client = reqwest::Client::new();

        // 1. `/health` works WITHOUT auth; `/v1/status` requires auth!
        let h_res = client
            .get(format!("{base_url}/health"))
            .send()
            .await
            .unwrap();
        assert_eq!(h_res.status(), 200);
        let h_json: Value = h_res.json().await.unwrap();
        assert_eq!(h_json["status"], "ok");
        assert_eq!(h_json["service"], "strata");
        assert_eq!(h_json["max_context"], 65536);
        assert_eq!(h_json["loaded"], true);
        assert_eq!(h_json["api_key"], true);

        let unauth = client
            .get(format!("{base_url}/v1/status"))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status(), 401);

        let st_res = client
            .get(format!("{base_url}/v1/status"))
            .bearer_auth("test-secret-key")
            .send()
            .await
            .unwrap();
        assert_eq!(st_res.status(), 200);
        let st_json: Value = st_res.json().await.unwrap();
        assert_eq!(st_json["service"], "strata");
        assert_eq!(st_json["context"]["native"], 65536);

        // 2. `/tokenize` & `/detokenize`
        let tok_res: Value = client
            .post(format!("{base_url}/tokenize"))
            .bearer_auth("test-secret-key")
            .json(&json!({"content": "Rust server!"}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let detok_res: Value = client
            .post(format!("{base_url}/detokenize"))
            .bearer_auth("test-secret-key")
            .json(&json!({"tokens": tok_res["tokens"]}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(detok_res["content"], "Rust server!");

        // 3. Non-streaming `/v1/chat/completions` with NemoChonk `[THINK]` + `[TOOL_CALLS]` + single-string -> array coercion!
        let tools = json!([{
            "type": "function",
            "function": {
                "name": "web_search",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "queries": { "type": "array", "items": { "type": "string" } }
                    },
                    "required": ["queries"]
                }
            }
        }]);
        let chat_res: Value = client
            .post(format!("{base_url}/v1/chat/completions"))
            .bearer_auth("test-secret-key")
            .json(&json!({
                "model": "nemochonk-default",
                "messages": [{"role": "user", "content": "Search rust"}],
                "tools": tools,
                "stream": false
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(chat_res["model"], "nemochonk-default");
        let msg = &chat_res["choices"][0]["message"];
        assert_eq!(msg["reasoning_content"], "plan");
        assert_eq!(msg["content"], "Hello! ");
        assert_eq!(chat_res["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(msg["tool_calls"][0]["function"]["name"], "web_search");
        let parsed_tc_args: Value =
            serde_json::from_str(msg["tool_calls"][0]["function"]["arguments"].as_str().unwrap())
                .unwrap();
        assert_eq!(parsed_tc_args, json!({"queries": ["rust"]}));
        assert_eq!(
            chat_res["usage"]["prompt_tokens_details"]["cached_tokens"],
            3
        );

        // 4. Streaming `/v1/chat/completions` SSE (accumulate token-by-token delta chunks)
        let sse_text = client
            .post(format!("{base_url}/v1/chat/completions"))
            .bearer_auth("test-secret-key")
            .json(&json!({
                "messages": [{"role": "user", "content": "Search rust"}],
                "tools": tools,
                "stream": true
            }))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(sse_text.contains("data: [DONE]"));
        let mut acc_reasoning = String::new();
        let mut acc_content = String::new();
        let mut acc_tool_name = String::new();
        let mut acc_tool_args = String::new();
        for line in sse_text.lines() {
            if let Some(payload) = line.strip_prefix("data: ") {
                if payload == "[DONE]" {
                    continue;
                }
                let v: Value = serde_json::from_str(payload).unwrap();
                if let Some(delta) = v["choices"].get(0).and_then(|c| c.get("delta")) {
                    if let Some(r) = delta.get("reasoning_content").and_then(|x| x.as_str()) {
                        acc_reasoning.push_str(r);
                    }
                    if let Some(c) = delta.get("content").and_then(|x| x.as_str()) {
                        acc_content.push_str(c);
                    }
                    if let Some(tc) = delta
                        .get("tool_calls")
                        .and_then(|x| x.get(0))
                        .and_then(|x| x.get("function"))
                    {
                        if let Some(n) = tc.get("name").and_then(|x| x.as_str()) {
                            acc_tool_name.push_str(n);
                        }
                        if let Some(a) = tc.get("arguments").and_then(|x| x.as_str()) {
                            acc_tool_args.push_str(a);
                        }
                    }
                }
            }
        }
        assert_eq!(acc_reasoning, "plan");
        assert_eq!(acc_content, "Hello! ");
        assert_eq!(acc_tool_name, "web_search");
        assert_eq!(
            serde_json::from_str::<Value>(&acc_tool_args).unwrap(),
            json!({"queries": ["rust"]})
        );

        // 4b. OpenAI `/v1/responses` endpoint (encrypted reasoning roundtrip + function_call)
        let resp_json: Value = client
            .post(format!("{base_url}/v1/responses"))
            .bearer_auth("test-secret-key")
            .json(&json!({
                "input": "Search rust",
                "tools": tools
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(resp_json["object"], "response");
        assert_eq!(resp_json["status"], "completed");
        assert!(resp_json["output"][0]["encrypted_content"]
            .as_str()
            .unwrap()
            .starts_with("strata.r1:"));

        // 5. Anthropic `/v1/messages` (streaming SSE + non-streaming JSON)
        let anth_res: Value = client
            .post(format!("{base_url}/v1/messages"))
            .header("x-api-key", "test-secret-key")
            .json(&json!({
                "model": "nemochonk-95b",
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "Search rust"}],
                "tools": [{
                    "name": "web_search",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "queries": { "type": "array", "items": { "type": "string" } }
                        }
                    }
                }]
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(anth_res["stop_reason"], "tool_use");
        assert_eq!(anth_res["content"][0]["type"], "thinking");
        assert_eq!(anth_res["content"][1]["type"], "text");
        assert_eq!(anth_res["content"][2]["type"], "tool_use");
        assert_eq!(anth_res["content"][2]["input"], json!({"queries": ["rust"]}));

        let anth_sse = client
            .post(format!("{base_url}/v1/messages"))
            .header("x-api-key", "test-secret-key")
            .json(&json!({
                "model": "nemochonk-95b",
                "max_tokens": 128,
                "stream": true,
                "messages": [{"role": "user", "content": "Search rust"}]
            }))
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(anth_sse.contains("event: message_start"));
        assert!(anth_sse.contains("thinking_delta"));
        assert!(anth_sse.contains("event: message_stop"));

        // 6. `/metrics` JSON & Prometheus text negotiation
        let m_json: Value = client
            .get(format!("{base_url}/metrics"))
            .bearer_auth("test-secret-key")
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert!(m_json["totals"]["requests"].as_u64().unwrap() >= 4);

        let m_prom = client
            .get(format!("{base_url}/metrics"))
            .bearer_auth("test-secret-key")
            .header("Accept", "text/plain")
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(m_prom.contains("vllm:request_success_total{model_name=\"nemochonk-95b\"}"));

        // 7. Client TCP disconnect mid-stream immediately sends `STOP` to engine!
        {
            let mut raw_tcp = tokio::net::TcpStream::connect(addr).await.unwrap();
            let body = serde_json::to_string(&json!({
                "messages": [{"role": "user", "content": "Long prompt"}],
                "max_tokens": 77,
                "stream": true
            }))
            .unwrap();
            let http_req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer test-secret-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            raw_tcp.write_all(http_req.as_bytes()).await.unwrap();
            // Read initial headers + `PP` chunk so we know `GEN 77` is active in the mock engine
            let mut buf = [0u8; 2048];
            let mut collected = String::new();
            for _ in 0..10 {
                let n = raw_tcp.read(&mut buf).await.unwrap();
                collected.push_str(&String::from_utf8_lossy(&buf[..n]));
                if collected.contains("prompt_progress") {
                    break;
                }
            }
            assert!(collected.contains("prompt_progress"));
            // Abruptly drop TCP socket!
            drop(raw_tcp);
        }

        // Verify mock engine received `STOP` and `client_disconnect_cancels` incremented!
        let mut saw_stop = false;
        for _ in 0..40 {
            if stop_marker.exists()
                && state.client_disconnect_cancels.load(Ordering::Acquire) >= 1
            {
                saw_stop = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert!(
            saw_stop,
            "Client TCP disconnect must immediately trigger STOP on engine!"
        );

        srv_task.abort();
        state.engine.unload().await;
    }

    #[test]
    fn test_parse_all_42_server_cli_arguments() {
        let cli: Vec<String> = [
            "--config", "/tmp/run.json",
            "--engine", "mock",
            "--host=0.0.0.0",
            "--port", "8099",
            "--script", "Hello world",
            "--script-cycle",
            "--script-delay", "0.01",
            "--ready-file=/tmp/ready.json",
            "--owner-fd", "7",
            "--die-with-pid", "99999",
            "--shutdown-timeout", "15",
            "--parallel=4",
            "--max-active-decode=auto",
            "--decode-quantum", "16",
            "--batch-groups", "auto",
            "--max-queue", "12",
            "--queue-timeout=30.5",
            "--batch-telemetry",
            "--offline",
            "--gpu", "0,1",
            "--tokenizer", "/tmp/tok",
            "--open",
            "--fit-max-tokens",
            "--api-key", "k1,k2",
            "--mcp-config", "/tmp/mcp.json",
            "--lazy",
            "--api-monitor",
            "--strict-model",
            "--idle-unload", "120",
            "--min-free-vram-mib", "1024",
            "--before-load", "echo ready",
            "--slot-save-path", "/tmp/slots",
            "--pin-dir", "/tmp/pins",
            "--cache-dir", "/tmp/cache",
            "--pin-cache-mib", "256",
            "--conversation-cache-dir", "/tmp/conv",
            "--conversation-cache-disk-dir", "/tmp/conv-disk",
            "--conversation-cache-disk-mib", "4096",
            "--conversation-cache-disk-queue-mib", "512",
            "--conversation-cache-disk-min-tokens", "2048",
            "--conversation-cache-prefault-mib", "64",
            "--script-filter", "auto",
            "--thinking-max-codeblocks", "3",
            "--shared-prefix-mib", "128",
            "--shared-prefix-dir", "/tmp/sp",
            "--prefill-cache-bias", "2.5",
            "--prefill-cache-bias-max", "32768",
            "--prefill-prefetch",
            "--reasoning-budget-tokens", "4096",
            "--replicas", "2",
            "--switch-on-request",
            "--split-serve", "0,1",
        ]
        .into_iter()
        .map(String::from)
        .collect();

        let opts = parse_server_cli_args(&cli)
            .expect("all 42 CLI arguments must parse")
            .expect("must not be --help");
        assert_eq!(opts.config_path, Some(PathBuf::from("/tmp/run.json")));
        assert_eq!(opts.engine_kind.as_deref(), Some("mock"));
        assert_eq!(opts.host, "0.0.0.0");
        assert!(opts.host_explicit);
        assert_eq!(opts.port, 8099);
        assert_eq!(opts.mock_scripts, vec!["Hello world".to_string()]);
        assert!(opts.mock_script_cycle);
        assert_eq!(opts.mock_script_delay_s, 0.01);
        assert_eq!(opts.ready_file, Some(PathBuf::from("/tmp/ready.json")));
        assert_eq!(opts.owner_fd, Some(7));
        assert_eq!(opts.die_with_pid, Some(99999));
        assert_eq!(opts.shutdown_timeout_s, Some(15.0));
        assert_eq!(opts.parallel, Some(4));
        assert_eq!(opts.max_active_decode, Some(json!("auto")));
        assert_eq!(opts.decode_quantum, Some(16));
        assert_eq!(opts.batch_groups.as_deref(), Some("auto"));
        assert_eq!(opts.max_queue, Some(12));
        assert_eq!(opts.queue_timeout_s, Some(30.5));
        assert_eq!(opts.batch_telemetry, Some(true));
        assert!(opts.offline);
        assert_eq!(opts.gpu.as_deref(), Some("0,1"));
        assert_eq!(opts.tokenizer_dir, Some(PathBuf::from("/tmp/tok")));
        assert!(opts.open_browser);
        assert_eq!(opts.fit_max_tokens, Some(true));
        assert_eq!(opts.api_key.as_deref(), Some("k1,k2"));
        assert_eq!(opts.mcp_config, Some(PathBuf::from("/tmp/mcp.json")));
        assert!(opts.lazy);
        assert_eq!(opts.api_monitor, Some(true));
        assert!(opts.strict_model);
        assert_eq!(opts.idle_unload_s, Some(120.0));
        assert_eq!(opts.min_free_vram_mib, Some(1024));
        assert_eq!(opts.before_load.as_deref(), Some("echo ready"));
        assert_eq!(opts.slot_save_path, Some(PathBuf::from("/tmp/slots")));
        assert_eq!(opts.pin_dir, Some(PathBuf::from("/tmp/pins")));
        assert_eq!(opts.cache_dir, Some(PathBuf::from("/tmp/cache")));
        assert_eq!(opts.pin_cache_mib, Some(256));
        assert_eq!(opts.conversation_cache_dir, Some(PathBuf::from("/tmp/conv")));
        assert_eq!(
            opts.conversation_cache_disk_dir,
            Some(PathBuf::from("/tmp/conv-disk"))
        );
        assert_eq!(opts.conversation_cache_disk_mib, Some(4096));
        assert_eq!(opts.conversation_cache_disk_queue_mib, Some(512));
        assert_eq!(opts.conversation_cache_disk_min_tokens, Some(2048));
        assert_eq!(opts.conversation_cache_prefault_mib, Some(64));
        assert_eq!(opts.script_filter.as_deref(), Some("auto"));
        assert_eq!(opts.thinking_max_codeblocks, Some(3));
        assert_eq!(opts.shared_prefix_mib, Some(128));
        assert_eq!(opts.shared_prefix_dir, Some(PathBuf::from("/tmp/sp")));
        assert_eq!(opts.prefill_cache_bias, Some(2.5));
        assert_eq!(opts.prefill_cache_bias_max, Some(32768));
        assert!(opts.prefill_prefetch);
        assert_eq!(opts.reasoning_budget_tokens, Some(4096));
        assert_eq!(opts.replicas, Some(2));
        assert!(opts.switch_on_request);
        assert_eq!(opts.split_serve.as_deref(), Some("0,1"));

        // Also check negative toggles + `--help` + validation errors
        let opts2 = parse_server_cli_args(&[
            "--no-batch-telemetry".to_string(),
            "--no-fit-max-tokens".to_string(),
            "--no-api-key".to_string(),
            "--no-api-monitor".to_string(),
        ])
        .unwrap()
        .unwrap();
        assert_eq!(opts2.batch_telemetry, Some(false));
        assert_eq!(opts2.fit_max_tokens, Some(false));
        assert!(opts2.no_api_key);
        assert_eq!(opts2.api_monitor, Some(false));
        assert!(parse_server_cli_args(&["--help".into()]).unwrap().is_none());
        assert!(parse_server_cli_args(&["--shutdown-timeout".into(), "999".into()]).is_err());
        assert!(parse_server_cli_args(&["--queue-timeout".into(), "5".into()]).is_err());
        assert!(parse_server_cli_args(&["--bogus-flag".into()]).is_err());
    }

    #[tokio::test]
    async fn test_mock_engine_routes_and_draining_guard() {
        let tmp = tempfile::tempdir().unwrap();
        let mcp_file = tmp.path().join("mcp.json");
        fs::write(&mcp_file, r#"{"mcpServers":{"demo":{"command":"echo"}}}"#).unwrap();

        let opts = ServeOptions {
            engine_kind: Some("mock".into()),
            mock_scripts: vec!["Thinking.</think>Mock OK".into()],
            mock_script_cycle: true,
            no_api_key: true,
            api_monitor: Some(true),
            mcp_config: Some(mcp_file),
            slot_save_path: Some(tmp.path().join("slots")),
            max_queue: Some(0),
            ..Default::default()
        };
        let state = build_service_state(&opts).await.unwrap();
        let app = build_router(Arc::clone(&state));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let base_url = format!("http://{addr}");
        let client = reqwest::Client::new();

        // Landing HTML, `/api-monitor`, `/mcp`, `/api/requests`, `/api/expert-heat`, and `/slots/0`
        let root_resp = client.get(format!("{base_url}/")).send().await.unwrap();
        assert_eq!(root_resp.status(), StatusCode::OK);
        let mon_resp = client
            .get(format!("{base_url}/api-monitor"))
            .send()
            .await
            .unwrap();
        assert_eq!(mon_resp.status(), StatusCode::OK);
        let mcp_json: Value = client
            .get(format!("{base_url}/mcp"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(mcp_json["enabled"], true);

        let slot_res: Value = client
            .post(format!("{base_url}/slots/0?action=save"))
            .json(&json!({"filename": "conv1.bin"}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(slot_res["id_slot"], 0);

        let chat_ok: Value = client
            .post(format!("{base_url}/v1/chat/completions"))
            .json(&json!({
                "messages": [{"role": "user", "content": "Hi"}]
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(chat_ok["choices"][0]["message"]["content"], "Mock OK");

        // Flip `draining` flag -> new requests immediately receive 503 `server_draining`
        state.draining.store(true, Ordering::Release);
        let drain_resp = client
            .post(format!("{base_url}/v1/chat/completions"))
            .json(&json!({
                "messages": [{"role": "user", "content": "While draining"}]
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(drain_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let drain_body: Value = drain_resp.json().await.unwrap();
        assert_eq!(drain_body["error"]["code"], "server_draining");

        srv_task.abort();
        state.engine.unload().await;
    }
}
