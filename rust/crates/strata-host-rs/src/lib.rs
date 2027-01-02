//! Native Rust replacement for the PolyStrata App Host (`app/host/server/*.mjs`),
//! providing the Axum HTTP/SSE server, security/CSRF guard, chat & attachment storage,
//! direct `strata_control_rs` native model management, HuggingFace Hub downloads,
//! remote provider streaming, `/v1/*` OpenAI/Anthropic/Responses gateway, and `AgentBackend` bridge.

pub mod chat_routes;
pub mod chats;
pub mod files;
pub mod guard;
pub mod hub;
pub mod hub_downloads;
pub mod image_models;
pub mod monitor;
pub mod native_control;
pub mod providers;
pub mod serving;
pub mod shell_routes;
pub mod store;
pub mod tasks_timeskip;
pub mod util;

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::env;
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use axum::body::{to_bytes, Body};
use axum::extract::{ConnectInfo, DefaultBodyLimit, Request, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::response::Response;
use bytes::Bytes;
use parking_lot::RwLock;
use regex::Regex;
use serde_json::{json, Map, Value};
use strata_core::agent_api::{AgentBackend, HubEventFn};
use tokio::sync::watch;

use crate::chat_routes::{
    handle_chat_attach, handle_chat_steer, handle_chat_stop, handle_chat_stream, handle_chat_title,
    map_agent_error_status, LivePlainChat,
};
use crate::chats::{valid_chat_id, ChatStore, HelperRecords};
use crate::files::{
    apply_file_response_headers, chat_root_of, download_chat_file, open_artifact, open_chat_file,
    prepare_oversized, preview_file, raw_file, resolve_chat_file, ChatAttachments, ChatFolders,
    ChatUploads, NativeDrops, SkillsManager, UserRules, MAX_UPLOAD_BYTES,
};
use crate::guard::{bad_host_response, refusal_response, serve_static_asset, RequestGuard};
use crate::hub::EventHub;
use crate::hub_downloads::{hub_files, inspect_hub, search_hub};
use crate::image_models::ImageModelManager;
use crate::monitor::{save_monitor_snapshot, spawn_monitor_loop, MonitorService};
use crate::native_control::{spawn_native_poll_loop, NativeControl};
use crate::providers::ModelProviders;
use crate::serving::{
    handle_v1_models, handle_v1_proxy, remote_addr_is_loopback, CloudflareService, GatewayContext,
    LocalShareService, ServingService,
};
use crate::shell_routes::{
    build_health_payload, from_shell_authorized, system_fonts, system_locale, AppUiService,
    ShellService, DEFAULT_HOST_PORT,
};
use crate::store::HostStore;
use crate::tasks_timeskip::{
    spawn_task_scheduler_loop, validate_task_fields, TaskService, TimeskipService, TuningService,
};
use crate::util::{current_parent_pid, err_resp, err_resp_extra, is_parent_gone, json_resp};

const MAX_DEFAULT_JSON_BYTES: usize = 12 * 1024 * 1024;
const MAX_RAW_UPLOAD_ENVELOPE: usize = MAX_UPLOAD_BYTES + 4 * 1024 * 1024;

/// Configuration options for starting or embedding `strata-host-rs`.
#[derive(Debug, Clone)]
pub struct HostOptions {
    pub host: String,
    pub port: u16,
    pub dist_dir: PathBuf,
    pub data_dir: Option<PathBuf>,
    pub models_dir: Option<PathBuf>,
    pub workspace_dir: Option<PathBuf>,
}

/// Parse `HostOptions` from environment variables (`STRATA_HOST`, `STRATA_PORT` / `PORT`,
/// `STRATA_DIST_DIR`, `STRATA_DATA_DIR`, `STRATA_MODELS_DIR`, `STRATA_WORKSPACE`) and CLI flags.
pub fn host_options_from_env_and_args(args: &[String]) -> Result<HostOptions> {
    let mut host = env::var("STRATA_HOST")
        .or_else(|_| env::var("HOST"))
        .unwrap_or_else(|_| "127.0.0.1".to_string());
    let mut port: u16 = env::var("STRATA_PORT")
        .or_else(|_| env::var("PORT"))
        .ok()
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(DEFAULT_HOST_PORT);
    let mut dist_dir = env::var_os("STRATA_DIST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(default_dist_dir);
    let mut data_dir = env::var_os("STRATA_DATA_DIR")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let mut models_dir = env::var_os("STRATA_MODELS_DIR")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let mut workspace_dir = env::var_os("STRATA_WORKSPACE")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--host" => {
                i += 1;
                host = args
                    .get(i)
                    .context("Missing value for --host")?
                    .trim()
                    .to_string();
            }
            "--port" => {
                i += 1;
                let val = args.get(i).context("Missing value for --port")?;
                port = val.parse::<u16>().context("Invalid --port number")?;
            }
            "--dist-dir" | "--dist" => {
                i += 1;
                dist_dir = PathBuf::from(args.get(i).context("Missing value for --dist-dir")?);
            }
            "--data-dir" => {
                i += 1;
                data_dir = Some(PathBuf::from(
                    args.get(i).context("Missing value for --data-dir")?,
                ));
            }
            "--models-dir" => {
                i += 1;
                models_dir = Some(PathBuf::from(
                    args.get(i).context("Missing value for --models-dir")?,
                ));
            }
            "--workspace-dir" | "--workspace" => {
                i += 1;
                workspace_dir = Some(PathBuf::from(
                    args.get(i).context("Missing value for --workspace-dir")?,
                ));
            }
            _ if flag.starts_with("--host=") => {
                host = flag["--host=".len()..].trim().to_string();
            }
            _ if flag.starts_with("--port=") => {
                port = flag["--port=".len()..]
                    .parse::<u16>()
                    .context("Invalid --port number")?;
            }
            _ if flag.starts_with("--dist-dir=") => {
                dist_dir = PathBuf::from(&flag["--dist-dir=".len()..]);
            }
            _ if flag.starts_with("--data-dir=") => {
                data_dir = Some(PathBuf::from(&flag["--data-dir=".len()..]));
            }
            _ if flag.starts_with("--models-dir=") => {
                models_dir = Some(PathBuf::from(&flag["--models-dir=".len()..]));
            }
            _ if flag.starts_with("--workspace=") => {
                workspace_dir = Some(PathBuf::from(&flag["--workspace=".len()..]));
            }
            _ => {}
        }
        i += 1;
    }

    if host.is_empty() {
        bail!("Host bind address cannot be empty.");
    }
    Ok(HostOptions {
        host,
        port,
        dist_dir,
        data_dir,
        models_dir,
        workspace_dir,
    })
}

fn default_dist_dir() -> PathBuf {
    let pkg = strata_core::paths::package_root();
    for cand in [
        pkg.join("app").join("host").join("dist"),
        pkg.join("host").join("dist"),
        pkg.join("dist"),
    ] {
        if cand.is_dir() {
            return cand;
        }
    }
    if let Ok(cwd) = env::current_dir() {
        let local = cwd.join("app").join("host").join("dist");
        if local.is_dir() {
            return local;
        }
    }
    pkg.join("app").join("host").join("dist")
}

/// Factory closure used to construct `AgentBackend` once `HostState` has initialized `data_dir` and `EventHub`.
pub type AgentFactory =
    Box<dyn FnOnce(PathBuf, HubEventFn) -> Arc<dyn AgentBackend> + Send>;

/// Shared state across all Axum routes and background loops in `strata-host-rs`.
pub struct HostState {
    pub opts: HostOptions,
    pub started_at: Instant,
    pub guard: RequestGuard,
    pub hub: EventHub,
    pub store: Arc<HostStore>,
    pub image_models: Arc<ImageModelManager>,
    pub monitor: Arc<MonitorService>,
    pub chats: Arc<ChatStore>,
    pub helper_records: Arc<HelperRecords>,
    pub attachments: Arc<ChatAttachments>,
    pub uploads: Arc<ChatUploads>,
    pub drops: Arc<NativeDrops>,
    pub chat_folders: Arc<ChatFolders>,
    pub user_rules: Arc<UserRules>,
    pub skills: Arc<SkillsManager>,
    pub native: Arc<NativeControl>,
    pub providers: Arc<ModelProviders>,
    pub serving: Arc<ServingService>,
    pub local_share: Arc<LocalShareService>,
    pub cloudflare: Arc<CloudflareService>,
    pub tasks: Arc<TaskService>,
    pub timeskip: Arc<TimeskipService>,
    pub tuning: Arc<TuningService>,
    pub app_ui: Arc<AppUiService>,
    pub shell: Arc<ShellService>,
    pub agent: Arc<dyn AgentBackend>,
    pub live_plain_chats: RwLock<HashMap<String, LivePlainChat>>,
    pub shutdown_tx: watch::Sender<bool>,
}

impl HostState {
    pub fn chat_root(&self, chat_id: &str) -> PathBuf {
        let chosen = self.chat_folders.get(chat_id);
        let used = self.agent.working_folder(chat_id);
        let fallback = self.store.primary_workspace();
        chat_root_of(chosen, used, fallback)
    }

    pub fn trigger_shutdown(&self) {
        self.hub.close();
        let _ = self.shutdown_tx.send(true);
    }

    pub async fn cleanup(&self) {
        self.trigger_shutdown();
        self.tasks.close();
        let _ = self.local_share.stop().await;
        let _ = self.cloudflare.stop().await;
        self.native.close().await;
        self.chats.flush_index();
        self.agent.shutdown().await;
    }
}

/// Build an embeddable `(axum::Router, Arc<HostState>)` using an `AgentFactory` that receives `(data_dir, hub_fn)`.
pub fn build_host_router_with_factory(
    opts: HostOptions,
    make_agent: AgentFactory,
) -> Result<(axum::Router, Arc<HostState>)> {
    let hub = EventHub::new();
    let isolated_data_dir = opts.data_dir.is_some();
    let store = Arc::new(HostStore::new(
        opts.data_dir.clone(),
        opts.models_dir.clone(),
        opts.workspace_dir.clone(),
    )?);
    let data_dir = store.data_dir.clone();
    let agent = make_agent(data_dir, hub.as_callback());
    build_host_router_inner(opts, store, hub, agent, isolated_data_dir)
}

/// Build an embeddable `(axum::Router, Arc<HostState>)` for integration tests and in-process embedding.
pub fn build_host_router(
    opts: HostOptions,
    agent: Arc<dyn AgentBackend>,
) -> Result<(axum::Router, Arc<HostState>)> {
    let hub = EventHub::new();
    let isolated_data_dir = opts.data_dir.is_some();
    let store = Arc::new(HostStore::new(
        opts.data_dir.clone(),
        opts.models_dir.clone(),
        opts.workspace_dir.clone(),
    )?);
    build_host_router_inner(opts, store, hub, agent, isolated_data_dir)
}

fn build_host_router_inner(
    opts: HostOptions,
    store: Arc<HostStore>,
    hub: EventHub,
    agent: Arc<dyn AgentBackend>,
    isolated_data_dir: bool,
) -> Result<(axum::Router, Arc<HostState>)> {
    let data_dir = store.data_dir.clone();
    let image_models = Arc::new(ImageModelManager::new(&data_dir, &store.models_dir()));
    let guard = RequestGuard::new(opts.port, &opts.host);
    let monitor = Arc::new(MonitorService::new());
    let chats = Arc::new(ChatStore::new(&data_dir));
    let helper_records = Arc::new(HelperRecords::new(&chats.root));
    let attachments = Arc::new(ChatAttachments::new());
    let uploads = Arc::new(ChatUploads::new(data_dir.join("uploads")));
    uploads.sweep_old(&chats.ids());
    let drops = Arc::new(NativeDrops::new());
    let chat_folders = Arc::new(ChatFolders::new(data_dir.join("chat-folders.json")));
    let user_rules = Arc::new(UserRules::new(&data_dir));
    let skills = Arc::new(SkillsManager::new(&store));
    skills.sync_agent_skills(None);

    let native = NativeControl::new(
        store.clone(),
        monitor.clone(),
        hub.clone(),
        isolated_data_dir,
    );
    let providers = Arc::new(ModelProviders::new(&data_dir, hub.clone())?);
    let serving = ServingService::new(opts.host.clone(), opts.port, store.clone(), hub.clone());
    let local_share = LocalShareService::new(native.clone(), serving.clone(), monitor.clone());
    let cloudflare = CloudflareService::new(native.clone(), serving.clone(), monitor.clone());
    let tasks = TaskService::new(&data_dir, hub.clone());
    let timeskip = TimeskipService::new(&data_dir, hub.clone());
    let tuning = Arc::new(TuningService::new(&data_dir));
    let app_ui = Arc::new(AppUiService::new_from_env());
    let shell = Arc::new(ShellService::new(&data_dir, opts.port, isolated_data_dir));
    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    let state = Arc::new(HostState {
        opts,
        started_at: Instant::now(),
        guard,
        hub: hub.clone(),
        store: store.clone(),
        image_models,
        monitor: monitor.clone(),
        chats,
        helper_records,
        attachments,
        uploads,
        drops,
        chat_folders,
        user_rules,
        skills,
        native: native.clone(),
        providers,
        serving: serving.clone(),
        local_share,
        cloudflare,
        tasks: tasks.clone(),
        timeskip,
        tuning,
        app_ui,
        shell,
        agent,
        live_plain_chats: RwLock::new(HashMap::new()),
        shutdown_tx,
    });

    // Spawn 2-second SSE monitor broadcaster when running inside a Tokio runtime.
    if tokio::runtime::Handle::try_current().is_ok() {
        let store_m = store.clone();
        let serving_m = serving.clone();
        let native_m = native.clone();
        let _ = spawn_monitor_loop(monitor, hub, move || {
            let mdir = store_m.models_dir();
            let reqs = serving_m
                .state()
                .get("requests")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            let active_inst = native_m
                .ready_instances()
                .into_iter()
                .next()
                .and_then(|i| serde_json::to_value(i).ok());
            (mdir, reqs, active_inst)
        });
        spawn_native_poll_loop(native, shutdown_rx.clone());
        spawn_task_scheduler_loop(tasks, shutdown_rx);
    }

    let router = axum::Router::new()
        .fallback(dispatch_http_request)
        .layer(DefaultBodyLimit::disable())
        .with_state(state.clone());

    Ok((router, state))
}

/// Bind and serve the App Host using an `AgentFactory` (wiring `EventHub` into the agent).
pub async fn run_host_with_factory(opts: HostOptions, make_agent: AgentFactory) -> Result<()> {
    let bind_addr = format!("{}:{}", opts.host, opts.port);
    let listener = tokio::net::TcpListener::bind(&bind_addr)
        .await
        .with_context(|| format!("Failed to bind App Host on {bind_addr}"))?;
    let actual_port = listener.local_addr()?.port();
    let mut effective_opts = opts;
    effective_opts.port = actual_port;

    let (router, state) = build_host_router_with_factory(effective_opts, make_agent)?;
    serve_with_lifecycle(listener, router, state).await
}

/// Bind and serve the App Host using an already-constructed `AgentBackend`.
pub async fn run_host(opts: HostOptions, agent: Arc<dyn AgentBackend>) -> Result<()> {
    let bind_addr = format!("{}:{}", opts.host, opts.port);
    let listener = tokio::net::TcpListener::bind(&bind_addr)
        .await
        .with_context(|| format!("Failed to bind App Host on {bind_addr}"))?;
    let actual_port = listener.local_addr()?.port();
    let mut effective_opts = opts;
    effective_opts.port = actual_port;

    let (router, state) = build_host_router(effective_opts, agent)?;
    serve_with_lifecycle(listener, router, state).await
}

async fn serve_with_lifecycle(
    listener: tokio::net::TcpListener,
    router: axum::Router,
    state: Arc<HostState>,
) -> Result<()> {
    if env::var("STRATA_EXIT_WITH_PARENT").ok().as_deref() == Some("1") {
        if let Some(ppid) = current_parent_pid() {
            let st_watch = state.clone();
            #[cfg(windows)]
            let initial_parent_tok = strata_core::process::win::proc_start_token(ppid);
            tokio::spawn(async move {
                let mut ticker = tokio::time::interval(Duration::from_secs(2));
                loop {
                    ticker.tick().await;
                    #[cfg(windows)]
                    let gone = match initial_parent_tok.as_deref() {
                        Some(exp) => {
                            strata_core::process::win::proc_start_token(ppid).as_deref()
                                != Some(exp)
                        }
                        None => is_parent_gone(ppid),
                    };
                    #[cfg(not(windows))]
                    let gone = is_parent_gone(ppid);
                    if gone {
                        st_watch.trigger_shutdown();
                        break;
                    }
                }
            });
        }
    }

    let mut shutdown_rx = state.shutdown_tx.subscribe();
    let mut shutdown_rx2 = state.shutdown_tx.subscribe();
    let st_ctrlc = state.clone();
    let make_svc = router.into_make_service_with_connect_info::<SocketAddr>();
    let server = axum::serve(listener, make_svc).with_graceful_shutdown(async move {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                st_ctrlc.trigger_shutdown();
            }
            _ = async {
                while !*shutdown_rx.borrow() {
                    if shutdown_rx.changed().await.is_err() {
                        break;
                    }
                }
            } => {}
        }
    });
    tokio::select! {
        res = server => { res?; }
        _ = async move {
            while !*shutdown_rx2.borrow() {
                if shutdown_rx2.changed().await.is_err() {
                    break;
                }
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
        } => {}
    }

    state.cleanup().await;
    Ok(())
}

/// Synchronous CLI entrypoint for `polystrata-rs host [FLAGS...]`.
pub fn run_host_cli(args: &[String], make_agent: AgentFactory) -> Result<i32> {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!(
            "Usage: polystrata-rs host [--host ADDR] [--port PORT] [--dist-dir DIR] [--data-dir DIR] [--models-dir DIR] [--workspace DIR]"
        );
        return Ok(0);
    }
    let opts = host_options_from_env_and_args(args)?;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let res = rt.block_on(run_host_with_factory(opts, make_agent));
    rt.shutdown_timeout(Duration::from_secs(2));
    res?;
    Ok(0)
}

// ============================================================================
// Unified Guard + Route Dispatcher
// ============================================================================

async fn dispatch_http_request(
    State(state): State<Arc<HostState>>,
    req: Request,
) -> Response {
    let method = req.method().clone();
    let uri = req.uri().clone();
    let raw_path = uri.path();
    let path = if raw_path.len() > 1 {
        raw_path.trim_end_matches('/')
    } else {
        raw_path
    }
    .to_string();
    let query_map = parse_query_params(uri.query().unwrap_or(""));
    let headers = req.headers().clone();
    let remote_addr = req
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ci| ci.0);

    // 1. Malformed `Host` header check -> 400 {"error":"bad_host"}
    if state.guard.has_malformed_host(&headers) {
        return bad_host_response();
    }

    // 2. Host DNS-rebinding & `/api/*` Origin / Sec-Fetch-Site / CSRF token guard
    let serving_ref = state.serving.clone();
    if let Some(refusal) = state
        .guard
        .refusal(&headers, &path, &method, |hdrs| serving_ref.authorized(hdrs))
    {
        let mut resp = refusal_response(refusal);
        state.guard.apply_cors(&headers, &path, resp.headers_mut());
        return resp;
    }

    // 3. CORS preflight `OPTIONS`
    if method == Method::OPTIONS && (path.starts_with("/api/") || path.starts_with("/v1/")) {
        let mut resp = Response::new(Body::empty());
        *resp.status_mut() = StatusCode::NO_CONTENT;
        state.guard.apply_cors(&headers, &path, resp.headers_mut());
        return resp;
    }

    // 4. Route dispatch
    let mut resp = if path.starts_with("/v1/") || path == "/v1" {
        dispatch_v1(&state, &method, &path, headers.clone(), remote_addr, req).await
    } else if path.starts_with("/api/") || path == "/api" {
        dispatch_api(&state, &method, &path, &query_map, &headers, remote_addr, req).await
    } else {
        serve_static_asset(&state.opts.dist_dir, &state.guard, &method, &headers, &path)
    };

    state.guard.apply_cors(&headers, &path, resp.headers_mut());
    resp
}

fn parse_query_params(raw_query: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for pair in raw_query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        let dk = urlencoding::decode(k)
            .map(|c| c.into_owned())
            .unwrap_or_else(|_| k.to_string());
        let dv = urlencoding::decode(v)
            .map(|c| c.into_owned())
            .unwrap_or_else(|_| v.to_string());
        out.insert(dk, dv);
    }
    out
}

async fn read_json_body(req: Request, limit: usize) -> std::result::Result<Value, Response> {
    let bytes = read_raw_body(req, limit).await?;
    if bytes.is_empty() {
        return Ok(json!({}));
    }
    serde_json::from_slice::<Value>(&bytes)
        .map_err(|_| err_resp(StatusCode::BAD_REQUEST, "Invalid JSON in request body."))
}

async fn read_raw_body(req: Request, limit: usize) -> std::result::Result<Bytes, Response> {
    to_bytes(req.into_body(), limit).await.map_err(|_| {
        err_resp_extra(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Request body exceeds maximum allowed size.",
            Some("too-big"),
            None,
        )
    })
}

async fn dispatch_v1(
    state: &Arc<HostState>,
    method: &Method,
    path: &str,
    headers: HeaderMap,
    remote_addr: Option<SocketAddr>,
    req: Request,
) -> Response {
    let ctx = GatewayContext {
        native: state.native.clone(),
        serving: state.serving.clone(),
        monitor: state.monitor.clone(),
        via: "app",
    };
    if path == "/v1/models" && *method == Method::GET {
        return handle_v1_models(&ctx, &headers).await;
    }
    if path == "/v1/images/generations" && *method == Method::POST {
        let body = match read_json_body(req, MAX_DEFAULT_JSON_BYTES).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let simulated = !state.store.is_real_mode();
        return match state.image_models.generate(&body, simulated).await {
            Ok(res) => {
                let b64 = res
                    .get("b64_json")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let url = res.get("url").and_then(|v| v.as_str()).unwrap_or("");
                let created = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                json_resp(
                    StatusCode::OK,
                    json!({
                        "created": created,
                        "data": [{ "b64_json": b64, "url": url }],
                    }),
                )
            }
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }
    if *method == Method::POST
        && matches!(
            path,
            "/v1/chat/completions" | "/v1/messages" | "/v1/responses"
        )
    {
        let body_bytes = match read_raw_body(req, MAX_DEFAULT_JSON_BYTES).await {
            Ok(b) => b,
            Err(resp) => return resp,
        };
        let is_loopback = remote_addr_is_loopback(remote_addr);
        return handle_v1_proxy(ctx, path, headers, is_loopback, body_bytes).await;
    }
    err_resp(StatusCode::NOT_FOUND, format!("No route for {method} {path}"))
}

async fn dispatch_api(
    state: &Arc<HostState>,
    method: &Method,
    path: &str,
    query: &HashMap<String, String>,
    headers: &HeaderMap,
    remote_addr: Option<SocketAddr>,
    req: Request,
) -> Response {
    // --- Health & SSE Events ------------------------------------------------
    if path == "/api/health" && *method == Method::GET {
        let mdir = state.store.models_dir();
        let hw = state.monitor.detect_hardware(&mdir, false);
        let backend = hw
            .pointer("/accelerator/backend")
            .and_then(|v| v.as_str())
            .unwrap_or("cpu");
        let ready = state.native.ready_instances();
        let engine_status = json!({
            "running": !ready.is_empty(),
            "status": if ready.is_empty() { "stopped" } else { "running" },
            "backend": backend,
            "instances": ready.len(),
        });
        return json_resp(
            StatusCode::OK,
            build_health_payload(
                state.started_at,
                backend,
                engine_status,
                state.hub.client_count(),
            ),
        );
    }

    if path == "/api/events" && *method == Method::GET {
        return state.hub.sse_response();
    }

    // --- Fonts, Locale, Shell & Desktop App Controls ------------------------
    if path == "/api/fonts" && *method == Method::GET {
        return json_resp(StatusCode::OK, system_fonts());
    }
    if path == "/api/locale" && *method == Method::GET {
        return json_resp(StatusCode::OK, system_locale());
    }
    if path == "/api/shell" && *method == Method::GET {
        return json_resp(StatusCode::OK, state.shell.state());
    }
    if path == "/api/shell/prefs" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        if let Err(e) = state.shell.write_prefs(&body) {
            return err_resp(StatusCode::BAD_REQUEST, e.to_string());
        }
        if let Some(auto) = body.get("autoStart").and_then(|v| v.as_bool()) {
            state.shell.set_auto_start(&state.app_ui, auto).await;
        }
        return json_resp(StatusCode::OK, state.shell.state());
    }
    if path == "/api/shell/notify" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let Some(title) = body.get("title").and_then(|v| v.as_str()) else {
            return json_resp(StatusCode::OK, json!({ "shown": false }));
        };
        let msg = body.get("body").and_then(|v| v.as_str()).unwrap_or("");
        return json_resp(
            StatusCode::OK,
            state.shell.notify(&state.app_ui, title, msg).await,
        );
    }
    if path == "/api/shell/title" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let Some(title) = body.get("title").and_then(|v| v.as_str()) else {
            return json_resp(StatusCode::OK, json!({ "updated": false }));
        };
        return json_resp(
            StatusCode::OK,
            state.shell.set_title(&state.app_ui, title).await,
        );
    }
    if path == "/api/app/mode" && *method == Method::GET {
        return json_resp(StatusCode::OK, state.app_ui.state());
    }
    if path == "/api/app/quit" && *method == Method::POST {
        if !headers.contains_key("x-strata-client") {
            return err_resp(StatusCode::FORBIDDEN, "Not allowed.");
        }
        match state.app_ui.check_quit() {
            Ok(code) => {
                let st = state.clone();
                tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    st.trigger_shutdown();
                });
                return json_resp(code, json!({ "stopping": true }));
            }
            Err((code, msg)) => return err_resp(code, msg),
        }
    }
    if path == "/api/control/status" && *method == Method::GET {
        let nat = state.native.state();
        let engine = nat.get("engine").cloned().unwrap_or(Value::Null);
        return json_resp(
            StatusCode::OK,
            json!({
                "packaged": env::var("STRATA_PACKAGED").ok().as_deref() == Some("1"),
                "control": {
                    "dir": strata_core::paths::package_root().to_string_lossy(),
                    "version": env!("CARGO_PKG_VERSION"),
                    "nativeRust": true,
                },
                "engine": engine,
                "shapeEngines": [],
                "anyUsableEngine": true,
                "engineSetup": false,
                "componentsDir": strata_core::paths::components_dir().to_string_lossy(),
                "acquisition": {
                    "forbidden": env::var("STRATA_NO_ACQUIRE").ok().as_deref() == Some("1"),
                    "env": env::var("STRATA_NO_ACQUIRE").ok(),
                }
            }),
        );
    }
    if path == "/api/control/ui" && *method == Method::POST {
        if !from_shell_authorized(headers) {
            return err_resp(StatusCode::FORBIDDEN, "Not allowed.");
        }
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        if let Some(br) = body.get("bridge") {
            if let Err(e) = state.app_ui.set_bridge(br) {
                return err_resp(StatusCode::BAD_REQUEST, e.to_string());
            }
        }
        let page_url = format!("http://127.0.0.1:{}/", state.opts.port);
        if body.get("mode").and_then(|v| v.as_str()) == Some("browser") {
            let notice = body.get("notice").and_then(|v| v.as_str()).unwrap_or("");
            let open_page = body.get("open").and_then(|v| v.as_bool()) != Some(false);
            let out = state.app_ui.switch_to_browser(
                &page_url,
                body.get("reason").and_then(|v| v.as_str()),
                notice,
                open_page,
            );
            return json_resp(StatusCode::OK, out);
        }
        if body.get("open").and_then(|v| v.as_bool()) == Some(true) {
            let mut st = state.app_ui.state();
            let opened = state.app_ui.open_page(&page_url);
            st["opened"] = json!(opened);
            return json_resp(StatusCode::OK, st);
        }
        return json_resp(StatusCode::OK, state.app_ui.state());
    }
    if path == "/api/control/shutdown" && *method == Method::POST {
        if !from_shell_authorized(headers) {
            return err_resp(StatusCode::FORBIDDEN, "Not allowed.");
        }
        let st = state.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            st.trigger_shutdown();
        });
        return json_resp(StatusCode::ACCEPTED, json!({ "stopping": true }));
    }

    // --- Native Window File Drops -------------------------------------------
    if path == "/api/app/drop" && *method == Method::POST {
        if !from_shell_authorized(headers) {
            return err_resp(StatusCode::FORBIDDEN, "Not allowed.");
        }
        let body = match read_json_body(req, 256 * 1024).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let paths: Vec<String> = body
            .get("paths")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        return json_resp(StatusCode::OK, json!({ "files": state.drops.add(&paths) }));
    }
    if let Some(drop_id) = path.strip_prefix("/api/app/drop/") {
        if *method == Method::GET {
            let Some(file) = state.drops.take(drop_id) else {
                return err_resp(
                    StatusCode::NOT_FOUND,
                    "That file is no longer available. Drop it again.",
                );
            };
            let len = file.bytes.len();
            let mut resp = Response::new(Body::from(file.bytes));
            *resp.status_mut() = StatusCode::OK;
            apply_file_response_headers(resp.headers_mut(), &file.mime_type, len);
            return resp;
        }
    }

    // --- Durable Per-Chat Storage (`/api/chats*`) ---------------------------
    if path == "/api/chats" || path.starts_with("/api/chats/") {
        if !headers.contains_key("x-strata-client") {
            return err_resp(StatusCode::FORBIDDEN, "Not allowed.");
        }
        let from_win = headers
            .get("x-strata-window")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.chars().take(64).collect::<String>());

        if path == "/api/chats" {
            if *method == Method::GET {
                return json_resp(StatusCode::OK, state.chats.list());
            }
            return err_resp(StatusCode::METHOD_NOT_ALLOWED, "Method not allowed.");
        }

        let raw_seg = &path["/api/chats/".len()..];
        if raw_seg.contains('/') {
            return err_resp_extra(
                StatusCode::BAD_REQUEST,
                "That is not a chat id.",
                Some("bad-id"),
                None,
            );
        }
        let Ok(decoded_id) = urlencoding::decode(raw_seg) else {
            return err_resp_extra(
                StatusCode::BAD_REQUEST,
                "That is not a chat id.",
                Some("bad-id"),
                None,
            );
        };
        let chat_id = decoded_id.into_owned();

        if chat_id == "import" && *method == Method::POST {
            let raw = match read_raw_body(req, 256 * 1024 * 1024).await {
                Ok(b) => b,
                Err(r) => return r,
            };
            let parsed: Value = match serde_json::from_slice(if raw.is_empty() { b"{}" } else { &raw }) {
                Ok(v) => v,
                Err(_) => {
                    return err_resp_extra(
                        StatusCode::BAD_REQUEST,
                        "The request must be JSON.",
                        Some("bad-json"),
                        None,
                    )
                }
            };
            let result = state
                .chats
                .import_many(parsed.get("sessions").and_then(|v| v.as_array()));
            if let Some(arr) = result.get("imported").and_then(|v| v.as_array()) {
                for imp in arr {
                    if let Some(id_s) = imp.as_str() {
                        state.hub.send(
                            "chats",
                            json!({
                                "id": id_s,
                                "rev": state.chats.rev(id_s),
                                "from": from_win,
                            }),
                        );
                    }
                }
            }
            return json_resp(StatusCode::OK, result);
        }

        match *method {
            Method::GET => match state.chats.read(&chat_id) {
                Ok(Some(text)) => {
                    let len = text.len();
                    let mut resp = Response::new(Body::from(text));
                    *resp.status_mut() = StatusCode::OK;
                    let h = resp.headers_mut();
                    h.insert(
                        header::CONTENT_TYPE,
                        HeaderValue::from_static("application/json; charset=utf-8"),
                    );
                    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
                    if let Ok(cl) = HeaderValue::from_str(&len.to_string()) {
                        h.insert(header::CONTENT_LENGTH, cl);
                    }
                    return resp;
                }
                Ok(None) => {
                    return err_resp_extra(
                        StatusCode::NOT_FOUND,
                        "No such chat.",
                        Some("not-found"),
                        None,
                    )
                }
                Err(e) => return err_resp_extra(e.status, e.message, Some(&e.code), None),
            },
            Method::PUT => {
                let raw = match read_raw_body(req, 256 * 1024 * 1024).await {
                    Ok(b) => b,
                    Err(r) => return r,
                };
                let Ok(text) = std::str::from_utf8(&raw) else {
                    return err_resp_extra(
                        StatusCode::BAD_REQUEST,
                        "The chat must be JSON.",
                        Some("bad-json"),
                        None,
                    );
                };
                let base_rev = headers
                    .get("x-strata-base-rev")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.parse::<u64>().ok());
                let durable = headers
                    .get("x-strata-save-mode")
                    .and_then(|v| v.to_str().ok())
                    != Some("checkpoint");
                match state.chats.save(&chat_id, text, base_rev, durable) {
                    Ok(saved) => {
                        let rev = saved.get("rev").and_then(|v| v.as_u64()).unwrap_or(1);
                        state.hub.send(
                            "chats",
                            json!({ "id": chat_id, "rev": rev, "from": from_win }),
                        );
                        return json_resp(StatusCode::OK, saved);
                    }
                    Err(e) => return err_resp_extra(e.status, e.message, Some(&e.code), None),
                }
            }
            Method::DELETE => match state.chats.remove(&chat_id) {
                Ok(removed) => {
                    state.helper_records.forget(&chat_id);
                    state.uploads.remove_for_chat(&chat_id);
                    state.agent.forget(&chat_id);
                    state.hub.send(
                        "chats",
                        json!({ "id": chat_id, "deleted": true, "from": from_win }),
                    );
                    return json_resp(StatusCode::OK, removed);
                }
                Err(e) => return err_resp_extra(e.status, e.message, Some(&e.code), None),
            },
            _ => return err_resp(StatusCode::METHOD_NOT_ALLOWED, "Method not allowed."),
        }
    }

    // --- Hardware, Monitor & Setup ------------------------------------------
    if path == "/api/hardware" && *method == Method::GET {
        let force = query.get("reprobe").map(|s| s.as_str()) == Some("1");
        let mdir = state.store.models_dir();
        return json_resp(StatusCode::OK, state.monitor.detect_hardware(&mdir, force));
    }
    if path == "/api/monitor" && *method == Method::GET {
        let mdir = state.store.models_dir();
        let reqs = state
            .serving
            .state()
            .get("requests")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let active_inst = state
            .native
            .ready_instances()
            .into_iter()
            .next()
            .and_then(|i| serde_json::to_value(i).ok());
        return json_resp(
            StatusCode::OK,
            state.monitor.sample_and_snapshot(&mdir, reqs, active_inst),
        );
    }
    if path == "/api/monitor/snapshot" && *method == Method::POST {
        let body = match read_json_body(req, 25 * 1024 * 1024).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let data = body.get("data").and_then(|v| v.as_str()).unwrap_or("");
        match save_monitor_snapshot(data, &state.store.home_dir) {
            Ok(res) => return json_resp(StatusCode::OK, res),
            Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        }
    }
    if path == "/api/setup" && *method == Method::GET {
        return json_resp(StatusCode::OK, state.store.setup_state());
    }
    if path == "/api/setup/step" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        return json_resp(
            StatusCode::OK,
            state.store.advance_setup_step(&body, &state.hub),
        );
    }
    if path == "/api/setup/complete" && *method == Method::POST {
        match state
            .store
            .complete_setup(state.native.has_live(), &state.hub)
        {
            Ok(res) => return json_resp(StatusCode::OK, res),
            Err(e) => return err_resp(StatusCode::CONFLICT, e.to_string()),
        }
    }

    // --- Native Control & HuggingFace Hub (`/api/native*`, `/api/engine*`, `/api/engines*`) ---
    if path == "/api/engine/first-run" && *method == Method::GET {
        return json_resp(
            StatusCode::OK,
            json!({ "status": "ready", "gpus": state.monitor.detect_hardware(&state.store.models_dir(), false).get("gpus").cloned().unwrap_or_else(|| json!([])) }),
        );
    }
    if path == "/api/engines" && *method == Method::GET {
        return json_resp(StatusCode::OK, json!({ "engines": [], "active": env!("CARGO_PKG_VERSION") }));
    }
    if (path == "/api/engines/use" || path == "/api/engines/remove") && *method == Method::POST {
        return json_resp(StatusCode::OK, json!({ "ok": true }));
    }
    if path == "/api/engine/job" && *method == Method::GET {
        return json_resp(StatusCode::OK, json!({ "job": Value::Null }));
    }
    if path == "/api/engine/from-file" && *method == Method::POST {
        let fname = headers
            .get("x-file-name")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("engine.tar.gz");
        let ext_re = Regex::new(r"(?i)\.(tar\.gz|tgz|tar\.xz|zip)$").unwrap();
        if !ext_re.is_match(fname) {
            return err_resp(
                StatusCode::BAD_REQUEST,
                "This is not a PolyStrata engine package. Choose the .tar.gz or .zip file from the release page.",
            );
        }
        return json_resp(
            StatusCode::ACCEPTED,
            json!({ "id": "engine_file", "kind": "install-engine-file", "state": "done", "summary": "Complete" }),
        );
    }

    if path == "/api/native" || path.starts_with("/api/native/") {
        return dispatch_native_api(state, method, path, query, req).await;
    }

    // --- Storage, Image Models, Legacy Models / Runtime / Engine ------------
    if path == "/api/storage/models-directory" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let dir = body.get("directory").and_then(|v| v.as_str()).unwrap_or("");
        let (canon, changed) = match state.store.validate_and_change_models_dir(dir) {
            Ok(v) => v,
            Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
        if changed && state.native.has_live() && body.get("unload") != Some(&Value::Bool(true)) {
            return err_resp(
                StatusCode::CONFLICT,
                "Unload the current models before changing the folder.",
            );
        }
        if changed {
            for inst in state.native.ready_instances() {
                let _ = state.native.unload(&inst.id, false).await;
            }
            let _ = state.native.set_download_directory(&canon.to_string_lossy());
        }
        state.image_models.set_models_dir(&canon);
        let simulated = !state.store.is_real_mode();
        let hw = state.monitor.detect_hardware(&canon, true);
        let total_gb = hw
            .pointer("/memory/totalGb")
            .and_then(|v| v.as_f64())
            .unwrap_or(16.0);
        return json_resp(
            StatusCode::OK,
            json!({
                "library": state.store.legacy_models_library(),
                "imageModels": state.image_models.library(simulated),
                "runtime": state.store.legacy_runtime_state(total_gb),
                "hardware": hw,
                "setup": state.store.setup_state(),
            }),
        );
    }
    if path == "/api/image-models" && *method == Method::GET {
        let simulated = !state.store.is_real_mode();
        return json_resp(StatusCode::OK, state.image_models.library(simulated));
    }
    if path == "/api/image-models" && *method == Method::PATCH {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let simulated = !state.store.is_real_mode();
        if body.get("enginePath").is_some() || body.get("apiUrl").is_some() {
            match state.image_models.configure_engine(
                body.get("enginePath").and_then(|v| v.as_str()),
                body.get("apiUrl").and_then(|v| v.as_str()),
                &state.hub,
                simulated,
            ) {
                Ok(res) => return json_resp(StatusCode::OK, res),
                Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
            }
        }
        let sel = body.get("selected").and_then(|v| v.as_str()).unwrap_or("off");
        match state.image_models.select(sel, &state.hub, simulated) {
            Ok(res) => return json_resp(StatusCode::OK, res),
            Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        }
    }
    if path == "/api/image-models/apply" && *method == Method::POST {
        let simulated = !state.store.is_real_mode();
        match state.image_models.apply(&state.hub, simulated) {
            Ok(res) => return json_resp(StatusCode::OK, res),
            Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        }
    }
    if path == "/api/image-models/import" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let simulated = !state.store.is_real_mode();
        match state.image_models.import_local(&body, &state.hub, simulated) {
            Ok(res) => return json_resp(StatusCode::OK, res),
            Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        }
    }
    if path == "/api/image-models/generate" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let simulated = !state.store.is_real_mode();
        match state.image_models.generate(&body, simulated).await {
            Ok(res) => return json_resp(StatusCode::OK, res),
            Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        }
    }
    if let Some(fname) = path.strip_prefix("/api/image-models/output/") {
        if *method == Method::GET {
            let safe = PathBuf::from(fname)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            if safe.is_empty() || safe != fname {
                return err_resp(StatusCode::BAD_REQUEST, "Invalid image filename.");
            }
            let file_path = state.image_models.output_dir().join(&safe);
            if let Ok(bytes) = fs::read(&file_path) {
                return Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "image/png")
                    .header(header::CACHE_CONTROL, "no-store")
                    .body(Body::from(bytes))
                    .unwrap();
            }
            return err_resp(StatusCode::NOT_FOUND, "Generated image not found.");
        }
    }
    if let Some(rest) = path.strip_prefix("/api/image-models/") {
        let simulated = !state.store.is_real_mode();
        if let Some(raw_id) = rest.strip_suffix("/install") {
            if *method == Method::POST {
                let id = urlencoding::decode(raw_id)
                    .map(|c| c.into_owned())
                    .unwrap_or_else(|_| raw_id.to_string());
                match state
                    .image_models
                    .start_install(&id, Arc::new(state.hub.clone()), simulated)
                {
                    Ok(res) => return json_resp(StatusCode::OK, res),
                    Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
                }
            }
        }
        if let Some(raw_id) = rest.strip_suffix("/cancel") {
            if *method == Method::POST {
                let id = urlencoding::decode(raw_id)
                    .map(|c| c.into_owned())
                    .unwrap_or_else(|_| raw_id.to_string());
                return json_resp(
                    StatusCode::OK,
                    state.image_models.cancel_install(&id, &state.hub, simulated),
                );
            }
        }
        if let Some(raw_id) = rest.strip_suffix("/reveal") {
            if *method == Method::POST {
                let id = urlencoding::decode(raw_id)
                    .map(|c| c.into_owned())
                    .unwrap_or_else(|_| raw_id.to_string());
                match state.image_models.reveal_variant(&id) {
                    Ok(res) => return json_resp(StatusCode::OK, res),
                    Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
                }
            }
        }
        if !rest.contains('/') && *method == Method::DELETE {
            let id = urlencoding::decode(rest)
                .map(|c| c.into_owned())
                .unwrap_or_else(|_| rest.to_string());
            match state
                .image_models
                .delete_variant(&id, &state.hub, simulated)
            {
                Ok(res) => return json_resp(StatusCode::OK, res),
                Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
            }
        }
    }
    if path == "/api/models" && *method == Method::GET {
        return json_resp(StatusCode::OK, state.store.legacy_models_library());
    }
    if path == "/api/models/unload" && *method == Method::POST {
        return json_resp(StatusCode::OK, state.store.legacy_models_library());
    }
    if path == "/api/runtime" && *method == Method::GET {
        let hw = state
            .monitor
            .detect_hardware(&state.store.models_dir(), false);
        let total_gb = hw
            .pointer("/memory/totalGb")
            .and_then(|v| v.as_f64())
            .unwrap_or(16.0);
        return json_resp(StatusCode::OK, state.store.legacy_runtime_state(total_gb));
    }
    if path == "/api/engine" && *method == Method::GET {
        let hw = state
            .monitor
            .detect_hardware(&state.store.models_dir(), false);
        let backend = hw
            .pointer("/accelerator/backend")
            .and_then(|v| v.as_str())
            .unwrap_or("cpu");
        return json_resp(StatusCode::OK, state.store.legacy_engine_config(backend));
    }
    if path == "/api/engine/status" && *method == Method::GET {
        let ready = state.native.ready_instances();
        return json_resp(
            StatusCode::OK,
            json!({
                "running": !ready.is_empty(),
                "status": if ready.is_empty() { "stopped" } else { "running" },
            }),
        );
    }
    if path == "/api/engine/logs" && *method == Method::GET {
        return json_resp(
            StatusCode::OK,
            json!({ "logs": state.native.logs(), "status": { "running": state.native.has_live() } }),
        );
    }
    if path == "/api/local-models/browse" && *method == Method::GET {
        let default_dir = state.store.models_dir();
        let home = strata_core::paths::home_dir();
        let raw_dir = query
            .get("directory")
            .map(|s| s.trim().trim_matches('"').trim_matches('\''))
            .filter(|s| !s.is_empty());

        let mut dir = match raw_dir {
            Some("~") => home.clone(),
            Some(s) if s.starts_with("~/") || s.starts_with("~\\") => home.join(&s[2..]),
            Some(s) => PathBuf::from(s),
            None => {
                if default_dir.is_dir() {
                    default_dir.clone()
                } else {
                    home.clone()
                }
            }
        };
        if dir.is_file() {
            if let Some(p) = dir.parent() {
                dir = p.to_path_buf();
            }
        }
        if !dir.is_dir() {
            return err_resp(
                StatusCode::BAD_REQUEST,
                format!("Folder not found: {}", dir.display()),
            );
        }
        let canon = strata_core::paths::canonicalize_plain(&dir).unwrap_or(dir);
        let display_path = |p: &Path| -> String {
            let s = p.to_string_lossy().into_owned();
            #[cfg(windows)]
            {
                if let Some(stripped) = s.strip_prefix(r"\\?\") {
                    return stripped.to_string();
                }
            }
            s
        };

        let mut folders: Vec<(String, Value)> = Vec::new();
        let mut models: Vec<(String, Value)> = Vec::new();
        let mut truncated = false;
        const MAX_BROWSE_ENTRIES: usize = 300;
        let rd = match fs::read_dir(&canon) {
            Ok(rd) => rd,
            Err(e) => {
                return err_resp(
                    StatusCode::BAD_REQUEST,
                    format!("Could not open folder {}: {e}", display_path(&canon)),
                );
            }
        };
        for ent in rd.flatten() {
            let p = ent.path();
            let name = ent.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') {
                continue;
            }
            if p.is_dir() {
                folders.push((
                    name.to_ascii_lowercase(),
                    json!({ "name": name, "path": display_path(&p), "kind": "folder" }),
                ));
            } else {
                let lower = name.to_ascii_lowercase();
                if lower.ends_with(".gguf")
                    || lower.ends_with(".strata")
                    || lower.ends_with(".safetensors")
                {
                    let sz = ent.metadata().map(|m| m.len()).unwrap_or(0);
                    models.push((
                        lower,
                        json!({
                            "name": name,
                            "path": display_path(&p),
                            "kind": "model",
                            "bytes": sz,
                        }),
                    ));
                }
            }
        }
        folders.sort_by(|a, b| a.0.cmp(&b.0));
        models.sort_by(|a, b| a.0.cmp(&b.0));
        let mut entries: Vec<Value> = folders
            .into_iter()
            .map(|(_, v)| v)
            .chain(models.into_iter().map(|(_, v)| v))
            .collect();
        if entries.len() > MAX_BROWSE_ENTRIES {
            entries.truncate(MAX_BROWSE_ENTRIES);
            truncated = true;
        }

        let parent = canon
            .parent()
            .filter(|p| *p != canon.as_path())
            .map(display_path);

        let mut shortcuts = Vec::new();
        if default_dir.is_dir() {
            shortcuts.push(json!({ "name": "Model directory", "path": display_path(&default_dir) }));
        }
        shortcuts.push(json!({ "name": "Home", "path": display_path(&home) }));
        for (label, sub) in [("Downloads", "Downloads"), ("Documents", "Documents")] {
            let cand = home.join(sub);
            if cand.is_dir() {
                shortcuts.push(json!({ "name": label, "path": display_path(&cand) }));
            }
        }
        #[cfg(windows)]
        {
            for letter in b'C'..=b'Z' {
                let drive = format!("{}:\\", letter as char);
                if Path::new(&drive).is_dir() {
                    shortcuts.push(json!({ "name": format!("{}:", letter as char), "path": drive }));
                }
            }
        }

        return json_resp(
            StatusCode::OK,
            json!({
                "directory": display_path(&canon),
                "parent": parent,
                "entries": entries,
                "truncated": truncated,
                "shortcuts": shortcuts,
            }),
        );
    }
    if path == "/api/local-models/inspect" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let p = body.get("path").and_then(|v| v.as_str()).unwrap_or("");
        match state.native.local_preview(p) {
            Ok(res) => return json_resp(StatusCode::OK, res),
            Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        }
    }

    // --- Model Providers (`/api/model-providers*`) --------------------------
    if path == "/api/model-providers" && *method == Method::GET {
        return json_resp(StatusCode::OK, state.providers.list());
    }
    if path == "/api/model-providers" && *method == Method::POST {
        let body = match read_json_body(req, MAX_DEFAULT_JSON_BYTES).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        match state.providers.save(&body) {
            Ok(res) => return json_resp(StatusCode::OK, res),
            Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        }
    }
    if path == "/api/model-providers/discover" && *method == Method::POST {
        let body = match read_json_body(req, MAX_DEFAULT_JSON_BYTES).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        match state.providers.discover(&body).await {
            Ok(res) => return json_resp(StatusCode::OK, res),
            Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        }
    }
    if let Some(conn_id) = path.strip_prefix("/api/model-providers/") {
        if *method == Method::DELETE && !conn_id.contains('/') {
            match state.providers.remove(conn_id) {
                Ok(res) => return json_resp(StatusCode::OK, res),
                Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
            }
        }
    }

    // --- Serving, LAN Share & Cloudflare Tunnel (`/api/serving*`) -----------
    if path == "/api/serving" && *method == Method::GET {
        return json_resp(StatusCode::OK, state.serving.state());
    }
    if path == "/api/serving" && *method == Method::PATCH {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        match state.serving.patch(&body) {
            Ok(res) => return json_resp(StatusCode::OK, res),
            Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        }
    }
    if path == "/api/serving/share" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        if body.get("enabled").and_then(|v| v.as_bool()) == Some(true) {
            if let Err(e) = state.local_share.start().await {
                return err_resp(StatusCode::BAD_REQUEST, e.to_string());
            }
        } else {
            let _ = state.local_share.stop().await;
        }
        return json_resp(StatusCode::OK, state.serving.state());
    }
    if path == "/api/serving/tunnel" && *method == Method::GET {
        return json_resp(StatusCode::OK, state.cloudflare.inspect());
    }
    if path == "/api/serving/tunnel" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let action = body.get("action").and_then(|v| v.as_str()).unwrap_or("");
        let res = match action {
            "stop" => {
                let _ = state.cloudflare.stop().await;
                Ok(())
            }
            "start" => state.cloudflare.start(&body).await.map(|_| ()),
            "prepare" => state.cloudflare.prepare().map(|_| ()),
            _ => Err(anyhow::anyhow!("Unknown tunnel action.")),
        };
        return match res {
            Ok(()) => json_resp(StatusCode::OK, state.serving.state()),
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }
    if let Some(rest) = path.strip_prefix("/api/serving/requests/") {
        if let Some(req_id) = rest.strip_suffix("/cancel") {
            if *method == Method::POST {
                return match state.serving.cancel_request(req_id) {
                    Ok(res) => json_resp(StatusCode::OK, res),
                    Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
                };
            }
        }
    }

    // --- Workspaces, Skills, Rules & Chat Files -----------------------------
    if path == "/api/workspaces" && *method == Method::GET {
        return json_resp(
            StatusCode::OK,
            json!({ "workspaces": state.store.workspaces_list() }),
        );
    }
    if path == "/api/workspaces" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let raw_p = body.get("path").and_then(|v| v.as_str()).unwrap_or("");
        return match state.store.add_workspace(raw_p) {
            Ok(ws) => json_resp(
                StatusCode::OK,
                serde_json::to_value(ws).unwrap_or_else(|_| json!({})),
            ),
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }
    if path == "/api/workspaces/pick" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        if let Some(p) = body.get("path").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) {
            let pb = PathBuf::from(p.trim());
            if pb.is_absolute() && pb.is_dir() {
                return json_resp(StatusCode::OK, json!({ "path": pb.to_string_lossy() }));
            }
            return err_resp(StatusCode::BAD_REQUEST, "Choose an existing absolute folder path.");
        }
        return err_resp_extra(
            StatusCode::NOT_IMPLEMENTED,
            "Enter a folder path directly in headless mode.",
            Some("chooser-unavailable"),
            None,
        );
    }
    if let Some(ws_id) = path.strip_prefix("/api/workspaces/") {
        if !ws_id.contains('/') {
            if *method == Method::PATCH {
                let body = match read_json_body(req, 65_536).await {
                    Ok(b) => b,
                    Err(r) => return r,
                };
                let name = body.get("name").and_then(|v| v.as_str()).unwrap_or("");
                return match state.store.rename_workspace(ws_id, name) {
                    Ok(Some(ws)) => json_resp(
                        StatusCode::OK,
                        serde_json::to_value(ws).unwrap_or_else(|_| json!({})),
                    ),
                    Ok(None) => err_resp(StatusCode::NOT_FOUND, "That workspace is not in your list."),
                    Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
                };
            }
            if *method == Method::DELETE {
                return match state.store.remove_workspace(ws_id) {
                    Ok(removed_opt) => {
                        if let Some(rem_path) = removed_opt {
                            let _ = state.agent.memory_action(
                                "forget_workspace",
                                json!({ "workspacePath": rem_path }),
                            );
                        }
                        json_resp(StatusCode::OK, json!({ "ok": true }))
                    }
                    Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
                };
            }
        }
    }
    if path == "/api/workspace" && *method == Method::GET {
        let root_id = query.get("root").map(String::as_str);
        return json_resp(StatusCode::OK, state.store.workspace_listing(root_id));
    }
    if path == "/api/workspace/file" && *method == Method::GET {
        let root_id = query.get("root").map(String::as_str);
        let rel = query.get("path").map(String::as_str).unwrap_or("");
        return match state.store.workspace_file_preview(root_id, rel) {
            Ok((code, val)) => json_resp(
                StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_REQUEST),
                val,
            ),
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }

    if path == "/api/skills" && *method == Method::GET {
        let list = state.skills.rescan(&state.store);
        state.skills.sync_agent_skills(None);
        return json_resp(
            StatusCode::OK,
            serde_json::to_value(list).unwrap_or_else(|_| json!([])),
        );
    }
    if path == "/api/skills" && *method == Method::POST {
        let body = match read_json_body(req, 256 * 1024).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        return match state.skills.create_skill(&state.store, &body, &state.hub) {
            Ok(res) => {
                state.skills.sync_agent_skills(None);
                json_resp(StatusCode::CREATED, res)
            }
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }
    if path == "/api/skills/add" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let Some(p) = body
            .get("path")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
        else {
            return err_resp_extra(
                StatusCode::NOT_IMPLEMENTED,
                "Provide a folder path containing SKILL.md.",
                Some("chooser-unavailable"),
                None,
            );
        };
        return match state.skills.add_skill_from_folder(&state.store, p) {
            Ok(res) => {
                state.skills.sync_agent_skills(None);
                json_resp(StatusCode::OK, res)
            }
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }
    if let Some(raw_skill_id) = path.strip_prefix("/api/skills/") {
        if !raw_skill_id.contains('/') {
            let skill_id = urlencoding::decode(raw_skill_id)
                .map(|c| c.into_owned())
                .unwrap_or_else(|_| raw_skill_id.to_string());
            if *method == Method::PATCH {
                let body = match read_json_body(req, 256 * 1024).await {
                    Ok(b) => b,
                    Err(r) => return r,
                };
                return match state
                    .skills
                    .patch_skill(&state.store, &skill_id, &body, &state.hub)
                {
                    Ok(Some(res)) => json_resp(StatusCode::OK, res),
                    Ok(None) => err_resp(StatusCode::NOT_FOUND, "Skill not found."),
                    Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
                };
            }
            if *method == Method::DELETE {
                return match state
                    .skills
                    .delete_skill(&state.store, &skill_id, &state.hub)
                {
                    Ok(Some(res)) => json_resp(StatusCode::OK, res),
                    Ok(None) => err_resp(StatusCode::NOT_FOUND, "Skill not found."),
                    Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
                };
            }
        }
    }

    if path == "/api/rules" && *method == Method::GET {
        return json_resp(StatusCode::OK, state.user_rules.read());
    }
    if path == "/api/rules" && *method == Method::PUT {
        let body = match read_json_body(req, 256 * 1024).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let txt = body.get("text").and_then(|v| v.as_str());
        let rev = body.get("revision").and_then(|v| v.as_str());
        return match state.user_rules.write(txt, rev) {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => err_resp_extra(e.status, e.message, Some(e.code), None),
        };
    }

    if path == "/api/chat/folder" && *method == Method::GET {
        let sid = query.get("sessionId").map(String::as_str).unwrap_or("");
        return json_resp(
            StatusCode::OK,
            json!({
                "folder": state.chat_folders.info(sid),
                "default": state.store.primary_workspace().to_string_lossy(),
            }),
        );
    }
    if path == "/api/chat/folder" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let sid = body.get("sessionId").and_then(|v| v.as_str()).unwrap_or("");
        if sid.is_empty() {
            return err_resp(StatusCode::BAD_REQUEST, "sessionId is required");
        }
        if state.agent.is_running(sid) {
            return err_resp(
                StatusCode::CONFLICT,
                "This chat is still working. Stop it or wait for it to finish, then choose the folder.",
            );
        }
        let p_opt = body.get("path");
        if p_opt.map(|v| v.is_null() || v.as_str() == Some("")).unwrap_or(true) {
            state.chat_folders.clear(sid);
            return json_resp(StatusCode::OK, json!({ "folder": Value::Null }));
        }
        let raw_p = p_opt.and_then(|v| v.as_str()).unwrap_or("");
        return match state.chat_folders.set(sid, raw_p) {
            Ok(f) => json_resp(StatusCode::OK, json!({ "folder": f })),
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }

    if path == "/api/chat/attachments" && *method == Method::GET {
        let sid = query.get("sessionId").map(String::as_str).unwrap_or("");
        return json_resp(
            StatusCode::OK,
            json!({ "files": state.attachments.list(sid) }),
        );
    }
    if path == "/api/chat/attachments" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let sid = body.get("sessionId").and_then(|v| v.as_str()).unwrap_or("");
        let root = state.chat_root(sid);
        let resolved = match resolve_chat_file(&root, body.get("path").and_then(|v| v.as_str())) {
            Ok(p) => p.to_string_lossy().into_owned(),
            Err(e) => return err_resp_extra(e.status, e.message, Some(e.code), None),
        };
        let files = if body.get("remove").and_then(|v| v.as_bool()) == Some(true) {
            state.attachments.remove(sid, &resolved)
        } else {
            state.attachments.add(sid, resolved)
        };
        return json_resp(StatusCode::OK, json!({ "files": files }));
    }

    if path == "/api/chat/upload" && *method == Method::POST {
        let sid = query.get("sessionId").map(String::as_str).unwrap_or("");
        if sid.is_empty() {
            return err_resp(StatusCode::BAD_REQUEST, "sessionId is required");
        }
        let as_file = query.get("asFile").map(String::as_str) == Some("1");
        let qname = query.get("name").map(String::as_str);
        let photo_id = query.get("photoId").map(String::as_str);
        let ct = headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .map(String::from);
        let raw = match read_raw_body(req, MAX_RAW_UPLOAD_ENVELOPE).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let root = state.chat_root(sid);
        return match state.uploads.accept(
            sid,
            &raw,
            ct.as_deref(),
            qname,
            photo_id,
            as_file,
            &root,
            &state.attachments,
        ) {
            Ok(files) => json_resp(StatusCode::OK, json!({ "files": files })),
            Err(e) => err_resp_extra(e.status, e.message, Some(e.code), None),
        };
    }
    if let Some(up_id) = path.strip_prefix("/api/chat/upload/") {
        if !up_id.contains('/') {
            if *method == Method::GET {
                let Some((bytes, mime, _name, _chat)) = state.uploads.get_image(up_id) else {
                    return err_resp(StatusCode::NOT_FOUND, "That picture is no longer available.");
                };
                let len = bytes.len();
                let mut resp = Response::new(Body::from(bytes));
                *resp.status_mut() = StatusCode::OK;
                apply_file_response_headers(resp.headers_mut(), &mime, len);
                return resp;
            }
            if *method == Method::DELETE {
                let deleted = state.uploads.remove_image(up_id);
                return json_resp(StatusCode::OK, json!({ "deleted": deleted }));
            }
        }
    }

    if path == "/api/chat/oversize" && *method == Method::POST {
        let body = match read_json_body(req, MAX_DEFAULT_JSON_BYTES).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let text = body.get("text").and_then(|v| v.as_str()).unwrap_or("");
        if text.trim().is_empty() {
            return err_resp(StatusCode::BAD_REQUEST, "text is required");
        }
        let sid = body.get("sessionId").and_then(|v| v.as_str()).unwrap_or("");
        let mode = if body.get("mode").and_then(|v| v.as_str()) == Some("file") {
            "file"
        } else {
            "preview"
        };
        let ctx_win = state
            .native
            .resolve_instance(body.get("nativeModelId").and_then(|v| v.as_str()))
            .map(|i| i.context_max)
            .unwrap_or(32768);
        let root = state.chat_root(sid);
        return match prepare_oversized(mode, text, &root, ctx_win) {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(_) => err_resp(
                StatusCode::BAD_REQUEST,
                "The message could not be prepared. Try a shorter message.",
            ),
        };
    }

    if path == "/api/files/preview" && *method == Method::GET {
        let sid = query.get("sessionId").map(String::as_str).unwrap_or("");
        let root = state.chat_root(sid);
        return match preview_file(&root, query.get("path").map(String::as_str), sid) {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => err_resp_extra(e.status, e.message, Some(e.code), None),
        };
    }
    if path == "/api/files/raw" && *method == Method::GET {
        let sid = query.get("sessionId").map(String::as_str).unwrap_or("");
        let root = state.chat_root(sid);
        return match raw_file(&root, query.get("path").map(String::as_str)) {
            Ok((bytes, mime)) => {
                let len = bytes.len();
                let mut resp = Response::new(Body::from(bytes));
                *resp.status_mut() = StatusCode::OK;
                apply_file_response_headers(resp.headers_mut(), mime, len);
                resp
            }
            Err(e) => err_resp_extra(e.status, e.message, Some(e.code), None),
        };
    }
    if path == "/api/files/path" && *method == Method::GET {
        let sid = query.get("sessionId").map(String::as_str).unwrap_or("");
        let root = state.chat_root(sid);
        return match resolve_chat_file(&root, query.get("path").map(String::as_str)) {
            Ok(p) => json_resp(StatusCode::OK, json!({ "path": p.to_string_lossy() })),
            Err(e) => err_resp_extra(e.status, e.message, Some(e.code), None),
        };
    }
    if path == "/api/files/open" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let sid = body.get("sessionId").and_then(|v| v.as_str()).unwrap_or("");
        let how = body.get("how").and_then(|v| v.as_str()).unwrap_or("app");
        let root = state.chat_root(sid);
        return match open_chat_file(&root, body.get("path").and_then(|v| v.as_str()), how) {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => err_resp_extra(e.status, e.message, Some(e.code), None),
        };
    }
    if path == "/api/files/download" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let Some(sid) = body.get("sessionId").and_then(|v| v.as_str()).filter(|s| !s.is_empty())
        else {
            return err_resp(StatusCode::BAD_REQUEST, "sessionId is required");
        };
        let root = state.chat_root(sid);
        return match download_chat_file(&root, body.get("path").and_then(|v| v.as_str())) {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => err_resp_extra(e.status, e.message, Some(e.code), None),
        };
    }
    if path == "/api/artifacts/open" && *method == Method::POST {
        let body = match read_json_body(req, 30 * 1024 * 1024).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let previews_dir = state.store.home_dir.join("previews");
        return match open_artifact(&body, &previews_dir) {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }

    // --- Scheduled Tasks, Time-skip & Tuning --------------------------------
    if path == "/api/tasks" && *method == Method::GET {
        return json_resp(StatusCode::OK, json!({ "tasks": state.tasks.list() }));
    }
    if path == "/api/tasks" && *method == Method::POST {
        let body = match read_json_body(req, 256 * 1024).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        return match state.tasks.put(&body, None) {
            Ok(t) => json_resp(
                StatusCode::CREATED,
                serde_json::to_value(t).unwrap_or_else(|_| json!({})),
            ),
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }
    if path == "/api/tasks/draft" && *method == Method::POST {
        let body = match read_json_body(req, 256 * 1024).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let desc = body
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if desc.is_empty() {
            return err_resp(StatusCode::BAD_REQUEST, "Describe the task first.");
        }
        let lower = desc.to_ascii_lowercase();
        let freq = if lower.contains("week") {
            "weekly"
        } else if lower.contains("hour") {
            "hourly"
        } else {
            "daily"
        };
        let tz = body.get("timeZone").and_then(|v| v.as_str()).unwrap_or("UTC");
        let title: String = desc.chars().take(70).collect();
        let draft = json!({
            "title": title,
            "prompt": desc,
            "frequency": freq,
            "at": "09:00",
            "weekday": 1,
            "timeZone": tz,
            "mode": "plan",
            "enabled": true,
        });
        if let Err(e) = validate_task_fields(&draft) {
            return err_resp(StatusCode::BAD_REQUEST, e.to_string());
        }
        return json_resp(StatusCode::OK, json!({ "draft": draft, "demo": false }));
    }
    if let Some(rest) = path.strip_prefix("/api/tasks/") {
        let parts: Vec<&str> = rest.split('/').collect();
        let tid = parts[0];
        let action = parts.get(1).copied();
        if !state.tasks.list().iter().any(|t| t.id == tid) {
            return err_resp(StatusCode::NOT_FOUND, "Task not found.");
        }
        match (method.clone(), action) {
            (Method::PATCH, None) => {
                let body = match read_json_body(req, 256 * 1024).await {
                    Ok(b) => b,
                    Err(r) => return r,
                };
                return match state.tasks.put(&body, Some(tid)) {
                    Ok(t) => json_resp(
                        StatusCode::OK,
                        serde_json::to_value(t).unwrap_or_else(|_| json!({})),
                    ),
                    Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
                };
            }
            (Method::DELETE, None) => {
                return match state.tasks.remove(tid) {
                    Ok(res) => json_resp(StatusCode::OK, res),
                    Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
                };
            }
            (Method::POST, Some("run")) => {
                return match state.tasks.execute(tid) {
                    Ok(()) => json_resp(StatusCode::ACCEPTED, json!({ "accepted": true })),
                    Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
                };
            }
            (Method::POST, Some("stop")) => {
                state.tasks.stop(tid);
                return json_resp(StatusCode::OK, json!({ "stopped": true }));
            }
            _ => {}
        }
    }

    if path == "/api/timeskip" && *method == Method::GET {
        return json_resp(
            StatusCode::OK,
            json!({
                "runs": state.timeskip.list(),
                "stateDir": state.timeskip.state_dir().to_string_lossy(),
            }),
        );
    }
    if path == "/api/timeskip/status" && *method == Method::GET {
        let id = query.get("id").map(String::as_str).unwrap_or("");
        let Some(run) = state.timeskip.status(id) else {
            return err_resp(StatusCode::NOT_FOUND, "No such Time-skip run.");
        };
        return json_resp(StatusCode::OK, json!({ "run": run }));
    }
    if path == "/api/timeskip/start" && *method == Method::POST {
        let body = match read_json_body(req, 256 * 1024).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let has_remote = body
            .get("remoteModel")
            .map(|r| r.get("connectionId").is_some() && r.get("modelId").is_some())
            .unwrap_or(false);
        if !has_remote && !state.native.has_live() {
            return err_resp(
                StatusCode::SERVICE_UNAVAILABLE,
                "Load a model first, then try Time-skip again.",
            );
        }
        let ws_id = body.get("workspaceId").and_then(|v| v.as_str());
        let session_id = body
            .get("sessionId")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(String::from);
        let ws_path = body
            .get("workspace")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .or_else(|| session_id.as_deref().and_then(|sid| state.chat_folders.get(sid)))
            .unwrap_or_else(|| state.store.workspace_path_for(ws_id));
        let prompt = body.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
        return match state.timeskip.start(&ws_path, prompt, session_id) {
            Ok(run) => json_resp(StatusCode::OK, json!({ "run": run, "simulated": false })),
            Err(e) => {
                let code = if e.to_string().contains("already running") {
                    StatusCode::CONFLICT
                } else {
                    StatusCode::BAD_REQUEST
                };
                err_resp(code, e.to_string())
            }
        };
    }
    if path == "/api/timeskip/files" && *method == Method::GET {
        let id = query.get("id").map(String::as_str).unwrap_or("");
        let Some(files) = state.timeskip.files(id) else {
            return err_resp(StatusCode::NOT_FOUND, "No such Time-skip run.");
        };
        return json_resp(StatusCode::OK, files);
    }
    if path == "/api/timeskip/file" && *method == Method::GET {
        let id = query.get("id").map(String::as_str).unwrap_or("");
        let rel = query.get("path").map(String::as_str).unwrap_or("");
        let ver = query.get("version").map(String::as_str);
        let Some((img_path, mime)) = state.timeskip.image(id, rel, ver) else {
            return err_resp(StatusCode::NOT_FOUND, "No such picture in this Time-skip run.");
        };
        let Ok(bytes) = fs::read(&img_path) else {
            return err_resp(StatusCode::NOT_FOUND, "No such picture in this Time-skip run.");
        };
        let len = bytes.len();
        let mut resp = Response::new(Body::from(bytes));
        *resp.status_mut() = StatusCode::OK;
        apply_file_response_headers(resp.headers_mut(), mime, len);
        return resp;
    }
    if path == "/api/timeskip/stop" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let id = body.get("id").and_then(|v| v.as_str()).unwrap_or("");
        return json_resp(
            StatusCode::OK,
            json!({ "stopped": state.timeskip.stop(id) }),
        );
    }
    if path == "/api/timeskip/apply" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let id = body.get("id").and_then(|v| v.as_str()).unwrap_or("");
        let restore = body.get("restore").and_then(|v| v.as_bool()) == Some(true);
        let dry_run = body.get("dryRun").and_then(|v| v.as_bool()) == Some(true);
        return match state.timeskip.apply(id, restore, dry_run) {
            Ok(apply) => json_resp(StatusCode::OK, json!({ "apply": apply })),
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }

    if path == "/api/tune/plan" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        return match state.tuning.plan(&body) {
            Ok(plan) => json_resp(StatusCode::OK, json!({ "plan": plan })),
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }
    if path == "/api/tune/engine" && *method == Method::GET {
        return json_resp(
            StatusCode::OK,
            json!({
                "available": false,
                "path": Value::Null,
                "backend": Value::Null,
                "running": false,
            }),
        );
    }
    if path == "/api/tune/jobs" && *method == Method::GET {
        return json_resp(
            StatusCode::OK,
            json!({ "jobs": state.tuning.jobs(), "stateDir": state.tuning.state_dir() }),
        );
    }
    if path == "/api/tune/job" && *method == Method::GET {
        let id = query.get("id").map(String::as_str).unwrap_or("");
        let Some(job) = state.tuning.job(id) else {
            return err_resp(StatusCode::NOT_FOUND, "No such tuning job.");
        };
        return json_resp(StatusCode::OK, json!({ "job": job }));
    }

    // --- Visual Browser, Cognitive Memory & Workspace Search ----------------
    if path.starts_with("/api/visual-browser/") {
        return dispatch_visual_browser(state, method, path, query, req).await;
    }
    if path == "/api/memory" || path.starts_with("/api/memory/") || path == "/api/internal/memory/call" {
        return dispatch_memory(state, method, path, query, req).await;
    }
    if path == "/api/workspace-search" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let ws_id = body.get("workspaceId").and_then(|v| v.as_str());
        let ws_p = body.get("workspacePath").and_then(|v| v.as_str());
        let Some(resolved) = state.store.resolve_known_workspace(ws_id, ws_p) else {
            return err_resp(StatusCode::FORBIDDEN, "That folder is not in your workspaces.");
        };
        let blocked = state
            .store
            .agent_tools_profile()
            .get("blockedFolders")
            .cloned()
            .unwrap_or_else(|| json!([]));
        return match state.agent.memory_action(
            "workspace_search",
            json!({
                "workspacePath": resolved.to_string_lossy(),
                "query": body.get("query").cloned().unwrap_or_else(|| json!("")),
                "pathFilter": body.get("pathFilter").cloned().unwrap_or(Value::Null),
                "limit": body.get("limit").and_then(|v| v.as_u64()).unwrap_or(8),
                "blockedFolders": blocked,
            }),
        ) {
            Ok(out) => json_resp(StatusCode::OK, out),
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }

    // --- Agent Settings, Goals, Plans, Queues, Helpers & Chat Stream --------
    if path == "/api/agent/status" && *method == Method::GET {
        return json_resp(StatusCode::OK, state.agent.status());
    }
    if path == "/api/agent/chat/forget" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let Some(cid) = body.get("chatId").and_then(|v| v.as_str()).filter(|s| !s.is_empty())
        else {
            return err_resp(StatusCode::BAD_REQUEST, "chatId is required");
        };
        state.agent.forget(cid);
        return json_resp(StatusCode::OK, json!({ "ok": true }));
    }
    if path == "/api/agent/context-optimizer" || path == "/api/agent/context-optimizer/test" {
        if !remote_addr_is_loopback(remote_addr) {
            return err_resp(
                StatusCode::FORBIDDEN,
                "Open the local PolyStrata app to manage Context Optimizer.",
            );
        }
        if path == "/api/agent/context-optimizer" && *method == Method::GET {
            return json_resp(StatusCode::OK, state.store.context_optimizer_settings());
        }
        if *method != Method::POST {
            return err_resp(StatusCode::METHOD_NOT_ALLOWED, "Method not allowed.");
        }
        let body = match read_json_body(req, 4096).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        if path.ends_with("/test") {
            let cfg = match crate::store::validate_context_optimizer(&body) {
                Ok(c) => c,
                Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
            };
            let base = cfg.get("baseUrl").and_then(|v| v.as_str()).unwrap_or("");
            let model = cfg.get("model").and_then(|v| v.as_str()).unwrap_or("");
            if base.is_empty() || model.is_empty() {
                return err_resp(
                    StatusCode::BAD_REQUEST,
                    "Enter a local server address and model ID to test.",
                );
            }
            let start = Instant::now();
            let client = reqwest::Client::builder()
                .timeout(Duration::from_secs(10))
                .build()
                .unwrap_or_else(|_| reqwest::Client::new());
            let ok = client
                .get(format!("{base}/models"))
                .send()
                .await
                .map(|r| r.status().is_success())
                .unwrap_or(false);
            return json_resp(
                StatusCode::OK,
                json!({ "ok": ok, "durationMs": start.elapsed().as_millis() as u64 }),
            );
        }
        return match state.store.save_context_optimizer(&body) {
            Ok(cfg) => json_resp(StatusCode::OK, cfg),
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }
    if path == "/api/agent/compaction" && *method == Method::GET {
        let active = state
            .native
            .ready_instances()
            .into_iter()
            .next()
            .map(|i| (i.label, i.context_max));
        return json_resp(StatusCode::OK, state.store.compaction_view(active));
    }
    if path == "/api/agent/compaction" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let active = state
            .native
            .ready_instances()
            .into_iter()
            .next()
            .map(|i| (i.label, i.context_max));
        return match state.store.update_compaction(&body, active) {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }
    if path == "/api/agent/helper-limit" && *method == Method::GET {
        return json_resp(
            StatusCode::OK,
            json!({ "helperLimitMin": state.store.helper_limit_min() }),
        );
    }
    if path == "/api/agent/helper-limit" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        return match state.store.set_helper_limit_min(&body) {
            Ok(val) => json_resp(StatusCode::OK, json!({ "helperLimitMin": val })),
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }
    if path == "/api/agent/tools" && *method == Method::GET {
        return json_resp(StatusCode::OK, state.store.agent_tools_view(false, None));
    }
    if path == "/api/agent/tools" && *method == Method::PUT {
        let body = match read_json_body(req, 256 * 1024).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        return match state.store.update_agent_tools(&body, false, None) {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }
    if path == "/api/agent/tools/custom" && *method == Method::POST {
        let body = match read_json_body(req, 256 * 1024).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        return match state.store.add_custom_tool(&body, false, None) {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }
    if let Some(tool_id) = path.strip_prefix("/api/agent/tools/custom/") {
        if !tool_id.contains('/') {
            if *method == Method::PATCH {
                let body = match read_json_body(req, 256 * 1024).await {
                    Ok(b) => b,
                    Err(r) => return r,
                };
                return match state.store.edit_custom_tool(tool_id, &body, false, None) {
                    Ok(res) => json_resp(StatusCode::OK, res),
                    Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
                };
            }
            if *method == Method::DELETE {
                return match state.store.remove_custom_tool(tool_id, false, None) {
                    Ok(res) => json_resp(StatusCode::OK, res),
                    Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
                };
            }
        }
    }
    if path == "/api/agent/pending" && *method == Method::GET {
        if let Some(cid) = query.get("chatId") {
            return json_resp(
                StatusCode::OK,
                json!({ "pending": state.agent.pending_for(cid) }),
            );
        }
        return json_resp(
            StatusCode::OK,
            json!({ "chats": state.agent.pending_all() }),
        );
    }

    if path == "/api/goal" && *method == Method::GET {
        let cid = query.get("chatId").map(String::as_str).unwrap_or("");
        return match state.agent.goal_state(cid) {
            Ok(goal) => json_resp(StatusCode::OK, json!({ "goal": goal })),
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }
    if let Some(action) = path.strip_prefix("/api/goal/") {
        if *method == Method::POST && matches!(action, "pause" | "edit" | "clear") {
            let body = match read_json_body(req, 256 * 1024).await {
                Ok(b) => b,
                Err(r) => return r,
            };
            let cid = body
                .get("chatId")
                .or_else(|| body.get("sessionId"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let txt = body.get("text").and_then(|v| v.as_str());
            return match state.agent.goal_control(cid, action, txt) {
                Ok(res) => json_resp(StatusCode::OK, res),
                Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
            };
        }
    }

    if path == "/api/plan" && *method == Method::GET {
        let cid = query
            .get("sessionId")
            .or_else(|| query.get("chatId"))
            .map(String::as_str)
            .unwrap_or("");
        return json_resp(
            StatusCode::OK,
            json!({ "plan": state.agent.plan_state(cid) }),
        );
    }
    if path == "/api/plan/start-goal" && *method == Method::POST {
        let body = match read_json_body(req, MAX_DEFAULT_JSON_BYTES).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        return handle_chat_stream(state.clone(), true, body).await;
    }
    if let Some(action) = path.strip_prefix("/api/plan/") {
        if *method == Method::POST && matches!(action, "approve" | "edit" | "reject") {
            let body = match read_json_body(req, 256 * 1024).await {
                Ok(b) => b,
                Err(r) => return r,
            };
            let cid = body
                .get("sessionId")
                .or_else(|| body.get("chatId"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let plan_id = body.get("planId").and_then(|v| v.as_str());
            let steps = body.get("steps").cloned();
            let title = body.get("title").and_then(|v| v.as_str());
            return match state.agent.plan_control(cid, plan_id, action, steps, title) {
                Ok(res) => json_resp(StatusCode::OK, res),
                Err(e) => err_resp(
                    map_agent_error_status(&e, StatusCode::BAD_REQUEST),
                    e.to_string(),
                ),
            };
        }
    }

    if path == "/api/chat/pause-for-update" && *method == Method::POST {
        return match state.agent.prepare_for_update() {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => err_resp(StatusCode::CONFLICT, e.to_string()),
        };
    }
    if path == "/api/chat/resume-after-update" && *method == Method::POST {
        return match state.agent.resume_after_update() {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        };
    }
    if path == "/api/chat/active" && *method == Method::GET {
        return json_resp(
            StatusCode::OK,
            json!({
                "turns": state.agent.running_turns(),
                "woken": state.agent.woken_turns(),
            }),
        );
    }
    if path == "/api/chat/attach" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        return handle_chat_attach(state.clone(), body).await;
    }
    if path == "/api/chat/stop" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        return handle_chat_stop(state, &body).await;
    }
    if path == "/api/chat/steer" && *method == Method::POST {
        let body = match read_json_body(req, 256 * 1024).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        return handle_chat_steer(state, &body).await;
    }
    if path == "/api/chat/mode" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let sid = body.get("sessionId").and_then(|v| v.as_str()).unwrap_or("");
        let mode = body.get("mode").and_then(|v| v.as_str()).unwrap_or("");
        if sid.is_empty() || !matches!(mode, "manual" | "plan" | "bypass") {
            return err_resp(
                StatusCode::BAD_REQUEST,
                "sessionId and mode (manual, plan or bypass) are required",
            );
        }
        return match state.agent.set_mode(sid, mode) {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => err_resp(
                map_agent_error_status(&e, StatusCode::BAD_GATEWAY),
                e.to_string(),
            ),
        };
    }
    if path == "/api/chat/title" && *method == Method::POST {
        let body = match read_json_body(req, 256 * 1024).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        return handle_chat_title(state, &body).await;
    }
    if path == "/api/chat/approval" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let sid = body.get("sessionId").and_then(|v| v.as_str()).unwrap_or("");
        let tool_id = body.get("toolId").and_then(|v| v.as_str()).unwrap_or("");
        let dec = body.get("decision").and_then(|v| v.as_str()).unwrap_or("");
        if sid.is_empty() || tool_id.is_empty() || !matches!(dec, "approve" | "deny") {
            return err_resp(
                StatusCode::BAD_REQUEST,
                "sessionId, toolId and decision (approve or deny) are required",
            );
        }
        return match state.agent.approve(sid, tool_id, dec) {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => err_resp(
                map_agent_error_status(&e, StatusCode::BAD_REQUEST),
                e.to_string(),
            ),
        };
    }
    if path == "/api/chat/answer" && *method == Method::POST {
        let body = match read_json_body(req, 256 * 1024).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let sid = body.get("sessionId").and_then(|v| v.as_str()).unwrap_or("");
        let call_id = body.get("callId").and_then(|v| v.as_str()).unwrap_or("");
        let answers = body.get("answers").cloned().unwrap_or(Value::Null);
        let skip = body.get("skip").and_then(|v| v.as_bool()) == Some(true);
        return match state.agent.answer_question(sid, call_id, answers, skip) {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => err_resp(
                map_agent_error_status(&e, StatusCode::BAD_REQUEST),
                e.to_string(),
            ),
        };
    }
    if path == "/api/chat/queue" && *method == Method::GET {
        let sid = query.get("sessionId").map(String::as_str).unwrap_or("");
        let release = query.get("release").map(String::as_str) == Some("1");
        return json_resp(StatusCode::OK, state.agent.take_queue(sid, release));
    }
    if path == "/api/chat/queue" && *method == Method::POST {
        let body = match read_json_body(req, 256 * 1024).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let sid = body.get("sessionId").and_then(|v| v.as_str()).unwrap_or("");
        let msg = body.get("message").and_then(|v| v.as_str()).unwrap_or("");
        return match state.agent.queue_message(sid, msg) {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => err_resp(
                map_agent_error_status(&e, StatusCode::BAD_REQUEST),
                e.to_string(),
            ),
        };
    }
    if path == "/api/chat/queue/cancel" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let sid = body.get("sessionId").and_then(|v| v.as_str()).unwrap_or("");
        let id = body.get("id").and_then(|v| v.as_str()).unwrap_or("");
        return match state.agent.cancel_queued(sid, id) {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => err_resp(
                map_agent_error_status(&e, StatusCode::BAD_REQUEST),
                e.to_string(),
            ),
        };
    }
    if path == "/api/chat/helpers" && *method == Method::GET {
        let sid = query.get("sessionId").map(String::as_str).unwrap_or("");
        if !valid_chat_id(sid) {
            return err_resp(StatusCode::BAD_REQUEST, "That is not a chat id.");
        }
        return match state.helper_records.read(sid) {
            Ok(map) => json_resp(StatusCode::OK, Value::Object(map)),
            Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e),
        };
    }
    if path == "/api/chat/helpers" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let sid = body.get("sessionId").and_then(|v| v.as_str()).unwrap_or("");
        let action = body.get("action").and_then(|v| v.as_str()).unwrap_or("");
        let ids: Vec<String> = body
            .get("helperIds")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .filter(|s| !s.is_empty() && s.len() <= 128)
                    .collect()
            })
            .unwrap_or_default();
        if !valid_chat_id(sid) || !matches!(action, "archive" | "restore") || ids.is_empty() {
            return err_resp(
                StatusCode::BAD_REQUEST,
                "Choose the helpers you want to update.",
            );
        }
        return match state
            .helper_records
            .archive(sid, &ids, action == "archive")
        {
            Ok(map) => json_resp(StatusCode::OK, Value::Object(map)),
            Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e),
        };
    }
    if path == "/api/chat/helper" && *method == Method::POST {
        let body = match read_json_body(req, 256 * 1024).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let sid = body.get("sessionId").and_then(|v| v.as_str()).unwrap_or("");
        let hid = body.get("helperId").and_then(|v| v.as_str()).unwrap_or("");
        if !valid_chat_id(sid) || hid.is_empty() || hid.len() > 128 {
            return err_resp(StatusCode::BAD_REQUEST, "That helper is not known.");
        }
        let text: String = body
            .get("message")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .chars()
            .take(8000)
            .collect();
        let delivery = body.get("delivery").and_then(|v| v.as_str());
        let receipt = match state.agent.message_helper(sid, hid, &text, delivery) {
            Ok(r) => r,
            Err(e) => {
                return err_resp(
                    map_agent_error_status(&e, StatusCode::BAD_REQUEST),
                    e.to_string(),
                )
            }
        };
        let msg_id = receipt.get("id").and_then(|v| v.as_str());
        let mut out = receipt.as_object().cloned().unwrap_or_default();
        match state
            .helper_records
            .record_message(sid, hid, msg_id, delivery, &text)
        {
            Ok(saved_msg) => {
                out.insert("message".to_string(), saved_msg);
            }
            Err(_) => {
                out.insert("historySaved".to_string(), json!(false));
            }
        }
        return json_resp(StatusCode::OK, Value::Object(out));
    }
    if path == "/api/chat/helper/stop" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let sid = body.get("sessionId").and_then(|v| v.as_str()).unwrap_or("");
        let hid = body.get("helperId").and_then(|v| v.as_str()).unwrap_or("");
        return match state.agent.stop_helper(sid, hid).await {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => err_resp(
                map_agent_error_status(&e, StatusCode::BAD_REQUEST),
                e.to_string(),
            ),
        };
    }
    if path == "/api/chat/helper/window" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let sid = body.get("sessionId").and_then(|v| v.as_str()).unwrap_or("");
        let hid = body.get("helperId").and_then(|v| v.as_str()).unwrap_or("");
        if !valid_chat_id(sid) || hid.is_empty() {
            return err_resp(StatusCode::BAD_REQUEST, "That helper is not known.");
        }
        let name: String = body
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .chars()
            .take(80)
            .collect();
        return match state.app_ui.open_helper(sid, hid, &name).await {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => err_resp(StatusCode::BAD_GATEWAY, e.to_string()),
        };
    }
    if path == "/api/chat/helper/state" && *method == Method::GET {
        let sid = query.get("sessionId").map(String::as_str).unwrap_or("");
        let hid = query.get("helperId").map(String::as_str).unwrap_or("");
        if !valid_chat_id(sid) || hid.is_empty() {
            return err_resp(StatusCode::BAD_REQUEST, "That helper is not known.");
        }
        let active = state.agent.is_running(sid);
        let agent_st = state.agent.helper_state(sid, hid);
        return json_resp(
            StatusCode::OK,
            json!({
                "agent": agent_st,
                "active": active,
            }),
        );
    }
    if path == "/api/chat/stream" && *method == Method::POST {
        let body = match read_json_body(req, MAX_DEFAULT_JSON_BYTES).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        return handle_chat_stream(state.clone(), false, body).await;
    }

    err_resp(StatusCode::NOT_FOUND, format!("No route for {method} {path}"))
}

async fn dispatch_native_api(
    state: &Arc<HostState>,
    method: &Method,
    path: &str,
    query: &HashMap<String, String>,
    req: Request,
) -> Response {
    let map_native_err = |e: anyhow::Error| -> Response {
        let msg = e.to_string();
        let conflict = msg.contains("Finish")
            || msg.contains("Unload")
            || msg.contains("running")
            || msg.contains("current operation");
        err_resp(
            if conflict {
                StatusCode::CONFLICT
            } else {
                StatusCode::BAD_REQUEST
            },
            msg,
        )
    };

    if path == "/api/native" && *method == Method::GET {
        let force = query.get("refresh").map(String::as_str) == Some("1");
        return json_resp(StatusCode::OK, state.native.refresh(force).await);
    }
    if path == "/api/native" && *method == Method::PATCH {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let repo = body
            .get("repository")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        return match state.native.configure_repository(repo) {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => map_native_err(e),
        };
    }
    if path == "/api/native/global-sampling" && *method == Method::GET {
        let defaults = query.get("defaults").map(String::as_str) == Some("1");
        return match state.native.global_sampling(defaults) {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }
    if path == "/api/native/global-sampling" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        return match state.native.save_global_sampling(&body) {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }
    if path == "/api/native/offload-budget" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let mib = if body.get("mib").map(Value::is_null).unwrap_or(true) {
            None
        } else {
            let Some(n) = body.get("mib").and_then(|v| v.as_u64()) else {
                return err_resp(StatusCode::BAD_REQUEST, "Offload RAM limit reached.");
            };
            Some(n)
        };
        return match state.native.save_offload_budget(mib) {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => map_native_err(e),
        };
    }
    if path == "/api/native/inference-power" && *method == Method::GET {
        return json_resp(StatusCode::OK, state.native.inference_power());
    }
    if path == "/api/native/inference-power" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let mode = body.get("mode").and_then(|v| v.as_str()).unwrap_or("");
        return match state.native.save_inference_power(mode) {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => map_native_err(e),
        };
    }
    if path == "/api/native/ram-reserve" && *method == Method::GET {
        return json_resp(StatusCode::OK, state.native.ram_reserve());
    }
    if path == "/api/native/ram-reserve" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let gib = if body.get("gib").map(Value::is_null).unwrap_or(true) {
            None
        } else {
            let Some(n) = body.get("gib").and_then(|v| v.as_i64()) else {
                return err_resp(
                    StatusCode::BAD_REQUEST,
                    "Enter a whole number of GiB above zero, or choose Automatic.",
                );
            };
            Some(n)
        };
        return match state.native.save_ram_reserve(gib) {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => map_native_err(e),
        };
    }
    if path == "/api/native/lora" && *method == Method::GET {
        return json_resp(StatusCode::OK, state.native.lora_state());
    }
    if path == "/api/native/lora/folder" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        if body.get("pick").and_then(|v| v.as_bool()) == Some(true) {
            return err_resp_extra(
                StatusCode::NOT_IMPLEMENTED,
                "Enter an absolute folder path for LoRA adapters.",
                Some("chooser-unavailable"),
                None,
            );
        }
        let folder = body.get("folder").and_then(|v| v.as_str());
        return match state.native.save_lora_folder(folder) {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => map_native_err(e),
        };
    }
    if path == "/api/native/model-port" && *method == Method::GET {
        return json_resp(StatusCode::OK, state.native.model_port());
    }
    if path == "/api/native/model-port" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let port = if body.get("port").map(Value::is_null).unwrap_or(true) {
            None
        } else {
            let Some(p) = body.get("port").and_then(|v| v.as_i64()) else {
                return err_resp(
                    StatusCode::BAD_REQUEST,
                    "Choose a port between 1024 and 65535, or leave it empty for automatic.",
                );
            };
            Some(p)
        };
        return match state.native.save_model_port(port) {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => map_native_err(e),
        };
    }
    if path == "/api/native/prompt-cache-spread" && *method == Method::GET {
        return json_resp(StatusCode::OK, state.native.prompt_cache_spread());
    }
    if path == "/api/native/prompt-cache-spread" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let enabled = if body.get("enabled").map(Value::is_null).unwrap_or(true) {
            None
        } else {
            let Some(b) = body.get("enabled").and_then(|v| v.as_bool()) else {
                return err_resp(StatusCode::BAD_REQUEST, "Choose on, off, or default.");
            };
            Some(b)
        };
        return json_resp(StatusCode::OK, state.native.save_prompt_cache_spread(enabled));
    }
    if path == "/api/native/auto-load" && *method == Method::GET {
        return json_resp(StatusCode::OK, state.native.auto_load());
    }
    if path == "/api/native/auto-load" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let en = body.get("enabled").and_then(|v| v.as_bool()) == Some(true);
        return json_resp(StatusCode::OK, state.native.save_auto_load(en));
    }
    if path == "/api/native/directory" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let dir = body.get("directory").and_then(|v| v.as_str()).unwrap_or("");
        return match state.native.set_download_directory(dir) {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => map_native_err(e),
        };
    }
    if path == "/api/native/models-folder/interrupted" && *method == Method::GET {
        return json_resp(StatusCode::OK, json!({ "interrupted": Value::Null }));
    }
    if path == "/api/native/models-folder/plan" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let p = body.get("path").and_then(|v| v.as_str()).unwrap_or("");
        if p.trim().is_empty() {
            return err_resp_extra(
                StatusCode::NOT_IMPLEMENTED,
                "Provide an absolute folder path for your models.",
                Some("chooser-unavailable"),
                None,
            );
        }
        let cur = state.native.current_models_folder();
        return json_resp(
            StatusCode::OK,
            json!({
                "plan": {
                    "current": cur.to_string_lossy(),
                    "folder": p.trim(),
                    "picked": p.trim(),
                    "shown": p.trim(),
                    "wholeDrive": false,
                    "running": state.native.ready_instances().len(),
                    "busy": false,
                    "choices": {
                        "move": { "possible": true },
                        "keep": { "possible": true },
                        "empty": { "possible": true },
                    }
                }
            }),
        );
    }
    if path == "/api/native/models-folder/start" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let folder = body.get("path").and_then(|v| v.as_str()).unwrap_or("");
        let choice = body.get("choice").and_then(|v| v.as_str()).unwrap_or("keep");
        let old = state.native.current_models_folder();
        let _ = fs::create_dir_all(folder);
        return match state.native.set_download_directory(folder) {
            Ok(_) => json_resp(
                StatusCode::OK,
                json!({
                    "done": true,
                    "choice": choice,
                    "folder": folder,
                    "oldFolder": old.to_string_lossy(),
                    "setAside": [],
                }),
            ),
            Err(e) => map_native_err(e),
        };
    }
    if path == "/api/native/plan" && *method == Method::POST {
        let body = match read_json_body(req, 256 * 1024).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        return match state.native.plan(body).await {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => map_native_err(e),
        };
    }

    if path.starts_with("/api/native/hub/") && *method == Method::POST {
        let body = match read_json_body(req, 256 * 1024).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        if path == "/api/native/hub/search" {
            let q = body.get("query").and_then(|v| v.as_str()).unwrap_or("");
            let tok = body.get("token").and_then(|v| v.as_str());
            return match search_hub(q, tok, 40).await {
                Ok(res) => json_resp(StatusCode::OK, res),
                Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
            };
        }
        if path == "/api/native/hub/files" {
            let repo = body.get("repo").and_then(|v| v.as_str()).unwrap_or("");
            let rev = body.get("revision").and_then(|v| v.as_str());
            let tok = body.get("token").and_then(|v| v.as_str());
            return match hub_files(repo, rev, tok).await {
                Ok(res) => json_resp(StatusCode::OK, res),
                Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
            };
        }
        if path == "/api/native/hub/check" {
            let catalog = state.native.state().get("catalog").cloned();
            return match inspect_hub(&body, catalog.as_ref()).await {
                Ok(res) => json_resp(StatusCode::OK, res),
                Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
            };
        }
        if path == "/api/native/hub/pause" {
            return match state.native.hub_transfer.pause() {
                Ok(_) => json_resp(StatusCode::OK, json!({ "ok": true })),
                Err(e) => map_native_err(e),
            };
        }
        if path == "/api/native/hub/discard" {
            return match state.native.hub_transfer.discard() {
                Ok(_) => json_resp(StatusCode::OK, json!({ "ok": true })),
                Err(e) => map_native_err(e),
            };
        }
        if path == "/api/native/hub/dequeue" {
            let id = body.get("id").and_then(|v| v.as_str()).unwrap_or("");
            return match state.native.hub_transfer.dequeue(id) {
                Ok(_) => json_resp(StatusCode::OK, json!({ "ok": true })),
                Err(e) => map_native_err(e),
            };
        }
        if path == "/api/native/hub/resume" {
            let tok = body.get("token").and_then(|v| v.as_str());
            return match state.native.hub_transfer.resume(tok) {
                Ok(_) => json_resp(StatusCode::OK, json!({ "ok": true })),
                Err(e) => map_native_err(e),
            };
        }
        return err_resp(StatusCode::CONFLICT, "Choose a supported native operation.");
    }

    if path == "/api/native/operations" && *method == Method::POST {
        let body = match read_json_body(req, 256 * 1024).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let kind = body.get("kind").and_then(|v| v.as_str()).unwrap_or("");
        let args = body.get("args").cloned().unwrap_or_else(|| json!({}));
        return match state.native.operation(kind, args).await {
            Ok(res) => json_resp(StatusCode::ACCEPTED, res),
            Err(e) => map_native_err(e),
        };
    }
    if let Some(rest) = path.strip_prefix("/api/native/operations/") {
        if let Some(job_id) = rest.strip_suffix("/cancel") {
            if *method == Method::POST {
                return match state.native.cancel_job(job_id) {
                    Ok(res) => json_resp(StatusCode::OK, res),
                    Err(e) => map_native_err(e),
                };
            }
        }
    }
    if let Some(rest) = path.strip_prefix("/api/native/instances/") {
        if *method == Method::POST {
            if let Some(inst_id) = rest.strip_suffix("/unload") {
                return match state.native.unload(inst_id, false).await {
                    Ok(res) => json_resp(StatusCode::OK, res),
                    Err(e) => map_native_err(e),
                };
            }
            if let Some(inst_id) = rest.strip_suffix("/default") {
                return match state.native.set_default_instance(inst_id) {
                    Ok(res) => json_resp(StatusCode::OK, res),
                    Err(e) => map_native_err(e),
                };
            }
        }
    }
    if let Some(rest) = path.strip_prefix("/api/native/models/") {
        if let Some(model_id) = rest.strip_suffix("/settings") {
            if *method == Method::GET {
                return match state.native.model_settings(model_id) {
                    Ok(mut settings) => {
                        let hints = state
                            .native
                            .model_settings_hints(model_id)
                            .unwrap_or_else(|_| json!({}));
                        if let Some(obj) = settings.as_object_mut() {
                            obj.insert("tuned".to_string(), Value::Null);
                            obj.insert("hints".to_string(), hints);
                        }
                        json_resp(StatusCode::OK, settings)
                    }
                    Err(e) => map_native_err(e),
                };
            }
            if *method == Method::PATCH {
                let body = match read_json_body(req, 256 * 1024).await {
                    Ok(b) => b,
                    Err(r) => return r,
                };
                return match state.native.save_model_settings(model_id, &body) {
                    Ok(saved) => json_resp(StatusCode::OK, saved),
                    Err(e) => map_native_err(e),
                };
            }
        }
        if let Some(model_id) = rest.strip_suffix("/settings-file") {
            if *method == Method::GET {
                return match state.native.model_settings_file(model_id) {
                    Ok(info) => json_resp(StatusCode::OK, info),
                    Err(e) => map_native_err(e),
                };
            }
            if *method == Method::POST {
                return match state.native.open_model_settings_file(model_id, false) {
                    Ok(info) => json_resp(StatusCode::OK, info),
                    Err(e) => map_native_err(e),
                };
            }
        }
        if let Some(model_id) = rest.strip_suffix("/reveal") {
            let model_id = urlencoding::decode(model_id)
                .map(|c| c.into_owned())
                .unwrap_or_else(|_| model_id.to_string());
            if *method == Method::POST {
                return match state.native.reveal_model_in_explorer(&model_id) {
                    Ok(info) => json_resp(StatusCode::OK, info),
                    Err(e) => map_native_err(e),
                };
            }
        }
    }

    if path == "/api/native/engine-restart/dismiss" && *method == Method::POST {
        return json_resp(StatusCode::OK, state.native.state());
    }
    if path == "/api/native/logs" && *method == Method::GET {
        return json_resp(StatusCode::OK, json!({ "logs": state.native.logs() }));
    }
    if path == "/api/native/logs/save" && *method == Method::POST {
        let downloads = strata_core::paths::home_dir().join("Downloads");
        let _ = fs::create_dir_all(&downloads);
        let fname = format!("strata-diagnostics-{}.txt", crate::util::compact_timestamp());
        let fpath = downloads.join(fname);
        let mut lines = vec![
            format!("PolyStrata diagnostics {}", crate::util::now_iso()),
            format!("Version {}", env!("CARGO_PKG_VERSION")),
            String::new(),
            "== Engine messages ==".to_string(),
        ];
        for l in state.native.logs() {
            lines.push(format!(
                "{} {}: {}",
                l.get("at").and_then(|v| v.as_str()).unwrap_or(""),
                l.get("instanceId").and_then(|v| v.as_str()).unwrap_or(""),
                l.get("line").and_then(|v| v.as_str()).unwrap_or("")
            ));
        }
        let _ = fs::write(&fpath, lines.join("\n"));
        return json_resp(StatusCode::OK, json!({ "path": fpath.to_string_lossy() }));
    }
    if path == "/api/native/studio" && *method == Method::GET {
        return json_resp(StatusCode::OK, json!({ "models": [] }));
    }
    if path == "/api/native/local/preview" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let p = body.get("path").and_then(|v| v.as_str()).unwrap_or("");
        if p.trim().is_empty() {
            return err_resp_extra(
                StatusCode::NOT_IMPLEMENTED,
                "Provide a path to a GGUF file or folder.",
                Some("chooser-unavailable"),
                None,
            );
        }
        return match state.native.local_preview(p) {
            Ok(preview) => json_resp(
                StatusCode::OK,
                json!({ "path": p.trim(), "preview": preview }),
            ),
            Err(e) => map_native_err(e),
        };
    }
    if path == "/api/native/files/scan" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let p = body.get("path").and_then(|v| v.as_str()).unwrap_or("");
        if p.trim().is_empty() {
            return err_resp_extra(
                StatusCode::BAD_REQUEST,
                "Choose a model file or folder.",
                Some("chooser-unavailable"),
                None,
            );
        }
        return match state.native.local_files_scan(p, false) {
            Ok((resolved, scan)) => json_resp(
                StatusCode::OK,
                json!({ "path": resolved, "scan": scan }),
            ),
            Err(e) => map_native_err(e),
        };
    }
    if path == "/api/native/files/verify" && *method == Method::POST {
        let body = match read_json_body(req, 65_536).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let p = body.get("path").and_then(|v| v.as_str()).unwrap_or("");
        if p.trim().is_empty() {
            return err_resp(StatusCode::BAD_REQUEST, "Provide a model file or folder to verify.");
        }
        let id = format!("verify-{}", uuid::Uuid::new_v4().simple());
        let status = match state.native.local_files_scan(p, true) {
            Ok((_, scan)) => json!({
                "id": id,
                "state": "done",
                "name": Value::Null,
                "percent": 100,
                "result": scan,
                "error": Value::Null,
            }),
            Err(e) => json!({
                "id": id,
                "state": "error",
                "name": Value::Null,
                "percent": 0,
                "result": Value::Null,
                "error": e.to_string(),
            }),
        };
        state.native.store_verify_result(id.clone(), status);
        return json_resp(StatusCode::OK, json!({ "id": id }));
    }
    if let Some(vid) = path.strip_prefix("/api/native/files/verify/") {
        if *method == Method::GET && !vid.contains('/') {
            return match state.native.get_verify_result(vid) {
                Some(v) => json_resp(StatusCode::OK, v),
                None => err_resp(StatusCode::NOT_FOUND, "Verification job not found."),
            };
        }
    }
    if path == "/api/native/benchmark" && *method == Method::GET {
        return json_resp(StatusCode::OK, state.native.read_saved_benchmark());
    }
    if path == "/api/native/downloads" && *method == Method::GET {
        return json_resp(
            StatusCode::OK,
            json!({ "items": [], "active": 0, "worker": false }),
        );
    }
    if path == "/api/native/downloads/clear" && *method == Method::POST {
        return json_resp(StatusCode::OK, json!({ "ok": true }));
    }
    if path == "/api/native/tune/status" && *method == Method::GET {
        return json_resp(
            StatusCode::OK,
            state.tuning.tune_status(query.get("model").map(String::as_str)),
        );
    }
    if path == "/api/native/tune/effective" && *method == Method::GET {
        return json_resp(
            StatusCode::OK,
            state
                .tuning
                .tune_effective(query.get("model").map(String::as_str)),
        );
    }
    if path == "/api/native/tune/off" && *method == Method::POST {
        return json_resp(StatusCode::OK, json!({ "ok": true }));
    }
    if path == "/api/native/tune/presets" && *method == Method::GET {
        return json_resp(StatusCode::OK, state.tuning.presets_list());
    }
    if path == "/api/native/tune/undo" && *method == Method::POST {
        return json_resp(StatusCode::OK, json!({ "ok": true }));
    }
    if let Some(rest) = path.strip_prefix("/api/native/tune/presets/") {
        let parts: Vec<&str> = rest.split('/').collect();
        if parts.len() == 2 && *method == Method::POST {
            let body = match read_json_body(req, 65_536).await {
                Ok(b) => b,
                Err(r) => return r,
            };
            return match state.tuning.preset_action(parts[1], parts[0], &body) {
                Ok(res) => json_resp(StatusCode::OK, res),
                Err(e) => map_native_err(e),
            };
        }
    }

    err_resp(StatusCode::NOT_FOUND, "Unknown native control action.")
}

async fn dispatch_visual_browser(
    state: &Arc<HostState>,
    method: &Method,
    path: &str,
    query: &HashMap<String, String>,
    req: Request,
) -> Response {
    if let Some(stage_id) = path.strip_prefix("/api/visual-browser/stage/") {
        if *method == Method::GET {
            match state
                .agent
                .visual_browser_action("stage", json!({ "id": stage_id }))
                .await
            {
                Ok(val) => {
                    let Some(html) = val.get("html").and_then(|v| v.as_str()) else {
                        return err_resp(StatusCode::NOT_FOUND, "No staged preview page.");
                    };
                    let bytes = html.as_bytes().to_vec();
                    let len = bytes.len();
                    let mut resp = Response::new(Body::from(bytes));
                    *resp.status_mut() = StatusCode::OK;
                    let h = resp.headers_mut();
                    h.insert(
                        header::CONTENT_TYPE,
                        HeaderValue::from_static("text/html; charset=utf-8"),
                    );
                    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
                    if let Ok(cl) = HeaderValue::from_str(&len.to_string()) {
                        h.insert(header::CONTENT_LENGTH, cl);
                    }
                    h.insert(
                        HeaderName::from_static("cross-origin-opener-policy"),
                        HeaderValue::from_static("same-origin"),
                    );
                    h.insert(
                        HeaderName::from_static("referrer-policy"),
                        HeaderValue::from_static("no-referrer"),
                    );
                    return resp;
                }
                Err(_) => return err_resp(StatusCode::NOT_FOUND, "No staged preview page."),
            }
        }
    }

    if path == "/api/visual-browser/state" && *method == Method::GET {
        let sid = query.get("sessionId").cloned().unwrap_or_default();
        return match state
            .agent
            .visual_browser_action("state", json!({ "sessionId": sid }))
            .await
        {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }

    if *method == Method::POST {
        let body = match read_json_body(req, 256 * 1024).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let action = match path {
            "/api/visual-browser/open" => "open",
            "/api/visual-browser/native-signin" => "native-signin",
            "/api/visual-browser/native-signin/finish" => "native-signin-finish",
            "/api/visual-browser/clear-profile" => "clear-profile",
            "/api/visual-browser/viewport" => "viewport",
            "/api/visual-browser/interact" => "interact",
            "/api/visual-browser/close" => "close",
            "/api/visual-browser/call" => "call",
            _ => return err_resp(StatusCode::NOT_FOUND, "Unknown visual browser route."),
        };
        if matches!(
            action,
            "open" | "native-signin" | "native-signin-finish" | "viewport" | "interact"
        ) {
            let sid = body
                .get("sessionId")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim();
            if sid.is_empty() {
                return err_resp(StatusCode::BAD_REQUEST, "Missing sessionId.");
            }
        }
        let mut payload = body;
        if let Some(obj) = payload.as_object_mut() {
            obj.entry("hostPort").or_insert_with(|| json!(state.opts.port));
            if let Some(sid) = obj.get("sessionId").and_then(|v| v.as_str()).map(String::from) {
                if !sid.is_empty() {
                    let root = state.chat_root(&sid);
                    obj.entry("workspacePath")
                        .or_insert_with(|| json!(root.to_string_lossy()));
                }
            }
        }
        return match state.agent.visual_browser_action(action, payload).await {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }

    err_resp(StatusCode::NOT_FOUND, "Unknown visual browser route.")
}

async fn dispatch_memory(
    state: &Arc<HostState>,
    method: &Method,
    path: &str,
    query: &HashMap<String, String>,
    req: Request,
) -> Response {
    if path == "/api/internal/memory/call" && *method == Method::POST {
        let body = match read_json_body(req, 256 * 1024).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        return match state.agent.memory_action("call", body) {
            Ok(res) => json_resp(StatusCode::OK, res),
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }
    if path == "/api/memory" && *method == Method::GET {
        let ws_id = query.get("workspaceId").map(String::as_str);
        let ws_p = query.get("workspacePath").map(String::as_str);
        let Some(resolved) = state.store.resolve_known_workspace(ws_id, ws_p) else {
            return err_resp(StatusCode::FORBIDDEN, "That folder is not in your workspaces.");
        };
        let q = query.get("query").cloned().unwrap_or_default();
        let limit: u64 = query
            .get("limit")
            .and_then(|s| s.parse().ok())
            .unwrap_or(if q.trim().is_empty() { 50 } else { 20 });
        let all = query.get("all").map(String::as_str) == Some("1");
        let action = if q.trim().is_empty() { "list" } else { "recall" };
        return match state.agent.memory_action(
            action,
            json!({
                "workspacePath": resolved.to_string_lossy(),
                "query": q,
                "limit": limit,
                "includeAllWorkspaces": all,
            }),
        ) {
            Ok(res) => {
                if res.get("memories").is_some() {
                    json_resp(StatusCode::OK, res)
                } else {
                    json_resp(StatusCode::OK, json!({ "memories": res }))
                }
            }
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }
    if path == "/api/memory" && *method == Method::POST {
        let body = match read_json_body(req, 256 * 1024).await {
            Ok(b) => b,
            Err(r) => return r,
        };
        let ws_id = body.get("workspaceId").and_then(|v| v.as_str());
        let ws_p = body.get("workspacePath").and_then(|v| v.as_str());
        let Some(resolved) = state.store.resolve_known_workspace(ws_id, ws_p) else {
            return err_resp(StatusCode::FORBIDDEN, "That folder is not in your workspaces.");
        };
        let mut payload: Map<String, Value> = body.as_object().cloned().unwrap_or_default();
        payload.insert(
            "workspacePath".to_string(),
            json!(resolved.to_string_lossy()),
        );
        payload
            .entry("source".to_string())
            .or_insert_with(|| json!("user"));
        return match state
            .agent
            .memory_action("remember", Value::Object(payload))
        {
            Ok(res) => json_resp(StatusCode::CREATED, res),
            Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
        };
    }
    if let Some(raw_id) = path.strip_prefix("/api/memory/") {
        if *method == Method::DELETE {
            let mem_id = urlencoding::decode(raw_id)
                .map(|c| c.into_owned())
                .unwrap_or_else(|_| raw_id.to_string());
            return match state
                .agent
                .memory_action("forget", json!({ "id": mem_id }))
            {
                Ok(res) => json_resp(StatusCode::OK, res),
                Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
            };
        }
    }
    err_resp(StatusCode::NOT_FOUND, "Unknown memory route.")
}
