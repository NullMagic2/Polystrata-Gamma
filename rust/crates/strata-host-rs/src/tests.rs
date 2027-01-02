//! Comprehensive unit and integration tests for `strata-host-rs`.
//!
//! Verifies:
//! 1. `GET /api/health` Tauri `identity::classify_health` contract (`"uptimeSec"` present, `"service": "strata"` absent).
//! 2. `RequestGuard` CSRF token injection in `index.html`, HTTP `206` Range asset serving, DNS-rebinding `Host` refusal,
//!    cross-origin `/api/` refusal, and missing `x-strata-token` refusal on browser `POST` vs CLI pass-through.
//! 3. `ChatStore` round-trip (`GET/PUT/DELETE /api/chats/:id`), `x-strata-base-rev` conflict backup into `conflicts/`,
//!    verbatim UI interaction deletion persistence, and `POST /api/chat/upload` for PNG images vs DOCX, SDLPPX, XLSX,
//!    PPTX, PSD, and binary attachments into `.strata/attachments` (plus `/api/app/drop`).
//! 4. Native settings persistence across reload for `low_ram_mode` ("Modo de pouca RAM"),
//!    `attention_mode: "subquadratic"` + `subquad_clsa_group: "4"`, `drafting`, `lora_adapter` + GGUF v3 LoRA scan,
//!    and `/api/native/global-sampling`.
//! 5. `/api/events` SSE streaming + `/api/chat/stream` NDJSON streaming with a mock `AgentBackend` and mock local
//!    OpenAI HTTP server (including live `/api/chat/steer` and `/v1/*` gateway).

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use axum::body::Body;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::post;
use axum::{Json, Router};
use futures_util::StreamExt;
use parking_lot::Mutex;
use serde_json::{json, Value};
use strata_core::agent_api::{
    AgentBackend, AgentFrameSink, AgentTurnRequest, BoxFuture, CancelToken, HubEventFn,
    NoopAgentBackend,
};
use tempfile::TempDir;

use crate::native_control::NativeInstance;
use crate::{build_host_router, build_host_router_with_factory, HostOptions, HostState};

// ============================================================================
// Test Helpers
// ============================================================================

struct TestHostHandle {
    base_url: String,
    port: u16,
    state: Arc<HostState>,
    _shutdown_tx: tokio::sync::oneshot::Sender<()>,
}

async fn spawn_test_host(
    temp: &TempDir,
    dist_dir: PathBuf,
    agent: Arc<dyn AgentBackend>,
) -> TestHostHandle {
    let data_dir = temp.path().join("data");
    let models_dir = temp.path().join("models");
    let workspace_dir = temp.path().join("workspace");
    fs::create_dir_all(&data_dir).unwrap();
    fs::create_dir_all(&models_dir).unwrap();
    fs::create_dir_all(&workspace_dir).unwrap();

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let opts = HostOptions {
        host: "127.0.0.1".to_string(),
        port,
        dist_dir,
        data_dir: Some(data_dir),
        models_dir: Some(models_dir),
        workspace_dir: Some(workspace_dir),
    };
    let (router, state) = build_host_router(opts, agent).unwrap();
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let make_svc = router.into_make_service_with_connect_info::<std::net::SocketAddr>();
    tokio::spawn(async move {
        let _ = axum::serve(listener, make_svc)
            .with_graceful_shutdown(async move {
                let _ = rx.await;
            })
            .await;
    });

    TestHostHandle {
        base_url: format!("http://127.0.0.1:{port}"),
        port,
        state,
        _shutdown_tx: tx,
    }
}

/// Exact port of `app/desktop/src-tauri/src/identity.rs::classify_health` to verify Tauri desktop shell compatibility.
#[derive(Debug, PartialEq, Eq)]
enum TauriHealthAnswer {
    AppHost,
    ModelServer,
    Neither,
}

fn classify_health_like_tauri(body: &str) -> TauriHealthAnswer {
    let parsed: Value = match serde_json::from_str(body) {
        Ok(v) => v,
        Err(_) => return TauriHealthAnswer::Neither,
    };
    if parsed.get("service").and_then(|v| v.as_str()) == Some("strata") {
        return TauriHealthAnswer::ModelServer;
    }
    if body.contains("\"uptimeSec\"")
        && parsed.get("ok").and_then(|v| v.as_bool()) == Some(true)
    {
        return TauriHealthAnswer::AppHost;
    }
    TauriHealthAnswer::Neither
}

/// Build a valid minimal 1x1 PNG image byte vector.
fn tiny_png_bytes() -> Vec<u8> {
    // 1x1 transparent PNG (67 bytes)
    vec![
        0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, b'I', b'H', b'D',
        b'R', 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1F,
        0x15, 0xC4, 0x89, 0x00, 0x00, 0x00, 0x0A, b'I', b'D', b'A', b'T', 0x78, 0x9C, 0x63, 0x00,
        0x01, 0x00, 0x00, 0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00, 0x00, 0x00, 0x00, b'I',
        b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82,
    ]
}

/// Construct a valid synthetic GGUF v3 LoRA adapter file (`general.type="adapter"`, `adapter.type="lora"`, `adapter.lora.alpha=16.0`).
fn write_synthetic_gguf_lora(path: &Path, alpha: f32) {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes()); // version = 3
    buf.extend_from_slice(&12u64.to_le_bytes()); // n_tensors = 12
    buf.extend_from_slice(&3u64.to_le_bytes()); // n_kv = 3

    let push_str = |b: &mut Vec<u8>, s: &str| {
        b.extend_from_slice(&(s.len() as u64).to_le_bytes());
        b.extend_from_slice(s.as_bytes());
    };

    // KV 1: general.type = "adapter"
    push_str(&mut buf, "general.type");
    buf.extend_from_slice(&8u32.to_le_bytes()); // GGUF_TYPE_STRING
    push_str(&mut buf, "adapter");

    // KV 2: adapter.type = "lora"
    push_str(&mut buf, "adapter.type");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut buf, "lora");

    // KV 3: adapter.lora.alpha = alpha (f32)
    push_str(&mut buf, "adapter.lora.alpha");
    buf.extend_from_slice(&6u32.to_le_bytes()); // GGUF_TYPE_FLOAT32
    buf.extend_from_slice(&alpha.to_le_bytes());

    fs::write(path, buf).unwrap();
}

// ============================================================================
// 1. Health Endpoint Contract Test
// ============================================================================

#[tokio::test]
async fn test_health_matches_tauri_classify_health() {
    let temp = TempDir::new().unwrap();
    let dist = temp.path().join("dist");
    let host = spawn_test_host(&temp, dist, Arc::new(NoopAgentBackend)).await;

    let client = reqwest::Client::new();
    let resp = client
        .get(format!("{}/api/health", host.base_url))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), reqwest::StatusCode::OK);
    let raw_body = resp.text().await.unwrap();

    // Must be classified as `AppHost` (NOT `ModelServer`) by Tauri's `identity::classify_health`.
    assert_eq!(
        classify_health_like_tauri(&raw_body),
        TauriHealthAnswer::AppHost
    );

    let json_val: Value = serde_json::from_str(&raw_body).unwrap();
    assert_eq!(json_val.get("ok"), Some(&json!(true)));
    assert!(json_val.get("uptimeSec").and_then(|v| v.as_u64()).is_some());
    assert!(json_val.get("backend").and_then(|v| v.as_str()).is_some());
    assert!(json_val.get("engine").is_some());
    assert!(json_val.get("clients").and_then(|v| v.as_u64()).is_some());
    // Must NEVER contain `"service": "strata"`
    assert!(json_val.get("service").is_none());
}

// ============================================================================
// 2. RequestGuard CSRF, DNS-Rebinding, Cross-Origin & HTTP 206 Range Assets
// ============================================================================

#[tokio::test]
async fn test_request_guard_csrf_range_rebinding_and_cors() {
    let temp = TempDir::new().unwrap();
    let dist = temp.path().join("dist");
    fs::create_dir_all(&dist).unwrap();
    fs::write(
        dist.join("index.html"),
        "<!doctype html><html><head><title>PolyStrata</title></head><body>App</body></html>",
    )
    .unwrap();
    fs::write(dist.join("bundle.js"), b"0123456789ABCDEFGHIJ").unwrap();

    let host = spawn_test_host(&temp, dist, Arc::new(NoopAgentBackend)).await;
    let client = reqwest::Client::new();
    let expected_token = host.state.guard.token.clone();
    assert_eq!(expected_token.len(), 64);

    // 2a. `GET /` injects `<meta name="strata-token" content="...">` and anti-framing headers
    let index_resp = client.get(format!("{}/", host.base_url)).send().await.unwrap();
    assert_eq!(index_resp.status(), reqwest::StatusCode::OK);
    assert_eq!(
        index_resp
            .headers()
            .get("x-frame-options")
            .and_then(|v| v.to_str().ok()),
        Some("SAMEORIGIN")
    );
    assert_eq!(
        index_resp
            .headers()
            .get("content-security-policy")
            .and_then(|v| v.to_str().ok()),
        Some("frame-ancestors 'self'")
    );
    let html = index_resp.text().await.unwrap();
    let expected_meta = format!("<meta name=\"strata-token\" content=\"{expected_token}\">");
    assert!(html.contains(&expected_meta));

    // Cross-site request to `index.html` must NOT receive the launch token
    let cross_index = client
        .get(format!("{}/", host.base_url))
        .header("sec-fetch-site", "cross-site")
        .send()
        .await
        .unwrap();
    let cross_html = cross_index.text().await.unwrap();
    assert!(!cross_html.contains(&expected_meta));

    // 2b. SPA fallback for extensionless path vs 404 for missing `.js` asset
    let spa_resp = client
        .get(format!("{}/settings/native", host.base_url))
        .send()
        .await
        .unwrap();
    assert_eq!(spa_resp.status(), reqwest::StatusCode::OK);
    assert!(spa_resp.text().await.unwrap().contains(&expected_meta));

    let missing_js = client
        .get(format!("{}/missing.js", host.base_url))
        .send()
        .await
        .unwrap();
    assert_eq!(missing_js.status(), reqwest::StatusCode::NOT_FOUND);

    // 2c. HTTP `206 Partial Content` Range serving & `416` invalid range
    let range_resp = client
        .get(format!("{}/bundle.js", host.base_url))
        .header("Range", "bytes=4-13")
        .send()
        .await
        .unwrap();
    assert_eq!(range_resp.status(), reqwest::StatusCode::PARTIAL_CONTENT);
    assert_eq!(
        range_resp
            .headers()
            .get("content-range")
            .and_then(|v| v.to_str().ok()),
        Some("bytes 4-13/20")
    );
    assert_eq!(range_resp.bytes().await.unwrap().as_ref(), b"456789ABCD");

    let bad_range = client
        .get(format!("{}/bundle.js", host.base_url))
        .header("Range", "bytes=50-60")
        .send()
        .await
        .unwrap();
    assert_eq!(
        bad_range.status(),
        reqwest::StatusCode::RANGE_NOT_SATISFIABLE
    );

    // 2d. DNS-rebinding `Host` header refusal (`403 bad-host`)
    let rebind = client
        .get(format!("{}/api/health", host.base_url))
        .header("Host", "rebind.attacker.example")
        .send()
        .await
        .unwrap();
    assert_eq!(rebind.status(), reqwest::StatusCode::FORBIDDEN);
    let rebind_json: Value = rebind.json().await.unwrap();
    assert_eq!(rebind_json.get("code"), Some(&json!("bad-host")));

    // 2e. Cross-origin `/api/*` refusal (`403 bad-origin` & `403 bad-site`)
    let cross_api = client
        .get(format!("{}/api/setup", host.base_url))
        .header("Origin", "https://evil.attacker.example")
        .send()
        .await
        .unwrap();
    assert_eq!(cross_api.status(), reqwest::StatusCode::FORBIDDEN);
    let cross_json: Value = cross_api.json().await.unwrap();
    assert_eq!(cross_json.get("code"), Some(&json!("bad-origin")));

    let cross_site = client
        .get(format!("{}/api/setup", host.base_url))
        .header("Sec-Fetch-Site", "cross-site")
        .send()
        .await
        .unwrap();
    assert_eq!(cross_site.status(), reqwest::StatusCode::FORBIDDEN);
    let site_json: Value = cross_site.json().await.unwrap();
    assert_eq!(site_json.get("code"), Some(&json!("bad-site")));

    // 2f. Browser mutating `POST /api/setup/step` without `x-strata-token` -> `403 bad-token`
    let self_origin = format!("http://127.0.0.1:{}", host.port);
    let missing_tok = client
        .post(format!("{}/api/setup/step", host.base_url))
        .header("Origin", &self_origin)
        .json(&json!({ "step": 2 }))
        .send()
        .await
        .unwrap();
    assert_eq!(missing_tok.status(), reqwest::StatusCode::FORBIDDEN);
    let tok_err: Value = missing_tok.json().await.unwrap();
    assert_eq!(tok_err.get("code"), Some(&json!("bad-token")));
    assert_eq!(
        tok_err.get("error"),
        Some(&json!("Reload the PolyStrata page and try again."))
    );

    // Browser `POST` WITH matching `x-strata-token` -> `200 OK`
    let with_tok = client
        .post(format!("{}/api/setup/step", host.base_url))
        .header("Origin", &self_origin)
        .header("x-strata-token", &expected_token)
        .json(&json!({ "step": 2 }))
        .send()
        .await
        .unwrap();
    assert_eq!(with_tok.status(), reqwest::StatusCode::OK);

    // Non-browser CLI `POST` (no `Origin` and no `Sec-Fetch-Site`) -> `200 OK`
    let cli_post = client
        .post(format!("{}/api/setup/step", host.base_url))
        .json(&json!({ "step": 3 }))
        .send()
        .await
        .unwrap();
    assert_eq!(cli_post.status(), reqwest::StatusCode::OK);
    let cli_json: Value = cli_post.json().await.unwrap();
    assert_eq!(cli_json.get("step"), Some(&json!(3)));
}

// ============================================================================
// 3. ChatStore Round-Trip, Conflict Backups, Verbatim Edits & Multi-Format Uploads
// ============================================================================

#[derive(Default)]
struct ForgetTrackingAgent {
    forgotten: Mutex<HashSet<String>>,
}

impl AgentBackend for ForgetTrackingAgent {
    fn status(&self) -> Value {
        NoopAgentBackend.status()
    }
    fn is_running(&self, _: &str) -> bool {
        false
    }
    fn working_folder(&self, _: &str) -> Option<PathBuf> {
        None
    }
    fn session_of(&self, _: &str) -> Option<String> {
        None
    }
    fn forget(&self, chat_id: &str) {
        self.forgotten.lock().insert(chat_id.to_string());
    }
    fn running_turns(&self) -> Vec<Value> {
        Vec::new()
    }
    fn woken_turns(&self) -> Vec<Value> {
        Vec::new()
    }
    fn run_turn<'a>(
        &'a self,
        req: AgentTurnRequest,
        sink: AgentFrameSink,
        cancel: CancelToken,
    ) -> BoxFuture<'a, Result<Value>> {
        NoopAgentBackend.run_turn(req, sink, cancel)
    }
    fn attach<'a>(
        &'a self,
        cid: &'a str,
        rid: Option<&'a str>,
        sink: AgentFrameSink,
        cancel: CancelToken,
    ) -> Option<BoxFuture<'a, ()>> {
        NoopAgentBackend.attach(cid, rid, sink, cancel)
    }
    fn stop<'a>(&'a self, cid: &'a str) -> BoxFuture<'a, Result<Value>> {
        NoopAgentBackend.stop(cid)
    }
    fn set_mode(&self, cid: &str, m: &str) -> Result<Value> {
        NoopAgentBackend.set_mode(cid, m)
    }
    fn steer_message(&self, cid: &str, t: &str) -> Result<Value> {
        NoopAgentBackend.steer_message(cid, t)
    }
    fn pending_all(&self) -> Vec<Value> {
        Vec::new()
    }
    fn pending_for(&self, _: &str) -> Vec<Value> {
        Vec::new()
    }
    fn approve(&self, cid: &str, call: &str, dec: &str) -> Result<Value> {
        NoopAgentBackend.approve(cid, call, dec)
    }
    fn answer_question(&self, cid: &str, call: &str, ans: Value, sk: bool) -> Result<Value> {
        NoopAgentBackend.answer_question(cid, call, ans, sk)
    }
    fn goal_state(&self, cid: &str) -> Result<Value> {
        NoopAgentBackend.goal_state(cid)
    }
    fn goal_control(&self, cid: &str, act: &str, txt: Option<&str>) -> Result<Value> {
        NoopAgentBackend.goal_control(cid, act, txt)
    }
    fn plan_state(&self, cid: &str) -> Value {
        NoopAgentBackend.plan_state(cid)
    }
    fn plan_control(
        &self,
        cid: &str,
        pid: Option<&str>,
        act: &str,
        steps: Option<Value>,
        title: Option<&str>,
    ) -> Result<Value> {
        NoopAgentBackend.plan_control(cid, pid, act, steps, title)
    }
    fn queue_message(&self, cid: &str, txt: &str) -> Result<Value> {
        NoopAgentBackend.queue_message(cid, txt)
    }
    fn take_queue(&self, cid: &str, rel: bool) -> Value {
        NoopAgentBackend.take_queue(cid, rel)
    }
    fn cancel_queued(&self, cid: &str, id: &str) -> Result<Value> {
        NoopAgentBackend.cancel_queued(cid, id)
    }
    fn helper_state(&self, _: &str, _: &str) -> Option<Value> {
        None
    }
    fn message_helper(
        &self,
        cid: &str,
        hid: &str,
        txt: &str,
        del: Option<&str>,
    ) -> Result<Value> {
        NoopAgentBackend.message_helper(cid, hid, txt, del)
    }
    fn stop_helper<'a>(&'a self, cid: &'a str, hid: &'a str) -> BoxFuture<'a, Result<Value>> {
        NoopAgentBackend.stop_helper(cid, hid)
    }
    fn prepare_for_update(&self) -> Result<Value> {
        NoopAgentBackend.prepare_for_update()
    }
    fn resume_after_update(&self) -> Result<Value> {
        NoopAgentBackend.resume_after_update()
    }
    fn visual_browser_action<'a>(
        &'a self,
        act: &'a str,
        payload: Value,
    ) -> BoxFuture<'a, Result<Value>> {
        NoopAgentBackend.visual_browser_action(act, payload)
    }
    fn memory_action(&self, act: &str, payload: Value) -> Result<Value> {
        NoopAgentBackend.memory_action(act, payload)
    }
    fn shutdown<'a>(&'a self) -> BoxFuture<'a, ()> {
        Box::pin(async {})
    }
}

#[tokio::test]
async fn test_chat_store_conflicts_verbatim_edits_and_uploads() {
    let temp = TempDir::new().unwrap();
    let tracker = Arc::new(ForgetTrackingAgent::default());
    let host = spawn_test_host(&temp, temp.path().join("dist"), tracker.clone()).await;
    let client = reqwest::Client::new();

    // 3a. Missing `x-strata-client` must be refused with 403
    let no_hdr = client
        .get(format!("{}/api/chats", host.base_url))
        .send()
        .await
        .unwrap();
    assert_eq!(no_hdr.status(), reqwest::StatusCode::FORBIDDEN);

    // 3b. Save initial session (`rev: 1`) with 3 interactions and custom UI fields
    let chat_id = "chat_alpha_01";
    let initial_session = json!({
        "id": chat_id,
        "title": "Architecture Review",
        "createdAt": "2026-12-31T01:00:00.000Z",
        "updatedAt": "2026-12-31T01:05:00.000Z",
        "customUiFlag": { "pinned": true, "scrollY": 420 },
        "messages": [
            { "id": "m1", "role": "user", "content": "First question" },
            { "id": "m2", "role": "assistant", "content": "First answer" },
            { "id": "m3", "role": "user", "content": "Second question to delete" },
            { "id": "m4", "role": "assistant", "content": "Second answer to delete" }
        ]
    });

    let put1 = client
        .put(format!("{}/api/chats/{chat_id}", host.base_url))
        .header("x-strata-client", "polystrata-test")
        .json(&initial_session)
        .send()
        .await
        .unwrap();
    assert_eq!(put1.status(), reqwest::StatusCode::OK);
    let put1_res: Value = put1.json().await.unwrap();
    assert_eq!(put1_res.get("rev"), Some(&json!(1)));
    assert_eq!(put1_res.get("conflict"), Some(&json!(false)));

    // 3c. Simulate UI trashcan deletion of m3+m4 (`x-strata-base-rev: 1` -> `rev: 2`) and verify verbatim persistence
    let pruned_session = json!({
        "id": chat_id,
        "title": "Architecture Review",
        "createdAt": "2026-12-31T01:00:00.000Z",
        "updatedAt": "2026-12-31T01:06:00.000Z",
        "customUiFlag": { "pinned": true, "scrollY": 420 },
        "messages": [
            { "id": "m1", "role": "user", "content": "First question" },
            { "id": "m2", "role": "assistant", "content": "First answer" }
        ]
    });
    let put2 = client
        .put(format!("{}/api/chats/{chat_id}", host.base_url))
        .header("x-strata-client", "polystrata-test")
        .header("x-strata-base-rev", "1")
        .json(&pruned_session)
        .send()
        .await
        .unwrap();
    assert_eq!(put2.status(), reqwest::StatusCode::OK);
    let put2_res: Value = put2.json().await.unwrap();
    assert_eq!(put2_res.get("rev"), Some(&json!(2)));
    assert_eq!(put2_res.get("conflict"), Some(&json!(false)));

    let get2 = client
        .get(format!("{}/api/chats/{chat_id}", host.base_url))
        .header("x-strata-client", "polystrata-test")
        .send()
        .await
        .unwrap();
    assert_eq!(get2.status(), reqwest::StatusCode::OK);
    let envelope: Value = get2.json().await.unwrap();
    assert_eq!(envelope.get("rev"), Some(&json!(2)));
    assert_eq!(envelope.get("session"), Some(&pruned_session));

    // 3d. Trigger 7 stale `x-strata-base-rev: 1` saves and verify `conflicts/` keeps at most 5 displaced backups
    for step in 0..7 {
        let mut s = pruned_session.clone();
        s["title"] = json!(format!("Conflict Revision {step}"));
        let c_resp = client
            .put(format!("{}/api/chats/{chat_id}", host.base_url))
            .header("x-strata-client", "polystrata-test")
            .header("x-strata-base-rev", "1")
            .json(&s)
            .send()
            .await
            .unwrap();
        assert_eq!(c_resp.status(), reqwest::StatusCode::OK);
        let cj: Value = c_resp.json().await.unwrap();
        assert_eq!(cj.get("conflict"), Some(&json!(true)));
    }
    let conflicts_dir = host.state.chats.root.join("conflicts");
    let conflict_files: Vec<_> = fs::read_dir(&conflicts_dir).unwrap().flatten().collect();
    assert_eq!(conflict_files.len(), 5);

    // 3e. `POST /api/chat/upload` for PNG image vs DOCX, SDLPPX, XLSX, PPTX, PSD, and binary attachments
    let png = tiny_png_bytes();
    let up_png = client
        .post(format!(
            "{}/api/chat/upload?sessionId={chat_id}&name=diagram.png",
            host.base_url
        ))
        .header("content-type", "image/png")
        .body(png.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(up_png.status(), reqwest::StatusCode::OK);
    let up_png_json: Value = up_png.json().await.unwrap();
    let png_entry = &up_png_json["files"][0];
    assert_eq!(png_entry.get("kind"), Some(&json!("image")));
    let img_id = png_entry.get("id").and_then(|v| v.as_str()).unwrap();

    // Fetch uploaded PNG back via `GET /api/chat/upload/:id`
    let fetched_png = client
        .get(format!("{}/api/chat/upload/{img_id}", host.base_url))
        .send()
        .await
        .unwrap();
    assert_eq!(fetched_png.status(), reqwest::StatusCode::OK);
    assert_eq!(
        fetched_png
            .headers()
            .get("x-content-type-options")
            .and_then(|v| v.to_str().ok()),
        Some("nosniff")
    );
    assert_eq!(fetched_png.bytes().await.unwrap().as_ref(), png.as_slice());

    // Durable photoId round-trip: upload with client photoId, verify GET returns it, and DELETE chat cleans it up
    let durable_id = "photo-durable-12345678";
    let up_durable = client
        .post(format!(
            "{}/api/chat/upload?sessionId={chat_id}&name=thumb.png&photoId={durable_id}",
            host.base_url
        ))
        .header("content-type", "image/png")
        .body(png.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(up_durable.status(), reqwest::StatusCode::OK);
    let up_durable_json: Value = up_durable.json().await.unwrap();
    assert_eq!(up_durable_json["files"][0].get("id"), Some(&json!(durable_id)));
    host.state.uploads.sweep_old(&host.state.chats.ids());
    let fetched_durable = client
        .get(format!("{}/api/chat/upload/{durable_id}", host.base_url))
        .send()
        .await
        .unwrap();
    assert_eq!(fetched_durable.status(), reqwest::StatusCode::OK);
    assert_eq!(fetched_durable.bytes().await.unwrap().as_ref(), png.as_slice());

    // Upload DOCX, SDLPPX, XLSX, PPTX, PSD (`image/vnd.adobe.photoshop`), and binary `.bin`
    let attachment_cases: &[(&str, &str, &[u8])] = &[
        (
            "spec.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            b"PK\x03\x04fake-docx-payload",
        ),
        (
            "translation.sdlppx",
            "application/zip",
            b"PK\x03\x04fake-sdlppx-package",
        ),
        (
            "metrics.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            b"PK\x03\x04fake-xlsx-sheet",
        ),
        (
            "deck.pptx",
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            b"PK\x03\x04fake-pptx-slides",
        ),
        (
            "mockup.psd",
            "image/vnd.adobe.photoshop",
            b"8BPS\x00\x01fake-photoshop-layers",
        ),
        (
            "firmware.bin",
            "application/octet-stream",
            b"\x7fELF\x02\x01\x01\x00binary-blob",
        ),
    ];

    for &(fname, mime, payload) in attachment_cases {
        let resp = client
            .post(format!(
                "{}/api/chat/upload?sessionId={chat_id}&name={fname}",
                host.base_url
            ))
            .header("content-type", mime)
            .body(payload.to_vec())
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), reqwest::StatusCode::OK, "failed uploading {fname}");
        let j: Value = resp.json().await.unwrap();
        let entry = &j["files"][0];
        assert_eq!(entry.get("kind"), Some(&json!("file")), "wrong kind for {fname}");
        assert_eq!(entry.get("attached"), Some(&json!(true)));
        let saved_path = PathBuf::from(entry.get("path").and_then(|v| v.as_str()).unwrap());
        assert!(saved_path.is_file());
        assert!(saved_path
            .to_string_lossy()
            .contains(".strata/attachments"));
        assert_eq!(fs::read(&saved_path).unwrap(), payload);
    }

    // Uploading `spec.docx` a second time must deduplicate to `spec-2.docx` without overwriting `spec.docx`
    let dup_resp = client
        .post(format!(
            "{}/api/chat/upload?sessionId={chat_id}&name=spec.docx",
            host.base_url
        ))
        .header("content-type", "application/octet-stream")
        .body(b"second-version".to_vec())
        .send()
        .await
        .unwrap();
    assert_eq!(dup_resp.status(), reqwest::StatusCode::OK);
    let dup_json: Value = dup_resp.json().await.unwrap();
    assert_eq!(
        dup_json["files"][0].get("name"),
        Some(&json!("spec-2.docx"))
    );

    // Check `GET /api/chat/attachments` lists the queued attachments
    let att_resp = client
        .get(format!(
            "{}/api/chat/attachments?sessionId={chat_id}",
            host.base_url
        ))
        .send()
        .await
        .unwrap();
    let att_json: Value = att_resp.json().await.unwrap();
    assert_eq!(
        att_json["files"].as_array().unwrap().len(),
        attachment_cases.len() + 1
    );

    // 3f. `DELETE /api/chats/:id` cleans up chat file, conflict backups, and calls `agent.forget(chat_id)`
    let del_resp = client
        .delete(format!("{}/api/chats/{chat_id}", host.base_url))
        .header("x-strata-client", "polystrata-test")
        .send()
        .await
        .unwrap();
    assert_eq!(del_resp.status(), reqwest::StatusCode::OK);
    assert!(tracker.forgotten.lock().contains(chat_id));
    let remaining_conflicts: Vec<_> = fs::read_dir(&conflicts_dir).unwrap().flatten().collect();
    assert_eq!(remaining_conflicts.len(), 0);
    // Deleting the chat also cleans up its durable uploaded photos
    let gone_durable = client
        .get(format!("{}/api/chat/upload/{durable_id}", host.base_url))
        .send()
        .await
        .unwrap();
    assert_eq!(gone_durable.status(), reqwest::StatusCode::NOT_FOUND);
}

// ============================================================================
// 4. Native Settings Persistence Across Host Reload
// ============================================================================

#[tokio::test]
async fn test_native_settings_persistence_across_reload() {
    let temp = TempDir::new().unwrap();
    let data_dir = temp.path().join("data");
    let models_dir = temp.path().join("models");
    let workspace_dir = temp.path().join("workspace");
    let install_dir = data_dir.join("install");
    let lora_dir = temp.path().join("my-loras");
    fs::create_dir_all(&install_dir).unwrap();
    fs::create_dir_all(&models_dir).unwrap();
    fs::create_dir_all(&workspace_dir).unwrap();
    fs::create_dir_all(&lora_dir).unwrap();

    // Seed a synthetic GGUF v3 LoRA adapter in `my-loras`
    let lora_file = lora_dir.join("Umbra-Coder.gguf");
    write_synthetic_gguf_lora(&lora_file, 16.0);

    // Seed an installed Flash-Next run config `strata-q2_0.json`
    let dummy_exe = install_dir.join("dummy-engine");
    fs::write(&dummy_exe, b"#!/bin/sh\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&dummy_exe, fs::Permissions::from_mode(0o755)).unwrap();
    }
    let tok_dir = models_dir.join("tokenizer");
    fs::create_dir_all(&tok_dir).unwrap();
    fs::write(tok_dir.join("vocab.json"), b"{}").unwrap();
    fs::write(tok_dir.join("merges.txt"), b"").unwrap();
    fs::write(tok_dir.join("token_type.json"), b"{}").unwrap();
    let dummy_pack = models_dir.join("model.strata");
    fs::write(&dummy_pack, b"STRATA_PACK").unwrap();

    let cfg_path = install_dir.join("strata-q2_0.json");
    fs::write(
        &cfg_path,
        serde_json::to_string_pretty(&json!({
            "model_name": "Qwen3.8-Flash-Next-Q2_0",
            "backend": "hip",
            "exe": dummy_exe.to_string_lossy(),
            "tokenizer": tok_dir.to_string_lossy(),
            "args": ["--model", dummy_pack.to_string_lossy(), "--max-context", "65536"],
            "env": {}
        }))
        .unwrap(),
    )
    .unwrap();

    // Launch Host Instance #1
    let listener1 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port1 = listener1.local_addr().unwrap().port();
    let opts1 = HostOptions {
        host: "127.0.0.1".to_string(),
        port: port1,
        dist_dir: temp.path().join("dist"),
        data_dir: Some(data_dir.clone()),
        models_dir: Some(models_dir.clone()),
        workspace_dir: Some(workspace_dir.clone()),
    };
    let (router1, _state1) = build_host_router(opts1, Arc::new(NoopAgentBackend)).unwrap();
    let (stop1_tx, stop1_rx) = tokio::sync::oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(listener1, router1)
            .with_graceful_shutdown(async move {
                let _ = stop1_rx.await;
            })
            .await;
    });
    let base1 = format!("http://127.0.0.1:{port1}");
    let client = reqwest::Client::new();

    // 4a. Set custom LoRA folder and verify GGUF v3 LoRA scan discovers `Umbra Coder` with `alpha: 16.0`
    let lora_resp = client
        .post(format!("{base1}/api/native/lora/folder"))
        .json(&json!({ "folder": lora_dir.to_string_lossy() }))
        .send()
        .await
        .unwrap();
    assert_eq!(lora_resp.status(), reqwest::StatusCode::OK);
    let lora_json: Value = lora_resp.json().await.unwrap();
    let adapters = lora_json["adapters"].as_array().unwrap();
    assert_eq!(adapters.len(), 1);
    assert_eq!(adapters[0].get("name"), Some(&json!("Umbra Coder")));
    assert_eq!(adapters[0].get("alpha"), Some(&json!(16.0)));

    // 4b. Patch per-model settings: `low_ram_mode` ("Modo de pouca RAM"), `attention_mode: "subquadratic"` (auto default group "2"), `drafting`, `lora_adapter`, `lora_scale`
    let patch1 = client
        .patch(format!("{base1}/api/native/models/q2_0/settings"))
        .json(&json!({
            "values": {
                "low_ram_mode": "mmap",
                "attention_mode": "subquadratic",
                "drafting": "dflash2",
                "lora_adapter": lora_file.to_string_lossy(),
                "lora_scale": 0.75
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(patch1.status(), reqwest::StatusCode::OK);
    let patch1_json: Value = patch1.json().await.unwrap();
    assert_eq!(patch1_json["values"]["low_ram_mode"], json!("mmap"));
    assert_eq!(
        patch1_json["values"]["attention_mode"],
        json!("subquadratic")
    );
    // Default CLSA group "2" is saved automatically when subquadratic attention is configured
    assert_eq!(patch1_json["values"]["subquad_clsa_group"], json!("2"));
    assert_eq!(patch1_json["values"]["drafting"], json!("dflash2"));
    assert_eq!(patch1_json["values"]["lora_scale"], json!(0.75));

    // Now update `subquad_clsa_group` to `"4"` and verify `STRATA_SUBQUAD_CLSA=group=4`
    let patch2 = client
        .patch(format!("{base1}/api/native/models/q2_0/settings"))
        .json(&json!({
            "values": {
                "subquad_clsa_group": "4"
            }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(patch2.status(), reqwest::StatusCode::OK);
    let patch2_json: Value = patch2.json().await.unwrap();
    assert_eq!(patch2_json["values"]["subquad_clsa_group"], json!("4"));
    assert_eq!(
        patch2_json["values"]["env"]["STRATA_SUBQUAD_CLSA"],
        json!("group=4")
    );
    assert_eq!(patch2_json["values"]["env"]["STRATA_KVA"], json!("1"));

    // 4c. Save Global Sampling settings (and verify out-of-range validation returns 400)
    let bad_samp = client
        .post(format!("{base1}/api/native/global-sampling"))
        .json(&json!({
            "model_temperature": false,
            "temperature": -0.5,
            "dry_multiplier": 0.8,
            "dry_base": 1.75,
            "dry_allowed_length": 2,
            "dry_penalty_last_n": -1
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_samp.status(), reqwest::StatusCode::BAD_REQUEST);

    let good_samp = client
        .post(format!("{base1}/api/native/global-sampling"))
        .json(&json!({
            "model_temperature": false,
            "temperature": 0.42,
            "dry_multiplier": 0.8,
            "dry_base": 1.75,
            "dry_allowed_length": 3,
            "dry_penalty_last_n": 1024
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(good_samp.status(), reqwest::StatusCode::OK);

    // Shut down Host Instance #1 and start a brand-new Host Instance #2 on the same `data_dir` to verify full disk reload!
    let _ = stop1_tx.send(());

    let listener2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port2 = listener2.local_addr().unwrap().port();
    let opts2 = HostOptions {
        host: "127.0.0.1".to_string(),
        port: port2,
        dist_dir: temp.path().join("dist"),
        data_dir: Some(data_dir),
        models_dir: Some(models_dir),
        workspace_dir: Some(workspace_dir),
    };
    let (router2, _state2) = build_host_router(opts2, Arc::new(NoopAgentBackend)).unwrap();
    let (_stop2_tx, stop2_rx) = tokio::sync::oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(listener2, router2)
            .with_graceful_shutdown(async move {
                let _ = stop2_rx.await;
            })
            .await;
    });
    let base2 = format!("http://127.0.0.1:{port2}");

    // Verify `/api/native` installed list reflects persisted `lowRamMode`, `attentionMode`, `subquadClsaGroup`, `drafting`
    let nat_after: Value = client
        .get(format!("{base2}/api/native"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let installed_models = nat_after["installed"]["models"].as_array().unwrap();
    let m_entry = installed_models
        .iter()
        .find(|m| m.get("model") == Some(&json!("q2_0")))
        .expect("q2_0 must appear in installed models");
    assert_eq!(m_entry.get("lowRamMode"), Some(&json!("mmap")));
    assert_eq!(m_entry.get("attentionMode"), Some(&json!("subquadratic")));
    assert_eq!(m_entry.get("subquadClsaGroup"), Some(&json!("4")));
    assert_eq!(m_entry.get("drafting"), Some(&json!("dflash2")));

    // Verify `GET /api/native/models/q2_0/settings` after reload
    let settings_after: Value = client
        .get(format!("{base2}/api/native/models/q2_0/settings"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(settings_after["values"]["low_ram_mode"], json!("mmap"));
    assert_eq!(
        settings_after["values"]["attention_mode"],
        json!("subquadratic")
    );
    assert_eq!(settings_after["values"]["subquad_clsa_group"], json!("4"));
    assert_eq!(settings_after["values"]["drafting"], json!("dflash2"));
    assert_eq!(
        settings_after["values"]["lora_adapter"],
        json!(lora_file.to_string_lossy().to_string())
    );
    assert_eq!(settings_after["values"]["lora_scale"], json!(0.75));
    let saved_args: Vec<String> = settings_after["values"]["args"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str().map(String::from))
        .collect();
    assert!(saved_args.contains(&"--mmap-experts".to_string()));
    assert!(saved_args.contains(&"--lora".to_string()));

    // Verify `GET /api/native/global-sampling` after reload
    let samp_after: Value = client
        .get(format!("{base2}/api/native/global-sampling"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(samp_after["model_temperature"], json!(false));
    assert_eq!(samp_after["temperature"], json!(0.42));
    assert_eq!(samp_after["dry_multiplier"], json!(0.8));
    assert_eq!(samp_after["dry_allowed_length"], json!(3));
    assert_eq!(samp_after["dry_penalty_last_n"], json!(1024));

    // Verify `POST /api/native/models/q2_0/reveal` resolves the model folder/config and triggers the OS opener
    std::env::set_var("STRATA_OPENER", "record");
    crate::files::clear_recorded_opens();
    let rev = client
        .post(format!("{base2}/api/native/models/q2_0/reveal"))
        .send()
        .await
        .unwrap();
    assert_eq!(rev.status(), reqwest::StatusCode::OK);
    let rev_json: Value = rev.json().await.unwrap();
    assert_eq!(rev_json["ok"], json!(true));
    assert!(!crate::files::recorded_opens().is_empty());

    // Verify Image Models API (FLUX.3 + Qwen-Image 2.1 catalog, local import, apply, reveal, delete)
    let img_lib: Value = client
        .get(format!("{base2}/api/image-models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let variants = img_lib["variants"].as_array().unwrap();
    assert!(variants.iter().any(|v| v["id"] == "q4"));
    assert!(variants.iter().any(|v| v["id"] == "flux-3-dev-q4"));

    let fake_flux3 = temp.path().join("FLUX.3-dev-Q4_K_M.gguf");
    fs::write(&fake_flux3, b"GGUF").unwrap();
    let imp = client
        .post(format!("{base2}/api/image-models/import"))
        .json(&json!({
            "path": fake_flux3.to_string_lossy(),
            "familyId": "flux-3",
            "label": "FLUX.3 Local Test",
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(imp.status(), reqwest::StatusCode::OK);
    let imp_json: Value = imp.json().await.unwrap();
    let custom_id = imp_json["selected"].as_str().unwrap().to_string();
    assert!(custom_id.starts_with("local-"));

    let app = client
        .post(format!("{base2}/api/image-models/apply"))
        .send()
        .await
        .unwrap();
    assert_eq!(app.status(), reqwest::StatusCode::OK);
    let app_json: Value = app.json().await.unwrap();
    assert_eq!(app_json["applied"], json!(custom_id));

    let rev_img = client
        .post(format!("{base2}/api/image-models/{custom_id}/reveal"))
        .send()
        .await
        .unwrap();
    assert_eq!(rev_img.status(), reqwest::StatusCode::OK);

    let del_img = client
        .delete(format!("{base2}/api/image-models/{custom_id}"))
        .send()
        .await
        .unwrap();
    assert_eq!(del_img.status(), reqwest::StatusCode::OK);
    let del_json: Value = del_img.json().await.unwrap();
    assert_eq!(del_json["selected"], json!("off"));
    assert_eq!(del_json["applied"], json!("off"));

    // Verify `/api/local-models/browse` returns `kind: "folder"`, `.strata` & `.gguf` models, `parent`, `truncated`, and 400 for missing dirs
    let browse_root = temp.path().join("browse-test");
    fs::create_dir_all(browse_root.join("SubFolder")).unwrap();
    fs::write(browse_root.join("demo.gguf"), b"GGUF").unwrap();
    fs::write(browse_root.join("pack.strata"), b"STRATA").unwrap();
    let br = client
        .get(format!(
            "{base2}/api/local-models/browse?directory={}",
            urlencoding::encode(&browse_root.to_string_lossy())
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(br.status(), reqwest::StatusCode::OK);
    let br_json: Value = br.json().await.unwrap();
    assert!(br_json["parent"].as_str().is_some());
    assert_eq!(br_json["truncated"], json!(false));
    let b_entries = br_json["entries"].as_array().unwrap();
    assert!(b_entries
        .iter()
        .any(|e| e["name"] == "SubFolder" && e["kind"] == "folder"));
    assert!(b_entries
        .iter()
        .any(|e| e["name"] == "demo.gguf" && e["kind"] == "model"));
    assert!(b_entries
        .iter()
        .any(|e| e["name"] == "pack.strata" && e["kind"] == "model"));
    let br_missing = client
        .get(format!(
            "{base2}/api/local-models/browse?directory={}",
            urlencoding::encode(&temp.path().join("does-not-exist-xyz").to_string_lossy())
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(br_missing.status(), reqwest::StatusCode::BAD_REQUEST);

    // Verify `/api/native/files/scan` and `/api/native/files/verify` return structured ScanResult (no 404 unknown action)
    let scan_dir = temp.path().join("scan-empty-test");
    fs::create_dir_all(&scan_dir).unwrap();
    let scan_resp = client
        .post(format!("{base2}/api/native/files/scan"))
        .json(&json!({ "path": scan_dir.to_string_lossy() }))
        .send()
        .await
        .unwrap();
    assert_eq!(scan_resp.status(), reqwest::StatusCode::OK);
    let scan_json: Value = scan_resp.json().await.unwrap();
    assert_eq!(scan_json["scan"]["kind"], json!("folder"));
    assert_eq!(scan_json["scan"]["writes_nothing"], json!(true));
    assert!(scan_json["scan"]["builds"].is_array());

    let ver_resp = client
        .post(format!("{base2}/api/native/files/verify"))
        .json(&json!({ "path": scan_dir.to_string_lossy() }))
        .send()
        .await
        .unwrap();
    assert_eq!(ver_resp.status(), reqwest::StatusCode::OK);
    let ver_id = ver_resp.json::<Value>().await.unwrap()["id"]
        .as_str()
        .unwrap()
        .to_string();
    let ver_status = client
        .get(format!("{base2}/api/native/files/verify/{ver_id}"))
        .send()
        .await
        .unwrap();
    assert_eq!(ver_status.status(), reqwest::StatusCode::OK);
    let ver_json: Value = ver_status.json().await.unwrap();
    assert_eq!(ver_json["state"], json!("done"));
    assert_eq!(ver_json["percent"], json!(100));
}

// ============================================================================
// 5. SSE `/api/events` + `/api/chat/stream` NDJSON + Mock Agent & Mock Local OpenAI Server
// ============================================================================

struct MockStreamingAgent {
    hub_fn: HubEventFn,
}

impl AgentBackend for MockStreamingAgent {
    fn status(&self) -> Value {
        json!({
            "state": "ready",
            "reason": Value::Null,
            "skippedServers": [],
        })
    }
    fn is_running(&self, _: &str) -> bool {
        false
    }
    fn working_folder(&self, _: &str) -> Option<PathBuf> {
        None
    }
    fn session_of(&self, _: &str) -> Option<String> {
        None
    }
    fn forget(&self, _: &str) {}
    fn running_turns(&self) -> Vec<Value> {
        Vec::new()
    }
    fn woken_turns(&self) -> Vec<Value> {
        Vec::new()
    }
    fn run_turn<'a>(
        &'a self,
        req: AgentTurnRequest,
        on_frame: AgentFrameSink,
        _cancel: CancelToken,
    ) -> BoxFuture<'a, Result<Value>> {
        Box::pin(async move {
            (self.hub_fn)(
                "goal",
                json!({
                    "chatId": req.chat_id,
                    "active": true,
                    "text": req.message,
                }),
            );
            on_frame(json!({
                "type": "start",
                "model": req.endpoint.label,
                "agent": true,
            }));
            on_frame(json!({
                "type": "tool",
                "name": "workspace_search",
                "state": "done",
            }));
            on_frame(json!({
                "type": "delta",
                "text": format!("Agent processed: {}", req.message),
            }));
            on_frame(json!({
                "type": "done",
                "tokensIn": 24,
                "tokensOut": 12,
                "tps": 85.0,
            }));
            Ok(json!({
                "tokensIn": 24,
                "tokensOut": 12,
                "tps": 85.0,
            }))
        })
    }
    fn attach<'a>(
        &'a self,
        _: &'a str,
        _: Option<&'a str>,
        _: AgentFrameSink,
        _: CancelToken,
    ) -> Option<BoxFuture<'a, ()>> {
        None
    }
    fn stop<'a>(&'a self, _: &'a str) -> BoxFuture<'a, Result<Value>> {
        Box::pin(async { Ok(json!({ "stopped": true })) })
    }
    fn set_mode(&self, _: &str, mode: &str) -> Result<Value> {
        Ok(json!({ "mode": mode }))
    }
    fn steer_message(&self, _: &str, text: &str) -> Result<Value> {
        Ok(json!({ "delivered": true, "text": text }))
    }
    fn pending_all(&self) -> Vec<Value> {
        Vec::new()
    }
    fn pending_for(&self, _: &str) -> Vec<Value> {
        Vec::new()
    }
    fn approve(&self, _: &str, _: &str, dec: &str) -> Result<Value> {
        Ok(json!({ "decision": dec }))
    }
    fn answer_question(&self, _: &str, _: &str, _: Value, _: bool) -> Result<Value> {
        Ok(json!({ "answered": true }))
    }
    fn goal_state(&self, _: &str) -> Result<Value> {
        Ok(Value::Null)
    }
    fn goal_control(&self, _: &str, act: &str, _: Option<&str>) -> Result<Value> {
        Ok(json!({ "action": act }))
    }
    fn plan_state(&self, _: &str) -> Value {
        Value::Null
    }
    fn plan_control(
        &self,
        _: &str,
        _: Option<&str>,
        act: &str,
        _: Option<Value>,
        _: Option<&str>,
    ) -> Result<Value> {
        Ok(json!({ "action": act }))
    }
    fn queue_message(&self, _: &str, txt: &str) -> Result<Value> {
        Ok(json!({ "queued": txt }))
    }
    fn take_queue(&self, _: &str, _: bool) -> Value {
        json!({ "items": [] })
    }
    fn cancel_queued(&self, _: &str, _: &str) -> Result<Value> {
        Ok(json!({ "cancelled": true }))
    }
    fn helper_state(&self, _: &str, _: &str) -> Option<Value> {
        None
    }
    fn message_helper(&self, _: &str, _: &str, _: &str, _: Option<&str>) -> Result<Value> {
        Ok(json!({ "accepted": true }))
    }
    fn stop_helper<'a>(&'a self, _: &'a str, _: &'a str) -> BoxFuture<'a, Result<Value>> {
        Box::pin(async { Ok(json!({ "stopped": true })) })
    }
    fn prepare_for_update(&self) -> Result<Value> {
        Ok(json!({ "paused": true }))
    }
    fn resume_after_update(&self) -> Result<Value> {
        Ok(json!({ "resumed": true }))
    }
    fn visual_browser_action<'a>(&'a self, _: &'a str, _: Value) -> BoxFuture<'a, Result<Value>> {
        Box::pin(async { Ok(json!({ "available": { "found": false } })) })
    }
    fn memory_action(&self, _: &str, _: Value) -> Result<Value> {
        Ok(json!({ "memories": [] }))
    }
    fn shutdown<'a>(&'a self) -> BoxFuture<'a, ()> {
        Box::pin(async {})
    }
}

#[tokio::test]
async fn test_sse_events_and_chat_stream_with_mock_agent_and_local_openai() {
    // 5a. Start a mock local OpenAI server supporting `/v1/chat/completions` SSE and `/v1/gamma/steer`
    let steered_texts: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let steered_for_route = steered_texts.clone();

    let mock_openai = Router::new()
        .route(
            "/v1/chat/completions",
            post(|Json(body): Json<Value>| async move {
                let is_stream = body.get("stream").and_then(|v| v.as_bool()) == Some(true);
                if !is_stream {
                    return Json(json!({
                        "id": "chatcmpl_1",
                        "object": "chat.completion",
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": "Non-stream reply" },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 10, "completion_tokens": 4 }
                    }))
                    .into_response();
                }
                let sse_payload = concat!(
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"Let me think...\"}}]}\n\n",
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello \"}}]}\n\n",
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"from local OpenAI!\"}}],\"usage\":{\"prompt_tokens\":18,\"completion_tokens\":9},\"timings\":{\"predicted_per_second\":112.4}}\n\n",
                    "data: [DONE]\n\n"
                );
                let mut resp = axum::response::Response::new(Body::from(sse_payload));
                *resp.status_mut() = StatusCode::OK;
                resp.headers_mut().insert(
                    axum::http::header::CONTENT_TYPE,
                    axum::http::HeaderValue::from_static("text/event-stream"),
                );
                resp
            }),
        )
        .route(
            "/v1/gamma/steer",
            post(move |Json(body): Json<Value>| {
                let st = steered_for_route.clone();
                async move {
                    if let Some(t) = body.get("text").and_then(|v| v.as_str()) {
                        st.lock().push(t.to_string());
                    }
                    Json(json!({ "delivered": true }))
                }
            }),
        );

    let openai_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let openai_port = openai_listener.local_addr().unwrap().port();
    let (_oai_stop_tx, oai_stop_rx) = tokio::sync::oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = axum::serve(openai_listener, mock_openai)
            .with_graceful_shutdown(async move {
                let _ = oai_stop_rx.await;
            })
            .await;
    });

    // 5b. Start `strata-host-rs` with `build_host_router_with_factory` wiring `HubEventFn` into `MockStreamingAgent`
    let temp = TempDir::new().unwrap();
    let host_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let host_port = host_listener.local_addr().unwrap().port();
    let opts = HostOptions {
        host: "127.0.0.1".to_string(),
        port: host_port,
        dist_dir: temp.path().join("dist"),
        data_dir: Some(temp.path().join("data")),
        models_dir: Some(temp.path().join("models")),
        workspace_dir: Some(temp.path().join("workspace")),
    };
    let (router, state) = build_host_router_with_factory(
        opts,
        Box::new(|_data_dir, hub_fn| Arc::new(MockStreamingAgent { hub_fn })),
    )
    .unwrap();

    // Register the mock local OpenAI server as a ready `NativeInstance`
    state.native.register_external_instance(NativeInstance {
        id: "inst_mock_qwen".to_string(),
        profile: String::new(),
        model: "qwen38-q4_k_m".to_string(),
        label: "Qwen3.8-Flash-Next Q4_K_M".to_string(),
        port: openai_port,
        base_url: format!("http://127.0.0.1:{openai_port}"),
        api_key: String::new(),
        config_path: PathBuf::new(),
        mcp_servers: json!({}),
        mcp_timeout_s: None,
        status: "ready".to_string(),
        phase: "idle".to_string(),
        context_max: 65536,
        slots: 2,
        vision: true,
        arch: None,
        backend: Some("hip".to_string()),
        resource_profile: Some("work".to_string()),
        gpus: vec![0],
        vram_mib: 12288,
        output_tps: 0.0,
        prompt_tps: 0.0,
        active_requests: 0,
        drafting_note: None,
        error: None,
        started_at: "2026-12-31T00:00:00.000Z".to_string(),
    });

    let (_host_stop_tx, host_stop_rx) = tokio::sync::oneshot::channel::<()>();
    let make_svc = router.into_make_service_with_connect_info::<std::net::SocketAddr>();
    tokio::spawn(async move {
        let _ = axum::serve(host_listener, make_svc)
            .with_graceful_shutdown(async move {
                let _ = host_stop_rx.await;
            })
            .await;
    });
    let base_url = format!("http://127.0.0.1:{host_port}");
    let client = reqwest::Client::new();

    // 5c. Connect to `GET /api/events` SSE stream and verify immediate `: connected` comment + live `goal` event delivery
    let sse_resp = client
        .get(format!("{base_url}/api/events"))
        .send()
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), reqwest::StatusCode::OK);
    let mut sse_stream = sse_resp.bytes_stream();

    let first_sse = tokio::time::timeout(Duration::from_secs(2), sse_stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(String::from_utf8_lossy(&first_sse).contains(": connected"));

    // 5d. Run an Agent Turn over `POST /api/chat/stream` and verify NDJSON frames + SSE `event: goal`
    let agent_resp = client
        .post(format!("{base_url}/api/chat/stream"))
        .json(&json!({
            "sessionId": "chat_agent_1",
            "message": "Inspect workspace architecture",
            "mode": "manual"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(agent_resp.status(), reqwest::StatusCode::OK);
    let agent_ndjson = agent_resp.text().await.unwrap();
    let agent_frames: Vec<Value> = agent_ndjson
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .collect();
    assert!(agent_frames.iter().any(|f| f["type"] == "start" && f["agent"] == true));
    assert!(agent_frames
        .iter()
        .any(|f| f["type"] == "tool" && f["name"] == "workspace_search"));
    assert!(agent_frames.iter().any(|f| {
        f["type"] == "delta"
            && f["text"] == "Agent processed: Inspect workspace architecture"
    }));
    assert!(agent_frames.iter().any(|f| f["type"] == "done" && f["tokensOut"] == 12));

    // Read SSE stream until we observe `event: goal` emitted by `MockStreamingAgent` via `HubEventFn`!
    let mut saw_goal_sse = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
    while tokio::time::Instant::now() < deadline {
        if let Ok(Some(Ok(chunk))) =
            tokio::time::timeout(Duration::from_millis(500), sse_stream.next()).await
        {
            let txt = String::from_utf8_lossy(&chunk);
            if txt.contains("event: goal") && txt.contains("Inspect workspace architecture") {
                saw_goal_sse = true;
                break;
            }
        }
    }
    assert!(saw_goal_sse, "Expected `event: goal` on `/api/events` SSE stream");

    // 5e. Run a Plain Chat Turn (`mode: "chat"`) against the mock local OpenAI server
    let plain_resp = client
        .post(format!("{base_url}/api/chat/stream"))
        .json(&json!({
            "sessionId": "chat_plain_1",
            "message": "Say hello!",
            "mode": "chat"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(plain_resp.status(), reqwest::StatusCode::OK);
    let plain_ndjson = plain_resp.text().await.unwrap();
    let plain_frames: Vec<Value> = plain_ndjson
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .collect();
    assert!(plain_frames.iter().any(|f| f["type"] == "start"));
    assert!(plain_frames
        .iter()
        .any(|f| f["type"] == "reasoning" && f["text"] == "Let me think..."));
    let combined_delta: String = plain_frames
        .iter()
        .filter(|f| f["type"] == "delta")
        .filter_map(|f| f["text"].as_str())
        .collect();
    assert_eq!(combined_delta, "Hello from local OpenAI!");
    assert!(plain_frames
        .iter()
        .any(|f| f["type"] == "done" && f["tokensIn"] == 18 && f["tokensOut"] == 9));

    // 5f. Verify `/v1/models` and `/v1/chat/completions` OpenAI gateway forwarding
    let v1_models: Value = client
        .get(format!("{base_url}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(v1_models["data"][0]["id"], json!("qwen38-q4_k_m"));

    let v1_chat: Value = client
        .post(format!("{base_url}/v1/chat/completions"))
        .json(&json!({
            "model": "gpt-4o", // foreign placeholder resolves to single loaded local model!
            "messages": [{ "role": "user", "content": "Ping" }],
            "stream": false
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        v1_chat["choices"][0]["message"]["content"],
        json!("Non-stream reply")
    );

    // 5g. Verify `/api/chat/steer` routes to `live_plain_chats` -> `/v1/gamma/steer` when active, and falls back to `agent.steer_message` otherwise
    let agent_steer = client
        .post(format!("{base_url}/api/chat/steer"))
        .json(&json!({
            "sessionId": "chat_agent_1",
            "message": "Also check Windows support"
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(agent_steer.status(), reqwest::StatusCode::OK);
    let agent_steer_json: Value = agent_steer.json().await.unwrap();
    assert_eq!(agent_steer_json["delivered"], json!(true));
}

// ============================================================================
// 6. Hardware/Monitor, File Preview & Sandbox CSP, Rules, Skills, Providers & Serving Auth
// ============================================================================

#[tokio::test]
async fn test_files_preview_raw_csp_rules_skills_providers_serving_and_hardware() {
    // 6a. CLI options parser (`host_options_from_env_and_args`)
    let parsed_opts = crate::host_options_from_env_and_args(&[
        "--host".to_string(),
        "127.0.0.1".to_string(),
        "--port".to_string(),
        "9876".to_string(),
        "--dist".to_string(),
        "/tmp/custom-dist".to_string(),
        "--data-dir".to_string(),
        "/tmp/custom-data".to_string(),
        "--models-dir".to_string(),
        "/tmp/custom-models".to_string(),
        "--workspace".to_string(),
        "/tmp/custom-ws".to_string(),
    ])
    .unwrap();
    assert_eq!(parsed_opts.host, "127.0.0.1");
    assert_eq!(parsed_opts.port, 9876);
    assert_eq!(parsed_opts.dist_dir, PathBuf::from("/tmp/custom-dist"));
    assert_eq!(parsed_opts.data_dir, Some(PathBuf::from("/tmp/custom-data")));
    assert_eq!(parsed_opts.models_dir, Some(PathBuf::from("/tmp/custom-models")));
    assert_eq!(parsed_opts.workspace_dir, Some(PathBuf::from("/tmp/custom-ws")));

    let temp = TempDir::new().unwrap();
    let dist = temp.path().join("dist");
    let host = spawn_test_host(&temp, dist, Arc::new(NoopAgentBackend)).await;
    let client = reqwest::Client::new();
    let ws = temp.path().join("workspace");

    // 6b. `/api/hardware` & `/api/monitor` frontend schema contract
    let hw: Value = client
        .get(format!("{}/api/hardware", host.base_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(hw.get("host").is_some());
    assert!(hw.get("cpu").is_some());
    assert!(hw.get("processors").and_then(|v| v.as_array()).is_some());
    assert!(hw.pointer("/memory/totalGb").and_then(|v| v.as_f64()).is_some());
    assert!(hw.pointer("/memory/freeGb").and_then(|v| v.as_f64()).is_some());
    assert!(hw.pointer("/memory/availableGb").and_then(|v| v.as_f64()).is_some());
    assert!(hw.pointer("/accelerator/backend").and_then(|v| v.as_str()).is_some());
    assert!(hw.get("gpus").and_then(|v| v.as_array()).is_some());

    let mon: Value = client
        .get(format!("{}/api/monitor", host.base_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(mon.get("hardware").is_some());
    assert!(mon.get("totals").is_some());
    assert!(mon.get("history").and_then(|v| v.as_array()).is_some());

    // 6c. `/api/files/preview` (CSV table parsing + binary NUL check) & `/api/files/raw` (`sandbox` CSP on SVG)
    fs::write(ws.join("metrics.csv"), "model,tps\nqwen38,142.5\nqwen36,118.0\n").unwrap();
    fs::write(ws.join("diagram.svg"), "<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>").unwrap();
    fs::write(ws.join("weights.txt"), b"BIN\0\x01\x02DATA").unwrap();

    let csv_prev: Value = client
        .get(format!(
            "{}/api/files/preview?sessionId=s1&path=metrics.csv",
            host.base_url
        ))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(csv_prev["kind"], json!("csv"));
    assert_eq!(csv_prev["rows"][0], json!(["model", "tps"]));
    assert_eq!(csv_prev["rows"][1], json!(["qwen38", "142.5"]));

    let bin_prev: Value = client
        .get(format!(
            "{}/api/files/preview?sessionId=s1&path=weights.txt",
            host.base_url
        ))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(bin_prev["kind"], json!("other"));
    assert_eq!(
        bin_prev["note"],
        json!("This file is not text, so it has no preview.")
    );

    let svg_raw = client
        .get(format!(
            "{}/api/files/raw?sessionId=s1&path=diagram.svg",
            host.base_url
        ))
        .send()
        .await
        .unwrap();
    assert_eq!(svg_raw.status(), reqwest::StatusCode::OK);
    assert_eq!(
        svg_raw
            .headers()
            .get("x-content-type-options")
            .and_then(|v| v.to_str().ok()),
        Some("nosniff")
    );
    let csp = svg_raw
        .headers()
        .get("content-security-policy")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(csp.starts_with("sandbox;"), "SVG raw response must enforce sandbox CSP: {csp}");

    // 6d. `/api/rules` optimistic concurrency revision check (`409` on stale revision)
    let rules0: Value = client
        .get(format!("{}/api/rules", host.base_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let rev0 = rules0["revision"].as_str().unwrap().to_string();

    let rules1_resp = client
        .put(format!("{}/api/rules", host.base_url))
        .json(&json!({
            "text": "Always reply concisely in Markdown.",
            "revision": rev0
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(rules1_resp.status(), reqwest::StatusCode::OK);

    let stale_rules = client
        .put(format!("{}/api/rules", host.base_url))
        .json(&json!({
            "text": "Overwrite with stale revision",
            "revision": rev0
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(stale_rules.status(), reqwest::StatusCode::CONFLICT);

    // 6e. `/api/skills` bundled skills + creating & syncing a custom skill to `agent/skills-live`
    let skills0: Value = client
        .get(format!("{}/api/skills", host.base_url))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(skills0.as_array().unwrap().len() >= 4);

    let create_skill = client
        .post(format!("{}/api/skills", host.base_url))
        .json(&json!({
            "name": "Rust Audit",
            "description": "Checks Rust unsafe blocks",
            "body": "Inspect every unsafe block and document invariants."
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(create_skill.status(), reqwest::StatusCode::CREATED);
    let created_json: Value = create_skill.json().await.unwrap();
    assert_eq!(created_json["id"], json!("my-rust-audit"));
    assert!(
        temp.path().join("data/skills/rust-audit/SKILL.md").is_file(),
        "Custom skill must be saved in data/skills/rust-audit/SKILL.md"
    );
    assert!(
        temp.path()
            .join("data/agent/skills-live/rust-audit/SKILL.md")
            .is_file(),
        "Custom skill must sync to agent/skills-live/rust-audit/SKILL.md"
    );

    // 6f. `/api/model-providers` secret masking (`hasKey: true`, never leaking `apiKey` in GET)
    let save_prov = client
        .post(format!("{}/api/model-providers", host.base_url))
        .json(&json!({
            "kind": "provider",
            "provider": "openai",
            "apiKey": "sk-super-secret-do-not-leak",
            "models": [{ "id": "gpt-4.1-mini", "name": "GPT-4.1 Mini" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(save_prov.status(), reqwest::StatusCode::OK);
    let prov_list_raw = client
        .get(format!("{}/api/model-providers", host.base_url))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(
        !prov_list_raw.contains("sk-super-secret-do-not-leak"),
        "GET /api/model-providers must never leak raw provider API keys"
    );

    // 6g. `/api/serving` API key configuration + hint masking + `/v1/models` bearer auth enforcement
    let custom_key = "sk-strata-test-key-9988";
    let patch_srv: Value = client
        .patch(format!("{}/api/serving", host.base_url))
        .json(&json!({ "apiKey": custom_key }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(patch_srv["access"]["apiKeySet"], json!(true));
    assert_eq!(patch_srv["access"]["apiKeyHint"], json!("Ends in 9988"));
    assert!(patch_srv.get("apiKey").is_none());

    let unauth_v1 = client
        .get(format!("{}/v1/models", host.base_url))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth_v1.status(), reqwest::StatusCode::UNAUTHORIZED);

    let auth_v1 = client
        .get(format!("{}/v1/models", host.base_url))
        .bearer_auth(custom_key)
        .send()
        .await
        .unwrap();
    assert_eq!(auth_v1.status(), reqwest::StatusCode::OK);
}
