//! Shared trait and request/response structures decoupling `strata-host-rs` (App Host HTTP/SSE server)
//! from `strata-agent-rs` (native Rust agent harness, RAM-RAG SQLite FTS5 store, CDP visual browser,
//! cognitive memory, and workspace index).

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::Notify;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;
pub type HubEventFn = Arc<dyn Fn(&str, Value) + Send + Sync + 'static>;
pub type AgentFrameSink = Arc<dyn Fn(Value) + Send + Sync + 'static>;

/// Cooperative cancellation token shared across async agent turns, HTTP streams, and tool processes.
#[derive(Clone, Default)]
pub struct CancelToken {
    cancelled: Arc<AtomicBool>,
    notify: Arc<Notify>,
}

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        if !self.cancelled.swap(true, Ordering::SeqCst) {
            self.notify.notify_waiters();
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    pub async fn cancelled(&self) {
        if self.is_cancelled() {
            return;
        }
        let notified = self.notify.notified();
        if self.is_cancelled() {
            return;
        }
        notified.await;
    }
}

/// Resolved LLM target (either a local `strata-serve-rs` instance or a configured remote provider).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentEndpoint {
    pub instance_id: Option<String>,
    pub base_url: String,
    pub api_key: String,
    pub model_id: String,
    pub label: String,
    pub arch: Option<String>,
    pub protocol: String,
    pub context_max: usize,
    pub slots: usize,
    pub vision: bool,
    pub remote_model: bool,
    pub reasoning_effort: Option<String>,
    pub reasoning_budget_tokens: Option<usize>,
    pub extra_sampling: Value,
    pub mcp_servers: Value,
    pub mcp_timeout_s: Option<u64>,
}

/// Parameters for a single agent turn or slash command (`/goal`, `/plan`, `/research`, `/compact`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentTurnRequest {
    pub chat_id: String,
    pub request_id: Option<String>,
    pub message: String,
    pub history: Vec<Value>,
    pub images: Vec<Value>,
    pub attached_files: Vec<String>,
    pub workspace_path: PathBuf,
    pub skills_dir: Option<PathBuf>,
    pub applied_skills: Vec<String>,
    pub system_prompt_extra: Option<String>,
    pub mode: String,
    pub light_tools: bool,
    pub plan_id: Option<String>,
    pub goal_action: Option<String>,
    pub client_time_zone: Option<String>,
    pub endpoint: AgentEndpoint,
    pub tools_settings: Value,
    pub compaction_settings: Value,
    pub helper_limit_ms: u64,
}

/// Trait implemented by `strata-agent-rs` and consumed by `strata-host-rs`.
pub trait AgentBackend: Send + Sync + 'static {
    fn status(&self) -> Value;
    fn is_running(&self, chat_id: &str) -> bool;
    fn working_folder(&self, chat_id: &str) -> Option<PathBuf>;
    fn session_of(&self, chat_id: &str) -> Option<String>;
    fn forget(&self, chat_id: &str);
    fn running_turns(&self) -> Vec<Value>;
    fn woken_turns(&self) -> Vec<Value>;

    fn run_turn<'a>(
        &'a self,
        req: AgentTurnRequest,
        on_frame: AgentFrameSink,
        cancel: CancelToken,
    ) -> BoxFuture<'a, Result<Value>>;

    fn attach<'a>(
        &'a self,
        chat_id: &'a str,
        request_id: Option<&'a str>,
        on_frame: AgentFrameSink,
        cancel: CancelToken,
    ) -> Option<BoxFuture<'a, ()>>;

    fn stop<'a>(&'a self, chat_id: &'a str) -> BoxFuture<'a, Result<Value>>;
    fn set_mode(&self, chat_id: &str, mode: &str) -> Result<Value>;
    fn steer_message(&self, chat_id: &str, text: &str) -> Result<Value>;
    /// If an active turn is currently streaming from a local Polystrata `/v1/chat/completions`
    /// endpoint with a registered `gamma_live_id`, returns `(base_url, api_key, gamma_live_id)`
    /// so `/api/chat/steer` can interrupt and steer mid-generation via `POST /v1/gamma/steer`.
    fn live_steer_target(&self, _chat_id: &str) -> Option<(String, String, String)> {
        None
    }

    fn pending_all(&self) -> Vec<Value>;
    fn pending_for(&self, chat_id: &str) -> Vec<Value>;
    fn approve(&self, chat_id: &str, call_id: &str, decision: &str) -> Result<Value>;
    fn answer_question(
        &self,
        chat_id: &str,
        call_id: &str,
        answers: Value,
        skip: bool,
    ) -> Result<Value>;

    fn goal_state(&self, chat_id: &str) -> Result<Value>;
    fn goal_control(&self, chat_id: &str, action: &str, text: Option<&str>) -> Result<Value>;

    fn plan_state(&self, chat_id: &str) -> Value;
    fn plan_control(
        &self,
        chat_id: &str,
        plan_id: Option<&str>,
        action: &str,
        steps: Option<Value>,
        title: Option<&str>,
    ) -> Result<Value>;

    fn queue_message(&self, chat_id: &str, text: &str) -> Result<Value>;
    fn take_queue(&self, chat_id: &str, release: bool) -> Value;
    fn cancel_queued(&self, chat_id: &str, id: &str) -> Result<Value>;

    fn helper_state(&self, chat_id: &str, helper_id: &str) -> Option<Value>;
    fn message_helper(
        &self,
        chat_id: &str,
        helper_id: &str,
        text: &str,
        delivery: Option<&str>,
    ) -> Result<Value>;
    fn stop_helper<'a>(
        &'a self,
        chat_id: &'a str,
        helper_id: &'a str,
    ) -> BoxFuture<'a, Result<Value>>;

    fn prepare_for_update(&self) -> Result<Value>;
    fn resume_after_update(&self) -> Result<Value>;

    fn visual_browser_action<'a>(
        &'a self,
        action: &'a str,
        payload: Value,
    ) -> BoxFuture<'a, Result<Value>>;

    fn memory_action(&self, action: &str, payload: Value) -> Result<Value>;

    fn shutdown<'a>(&'a self) -> BoxFuture<'a, ()>;
}

/// Minimal fallback `AgentBackend` for standalone host unit tests when `strata-agent-rs` is not injected.
#[derive(Default)]
pub struct NoopAgentBackend;

impl AgentBackend for NoopAgentBackend {
    fn status(&self) -> Value {
        json!({
            "state": "unavailable",
            "reason": "Agent harness is disabled in this test fixture.",
            "skippedServers": [],
        })
    }

    fn is_running(&self, _chat_id: &str) -> bool {
        false
    }

    fn working_folder(&self, _chat_id: &str) -> Option<PathBuf> {
        None
    }

    fn session_of(&self, _chat_id: &str) -> Option<String> {
        None
    }

    fn forget(&self, _chat_id: &str) {}

    fn running_turns(&self) -> Vec<Value> {
        Vec::new()
    }

    fn woken_turns(&self) -> Vec<Value> {
        Vec::new()
    }

    fn run_turn<'a>(
        &'a self,
        _req: AgentTurnRequest,
        _on_frame: AgentFrameSink,
        _cancel: CancelToken,
    ) -> BoxFuture<'a, Result<Value>> {
        Box::pin(async { bail!("Agent backend unavailable") })
    }

    fn attach<'a>(
        &'a self,
        _chat_id: &'a str,
        _request_id: Option<&'a str>,
        _on_frame: AgentFrameSink,
        _cancel: CancelToken,
    ) -> Option<BoxFuture<'a, ()>> {
        None
    }

    fn stop<'a>(&'a self, _chat_id: &'a str) -> BoxFuture<'a, Result<Value>> {
        Box::pin(async { Ok(json!({ "stopped": false })) })
    }

    fn set_mode(&self, _chat_id: &str, mode: &str) -> Result<Value> {
        Ok(json!({ "mode": mode }))
    }

    fn steer_message(&self, _chat_id: &str, _text: &str) -> Result<Value> {
        bail!("steer-idle")
    }

    fn pending_all(&self) -> Vec<Value> {
        Vec::new()
    }

    fn pending_for(&self, _chat_id: &str) -> Vec<Value> {
        Vec::new()
    }

    fn approve(&self, _chat_id: &str, _call_id: &str, _decision: &str) -> Result<Value> {
        bail!("approval-gone")
    }

    fn answer_question(
        &self,
        _chat_id: &str,
        _call_id: &str,
        _answers: Value,
        _skip: bool,
    ) -> Result<Value> {
        bail!("question-gone")
    }

    fn goal_state(&self, _chat_id: &str) -> Result<Value> {
        Ok(Value::Null)
    }

    fn goal_control(&self, _chat_id: &str, _action: &str, _text: Option<&str>) -> Result<Value> {
        Ok(json!({ "goal": null }))
    }

    fn plan_state(&self, _chat_id: &str) -> Value {
        Value::Null
    }

    fn plan_control(
        &self,
        _chat_id: &str,
        _plan_id: Option<&str>,
        _action: &str,
        _steps: Option<Value>,
        _title: Option<&str>,
    ) -> Result<Value> {
        bail!("plan-gone")
    }

    fn queue_message(&self, _chat_id: &str, _text: &str) -> Result<Value> {
        bail!("queue-idle")
    }

    fn take_queue(&self, _chat_id: &str, _release: bool) -> Value {
        json!({ "items": [] })
    }

    fn cancel_queued(&self, _chat_id: &str, _id: &str) -> Result<Value> {
        bail!("queue-gone")
    }

    fn helper_state(&self, _chat_id: &str, _helper_id: &str) -> Option<Value> {
        None
    }

    fn message_helper(
        &self,
        _chat_id: &str,
        _helper_id: &str,
        _text: &str,
        _delivery: Option<&str>,
    ) -> Result<Value> {
        bail!("helper-idle")
    }

    fn stop_helper<'a>(
        &'a self,
        _chat_id: &'a str,
        _helper_id: &'a str,
    ) -> BoxFuture<'a, Result<Value>> {
        Box::pin(async { bail!("helper-gone") })
    }

    fn prepare_for_update(&self) -> Result<Value> {
        Ok(json!({ "paused": true }))
    }

    fn resume_after_update(&self) -> Result<Value> {
        Ok(json!({ "paused": false }))
    }

    fn visual_browser_action<'a>(
        &'a self,
        action: &'a str,
        _payload: Value,
    ) -> BoxFuture<'a, Result<Value>> {
        Box::pin(async move {
            match action {
                "available" => Ok(json!({ "found": false })),
                "state" => Ok(json!({ "state": null, "available": { "found": false } })),
                "close" => Ok(json!({ "closed": true })),
                _ => bail!("Visual browser unavailable"),
            }
        })
    }

    fn memory_action(&self, action: &str, _payload: Value) -> Result<Value> {
        match action {
            "list" | "recall" => Ok(json!({ "memories": [] })),
            "first-turn" => Ok(json!({ "block": null, "memories": [] })),
            "workspace-search" => Ok(json!({ "stats": { "indexedFiles": 0 }, "results": [] })),
            _ => Ok(json!({ "ok": true })),
        }
    }

    fn shutdown<'a>(&'a self) -> BoxFuture<'a, ()> {
        Box::pin(async {})
    }
}
