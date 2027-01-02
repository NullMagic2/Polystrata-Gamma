//! Streaming Multi-Turn Agent Loop, Approvals, Slash Commands, Subagents & Guards (`engine.rs`).
//!
//! Implements `strata_core::agent_api::AgentBackend` on `NativeAgentEngine`, replacing
//! `@deepseek-ai/dsh` and `app/host/server/agent/agent-bridge.mjs`, `llm-shape.mjs`,
//! `plan.mjs`, `tool-fix.mjs`, `turn-guard.mjs`, and `children.mjs`:
//! - Streams against `openai-chat` (`/chat/completions`), `anthropic` (`/messages`), and
//!   `openai-responses` (`/responses`) via `reqwest`, always sending `x-strata-session-id: <chat_id>`
//!   so local engines bind each conversation to its dedicated persistent KV/SSM cache slot.
//! - Projects prompts through per-conversation `RamRagManager` (`[RAM-RAG Archive Checkpoint ...]`)
//!   and monotonic `project_tools` (never advertising `workflow`), plus Turn-1 `MemoryManager`
//!   recall and post-turn consolidation.
//! - Emits exact UI NDJSON frames (`start`, `status`, `reasoning`, `delta`, `agent-tool`,
//!   `approval-request`, `user-question`, `agent-question`, `agent-question-end`, `deliverable`,
//!   `plan`, `goal`, `agent`, `notice`, `done`, `error`) and buffers frames in a live ring buffer
//!   so `attach()` replays seamlessly across page reloads.
//! - Enforces `manual` (`approve()`), `plan` (read-only), and `bypass` modes, `ask_user`
//!   (`answer_question()`), live `steer_message()`, message `queue`, `/compact`, `/plan`,
//!   `/goal`, `/research`, malformed tool-call recovery (`MAX_TOOL_FIXES = 2`), and repetition guards.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use parking_lot::Mutex;
use regex::Regex;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use strata_core::agent_api::{
    AgentBackend, AgentEndpoint, AgentFrameSink, AgentTurnRequest, BoxFuture, CancelToken,
    HubEventFn,
};
use tokio::sync::{oneshot, Notify, Semaphore};
use uuid::Uuid;

use crate::mcp_client::{
    custom_tool_schemas, parse_mcp_and_custom_configs, run_custom_command_tool, DiscoveredMcpTool,
    McpClient, ResolvedCustomAndMcp, SkippedMcpServer,
};
use crate::memory::MemoryManager;
use crate::ram_rag::{
    estimate_message, estimate_tools, prepare_summarization_digest, resolve_active_budget,
    strip_stale_reasoning, RamRagManager, SummarizationDigest, DEFAULT_MAX_ACTIVE_TOKENS,
    RECALL_TOOL_NAME,
};
use crate::tools::{
    build_native_tool_schemas, coerce_tool_arguments, evaluate_mode_gate, exec_current_time_tool,
    exec_edit_tool, exec_glob_tool, exec_grep_tool, exec_read_image_tool, exec_read_tool,
    exec_shell_tool, exec_skill_tool, exec_write_tool, extract_blocked_folders,
    format_user_question_answers, is_no_card_tool, parse_user_questions, present_tool_card,
    resolve_workspace_path, tool_verb, with_plain_error, DeliverableTracker, FolderClaims,
    GateDecision,
};
use crate::visual_browser::VisualBrowserManager;
use crate::web::WebClient;

const MAX_TOOL_FIXES: usize = 2;
const MAX_STEPS_NORMAL: usize = 200;
const MAX_STEPS_GOAL: usize = 500;
const MAX_RING_FRAMES: usize = 2_048;
const MAX_RECENT_TURNS: usize = 16;

const END_NOTE: &str = "The model wrote tool calls that PolyStrata could not run, twice in a row, so PolyStrata stopped this turn. Nothing was run. Send your message again, or choose another model.";

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn clip_str(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        let head: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{head}…")
    }
}

// ---------------------------------------------------------------------------
// Parsed Tool Call & LLM Step Output
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ParsedToolCall {
    id: String,
    name: String,
    raw_arguments: String,
    args: Value,
    json_valid: bool,
}

#[derive(Debug, Clone)]
struct RejectedCall {
    name: String,
    closest: Option<String>,
}

#[derive(Debug, Default)]
struct LlmStepOutput {
    reasoning: String,
    content: String,
    tool_calls: Vec<ParsedToolCall>,
    finish_reason: String,
    tokens_in: u64,
    tokens_out: u64,
    cached_tokens: u64,
    predicted_n: u64,
    predicted_ms: f64,
    prompt_ms: f64,
    stream_decode_ms: f64,
    stream_tokens_est: u64,
    has_reported_usage: bool,
    reported_tps: Option<f64>,
    reported_prompt_tps: Option<f64>,
    ttft_ms: Option<u64>,
    rejected_calls: Vec<RejectedCall>,
    unread_tool_markup: bool,
}

#[derive(Debug, Clone, Copy, Default)]
struct StepStatsCarry {
    prior_tokens_out: u64,
    prior_decode_tokens: u64,
    prior_decode_ms: f64,
}

// ---------------------------------------------------------------------------
// Live Frame Ring Buffer, Approvals, Questions, Helpers & Session State
// ---------------------------------------------------------------------------

struct TurnFrameRing {
    frames: Vec<Value>,
    subscribers: Vec<(u64, AgentFrameSink)>,
    next_sub_id: u64,
}

impl TurnFrameRing {
    fn new() -> Self {
        Self {
            frames: Vec::with_capacity(128),
            subscribers: Vec::new(),
            next_sub_id: 1,
        }
    }

    fn subscribe(&mut self, sink: AgentFrameSink) -> (u64, Vec<Value>) {
        let id = self.next_sub_id;
        self.next_sub_id += 1;
        let replay = self.frames.clone();
        self.subscribers.push((id, sink));
        (id, replay)
    }

    fn unsubscribe(&mut self, id: u64) {
        self.subscribers.retain(|(sid, _)| *sid != id);
    }

    fn push_and_collect_sinks(&mut self, frame: Value) -> Vec<AgentFrameSink> {
        if self.frames.len() >= MAX_RING_FRAMES {
            // Preserve frame 0 (`start`) while dropping oldest intermediate delta frames
            if self.frames.len() > 2 {
                self.frames.remove(1);
            }
        }
        self.frames.push(frame);
        self.subscribers.iter().map(|(_, s)| s.clone()).collect()
    }
}

struct PendingApprovalEntry {
    call_id: String,
    chat_id: String,
    request_id: String,
    tool: String,
    args: Value,
    reason: String,
    ask: Value,
    created_at: u64,
    tx: Option<oneshot::Sender<bool>>,
}

impl PendingApprovalEntry {
    fn to_public(&self) -> Value {
        json!({
            "kind": "approval",
            "chatId": self.chat_id,
            "callId": self.call_id,
            "requestId": self.request_id,
            "tool": self.tool,
            "args": self.args,
            "reason": self.reason,
            "ask": self.ask,
            "createdAt": self.created_at,
        })
    }
}

struct PendingQuestionEntry {
    call_id: String,
    chat_id: String,
    request_id: String,
    questions: Vec<Value>,
    created_at: u64,
    tx: Option<oneshot::Sender<String>>,
}

impl PendingQuestionEntry {
    fn to_public(&self) -> Value {
        json!({
            "kind": "question",
            "chatId": self.chat_id,
            "callId": self.call_id,
            "requestId": self.request_id,
            "questions": self.questions,
            "createdAt": self.created_at,
        })
    }
}

struct ActiveTurnHandle {
    chat_id: String,
    session_id: String,
    request_id: String,
    mode: Mutex<String>,
    turn_cancel: CancelToken,
    stopping: AtomicBool,
    wake: AtomicBool,
    done: AtomicBool,
    done_notify: Notify,
    ring: Mutex<TurnFrameRing>,
    approvals: Mutex<HashMap<String, PendingApprovalEntry>>,
    questions: Mutex<HashMap<String, PendingQuestionEntry>>,
    steer_inbox: Mutex<Vec<String>>,
    /// Active local Polystrata `/v1/chat/completions` live stream `(base_url, api_key, gamma_live_id)`
    /// while an LLM generation is in flight so `/api/chat/steer` can interrupt mid-stream.
    active_live_steer: Mutex<Option<(String, String, String)>>,
    status_seq: AtomicU64,
    started_at: Instant,
}

struct LiveSteerTargetGuard<'a> {
    turn: &'a ActiveTurnHandle,
}

impl<'a> Drop for LiveSteerTargetGuard<'a> {
    fn drop(&mut self) {
        *self.turn.active_live_steer.lock() = None;
    }
}

impl ActiveTurnHandle {
    fn emit(&self, frame: Value) {
        let sinks = self.ring.lock().push_and_collect_sinks(frame.clone());
        for sink in sinks {
            sink(frame.clone());
        }
    }

    fn emit_status(&self, phase: &str, code: &str, text: &str) {
        let seq = self.status_seq.fetch_add(1, Ordering::Relaxed) + 1;
        self.emit(json!({
            "type": "status",
            "seq": seq,
            "phase": phase,
            "code": code,
            "text": text,
            "elapsedMs": self.started_at.elapsed().as_millis() as u64,
        }));
    }

    fn pending_values(&self) -> Vec<Value> {
        let mut out: Vec<Value> = self
            .approvals
            .lock()
            .values()
            .map(PendingApprovalEntry::to_public)
            .collect();
        out.extend(
            self.questions
                .lock()
                .values()
                .map(PendingQuestionEntry::to_public),
        );
        out
    }
}

#[derive(Clone)]
struct RecentTurnSnapshot {
    chat_id: String,
    request_id: String,
    frames: Vec<Value>,
}

struct HelperHandle {
    id: String,
    chat_id: String,
    name: String,
    description: String,
    status: String,
    started_at: u64,
    work_started_at: Option<u64>,
    finished_at: Option<u64>,
    updated_at: u64,
    tokens: u64,
    compactions: usize,
    summary: Option<String>,
    steps: Vec<Value>,
    replies: Vec<Value>,
    inbox: Vec<String>,
    cancel: CancelToken,
    done_notify: Arc<Notify>,
}

impl HelperHandle {
    fn is_busy(&self) -> bool {
        matches!(self.status.as_str(), "working" | "queued")
    }

    fn legacy_state(&self) -> &'static str {
        match self.status.as_str() {
            "working" | "queued" => "running",
            "completed" => "done",
            "cancelled" => "stopped",
            _ => "error",
        }
    }

    fn duration_ms(&self) -> u64 {
        let end = self.finished_at.unwrap_or_else(now_ms);
        let start = self.work_started_at.unwrap_or(self.started_at);
        end.saturating_sub(start)
    }

    fn push_step(&mut self, step: Value) {
        if self.steps.len() >= 20 {
            self.steps.remove(0);
        }
        self.steps.push(step);
        self.updated_at = now_ms();
    }

    fn mark_finished(&mut self, status: &str, summary: Option<String>) {
        let ts = now_ms();
        self.status = status.to_string();
        self.finished_at = Some(ts);
        self.updated_at = ts;
        if let Some(ref s) = summary {
            self.description = s.clone();
        }
        self.summary = summary;
    }

    fn to_public(&self) -> Value {
        json!({
            "id": self.id,
            "chatId": self.chat_id,
            "name": self.name,
            "description": self.description,
            "status": self.status,
            "state": self.legacy_state(),
            "durationMs": self.duration_ms(),
            "tokens": self.tokens,
            "compactions": self.compactions,
            "startedAt": self.started_at,
            "finishedAt": self.finished_at,
            "updatedAt": self.updated_at,
            "summary": self.summary,
            "steps": self.steps,
            "replies": self.replies,
        })
    }
}

#[derive(Clone)]
struct ChatSessionState {
    session_id: String,
    workspace_path: PathBuf,
    mode: String,
    web_approved: bool,
    todos: Vec<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct QueuedMessageItem {
    id: String,
    text: String,
    #[serde(rename = "createdAt")]
    created_at: u64,
}

// ---------------------------------------------------------------------------
// NativeAgentEngine & Shared Inner State
// ---------------------------------------------------------------------------

pub struct EngineInner {
    data_dir: PathBuf,
    on_hub_event: HubEventFn,
    http: Client,
    ram_rag: RamRagManager,
    memory: MemoryManager,
    web: Arc<WebClient>,
    mcp: McpClient,
    browser: VisualBrowserManager,
    folder_claims: FolderClaims,
    sessions: Mutex<HashMap<String, ChatSessionState>>,
    active_turns: Mutex<HashMap<String, Arc<ActiveTurnHandle>>>,
    recent_turns: Mutex<VecDeque<RecentTurnSnapshot>>,
    helpers: Mutex<HashMap<String, HashMap<String, HelperHandle>>>,
    plans: Mutex<HashMap<String, Value>>,
    goals: Mutex<HashMap<String, Value>>,
    queues: Mutex<HashMap<String, Vec<QueuedMessageItem>>>,
    woken: Mutex<Vec<Value>>,
    skipped_servers: Mutex<Vec<SkippedMcpServer>>,
    paused_for_update: AtomicBool,
}

pub struct NativeAgentEngine {
    inner: Arc<EngineInner>,
}

impl NativeAgentEngine {
    pub fn new(data_dir: PathBuf, on_hub_event: HubEventFn) -> Self {
        let _ = fs::create_dir_all(data_dir.join("agent"));
        let http = Client::builder()
            .connect_timeout(Duration::from_secs(30))
            .tcp_keepalive(Duration::from_secs(30))
            .build()
            .unwrap_or_else(|_| Client::new());

        let web = Arc::new(WebClient::new());
        let browser = VisualBrowserManager::new(&data_dir, on_hub_event.clone(), web.clone());
        let ram_rag = RamRagManager::new(&data_dir);
        let memory = MemoryManager::new(&data_dir);
        let mcp = McpClient::new();

        let plans = load_json_map(&data_dir.join("agent").join("plans.json"));
        let goals = load_json_map(&data_dir.join("agent").join("goals.json"));

        Self {
            inner: Arc::new(EngineInner {
                data_dir,
                on_hub_event,
                http,
                ram_rag,
                memory,
                web,
                mcp,
                browser,
                folder_claims: FolderClaims::new(),
                sessions: Mutex::new(HashMap::new()),
                active_turns: Mutex::new(HashMap::new()),
                recent_turns: Mutex::new(VecDeque::new()),
                helpers: Mutex::new(HashMap::new()),
                plans: Mutex::new(plans),
                goals: Mutex::new(goals),
                queues: Mutex::new(HashMap::new()),
                woken: Mutex::new(Vec::new()),
                skipped_servers: Mutex::new(Vec::new()),
                paused_for_update: AtomicBool::new(false),
            }),
        }
    }
}

fn load_json_map(path: &Path) -> HashMap<String, Value> {
    fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str::<HashMap<String, Value>>(&s).ok())
        .unwrap_or_default()
}

fn save_json_map(path: &Path, map: &HashMap<String, Value>) {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(serialized) = serde_json::to_string_pretty(map) {
        let tmp = path.with_extension("json.tmp");
        if fs::write(&tmp, serialized).is_ok() {
            let _ = fs::rename(&tmp, path);
        }
    }
}

impl EngineInner {
    fn persist_plans(&self) {
        let map = self.plans.lock().clone();
        save_json_map(&self.data_dir.join("agent").join("plans.json"), &map);
    }

    fn persist_goals(&self) {
        let map = self.goals.lock().clone();
        save_json_map(&self.data_dir.join("agent").join("goals.json"), &map);
    }

    fn ensure_session(&self, chat_id: &str, workspace_path: &Path, mode: &str) -> ChatSessionState {
        let mut sessions = self.sessions.lock();
        let entry = sessions
            .entry(chat_id.to_string())
            .or_insert_with(|| ChatSessionState {
                session_id: format!("sess-{}", &Uuid::new_v4().simple().to_string()[..12]),
                workspace_path: workspace_path.to_path_buf(),
                mode: normalize_mode(mode),
                web_approved: false,
                todos: Vec::new(),
            });
        if !workspace_path.as_os_str().is_empty() {
            entry.workspace_path = workspace_path.to_path_buf();
        }
        if !mode.trim().is_empty() {
            entry.mode = normalize_mode(mode);
        }
        entry.clone()
    }
}

fn normalize_mode(mode: &str) -> String {
    match mode.trim().to_ascii_lowercase().as_str() {
        "plan" => "plan".to_string(),
        "bypass" | "auto" => "bypass".to_string(),
        _ => "manual".to_string(),
    }
}

// ---------------------------------------------------------------------------
// AgentBackend Implementation on NativeAgentEngine
// ---------------------------------------------------------------------------

impl AgentBackend for NativeAgentEngine {
    fn status(&self) -> Value {
        let active_count = self.inner.active_turns.lock().len();
        let paused = self.inner.paused_for_update.load(Ordering::Relaxed);
        let skipped = self.inner.skipped_servers.lock().clone();
        json!({
            "state": if paused { "paused" } else { "ready" },
            "engine": "strata-agent-rs",
            "native": true,
            "paused": paused,
            "activeTurns": active_count,
            "pendingApprovals": self.pending_all().len(),
            "skippedServers": skipped,
        })
    }

    fn is_running(&self, chat_id: &str) -> bool {
        self.inner.active_turns.lock().contains_key(chat_id)
    }

    fn working_folder(&self, chat_id: &str) -> Option<PathBuf> {
        self.inner
            .sessions
            .lock()
            .get(chat_id)
            .map(|s| s.workspace_path.clone())
    }

    fn session_of(&self, chat_id: &str) -> Option<String> {
        self.inner
            .sessions
            .lock()
            .get(chat_id)
            .map(|s| s.session_id.clone())
    }

    fn forget(&self, chat_id: &str) {
        if let Some(turn) = self.inner.active_turns.lock().remove(chat_id) {
            turn.stopping.store(true, Ordering::SeqCst);
            turn.turn_cancel.cancel();
        }
        if let Some(chat_helpers) = self.inner.helpers.lock().remove(chat_id) {
            for (_, h) in chat_helpers {
                h.cancel.cancel();
            }
        }
        self.inner.sessions.lock().remove(chat_id);
        self.inner.queues.lock().remove(chat_id);
        self.inner
            .recent_turns
            .lock()
            .retain(|r| r.chat_id != chat_id);
        if self.inner.plans.lock().remove(chat_id).is_some() {
            self.inner.persist_plans();
        }
        if self.inner.goals.lock().remove(chat_id).is_some() {
            self.inner.persist_goals();
        }
        // Cleanly delete per-conversation RAM-RAG SQLite database (`.sqlite`, `-wal`, `-shm`)
        self.inner.ram_rag.forget(chat_id);
    }

    fn running_turns(&self) -> Vec<Value> {
        let turns: Vec<Arc<ActiveTurnHandle>> =
            self.inner.active_turns.lock().values().cloned().collect();
        turns
            .into_iter()
            .map(|t| {
                json!({
                    "chatId": t.chat_id,
                    "sessionId": t.session_id,
                    "requestId": t.request_id,
                    "mode": t.mode.lock().clone(),
                    "stopping": t.stopping.load(Ordering::Relaxed),
                    "wake": t.wake.load(Ordering::Relaxed),
                    "pending": t.pending_values(),
                })
            })
            .collect()
    }

    fn woken_turns(&self) -> Vec<Value> {
        self.inner.woken.lock().clone()
    }

    fn run_turn<'a>(
        &'a self,
        req: AgentTurnRequest,
        on_frame: AgentFrameSink,
        cancel: CancelToken,
    ) -> BoxFuture<'a, Result<Value>> {
        let inner = self.inner.clone();
        Box::pin(async move {
            if inner.paused_for_update.load(Ordering::Relaxed) {
                bail!("Agent runtime is paused for an application update.");
            }
            if req.chat_id.trim().is_empty() {
                bail!("chat_id is required.");
            }

            // Ensure at most one active turn per `chat_id`: if a previous turn is still stopping, wait briefly
            if let Some(prev) = inner.active_turns.lock().get(&req.chat_id).cloned() {
                if !prev.done.load(Ordering::SeqCst) {
                    bail!("turn-busy: A turn is already running for chat '{}'.", req.chat_id);
                }
            }

            let sess = inner.ensure_session(&req.chat_id, &req.workspace_path, &req.mode);
            let request_id = req
                .request_id
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| format!("req-{}", &Uuid::new_v4().simple().to_string()[..12]));

            let turn = Arc::new(ActiveTurnHandle {
                chat_id: req.chat_id.clone(),
                session_id: sess.session_id.clone(),
                request_id: request_id.clone(),
                mode: Mutex::new(sess.mode.clone()),
                turn_cancel: CancelToken::new(),
                stopping: AtomicBool::new(false),
                wake: AtomicBool::new(req.goal_action.is_some()),
                done: AtomicBool::new(false),
                done_notify: Notify::new(),
                ring: Mutex::new(TurnFrameRing::new()),
                approvals: Mutex::new(HashMap::new()),
                questions: Mutex::new(HashMap::new()),
                steer_inbox: Mutex::new(Vec::new()),
                active_live_steer: Mutex::new(None),
                status_seq: AtomicU64::new(0),
                started_at: Instant::now(),
            });

            let (sub_id, _) = turn.ring.lock().subscribe(on_frame);
            inner
                .active_turns
                .lock()
                .insert(req.chat_id.clone(), turn.clone());

            let driver_inner = inner.clone();
            let driver_turn = turn.clone();
            let (done_tx, done_rx) = oneshot::channel::<Result<Value>>();

            tokio::spawn(async move {
                let res = execute_turn_pipeline(driver_inner.clone(), driver_turn.clone(), req).await;
                // Snapshot completed ring buffer into `recent_turns` so post-completion `attach()` still replays
                let frames = driver_turn.ring.lock().frames.clone();
                {
                    let mut recent = driver_inner.recent_turns.lock();
                    recent.retain(|r| {
                        !(r.chat_id == driver_turn.chat_id && r.request_id == driver_turn.request_id)
                    });
                    if recent.len() >= MAX_RECENT_TURNS {
                        recent.pop_front();
                    }
                    recent.push_back(RecentTurnSnapshot {
                        chat_id: driver_turn.chat_id.clone(),
                        request_id: driver_turn.request_id.clone(),
                        frames,
                    });
                }
                driver_turn.approvals.lock().clear();
                driver_turn.questions.lock().clear();
                driver_turn.done.store(true, Ordering::SeqCst);
                driver_inner.active_turns.lock().remove(&driver_turn.chat_id);
                driver_turn.done_notify.notify_waiters();
                let _ = done_tx.send(res);
            });

            tokio::select! {
                outcome = done_rx => {
                    turn.ring.lock().unsubscribe(sub_id);
                    match outcome {
                        Ok(res) => res,
                        Err(_) => bail!("Turn worker exited unexpectedly."),
                    }
                }
                _ = cancel.cancelled() => {
                    // Caller stream disconnected (e.g. browser reload): detach this sink while the turn
                    // continues running in the background so `attach()` can reconnect seamlessly!
                    turn.ring.lock().unsubscribe(sub_id);
                    Ok(json!({
                        "detached": true,
                        "chatId": turn.chat_id,
                        "sessionId": turn.session_id,
                        "requestId": turn.request_id,
                    }))
                }
            }
        })
    }

    fn attach<'a>(
        &'a self,
        chat_id: &'a str,
        request_id: Option<&'a str>,
        on_frame: AgentFrameSink,
        cancel: CancelToken,
    ) -> Option<BoxFuture<'a, ()>> {
        if let Some(turn) = self.inner.active_turns.lock().get(chat_id).cloned() {
            if request_id.map(|r| r == turn.request_id).unwrap_or(true) {
                let (sub_id, replay) = turn.ring.lock().subscribe(on_frame.clone());
                return Some(Box::pin(async move {
                    for frame in replay {
                        if cancel.is_cancelled() {
                            turn.ring.lock().unsubscribe(sub_id);
                            return;
                        }
                        on_frame(frame);
                    }
                    if !turn.done.load(Ordering::SeqCst) {
                        let notified = turn.done_notify.notified();
                        if !turn.done.load(Ordering::SeqCst) {
                            tokio::select! {
                                _ = notified => {}
                                _ = cancel.cancelled() => {}
                            }
                        }
                    }
                    turn.ring.lock().unsubscribe(sub_id);
                }));
            }
        }

        // Check recently completed turn ring buffers so fast turns can still be replayed
        let snapshot_opt = {
            let recent = self.inner.recent_turns.lock();
            recent
                .iter()
                .rev()
                .find(|r| {
                    r.chat_id == chat_id
                        && request_id.map(|req_id| req_id == r.request_id).unwrap_or(true)
                })
                .cloned()
        };
        snapshot_opt.map(|snap| {
            Box::pin(async move {
                for frame in snap.frames {
                    if cancel.is_cancelled() {
                        break;
                    }
                    on_frame(frame);
                }
            }) as BoxFuture<'a, ()>
        })
    }

    fn stop<'a>(&'a self, chat_id: &'a str) -> BoxFuture<'a, Result<Value>> {
        let inner = self.inner.clone();
        let cid = chat_id.to_string();
        Box::pin(async move {
            // Also pause any running goal on explicit stop
            {
                let mut goals = inner.goals.lock();
                if let Some(g) = goals.get_mut(&cid) {
                    if g.get("status").and_then(Value::as_str) == Some("active") {
                        g["status"] = json!("paused");
                        g["updatedAt"] = json!(now_ms());
                        let g_clone = g.clone();
                        drop(goals);
                        inner.persist_goals();
                        (inner.on_hub_event)("goal", json!({ "chatId": cid, "goal": g_clone }));
                    }
                }
            }
            // Cancel any running helpers belonging ONLY to `cid`
            let mut stopped_pubs = Vec::new();
            if let Some(chat_helpers) = inner.helpers.lock().get_mut(&cid) {
                for (_, h) in chat_helpers.iter_mut() {
                    if h.is_busy() {
                        h.mark_finished("cancelled", Some("Stopped.".to_string()));
                        h.cancel.cancel();
                        stopped_pubs.push(h.to_public());
                    }
                }
            }
            for pub_val in stopped_pubs {
                (inner.on_hub_event)(
                    "agent",
                    json!({ "sessionId": cid, "agent": pub_val }),
                );
            }

            let Some(turn) = inner.active_turns.lock().get(&cid).cloned() else {
                return Ok(json!({ "stopped": false, "chatId": cid }));
            };

            turn.stopping.store(true, Ordering::SeqCst);
            let notified = turn.done_notify.notified();
            turn.turn_cancel.cancel();

            // Unblock any pending approval or question waiters immediately
            for (_, mut entry) in turn.approvals.lock().drain() {
                if let Some(tx) = entry.tx.take() {
                    let _ = tx.send(false);
                }
            }
            for (_, mut entry) in turn.questions.lock().drain() {
                if let Some(tx) = entry.tx.take() {
                    let _ = tx.send(String::new());
                }
            }

            if !turn.done.load(Ordering::SeqCst) {
                let _ = tokio::time::timeout(Duration::from_secs(5), notified).await;
            }
            Ok(json!({
                "stopped": true,
                "chatId": cid,
                "requestId": turn.request_id,
            }))
        })
    }

    fn set_mode(&self, chat_id: &str, mode: &str) -> Result<Value> {
        let norm = normalize_mode(mode);
        if let Some(sess) = self.inner.sessions.lock().get_mut(chat_id) {
            sess.mode = norm.clone();
        } else {
            self.inner.ensure_session(chat_id, Path::new(""), &norm);
        }
        if let Some(turn) = self.inner.active_turns.lock().get(chat_id) {
            *turn.mode.lock() = norm.clone();
        }
        Ok(json!({ "chatId": chat_id, "mode": norm }))
    }

    fn steer_message(&self, chat_id: &str, text: &str) -> Result<Value> {
        let clean = text.trim();
        if clean.is_empty() {
            bail!("Steer message cannot be empty.");
        }
        let Some(turn) = self.inner.active_turns.lock().get(chat_id).cloned() else {
            bail!("steer-idle");
        };
        turn.steer_inbox.lock().push(clean.to_string());
        Ok(json!({
            "queued": true,
            "chatId": chat_id,
            "requestId": turn.request_id,
        }))
    }

    fn live_steer_target(&self, chat_id: &str) -> Option<(String, String, String)> {
        let turn = self.inner.active_turns.lock().get(chat_id)?.clone();
        let target = turn.active_live_steer.lock().clone();
        target
    }

    fn pending_all(&self) -> Vec<Value> {
        let turns: Vec<Arc<ActiveTurnHandle>> =
            self.inner.active_turns.lock().values().cloned().collect();
        let mut all = Vec::new();
        for t in turns {
            all.extend(t.pending_values());
        }
        all
    }

    fn pending_for(&self, chat_id: &str) -> Vec<Value> {
        self.inner
            .active_turns
            .lock()
            .get(chat_id)
            .map(|t| t.pending_values())
            .unwrap_or_default()
    }

    fn approve(&self, chat_id: &str, call_id: &str, decision: &str) -> Result<Value> {
        let Some(turn) = self.inner.active_turns.lock().get(chat_id).cloned() else {
            bail!("approval-gone");
        };
        let norm_dec = decision.trim().to_ascii_lowercase();
        let approved = matches!(
            norm_dec.as_str(),
            "approve" | "approved" | "allow" | "always" | "once" | "yes" | "accept"
        );
        let Some(mut entry) = turn.approvals.lock().remove(call_id) else {
            bail!("approval-gone");
        };
        if approved && matches!(entry.tool.as_str(), "web_search" | "web_fetch") {
            if let Some(sess) = self.inner.sessions.lock().get_mut(chat_id) {
                sess.web_approved = true;
            }
        }
        if let Some(tx) = entry.tx.take() {
            let _ = tx.send(approved);
        }
        Ok(json!({
            "ok": true,
            "chatId": chat_id,
            "callId": call_id,
            "approved": approved,
            "decision": decision,
        }))
    }

    fn answer_question(
        &self,
        chat_id: &str,
        call_id: &str,
        answers: Value,
        skip: bool,
    ) -> Result<Value> {
        let Some(turn) = self.inner.active_turns.lock().get(chat_id).cloned() else {
            bail!("question-gone");
        };
        let formatted = {
            let guard = turn.questions.lock();
            let Some(entry) = guard.get(call_id) else {
                bail!("question-gone");
            };
            format_user_question_answers(&entry.questions, &answers, skip)?
        };
        let Some(mut entry) = turn.questions.lock().remove(call_id) else {
            bail!("question-gone");
        };
        turn.emit(json!({
            "type": "agent-question-end",
            "callId": call_id,
        }));
        if let Some(tx) = entry.tx.take() {
            let _ = tx.send(formatted);
        }
        Ok(json!({
            "ok": true,
            "chatId": chat_id,
            "callId": call_id,
            "skipped": skip,
        }))
    }

    fn goal_state(&self, chat_id: &str) -> Result<Value> {
        Ok(self
            .inner
            .goals
            .lock()
            .get(chat_id)
            .cloned()
            .unwrap_or(Value::Null))
    }

    fn goal_control(&self, chat_id: &str, action: &str, text: Option<&str>) -> Result<Value> {
        let act = action.trim().to_ascii_lowercase();
        let mut goals = self.inner.goals.lock();
        match act.as_str() {
            "clear" | "delete" | "stop" => {
                goals.remove(chat_id);
                drop(goals);
                self.inner.persist_goals();
                (self.inner.on_hub_event)("goal", json!({ "chatId": chat_id, "goal": null }));
                Ok(json!({ "goal": null }))
            }
            "pause" => {
                let Some(g) = goals.get_mut(chat_id) else {
                    return Ok(json!({ "goal": null }));
                };
                g["status"] = json!("paused");
                g["updatedAt"] = json!(now_ms());
                let out = g.clone();
                drop(goals);
                self.inner.persist_goals();
                (self.inner.on_hub_event)("goal", json!({ "chatId": chat_id, "goal": out }));
                Ok(json!({ "goal": out }))
            }
            "resume" | "start" => {
                let entry = goals.entry(chat_id.to_string()).or_insert_with(|| {
                    json!({
                        "id": format!("goal-{}", &Uuid::new_v4().simple().to_string()[..10]),
                        "chatId": chat_id,
                        "objective": text.unwrap_or("Continue goal").trim(),
                        "status": "active",
                        "createdAt": now_ms(),
                        "updatedAt": now_ms(),
                    })
                });
                entry["status"] = json!("active");
                if let Some(t) = text.map(str::trim).filter(|s| !s.is_empty()) {
                    entry["objective"] = json!(t);
                }
                entry["updatedAt"] = json!(now_ms());
                let out = entry.clone();
                drop(goals);
                self.inner.persist_goals();
                (self.inner.on_hub_event)("goal", json!({ "chatId": chat_id, "goal": out }));
                Ok(json!({ "goal": out }))
            }
            "edit" | "set" => {
                let obj_text = text.unwrap_or("").trim();
                if obj_text.is_empty() {
                    bail!("Goal objective text cannot be empty.");
                }
                let entry = goals.entry(chat_id.to_string()).or_insert_with(|| {
                    json!({
                        "id": format!("goal-{}", &Uuid::new_v4().simple().to_string()[..10]),
                        "chatId": chat_id,
                        "objective": obj_text,
                        "status": "active",
                        "createdAt": now_ms(),
                        "updatedAt": now_ms(),
                    })
                });
                entry["objective"] = json!(obj_text);
                entry["updatedAt"] = json!(now_ms());
                let out = entry.clone();
                drop(goals);
                self.inner.persist_goals();
                (self.inner.on_hub_event)("goal", json!({ "chatId": chat_id, "goal": out }));
                Ok(json!({ "goal": out }))
            }
            other => bail!("Unknown goal control action '{other}'"),
        }
    }

    fn plan_state(&self, chat_id: &str) -> Value {
        self.inner
            .plans
            .lock()
            .get(chat_id)
            .cloned()
            .unwrap_or(Value::Null)
    }

    fn plan_control(
        &self,
        chat_id: &str,
        plan_id: Option<&str>,
        action: &str,
        steps: Option<Value>,
        title: Option<&str>,
    ) -> Result<Value> {
        let mut plans = self.inner.plans.lock();
        let Some(plan) = plans.get_mut(chat_id) else {
            bail!("plan-gone");
        };
        if let Some(pid) = plan_id.filter(|s| !s.is_empty()) {
            if plan.get("id").and_then(Value::as_str) != Some(pid) {
                bail!("plan-gone");
            }
        }

        let act = action.trim().to_ascii_lowercase();
        match act.as_str() {
            "approve" => {
                plan["state"] = json!("approved");
                plan["updatedAt"] = json!(now_ms());
                let prompt = format_plan_as_prompt(plan);
                let out = plan.clone();
                drop(plans);
                self.inner.persist_plans();
                (self.inner.on_hub_event)("plan", json!({ "chatId": chat_id, "plan": out }));
                Ok(json!({ "plan": out, "prompt": prompt }))
            }
            "reject" => {
                plan["state"] = json!("rejected");
                plan["updatedAt"] = json!(now_ms());
                let out = plan.clone();
                drop(plans);
                self.inner.persist_plans();
                (self.inner.on_hub_event)("plan", json!({ "chatId": chat_id, "plan": out }));
                Ok(json!({ "plan": out }))
            }
            "edit" => {
                if let Some(t) = title.map(str::trim).filter(|s| !s.is_empty()) {
                    plan["title"] = json!(clip_str(t, 80));
                }
                if let Some(Value::Array(raw_steps)) = steps {
                    let mut normalized = Vec::new();
                    for (idx, item) in raw_steps.into_iter().take(12).enumerate() {
                        let (txt, det) = if let Some(s) = item.as_str() {
                            (s.trim().to_string(), String::new())
                        } else {
                            (
                                item.get("text")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .trim()
                                    .to_string(),
                                item.get("detail")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .trim()
                                    .to_string(),
                            )
                        };
                        if !txt.is_empty() {
                            normalized.push(json!({
                                "id": format!("s{}", idx + 1),
                                "text": clip_str(&txt, 140),
                                "detail": clip_str(&det, 220),
                                "state": "pending",
                                "summary": null,
                            }));
                        }
                    }
                    if normalized.len() < 2 {
                        bail!("plan-steps: A plan needs at least two steps.");
                    }
                    plan["steps"] = Value::Array(normalized);
                }
                plan["updatedAt"] = json!(now_ms());
                let out = plan.clone();
                drop(plans);
                self.inner.persist_plans();
                (self.inner.on_hub_event)("plan", json!({ "chatId": chat_id, "plan": out }));
                Ok(json!({ "plan": out }))
            }
            "start" => {
                plan["state"] = json!("running");
                plan["goalStarted"] = json!(true);
                plan["updatedAt"] = json!(now_ms());
                let prompt = format_plan_as_prompt(plan);
                let out = plan.clone();
                drop(plans);
                self.inner.persist_plans();
                let _ = self.goal_control(chat_id, "resume", Some(&prompt));
                (self.inner.on_hub_event)("plan", json!({ "chatId": chat_id, "plan": out }));
                Ok(json!({ "plan": out, "prompt": prompt }))
            }
            "pause" | "stop" => {
                plan["state"] = json!(if act == "pause" { "paused" } else { "stopped" });
                plan["updatedAt"] = json!(now_ms());
                let out = plan.clone();
                drop(plans);
                self.inner.persist_plans();
                (self.inner.on_hub_event)("plan", json!({ "chatId": chat_id, "plan": out }));
                Ok(json!({ "plan": out }))
            }
            other => bail!("Unknown plan control action '{other}'"),
        }
    }

    fn queue_message(&self, chat_id: &str, text: &str) -> Result<Value> {
        let clean = text.trim();
        if clean.is_empty() {
            bail!("Queued message cannot be empty.");
        }
        let item = QueuedMessageItem {
            id: format!("q-{}", &Uuid::new_v4().simple().to_string()[..10]),
            text: clean.to_string(),
            created_at: now_ms(),
        };
        let items = {
            let mut q = self.inner.queues.lock();
            let list = q.entry(chat_id.to_string()).or_default();
            list.push(item.clone());
            list.clone()
        };
        (self.inner.on_hub_event)("queue", json!({ "chatId": chat_id, "items": items }));
        Ok(json!({ "item": item, "items": items }))
    }

    fn take_queue(&self, chat_id: &str, release: bool) -> Value {
        let items = if release {
            let removed = self
                .inner
                .queues
                .lock()
                .remove(chat_id)
                .unwrap_or_default();
            if !removed.is_empty() {
                (self.inner.on_hub_event)("queue", json!({ "chatId": chat_id, "items": [] }));
            }
            removed
        } else {
            self.inner
                .queues
                .lock()
                .get(chat_id)
                .cloned()
                .unwrap_or_default()
        };
        json!({ "items": items })
    }

    fn cancel_queued(&self, chat_id: &str, id: &str) -> Result<Value> {
        let mut q = self.inner.queues.lock();
        let Some(list) = q.get_mut(chat_id) else {
            bail!("queue-gone");
        };
        let before = list.len();
        list.retain(|x| x.id != id);
        if list.len() == before {
            bail!("queue-gone");
        }
        let remaining = list.clone();
        drop(q);
        (self.inner.on_hub_event)("queue", json!({ "chatId": chat_id, "items": remaining }));
        Ok(json!({ "removed": id, "items": remaining }))
    }

    fn helper_state(&self, chat_id: &str, helper_id: &str) -> Option<Value> {
        self.inner
            .helpers
            .lock()
            .get(chat_id)?
            .get(helper_id)
            .map(HelperHandle::to_public)
    }

    fn message_helper(
        &self,
        chat_id: &str,
        helper_id: &str,
        text: &str,
        _delivery: Option<&str>,
    ) -> Result<Value> {
        let clean = text.trim();
        if clean.is_empty() {
            bail!("Message to helper cannot be empty.");
        }
        let mut helpers = self.inner.helpers.lock();
        let Some(chat_map) = helpers.get_mut(chat_id) else {
            bail!("helper-idle");
        };
        let Some(h) = chat_map.get_mut(helper_id) else {
            bail!("helper-idle");
        };
        if !h.is_busy() {
            bail!("helper-idle");
        }
        h.inbox.push(clean.to_string());
        Ok(json!({ "queued": true, "helperId": helper_id }))
    }

    fn stop_helper<'a>(
        &'a self,
        chat_id: &'a str,
        helper_id: &'a str,
    ) -> BoxFuture<'a, Result<Value>> {
        let inner = self.inner.clone();
        let cid = chat_id.to_string();
        let hid = helper_id.to_string();
        Box::pin(async move {
            let (notify_opt, pub_val) = {
                let mut helpers = inner.helpers.lock();
                let Some(chat_map) = helpers.get_mut(&cid) else {
                    bail!("helper-gone");
                };
                let Some(h) = chat_map.get_mut(&hid) else {
                    bail!("helper-gone");
                };
                h.mark_finished("cancelled", Some("Stopped.".to_string()));
                h.cancel.cancel();
                (Some(h.done_notify.clone()), h.to_public())
            };
            if let Some(turn) = inner.active_turns.lock().get(&cid).cloned() {
                turn.emit(json!({ "type": "agent", "agent": pub_val.clone() }));
            }
            (inner.on_hub_event)(
                "agent",
                json!({ "sessionId": cid, "agent": pub_val }),
            );
            if let Some(n) = notify_opt {
                let _ = tokio::time::timeout(Duration::from_secs(2), n.notified()).await;
            }
            Ok(json!({ "stopped": true, "helperId": hid }))
        })
    }

    fn prepare_for_update(&self) -> Result<Value> {
        self.inner.paused_for_update.store(true, Ordering::SeqCst);
        let turns: Vec<Arc<ActiveTurnHandle>> =
            self.inner.active_turns.lock().values().cloned().collect();
        for t in &turns {
            t.stopping.store(true, Ordering::SeqCst);
            t.turn_cancel.cancel();
        }
        Ok(json!({ "paused": true, "stoppedTurns": turns.len() }))
    }

    fn resume_after_update(&self) -> Result<Value> {
        self.inner.paused_for_update.store(false, Ordering::SeqCst);
        Ok(json!({ "paused": false }))
    }

    fn visual_browser_action<'a>(
        &'a self,
        action: &'a str,
        payload: Value,
    ) -> BoxFuture<'a, Result<Value>> {
        Box::pin(async move { self.inner.browser.handle_action(action, payload).await })
    }

    fn memory_action(&self, action: &str, payload: Value) -> Result<Value> {
        self.inner.memory.handle_action(action, payload)
    }

    fn shutdown<'a>(&'a self) -> BoxFuture<'a, ()> {
        let inner = self.inner.clone();
        Box::pin(async move {
            let turns: Vec<Arc<ActiveTurnHandle>> =
                inner.active_turns.lock().values().cloned().collect();
            for t in turns {
                t.stopping.store(true, Ordering::SeqCst);
                t.turn_cancel.cancel();
            }
            for (_, chat_map) in inner.helpers.lock().iter() {
                for (_, h) in chat_map.iter() {
                    h.cancel.cancel();
                }
            }
            inner.browser.shutdown_all().await;
        })
    }
}

// ---------------------------------------------------------------------------
// Core Multi-Turn Agent Pipeline
// ---------------------------------------------------------------------------

async fn execute_turn_pipeline(
    inner: Arc<EngineInner>,
    turn: Arc<ActiveTurnHandle>,
    req: AgentTurnRequest,
) -> Result<Value> {
    let trimmed_msg = req.message.trim().to_string();
    let is_compact_cmd = trimmed_msg == "/compact" || trimmed_msg.starts_with("/compact ");
    let is_plan_cmd = trimmed_msg.starts_with("/plan ") || trimmed_msg == "/plan";
    let is_goal_cmd =
        trimmed_msg.starts_with("/goal ") || req.goal_action.is_some();
    let is_research_cmd = trimmed_msg.starts_with("/research ");

    if is_plan_cmd {
        *turn.mode.lock() = "plan".to_string();
    }

    let current_mode = turn.mode.lock().clone();
    turn.emit(json!({
        "type": "start",
        "model": req.endpoint.model_id,
        "label": req.endpoint.label,
        "contextMax": req.endpoint.context_max,
        "demo": false,
        "remoteModel": req.endpoint.remote_model,
        "agent": true,
        "mode": current_mode,
        "sessionId": turn.session_id,
        "requestId": turn.request_id,
        "skills": req.applied_skills,
    }));

    // 1. Handle `/compact` slash command deterministically via per-conversation RAM-RAG SQLite DB
    if is_compact_cmd {
        let mut msgs = build_initial_messages(&inner, &req, &trimmed_msg, false);
        let outcome = inner
            .ram_rag
            .force_compact(&req.chat_id, &msgs, &trimmed_msg)?;
        let summary_text = if let Some(comp) = outcome {
            msgs.clear();
            format!(
                "Archived earlier conversation turns into RAM-RAG generation #{} ({} tokens compacted -> {} checkpoint tokens; searchable anytime via `context_recall`).",
                comp.gen, comp.source_tokens, comp.output_tokens
            )
        } else {
            "Conversation is already compact; nothing needed archiving yet.".to_string()
        };
        turn.emit(json!({ "type": "delta", "text": summary_text }));
        let dur_ms = turn.started_at.elapsed().as_millis() as u64;
        let done_frame = json!({
            "type": "done",
            "finishReason": "stop",
            "tokensIn": 0,
            "tokensOut": 0,
            "usageSource": "unavailable",
            "durationMs": dur_ms,
            "model": req.endpoint.model_id,
            "contextMax": req.endpoint.context_max,
        });
        turn.emit(done_frame.clone());
        return Ok(done_frame);
    }

    // 2. Handle `/goal` command initialization if requested
    let mut effective_user_message = trimmed_msg.clone();
    if let Some(goal_rest) = trimmed_msg.strip_prefix("/goal ") {
        let objective = goal_rest.trim();
        if !objective.is_empty() {
            let goal_val = json!({
                "id": format!("goal-{}", &Uuid::new_v4().simple().to_string()[..10]),
                "chatId": req.chat_id,
                "objective": objective,
                "status": "active",
                "createdAt": now_ms(),
                "updatedAt": now_ms(),
            });
            inner
                .goals
                .lock()
                .insert(req.chat_id.clone(), goal_val.clone());
            inner.persist_goals();
            turn.emit(json!({ "type": "goal", "goal": goal_val }));
            (inner.on_hub_event)(
                "goal",
                json!({ "chatId": req.chat_id, "goal": goal_val }),
            );
            effective_user_message = format!(
                "Autonomous Goal Objective: {objective}\n\nWork methodically step by step, verify your changes, and summarize clearly when complete."
            );
        }
    } else if is_plan_cmd {
        let plan_task = trimmed_msg
            .strip_prefix("/plan")
            .unwrap_or("")
            .trim();
        let task = if plan_task.is_empty() {
            "Inspect the workspace and propose an implementation plan."
        } else {
            plan_task
        };
        effective_user_message = build_plan_prompt(task);
    } else if let Some(research_topic) = trimmed_msg.strip_prefix("/research ") {
        let topic = research_topic.trim();
        effective_user_message = format!(
            "Research Request: {topic}\n\nGather authoritative facts and primary sources first (using `web_search`, `web_fetch`, or workspace search/read tools as relevant), cross-check key claims, and write a clear, well-structured report citing your sources."
        );
    }

    // 3. Discover custom user tools & external MCP tools
    let custom_and_mcp = parse_mcp_and_custom_configs(
        &inner.data_dir,
        &req.endpoint.mcp_servers,
        req.endpoint.mcp_timeout_s,
        &req.tools_settings,
    );
    *inner.skipped_servers.lock() = custom_and_mcp.skipped.clone();
    let discovered_mcp = if custom_and_mcp.servers.is_empty() {
        Vec::new()
    } else {
        inner.mcp.discover_tools(&custom_and_mcp.servers).await
    };

    let mut full_tool_catalog = build_native_tool_schemas(req.endpoint.vision);
    full_tool_catalog.extend(custom_tool_schemas(&custom_and_mcp));
    for dt in &discovered_mcp {
        full_tool_catalog.push(dt.schema.clone());
    }

    let full_catalog_map: HashMap<String, Value> = full_tool_catalog
        .iter()
        .filter_map(|t| {
            let n = t
                .get("function")
                .unwrap_or(t)
                .get("name")
                .and_then(Value::as_str)?;
            if n == "workflow" || n == "load_tools" {
                None
            } else {
                Some((n.to_string(), t.clone()))
            }
        })
        .collect();

    let discovered_by_name: HashMap<String, DiscoveredMcpTool> = discovered_mcp
        .into_iter()
        .map(|d| (d.full_name.clone(), d))
        .collect();

    // 4. Snapshot workspace deliverables before turn execution
    if req.workspace_path.is_dir() {
        inner
            .folder_claims
            .begin(&req.workspace_path, &turn.request_id);
    }
    let mut deliverable_tracker = DeliverableTracker::new(
        &req.workspace_path,
        Some(&inner.folder_claims),
        &turn.request_id,
    );
    deliverable_tracker.snapshot();

    // 5. Build initial message history (including Turn-1 cache-safe cognitive memory recall)
    let is_first_turn = !req.history.iter().any(|m| {
        matches!(
            m.get("role").and_then(Value::as_str),
            Some("assistant" | "tool")
        )
    });
    let mut messages =
        build_initial_messages(&inner, &req, &effective_user_message, is_first_turn);

    if req.light_tools {
        // Always include core `workspace` (`read`, `glob`, `grep`, `bash`, `edit`, `write`) + `web`
        // (`web_search`, `web_fetch`) + any groups already used in `messages` from Step 0, keeping
        // `[AVAILABLE_TOOLS]` stable across steps while deferring bulky `visual_browser`/MCP schemas.
        inner
            .ram_rag
            .seed_tool_groups_for_turn(&req.chat_id, &messages, true);
    }

    let blocked_folders = extract_blocked_folders(&req.tools_settings);
    let compaction_policy = CompactionPolicy::from_settings(
        &req.compaction_settings,
        req.endpoint.context_max,
    );
    let configured_ram_rag_budget = compaction_policy.ram_rag_budget;

    let max_steps = if is_goal_cmd {
        MAX_STEPS_GOAL
    } else {
        MAX_STEPS_NORMAL
    };
    const MAX_PARALLEL_SUBAGENTS: usize = 8;
    let helper_slots = Arc::new(Semaphore::new(MAX_PARALLEL_SUBAGENTS));
    let llm_concurrency = if req.endpoint.remote_model {
        MAX_PARALLEL_SUBAGENTS
    } else {
        req.endpoint.slots.clamp(1, MAX_PARALLEL_SUBAGENTS)
    };
    let llm_slots = Arc::new(Semaphore::new(llm_concurrency));

    let mut total_tokens_in = 0u64;
    let mut total_tokens_out = 0u64;
    let mut total_decode_tokens = 0u64;
    let mut total_decode_ms = 0.0f64;
    let mut total_prompt_read_tokens = 0u64;
    let mut total_prompt_ms = 0.0f64;
    let mut last_context_tokens: Option<usize> = None;
    let mut any_reported_usage = false;
    let mut first_ttft_ms: Option<u64> = None;
    let mut last_tps: Option<f64> = None;
    let mut last_prompt_tps: Option<f64> = None;
    let mut consecutive_tool_fixes = 0usize;
    let mut consecutive_identical_calls: Option<(String, usize)> = None;
    let mut failed_searches_in_a_row = 0usize;
    let mut total_searches = 0usize;
    let mut goal_failures_in_a_row = 0usize;
    let mut collected_tool_records: Vec<Value> = Vec::new();
    let mut final_assistant_text = String::new();
    let mut finish_reason = "stop".to_string();
    let mut completed_cleanly = false;
    let mut pending_vision_images: Vec<String> = Vec::new();

    // 6. Main Multi-Turn Agent Execution Loop
    let loop_result: Result<()> = async {
        for step_idx in 0..max_steps {
            if turn.turn_cancel.is_cancelled() {
                finish_reason = "aborted".to_string();
                break;
            }

            // Drain live `steer_message()` notes and goal queued messages between steps
            let steered: Vec<String> = turn.steer_inbox.lock().drain(..).collect();
            for note in steered {
                let steer_at = chrono::Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string();
                turn.emit(json!({
                    "type": "agent-follow-up",
                    "message": {
                        "id": format!("steer-{}", Uuid::new_v4().simple()),
                        "text": note,
                        "at": steer_at,
                    },
                }));
                messages.push(json!({
                    "role": "user",
                    "content": note,
                }));
            }
            if is_goal_cmd && step_idx > 0 {
                let drained_q = inner
                    .queues
                    .lock()
                    .remove(&req.chat_id)
                    .unwrap_or_default();
                if !drained_q.is_empty() {
                    (inner.on_hub_event)("queue", json!({ "chatId": req.chat_id, "items": [] }));
                    for qitem in drained_q {
                        messages.push(json!({
                            "role": "user",
                            "content": qitem.text,
                        }));
                    }
                }
            }

            // Attach any images loaded by `read_image` or `browser_inspect_design` in the previous step
            if !pending_vision_images.is_empty() && req.endpoint.vision {
                let mut content_blocks = vec![json!({
                    "type": "text",
                    "text": "Attached image(s) from tool execution for visual inspection:"
                })];
                for data_url in pending_vision_images.drain(..) {
                    content_blocks.push(json!({
                        "type": "image_url",
                        "image_url": { "url": data_url }
                    }));
                }
                messages.push(json!({
                    "role": "user",
                    "content": content_blocks,
                }));
            } else {
                pending_vision_images.clear();
            }

            // Monotonic tool projection (NEVER includes `workflow`!)
            let active_tools =
                inner
                    .ram_rag
                    .project_tools(&req.chat_id, &full_tool_catalog, req.light_tools);
            let declared_names: Vec<String> = active_tools
                .iter()
                .filter_map(|t| {
                    t.get("function")
                        .unwrap_or(t)
                        .get("name")
                        .and_then(Value::as_str)
                        .map(ToString::to_string)
                })
                .collect();
            let schema_map: HashMap<String, Value> = active_tools
                .iter()
                .filter_map(|t| {
                    let n = t
                        .get("function")
                        .unwrap_or(t)
                        .get("name")
                        .and_then(Value::as_str)?;
                    Some((n.to_string(), t.clone()))
                })
                .collect();

            // Project active prompt window through per-conversation RAM-RAG SQLite archive
            strip_stale_reasoning(&mut messages);
            let tool_tok_est = estimate_tools(&active_tools);
            let mut projected = inner.ram_rag.project_active_window(
                &req.chat_id,
                &messages,
                req.endpoint.context_max,
                tool_tok_est,
                1.0,
                configured_ram_rag_budget,
            )?;
            if projected.active_tokens >= compaction_policy.threshold_tokens {
                turn.emit_status("working", "compacting", "Summarizing context…");
                if let Some(comp) = summarize_and_compact_context(
                    &inner,
                    &req.chat_id,
                    &mut messages,
                    &effective_user_message,
                    compaction_policy.retain_tokens,
                    &req.endpoint,
                    &compaction_policy,
                    &turn.turn_cancel,
                )
                .await?
                {
                    turn.emit(json!({
                        "type": "notice",
                        "code": "context-summarized",
                        "message": format!(
                            "Summarized {} tokens of older context into {} tokens.",
                            comp.source_tokens, comp.output_tokens
                        ),
                    }));
                    projected = inner.ram_rag.project_active_window(
                        &req.chat_id,
                        &messages,
                        req.endpoint.context_max,
                        tool_tok_est,
                        1.0,
                        configured_ram_rag_budget,
                    )?;
                }
            } else if projected.rolled_over {
                turn.emit(json!({
                    "type": "notice",
                    "code": "ram-rag-rollover",
                    "message": format!("Archived {} tokens of older context to RAM-RAG.", projected.saved_tokens),
                }));
            }

            turn.emit_status(
                "thinking",
                "model-stream",
                if step_idx == 0 {
                    "Thinking…"
                } else {
                    "Continuing…"
                },
            );

            let is_local_turn_1 = step_idx == 0
                && is_first_turn
                && !req.endpoint.remote_model
                && req.images.is_empty()
                && !active_tools.is_empty();

            let mut step_out = stream_llm_step(
                &inner.http,
                &req.chat_id,
                &req.endpoint,
                &projected.messages,
                &active_tools,
                is_local_turn_1,
                StepStatsCarry {
                    prior_tokens_out: total_tokens_out,
                    prior_decode_tokens: total_decode_tokens,
                    prior_decode_ms: total_decode_ms,
                },
                &turn,
            )
            .await?;

            if turn.turn_cancel.is_cancelled() {
                finish_reason = "aborted".to_string();
                break;
            }

            let step_generated = if step_out.tokens_out > 0 {
                step_out.tokens_out
            } else if step_out.predicted_n > 0 {
                step_out.predicted_n
            } else {
                step_out.stream_tokens_est
            };
            total_tokens_in += step_out.tokens_in;
            total_tokens_out += step_generated;

            let step_dec_toks = if step_out.predicted_n > 0 {
                step_out.predicted_n
            } else {
                step_generated
            };
            let step_dec_ms = if step_out.predicted_ms > 0.0 {
                step_out.predicted_ms
            } else if let Some(rtps) = step_out.reported_tps.filter(|&v| v > 0.0) {
                if step_dec_toks > 0 {
                    (step_dec_toks as f64 / rtps) * 1000.0
                } else {
                    0.0
                }
            } else {
                step_out.stream_decode_ms
            };
            if step_dec_toks > 0 && step_dec_ms > 0.0 {
                total_decode_tokens += step_dec_toks;
                total_decode_ms += step_dec_ms;
            }
            let step_prompt_read = step_out.tokens_in.saturating_sub(step_out.cached_tokens);
            if step_prompt_read > 0 && step_out.prompt_ms > 0.0 {
                total_prompt_read_tokens += step_prompt_read;
                total_prompt_ms += step_out.prompt_ms;
            }

            let step_ctx_tokens = if step_out.tokens_in > 0 {
                (step_out.tokens_in + step_generated) as usize
            } else {
                projected.active_tokens + (step_generated as usize)
            };
            last_context_tokens = Some(step_ctx_tokens);
            turn.emit(json!({
                "type": "context",
                "contextTokens": step_ctx_tokens,
                "contextMax": req.endpoint.context_max,
            }));
            if step_out.has_reported_usage {
                any_reported_usage = true;
            }
            if first_ttft_ms.is_none() {
                first_ttft_ms = step_out.ttft_ms;
            }
            if step_out.reported_tps.is_some() {
                last_tps = step_out.reported_tps;
            }
            if step_out.reported_prompt_tps.is_some() {
                last_prompt_tps = step_out.reported_prompt_tps;
            }
            if total_decode_tokens > 0 && total_decode_ms >= 50.0 {
                let live_turn_tps =
                    (((total_decode_tokens as f64) / (total_decode_ms / 1000.0)) * 10.0).round()
                        / 10.0;
                let mut stats_ev = json!({
                    "type": "stats",
                    "tokensOut": total_tokens_out,
                    "tps": live_turn_tps,
                    "source": "engine",
                });
                if total_prompt_read_tokens > 0 && total_prompt_ms > 0.0 {
                    let ptps = (((total_prompt_read_tokens as f64) / (total_prompt_ms / 1000.0))
                        * 10.0)
                        .round()
                        / 10.0;
                    stats_ev["promptTps"] = json!(ptps);
                } else if let Some(ptps) = last_prompt_tps {
                    stats_ev["promptTps"] = json!(ptps);
                }
                turn.emit(stats_ev);
            }
            if !step_out.finish_reason.is_empty() {
                finish_reason = step_out.finish_reason.clone();
            }

            // Fallback inline markup parsing when model emitted `[TOOL_CALLS]` or `<tool_call>` in `content`
            if step_out.tool_calls.is_empty() && !step_out.content.is_empty() {
                let (cleaned_content, extra_reasoning, inline_calls, inline_unread) =
                    extract_inline_thoughts_and_tool_calls(&step_out.content);
                if !extra_reasoning.is_empty() && step_out.reasoning.is_empty() {
                    turn.emit(json!({ "type": "reasoning", "text": extra_reasoning }));
                    step_out.reasoning = extra_reasoning;
                }
                if inline_unread {
                    step_out.unread_tool_markup = true;
                }
                if !inline_calls.is_empty() || inline_unread {
                    step_out.content = cleaned_content;
                    step_out.tool_calls = inline_calls;
                }
            }

            // Validate tool names and JSON arguments; if a model calls a valid deferred tool directly
            // (e.g. `subagent` or `todo_write`), monotonically activate its group and run immediately!
            let declared_set: HashSet<&str> = declared_names.iter().map(String::as_str).collect();
            let mut undeclared_in_calls = step_out.rejected_calls.clone();
            let mut invalid_json_call = false;
            for tc in &mut step_out.tool_calls {
                // Accept both `bash` and `pwsh` interchangeably across OSes
                let is_shell_alias = matches!(tc.name.as_str(), "bash" | "pwsh")
                    && (declared_set.contains("bash") || declared_set.contains("pwsh"));
                let is_ask_alias = matches!(tc.name.as_str(), "ask_user" | "ask_user_question")
                    && (declared_set.contains("ask_user")
                        || declared_set.contains("ask_user_question"));
                let in_full_catalog = full_catalog_map.contains_key(&tc.name);
                if !declared_set.contains(tc.name.as_str())
                    && !is_shell_alias
                    && !is_ask_alias
                    && !in_full_catalog
                {
                    let closest = find_closest_tool_name(&tc.name, &declared_names);
                    undeclared_in_calls.push(RejectedCall {
                        name: tc.name.clone(),
                        closest,
                    });
                } else if !tc.json_valid {
                    invalid_json_call = true;
                } else {
                    if !declared_set.contains(tc.name.as_str()) && in_full_catalog {
                        let grp = RamRagManager::tool_group_of(&tc.name);
                        let _ = inner.ram_rag.activate_tool_group(&req.chat_id, grp);
                    }
                    let schema_opt = schema_map
                        .get(&tc.name)
                        .or_else(|| full_catalog_map.get(&tc.name));
                    tc.args = coerce_tool_arguments(&tc.args, schema_opt);
                }
            }

            if !undeclared_in_calls.is_empty() || step_out.unread_tool_markup || invalid_json_call {
                consecutive_tool_fixes += 1;
                if consecutive_tool_fixes > MAX_TOOL_FIXES {
                    turn.emit(json!({
                        "type": "delta",
                        "own": true,
                        "text": format!("\n\n{END_NOTE}"),
                        "key": END_NOTE,
                        "noteReason": "tool-calls",
                    }));
                    final_assistant_text.push_str(&format!("\n\n{END_NOTE}"));
                    finish_reason = "stop".to_string();
                    break;
                }
                turn.emit_status(
                    "fixing",
                    "tool-fix",
                    "Asking the model to fix its tool call…",
                );
                let fix_prompt = build_tool_correction_message(
                    &undeclared_in_calls,
                    step_out.unread_tool_markup || invalid_json_call,
                    &declared_names,
                );
                messages.push(json!({
                    "role": "assistant",
                    "content": if step_out.content.is_empty() { "(malformed tool call)".to_string() } else { step_out.content.clone() },
                }));
                messages.push(json!({
                    "role": "user",
                    "content": fix_prompt,
                }));
                continue;
            }

            // If there are no tool calls, this turn has reached its final assistant response
            if step_out.tool_calls.is_empty() {
                final_assistant_text = step_out.content.clone();
                messages.push(json!({
                    "role": "assistant",
                    "content": step_out.content,
                }));
                finish_reason = if finish_reason == "length" {
                    "length".to_string()
                } else {
                    "stop".to_string()
                };
                completed_cleanly = true;
                break;
            }

            consecutive_tool_fixes = 0;

            // Append assistant message with `tool_calls` into conversation history
            let assistant_tc_json: Vec<Value> = step_out
                .tool_calls
                .iter()
                .map(|tc| {
                    json!({
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": serde_json::to_string(&tc.args).unwrap_or_else(|_| tc.raw_arguments.clone()),
                        }
                    })
                })
                .collect();
            let mut assistant_msg = json!({
                "role": "assistant",
                "content": step_out.content,
                "tool_calls": assistant_tc_json,
            });
            if !step_out.reasoning.is_empty() {
                assistant_msg["reasoning_content"] = Value::String(step_out.reasoning.clone());
            }
            messages.push(assistant_msg);

            // Execute tool calls in order, fanning out any contiguous multi-subagent runs in parallel
            let mut stop_after_tools_reason: Option<&'static str> = None;

            let helpers_disabled = req
                .tools_settings
                .get("off")
                .and_then(Value::as_array)
                .map(|a| a.iter().any(|v| v.as_str() == Some("helpers")))
                .unwrap_or(false);
            let pending_tool_calls = step_out.tool_calls;
            let mut tc_idx = 0usize;

            while tc_idx < pending_tool_calls.len() {
                if turn.turn_cancel.is_cancelled() {
                    finish_reason = "aborted".to_string();
                    break;
                }

                if !helpers_disabled && pending_tool_calls[tc_idx].name == "subagent" {
                    let mut batch_end = tc_idx + 1;
                    while batch_end < pending_tool_calls.len()
                        && pending_tool_calls[batch_end].name == "subagent"
                    {
                        batch_end += 1;
                    }
                    if batch_end - tc_idx > 1 {
                        let sub_slice = &pending_tool_calls[tc_idx..batch_end];
                        turn.emit_status("working", "tool-run", tool_verb("subagent", "running"));
                        for tc in sub_slice {
                            let running_card =
                                present_tool_card(&tc.id, &tc.name, &tc.args, None, "running");
                            turn.emit(json!({ "type": "agent-tool", "tool": running_card }));
                        }
                        let batch_futs = sub_slice.iter().map(|tc| {
                            let inner_c = inner.clone();
                            let turn_c = turn.clone();
                            let req_ref = &req;
                            let blocked_ref = &blocked_folders;
                            let slots_c = helper_slots.clone();
                            let llm_c = llm_slots.clone();
                            async move {
                                let t0 = Instant::now();
                                let res = run_bounded_subagent(
                                    &inner_c,
                                    &turn_c,
                                    req_ref,
                                    &tc.args,
                                    blocked_ref,
                                    &slots_c,
                                    &llm_c,
                                )
                                .await;
                                (tc, t0.elapsed().as_millis() as u64, res)
                            }
                        });
                        let results = futures_util::future::join_all(batch_futs).await;
                        for (tc, tool_ms, res) in results {
                            match res {
                                Ok(out) => {
                                    let mut done_card =
                                        present_tool_card(&tc.id, &tc.name, &tc.args, None, "done");
                                    done_card["result"] =
                                        Value::String(clip_str(&out.text, 4_000));
                                    done_card["durationMs"] = json!(tool_ms);
                                    done_card["approved"] = Value::Bool(true);
                                    turn.emit(json!({ "type": "agent-tool", "tool": done_card }));
                                    collected_tool_records.push(json!({
                                        "name": tc.name,
                                        "args": tc.args,
                                        "state": "done",
                                    }));
                                    messages.push(json!({
                                        "role": "tool",
                                        "tool_call_id": tc.id,
                                        "name": tc.name,
                                        "content": out.text,
                                    }));
                                }
                                Err(err) => {
                                    let plain_err = with_plain_error(&format!("{err:#}"));
                                    let mut err_card = present_tool_card(
                                        &tc.id, &tc.name, &tc.args, None, "error",
                                    );
                                    err_card["result"] =
                                        Value::String(clip_str(&plain_err, 4_000));
                                    err_card["durationMs"] = json!(tool_ms);
                                    turn.emit(json!({ "type": "agent-tool", "tool": err_card }));
                                    messages.push(json!({
                                        "role": "tool",
                                        "tool_call_id": tc.id,
                                        "name": tc.name,
                                        "content": format!("Error: {plain_err}"),
                                    }));
                                }
                            }
                        }
                        tc_idx = batch_end;
                        continue;
                    }
                }

                let tc = pending_tool_calls[tc_idx].clone();
                tc_idx += 1;

                // Loop / exact-repetition guard: prevent 5 identical mutating/failing calls in a row
                let call_sig = format!("{}\u{0}{}", tc.name, tc.args);
                let repeat_count = match consecutive_identical_calls {
                    Some((ref prev_sig, cnt)) if prev_sig == &call_sig => cnt + 1,
                    _ => 1,
                };
                consecutive_identical_calls = Some((call_sig, repeat_count));
                if repeat_count >= 5 {
                    stop_after_tools_reason = Some(
                        "The assistant kept repeating the exact same tool call, so PolyStrata stopped this run. Say “continue” with the next step.",
                    );
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": "Stopped repeated identical tool call.",
                    }));
                    break;
                }

                let mode_now = turn.mode.lock().clone();
                let web_approved = inner
                    .sessions
                    .lock()
                    .get(&req.chat_id)
                    .map(|s| s.web_approved)
                    .unwrap_or(false);

                let gate = evaluate_mode_gate(
                    &mode_now,
                    &tc.name,
                    &tc.args,
                    &req.tools_settings,
                    web_approved,
                    &blocked_folders,
                    &req.workspace_path,
                );

                let show_card = !is_no_card_tool(&tc.name);

                match gate {
                    GateDecision::Deny { reason } => {
                        if show_card {
                            let mut card = present_tool_card(
                                &tc.id,
                                &tc.name,
                                &tc.args,
                                Some(&reason),
                                "denied",
                            );
                            card["result"] = Value::String(reason.clone());
                            card["approved"] = Value::Bool(false);
                            turn.emit(json!({ "type": "agent-tool", "tool": card }));
                        }
                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": reason,
                        }));
                        continue;
                    }
                    GateDecision::Ask { reason } => {
                        let proposed_card = present_tool_card(
                            &tc.id,
                            &tc.name,
                            &tc.args,
                            Some(&reason),
                            "proposed",
                        );
                        let ask_obj = proposed_card.get("ask").cloned().unwrap_or_else(|| json!({}));
                        turn.emit(json!({ "type": "agent-tool", "tool": proposed_card }));
                        turn.emit(json!({
                            "type": "approval-request",
                            "chatId": req.chat_id,
                            "requestId": turn.request_id,
                            "callId": tc.id,
                            "tool": tc.name,
                            "args": tc.args,
                            "reason": reason,
                            "ask": ask_obj,
                        }));
                        turn.emit_status("waiting", "approval", "Waiting for your approval…");

                        let (tx, rx) = oneshot::channel::<bool>();
                        turn.approvals.lock().insert(
                            tc.id.clone(),
                            PendingApprovalEntry {
                                call_id: tc.id.clone(),
                                chat_id: req.chat_id.clone(),
                                request_id: turn.request_id.clone(),
                                tool: tc.name.clone(),
                                args: tc.args.clone(),
                                reason: reason.clone(),
                                ask: ask_obj,
                                created_at: now_ms(),
                                tx: Some(tx),
                            },
                        );

                        let approved = tokio::select! {
                            res = rx => res.unwrap_or(false),
                            _ = turn.turn_cancel.cancelled() => false,
                        };
                        turn.approvals.lock().remove(&tc.id);

                        if turn.turn_cancel.is_cancelled() {
                            finish_reason = "aborted".to_string();
                            break;
                        }

                        if !approved {
                            let denied_msg =
                                "The user declined this tool action. Respect this decision and ask how they would like to proceed.";
                            let mut card = present_tool_card(
                                &tc.id,
                                &tc.name,
                                &tc.args,
                                Some(&reason),
                                "denied",
                            );
                            card["result"] = Value::String("Declined by user.".to_string());
                            card["approved"] = Value::Bool(false);
                            turn.emit(json!({ "type": "agent-tool", "tool": card }));
                            messages.push(json!({
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "name": tc.name,
                                "content": denied_msg,
                            }));
                            continue;
                        }
                    }
                    GateDecision::Allow => {}
                }

                // Emit `running` card before executing the tool
                if show_card {
                    let running_card =
                        present_tool_card(&tc.id, &tc.name, &tc.args, None, "running");
                    turn.emit(json!({ "type": "agent-tool", "tool": running_card }));
                }
                turn.emit_status("working", "tool-run", tool_verb(&tc.name, "running"));

                let tool_t0 = Instant::now();
                let exec_res = dispatch_single_tool(
                    &inner,
                    &turn,
                    &req,
                    &tc,
                    &blocked_folders,
                    &custom_and_mcp,
                    &discovered_by_name,
                    &messages,
                    &helper_slots,
                    &llm_slots,
                )
                .await;
                let tool_ms = tool_t0.elapsed().as_millis() as u64;

                match exec_res {
                    Ok(out) => {
                        if let Some(ref touched_path) = out.deliverable_path {
                            if let Some(deliv_frame) = deliverable_tracker.check(touched_path, true)
                            {
                                turn.emit(deliv_frame);
                            }
                        }
                        if let Some(img_url) = out.vision_image_url {
                            pending_vision_images.push(img_url);
                        }
                        if let Some(b_frame) = out.browser_frame_url {
                            if req.endpoint.vision {
                                pending_vision_images.push(b_frame);
                            }
                        }

                        if show_card {
                            let mut done_card =
                                present_tool_card(&tc.id, &tc.name, &tc.args, None, "done");
                            done_card["result"] = Value::String(clip_str(&out.text, 4_000));
                            done_card["durationMs"] = json!(tool_ms);
                            done_card["approved"] = Value::Bool(true);
                            turn.emit(json!({ "type": "agent-tool", "tool": done_card }));
                        }

                        collected_tool_records.push(json!({
                            "name": tc.name,
                            "args": tc.args,
                            "state": "done",
                        }));

                        if tc.name == "web_search" {
                            total_searches += 1;
                            if out.text.contains("Web search is limited right now") {
                                failed_searches_in_a_row += 1;
                            } else {
                                failed_searches_in_a_row = 0;
                            }
                        }
                        goal_failures_in_a_row = 0;

                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": out.text,
                        }));
                    }
                    Err(err) => {
                        let raw_err = format!("{err:#}");
                        let plain_err = with_plain_error(&raw_err);
                        if show_card {
                            let mut err_card =
                                present_tool_card(&tc.id, &tc.name, &tc.args, None, "error");
                            err_card["result"] = Value::String(clip_str(&plain_err, 4_000));
                            err_card["durationMs"] = json!(tool_ms);
                            turn.emit(json!({ "type": "agent-tool", "tool": err_card }));
                        }

                        if tc.name == "web_search" {
                            total_searches += 1;
                            failed_searches_in_a_row += 1;
                        }
                        goal_failures_in_a_row += 1;

                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": format!("Error: {plain_err}"),
                        }));
                    }
                }

                // TurnGuard & GoalGuard checks (`turn-guard.mjs`)
                let search_limit = if mode_now == "plan" { 10 } else { 25 };
                if failed_searches_in_a_row >= 3 {
                    stop_after_tools_reason = Some(
                        "Web search is limited right now, so I stopped searching and went on with what I have. Try again in a minute, or add a search key in Settings → Tools → Web search.",
                    );
                    break;
                }
                if total_searches >= search_limit {
                    stop_after_tools_reason = Some(
                        "I searched a lot and stopped so this chat does not fill up. This is what I have so far. Tell me what to look into next.",
                    );
                    break;
                }
                if is_goal_cmd && goal_failures_in_a_row >= 12 {
                    let _ = update_goal_status(&inner, &req.chat_id, "paused");
                    stop_after_tools_reason = Some(
                        "This goal kept running into the same errors, so I paused it. Look at the last steps, fix what is in the way, then resume the goal.",
                    );
                    break;
                }
            }

            if let Some(guard_msg) = stop_after_tools_reason {
                turn.emit(json!({
                    "type": "delta",
                    "own": true,
                    "text": format!("\n\n{guard_msg}"),
                    "key": guard_msg,
                }));
                final_assistant_text.push_str(&format!("\n\n{guard_msg}"));
                completed_cleanly = true;
                break;
            }
        }
        if !completed_cleanly && !turn.turn_cancel.is_cancelled() {
            let cap_note = format!(
                "\n\nReached the {max_steps}-step turn limit. Send \"continue\" to keep going from here."
            );
            turn.emit(json!({
                "type": "delta",
                "own": true,
                "text": cap_note,
            }));
            final_assistant_text.push_str(&cap_note);
        }
        Ok(())
    }
    .await;

    // 7. End-of-turn deliverable sweep + folder claim release
    for deliv_frame in deliverable_tracker.sweep() {
        turn.emit(deliv_frame);
    }
    if req.workspace_path.is_dir() {
        inner
            .folder_claims
            .end(&req.workspace_path, &turn.request_id);
    }

    if let Err(err) = loop_result {
        if !turn.turn_cancel.is_cancelled() {
            let emsg = format!("{err:#}");
            turn.emit(json!({
                "type": "error",
                "message": emsg,
                "code": "turn-error",
            }));
            return Err(err);
        }
        finish_reason = "aborted".to_string();
    }

    // 8. If in `/plan` or `plan` mode, parse numbered plan steps and emit `plan` frame
    let cancelled = turn.turn_cancel.is_cancelled();
    if !cancelled
        && (is_plan_cmd || turn.mode.lock().as_str() == "plan")
        && !final_assistant_text.trim().is_empty()
    {
        if let Some(parsed_plan) =
            parse_numbered_plan(&final_assistant_text, &req.chat_id, &trimmed_msg)
        {
            inner
                .plans
                .lock()
                .insert(req.chat_id.clone(), parsed_plan.clone());
            inner.persist_plans();
            turn.emit(json!({ "type": "plan", "plan": parsed_plan }));
            (inner.on_hub_event)(
                "plan",
                json!({ "chatId": req.chat_id, "plan": parsed_plan }),
            );
        }
    }

    // 9. If `/research` completed, extract any markdown URLs as structured sources notice if present
    if !cancelled && is_research_cmd && !final_assistant_text.is_empty() {
        let sources = extract_markdown_sources(&final_assistant_text);
        if !sources.is_empty() {
            turn.emit(json!({
                "type": "sources",
                "sources": sources,
            }));
        }
    }

    // 10. Post-turn cache-safe Cognitive Memory consolidation (does not mutate prompt prefix!)
    if !cancelled && !final_assistant_text.trim().is_empty() {
        let ws_str = req.workspace_path.to_string_lossy().into_owned();
        let _ = inner.memory.consolidate_turn(
            &trimmed_msg,
            &final_assistant_text,
            &collected_tool_records,
            &ws_str,
        );
    }

    let duration_ms = turn.started_at.elapsed().as_millis() as u64;
    // Match `engine-speed.mjs` & `events.mjs:539-542`: answer speed is strictly total tokens generated
    // divided by total LLM decode time across all model requests in the turn (never dividing by tool
    // execution time, subagent waits, or prompt prefill TTFT).
    let computed_tps = if total_decode_tokens > 0 && total_decode_ms >= 10.0 {
        Some((((total_decode_tokens as f64) / (total_decode_ms / 1000.0)) * 10.0).round() / 10.0)
    } else if let Some(rtps) = last_tps.filter(|&v| v > 0.0) {
        Some((rtps * 10.0).round() / 10.0)
    } else if collected_tool_records.is_empty() && total_tokens_out > 0 {
        let decode_wall_ms = duration_ms.saturating_sub(first_ttft_ms.unwrap_or(0));
        if decode_wall_ms >= 50 {
            Some(
                (((total_tokens_out as f64) / ((decode_wall_ms as f64) / 1000.0)) * 10.0).round()
                    / 10.0,
            )
        } else {
            None
        }
    } else {
        None
    };
    let computed_prompt_tps = if total_prompt_read_tokens > 0 && total_prompt_ms > 0.0 {
        Some(
            (((total_prompt_read_tokens as f64) / (total_prompt_ms / 1000.0)) * 10.0).round()
                / 10.0,
        )
    } else {
        last_prompt_tps
    };

    let mut done_frame = json!({
        "type": "done",
        "finishReason": if cancelled { "aborted" } else { finish_reason.as_str() },
        "tokensIn": total_tokens_in,
        "tokensOut": total_tokens_out,
        "usageSource": if any_reported_usage { "reported" } else { "unavailable" },
        "durationMs": duration_ms,
        "ttftMs": first_ttft_ms,
        "tps": computed_tps,
        "model": req.endpoint.model_id,
        "contextMax": req.endpoint.context_max,
    });
    if let Some(ptps) = computed_prompt_tps {
        done_frame["promptTps"] = json!(ptps);
    }
    if let Some(ctx_tok) = last_context_tokens {
        done_frame["contextTokens"] = json!(ctx_tok);
    }
    if cancelled {
        done_frame["cancelled"] = Value::Bool(true);
    }
    turn.emit(done_frame.clone());
    Ok(done_frame)
}

fn update_goal_status(inner: &EngineInner, chat_id: &str, status: &str) -> Option<Value> {
    let mut goals = inner.goals.lock();
    let g = goals.get_mut(chat_id)?;
    g["status"] = json!(status);
    g["updatedAt"] = json!(now_ms());
    let cloned = g.clone();
    drop(goals);
    inner.persist_goals();
    (inner.on_hub_event)("goal", json!({ "chatId": chat_id, "goal": cloned }));
    Some(cloned)
}

// ---------------------------------------------------------------------------
// Single Tool Dispatcher (All Native, Memory, Browser, Subagent, Custom & MCP Tools)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
async fn dispatch_single_tool(
    inner: &Arc<EngineInner>,
    turn: &Arc<ActiveTurnHandle>,
    req: &AgentTurnRequest,
    tc: &ParsedToolCall,
    blocked_folders: &[String],
    custom_and_mcp: &ResolvedCustomAndMcp,
    discovered_by_name: &HashMap<String, DiscoveredMcpTool>,
    history_messages: &[Value],
    helper_slots: &Arc<Semaphore>,
    llm_slots: &Arc<Semaphore>,
) -> Result<crate::tools::ToolExecResult> {
    use crate::tools::ToolExecResult;

    match tc.name.as_str() {
        "bash" | "pwsh" => {
            exec_shell_tool(&req.workspace_path, &tc.args, &turn.turn_cancel).await
        }
        "read" => exec_read_tool(&req.workspace_path, &req.attached_files, &tc.args),
        "write" => exec_write_tool(&req.workspace_path, &tc.args),
        "edit" => exec_edit_tool(&req.workspace_path, &tc.args),
        "glob" => exec_glob_tool(&req.workspace_path, &tc.args, blocked_folders),
        "grep" => exec_grep_tool(&req.workspace_path, &tc.args, blocked_folders),
        "read_image" => exec_read_image_tool(
            &req.workspace_path,
            &req.attached_files,
            req.endpoint.vision,
            &tc.args,
        ),
        "working_directory" => Ok(ToolExecResult {
            text: format!("Working directory: {}", req.workspace_path.display()),
            ..Default::default()
        }),
        "present" => {
            let raw_p = tc
                .args
                .get("file_path")
                .or_else(|| tc.args.get("path"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if raw_p.is_empty() {
                bail!("Missing `file_path` to present.");
            }
            let target = resolve_workspace_path(&req.workspace_path, raw_p);
            if !target.exists() {
                bail!("Cannot present '{}': file does not exist.", target.display());
            }
            Ok(ToolExecResult {
                text: format!("Presented {} to the user.", target.display()),
                deliverable_path: Some(target),
                ..Default::default()
            })
        }
        "todo_write" => {
            let todos = tc
                .args
                .get("todos")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            if let Some(sess) = inner.sessions.lock().get_mut(&req.chat_id) {
                sess.todos = todos.clone();
            }
            turn.emit(json!({
                "type": "todos",
                "todos": todos,
            }));
            let mut summary = Vec::new();
            for t in &todos {
                let status = t
                    .get("status")
                    .and_then(Value::as_str)
                    .unwrap_or("pending");
                let content = t
                    .get("content")
                    .or_else(|| t.get("title"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if !content.is_empty() {
                    summary.push(format!("- [{status}] {content}"));
                }
            }
            Ok(ToolExecResult {
                text: if summary.is_empty() {
                    "Cleared to-do list.".to_string()
                } else {
                    format!("Updated checklist ({} items):\n{}", summary.len(), summary.join("\n"))
                },
                ..Default::default()
            })
        }
        "ask_user" | "ask_user_question" => {
            let questions = parse_user_questions(&tc.args);
            if questions.is_empty() {
                bail!("Provide at least one question with `id` and `question` text.");
            }
            turn.emit(json!({
                "type": "user-question",
                "chatId": req.chat_id,
                "requestId": turn.request_id,
                "callId": tc.id,
                "questions": questions,
            }));
            turn.emit(json!({
                "type": "agent-question",
                "chatId": req.chat_id,
                "requestId": turn.request_id,
                "callId": tc.id,
                "questions": questions,
            }));
            turn.emit_status("waiting", "user-question", "Waiting for your answer…");

            let (tx, rx) = oneshot::channel::<String>();
            turn.questions.lock().insert(
                tc.id.clone(),
                PendingQuestionEntry {
                    call_id: tc.id.clone(),
                    chat_id: req.chat_id.clone(),
                    request_id: turn.request_id.clone(),
                    questions,
                    created_at: now_ms(),
                    tx: Some(tx),
                },
            );

            let answer_text = tokio::select! {
                res = rx => res.unwrap_or_else(|_| "Question cancelled.".to_string()),
                _ = turn.turn_cancel.cancelled() => bail!("Turn stopped while waiting for answer."),
            };
            turn.questions.lock().remove(&tc.id);
            Ok(ToolExecResult {
                text: answer_text,
                ..Default::default()
            })
        }
        "load_tools" => {
            let group = tc
                .args
                .get("group")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let msg = inner.ram_rag.activate_tool_group(&req.chat_id, group)?;
            Ok(ToolExecResult {
                text: msg,
                ..Default::default()
            })
        }
        "skill" => {
            let text = exec_skill_tool(
                req.skills_dir.as_deref(),
                &req.workspace_path,
                &tc.args,
            )?;
            Ok(ToolExecResult {
                text,
                ..Default::default()
            })
        }
        "current_time" => Ok(ToolExecResult {
            text: exec_current_time_tool(req.client_time_zone.as_deref()),
            ..Default::default()
        }),
        RECALL_TOOL_NAME => {
            let query = tc.args.get("query").and_then(Value::as_str);
            let chunk_id = tc.args.get("chunk_id");
            let part = tc
                .args
                .get("part")
                .and_then(Value::as_u64)
                .map(|n| n as usize);
            let limit = tc
                .args
                .get("limit")
                .and_then(Value::as_u64)
                .map(|n| n as usize);
            let text = inner
                .ram_rag
                .recall(&req.chat_id, query, chunk_id, part, limit)?;
            Ok(ToolExecResult {
                text,
                ..Default::default()
            })
        }
        "get_goal" => {
            let g = inner
                .goals
                .lock()
                .get(&req.chat_id)
                .cloned()
                .unwrap_or(Value::Null);
            let text = if g.is_null() {
                "No active goal is set for this conversation.".to_string()
            } else {
                format!("Current goal:\n{}", serde_json::to_string_pretty(&g)?)
            };
            Ok(ToolExecResult {
                text,
                ..Default::default()
            })
        }
        "create_goal" => {
            let objective = tc
                .args
                .get("objective")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            if objective.is_empty() {
                bail!("Missing `objective` for `create_goal`.");
            }
            let milestones = tc
                .args
                .get("milestones")
                .cloned()
                .unwrap_or_else(|| json!([]));
            let g = json!({
                "id": format!("goal-{}", &Uuid::new_v4().simple().to_string()[..10]),
                "chatId": req.chat_id,
                "objective": objective,
                "milestones": milestones,
                "status": "active",
                "createdAt": now_ms(),
                "updatedAt": now_ms(),
            });
            inner.goals.lock().insert(req.chat_id.clone(), g.clone());
            inner.persist_goals();
            turn.emit(json!({ "type": "goal", "goal": g }));
            (inner.on_hub_event)("goal", json!({ "chatId": req.chat_id, "goal": g }));
            Ok(ToolExecResult {
                text: format!("Created active goal: {objective}"),
                ..Default::default()
            })
        }
        "update_goal" => {
            let mut goals = inner.goals.lock();
            let Some(g) = goals.get_mut(&req.chat_id) else {
                bail!("No goal exists for this chat yet; call `create_goal` first.");
            };
            if let Some(obj) = tc
                .args
                .get("objective")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                g["objective"] = json!(obj);
            }
            if let Some(st) = tc
                .args
                .get("status")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                g["status"] = json!(st);
            }
            if let Some(note) = tc.args.get("note").and_then(Value::as_str) {
                g["note"] = json!(note);
            }
            g["updatedAt"] = json!(now_ms());
            let out = g.clone();
            drop(goals);
            inner.persist_goals();
            turn.emit(json!({ "type": "goal", "goal": out }));
            (inner.on_hub_event)("goal", json!({ "chatId": req.chat_id, "goal": out }));
            Ok(ToolExecResult {
                text: format!("Updated goal status to '{}'.", out["status"].as_str().unwrap_or("active")),
                ..Default::default()
            })
        }
        "web_search" => {
            let query = tc
                .args
                .get("query")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let limit = tc
                .args
                .get("limit")
                .and_then(Value::as_u64)
                .unwrap_or(6) as usize;
            let res = inner.web.search(query, limit, &req.tools_settings).await?;
            Ok(ToolExecResult {
                text: WebClient::format_search_output(query, &res),
                ..Default::default()
            })
        }
        "web_fetch" => {
            let url = tc
                .args
                .get("url")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let max_chars = tc
                .args
                .get("max_chars")
                .and_then(Value::as_u64)
                .map(|n| n as usize);
            let text = inner.web.fetch_url(url, max_chars).await?;
            Ok(ToolExecResult {
                text,
                ..Default::default()
            })
        }
        "memory_remember" | "memory_recall" | "memory_list" | "memory_forget"
        | "workspace_search"
            =>
        {
            let text = inner.memory.execute_tool(
                &tc.name,
                &tc.args,
                &req.workspace_path,
                blocked_folders,
            )?;
            Ok(ToolExecResult {
                text,
                ..Default::default()
            })
        }
        name if name.starts_with("mcp__strata-memory__") => {
            let text = inner.memory.execute_tool(
                name,
                &tc.args,
                &req.workspace_path,
                blocked_folders,
            )?;
            Ok(ToolExecResult {
                text,
                ..Default::default()
            })
        }
        name if name.starts_with("browser_")
            || name.starts_with("mcp__strata-visual-browser__")
            || name.starts_with("mcp__browser__") =>
        {
            let host_port = req
                .tools_settings
                .get("hostPort")
                .and_then(Value::as_u64)
                .map(|p| p as u16);
            let forbidden_ports: Vec<u16> = req
                .tools_settings
                .get("forbiddenPorts")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_u64().and_then(|n| u16::try_from(n).ok()))
                        .collect()
                })
                .unwrap_or_default();
            let mode_now = turn.mode.lock().clone();
            let out = inner
                .browser
                .execute_tool(
                    &req.chat_id,
                    name,
                    &tc.args,
                    Some(req.workspace_path.as_path()),
                    &mode_now,
                    history_messages,
                    &req.tools_settings,
                    host_port,
                    &forbidden_ports,
                )
                .await?;
            let text = out
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or("Done.")
                .to_string();
            let frame_opt = if name.ends_with("browser_inspect_design") {
                out.get("llmFrame")
                    .or_else(|| out.get("frame"))
                    .and_then(Value::as_str)
                    .map(ToString::to_string)
            } else {
                None
            };
            Ok(ToolExecResult {
                text,
                browser_frame_url: frame_opt,
                ..Default::default()
            })
        }
        "subagent" => {
            run_bounded_subagent(
                inner,
                turn,
                req,
                &tc.args,
                blocked_folders,
                helper_slots,
                llm_slots,
            )
            .await
        }
        "list_agents" => {
            let list: Vec<Value> = inner
                .helpers
                .lock()
                .get(&req.chat_id)
                .map(|m| m.values().map(HelperHandle::to_public).collect())
                .unwrap_or_default();
            let text = if list.is_empty() {
                "No helper subagents have been spawned in this conversation.".to_string()
            } else {
                serde_json::to_string_pretty(&list)?
            };
            Ok(ToolExecResult {
                text,
                ..Default::default()
            })
        }
        "send_message" => {
            let aid = tc
                .args
                .get("agent_id")
                .or_else(|| tc.args.get("helper_id"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let msg = tc
                .args
                .get("message")
                .or_else(|| tc.args.get("text"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let mut helpers = inner.helpers.lock();
            let Some(h) = helpers.get_mut(&req.chat_id).and_then(|m| m.get_mut(aid)) else {
                bail!("Helper '{aid}' not found.");
            };
            if !h.is_busy() {
                bail!("Helper '{aid}' has already finished ({}).", h.status);
            }
            h.inbox.push(msg.to_string());
            Ok(ToolExecResult {
                text: format!("Queued message for helper {aid}."),
                ..Default::default()
            })
        }
        name => {
            if let Some(inst) = custom_and_mcp.instructions.get(name) {
                return Ok(ToolExecResult {
                    text: inst.text.clone(),
                    ..Default::default()
                });
            }
            if let Some(cmd_tool) = custom_and_mcp.commands.get(name) {
                let text =
                    run_custom_command_tool(cmd_tool, &tc.args, &req.workspace_path).await?;
                return Ok(ToolExecResult {
                    text,
                    ..Default::default()
                });
            }
            if let Some(mcp_tool) = discovered_by_name.get(name) {
                let text = inner.mcp.call_tool(mcp_tool, &tc.args).await?;
                return Ok(ToolExecResult {
                    text,
                    ..Default::default()
                });
            }
            bail!("Tool '{name}' is not available.")
        }
    }
}

// ---------------------------------------------------------------------------
// Compaction & Rolling Token Summarization Policy
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct CompactionPolicy {
    ram_rag_budget: Option<usize>,
    threshold_tokens: usize,
    retain_tokens: usize,
    subagent_ram_rag_budget: Option<usize>,
    subagent_threshold_tokens: usize,
    subagent_retain_tokens: usize,
    optimizer_enabled: bool,
    optimizer_base_url: String,
    optimizer_model: String,
    optimizer_timeout_ms: u64,
}

impl CompactionPolicy {
    fn from_settings(settings: &Value, context_max: usize) -> Self {
        let rr_enabled = settings
            .pointer("/ramRag/enabled")
            .or_else(|| settings.pointer("/choice/ramRagEnabled"))
            .and_then(Value::as_bool)
            .unwrap_or(true);

        let raw_rr_tokens = settings
            .get("maxActiveTokens")
            .or_else(|| settings.pointer("/ramRag/activeTokens"))
            .or_else(|| settings.pointer("/choice/ramRagActiveTokens"))
            .and_then(Value::as_i64);

        let ram_rag_budget = if !rr_enabled || raw_rr_tokens == Some(0) {
            Some(0)
        } else {
            raw_rr_tokens.filter(|&n| n > 0).map(|n| n as usize)
        };

        let ctx = if context_max > 0 { context_max } else { 65_536 };
        let ratio = settings
            .pointer("/effective/thresholdRatio")
            .or_else(|| settings.get("thresholdRatio"))
            .and_then(Value::as_f64)
            .filter(|r| (0.1..=0.99).contains(r))
            .unwrap_or(0.8);
        let headroom_frac = settings
            .pointer("/effective/headroomFraction")
            .or_else(|| settings.get("headroomFraction"))
            .and_then(Value::as_f64)
            .filter(|h| (0.0..=0.5).contains(h))
            .unwrap_or(0.05);

        let out_budget = ((ctx as f64 * 0.15).floor() as usize).clamp(2_048, 16_384);
        let room = ctx.saturating_sub(out_budget).max(2_048);
        let headroom = ((room as f64 * headroom_frac).floor() as usize).clamp(256, 32_768);
        let computed_thresh = ((ctx as f64 * ratio)
            .min(room.saturating_sub(headroom) as f64)
            .floor() as usize)
            .max(2_048);

        let threshold_tokens = settings
            .pointer("/model/thresholdTokens")
            .or_else(|| settings.get("thresholdTokens"))
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or(computed_thresh)
            .max(2_048);

        let retain_tokens = settings
            .pointer("/model/retainTokens")
            .or_else(|| settings.get("retainTokens"))
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or_else(|| ((room as f64 * 0.16).floor() as usize).clamp(1_024, 16_384))
            .min(threshold_tokens.saturating_sub(512).max(512));

        // Subagents work on a single delegated subtask, so they keep a compact active window
        // and summarize proactively before prompts can snowball.
        let resolved_parent = resolve_active_budget(ctx, ram_rag_budget)
            .unwrap_or(DEFAULT_MAX_ACTIVE_TOKENS);
        let sub_budget = resolved_parent
            .min(10_240)
            .min(((ctx as f64 * 0.45).floor() as usize).max(2_048));
        let subagent_ram_rag_budget = Some(sub_budget);
        let subagent_threshold_tokens = settings
            .get("subagentThresholdTokens")
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .unwrap_or_else(|| ((sub_budget as f64 * 0.75).floor() as usize).clamp(2_048, 7_680));
        let subagent_retain_tokens = ((subagent_threshold_tokens as f64 * 0.25).floor() as usize)
            .clamp(600, 2_048);

        let opt = settings.get("contextOptimizer").unwrap_or(&Value::Null);
        let optimizer_enabled = opt.get("enabled").and_then(Value::as_bool).unwrap_or(false);
        let optimizer_base_url = opt
            .get("baseUrl")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let optimizer_model = opt
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let optimizer_timeout_ms = opt
            .get("timeoutMs")
            .and_then(Value::as_u64)
            .unwrap_or(15_000)
            .clamp(1_000, 60_000);

        Self {
            ram_rag_budget,
            threshold_tokens,
            retain_tokens,
            subagent_ram_rag_budget,
            subagent_threshold_tokens,
            subagent_retain_tokens,
            optimizer_enabled: optimizer_enabled
                && !optimizer_base_url.is_empty()
                && !optimizer_model.is_empty(),
            optimizer_base_url,
            optimizer_model,
            optimizer_timeout_ms,
        }
    }
}

fn make_silent_turn_handle(session_id: &str, cancel: CancelToken) -> Arc<ActiveTurnHandle> {
    Arc::new(ActiveTurnHandle {
        chat_id: session_id.to_string(),
        session_id: session_id.to_string(),
        request_id: format!("sum-{}", &Uuid::new_v4().simple().to_string()[..8]),
        mode: Mutex::new("plan".to_string()),
        turn_cancel: cancel,
        stopping: AtomicBool::new(false),
        wake: AtomicBool::new(false),
        done: AtomicBool::new(false),
        done_notify: Notify::new(),
        ring: Mutex::new(TurnFrameRing::new()),
        approvals: Mutex::new(HashMap::new()),
        questions: Mutex::new(HashMap::new()),
        steer_inbox: Mutex::new(Vec::new()),
        active_live_steer: Mutex::new(None),
        status_seq: AtomicU64::new(0),
        started_at: Instant::now(),
    })
}

async fn generate_llm_summary(
    http: &Client,
    session_header_id: &str,
    endpoint: &AgentEndpoint,
    policy: &CompactionPolicy,
    task_goal: &str,
    digest: &SummarizationDigest,
    cancel: &CancelToken,
) -> Option<String> {
    let mut sum_endpoint = endpoint.clone();
    if policy.optimizer_enabled {
        sum_endpoint.base_url = policy.optimizer_base_url.clone();
        sum_endpoint.model_id = policy.optimizer_model.clone();
        sum_endpoint.protocol = "openai-chat".to_string();
        sum_endpoint.api_key = String::new();
        sum_endpoint.remote_model = false;
    }
    sum_endpoint.reasoning_effort = Some("none".to_string());
    sum_endpoint.reasoning_budget_tokens = None;

    let mut extra = sum_endpoint
        .extra_sampling
        .as_object()
        .cloned()
        .unwrap_or_default();
    extra.insert("max_tokens".to_string(), json!(480));
    sum_endpoint.extra_sampling = Value::Object(extra);

    let mut user_sections = vec![format!("Task objective: {}", clip_str(task_goal, 600))];
    if let Some(ref prev) = digest.prior_summary {
        user_sections.push(format!("Existing progress summary:\n{prev}"));
    }
    if !digest.transcript.is_empty() {
        user_sections.push(format!("Recent completed steps:\n{}", digest.transcript));
    }

    let sum_messages = vec![
        json!({
            "role": "system",
            "content": "Summarize the completed agent steps concisely so work can continue with minimal context tokens. Preserve: (1) objective, (2) verified findings, facts, exact file paths, line numbers, and citations, (3) files or queries already checked so they are not repeated, and (4) remaining items to verify. Output concise bullet points only, under 260 words."
        }),
        json!({
            "role": "user",
            "content": user_sections.join("\n\n"),
        }),
    ];

    let sum_session = format!("{session_header_id}:sum");
    let silent_turn = make_silent_turn_handle(&sum_session, cancel.clone());
    let timeout_ms = if policy.optimizer_enabled {
        policy.optimizer_timeout_ms
    } else {
        20_000
    };

    let step = tokio::time::timeout(
        Duration::from_millis(timeout_ms),
        stream_llm_step(
            http,
            &sum_session,
            &sum_endpoint,
            &sum_messages,
            &[],
            false,
            StepStatsCarry::default(),
            &silent_turn,
        ),
    )
    .await
    .ok()?
    .ok()?;

    let (cleaned, _, _, _) = extract_inline_thoughts_and_tool_calls(&step.content);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(clip_str(trimmed, 1_800))
    }
}

#[allow(clippy::too_many_arguments)]
async fn summarize_and_compact_context(
    inner: &EngineInner,
    rag_chat_id: &str,
    messages: &mut Vec<Value>,
    task_goal: &str,
    retain_tail_tokens: usize,
    endpoint: &AgentEndpoint,
    policy: &CompactionPolicy,
    cancel: &CancelToken,
) -> Result<Option<crate::ram_rag::CompactOutcome>> {
    let Some(digest) = prepare_summarization_digest(messages, retain_tail_tokens) else {
        return Ok(None);
    };
    let llm_summary = generate_llm_summary(
        &inner.http,
        rag_chat_id,
        endpoint,
        policy,
        task_goal,
        &digest,
        cancel,
    )
    .await;
    if cancel.is_cancelled() {
        return Ok(None);
    }
    inner.ram_rag.apply_summarization_prune(
        rag_chat_id,
        messages,
        task_goal,
        retain_tail_tokens,
        llm_summary.as_deref(),
    )
}

// ---------------------------------------------------------------------------
// Bounded Subagent Runner (`subagent` tool + `helper_state` / `stop_helper`)
// ---------------------------------------------------------------------------

struct SubagentArchiveCleanup<'a> {
    ram_rag: &'a RamRagManager,
    rag_id: String,
}

impl Drop for SubagentArchiveCleanup<'_> {
    fn drop(&mut self) {
        self.ram_rag.forget(&self.rag_id);
    }
}

fn emit_helper_update(
    inner: &EngineInner,
    parent_turn: &ActiveTurnHandle,
    chat_id: &str,
    helper_id: &str,
    mutate: impl FnOnce(&mut HelperHandle),
) {
    let pub_opt = {
        let mut helpers = inner.helpers.lock();
        helpers
            .get_mut(chat_id)
            .and_then(|m| m.get_mut(helper_id))
            .map(|h| {
                mutate(h);
                h.updated_at = now_ms();
                h.to_public()
            })
    };
    if let Some(p) = pub_opt {
        parent_turn.emit(json!({ "type": "agent", "agent": p.clone() }));
        (inner.on_hub_event)(
            "agent",
            json!({ "sessionId": chat_id, "agent": p }),
        );
    }
}

fn helper_step_target(name: &str, args: &Value) -> String {
    for key in ["file_path", "path", "pattern", "query", "url", "command"] {
        if let Some(s) = args.get(key).and_then(Value::as_str).map(str::trim) {
            if !s.is_empty() {
                return clip_str(s, 120);
            }
        }
    }
    name.to_string()
}

fn is_parallel_safe_subagent_tool(name: &str) -> bool {
    matches!(
        name,
        "read"
            | "glob"
            | "grep"
            | "working_directory"
            | "workspace_search"
            | "memory_recall"
            | "web_search"
            | "web_fetch"
            | RECALL_TOOL_NAME
    )
}

async fn acquire_subagent_llm_slot(
    llm_slots: &Arc<Semaphore>,
    parent_cancel: &CancelToken,
    helper_cancel: &CancelToken,
) -> Result<tokio::sync::OwnedSemaphorePermit> {
    tokio::select! {
        p = llm_slots.clone().acquire_owned() => p.context("LLM slot semaphore closed"),
        _ = parent_cancel.cancelled() => bail!("Parent turn cancelled"),
        _ = helper_cancel.cancelled() => bail!("Helper stopped"),
    }
}

fn make_live_subagent_turn_handle(
    session_id: &str,
    cancel: CancelToken,
    inner: Arc<EngineInner>,
    parent_turn: Arc<ActiveTurnHandle>,
    chat_id: String,
    helper_id: String,
    base_tokens: Arc<AtomicU64>,
) -> Arc<ActiveTurnHandle> {
    let handle = make_silent_turn_handle(session_id, cancel);
    let streamed_chars = Arc::new(AtomicU64::new(0));
    let reported_step_toks = Arc::new(AtomicU64::new(0));
    let last_emit_ms = Arc::new(AtomicU64::new(0));
    let sink: AgentFrameSink = Arc::new(move |frame: Value| {
        let ftype = frame.get("type").and_then(Value::as_str).unwrap_or("");
        let (phase_desc, added_chars) = match ftype {
            "reasoning" | "thought" => (
                Some("Thinking…"),
                frame
                    .get("text")
                    .and_then(Value::as_str)
                    .map(|s| s.len() as u64)
                    .unwrap_or(0),
            ),
            "delta" => (
                Some("Writing…"),
                frame
                    .get("text")
                    .and_then(Value::as_str)
                    .map(|s| s.len() as u64)
                    .unwrap_or(0),
            ),
            "stats" => {
                if let Some(tout) = frame.get("tokensOut").and_then(Value::as_u64) {
                    reported_step_toks.fetch_max(tout, Ordering::Relaxed);
                }
                (None, 0)
            }
            "status" => (
                frame
                    .get("text")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty()),
                0,
            ),
            _ => return,
        };
        let total_chars = streamed_chars.fetch_add(added_chars, Ordering::Relaxed) + added_chars;
        let now = now_ms();
        let prev = last_emit_ms.load(Ordering::Relaxed);
        if now.saturating_sub(prev) < 250 {
            return;
        }
        last_emit_ms.store(now, Ordering::Relaxed);
        let approx_out_toks = (total_chars / 4).max(reported_step_toks.load(Ordering::Relaxed));
        let base = base_tokens.load(Ordering::Relaxed);
        let desc_owned = phase_desc.map(str::to_string);
        emit_helper_update(&inner, &parent_turn, &chat_id, &helper_id, |h| {
            if base + approx_out_toks > h.tokens {
                h.tokens = base + approx_out_toks;
            }
            if let Some(d) = desc_owned {
                h.description = d;
            }
        });
    });
    let _ = handle.ring.lock().subscribe(sink);
    handle
}

async fn exec_subagent_single_tool(
    inner: &EngineInner,
    parent_req: &AgentTurnRequest,
    sub_session_header: &str,
    c: &ParsedToolCall,
    blocked_folders: &[String],
    read_only: bool,
    allow_web_search: bool,
    allow_web_fetch: bool,
    helper_cancel: &CancelToken,
) -> String {
    match c.name.as_str() {
        "read" => exec_read_tool(&parent_req.workspace_path, &parent_req.attached_files, &c.args)
            .map(|r| r.text),
        "glob" => {
            exec_glob_tool(&parent_req.workspace_path, &c.args, blocked_folders).map(|r| r.text)
        }
        "grep" => {
            exec_grep_tool(&parent_req.workspace_path, &c.args, blocked_folders).map(|r| r.text)
        }
        "working_directory" => Ok(format!(
            "Working directory: {}",
            parent_req.workspace_path.display()
        )),
        "write" if !read_only => exec_write_tool(&parent_req.workspace_path, &c.args).map(|r| r.text),
        "edit" if !read_only => exec_edit_tool(&parent_req.workspace_path, &c.args).map(|r| r.text),
        "bash" | "pwsh" if !read_only => {
            exec_shell_tool(&parent_req.workspace_path, &c.args, helper_cancel)
                .await
                .map(|r| r.text)
        }
        "workspace_search" | "memory_recall" => inner.memory.execute_tool(
            &c.name,
            &c.args,
            &parent_req.workspace_path,
            blocked_folders,
        ),
        "web_search" if allow_web_search => {
            let q = c.args.get("query").and_then(Value::as_str).unwrap_or("").trim();
            let lim = c.args.get("limit").and_then(Value::as_u64).unwrap_or(5) as usize;
            inner
                .web
                .search(q, lim, &parent_req.tools_settings)
                .await
                .map(|r| WebClient::format_search_output(q, &r))
        }
        "web_fetch" if allow_web_fetch => {
            let u = c.args.get("url").and_then(Value::as_str).unwrap_or("").trim();
            let mc = c
                .args
                .get("max_chars")
                .and_then(Value::as_u64)
                .map(|n| (n as usize).min(10_000))
                .or(Some(8_000));
            inner.web.fetch_url(u, mc).await
        }
        RECALL_TOOL_NAME => {
            let query = c.args.get("query").and_then(Value::as_str);
            let chunk_id = c.args.get("chunk_id");
            let part = c
                .args
                .get("part")
                .and_then(Value::as_u64)
                .map(|n| n as usize);
            let limit = c
                .args
                .get("limit")
                .and_then(Value::as_u64)
                .map(|n| n as usize);
            inner
                .ram_rag
                .recall(sub_session_header, query, chunk_id, part, limit)
        }
        _ => Err(anyhow::anyhow!("Tool '{}' not available in helper.", c.name)),
    }
    .unwrap_or_else(|e| format!("Error: {e:#}"))
}

async fn run_bounded_subagent(
    inner: &Arc<EngineInner>,
    parent_turn: &Arc<ActiveTurnHandle>,
    parent_req: &AgentTurnRequest,
    args: &Value,
    blocked_folders: &[String],
    slots: &Arc<Semaphore>,
    llm_slots: &Arc<Semaphore>,
) -> Result<crate::tools::ToolExecResult> {
    let prompt = args
        .get("prompt")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if prompt.is_empty() {
        bail!("Missing `prompt` for `subagent`.");
    }
    let helper_name = args
        .get("description")
        .or_else(|| args.get("name"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Helper subagent")
        .to_string();
    let read_only = args
        .get("read_only")
        .and_then(Value::as_bool)
        .unwrap_or(true)
        || parent_turn.mode.lock().as_str() != "bypass";

    let helper_id = format!("hlp-{}", &Uuid::new_v4().simple().to_string()[..10]);
    let helper_cancel = CancelToken::new();
    let done_notify = Arc::new(Notify::new());
    let created_ts = now_ms();

    // Try acquiring a parallel subagent slot immediately (`MAX_PARALLEL_SUBAGENTS = 8`) so spawned
    // helpers enter `status = "working"` ("Em andamento") right away without flashing "Queued…".
    let immediate_permit = slots.clone().try_acquire_owned().ok();
    let started_working = immediate_permit.is_some();

    let public_start = {
        let handle = HelperHandle {
            id: helper_id.clone(),
            chat_id: parent_req.chat_id.clone(),
            name: helper_name.clone(),
            description: if started_working {
                "Starting…".to_string()
            } else {
                "Queued…".to_string()
            },
            status: if started_working {
                "working".to_string()
            } else {
                "queued".to_string()
            },
            started_at: created_ts,
            work_started_at: started_working.then_some(created_ts),
            finished_at: None,
            updated_at: created_ts,
            tokens: 0,
            compactions: 0,
            summary: None,
            steps: Vec::new(),
            replies: Vec::new(),
            inbox: Vec::new(),
            cancel: helper_cancel.clone(),
            done_notify: done_notify.clone(),
        };
        let pub_val = handle.to_public();
        inner
            .helpers
            .lock()
            .entry(parent_req.chat_id.clone())
            .or_default()
            .insert(helper_id.clone(), handle);
        pub_val
    };
    parent_turn.emit(json!({ "type": "agent", "agent": public_start.clone() }));
    (inner.on_hub_event)(
        "agent",
        json!({ "sessionId": parent_req.chat_id, "agent": public_start }),
    );

    let permit = match immediate_permit {
        Some(p) => p,
        None => {
            let p = tokio::select! {
                p = slots.clone().acquire_owned() => p.context("Helper semaphore closed")?,
                _ = parent_turn.turn_cancel.cancelled() => {
                    emit_helper_update(inner, parent_turn, &parent_req.chat_id, &helper_id, |h| {
                        h.mark_finished("cancelled", Some("Stopped.".to_string()));
                    });
                    done_notify.notify_waiters();
                    bail!("Parent turn cancelled")
                }
                _ = helper_cancel.cancelled() => {
                    emit_helper_update(inner, parent_turn, &parent_req.chat_id, &helper_id, |h| {
                        h.mark_finished("cancelled", Some("Stopped.".to_string()));
                    });
                    done_notify.notify_waiters();
                    bail!("Helper stopped")
                }
            };
            emit_helper_update(inner, parent_turn, &parent_req.chat_id, &helper_id, |h| {
                h.status = "working".to_string();
                h.work_started_at = Some(now_ms());
                h.description = "Starting…".to_string();
            });
            p
        }
    };

    let sub_session_header = format!("{}:sub:{helper_id}", parent_req.chat_id);
    let _archive_cleanup = SubagentArchiveCleanup {
        ram_rag: &inner.ram_rag,
        rag_id: sub_session_header.clone(),
    };

    let compaction_policy = CompactionPolicy::from_settings(
        &parent_req.compaction_settings,
        parent_req.endpoint.context_max,
    );

    let web_approved = inner
        .sessions
        .lock()
        .get(&parent_req.chat_id)
        .map(|s| s.web_approved)
        .unwrap_or(false)
        || parent_req
            .tools_settings
            .get("webWithoutAsking")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        || parent_turn.mode.lock().as_str() == "bypass";
    let off_groups: HashSet<&str> = parent_req
        .tools_settings
        .get("off")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let allow_web_search = web_approved && !off_groups.contains("search");
    let allow_web_fetch = web_approved && !off_groups.contains("fetch");

    let sub_tools: Vec<Value> = build_native_tool_schemas(false)
        .into_iter()
        .filter(|t| {
            let name = t
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("");
            if name == RECALL_TOOL_NAME {
                return true;
            }
            if name == "web_search" {
                return allow_web_search;
            }
            if name == "web_fetch" {
                return allow_web_fetch;
            }
            if read_only {
                matches!(
                    name,
                    "read" | "glob" | "grep" | "working_directory" | "workspace_search" | "memory_recall"
                )
            } else {
                matches!(
                    name,
                    "read" | "write" | "edit" | "glob" | "grep" | "bash" | "pwsh" | "workspace_search" | "memory_recall"
                )
            }
        })
        .collect();

    let sub_schema_map: HashMap<String, Value> = sub_tools
        .iter()
        .filter_map(|t| {
            let n = t
                .get("function")
                .unwrap_or(t)
                .get("name")
                .and_then(Value::as_str)?;
            Some((n.to_string(), t.clone()))
        })
        .collect();
    let sub_tool_tokens = estimate_tools(&sub_tools);

    let mut sub_messages = vec![
        json!({
            "role": "system",
            "content": format!(
                "You are a focused PolyStrata helper subagent working in `{}`.\n\
                 - Complete the delegated task concisely and return concrete findings with exact file paths, line numbers, or citations.\n\
                 - When older steps are compacted into `[RAM-RAG Archive Checkpoint ...]`, do NOT repeat already-checked files or queries; use `context_recall` if you need exact earlier excerpts.",
                parent_req.workspace_path.display()
            )
        }),
        json!({
            "role": "user",
            "content": prompt,
        }),
    ];

    // Use concise thinking effort on local subagent tool loops so helpers don't burn thousands of
    // deliberation tokens before every read/search tool call.
    let mut sub_endpoint = parent_req.endpoint.clone();
    if !sub_endpoint.remote_model {
        let cur_eff = sub_endpoint
            .reasoning_effort
            .as_deref()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if cur_eff.is_empty() || cur_eff == "medium" {
            sub_endpoint.reasoning_effort = Some("low".to_string());
        }
        if sub_endpoint.reasoning_budget_tokens.is_none() {
            sub_endpoint.reasoning_budget_tokens = Some(1536);
        }
    }

    let live_base_tokens = Arc::new(AtomicU64::new(0));

    let work = async {
        let mut final_reply = String::new();
        for sub_step_idx in 0..MAX_STEPS_NORMAL {
            if parent_turn.turn_cancel.is_cancelled() || helper_cancel.is_cancelled() {
                bail!("Helper stopped.");
            }
            // Drain any messages sent via `message_helper` or `send_message`
            let notes: Vec<String> = inner
                .helpers
                .lock()
                .get_mut(&parent_req.chat_id)
                .and_then(|m| m.get_mut(&helper_id))
                .map(|h| h.inbox.drain(..).collect())
                .unwrap_or_default();
            for n in notes {
                sub_messages.push(json!({ "role": "user", "content": n }));
            }

            // 1. Strip stale reasoning from older steps & project active RAM-RAG window
            strip_stale_reasoning(&mut sub_messages);
            let mut projected = inner.ram_rag.project_active_window(
                &sub_session_header,
                &sub_messages,
                parent_req.endpoint.context_max,
                sub_tool_tokens,
                1.0,
                compaction_policy.subagent_ram_rag_budget,
            )?;

            // 2. Summarize and physically prune `sub_messages` whenever context crosses threshold
            let raw_msg_tokens: usize =
                sub_messages.iter().map(estimate_message).sum::<usize>() + sub_tool_tokens;
            if projected.active_tokens >= compaction_policy.subagent_threshold_tokens
                || raw_msg_tokens >= compaction_policy.subagent_threshold_tokens
                || projected.rolled_over
            {
                emit_helper_update(inner, parent_turn, &parent_req.chat_id, &helper_id, |h| {
                    h.description = "Summarizing context…".to_string();
                });
                let sum_permit = acquire_subagent_llm_slot(
                    llm_slots,
                    &parent_turn.turn_cancel,
                    &helper_cancel,
                )
                .await?;
                let sum_res = summarize_and_compact_context(
                    inner,
                    &sub_session_header,
                    &mut sub_messages,
                    prompt,
                    compaction_policy.subagent_retain_tokens,
                    &parent_req.endpoint,
                    &compaction_policy,
                    &helper_cancel,
                )
                .await;
                drop(sum_permit);
                if let Some(comp) = sum_res? {
                    projected = inner.ram_rag.project_active_window(
                        &sub_session_header,
                        &sub_messages,
                        parent_req.endpoint.context_max,
                        sub_tool_tokens,
                        1.0,
                        compaction_policy.subagent_ram_rag_budget,
                    )?;
                    emit_helper_update(inner, parent_turn, &parent_req.chat_id, &helper_id, |h| {
                        h.compactions += 1;
                        h.tokens = projected.active_tokens as u64;
                        h.description = format!(
                            "Context summarized ({} -> {} tok)",
                            comp.source_tokens, projected.active_tokens
                        );
                        h.push_step(json!({
                            "verb": "Summarized context",
                            "target": format!("{} -> {} tok", comp.source_tokens, projected.active_tokens),
                        }));
                    });
                }
            }

            live_base_tokens.store(projected.active_tokens as u64, Ordering::Relaxed);

            // Acquire an active LLM inference slot ONLY for this single generation step, releasing
            // it immediately afterwards so sibling subagents interleave GPU steps with parallel tools.
            let llm_permit = match llm_slots.clone().try_acquire_owned() {
                Ok(p) => p,
                Err(_) => {
                    emit_helper_update(inner, parent_turn, &parent_req.chat_id, &helper_id, |h| {
                        if h.tokens == 0 {
                            h.tokens = projected.active_tokens as u64;
                        }
                        h.description = "Waiting for model turn…".to_string();
                    });
                    acquire_subagent_llm_slot(
                        llm_slots,
                        &parent_turn.turn_cancel,
                        &helper_cancel,
                    )
                    .await?
                }
            };

            emit_helper_update(inner, parent_turn, &parent_req.chat_id, &helper_id, |h| {
                if h.tokens == 0 {
                    h.tokens = projected.active_tokens as u64;
                }
                h.description = "Thinking…".to_string();
            });

            let sub_live_turn = make_live_subagent_turn_handle(
                &sub_session_header,
                helper_cancel.clone(),
                Arc::clone(inner),
                Arc::clone(parent_turn),
                parent_req.chat_id.clone(),
                helper_id.clone(),
                Arc::clone(&live_base_tokens),
            );

            let step_res = stream_llm_step(
                &inner.http,
                &sub_session_header,
                &sub_endpoint,
                &projected.messages,
                &sub_tools,
                sub_step_idx == 0 && !sub_endpoint.remote_model && !sub_tools.is_empty(),
                StepStatsCarry::default(),
                &sub_live_turn,
            )
            .await;
            drop(llm_permit);
            let mut step = step_res?;

            if parent_turn.turn_cancel.is_cancelled() || helper_cancel.is_cancelled() {
                bail!("Helper stopped.");
            }

            if step.tool_calls.is_empty() && !step.content.is_empty() {
                let (cleaned_content, extra_reasoning, inline_calls, _) =
                    extract_inline_thoughts_and_tool_calls(&step.content);
                if !extra_reasoning.is_empty() && step.reasoning.is_empty() {
                    step.reasoning = extra_reasoning;
                }
                if !inline_calls.is_empty() {
                    step.content = cleaned_content;
                    step.tool_calls = inline_calls;
                }
            }

            let live_tokens = if step.tokens_in > 0 {
                step.tokens_in + step.tokens_out
            } else {
                (projected.active_tokens as u64) + step.tokens_out
            };
            emit_helper_update(inner, parent_turn, &parent_req.chat_id, &helper_id, |h| {
                h.tokens = live_tokens;
            });

            if step.tool_calls.is_empty() {
                final_reply = step.content;
                break;
            }

            for tc in &mut step.tool_calls {
                tc.args = coerce_tool_arguments(&tc.args, sub_schema_map.get(&tc.name));
            }

            let tc_json: Vec<Value> = step
                .tool_calls
                .iter()
                .map(|c| {
                    json!({
                        "id": c.id,
                        "type": "function",
                        "function": {
                            "name": c.name,
                            "arguments": serde_json::to_string(&c.args).unwrap_or_else(|_| "{}".to_string()),
                        }
                    })
                })
                .collect();
            let mut asst_msg = json!({
                "role": "assistant",
                "content": step.content,
                "tool_calls": tc_json,
            });
            if !step.reasoning.is_empty() {
                asst_msg["reasoning_content"] = Value::String(step.reasoning);
            }
            sub_messages.push(asst_msg);

            let can_parallel_tools = step.tool_calls.len() > 1
                && step
                    .tool_calls
                    .iter()
                    .all(|c| is_parallel_safe_subagent_tool(&c.name));

            if can_parallel_tools {
                if parent_turn.turn_cancel.is_cancelled() || helper_cancel.is_cancelled() {
                    bail!("Helper stopped.");
                }
                let count = step.tool_calls.len();
                let step_cards: Vec<(String, String)> = step
                    .tool_calls
                    .iter()
                    .map(|c| {
                        (
                            tool_verb(&c.name, "running").to_string(),
                            helper_step_target(&c.name, &c.args),
                        )
                    })
                    .collect();
                emit_helper_update(inner, parent_turn, &parent_req.chat_id, &helper_id, |h| {
                    if let Some((v0, t0)) = step_cards.first() {
                        h.description = format!("{v0} {t0} (+{} parallel)", count - 1);
                    }
                    for (v, t) in &step_cards {
                        h.push_step(json!({ "verb": v, "target": t }));
                    }
                });

                let tool_futs = step.tool_calls.iter().map(|c| {
                    exec_subagent_single_tool(
                        inner,
                        parent_req,
                        &sub_session_header,
                        c,
                        blocked_folders,
                        read_only,
                        allow_web_search,
                        allow_web_fetch,
                        &helper_cancel,
                    )
                });
                let outputs = futures_util::future::join_all(tool_futs).await;
                for (c, res_txt) in step.tool_calls.into_iter().zip(outputs) {
                    sub_messages.push(json!({
                        "role": "tool",
                        "tool_call_id": c.id,
                        "name": c.name,
                        "content": res_txt,
                    }));
                }
            } else {
                for c in step.tool_calls {
                    if parent_turn.turn_cancel.is_cancelled() || helper_cancel.is_cancelled() {
                        bail!("Helper stopped.");
                    }
                    let target_lbl = helper_step_target(&c.name, &c.args);
                    let verb_lbl = tool_verb(&c.name, "running").to_string();
                    emit_helper_update(inner, parent_turn, &parent_req.chat_id, &helper_id, |h| {
                        h.description = format!("{verb_lbl} {target_lbl}");
                        h.push_step(json!({
                            "verb": verb_lbl,
                            "target": target_lbl,
                        }));
                    });

                    let res_txt = exec_subagent_single_tool(
                        inner,
                        parent_req,
                        &sub_session_header,
                        &c,
                        blocked_folders,
                        read_only,
                        allow_web_search,
                        allow_web_fetch,
                        &helper_cancel,
                    )
                    .await;

                    sub_messages.push(json!({
                        "role": "tool",
                        "tool_call_id": c.id,
                        "name": c.name,
                        "content": res_txt,
                    }));
                }
            }
        }
        Ok::<String, anyhow::Error>(final_reply)
    };

    // Apply time limit ONLY when the user explicitly configured `helperLimitMin` (> 0).
    let outcome = if parent_req.helper_limit_ms > 0 {
        match tokio::time::timeout(
            Duration::from_millis(parent_req.helper_limit_ms),
            work,
        )
        .await
        {
            Ok(res) => res,
            Err(_) => {
                helper_cancel.cancel();
                Err(anyhow::anyhow!(
                    "Subagent reached configured time limit ({} min).",
                    parent_req.helper_limit_ms / 60_000
                ))
            }
        }
    } else {
        work.await
    };
    drop(permit);

    let (status_str, summary_str, result_res) = match outcome {
        Ok(reply) => {
            let first_line = reply
                .lines()
                .map(str::trim)
                .find(|l| !l.is_empty())
                .unwrap_or("Completed");
            ("completed", clip_str(first_line, 140), Ok(reply))
        }
        Err(e) => {
            let st = if helper_cancel.is_cancelled() || parent_turn.turn_cancel.is_cancelled() {
                "cancelled"
            } else {
                "failed"
            };
            let msg = if st == "cancelled" {
                "Stopped.".to_string()
            } else {
                clip_str(&format!("{e:#}"), 140)
            };
            (st, msg, Err(e))
        }
    };

    emit_helper_update(inner, parent_turn, &parent_req.chat_id, &helper_id, |h| {
        if let Ok(ref reply_txt) = result_res {
            if !reply_txt.trim().is_empty() {
                h.replies.push(json!({
                    "id": format!("r-{}", h.replies.len() + 1),
                    "text": clip_str(reply_txt.trim(), 4_000),
                    "at": format!("{}", now_ms()),
                }));
                h.push_step(json!({ "said": clip_str(reply_txt.trim(), 400) }));
            }
        }
        h.mark_finished(status_str, Some(summary_str.clone()));
    });
    done_notify.notify_waiters();

    let reply_text = result_res?;
    Ok(crate::tools::ToolExecResult {
        text: format!(
            "[Subagent {helper_id} ({helper_name})]:\n{}",
            if reply_text.trim().is_empty() {
                "(completed with no text summary)"
            } else {
                reply_text.trim()
            }
        ),
        ..Default::default()
    })
}

// ---------------------------------------------------------------------------
// Initial Prompt Construction (System Prompt + Turn-1 Memory + Images/Attachments)
// ---------------------------------------------------------------------------

fn build_initial_messages(
    inner: &EngineInner,
    req: &AgentTurnRequest,
    user_message: &str,
    is_first_turn: bool,
) -> Vec<Value> {
    let mut sys_sections = vec![format!(
        "You are PolyStrata Agent, a fast native AI engineering & research assistant running in workspace `{}` (OS: {}).\n\
         - Use tools directly when inspecting files, searching code, editing, running commands, or checking facts.\n\
         - Prefer `read`, `glob`, `grep`, `workspace_search`, `edit`, and `write` for file operations.\n\
         - When older turns have been archived to `[RAM-RAG Archive Checkpoint ...]`, call `context_recall` with `chunk_id` or `query` whenever you need exact earlier details.\n\
         - Keep answers clear, accurate, and grounded in verified outputs.",
        req.workspace_path.display(),
        std::env::consts::OS
    )];

    if req.mode.eq_ignore_ascii_case("plan") {
        sys_sections.push(
            "Plan Mode is active: you may ONLY read and search; never modify files or run mutating commands."
                .to_string(),
        );
    }

    if let Some(ref extra) = req.system_prompt_extra {
        if !extra.trim().is_empty() {
            sys_sections.push(extra.trim().to_string());
        }
    }

    // Load applied skills into the stable system prompt if specified
    if !req.applied_skills.is_empty() {
        for skill_name in &req.applied_skills {
            if let Ok(skill_md) = exec_skill_tool(
                req.skills_dir.as_deref(),
                &req.workspace_path,
                &json!({ "name": skill_name }),
            ) {
                sys_sections.push(skill_md);
            }
        }
    }

    // Cache-safe Turn-1 Cognitive Memory recall: injected ONLY on Turn 1 so Turn 1..N preserve 100% KV prefix!
    if is_first_turn && !user_message.is_empty() {
        let ws_str = req.workspace_path.to_string_lossy().into_owned();
        if let Ok((Some(block), _)) = inner.memory.recall_for_first_turn(user_message, &ws_str, 2200)
        {
            sys_sections.push(block);
        }
    }

    let mut out = Vec::new();
    let has_leading_system = req
        .history
        .first()
        .and_then(|m| m.get("role"))
        .and_then(Value::as_str)
        == Some("system");

    if !has_leading_system {
        out.push(json!({
            "role": "system",
            "content": sys_sections.join("\n\n"),
        }));
    }

    for hist_msg in &req.history {
        if let Some(role) = hist_msg.get("role").and_then(Value::as_str) {
            let mut cloned = hist_msg.clone();
            if role == "assistant" {
                if let Some(raw_c) = cloned.get("content").and_then(Value::as_str) {
                    if raw_c.contains("<SPECIAL_") {
                        let cleaned = sanitize_corrupted_assistant_text(raw_c);
                        cloned["content"] = Value::String(cleaned);
                    }
                }
            }
            out.push(cloned);
        }
    }

    // Build current user turn message (attaching file hints and vision images if present)
    let mut final_user_text = user_message.to_string();
    if !req.attached_files.is_empty() {
        let list = req.attached_files.join(", ");
        final_user_text.push_str(&format!(
            "\n\n[Attached files available to `read`: {list}]"
        ));
    }

    if !req.images.is_empty() && req.endpoint.vision {
        let mut blocks = Vec::new();
        if !final_user_text.is_empty() {
            blocks.push(json!({ "type": "text", "text": final_user_text }));
        }
        for img in &req.images {
            let url_opt = img
                .as_str()
                .map(ToString::to_string)
                .or_else(|| {
                    img.get("dataUrl")
                        .or_else(|| img.get("url"))
                        .and_then(Value::as_str)
                        .map(ToString::to_string)
                })
                .or_else(|| {
                    let b64 = img.get("data").and_then(Value::as_str)?;
                    let mime = img
                        .get("mimeType")
                        .or_else(|| img.get("media_type"))
                        .and_then(Value::as_str)
                        .unwrap_or("image/png");
                    Some(format!("data:{mime};base64,{b64}"))
                });
            if let Some(u) = url_opt {
                blocks.push(json!({
                    "type": "image_url",
                    "image_url": { "url": u }
                }));
            }
        }
        out.push(json!({
            "role": "user",
            "content": blocks,
        }));
    } else if !final_user_text.is_empty() || out.len() <= 1 {
        out.push(json!({
            "role": "user",
            "content": final_user_text,
        }));
    }

    out
}

// ---------------------------------------------------------------------------
// Multi-Protocol Streaming LLM Client (`openai-chat`, `anthropic`, `openai-responses`)
// ---------------------------------------------------------------------------

async fn stream_llm_step(
    http: &Client,
    session_header_id: &str,
    endpoint: &AgentEndpoint,
    messages: &[Value],
    tools: &[Value],
    send_strata_prefix: bool,
    carry: StepStatsCarry,
    turn: &ActiveTurnHandle,
) -> Result<LlmStepOutput> {
    let proto = endpoint.protocol.trim().to_ascii_lowercase();
    match proto.as_str() {
        "anthropic" | "anthropic-messages" => {
            stream_anthropic_messages(http, session_header_id, endpoint, messages, tools, carry, turn)
                .await
        }
        "openai-responses" | "responses" => {
            stream_openai_responses(http, session_header_id, endpoint, messages, tools, carry, turn)
                .await
        }
        _ => {
            stream_openai_chat(
                http,
                session_header_id,
                endpoint,
                messages,
                tools,
                send_strata_prefix,
                carry,
                turn,
            )
            .await
        }
    }
}

fn emit_live_stream_stats(
    turn: &ActiveTurnHandle,
    carry: StepStatsCarry,
    out: &LlmStepOutput,
    first_tok_at: Option<Instant>,
    last_tok_at: Option<Instant>,
    streamed_chunks: u64,
    streamed_chars: usize,
    last_stats_at: &mut Option<Instant>,
) {
    let now = Instant::now();
    if let Some(prev) = *last_stats_at {
        if now.duration_since(prev) < Duration::from_millis(250) {
            return;
        }
    }
    let step_stream_toks = if streamed_chunks > 0 {
        if (streamed_chars as f64) / (streamed_chunks as f64) < 8.0 {
            streamed_chunks
        } else {
            (streamed_chars.div_ceil(4)) as u64
        }
    } else {
        0
    };
    let step_toks = out
        .tokens_out
        .max(out.predicted_n)
        .max(step_stream_toks);
    if step_toks == 0 {
        return;
    }

    let step_dec_ms = if out.predicted_ms > 0.0 {
        out.predicted_ms
    } else if let (Some(ft), Some(lt)) = (first_tok_at, last_tok_at) {
        lt.duration_since(ft).as_secs_f64() * 1000.0
    } else {
        0.0
    };

    let comb_toks = carry.prior_decode_tokens + step_toks;
    let comb_ms = carry.prior_decode_ms + step_dec_ms;
    let tps_opt = if comb_toks > 0 && comb_ms >= 100.0 {
        Some((((comb_toks as f64) / (comb_ms / 1000.0)) * 10.0).round() / 10.0)
    } else {
        out.reported_tps
            .filter(|&v| v > 0.0)
            .map(|v| (v * 10.0).round() / 10.0)
    };
    let Some(tps) = tps_opt else {
        return;
    };

    *last_stats_at = Some(now);
    let mut ev = json!({
        "type": "stats",
        "tokensOut": carry.prior_tokens_out + step_toks,
        "tps": tps,
        "source": "stream",
    });
    if let Some(ptps) = out.reported_prompt_tps.filter(|&v| v > 0.0) {
        ev["promptTps"] = json!((ptps * 10.0).round() / 10.0);
    }
    turn.emit(ev);
}

fn build_endpoint_url(base_url: &str, suffix: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.ends_with(suffix) {
        trimmed.to_string()
    } else {
        format!("{trimmed}{suffix}")
    }
}

async fn stream_openai_chat(
    http: &Client,
    session_header_id: &str,
    endpoint: &AgentEndpoint,
    messages: &[Value],
    tools: &[Value],
    send_strata_prefix: bool,
    carry: StepStatsCarry,
    turn: &ActiveTurnHandle,
) -> Result<LlmStepOutput> {
    let url = build_endpoint_url(&endpoint.base_url, "/chat/completions");

    // Strip internal metadata keys (`id`, `source`) so strict remote OpenAI-compatible servers accept every message
    let wire_messages: Vec<Value> = messages
        .iter()
        .map(|m| {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
            let mut clean = json!({
                "role": role,
                "content": m.get("content").cloned().unwrap_or(Value::String(String::new())),
            });
            if let Some(tc) = m.get("tool_calls") {
                clean["tool_calls"] = tc.clone();
            }
            if let Some(tcid) = m.get("tool_call_id") {
                clean["tool_call_id"] = tcid.clone();
            }
            if role == "tool" {
                if let Some(n) = m.get("name") {
                    clean["name"] = n.clone();
                }
            }
            if !endpoint.remote_model {
                if let Some(rc) = m.get("reasoning_content") {
                    clean["reasoning_content"] = rc.clone();
                }
            }
            clean
        })
        .collect();

    let mut body = json!({
        "model": endpoint.model_id,
        "messages": wire_messages,
        "stream": true,
    });
    let _live_steer_guard = if !endpoint.remote_model {
        body["stream_options"] = json!({ "include_usage": true });
        let u1 = Uuid::new_v4().simple().to_string();
        let u2 = Uuid::new_v4().simple().to_string();
        let live_id = format!("{u1}{}", &u2[..16]);
        body["gamma_live_id"] = Value::String(live_id.clone());
        *turn.active_live_steer.lock() = Some((
            endpoint.base_url.clone(),
            endpoint.api_key.clone(),
            live_id,
        ));
        Some(LiveSteerTargetGuard { turn })
    } else {
        None
    };
    if !tools.is_empty() {
        body["tools"] = Value::Array(tools.to_vec());
        body["tool_choice"] = json!("auto");
    }
    if let Some(ref effort) = endpoint.reasoning_effort {
        if !effort.trim().is_empty() {
            body["reasoning_effort"] = Value::String(effort.clone());
        }
    }
    if let Some(extra_obj) = endpoint.extra_sampling.as_object() {
        if let Some(body_obj) = body.as_object_mut() {
            for (k, v) in extra_obj {
                if !body_obj.contains_key(k) {
                    body_obj.insert(k.clone(), v.clone());
                }
            }
        }
    }

    if send_strata_prefix {
        let model_lower = endpoint.model_id.to_ascii_lowercase();
        if !model_lower.contains("hy4-flash")
            && !model_lower.contains("inkling-2-mini")
            && !model_lower.contains("ling-3.2-air")
        {
            let sys_cnt = wire_messages
                .iter()
                .take_while(|m| m.get("role").and_then(Value::as_str) == Some("system"))
                .count();
            if sys_cnt > 0 {
                body["strata_prefix"] = json!({ "messages": sys_cnt });
            }
        }
    }

    let req_t0 = Instant::now();
    let mut req_builder = http
        .post(&url)
        .header("content-type", "application/json")
        .header("accept", "text/event-stream, application/json")
        .header("x-strata-session-id", session_header_id);
    if !endpoint.api_key.trim().is_empty() {
        req_builder = req_builder.bearer_auth(endpoint.api_key.trim());
    }

    let resp = tokio::select! {
        r = req_builder.json(&body).send() => r.with_context(|| format!("Failed to reach LLM endpoint at {url}"))?,
        _ = turn.turn_cancel.cancelled() => return Ok(LlmStepOutput::default()),
    };

    if !resp.status().is_success() {
        let status = resp.status();
        let err_body = resp.text().await.unwrap_or_default();
        bail!(
            "LLM endpoint returned HTTP {}: {}",
            status.as_u16(),
            clip_str(err_body.trim(), 600)
        );
    }

    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    let mut out = LlmStepOutput::default();
    if content_type.contains("application/json") && !content_type.contains("event-stream") {
        let payload: Value = resp.json().await?;
        out.ttft_ms = Some(req_t0.elapsed().as_millis() as u64);
        apply_openai_non_stream_payload(&payload, &mut out, turn);
        return Ok(out);
    }

    // Stream SSE frames incrementally across arbitrary TCP chunk splits
    let mut byte_stream = resp.bytes_stream();
    let mut line_buf = Vec::<u8>::new();
    let mut tc_acc: Vec<(String, String, String)> = Vec::new(); // (id, name, args_str)
    let mut first_tok_at: Option<Instant> = None;
    let mut last_tok_at: Option<Instant> = None;
    let mut streamed_chunks = 0u64;
    let mut streamed_chars = 0usize;
    let mut last_stats_at: Option<Instant> = None;

    loop {
        let next_chunk = tokio::select! {
            c = byte_stream.next() => c,
            _ = turn.turn_cancel.cancelled() => break,
        };
        let Some(chunk_res) = next_chunk else {
            break;
        };
        let chunk = chunk_res.context("Error reading LLM SSE stream")?;
        line_buf.extend_from_slice(&chunk);

        while let Some(nl_pos) = line_buf.iter().position(|&b| b == b'\n') {
            let raw_line: Vec<u8> = line_buf.drain(..=nl_pos).collect();
            let line = String::from_utf8_lossy(&raw_line);
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with(':') {
                continue;
            }
            let Some(data_str) = trimmed.strip_prefix("data:") else {
                continue;
            };
            let data_trimmed = data_str.trim();
            if data_trimmed == "[DONE]" {
                break;
            }
            let Ok(ev) = serde_json::from_str::<Value>(data_trimmed) else {
                continue;
            };
            if let Some(err_msg) = ev
                .get("error")
                .and_then(|e| e.get("message").or(Some(e)))
                .and_then(Value::as_str)
            {
                bail!("LLM stream error: {err_msg}");
            }

            if let Some(fu) = ev.get("gamma_follow_up").filter(|v| v.is_object()) {
                turn.emit(json!({
                    "type": "agent-follow-up",
                    "message": fu,
                }));
            }

            capture_openai_usage_and_markers(&ev, &mut out);
            if out.predicted_n > 0 {
                let now = Instant::now();
                if first_tok_at.is_none() {
                    first_tok_at = Some(now);
                }
                last_tok_at = Some(now);
                if out.ttft_ms.is_none() {
                    let est_ttft = (req_t0.elapsed().as_millis() as u64)
                        .saturating_sub(out.predicted_ms.max(0.0) as u64);
                    out.ttft_ms = Some(est_ttft);
                }
            }

            if let Some(choice) = ev
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
            {
                if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                    if !fr.is_empty() {
                        out.finish_reason = fr.to_string();
                    }
                }
                if let Some(delta) = choice.get("delta") {
                    if let Some(r_txt) = delta
                        .get("reasoning_content")
                        .or_else(|| delta.get("reasoning"))
                        .and_then(Value::as_str)
                    {
                        if !r_txt.is_empty() {
                            let now = Instant::now();
                            first_tok_at.get_or_insert(now);
                            last_tok_at = Some(now);
                            streamed_chunks += 1;
                            streamed_chars += r_txt.len();
                            if out.ttft_ms.is_none() {
                                out.ttft_ms = Some(req_t0.elapsed().as_millis() as u64);
                            }
                            out.reasoning.push_str(r_txt);
                            turn.emit(json!({ "type": "reasoning", "text": r_txt }));
                        }
                    }
                    if let Some(c_txt) = delta.get("content").and_then(Value::as_str) {
                        if !c_txt.is_empty() {
                            let now = Instant::now();
                            first_tok_at.get_or_insert(now);
                            last_tok_at = Some(now);
                            streamed_chunks += 1;
                            streamed_chars += c_txt.len();
                            if out.ttft_ms.is_none() {
                                out.ttft_ms = Some(req_t0.elapsed().as_millis() as u64);
                            }
                            out.content.push_str(c_txt);
                            // Stream delta directly to UI unless it begins an inline raw tool-call tag
                            if !out.content.contains("[TOOL_CALLS]")
                                && !out.content.contains("<tool_call>")
                            {
                                turn.emit(json!({ "type": "delta", "text": c_txt }));
                            }
                        }
                    }
                    if let Some(tc_arr) = delta.get("tool_calls").and_then(Value::as_array) {
                        let now = Instant::now();
                        first_tok_at.get_or_insert(now);
                        last_tok_at = Some(now);
                        if out.ttft_ms.is_none() {
                            out.ttft_ms = Some(req_t0.elapsed().as_millis() as u64);
                        }
                        for tc_delta in tc_arr {
                            let idx = tc_delta
                                .get("index")
                                .and_then(Value::as_u64)
                                .unwrap_or(0) as usize;
                            while tc_acc.len() <= idx {
                                tc_acc.push((String::new(), String::new(), String::new()));
                            }
                            if let Some(id_s) = tc_delta.get("id").and_then(Value::as_str) {
                                if !id_s.is_empty() {
                                    tc_acc[idx].0 = id_s.to_string();
                                }
                            }
                            if let Some(fn_obj) = tc_delta.get("function") {
                                if let Some(n_s) = fn_obj.get("name").and_then(Value::as_str) {
                                    streamed_chars += n_s.len();
                                    tc_acc[idx].1.push_str(n_s);
                                }
                                if let Some(a_s) = fn_obj.get("arguments").and_then(Value::as_str) {
                                    if !a_s.is_empty() {
                                        streamed_chunks += 1;
                                        streamed_chars += a_s.len();
                                    }
                                    tc_acc[idx].2.push_str(a_s);
                                }
                            }
                        }
                    }
                }
            }

            emit_live_stream_stats(
                turn,
                carry,
                &out,
                first_tok_at,
                last_tok_at,
                streamed_chunks,
                streamed_chars,
                &mut last_stats_at,
            );
        }
    }

    if let (Some(ft), Some(lt)) = (first_tok_at, last_tok_at) {
        out.stream_decode_ms = lt.duration_since(ft).as_secs_f64() * 1000.0;
    }
    if streamed_chunks > 0 {
        out.stream_tokens_est = if (streamed_chars as f64) / (streamed_chunks as f64) < 8.0 {
            streamed_chunks
        } else {
            (streamed_chars.div_ceil(4)) as u64
        };
    }

    for (idx, (id, name, raw_args)) in tc_acc.into_iter().enumerate() {
        let clean_name = name.trim().to_string();
        if clean_name.is_empty() {
            continue;
        }
        let call_id = if id.is_empty() {
            format!("call_{}_{}", idx + 1, &Uuid::new_v4().simple().to_string()[..8])
        } else {
            id
        };
        let (parsed_args, valid) = parse_tool_json_args(&raw_args);
        out.tool_calls.push(ParsedToolCall {
            id: call_id,
            name: clean_name,
            raw_arguments: raw_args,
            args: parsed_args,
            json_valid: valid,
        });
    }

    Ok(out)
}

fn capture_openai_usage_and_markers(ev: &Value, out: &mut LlmStepOutput) {
    if let Some(usage) = ev.get("usage") {
        if let Some(pt) = usage.get("prompt_tokens").and_then(Value::as_u64) {
            out.tokens_in = pt;
            out.has_reported_usage = true;
        }
        if let Some(ct) = usage.get("completion_tokens").and_then(Value::as_u64) {
            out.tokens_out = ct;
            out.has_reported_usage = true;
        }
        if let Some(cached) = usage
            .get("prompt_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(Value::as_u64)
        {
            out.cached_tokens = cached;
        }
    }
    if let Some(pp) = ev.get("prompt_progress") {
        if let Some(ptps) = pp.get("tok_s").and_then(Value::as_f64) {
            if ptps.is_finite() && ptps > 0.0 {
                out.reported_prompt_tps = Some(ptps);
            }
        }
    }
    if let Some(t) = ev.get("timings") {
        if let Some(pn) = t.get("predicted_n").and_then(Value::as_u64) {
            out.predicted_n = pn;
        }
        if let Some(pms) = t.get("predicted_ms").and_then(Value::as_f64) {
            if pms.is_finite() && pms >= 0.0 {
                out.predicted_ms = pms;
            }
        }
        if let Some(pr_ms) = t.get("prompt_ms").and_then(Value::as_f64) {
            if pr_ms.is_finite() && pr_ms >= 0.0 {
                out.prompt_ms = pr_ms;
            }
        }
        if let Some(cn) = t.get("cache_n").and_then(Value::as_u64) {
            out.cached_tokens = out.cached_tokens.max(cn);
        }
        if let Some(ptps) = t.get("prompt_per_second").and_then(Value::as_f64) {
            if ptps.is_finite() && ptps > 0.0 {
                out.reported_prompt_tps = Some(ptps);
            }
        }
        if let Some(tps) = t.get("predicted_per_second").and_then(Value::as_f64) {
            if tps.is_finite() && tps > 0.0 {
                out.reported_tps = Some(tps);
            }
        } else if out.predicted_n > 0 && out.predicted_ms > 0.0 {
            let derived = (out.predicted_n as f64) / (out.predicted_ms / 1000.0);
            if derived.is_finite() && derived > 0.0 {
                out.reported_tps = Some(derived);
            }
        }
    }
    if let Some(rej_arr) = ev
        .get("strata_rejected_tool_calls")
        .and_then(Value::as_array)
    {
        for r in rej_arr {
            if let Some(n) = r.get("name").and_then(Value::as_str) {
                out.rejected_calls.push(RejectedCall {
                    name: n.to_string(),
                    closest: r
                        .get("closest_declared")
                        .and_then(Value::as_str)
                        .map(ToString::to_string),
                });
            }
        }
    }
    if ev.get("strata_unread_tool_markup").is_some_and(|v| !v.is_null()) {
        out.unread_tool_markup = true;
    }
}

fn apply_openai_non_stream_payload(payload: &Value, out: &mut LlmStepOutput, turn: &ActiveTurnHandle) {
    capture_openai_usage_and_markers(payload, out);
    if let Some(choice) = payload
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
    {
        out.finish_reason = choice
            .get("finish_reason")
            .and_then(Value::as_str)
            .unwrap_or("stop")
            .to_string();
        if let Some(msg) = choice.get("message") {
            if let Some(r) = msg
                .get("reasoning_content")
                .or_else(|| msg.get("reasoning"))
                .and_then(Value::as_str)
            {
                if !r.is_empty() {
                    out.reasoning = r.to_string();
                    turn.emit(json!({ "type": "reasoning", "text": r }));
                }
            }
            if let Some(c) = msg.get("content").and_then(Value::as_str) {
                if !c.is_empty() {
                    out.content = c.to_string();
                    if !c.contains("[TOOL_CALLS]") && !c.contains("<tool_call>") {
                        turn.emit(json!({ "type": "delta", "text": c }));
                    }
                }
            }
            if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                for (idx, tc) in tcs.iter().enumerate() {
                    let id = tc
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(ToString::to_string)
                        .unwrap_or_else(|| format!("call_{}", idx + 1));
                    let fn_obj = tc.get("function").unwrap_or(tc);
                    let name = fn_obj
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    if name.is_empty() {
                        continue;
                    }
                    let raw_args = match fn_obj.get("arguments") {
                        Some(Value::String(s)) => s.clone(),
                        Some(other) => other.to_string(),
                        None => "{}".to_string(),
                    };
                    let (parsed_args, valid) = parse_tool_json_args(&raw_args);
                    out.tool_calls.push(ParsedToolCall {
                        id,
                        name,
                        raw_arguments: raw_args,
                        args: parsed_args,
                        json_valid: valid,
                    });
                }
            }
        }
    }
}

async fn stream_anthropic_messages(
    http: &Client,
    session_header_id: &str,
    endpoint: &AgentEndpoint,
    messages: &[Value],
    tools: &[Value],
    carry: StepStatsCarry,
    turn: &ActiveTurnHandle,
) -> Result<LlmStepOutput> {
    let url = build_endpoint_url(&endpoint.base_url, "/messages");

    let mut sys_parts = Vec::new();
    let mut anth_msgs: Vec<Value> = Vec::new();

    for m in messages {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
        if role == "system" {
            if let Some(s) = m.get("content").and_then(Value::as_str) {
                if !s.trim().is_empty() {
                    sys_parts.push(s.to_string());
                }
            }
            continue;
        }
        if role == "tool" {
            let tool_use_id = m
                .get("tool_call_id")
                .and_then(Value::as_str)
                .unwrap_or("call_1");
            let content_txt = m
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let block = json!({
                "type": "tool_result",
                "tool_use_id": tool_use_id,
                "content": content_txt,
            });
            if let Some(last) = anth_msgs.last_mut() {
                if last.get("role").and_then(Value::as_str) == Some("user") {
                    if let Some(arr) = last.get_mut("content").and_then(Value::as_array_mut) {
                        arr.push(block);
                        continue;
                    }
                }
            }
            anth_msgs.push(json!({ "role": "user", "content": [block] }));
            continue;
        }
        if role == "assistant" {
            let mut blocks = Vec::new();
            if let Some(txt) = m.get("content").and_then(Value::as_str) {
                if !txt.is_empty() {
                    blocks.push(json!({ "type": "text", "text": txt }));
                }
            }
            if let Some(tcs) = m.get("tool_calls").and_then(Value::as_array) {
                for tc in tcs {
                    let id = tc.get("id").and_then(Value::as_str).unwrap_or("call_1");
                    let fn_obj = tc.get("function").unwrap_or(tc);
                    let name = fn_obj.get("name").and_then(Value::as_str).unwrap_or("tool");
                    let input = fn_obj
                        .get("arguments")
                        .and_then(Value::as_str)
                        .and_then(|s| serde_json::from_str::<Value>(s).ok())
                        .unwrap_or_else(|| json!({}));
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": id,
                        "name": name,
                        "input": input,
                    }));
                }
            }
            if !blocks.is_empty() {
                anth_msgs.push(json!({ "role": "assistant", "content": blocks }));
            }
            continue;
        }

        // `user` message (string or vision blocks)
        let content_val = match m.get("content") {
            Some(Value::Array(arr)) => {
                let mut blocks = Vec::new();
                for b in arr {
                    if b.get("type").and_then(Value::as_str) == Some("image_url") {
                        if let Some(data_url) = b
                            .get("image_url")
                            .and_then(|u| u.get("url"))
                            .and_then(Value::as_str)
                        {
                            if let Some((header, b64)) = data_url.split_once(";base64,") {
                                let media_type = header.strip_prefix("data:").unwrap_or("image/png");
                                blocks.push(json!({
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": media_type,
                                        "data": b64,
                                    }
                                }));
                            }
                        }
                    } else if let Some(t) = b.get("text").and_then(Value::as_str) {
                        blocks.push(json!({ "type": "text", "text": t }));
                    }
                }
                Value::Array(blocks)
            }
            Some(Value::String(s)) => Value::String(s.clone()),
            _ => Value::String(String::new()),
        };
        anth_msgs.push(json!({ "role": "user", "content": content_val }));
    }

    let anth_tools: Vec<Value> = tools
        .iter()
        .filter_map(|t| {
            let f = t.get("function").unwrap_or(t);
            let name = f.get("name").and_then(Value::as_str)?;
            Some(json!({
                "name": name,
                "description": f.get("description").and_then(Value::as_str).unwrap_or(""),
                "input_schema": f.get("parameters").cloned().unwrap_or_else(|| json!({ "type": "object", "properties": {} })),
            }))
        })
        .collect();

    let max_tokens = endpoint
        .reasoning_budget_tokens
        .map(|b| b.saturating_add(4096))
        .unwrap_or(8192);

    let mut body = json!({
        "model": endpoint.model_id,
        "max_tokens": max_tokens,
        "messages": anth_msgs,
        "stream": true,
    });
    if !sys_parts.is_empty() {
        body["system"] = Value::String(sys_parts.join("\n\n"));
    }
    if !anth_tools.is_empty() {
        body["tools"] = Value::Array(anth_tools);
    }
    if let Some(budget) = endpoint.reasoning_budget_tokens.filter(|&b| b >= 1024) {
        body["thinking"] = json!({ "type": "enabled", "budget_tokens": budget });
    }

    let req_t0 = Instant::now();
    let mut req_builder = http
        .post(&url)
        .header("content-type", "application/json")
        .header("anthropic-version", "2023-06-01")
        .header("x-strata-session-id", session_header_id);
    if !endpoint.api_key.trim().is_empty() {
        req_builder = req_builder.header("x-api-key", endpoint.api_key.trim());
    }

    let resp = tokio::select! {
        r = req_builder.json(&body).send() => r.with_context(|| format!("Failed to reach Anthropic endpoint at {url}"))?,
        _ = turn.turn_cancel.cancelled() => return Ok(LlmStepOutput::default()),
    };
    if !resp.status().is_success() {
        let st = resp.status();
        let txt = resp.text().await.unwrap_or_default();
        bail!("Anthropic endpoint returned HTTP {}: {}", st.as_u16(), clip_str(txt.trim(), 600));
    }

    let mut out = LlmStepOutput::default();
    let mut byte_stream = resp.bytes_stream();
    let mut line_buf = Vec::<u8>::new();
    let mut blocks_tc: HashMap<usize, (String, String, String)> = HashMap::new();
    let mut first_tok_at: Option<Instant> = None;
    let mut last_tok_at: Option<Instant> = None;
    let mut streamed_chunks = 0u64;
    let mut streamed_chars = 0usize;
    let mut last_stats_at: Option<Instant> = None;

    loop {
        let next_chunk = tokio::select! {
            c = byte_stream.next() => c,
            _ = turn.turn_cancel.cancelled() => break,
        };
        let Some(chunk_res) = next_chunk else { break };
        let chunk = chunk_res?;
        line_buf.extend_from_slice(&chunk);

        while let Some(nl_pos) = line_buf.iter().position(|&b| b == b'\n') {
            let raw_line: Vec<u8> = line_buf.drain(..=nl_pos).collect();
            let line = String::from_utf8_lossy(&raw_line);
            let Some(data_str) = line.trim().strip_prefix("data:") else {
                continue;
            };
            let Ok(ev) = serde_json::from_str::<Value>(data_str.trim()) else {
                continue;
            };
            let ev_type = ev.get("type").and_then(Value::as_str).unwrap_or("");
            match ev_type {
                "message_start" => {
                    if let Some(in_tok) = ev
                        .get("message")
                        .and_then(|m| m.get("usage"))
                        .and_then(|u| u.get("input_tokens"))
                        .and_then(Value::as_u64)
                    {
                        out.tokens_in = in_tok;
                        out.has_reported_usage = true;
                    }
                }
                "content_block_start" => {
                    let idx = ev.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                    if let Some(cb) = ev.get("content_block") {
                        if cb.get("type").and_then(Value::as_str) == Some("tool_use") {
                            let id = cb
                                .get("id")
                                .and_then(Value::as_str)
                                .unwrap_or("toolu_1")
                                .to_string();
                            let name = cb
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            blocks_tc.insert(idx, (id, name, String::new()));
                        }
                    }
                }
                "content_block_delta" => {
                    let now = Instant::now();
                    first_tok_at.get_or_insert(now);
                    last_tok_at = Some(now);
                    if out.ttft_ms.is_none() {
                        out.ttft_ms = Some(req_t0.elapsed().as_millis() as u64);
                    }
                    let idx = ev.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                    if let Some(delta) = ev.get("delta") {
                        match delta.get("type").and_then(Value::as_str).unwrap_or("") {
                            "thinking_delta" => {
                                if let Some(t) = delta.get("thinking").and_then(Value::as_str) {
                                    streamed_chunks += 1;
                                    streamed_chars += t.len();
                                    out.reasoning.push_str(t);
                                    turn.emit(json!({ "type": "reasoning", "text": t }));
                                }
                            }
                            "text_delta" => {
                                if let Some(t) = delta.get("text").and_then(Value::as_str) {
                                    streamed_chunks += 1;
                                    streamed_chars += t.len();
                                    out.content.push_str(t);
                                    turn.emit(json!({ "type": "delta", "text": t }));
                                }
                            }
                            "input_json_delta" => {
                                if let Some(pj) = delta.get("partial_json").and_then(Value::as_str)
                                {
                                    streamed_chunks += 1;
                                    streamed_chars += pj.len();
                                    if let Some(entry) = blocks_tc.get_mut(&idx) {
                                        entry.2.push_str(pj);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                "message_delta" => {
                    if let Some(sr) = ev
                        .get("delta")
                        .and_then(|d| d.get("stop_reason"))
                        .and_then(Value::as_str)
                    {
                        out.finish_reason = if sr == "max_tokens" {
                            "length".to_string()
                        } else {
                            "stop".to_string()
                        };
                    }
                    if let Some(out_tok) = ev
                        .get("usage")
                        .and_then(|u| u.get("output_tokens"))
                        .and_then(Value::as_u64)
                    {
                        out.tokens_out = out_tok;
                        out.has_reported_usage = true;
                    }
                }
                _ => {}
            }
            emit_live_stream_stats(
                turn,
                carry,
                &out,
                first_tok_at,
                last_tok_at,
                streamed_chunks,
                streamed_chars,
                &mut last_stats_at,
            );
        }
    }

    if let (Some(ft), Some(lt)) = (first_tok_at, last_tok_at) {
        out.stream_decode_ms = lt.duration_since(ft).as_secs_f64() * 1000.0;
    }
    if streamed_chunks > 0 {
        out.stream_tokens_est = if (streamed_chars as f64) / (streamed_chunks as f64) < 8.0 {
            streamed_chunks
        } else {
            (streamed_chars.div_ceil(4)) as u64
        };
    }

    let mut ordered: Vec<(usize, (String, String, String))> = blocks_tc.into_iter().collect();
    ordered.sort_by_key(|(idx, _)| *idx);
    for (_, (id, name, raw_args)) in ordered {
        if name.is_empty() {
            continue;
        }
        let (parsed_args, valid) = parse_tool_json_args(&raw_args);
        out.tool_calls.push(ParsedToolCall {
            id,
            name,
            raw_arguments: raw_args,
            args: parsed_args,
            json_valid: valid,
        });
    }
    Ok(out)
}

async fn stream_openai_responses(
    http: &Client,
    session_header_id: &str,
    endpoint: &AgentEndpoint,
    messages: &[Value],
    tools: &[Value],
    carry: StepStatsCarry,
    turn: &ActiveTurnHandle,
) -> Result<LlmStepOutput> {
    let url = build_endpoint_url(&endpoint.base_url, "/responses");

    let mut instructions = Vec::new();
    let mut input_items = Vec::new();

    for m in messages {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
        if role == "system" {
            if let Some(s) = m.get("content").and_then(Value::as_str) {
                if !s.trim().is_empty() {
                    instructions.push(s.to_string());
                }
            }
        } else if role == "tool" {
            input_items.push(json!({
                "type": "function_call_output",
                "call_id": m.get("tool_call_id").and_then(Value::as_str).unwrap_or("call_1"),
                "output": m.get("content").and_then(Value::as_str).unwrap_or(""),
            }));
        } else if role == "assistant" {
            if let Some(txt) = m.get("content").and_then(Value::as_str) {
                if !txt.is_empty() {
                    input_items.push(json!({ "role": "assistant", "content": txt }));
                }
            }
            if let Some(tcs) = m.get("tool_calls").and_then(Value::as_array) {
                for tc in tcs {
                    let call_id = tc.get("id").and_then(Value::as_str).unwrap_or("call_1");
                    let fn_obj = tc.get("function").unwrap_or(tc);
                    input_items.push(json!({
                        "type": "function_call",
                        "call_id": call_id,
                        "name": fn_obj.get("name").and_then(Value::as_str).unwrap_or(""),
                        "arguments": fn_obj.get("arguments").and_then(Value::as_str).unwrap_or("{}"),
                    }));
                }
            }
        } else {
            let txt = m
                .get("content")
                .and_then(Value::as_str)
                .map(ToString::to_string)
                .unwrap_or_else(|| m.get("content").cloned().unwrap_or(Value::Null).to_string());
            input_items.push(json!({ "role": "user", "content": txt }));
        }
    }

    let resp_tools: Vec<Value> = tools
        .iter()
        .filter_map(|t| {
            let f = t.get("function").unwrap_or(t);
            let name = f.get("name").and_then(Value::as_str)?;
            Some(json!({
                "type": "function",
                "name": name,
                "description": f.get("description").and_then(Value::as_str).unwrap_or(""),
                "parameters": f.get("parameters").cloned().unwrap_or_else(|| json!({ "type": "object", "properties": {} })),
            }))
        })
        .collect();

    let mut body = json!({
        "model": endpoint.model_id,
        "input": input_items,
        "stream": true,
    });
    if !instructions.is_empty() {
        body["instructions"] = Value::String(instructions.join("\n\n"));
    }
    if !resp_tools.is_empty() {
        body["tools"] = Value::Array(resp_tools);
    }

    let req_t0 = Instant::now();
    let mut req_builder = http
        .post(&url)
        .header("content-type", "application/json")
        .header("x-strata-session-id", session_header_id);
    if !endpoint.api_key.trim().is_empty() {
        req_builder = req_builder.bearer_auth(endpoint.api_key.trim());
    }

    let resp = tokio::select! {
        r = req_builder.json(&body).send() => r.with_context(|| format!("Failed to reach Responses endpoint at {url}"))?,
        _ = turn.turn_cancel.cancelled() => return Ok(LlmStepOutput::default()),
    };
    if !resp.status().is_success() {
        let st = resp.status();
        let txt = resp.text().await.unwrap_or_default();
        bail!("Responses endpoint returned HTTP {}: {}", st.as_u16(), clip_str(txt.trim(), 600));
    }

    let mut out = LlmStepOutput::default();
    let mut byte_stream = resp.bytes_stream();
    let mut line_buf = Vec::<u8>::new();
    let mut first_tok_at: Option<Instant> = None;
    let mut last_tok_at: Option<Instant> = None;
    let mut streamed_chunks = 0u64;
    let mut streamed_chars = 0usize;
    let mut last_stats_at: Option<Instant> = None;

    loop {
        let next_chunk = tokio::select! {
            c = byte_stream.next() => c,
            _ = turn.turn_cancel.cancelled() => break,
        };
        let Some(chunk_res) = next_chunk else { break };
        let chunk = chunk_res?;
        line_buf.extend_from_slice(&chunk);

        while let Some(nl_pos) = line_buf.iter().position(|&b| b == b'\n') {
            let raw_line: Vec<u8> = line_buf.drain(..=nl_pos).collect();
            let line = String::from_utf8_lossy(&raw_line);
            let Some(data_str) = line.trim().strip_prefix("data:") else {
                continue;
            };
            if data_str.trim() == "[DONE]" {
                break;
            }
            let Ok(ev) = serde_json::from_str::<Value>(data_str.trim()) else {
                continue;
            };
            match ev.get("type").and_then(Value::as_str).unwrap_or("") {
                "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                    if let Some(d) = ev.get("delta").and_then(Value::as_str) {
                        let now = Instant::now();
                        first_tok_at.get_or_insert(now);
                        last_tok_at = Some(now);
                        streamed_chunks += 1;
                        streamed_chars += d.len();
                        if out.ttft_ms.is_none() {
                            out.ttft_ms = Some(req_t0.elapsed().as_millis() as u64);
                        }
                        out.reasoning.push_str(d);
                        turn.emit(json!({ "type": "reasoning", "text": d }));
                    }
                }
                "response.output_text.delta" => {
                    if let Some(d) = ev.get("delta").and_then(Value::as_str) {
                        let now = Instant::now();
                        first_tok_at.get_or_insert(now);
                        last_tok_at = Some(now);
                        streamed_chunks += 1;
                        streamed_chars += d.len();
                        if out.ttft_ms.is_none() {
                            out.ttft_ms = Some(req_t0.elapsed().as_millis() as u64);
                        }
                        out.content.push_str(d);
                        turn.emit(json!({ "type": "delta", "text": d }));
                    }
                }
                "response.output_item.done" => {
                    if let Some(item) = ev.get("item") {
                        if item.get("type").and_then(Value::as_str) == Some("function_call") {
                            let id = item
                                .get("call_id")
                                .or_else(|| item.get("id"))
                                .and_then(Value::as_str)
                                .unwrap_or("call_1")
                                .to_string();
                            let name = item
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            let raw_args = item
                                .get("arguments")
                                .and_then(Value::as_str)
                                .unwrap_or("{}")
                                .to_string();
                            if !name.is_empty() {
                                let (parsed, valid) = parse_tool_json_args(&raw_args);
                                out.tool_calls.push(ParsedToolCall {
                                    id,
                                    name,
                                    raw_arguments: raw_args,
                                    args: parsed,
                                    json_valid: valid,
                                });
                            }
                        }
                    }
                }
                "response.completed" => {
                    if let Some(u) = ev.get("response").and_then(|r| r.get("usage")) {
                        if let Some(it) = u.get("input_tokens").and_then(Value::as_u64) {
                            out.tokens_in = it;
                            out.has_reported_usage = true;
                        }
                        if let Some(ot) = u.get("output_tokens").and_then(Value::as_u64) {
                            out.tokens_out = ot;
                            out.has_reported_usage = true;
                        }
                    }
                }
                _ => {}
            }
            emit_live_stream_stats(
                turn,
                carry,
                &out,
                first_tok_at,
                last_tok_at,
                streamed_chunks,
                streamed_chars,
                &mut last_stats_at,
            );
        }
    }
    if let (Some(ft), Some(lt)) = (first_tok_at, last_tok_at) {
        out.stream_decode_ms = lt.duration_since(ft).as_secs_f64() * 1000.0;
    }
    if streamed_chunks > 0 {
        out.stream_tokens_est = if (streamed_chars as f64) / (streamed_chunks as f64) < 8.0 {
            streamed_chunks
        } else {
            (streamed_chars.div_ceil(4)) as u64
        };
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Inline Tool Markup & Thinking Fallback Parser + Recovery Helpers
// ---------------------------------------------------------------------------

fn parse_tool_json_args(raw: &str) -> (Value, bool) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return (json!({}), true);
    }
    match serde_json::from_str::<Value>(trimmed) {
        Ok(v @ Value::Object(_)) => (v, true),
        Ok(_) => (json!({}), false),
        Err(_) => (json!({}), false),
    }
}

fn sanitize_corrupted_assistant_text(raw: &str) -> String {
    static SPECIAL_THINK_SPAN_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static SPECIAL_TOK_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let span_re = SPECIAL_THINK_SPAN_RE.get_or_init(|| {
        Regex::new(r"(?s)(?:<SPECIAL_\d+>)+.*?\[/THINK\]\s*").expect("special think span re")
    });
    let tok_re =
        SPECIAL_TOK_RE.get_or_init(|| Regex::new(r"<SPECIAL_\d+>").expect("special tok re"));
    let s = span_re.replace_all(raw, "");
    tok_re.replace_all(&s, "").trim().to_string()
}

fn extract_inline_thoughts_and_tool_calls(
    raw_content: &str,
) -> (String, String, Vec<ParsedToolCall>, bool) {
    let mut working = if raw_content.contains("<SPECIAL_") {
        sanitize_corrupted_assistant_text(raw_content)
    } else {
        raw_content.to_string()
    };
    let mut reasoning = String::new();

    // 1. Extract `<think>...</think>` or `[THINK]...[/THINK]`
    static THINK_XML_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static THINK_BRK_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let xml_re =
        THINK_XML_RE.get_or_init(|| Regex::new(r"(?s)<think>(.*?)</think>").expect("think xml re"));
    let brk_re = THINK_BRK_RE
        .get_or_init(|| Regex::new(r"(?s)\[THINK\](.*?)\[/THINK\]").expect("think brk re"));

    for cap in xml_re.captures_iter(&working) {
        if !reasoning.is_empty() {
            reasoning.push('\n');
        }
        reasoning.push_str(cap[1].trim());
    }
    working = xml_re.replace_all(&working, "").into_owned();

    for cap in brk_re.captures_iter(&working) {
        if !reasoning.is_empty() {
            reasoning.push('\n');
        }
        reasoning.push_str(cap[1].trim());
    }
    working = brk_re.replace_all(&working, "").into_owned();

    let mut calls = Vec::new();
    let mut unread = false;

    // 2. Parse `<tool_call>{...}</tool_call>` blocks
    static TC_XML_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let tc_xml_re = TC_XML_RE
        .get_or_init(|| Regex::new(r"(?s)<tool_call>\s*(.*?)\s*</tool_call>").expect("tc xml re"));
    for (idx, cap) in tc_xml_re.captures_iter(&working).enumerate() {
        let body = cap[1].trim();
        if let Ok(val) = serde_json::from_str::<Value>(body) {
            if let Some(name) = val
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let args_val = val
                    .get("arguments")
                    .or_else(|| val.get("parameters"))
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                let (parsed_args, valid) = match args_val {
                    Value::Object(_) => (args_val.clone(), true),
                    Value::String(ref s) => parse_tool_json_args(s),
                    _ => (json!({}), false),
                };
                calls.push(ParsedToolCall {
                    id: format!("inline_xml_{}", idx + 1),
                    name: name.to_string(),
                    raw_arguments: args_val.to_string(),
                    args: parsed_args,
                    json_valid: valid,
                });
            } else {
                unread = true;
            }
        } else {
            unread = true;
        }
    }
    working = tc_xml_re.replace_all(&working, "").into_owned();
    if working.contains("<tool_call>") && !working.contains("</tool_call>") {
        unread = true;
        if let Some(pos) = working.find("<tool_call>") {
            working.truncate(pos);
        }
    }

    // 3. Parse `[TOOL_CALLS]name[ARGS]{...}` (and optional `[CALL_ID]id[ARGS]{...}`)
    if let Some(tc_start) = working.find("[TOOL_CALLS]") {
        let tail = working[tc_start..].to_string();
        working.truncate(tc_start);
        for (idx, seg) in tail.split("[TOOL_CALLS]").skip(1).enumerate() {
            let seg = seg.trim();
            if seg.is_empty() {
                continue;
            }
            let Some((head_part, args_part)) = seg.split_once("[ARGS]") else {
                unread = true;
                continue;
            };
            let (name_raw, call_id_opt) = if let Some((n, cid)) = head_part.split_once("[CALL_ID]") {
                (n.trim(), Some(cid.trim().to_string()))
            } else {
                (head_part.trim(), None)
            };
            if name_raw.is_empty() {
                unread = true;
                continue;
            }
            let json_slice = extract_leading_json_object(args_part.trim());
            let Some(raw_json) = json_slice else {
                unread = true;
                continue;
            };
            let (parsed_args, valid) = parse_tool_json_args(raw_json);
            calls.push(ParsedToolCall {
                id: call_id_opt.unwrap_or_else(|| format!("inline_brk_{}", idx + 1)),
                name: name_raw.to_string(),
                raw_arguments: raw_json.to_string(),
                args: parsed_args,
                json_valid: valid,
            });
        }
    }

    (working.trim().to_string(), reasoning, calls, unread)
}

fn extract_leading_json_object(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    if bytes.first().copied() != Some(b'{') {
        return None;
    }
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for (idx, &b) in bytes.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&s[..=idx]);
                }
            }
            _ => {}
        }
    }
    None
}

fn find_closest_tool_name(bad: &str, declared: &[String]) -> Option<String> {
    let lower = bad.to_ascii_lowercase();
    if matches!(lower.as_str(), "exec" | "shell" | "sh" | "cmd" | "terminal" | "psh") {
        for cand in ["bash", "pwsh"] {
            if declared.iter().any(|d| d == cand) {
                return Some(cand.to_string());
            }
        }
    }
    declared
        .iter()
        .find(|d| d.contains(&lower) || lower.contains(d.as_str()))
        .cloned()
}

fn build_tool_correction_message(
    rejected: &[RejectedCall],
    unread_or_bad_json: bool,
    declared: &[String],
) -> String {
    let mut lines = Vec::new();
    let mut seen = HashSet::new();
    let list_str = if declared.is_empty() {
        "(none)".to_string()
    } else {
        declared.join(", ")
    };
    for r in rejected {
        if r.name.is_empty() || !seen.insert(r.name.clone()) {
            continue;
        }
        let mut line = format!("Tool error: no such tool: {}. Nothing was run.", r.name);
        if seen.len() == 1 {
            line.push_str(&format!(" The tools you can call are: {list_str}."));
        }
        if let Some(ref hint) = r.closest {
            line.push_str(&format!(" Did you mean {hint}?"));
        }
        lines.push(line);
    }
    if unread_or_bad_json {
        lines.push("Tool error: your tool call could not be read (it was cut off or had invalid JSON arguments), so nothing was run. Write the complete tool call with valid JSON object arguments, or answer in plain text.".to_string());
    }
    lines.join("\n")
}

// ---------------------------------------------------------------------------
// `/plan` & `/research` Helpers (`plan.mjs`)
// ---------------------------------------------------------------------------

fn build_plan_prompt(task: &str) -> String {
    [
        "Make a plan for the request below. Do not change anything: you may only look (read files, list folders, search).",
        "When you have looked enough, end your reply with the plan as a numbered list: one short line per step, in the order they should be done.",
        "Put a short heading line right before the list, like \"## Implementation plan\" (two to five words that name the plan).",
        "You may add the reason after a dash. Use 3 to 8 steps. Write nothing after the list.",
        "",
        &format!("Request: {task}"),
    ]
    .join("\n")
}

fn parse_numbered_plan(text: &str, chat_id: &str, request: &str) -> Option<Value> {
    static ITEM_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let item_re = ITEM_RE.get_or_init(|| {
        Regex::new(r"(?i)^\s{0,3}(?:step\s+)?(\d{1,2})[.):]\s+(\S.*)$").expect("plan item re")
    });

    let lines: Vec<&str> = text.lines().collect();
    let mut best_run: Option<(usize, Vec<(String, Vec<String>)>)> = None;
    let mut cur_run: Option<(usize, Vec<(String, Vec<String>)>)> = None;

    for (idx, line) in lines.iter().enumerate() {
        if let Some(cap) = item_re.captures(line) {
            let n: usize = cap[1].parse().unwrap_or(0);
            let raw = cap[2].trim().to_string();
            if let Some((_, ref mut items)) = cur_run {
                if n == items.len() + 1 {
                    items.push((raw, Vec::new()));
                    continue;
                }
            }
            if n == 1 {
                if let Some(prev) = cur_run.take() {
                    if prev.1.len() >= 2 {
                        best_run = Some(prev);
                    }
                }
                cur_run = Some((idx, vec![(raw, Vec::new())]));
                continue;
            }
        } else if let Some((_, ref mut items)) = cur_run {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if line.starts_with("  ") || trimmed.starts_with("- ") || trimmed.starts_with("* ") {
                if let Some(last) = items.last_mut() {
                    last.1.push(
                        trimmed
                            .trim_start_matches(['-', '*', '•'])
                            .trim()
                            .to_string(),
                    );
                }
                continue;
            }
            let finished = cur_run.take().expect("cur_run present");
            if finished.1.len() >= 2 {
                best_run = Some(finished);
            }
        }
    }
    if let Some(fin) = cur_run {
        if fin.1.len() >= 2 {
            best_run = Some(fin);
        }
    }

    let (start_line, items) = best_run?;
    let mut steps = Vec::new();
    for (k, (raw, extras)) in items.into_iter().take(12).enumerate() {
        let cleaned = raw.replace("**", "").replace('`', "");
        let (head, rest) = if let Some((h, r)) = cleaned.split_once(" — ") {
            (h.trim(), r.trim())
        } else if let Some((h, r)) = cleaned.split_once(" - ") {
            (h.trim(), r.trim())
        } else {
            (cleaned.trim(), "")
        };
        let detail = if !rest.is_empty() {
            rest.to_string()
        } else {
            extras.join(" ")
        };
        if !head.is_empty() {
            steps.push(json!({
                "id": format!("s{}", k + 1),
                "text": clip_str(head.trim_end_matches(['.', ';', ':']), 140),
                "detail": clip_str(&detail, 220),
                "state": "pending",
                "summary": null,
            }));
        }
    }
    if steps.len() < 2 {
        return None;
    }

    let mut title = String::new();
    let lookback_floor = start_line.saturating_sub(6);
    for idx in (lookback_floor..start_line).rev() {
        let l = lines[idx].trim();
        if let Some(h) = l.strip_prefix('#') {
            let clean_h = h.trim_start_matches('#').trim().replace("**", "");
            if !clean_h.is_empty() {
                title = clean_h;
                break;
            }
        }
    }
    if title.is_empty() {
        title = request
            .strip_prefix("/plan")
            .unwrap_or(request)
            .trim()
            .to_string();
    }
    if title.is_empty() {
        title = "Plan".to_string();
    }

    Some(json!({
        "id": format!("plan-{}", &Uuid::new_v4().simple().to_string()[..10]),
        "chatId": chat_id,
        "title": clip_str(&title, 80),
        "request": request,
        "source": "plan",
        "state": "proposed",
        "steps": steps,
        "createdAt": now_ms(),
        "updatedAt": now_ms(),
        "goalStarted": false,
    }))
}

fn format_plan_as_prompt(plan: &Value) -> String {
    let mut lines = vec![
        "Carry out this plan, step by step, and tell me briefly when each step is done."
            .to_string(),
        String::new(),
    ];
    if let Some(t) = plan.get("title").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        lines.push(format!("Plan: {t}"));
    }
    if let Some(steps) = plan.get("steps").and_then(Value::as_array) {
        for (i, s) in steps.iter().enumerate() {
            let txt = s.get("text").and_then(Value::as_str).unwrap_or("");
            let det = s.get("detail").and_then(Value::as_str).unwrap_or("");
            if det.is_empty() {
                lines.push(format!("{}. {txt}", i + 1));
            } else {
                lines.push(format!("{}. {txt} ({det})", i + 1));
            }
        }
    }
    lines.join("\n")
}

fn extract_markdown_sources(text: &str) -> Vec<Value> {
    static LINK_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let re = LINK_RE
        .get_or_init(|| Regex::new(r"\[([^\]]{2,160})\]\((https?://[^\s)]+)\)").expect("md link"));
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for cap in re.captures_iter(text) {
        let title = cap[1].trim();
        let url = cap[2].trim();
        if seen.insert(url.to_string()) {
            out.push(json!({ "title": title, "url": url }));
            if out.len() >= 20 {
                break;
            }
        }
    }
    out
}
