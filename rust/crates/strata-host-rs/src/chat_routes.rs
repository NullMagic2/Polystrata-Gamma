//! Chat streaming (`/api/chat/stream`, `/api/plan/start-goal`), reconnect attach (`/api/chat/attach`),
//! live follow-up steering (`/api/chat/steer` -> `/v1/gamma/steer` + `agent.steer_message`),
//! auto-titling (`/api/chat/title`), and agent/helper status error mapping.

use std::convert::Infallible;
use std::env;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use axum::body::Body;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::Response;
use bytes::Bytes;
use futures_util::StreamExt;
use serde_json::{json, Value};
use strata_core::agent_api::{
    AgentEndpoint, AgentFrameSink, AgentTurnRequest, CancelToken,
};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::chats::valid_chat_id;
use crate::files::{history_with_skills, select_skills, validate_chat_images, with_skills};
use crate::native_control::NativeInstance;
use crate::providers::answer_speed;
use crate::util::{err_resp, err_resp_extra, json_resp};
use crate::HostState;

const SYSTEM_PROMPT_DEFAULT: &str =
    "You are PolyStrata, a helpful local-first AI assistant running on the user's computer.";

#[derive(Clone)]
pub struct LivePlainChat {
    pub instance: NativeInstance,
    pub stream_id: String,
    pub cancel: CancelToken,
}

pub fn map_agent_error_status(err: &anyhow::Error, default_status: StatusCode) -> StatusCode {
    let msg = err.to_string();
    if msg.contains("steer-empty") {
        return StatusCode::BAD_REQUEST;
    }
    if [
        "steer-idle",
        "approval-gone",
        "question-gone",
        "plan-gone",
        "plan-used",
        "queue-idle",
        "queue-gone",
        "helper-idle",
        "helper-refused",
        "helper-gone",
        "mode-unavailable",
        "already running",
    ]
    .iter()
    .any(|code| msg.contains(code))
    {
        return StatusCode::CONFLICT;
    }
    default_status
}

pub fn clean_generated_title(raw: &str) -> Option<String> {
    let first_line = raw
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    let trimmed = first_line
        .trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | '*' | '#' | '.' | ':'))
        .trim();
    if trimmed.is_empty() {
        return None;
    }
    let clipped: String = trimmed.chars().take(64).collect();
    Some(clipped.trim().to_string()).filter(|s| !s.is_empty())
}

pub async fn handle_chat_title(state: &Arc<HostState>, body: &Value) -> Response {
    let prompt = body
        .get("prompt")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    if prompt.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "prompt is required");
    }
    let answer = body
        .get("answer")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let sys_msg = "Write a concise 3 to 6 word title for this conversation. Output only the title, without quotes or punctuation.";
    let user_msg = format!(
        "User: {}\nAssistant: {}",
        prompt.chars().take(500).collect::<String>(),
        answer.chars().take(500).collect::<String>()
    );

    let asked_native = body.get("nativeModelId").and_then(|v| v.as_str());
    if state.native.has_live() || asked_native.is_some() {
        if let Ok(inst) = state.native.resolve_instance(asked_native) {
            if inst.slots <= 1 && inst.active_requests > 0 {
                return json_resp(StatusCode::OK, json!({ "title": Value::Null }));
            }
            let client = reqwest::Client::builder()
                .timeout(Duration::from_secs(10))
                .build()
                .unwrap_or_else(|_| reqwest::Client::new());
            let mut req = client
                .post(format!("{}/v1/chat/completions", inst.base_url))
                .json(&json!({
                    "model": inst.model,
                    "messages": [
                        { "role": "system", "content": sys_msg },
                        { "role": "user", "content": user_msg },
                    ],
                    "temperature": 0.2,
                    "reasoning_effort": "none",
                    "max_tokens": 24,
                    "stream": false,
                }));
            if !inst.api_key.is_empty() {
                req = req.bearer_auth(&inst.api_key);
            }
            if let Ok(resp) = req.send().await {
                if resp.status().is_success() {
                    if let Ok(payload) = resp.json::<Value>().await {
                        let content = payload
                            .get("choices")
                            .and_then(|c| c.get(0))
                            .and_then(|c| c.get("message"))
                            .and_then(|m| m.get("content"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        return json_resp(
                            StatusCode::OK,
                            json!({ "title": clean_generated_title(content) }),
                        );
                    }
                }
            }
            return json_resp(StatusCode::OK, json!({ "title": Value::Null }));
        }
    }

    if let Some(rem) = body.get("remoteModel") {
        if rem.get("connectionId").is_some() && rem.get("modelId").is_some() {
            let collected = Arc::new(parking_lot::Mutex::new(String::new()));
            let coll_clone = collected.clone();
            let cancel = CancelToken::new();
            let sink: AgentFrameSink = Arc::new(move |frame: Value| {
                if frame.get("type").and_then(|v| v.as_str()) == Some("delta") {
                    if let Some(t) = frame.get("text").and_then(|v| v.as_str()) {
                        coll_clone.lock().push_str(t);
                    }
                }
            });
            let _ = tokio::time::timeout(
                Duration::from_secs(10),
                state.providers.stream_completion(
                    rem,
                    &user_msg,
                    &[],
                    sys_msg,
                    &[],
                    Some("off"),
                    &cancel,
                    &sink,
                ),
            )
            .await;
            let txt = collected.lock().clone();
            return json_resp(
                StatusCode::OK,
                json!({ "title": clean_generated_title(&txt) }),
            );
        }
    }

    json_resp(StatusCode::OK, json!({ "title": Value::Null }))
}

async fn post_gamma_steer(
    base_url: &str,
    api_key: &str,
    stream_id: &str,
    message: &str,
) -> bool {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());
    let base = base_url.trim().trim_end_matches('/');
    let steer_url = if base.ends_with("/v1") {
        format!("{base}/gamma/steer")
    } else {
        format!("{base}/v1/gamma/steer")
    };
    let mut req = client
        .post(steer_url)
        .json(&json!({
            "id": stream_id,
            "text": message,
        }));
    if !api_key.is_empty() {
        req = req.bearer_auth(api_key);
    }
    if let Ok(resp) = req.send().await {
        if resp.status().is_success() {
            if let Ok(receipt) = resp.json::<Value>().await {
                if receipt.get("delivered").and_then(|v| v.as_bool()) == Some(true) {
                    return true;
                }
            }
        }
    }
    false
}

pub async fn handle_chat_steer(state: &Arc<HostState>, body: &Value) -> Response {
    let session_id = body
        .get("sessionId")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if !valid_chat_id(session_id) {
        return err_resp(StatusCode::BAD_REQUEST, "That is not a chat id.");
    }
    let message = body.get("message").and_then(|v| v.as_str()).unwrap_or("");

    let live_opt = state.live_plain_chats.read().get(session_id).cloned();
    if let Some(live) = live_opt {
        if message.trim().is_empty() || message.len() > 16384 {
            return err_resp(StatusCode::CONFLICT, "Follow-up unavailable");
        }
        if post_gamma_steer(
            &live.instance.base_url,
            &live.instance.api_key,
            &live.stream_id,
            message,
        )
        .await
        {
            return json_resp(StatusCode::OK, json!({ "delivered": true }));
        }
        return err_resp(StatusCode::CONFLICT, "Follow-up unavailable");
    }

    if message.trim().is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "Follow-up message cannot be empty.");
    }
    // If an active agent turn is currently streaming from a local Polystrata server,
    // interrupt and steer it mid-generation via `/v1/gamma/steer` immediately.
    if message.len() <= 16384 {
        if let Some((base_url, api_key, live_id)) = state.agent.live_steer_target(session_id) {
            if post_gamma_steer(&base_url, &api_key, &live_id, message).await {
                return json_resp(StatusCode::OK, json!({ "delivered": true }));
            }
        }
    }
    match state.agent.steer_message(session_id, message) {
        Ok(val) => json_resp(StatusCode::OK, val),
        Err(err) => err_resp(
            map_agent_error_status(&err, StatusCode::CONFLICT),
            err.to_string(),
        ),
    }
}

pub async fn handle_chat_stop(state: &Arc<HostState>, body: &Value) -> Response {
    let Some(session_id) = body.get("sessionId").and_then(|v| v.as_str()) else {
        return err_resp(StatusCode::BAD_REQUEST, "sessionId is required");
    };
    if let Some(trial_id) = state.timeskip.active_for_chat(session_id) {
        let stopped = state.timeskip.stop(&trial_id);
        return json_resp(
            StatusCode::OK,
            json!({ "stopped": stopped, "ended": "time-skip" }),
        );
    }
    if let Some(live) = state.live_plain_chats.write().remove(session_id) {
        live.cancel.cancel();
        return json_resp(StatusCode::OK, json!({ "stopped": true }));
    }
    match state.agent.stop(session_id).await {
        Ok(val) => json_resp(StatusCode::OK, val),
        Err(err) => err_resp(StatusCode::BAD_GATEWAY, err.to_string()),
    }
}

pub async fn handle_chat_attach(state: Arc<HostState>, body: Value) -> Response {
    let session_id = body
        .get("sessionId")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if session_id.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "sessionId is required");
    }
    let request_id = body
        .get("requestId")
        .and_then(|v| v.as_str())
        .map(String::from);

    if !state.agent.is_running(&session_id) && request_id.is_none() {
        return err_resp_extra(
            StatusCode::NOT_FOUND,
            "There is no turn to take over.",
            Some("no-turn"),
            None,
        );
    }

    let (tx, rx) = mpsc::channel::<std::result::Result<Bytes, Infallible>>(128);
    let cancel = CancelToken::new();
    let tx_sink = tx.clone();
    let sink: AgentFrameSink = Arc::new(move |frame: Value| {
        if let Ok(mut s) = serde_json::to_vec(&frame) {
            s.push(b'\n');
            let _ = tx_sink.try_send(Ok(Bytes::from(s)));
        }
    });

    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<bool>();
    tokio::spawn(async move {
        let fut_opt = state.agent.attach(
            &session_id,
            request_id.as_deref(),
            sink,
            cancel,
        );
        match fut_opt {
            Some(fut) => {
                let _ = ready_tx.send(true);
                fut.await;
                drop(tx);
            }
            None => {
                let _ = ready_tx.send(false);
            }
        }
    });

    match ready_rx.await {
        Ok(true) => build_ndjson_response(rx),
        _ => err_resp_extra(
            StatusCode::NOT_FOUND,
            "There is no turn to take over.",
            Some("no-turn"),
            None,
        ),
    }
}

fn build_ndjson_response(
    mut rx: mpsc::Receiver<std::result::Result<Bytes, Infallible>>,
) -> Response {
    let (out_tx, out_rx) = mpsc::channel::<std::result::Result<Bytes, Infallible>>(128);
    tokio::spawn(async move {
        let mut keepalive = tokio::time::interval(Duration::from_secs(15));
        keepalive.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let _ = keepalive.tick().await;
        loop {
            tokio::select! {
                item = rx.recv() => {
                    match item {
                        Some(frame) => {
                            if out_tx.send(frame).await.is_err() {
                                break;
                            }
                        }
                        None => break,
                    }
                }
                _ = keepalive.tick() => {
                    if out_tx.send(Ok(Bytes::from_static(b"\n"))).await.is_err() {
                        break;
                    }
                }
            }
        }
    });

    let mut resp = Response::new(Body::from_stream(ReceiverStream::new(out_rx)));
    *resp.status_mut() = StatusCode::OK;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/x-ndjson; charset=utf-8"),
    );
    resp.headers_mut().insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache, no-transform"),
    );
    resp.headers_mut()
        .insert(header::CONNECTION, HeaderValue::from_static("keep-alive"));
    resp
}

pub async fn handle_chat_stream(
    state: Arc<HostState>,
    is_start_goal: bool,
    mut body: Value,
) -> Response {
    if is_start_goal {
        let plan_id = body.get("planId").and_then(|v| v.as_str()).unwrap_or("");
        if plan_id.is_empty() {
            return err_resp(StatusCode::BAD_REQUEST, "planId is required");
        }
        body["message"] = json!("/plan start");
    }

    let chat_id_opt = body
        .get("sessionId")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(String::from);

    let mut raw_images: Vec<Value> = body
        .get("images")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    if let Some(id_arr) = body.get("imageIds").and_then(|v| v.as_array()) {
        let ids: Vec<String> = id_arr
            .iter()
            .filter_map(|v| v.as_str().map(String::from))
            .collect();
        if !ids.is_empty() {
            match state
                .uploads
                .data_urls(chat_id_opt.as_deref().unwrap_or(""), &ids)
            {
                Ok(resolved) => raw_images.extend(resolved),
                Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
            }
        }
    }
    let images = match validate_chat_images(&raw_images) {
        Ok(imgs) => imgs,
        Err(e) => return err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    };

    let remote_sel = body.get("remoteModel").filter(|v| v.is_object()).cloned();
    let asked_native_id = body
        .get("nativeModelId")
        .and_then(|v| v.as_str())
        .map(String::from);

    if !images.is_empty() {
        if let Some(ref rem) = remote_sel {
            match state.providers.resolve(rem) {
                Ok((conn, model)) => {
                    if conn.protocol != "openai-chat" || model.vision == Some(false) {
                        return err_resp(
                            StatusCode::CONFLICT,
                            "This API model does not support picture reading.",
                        );
                    }
                }
                Err(e) => return err_resp(StatusCode::CONFLICT, e.to_string()),
            }
        } else {
            match state.native.resolve_instance(asked_native_id.as_deref()) {
                Ok(inst) => {
                    if !inst.vision {
                        return err_resp(
                            StatusCode::CONFLICT,
                            "This model was started without picture reading. Open Models, turn on Read pictures and load it again, or choose a model that reads pictures.",
                        );
                    }
                }
                Err(e) => return err_resp(StatusCode::CONFLICT, e.to_string()),
            }
        }
    }

    let message = if body.get("goalAction").and_then(|v| v.as_str()) == Some("resume") {
        "/goal resume".to_string()
    } else {
        body.get("message")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string()
    };
    if message.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "message is required");
    }

    let workspace_id = body
        .get("workspaceId")
        .and_then(|v| v.as_str())
        .map(String::from);

    let (tx, rx) = mpsc::channel::<std::result::Result<Bytes, Infallible>>(256);
    let write_frame: AgentFrameSink = {
        let tx_clone = tx.clone();
        Arc::new(move |frame: Value| {
            if let Ok(mut bytes) = serde_json::to_vec(&frame) {
                bytes.push(b'\n');
                let _ = tx_clone.try_send(Ok(Bytes::from(bytes)));
            }
        })
    };

    tokio::spawn(async move {
        let turn_cwd = chat_id_opt
            .as_deref()
            .and_then(|cid| state.chat_folders.get(cid))
            .unwrap_or_else(|| state.store.workspace_path_for(workspace_id.as_deref()));
        let mode = body
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or("manual")
            .to_string();
        let chat_only = mode == "chat";
        let agent_disabled_env = env::var("STRATA_AGENT").ok().as_deref() == Some("off");
        let agent_explicit_off = body.get("agent") == Some(&Value::Bool(false))
            || body.get("tools") == Some(&Value::Bool(false))
            || chat_only;

        let endpoint_opt = resolve_turn_endpoint(
            &state,
            remote_sel.as_ref(),
            asked_native_id.as_deref(),
            body.get("thinking").and_then(|v| v.as_str()),
            body.get("thinkingBudget").and_then(|v| v.as_u64()),
        );

        let agent_status = state.agent.status();
        let agent_available =
            agent_status.get("state").and_then(|v| v.as_str()) != Some("unavailable");

        if let (Some(ref chat_id), Some(ref endpoint)) = (&chat_id_opt, &endpoint_opt) {
            if !agent_disabled_env && !agent_explicit_off && agent_available {
                if let Some(skipped) = agent_status.get("skippedServers").and_then(|v| v.as_array())
                {
                    for s in skipped {
                        write_frame(json!({
                            "type": "notice",
                            "code": "mcp-skipped",
                            "server": s,
                        }));
                    }
                }

                let attached_files = state.attachments.take(chat_id);
                state.skills.sync_agent_skills(workspace_id.as_deref());
                let skills_dir = state.skills.agent_skills_dir.clone();
                let current_skills = state.skills.current_skills();
                let selected_skills =
                    select_skills(&current_skills, &message, workspace_id.as_deref());
                let selected_ids: Vec<String> =
                    selected_skills.iter().map(|s| s.id.clone()).collect();
                state.skills.note_skill_use(&selected_ids, &state.hub);
                let applied_skill_names: Vec<String> =
                    selected_skills.into_iter().map(|s| s.name).collect();
                let rules_block = state.user_rules.prompt_block();
                let history: Vec<Value> = body
                    .get("history")
                    .and_then(|v| v.as_array())
                    .cloned()
                    .unwrap_or_default();
                let helper_limit_ms = state
                    .store
                    .helper_limit_min()
                    .map(|m| m * 60_000)
                    .unwrap_or(0);

                let cancel = CancelToken::new();
                let req_id = state.serving.open_request(
                    "PolyStrata Agent",
                    "/chat/stream",
                    None,
                    &endpoint.model_id,
                    endpoint.instance_id.clone(),
                    Vec::new(),
                    Some(cancel.clone()),
                );
                state.serving.mark_generating(&req_id);
                let started = Instant::now();

                // Match `tool-loading.mjs:useLightTools`: local models use progressive tool projection
                // (`light_tools = true`), avoiding ~5,000+ tokens of unused browser/MCP/planning schemas on
                // every step while expanding monotonically on demand.
                let turn_req = AgentTurnRequest {
                    chat_id: chat_id.clone(),
                    request_id: Some(req_id.clone()),
                    message: message.clone(),
                    history,
                    images: images.clone(),
                    attached_files,
                    workspace_path: turn_cwd,
                    skills_dir: Some(skills_dir),
                    applied_skills: applied_skill_names,
                    system_prompt_extra: rules_block,
                    mode,
                    light_tools: !endpoint.remote_model,
                    plan_id: body
                        .get("planId")
                        .and_then(|v| v.as_str())
                        .map(String::from),
                    goal_action: body
                        .get("goalAction")
                        .and_then(|v| v.as_str())
                        .map(String::from),
                    client_time_zone: body
                        .get("timeZone")
                        .and_then(|v| v.as_str())
                        .map(String::from),
                    endpoint: endpoint.clone(),
                    tools_settings: state.store.agent_tools_profile(),
                    compaction_settings: state
                        .store
                        .compaction_view(Some((endpoint.label.clone(), endpoint.context_max))),
                    helper_limit_ms,
                };

                match state
                    .agent
                    .run_turn(turn_req, write_frame.clone(), cancel)
                    .await
                {
                    Ok(res) => {
                        let tin = res.get("tokensIn").and_then(|v| v.as_u64());
                        let tout = res.get("tokensOut").and_then(|v| v.as_u64());
                        let tps = res.get("tps").and_then(|v| v.as_f64());
                        state.serving.mark_usage(&req_id, tin, tout, tps, None);
                        state.serving.finish_request(
                            &req_id,
                            tout,
                            started.elapsed().as_millis() as u64,
                            None,
                        );
                    }
                    Err(err) => {
                        let msg = err.to_string();
                        state.serving.finish_request(
                            &req_id,
                            None,
                            started.elapsed().as_millis() as u64,
                            Some(msg.clone()),
                        );
                        write_frame(json!({
                            "type": "error",
                            "message": msg,
                            "requestId": req_id,
                        }));
                    }
                }
                drop(tx);
                return;
            } else if !agent_disabled_env && !agent_explicit_off && !agent_available {
                let reason = agent_status
                    .get("reason")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Agent harness unavailable.");
                write_frame(json!({
                    "type": "notice",
                    "code": "agent-unavailable",
                    "message": reason,
                }));
            }
        }

        run_plain_chat_turn(
            &state,
            chat_id_opt.as_deref(),
            &message,
            &body,
            &images,
            workspace_id.as_deref(),
            remote_sel.as_ref(),
            asked_native_id.as_deref(),
            &write_frame,
        )
        .await;
        drop(tx);
    });

    build_ndjson_response(rx)
}

fn resolve_turn_endpoint(
    state: &HostState,
    remote_sel: Option<&Value>,
    asked_native_id: Option<&str>,
    thinking: Option<&str>,
    thinking_budget: Option<u64>,
) -> Option<AgentEndpoint> {
    if let Some(rem) = remote_sel {
        let (conn, model) = state.providers.resolve(rem).ok()?;
        return Some(AgentEndpoint {
            instance_id: None,
            base_url: conn.base_url,
            api_key: conn.api_key,
            model_id: model.id,
            label: model.name,
            arch: None,
            protocol: conn.protocol,
            context_max: model.context_max.unwrap_or(128_000) as usize,
            slots: 8,
            vision: model.vision != Some(false),
            remote_model: true,
            reasoning_effort: thinking.map(String::from),
            reasoning_budget_tokens: thinking_budget.map(|b| b as usize),
            extra_sampling: json!({}),
            mcp_servers: json!({}),
            mcp_timeout_s: None,
        });
    }

    if let Ok(inst) = state.native.resolve_instance(asked_native_id) {
        let is_nemo = inst.arch.as_deref() == Some("nemochonk")
            || inst.model.to_ascii_lowercase().contains("nemochonk");
        // Match `nemochonk-effort.mjs:NEMO_LOCAL_EFFORTS`: default / 'medium' maps to NemoChonk's
        // concise 'low' effort so routine turns and tool loops don't spend thousands of tokens deliberating.
        let effort = if is_nemo {
            let word = match thinking
                .unwrap_or("low")
                .trim()
                .to_ascii_lowercase()
                .as_str()
            {
                "high" => "high",
                "max" | "xhigh" | "maximum" => "max",
                _ => "low",
            };
            Some(word.to_string())
        } else {
            thinking.map(|t| match t.to_ascii_lowercase().as_str() {
                "off" => "none".to_string(),
                other => other.to_string(),
            })
        };
        return Some(AgentEndpoint {
            instance_id: Some(inst.id),
            base_url: format!("{}/v1", inst.base_url),
            api_key: inst.api_key,
            model_id: inst.model,
            label: inst.label,
            arch: inst.arch,
            protocol: "openai-chat".to_string(),
            context_max: inst.context_max,
            slots: inst.slots,
            vision: inst.vision,
            remote_model: false,
            reasoning_effort: effort,
            reasoning_budget_tokens: thinking_budget
                .filter(|&b| b > 0)
                .map(|b| (b.min(262_144)) as usize),
            extra_sampling: state.native.global_sampling_overrides(),
            mcp_servers: inst.mcp_servers,
            mcp_timeout_s: inst.mcp_timeout_s,
        });
    }

    if let Ok(env_base) = env::var("STRATA_OPENAI_BASE_URL") {
        let clean = env_base.trim().trim_end_matches('/').to_string();
        if !clean.is_empty() {
            let model =
                env::var("STRATA_OPENAI_MODEL").unwrap_or_else(|_| "local-model".to_string());
            let key = env::var("STRATA_OPENAI_API_KEY").unwrap_or_default();
            return Some(AgentEndpoint {
                instance_id: None,
                base_url: clean,
                api_key: key,
                model_id: model.clone(),
                label: model,
                arch: None,
                protocol: "openai-chat".to_string(),
                context_max: 32768,
                slots: 1,
                vision: true,
                remote_model: false,
                reasoning_effort: thinking.map(String::from),
                reasoning_budget_tokens: None,
                extra_sampling: state.native.global_sampling_overrides(),
                mcp_servers: json!({}),
                mcp_timeout_s: None,
            });
        }
    }

    None
}

#[allow(clippy::too_many_arguments)]
async fn run_plain_chat_turn(
    state: &Arc<HostState>,
    chat_id: Option<&str>,
    raw_message: &str,
    body: &Value,
    images: &[Value],
    workspace_id: Option<&str>,
    remote_sel: Option<&Value>,
    asked_native_id: Option<&str>,
    on_frame: &AgentFrameSink,
) {
    let mut final_message = raw_message.to_string();
    if let Some(cid) = chat_id {
        let attached = state.attachments.take(cid);
        if !attached.is_empty() {
            let prefix: Vec<String> = attached.into_iter().map(|p| format!("@{p}")).collect();
            final_message = format!("{}\n\n{final_message}", prefix.join("\n"));
        }
    }
    let current_skills = state.skills.current_skills();
    let selected = select_skills(&current_skills, &final_message, workspace_id);
    let selected_ids: Vec<String> = selected.iter().map(|s| s.id.clone()).collect();
    state.skills.note_skill_use(&selected_ids, &state.hub);
    final_message = with_skills(&current_skills, &final_message, workspace_id);

    let raw_history: Vec<Value> = body
        .get("history")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let history = history_with_skills(&current_skills, &raw_history, workspace_id);

    let system_prompt = match state.user_rules.prompt_block() {
        Some(rules) => format!("{SYSTEM_PROMPT_DEFAULT}\n\n{rules}"),
        None => SYSTEM_PROMPT_DEFAULT.to_string(),
    };
    let thinking = body.get("thinking").and_then(|v| v.as_str());

    on_frame(json!({
        "type": "status",
        "phase": "reading",
        "code": "reading",
        "text": "Reading your message…",
    }));

    if let Some(rem) = remote_sel {
        let cancel = CancelToken::new();
        let req_id = state.serving.open_request(
            "PolyStrata chat",
            "/chat/completions",
            None,
            rem.get("modelId")
                .and_then(|v| v.as_str())
                .unwrap_or("remote"),
            None,
            Vec::new(),
            Some(cancel.clone()),
        );
        state.serving.mark_generating(&req_id);
        let started = Instant::now();
        match state
            .providers
            .stream_completion(
                rem,
                &final_message,
                &history,
                &system_prompt,
                images,
                thinking,
                &cancel,
                on_frame,
            )
            .await
        {
            Ok(res) => {
                let tin = res.get("tokensIn").and_then(|v| v.as_u64());
                let tout = res.get("tokensOut").and_then(|v| v.as_u64());
                let tps = res.get("tps").and_then(|v| v.as_f64());
                state.serving.mark_usage(&req_id, tin, tout, tps, None);
                state.serving.finish_request(
                    &req_id,
                    tout,
                    started.elapsed().as_millis() as u64,
                    None,
                );
            }
            Err(err) => {
                let msg = err.to_string();
                state.serving.finish_request(
                    &req_id,
                    None,
                    started.elapsed().as_millis() as u64,
                    Some(msg.clone()),
                );
                on_frame(json!({
                    "type": "error",
                    "message": msg,
                }));
            }
        }
        on_frame(json!({
            "type": "status",
            "phase": "idle",
        }));
        return;
    }

    let local_inst = state
        .native
        .resolve_instance(asked_native_id)
        .ok()
        .or_else(|| {
            let env_base = env::var("STRATA_OPENAI_BASE_URL").ok()?;
            let clean = env_base
                .trim()
                .trim_end_matches('/')
                .trim_end_matches("/v1")
                .to_string();
            if clean.is_empty() {
                return None;
            }
            let model =
                env::var("STRATA_OPENAI_MODEL").unwrap_or_else(|_| "local-model".to_string());
            let api_key = env::var("STRATA_OPENAI_API_KEY").unwrap_or_default();
            Some(NativeInstance {
                id: "env_local".to_string(),
                profile: String::new(),
                model: model.clone(),
                label: model,
                port: 0,
                base_url: clean,
                api_key,
                config_path: std::path::PathBuf::new(),
                mcp_servers: json!({}),
                mcp_timeout_s: None,
                status: "ready".to_string(),
                phase: "idle".to_string(),
                context_max: 32768,
                slots: 1,
                vision: true,
                arch: None,
                backend: None,
                resource_profile: None,
                gpus: Vec::new(),
                vram_mib: 0,
                output_tps: 0.0,
                prompt_tps: 0.0,
                active_requests: 0,
                drafting_note: None,
                error: None,
                started_at: String::new(),
            })
        });

    let Some(inst) = local_inst else {
        on_frame(json!({
            "type": "error",
            "message": "No model is loaded. Open Models to load a local model, or connect an API provider in Settings.",
        }));
        on_frame(json!({ "type": "status", "phase": "idle" }));
        return;
    };

    let cancel = CancelToken::new();
    // 48 lowercase hex chars matching `strata_serve_rs::steering::is_valid_live_id` (`^[a-f0-9]{48}$`).
    let u1 = uuid::Uuid::new_v4().simple().to_string();
    let u2 = uuid::Uuid::new_v4().simple().to_string();
    let stream_id = format!("{u1}{}", &u2[..16]);
    if let Some(cid) = chat_id {
        state.live_plain_chats.write().insert(
            cid.to_string(),
            LivePlainChat {
                instance: inst.clone(),
                stream_id: stream_id.clone(),
                cancel: cancel.clone(),
            },
        );
    }

    let req_id = state.serving.open_request(
        "PolyStrata chat",
        "/chat/completions",
        None,
        &inst.model,
        Some(inst.id.clone()),
        inst.gpus.iter().map(|g| g.to_string()).collect(),
        Some(cancel.clone()),
    );
    state.serving.mark_generating(&req_id);

    let outcome = stream_local_openai_turn(
        &inst,
        &stream_id,
        &final_message,
        &history,
        &system_prompt,
        images,
        thinking,
        &state.native.global_sampling_overrides(),
        &cancel,
        on_frame,
    )
    .await;

    if let Some(cid) = chat_id {
        state.live_plain_chats.write().remove(cid);
    }

    match outcome {
        Ok((tin, tout, tps, ttft_ms, dur_ms)) => {
            state.serving.mark_usage(&req_id, tin, tout, tps, None);
            state.serving.finish_request(&req_id, tout, dur_ms, None);
            state.monitor.record_request(tin, tout, tps, ttft_ms, None);
        }
        Err(err) => {
            let msg = if cancel.is_cancelled() {
                "Request cancelled.".to_string()
            } else {
                err.to_string()
            };
            state.serving.finish_request(&req_id, None, 0, Some(msg.clone()));
            if !cancel.is_cancelled() {
                on_frame(json!({
                    "type": "error",
                    "message": msg,
                }));
            }
        }
    }
    on_frame(json!({ "type": "status", "phase": "idle" }));
}

#[allow(clippy::too_many_arguments)]
async fn stream_local_openai_turn(
    inst: &NativeInstance,
    stream_id: &str,
    message: &str,
    history: &[Value],
    system_prompt: &str,
    images: &[Value],
    thinking: Option<&str>,
    global_sampling: &Value,
    cancel: &CancelToken,
    on_frame: &AgentFrameSink,
) -> Result<(Option<u64>, Option<u64>, Option<f64>, Option<u64>, u64)> {
    let mut msgs = Vec::with_capacity(history.len() + 2);
    if !system_prompt.is_empty() {
        msgs.push(json!({ "role": "system", "content": system_prompt }));
    }
    for m in history {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if matches!(role, "user" | "assistant") {
            if let Some(c) = m.get("content") {
                msgs.push(json!({ "role": role, "content": c }));
            }
        }
    }
    let user_content = if !images.is_empty() {
        let mut parts = vec![json!({ "type": "text", "text": message })];
        for img in images {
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
    msgs.push(json!({ "role": "user", "content": user_content }));

    let mut payload = json!({
        "id": stream_id,
        "gamma_live_id": stream_id,
        "model": inst.model,
        "messages": msgs,
        "stream": true,
        "stream_options": { "include_usage": true },
    });
    if let (Some(dst), Some(src)) = (payload.as_object_mut(), global_sampling.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    }
    if let Some(t) = thinking {
        let lowered = t.to_ascii_lowercase();
        let effort = match lowered.as_str() {
            "off" => "none",
            other => other,
        };
        payload["reasoning_effort"] = json!(effort);
    }

    let url = format!("{}/v1/chat/completions", inst.base_url);
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .build()?;
    let mut req = client
        .post(&url)
        .header("content-type", "application/json")
        .header("x-strata-stream-id", stream_id)
        .json(&payload);
    if !inst.api_key.is_empty() {
        req = req.bearer_auth(&inst.api_key);
    }

    let started = Instant::now();
    let resp = tokio::select! {
        _ = cancel.cancelled() => bail!("Request cancelled."),
        r = req.send() => r?,
    };
    if !resp.status().is_success() {
        let status = resp.status().as_u16();
        let err_txt = resp.text().await.unwrap_or_default();
        bail!(
            "Local model server returned HTTP {status}{}",
            if err_txt.is_empty() {
                String::new()
            } else {
                format!(": {}", err_txt.chars().take(240).collect::<String>())
            }
        );
    }

    on_frame(json!({
        "type": "start",
        "model": inst.label,
        "contextMax": inst.context_max,
        "demo": false,
    }));

    let mut stream = resp.bytes_stream();
    let mut buf = String::new();
    let mut tokens_in: Option<u64> = None;
    let mut tokens_out: Option<u64> = None;
    let mut reported_tps: Option<f64> = None;
    let mut first_token_ms: Option<u64> = None;
    let mut saw_writing = false;
    let mut saw_thinking = false;
    let mut chunk_count = 0u64;

    loop {
        let next_item = tokio::select! {
            _ = cancel.cancelled() => bail!("Request cancelled."),
            item = stream.next() => item,
        };
        let Some(chunk_res) = next_item else {
            break;
        };
        let chunk = chunk_res?;
        buf.push_str(&String::from_utf8_lossy(&chunk));

        while let Some(pos) = buf.find('\n') {
            let line = buf[..pos].trim_end_matches('\r').to_string();
            buf.drain(..=pos);
            let Some(rest) = line.strip_prefix("data:") else {
                continue;
            };
            let trimmed = rest.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed == "[DONE]" {
                let dur = started.elapsed().as_millis() as u64;
                let out_cnt = tokens_out.or(if chunk_count > 0 {
                    Some(chunk_count)
                } else {
                    None
                });
                let final_tps = reported_tps.or_else(|| answer_speed(out_cnt, dur, first_token_ms));
                on_frame(json!({
                    "type": "done",
                    "tokensIn": tokens_in,
                    "tokensOut": out_cnt,
                    "usageSource": if tokens_in.is_some() && tokens_out.is_some() { "reported" } else { "estimated" },
                    "durationMs": dur,
                    "ttftMs": first_token_ms,
                    "tps": final_tps,
                }));
                return Ok((tokens_in, out_cnt, final_tps, first_token_ms, dur));
            }

            let Ok(data) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };
            if let Some(err_msg) = data
                .get("error")
                .and_then(|e| e.get("message").or(Some(e)))
                .and_then(|v| v.as_str())
            {
                bail!("{err_msg}");
            }

            if let Some(u) = data.get("usage") {
                if let Some(p) = u.get("prompt_tokens").and_then(|v| v.as_u64()) {
                    tokens_in = Some(p);
                }
                if let Some(c) = u.get("completion_tokens").and_then(|v| v.as_u64()) {
                    tokens_out = Some(c);
                }
            }
            if let Some(pred_tps) = data
                .get("timings")
                .and_then(|t| t.get("predicted_per_second"))
                .and_then(|v| v.as_f64())
            {
                reported_tps = Some((pred_tps * 10.0).round() / 10.0);
            }

            if let Some(fu) = data.get("gamma_follow_up").filter(|v| v.is_object()) {
                on_frame(json!({
                    "type": "agent-follow-up",
                    "message": fu,
                }));
            }

            if let Some(choice) = data
                .get("choices")
                .and_then(|c| c.as_array())
                .and_then(|a| a.first())
            {
                let delta = choice.get("delta");
                if let Some(r_txt) = delta
                    .and_then(|d| d.get("reasoning_content").or_else(|| d.get("reasoning")))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    if first_token_ms.is_none() {
                        first_token_ms = Some(started.elapsed().as_millis() as u64);
                    }
                    chunk_count += 1;
                    if !saw_thinking {
                        saw_thinking = true;
                        on_frame(json!({
                            "type": "status",
                            "phase": "thinking",
                            "code": "thinking",
                            "text": "Thinking…",
                        }));
                    }
                    on_frame(json!({
                        "type": "reasoning",
                        "text": r_txt,
                    }));
                }

                if let Some(c_txt) = delta
                    .and_then(|d| d.get("content"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    if first_token_ms.is_none() {
                        first_token_ms = Some(started.elapsed().as_millis() as u64);
                    }
                    chunk_count += 1;
                    if !saw_writing {
                        saw_writing = true;
                        on_frame(json!({
                            "type": "status",
                            "phase": "writing",
                            "code": "writing",
                            "text": "Writing…",
                        }));
                    }
                    on_frame(json!({
                        "type": "delta",
                        "text": c_txt,
                    }));
                }
            }
        }
    }

    let dur = started.elapsed().as_millis() as u64;
    let out_cnt = tokens_out.or(if chunk_count > 0 {
        Some(chunk_count)
    } else {
        None
    });
    let final_tps = reported_tps.or_else(|| answer_speed(out_cnt, dur, first_token_ms));
    on_frame(json!({
        "type": "done",
        "tokensIn": tokens_in,
        "tokensOut": out_cnt,
        "usageSource": if tokens_in.is_some() && tokens_out.is_some() { "reported" } else { "estimated" },
        "durationMs": dur,
        "ttftMs": first_token_ms,
        "tps": final_tps,
    }));
    Ok((tokens_in, out_cnt, final_tps, first_token_ms, dur))
}
