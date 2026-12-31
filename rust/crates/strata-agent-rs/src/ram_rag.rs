//! Per-Conversation WAL SQLite FTS5 Context Archive (`ram_rag.rs`).
//!
//! Replaces `app/host/server/agent/ram-rag-context.mjs`, `context-budget.mjs`, and
//! monotonic tool projection from `tool-loading.mjs`:
//! - Isolates every conversation into `<data_dir>/agent/ram-rag/<chat_hash>.sqlite` (WAL + FTS5)
//!   so different conversations never share or pollute each other's archive or cache.
//! - Archives older turns on balanced tool-call boundaries and stubs oversized tool outputs
//!   (`> 18_000` chars live, `> 6_000` chars on rollover).
//! - Preserves media pointers (`[media pointer (...)]`) and latest `todo_write` checklist state.
//! - Pins a deterministic `[RAM-RAG Archive Checkpoint ...]` message immediately after the
//!   leading system prompt for 100% local KV/SSM prefix cache reuse across turns.
//! - Serves verbatim `context_recall` lookups by exact `chunk_id` (+ `part`) or FTS5 BM25 `query`.
//! - Projects `[AVAILABLE_TOOLS]` monotonically per conversation and never advertises `workflow`
//!   in `planning`.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use parking_lot::Mutex;
use regex::Regex;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

pub const DEFAULT_MAX_ACTIVE_TOKENS: usize = 24_000;
pub const MIN_ACTIVE_TOKENS: usize = 8_192;
pub const SUBAGENT_MIN_ACTIVE_TOKENS: usize = 2_048;
pub const MAX_ACTIVE_TOKENS: usize = 131_072;

pub const CHARS_PER_TOKEN: usize = 4;
const BLOCK_OVERHEAD: usize = 4;
const MESSAGE_OVERHEAD: usize = 4;
pub const IMAGE_TOKENS: usize = 1024;

const CHUNK_CHARS: usize = 1_800;
const MIN_ARCHIVE_SOURCE_TOKENS: usize = 480;
const MAX_CHECKPOINT_CHARS: usize = 6_400;
const MAX_RECALL_CHARS: usize = 6_000;
const MIN_RETAIN_TAIL_TOKENS: usize = 1_200;
const MAX_RETAIN_TAIL_TOKENS: usize = 12_288;
const MIN_WORKING_HEADROOM_TOKENS: usize = 8_192;
const MIN_ROLLOVER_ARCHIVE_TOKENS: usize = 2_048;
pub const LIVE_OVERSIZED_TOOL_CHARS: usize = 18_000;
pub const ROLLOVER_TOOL_STUB_CHARS: usize = 6_000;
const FALLBACK_SCAN_LIMIT: usize = 400;

pub const RAM_RAG_MARKER: &str = "[RAM-RAG Archive Checkpoint";
pub const ARCHIVED_STUB_MARKER: &str = "[archived to RAM-RAG";
pub const RECALL_TOOL_NAME: &str = "context_recall";

/// Tool groups available for progressive `load_tools` activation.
/// Note: `workflow` is intentionally NEVER included in `planning` or any tool catalog.
pub const TOOL_LOADER_GROUPS: &[&str] = &[
    "workspace",
    "files",
    "web",
    "visual_browser",
    "memory",
    "jobs",
    "helpers",
    "planning",
    "extensions",
];

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Resolve active prompt token budget (`None` when archiving is disabled via `0`).
pub fn resolve_active_budget(
    context_window: usize,
    configured_max_tokens: Option<usize>,
) -> Option<usize> {
    if configured_max_tokens == Some(0) {
        return None;
    }

    let (configured, floor) = if let Some(n) = configured_max_tokens {
        if n >= MIN_ACTIVE_TOKENS {
            (n.min(MAX_ACTIVE_TOKENS), MIN_ACTIVE_TOKENS)
        } else if n >= SUBAGENT_MIN_ACTIVE_TOKENS {
            (n, SUBAGENT_MIN_ACTIVE_TOKENS)
        } else {
            (DEFAULT_MAX_ACTIVE_TOKENS, MIN_ACTIVE_TOKENS)
        }
    } else if let Ok(raw) = std::env::var("STRATA_RAM_RAG_MAX_ACTIVE_TOKENS") {
        let trimmed = raw.trim();
        if trimmed == "0" {
            return None;
        }
        if let Ok(parsed) = trimmed.parse::<usize>() {
            if parsed >= MIN_ACTIVE_TOKENS {
                (parsed.min(MAX_ACTIVE_TOKENS), MIN_ACTIVE_TOKENS)
            } else {
                (DEFAULT_MAX_ACTIVE_TOKENS, MIN_ACTIVE_TOKENS)
            }
        } else {
            (DEFAULT_MAX_ACTIVE_TOKENS, MIN_ACTIVE_TOKENS)
        }
    } else {
        (DEFAULT_MAX_ACTIVE_TOKENS, MIN_ACTIVE_TOKENS)
    };

    if context_window > 0 {
        let window_cap = ((context_window as f64) * 0.65).floor() as usize;
        Some(floor.max(configured.min(window_cap)))
    } else {
        Some(configured)
    }
}

/// Strip `reasoning_content` / `reasoning` strictly BEFORE the last human `user` turn while
/// keeping all tool-step assistant reasoning ON or AFTER `last_user` untouched so active
/// multi-step tool-loop KV / Mamba-2 prefix caches stay 100% intact (`frontend.py:59-64`).
pub fn strip_stale_reasoning(messages: &mut [Value]) {
    let last_user = messages.iter().rposition(|m| {
        if m.get("role").and_then(Value::as_str) != Some("user") {
            return false;
        }
        if let Some(kind) = m
            .get("source")
            .and_then(|s| s.get("kind"))
            .and_then(Value::as_str)
        {
            if kind != "user" {
                return false;
            }
        }
        let txt = message_text(m);
        let trimmed = txt.trim_start();
        !trimmed.starts_with("Attached image(s) from tool ")
            && !trimmed.starts_with("Tool screenshot:")
            && !trimmed.starts_with("Rendered screenshot from ")
            && !trimmed.contains(RAM_RAG_MARKER)
    });
    let Some(cutoff) = last_user else {
        return;
    };
    for msg in &mut messages[..cutoff] {
        if msg.get("role").and_then(Value::as_str) == Some("assistant") {
            if let Some(obj) = msg.as_object_mut() {
                obj.remove("reasoning_content");
                obj.remove("reasoning");
            }
        }
    }
}

/// Pre-computed digest of older turns ready for async LLM token summarization (no locks held).
#[derive(Debug, Clone)]
pub struct SummarizationDigest {
    pub sys_end: usize,
    pub cut: usize,
    pub source_tokens: usize,
    pub prior_summary: Option<String>,
    pub transcript: String,
}

fn extract_checkpoint_summary(text: &str) -> Option<String> {
    const HEADING: &str = "### Summarized Progress & Findings";
    let pos = text.find(HEADING)?;
    let after = text[pos + HEADING.len()..].trim_start();
    let end = after.find("\n### ").unwrap_or(after.len());
    let extracted = after[..end].trim();
    if extracted.is_empty() {
        None
    } else {
        Some(extracted.to_string())
    }
}

/// Prepare a bounded transcript of older messages (`body[..cut]`) for LLM token summarization,
/// preserving balanced tool-call / tool-result boundaries in the retained tail (`body[cut..]`).
pub fn prepare_summarization_digest(
    messages: &[Value],
    retain_tail_tokens: usize,
) -> Option<SummarizationDigest> {
    let mut sys_end = 0;
    while sys_end < messages.len()
        && messages[sys_end].get("role").and_then(Value::as_str) == Some("system")
    {
        sys_end += 1;
    }
    let body = &messages[sys_end..];
    if body.len() < 3 {
        return None;
    }
    let cut = find_rollover_cut(body, 0, retain_tail_tokens.max(600));
    if cut < 2 || cut > body.len() {
        return None;
    }
    let slice = &body[..cut];
    let source_tokens: usize = slice.iter().map(estimate_message).sum();
    if source_tokens < 160 {
        return None;
    }

    let mut prior_summary = None;
    let mut lines: Vec<String> = Vec::new();
    let mut total_chars = 0usize;
    const MAX_DIGEST_CHARS: usize = 12_000;

    for msg in slice {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        let raw_txt = message_text(msg);
        if raw_txt.contains(RAM_RAG_MARKER) {
            if let Some(prev) = extract_checkpoint_summary(&raw_txt) {
                prior_summary = Some(prev);
            }
            continue;
        }
        let mut entry = String::new();
        match role {
            "user" => {
                let clean = raw_txt.trim();
                if !clean.is_empty() {
                    entry = format!("USER: {}", clip_multiline(clean, 1_200));
                }
            }
            "assistant" => {
                let mut parts = Vec::new();
                let clean = raw_txt.trim();
                if !clean.is_empty() {
                    parts.push(clip_multiline(clean, 1_200));
                }
                let tcs = extract_tool_calls(msg);
                if !tcs.is_empty() {
                    let calls_desc: Vec<String> = tcs
                        .into_iter()
                        .map(|tc| {
                            if tc.target.is_empty() {
                                format!("{}({})", tc.name, clip_one_line(&tc.args_raw, 140))
                            } else {
                                format!("{}[{}]", tc.name, clip_one_line(&tc.target, 140))
                            }
                        })
                        .collect();
                    parts.push(format!("Tool calls: {}", calls_desc.join(", ")));
                }
                if !parts.is_empty() {
                    entry = format!("ASSISTANT: {}", parts.join(" | "));
                }
            }
            "tool" => {
                let tname = msg.get("name").and_then(Value::as_str).unwrap_or("tool");
                let clean = raw_txt.trim();
                if !clean.is_empty() {
                    entry = format!("TOOL ({tname}): {}", clip_multiline(clean, 1_100));
                }
            }
            _ => {}
        }
        if !entry.is_empty() {
            if total_chars + entry.len() > MAX_DIGEST_CHARS {
                let rem = MAX_DIGEST_CHARS.saturating_sub(total_chars);
                if rem > 120 {
                    lines.push(clip_multiline(&entry, rem));
                }
                break;
            }
            total_chars += entry.len() + 1;
            lines.push(entry);
        }
    }

    if lines.is_empty() && prior_summary.is_none() {
        return None;
    }

    Some(SummarizationDigest {
        sys_end,
        cut,
        source_tokens,
        prior_summary,
        transcript: lines.join("\n"),
    })
}

/// Deterministic filename hash for per-conversation SQLite isolation.
pub fn chat_db_hash(chat_id: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(chat_id.as_bytes());
    let digest = hasher.finalize();
    hex::encode(&digest[..16])
}

/// Estimate token cost of a single OpenAI/internal chat message (`4` chars/token + block overhead).
pub fn estimate_message(msg: &Value) -> usize {
    let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
    if role == "system" {
        let chars = match msg.get("content") {
            Some(Value::String(s)) => s.len(),
            Some(Value::Array(arr)) => arr
                .iter()
                .map(|b| {
                    b.get("text")
                        .and_then(Value::as_str)
                        .map(|s| s.len())
                        .unwrap_or_else(|| b.to_string().len())
                })
                .sum(),
            _ => 0,
        };
        if chars == 0 {
            return 0;
        }
        return chars.div_ceil(CHARS_PER_TOKEN) + MESSAGE_OVERHEAD;
    }

    let mut tokens = MESSAGE_OVERHEAD;
    if let Some(r) = msg
        .get("reasoning_content")
        .or_else(|| msg.get("reasoning"))
        .and_then(Value::as_str)
    {
        if !r.is_empty() {
            tokens += r.len().div_ceil(CHARS_PER_TOKEN) + BLOCK_OVERHEAD;
        }
    }

    match msg.get("content") {
        Some(Value::String(s)) => {
            if !s.is_empty() {
                tokens += s.len().div_ceil(CHARS_PER_TOKEN) + BLOCK_OVERHEAD;
            }
        }
        Some(Value::Array(arr)) => {
            for block in arr {
                let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
                if btype == "text" || btype == "reasoning" {
                    let len = block.get("text").and_then(Value::as_str).map(|s| s.len()).unwrap_or(0);
                    tokens += len.div_ceil(CHARS_PER_TOKEN) + BLOCK_OVERHEAD;
                } else if btype == "tool-call" || btype == "tool_use" {
                    let nlen = block.get("name").and_then(Value::as_str).map(|s| s.len()).unwrap_or(0);
                    let alen = block
                        .get("arguments")
                        .or_else(|| block.get("input"))
                        .map(|v| match v {
                            Value::String(s) => s.len(),
                            other => other.to_string().len(),
                        })
                        .unwrap_or(0);
                    tokens += nlen.div_ceil(CHARS_PER_TOKEN)
                        + alen.div_ceil(CHARS_PER_TOKEN)
                        + BLOCK_OVERHEAD;
                } else if matches!(
                    btype.to_ascii_lowercase().as_str(),
                    "image" | "image_url" | "input_image"
                ) {
                    tokens += IMAGE_TOKENS + BLOCK_OVERHEAD;
                } else {
                    tokens += block.to_string().len().div_ceil(CHARS_PER_TOKEN) + BLOCK_OVERHEAD;
                }
            }
        }
        _ => {}
    }

    if let Some(Value::Array(tcs)) = msg.get("tool_calls") {
        for tc in tcs {
            let func = tc.get("function").unwrap_or(tc);
            let nlen = func.get("name").and_then(Value::as_str).map(|s| s.len()).unwrap_or(0);
            let alen = func
                .get("arguments")
                .map(|v| match v {
                    Value::String(s) => s.len(),
                    other => other.to_string().len(),
                })
                .unwrap_or(0);
            tokens +=
                nlen.div_ceil(CHARS_PER_TOKEN) + alen.div_ceil(CHARS_PER_TOKEN) + BLOCK_OVERHEAD;
        }
    }

    tokens
}

/// Estimate token cost of the declared tool schemas list.
pub fn estimate_tools(tools: &[Value]) -> usize {
    if tools.is_empty() {
        return 0;
    }
    let json_len: usize = tools.iter().map(|t| t.to_string().len() + 2).sum();
    json_len.div_ceil(CHARS_PER_TOKEN) + BLOCK_OVERHEAD
}

fn clip_one_line(text: &str, max_chars: usize) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let count = collapsed.chars().count();
    if count <= max_chars {
        collapsed
    } else {
        let kept: String = collapsed.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{kept}…")
    }
}

fn clip_multiline(text: &str, max_chars: usize) -> String {
    let trimmed = text.trim();
    let count = trimmed.chars().count();
    if count <= max_chars {
        trimmed.to_string()
    } else {
        let kept: String = trimmed.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{kept}…")
    }
}

fn format_bytes(bytes: usize) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1} MB", (bytes as f64) / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.1} KB", (bytes as f64) / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

fn is_cjk(c: char) -> bool {
    matches!(
        c as u32,
        0x4E00..=0x9FFF
            | 0x3400..=0x4DBF
            | 0x3040..=0x309F
            | 0x30A0..=0x30FF
            | 0xAC00..=0xD7AF
    )
}

fn query_terms(query: &str) -> Vec<String> {
    let mut raw = Vec::new();
    let mut cur = String::new();
    for ch in query.to_lowercase().chars() {
        if ch.is_alphanumeric() || ch == '_' {
            cur.push(ch);
        } else if !cur.is_empty() {
            raw.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        raw.push(cur);
    }

    let mut seen = HashSet::new();
    let mut unique = Vec::new();
    for tok in raw {
        let has_cjk = tok.chars().any(is_cjk);
        if (tok.chars().count() >= 2 || has_cjk) && seen.insert(tok.clone()) {
            unique.push(tok);
        }
    }
    let long: Vec<String> = unique
        .iter()
        .filter(|t| t.chars().count() >= 3 || t.chars().any(is_cjk))
        .cloned()
        .collect();
    let chosen = if !long.is_empty() { long } else { unique };
    chosen.into_iter().take(14).collect()
}

fn to_fts_query(query: &str) -> String {
    let terms = query_terms(query);
    if terms.is_empty() {
        return String::new();
    }
    terms
        .into_iter()
        .map(|t| format!("\"{}\" *", t.replace('"', "")).replace("\" *", "\"*"))
        .collect::<Vec<_>>()
        .join(" OR ")
}

fn fnv1a_32(text: &str) -> u32 {
    let mut h: u32 = 0x811c9dc5;
    for b in text.as_bytes() {
        h ^= u32::from(*b);
        h = h.wrapping_mul(0x01000193);
    }
    h
}

fn split_text_chunks(text: &str, max_chars: usize) -> Vec<String> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max_chars {
        return vec![text.to_string()];
    }
    let mut out = Vec::new();
    let mut from = 0;
    while from < chars.len() {
        let mut to = (from + max_chars).min(chars.len());
        if to < chars.len() {
            let min_nl = from + max_chars / 2;
            for probe in (min_nl..to).rev() {
                if chars[probe] == '\n' {
                    to = probe + 1;
                    break;
                }
            }
        }
        let piece: String = chars[from..to].iter().collect();
        if !piece.trim().is_empty() {
            out.push(piece);
        }
        from = to;
    }
    out
}

#[derive(Debug, Clone)]
struct ToolCallMeta {
    id: String,
    name: String,
    target: String,
    args_raw: String,
    args: Value,
}

fn parse_call_args(raw: &Value) -> (String, Value) {
    match raw {
        Value::String(s) => {
            let parsed = serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!({}));
            (s.clone(), if parsed.is_object() { parsed } else { json!({}) })
        }
        Value::Object(_) => (raw.to_string(), raw.clone()),
        _ => ("{}".to_string(), json!({})),
    }
}

fn call_target_hint(name: &str, args: &Value) -> String {
    for key in [
        "file_path",
        "path",
        "url",
        "query",
        "pattern",
        "command",
        "description",
    ] {
        if let Some(s) = args.get(key).and_then(Value::as_str) {
            if !s.trim().is_empty() {
                return clip_one_line(s, 96);
            }
        }
    }
    if name == "todo_write" {
        if let Some(arr) = args.get("todos").and_then(Value::as_array) {
            return format!("{} todo item(s)", arr.len());
        }
    }
    String::new()
}

/// Extract tool calls from either OpenAI `tool_calls` array or internal `content` blocks.
fn extract_tool_calls(msg: &Value) -> Vec<ToolCallMeta> {
    let mut out = Vec::new();
    if msg.get("role").and_then(Value::as_str) != Some("assistant") {
        return out;
    }
    if let Some(Value::Array(tcs)) = msg.get("tool_calls") {
        for tc in tcs {
            let id = tc.get("id").and_then(Value::as_str).unwrap_or("").to_string();
            let func = tc.get("function").unwrap_or(tc);
            let name = func.get("name").and_then(Value::as_str).unwrap_or("").to_string();
            if name.is_empty() {
                continue;
            }
            let (args_raw, args) =
                parse_call_args(func.get("arguments").unwrap_or(&Value::Null));
            let target = call_target_hint(&name, &args);
            out.push(ToolCallMeta {
                id,
                name,
                target,
                args_raw,
                args,
            });
        }
    }
    if let Some(Value::Array(blocks)) = msg.get("content") {
        for b in blocks {
            if b.get("type").and_then(Value::as_str) == Some("tool-call") {
                let id = b.get("id").and_then(Value::as_str).unwrap_or("").to_string();
                let name = b.get("name").and_then(Value::as_str).unwrap_or("").to_string();
                if name.is_empty() {
                    continue;
                }
                let (args_raw, args) =
                    parse_call_args(b.get("arguments").unwrap_or(&Value::Null));
                let target = call_target_hint(&name, &args);
                out.push(ToolCallMeta {
                    id,
                    name,
                    target,
                    args_raw,
                    args,
                });
            }
        }
    }
    out
}

fn tool_call_id_of_result(msg: &Value) -> Option<String> {
    msg.get("tool_call_id")
        .or_else(|| msg.get("toolCallId"))
        .or_else(|| msg.get("source").and_then(|s| s.get("callId")))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

fn message_text(msg: &Value) -> String {
    match msg.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|b| {
                let t = b.get("type").and_then(Value::as_str).unwrap_or("");
                if t == "text" {
                    b.get("text").and_then(Value::as_str)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// Stable message key ignoring reasoning blocks so reasoning pruning never shifts epoch anchors.
pub fn message_key(msg: &Value, fallback_index: usize) -> String {
    if let Some(id) = msg.get("id").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        return format!("id:{id}");
    }
    if let Some(tcid) = tool_call_id_of_result(msg) {
        return format!("tc:{tcid}");
    }
    if let Some(rpc) = msg
        .get("source")
        .and_then(|s| s.get("rpcId"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        return format!("rpc:{rpc}");
    }
    let tcs = extract_tool_calls(msg);
    if let Some(first) = tcs.first() {
        if !first.id.is_empty() {
            return format!("call:{}", first.id);
        }
    }

    let role = msg.get("role").and_then(Value::as_str).unwrap_or("msg");
    let mut parts = Vec::new();
    let txt = message_text(msg);
    if !txt.is_empty() {
        let prefix: String = txt.chars().take(256).collect();
        parts.push(format!("t:{}:{prefix}", txt.len()));
    }
    for tc in &tcs {
        let prefix: String = tc.args_raw.chars().take(128).collect();
        parts.push(format!("c:{}:{prefix}", tc.name));
    }
    if !parts.is_empty() {
        let sig = parts.join("|");
        return format!("fp:{role}:{}:{:x}", sig.len(), fnv1a_32(&sig));
    }
    format!("idx:{fallback_index}")
}

/// Balanced boundaries (`ok[i] == true` when cutting right before `messages[i]` does not split a tool call from its result).
pub fn balanced_boundaries(messages: &[Value]) -> Vec<bool> {
    let mut ok = vec![false; messages.len() + 1];
    let mut open: isize = 0;
    for (i, m) in messages.iter().enumerate() {
        ok[i] = open <= 0;
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "assistant" {
            open += extract_tool_calls(m).len() as isize;
        } else if role == "tool" {
            open = (open - 1).max(0);
        }
    }
    ok[messages.len()] = open <= 0;
    ok
}

#[derive(Debug, Clone)]
struct MediaPointer {
    kind: String,
    reference: String,
    text: String,
}

fn media_pointer_from_block(block: &Value) -> Option<MediaPointer> {
    let raw_type = block.get("type").and_then(Value::as_str)?;
    let lower = raw_type.to_ascii_lowercase();
    if !matches!(
        lower.as_str(),
        "image"
            | "image_url"
            | "input_image"
            | "audio"
            | "input_audio"
            | "video"
            | "video_url"
            | "file"
            | "document"
    ) {
        return None;
    }
    let kind = if lower.contains("video") {
        "video"
    } else if lower.contains("audio") {
        "audio"
    } else if lower.contains("image") {
        "image"
    } else {
        "file"
    };

    let non_data = |v: Option<&Value>| -> Option<String> {
        let s = v?.as_str()?;
        if s.starts_with("data:") || s.trim().is_empty() {
            None
        } else {
            Some(s.to_string())
        }
    };

    let attachment = block.get("attachment");
    let raw_ref = block
        .get("path")
        .or_else(|| block.get("file_path"))
        .or_else(|| block.get("filePath"))
        .and_then(Value::as_str)
        .map(ToString::to_string)
        .or_else(|| {
            attachment.and_then(|a| {
                a.get("path")
                    .or_else(|| a.get("filePath"))
                    .or_else(|| a.get("name"))
                    .or_else(|| a.get("id"))
                    .and_then(Value::as_str)
                    .map(ToString::to_string)
            })
        })
        .or_else(|| {
            block
                .get("filename")
                .or_else(|| block.get("name"))
                .and_then(Value::as_str)
                .map(ToString::to_string)
        })
        .or_else(|| non_data(block.get("url")))
        .or_else(|| non_data(block.get("image_url").and_then(|u| u.get("url"))))
        .or_else(|| non_data(block.get("video_url").and_then(|u| u.get("url"))))
        .or_else(|| block.get("id").and_then(Value::as_str).map(ToString::to_string))
        .unwrap_or_else(|| "(inline attachment)".to_string());

    let mime = block
        .get("mimeType")
        .or_else(|| block.get("mime_type"))
        .or_else(|| attachment.and_then(|a| a.get("mimeType")))
        .and_then(Value::as_str)
        .map(|s| clip_one_line(s, 48))
        .unwrap_or_default();

    let safe_ref = clip_one_line(&raw_ref, 160);
    let text = if mime.is_empty() {
        format!("[media pointer ({kind}): {safe_ref}]")
    } else {
        format!("[media pointer ({kind}, {mime}): {safe_ref}]")
    };
    Some(MediaPointer {
        kind: kind.to_string(),
        reference: safe_ref,
        text,
    })
}

fn extract_media_paths_from_text(text: &str) -> Vec<(String, String)> {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r#"(?i)(?:^|[\s"'`(])((?:/|\.{1,2}/|[A-Za-z]:\\)?[^\s"'`()<>\[\]{},;]+?\.(?:mp4|mkv|mov|webm|avi|m4v|mp3|wav|m4a|flac|ogg|opus|aac|png|jpe?g|webp|gif|bmp|pdf))"#)
            .expect("valid media path regex")
    });
    let sample: String = text.chars().take(8000).collect();
    let mut found = Vec::new();
    for cap in re.captures_iter(&sample) {
        if let Some(m) = cap.get(1) {
            let p = m.as_str();
            if p.starts_with("data:") {
                continue;
            }
            let ext = p
                .rsplit('.')
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            let kind = match ext.as_str() {
                "mp4" | "mkv" | "mov" | "webm" | "avi" | "m4v" => "video",
                "mp3" | "wav" | "m4a" | "flac" | "ogg" | "opus" | "aac" => "audio",
                "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp" => "image",
                _ => "file",
            };
            found.push((kind.to_string(), clip_one_line(p, 160)));
            if found.len() >= 6 {
                break;
            }
        }
    }
    found
}

fn is_error_text(text: &str, msg: &Value) -> bool {
    if msg.get("isError").and_then(Value::as_bool) == Some(true) {
        return true;
    }
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"(?im)(?:^|\n)\s*(?:error|exception|traceback|failed|fatal|enoent|econnrefused|typeerror|syntaxerror|assertionerror)\b")
            .expect("valid error regex")
    });
    let sample: String = text.chars().take(1200).collect();
    re.is_match(&sample)
}

fn human_user_text(msg: &Value) -> String {
    if msg.get("role").and_then(Value::as_str) != Some("user") {
        return String::new();
    }
    if let Some(kind) = msg
        .get("source")
        .and_then(|s| s.get("kind"))
        .and_then(Value::as_str)
    {
        if kind != "user" {
            return String::new();
        }
    }
    let text = message_text(msg).trim().to_string();
    if text.is_empty() || text.contains(RAM_RAG_MARKER) {
        return String::new();
    }
    if text.starts_with("Attached image(s) from tool result:")
        || text.starts_with("Tool screenshot:")
        || text.starts_with("Rendered screenshot from ")
    {
        return String::new();
    }
    text
}

fn find_rollover_cut(body: &[Value], tail_start: usize, tail_budget: usize) -> usize {
    let balanced = balanced_boundaries(body);
    if body.len() < 2 {
        return 0;
    }
    let mut cut = body.len() - 1;
    let mut tail_acc = estimate_message(&body[body.len() - 1]);
    for i in (1..body.len() - 1).rev() {
        let cost = estimate_message(&body[i]);
        if tail_acc + cost > tail_budget && balanced[i + 1] {
            cut = i + 1;
            break;
        }
        tail_acc += cost;
        cut = i;
    }
    while cut > 1 && !balanced[cut] {
        cut -= 1;
    }
    if !balanced[cut] || cut <= tail_start {
        let mut fwd = (cut + 1).max(tail_start + 1);
        while fwd < body.len() && !balanced[fwd] {
            fwd += 1;
        }
        if fwd < body.len() && balanced[fwd] {
            cut = fwd;
        }
    }
    cut
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct UserRequestEntry {
    text: String,
    chunk_id: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct PersistedMeta {
    gen: usize,
    chunks: usize,
    bytes: usize,
    last_access: i64,
    first_goal: String,
    latest_user_request: String,
    recent_user_requests: Vec<UserRequestEntry>,
    archived_keys: Vec<String>,
    latest_todos: Vec<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct PersistedEpoch {
    cut_key: String,
    cut_index: usize,
    checkpoint_msg: Option<Value>,
    stubbed_tools: Vec<(String, Value)>,
    archived_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct CompactOutcome {
    pub text: String,
    pub gen: usize,
    pub archived_chunks: usize,
    pub total_chunks: usize,
    pub source_tokens: usize,
    pub output_tokens: usize,
    pub source_bytes: usize,
    pub output_bytes: usize,
}

#[derive(Debug, Clone)]
pub struct ProjectionOutcome {
    pub messages: Vec<Value>,
    pub changed: bool,
    pub rolled_over: bool,
    pub active_tokens: usize,
    pub saved_tokens: usize,
}

#[derive(Debug, Clone)]
struct ChunkRow {
    id: i64,
    role: String,
    title: String,
    target: String,
    content: String,
    byte_len: usize,
    rank: f64,
}

struct ConversationArchive {
    conn: Connection,
    meta: PersistedMeta,
    archived_set: HashSet<String>,
    epoch: Option<PersistedEpoch>,
}

impl ConversationArchive {
    fn open(db_path: &Path) -> Result<Self> {
        if let Some(parent) = db_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(db_path)
            .with_context(|| format!("Failed to open RAM-RAG DB at {}", db_path.display()))?;
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA temp_store = MEMORY;
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                msg_key TEXT NOT NULL UNIQUE,
                role TEXT NOT NULL,
                created_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                tool_name TEXT NOT NULL DEFAULT '',
                target TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                byte_len INTEGER NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                title,
                target,
                content,
                content='chunks',
                content_rowid='id',
                tokenize='unicode61'
            );
            CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
                INSERT INTO chunks_fts(rowid, title, target, content)
                VALUES (new.id, new.title, new.target, new.content);
            END;
            CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
                INSERT INTO chunks_fts(chunks_fts, rowid, title, target, content)
                VALUES ('delete', old.id, old.title, old.target, old.content);
            END;
            CREATE TABLE IF NOT EXISTS archive_state (
                k TEXT PRIMARY KEY,
                v TEXT NOT NULL
            );
            ",
        )?;

        let meta: PersistedMeta = conn
            .query_row(
                "SELECT v FROM archive_state WHERE k = 'meta'",
                [],
                |row| row.get::<_, String>(0),
            )
            .optional()?
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default();

        let epoch: Option<PersistedEpoch> = conn
            .query_row(
                "SELECT v FROM archive_state WHERE k = 'epoch'",
                [],
                |row| row.get::<_, String>(0),
            )
            .optional()?
            .and_then(|s| serde_json::from_str(&s).ok());

        let archived_set: HashSet<String> = meta.archived_keys.iter().cloned().collect();
        Ok(Self {
            conn,
            meta,
            archived_set,
            epoch,
        })
    }

    fn save_meta(&mut self) -> Result<()> {
        self.meta.last_access = now_ms();
        if self.meta.archived_keys.len() > 2000 {
            let start = self.meta.archived_keys.len() - 2000;
            self.meta.archived_keys = self.meta.archived_keys[start..].to_vec();
        }
        let json_str = serde_json::to_string(&self.meta)?;
        self.conn.execute(
            "INSERT OR REPLACE INTO archive_state (k, v) VALUES ('meta', ?1)",
            params![json_str],
        )?;
        Ok(())
    }

    fn save_epoch(&self) -> Result<()> {
        if let Some(ep) = &self.epoch {
            let json_str = serde_json::to_string(ep)?;
            self.conn.execute(
                "INSERT OR REPLACE INTO archive_state (k, v) VALUES ('epoch', ?1)",
                params![json_str],
            )?;
        } else {
            self.conn
                .execute("DELETE FROM archive_state WHERE k = 'epoch'", [])?;
        }
        Ok(())
    }

    fn insert_text_chunks(
        &self,
        role: &str,
        tool_name: &str,
        target: &str,
        title: &str,
        content: &str,
    ) -> Result<Option<(i64, i64, usize, usize)>> {
        let pieces = split_text_chunks(content, CHUNK_CHARS);
        if pieces.is_empty() {
            return Ok(None);
        }
        let mut first_id = None;
        let mut last_id = 0;
        let mut added_bytes = 0usize;
        let total = pieces.len();
        for (idx, piece) in pieces.iter().enumerate() {
            let part_title = if total > 1 {
                format!("{title} (part {}/{total})", idx + 1)
            } else {
                title.to_string()
            };
            let byte_len = piece.len();
            self.conn.execute(
                "INSERT INTO chunks (role, tool_name, target, title, content, byte_len)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                params![role, tool_name, target, part_title, piece, byte_len as i64],
            )?;
            let id = self.conn.last_insert_rowid();
            if first_id.is_none() {
                first_id = Some(id);
            }
            last_id = id;
            added_bytes += byte_len;
        }
        Ok(first_id.map(|fid| (fid, last_id, added_bytes, total)))
    }

    fn record_user_request(&mut self, text: &str, chunk_id: i64) {
        let summary = clip_one_line(text, 320);
        if summary.is_empty() {
            return;
        }
        if self.meta.first_goal.is_empty() {
            self.meta.first_goal = clip_one_line(text, 420);
        }
        let prefix: String = summary.chars().take(80).collect();
        self.meta.recent_user_requests.retain(|item| {
            let p: String = item.text.chars().take(80).collect();
            p != prefix
        });
        self.meta.recent_user_requests.push(UserRequestEntry {
            text: summary,
            chunk_id,
        });
        if self.meta.recent_user_requests.len() > 6 {
            self.meta.recent_user_requests.remove(0);
        }
    }

    fn archive_single_tool_message(
        &mut self,
        msg: &Value,
        call_meta: Option<&ToolCallMeta>,
        max_keep_head: usize,
        max_keep_tail: usize,
        strip_media: bool,
        threshold: usize,
    ) -> Result<Option<Value>> {
        if let Some(cm) = call_meta {
            if cm.name == RECALL_TOOL_NAME {
                return Ok(None);
            }
        }
        let tool_name = call_meta.map(|c| c.name.as_str()).unwrap_or("tool");
        let target = call_meta.map(|c| c.target.as_str()).unwrap_or("");

        // Handle OpenAI string `content` as well as array block `content`.
        if let Some(Value::String(text)) = msg.get("content") {
            if text.chars().count() <= threshold || text.contains(ARCHIVED_STUB_MARKER) {
                return Ok(None);
            }
            let title = if target.is_empty() {
                format!("tool result: {tool_name}")
            } else {
                format!("tool result: {tool_name} ({target})")
            };
            let tx = self.conn.unchecked_transaction()?;
            let inserted = self.insert_text_chunks("tool", tool_name, target, &title, text)?;
            tx.commit()?;
            let Some((first_id, last_id, added_bytes, count)) = inserted else {
                return Ok(None);
            };
            self.meta.chunks += count;
            self.meta.bytes += added_bytes;
            self.save_meta()?;

            let range_ref = if first_id == last_id {
                format!("#c{first_id}")
            } else {
                format!("#c{first_id}..#c{last_id}")
            };
            let target_part = if target.is_empty() {
                String::new()
            } else {
                format!(" ({target})")
            };
            let header = format!(
                "[archived to RAM-RAG {range_ref} · {tool_name}{target_part} · {} — call context_recall({{\"chunk_id\": {first_id}}}) or context_recall({{\"query\": \"...\"}}) for exact lines]",
                format_bytes(added_bytes)
            );
            let stub_text = if max_keep_head > 0 {
                let chars: Vec<char> = text.chars().collect();
                let head: String = chars.iter().take(max_keep_head).collect();
                let tail: String = if max_keep_tail > 0 && chars.len() > max_keep_tail {
                    chars[chars.len() - max_keep_tail..].iter().collect()
                } else {
                    String::new()
                };
                format!(
                    "{header}\n\n{}\n\n[… middle omitted; archived in RAM-RAG {range_ref} …]\n\n{}",
                    head.trim_end(),
                    tail.trim_start()
                )
            } else {
                header
            };
            let mut cloned = msg.clone();
            if let Some(obj) = cloned.as_object_mut() {
                obj.insert("content".to_string(), Value::String(stub_text));
            }
            return Ok(Some(cloned));
        }

        let Some(Value::Array(blocks)) = msg.get("content") else {
            return Ok(None);
        };
        let mut new_blocks = Vec::with_capacity(blocks.len());
        let mut changed = false;
        for block in blocks {
            let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
            if btype != "text" {
                if let Some(ptr) = media_pointer_from_block(block) {
                    if strip_media || max_keep_head == 0 {
                        changed = true;
                        new_blocks.push(json!({ "type": "text", "text": ptr.text }));
                        continue;
                    }
                }
                new_blocks.push(block.clone());
                continue;
            }
            let text = block.get("text").and_then(Value::as_str).unwrap_or("");
            if text.chars().count() <= threshold || text.contains(ARCHIVED_STUB_MARKER) {
                new_blocks.push(block.clone());
                continue;
            }
            let title = if target.is_empty() {
                format!("tool result: {tool_name}")
            } else {
                format!("tool result: {tool_name} ({target})")
            };
            let tx = self.conn.unchecked_transaction()?;
            let inserted = self.insert_text_chunks("tool", tool_name, target, &title, text)?;
            tx.commit()?;
            let Some((first_id, last_id, added_bytes, count)) = inserted else {
                new_blocks.push(block.clone());
                continue;
            };
            self.meta.chunks += count;
            self.meta.bytes += added_bytes;
            self.save_meta()?;

            let range_ref = if first_id == last_id {
                format!("#c{first_id}")
            } else {
                format!("#c{first_id}..#c{last_id}")
            };
            let target_part = if target.is_empty() {
                String::new()
            } else {
                format!(" ({target})")
            };
            let header = format!(
                "[archived to RAM-RAG {range_ref} · {tool_name}{target_part} · {} — call context_recall({{\"chunk_id\": {first_id}}}) or context_recall({{\"query\": \"...\"}}) for exact lines]",
                format_bytes(added_bytes)
            );
            let stub_text = if max_keep_head > 0 {
                let chars: Vec<char> = text.chars().collect();
                let head: String = chars.iter().take(max_keep_head).collect();
                let tail: String = if max_keep_tail > 0 && chars.len() > max_keep_tail {
                    chars[chars.len() - max_keep_tail..].iter().collect()
                } else {
                    String::new()
                };
                format!(
                    "{header}\n\n{}\n\n[… middle omitted; archived in RAM-RAG {range_ref} …]\n\n{}",
                    head.trim_end(),
                    tail.trim_start()
                )
            } else {
                header
            };
            new_blocks.push(json!({ "type": "text", "text": stub_text }));
            changed = true;
        }

        if changed {
            let mut cloned = msg.clone();
            if let Some(obj) = cloned.as_object_mut() {
                obj.insert("content".to_string(), Value::Array(new_blocks));
            }
            Ok(Some(cloned))
        } else {
            Ok(None)
        }
    }

    fn compact_slice(
        &mut self,
        to_archive: &[Value],
        known_calls: &HashMap<String, ToolCallMeta>,
        current_user_request: &str,
        max_tokens: usize,
        llm_summary: Option<&str>,
        force: bool,
    ) -> Result<Option<CompactOutcome>> {
        if to_archive.len() < 2 {
            return Ok(None);
        }
        let source_tokens: usize = to_archive.iter().map(estimate_message).sum();
        if !force && source_tokens < MIN_ARCHIVE_SOURCE_TOKENS {
            return Ok(None);
        }
        if force && source_tokens < 120 {
            return Ok(None);
        }

        let mut calls = known_calls.clone();
        let mut user_requests: Vec<(String, i64)> = Vec::new();
        let mut file_ops: Vec<(String, String, String, String, i64)> = Vec::new();
        let mut action_log: Vec<(String, String, String, i64)> = Vec::new();
        let mut errors: Vec<(String, String, i64)> = Vec::new();
        let mut large_outputs: Vec<(i64, String, String, String, usize)> = Vec::new();
        let mut media_pointers: Vec<(String, String, i64)> = Vec::new();
        let mut media_seen: HashSet<String> = HashSet::new();
        let mut latest_todos: Option<Vec<Value>> = None;
        let mut added_chunks = 0usize;
        let mut added_bytes = 0usize;
        let mut skipped_archived = 0usize;
        let mut new_keys = Vec::new();

        let note_media = |kind: &str,
                          reference: &str,
                          cid: i64,
                          seen: &mut HashSet<String>,
                          list: &mut Vec<(String, String, i64)>| {
            if reference.is_empty() || (reference == "(inline attachment)" && list.len() >= 12) {
                return;
            }
            let key = format!("{kind}:{reference}");
            if seen.insert(key) {
                list.push((kind.to_string(), reference.to_string(), cid));
            }
        };

        let tx = self.conn.unchecked_transaction()?;
        for (idx, msg) in to_archive.iter().enumerate() {
            let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
            if !matches!(role, "user" | "developer" | "assistant" | "tool") {
                continue;
            }
            let mkey = message_key(msg, idx);
            let dedup = !mkey.starts_with("idx:");
            if dedup && self.archived_set.contains(&mkey) {
                skipped_archived += 1;
                for tc in extract_tool_calls(msg) {
                    if tc.name == "todo_write" {
                        if let Some(arr) = tc.args.get("todos").and_then(Value::as_array) {
                            latest_todos = Some(arr.clone());
                        }
                    }
                    if !tc.id.is_empty() {
                        calls.insert(tc.id.clone(), tc);
                    }
                }
                continue;
            }

            let mut message_added = false;

            // Archive assistant tool_calls
            if role == "assistant" {
                for tc in extract_tool_calls(msg) {
                    if tc.name == "todo_write" {
                        if let Some(arr) = tc.args.get("todos").and_then(Value::as_array) {
                            latest_todos = Some(arr.clone());
                        }
                    }
                    if !tc.id.is_empty() {
                        calls.insert(tc.id.clone(), tc.clone());
                    }
                    if tc.name == RECALL_TOOL_NAME {
                        continue;
                    }
                    let title = if tc.target.is_empty() {
                        format!("tool call: {}", tc.name)
                    } else {
                        format!("tool call: {} ({})", tc.name, tc.target)
                    };
                    if let Some((cid, _, bytes, cnt)) = self.insert_text_chunks(
                        "tool-call",
                        &tc.name,
                        &tc.target,
                        &title,
                        &tc.args_raw,
                    )? {
                        added_chunks += cnt;
                        added_bytes += bytes;
                        message_added = true;
                        if matches!(tc.name.as_str(), "edit" | "write" | "read")
                            && !tc.target.is_empty()
                        {
                            let key = format!("{}:{}", tc.name, tc.target);
                            file_ops.retain(|x| x.0 != key);
                            file_ops.push((
                                key,
                                tc.name.clone(),
                                tc.target.clone(),
                                "called".to_string(),
                                cid,
                            ));
                        }
                    }
                }
            }

            // Media blocks inside array content
            if let Some(Value::Array(blocks)) = msg.get("content") {
                for block in blocks {
                    let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
                    if btype == "text" || btype == "reasoning" || btype == "tool-call" {
                        continue;
                    }
                    if let Some(ptr) = media_pointer_from_block(block) {
                        let title = format!(
                            "{} pointer: {}",
                            ptr.kind,
                            clip_one_line(&ptr.reference, 72)
                        );
                        if let Some((cid, _, bytes, cnt)) = self.insert_text_chunks(
                            role,
                            "",
                            &ptr.reference,
                            &title,
                            &ptr.text,
                        )? {
                            added_chunks += cnt;
                            added_bytes += bytes;
                            message_added = true;
                            note_media(
                                &ptr.kind,
                                &ptr.reference,
                                cid,
                                &mut media_seen,
                                &mut media_pointers,
                            );
                        }
                    }
                }
            }

            // Text content (note: private reasoning is intentionally NEVER archived)
            let text = message_text(msg).trim().to_string();
            if !text.is_empty() && !text.contains(RAM_RAG_MARKER) {
                match role {
                    "user" => {
                        let is_human = !human_user_text(msg).is_empty();
                        let title = if is_human {
                            format!("user: {}", clip_one_line(&text, 72))
                        } else {
                            format!("note: {}", clip_one_line(&text, 64))
                        };
                        if let Some((cid, _, bytes, cnt)) = self.insert_text_chunks(
                            if is_human { "user" } else { "note" },
                            "",
                            "",
                            &title,
                            &text,
                        )? {
                            added_chunks += cnt;
                            added_bytes += bytes;
                            message_added = true;
                            if is_human {
                                user_requests.push((text.clone(), cid));
                                for (mk, mr) in extract_media_paths_from_text(&text) {
                                    note_media(&mk, &mr, cid, &mut media_seen, &mut media_pointers);
                                }
                            }
                        }
                    }
                    "assistant" => {
                        let title = format!("assistant: {}", clip_one_line(&text, 72));
                        if let Some((cid, _, bytes, cnt)) =
                            self.insert_text_chunks("assistant", "", "", &title, &text)?
                        {
                            added_chunks += cnt;
                            added_bytes += bytes;
                            message_added = true;
                            for (mk, mr) in extract_media_paths_from_text(&text) {
                                note_media(&mk, &mr, cid, &mut media_seen, &mut media_pointers);
                            }
                            if text.len() >= 2048 {
                                large_outputs.push((
                                    cid,
                                    "assistant".to_string(),
                                    String::new(),
                                    clip_one_line(&text, 64),
                                    text.len(),
                                ));
                            }
                        }
                    }
                    "tool" => {
                        let call = tool_call_id_of_result(msg).and_then(|id| calls.get(&id));
                        let tool_name = call.map(|c| c.name.as_str()).unwrap_or("tool");
                        let target = call.map(|c| c.target.as_str()).unwrap_or("");
                        if tool_name != RECALL_TOOL_NAME && !text.contains(ARCHIVED_STUB_MARKER) {
                            let failed = is_error_text(&text, msg);
                            let target_part = if target.is_empty() {
                                String::new()
                            } else {
                                format!(" ({target})")
                            };
                            let err_part = if failed { " [error]" } else { "" };
                            let title =
                                format!("tool result: {tool_name}{target_part}{err_part}");
                            if let Some((cid, _, bytes, cnt)) = self.insert_text_chunks(
                                "tool", tool_name, target, &title, &text,
                            )? {
                                added_chunks += cnt;
                                added_bytes += bytes;
                                message_added = true;
                                let sample: String = text.chars().take(4000).collect();
                                for (mk, mr) in
                                    extract_media_paths_from_text(&format!("{target} {sample}"))
                                {
                                    note_media(&mk, &mr, cid, &mut media_seen, &mut media_pointers);
                                }
                                let status = if failed { "error" } else { "ok" }.to_string();
                                if matches!(tool_name, "edit" | "write" | "read")
                                    && !target.is_empty()
                                {
                                    let key = format!("{tool_name}:{target}");
                                    file_ops.retain(|x| x.0 != key);
                                    file_ops.push((
                                        key,
                                        tool_name.to_string(),
                                        target.to_string(),
                                        status.clone(),
                                        cid,
                                    ));
                                } else if tool_name != "todo_write" {
                                    action_log.push((
                                        tool_name.to_string(),
                                        target.to_string(),
                                        status,
                                        cid,
                                    ));
                                }
                                if failed {
                                    errors.push((
                                        format!("{tool_name}{target_part}"),
                                        clip_one_line(&text, 180),
                                        cid,
                                    ));
                                }
                                if text.len() >= 1536 {
                                    let lbl = if target.is_empty() {
                                        clip_one_line(&text, 64)
                                    } else {
                                        target.to_string()
                                    };
                                    large_outputs.push((
                                        cid,
                                        "tool".to_string(),
                                        tool_name.to_string(),
                                        lbl,
                                        text.len(),
                                    ));
                                }
                            }
                        }
                    }
                    "developer" => {
                        let title = format!("developer: {}", clip_one_line(&text, 72));
                        if let Some((_, _, bytes, cnt)) =
                            self.insert_text_chunks("developer", "", "", &title, &text)?
                        {
                            added_chunks += cnt;
                            added_bytes += bytes;
                            message_added = true;
                        }
                    }
                    _ => {}
                }
            }

            if dedup && message_added {
                let _ = self.conn.execute(
                    "INSERT OR IGNORE INTO messages (msg_key, role, created_at) VALUES (?1, ?2, ?3)",
                    params![mkey, role, now_ms()],
                );
                new_keys.push(mkey);
            }
        }
        tx.commit()?;

        if !force && added_chunks == 0 && skipped_archived == 0 {
            return Ok(None);
        }

        for k in new_keys {
            if self.archived_set.insert(k.clone()) {
                self.meta.archived_keys.push(k);
            }
        }
        if let Some(todos) = latest_todos {
            self.meta.latest_todos = todos;
        }

        let gen = self.meta.gen + 1;
        self.meta.gen = gen;
        self.meta.chunks += added_chunks;
        self.meta.bytes += added_bytes;
        for (utext, cid) in &user_requests {
            self.record_user_request(utext, *cid);
        }

        let latest_from_slice = user_requests
            .last()
            .map(|(t, _)| t.trim().to_string())
            .unwrap_or_default();
        let active_req_raw = if !current_user_request.trim().is_empty() {
            current_user_request.trim()
        } else if !latest_from_slice.is_empty() {
            latest_from_slice.as_str()
        } else if !self.meta.latest_user_request.is_empty() {
            self.meta.latest_user_request.as_str()
        } else {
            self.meta.first_goal.as_str()
        };
        let active_user_request = clip_one_line(active_req_raw, 900);
        if !current_user_request.trim().is_empty() {
            self.meta.latest_user_request = clip_one_line(current_user_request.trim(), 900);
        } else if !latest_from_slice.is_empty() {
            self.meta.latest_user_request = clip_one_line(&latest_from_slice, 900);
        }
        self.save_meta()?;

        let max_chars = if force || llm_summary.is_some() {
            MAX_CHECKPOINT_CHARS
                .min(1800.max(((max_tokens * CHARS_PER_TOKEN) as f64 * 0.75).floor() as usize))
                .max(1400)
        } else {
            MAX_CHECKPOINT_CHARS
                .min(1200.max(((max_tokens * CHARS_PER_TOKEN) as f64 * 0.6).floor() as usize))
                .min(((source_tokens * CHARS_PER_TOKEN) as f64 * 0.45).floor() as usize)
                .max(900)
        };

        let mut lines = vec![
            format!(
                "{RAM_RAG_MARKER} · gen {gen} · +{added_chunks} chunks ({}) archived; {} total ({}) in RAM]",
                format_bytes(added_bytes),
                self.meta.chunks,
                format_bytes(self.meta.bytes)
            ),
            "Earlier turns and bulky tool outputs are archived verbatim in RAM to keep context short and fast.".to_string(),
            "Do NOT repeat completed work. Call `context_recall` with a `query` or `chunk_id` (e.g. `{\"chunk_id\": 14}`) whenever you need exact earlier code, logs, URLs, or tool outputs.".to_string(),
        ];

        if let Some(summary_txt) = llm_summary.map(str::trim).filter(|s| !s.is_empty()) {
            lines.push("\n### Summarized Progress & Findings".to_string());
            lines.push(clip_multiline(summary_txt, (max_chars / 2).max(1_000)));
        }

        let append_section = |lines: &mut Vec<String>, heading: &str, items: &[String]| {
            if items.is_empty() {
                return;
            }
            let head = format!("\n### {heading}");
            let mut cur_len = lines.join("\n").len() + head.len();
            if cur_len + 24 > max_chars {
                return;
            }
            let mut added = vec![head];
            for item in items {
                let line = format!("- {item}");
                if cur_len + line.len() + 1 > max_chars {
                    break;
                }
                cur_len += line.len() + 1;
                added.push(line);
            }
            if added.len() > 1 {
                lines.extend(added);
            }
        };

        if !active_user_request.is_empty() {
            append_section(
                &mut lines,
                "Current User Request (answer THIS request)",
                std::slice::from_ref(&active_user_request),
            );
        }

        let active_prefix: String = active_user_request.chars().take(80).collect();
        let prior_user_lines: Vec<String> = self
            .meta
            .recent_user_requests
            .iter()
            .filter(|u| {
                active_prefix.is_empty()
                    || u.text.chars().take(80).collect::<String>() != active_prefix
            })
            .rev()
            .take(4)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .map(|u| format!("[#c{}] {}", u.chunk_id, u.text))
            .collect();
        append_section(
            &mut lines,
            "Earlier User Requests (historical context)",
            &prior_user_lines,
        );

        if !self.meta.latest_todos.is_empty() {
            let todo_lines: Vec<String> = self
                .meta
                .latest_todos
                .iter()
                .take(10)
                .map(|t| {
                    let status = t
                        .get("status")
                        .and_then(Value::as_str)
                        .unwrap_or("pending");
                    let content = t
                        .get("content")
                        .or_else(|| t.get("text"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    format!("[{status}] {}", clip_one_line(content, 140))
                })
                .collect();
            append_section(&mut lines, "Checklist State", &todo_lines);
        }

        if !file_ops.is_empty() {
            let start = file_ops.len().saturating_sub(14);
            let f_lines: Vec<String> = file_ops[start..]
                .iter()
                .map(|(_, tool, target, status, cid)| {
                    format!("{tool} `{target}` ({status}) [#c{cid}]")
                })
                .collect();
            append_section(&mut lines, "Touched Files", &f_lines);
        }

        if !media_pointers.is_empty() {
            let start = media_pointers.len().saturating_sub(10);
            let m_lines: Vec<String> = media_pointers[start..]
                .iter()
                .map(|(kind, r, cid)| format!("{kind}: `{r}` [#c{cid}]"))
                .collect();
            append_section(&mut lines, "Media File Pointers", &m_lines);
        }

        if !action_log.is_empty() {
            let mut seen_act = HashSet::new();
            let mut act_lines = Vec::new();
            for (tool, target, status, cid) in action_log.iter().rev() {
                if act_lines.len() >= 10 {
                    break;
                }
                let key = format!("{tool}:{target}:{status}");
                if seen_act.insert(key) {
                    if target.is_empty() {
                        act_lines.push(format!("{tool} -> {status} [#c{cid}]"));
                    } else {
                        act_lines.push(format!("{tool} `{target}` -> {status} [#c{cid}]"));
                    }
                }
            }
            act_lines.reverse();
            append_section(&mut lines, "Recent Tool Outcomes", &act_lines);
        }

        if !errors.is_empty() {
            let start = errors.len().saturating_sub(4);
            let e_lines: Vec<String> = errors[start..]
                .iter()
                .map(|(src, snip, cid)| format!("{src}: {snip} [#c{cid}]"))
                .collect();
            append_section(&mut lines, "Errors Observed", &e_lines);
        }

        if !large_outputs.is_empty() {
            let mut sorted = large_outputs;
            sorted.sort_by(|a, b| b.4.cmp(&a.4));
            let l_lines: Vec<String> = sorted
                .into_iter()
                .take(8)
                .map(|(cid, role, tool, target, bytes)| {
                    let who = if tool.is_empty() { role } else { tool };
                    let tpart = if target.is_empty() {
                        String::new()
                    } else {
                        format!(" ({target})")
                    };
                    format!("#c{cid} {who}{tpart} · {}", format_bytes(bytes))
                })
                .collect();
            append_section(
                &mut lines,
                "Offloaded Large Outputs (fetch via context_recall)",
                &l_lines,
            );
        }

        let text = lines.join("\n");
        let output_tokens = text.len().div_ceil(CHARS_PER_TOKEN) + 32;
        if !force && output_tokens >= ((source_tokens as f64) * 0.7).floor() as usize {
            return Ok(None);
        }
        if force && llm_summary.is_none() && output_tokens >= source_tokens {
            return Ok(None);
        }

        Ok(Some(CompactOutcome {
            output_bytes: text.len(),
            text,
            gen,
            archived_chunks: added_chunks,
            total_chunks: self.meta.chunks,
            source_tokens,
            output_tokens,
            source_bytes: added_bytes,
        }))
    }

    fn get_chunk(&self, id: i64) -> Result<Option<ChunkRow>> {
        self.conn
            .query_row(
                "SELECT id, role, title, target, content, byte_len FROM chunks WHERE id = ?1",
                params![id],
                |row| {
                    Ok(ChunkRow {
                        id: row.get(0)?,
                        role: row.get(1)?,
                        title: row.get(2)?,
                        target: row.get(3)?,
                        content: row.get(4)?,
                        byte_len: row.get::<_, i64>(5)?.max(0) as usize,
                        rank: 0.0,
                    })
                },
            )
            .optional()
            .map_err(Into::into)
    }

    fn recent_chunks(&self, limit: usize) -> Result<Vec<ChunkRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, role, title, target, content, byte_len FROM chunks ORDER BY id DESC LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(params![limit as i64], |row| {
                Ok(ChunkRow {
                    id: row.get(0)?,
                    role: row.get(1)?,
                    title: row.get(2)?,
                    target: row.get(3)?,
                    content: row.get(4)?,
                    byte_len: row.get::<_, i64>(5)?.max(0) as usize,
                    rank: 0.0,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    fn search_chunks(&mut self, query: &str, limit: usize) -> Result<Vec<ChunkRow>> {
        if self.meta.chunks == 0 {
            return Ok(Vec::new());
        }
        let max_n = limit.clamp(1, 12);
        let q = query.trim();
        if q.is_empty() {
            let recent = self.recent_chunks(24.max(max_n * 3))?;
            let primary: Vec<ChunkRow> = recent
                .iter()
                .filter(|r| r.role != "tool-call")
                .cloned()
                .collect();
            let chosen = if !primary.is_empty() { primary } else { recent };
            return Ok(chosen.into_iter().take(max_n).collect());
        }

        let mut hits = Vec::new();
        let mut seen = HashSet::new();
        let fts_q = to_fts_query(q);
        if !fts_q.is_empty() {
            if let Ok(mut stmt) = self.conn.prepare(
                "SELECT c.id, c.role, c.title, c.target, c.content, c.byte_len,
                        bm25(chunks_fts, 3.0, 2.0, 1.0) AS rank
                 FROM chunks_fts
                 JOIN chunks c ON c.id = chunks_fts.rowid
                 WHERE chunks_fts MATCH ?1
                 ORDER BY rank ASC, c.id DESC
                 LIMIT ?2",
            ) {
                if let Ok(mapped) = stmt.query_map(params![fts_q, (24.max(max_n * 4)) as i64], |row| {
                    Ok(ChunkRow {
                        id: row.get(0)?,
                        role: row.get(1)?,
                        title: row.get(2)?,
                        target: row.get(3)?,
                        content: row.get(4)?,
                        byte_len: row.get::<_, i64>(5)?.max(0) as usize,
                        rank: row.get(6)?,
                    })
                }) {
                    let mut rows: Vec<ChunkRow> = mapped.flatten().collect();
                    rows.sort_by(|a, b| {
                        let ra = if a.role == "tool-call" {
                            a.rank * 0.65
                        } else {
                            a.rank
                        };
                        let rb = if b.role == "tool-call" {
                            b.rank * 0.65
                        } else {
                            b.rank
                        };
                        ra.partial_cmp(&rb)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| b.id.cmp(&a.id))
                    });
                    for r in rows {
                        seen.insert(r.id);
                        hits.push(r);
                        if hits.len() >= max_n {
                            return Ok(hits);
                        }
                    }
                }
            }
        }

        // Lightweight substring fallback for punctuation literals or mid-token queries
        let q_lower = q.to_lowercase();
        let terms = query_terms(q);
        let mut fallback: Vec<(usize, ChunkRow)> = Vec::new();
        for row in self.recent_chunks(FALLBACK_SCAN_LIMIT)? {
            if seen.contains(&row.id) {
                continue;
            }
            let hay = format!("{} {} {}", row.title, row.target, row.content).to_lowercase();
            let mut matched = if hay.contains(&q_lower) { 2 } else { 0 };
            for t in &terms {
                if hay.contains(t) {
                    matched += 1;
                }
            }
            if matched > 0 {
                fallback.push((matched, row));
            }
        }
        fallback.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.id.cmp(&a.1.id)));
        for (_, row) in fallback {
            hits.push(row);
            if hits.len() >= max_n {
                break;
            }
        }
        Ok(hits)
    }

    fn recall(
        &mut self,
        query: Option<&str>,
        chunk_id_raw: Option<&Value>,
        part: Option<usize>,
        limit: Option<usize>,
    ) -> Result<String> {
        if self.meta.chunks == 0 {
            return Ok("No archived context in RAM for this chat yet.".to_string());
        }

        let parsed_id: Option<i64> = chunk_id_raw.and_then(|v| match v {
            Value::Number(n) => n.as_i64(),
            Value::String(s) => {
                let cleaned = s
                    .trim()
                    .trim_start_matches('#')
                    .trim_start_matches(['c', 'C']);
                cleaned.parse::<i64>().ok()
            }
            _ => None,
        });

        if let Some(base_id) = parsed_id.filter(|id| *id > 0) {
            let offset = part.unwrap_or(1).saturating_sub(1) as i64;
            let target_id = base_id + offset;
            let Some(row) = self.get_chunk(target_id)? else {
                return Ok(format!(
                    "Archived chunk #c{target_id} was not found in this chat."
                ));
            };
            let prev = self.get_chunk(target_id - 1)?;
            let next = self.get_chunk(target_id + 1)?;
            let mut parts = vec![format!(
                "[#c{} · {} · {}]\n{}",
                row.id,
                row.title,
                format_bytes(row.byte_len),
                row.content
            )];
            if let Some(p) = prev {
                parts.push(format!("\n[Prev #c{}: {}]", p.id, p.title));
            }
            if let Some(n) = next {
                parts.push(format!("[Next #c{}: {}]", n.id, n.title));
            }
            let joined = parts.join("\n");
            if joined.chars().count() <= MAX_RECALL_CHARS {
                return Ok(joined);
            }
            return Ok(joined.chars().take(MAX_RECALL_CHARS).collect());
        }

        let q = query.unwrap_or("").trim();
        let hits = self.search_chunks(q, limit.unwrap_or(5))?;
        if hits.is_empty() {
            return Ok(if q.is_empty() {
                "No archived context in RAM for this chat yet.".to_string()
            } else {
                "No archived context in RAM matched that query.".to_string()
            });
        }

        let note = "\n\nMore archived chunks exist. Narrow `query` or fetch a specific `chunk_id`.";
        let mut out = String::new();
        for h in hits {
            let header = format!("[#c{} · {} · {}]", h.id, h.title, format_bytes(h.byte_len));
            let body_text = if !q.is_empty() {
                clip_multiline(&h.content, 1600)
            } else {
                clip_one_line(&h.content, 160)
            };
            let entry = format!("{header}\n{body_text}");
            let next = if out.is_empty() {
                entry.clone()
            } else {
                format!("{out}\n\n{entry}")
            };
            if next.chars().count() + note.len() > MAX_RECALL_CHARS {
                if !out.is_empty() {
                    return Ok(format!("{out}{note}"));
                }
                let clipped: String = entry
                    .chars()
                    .take(MAX_RECALL_CHARS.saturating_sub(note.len()))
                    .collect();
                return Ok(format!("{clipped}{note}"));
            }
            out = next;
        }
        Ok(out)
    }

    fn project_active_window(
        &mut self,
        messages: &[Value],
        context_window: usize,
        tool_tokens: usize,
        density: f64,
        configured_max_tokens: Option<usize>,
    ) -> Result<ProjectionOutcome> {
        if messages.len() < 3 {
            return Ok(ProjectionOutcome {
                messages: messages.to_vec(),
                changed: false,
                rolled_over: false,
                active_tokens: messages.iter().map(estimate_message).sum::<usize>() + tool_tokens,
                saved_tokens: 0,
            });
        }

        let Some(max_active_tokens) = resolve_active_budget(context_window, configured_max_tokens)
        else {
            return Ok(ProjectionOutcome {
                messages: messages.to_vec(),
                changed: false,
                rolled_over: false,
                active_tokens: messages.iter().map(estimate_message).sum::<usize>() + tool_tokens,
                saved_tokens: 0,
            });
        };

        let mut sys_end = 0;
        while sys_end < messages.len()
            && messages[sys_end].get("role").and_then(Value::as_str) == Some("system")
        {
            sys_end += 1;
        }
        let system_msgs = &messages[..sys_end];
        let body = &messages[sys_end..];
        if body.len() < 2 {
            return Ok(ProjectionOutcome {
                messages: messages.to_vec(),
                changed: false,
                rolled_over: false,
                active_tokens: messages.iter().map(estimate_message).sum::<usize>() + tool_tokens,
                saved_tokens: 0,
            });
        }

        let sys_tokens: usize = system_msgs.iter().map(estimate_message).sum();
        let mut call_map = HashMap::new();
        for m in body {
            for tc in extract_tool_calls(m) {
                if !tc.id.is_empty() {
                    call_map.insert(tc.id.clone(), tc);
                }
            }
        }

        let mut tail_start = 0usize;
        if let Some(ep) = &mut self.epoch {
            let hint = ep.cut_index.saturating_sub(4);
            let mut found = None;
            for i in hint..body.len() {
                if message_key(&body[i], i) == ep.cut_key {
                    found = Some(i);
                    break;
                }
            }
            if found.is_none() {
                for (i, m) in body.iter().enumerate() {
                    if message_key(m, i) == ep.cut_key {
                        found = Some(i);
                        break;
                    }
                }
            }
            if let Some(idx) = found {
                if idx > 0 || ep.checkpoint_msg.is_none() {
                    tail_start = idx;
                    ep.cut_index = idx;
                } else {
                    self.epoch = None;
                }
            } else {
                self.epoch = None;
            }
        }

        let mut stub_map: HashMap<String, Value> = self
            .epoch
            .as_ref()
            .map(|ep| ep.stubbed_tools.iter().cloned().collect())
            .unwrap_or_default();
        let mut new_stub_added = false;
        let mut current_tail = Vec::with_capacity(body.len() - tail_start);
        for (idx, m) in body[tail_start..].iter().enumerate() {
            if m.get("role").and_then(Value::as_str) != Some("tool") {
                current_tail.push(m.clone());
                continue;
            }
            let key = message_key(m, tail_start + idx);
            if let Some(cached) = stub_map.get(&key) {
                current_tail.push(cached.clone());
                continue;
            }
            let call_meta = tool_call_id_of_result(m).and_then(|id| call_map.get(&id));
            if let Some(stubbed) = self.archive_single_tool_message(
                m,
                call_meta,
                3200,
                1200,
                false,
                LIVE_OVERSIZED_TOOL_CHARS,
            )? {
                stub_map.insert(key, stubbed.clone());
                new_stub_added = true;
                current_tail.push(stubbed);
            } else {
                current_tail.push(m.clone());
            }
        }

        let checkpoint_tokens = self
            .epoch
            .as_ref()
            .and_then(|ep| ep.checkpoint_msg.as_ref())
            .map(estimate_message)
            .unwrap_or(0);
        let tail_tokens: usize = current_tail.iter().map(estimate_message).sum();
        let active_est_tokens = sys_tokens + tool_tokens + checkpoint_tokens + tail_tokens;
        let eff_density = if density.is_finite() && density > 1.0 {
            density.min(2.5)
        } else {
            1.0
        };
        let effective_active_tokens = ((active_est_tokens as f64) * eff_density).round() as usize;

        let hard_window_cap = if context_window > 0 {
            ((context_window as f64) * 0.75).floor() as usize
        } else {
            usize::MAX
        };
        let fixed_effective_tokens =
            (((sys_tokens + tool_tokens + checkpoint_tokens) as f64) * eff_density).round()
                as usize;
        let headroom_floor = MIN_WORKING_HEADROOM_TOKENS
            .min(max_active_tokens / 2)
            .max(1024);
        let effective_cap =
            hard_window_cap.min(max_active_tokens.max(fixed_effective_tokens + headroom_floor));

        let keep_current = |this: &mut Self,
                            stub_map: HashMap<String, Value>,
                            new_stub_added: bool,
                            current_tail: Vec<Value>|
         -> Result<ProjectionOutcome> {
            if this.epoch.is_none() && stub_map.is_empty() {
                return Ok(ProjectionOutcome {
                    messages: messages.to_vec(),
                    changed: false,
                    rolled_over: false,
                    active_tokens: effective_active_tokens,
                    saved_tokens: 0,
                });
            }
            if this.epoch.is_none() && !stub_map.is_empty() {
                this.epoch = Some(PersistedEpoch {
                    cut_key: message_key(&body[0], 0),
                    cut_index: 0,
                    checkpoint_msg: None,
                    stubbed_tools: stub_map.into_iter().collect(),
                    archived_tokens: 0,
                });
                this.save_epoch()?;
            } else if new_stub_added {
                if let Some(ep) = &mut this.epoch {
                    ep.stubbed_tools = stub_map.into_iter().collect();
                }
                this.save_epoch()?;
            }

            let mut out = system_msgs.to_vec();
            let has_cp = if let Some(cp) = this.epoch.as_ref().and_then(|e| e.checkpoint_msg.clone())
            {
                out.push(cp);
                true
            } else {
                false
            };
            let saved = this
                .epoch
                .as_ref()
                .map(|e| e.archived_tokens)
                .unwrap_or(0);
            let changed = has_cp
                || this
                    .epoch
                    .as_ref()
                    .map(|e| !e.stubbed_tools.is_empty())
                    .unwrap_or(false);
            out.extend(current_tail);
            Ok(ProjectionOutcome {
                messages: out,
                changed,
                rolled_over: false,
                active_tokens: effective_active_tokens,
                saved_tokens: saved,
            })
        };

        if effective_active_tokens <= effective_cap {
            return keep_current(self, stub_map, new_stub_added, current_tail);
        }

        let working_room =
            MIN_WORKING_HEADROOM_TOKENS.max(effective_cap.saturating_sub(fixed_effective_tokens));
        let tail_budget = MIN_RETAIN_TAIL_TOKENS.max(
            MAX_RETAIN_TAIL_TOKENS
                .min((((working_room as f64) / eff_density) * 0.32).floor() as usize),
        );

        let cut = find_rollover_cut(body, tail_start, tail_budget);
        if cut <= tail_start || cut >= body.len() {
            return keep_current(self, stub_map, new_stub_added, current_tail);
        }

        let to_archive = &body[tail_start..cut];
        let archived_slice_tokens: usize = to_archive.iter().map(estimate_message).sum();
        let min_batch = MIN_ROLLOVER_ARCHIVE_TOKENS
            .max((((working_room as f64) / eff_density) * 0.25).floor() as usize);
        let has_existing_cp = self
            .epoch
            .as_ref()
            .and_then(|e| e.checkpoint_msg.as_ref())
            .is_some();
        if has_existing_cp
            && archived_slice_tokens < min_batch
            && effective_active_tokens < hard_window_cap
        {
            return keep_current(self, stub_map, new_stub_added, current_tail);
        }

        let mut current_user_req = String::new();
        for m in body.iter().rev() {
            let t = human_user_text(m);
            if !t.is_empty() {
                current_user_req = t;
                break;
            }
        }

        let Some(compacted) =
            self.compact_slice(to_archive, &call_map, &current_user_req, 1600, None, false)?
        else {
            return keep_current(self, stub_map, new_stub_added, current_tail);
        };

        // Format checkpoint message in standard OpenAI user message format so every engine
        // (`strata-poly`, `maya-nemochonk`, `strata`, remote APIs) tokenizes it deterministically
        // right after `system`.
        let checkpoint_msg = json!({
            "id": format!("ram-rag-gen-{}", compacted.gen),
            "role": "user",
            "source": { "kind": "ram-rag-checkpoint" },
            "content": compacted.text,
        });

        let mut next_stubs = HashMap::new();
        let raw_new_tail = &body[cut..];
        let mut new_tail = Vec::with_capacity(raw_new_tail.len());
        for (idx, m) in raw_new_tail.iter().enumerate() {
            if m.get("role").and_then(Value::as_str) != Some("tool") {
                new_tail.push(m.clone());
                continue;
            }
            let key = message_key(m, cut + idx);
            if let Some(cached) = stub_map.get(&key) {
                next_stubs.insert(key, cached.clone());
                new_tail.push(cached.clone());
                continue;
            }
            let is_last = idx + 1 == raw_new_tail.len();
            let call_meta = tool_call_id_of_result(m).and_then(|id| call_map.get(&id));
            let stubbed_opt = if is_last {
                self.archive_single_tool_message(
                    m,
                    call_meta,
                    3200,
                    1200,
                    false,
                    LIVE_OVERSIZED_TOOL_CHARS,
                )?
            } else {
                self.archive_single_tool_message(
                    m,
                    call_meta,
                    1000,
                    400,
                    true,
                    ROLLOVER_TOOL_STUB_CHARS,
                )?
            };
            if let Some(stubbed) = stubbed_opt {
                next_stubs.insert(key, stubbed.clone());
                new_tail.push(stubbed);
            } else {
                new_tail.push(m.clone());
            }
        }

        let total_before: usize = body.iter().map(estimate_message).sum();
        let total_after: usize =
            estimate_message(&checkpoint_msg) + new_tail.iter().map(estimate_message).sum::<usize>();
        let saved_tokens = total_before.saturating_sub(total_after);
        let projected_est = sys_tokens + tool_tokens + total_after;

        self.epoch = Some(PersistedEpoch {
            cut_key: message_key(&body[cut], cut),
            cut_index: cut,
            checkpoint_msg: Some(checkpoint_msg.clone()),
            stubbed_tools: next_stubs.into_iter().collect(),
            archived_tokens: saved_tokens,
        });
        self.save_epoch()?;

        let mut out = system_msgs.to_vec();
        out.push(checkpoint_msg);
        out.extend(new_tail);

        Ok(ProjectionOutcome {
            messages: out,
            changed: true,
            rolled_over: true,
            active_tokens: ((projected_est as f64) * eff_density).round() as usize,
            saved_tokens,
        })
    }
}

/// Multi-conversation RAM-RAG manager storing each chat in its own isolated WAL SQLite file:
/// `<data_dir>/agent/ram-rag/<chat_hash>.sqlite`.
pub struct RamRagManager {
    base_dir: PathBuf,
    archives: Mutex<HashMap<String, ConversationArchive>>,
    loaded_tool_groups: Mutex<HashMap<String, HashSet<String>>>,
}

impl RamRagManager {
    pub fn new(data_dir: &Path) -> Self {
        let base_dir = data_dir.join("agent").join("ram-rag");
        let _ = fs::create_dir_all(&base_dir);
        Self {
            base_dir,
            archives: Mutex::new(HashMap::new()),
            loaded_tool_groups: Mutex::new(HashMap::new()),
        }
    }

    /// Path to `<data_dir>/agent/ram-rag/<chat_hash>.sqlite` for a conversation.
    pub fn db_path_for(&self, chat_id: &str) -> PathBuf {
        self.base_dir
            .join(format!("{}.sqlite", chat_db_hash(chat_id)))
    }

    fn with_archive<T>(
        &self,
        chat_id: &str,
        f: impl FnOnce(&mut ConversationArchive) -> Result<T>,
    ) -> Result<T> {
        let mut map = self.archives.lock();
        if !map.contains_key(chat_id) {
            // Bound open SQLite file descriptors cleanly while preserving persisted WAL files on disk
            if map.len() >= 32 {
                if let Some(evict_key) = map.keys().next().cloned() {
                    map.remove(&evict_key);
                }
            }
            let path = self.db_path_for(chat_id);
            let arch = ConversationArchive::open(&path)?;
            map.insert(chat_id.to_string(), arch);
        }
        let arch = map.get_mut(chat_id).expect("archive inserted");
        f(arch)
    }

    /// Project an outgoing message list under the active token budget, pinning or reusing
    /// `[RAM-RAG Archive Checkpoint ...]` right after `system`.
    pub fn project_active_window(
        &self,
        chat_id: &str,
        messages: &[Value],
        context_window: usize,
        tool_tokens: usize,
        density: f64,
        configured_max_tokens: Option<usize>,
    ) -> Result<ProjectionOutcome> {
        self.with_archive(chat_id, |arch| {
            arch.project_active_window(
                messages,
                context_window,
                tool_tokens,
                density,
                configured_max_tokens,
            )
        })
    }

    /// Force manual `/compact` archiving of earlier turns into this conversation's RAM-RAG SQLite DB.
    pub fn force_compact(
        &self,
        chat_id: &str,
        messages: &[Value],
        current_user_request: &str,
    ) -> Result<Option<CompactOutcome>> {
        let mut sys_end = 0;
        while sys_end < messages.len()
            && messages[sys_end].get("role").and_then(Value::as_str) == Some("system")
        {
            sys_end += 1;
        }
        let body = &messages[sys_end..];
        if body.len() < 2 {
            return Ok(None);
        }
        let mut call_map = HashMap::new();
        for m in body {
            for tc in extract_tool_calls(m) {
                if !tc.id.is_empty() {
                    call_map.insert(tc.id.clone(), tc);
                }
            }
        }
        // Keep the latest turn intact when manually compacting if possible
        let balanced = balanced_boundaries(body);
        let mut cut = body.len();
        for idx in (2..body.len()).rev() {
            if balanced[idx] {
                cut = idx;
                break;
            }
        }
        self.with_archive(chat_id, |arch| {
            let outcome = arch.compact_slice(
                &body[..cut],
                &call_map,
                current_user_request,
                2400,
                None,
                true,
            )?;
            if let Some(ref comp) = outcome {
                let cp_msg = json!({
                    "id": format!("ram-rag-gen-{}", comp.gen),
                    "role": "user",
                    "source": { "kind": "ram-rag-checkpoint" },
                    "content": comp.text,
                });
                let cut_key = if cut < body.len() {
                    message_key(&body[cut], cut)
                } else {
                    format!("end:{}", comp.gen)
                };
                arch.epoch = Some(PersistedEpoch {
                    cut_key,
                    cut_index: cut,
                    checkpoint_msg: Some(cp_msg),
                    stubbed_tools: Vec::new(),
                    archived_tokens: comp.source_tokens.saturating_sub(comp.output_tokens),
                });
                let _ = arch.save_epoch();
            }
            Ok(outcome)
        })
    }

    /// Archive older messages (`body[..cut]`) verbatim into RAM-RAG SQLite, combine with an optional
    /// rolling LLM token summary, stub oversized tool outputs in the retained tail, and physically
    /// prune `messages` in-place so active tokens shrink immediately and never accumulate endlessly.
    pub fn apply_summarization_prune(
        &self,
        chat_id: &str,
        messages: &mut Vec<Value>,
        current_user_request: &str,
        retain_tail_tokens: usize,
        llm_summary: Option<&str>,
    ) -> Result<Option<CompactOutcome>> {
        let mut sys_end = 0;
        while sys_end < messages.len()
            && messages[sys_end].get("role").and_then(Value::as_str) == Some("system")
        {
            sys_end += 1;
        }
        if messages.len().saturating_sub(sys_end) < 3 {
            return Ok(None);
        }

        let system_msgs = messages[..sys_end].to_vec();
        let body = &messages[sys_end..];
        let cut = find_rollover_cut(body, 0, retain_tail_tokens.max(600));
        if cut < 2 || cut > body.len() {
            return Ok(None);
        }

        let mut call_map = HashMap::new();
        for m in body {
            for tc in extract_tool_calls(m) {
                if !tc.id.is_empty() {
                    call_map.insert(tc.id.clone(), tc);
                }
            }
        }

        let outcome = self.with_archive(chat_id, |arch| {
            let Some(comp) = arch.compact_slice(
                &body[..cut],
                &call_map,
                current_user_request,
                2400,
                llm_summary,
                true,
            )?
            else {
                return Ok(None);
            };

            let cp_msg = json!({
                "id": format!("ram-rag-gen-{}", comp.gen),
                "role": "user",
                "source": { "kind": "ram-rag-checkpoint" },
                "content": comp.text,
            });

            let raw_tail = &body[cut..];
            let mut cleaned_tail = Vec::with_capacity(raw_tail.len());
            for (idx, m) in raw_tail.iter().enumerate() {
                if m.get("role").and_then(Value::as_str) != Some("tool") {
                    cleaned_tail.push(m.clone());
                    continue;
                }
                let is_last = idx + 1 == raw_tail.len();
                let call_meta = tool_call_id_of_result(m).and_then(|id| call_map.get(&id));
                let stubbed = if is_last {
                    arch.archive_single_tool_message(
                        m,
                        call_meta,
                        2400,
                        800,
                        false,
                        ROLLOVER_TOOL_STUB_CHARS,
                    )?
                } else {
                    arch.archive_single_tool_message(
                        m,
                        call_meta,
                        900,
                        350,
                        true,
                        3_200,
                    )?
                };
                cleaned_tail.push(stubbed.unwrap_or_else(|| m.clone()));
            }

            // Since `messages` is physically rewritten with `cp_msg` at `sys_end`, reset `epoch`
            // so subsequent `project_active_window` calls operate directly on the pruned slice.
            arch.epoch = None;
            let _ = arch.save_epoch();

            Ok(Some((comp, cp_msg, cleaned_tail)))
        })?;

        let Some((comp, cp_msg, mut cleaned_tail)) = outcome else {
            return Ok(None);
        };

        strip_stale_reasoning(&mut cleaned_tail);
        let mut rebuilt = Vec::with_capacity(system_msgs.len() + 1 + cleaned_tail.len());
        rebuilt.extend(system_msgs);
        rebuilt.push(cp_msg);
        rebuilt.extend(cleaned_tail);
        *messages = rebuilt;

        Ok(Some(comp))
    }

    /// Execute `context_recall` against `chat_id`'s isolated SQLite FTS5 archive.
    pub fn recall(
        &self,
        chat_id: &str,
        query: Option<&str>,
        chunk_id: Option<&Value>,
        part: Option<usize>,
        limit: Option<usize>,
    ) -> Result<String> {
        let path = self.db_path_for(chat_id);
        if !path.exists() && !self.archives.lock().contains_key(chat_id) {
            return Ok("No archived context in RAM for this chat yet.".to_string());
        }
        self.with_archive(chat_id, |arch| arch.recall(query, chunk_id, part, limit))
    }

    /// Remove a conversation's RAM-RAG SQLite database (`.sqlite`, `-wal`, `-shm`) and tool group state cleanly.
    pub fn forget(&self, chat_id: &str) {
        self.archives.lock().remove(chat_id);
        self.loaded_tool_groups.lock().remove(chat_id);
        let db_path = self.db_path_for(chat_id);
        for suffix in ["", "-wal", "-shm"] {
            let target = PathBuf::from(format!("{}{suffix}", db_path.display()));
            let _ = fs::remove_file(target);
        }
    }

    /// Classify a tool name into its `load_tools` catalog group.
    /// Note: `workflow` is NEVER exposed or mapped into `planning`.
    pub fn tool_group_of(name: &str) -> &'static str {
        match name {
            "read" | "glob" | "grep" | "bash" | "pwsh" | "edit" | "write" | "ask_user"
            | "ask_user_question" => "workspace",
            "read_image" | "present" | "working_directory" => "files",
            "web_search" | "web_fetch" => "web",
            "todo_write" | "skill" | "get_goal" | "create_goal" | "update_goal" => "planning",
            "subagent" | "list_agents" | "send_message" => "helpers",
            "memory_remember" | "memory_recall" | "memory_list" | "memory_forget"
            | "workspace_search" => "memory",
            _ if name.starts_with("browser_")
                || name.starts_with("mcp__strata-visual-browser__") =>
            {
                "visual_browser"
            }
            _ if name.starts_with("mcp__strata-memory__") => "memory",
            _ if name.starts_with("job_") => "jobs",
            _ => "extensions",
        }
    }

    /// Activate a tool group for `chat_id` (monotonic: once loaded, stays active for KV prefix stability).
    pub fn activate_tool_group(&self, chat_id: &str, group: &str) -> Result<String> {
        if !TOOL_LOADER_GROUPS.contains(&group) {
            anyhow::bail!(
                "Unknown tool group '{}'. Available groups: {}",
                group,
                TOOL_LOADER_GROUPS.join(", ")
            );
        }
        self.loaded_tool_groups
            .lock()
            .entry(chat_id.to_string())
            .or_default()
            .insert(group.to_string());
        Ok(format!(
            "Loaded {group}. Use the available tools to continue."
        ))
    }

    /// Monotonically seed active tool groups for `chat_id` from any tools already called in `messages`
    /// (plus `workspace` + `web` when `include_default_work_groups` is true), keeping bulky specialized
    /// groups (`visual_browser`, `memory`, `helpers`, `planning`, `files`, `jobs`, `extensions`) deferred
    /// behind `load_tools` until needed so local models save ~5,000+ schema tokens on routine tool loops.
    pub fn seed_tool_groups_for_turn(
        &self,
        chat_id: &str,
        messages: &[Value],
        include_default_work_groups: bool,
    ) {
        let mut guard = self.loaded_tool_groups.lock();
        let active = guard.entry(chat_id.to_string()).or_default();
        if include_default_work_groups {
            active.insert("workspace".to_string());
            active.insert("web".to_string());
        }
        for m in messages {
            for tc in extract_tool_calls(m) {
                if tc.name == "load_tools" {
                    if let Some(grp) = tc.args.get("group").and_then(Value::as_str) {
                        if TOOL_LOADER_GROUPS.contains(&grp) {
                            active.insert(grp.to_string());
                        }
                    }
                } else if !matches!(tc.name.as_str(), "current_time" | RECALL_TOOL_NAME | "workflow")
                {
                    active.insert(Self::tool_group_of(&tc.name).to_string());
                }
            }
            if m.get("role").and_then(Value::as_str) == Some("tool") {
                if let Some(tname) = m.get("name").and_then(Value::as_str) {
                    if !matches!(
                        tname,
                        "load_tools" | "current_time" | RECALL_TOOL_NAME | "workflow"
                    ) {
                        active.insert(Self::tool_group_of(tname).to_string());
                    }
                }
            }
            // Also seed any tool groups recorded in persisted UI chat history (`tools: [{name: ...}]`)
            if let Some(ui_tools) = m.get("tools").and_then(Value::as_array) {
                for item in ui_tools {
                    if let Some(tname) = item
                        .get("name")
                        .or_else(|| item.get("tool"))
                        .and_then(Value::as_str)
                    {
                        if !matches!(
                            tname,
                            "load_tools" | "current_time" | RECALL_TOOL_NAME | "workflow"
                        ) {
                            active.insert(Self::tool_group_of(tname).to_string());
                        }
                    }
                }
            }
        }
    }

    /// Project tools monotonically for `chat_id`:
    /// - Never includes `workflow` (prevents NemoChonk from calling a non-existent `workflow` tool).
    /// - Always keeps `current_time` and `context_recall` stably present so the tools KV prefix never shrinks.
    /// - In `light_tools` mode (when no group has been loaded yet), exposes starter tools (`bash`/`pwsh`,
    ///   `browser_open`, `current_time`, `context_recall`, and `load_tools`) and expands monotonically on demand.
    pub fn project_tools(
        &self,
        chat_id: &str,
        full_catalog: &[Value],
        light_tools: bool,
    ) -> Vec<Value> {
        // Filter out any accidental `workflow` tool definition unconditionally
        let sanitized: Vec<Value> = full_catalog
            .iter()
            .filter(|t| {
                let name = t
                    .get("function")
                    .unwrap_or(t)
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                name != "workflow"
            })
            .cloned()
            .collect();

        let mut groups_guard = self.loaded_tool_groups.lock();
        let active_groups = groups_guard.entry(chat_id.to_string()).or_default();

        if !light_tools {
            // Mark all groups active monotonically for this conversation so subsequent turns never shrink
            for g in TOOL_LOADER_GROUPS {
                active_groups.insert((*g).to_string());
            }
            return sanitized
                .into_iter()
                .filter(|t| {
                    let name = t
                        .get("function")
                        .unwrap_or(t)
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    name != "load_tools"
                })
                .collect();
        }

        // Light-tools mode: keep starter direct tools + any already-activated groups + current_time + context_recall + load_tools
        let available_groups: HashSet<&str> = sanitized
            .iter()
            .filter_map(|t| {
                let name = t
                    .get("function")
                    .unwrap_or(t)
                    .get("name")
                    .and_then(Value::as_str)?;
                if matches!(name, "current_time" | "context_recall" | "load_tools") {
                    None
                } else {
                    Some(Self::tool_group_of(name))
                }
            })
            .collect();

        let mut visible = Vec::new();
        for tool in &sanitized {
            let name = tool
                .get("function")
                .unwrap_or(tool)
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("");
            if name == "load_tools" {
                continue;
            }
            if name == "current_time" || name == RECALL_TOOL_NAME {
                visible.push(tool.clone());
                continue;
            }
            let grp = Self::tool_group_of(name);
            let is_direct = matches!(
                name,
                "bash" | "pwsh" | "browser_open" | "mcp__strata-visual-browser__browser_open"
            );
            if active_groups.contains(grp) || is_direct {
                visible.push(tool.clone());
            }
        }

        let remaining: Vec<&str> = TOOL_LOADER_GROUPS
            .iter()
            .copied()
            .filter(|g| available_groups.contains(g) && !active_groups.contains(*g))
            .collect();

        if !remaining.is_empty() {
            visible.push(json!({
                "type": "function",
                "function": {
                    "name": "load_tools",
                    "description": "Load additional tools. Use workspace for files and editing, web for search and fetch, visual_browser for page interaction, files for images, memory for saved notes and codebase search, helpers for subagents, and planning for checklists, skills and goals.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "group": {
                                "type": "string",
                                "enum": remaining,
                            }
                        },
                        "required": ["group"],
                        "additionalProperties": false
                    }
                }
            }));
        }

        visible
    }
}

/// JSON Schema definition for the `context_recall` tool.
pub fn context_recall_tool_schema() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": RECALL_TOOL_NAME,
            "description": "Search or fetch earlier text turns and tool outputs archived in RAM for this chat (including text pointers to video, audio, or image files). Pass `query` for FTS5 BM25 keyword search, `chunk_id` (e.g. 14) to fetch an exact chunk verbatim (optionally with `part`), or omit both to list recent archived chunks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Keywords, file path, URL, symbol, or topic to search in archived RAM context."
                    },
                    "chunk_id": {
                        "type": ["integer", "string"],
                        "description": "Exact archived chunk ID (e.g. 14 or \"#c14\") to fetch verbatim."
                    },
                    "part": {
                        "type": "integer",
                        "description": "Optional 1-based part offset when paging multi-part archived outputs."
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum chunks to return (1-12, default 5)."
                    }
                },
                "additionalProperties": false
            }
        }
    })
}
