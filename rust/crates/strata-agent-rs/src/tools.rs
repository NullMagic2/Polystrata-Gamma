//! Full Native Agent Toolset, Mode Approval Gate, Argument Coercion & Deliverable Tracker (`tools.rs`).
//!
//! Replaces `@deepseek-ai/dsh` built-in tools plus `app/host/server/agent/blocked-folders.mjs`,
//! `plugins/strata-gate.mjs`, `deliverables.mjs`, `events.mjs`, `ask.mjs`, `user-questions.mjs`,
//! and `tools-catalog.mjs`:
//! - Cross-platform `bash` (Unix) / `pwsh` (Windows) with `polystrata-preview` PATH injection,
//!   blocked-folder enforcement, app install directory protection, process-tree kill on timeout
//!   or cancellation, and clean output capping.
//! - `read` (backed by `documents.rs` + `@path` and `.strata/attachments` resolution), `write`,
//!   `edit` (exact, CRLF-normalized, and unique line-trimmed replacement + `DeliverableTracker`),
//!   `glob` (`globset` + `ignore`), `grep` (`regex` + `ignore` with glob filter & context lines),
//!   and `read_image` (base64 PNG/JPEG/WebP/GIF vision attachment when `endpoint.vision` is true).
//! - `todo_write`, `ask_user` / `ask_user_question`, `load_tools`, `current_time`, `working_directory`,
//!   `present`, `skill`, `get_goal` / `create_goal` / `update_goal`, `web_search`, `web_fetch`,
//!   `subagent` / `list_agents` / `send_message`, `context_recall`, `memory_*` / `workspace_search`,
//!   `browser_*`, custom user tools, and MCP tools.

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use base64::Engine;
use globset::{GlobBuilder, GlobMatcher};
use ignore::WalkBuilder;
use parking_lot::Mutex;
use regex::{Regex, RegexBuilder};
use serde_json::{json, Map, Value};
use strata_core::agent_api::CancelToken;
use tokio::io::AsyncReadExt;
use tokio::process::Command;

use crate::documents::read_document;
use crate::mcp_client::kill_process_tree;
use crate::memory::{memory_tool_schemas, unix_secs_to_iso8601};
use crate::ram_rag::context_recall_tool_schema;
use crate::visual_browser::visual_browser_tool_schemas;

pub const NOT_IN_MODE: &str = "Not allowed in this mode. Nothing ran.";
pub const LAUNCHED_TEXT: &str = "The command finished without an error, so the program was started. PolyStrata cannot confirm that a window or page actually opened.";
const BASH_OUTPUT_CAP_CHARS: usize = 30_000;
const DEFAULT_BASH_TIMEOUT_MS: u64 = 120_000;
const MAX_BASH_TIMEOUT_MS: u64 = 600_000;
const MAX_IMAGE_BYTES: u64 = 6 * 1024 * 1024;

/// Delegation and loader tools do not emit standalone tool cards in the chat stream.
pub fn is_no_card_tool(name: &str) -> bool {
    matches!(
        name,
        "subagent"
            | "subagent_fork"
            | "send_message"
            | "interrupt_agent"
            | "list_agents"
            | "load_tools"
    )
}

fn clip_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        text.to_string()
    } else {
        let head: String = text.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{head}…")
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Blocked Folders & Protected App Install Directory Gate
// ---------------------------------------------------------------------------

pub fn extract_blocked_folders(tools_settings: &Value) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(arr) = tools_settings
        .get("blockedFolders")
        .and_then(Value::as_array)
    {
        for item in arr {
            if let Some(s) = item.as_str() {
                let t = s.trim();
                if !t.is_empty() {
                    out.push(t.to_string());
                }
            } else if let Some(s) = item
                .get("shown")
                .or_else(|| item.get("path"))
                .and_then(Value::as_str)
            {
                let t = s.trim();
                if !t.is_empty() {
                    out.push(t.to_string());
                }
            }
        }
    }
    out
}

fn normalize_slash_lower(s: &str) -> String {
    s.replace('\\', "/")
        .trim_end_matches('/')
        .to_ascii_lowercase()
}

fn expand_blocked_forms(folder: &str) -> Vec<String> {
    let trimmed = folder.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let mut forms = HashSet::new();
    let norm = normalize_slash_lower(trimmed);
    if !norm.is_empty() {
        forms.insert(norm.clone());
    }
    if let Ok(canon) = strata_core::paths::canonicalize_plain(trimmed) {
        let c = normalize_slash_lower(&canon.to_string_lossy());
        if !c.is_empty() {
            forms.insert(c);
        }
    }
    let home = strata_core::paths::home_dir();
    let home_norm = normalize_slash_lower(&home.to_string_lossy());
    if !home_norm.is_empty() && norm.starts_with(&home_norm) {
        let suffix = &norm[home_norm.len()..];
        if suffix.is_empty() || suffix.starts_with('/') {
            forms.insert(format!("~{suffix}"));
            forms.insert(format!("$home{suffix}"));
            forms.insert(format!("${{home}}{suffix}"));
            forms.insert(format!("%userprofile%{suffix}"));
        }
    }
    if let Some(rest) = norm.strip_prefix("~/") {
        forms.insert(format!("{home_norm}/{rest}"));
    } else if norm == "~" {
        forms.insert(home_norm);
    }
    // Windows drive letter <-> WSL `/mnt/<drive>/...` equivalence
    let bytes = norm.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        let drive = bytes[0] as char;
        let rest = norm[2..].trim_start_matches('/');
        if rest.is_empty() {
            forms.insert(format!("/mnt/{drive}"));
        } else {
            forms.insert(format!("/mnt/{drive}/{rest}"));
        }
    }
    forms.into_iter().filter(|f| f.len() >= 2).collect()
}

fn text_mentions_path_prefix(haystack_lower_slash: &str, needle: &str) -> bool {
    let mut start = 0usize;
    while let Some(rel_idx) = haystack_lower_slash[start..].find(needle) {
        let idx = start + rel_idx;
        let before_ok = if idx == 0 {
            true
        } else {
            let prev = haystack_lower_slash.as_bytes()[idx - 1];
            !prev.is_ascii_alphanumeric() && prev != b'_' && prev != b'-' && prev != b'.'
        };
        let end = idx + needle.len();
        let after_ok = if end >= haystack_lower_slash.len() {
            true
        } else {
            let next = haystack_lower_slash.as_bytes()[end];
            next == b'/'
                || next.is_ascii_whitespace()
                || matches!(
                    next,
                    b'"' | b'\'' | b';' | b'|' | b'&' | b')' | b']' | b'}' | b',' | b':'
                )
        };
        if before_ok && after_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

fn collect_arg_strings(val: &Value, out: &mut Vec<String>) {
    match val {
        Value::String(s) => out.push(s.clone()),
        Value::Array(arr) => {
            for v in arr {
                collect_arg_strings(v, out);
            }
        }
        Value::Object(map) => {
            for (k, v) in map {
                if matches!(
                    k.as_str(),
                    "path" | "file_path" | "filePath" | "cwd" | "directory" | "workspace_path"
                ) {
                    if let Some(s) = v.as_str() {
                        out.push(format!("__PATH__:{s}"));
                    }
                }
                collect_arg_strings(v, out);
            }
        }
        _ => {}
    }
}

/// Check whether any argument references a user-configured blocked folder.
/// Returns the matching folder display name when blocked.
pub fn find_blocked_folder_in_args(
    args: &Value,
    workspace_path: &Path,
    blocked_folders: &[String],
) -> Option<String> {
    if blocked_folders.is_empty() {
        return None;
    }
    let mut strings = Vec::new();
    collect_arg_strings(args, &mut strings);
    // Also check workspace_path itself when tools operate implicitly on the workspace
    strings.push(format!("__PATH__:{}", workspace_path.display()));

    let mut prepared: Vec<String> = Vec::new();
    for s in &strings {
        if let Some(raw_p) = s.strip_prefix("__PATH__:") {
            let resolved = resolve_workspace_path(workspace_path, raw_p);
            prepared.push(normalize_slash_lower(&resolved.to_string_lossy()));
            if let Ok(canon) = strata_core::paths::canonicalize_plain(&resolved) {
                prepared.push(normalize_slash_lower(&canon.to_string_lossy()));
            }
        } else {
            prepared.push(normalize_slash_lower(s));
        }
    }

    for shown in blocked_folders {
        let forms = expand_blocked_forms(shown);
        for form in &forms {
            for hay in &prepared {
                if hay == form || text_mentions_path_prefix(hay, form) {
                    return Some(shown.clone());
                }
            }
        }
    }
    None
}

fn is_path_within(parent: &Path, child: &Path) -> bool {
    let p_canon = strata_core::paths::canonicalize_plain(parent).unwrap_or_else(|_| parent.to_path_buf());
    let c_canon = strata_core::paths::canonicalize_plain(child).unwrap_or_else(|_| {
        if let Some(par) = child.parent() {
            if let Ok(par_c) = strata_core::paths::canonicalize_plain(par) {
                if let Some(name) = child.file_name() {
                    return par_c.join(name);
                }
            }
        }
        child.to_path_buf()
    });
    let p_str = normalize_slash_lower(&p_canon.to_string_lossy());
    let c_str = normalize_slash_lower(&c_canon.to_string_lossy());
    if p_str.is_empty() {
        return false;
    }
    c_str == p_str || c_str.starts_with(&format!("{p_str}/"))
}

/// Block modifying PolyStrata's own installed application directory when the active workspace is outside it.
pub fn check_protected_app_mutation(
    tool_name: &str,
    args: &Value,
    workspace_path: &Path,
) -> Option<String> {
    let mut protected_roots = Vec::new();
    let inst = strata_core::paths::install_dir();
    if inst.exists() && !is_path_within(&inst, workspace_path) {
        protected_roots.push(inst);
    }
    let pkg = strata_core::paths::package_root();
    if pkg.exists() && !is_path_within(&pkg, workspace_path) {
        protected_roots.push(pkg);
    }
    if protected_roots.is_empty() {
        return None;
    }

    if matches!(tool_name, "write" | "edit") {
        if let Some(raw_p) = args
            .get("file_path")
            .or_else(|| args.get("path"))
            .and_then(Value::as_str)
        {
            let target = resolve_workspace_path(workspace_path, raw_p);
            for root in &protected_roots {
                if is_path_within(root, &target) {
                    return Some(format!(
                        "Refused to modify PolyStrata's own installation directory ({}).",
                        root.display()
                    ));
                }
            }
        }
    } else if matches!(tool_name, "bash" | "pwsh") {
        let cmd = args.get("command").and_then(Value::as_str).unwrap_or("");
        if !is_read_only_shell_command(cmd) {
            let cmd_norm = normalize_slash_lower(cmd);
            for root in &protected_roots {
                let r_norm = normalize_slash_lower(&root.to_string_lossy());
                if r_norm.len() >= 4 && text_mentions_path_prefix(&cmd_norm, &r_norm) {
                    return Some(format!(
                        "Refused to run a modifying command against PolyStrata's installation directory ({}).",
                        root.display()
                    ));
                }
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Shell Read-Only Classifier & Mode Gate (`manual` / `plan` / `bypass`)
// ---------------------------------------------------------------------------

pub fn is_read_only_shell_command(command: &str) -> bool {
    let trimmed = command.trim();
    if trimmed.is_empty() {
        return false;
    }
    static VERSION_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let version_re = VERSION_RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(node|python|python3|py|npm|pnpm|git|dotnet|cargo|rustc|go|java|pip|pip3)\s+(--version|-v|-version|version)$",
        )
        .expect("version re")
    });
    if version_re.is_match(trimmed) {
        return true;
    }

    // Disallow chaining, redirection, command substitution, multiline, and mutating cmdlets/binaries
    if trimmed.contains([';', '&', '<', '>', '`', '$', '{', '}', '(', ')', '\r', '\n']) {
        return false;
    }

    static UNSAFE_WORDS_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let unsafe_re = UNSAFE_WORDS_RE.get_or_init(|| {
        Regex::new(
            r"(?i)(--%|\bout-file\b|\bset-content\b|\badd-content\b|\binvoke-|\biex\b|\bstart-|\bnew-|\bremove-|\bcopy-|\bmove-|\brename-|\bclear-|\bset-|\bpush-|\bexpand-|\bsave-|\binstall-|\bcurl\b|\bwget\b|\bsudo\b|\brm\b|\bmv\b|\bcp\b|\bchmod\b|\bchown\b|\bmkdir\b|\btouch\b|\btee\b|\bdd\b|\bkill\b|\bpkill\b|\bsh\b|\bbash\b|\bpwsh\b|\bpowershell\b|\bcmd\b|-exec\b|-delete\b|-execdir\b|--pre\b|--compress-program\b)",
        )
        .expect("unsafe words re")
    });
    if unsafe_re.is_match(trimmed) {
        return false;
    }

    for seg in trimmed.split('|') {
        let seg = seg.trim();
        if seg.is_empty() {
            return false;
        }
        let tokens: Vec<&str> = seg.split_whitespace().collect();
        let Some(first) = tokens.first() else {
            return false;
        };
        let cmd_lower = first.to_ascii_lowercase();
        match cmd_lower.as_str() {
            "ls" | "dir" | "pwd" | "whoami" | "id" | "uname" | "which" | "wc" | "cat"
            | "head" | "stat" | "du" | "df" | "basename" | "dirname" | "realpath"
            | "readlink" | "echo" | "grep" | "egrep" | "fgrep" | "rg" | "get-childitem"
            | "gci" | "get-content" | "gc" | "get-location" | "gl" | "select-string"
            | "sls" | "measure-object" | "select-object" | "where-object" | "test-path" => {
                // Ensure write/follow flags like `-o` on sort/tree or `-f` on tail aren't present
                if tokens[1..].iter().any(|t| {
                    *t == "-o"
                        || t.starts_with("--output=")
                        || *t == "--pre"
                        || t.starts_with("--pre=")
                }) {
                    return false;
                }
            }
            "tail" => {
                if tokens[1..].iter().any(|t| {
                    *t == "-f"
                        || *t == "-F"
                        || *t == "--follow"
                        || t.starts_with("--follow=")
                        || *t == "--retry"
                }) {
                    return false;
                }
            }
            "sort" | "tree" => {
                if tokens[1..]
                    .iter()
                    .any(|t| *t == "-o" || t.starts_with("-o") || t.starts_with("--output"))
                {
                    return false;
                }
            }
            "git" => {
                let Some(sub) = tokens.get(1).map(|s| s.to_ascii_lowercase()) else {
                    return false;
                };
                if !matches!(
                    sub.as_str(),
                    "status"
                        | "log"
                        | "diff"
                        | "show"
                        | "rev-list"
                        | "shortlog"
                        | "rev-parse"
                        | "ls-files"
                        | "ls-tree"
                        | "blame"
                        | "describe"
                        | "grep"
                ) {
                    return false;
                }
                if tokens[2..].iter().any(|t| {
                    *t == "--ext-diff"
                        || *t == "--textconv"
                        || *t == "-O"
                        || t.starts_with("--output")
                }) {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}

pub fn is_read_only_tool(name: &str, args: &Value) -> bool {
    if matches!(
        name,
        "read"
            | "glob"
            | "grep"
            | "read_image"
            | "working_directory"
            | "todo_write"
            | "skill"
            | "present"
            | "get_goal"
            | "create_goal"
            | "update_goal"
            | "list_agents"
            | "ask_user"
            | "ask_user_question"
            | "load_tools"
            | "current_time"
            | "context_recall"
            | "subagent"
            | "send_message"
            | "memory_recall"
            | "memory_list"
            | "workspace_search"
            | "mcp__strata-memory__memory_recall"
            | "mcp__strata-memory__memory_list"
            | "mcp__strata-memory__workspace_search"
            | "browser_snapshot"
            | "browser_inspect_design"
            | "mcp__strata-visual-browser__browser_snapshot"
            | "mcp__strata-visual-browser__browser_inspect_design"
            | "mcp__browser__browser_snapshot"
            | "mcp__browser__browser_take_screenshot"
    ) {
        return true;
    }
    if name.starts_with("mcp__strata-instructions__") {
        return true;
    }
    if matches!(name, "bash" | "pwsh") {
        let cmd = args.get("command").and_then(Value::as_str).unwrap_or("");
        return is_read_only_shell_command(cmd);
    }
    false
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GateDecision {
    Allow,
    Ask { reason: String },
    Deny { reason: String },
}

pub fn evaluate_mode_gate(
    mode: &str,
    tool_name: &str,
    args: &Value,
    tools_settings: &Value,
    web_approved_in_chat: bool,
    blocked_folders: &[String],
    workspace_path: &Path,
) -> GateDecision {
    if let Some(folder) = find_blocked_folder_in_args(args, workspace_path, blocked_folders) {
        return GateDecision::Deny {
            reason: format!(
                "Blocked: {folder} is in your blocked folders (Settings → Tools)."
            ),
        };
    }
    if let Some(protected_msg) = check_protected_app_mutation(tool_name, args, workspace_path) {
        return GateDecision::Deny {
            reason: protected_msg,
        };
    }

    let norm_mode = mode.trim().to_ascii_lowercase();
    if norm_mode == "plan" {
        if matches!(
            tool_name,
            "create_goal" | "update_goal" | "subagent" | "send_message"
        ) {
            return GateDecision::Deny {
                reason: NOT_IN_MODE.to_string(),
            };
        }
        if matches!(tool_name, "web_search" | "web_fetch") || is_read_only_tool(tool_name, args) {
            return GateDecision::Allow;
        }
        return GateDecision::Deny {
            reason: NOT_IN_MODE.to_string(),
        };
    }

    if norm_mode == "bypass" || norm_mode == "auto" {
        return GateDecision::Allow;
    }

    // Default: `manual` mode
    if is_read_only_tool(tool_name, args) {
        return GateDecision::Allow;
    }

    if matches!(tool_name, "web_search" | "web_fetch") {
        let web_without_asking = tools_settings
            .get("webWithoutAsking")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if web_without_asking || web_approved_in_chat {
            return GateDecision::Allow;
        }
        let reason = if tool_name == "web_search" {
            let q = args
                .get("query")
                .and_then(Value::as_str)
                .unwrap_or("the web");
            format!("Search the web for: {}", clip_chars(q, 140))
        } else {
            let u = args
                .get("url")
                .and_then(Value::as_str)
                .unwrap_or("a web page");
            format!("Open web page: {}", clip_chars(u, 140))
        };
        return GateDecision::Ask { reason };
    }

    if matches!(
        tool_name,
        "memory_remember"
            | "memory_forget"
            | "mcp__strata-memory__memory_remember"
            | "mcp__strata-memory__memory_forget"
    ) {
        return GateDecision::Allow;
    }

    let reason = match tool_name {
        "write" => format!(
            "Write file: {}",
            args.get("file_path")
                .or_else(|| args.get("path"))
                .and_then(Value::as_str)
                .unwrap_or("(file)")
        ),
        "edit" => format!(
            "Edit file: {}",
            args.get("file_path")
                .or_else(|| args.get("path"))
                .and_then(Value::as_str)
                .unwrap_or("(file)")
        ),
        "bash" | "pwsh" => format!(
            "Run command: {}",
            clip_chars(
                args.get("command").and_then(Value::as_str).unwrap_or(""),
                160
            )
        ),
        _ => format!("Allow tool '{tool_name}' to run?"),
    };
    GateDecision::Ask { reason }
}

// ---------------------------------------------------------------------------
// JSON Schema Argument Type Coercion (`tool-fix.mjs`)
// ---------------------------------------------------------------------------

pub fn coerce_tool_arguments(raw_args: &Value, tool_schema: Option<&Value>) -> Value {
    let parsed_obj = match raw_args {
        Value::Object(m) => Value::Object(m.clone()),
        Value::String(s) => serde_json::from_str::<Value>(s.trim())
            .ok()
            .filter(|v| v.is_object())
            .unwrap_or_else(|| json!({})),
        _ => json!({}),
    };

    let Some(schema) = tool_schema else {
        return parsed_obj;
    };
    let params = schema
        .get("function")
        .unwrap_or(schema)
        .get("parameters")
        .or_else(|| schema.get("inputSchema"));
    let Some(props) = params
        .and_then(|p| p.get("properties"))
        .and_then(Value::as_object)
    else {
        return parsed_obj;
    };

    let Value::Object(mut map) = parsed_obj else {
        return json!({});
    };

    for (key, prop_schema) in props {
        let Some(val) = map.remove(key) else {
            continue;
        };
        let coerced = coerce_value_to_prop(val, prop_schema);
        map.insert(key.clone(), coerced);
    }
    Value::Object(map)
}

fn schema_allows_type(prop_schema: &Value, target: &str) -> bool {
    match prop_schema.get("type") {
        Some(Value::String(s)) => s == target,
        Some(Value::Array(arr)) => arr.iter().any(|v| v.as_str() == Some(target)),
        _ => false,
    }
}

fn coerce_value_to_prop(val: Value, prop_schema: &Value) -> Value {
    match val {
        Value::String(ref s) => {
            let trimmed = s.trim();
            if schema_allows_type(prop_schema, "string") {
                return val;
            }
            if schema_allows_type(prop_schema, "integer") {
                if let Ok(n) = trimmed.parse::<i64>() {
                    return json!(n);
                }
            }
            if schema_allows_type(prop_schema, "number") {
                if let Ok(f) = trimmed.parse::<f64>() {
                    if f.is_finite() {
                        return json!(f);
                    }
                }
            }
            if schema_allows_type(prop_schema, "boolean") {
                if trimmed.eq_ignore_ascii_case("true") {
                    return Value::Bool(true);
                }
                if trimmed.eq_ignore_ascii_case("false") {
                    return Value::Bool(false);
                }
            }
            if schema_allows_type(prop_schema, "array") {
                if trimmed.starts_with('[') {
                    if let Ok(arr @ Value::Array(_)) = serde_json::from_str::<Value>(trimmed) {
                        return arr;
                    }
                }
                return Value::Array(vec![Value::String(s.clone())]);
            }
            if schema_allows_type(prop_schema, "object") && trimmed.starts_with('{') {
                if let Ok(obj @ Value::Object(_)) = serde_json::from_str::<Value>(trimmed) {
                    return obj;
                }
            }
            val
        }
        other => {
            if !other.is_array() && !other.is_null() && schema_allows_type(prop_schema, "array") {
                return Value::Array(vec![other]);
            }
            if !other.is_string()
                && !other.is_null()
                && schema_allows_type(prop_schema, "string")
                && !schema_allows_type(prop_schema, "integer")
                && !schema_allows_type(prop_schema, "number")
                && !schema_allows_type(prop_schema, "boolean")
            {
                if let Some(n) = other.as_i64() {
                    return Value::String(n.to_string());
                }
                if let Some(b) = other.as_bool() {
                    return Value::String(b.to_string());
                }
            }
            other
        }
    }
}

// ---------------------------------------------------------------------------
// UI Tool Card Presentation (`events.mjs` & `ask.mjs`)
// ---------------------------------------------------------------------------

pub fn tool_scope(name: &str) -> &'static str {
    match name {
        "pwsh" | "bash" | "job_kill" | "job_output" | "job_list" => "shell",
        "write" | "edit" => "write",
        "read" | "glob" | "grep" | "read_image" | "working_directory" | "todo_write"
        | "get_goal" | "list_agents" | "skill" | "present" | "context_recall"
        | "current_time" => "read",
        _ => "connected",
    }
}

fn verbs_for(name: &str) -> ([&'static str; 3], bool) {
    let short_browser = name
        .strip_prefix("mcp__strata-visual-browser__")
        .or_else(|| name.strip_prefix("mcp__browser__"));
    if let Some(b) = short_browser {
        let norm = if b.starts_with("browser_") {
            b.to_string()
        } else {
            format!("browser_{b}")
        };
        return (browser_verbs(&norm), true);
    }
    if name.starts_with("browser_") {
        return (browser_verbs(name), true);
    }
    let short_mem = name.strip_prefix("mcp__strata-memory__").unwrap_or(name);
    match short_mem {
        "write" => (["Writing a file", "Wrote a file", "Couldn't write the file"], true),
        "edit" => (["Changing a file", "Changed a file", "Couldn't change the file"], true),
        "read" => (["Reading a file", "Read a file", "Couldn't read the file"], true),
        "read_image" => (
            [
                "Looking at a picture",
                "Looked at a picture",
                "Couldn't look at the picture",
            ],
            true,
        ),
        "glob" => (
            [
                "Searching for files",
                "Searched for files",
                "Couldn't search for files",
            ],
            true,
        ),
        "grep" => (
            [
                "Searching inside files",
                "Searched inside files",
                "Couldn't search inside files",
            ],
            true,
        ),
        "pwsh" | "bash" => (
            ["Running a command", "Ran a command", "The command failed"],
            true,
        ),
        "web_fetch" => (
            [
                "Opening a web page",
                "Opened a web page",
                "Couldn't open the web page",
            ],
            true,
        ),
        "web_search" => (
            [
                "Searching the web",
                "Searched the web",
                "Couldn't search the web",
            ],
            true,
        ),
        "create_goal" => (
            ["Setting the goal", "Set the goal", "Couldn't set the goal"],
            true,
        ),
        "update_goal" => (
            [
                "Updating the goal",
                "Updated the goal",
                "Couldn't update the goal",
            ],
            true,
        ),
        "get_goal" => (
            [
                "Checking the goal",
                "Checked the goal",
                "Couldn't check the goal",
            ],
            true,
        ),
        "skill" => (
            [
                "Loading your skill",
                "Loaded your skill",
                "Couldn't load the skill",
            ],
            true,
        ),
        "todo_write" => (
            [
                "Updating its to-do list",
                "Updated its to-do list",
                "Couldn't update its to-do list",
            ],
            true,
        ),
        "present" => (
            [
                "Showing you a result",
                "Showed you a result",
                "Couldn't show the result",
            ],
            true,
        ),
        "working_directory" => (
            [
                "Checking the folder",
                "Checked the folder",
                "Couldn't check the folder",
            ],
            true,
        ),
        "current_time" => (
            ["Checking the time", "Checked the time", "Couldn't check the time"],
            true,
        ),
        "context_recall" => (
            [
                "Recalling archived context",
                "Recalled archived context",
                "Couldn't recall archived context",
            ],
            true,
        ),
        "memory_remember" => (
            [
                "Saving to memory",
                "Saved to memory",
                "Couldn't save to memory",
            ],
            true,
        ),
        "memory_recall" => (
            [
                "Recalling memory",
                "Recalled memory",
                "Couldn't recall memory",
            ],
            true,
        ),
        "memory_list" => (
            [
                "Checking saved memory",
                "Checked saved memory",
                "Couldn't check saved memory",
            ],
            true,
        ),
        "memory_forget" => (
            [
                "Removing from memory",
                "Removed from memory",
                "Couldn't remove from memory",
            ],
            true,
        ),
        "workspace_search" => (
            [
                "Searching the codebase",
                "Searched the codebase",
                "Couldn't search the codebase",
            ],
            true,
        ),
        _ if name.starts_with("mcp__strata-instructions__") => (
            [
                "Reading your instructions",
                "Read your instructions",
                "Couldn't read your instructions",
            ],
            true,
        ),
        _ if name.starts_with("mcp__strata-commands__") => (
            ["Running your tool", "Ran your tool", "Your tool failed"],
            true,
        ),
        _ => (["Using a tool", "Used a tool", "The tool failed"], false),
    }
}

fn browser_verbs(name: &str) -> [&'static str; 3] {
    match name {
        "browser_search" => [
            "Searching in the browser",
            "Searched in the browser",
            "Couldn't search in the browser",
        ],
        "browser_open" | "browser_navigate" => [
            "Opening a page in the browser",
            "Opened a page in the browser",
            "Couldn't open the page",
        ],
        "browser_click" => [
            "Clicking on the page",
            "Clicked on the page",
            "Couldn't click on the page",
        ],
        "browser_hover" => [
            "Pointing at the page",
            "Pointed at the page",
            "Couldn't point at the page",
        ],
        "browser_type" | "browser_fill_form" => [
            "Typing on the page",
            "Typed on the page",
            "Couldn't type on the page",
        ],
        "browser_press" | "browser_press_key" => [
            "Pressing a key on the page",
            "Pressed a key on the page",
            "Couldn't press the key",
        ],
        "browser_scroll" => [
            "Scrolling the page",
            "Scrolled the page",
            "Couldn't scroll the page",
        ],
        "browser_set_viewport" => [
            "Resizing browser viewport",
            "Resized browser viewport",
            "Couldn't resize viewport",
        ],
        "browser_inspect_design" => [
            "Inspecting page design",
            "Inspected page design",
            "Couldn't inspect page design",
        ],
        "browser_update_html" => [
            "Updating live HTML preview",
            "Updated live HTML preview",
            "Couldn't update HTML preview",
        ],
        "browser_snapshot" | "browser_take_screenshot" => [
            "Looking at the page",
            "Looked at the page",
            "Couldn't look at the page",
        ],
        _ => ["Using the browser", "Used the browser", "The browser step failed"],
    }
}

pub fn tool_verb(name: &str, state: &str) -> &'static str {
    let (v, _) = verbs_for(name);
    match state {
        "error" | "denied" => v[2],
        "done" => v[1],
        _ => v[0],
    }
}

pub fn present_tool_card(
    call_id: &str,
    name: &str,
    args: &Value,
    reason: Option<&str>,
    state: &str,
) -> Value {
    let scope = tool_scope(name);
    let (_, known) = verbs_for(name);
    let preview = match scope {
        "shell" => args
            .get("command")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        "write" => args
            .get("file_path")
            .or_else(|| args.get("path"))
            .or_else(|| args.get("filePath"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        _ => {
            if let Some(rest) = name
                .strip_prefix("mcp__strata-instructions__")
                .or_else(|| name.strip_prefix("mcp__strata-commands__"))
            {
                rest.replace('_', " ")
            } else {
                args.get("file_path")
                    .or_else(|| args.get("path"))
                    .or_else(|| args.get("pattern"))
                    .or_else(|| args.get("url"))
                    .or_else(|| args.get("query"))
                    .or_else(|| args.get("text"))
                    .or_else(|| args.get("title"))
                    .and_then(Value::as_str)
                    .map(ToString::to_string)
                    .unwrap_or_else(|| {
                        if name == "context_recall" {
                            if let Some(cid) = args.get("chunk_id") {
                                return format!("#c{}", cid);
                            }
                        }
                        if args.as_object().map(|m| !m.is_empty()).unwrap_or(false) {
                            args.to_string()
                        } else {
                            String::new()
                        }
                    })
            }
        }
    };

    let default_effect = match scope {
        "shell" => args
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("Runs a command in the workspace."),
        "write" => "Changes a file in the workspace.",
        "read" => "Reads from the workspace.",
        _ => "Uses a connected tool.",
    };
    let effect = reason.unwrap_or(default_effect);
    let target = if known { &preview } else { name };
    let ask_title = match name {
        "write" => "Allow writing this file?",
        "edit" => "Allow editing this file?",
        "bash" | "pwsh" => "Allow running this command?",
        "web_search" => "Allow searching the web?",
        "web_fetch" => "Allow opening this web page?",
        _ => "Allow this tool to run?",
    };

    json!({
        "id": call_id,
        "name": name,
        "args": args,
        "preview": clip_chars(&preview, 600),
        "effect": clip_chars(effect, 400),
        "scope": scope,
        "verb": tool_verb(name, state),
        "target": clip_chars(target, 300),
        "state": state,
        "ask": {
            "title": ask_title,
            "summary": clip_chars(effect, 240),
            "detail": clip_chars(&preview, 400),
        }
    })
}

pub fn with_plain_error(raw: &str) -> String {
    let lower = raw.to_ascii_lowercase();
    let plain = if lower.contains("non-public ip")
        || lower.contains("web fetch failed")
        || lower.contains("connection refused")
        || lower.contains("dns")
    {
        Some("That web page could not be opened. Check the address and your internet connection.")
    } else if lower.contains("permission denied") || lower.contains("access denied") {
        Some("The computer did not allow this.")
    } else if lower.contains("timed out") || lower.contains("timeout") {
        Some("This took too long and was stopped.")
    } else if lower.contains("picture reading is off") || lower.contains("does not declare image input") {
        Some("Picture reading is off for this model. Open Models and turn on Read pictures for it, or choose a model that reads pictures.")
    } else {
        None
    };

    let clean_raw = raw.strip_prefix("Error: ").unwrap_or(raw);
    if let Some(p) = plain {
        if clean_raw.starts_with(p) {
            return clean_raw.to_string();
        }
        format!("{p}\n\nDetails: {clean_raw}")
    } else {
        clean_raw.to_string()
    }
}

// ---------------------------------------------------------------------------
// Deliverable Tracker & Shared Folder Claims (`deliverables.mjs`)
// ---------------------------------------------------------------------------

#[derive(Default)]
pub struct FolderClaims {
    inner: Mutex<FolderClaimsInner>,
}

#[derive(Default)]
struct FolderClaimsInner {
    active: HashMap<String, HashSet<String>>,
    overlap: HashSet<String>,
    claims: HashMap<String, HashMap<String, String>>,
}

impl FolderClaims {
    pub fn new() -> Self {
        Self::default()
    }

    fn folder_key(root: &Path) -> String {
        normalize_slash_lower(&root.to_string_lossy())
    }

    pub fn begin(&self, root: &Path, owner: &str) {
        let k = Self::folder_key(root);
        let mut g = self.inner.lock();
        let others: Vec<String> = g
            .active
            .get(&k)
            .map(|s| s.iter().filter(|o| o.as_str() != owner).cloned().collect())
            .unwrap_or_default();
        if !others.is_empty() {
            for o in others {
                g.overlap.insert(format!("{k}|{o}"));
            }
            g.overlap.insert(format!("{k}|{owner}"));
        }
        g.active.entry(k).or_default().insert(owner.to_string());
    }

    pub fn end(&self, root: &Path, owner: &str) {
        let k = Self::folder_key(root);
        let mut g = self.inner.lock();
        g.overlap.remove(&format!("{k}|{owner}"));
        let mut empty = false;
        if let Some(set) = g.active.get_mut(&k) {
            set.remove(owner);
            empty = set.is_empty();
        }
        if empty {
            g.active.remove(&k);
            g.claims.remove(&k);
        }
    }

    pub fn claim(&self, root: &Path, rel: &str, owner: &str) {
        let k = Self::folder_key(root);
        let mut g = self.inner.lock();
        if g.active.contains_key(&k) {
            g.claims
                .entry(k)
                .or_default()
                .insert(rel.to_string(), owner.to_string());
        }
    }

    pub fn owner_of(&self, root: &Path, rel: &str) -> Option<String> {
        let k = Self::folder_key(root);
        self.inner.lock().claims.get(&k)?.get(rel).cloned()
    }

    pub fn overlapped(&self, root: &Path, owner: &str) -> bool {
        let k = Self::folder_key(root);
        self.inner.lock().overlap.contains(&format!("{k}|{owner}"))
    }
}

fn deliverable_file_type(rel_path: &str) -> &'static str {
    let ext = Path::new(rel_path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "html" | "htm" => "html",
        "md" | "markdown" => "markdown",
        "pdf" => "pdf",
        "csv" | "tsv" => "csv",
        "png" | "jpg" | "jpeg" | "gif" | "webp" | "svg" | "bmp" | "ico" => "image",
        "js" | "mjs" | "cjs" | "ts" | "tsx" | "jsx" | "py" | "rs" | "go" | "java" | "c" | "h"
        | "cpp" | "cs" | "sh" | "ps1" | "bat" | "css" | "json" | "yaml" | "yml" | "toml"
        | "xml" | "sql" | "rb" | "php" | "swift" | "kt" => "code",
        "txt" | "log" | "ini" | "cfg" => "text",
        _ => "other",
    }
}

fn is_textual_deliverable(kind: &str) -> bool {
    matches!(kind, "html" | "markdown" | "csv" | "code" | "text")
}

fn should_skip_deliverable_dir(name: &str) -> bool {
    name.starts_with('.')
        || name.starts_with('$')
        || matches!(name, "node_modules" | "__pycache__" | "target")
}

fn split_normalized_lines(text: &str) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    let norm = text.replace("\r\n", "\n");
    let trimmed = norm.strip_suffix('\n').unwrap_or(&norm);
    trimmed.split('\n').map(ToString::to_string).collect()
}

fn compute_line_delta(before: &[String], after: &[String]) -> (usize, usize) {
    let mut bag: HashMap<&str, usize> = HashMap::new();
    for line in before {
        *bag.entry(line.as_str()).or_insert(0) += 1;
    }
    let mut added = 0usize;
    for line in after {
        if let Some(cnt) = bag.get_mut(line.as_str()) {
            if *cnt > 0 {
                *cnt -= 1;
                continue;
            }
        }
        added += 1;
    }
    let removed: usize = bag.values().sum();
    (added, removed)
}

#[derive(Clone)]
struct FileSnap {
    size: u64,
    mtime_ms: u64,
    lines: Option<Vec<String>>,
}

pub struct DeliverableTracker<'a> {
    root: Option<PathBuf>,
    claims: Option<&'a FolderClaims>,
    owner: String,
    started_at_ms: u64,
    before: HashMap<String, FileSnap>,
    sent: HashMap<String, String>,
    total_text_bytes: usize,
    snapshot_truncated: bool,
}

impl<'a> DeliverableTracker<'a> {
    pub fn new(
        workspace_path: &Path,
        claims: Option<&'a FolderClaims>,
        owner: &str,
    ) -> Self {
        let root = if workspace_path.is_dir() {
            Some(
                strata_core::paths::canonicalize_plain(workspace_path)
                    .unwrap_or_else(|_| workspace_path.to_path_buf()),
            )
        } else {
            None
        };
        Self {
            root,
            claims,
            owner: owner.to_string(),
            started_at_ms: now_ms(),
            before: HashMap::new(),
            sent: HashMap::new(),
            total_text_bytes: 0,
            snapshot_truncated: false,
        }
    }

    fn file_mtime_ms(meta: &fs::Metadata) -> u64 {
        meta.modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }

    fn read_textual_lines(&mut self, full: &Path, size: u64, kind: &str) -> Option<Vec<String>> {
        if !is_textual_deliverable(kind)
            || size > 200_000
            || self.total_text_bytes > 24_000_000
        {
            return None;
        }
        let bytes = fs::read(full).ok()?;
        if bytes[..bytes.len().min(2048)].contains(&0) {
            return None;
        }
        let text = String::from_utf8(bytes).ok()?;
        self.total_text_bytes += text.len();
        Some(split_normalized_lines(&text))
    }

    pub fn snapshot(&mut self) {
        self.before.clear();
        self.total_text_bytes = 0;
        self.started_at_ms = now_ms();
        self.snapshot_truncated = false;
        let Some(root) = self.root.clone() else {
            return;
        };
        let deadline = Instant::now() + Duration::from_millis(1_500);
        let mut count = 0usize;
        let mut truncated = false;
        let mut files = Vec::new();
        Self::walk_dir(&root, &mut files, &mut count, deadline, &mut truncated);
        self.snapshot_truncated = truncated;
        for full in files {
            let Ok(meta) = fs::metadata(&full) else {
                continue;
            };
            let Ok(rel_p) = full.strip_prefix(&root) else {
                continue;
            };
            let rel = rel_p.to_string_lossy().replace('\\', "/");
            let kind = deliverable_file_type(&rel);
            let lines = self.read_textual_lines(&full, meta.len(), kind);
            self.before.insert(
                rel,
                FileSnap {
                    size: meta.len(),
                    mtime_ms: Self::file_mtime_ms(&meta),
                    lines,
                },
            );
        }
    }

    fn walk_dir(
        dir: &Path,
        out: &mut Vec<PathBuf>,
        count: &mut usize,
        deadline: Instant,
        truncated: &mut bool,
    ) {
        let Ok(rd) = fs::read_dir(dir) else {
            return;
        };
        for entry in rd.flatten() {
            if *count >= 4_000 || Instant::now() > deadline {
                *truncated = true;
                return;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            let full = entry.path();
            if ft.is_dir() {
                if !should_skip_deliverable_dir(&name) {
                    Self::walk_dir(&full, out, count, deadline, truncated);
                }
            } else if ft.is_file() {
                *count += 1;
                out.push(full);
            }
        }
    }

    /// Check a specific touched file path and return a `{ "type": "deliverable", ... }` frame when created/changed.
    pub fn check(&mut self, target_path: &Path, explicit: bool) -> Option<Value> {
        let root = self.root.clone()?;
        let full = strata_core::paths::canonicalize_plain(target_path).unwrap_or_else(|_| {
            if target_path.is_absolute() {
                target_path.to_path_buf()
            } else {
                root.join(target_path)
            }
        });
        let rel_p = full.strip_prefix(&root).ok()?;
        let rel = rel_p.to_string_lossy().replace('\\', "/");
        if rel.is_empty()
            || rel.split('/').any(should_skip_deliverable_dir)
        {
            return None;
        }
        let meta = fs::metadata(&full).ok()?;
        if !meta.is_file() {
            return None;
        }
        if explicit {
            if let Some(claims) = self.claims {
                claims.claim(&root, &rel, &self.owner);
            }
        }
        let mtime_ms = Self::file_mtime_ms(&meta);
        let size = meta.len();
        let old = self.before.get(&rel).cloned();
        if let Some(ref prev) = old {
            if prev.size == size && prev.mtime_ms == mtime_ms && !explicit {
                return None;
            }
        }
        let kind = deliverable_file_type(&rel);
        let lines = self.read_textual_lines(&full, size, kind);
        if let Some(ref prev) = old {
            if prev.size == size && prev.lines.is_some() && prev.lines == lines {
                return None;
            }
        }
        let (added, removed) = match (&old, &lines) {
            (Some(prev), Some(now_lines)) => {
                if let Some(ref prev_lines) = prev.lines {
                    let (a, r) = compute_line_delta(prev_lines, now_lines);
                    (Some(a), Some(r))
                } else {
                    (None, None)
                }
            }
            (None, Some(now_lines)) => {
                let (a, r) = compute_line_delta(&[], now_lines);
                (Some(a), Some(r))
            }
            _ => (None, None),
        };
        let sig = format!("{size}:{mtime_ms}:{}", added.unwrap_or(0));
        if self.sent.get(&rel).map(String::as_str) == Some(sig.as_str()) {
            return None;
        }
        self.sent.insert(rel.clone(), sig);
        let line_count = lines.as_ref().map(|l| l.len());
        self.before.insert(
            rel.clone(),
            FileSnap {
                size,
                mtime_ms,
                lines,
            },
        );
        let basename = Path::new(&rel)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&rel);

        Some(json!({
            "type": "deliverable",
            "path": rel,
            "abs": full.to_string_lossy(),
            "name": basename,
            "kind": kind,
            "status": if old.is_some() { "changed" } else { "created" },
            "size": size,
            "lines": line_count,
            "added": added,
            "removed": removed,
        }))
    }

    /// Sweep workspace at end of turn for files created/modified by shell scripts or commands.
    pub fn sweep(&mut self) -> Vec<Value> {
        let Some(root) = self.root.clone() else {
            return Vec::new();
        };
        let since = self.started_at_ms.saturating_sub(2_000);
        let deadline = Instant::now() + Duration::from_millis(1_500);
        let mut count = 0usize;
        let mut truncated = false;
        let mut files = Vec::new();
        Self::walk_dir(&root, &mut files, &mut count, deadline, &mut truncated);
        let mut out = Vec::new();
        for full in files {
            let Ok(meta) = fs::metadata(&full) else {
                continue;
            };
            if Self::file_mtime_ms(&meta) < since {
                continue;
            }
            let Ok(rel_p) = full.strip_prefix(&root) else {
                continue;
            };
            let rel = rel_p.to_string_lossy().replace('\\', "/");
            if let Some(claims) = self.claims {
                if let Some(by) = claims.owner_of(&root, &rel) {
                    if by != self.owner {
                        continue;
                    }
                } else if claims.overlapped(&root, &self.owner) {
                    continue;
                }
            }
            if let Some(frame) = self.check(&full, false) {
                out.push(frame);
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// `ask_user` / `ask_user_question` Parsing & Validation (`user-questions.mjs`)
// ---------------------------------------------------------------------------

pub fn parse_user_questions(args: &Value) -> Vec<Value> {
    let mut raw_list: Vec<Value> = Vec::new();
    if let Some(arr) = args.get("questions").and_then(Value::as_array) {
        raw_list.extend(arr.iter().take(6).cloned());
    } else if let Some(q_str) = args.get("question").and_then(Value::as_str) {
        // Support flat `{ question, options?, header?, multiSelect? }` shorthand as well
        let opts: Vec<Value> = args
            .get("options")
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .map(|o| {
                        if let Some(s) = o.as_str() {
                            json!({ "label": s })
                        } else {
                            o.clone()
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();
        raw_list.push(json!({
            "id": args.get("id").and_then(Value::as_str).unwrap_or("q1"),
            "question": q_str,
            "detail": args.get("detail"),
            "header": args.get("header"),
            "options": opts,
            "multiSelect": args.get("multiSelect").or_else(|| args.get("is_multi_select")).unwrap_or(&Value::Bool(false)),
        }));
    }

    let mut out = Vec::new();
    let mut seen_ids = HashSet::new();
    for (idx, q) in raw_list.into_iter().enumerate() {
        let base_id = q
            .get("id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| clip_chars(s, 120))
            .unwrap_or_else(|| format!("q{}", idx + 1));
        let Some(question) = q
            .get("question")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| clip_chars(s, 800))
        else {
            continue;
        };
        let mut id = base_id.clone();
        let mut n = 2usize;
        while !seen_ids.insert(id.clone()) {
            id = format!("{}-{n}", clip_chars(&base_id, 110));
            n += 1;
        }
        let mut seen_labels = HashSet::new();
        let mut options = Vec::new();
        if let Some(opt_arr) = q.get("options").and_then(Value::as_array) {
            for o in opt_arr.iter().take(12) {
                let (label_opt, desc_opt) = if let Some(s) = o.as_str() {
                    (Some(s.trim()), None)
                } else {
                    (
                        o.get("label").and_then(Value::as_str).map(str::trim),
                        o.get("description")
                            .and_then(Value::as_str)
                            .map(str::trim)
                            .filter(|s| !s.is_empty()),
                    )
                };
                let Some(lbl) = label_opt.filter(|s| !s.is_empty()) else {
                    continue;
                };
                let lbl_clipped = clip_chars(lbl, 200);
                if !seen_labels.insert(lbl_clipped.clone()) {
                    continue;
                }
                let mut opt_obj = Map::new();
                opt_obj.insert("label".to_string(), Value::String(lbl_clipped));
                if let Some(d) = desc_opt {
                    opt_obj.insert(
                        "description".to_string(),
                        Value::String(clip_chars(d, 400)),
                    );
                }
                options.push(Value::Object(opt_obj));
            }
        }
        let multi = match q.get("multiSelect") {
            Some(Value::Bool(b)) => *b,
            Some(Value::Number(n)) => n.as_i64() == Some(1),
            Some(Value::String(s)) => s.trim().eq_ignore_ascii_case("true"),
            _ => false,
        };
        let mut obj = Map::new();
        obj.insert("id".to_string(), Value::String(id));
        obj.insert("question".to_string(), Value::String(question));
        if let Some(detail) = q
            .get("detail")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            obj.insert("detail".to_string(), Value::String(clip_chars(detail, 800)));
        }
        if let Some(header) = q
            .get("header")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            obj.insert("header".to_string(), Value::String(clip_chars(header, 80)));
        }
        obj.insert("options".to_string(), Value::Array(options));
        obj.insert("multiSelect".to_string(), Value::Bool(multi));
        out.push(Value::Object(obj));
    }
    out
}

pub fn format_user_question_answers(
    questions: &[Value],
    given_answers: &Value,
    skip: bool,
) -> Result<String> {
    if skip {
        return Ok("The user skipped the questions. Proceed using reasonable defaults.".to_string());
    }
    let arr = given_answers
        .as_array()
        .or_else(|| given_answers.get("answers").and_then(Value::as_array));
    let mut by_id: HashMap<String, &Value> = HashMap::new();
    if let Some(list) = arr {
        for item in list {
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                by_id.insert(id.to_string(), item);
            }
        }
    }

    // If caller passed a simple map `{ q1: "Answer" }` or string, handle gracefully too
    if by_id.is_empty() {
        if let Some(s) = given_answers.as_str() {
            if !s.trim().is_empty() {
                return Ok(format!("User answer: {}", s.trim()));
            }
        }
    }

    let mut lines = Vec::new();
    for q in questions {
        let qid = q.get("id").and_then(Value::as_str).unwrap_or("");
        let qtext = q.get("question").and_then(Value::as_str).unwrap_or(qid);
        let multi = q
            .get("multiSelect")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let allowed_labels: HashSet<String> = q
            .get("options")
            .and_then(Value::as_array)
            .map(|opts| {
                opts.iter()
                    .filter_map(|o| o.get("label").and_then(Value::as_str).map(ToString::to_string))
                    .collect()
            })
            .unwrap_or_default();

        let ans_opt = by_id
            .get(qid)
            .copied()
            .or_else(|| given_answers.get(qid));

        let mut selected: Vec<String> = Vec::new();
        let mut custom = String::new();

        if let Some(ans) = ans_opt {
            if let Some(s) = ans.as_str() {
                if allowed_labels.contains(s) {
                    selected.push(s.to_string());
                } else {
                    custom = clip_chars(s.trim(), 2_000);
                }
            } else {
                if let Some(sel_arr) = ans.get("selected").and_then(Value::as_array) {
                    for v in sel_arr {
                        if let Some(s) = v.as_str() {
                            if allowed_labels.is_empty() || allowed_labels.contains(s) {
                                if !selected.contains(&s.to_string()) {
                                    selected.push(s.to_string());
                                }
                            }
                        }
                    }
                }
                if let Some(c) = ans.get("custom").and_then(Value::as_str) {
                    custom = clip_chars(c.trim(), 2_000);
                }
            }
        }

        if selected.is_empty() && custom.is_empty() {
            bail!("question-incomplete: Answer every question, or skip them.");
        }
        if !multi && selected.len() > 1 {
            bail!("question-invalid: Choose one answer for each question.");
        }
        let mut parts = selected;
        if !custom.is_empty() {
            parts.push(custom);
        }
        lines.push(format!("- {qtext}: {}", parts.join(", ")));
    }
    Ok(format!("User answers:\n{}", lines.join("\n")))
}

// ---------------------------------------------------------------------------
// Workspace Path & Attachment Resolution + File/Search/Shell Tool Executors
// ---------------------------------------------------------------------------

pub fn resolve_workspace_path(workspace_path: &Path, raw: &str) -> PathBuf {
    let trimmed = raw.trim().trim_start_matches('@');
    if trimmed.is_empty() || trimmed == "." {
        return workspace_path.to_path_buf();
    }
    if let Some(rest) = trimmed.strip_prefix("~/") {
        return strata_core::paths::home_dir().join(rest);
    }
    let p = Path::new(trimmed);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        workspace_path.join(p)
    }
}

pub fn resolve_readable_path(
    workspace_path: &Path,
    raw: &str,
    attached_files: &[String],
) -> PathBuf {
    let had_at_prefix = raw.trim().starts_with('@');
    let clean = raw.trim().trim_start_matches('@');
    let direct = resolve_workspace_path(workspace_path, clean);
    if direct.exists() {
        return direct;
    }

    // Check `<workspace>/.strata/attachments/<clean>` or basename match
    let attach_dir = workspace_path.join(".strata").join("attachments");
    let candidate_rel = attach_dir.join(clean);
    if candidate_rel.exists() {
        return candidate_rel;
    }
    if let Some(base) = Path::new(clean).file_name() {
        let candidate_base = attach_dir.join(base);
        if candidate_base.exists() {
            return candidate_base;
        }
    }

    // Check `req.attached_files` by exact match, suffix, or basename
    for att in attached_files {
        let att_trimmed = att.trim().trim_start_matches('@');
        let att_path = resolve_workspace_path(workspace_path, att_trimmed);
        if !att_path.exists() {
            continue;
        }
        if att_trimmed == clean || (had_at_prefix && att_trimmed.ends_with(clean)) {
            return att_path;
        }
        if let (Some(a_name), Some(c_name)) = (att_path.file_name(), Path::new(clean).file_name()) {
            if a_name == c_name {
                return att_path;
            }
        }
    }
    direct
}

#[derive(Debug, Clone, Default)]
pub struct ToolExecResult {
    pub text: String,
    pub deliverable_path: Option<PathBuf>,
    pub vision_image_url: Option<String>,
    pub browser_frame_url: Option<String>,
}

/// Execute `read` via `documents::read_document` (supports `@path` & `.strata/attachments`).
pub fn exec_read_tool(
    workspace_path: &Path,
    attached_files: &[String],
    args: &Value,
) -> Result<ToolExecResult> {
    let raw_path = args
        .get("file_path")
        .or_else(|| args.get("path"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if raw_path.is_empty() {
        bail!("Missing required parameter `file_path`.");
    }
    let offset = args
        .get("offset")
        .and_then(Value::as_u64)
        .map(|n| n as usize);
    let limit = args
        .get("limit")
        .and_then(Value::as_u64)
        .map(|n| n as usize);

    let target = resolve_readable_path(workspace_path, raw_path, attached_files);
    let doc = read_document(&target, offset, limit)?;
    Ok(ToolExecResult {
        text: doc.text,
        ..Default::default()
    })
}

/// Execute `write` (creates parent dirs, writes UTF-8 content, flags path for `DeliverableTracker`).
pub fn exec_write_tool(workspace_path: &Path, args: &Value) -> Result<ToolExecResult> {
    let raw_path = args
        .get("file_path")
        .or_else(|| args.get("path"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if raw_path.is_empty() {
        bail!("Missing required parameter `file_path`.");
    }
    let Some(content) = args.get("content").and_then(Value::as_str) else {
        bail!("Missing required string parameter `content`.");
    };

    let target = resolve_workspace_path(workspace_path, raw_path);
    let existed = target.exists();
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create parent directory '{}'", parent.display()))?;
    }
    fs::write(&target, content.as_bytes())
        .with_context(|| format!("Failed to write file '{}'", target.display()))?;
    let lines = content.lines().count();
    let action = if existed { "Updated" } else { "Created" };
    Ok(ToolExecResult {
        text: format!(
            "{action} {} ({} bytes, {} lines).",
            target.display(),
            content.len(),
            lines
        ),
        deliverable_path: Some(target),
        ..Default::default()
    })
}

/// Execute `edit` (`old_string` -> `new_string` with exact match, CRLF normalization, and unique line-trimmed fallback).
pub fn exec_edit_tool(workspace_path: &Path, args: &Value) -> Result<ToolExecResult> {
    let raw_path = args
        .get("file_path")
        .or_else(|| args.get("path"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if raw_path.is_empty() {
        bail!("Missing required parameter `file_path`.");
    }
    let Some(old_string) = args
        .get("old_string")
        .or_else(|| args.get("oldText"))
        .and_then(Value::as_str)
    else {
        bail!("Missing required parameter `old_string`.");
    };
    let Some(new_string) = args
        .get("new_string")
        .or_else(|| args.get("newText"))
        .and_then(Value::as_str)
    else {
        bail!("Missing required parameter `new_string`.");
    };
    let replace_all = args
        .get("replace_all")
        .or_else(|| args.get("replaceAll"))
        .and_then(Value::as_bool)
        .unwrap_or(false);

    if old_string.is_empty() {
        bail!("`old_string` cannot be empty. Use `write` to create or overwrite a whole file.");
    }
    if old_string == new_string {
        bail!("`old_string` and `new_string` are identical; no changes needed.");
    }

    let target = resolve_workspace_path(workspace_path, raw_path);
    let existing = fs::read_to_string(&target)
        .with_context(|| format!("Cannot read '{}' for editing", target.display()))?;
    let uses_crlf = existing.contains("\r\n");

    let (updated, replacements) = apply_flexible_replacement(&existing, old_string, new_string, replace_all, uses_crlf)?;
    fs::write(&target, updated.as_bytes())
        .with_context(|| format!("Failed to write edited file '{}'", target.display()))?;

    Ok(ToolExecResult {
        text: format!(
            "Edited {} ({} replacement{} applied).",
            target.display(),
            replacements,
            if replacements == 1 { "" } else { "s" }
        ),
        deliverable_path: Some(target),
        ..Default::default()
    })
}

fn apply_flexible_replacement(
    source: &str,
    old_str: &str,
    new_str: &str,
    replace_all: bool,
    preserve_crlf: bool,
) -> Result<(String, usize)> {
    // 1. Exact literal match
    let exact_matches: Vec<_> = source.match_indices(old_str).collect();
    if !exact_matches.is_empty() {
        if !replace_all && exact_matches.len() > 1 {
            bail!(
                "`old_string` matched {} locations in the file. Include more surrounding lines for a unique match, or set `replace_all: true`.",
                exact_matches.len()
            );
        }
        return if replace_all {
            Ok((source.replace(old_str, new_str), exact_matches.len()))
        } else {
            Ok((source.replacen(old_str, new_str, 1), 1))
        };
    }

    // 2. CRLF <-> LF normalized exact match
    let norm_src = source.replace("\r\n", "\n");
    let norm_old = old_str.replace("\r\n", "\n");
    let norm_new = new_str.replace("\r\n", "\n");
    let norm_matches: Vec<_> = norm_src.match_indices(&norm_old).collect();
    if !norm_matches.is_empty() {
        if !replace_all && norm_matches.len() > 1 {
            bail!(
                "`old_string` matched {} locations in the file. Include more surrounding context or set `replace_all: true`.",
                norm_matches.len()
            );
        }
        let mut out = if replace_all {
            norm_src.replace(&norm_old, &norm_new)
        } else {
            norm_src.replacen(&norm_old, &norm_new, 1)
        };
        if preserve_crlf {
            out = out.replace('\n', "\r\n");
        }
        let count = if replace_all { norm_matches.len() } else { 1 };
        return Ok((out, count));
    }

    // 3. Line-trimmed match fallback (handles indentation/trailing-space drift cleanly when unique)
    let src_lines: Vec<&str> = norm_src.split('\n').collect();
    let old_lines: Vec<&str> = norm_old
        .strip_suffix('\n')
        .unwrap_or(&norm_old)
        .split('\n')
        .collect();
    if !old_lines.is_empty() && old_lines.len() <= src_lines.len() {
        let mut matching_spans: Vec<usize> = Vec::new();
        let window = old_lines.len();
        for start in 0..=(src_lines.len() - window) {
            let all_eq = (0..window).all(|i| src_lines[start + i].trim() == old_lines[i].trim());
            if all_eq {
                matching_spans.push(start);
            }
        }
        if matching_spans.len() == 1 || (replace_all && !matching_spans.is_empty()) {
            let new_lines: Vec<&str> = norm_new
                .strip_suffix('\n')
                .unwrap_or(&norm_new)
                .split('\n')
                .collect();
            let mut rebuilt: Vec<&str> = Vec::with_capacity(src_lines.len());
            let mut idx = 0usize;
            let mut span_iter = matching_spans.iter().copied().peekable();
            let mut applied = 0usize;
            while idx < src_lines.len() {
                if span_iter.peek() == Some(&idx) {
                    span_iter.next();
                    rebuilt.extend_from_slice(&new_lines);
                    idx += window;
                    applied += 1;
                } else {
                    rebuilt.push(src_lines[idx]);
                    idx += 1;
                }
            }
            let mut out = rebuilt.join("\n");
            if preserve_crlf {
                out = out.replace('\n', "\r\n");
            }
            return Ok((out, applied));
        } else if matching_spans.len() > 1 {
            bail!(
                "`old_string` matched {} locations by trimmed lines. Provide more context lines or set `replace_all: true`.",
                matching_spans.len()
            );
        }
    }

    bail!("`old_string` was not found in the file. Read the file again to inspect exact current lines before editing.")
}

/// Execute `glob` (`globset` + `ignore::WalkBuilder`, sorted by modification time descending).
pub fn exec_glob_tool(
    workspace_path: &Path,
    args: &Value,
    blocked_folders: &[String],
) -> Result<ToolExecResult> {
    let pattern = args
        .get("pattern")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if pattern.is_empty() {
        bail!("Missing required parameter `pattern`.");
    }
    let search_root = args
        .get("path")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|p| resolve_workspace_path(workspace_path, p))
        .unwrap_or_else(|| workspace_path.to_path_buf());

    if !search_root.exists() {
        bail!("Search directory '{}' does not exist.", search_root.display());
    }

    let matchers = build_glob_matchers(pattern)?;
    let mut hits: Vec<(u64, String)> = Vec::new();

    let walker = WalkBuilder::new(&search_root)
        .hidden(false)
        .git_ignore(true)
        .git_global(false)
        .git_exclude(true)
        .max_depth(Some(25))
        .build();

    for entry in walker.flatten() {
        let path = entry.path();
        if path == search_root {
            continue;
        }
        let Ok(ft) = entry.file_type().ok_or(()) else {
            continue;
        };
        if !ft.is_file() {
            continue;
        }
        let Ok(rel) = path.strip_prefix(&search_root) else {
            continue;
        };
        let rel_slash = rel.to_string_lossy().replace('\\', "/");
        if rel_slash.starts_with(".git/") || rel_slash.contains("/.git/") {
            continue;
        }
        if !blocked_folders.is_empty()
            && find_blocked_folder_in_args(&json!({ "path": path.to_string_lossy() }), workspace_path, blocked_folders).is_some()
        {
            continue;
        }
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("");
        let matched = matchers
            .iter()
            .any(|m| m.is_match(&rel_slash) || (!pattern.contains('/') && m.is_match(file_name)));
        if matched {
            let mtime = entry
                .metadata()
                .ok()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);
            let display_rel = path
                .strip_prefix(workspace_path)
                .map(|p| p.to_string_lossy().replace('\\', "/"))
                .unwrap_or(rel_slash);
            hits.push((mtime, display_rel));
            if hits.len() >= 2_000 {
                break;
            }
        }
    }

    hits.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let max_show = 250usize;
    let total = hits.len();
    if total == 0 {
        return Ok(ToolExecResult {
            text: format!("No files matched pattern `{pattern}`."),
            ..Default::default()
        });
    }
    let lines: Vec<String> = hits.into_iter().take(max_show).map(|(_, p)| p).collect();
    let mut text = lines.join("\n");
    if total > max_show {
        text.push_str(&format!(
            "\n\n(Showing {max_show} of {total} matching files. Narrow your glob pattern to see specific subdirectories.)"
        ));
    }
    Ok(ToolExecResult {
        text,
        ..Default::default()
    })
}

fn build_glob_matchers(pattern: &str) -> Result<Vec<GlobMatcher>> {
    let norm = pattern.replace('\\', "/");
    let mut matchers = Vec::new();
    let primary = GlobBuilder::new(&norm)
        .literal_separator(false)
        .build()
        .with_context(|| format!("Invalid glob pattern '{pattern}'"))?
        .compile_matcher();
    matchers.push(primary);
    // In JS/minimatch `**/*.rs` also matches root-level `lib.rs`
    if let Some(stripped) = norm.strip_prefix("**/") {
        if let Ok(g) = GlobBuilder::new(stripped).literal_separator(false).build() {
            matchers.push(g.compile_matcher());
        }
    }
    Ok(matchers)
}

/// Execute `grep` (`regex::RegexBuilder` + `ignore::WalkBuilder`, optional glob filter & context lines).
pub fn exec_grep_tool(
    workspace_path: &Path,
    args: &Value,
    blocked_folders: &[String],
) -> Result<ToolExecResult> {
    let pattern = args
        .get("pattern")
        .or_else(|| args.get("query"))
        .and_then(Value::as_str)
        .unwrap_or("");
    if pattern.is_empty() {
        bail!("Missing required parameter `pattern`.");
    }
    let case_insensitive = args
        .get("case_insensitive")
        .or_else(|| args.get("-i"))
        .or_else(|| args.get("ignoreCase"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let context_lines = args
        .get("context")
        .or_else(|| args.get("-C"))
        .and_then(Value::as_u64)
        .unwrap_or(0)
        .min(10) as usize;
    let max_matches = args
        .get("limit")
        .or_else(|| args.get("head_limit"))
        .and_then(Value::as_u64)
        .unwrap_or(120)
        .clamp(1, 500) as usize;
    let files_only = args
        .get("output_mode")
        .and_then(Value::as_str)
        .map(|m| m == "files_with_matches")
        .unwrap_or(false);

    let regex = RegexBuilder::new(pattern)
        .case_insensitive(case_insensitive)
        .build()
        .or_else(|_| {
            RegexBuilder::new(&regex::escape(pattern))
                .case_insensitive(case_insensitive)
                .build()
        })
        .with_context(|| format!("Invalid regular expression '{pattern}'"))?;

    let glob_filter = args
        .get("glob")
        .or_else(|| args.get("include"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(build_glob_matchers)
        .transpose()?;

    let target_path = args
        .get("path")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|p| resolve_workspace_path(workspace_path, p))
        .unwrap_or_else(|| workspace_path.to_path_buf());

    if !target_path.exists() {
        bail!("Search path '{}' does not exist.", target_path.display());
    }

    let mut candidate_files = Vec::new();
    if target_path.is_file() {
        candidate_files.push(target_path.clone());
    } else {
        let walker = WalkBuilder::new(&target_path)
            .hidden(false)
            .git_ignore(true)
            .git_global(false)
            .git_exclude(true)
            .max_depth(Some(25))
            .build();
        for entry in walker.flatten() {
            if !entry.file_type().map(|ft| ft.is_file()).unwrap_or(false) {
                continue;
            }
            let p = entry.path();
            let rel_slash = p
                .strip_prefix(&target_path)
                .unwrap_or(p)
                .to_string_lossy()
                .replace('\\', "/");
            if rel_slash.starts_with(".git/") || rel_slash.contains("/.git/") {
                continue;
            }
            if !blocked_folders.is_empty()
                && find_blocked_folder_in_args(&json!({ "path": p.to_string_lossy() }), workspace_path, blocked_folders).is_some()
            {
                continue;
            }
            if let Some(ref matchers) = glob_filter {
                let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if !matchers
                    .iter()
                    .any(|m| m.is_match(&rel_slash) || m.is_match(fname))
                {
                    continue;
                }
            }
            candidate_files.push(p.to_path_buf());
        }
    }
    candidate_files.sort();

    let mut output_blocks = Vec::new();
    let mut match_count = 0usize;
    let mut truncated = false;

    for file_path in candidate_files {
        let Ok(meta) = fs::metadata(&file_path) else {
            continue;
        };
        if meta.len() > 2 * 1024 * 1024 {
            continue;
        }
        let Ok(bytes) = fs::read(&file_path) else {
            continue;
        };
        if bytes[..bytes.len().min(4096)].contains(&0) {
            continue;
        }
        let Ok(content) = String::from_utf8(bytes) else {
            continue;
        };
        let display_path = file_path
            .strip_prefix(workspace_path)
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|_| file_path.to_string_lossy().replace('\\', "/"));

        if files_only {
            if regex.is_match(&content) {
                output_blocks.push(display_path);
                match_count += 1;
                if match_count >= max_matches {
                    truncated = true;
                    break;
                }
            }
            continue;
        }

        let lines: Vec<&str> = content.lines().collect();
        for (idx, line) in lines.iter().enumerate() {
            if regex.is_match(line) {
                match_count += 1;
                if context_lines == 0 {
                    output_blocks.push(format!(
                        "{}:{}: {}",
                        display_path,
                        idx + 1,
                        clip_chars(line, 500)
                    ));
                } else {
                    let start = idx.saturating_sub(context_lines);
                    let end = (idx + context_lines + 1).min(lines.len());
                    let mut snippet = Vec::new();
                    for (c_idx, c_line) in lines[start..end].iter().enumerate() {
                        let ln = start + c_idx + 1;
                        let sep = if start + c_idx == idx { ":" } else { "-" };
                        snippet.push(format!(
                            "{}{}{}{sep} {}",
                            display_path,
                            sep,
                            ln,
                            clip_chars(c_line, 500)
                        ));
                    }
                    output_blocks.push(snippet.join("\n"));
                }
                if match_count >= max_matches {
                    truncated = true;
                    break;
                }
            }
        }
        if truncated {
            break;
        }
    }

    if output_blocks.is_empty() {
        return Ok(ToolExecResult {
            text: format!("No matches found for `{pattern}`."),
            ..Default::default()
        });
    }
    let sep = if context_lines > 0 { "\n--\n" } else { "\n" };
    let mut text = output_blocks.join(sep);
    if truncated {
        text.push_str(&format!(
            "\n\n(Stopped after {max_matches} matches. Narrow `pattern`, `path`, or `glob` for more specific results.)"
        ));
    }
    Ok(ToolExecResult {
        text,
        ..Default::default()
    })
}

/// Execute `read_image` (returns base64 data URL when `vision` is enabled on the endpoint).
pub fn exec_read_image_tool(
    workspace_path: &Path,
    attached_files: &[String],
    vision_enabled: bool,
    args: &Value,
) -> Result<ToolExecResult> {
    if !vision_enabled {
        bail!("Model does not declare image input. Picture reading is off for this model.");
    }
    let raw_path = args
        .get("file_path")
        .or_else(|| args.get("path"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if raw_path.is_empty() {
        bail!("Missing required parameter `file_path`.");
    }
    let target = resolve_readable_path(workspace_path, raw_path, attached_files);
    let meta = fs::metadata(&target)
        .with_context(|| format!("Cannot read image '{}': file not found", target.display()))?;
    if meta.len() > MAX_IMAGE_BYTES {
        bail!(
            "Image '{}' is too large ({} bytes, max 6 MB).",
            target.display(),
            meta.len()
        );
    }
    let bytes = fs::read(&target)?;
    let mime = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        "image/png"
    } else if bytes.starts_with(b"\xFF\xD8\xFF") {
        "image/jpeg"
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "image/webp"
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        "image/gif"
    } else {
        bail!(
            "File '{}' is not a supported image format (expected PNG, JPEG, WebP, or GIF).",
            target.display()
        );
    };

    let b64 = BASE64_STD.encode(&bytes);
    let data_url = format!("data:{mime};base64,{b64}");
    Ok(ToolExecResult {
        text: format!(
            "Loaded image {} ({}, {} bytes) [media pointer (image: {})].",
            target.display(),
            mime,
            bytes.len(),
            target.display()
        ),
        vision_image_url: Some(data_url),
        ..Default::default()
    })
}

/// Execute `bash` (Unix) / `pwsh` (Windows) with PATH enrichment (`polystrata-preview`),
/// timeout + `CancelToken` process-tree termination, and clean output formatting.
pub async fn exec_shell_tool(
    workspace_path: &Path,
    args: &Value,
    cancel: &CancelToken,
) -> Result<ToolExecResult> {
    let command_str = args
        .get("command")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if command_str.is_empty() {
        bail!("Missing required parameter `command`.");
    }

    let timeout_ms = args
        .get("timeout")
        .or_else(|| args.get("timeout_ms"))
        .and_then(Value::as_u64)
        .unwrap_or(DEFAULT_BASH_TIMEOUT_MS)
        .clamp(500, MAX_BASH_TIMEOUT_MS);

    let cwd = args
        .get("cwd")
        .or_else(|| args.get("workdir"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|p| resolve_workspace_path(workspace_path, p))
        .unwrap_or_else(|| workspace_path.to_path_buf());
    if !cwd.is_dir() {
        bail!("Working directory '{}' does not exist.", cwd.display());
    }

    let mut cmd = build_platform_shell(command_str);
    cmd.current_dir(&cwd)
        .env("PATH", enriched_shell_path())
        .env("STRATA_WORKSPACE", workspace_path.as_os_str())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    #[cfg(unix)]
    {
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }

    let mut child = cmd
        .spawn()
        .with_context(|| "Failed to start shell process")?;
    let pid = child.id();
    let mut stdout = child.stdout.take();
    let mut stderr = child.stderr.take();

    let read_out = async move {
        let mut buf = Vec::new();
        if let Some(ref mut out) = stdout {
            let _ = out.take(131_072).read_to_end(&mut buf).await;
        }
        buf
    };
    let read_err = async move {
        let mut buf = Vec::new();
        if let Some(ref mut err) = stderr {
            let _ = err.take(131_072).read_to_end(&mut buf).await;
        }
        buf
    };

    let wait_all = async { tokio::join!(child.wait(), read_out, read_err) };

    tokio::select! {
        _ = cancel.cancelled() => {
            kill_process_tree(pid);
            let _ = child.kill().await;
            bail!("Command cancelled.");
        }
        res = tokio::time::timeout(Duration::from_millis(timeout_ms), wait_all) => {
            match res {
                Ok((status_res, out_bytes, err_bytes)) => {
                    let status = status_res?;
                    let mut combined = String::from_utf8_lossy(&out_bytes).into_owned();
                    let err_text = String::from_utf8_lossy(&err_bytes);
                    if !err_text.trim().is_empty() {
                        if !combined.is_empty() && !combined.ends_with('\n') {
                            combined.push('\n');
                        }
                        combined.push_str("[stderr]\n");
                        combined.push_str(&err_text);
                    }

                    // Check if `polystrata-preview` printed a captured screenshot PNG path
                    let preview_data_url = extract_preview_capture(&combined, &cwd);

                    let total_chars = combined.chars().count();
                    if total_chars > BASH_OUTPUT_CAP_CHARS {
                        let head: String = combined.chars().take(BASH_OUTPUT_CAP_CHARS).collect();
                        combined = format!(
                            "{head}\n\n[… output truncated after {BASH_OUTPUT_CAP_CHARS} of {total_chars} characters …]"
                        );
                    }

                    let trimmed_out = combined.trim().to_string();
                    if status.success() {
                        let final_text = if trimmed_out.is_empty() {
                            if is_launch_command(command_str) {
                                LAUNCHED_TEXT.to_string()
                            } else {
                                "The command finished without any error. It printed nothing, so there is nothing more to show.".to_string()
                            }
                        } else {
                            trimmed_out
                        };
                        Ok(ToolExecResult {
                            text: final_text,
                            vision_image_url: preview_data_url,
                            ..Default::default()
                        })
                    } else {
                        let code = status.code().unwrap_or(1);
                        if trimmed_out.is_empty() {
                            bail!("Command exited with code {code} and produced no output.");
                        } else {
                            bail!("Command exited with code {code}:\n{trimmed_out}");
                        }
                    }
                }
                Err(_) => {
                    kill_process_tree(pid);
                    let _ = child.kill().await;
                    bail!("Command timed out after {} ms and was terminated.", timeout_ms);
                }
            }
        }
    }
}

fn build_platform_shell(command_str: &str) -> Command {
    #[cfg(windows)]
    {
        for candidate in ["pwsh.exe", "powershell.exe"] {
            let mut c = Command::new(candidate);
            c.args([
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                command_str,
            ]);
            return c;
        }
        let mut c = Command::new("cmd.exe");
        c.args(["/d", "/s", "/c", command_str]);
        c
    }
    #[cfg(not(windows))]
    {
        let shell = if Path::new("/bin/bash").exists() {
            "/bin/bash"
        } else if Path::new("/usr/bin/bash").exists() {
            "/usr/bin/bash"
        } else {
            "sh"
        };
        let mut c = Command::new(shell);
        c.args(["-c", command_str]);
        c
    }
}

fn enriched_shell_path() -> String {
    let sep = if cfg!(windows) { ";" } else { ":" };
    let mut dirs: Vec<String> = Vec::new();
    let pkg_tools_bin = strata_core::paths::package_root().join("tools").join("bin");
    if pkg_tools_bin.is_dir() {
        dirs.push(pkg_tools_bin.to_string_lossy().into_owned());
    }
    let inst_bin = strata_core::paths::install_dir().join("tools").join("bin");
    if inst_bin.is_dir() {
        dirs.push(inst_bin.to_string_lossy().into_owned());
    }
    let local_bin = strata_core::paths::home_dir().join(".local").join("bin");
    if local_bin.is_dir() {
        dirs.push(local_bin.to_string_lossy().into_owned());
    }
    if let Ok(existing) = env::var("PATH") {
        if !existing.is_empty() {
            dirs.push(existing);
        }
    }
    dirs.join(sep)
}

fn is_launch_command(cmd: &str) -> bool {
    static LAUNCH_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let re = LAUNCH_RE.get_or_init(|| {
        Regex::new(
            r"(?i)(^|[\s;|&(])(start-process|start|invoke-item|ii|explorer(?:\.exe)?|xdg-open|open|notepad(?:\.exe)?|code)([\s;|&)]|$)",
        )
        .expect("launch re")
    });
    re.is_match(cmd)
}

fn extract_preview_capture(output: &str, cwd: &Path) -> Option<String> {
    if !output.contains("polystrata-preview") && !output.contains(".png") {
        return None;
    }
    for line in output.lines() {
        let trimmed = line.trim();
        let candidate = trimmed
            .strip_prefix("POLYSTRATA_PREVIEW_IMAGE=")
            .or_else(|| trimmed.strip_prefix("Saved preview:"))
            .map(str::trim);
        if let Some(p_str) = candidate {
            let p = resolve_workspace_path(cwd, p_str);
            if p.is_file() {
                if let Ok(bytes) = fs::read(&p) {
                    if bytes.len() <= MAX_IMAGE_BYTES as usize
                        && bytes.starts_with(b"\x89PNG\r\n\x1a\n")
                    {
                        return Some(format!(
                            "data:image/png;base64,{}",
                            BASE64_STD.encode(&bytes)
                        ));
                    }
                }
            }
        }
    }
    None
}

/// Execute `skill` (loads `<skills_dir>/<name>/SKILL.md` or lists available skills).
pub fn exec_skill_tool(
    skills_dir: Option<&Path>,
    workspace_path: &Path,
    args: &Value,
) -> Result<String> {
    let raw_name = args
        .get("name")
        .or_else(|| args.get("skill"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();

    let mut roots = Vec::new();
    if let Some(sd) = skills_dir {
        if sd.is_dir() {
            roots.push(sd.to_path_buf());
        }
    }
    let ws_skills = workspace_path.join(".strata").join("skills");
    if ws_skills.is_dir() {
        roots.push(ws_skills);
    }

    if raw_name.is_empty() {
        let mut names = Vec::new();
        for r in &roots {
            if let Ok(rd) = fs::read_dir(r) {
                for e in rd.flatten() {
                    if e.path().join("SKILL.md").is_file() {
                        names.push(e.file_name().to_string_lossy().into_owned());
                    }
                }
            }
        }
        names.sort();
        names.dedup();
        if names.is_empty() {
            return Ok("No saved skills are available.".to_string());
        }
        return Ok(format!("Available skills: {}", names.join(", ")));
    }

    if raw_name.contains("..") || raw_name.contains('/') || raw_name.contains('\\') {
        bail!("Skill '{}' is unknown or no longer available.", raw_name);
    }
    for r in &roots {
        let md_path = r.join(raw_name).join("SKILL.md");
        if md_path.is_file() {
            let content = fs::read_to_string(&md_path)?;
            return Ok(format!("# Skill: {raw_name}\n\n{}", content.trim()));
        }
    }
    bail!("Skill '{}' is unknown or no longer available.", raw_name)
}

/// Execute `current_time` tool.
pub fn exec_current_time_tool(client_tz: Option<&str>) -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let iso = unix_secs_to_iso8601(secs);
    match client_tz.filter(|s| !s.trim().is_empty()) {
        Some(tz) => format!("Current UTC time: {iso} (unix_epoch_s: {secs}, client_timezone: {tz})"),
        None => format!("Current UTC time: {iso} (unix_epoch_s: {secs})"),
    }
}

// ---------------------------------------------------------------------------
// Complete Native Tool Schema Catalog (Never includes `workflow`!)
// ---------------------------------------------------------------------------

pub fn build_native_tool_schemas(vision_enabled: bool) -> Vec<Value> {
    let primary_shell_name = if cfg!(windows) { "pwsh" } else { "bash" };
    let primary_shell_desc = if cfg!(windows) {
        "Execute a PowerShell command in the workspace folder. Captures stdout/stderr and terminates the process tree on timeout."
    } else {
        "Execute a bash shell command in the workspace folder. Captures stdout/stderr and terminates the process tree on timeout."
    };

    let mut tools = vec![
        json!({
            "type": "function",
            "function": {
                "name": primary_shell_name,
                "description": primary_shell_desc,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": { "type": "string", "description": "The shell command string to execute." },
                        "description": { "type": "string", "description": "Short 5-10 word plain summary of what this command does." },
                        "cwd": { "type": "string", "description": "Optional subdirectory or path to run in (defaults to workspace root)." },
                        "timeout": { "type": "integer", "description": "Optional timeout in milliseconds (default 120000, max 600000)." }
                    },
                    "required": ["command"],
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a text file, source code, or rich document (.pdf, .docx, .xlsx, .pptx, .sdlppx/.sdlxliff/.xliff/.tmx, .psd/.psb, .zip/.tar/.zst, .sqlite, or binary) with 1-based line numbers. Supports `@filename` attached files.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": { "type": "string", "description": "Relative or absolute path to the file (or `@name` for attached files)." },
                        "offset": { "type": "integer", "description": "1-based starting line number (default 1)." },
                        "limit": { "type": "integer", "description": "Maximum number of lines to return (default 2000)." }
                    },
                    "required": ["file_path"],
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "write",
                "description": "Create a new file or overwrite an existing file in the workspace with complete UTF-8 contents.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": { "type": "string", "description": "Path of the file to write." },
                        "content": { "type": "string", "description": "Complete text content to write to the file." }
                    },
                    "required": ["file_path", "content"],
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "edit",
                "description": "Replace an exact `old_string` snippet with `new_string` inside an existing file without rewriting the whole file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": { "type": "string", "description": "Path of the file to modify." },
                        "old_string": { "type": "string", "description": "Exact existing text block to replace." },
                        "new_string": { "type": "string", "description": "Replacement text block." },
                        "replace_all": { "type": "boolean", "description": "Replace all occurrences instead of requiring a unique match (default false)." }
                    },
                    "required": ["file_path", "old_string", "new_string"],
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "glob",
                "description": "Find files by glob pattern (e.g. `**/*.rs`, `src/**/*.tsx`), respecting `.gitignore`.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": { "type": "string", "description": "Glob pattern to match against workspace files." },
                        "path": { "type": "string", "description": "Optional directory to search within." }
                    },
                    "required": ["pattern"],
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "grep",
                "description": "Search file contents using regular expressions, respecting `.gitignore`.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": { "type": "string", "description": "Regular expression pattern to search for." },
                        "path": { "type": "string", "description": "Optional file or directory to restrict search." },
                        "glob": { "type": "string", "description": "Optional file glob filter (e.g. `*.rs`, `*.ts`)." },
                        "case_insensitive": { "type": "boolean", "description": "Case-insensitive search (default false)." },
                        "context": { "type": "integer", "description": "Number of context lines before and after each match (0-10)." },
                        "limit": { "type": "integer", "description": "Maximum number of matches to return (default 120)." },
                        "output_mode": { "type": "string", "enum": ["content", "files_with_matches"] }
                    },
                    "required": ["pattern"],
                    "additionalProperties": false
                }
            }
        }),
    ];

    if vision_enabled {
        tools.push(json!({
            "type": "function",
            "function": {
                "name": "read_image",
                "description": "Inspect a PNG, JPEG, WebP, or GIF image visually.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": { "type": "string", "description": "Path to the image file." }
                    },
                    "required": ["file_path"],
                    "additionalProperties": false
                }
            }
        }));
    }

    tools.extend([
        json!({
            "type": "function",
            "function": {
                "name": "working_directory",
                "description": "Return the active workspace folder path for this conversation.",
                "parameters": { "type": "object", "properties": {}, "additionalProperties": false }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "present",
                "description": "Highlight a generated deliverable file to the user in the chat stream.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": { "type": "string", "description": "Path of the workspace file to present." },
                        "title": { "type": "string", "description": "Optional short caption." }
                    },
                    "required": ["file_path"],
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "todo_write",
                "description": "Create or update the structured task checklist for multi-step work.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "todos": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": { "type": "string" },
                                    "content": { "type": "string" },
                                    "status": { "type": "string", "enum": ["pending", "in_progress", "completed"] }
                                },
                                "required": ["content", "status"]
                            }
                        }
                    },
                    "required": ["todos"],
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "ask_user",
                "description": "Pause the turn and present structured multiple-choice or clarifying questions to the user.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "questions": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "id": { "type": "string" },
                                    "question": { "type": "string" },
                                    "detail": { "type": "string" },
                                    "header": { "type": "string" },
                                    "multiSelect": { "type": "boolean" },
                                    "options": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "properties": {
                                                "label": { "type": "string" },
                                                "description": { "type": "string" }
                                            },
                                            "required": ["label"]
                                        }
                                    }
                                },
                                "required": ["id", "question"]
                            }
                        }
                    },
                    "required": ["questions"],
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "skill",
                "description": "Load instructions from a saved `SKILL.md` skill by name, or omit `name` to list available skills.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string", "description": "Skill folder name." }
                    },
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "get_goal",
                "description": "Read the active long-running goal for this conversation.",
                "parameters": { "type": "object", "properties": {}, "additionalProperties": false }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "create_goal",
                "description": "Set an explicit objective and milestones for long-running autonomous work.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "objective": { "type": "string" },
                        "milestones": { "type": "array", "items": { "type": "string" } }
                    },
                    "required": ["objective"],
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "update_goal",
                "description": "Update the active goal objective or status (`active`, `paused`, `completed`).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "objective": { "type": "string" },
                        "status": { "type": "string", "enum": ["active", "paused", "completed"] },
                        "note": { "type": "string" }
                    },
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the live web for documentation, facts, APIs, or current information.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Search query string." },
                        "limit": { "type": "integer", "description": "Maximum results (1-10, default 6)." }
                    },
                    "required": ["query"],
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "web_fetch",
                "description": "Fetch a public HTTP/HTTPS URL and extract clean readable Markdown/text.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": { "type": "string", "description": "Public http:// or https:// URL to read." },
                        "max_chars": { "type": "integer", "description": "Optional character cap (default 32000)." }
                    },
                    "required": ["url"],
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "subagent",
                "description": "Delegate a focused read/research or coding subtask to a bounded parallel helper agent.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": { "type": "string", "description": "Complete self-contained instructions for the helper subagent." },
                        "description": { "type": "string", "description": "Short 3-6 word label shown in the UI." },
                        "read_only": { "type": "boolean", "description": "Run subagent in read-only exploration mode (default false)." }
                    },
                    "required": ["prompt"],
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "list_agents",
                "description": "List helper subagents spawned in this conversation and their status.",
                "parameters": { "type": "object", "properties": {}, "additionalProperties": false }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "send_message",
                "description": "Send a follow-up steering note to a running helper subagent by ID.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "agent_id": { "type": "string" },
                        "message": { "type": "string" }
                    },
                    "required": ["agent_id", "message"],
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "current_time",
                "description": "Get the current UTC date, time, and Unix timestamp.",
                "parameters": { "type": "object", "properties": {}, "additionalProperties": false }
            }
        }),
        context_recall_tool_schema(),
    ]);

    tools.extend(memory_tool_schemas());
    tools.extend(visual_browser_tool_schemas());
    tools
}
