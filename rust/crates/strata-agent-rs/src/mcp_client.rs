//! Native JSON-RPC 2.0 MCP Client & Custom User Tools (`mcp_client.rs`).
//!
//! Replaces `@deepseek-ai/dsh-mcp-client`, `app/host/server/agent/custom-tools-mcp.mjs`,
//! and `app/host/server/agent/custom-command-run.mjs`:
//! - Connects to configured MCP servers from `endpoint.mcp_servers` and `tools_settings`
//!   over both **stdio subprocesses** and **HTTP / Streamable-HTTP** endpoints, respecting
//!   `endpoint.mcp_timeout_s`.
//! - Exposes custom user `instructions` (`mcp__strata-instructions__<id>`) and `command`
//!   (`mcp__strata-commands__<id>`) tools with cross-platform shell selection and `STRATA_INPUT`.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use regex::Regex;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;

const DEFAULT_MCP_TIMEOUT_S: u64 = 60;
const CUSTOM_OUT_MAX: usize = 20_000;

pub fn is_valid_mcp_server_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 32
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

fn slug_id(name: &str) -> String {
    let mut out = String::new();
    let mut prev_sep = false;
    for ch in name.to_ascii_lowercase().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            prev_sep = false;
        } else if !prev_sep && !out.is_empty() {
            out.push('_');
            prev_sep = true;
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "tool".to_string()
    } else {
        trimmed.chars().take(40).collect()
    }
}

#[derive(Debug, Clone)]
pub enum McpTransport {
    Stdio {
        command: String,
        args: Vec<String>,
        cwd: Option<String>,
        env: HashMap<String, String>,
    },
    Http {
        url: String,
        headers: HashMap<String, String>,
    },
}

#[derive(Debug, Clone)]
pub struct McpServerSpec {
    pub name: String,
    pub timeout_s: u64,
    pub transport: McpTransport,
}

#[derive(Debug, Clone)]
pub struct CustomInstructionTool {
    pub full_name: String,
    pub description: String,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct CustomCommandTool {
    pub full_name: String,
    pub description: String,
    pub command: String,
    pub cwd: String,
    pub shell: String,
    pub timeout_s: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkippedMcpServer {
    pub name: String,
    pub why: String,
}

#[derive(Debug, Clone)]
pub struct DiscoveredMcpTool {
    pub full_name: String,
    pub server_name: String,
    pub remote_tool_name: String,
    pub schema: Value,
    pub spec: McpServerSpec,
}

#[derive(Debug, Clone, Default)]
pub struct ResolvedCustomAndMcp {
    pub instructions: HashMap<String, CustomInstructionTool>,
    pub commands: HashMap<String, CustomCommandTool>,
    pub servers: Vec<McpServerSpec>,
    pub skipped: Vec<SkippedMcpServer>,
}

/// Extract MCP servers + custom user instruction/command tools from `endpoint.mcp_servers`,
/// `req.tools_settings`, and `<data_dir>/agent/custom-tools.json`.
pub fn parse_mcp_and_custom_configs(
    data_dir: &Path,
    endpoint_mcp_servers: &Value,
    endpoint_mcp_timeout_s: Option<u64>,
    tools_settings: &Value,
) -> ResolvedCustomAndMcp {
    let mut out = ResolvedCustomAndMcp::default();
    let default_timeout = endpoint_mcp_timeout_s
        .filter(|&t| t > 0)
        .unwrap_or(DEFAULT_MCP_TIMEOUT_S)
        .clamp(1, 3600);

    // 1. Custom tools from `tools_settings.custom` array
    let mut seen_custom_ids = HashSet::new();
    if let Some(custom_arr) = tools_settings.get("custom").and_then(Value::as_array) {
        for item in custom_arr {
            if item.get("enabled").and_then(Value::as_bool) == Some(false) {
                continue;
            }
            let kind = item.get("kind").and_then(Value::as_str).unwrap_or("");
            let raw_id = item
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(slug_id)
                .or_else(|| item.get("name").and_then(Value::as_str).map(slug_id))
                .unwrap_or_else(|| "tool".to_string());
            let mut id = raw_id.clone();
            let mut n = 2usize;
            while !seen_custom_ids.insert(id.clone()) {
                id = format!("{raw_id}_{n}");
                n += 1;
            }
            let about = item
                .get("about")
                .or_else(|| item.get("description"))
                .and_then(Value::as_str)
                .unwrap_or("Custom user tool.")
                .to_string();
            let timeout_s = item
                .get("timeoutSec")
                .and_then(Value::as_u64)
                .filter(|&t| t > 0)
                .unwrap_or(120)
                .clamp(1, 3600);

            match kind {
                "instructions" => {
                    let text = item
                        .get("instructions")
                        .or_else(|| item.get("text"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    if !text.is_empty() {
                        let full_name = format!("mcp__strata-instructions__{id}");
                        out.instructions.insert(
                            full_name.clone(),
                            CustomInstructionTool {
                                full_name,
                                description: about,
                                text,
                            },
                        );
                    }
                }
                "command" => {
                    let cmd = item
                        .get("command")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    if !cmd.is_empty() {
                        let full_name = format!("mcp__strata-commands__{id}");
                        out.commands.insert(
                            full_name.clone(),
                            CustomCommandTool {
                                full_name,
                                description: about,
                                command: cmd,
                                cwd: item
                                    .get("cwd")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string(),
                                shell: item
                                    .get("shell")
                                    .and_then(Value::as_str)
                                    .unwrap_or("auto")
                                    .to_string(),
                                timeout_s,
                            },
                        );
                    }
                }
                "server" => {
                    let addr = item
                        .get("address")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim();
                    if !addr.is_empty() {
                        let srv_name: String = format!("custom-{}", id.replace('_', "-"))
                            .chars()
                            .take(32)
                            .collect();
                        let transport =
                            if addr.starts_with("http://") || addr.starts_with("https://") {
                                McpTransport::Http {
                                    url: addr.to_string(),
                                    headers: HashMap::new(),
                                }
                            } else {
                                let args = item
                                    .get("args")
                                    .and_then(Value::as_array)
                                    .map(|a| {
                                        a.iter()
                                            .filter_map(|v| v.as_str().map(ToString::to_string))
                                            .collect()
                                    })
                                    .unwrap_or_default();
                                McpTransport::Stdio {
                                    command: addr.to_string(),
                                    args,
                                    cwd: None,
                                    env: HashMap::new(),
                                }
                            };
                        out.servers.push(McpServerSpec {
                            name: srv_name,
                            timeout_s,
                            transport,
                        });
                    }
                }
                _ => {}
            }
        }
    }

    // 2. Also load `<data_dir>/agent/custom-tools.json` (or `tools_settings.toolFile`) if present
    let tool_file = tools_settings
        .get("toolFile")
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .unwrap_or_else(|| data_dir.join("agent").join("custom-tools.json"));
    if let Ok(raw_json) = fs::read_to_string(&tool_file) {
        if let Ok(parsed) = serde_json::from_str::<Value>(&raw_json) {
            if let Some(inst_obj) = parsed.get("instructions").and_then(Value::as_object) {
                for (id, entry) in inst_obj {
                    let full_name = format!("mcp__strata-instructions__{id}");
                    out.instructions
                        .entry(full_name.clone())
                        .or_insert_with(|| CustomInstructionTool {
                            full_name,
                            description: entry
                                .get("description")
                                .and_then(Value::as_str)
                                .unwrap_or("Custom instruction tool.")
                                .to_string(),
                            text: entry
                                .get("text")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string(),
                        });
                }
            }
            if let Some(cmd_obj) = parsed.get("commands").and_then(Value::as_object) {
                for (id, entry) in cmd_obj {
                    let full_name = format!("mcp__strata-commands__{id}");
                    out.commands.entry(full_name.clone()).or_insert_with(|| {
                        CustomCommandTool {
                            full_name,
                            description: entry
                                .get("description")
                                .and_then(Value::as_str)
                                .unwrap_or("Custom command tool.")
                                .to_string(),
                            command: entry
                                .get("command")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string(),
                            cwd: entry
                                .get("cwd")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string(),
                            shell: entry
                                .get("shell")
                                .and_then(Value::as_str)
                                .unwrap_or("auto")
                                .to_string(),
                            timeout_s: entry
                                .get("timeoutSec")
                                .and_then(Value::as_u64)
                                .unwrap_or(120)
                                .clamp(1, 3600),
                        }
                    });
                }
            }
        }
    }

    // 3. Merge MCP servers from `endpoint.mcp_servers` and `tools_settings.servers`
    let mut seen_server_slugs: HashSet<String> =
        out.servers.iter().map(|s| s.name.to_lowercase()).collect();

    for src in [
        Some(endpoint_mcp_servers),
        tools_settings.get("servers"),
    ]
    .into_iter()
    .flatten()
    {
        let Some(obj) = src.as_object() else {
            continue;
        };
        for (name, cfg) in obj {
            if cfg.get("disabled").and_then(Value::as_bool) == Some(true) {
                continue;
            }
            if !is_valid_mcp_server_name(name) {
                out.skipped.push(SkippedMcpServer {
                    name: name.clone(),
                    why: "name".to_string(),
                });
                continue;
            }
            let slug = name.to_lowercase();
            if !seen_server_slugs.insert(slug) {
                out.skipped.push(SkippedMcpServer {
                    name: name.clone(),
                    why: "duplicate".to_string(),
                });
                continue;
            }

            let srv_timeout = cfg
                .get("timeoutSec")
                .or_else(|| cfg.get("timeout_s"))
                .or_else(|| cfg.get("timeout"))
                .and_then(Value::as_u64)
                .or_else(|| {
                    cfg.get("toolCallTimeoutMs")
                        .and_then(Value::as_u64)
                        .map(|ms| (ms / 1000).max(1))
                })
                .filter(|&t| t > 0)
                .unwrap_or(default_timeout)
                .clamp(1, 3600);

            if let Some(cmd) = cfg
                .get("command")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let args = cfg
                    .get("args")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(ToString::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                let cwd = cfg
                    .get("cwd")
                    .and_then(Value::as_str)
                    .map(ToString::to_string);
                let env = cfg
                    .get("env")
                    .and_then(Value::as_object)
                    .map(|m| {
                        m.iter()
                            .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                            .collect()
                    })
                    .unwrap_or_default();
                out.servers.push(McpServerSpec {
                    name: name.clone(),
                    timeout_s: srv_timeout,
                    transport: McpTransport::Stdio {
                        command: cmd.to_string(),
                        args,
                        cwd,
                        env,
                    },
                });
            } else if let Some(url) = cfg
                .get("url")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let headers = cfg
                    .get("headers")
                    .and_then(Value::as_object)
                    .map(|m| {
                        m.iter()
                            .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                            .collect()
                    })
                    .unwrap_or_default();
                out.servers.push(McpServerSpec {
                    name: name.clone(),
                    timeout_s: srv_timeout,
                    transport: McpTransport::Http {
                        url: url.to_string(),
                        headers,
                    },
                });
            } else {
                out.skipped.push(SkippedMcpServer {
                    name: name.clone(),
                    why: "address".to_string(),
                });
            }
        }
    }

    out
}

pub fn custom_tool_schemas(resolved: &ResolvedCustomAndMcp) -> Vec<Value> {
    let mut schemas = Vec::new();
    let mut inst_list: Vec<_> = resolved.instructions.values().collect();
    inst_list.sort_by(|a, b| a.full_name.cmp(&b.full_name));
    for inst in inst_list {
        schemas.push(json!({
            "type": "function",
            "function": {
                "name": inst.full_name,
                "description": inst.description,
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": false
                }
            }
        }));
    }

    let mut cmd_list: Vec<_> = resolved.commands.values().collect();
    cmd_list.sort_by(|a, b| a.full_name.cmp(&b.full_name));
    for cmd in cmd_list {
        schemas.push(json!({
            "type": "function",
            "function": {
                "name": cmd.full_name,
                "description": cmd.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "input": { "type": "string", "description": "Text to give the command (optional)." },
                        "cwd": { "type": "string", "description": "Folder to run the command in (optional)." }
                    },
                    "additionalProperties": false
                }
            }
        }));
    }
    schemas
}

fn looks_like_powershell(command: &str) -> bool {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"(^|[\s;|(&])[A-Z][A-Za-z]+-[A-Z][A-Za-z]+\b|\$\w|\$\(|\$env:|@\(|\|\s*(?:%|\?)\s*\{")
            .expect("ps looks re")
    });
    re.is_match(command)
}

/// Run a custom user command tool (`STRATA_INPUT` passed cleanly via env, never interpolated).
pub async fn run_custom_command_tool(
    tool: &CustomCommandTool,
    args: &Value,
    default_workspace: &Path,
) -> Result<String> {
    let input_val = args.get("input").and_then(Value::as_str).unwrap_or("");
    let call_cwd = args
        .get("cwd")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let resolved_cwd = if let Some(c) = call_cwd {
        PathBuf::from(c)
    } else if !tool.cwd.trim().is_empty() {
        PathBuf::from(tool.cwd.trim())
    } else {
        default_workspace.to_path_buf()
    };
    if !resolved_cwd.is_dir() {
        bail!(
            "The folder “{}” does not exist, so the command was not run.",
            resolved_cwd.display()
        );
    }

    let mut cmd = build_custom_shell_command(&tool.command, &tool.shell);
    cmd.current_dir(&resolved_cwd)
        .env("STRATA_INPUT", input_val)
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
        .with_context(|| format!("The command could not start: {}", tool.command))?;
    let pid = child.id();

    let mut stdout = child.stdout.take();
    let mut stderr = child.stderr.take();
    let read_out = async move {
        let mut buf = Vec::new();
        if let Some(ref mut out) = stdout {
            let _ = out.take(65536).read_to_end(&mut buf).await;
        }
        buf
    };
    let read_err = async move {
        let mut buf = Vec::new();
        if let Some(ref mut err) = stderr {
            let _ = err.take(65536).read_to_end(&mut buf).await;
        }
        buf
    };

    let timeout_dur = Duration::from_secs(tool.timeout_s.clamp(1, 3600));
    let outcome = tokio::time::timeout(timeout_dur, async {
        tokio::join!(child.wait(), read_out, read_err)
    })
    .await;

    match outcome {
        Ok((status_res, out_bytes, err_bytes)) => {
            let status = status_res?;
            let mut combined = String::from_utf8_lossy(&out_bytes).into_owned();
            let err_str = String::from_utf8_lossy(&err_bytes);
            if !err_str.trim().is_empty() {
                if !combined.is_empty() && !combined.ends_with('\n') {
                    combined.push('\n');
                }
                combined.push_str(&err_str);
            }
            let cut = combined.chars().count() > CUSTOM_OUT_MAX;
            if cut {
                combined = combined.chars().take(CUSTOM_OUT_MAX).collect();
            }
            let mut text = combined.trim().to_string();
            if cut {
                text.push_str(&format!(
                    "\n\n(The output was cut after {CUSTOM_OUT_MAX} characters.)"
                ));
            }
            if status.success() {
                if text.is_empty() {
                    Ok("The command finished without any error. It printed nothing.".to_string())
                } else {
                    Ok(text)
                }
            } else {
                let code = status.code().unwrap_or(1);
                if text.is_empty() {
                    bail!("The command failed (exit code {code}) and printed nothing.");
                } else {
                    bail!("Command failed (exit code {code}):\n{text}");
                }
            }
        }
        Err(_) => {
            kill_process_tree(pid);
            let _ = child.kill().await;
            bail!("The command was stopped after {} seconds.", tool.timeout_s);
        }
    }
}

fn build_custom_shell_command(command: &str, shell_pref: &str) -> Command {
    let choice = match shell_pref {
        "cmd" | "powershell" | "bash" | "sh" => shell_pref,
        _ => {
            if cfg!(windows) {
                if looks_like_powershell(command) {
                    "powershell"
                } else {
                    "cmd"
                }
            } else {
                "sh"
            }
        }
    };

    match choice {
        "powershell" => {
            let exe = if cfg!(windows) { "powershell.exe" } else { "pwsh" };
            let mut c = Command::new(exe);
            c.args([
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                command,
            ]);
            c
        }
        "bash" => {
            let mut c = Command::new("bash");
            c.args(["-c", command]);
            c
        }
        "cmd" if cfg!(windows) => {
            let mut c = Command::new("cmd.exe");
            c.args(["/d", "/s", "/c", command]);
            c
        }
        _ => {
            let mut c = Command::new("sh");
            c.args(["-c", command]);
            c
        }
    }
}

pub fn kill_process_tree(pid: Option<u32>) {
    let Some(pid) = pid else { return };
    #[cfg(unix)]
    {
        if pid > 1 {
            unsafe {
                let _ = libc::kill(-(pid as i32), libc::SIGKILL);
                let _ = libc::kill(pid as i32, libc::SIGKILL);
            }
        }
    }
    #[cfg(windows)]
    {
        if pid > 0 {
            let _ = std::process::Command::new("taskkill")
                .args(["/PID", &pid.to_string(), "/T", "/F"])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
        }
    }
}

// ---------------------------------------------------------------------------
// JSON-RPC 2.0 MCP Client (Stdio & Streamable-HTTP)
// ---------------------------------------------------------------------------

pub struct McpClient {
    http: Client,
}

impl Default for McpClient {
    fn default() -> Self {
        Self::new()
    }
}

impl McpClient {
    pub fn new() -> Self {
        let http = Client::builder()
            .timeout(Duration::from_secs(120))
            .build()
            .unwrap_or_else(|_| Client::new());
        Self { http }
    }

    /// Discover tools across all configured MCP servers (best-effort: unreachable servers don't fail the turn).
    pub async fn discover_tools(&self, servers: &[McpServerSpec]) -> Vec<DiscoveredMcpTool> {
        let mut discovered = Vec::new();
        for spec in servers {
            if let Ok(list) = self.list_server_tools(spec).await {
                discovered.extend(list);
            }
        }
        discovered
    }

    pub async fn list_server_tools(&self, spec: &McpServerSpec) -> Result<Vec<DiscoveredMcpTool>> {
        let timeout_dur = Duration::from_secs(spec.timeout_s.clamp(1, 3600));
        let raw_result = match &spec.transport {
            McpTransport::Stdio {
                command,
                args,
                cwd,
                env,
            } => {
                tokio::time::timeout(
                    timeout_dur,
                    Self::stdio_session(command, args, cwd.as_deref(), env, "tools/list", json!({})),
                )
                .await
                .with_context(|| format!("MCP server '{}' timed out listing tools", spec.name))??
            }
            McpTransport::Http { url, headers } => {
                tokio::time::timeout(
                    timeout_dur,
                    self.http_session(url, headers, "tools/list", json!({})),
                )
                .await
                .with_context(|| format!("MCP server '{}' timed out listing tools", spec.name))??
            }
        };

        let mut out = Vec::new();
        if let Some(tools) = raw_result.get("tools").and_then(Value::as_array) {
            for t in tools {
                let Some(tname) = t.get("name").and_then(Value::as_str).filter(|s| !s.is_empty())
                else {
                    continue;
                };
                let full_name = format!("mcp__{}__{tname}", spec.name);
                let desc = t
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("Connected MCP tool.");
                let params = t
                    .get("inputSchema")
                    .or_else(|| t.get("parameters"))
                    .cloned()
                    .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
                out.push(DiscoveredMcpTool {
                    full_name: full_name.clone(),
                    server_name: spec.name.clone(),
                    remote_tool_name: tname.to_string(),
                    schema: json!({
                        "type": "function",
                        "function": {
                            "name": full_name,
                            "description": desc,
                            "parameters": params,
                        }
                    }),
                    spec: spec.clone(),
                });
            }
        }
        Ok(out)
    }

    pub async fn call_tool(&self, tool: &DiscoveredMcpTool, arguments: &Value) -> Result<String> {
        let timeout_dur = Duration::from_secs(tool.spec.timeout_s.clamp(1, 3600));
        let params = json!({
            "name": tool.remote_tool_name,
            "arguments": arguments,
        });
        let result = match &tool.spec.transport {
            McpTransport::Stdio {
                command,
                args,
                cwd,
                env,
            } => {
                tokio::time::timeout(
                    timeout_dur,
                    Self::stdio_session(command, args, cwd.as_deref(), env, "tools/call", params),
                )
                .await
                .with_context(|| {
                    format!(
                        "MCP tool '{}' timed out after {}s",
                        tool.full_name, tool.spec.timeout_s
                    )
                })??
            }
            McpTransport::Http { url, headers } => {
                tokio::time::timeout(
                    timeout_dur,
                    self.http_session(url, headers, "tools/call", params),
                )
                .await
                .with_context(|| {
                    format!(
                        "MCP tool '{}' timed out after {}s",
                        tool.full_name, tool.spec.timeout_s
                    )
                })??
            }
        };

        let is_error = result
            .get("isError")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let text = if let Some(arr) = result.get("content").and_then(Value::as_array) {
            arr.iter()
                .filter_map(|c| {
                    if c.get("type").and_then(Value::as_str) == Some("text") {
                        c.get("text").and_then(Value::as_str).map(ToString::to_string)
                    } else {
                        Some(c.to_string())
                    }
                })
                .collect::<Vec<_>>()
                .join("\n")
        } else {
            result.to_string()
        };

        if is_error {
            bail!("{}", if text.is_empty() { "MCP tool returned an error.".to_string() } else { text });
        }
        Ok(if text.is_empty() {
            "(no output)".to_string()
        } else {
            text
        })
    }

    async fn stdio_session(
        command: &str,
        args: &[String],
        cwd: Option<&str>,
        env: &HashMap<String, String>,
        method: &str,
        params: Value,
    ) -> Result<Value> {
        let mut cmd = Command::new(command);
        cmd.args(args)
            .envs(env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        if let Some(dir) = cwd.filter(|s| !s.trim().is_empty()) {
            cmd.current_dir(dir);
        }
        #[cfg(windows)]
        {
            cmd.creation_flags(0x0800_0000);
        }

        let mut child = cmd
            .spawn()
            .with_context(|| format!("Failed to spawn stdio MCP server '{command}'"))?;
        let mut stdin = child.stdin.take().context("missing MCP stdin")?;
        let stdout = child.stdout.take().context("missing MCP stdout")?;
        let mut lines = BufReader::new(stdout).lines();

        // 1. `initialize`
        let init_req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": { "name": "strata-agent-rs", "version": env!("CARGO_PKG_VERSION") }
            }
        });
        stdin
            .write_all(format!("{init_req}\n").as_bytes())
            .await?;
        stdin.flush().await?;
        let _init_resp = Self::read_rpc_response(&mut lines, 1).await?;

        // 2. `notifications/initialized`
        let notif = json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        });
        stdin.write_all(format!("{notif}\n").as_bytes()).await?;

        // 3. Target request (`tools/list` or `tools/call`)
        let call_req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": method,
            "params": params,
        });
        stdin
            .write_all(format!("{call_req}\n").as_bytes())
            .await?;
        stdin.flush().await?;
        let resp = Self::read_rpc_response(&mut lines, 2).await;
        let _ = child.kill().await;
        resp
    }

    async fn read_rpc_response(
        lines: &mut tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
        expected_id: i64,
    ) -> Result<Value> {
        while let Some(line) = lines.next_line().await? {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(msg) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };
            if msg.get("id").and_then(Value::as_i64) != Some(expected_id) {
                continue;
            }
            if let Some(err) = msg.get("error") {
                let emsg = err
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("MCP JSON-RPC error");
                bail!("{emsg}");
            }
            return Ok(msg.get("result").cloned().unwrap_or_else(|| json!({})));
        }
        bail!("MCP server closed stdout before replying to request #{expected_id}")
    }

    async fn http_session(
        &self,
        url: &str,
        headers: &HashMap<String, String>,
        method: &str,
        params: Value,
    ) -> Result<Value> {
        let mut session_id: Option<String> = None;

        // 1. Send `initialize`
        let init_payload = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": { "name": "strata-agent-rs", "version": env!("CARGO_PKG_VERSION") }
            }
        });
        let mut init_req = self
            .http
            .post(url)
            .header("content-type", "application/json")
            .header("accept", "application/json, text/event-stream");
        for (k, v) in headers {
            init_req = init_req.header(k, v);
        }
        if let Ok(init_resp) = init_req.json(&init_payload).send().await {
            if let Some(sid) = init_resp
                .headers()
                .get("mcp-session-id")
                .and_then(|v| v.to_str().ok())
            {
                session_id = Some(sid.to_string());
            }
        }

        // 2. Send target JSON-RPC request
        let payload = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": method,
            "params": params,
        });
        let mut req = self
            .http
            .post(url)
            .header("content-type", "application/json")
            .header("accept", "application/json, text/event-stream");
        for (k, v) in headers {
            req = req.header(k, v);
        }
        if let Some(ref sid) = session_id {
            req = req.header("mcp-session-id", sid);
        }

        let resp = req
            .json(&payload)
            .send()
            .await
            .with_context(|| format!("Could not reach HTTP MCP server at {url}"))?;
        if !resp.status().is_success() {
            bail!("HTTP MCP server at {url} returned HTTP {}", resp.status());
        }
        let ct = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        let body_text = resp.text().await?;

        let parsed_msg = if ct.contains("event-stream") {
            let mut found = None;
            for line in body_text.lines() {
                if let Some(data) = line.trim().strip_prefix("data:") {
                    if let Ok(v) = serde_json::from_str::<Value>(data.trim()) {
                        if v.get("id").and_then(Value::as_i64) == Some(2) {
                            found = Some(v);
                            break;
                        }
                    }
                }
            }
            found.context("No JSON-RPC response found in MCP SSE stream")?
        } else {
            serde_json::from_str::<Value>(&body_text)
                .context("Invalid JSON response from HTTP MCP server")?
        };

        if let Some(err) = parsed_msg.get("error") {
            let emsg = err
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("MCP JSON-RPC error");
            bail!("{emsg}");
        }
        Ok(parsed_msg
            .get("result")
            .cloned()
            .unwrap_or_else(|| json!({})))
    }
}
