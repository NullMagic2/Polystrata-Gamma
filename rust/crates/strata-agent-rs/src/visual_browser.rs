//! CDP WebSocket Visual Automation Browser (`visual_browser.rs`).
//!
//! Replaces `app/host/server/visual-browser.mjs`, `visual-browser-snapshot.mjs`,
//! `visual-browser-tools.mjs`, and `agent/browser-probe.mjs`:
//! - Cross-platform browser discovery (Google Chrome, Chromium, Brave, Microsoft Edge) with
//!   Ubuntu Snap Chromium AppArmor storage path remapping (`~/snap/chromium/common/...`).
//! - Launches Chromium on a free `--remote-debugging-port=0`, reading `DevTools listening on ws://...`
//!   or `DevToolsActivePort`, and drives CDP over `tokio-tungstenite` WebSockets (`Page`, `Runtime`,
//!   `Input`, `DOM`, `Emulation`, `Network`, `Target.setDiscoverTargets` for multi-tab popups).
//! - Blocks navigation to `forbiddenPorts` and cloud metadata IPs while serving staged HTML preview
//!   pages via both `stage` lookup and an internal loopback stage HTTP listener.
//! - Streams viewport frames via `on_hub_event("browser-view", ...)` & `on_hub_event("browser-frame", ...)`.
//! - Builds interactive DOM snapshots with `@e1..@eN` / `[ref=e1]` selectors and WCAG design audits.
//! - Implements both `visual_browser_action(...)` and the agent's `browser_*` tools.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use futures_util::{SinkExt, StreamExt};
use parking_lot::Mutex;
use regex::Regex;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use strata_core::agent_api::HubEventFn;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio::process::{Child, Command};
use tokio::sync::{mpsc, oneshot, Mutex as AsyncMutex};
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use url::Url;
use uuid::Uuid;

use crate::mcp_client::kill_process_tree;
use crate::web::{SearchSource, WebClient};

const BLOCKED_HOSTS: &[&str] = &[
    "169.254.169.254",
    "100.100.100.200",
    "metadata.google.internal",
    "metadata.internal",
    "fd00:ec2::254",
];

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ViewportSpec {
    pub width: u32,
    pub height: u32,
    pub mobile: bool,
    pub preset: String,
}

impl ViewportSpec {
    pub fn from_preset(preset: &str) -> Self {
        match preset {
            "tablet" => Self {
                width: 820,
                height: 1080,
                mobile: true,
                preset: "tablet".to_string(),
            },
            "mobile" => Self {
                width: 390,
                height: 844,
                mobile: true,
                preset: "mobile".to_string(),
            },
            _ => Self {
                width: 1280,
                height: 800,
                mobile: false,
                preset: "desktop".to_string(),
            },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrowserInfo {
    pub found: bool,
    pub name: Option<String>,
    pub path: Option<String>,
}

/// Locate installed Chrome, Brave, Microsoft Edge, or Chromium across Linux, Windows, and macOS.
pub fn find_browser() -> BrowserInfo {
    if let Ok(override_path) = env::var("STRATA_BROWSER_PATH") {
        let p = Path::new(override_path.trim());
        if p.is_absolute() && p.is_file() {
            return BrowserInfo {
                found: true,
                name: Some("Chromium".to_string()),
                path: Some(p.to_string_lossy().into_owned()),
            };
        }
    }

    let mut candidates: Vec<(&str, PathBuf)> = Vec::new();
    if cfg!(windows) {
        for var in ["PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"] {
            if let Ok(root) = env::var(var) {
                let r = PathBuf::from(root);
                candidates.push((
                    "Google Chrome",
                    r.join(r"Google\Chrome\Application\chrome.exe"),
                ));
                candidates.push((
                    "Brave",
                    r.join(r"BraveSoftware\Brave-Browser\Application\brave.exe"),
                ));
                candidates.push((
                    "Microsoft Edge",
                    r.join(r"Microsoft\Edge\Application\msedge.exe"),
                ));
                candidates.push(("Chromium", r.join(r"Chromium\Application\chrome.exe")));
            }
        }
    } else if cfg!(target_os = "macos") {
        candidates.push((
            "Google Chrome",
            PathBuf::from("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
        ));
        candidates.push((
            "Brave",
            PathBuf::from("/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"),
        ));
        candidates.push((
            "Microsoft Edge",
            PathBuf::from("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
        ));
        candidates.push((
            "Chromium",
            PathBuf::from("/Applications/Chromium.app/Contents/MacOS/Chromium"),
        ));
    } else {
        for (name, p) in [
            ("Google Chrome", "/usr/bin/google-chrome"),
            ("Google Chrome", "/usr/bin/google-chrome-stable"),
            ("Google Chrome", "/opt/google/chrome/chrome"),
            ("Brave", "/usr/bin/brave-browser"),
            ("Brave", "/usr/bin/brave-browser-stable"),
            ("Brave", "/usr/bin/brave"),
            ("Microsoft Edge", "/usr/bin/microsoft-edge"),
            ("Microsoft Edge", "/usr/bin/microsoft-edge-stable"),
            ("Microsoft Edge", "/opt/microsoft/msedge/msedge"),
            ("Chromium", "/usr/bin/chromium"),
            ("Chromium", "/usr/bin/chromium-browser"),
            ("Chromium", "/usr/lib/chromium/chromium"),
            ("Chromium", "/usr/lib/chromium-browser/chromium-browser"),
            ("Chromium", "/usr/bin/ungoogled-chromium"),
            ("Chromium", "/snap/bin/chromium"),
            ("Vivaldi", "/usr/bin/vivaldi"),
            ("Vivaldi", "/usr/bin/vivaldi-stable"),
            ("Opera", "/usr/bin/opera"),
            ("Google Chrome", "/var/lib/flatpak/exports/bin/com.google.Chrome"),
            ("Brave", "/var/lib/flatpak/exports/bin/com.brave.Browser"),
            ("Microsoft Edge", "/var/lib/flatpak/exports/bin/com.microsoft.Edge"),
            ("Chromium", "/var/lib/flatpak/exports/bin/org.chromium.Chromium"),
        ] {
            candidates.push((name, PathBuf::from(p)));
        }
        let user_flatpak = strata_core::paths::home_dir().join(".local/share/flatpak/exports/bin");
        for (name, bin) in [
            ("Google Chrome", "com.google.Chrome"),
            ("Brave", "com.brave.Browser"),
            ("Microsoft Edge", "com.microsoft.Edge"),
            ("Chromium", "org.chromium.Chromium"),
        ] {
            candidates.push((name, user_flatpak.join(bin)));
        }
    }

    for (name, path) in candidates {
        if path.is_file() {
            return BrowserInfo {
                found: true,
                name: Some(name.to_string()),
                path: Some(path.to_string_lossy().into_owned()),
            };
        }
    }

    // Fallback PATH search
    if let Ok(path_env) = env::var("PATH") {
        let sep = if cfg!(windows) { ';' } else { ':' };
        let bins: &[(&str, &str)] = if cfg!(windows) {
            &[
                ("Google Chrome", "chrome.exe"),
                ("Brave", "brave.exe"),
                ("Microsoft Edge", "msedge.exe"),
            ]
        } else {
            &[
                ("Google Chrome", "google-chrome"),
                ("Brave", "brave-browser"),
                ("Microsoft Edge", "microsoft-edge"),
                ("Chromium", "chromium"),
                ("Chromium", "chromium-browser"),
                ("Vivaldi", "vivaldi"),
                ("Vivaldi", "vivaldi-stable"),
                ("Opera", "opera"),
            ]
        };
        for dir in path_env.split(sep).filter(|s| !s.is_empty()) {
            let base = Path::new(dir);
            for (label, bin) in bins {
                let candidate = base.join(bin);
                if candidate.is_file() {
                    return BrowserInfo {
                        found: true,
                        name: Some((*label).to_string()),
                        path: Some(candidate.to_string_lossy().into_owned()),
                    };
                }
            }
        }
    }

    BrowserInfo {
        found: false,
        name: None,
        path: None,
    }
}

/// Resolve profile & temp directories respecting Ubuntu Snap Chromium AppArmor constraints.
pub fn resolve_browser_storage_paths(
    browser_path: Option<&str>,
    configured_profile_dir: Option<&Path>,
) -> (Option<PathBuf>, PathBuf, bool) {
    let is_snap = cfg!(target_os = "linux")
        && browser_path
            .map(|p| p.contains("snap/bin/chromium") || p.contains("/snap/chromium/"))
            .unwrap_or(false);
    let home = strata_core::paths::home_dir();
    let temp = env::temp_dir();
    if !is_snap {
        return (
            configured_profile_dir.map(Path::to_path_buf),
            temp,
            false,
        );
    }
    let snap_common = home.join("snap").join("chromium").join("common");
    let Some(cfg_dir) = configured_profile_dir else {
        return (None, snap_common, true);
    };
    let blocked_by_snap = match cfg_dir.strip_prefix(&home) {
        Ok(rel) => rel
            .components()
            .next()
            .map(|c| c.as_os_str().to_string_lossy().starts_with('.'))
            .unwrap_or(true),
        Err(_) => true,
    };
    let profile = if blocked_by_snap {
        snap_common.join("polystrata-automation-profile")
    } else {
        cfg_dir.to_path_buf()
    };
    (Some(profile), snap_common, true)
}

fn read_devtools_port_file(profile_dir: &Path) -> Option<String> {
    let content = fs::read_to_string(profile_dir.join("DevToolsActivePort")).ok()?;
    let mut lines = content.lines();
    let port: u16 = lines.next()?.trim().parse().ok()?;
    let path = lines.next()?.trim();
    if port > 0 && path.starts_with("/devtools/browser/") {
        Some(format!("ws://127.0.0.1:{port}{path}"))
    } else {
        None
    }
}

fn prepare_persistent_profile(profile_dir: &Path) -> bool {
    let _ = fs::create_dir_all(profile_dir);
    let _ = fs::remove_file(profile_dir.join("DevToolsActivePort"));
    #[allow(unused_variables)]
    let lock_path = profile_dir.join("SingletonLock");

    #[cfg(unix)]
    {
        if let Ok(target) = fs::read_link(&lock_path) {
            let s = target.to_string_lossy();
            if let Some((_, pid_str)) = s.rsplit_once('-') {
                if let Ok(pid) = pid_str.parse::<i32>() {
                    let alive = pid > 1 && unsafe { libc::kill(pid, 0) == 0 };
                    if alive {
                        // Active browser holds lock; caller should use temp profile fallback
                        return false;
                    }
                }
            }
        }
    }

    for name in [
        "SingletonLock",
        "SingletonSocket",
        "SingletonCookie",
        "DevToolsActivePort",
    ] {
        let _ = fs::remove_file(profile_dir.join(name));
    }
    true
}

/// Validate target URL against SSRF, `forbiddenPorts`, internal host routes, and workspace boundary.
pub fn validate_browser_target(
    raw_url: &str,
    host_port: Option<u16>,
    forbidden_ports: &[u16],
    workspace_path: Option<&Path>,
) -> Result<(String, String, Option<PathBuf>)> {
    let input = raw_url.trim();
    if input.is_empty() {
        bail!("Provide a URL or HTML file path to open.");
    }

    let has_scheme = input
        .find(':')
        .map(|idx| {
            idx > 0
                && input[..idx]
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
        })
        .unwrap_or(false);

    if let Some(ws) = workspace_path {
        if !has_scheme && !input.starts_with("//") {
            if let Ok(root) = strata_core::paths::canonicalize_plain(ws) {
                let candidate = root.join(input);
                if candidate.exists() {
                    let real = strata_core::paths::canonicalize_plain(&candidate)?;
                    if !real.starts_with(&root) {
                        bail!("Browser access outside the current workspace folder is blocked.");
                    }
                    let file_url = Url::from_file_path(&real)
                        .map_err(|_| anyhow::anyhow!("Invalid file path"))?;
                    return Ok((file_url.to_string(), input.to_string(), Some(real)));
                }
            }
        }
    }

    let normalized = if has_scheme {
        input.to_string()
    } else {
        format!("https://{input}")
    };
    let parsed = Url::parse(&normalized).with_context(|| format!("Invalid browser URL: {input}"))?;

    if parsed.scheme() == "file" {
        let Some(ws) = workspace_path else {
            bail!("Local file:// URLs require an active workspace folder.");
        };
        let root = strata_core::paths::canonicalize_plain(ws)?;
        let target_path = parsed
            .to_file_path()
            .map_err(|_| anyhow::anyhow!("Invalid file:// URL"))?;
        let real = strata_core::paths::canonicalize_plain(&target_path).context("That local file does not exist.")?;
        if !real.starts_with(&root) {
            bail!("Browser file:// access outside the chat workspace folder is blocked.");
        }
        let rel = real
            .strip_prefix(&root)
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|_| parsed.path().to_string());
        return Ok((parsed.to_string(), rel, Some(real)));
    }

    if parsed.scheme() != "http" && parsed.scheme() != "https" {
        bail!(
            "Unsupported browser protocol '{}' (use https://, http://, or a workspace HTML file).",
            parsed.scheme()
        );
    }

    let host = parsed
        .host_str()
        .unwrap_or("")
        .trim_matches(['[', ']'])
        .to_ascii_lowercase();
    if BLOCKED_HOSTS.contains(&host.as_str()) || host.starts_with("169.254.") {
        bail!("Access to cloud metadata addresses is blocked.");
    }

    let is_loopback = matches!(host.as_str(), "127.0.0.1" | "localhost" | "::1");
    if is_loopback {
        let port = parsed
            .port_or_known_default()
            .unwrap_or(if parsed.scheme() == "https" { 443 } else { 80 });
        if forbidden_ports.contains(&port) {
            bail!("Access to internal PolyStrata engine or bridge ports is blocked.");
        }
        if let Some(hp) = host_port.filter(|&p| p > 0) {
            if port == hp && !parsed.path().starts_with("/api/visual-browser/stage/") {
                bail!("Access to PolyStrata internal API routes from the visual browser is blocked.");
            }
        }
    }

    let href = parsed.to_string();
    Ok((href.clone(), href, None))
}

// ---------------------------------------------------------------------------
// DOM Snapshot (`[ref=e1]` / `@e1`) & Design Audit Expressions
// ---------------------------------------------------------------------------

pub const SNAPSHOT_EXPRESSION: &str = r#"(() => {
  const clean = (s, max = 140) => String(s ?? '').replace(/\s+/g, ' ').trim().slice(0, max);
  const vw = window.innerWidth || document.documentElement.clientWidth || 1280;
  const vh = window.innerHeight || document.documentElement.clientHeight || 800;

  for (const old of document.querySelectorAll('[data-strata-ref]')) {
    old.removeAttribute('data-strata-ref');
  }

  const interactiveSelector = [
    'a[href]', 'button', 'input:not([type="hidden"])', 'textarea', 'select', 'summary',
    '[role="button"]', '[role="link"]', '[role="tab"]', '[role="menuitem"]',
    '[role="checkbox"]', '[role="switch"]', '[role="combobox"]', '[role="searchbox"]',
    '[contenteditable="true"]', '[onclick]'
  ].join(',');
  const landmarkSelector = 'h1, h2, h3, nav, header, main, section, article, form, footer, canvas, svg, img[alt]';

  const isVisible = (el) => {
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity || '1') < 0.03) return false;
    const r = el.getBoundingClientRect();
    return r.width >= 4 && r.height >= 4 && r.bottom > -vh * 2 && r.top < vh * 6;
  };

  const roleOf = (el) => {
    const explicit = el.getAttribute('role');
    if (explicit) return explicit;
    const tag = el.tagName.toLowerCase();
    if (tag === 'a') return 'link';
    if (tag === 'button') return 'button';
    if (tag === 'input') return el.getAttribute('type') || 'textbox';
    if (tag === 'textarea') return 'textbox';
    if (tag === 'select') return 'combobox';
    if (/^h[1-6]$/.test(tag)) return 'heading';
    return tag;
  };

  const labelOf = (el) => {
    const aria = el.getAttribute('aria-label');
    if (aria) return clean(aria);
    if (el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement) {
      if (el.placeholder) return clean(el.placeholder);
      if (el.value && el.type !== 'password') return clean(el.value);
    }
    if (el instanceof HTMLImageElement && el.alt) return clean(el.alt);
    const txt = clean(el.innerText || el.textContent || '');
    return txt || clean(el.getAttribute('title') || '') || el.tagName.toLowerCase();
  };

  const seen = new Set();
  const elements = [];
  let seq = 0;

  const pushCandidate = (el, interactive) => {
    if (seen.has(el) || elements.length >= 75 || !isVisible(el)) return;
    seen.add(el);
    const r = el.getBoundingClientRect();
    const ref = 'e' + (++seq);
    el.setAttribute('data-strata-ref', ref);
    const item = {
      ref,
      tag: el.tagName.toLowerCase(),
      role: roleOf(el),
      name: labelOf(el),
      interactive,
      inViewport: r.bottom > 0 && r.top < vh && r.right > 0 && r.left < vw,
      rect: {
        x: Math.round(r.left),
        y: Math.round(r.top),
        width: Math.round(r.width),
        height: Math.round(r.height),
      },
    };
    if (el instanceof HTMLAnchorElement && el.href) item.href = el.href.slice(0, 240);
    if ((el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement || el instanceof HTMLSelectElement) && el.type !== 'password') {
      if (el.value) item.value = clean(el.value, 100);
      if ('placeholder' in el && el.placeholder) item.placeholder = clean(el.placeholder, 80);
    }
    if ('disabled' in el && el.disabled) item.disabled = true;
    elements.push(item);
  };

  for (const el of document.querySelectorAll(interactiveSelector)) pushCandidate(el, true);
  for (const el of document.querySelectorAll(landmarkSelector)) {
    if (elements.length >= 75) break;
    pushCandidate(el, false);
  }

  return {
    title: clean(document.title, 180) || 'Untitled',
    url: String(location.href),
    viewport: {
      width: vw,
      height: vh,
      scrollX: Math.round(window.scrollX || 0),
      scrollY: Math.round(window.scrollY || 0),
      docWidth: Math.round(document.documentElement?.scrollWidth || vw),
      docHeight: Math.round(document.documentElement?.scrollHeight || vh),
    },
    elements,
    excerpt: clean(document.body?.innerText || '', 3600),
  };
})()"#;

pub const DESIGN_AUDIT_EXPRESSION: &str = r#"(() => {
  const vw = window.innerWidth || 1280;
  const vh = window.innerHeight || 800;
  const docW = Math.round(document.documentElement?.scrollWidth || vw);
  const docH = Math.round(document.documentElement?.scrollHeight || vh);
  const clean = (s, max = 90) => String(s ?? '').replace(/\s+/g, ' ').trim().slice(0, max);
  const issues = [];
  if (docW > vw + 2) {
    issues.push({
      kind: 'horizontal-overflow',
      severity: 'high',
      summary: 'Page overflows horizontally (' + docW + 'px wide in ' + vw + 'px viewport).',
      rect: { x: 0, y: 0, width: vw, height: Math.min(120, vh) },
    });
  }
  for (const img of document.querySelectorAll('img')) {
    if (img.complete && img.naturalWidth === 0) {
      const r = img.getBoundingClientRect();
      issues.push({
        kind: 'broken-image',
        severity: 'high',
        summary: 'Broken image: ' + clean(img.alt || img.src, 60),
        rect: { x: Math.round(r.left), y: Math.round(r.top), width: Math.max(24, Math.round(r.width)), height: Math.max(24, Math.round(r.height)) },
      });
    }
  }
  const bodyStyle = document.body ? window.getComputedStyle(document.body) : null;
  return {
    viewport: { width: vw, height: vh, docWidth: docW, docHeight: docH },
    palette: {
      bodyBg: bodyStyle?.backgroundColor || '',
      bodyColor: bodyStyle?.color || '',
      fontFamily: clean(bodyStyle?.fontFamily || '', 80),
    },
    issueCount: issues.length,
    issues,
  };
})()"#;

fn resolve_ref_expression(raw_ref: &str) -> String {
    let clean_ref: String = raw_ref
        .trim()
        .trim_start_matches('@')
        .trim_start_matches("ref=")
        .trim_matches(['[', ']'])
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect();
    format!(
        r#"(() => {{
  const el = document.querySelector('[data-strata-ref="{clean_ref}"]');
  if (!el) return null;
  el.scrollIntoView({{ block: 'nearest', inline: 'nearest', behavior: 'instant' }});
  const r = el.getBoundingClientRect();
  const label = (el.getAttribute('aria-label') || el.innerText || el.getAttribute('placeholder') || el.tagName || '').replace(/\s+/g, ' ').trim().slice(0, 64);
  return {{
    ref: '{clean_ref}',
    tag: el.tagName.toLowerCase(),
    type: el.getAttribute('type') || '',
    label,
    rect: {{ x: Math.round(r.left), y: Math.round(r.top), width: Math.round(r.width), height: Math.round(r.height) }},
    center: {{ x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2) }},
  }};
}})()"#
    )
}

pub fn format_snapshot_for_model(snap: &Value, console_errors: &[String]) -> String {
    let title = snap.get("title").and_then(Value::as_str).unwrap_or("Untitled");
    let url = snap.get("url").and_then(Value::as_str).unwrap_or("about:blank");
    let vp = snap.get("viewport").cloned().unwrap_or_else(|| json!({}));
    let vw = vp.get("width").and_then(Value::as_i64).unwrap_or(1280);
    let vh = vp.get("height").and_then(Value::as_i64).unwrap_or(800);
    let sy = vp.get("scrollY").and_then(Value::as_i64).unwrap_or(0);
    let dh = vp.get("docHeight").and_then(Value::as_i64).unwrap_or(vh);

    let mut lines = vec![
        format!("Page: {title}"),
        format!("URL: {url}"),
        format!("Viewport: {vw}x{vh} (scroll {sy}/{dh}px)"),
    ];
    if !console_errors.is_empty() {
        let recent: Vec<&str> = console_errors
            .iter()
            .rev()
            .take(4)
            .map(String::as_str)
            .collect();
        lines.push(format!(
            "Console errors ({}): {}",
            console_errors.len(),
            recent.join(" | ")
        ));
    }
    if let Some(elements) = snap.get("elements").and_then(Value::as_array) {
        if !elements.is_empty() {
            lines.push(String::new());
            lines.push(
                "Interactive & key elements (use ref like \"e1\" in click/hover/type/scroll):"
                    .to_string(),
            );
            for el in elements {
                let r = el.get("ref").and_then(Value::as_str).unwrap_or("e1");
                let role = el.get("role").and_then(Value::as_str).unwrap_or("element");
                let name = el.get("name").and_then(Value::as_str).unwrap_or("");
                let rect = el.get("rect").cloned().unwrap_or_else(|| json!({}));
                let rx = rect.get("x").and_then(Value::as_i64).unwrap_or(0);
                let ry = rect.get("y").and_then(Value::as_i64).unwrap_or(0);
                let rw = rect.get("width").and_then(Value::as_i64).unwrap_or(0);
                let rh = rect.get("height").and_then(Value::as_i64).unwrap_or(0);
                let mut parts = vec![format!("@{r} [ref={r}]"), role.to_string()];
                if !name.is_empty() {
                    parts.push(format!("\"{name}\""));
                }
                if let Some(href) = el.get("href").and_then(Value::as_str) {
                    parts.push(format!("-> {href}"));
                }
                parts.push(format!("({rx},{ry} {rw}x{rh})"));
                if el.get("inViewport").and_then(Value::as_bool) == Some(false) {
                    parts.push("[offscreen]".to_string());
                }
                lines.push(format!("  {}", parts.join(" ")));
            }
        }
    }
    if let Some(excerpt) = snap.get("excerpt").and_then(Value::as_str) {
        if !excerpt.is_empty() {
            let clipped: String = excerpt.chars().take(2400).collect();
            lines.push(String::new());
            lines.push("Visible text excerpt:".to_string());
            lines.push(clipped);
        }
    }
    lines.join("\n")
}

pub fn render_search_results_html(query: &str, sources: &[SearchSource]) -> String {
    let esc = |s: &str| -> String {
        s.replace('&', "&amp;")
            .replace('<', "&lt;")
            .replace('>', "&gt;")
            .replace('"', "&quot;")
    };
    let cards = if sources.is_empty() {
        format!(
            "<div class=\"empty\">No search results matched \"{}\".</div>",
            esc(query)
        )
    } else {
        sources
            .iter()
            .enumerate()
            .map(|(idx, s)| {
                let snip = s
                    .snippet
                    .as_ref()
                    .map(|p| format!("<p>{}</p>", esc(p)))
                    .unwrap_or_default();
                format!(
                    "<article class=\"result\"><div class=\"meta\">#{}</div><h2><a href=\"{}\">{}</a></h2>{}</article>",
                    idx + 1,
                    esc(&s.url),
                    esc(&s.title),
                    snip
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    };
    format!(
        "<!doctype html><html><head><meta charset=\"utf-8\"><title>{} — Web Search</title>\
         <style>body{{margin:0;padding:28px;font-family:system-ui,sans-serif;background:#f8fafc;color:#0f172a}}\
         main{{max-width:760px;margin:0 auto;display:flex;flex-direction:column;gap:12px}}\
         .result{{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:14px 18px}}\
         h2{{margin:4px 0 6px;font-size:16px}}h2 a{{color:#0284c7;text-decoration:none}}p{{margin:0;font-size:13.5px;color:#334155}}</style></head>\
         <body><main><h1>Search: {}</h1>{}</main></body></html>",
        esc(query),
        esc(query),
        cards
    )
}

pub fn extract_latest_html_from_history(history: &[Value], current_stage: Option<&str>) -> Option<String> {
    if let Some(s) = current_stage.filter(|h| !h.trim().is_empty()) {
        return Some(s.to_string());
    }
    static FENCE_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static DOC_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let fence_re = FENCE_RE.get_or_init(|| {
        Regex::new(r"(?is)```(?:html|htm)\s*\n(.*?)```").expect("html fence re")
    });
    let doc_re =
        DOC_RE.get_or_init(|| Regex::new(r"(?is)(<!doctype html.*?</html>)").expect("doc re"));

    for msg in history.iter().rev() {
        let text = match msg.get("content") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(arr)) => arr
                .iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        };
        if text.is_empty() {
            continue;
        }
        if let Some(last) = fence_re.captures_iter(&text).last() {
            let candidate = last[1].trim();
            if candidate.contains('<') {
                return Some(candidate.to_string());
            }
        }
        if let Some(raw) = doc_re.captures(&text) {
            return Some(raw[1].trim().to_string());
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Async CDP WebSocket Client
// ---------------------------------------------------------------------------

type EventCallback = Arc<dyn Fn(&str, Value) + Send + Sync + 'static>;

struct CdpClient {
    tx: mpsc::UnboundedSender<String>,
    pending: Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value>>>>>,
    seq: AtomicU64,
}

impl CdpClient {
    async fn connect(ws_url: &str, on_event: Option<EventCallback>) -> Result<Arc<Self>> {
        let (ws_stream, _) = connect_async(ws_url)
            .await
            .with_context(|| format!("Failed to connect CDP WebSocket at {ws_url}"))?;
        let (mut write, mut read) = ws_stream.split();
        let (tx, mut rx) = mpsc::unbounded_channel::<String>();
        let pending: Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value>>>>> =
            Arc::new(Mutex::new(HashMap::new()));

        let client = Arc::new(Self {
            tx,
            pending: pending.clone(),
            seq: AtomicU64::new(1),
        });

        tokio::spawn(async move {
            while let Some(msg) = rx.recv().await {
                if write.send(WsMessage::Text(msg.into())).await.is_err() {
                    break;
                }
            }
        });

        tokio::spawn(async move {
            while let Some(Ok(frame)) = read.next().await {
                let text = match frame {
                    WsMessage::Text(t) => t.to_string(),
                    WsMessage::Binary(b) => String::from_utf8_lossy(&b).into_owned(),
                    WsMessage::Close(_) => break,
                    _ => continue,
                };
                let Ok(val) = serde_json::from_str::<Value>(&text) else {
                    continue;
                };
                if let Some(id) = val.get("id").and_then(Value::as_u64) {
                    if let Some(waiter) = pending.lock().remove(&id) {
                        if let Some(err) = val.get("error") {
                            let msg = err
                                .get("message")
                                .and_then(Value::as_str)
                                .unwrap_or("CDP command failed");
                            let _ = waiter.send(Err(anyhow::anyhow!("{msg}")));
                        } else {
                            let _ = waiter
                                .send(Ok(val.get("result").cloned().unwrap_or_else(|| json!({}))));
                        }
                    }
                    continue;
                }
                if let Some(method) = val.get("method").and_then(Value::as_str) {
                    if let Some(ref cb) = on_event {
                        let params = val.get("params").cloned().unwrap_or_else(|| json!({}));
                        cb(method, params);
                    }
                }
            }
            let mut left = pending.lock();
            for (_, waiter) in left.drain() {
                let _ = waiter.send(Err(anyhow::anyhow!("CDP WebSocket closed")));
            }
        });

        Ok(client)
    }

    async fn call(&self, method: &str, params: Value, timeout_ms: u64) -> Result<Value> {
        let id = self.seq.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = oneshot::channel();
        self.pending.lock().insert(id, tx);
        let payload = json!({
            "id": id,
            "method": method,
            "params": params,
        })
        .to_string();
        if self.tx.send(payload).is_err() {
            self.pending.lock().remove(&id);
            bail!("Browser CDP connection is closed.");
        }
        match tokio::time::timeout(Duration::from_millis(timeout_ms), rx).await {
            Ok(Ok(res)) => res,
            Ok(Err(_)) => bail!("Browser CDP connection closed during {method}."),
            Err(_) => {
                self.pending.lock().remove(&id);
                bail!("Browser action timed out ({method}).");
            }
        }
    }

    fn fire_and_forget(&self, method: &str, params: Value) {
        let id = self.seq.fetch_add(1, Ordering::SeqCst);
        let payload = json!({
            "id": id,
            "method": method,
            "params": params,
        })
        .to_string();
        let _ = self.tx.send(payload);
    }
}

// ---------------------------------------------------------------------------
// Visual Browser Session & Manager
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct StagedPage {
    pub session_id: String,
    pub html: String,
    pub title: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TabEntry {
    pub id: String,
    pub title: String,
    pub url: String,
}

struct SessionSharedState {
    session_id: String,
    stage_token: String,
    active: bool,
    status: String,
    url: String,
    display_url: String,
    title: String,
    is_local_stage: bool,
    is_start_page: bool,
    persistent: bool,
    stage_html: Option<String>,
    viewport: ViewportSpec,
    cursor: Value,
    highlight: Option<Value>,
    tabs: Vec<TabEntry>,
    active_tab_id: Option<String>,
    steps: Vec<Value>,
    console_errors: Vec<String>,
    frame: Option<String>,
    frame_seq: u64,
    first_frame_emitted: bool,
    updated_at: u64,
}

impl SessionSharedState {
    fn to_public_view(&self, include_frame: bool) -> Value {
        let mut obj = json!({
            "sessionId": self.session_id,
            "active": self.active,
            "status": self.status,
            "url": self.url,
            "displayUrl": self.display_url,
            "title": self.title,
            "isLocalStage": self.is_local_stage,
            "isStartPage": self.is_start_page,
            "persistent": self.persistent,
            "nativeSignIn": null,
            "stageHtml": if self.is_local_stage { self.stage_html.clone() } else { None },
            "viewport": self.viewport,
            "cursor": self.cursor,
            "highlight": self.highlight,
            "tabs": self.tabs,
            "activeTabId": self.active_tab_id,
            "steps": self.steps,
            "consoleErrors": self.console_errors.iter().rev().take(6).cloned().collect::<Vec<_>>(),
            "updatedAt": self.updated_at,
        });
        if include_frame {
            if let Some(ref f) = self.frame {
                obj["frame"] = Value::String(f.clone());
            }
        }
        obj
    }

    fn add_step(&mut self, kind: &str, label: &str, detail: &str) {
        self.steps.push(json!({
            "id": &Uuid::new_v4().simple().to_string()[..8],
            "at": now_ms(),
            "kind": kind,
            "label": label,
            "detail": detail,
        }));
        if self.steps.len() > 20 {
            self.steps.remove(0);
        }
    }
}

struct BrowserSession {
    state: Arc<Mutex<SessionSharedState>>,
    browser_cdp: Arc<CdpClient>,
    page_cdp: Arc<Mutex<Arc<CdpClient>>>,
    cdp_ws_origin: String,
    child: Child,
    profile_dir: PathBuf,
    is_temp_profile: bool,
}

struct NativeSignInProcess {
    session_id: String,
    child: Child,
    return_url: Option<String>,
    browser_name: String,
    started_at: u64,
}

pub struct VisualBrowserManager {
    persistent_profile_dir: PathBuf,
    on_hub_event: HubEventFn,
    web: Arc<WebClient>,
    http: Client,
    sessions: AsyncMutex<HashMap<String, BrowserSession>>,
    native_signin: AsyncMutex<Option<NativeSignInProcess>>,
    stage_pages: Arc<Mutex<HashMap<String, StagedPage>>>,
    internal_stage_port: AsyncMutex<Option<u16>>,
}

impl VisualBrowserManager {
    pub fn new(data_dir: &Path, on_hub_event: HubEventFn, web: Arc<WebClient>) -> Self {
        let persistent_profile_dir = data_dir.join("automation-browser-profile");
        let http = Client::builder()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap_or_else(|_| Client::new());
        Self {
            persistent_profile_dir,
            on_hub_event,
            web,
            http,
            sessions: AsyncMutex::new(HashMap::new()),
            native_signin: AsyncMutex::new(None),
            stage_pages: Arc::new(Mutex::new(HashMap::new())),
            internal_stage_port: AsyncMutex::new(None),
        }
    }

    fn emit_view(&self, state: &Mutex<SessionSharedState>, include_frame: bool) {
        let view = {
            let mut st = state.lock();
            st.updated_at = now_ms();
            if include_frame && st.frame.is_some() {
                st.first_frame_emitted = true;
            }
            st.to_public_view(include_frame)
        };
        (self.on_hub_event)("browser-view", view);
    }

    pub fn get_stage_page(&self, token: &str) -> Option<StagedPage> {
        self.stage_pages.lock().get(token).cloned()
    }

    async fn ensure_internal_stage_server(&self) -> Result<u16> {
        let mut guard = self.internal_stage_port.lock().await;
        if let Some(port) = *guard {
            return Ok(port);
        }
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let port = listener.local_addr()?.port();
        let pages = self.stage_pages.clone();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let pages = pages.clone();
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 4096];
                    let Ok(n) = socket.read(&mut buf).await else {
                        return;
                    };
                    if n == 0 {
                        return;
                    }
                    let req_line = String::from_utf8_lossy(&buf[..n]);
                    let path = req_line
                        .lines()
                        .next()
                        .and_then(|l| l.split_whitespace().nth(1))
                        .unwrap_or("/");
                    let clean_path = path.split('?').next().unwrap_or(path);
                    let token = clean_path
                        .strip_prefix("/api/visual-browser/stage/")
                        .unwrap_or("");
                    let page_opt = { pages.lock().get(token).cloned() };
                    if let Some(page) = page_opt {
                        let body = page.html.into_bytes();
                        let header = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = socket.write_all(header.as_bytes()).await;
                        let _ = socket.write_all(&body).await;
                    } else {
                        let resp = b"HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nNot Found";
                        let _ = socket.write_all(resp).await;
                    }
                });
            }
        });
        *guard = Some(port);
        Ok(port)
    }

    async fn stage_url_for(
        &self,
        stage_token: &str,
        title: &str,
        host_port: Option<u16>,
    ) -> Result<String> {
        let port = match host_port.filter(|&p| p > 0) {
            Some(hp) => hp,
            None => self.ensure_internal_stage_server().await?,
        };
        Ok(format!(
            "http://127.0.0.1:{port}/api/visual-browser/stage/{stage_token}?t={}#{}",
            now_ms(),
            urlencoding::encode(title)
        ))
    }

    async fn attach_page_target(
        on_hub_event: HubEventFn,
        cdp_ws_origin: &str,
        target_id: &str,
        state: Arc<Mutex<SessionSharedState>>,
    ) -> Result<Arc<CdpClient>> {
        let page_ws_url = format!("{cdp_ws_origin}/devtools/page/{target_id}");
        let state_for_events = state.clone();
        let hub_for_events = on_hub_event.clone();
        let tid_owned = target_id.to_string();
        let client_slot: Arc<Mutex<Option<Arc<CdpClient>>>> = Arc::new(Mutex::new(None));
        let slot_for_events = client_slot.clone();

        let page_cdp = CdpClient::connect(
            &page_ws_url,
            Some(Arc::new(move |method, params| {
                match method {
                    "Page.screencastFrame" => {
                        if let Some(sid_num) = params.get("sessionId").and_then(Value::as_i64) {
                            if let Some(ref c) = *slot_for_events.lock() {
                                c.fire_and_forget(
                                    "Page.screencastFrameAck",
                                    json!({ "sessionId": sid_num }),
                                );
                            }
                        }
                        if let Some(b64) = params.get("data").and_then(Value::as_str) {
                            let data_url = format!("data:image/jpeg;base64,{b64}");
                            let (emit_full, payload) = {
                                let mut st = state_for_events.lock();
                                st.frame = Some(data_url.clone());
                                st.frame_seq += 1;
                                st.updated_at = now_ms();
                                if !st.first_frame_emitted {
                                    st.first_frame_emitted = true;
                                    (true, st.to_public_view(true))
                                } else {
                                    (
                                        false,
                                        json!({
                                            "sessionId": st.session_id,
                                            "frame": data_url,
                                            "seq": st.frame_seq,
                                        }),
                                    )
                                }
                            };
                            if emit_full {
                                hub_for_events("browser-view", payload);
                            } else {
                                hub_for_events("browser-frame", payload);
                            }
                        }
                    }
                    "Runtime.consoleAPICalled" => {
                        if params.get("type").and_then(Value::as_str) == Some("error") {
                            if let Some(args) = params.get("args").and_then(Value::as_array) {
                                let msg = args
                                    .iter()
                                    .filter_map(|a| {
                                        a.get("value")
                                            .or_else(|| a.get("description"))
                                            .and_then(Value::as_str)
                                    })
                                    .collect::<Vec<_>>()
                                    .join(" ");
                                if !msg.is_empty() {
                                    let mut st = state_for_events.lock();
                                    let clipped: String = msg.chars().take(220).collect();
                                    st.console_errors.push(clipped);
                                    if st.console_errors.len() > 20 {
                                        st.console_errors.remove(0);
                                    }
                                }
                            }
                        }
                    }
                    "Runtime.exceptionThrown" => {
                        let desc = params
                            .get("exceptionDetails")
                            .and_then(|d| {
                                d.get("exception")
                                    .and_then(|e| e.get("description"))
                                    .or_else(|| d.get("text"))
                            })
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        if !desc.is_empty() {
                            let line = desc.lines().next().unwrap_or(desc);
                            let clipped: String = line.chars().take(220).collect();
                            let mut st = state_for_events.lock();
                            st.console_errors.push(clipped);
                            if st.console_errors.len() > 20 {
                                st.console_errors.remove(0);
                            }
                        }
                    }
                    "Page.frameNavigated" => {
                        if let Some(frame) = params.get("frame") {
                            if frame.get("parentId").is_none() {
                                if let Some(furl) = frame.get("url").and_then(Value::as_str) {
                                    let mut maybe_view = None;
                                    {
                                        let mut st = state_for_events.lock();
                                        if let Some(tab) =
                                            st.tabs.iter_mut().find(|t| t.id == tid_owned)
                                        {
                                            tab.url = furl.to_string();
                                        }
                                        if !st.is_local_stage
                                            && furl != "about:blank"
                                            && !furl.contains("/api/visual-browser/stage/")
                                            && !furl.starts_with("data:text/html")
                                            && st.url != furl
                                        {
                                            st.url = furl.to_string();
                                            st.display_url = furl.to_string();
                                            st.updated_at = now_ms();
                                            maybe_view = Some(st.to_public_view(false));
                                        }
                                    }
                                    if let Some(v) = maybe_view {
                                        hub_for_events("browser-view", v);
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            })),
        )
        .await?;

        *client_slot.lock() = Some(page_cdp.clone());
        let vp = state.lock().viewport.clone();

        page_cdp.call("Page.enable", json!({}), 10_000).await?;
        page_cdp.call("Runtime.enable", json!({}), 10_000).await?;
        page_cdp.call("DOM.enable", json!({}), 10_000).await?;
        let _ = page_cdp.call("Network.enable", json!({}), 5_000).await;
        let _ = page_cdp.call("Page.bringToFront", json!({}), 5_000).await;
        page_cdp
            .call(
                "Emulation.setDeviceMetricsOverride",
                json!({
                    "width": vp.width,
                    "height": vp.height,
                    "deviceScaleFactor": 1,
                    "mobile": vp.mobile,
                }),
                10_000,
            )
            .await?;
        let _ = page_cdp
            .call(
                "Page.startScreencast",
                json!({
                    "format": "jpeg",
                    "quality": 68,
                    "maxWidth": vp.width.max(320),
                    "maxHeight": vp.height.max(320),
                    "everyNthFrame": 1,
                }),
                5_000,
            )
            .await;

        state.lock().active_tab_id = Some(target_id.to_string());
        Ok(page_cdp)
    }

    async fn ensure_session_locked<'a>(
        &'a self,
        sessions: &'a mut HashMap<String, BrowserSession>,
        session_id: &str,
    ) -> Result<&'a mut BrowserSession> {
        if self.native_signin.lock().await.is_some() {
            bail!("A native browser window is currently open for sign-in. Close that window when done so the Automation Browser can reconnect.");
        }
        let sid = if session_id.trim().is_empty() {
            "default".to_string()
        } else {
            session_id.trim().to_string()
        };
        if sessions.contains_key(&sid) {
            return Ok(sessions.get_mut(&sid).expect("checked contains_key"));
        }

        // Evict oldest session if >= 2 active
        if sessions.len() >= 2 {
            let oldest_key = sessions
                .iter()
                .min_by_key(|(_, s)| s.state.lock().updated_at)
                .map(|(k, _)| k.clone());
            if let Some(k) = oldest_key {
                if let Some(old) = sessions.remove(&k) {
                    self.shutdown_session(old, true).await;
                }
            }
        }

        let found = find_browser();
        let Some(browser_path) = found.path.as_deref() else {
            bail!("No Chrome, Brave, Microsoft Edge, or Chromium browser was found on this computer.");
        };

        let (persistent_opt, temp_base, _) =
            resolve_browser_storage_paths(Some(browser_path), Some(&self.persistent_profile_dir));
        let (profile_dir, is_temp) = match persistent_opt {
            Some(ref pdir) if sessions.is_empty() && prepare_persistent_profile(pdir) => {
                (pdir.clone(), false)
            }
            _ => {
                fs::create_dir_all(&temp_base)?;
                let tmp = temp_base.join(format!(
                    "strata-vbrowser-{}",
                    &Uuid::new_v4().simple().to_string()[..12]
                ));
                fs::create_dir_all(&tmp)?;
                (tmp, true)
            }
        };

        let vp = ViewportSpec::from_preset("desktop");
        let spawn_attempt = |no_sandbox: bool| -> Result<Child> {
            let mut args = vec![
                "--headless=new".to_string(),
                "--remote-debugging-port=0".to_string(),
                "--remote-allow-origins=*".to_string(),
                format!("--user-data-dir={}", profile_dir.display()),
                format!("--window-size={},{}", vp.width, vp.height),
                "--no-first-run".to_string(),
                "--no-default-browser-check".to_string(),
                "--disable-background-networking".to_string(),
                "--disable-background-timer-throttling".to_string(),
                "--disable-renderer-backgrounding".to_string(),
                "--disable-sync".to_string(),
                "--disable-extensions".to_string(),
                "--disable-default-apps".to_string(),
                "--disable-popup-blocking".to_string(),
                "--mute-audio".to_string(),
                "--hide-scrollbars".to_string(),
                "--disable-gpu-sandbox".to_string(),
            ];
            if no_sandbox {
                args.push("--no-sandbox".to_string());
                args.push("--disable-setuid-sandbox".to_string());
                args.push("--disable-dev-shm-usage".to_string());
            }
            if !is_temp && cfg!(target_os = "linux") {
                args.push("--password-store=basic".to_string());
            }
            args.push("about:blank".to_string());

            let mut cmd = Command::new(browser_path);
            cmd.args(&args)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .kill_on_drop(true);
            #[cfg(windows)]
            {
                cmd.creation_flags(0x0800_0000);
            }
            cmd.spawn()
                .with_context(|| format!("Failed to launch browser at {browser_path}"))
        };

        let mut launched: Option<(Child, String)> = None;
        for no_sandbox in if cfg!(target_os = "linux") {
            vec![false, true]
        } else {
            vec![false]
        } {
            let _ = fs::remove_file(profile_dir.join("DevToolsActivePort"));
            let mut child = spawn_attempt(no_sandbox)?;
            let stderr = child.stderr.take().context("missing browser stderr")?;
            let (ws_tx, mut ws_rx) = mpsc::unbounded_channel::<String>();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    if let Some(idx) = line.find("ws://127.0.0.1:") {
                        let ws = line[idx..].trim().to_string();
                        let _ = ws_tx.send(ws);
                    }
                }
            });

            let mut browser_ws_url = None;
            let mut exited_early = false;
            let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
            while tokio::time::Instant::now() < deadline {
                if let Ok(ws) = ws_rx.try_recv() {
                    browser_ws_url = Some(ws);
                    break;
                }
                if let Some(ws) = read_devtools_port_file(&profile_dir) {
                    browser_ws_url = Some(ws);
                    break;
                }
                if let Ok(Some(_)) = child.try_wait() {
                    exited_early = true;
                    break;
                }
                tokio::time::sleep(Duration::from_millis(80)).await;
            }
            if let Some(ws) = browser_ws_url {
                launched = Some((child, ws));
                break;
            }
            kill_process_tree(child.id());
            let _ = child.kill().await;
            if !exited_early {
                break;
            }
        }
        let Some((child, browser_ws_url)) = launched else {
            bail!("Browser did not open its DevTools port in time.");
        };

        let parsed_ws = Url::parse(&browser_ws_url)?;
        let host_port_str = format!(
            "{}:{}",
            parsed_ws.host_str().unwrap_or("127.0.0.1"),
            parsed_ws.port().unwrap_or(9222)
        );
        let cdp_ws_origin = format!("ws://{host_port_str}");
        let cdp_http_origin = format!("http://{host_port_str}");

        // Discover initial page target
        let mut initial_target_id = None;
        let mut initial_tabs = Vec::new();
        for _ in 0..25 {
            if let Ok(resp) = self
                .http
                .get(format!("{cdp_http_origin}/json/list"))
                .send()
                .await
            {
                if let Ok(list) = resp.json::<Vec<Value>>().await {
                    for item in list {
                        if item.get("type").and_then(Value::as_str) == Some("page") {
                            if let Some(id) = item.get("id").and_then(Value::as_str) {
                                if initial_target_id.is_none() {
                                    initial_target_id = Some(id.to_string());
                                }
                                initial_tabs.push(TabEntry {
                                    id: id.to_string(),
                                    title: item
                                        .get("title")
                                        .and_then(Value::as_str)
                                        .unwrap_or("New tab")
                                        .to_string(),
                                    url: item
                                        .get("url")
                                        .and_then(Value::as_str)
                                        .unwrap_or("about:blank")
                                        .to_string(),
                                });
                            }
                        }
                    }
                    if initial_target_id.is_some() {
                        break;
                    }
                }
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        let target_id = if let Some(id) = initial_target_id {
            id
        } else {
            let resp = self
                .http
                .put(format!("{cdp_http_origin}/json/new?about:blank"))
                .send()
                .await?;
            let created: Value = resp.json().await?;
            let id = created
                .get("id")
                .and_then(Value::as_str)
                .context("CDP /json/new returned no target id")?
                .to_string();
            initial_tabs.push(TabEntry {
                id: id.clone(),
                title: "New tab".to_string(),
                url: "about:blank".to_string(),
            });
            id
        };

        let stage_token = Uuid::new_v4().simple().to_string();
        let state = Arc::new(Mutex::new(SessionSharedState {
            session_id: sid.clone(),
            stage_token,
            active: true,
            status: "browsing".to_string(),
            url: "about:blank".to_string(),
            display_url: String::new(),
            title: "Automation Browser".to_string(),
            is_local_stage: false,
            is_start_page: false,
            persistent: !is_temp,
            stage_html: None,
            viewport: vp,
            cursor: json!({ "x": 640, "y": 360, "visible": false, "label": null, "clicking": false, "clickSeq": 0 }),
            highlight: None,
            tabs: initial_tabs,
            active_tab_id: Some(target_id.clone()),
            steps: Vec::new(),
            console_errors: Vec::new(),
            frame: None,
            frame_seq: 0,
            first_frame_emitted: false,
            updated_at: now_ms(),
        }));

        let page_cdp = Self::attach_page_target(
            self.on_hub_event.clone(),
            &cdp_ws_origin,
            &target_id,
            state.clone(),
        )
        .await?;
        let page_cdp_slot = Arc::new(Mutex::new(page_cdp));

        // Browser-level CDP connection for `Target.setDiscoverTargets` multi-tab popup tracking
        let state_for_browser = state.clone();
        let hub_for_browser = self.on_hub_event.clone();
        let page_slot_for_popup = page_cdp_slot.clone();
        let ws_origin_for_popup = cdp_ws_origin.clone();
        let browser_cdp = CdpClient::connect(
            &browser_ws_url,
            Some(Arc::new(move |method, params| {
                match method {
                    "Target.targetCreated" => {
                        if let Some(info) = params.get("targetInfo") {
                            if info.get("type").and_then(Value::as_str) == Some("page") {
                                if let Some(tid) = info.get("targetId").and_then(Value::as_str) {
                                    let is_new = {
                                        let mut st = state_for_browser.lock();
                                        if st.tabs.iter().any(|t| t.id == tid) {
                                            false
                                        } else {
                                            st.tabs.push(TabEntry {
                                                id: tid.to_string(),
                                                title: info
                                                    .get("title")
                                                    .and_then(Value::as_str)
                                                    .unwrap_or("New tab")
                                                    .to_string(),
                                                url: info
                                                    .get("url")
                                                    .and_then(Value::as_str)
                                                    .unwrap_or("")
                                                    .to_string(),
                                            });
                                            true
                                        }
                                    };
                                    if is_new {
                                        let tid_str = tid.to_string();
                                        let hub_cb = hub_for_browser.clone();
                                        let ws_orig = ws_origin_for_popup.clone();
                                        let st_arc = state_for_browser.clone();
                                        let slot_arc = page_slot_for_popup.clone();
                                        tokio::spawn(async move {
                                            if let Ok(new_page) = Self::attach_page_target(
                                                hub_cb.clone(),
                                                &ws_orig,
                                                &tid_str,
                                                st_arc.clone(),
                                            )
                                            .await
                                            {
                                                *slot_arc.lock() = new_page;
                                                let v = st_arc.lock().to_public_view(false);
                                                hub_cb("browser-view", v);
                                            }
                                        });
                                    }
                                }
                            }
                        }
                    }
                    "Target.targetInfoChanged" => {
                        if let Some(info) = params.get("targetInfo") {
                            if info.get("type").and_then(Value::as_str) == Some("page") {
                                if let Some(tid) = info.get("targetId").and_then(Value::as_str) {
                                    let mut st = state_for_browser.lock();
                                    if let Some(tab) = st.tabs.iter_mut().find(|t| t.id == tid) {
                                        if let Some(u) = info.get("url").and_then(Value::as_str) {
                                            tab.url = u.to_string();
                                        }
                                        if let Some(t) = info.get("title").and_then(Value::as_str) {
                                            tab.title = t.to_string();
                                        }
                                    }
                                }
                            }
                        }
                    }
                    "Target.targetDestroyed" => {
                        if let Some(tid) = params.get("targetId").and_then(Value::as_str) {
                            let mut st = state_for_browser.lock();
                            st.tabs.retain(|t| t.id != tid);
                        }
                    }
                    _ => {}
                }
            })),
        )
        .await?;
        let _ = browser_cdp
            .call("Target.setDiscoverTargets", json!({ "discover": true }), 5_000)
            .await;

        sessions.insert(
            sid.clone(),
            BrowserSession {
                state,
                browser_cdp,
                page_cdp: page_cdp_slot,
                cdp_ws_origin,
                child,
                profile_dir,
                is_temp_profile: is_temp,
            },
        );
        Ok(sessions.get_mut(&sid).expect("inserted browser session"))
    }

    async fn shutdown_session(&self, mut sess: BrowserSession, silent: bool) {
        self.stage_pages
            .lock()
            .remove(&sess.state.lock().stage_token);
        let _ = sess.browser_cdp.call("Browser.close", json!({}), 800).await;
        kill_process_tree(sess.child.id());
        let _ = sess.child.kill().await;
        if sess.is_temp_profile {
            let _ = fs::remove_dir_all(&sess.profile_dir);
        } else {
            let _ = fs::remove_file(sess.profile_dir.join("DevToolsActivePort"));
        }
        if !silent {
            {
                let mut st = sess.state.lock();
                st.active = false;
                st.status = "idle".to_string();
                st.highlight = None;
            }
            self.emit_view(&sess.state, false);
        }
    }

    async fn evaluate_js(page: &CdpClient, expression: &str) -> Result<Value> {
        let res = page
            .call(
                "Runtime.evaluate",
                json!({
                    "expression": expression,
                    "returnByValue": true,
                    "awaitPromise": true,
                }),
                15_000,
            )
            .await?;
        if let Some(exc) = res.get("exceptionDetails") {
            let txt = exc
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or("Script evaluation error in browser.");
            bail!("{txt}");
        }
        Ok(res
            .get("result")
            .and_then(|r| r.get("value"))
            .cloned()
            .unwrap_or(Value::Null))
    }

    async fn wait_for_load(page: &CdpClient, timeout_ms: u64) {
        let start = tokio::time::Instant::now();
        tokio::time::sleep(Duration::from_millis(120)).await;
        while start.elapsed() < Duration::from_millis(timeout_ms) {
            if let Ok(Value::String(state)) =
                Self::evaluate_js(page, "document.readyState").await
            {
                if state == "complete" || state == "interactive" {
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(120)).await;
        }
        tokio::time::sleep(Duration::from_millis(150)).await;
    }

    async fn capture_screenshot(sess: &BrowserSession) -> Option<String> {
        let page = sess.page_cdp.lock().clone();
        if let Ok(shot) = page
            .call(
                "Page.captureScreenshot",
                json!({ "format": "jpeg", "quality": 78 }),
                8_000,
            )
            .await
        {
            if let Some(data) = shot.get("data").and_then(Value::as_str) {
                let data_url = format!("data:image/jpeg;base64,{data}");
                sess.state.lock().frame = Some(data_url.clone());
                return Some(data_url);
            }
        }
        sess.state.lock().frame.clone()
    }

    async fn take_snapshot(&self, sess: &BrowserSession) -> Result<Value> {
        let page = sess.page_cdp.lock().clone();
        let snap = Self::evaluate_js(&page, SNAPSHOT_EXPRESSION).await?;
        {
            let mut st = sess.state.lock();
            if let Some(t) = snap.get("title").and_then(Value::as_str) {
                if !t.is_empty() {
                    st.title = t.to_string();
                }
            }
            if !st.is_local_stage {
                if let Some(u) = snap.get("url").and_then(Value::as_str) {
                    if !u.is_empty() {
                        st.url = u.to_string();
                        st.display_url = u.to_string();
                    }
                }
            }
        }
        let _ = Self::capture_screenshot(sess).await;
        self.emit_view(&sess.state, true);
        Ok(snap)
    }

    async fn resolve_target(
        page: &CdpClient,
        ref_id: Option<&str>,
        x: Option<f64>,
        y: Option<f64>,
    ) -> Result<Value> {
        if let Some(r) = ref_id.filter(|s| !s.trim().is_empty()) {
            let info = Self::evaluate_js(page, &resolve_ref_expression(r)).await?;
            if info.is_null() {
                bail!("Element @{r} is no longer on the page. Call browser_snapshot to refresh refs.");
            }
            return Ok(info);
        }
        if let (Some(px), Some(py)) = (x, y) {
            let rx = px.round() as i64;
            let ry = py.round() as i64;
            return Ok(json!({
                "ref": null,
                "tag": "point",
                "type": "",
                "label": format!("({rx}, {ry})"),
                "rect": { "x": rx - 14, "y": ry - 14, "width": 28, "height": 28 },
                "center": { "x": rx, "y": ry },
            }));
        }
        bail!("Provide either an element `ref` (e.g. \"e2\") from browser_snapshot or `x` and `y` coordinates.");
    }

    async fn move_cursor_and_highlight(
        &self,
        sess: &BrowserSession,
        target: &Value,
        label: &str,
        tone: &str,
    ) -> (i64, i64) {
        let (cx, cy) = {
            let mut st = sess.state.lock();
            let vw = st.viewport.width as i64;
            let vh = st.viewport.height as i64;
            let tx = target
                .get("center")
                .and_then(|c| c.get("x"))
                .and_then(Value::as_i64)
                .unwrap_or(vw / 2)
                .clamp(4, (vw - 4).max(4));
            let ty = target
                .get("center")
                .and_then(|c| c.get("y"))
                .and_then(Value::as_i64)
                .unwrap_or(vh / 2)
                .clamp(4, (vh - 4).max(4));
            st.cursor = json!({
                "x": tx,
                "y": ty,
                "visible": true,
                "label": label,
                "clicking": false,
                "clickSeq": st.cursor.get("clickSeq").and_then(Value::as_u64).unwrap_or(0),
            });
            if let Some(rect) = target.get("rect").and_then(Value::as_object) {
                let mut hl = rect.clone();
                hl.insert("label".to_string(), Value::String(label.to_string()));
                hl.insert("tone".to_string(), Value::String(tone.to_string()));
                st.highlight = Some(Value::Object(hl));
            }
            (tx, ty)
        };
        self.emit_view(&sess.state, false);
        let page = sess.page_cdp.lock().clone();
        let _ = page
            .call(
                "Input.dispatchMouseEvent",
                json!({ "type": "mouseMoved", "x": cx, "y": cy, "button": "none" }),
                3_000,
            )
            .await;
        (cx, cy)
    }

    fn key_spec(key: &str) -> Value {
        match key {
            "Enter" => json!({ "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13, "text": "\r" }),
            "Tab" => json!({ "key": "Tab", "code": "Tab", "windowsVirtualKeyCode": 9 }),
            "Escape" => json!({ "key": "Escape", "code": "Escape", "windowsVirtualKeyCode": 27 }),
            "Backspace" => json!({ "key": "Backspace", "code": "Backspace", "windowsVirtualKeyCode": 8 }),
            "Delete" => json!({ "key": "Delete", "code": "Delete", "windowsVirtualKeyCode": 46 }),
            "Home" => json!({ "key": "Home", "code": "Home", "windowsVirtualKeyCode": 36 }),
            "End" => json!({ "key": "End", "code": "End", "windowsVirtualKeyCode": 35 }),
            "ArrowDown" => json!({ "key": "ArrowDown", "code": "ArrowDown", "windowsVirtualKeyCode": 40 }),
            "ArrowUp" => json!({ "key": "ArrowUp", "code": "ArrowUp", "windowsVirtualKeyCode": 38 }),
            "ArrowLeft" => json!({ "key": "ArrowLeft", "code": "ArrowLeft", "windowsVirtualKeyCode": 37 }),
            "ArrowRight" => json!({ "key": "ArrowRight", "code": "ArrowRight", "windowsVirtualKeyCode": 39 }),
            "PageDown" => json!({ "key": "PageDown", "code": "PageDown", "windowsVirtualKeyCode": 34 }),
            "PageUp" => json!({ "key": "PageUp", "code": "PageUp", "windowsVirtualKeyCode": 33 }),
            "Space" | " " => json!({ "key": " ", "code": "Space", "windowsVirtualKeyCode": 32, "text": " " }),
            other => {
                let vk = if other.len() == 1 {
                    i64::from(other.to_ascii_uppercase().as_bytes()[0])
                } else {
                    0
                };
                let mut obj = json!({
                    "key": other,
                    "code": other,
                    "windowsVirtualKeyCode": vk,
                });
                if other.chars().count() == 1 {
                    obj["text"] = Value::String(other.to_string());
                }
                obj
            }
        }
    }

    async fn open_stage_html(
        &self,
        sess: &BrowserSession,
        html: &str,
        title: &str,
        file_path: Option<&str>,
        host_port: Option<u16>,
    ) -> Result<Value> {
        let stage_token = sess.state.lock().stage_token.clone();
        self.stage_pages.lock().insert(
            stage_token.clone(),
            StagedPage {
                session_id: sess.state.lock().session_id.clone(),
                html: html.to_string(),
                title: title.to_string(),
            },
        );
        let stage_url = self.stage_url_for(&stage_token, title, host_port).await?;
        {
            let mut st = sess.state.lock();
            st.is_local_stage = true;
            st.is_start_page = false;
            st.stage_html = Some(html.to_string());
            st.display_url = file_path
                .map(ToString::to_string)
                .unwrap_or_else(|| format!("{title}.html"));
            st.title = title.to_string();
            st.url = stage_url.clone();
            st.status = "browsing".to_string();
            st.console_errors.clear();
            st.highlight = None;
            let disp = st.display_url.clone();
            st.add_step("open", "Loaded HTML preview", &disp);
        }
        self.emit_view(&sess.state, false);
        let page = sess.page_cdp.lock().clone();
        page.call("Page.navigate", json!({ "url": stage_url }), 25_000)
            .await?;
        Self::wait_for_load(&page, 5_000).await;
        self.take_snapshot(sess).await
    }

    /// Execute one `browser_*` tool call for the agent or `/api/visual-browser/call`.
    pub async fn execute_tool(
        &self,
        session_id: &str,
        raw_name: &str,
        args: &Value,
        workspace_path: Option<&Path>,
        mode: &str,
        history: &[Value],
        tools_settings: &Value,
        host_port: Option<u16>,
        forbidden_ports: &[u16],
    ) -> Result<Value> {
        let name = raw_name
            .strip_prefix("mcp__strata-visual-browser__")
            .or_else(|| raw_name.strip_prefix("mcp__browser__"))
            .unwrap_or(raw_name);

        let mut sessions = self.sessions.lock().await;
        let sess = self.ensure_session_locked(&mut sessions, session_id).await?;

        match name {
            "browser_search" => {
                let query = args
                    .get("query")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                if query.is_empty() {
                    bail!("Provide a search query.");
                }
                sess.state
                    .lock()
                    .add_step("search", &format!("Searching \"{query}\""), "");
                self.emit_view(&sess.state, false);

                let found = self.web.search(query, 8, tools_settings).await?;
                let html = render_search_results_html(query, &found.sources);
                let stage_token = sess.state.lock().stage_token.clone();
                self.stage_pages.lock().insert(
                    stage_token.clone(),
                    StagedPage {
                        session_id: sess.state.lock().session_id.clone(),
                        html,
                        title: format!("{query} — Web Search"),
                    },
                );
                let stage_url = self.stage_url_for(&stage_token, query, host_port).await?;
                {
                    let mut st = sess.state.lock();
                    st.is_local_stage = false;
                    st.stage_html = None;
                    st.display_url = format!("search://{query}");
                    st.title = format!("{query} — Web Search");
                    st.console_errors.clear();
                }
                let page = sess.page_cdp.lock().clone();
                page.call("Page.navigate", json!({ "url": stage_url }), 25_000)
                    .await?;
                Self::wait_for_load(&page, 4_000).await;
                let snap = self.take_snapshot(sess).await?;
                let text = format_snapshot_for_model(&snap, &sess.state.lock().console_errors);
                Ok(json!({
                    "query": query,
                    "sources": found.sources,
                    "snapshot": snap,
                    "text": text,
                    "frame": sess.state.lock().frame,
                }))
            }
            "browser_open" | "browser_navigate" | "open" => {
                if let Some(html) = args
                    .get("html")
                    .and_then(Value::as_str)
                    .filter(|h| !h.trim().is_empty())
                {
                    let title = args
                        .get("title")
                        .and_then(Value::as_str)
                        .unwrap_or("HTML Design");
                    let snap = self
                        .open_stage_html(sess, html, title, None, host_port)
                        .await?;
                    let text =
                        format_snapshot_for_model(&snap, &sess.state.lock().console_errors);
                    return Ok(json!({ "snapshot": snap, "text": text, "frame": sess.state.lock().frame }));
                }
                let raw_url = args.get("url").and_then(Value::as_str).unwrap_or("").trim();
                if raw_url == "current_html" || raw_url.is_empty() {
                    let cur_stage = sess.state.lock().stage_html.clone();
                    let Some(latest_html) =
                        extract_latest_html_from_history(history, cur_stage.as_deref())
                    else {
                        bail!("No HTML page was found in this conversation yet. Pass `url` or `html`, or use `browser_update_html` to create one.");
                    };
                    let title = args
                        .get("title")
                        .and_then(Value::as_str)
                        .unwrap_or("Current HTML Design");
                    let snap = self
                        .open_stage_html(sess, &latest_html, title, None, host_port)
                        .await?;
                    let text =
                        format_snapshot_for_model(&snap, &sess.state.lock().console_errors);
                    return Ok(json!({ "snapshot": snap, "text": text, "frame": sess.state.lock().frame }));
                }
                if raw_url.eq_ignore_ascii_case("current")
                    || raw_url.eq_ignore_ascii_case("current_page")
                {
                    let has_page = {
                        let st = sess.state.lock();
                        !st.url.is_empty() && st.url != "about:blank" && !st.is_start_page
                    };
                    if !has_page {
                        bail!("No website is open in the Automation Browser yet. Pass a URL to open first.");
                    }
                    let snap = self.take_snapshot(sess).await?;
                    let text =
                        format_snapshot_for_model(&snap, &sess.state.lock().console_errors);
                    return Ok(json!({ "snapshot": snap, "text": text, "frame": sess.state.lock().frame }));
                }

                // Local workspace HTML file -> stage directly
                if let Some(ws) = workspace_path {
                    if !raw_url.starts_with("http://") && !raw_url.starts_with("https://") {
                        if let Ok(root) = strata_core::paths::canonicalize_plain(ws) {
                            let candidate = root.join(raw_url);
                            if let Ok(real) = strata_core::paths::canonicalize_plain(&candidate) {
                                let ext = real
                                    .extension()
                                    .and_then(|e| e.to_str())
                                    .unwrap_or("")
                                    .to_ascii_lowercase();
                                if real.starts_with(&root) && (ext == "html" || ext == "htm") {
                                    let file_html = fs::read_to_string(&real)?;
                                    let title = args
                                        .get("title")
                                        .and_then(Value::as_str)
                                        .unwrap_or(raw_url);
                                    let snap = self
                                        .open_stage_html(
                                            sess,
                                            &file_html,
                                            title,
                                            Some(raw_url),
                                            host_port,
                                        )
                                        .await?;
                                    let text = format_snapshot_for_model(
                                        &snap,
                                        &sess.state.lock().console_errors,
                                    );
                                    return Ok(json!({ "snapshot": snap, "text": text, "frame": sess.state.lock().frame }));
                                }
                            }
                        }
                    }
                }

                let (checked_url, display_url, _) =
                    validate_browser_target(raw_url, host_port, forbidden_ports, workspace_path)?;
                {
                    let mut st = sess.state.lock();
                    st.is_local_stage = false;
                    st.is_start_page = false;
                    st.stage_html = None;
                    st.url = checked_url.clone();
                    st.display_url = display_url.clone();
                    st.status = "browsing".to_string();
                    st.console_errors.clear();
                    st.highlight = None;
                    st.add_step("open", &format!("Opening {display_url}"), "");
                }
                self.emit_view(&sess.state, false);
                let page = sess.page_cdp.lock().clone();
                page.call("Page.navigate", json!({ "url": checked_url }), 45_000)
                    .await?;
                Self::wait_for_load(&page, 8_000).await;
                let snap = self.take_snapshot(sess).await?;
                let text = format_snapshot_for_model(&snap, &sess.state.lock().console_errors);
                Ok(json!({ "snapshot": snap, "text": text, "frame": sess.state.lock().frame }))
            }
            "browser_snapshot" | "snapshot" => {
                let snap = self.take_snapshot(sess).await?;
                let text = format_snapshot_for_model(&snap, &sess.state.lock().console_errors);
                Ok(json!({ "snapshot": snap, "text": text, "frame": sess.state.lock().frame }))
            }
            "browser_hover" | "hover" => {
                let page = sess.page_cdp.lock().clone();
                let target = Self::resolve_target(
                    &page,
                    args.get("ref").and_then(Value::as_str),
                    args.get("x").and_then(Value::as_f64),
                    args.get("y").and_then(Value::as_f64),
                )
                .await?;
                let lbl = target
                    .get("label")
                    .and_then(Value::as_str)
                    .unwrap_or("element");
                sess.state
                    .lock()
                    .add_step("hover", &format!("Checking \"{lbl}\""), "");
                self.move_cursor_and_highlight(sess, &target, &format!("Checking {lbl}"), "inspect")
                    .await;
                let snap = self.take_snapshot(sess).await?;
                let text = format_snapshot_for_model(&snap, &sess.state.lock().console_errors);
                Ok(json!({ "snapshot": snap, "text": text, "frame": sess.state.lock().frame }))
            }
            "browser_click" | "click" => {
                let page = sess.page_cdp.lock().clone();
                let target = Self::resolve_target(
                    &page,
                    args.get("ref").and_then(Value::as_str),
                    args.get("x").and_then(Value::as_f64),
                    args.get("y").and_then(Value::as_f64),
                )
                .await?;
                let tag = target.get("tag").and_then(Value::as_str).unwrap_or("");
                let itype = target.get("type").and_then(Value::as_str).unwrap_or("");
                if mode == "plan"
                    && (tag == "button" || itype == "submit")
                    && !sess.state.lock().is_local_stage
                {
                    bail!("Plan (read-only) mode blocks submitting external buttons or forms.");
                }
                let lbl = target
                    .get("label")
                    .and_then(Value::as_str)
                    .unwrap_or("element");
                sess.state
                    .lock()
                    .add_step("click", &format!("Clicking \"{lbl}\""), "");
                let (cx, cy) = self
                    .move_cursor_and_highlight(sess, &target, &format!("Clicking {lbl}"), "inspect")
                    .await;
                {
                    let mut st = sess.state.lock();
                    let seq = st
                        .cursor
                        .get("clickSeq")
                        .and_then(Value::as_u64)
                        .unwrap_or(0)
                        + 1;
                    st.cursor["clicking"] = Value::Bool(true);
                    st.cursor["clickSeq"] = json!(seq);
                }
                self.emit_view(&sess.state, false);
                page.call(
                    "Input.dispatchMouseEvent",
                    json!({ "type": "mousePressed", "x": cx, "y": cy, "button": "left", "clickCount": 1 }),
                    5_000,
                )
                .await?;
                tokio::time::sleep(Duration::from_millis(60)).await;
                page.call(
                    "Input.dispatchMouseEvent",
                    json!({ "type": "mouseReleased", "x": cx, "y": cy, "button": "left", "clickCount": 1 }),
                    5_000,
                )
                .await?;
                sess.state.lock().cursor["clicking"] = Value::Bool(false);
                Self::wait_for_load(&page, 3_500).await;
                let snap = self.take_snapshot(sess).await?;
                let text = format_snapshot_for_model(&snap, &sess.state.lock().console_errors);
                Ok(json!({ "snapshot": snap, "text": text, "frame": sess.state.lock().frame }))
            }
            "browser_type" | "browser_fill_form" | "fill" | "type" => {
                if mode == "plan" && !sess.state.lock().is_local_stage {
                    bail!("Plan (read-only) mode blocks typing into external web forms.");
                }
                let page = sess.page_cdp.lock().clone();
                let target = Self::resolve_target(
                    &page,
                    args.get("ref").and_then(Value::as_str),
                    None,
                    None,
                )
                .await?;
                if target.get("type").and_then(Value::as_str) == Some("password") {
                    bail!("Typing into password fields is blocked for safety.");
                }
                let text_to_type = args.get("text").and_then(Value::as_str).unwrap_or("");
                let submit = args.get("submit").and_then(Value::as_bool).unwrap_or(false);
                let (cx, cy) = self
                    .move_cursor_and_highlight(sess, &target, "Typing", "inspect")
                    .await;
                page.call(
                    "Input.dispatchMouseEvent",
                    json!({ "type": "mousePressed", "x": cx, "y": cy, "button": "left", "clickCount": 1 }),
                    5_000,
                )
                .await?;
                page.call(
                    "Input.dispatchMouseEvent",
                    json!({ "type": "mouseReleased", "x": cx, "y": cy, "button": "left", "clickCount": 1 }),
                    5_000,
                )
                .await?;
                if let Some(clean_ref) = target.get("ref").and_then(Value::as_str) {
                    let clear_js = format!(
                        r#"(() => {{ const el = document.querySelector('[data-strata-ref="{clean_ref}"]'); if (el && ('value' in el)) {{ el.focus(); el.value = ''; el.dispatchEvent(new Event('input', {{ bubbles: true }})); }} }})()"#
                    );
                    let _ = Self::evaluate_js(&page, &clear_js).await;
                }
                page.call("Input.insertText", json!({ "text": text_to_type }), 5_000)
                    .await?;
                if submit {
                    let enter = Self::key_spec("Enter");
                    let mut down = enter.clone();
                    down["type"] = json!("keyDown");
                    let mut up = enter;
                    up["type"] = json!("keyUp");
                    let _ = page.call("Input.dispatchKeyEvent", down, 5_000).await;
                    let _ = page.call("Input.dispatchKeyEvent", up, 5_000).await;
                    Self::wait_for_load(&page, 4_000).await;
                }
                let snap = self.take_snapshot(sess).await?;
                let text = format_snapshot_for_model(&snap, &sess.state.lock().console_errors);
                Ok(json!({ "snapshot": snap, "text": text, "frame": sess.state.lock().frame }))
            }
            "browser_press" | "browser_press_key" | "press" => {
                let key = args.get("key").and_then(Value::as_str).unwrap_or("Enter");
                let spec = Self::key_spec(key);
                let page = sess.page_cdp.lock().clone();
                let mut down = spec.clone();
                down["type"] = json!("keyDown");
                let mut up = spec;
                up["type"] = json!("keyUp");
                page.call("Input.dispatchKeyEvent", down, 5_000).await?;
                page.call("Input.dispatchKeyEvent", up, 5_000).await?;
                tokio::time::sleep(Duration::from_millis(160)).await;
                let snap = self.take_snapshot(sess).await?;
                let text = format_snapshot_for_model(&snap, &sess.state.lock().console_errors);
                Ok(json!({ "snapshot": snap, "text": text, "frame": sess.state.lock().frame }))
            }
            "browser_scroll" | "scroll" => {
                let page = sess.page_cdp.lock().clone();
                if let Some(r) = args
                    .get("ref")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    let target = Self::resolve_target(&page, Some(r), None, None).await?;
                    self.move_cursor_and_highlight(sess, &target, &format!("Scrolled to @{r}"), "inspect")
                        .await;
                } else {
                    let direction = args
                        .get("direction")
                        .and_then(Value::as_str)
                        .unwrap_or("down");
                    let amount = args
                        .get("amount")
                        .and_then(Value::as_f64)
                        .unwrap_or(520.0)
                        .abs();
                    let dy = match direction {
                        "up" => -amount,
                        "top" => -999_999.0,
                        "bottom" => 999_999.0,
                        _ => amount,
                    };
                    let _ = Self::evaluate_js(
                        &page,
                        &format!("window.scrollBy({{ top: {dy}, behavior: 'instant' }})"),
                    )
                    .await;
                    tokio::time::sleep(Duration::from_millis(150)).await;
                }
                let snap = self.take_snapshot(sess).await?;
                let text = format_snapshot_for_model(&snap, &sess.state.lock().console_errors);
                Ok(json!({ "snapshot": snap, "text": text, "frame": sess.state.lock().frame }))
            }
            "browser_set_viewport" => {
                let preset = args
                    .get("preset")
                    .and_then(Value::as_str)
                    .unwrap_or("desktop");
                let vp = ViewportSpec::from_preset(preset);
                sess.state.lock().viewport = vp.clone();
                let page = sess.page_cdp.lock().clone();
                page.call(
                    "Emulation.setDeviceMetricsOverride",
                    json!({
                        "width": vp.width,
                        "height": vp.height,
                        "deviceScaleFactor": 1,
                        "mobile": vp.mobile,
                    }),
                    8_000,
                )
                .await?;
                tokio::time::sleep(Duration::from_millis(120)).await;
                let snap = self.take_snapshot(sess).await?;
                let text = format_snapshot_for_model(&snap, &sess.state.lock().console_errors);
                Ok(json!({ "snapshot": snap, "text": text, "frame": sess.state.lock().frame }))
            }
            "browser_inspect_design" => {
                let page = sess.page_cdp.lock().clone();
                let _ = Self::evaluate_js(&page, SNAPSHOT_EXPRESSION).await;
                let audit = Self::evaluate_js(&page, DESIGN_AUDIT_EXPRESSION).await?;
                let _ = Self::capture_screenshot(sess).await;
                self.emit_view(&sess.state, true);

                let issues = audit
                    .get("issues")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                let vp = audit.get("viewport").cloned().unwrap_or_else(|| json!({}));
                let mut lines = vec![format!(
                    "Design & Layout Audit ({}x{}, document {}x{}px)",
                    vp.get("width").and_then(Value::as_i64).unwrap_or(1280),
                    vp.get("height").and_then(Value::as_i64).unwrap_or(800),
                    vp.get("docWidth").and_then(Value::as_i64).unwrap_or(1280),
                    vp.get("docHeight").and_then(Value::as_i64).unwrap_or(800),
                )];
                if issues.is_empty() {
                    lines.push(
                        "Automated checks: 0 contrast, overflow, clipping, or broken-image issues detected."
                            .to_string(),
                    );
                } else {
                    lines.push(format!("Detected {} layout/design issue(s):", issues.len()));
                    for iss in &issues {
                        let sev = iss
                            .get("severity")
                            .and_then(Value::as_str)
                            .unwrap_or("medium")
                            .to_ascii_uppercase();
                        let sum = iss.get("summary").and_then(Value::as_str).unwrap_or("");
                        lines.push(format!("  - [{sev}] {sum}"));
                    }
                }
                let frame = sess.state.lock().frame.clone();
                Ok(json!({
                    "audit": audit,
                    "frame": frame,
                    "llmFrame": frame,
                    "text": lines.join("\n"),
                }))
            }
            "browser_update_html" => {
                let html = args.get("html").and_then(Value::as_str).unwrap_or("");
                if html.trim().is_empty() {
                    bail!("Provide the updated HTML content.");
                }
                let title = args
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or("Improved Design");
                let mut saved_rel: Option<String> = None;
                if let (Some(fp), Some(ws)) = (
                    args.get("filePath").and_then(Value::as_str),
                    workspace_path,
                ) {
                    if mode != "plan" && !fp.trim().is_empty() {
                        if let Ok(root) = strata_core::paths::canonicalize_plain(ws) {
                            let full = root.join(fp.trim());
                            if let Some(parent) = full.parent() {
                                if let Ok(real_parent) = strata_core::paths::canonicalize_plain(parent) {
                                    if real_parent.starts_with(&root) {
                                        fs::write(&full, html)?;
                                        saved_rel = Some(fp.trim().to_string());
                                    }
                                }
                            }
                        }
                    }
                }
                let snap = self
                    .open_stage_html(sess, html, title, saved_rel.as_deref(), host_port)
                    .await?;
                let page = sess.page_cdp.lock().clone();
                let audit = Self::evaluate_js(&page, DESIGN_AUDIT_EXPRESSION).await?;
                let _ = Self::capture_screenshot(sess).await;
                self.emit_view(&sess.state, true);
                let snap_text =
                    format_snapshot_for_model(&snap, &sess.state.lock().console_errors);
                let saved_note = saved_rel
                    .as_ref()
                    .map(|s| format!(" -> {s}"))
                    .unwrap_or_default();
                let text = format!(
                    "Live HTML updated in sidebar ({title}{saved_note}).\n\n{snap_text}"
                );
                Ok(json!({
                    "snapshot": snap,
                    "audit": audit,
                    "savedFile": saved_rel,
                    "frame": sess.state.lock().frame,
                    "text": text,
                }))
            }
            other => bail!("Unknown visual browser tool: {other}"),
        }
    }

    fn render_automation_start_html() -> &'static str {
        r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Automation Browser</title>
<style>
  :root { color-scheme: light dark; }
  * { box-sizing: border-box; }
  body {
    margin: 0; min-height: 100vh; display: flex; align-items: center; justify-content: center;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: #0f172a; color: #e2e8f0; padding: 32px;
  }
  @media (prefers-color-scheme: light) {
    body { background: #f8fafc; color: #0f172a; }
    .card { background: #ffffff; border-color: #e2e8f0; box-shadow: 0 12px 32px rgba(15, 23, 42, 0.08); }
    .muted { color: #475569; }
    .step { background: #f1f5f9; border-color: #e2e8f0; }
    .badge { background: #e0f2fe; color: #0369a1; }
  }
  .card {
    max-width: 540px; width: 100%; padding: 32px; border-radius: 18px;
    border: 1px solid rgba(148, 163, 184, 0.22); background: rgba(30, 41, 59, 0.85);
    box-shadow: 0 18px 44px rgba(0, 0, 0, 0.35);
  }
  .badge {
    display: inline-block; font-size: 12px; font-weight: 600; padding: 4px 10px;
    border-radius: 999px; background: rgba(56, 189, 248, 0.16); color: #38bdf8; margin-bottom: 14px;
  }
  h1 { margin: 0 0 10px; font-size: 24px; font-weight: 650; letter-spacing: -0.02em; }
  p { margin: 0 0 22px; font-size: 15px; line-height: 1.55; }
  .muted { color: #94a3b8; }
  .steps { display: grid; gap: 10px; }
  .step {
    padding: 12px 14px; border-radius: 12px; border: 1px solid rgba(148, 163, 184, 0.16);
    background: rgba(15, 23, 42, 0.55); font-size: 14px; line-height: 1.45;
  }
  .step strong { display: block; margin-bottom: 2px; font-weight: 600; }
</style>
</head>
<body>
  <main class="card">
    <span class="badge">Persistent Session</span>
    <h1>Automation Browser</h1>
    <p class="muted">Sign in to your websites here so the assistant can inspect pages and act on your behalf. Cookies and logins stay saved on this computer.</p>
    <div class="steps">
      <div class="step"><strong>1. Enter a URL above</strong>Type any web address into the address bar and press Enter.</div>
      <div class="step"><strong>2. Sign in yourself</strong>Click and type directly here — or click <em>Sign in</em> in the top bar to open a real browser window for Google, passkeys, and 2FA.</div>
      <div class="step"><strong>3. Ask the assistant to continue</strong>Tell the assistant in chat to read or act on the page you opened.</div>
    </div>
  </main>
</body>
</html>"#
    }

    async fn sync_page_metadata(sess: &BrowserSession) {
        let page = sess.page_cdp.lock().clone();
        if let Ok(meta) = Self::evaluate_js(
            &page,
            "({ url: location.href, title: document.title || '' })",
        )
        .await
        {
            let mut st = sess.state.lock();
            if !st.is_local_stage && !st.is_start_page {
                if let Some(u) = meta.get("url").and_then(Value::as_str) {
                    if !u.is_empty() && !u.starts_with("data:text/html") {
                        st.url = u.to_string();
                        st.display_url = u.to_string();
                        if let Some(active_id) = st.active_tab_id.clone() {
                            if let Some(tab) = st.tabs.iter_mut().find(|t| t.id == active_id) {
                                tab.url = u.to_string();
                            }
                        }
                    }
                }
                if let Some(t) = meta.get("title").and_then(Value::as_str) {
                    if !t.is_empty() {
                        st.title = t.to_string();
                        if let Some(active_id) = st.active_tab_id.clone() {
                            if let Some(tab) = st.tabs.iter_mut().find(|t| t.id == active_id) {
                                tab.title = t.to_string();
                            }
                        }
                    }
                }
            }
        }
    }

    async fn sync_tabs_from_cdp(&self, sess: &BrowserSession) {
        let http_origin = sess.cdp_ws_origin.replacen("ws://", "http://", 1);
        if let Ok(resp) = self.http.get(format!("{http_origin}/json/list")).send().await {
            if let Ok(list) = resp.json::<Vec<Value>>().await {
                let mut tabs = Vec::new();
                for item in list {
                    if item.get("type").and_then(Value::as_str) == Some("page") {
                        if let Some(id) = item.get("id").and_then(Value::as_str) {
                            tabs.push(TabEntry {
                                id: id.to_string(),
                                title: item
                                    .get("title")
                                    .and_then(Value::as_str)
                                    .unwrap_or("New tab")
                                    .to_string(),
                                url: item
                                    .get("url")
                                    .and_then(Value::as_str)
                                    .unwrap_or("about:blank")
                                    .to_string(),
                            });
                        }
                    }
                }
                if !tabs.is_empty() {
                    sess.state.lock().tabs = tabs;
                }
            }
        }
    }

    /// Dispatch `AgentBackend::visual_browser_action(action, payload)` from `strata-host-rs`.
    pub async fn handle_action(&self, action: &str, payload: Value) -> Result<Value> {
        let sid = payload
            .get("sessionId")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let host_port = payload
            .get("hostPort")
            .and_then(Value::as_u64)
            .map(|p| p as u16);
        let forbidden_ports: Vec<u16> = payload
            .get("forbiddenPorts")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_u64().map(|p| p as u16))
                    .collect()
            })
            .unwrap_or_default();
        let ws_path_opt = payload
            .get("workspacePath")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from);

        match action {
            "available" => Ok(serde_json::to_value(find_browser())?),
            "stage" => {
                let token = payload
                    .get("id")
                    .or_else(|| payload.get("token"))
                    .or_else(|| payload.get("stageToken"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if let Some(page) = self.get_stage_page(token) {
                    Ok(json!({
                        "html": page.html,
                        "title": page.title,
                        "sessionId": page.session_id,
                    }))
                } else {
                    bail!("No staged preview page.");
                }
            }
            "state" => {
                if let Some(ns) = self.native_signin.lock().await.as_ref() {
                    if sid.is_empty() || sid == ns.session_id {
                        return Ok(json!({
                            "state": Self::native_signin_view(ns),
                            "available": find_browser(),
                        }));
                    }
                }
                let sessions = self.sessions.lock().await;
                let state_val = if !sid.is_empty() {
                    sessions.get(&sid).map(|s| s.state.lock().to_public_view(true))
                } else {
                    None
                };
                Ok(json!({
                    "state": state_val,
                    "available": find_browser(),
                }))
            }
            "open" => {
                if sid.is_empty() {
                    bail!("Missing sessionId.");
                }
                let raw_url = payload
                    .get("url")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                let mut sessions = self.sessions.lock().await;
                let sess = self.ensure_session_locked(&mut sessions, &sid).await?;
                if !raw_url.is_empty() {
                    let (checked_url, display_url, _) = validate_browser_target(
                        raw_url,
                        host_port,
                        &forbidden_ports,
                        ws_path_opt.as_deref(),
                    )?;
                    {
                        let mut st = sess.state.lock();
                        st.is_local_stage = false;
                        st.is_start_page = false;
                        st.stage_html = None;
                        st.url = checked_url.clone();
                        st.display_url = display_url;
                        st.status = "browsing".to_string();
                        st.console_errors.clear();
                        st.highlight = None;
                    }
                    let page = sess.page_cdp.lock().clone();
                    page.call("Page.navigate", json!({ "url": checked_url }), 45_000)
                        .await?;
                    Self::wait_for_load(&page, 9_000).await;
                    Self::sync_page_metadata(sess).await;
                } else {
                    let needs_start = {
                        let st = sess.state.lock();
                        st.url == "about:blank" || st.frame.is_none()
                    };
                    if needs_start {
                        let start_data_url = format!(
                            "data:text/html;charset=utf-8,{}",
                            urlencoding::encode(Self::render_automation_start_html())
                        );
                        {
                            let mut st = sess.state.lock();
                            st.is_local_stage = false;
                            st.is_start_page = true;
                            st.stage_html = None;
                            st.url = "about:blank".to_string();
                            st.display_url = String::new();
                            st.title = "Automation Browser".to_string();
                            st.status = "browsing".to_string();
                            st.highlight = None;
                        }
                        let page = sess.page_cdp.lock().clone();
                        let _ = page
                            .call("Page.navigate", json!({ "url": start_data_url }), 10_000)
                            .await;
                        Self::wait_for_load(&page, 4_000).await;
                    }
                }
                self.sync_tabs_from_cdp(sess).await;
                let _ = Self::capture_screenshot(sess).await;
                self.emit_view(&sess.state, true);
                let view = sess.state.lock().to_public_view(true);
                Ok(json!({ "state": view }))
            }
            "native-signin" => {
                if sid.is_empty() {
                    bail!("Missing sessionId.");
                }
                let found = find_browser();
                let Some(browser_path) = found.path.as_deref() else {
                    bail!("No Chrome, Brave, Microsoft Edge, or Chromium browser was found on this computer.");
                };
                let browser_name = found.name.unwrap_or_else(|| "Chrome".to_string());
                let raw_url = payload
                    .get("url")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                let target_url = if !raw_url.is_empty() {
                    validate_browser_target(
                        raw_url,
                        host_port,
                        &forbidden_ports,
                        ws_path_opt.as_deref(),
                    )?
                    .0
                } else {
                    "https://accounts.google.com".to_string()
                };

                // Close headless sessions first so profile lock is released
                {
                    let mut sessions = self.sessions.lock().await;
                    let drained: Vec<_> = sessions.drain().map(|(_, s)| s).collect();
                    for s in drained {
                        self.shutdown_session(s, true).await;
                    }
                }

                let (persistent_opt, _, _) = resolve_browser_storage_paths(
                    Some(browser_path),
                    Some(&self.persistent_profile_dir),
                );
                let pdir = persistent_opt.unwrap_or_else(|| self.persistent_profile_dir.clone());
                let _ = prepare_persistent_profile(&pdir);

                let mut args = vec![
                    format!("--user-data-dir={}", pdir.display()),
                    "--no-first-run".to_string(),
                    "--no-default-browser-check".to_string(),
                ];
                if cfg!(target_os = "linux") {
                    args.push("--password-store=basic".to_string());
                }
                args.push(target_url.clone());

                let child = Command::new(browser_path)
                    .args(&args)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()?;

                let ns = NativeSignInProcess {
                    session_id: sid,
                    child,
                    return_url: Some(target_url),
                    browser_name,
                    started_at: now_ms(),
                };
                let view = Self::native_signin_view(&ns);
                *self.native_signin.lock().await = Some(ns);
                (self.on_hub_event)("browser-view", view.clone());
                Ok(json!({ "state": view }))
            }
            "native-signin-finish" => {
                let return_url = {
                    let mut guard = self.native_signin.lock().await;
                    if let Some(mut ns) = guard.take() {
                        kill_process_tree(ns.child.id());
                        let _ = ns.child.kill().await;
                        ns.return_url
                    } else {
                        None
                    }
                };
                tokio::time::sleep(Duration::from_millis(180)).await;
                let target_sid = if sid.is_empty() {
                    "default".to_string()
                } else {
                    sid
                };
                Box::pin(self.handle_action(
                    "open",
                    json!({
                        "sessionId": target_sid,
                        "url": return_url,
                    }),
                ))
                .await
            }
            "clear-profile" => {
                {
                    let mut guard = self.native_signin.lock().await;
                    if let Some(mut ns) = guard.take() {
                        kill_process_tree(ns.child.id());
                        let _ = ns.child.kill().await;
                    }
                }
                {
                    let mut sessions = self.sessions.lock().await;
                    let drained: Vec<_> = sessions.drain().map(|(_, s)| s).collect();
                    for s in drained {
                        self.shutdown_session(s, false).await;
                    }
                }
                let _ = fs::remove_dir_all(&self.persistent_profile_dir);
                Ok(json!({ "cleared": true }))
            }
            "viewport" => {
                if sid.is_empty() {
                    bail!("Missing sessionId.");
                }
                let preset = payload
                    .get("preset")
                    .and_then(Value::as_str)
                    .unwrap_or("desktop");
                let out = self
                    .execute_tool(
                        &sid,
                        "browser_set_viewport",
                        &json!({ "preset": preset }),
                        ws_path_opt.as_deref(),
                        "manual",
                        &[],
                        &json!({}),
                        host_port,
                        &forbidden_ports,
                    )
                    .await?;
                let sessions = self.sessions.lock().await;
                let state_val = sessions
                    .get(&sid)
                    .map(|s| s.state.lock().to_public_view(true));
                Ok(json!({
                    "state": state_val,
                    "snapshot": out.get("snapshot").cloned().unwrap_or(Value::Null),
                }))
            }
            "interact" => {
                if sid.is_empty() {
                    bail!("Missing sessionId.");
                }
                let mut sessions = self.sessions.lock().await;
                let Some(sess) = sessions.get_mut(&sid) else {
                    bail!("No active browser session to interact with.");
                };
                let page = sess.page_cdp.lock().clone();
                let itype = payload
                    .get("type")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                let x = payload.get("x").and_then(Value::as_f64).unwrap_or(0.0).round() as i64;
                let y = payload.get("y").and_then(Value::as_f64).unwrap_or(0.0).round() as i64;
                let modifiers = payload
                    .get("modifiers")
                    .and_then(Value::as_i64)
                    .unwrap_or(0)
                    .clamp(0, 15);
                let button = match payload.get("button").and_then(Value::as_str) {
                    Some("middle") => "middle",
                    Some("right") => "right",
                    _ => "left",
                };
                let click_count = payload
                    .get("clickCount")
                    .and_then(Value::as_i64)
                    .unwrap_or(1)
                    .clamp(1, 3);

                match itype {
                    "click" => {
                        page.call(
                            "Input.dispatchMouseEvent",
                            json!({ "type": "mouseMoved", "x": x, "y": y, "button": "none", "modifiers": modifiers }),
                            5_000,
                        )
                        .await?;
                        page.call(
                            "Input.dispatchMouseEvent",
                            json!({ "type": "mousePressed", "x": x, "y": y, "button": button, "clickCount": click_count, "modifiers": modifiers }),
                            5_000,
                        )
                        .await?;
                        page.call(
                            "Input.dispatchMouseEvent",
                            json!({ "type": "mouseReleased", "x": x, "y": y, "button": button, "clickCount": click_count, "modifiers": modifiers }),
                            5_000,
                        )
                        .await?;
                    }
                    "mousedown" => {
                        page.call(
                            "Input.dispatchMouseEvent",
                            json!({ "type": "mousePressed", "x": x, "y": y, "button": button, "clickCount": click_count, "modifiers": modifiers }),
                            5_000,
                        )
                        .await?;
                    }
                    "mouseup" => {
                        page.call(
                            "Input.dispatchMouseEvent",
                            json!({ "type": "mouseReleased", "x": x, "y": y, "button": button, "clickCount": click_count, "modifiers": modifiers }),
                            5_000,
                        )
                        .await?;
                    }
                    "mousemove" => {
                        page.call(
                            "Input.dispatchMouseEvent",
                            json!({ "type": "mouseMoved", "x": x, "y": y, "button": "none", "modifiers": modifiers }),
                            3_000,
                        )
                        .await?;
                    }
                    "wheel" => {
                        let dx = payload
                            .get("deltaX")
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0)
                            .clamp(-2400.0, 2400.0);
                        let dy = payload
                            .get("deltaY")
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0)
                            .clamp(-2400.0, 2400.0);
                        page.call(
                            "Input.dispatchMouseEvent",
                            json!({ "type": "mouseWheel", "x": x, "y": y, "deltaX": dx, "deltaY": dy, "modifiers": modifiers }),
                            5_000,
                        )
                        .await?;
                    }
                    "text" => {
                        let txt = payload.get("text").and_then(Value::as_str).unwrap_or("");
                        if !txt.is_empty() {
                            page.call("Input.insertText", json!({ "text": txt }), 5_000)
                                .await?;
                        }
                    }
                    "key" => {
                        let k = payload.get("key").and_then(Value::as_str).unwrap_or("");
                        let spec = Self::key_spec(k);
                        let mut down = spec.clone();
                        down["type"] = json!("keyDown");
                        down["modifiers"] = json!(modifiers);
                        let mut up = spec;
                        up["type"] = json!("keyUp");
                        up["modifiers"] = json!(modifiers);
                        page.call("Input.dispatchKeyEvent", down, 5_000).await?;
                        page.call("Input.dispatchKeyEvent", up, 5_000).await?;
                    }
                    "reload" => {
                        page.call("Page.reload", json!({}), 15_000).await?;
                        Self::wait_for_load(&page, 6_000).await;
                        Self::sync_page_metadata(sess).await;
                    }
                    "back" | "forward" => {
                        let hist = page.call("Page.getNavigationHistory", json!({}), 5_000).await?;
                        let idx = hist
                            .get("currentIndex")
                            .and_then(Value::as_i64)
                            .unwrap_or(0);
                        let target_idx = if itype == "back" { idx - 1 } else { idx + 1 };
                        if target_idx >= 0 {
                            if let Some(entry_id) = hist
                                .get("entries")
                                .and_then(Value::as_array)
                                .and_then(|a| a.get(target_idx as usize))
                                .and_then(|e| e.get("id"))
                                .and_then(Value::as_i64)
                            {
                                page.call(
                                    "Page.navigateToHistoryEntry",
                                    json!({ "entryId": entry_id }),
                                    15_000,
                                )
                                .await?;
                                Self::wait_for_load(&page, 6_000).await;
                                sess.state.lock().is_start_page = false;
                                Self::sync_page_metadata(sess).await;
                            }
                        }
                    }
                    "navigate" => {
                        let raw_u = payload.get("url").and_then(Value::as_str).unwrap_or("");
                        let (checked, disp, _) = validate_browser_target(
                            raw_u,
                            host_port,
                            &forbidden_ports,
                            ws_path_opt.as_deref(),
                        )?;
                        {
                            let mut st = sess.state.lock();
                            st.is_local_stage = false;
                            st.is_start_page = false;
                            st.stage_html = None;
                            st.url = checked.clone();
                            st.display_url = disp;
                        }
                        page.call("Page.navigate", json!({ "url": checked }), 35_000)
                            .await?;
                        Self::wait_for_load(&page, 8_000).await;
                        Self::sync_page_metadata(sess).await;
                    }
                    "newTab" => {
                        let raw_u = payload.get("url").and_then(Value::as_str).unwrap_or("");
                        let u = if raw_u.trim().is_empty() {
                            format!(
                                "data:text/html;charset=utf-8,{}",
                                urlencoding::encode(Self::render_automation_start_html())
                            )
                        } else {
                            validate_browser_target(
                                raw_u,
                                host_port,
                                &forbidden_ports,
                                ws_path_opt.as_deref(),
                            )?
                            .0
                        };
                        let created = sess
                            .browser_cdp
                            .call("Target.createTarget", json!({ "url": u }), 10_000)
                            .await?;
                        if let Some(tid) = created.get("targetId").and_then(Value::as_str) {
                            let new_page = Self::attach_page_target(
                                self.on_hub_event.clone(),
                                &sess.cdp_ws_origin,
                                tid,
                                sess.state.clone(),
                            )
                            .await?;
                            *sess.page_cdp.lock() = new_page.clone();
                            Self::wait_for_load(&new_page, 4_000).await;
                            {
                                let mut st = sess.state.lock();
                                st.is_local_stage = false;
                                st.is_start_page = raw_u.trim().is_empty();
                                if st.is_start_page {
                                    st.url = "about:blank".to_string();
                                    st.display_url = String::new();
                                    st.title = "Automation Browser".to_string();
                                }
                            }
                            Self::sync_page_metadata(sess).await;
                        }
                        self.sync_tabs_from_cdp(sess).await;
                    }
                    "switchTab" => {
                        if let Some(tid) = payload.get("targetId").and_then(Value::as_str) {
                            let new_page = Self::attach_page_target(
                                self.on_hub_event.clone(),
                                &sess.cdp_ws_origin,
                                tid,
                                sess.state.clone(),
                            )
                            .await?;
                            *sess.page_cdp.lock() = new_page;
                            sess.state.lock().is_start_page = false;
                            Self::sync_page_metadata(sess).await;
                            self.sync_tabs_from_cdp(sess).await;
                        }
                    }
                    "closeTab" => {
                        if let Some(tid) = payload.get("targetId").and_then(Value::as_str) {
                            let _ = sess
                                .browser_cdp
                                .call("Target.closeTarget", json!({ "targetId": tid }), 5_000)
                                .await;
                            tokio::time::sleep(Duration::from_millis(120)).await;
                            self.sync_tabs_from_cdp(sess).await;
                            let next_tid = {
                                let st = sess.state.lock();
                                if st.active_tab_id.as_deref() == Some(tid) {
                                    st.tabs.first().map(|t| t.id.clone())
                                } else {
                                    None
                                }
                            };
                            if let Some(ntid) = next_tid {
                                if let Ok(new_page) = Self::attach_page_target(
                                    self.on_hub_event.clone(),
                                    &sess.cdp_ws_origin,
                                    &ntid,
                                    sess.state.clone(),
                                )
                                .await
                                {
                                    *sess.page_cdp.lock() = new_page;
                                    Self::sync_page_metadata(sess).await;
                                }
                            }
                        }
                    }
                    other => bail!("Unsupported browser interaction type: \"{other}\"."),
                }

                if itype != "mousemove" {
                    let _ = Self::capture_screenshot(sess).await;
                    self.emit_view(&sess.state, true);
                }
                Ok(json!({ "state": sess.state.lock().to_public_view(itype != "mousemove") }))
            }
            "close" => {
                if sid.is_empty() {
                    let mut guard = self.native_signin.lock().await;
                    if let Some(mut ns) = guard.take() {
                        kill_process_tree(ns.child.id());
                        let _ = ns.child.kill().await;
                    }
                    let mut sessions = self.sessions.lock().await;
                    let drained: Vec<_> = sessions.drain().map(|(_, s)| s).collect();
                    for s in drained {
                        self.shutdown_session(s, false).await;
                    }
                } else {
                    let mut sessions = self.sessions.lock().await;
                    if let Some(s) = sessions.remove(&sid) {
                        self.shutdown_session(s, false).await;
                    }
                }
                Ok(json!({ "closed": true }))
            }
            "call" => {
                let target_sid = if sid.is_empty() { "default" } else { &sid };
                let name = payload.get("name").and_then(Value::as_str).unwrap_or("");
                let args = payload.get("args").cloned().unwrap_or_else(|| json!({}));
                let mode = payload
                    .get("mode")
                    .and_then(Value::as_str)
                    .unwrap_or("manual");
                let history = payload
                    .get("history")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                let vision = payload
                    .get("vision")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let out = self
                    .execute_tool(
                        target_sid,
                        name,
                        &args,
                        ws_path_opt.as_deref(),
                        mode,
                        &history,
                        &payload,
                        host_port,
                        &forbidden_ports,
                    )
                    .await?;
                Ok(json!({
                    "text": out.get("text").and_then(Value::as_str).unwrap_or("Done."),
                    "frame": out.get("llmFrame").or_else(|| out.get("frame")).cloned().unwrap_or(Value::Null),
                    "savedFile": out.get("savedFile").cloned().unwrap_or(Value::Null),
                    "includeImage": vision && name.ends_with("browser_inspect_design"),
                }))
            }
            other => bail!("Unknown visual browser action: {other}"),
        }
    }

    pub async fn shutdown_all(&self) {
        let _ = self.handle_action("close", json!({})).await;
    }

    fn native_signin_view(ns: &NativeSignInProcess) -> Value {
        json!({
            "sessionId": ns.session_id,
            "active": true,
            "status": "native-signin",
            "url": ns.return_url.clone().unwrap_or_else(|| "about:blank".to_string()),
            "displayUrl": ns.return_url.clone().unwrap_or_default(),
            "title": ns.browser_name,
            "isLocalStage": false,
            "isStartPage": false,
            "persistent": true,
            "nativeSignIn": {
                "active": true,
                "browserName": ns.browser_name,
                "returnUrl": ns.return_url,
                "startedAt": ns.started_at,
            },
            "stageHtml": null,
            "viewport": ViewportSpec::from_preset("desktop"),
            "cursor": { "x": 640, "y": 360, "visible": false, "label": null, "clicking": false, "clickSeq": 0 },
            "highlight": null,
            "tabs": [],
            "activeTabId": null,
            "steps": [],
            "consoleErrors": [],
            "updatedAt": now_ms(),
            "frame": null,
        })
    }
}

/// JSON Schema definitions for the agent's `browser_*` tools.
pub fn visual_browser_tool_schemas() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "browser_search",
                "description": "Search the web in the live sidebar browser and display clickable @e1..@eN results so you can open and verify sources visually.",
                "parameters": {
                    "type": "object",
                    "properties": { "query": { "type": "string", "description": "Search query words." } },
                    "required": ["query"],
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "browser_open",
                "description": "Open a URL (https://..., http://localhost:...), \"current\" (inspect the page already open in the Automation Browser), a workspace HTML file path, or \"current_html\" in the live sidebar browser.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": { "type": "string" },
                        "html": { "type": "string" },
                        "title": { "type": "string" }
                    },
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "browser_snapshot",
                "description": "Read the current page title, URL, @e1..@eN ([ref=e1]) interactive elements with (x,y,w,h) coordinates, console errors, and visible text.",
                "parameters": { "type": "object", "properties": {}, "additionalProperties": false }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "browser_click",
                "description": "Move the visible mouse cursor smoothly to element @ref (e.g. \"e2\") or (x, y) and click it.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ref": { "type": "string" },
                        "x": { "type": "number" },
                        "y": { "type": "number" }
                    },
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "browser_hover",
                "description": "Move the visible mouse cursor to element @ref (or x, y) to hover and highlight it.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ref": { "type": "string" },
                        "x": { "type": "number" },
                        "y": { "type": "number" }
                    },
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "browser_type",
                "description": "Click an input/textarea @ref, type text into it live, and optionally press Enter to submit.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "ref": { "type": "string" },
                        "text": { "type": "string" },
                        "submit": { "type": "boolean" }
                    },
                    "required": ["ref", "text"],
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "browser_press",
                "description": "Press a keyboard key in the live browser (Enter, Tab, Escape, ArrowDown, ArrowUp, PageDown, Space).",
                "parameters": {
                    "type": "object",
                    "properties": { "key": { "type": "string" } },
                    "required": ["key"],
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "browser_scroll",
                "description": "Scroll the live browser page up, down, top, bottom, or bring element @ref into view.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "direction": { "type": "string", "enum": ["down", "up", "top", "bottom"] },
                        "amount": { "type": "number" },
                        "ref": { "type": "string" }
                    },
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "browser_set_viewport",
                "description": "Switch the live browser viewport size between desktop (1280x800), tablet (820x1080), and mobile (390x844).",
                "parameters": {
                    "type": "object",
                    "properties": { "preset": { "type": "string", "enum": ["desktop", "tablet", "mobile"] } },
                    "required": ["preset"],
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "browser_inspect_design",
                "description": "Visually audit the open page in the sidebar: checks layout overflow, broken images, and console errors.",
                "parameters": { "type": "object", "properties": {}, "additionalProperties": false }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "browser_update_html",
                "description": "Render new or improved HTML live in the sidebar browser, run an instant visual layout check, and attach the updated HTML to the Preview panel.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "html": { "type": "string" },
                        "title": { "type": "string" },
                        "filePath": { "type": "string" }
                    },
                    "required": ["html"],
                    "additionalProperties": false
                }
            }
        }),
    ]
}
