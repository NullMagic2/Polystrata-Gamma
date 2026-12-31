//! Desktop shell integration (`app-ui.mjs`, `shell-prefs.mjs`), `/api/health` Tauri identity contract
//! (`app/desktop/src-tauri/src/identity.rs`), system locale (`region.mjs`), and system fonts (`fonts.mjs`).

use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use axum::http::{HeaderMap, StatusCode};
use parking_lot::RwLock;
use regex::Regex;
use serde_json::{json, Map, Value};

use crate::util::{same_secret, write_json_atomic};

pub const DEFAULT_HOST_PORT: u16 = 47831;
pub const SHELL_LANGUAGES: &[&str] = &["en", "zh", "ja", "de", "fr", "es", "ru", "pt", "ko", "he"];

/// Build `GET /api/health` payload.
///
/// CRITICAL CONTRACT (`app/desktop/src-tauri/src/identity.rs::classify_health`):
/// `classify_health` checks `if json_text_member(body, "service", "strata") { return Answer::ModelServer; }`
/// BEFORE checking `if body.contains("\"uptimeSec\"") { return Answer::AppHost; }`.
/// Therefore this payload MUST include `"uptimeSec"` and MUST NEVER include `"service": "strata"`.
pub fn build_health_payload(
    started_at: Instant,
    backend: &str,
    engine_status: Value,
    sse_clients: usize,
) -> Value {
    json!({
        "ok": true,
        "uptimeSec": started_at.elapsed().as_secs(),
        "backend": backend,
        "engine": engine_status,
        "clients": sse_clients,
    })
}

/// Verify `x-strata-shutdown` header against `STRATA_SHUTDOWN_TOKEN` (must be >= 32 chars).
pub fn from_shell_authorized(headers: &HeaderMap) -> bool {
    let Ok(token) = env::var("STRATA_SHUTDOWN_TOKEN") else {
        return false;
    };
    if token.len() < 32 {
        return false;
    }
    let given = headers
        .get("x-strata-shutdown")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    same_secret(given, &token)
}

#[derive(Clone, Debug)]
struct WindowBridge {
    url: String,
    token: String,
}

pub struct AppUiService {
    inner: RwLock<AppUiState>,
}

struct AppUiState {
    mode: Option<String>, // "window" | "browser" | None
    reason: Option<String>,
    bridge: Option<WindowBridge>,
}

impl AppUiService {
    pub fn new_from_env() -> Self {
        let mode = env::var("STRATA_UI_MODE")
            .ok()
            .filter(|m| matches!(m.as_str(), "window" | "browser"));
        let reason = if mode.as_deref() == Some("browser") {
            Some(
                env::var("STRATA_UI_REASON")
                    .ok()
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| "chosen".to_string()),
            )
        } else {
            None
        };
        let bridge = match (
            env::var("STRATA_SHELL_BRIDGE").ok(),
            env::var("STRATA_SHELL_TOKEN").ok(),
        ) {
            (Some(u), Some(t)) if is_valid_bridge_url(&u) && t.len() >= 16 => {
                Some(WindowBridge { url: u, token: t })
            }
            _ => None,
        };
        Self {
            inner: RwLock::new(AppUiState {
                mode,
                reason,
                bridge,
            }),
        }
    }

    pub fn state(&self) -> Value {
        let guard = self.inner.read();
        json!({
            "mode": guard.mode,
            "reason": guard.reason,
            "canQuit": guard.mode.as_deref() == Some("browser"),
            "appUpdate": "unavailable",
        })
    }

    pub fn set_bridge(&self, bridge_obj: &Value) -> Result<()> {
        let url = bridge_obj
            .get("url")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let token = bridge_obj
            .get("token")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if !is_valid_bridge_url(url) || token.len() < 16 {
            bail!("That is not a bridge address.");
        }
        self.inner.write().bridge = Some(WindowBridge {
            url: url.to_string(),
            token: token.to_string(),
        });
        Ok(())
    }

    pub fn switch_to_browser(&self, url: &str, why: Option<&str>, notice: &str, open_page: bool) -> Value {
        let clean_why: String = why
            .unwrap_or("window-failed")
            .chars()
            .take(40)
            .collect();
        {
            let mut guard = self.inner.write();
            guard.mode = Some("browser".to_string());
            guard.reason = Some(clean_why.clone());
            guard.bridge = None;
        }
        let opened = if open_page && !url.is_empty() {
            open_url_in_browser(url)
        } else {
            false
        };
        if !notice.is_empty() {
            send_desktop_notification(notice);
        }
        json!({
            "mode": "browser",
            "reason": clean_why,
            "opened": opened,
        })
    }

    pub fn open_page(&self, url: &str) -> bool {
        open_url_in_browser(url)
    }

    pub async fn open_helper(&self, session_id: &str, helper_id: &str, name: &str) -> Result<Value> {
        let bridge = {
            let guard = self.inner.read();
            if guard.mode.as_deref() != Some("window") {
                return Ok(json!({ "opened": false }));
            }
            guard.bridge.clone()
        };
        let Some(b) = bridge else {
            return Ok(json!({ "opened": false }));
        };
        let url = format!(
            "{}/shell/helper?sessionId={}&helperId={}&name={}",
            b.url,
            urlencoding::encode(session_id),
            urlencoding::encode(helper_id),
            urlencoding::encode(name)
        );
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()?;
        let resp = client.post(&url).bearer_auth(&b.token).send().await?;
        let ok = resp.status().is_success();
        Ok(json!({ "opened": ok }))
    }

    pub fn check_quit(&self) -> std::result::Result<StatusCode, (StatusCode, &'static str)> {
        let guard = self.inner.read();
        if guard.mode.as_deref() != Some("browser") {
            return Err((StatusCode::CONFLICT, "Close the PolyStrata window to quit."));
        }
        Ok(StatusCode::ACCEPTED)
    }

    fn current_bridge(&self) -> Option<WindowBridge> {
        self.inner.read().bridge.clone()
    }
}

fn is_valid_bridge_url(url: &str) -> bool {
    let re = Regex::new(r"^http://127\.0\.0\.1:\d+$").unwrap();
    re.is_match(url)
}

fn open_url_in_browser(url: &str) -> bool {
    if env::var("STRATA_OPENER").ok().as_deref() == Some("record") {
        return true;
    }
    #[cfg(target_os = "windows")]
    {
        Command::new("explorer.exe")
            .arg(url)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .is_ok()
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .arg(url)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .is_ok()
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        for (bin, extra) in [
            ("xdg-open", &[][..]),
            ("gio", &["open"][..]),
            ("sensible-browser", &[][..]),
        ] {
            let mut cmd = Command::new(bin);
            for a in extra {
                cmd.arg(a);
            }
            if cmd
                .arg(url)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .is_ok()
            {
                return true;
            }
        }
        false
    }
}

fn send_desktop_notification(message: &str) {
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let _ = Command::new("notify-send")
            .args([
                "--app-name=PolyStrata",
                "--icon=dialog-information",
                "PolyStrata",
                message,
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
    }
    #[cfg(any(windows, target_os = "macos"))]
    {
        let _ = message;
    }
}

// ============================================================================
// Shell Preferences (`shell-prefs.mjs`)
// ============================================================================

pub struct ShellService {
    prefs_file: PathBuf,
    host_port: u16,
}

impl ShellService {
    pub fn new(data_dir: &Path, host_port: u16, isolated_data_dir: bool) -> Self {
        let prefs_file = if isolated_data_dir {
            data_dir.join("shell-prefs.json")
        } else {
            strata_core::paths::components_dir()
                .parent()
                .map(|p| p.join("shell-prefs.json"))
                .unwrap_or_else(|| data_dir.join("shell-prefs.json"))
        };
        Self {
            prefs_file,
            host_port,
        }
    }

    pub fn read_prefs(&self) -> Value {
        let raw = fs::read_to_string(&self.prefs_file).unwrap_or_default();
        let parsed: Value =
            serde_json::from_str(raw.trim_start_matches('\u{feff}')).unwrap_or_else(|_| json!({}));
        clean_shell_prefs(&parsed)
    }

    pub fn write_prefs(&self, patch: &Value) -> Result<Value> {
        let Some(patch_obj) = patch.as_object() else {
            bail!("Invalid shell preferences payload.");
        };
        let existing_raw = fs::read_to_string(&self.prefs_file).unwrap_or_default();
        let existing_val: Value = serde_json::from_str(existing_raw.trim_start_matches('\u{feff}'))
            .unwrap_or_else(|_| json!({}));
        let had_auto_start = existing_val
            .as_object()
            .map(|o| o.contains_key("autoStart"))
            .unwrap_or(false);

        let mut next = clean_shell_prefs(&existing_val);
        let obj = next.as_object_mut().unwrap();

        if let Some(p_val) = patch_obj.get("port") {
            let wanted = if p_val.is_null() || p_val.as_str() == Some("") || p_val.as_i64() == Some(0)
            {
                0
            } else if let Some(n) = p_val.as_i64() {
                n
            } else {
                -1
            };
            if wanted != 0 && !(1024..=65535).contains(&wanted) {
                bail!("Choose a port between 1024 and 65535, or leave it empty to let PolyStrata choose.");
            }
            obj.insert("port".to_string(), json!(wanted));
        }
        if let Some(tray) = patch_obj.get("tray") {
            obj.insert("tray".to_string(), json!(tray.as_bool() == Some(true)));
        }
        if let Some(lang) = patch_obj.get("language").and_then(|v| v.as_str()) {
            if SHELL_LANGUAGES.contains(&lang) {
                obj.insert("language".to_string(), json!(lang));
            }
        }
        let mut auto_val = obj.get("autoStart").and_then(|v| v.as_bool()).unwrap_or(false);
        if let Some(as_patch) = patch_obj.get("autoStart") {
            auto_val = as_patch.as_bool() == Some(true);
        }
        if auto_val || patch_obj.contains_key("autoStart") || had_auto_start {
            obj.insert("autoStart".to_string(), json!(auto_val));
        } else {
            obj.remove("autoStart");
        }

        write_json_atomic(&self.prefs_file, &next, true)?;
        Ok(next)
    }

    pub fn state(&self) -> Value {
        let prefs = self.read_prefs();
        let notice = env::var("STRATA_PORT_NOTICE")
            .ok()
            .and_then(|s| parse_port_notice(&s));
        let mut out = prefs.as_object().cloned().unwrap_or_default();
        out.insert("currentPort".to_string(), json!(self.host_port));
        out.insert("defaultPort".to_string(), json!(DEFAULT_HOST_PORT));
        out.insert(
            "portNotice".to_string(),
            notice.unwrap_or(Value::Null),
        );
        Value::Object(out)
    }

    pub async fn notify(&self, app_ui: &AppUiService, title: &str, body: &str) -> Value {
        let Some(b) = app_ui.current_bridge() else {
            return json!({ "shown": false });
        };
        let t: String = title.chars().take(120).collect();
        let m: String = body.chars().take(300).collect();
        let url = format!(
            "{}/shell/notify?title={}&body={}",
            b.url,
            urlencoding::encode(&t),
            urlencoding::encode(&m)
        );
        let Ok(client) = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()
        else {
            return json!({ "shown": false });
        };
        match client.post(&url).bearer_auth(&b.token).send().await {
            Ok(resp) if resp.status().is_success() => {
                let shown = resp
                    .json::<Value>()
                    .await
                    .ok()
                    .and_then(|v| v.get("shown").and_then(|x| x.as_bool()))
                    .unwrap_or(false);
                json!({ "shown": shown })
            }
            _ => json!({ "shown": false }),
        }
    }

    pub async fn set_title(&self, app_ui: &AppUiService, title: &str) -> Value {
        let clean: String = title.trim().chars().take(120).collect();
        if clean.is_empty() {
            return json!({ "updated": false });
        }
        let Some(b) = app_ui.current_bridge() else {
            return json!({ "updated": false });
        };
        let url = format!(
            "{}/shell/title?title={}",
            b.url,
            urlencoding::encode(&clean)
        );
        let Ok(client) = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()
        else {
            return json!({ "updated": false });
        };
        match client.post(&url).bearer_auth(&b.token).send().await {
            Ok(resp) if resp.status().is_success() => {
                let updated = resp
                    .json::<Value>()
                    .await
                    .ok()
                    .and_then(|v| v.get("updated").and_then(|x| x.as_bool()))
                    .unwrap_or(false);
                json!({ "updated": updated })
            }
            _ => json!({ "updated": false }),
        }
    }

    pub async fn set_auto_start(&self, app_ui: &AppUiService, enabled: bool) {
        let Some(b) = app_ui.current_bridge() else {
            return;
        };
        let flag = if enabled { "1" } else { "0" };
        let url = format!("{}/shell/autostart?enabled={flag}", b.url);
        if let Ok(client) = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()
        {
            let _ = client.post(&url).bearer_auth(&b.token).send().await;
        }
    }
}

pub fn clean_shell_prefs(raw: &Value) -> Value {
    let port = raw
        .get("port")
        .and_then(|v| v.as_i64())
        .filter(|&p| (1024..=65535).contains(&p))
        .unwrap_or(0);
    let tray = raw.get("tray").and_then(|v| v.as_bool()) == Some(true);
    let language = raw
        .get("language")
        .and_then(|v| v.as_str())
        .filter(|l| SHELL_LANGUAGES.contains(l))
        .unwrap_or("en");
    let mut map = Map::new();
    map.insert("port".to_string(), json!(port));
    map.insert("tray".to_string(), json!(tray));
    map.insert("language".to_string(), json!(language));
    if let Some(auto_start) = raw.get("autoStart").and_then(|v| v.as_bool()) {
        map.insert("autoStart".to_string(), json!(auto_start));
    }
    Value::Object(map)
}

pub fn parse_port_notice(value: &str) -> Option<Value> {
    let re = Regex::new(r"^(busy|reserved):(\d{1,5}):(\d{1,5})(:terminal)?$").unwrap();
    let caps = re.captures(value)?;
    if &caps[1] == "reserved" && caps.get(4).is_some() {
        return None;
    }
    let wanted: u64 = caps[2].parse().ok()?;
    let used: u64 = caps[3].parse().ok()?;
    let mut obj = Map::new();
    obj.insert("wanted".to_string(), json!(wanted));
    obj.insert("used".to_string(), json!(used));
    if caps.get(4).is_some() {
        obj.insert("terminal".to_string(), json!(true));
    }
    if &caps[1] == "reserved" {
        obj.insert("reserved".to_string(), json!(true));
    }
    Some(Value::Object(obj))
}

// ============================================================================
// System Locale & System Fonts (`region.mjs`, `fonts.mjs`)
// ============================================================================

pub fn system_locale() -> Value {
    let raw_lang = env::var("LC_ALL")
        .or_else(|_| env::var("LC_MESSAGES"))
        .or_else(|_| env::var("LANG"))
        .unwrap_or_else(|_| "en_US.UTF-8".to_string());
    let base = raw_lang.split('.').next().unwrap_or("en_US").replace('_', "-");
    let mut parts = base.split('-');
    let lang = parts.next().unwrap_or("en").to_ascii_lowercase();
    let region = parts.next().map(|r| r.to_ascii_uppercase());
    let tz = env::var("TZ").unwrap_or_default();
    let is_china = region.as_deref() == Some("CN")
        || tz == "Asia/Shanghai"
        || tz == "Asia/Chongqing"
        || tz == "PRC";

    json!({
        "locale": if base == "C" || base == "POSIX" { "en-US".to_string() } else { base },
        "language": if SHELL_LANGUAGES.contains(&lang.as_str()) { lang } else { "en".to_string() },
        "region": region,
        "china": is_china,
    })
}

pub fn system_fonts() -> Value {
    let mut set: HashSet<String> = HashSet::new();
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        if let Ok(out) = Command::new("fc-list")
            .args([":", "family"])
            .stdin(Stdio::null())
            .output()
        {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout);
                for line in text.lines() {
                    for part in line.split(',') {
                        let clean = part.trim();
                        if !clean.is_empty() && clean.len() <= 80 && !clean.starts_with('.') {
                            set.insert(clean.to_string());
                        }
                    }
                }
            }
        }
    }
    if set.is_empty() {
        for fallback in [
            "Inter",
            "JetBrains Mono",
            "Fira Code",
            "System UI",
            "Sans-Serif",
            "Monospace",
        ] {
            set.insert(fallback.to_string());
        }
    }
    let mut list: Vec<String> = set.into_iter().collect();
    list.sort_by(|a, b| a.to_ascii_lowercase().cmp(&b.to_ascii_lowercase()));
    list.truncate(500);
    json!({ "fonts": list })
}
