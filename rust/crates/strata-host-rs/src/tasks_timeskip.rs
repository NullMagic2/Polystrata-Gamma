//! Recurring background prompt tasks (`tasks.mjs`), isolated workspace Time-skip trials (`timeskip.mjs`,
//! `timeskip-fork.mjs`), and engine tuning preset inspection (`tuning.mjs`).

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use parking_lot::{Mutex, RwLock};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use strata_core::agent_api::CancelToken;
use uuid::Uuid;
use walkdir::WalkDir;

use crate::hub::EventHub;
use crate::util::{now_iso, now_ms, read_json_or, unix_ms_to_iso, write_json_atomic};

pub const TASK_FREQUENCIES: &[&str] = &["hourly", "daily", "weekdays", "weekly"];
pub const TASK_MODES: &[&str] = &["plan", "manual", "bypass"];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScheduledTask {
    pub id: String,
    pub title: String,
    pub prompt: String,
    pub frequency: String,
    pub at: String,
    pub weekday: u8,
    pub time_zone: String,
    pub mode: String,
    pub enabled: bool,
    #[serde(default)]
    pub archived: bool,
    pub created_at: String,
    pub status: String, // "idle" | "running" | "done" | "error" | "cancelled" | "interrupted"
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next_run_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_run_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acked_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_line: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attention: Option<String>,
    #[serde(default)]
    pub demo: bool,
    #[serde(default)]
    pub files: Vec<String>,
}

pub fn validate_task_fields(input: &Value) -> Result<(String, String, String, String, u8, String, String, bool)> {
    let title = input
        .get("title")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    if title.is_empty() || title.chars().count() > 120 {
        bail!("Use a task name of 1–120 characters.");
    }
    let prompt = input
        .get("prompt")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    if prompt.is_empty() || prompt.chars().count() > 12000 {
        bail!("Use instructions of 1–12,000 characters.");
    }
    let frequency = input
        .get("frequency")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if !TASK_FREQUENCIES.contains(&frequency.as_str()) {
        bail!("Choose a supported schedule.");
    }
    let at = input
        .get("at")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let time_re = Regex::new(r"^([01]\d|2[0-3]):[0-5]\d$").unwrap();
    if !time_re.is_match(&at) {
        bail!("Choose a valid time.");
    }
    let weekday_raw = input
        .get("weekday")
        .and_then(|v| v.as_i64())
        .unwrap_or(1);
    if !(0..=6).contains(&weekday_raw) {
        bail!("Choose a weekday.");
    }
    let time_zone = input
        .get("timeZone")
        .and_then(|v| v.as_str())
        .unwrap_or("UTC")
        .trim()
        .to_string();
    if time_zone.is_empty() || time_zone.len() > 64 || time_zone.chars().any(char::is_whitespace) {
        bail!("Choose a valid time zone.");
    }
    let mode = input
        .get("mode")
        .and_then(|v| v.as_str())
        .unwrap_or("plan")
        .to_string();
    if !TASK_MODES.contains(&mode.as_str()) {
        bail!("Choose what this task may do.");
    }
    let enabled = input.get("enabled").and_then(|v| v.as_bool()) != Some(false);
    Ok((
        title,
        prompt,
        frequency,
        at,
        weekday_raw as u8,
        time_zone,
        mode,
        enabled,
    ))
}

fn tz_offset_minutes(tz: &str) -> i64 {
    let clean = tz.trim();
    if clean.eq_ignore_ascii_case("UTC") || clean.eq_ignore_ascii_case("GMT") || clean == "Z" {
        return 0;
    }
    let off_re = Regex::new(r"^(?:UTC|GMT)?([+-])(\d{1,2})(?::?(\d{2}))?$").unwrap();
    if let Some(caps) = off_re.captures(clean) {
        let sign = if &caps[1] == "-" { -1i64 } else { 1i64 };
        let h: i64 = caps[2].parse().unwrap_or(0);
        let m: i64 = caps.get(3).and_then(|x| x.as_str().parse().ok()).unwrap_or(0);
        return sign * (h * 60 + m);
    }
    // Common IANA zone standard offsets fallback
    match clean {
        "America/Sao_Paulo" | "America/Argentina/Buenos_Aires" => -180,
        "America/New_York" | "America/Toronto" => -300,
        "America/Chicago" | "America/Mexico_City" => -360,
        "America/Denver" => -420,
        "America/Los_Angeles" | "America/Vancouver" => -480,
        "Europe/London" | "Europe/Lisbon" => 0,
        "Europe/Berlin" | "Europe/Paris" | "Europe/Madrid" | "Europe/Rome" => 60,
        "Europe/Athens" | "Europe/Helsinki" => 120,
        "Europe/Moscow" => 180,
        "Asia/Dubai" => 240,
        "Asia/Kolkata" => 330,
        "Asia/Shanghai" | "Asia/Singapore" | "Asia/Hong_Kong" | "Asia/Taipei" => 480,
        "Asia/Tokyo" | "Asia/Seoul" => 540,
        "Australia/Sydney" => 600,
        _ => 0,
    }
}

/// Compute ISO-8601 UTC timestamp for the next scheduled run after `after_ms`.
pub fn compute_next_run(
    frequency: &str,
    at: &str,
    weekday: u8,
    time_zone: &str,
    after_ms: i64,
) -> Result<String> {
    let offset_ms = tz_offset_minutes(time_zone) * 60_000;
    let local_prev = after_ms + offset_ms;
    let prev_iso = unix_ms_to_iso(local_prev);
    let prev_date = &prev_iso[0..10];
    let prev_clock = &prev_iso[11..16];

    let start_ms = (after_ms.div_euclid(60_000)) * 60_000 + 60_000;
    for n in 0..(8 * 24 * 60) {
        let cand_utc = start_ms + (n as i64) * 60_000;
        let cand_local = cand_utc + offset_ms;
        let iso = unix_ms_to_iso(cand_local);
        let date = &iso[0..10];
        let clock = &iso[11..16];
        let minute = &iso[14..16];
        // Unix day 0 (1970-01-01) was Thursday (4); Sunday=0..Saturday=6.
        let days = cand_local.div_euclid(86_400_000);
        let dow = ((days + 4).rem_euclid(7)) as u8;

        if frequency != "hourly" && date == prev_date && prev_clock >= at {
            continue;
        }
        if frequency == "hourly" {
            if minute != "00" {
                continue;
            }
        } else if clock != at {
            continue;
        }
        if frequency == "weekdays" && (dow == 0 || dow == 6) {
            continue;
        }
        if frequency == "weekly" && dow != weekday {
            continue;
        }
        return Ok(unix_ms_to_iso(cand_utc));
    }
    bail!("Could not calculate the next run.")
}

fn parse_iso_to_approx_ms(iso: &str) -> Option<i64> {
    // Parse "YYYY-MM-DDTHH:MM:SS(.mmm)Z"
    if iso.len() < 19 {
        return None;
    }
    let y: i64 = iso.get(0..4)?.parse().ok()?;
    let m: i64 = iso.get(5..7)?.parse().ok()?;
    let d: i64 = iso.get(8..10)?.parse().ok()?;
    let hh: i64 = iso.get(11..13)?.parse().ok()?;
    let mm: i64 = iso.get(14..16)?.parse().ok()?;
    let ss: i64 = iso.get(17..19)?.parse().ok()?;

    // Inverse Howard Hinnant days-from-civil
    let y_adj = if m <= 2 { y - 1 } else { y };
    let era = if y_adj >= 0 { y_adj } else { y_adj - 399 } / 400;
    let yoe = (y_adj - era * 400) as u64;
    let mp = if m > 2 { (m - 3) as u64 } else { (m + 9) as u64 };
    let doy = (153 * mp + 2) / 5 + (d as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + (doe as i64) - 719_468;
    let secs = days * 86_400 + hh * 3600 + mm * 60 + ss;
    Some(secs * 1000)
}

pub type TaskRunnerFn =
    Arc<dyn Fn(ScheduledTask, CancelToken) -> strata_core::agent_api::BoxFuture<'static, Result<(String, Option<String>, Vec<String>)>> + Send + Sync>;

pub struct TaskService {
    file: PathBuf,
    hub: EventHub,
    records: RwLock<Vec<ScheduledTask>>,
    controllers: Mutex<HashMap<String, CancelToken>>,
    runner: Mutex<Option<TaskRunnerFn>>,
}

impl TaskService {
    pub fn new(data_dir: &Path, hub: EventHub) -> Arc<Self> {
        let file = data_dir.join("tasks.json");
        let now = now_ms() as i64;
        let mut loaded: Vec<ScheduledTask> = if file.is_file() {
            serde_json::from_value(read_json_or(&file, json!([]))).unwrap_or_default()
        } else {
            Vec::new()
        };
        for t in &mut loaded {
            if t.status == "running" {
                t.status = "interrupted".to_string();
            }
            t.next_run_at = if t.enabled && !t.archived {
                compute_next_run(&t.frequency, &t.at, t.weekday, &t.time_zone, now).ok()
            } else {
                None
            };
        }
        let svc = Arc::new(Self {
            file,
            hub,
            records: RwLock::new(loaded),
            controllers: Mutex::new(HashMap::new()),
            runner: Mutex::new(None),
        });
        if !svc.records.read().is_empty() {
            svc.persist();
        }
        svc
    }

    pub fn set_runner(&self, runner: TaskRunnerFn) {
        *self.runner.lock() = Some(runner);
    }

    fn persist(&self) {
        let list = self.records.read().clone();
        if let Ok(val) = serde_json::to_value(&list) {
            let _ = write_json_atomic(&self.file, &val, true);
            self.hub.send("task", json!({ "tasks": val }));
        }
    }

    pub fn list(&self) -> Vec<ScheduledTask> {
        self.records.read().clone()
    }

    pub fn put(&self, input: &Value, id: Option<&str>) -> Result<ScheduledTask> {
        let mut guard = self.records.write();
        let existing = if let Some(tid) = id {
            let Some(found) = guard.iter().find(|t| t.id == tid).cloned() else {
                bail!("Task not found.");
            };
            if found.status == "running" {
                bail!("Stop the current run before editing.");
            }
            Some(found)
        } else {
            None
        };

        let mut merged = match existing {
            Some(ref old) => serde_json::to_value(old)?,
            None => json!({}),
        };
        if let (Some(dst), Some(src)) = (merged.as_object_mut(), input.as_object()) {
            for (k, v) in src {
                dst.insert(k.clone(), v.clone());
            }
        }

        let (title, prompt, frequency, at, weekday, time_zone, mode, enabled) =
            validate_task_fields(&merged)?;
        let archived = input
            .get("archived")
            .and_then(|v| v.as_bool())
            .or_else(|| existing.as_ref().map(|e| e.archived))
            .unwrap_or(false);
        let acked_at = if input.as_object().map(|o| o.contains_key("ackedAt")).unwrap_or(false) {
            input
                .get("ackedAt")
                .and_then(|v| v.as_str())
                .map(String::from)
        } else {
            existing.as_ref().and_then(|e| e.acked_at.clone())
        };

        let now = now_ms() as i64;
        let next_run_at = if enabled && !archived {
            Some(compute_next_run(&frequency, &at, weekday, &time_zone, now)?)
        } else {
            None
        };

        let task = ScheduledTask {
            id: existing
                .as_ref()
                .map(|e| e.id.clone())
                .unwrap_or_else(|| Uuid::new_v4().to_string()),
            title,
            prompt,
            frequency,
            at,
            weekday,
            time_zone,
            mode,
            enabled,
            archived,
            created_at: existing
                .as_ref()
                .map(|e| e.created_at.clone())
                .unwrap_or_else(now_iso),
            status: existing
                .as_ref()
                .map(|e| e.status.clone())
                .unwrap_or_else(|| "idle".to_string()),
            next_run_at,
            last_run_at: existing.as_ref().and_then(|e| e.last_run_at.clone()),
            finished_at: existing.as_ref().and_then(|e| e.finished_at.clone()),
            acked_at,
            output: existing.as_ref().and_then(|e| e.output.clone()),
            last_line: existing.as_ref().and_then(|e| e.last_line.clone()),
            error: existing.as_ref().and_then(|e| e.error.clone()),
            attention: existing.as_ref().and_then(|e| e.attention.clone()),
            demo: existing.as_ref().map(|e| e.demo).unwrap_or(false),
            files: existing.map(|e| e.files).unwrap_or_default(),
        };

        if let Some(tid) = id {
            if let Some(slot) = guard.iter_mut().find(|t| t.id == tid) {
                *slot = task.clone();
            }
        } else {
            guard.push(task.clone());
        }
        drop(guard);
        self.persist();
        Ok(task)
    }

    pub fn remove(&self, id: &str) -> Result<Value> {
        let mut guard = self.records.write();
        let Some(pos) = guard.iter().position(|t| t.id == id) else {
            bail!("Task not found.");
        };
        if guard[pos].status == "running" {
            bail!("Stop the current run before editing.");
        }
        guard.remove(pos);
        drop(guard);
        self.persist();
        Ok(json!({ "removed": id }))
    }

    pub fn stop(&self, id: &str) {
        if let Some(tok) = self.controllers.lock().get(id).cloned() {
            tok.cancel();
        }
    }

    pub fn execute(self: &Arc<Self>, id: &str) -> Result<()> {
        let task_snapshot = {
            let mut guard = self.records.write();
            let Some(t) = guard.iter_mut().find(|t| t.id == id) else {
                bail!("Task not found.");
            };
            if t.status == "running" {
                return Ok(());
            }
            if t.archived {
                bail!("Restore this task first.");
            }
            t.status = "running".to_string();
            t.last_run_at = Some(now_iso());
            t.error = None;
            t.attention = None;
            t.acked_at = None;
            t.last_line = None;
            t.finished_at = None;
            t.files.clear();
            t.next_run_at = if t.enabled {
                compute_next_run(
                    &t.frequency,
                    &t.at,
                    t.weekday,
                    &t.time_zone,
                    now_ms() as i64,
                )
                .ok()
            } else {
                None
            };
            t.clone()
        };
        let cancel = CancelToken::new();
        self.controllers
            .lock()
            .insert(id.to_string(), cancel.clone());
        self.persist();

        let svc = Arc::clone(self);
        let tid = id.to_string();
        tokio::spawn(async move {
            let runner_opt = svc.runner.lock().clone();
            let res = if let Some(runner) = runner_opt {
                tokio::time::timeout(
                    Duration::from_secs(15 * 60),
                    runner(task_snapshot, cancel.clone()),
                )
                .await
                .unwrap_or_else(|_| {
                    cancel.cancel();
                    Err(anyhow::anyhow!("Task timed out."))
                })
            } else {
                Err(anyhow::anyhow!("Load a model first to run scheduled tasks."))
            };

            {
                let mut guard = svc.records.write();
                if let Some(t) = guard.iter_mut().find(|t| t.id == tid) {
                    match res {
                        Ok((text, attention, files)) => {
                            let clipped: String = text.chars().take(100_000).collect();
                            let last = clipped
                                .lines()
                                .rev()
                                .map(str::trim)
                                .find(|l| !l.is_empty())
                                .map(|l| l.chars().take(240).collect());
                            t.output = Some(clipped);
                            t.last_line = last;
                            t.attention = attention;
                            t.files = files.into_iter().take(30).collect();
                            t.status = "done".to_string();
                        }
                        Err(err) => {
                            if cancel.is_cancelled() {
                                t.status = "cancelled".to_string();
                                t.error = Some("Run stopped.".to_string());
                            } else {
                                t.status = "error".to_string();
                                t.error = Some(err.to_string());
                            }
                        }
                    }
                    t.finished_at = Some(now_iso());
                }
            }
            svc.controllers.lock().remove(&tid);
            svc.persist();
        });
        Ok(())
    }

    pub fn tick(self: &Arc<Self>) {
        let now = now_ms() as i64;
        let due_ids: Vec<String> = self
            .records
            .read()
            .iter()
            .filter(|t| t.enabled && !t.archived && t.status != "running")
            .filter(|t| {
                t.next_run_at
                    .as_deref()
                    .and_then(parse_iso_to_approx_ms)
                    .map(|ms| ms <= now)
                    .unwrap_or(false)
            })
            .map(|t| t.id.clone())
            .collect();
        for id in due_ids {
            let _ = self.execute(&id);
        }
    }

    pub fn close(&self) {
        for tok in self.controllers.lock().values() {
            tok.cancel();
        }
    }
}

pub fn spawn_task_scheduler_loop(
    tasks: Arc<TaskService>,
    mut shutdown_rx: tokio::sync::watch::Receiver<bool>,
) {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(15));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                _ = interval.tick() => {
                    tasks.tick();
                }
                res = shutdown_rx.changed() => {
                    if res.is_err() || *shutdown_rx.borrow() {
                        break;
                    }
                }
            }
        }
    });
}

// ============================================================================
// 2. Time-skip Isolated Candidate Trials (`timeskip.mjs` & `timeskip-fork.mjs`)
// ============================================================================

pub fn timeskip_revision_message(request: &str) -> String {
    format!(
        "You are improving a copy of the user's work. The current folder is that copy: the original is safe and you cannot see it.\n\
Rules:\n\
1. Work only inside the current folder. Never read or write outside it.\n\
2. Make the change the user asked for by creating or editing files here. If the folder is empty, create the file(s) the request needs.\n\
3. Do not delete the user's files unless the request says to.\n\
4. Do not run long programs or start servers.\n\
5. When you are done, answer in one or two plain sentences: what you changed.\n\n\
The request:\n{}",
        request.trim()
    )
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TimeskipRun {
    pub id: String,
    pub phase: String, // "running" | "completed" | "cancelled" | "failed"
    pub workspace: String,
    pub prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chat_id: Option<String>,
    pub started_at: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<u64>,
    #[serde(default)]
    pub attempts: Vec<Value>,
    #[serde(default)]
    pub checkpoints: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selected_checkpoint: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub decision: Option<Value>,
    #[serde(default)]
    pub needs_user_review: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

pub struct TimeskipService {
    state_dir: PathBuf,
    hub: EventHub,
    runs: RwLock<HashMap<String, TimeskipRun>>,
    cancels: Mutex<HashMap<String, CancelToken>>,
    trial_by_chat: Mutex<HashMap<String, String>>,
}

impl TimeskipService {
    pub fn new(data_dir: &Path, hub: EventHub) -> Arc<Self> {
        let state_dir = data_dir.join("timeskip");
        let _ = fs::create_dir_all(&state_dir);
        let mut runs = HashMap::new();
        if let Ok(entries) = fs::read_dir(&state_dir) {
            for ent in entries.flatten() {
                let run_file = ent.path().join("run.json");
                if run_file.is_file() {
                    if let Ok(raw) = fs::read_to_string(&run_file) {
                        if let Ok(mut run) = serde_json::from_str::<TimeskipRun>(&raw) {
                            if run.phase == "running" {
                                run.phase = "interrupted".to_string();
                            }
                            runs.insert(run.id.clone(), run);
                        }
                    }
                }
            }
        }
        Arc::new(Self {
            state_dir,
            hub,
            runs: RwLock::new(runs),
            cancels: Mutex::new(HashMap::new()),
            trial_by_chat: Mutex::new(HashMap::new()),
        })
    }

    pub fn state_dir(&self) -> PathBuf {
        self.state_dir.clone()
    }

    pub fn list(&self) -> Vec<Value> {
        let mut list: Vec<TimeskipRun> = self.runs.read().values().cloned().collect();
        list.sort_by(|a, b| b.started_at.cmp(&a.started_at));
        list.into_iter()
            .filter_map(|r| serde_json::to_value(r).ok())
            .collect()
    }

    pub fn status(&self, id: &str) -> Option<Value> {
        self.runs
            .read()
            .get(id)
            .and_then(|r| serde_json::to_value(r).ok())
    }

    pub fn active_for_chat(&self, chat_id: &str) -> Option<String> {
        self.trial_by_chat.lock().get(chat_id).cloned()
    }

    pub fn measure_folder_too_big(folder: &Path) -> bool {
        const MAX_BYTES: u64 = 512 * 1024 * 1024;
        const MAX_FILES: usize = 20_000;
        let mut bytes = 0u64;
        let mut count = 0usize;
        for entry in WalkDir::new(folder)
            .max_depth(12)
            .into_iter()
            .filter_entry(|e| {
                let name = e.file_name().to_string_lossy();
                !matches!(
                    name.as_ref(),
                    ".git" | ".strata" | "node_modules" | "target" | "__pycache__"
                )
            })
            .flatten()
        {
            if entry.file_type().is_file() {
                count += 1;
                bytes += entry.metadata().map(|m| m.len()).unwrap_or(0);
                if count > MAX_FILES || bytes > MAX_BYTES {
                    return true;
                }
            }
        }
        false
    }

    pub fn start(
        &self,
        workspace: &Path,
        prompt: &str,
        chat_id: Option<String>,
    ) -> Result<Value> {
        if prompt.trim().is_empty() {
            bail!("Say what you want made or improved after /time-skip.");
        }
        if !workspace.is_dir() {
            bail!("Time-skip works on a folder of your own. Choose a folder for this chat, then try again.");
        }
        if Self::measure_folder_too_big(workspace) {
            bail!("This folder is too big to try a change on a copy. Open a smaller folder for this chat, then try again.");
        }
        if let Some(ref cid) = chat_id {
            if self.trial_by_chat.lock().contains_key(cid) {
                bail!("A Time-skip is already running in this chat.");
            }
        }

        let id = format!("ts_{}", &Uuid::new_v4().simple().to_string()[..12]);
        let run_dir = self.state_dir.join(&id);
        let orig_dir = run_dir.join("original");
        let cand_dir = run_dir.join("candidate");
        copy_workspace_tree(workspace, &orig_dir)?;
        copy_workspace_tree(workspace, &cand_dir)?;

        let started_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let run = TimeskipRun {
            id: id.clone(),
            phase: "running".to_string(),
            workspace: workspace.to_string_lossy().to_string(),
            prompt: prompt.trim().to_string(),
            chat_id: chat_id.clone(),
            started_at,
            finished_at: None,
            attempts: Vec::new(),
            checkpoints: Vec::new(),
            selected_checkpoint: None,
            decision: None,
            needs_user_review: true,
            error: None,
        };
        let run_val = serde_json::to_value(&run)?;
        write_json_atomic(&run_dir.join("run.json"), &run_val, true)?;
        self.runs.write().insert(id.clone(), run);
        self.cancels.lock().insert(id.clone(), CancelToken::new());
        if let Some(cid) = chat_id {
            self.trial_by_chat.lock().insert(cid, id);
        }
        self.hub.send("timeskip", run_val.clone());
        Ok(run_val)
    }

    pub fn stop(&self, id: &str) -> bool {
        if let Some(tok) = self.cancels.lock().remove(id) {
            tok.cancel();
        }
        let mut guard = self.runs.write();
        let Some(run) = guard.get_mut(id) else {
            return false;
        };
        if !matches!(
            run.phase.as_str(),
            "completed" | "cancelled" | "failed" | "interrupted"
        ) {
            run.phase = "cancelled".to_string();
            run.finished_at = Some(
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0),
            );
            if let Some(ref cid) = run.chat_id {
                let mut by_chat = self.trial_by_chat.lock();
                if by_chat.get(cid).map(|s| s.as_str()) == Some(id) {
                    by_chat.remove(cid);
                }
            }
            if let Ok(val) = serde_json::to_value(&*run) {
                let _ = write_json_atomic(&self.state_dir.join(id).join("run.json"), &val, true);
                self.hub.send("timeskip", val);
            }
        }
        true
    }

    pub fn files(&self, id: &str) -> Option<Value> {
        let _run = self.runs.read().get(id)?.clone();
        let run_dir = self.state_dir.join(id);
        let orig_dir = run_dir.join("original");
        let cand_dir = run_dir.join("candidate");
        let orig_files = collect_rel_files(&orig_dir);
        let cand_files = collect_rel_files(&cand_dir);
        let mut all: Vec<String> = orig_files
            .iter()
            .chain(cand_files.iter())
            .cloned()
            .collect();
        all.sort();
        all.dedup();

        let mut changed = Vec::new();
        for rel in all.into_iter().take(60) {
            let a = orig_dir.join(&rel);
            let b = cand_dir.join(&rel);
            let status = match (a.is_file(), b.is_file()) {
                (false, true) => "added",
                (true, false) => "removed",
                (true, true) => {
                    if fs::read(&a).ok() == fs::read(&b).ok() {
                        continue;
                    }
                    "modified"
                }
                _ => continue,
            };
            changed.push(json!({
                "path": rel,
                "status": status,
                "before": fs::read_to_string(&a).ok().filter(|s| s.len() <= 200_000),
                "after": fs::read_to_string(&b).ok().filter(|s| s.len() <= 200_000),
            }));
        }
        Some(json!({
            "id": id,
            "files": changed,
        }))
    }

    pub fn image(&self, id: &str, rel_path: &str, version: Option<&str>) -> Option<(PathBuf, &'static str)> {
        let _run = self.runs.read().get(id)?;
        if rel_path.is_empty() || rel_path.contains("..") || Path::new(rel_path).is_absolute() {
            return None;
        }
        let sub = if version == Some("original") || version == Some("before") {
            "original"
        } else {
            "candidate"
        };
        let base = self.state_dir.join(id).join(sub).canonicalize().ok()?;
        let target = base.join(rel_path).canonicalize().ok()?;
        if !target.starts_with(&base) || !target.is_file() {
            return None;
        }
        let ext = target
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let mime = match ext.as_str() {
            "png" => "image/png",
            "jpg" | "jpeg" => "image/jpeg",
            "webp" => "image/webp",
            "gif" => "image/gif",
            "svg" => "image/svg+xml",
            _ => return None,
        };
        Some((target, mime))
    }

    pub fn apply(&self, id: &str, restore: bool, dry_run: bool) -> Result<Value> {
        let run = self
            .runs
            .read()
            .get(id)
            .cloned()
            .context("No such Time-skip run.")?;
        let src_dir = self
            .state_dir
            .join(id)
            .join(if restore { "original" } else { "candidate" });
        if !src_dir.is_dir() {
            bail!("Candidate files for this Time-skip run are no longer available.");
        }
        let dst_dir = PathBuf::from(&run.workspace);
        let files = collect_rel_files(&src_dir);
        if !dry_run {
            copy_workspace_tree(&src_dir, &dst_dir)?;
        }
        Ok(json!({
            "id": id,
            "applied": !dry_run,
            "restored": restore,
            "files": files,
        }))
    }
}

fn copy_workspace_tree(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)?;
    for entry in WalkDir::new(src)
        .max_depth(12)
        .into_iter()
        .filter_entry(|e| {
            let n = e.file_name().to_string_lossy();
            !matches!(
                n.as_ref(),
                ".git" | ".strata" | "node_modules" | "target" | "__pycache__"
            )
        })
        .flatten()
    {
        let Ok(rel) = entry.path().strip_prefix(src) else {
            continue;
        };
        if rel.as_os_str().is_empty() {
            continue;
        }
        let target = dst.join(rel);
        if entry.file_type().is_dir() {
            fs::create_dir_all(&target)?;
        } else if entry.file_type().is_file() {
            if let Some(p) = target.parent() {
                fs::create_dir_all(p)?;
            }
            fs::copy(entry.path(), &target)?;
        }
    }
    Ok(())
}

fn collect_rel_files(root: &Path) -> Vec<String> {
    let mut out = Vec::new();
    if !root.is_dir() {
        return out;
    }
    for entry in WalkDir::new(root).max_depth(12).into_iter().flatten() {
        if entry.file_type().is_file() {
            if let Ok(rel) = entry.path().strip_prefix(root) {
                out.push(rel.to_string_lossy().replace('\\', "/"));
            }
        }
    }
    out.sort();
    out
}

// ============================================================================
// 3. Engine Tuning Surface (`/api/tune/*` & `/api/native/tune/*`)
// ============================================================================

pub struct TuningService {
    state_dir: PathBuf,
    presets_file: PathBuf,
    presets: RwLock<Vec<Value>>,
}

impl TuningService {
    pub fn new(data_dir: &Path) -> Self {
        let state_dir = data_dir.join("native-tune");
        let _ = fs::create_dir_all(&state_dir);
        let presets_file = state_dir.join("presets.json");
        let presets = if presets_file.is_file() {
            read_json_or(&presets_file, json!([]))
                .as_array()
                .cloned()
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        Self {
            state_dir,
            presets_file,
            presets: RwLock::new(presets),
        }
    }

    pub fn state_dir(&self) -> String {
        self.state_dir.to_string_lossy().to_string()
    }

    pub fn jobs(&self) -> Vec<Value> {
        Vec::new()
    }

    pub fn job(&self, _id: &str) -> Option<Value> {
        None
    }

    pub fn plan(&self, body: &Value) -> Result<Value> {
        let engine = body
            .get("engine")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if engine.is_empty() {
            bail!("Select an engine binary to compute a tuning plan.");
        }
        Ok(json!({
            "engine": engine,
            "backend": body.get("backend").cloned().unwrap_or(Value::Null),
            "trials": body.get("trials").and_then(|v| v.as_u64()).unwrap_or(8),
            "repeats": body.get("repeats").and_then(|v| v.as_u64()).unwrap_or(2),
            "knobs": [],
        }))
    }

    pub fn presets_list(&self) -> Value {
        json!({ "presets": self.presets.read().clone() })
    }

    pub fn tune_status(&self, model: Option<&str>) -> Value {
        json!({
            "model": model,
            "tuned": false,
            "activePresetId": Value::Null,
        })
    }

    pub fn tune_effective(&self, model: Option<&str>) -> Value {
        json!({
            "model": model,
            "applied": false,
            "values": {},
        })
    }

    pub fn preset_action(&self, action: &str, id: &str, body: &Value) -> Result<Value> {
        let mut guard = self.presets.write();
        match action {
            "delete" => {
                guard.retain(|p| p.get("id").and_then(|v| v.as_str()) != Some(id));
            }
            "rename" => {
                let name = body
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim();
                if name.is_empty() {
                    bail!("Enter a preset name.");
                }
                if let Some(p) = guard
                    .iter_mut()
                    .find(|p| p.get("id").and_then(|v| v.as_str()) == Some(id))
                {
                    p["name"] = json!(name);
                }
            }
            "apply" | "undo" => {}
            _ => bail!("Unknown tuning preset action."),
        }
        let val = Value::Array(guard.clone());
        let _ = write_json_atomic(&self.presets_file, &val, true);
        Ok(json!({ "ok": true, "presets": val }))
    }
}
