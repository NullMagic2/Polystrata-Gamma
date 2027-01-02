//! Durable per-chat file storage (`chat-store.mjs`) and helper history records (`chat-helper-records.mjs`).
//!
//! Layout under `<data_dir>/chats/`:
//! - `index.json`: `{ "v": 1, "savedAt": ISO, "chats": [{ id, rev, createdAt, updatedAt, bytes, title }] }`
//! - `<id>.json`: `{ "v": 1, "rev": N, "savedAt": ISO, "session": <verbatim session JSON> }`
//! - `conflicts/<id>.rev<N>.json`: displaced revision when `x-strata-base-rev` is behind (up to 5 kept)
//! - `helpers/<id>.json`: helper messages and archive status

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use axum::http::StatusCode;
use parking_lot::Mutex;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use strata_core::paths::private_mkdir;
use uuid::Uuid;

use crate::util::{now_iso, write_bytes_atomic, write_json_atomic};

pub const CHAT_FORMAT: u64 = 1;
const KEEP_CONFLICTS: usize = 5;
const NEWER_TEXT: &str =
    "This chat was saved by a newer version of PolyStrata. Update PolyStrata to open it.";

#[derive(Debug, Clone)]
pub struct ChatStoreError {
    pub status: StatusCode,
    pub message: String,
    pub code: String,
}

impl ChatStoreError {
    pub fn new(status: StatusCode, message: impl Into<String>, code: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
            code: code.into(),
        }
    }

    pub fn from_io(err: std::io::Error) -> Self {
        #[cfg(unix)]
        if let Some(raw) = err.raw_os_error() {
            if matches!(raw, libc::ENOSPC | libc::EDQUOT | libc::EFBIG) {
                return Self::new(
                    StatusCode::INSUFFICIENT_STORAGE,
                    "The disk is full.",
                    "disk-full",
                );
            }
            if matches!(raw, libc::EACCES | libc::EPERM | libc::EROFS) {
                return Self::new(
                    StatusCode::FORBIDDEN,
                    "PolyStrata may not write its chat folder.",
                    "permission",
                );
            }
        }
        if err.kind() == std::io::ErrorKind::PermissionDenied {
            return Self::new(
                StatusCode::FORBIDDEN,
                "PolyStrata may not write its chat folder.",
                "permission",
            );
        }
        Self::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            err.to_string(),
            "write-failed",
        )
    }
}

pub fn valid_chat_id(id: &str) -> bool {
    if id.is_empty() || id.len() > 128 {
        return false;
    }
    let mut chars = id.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_alphanumeric() {
        return false;
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-')) {
        return false;
    }
    let reserved = Regex::new(r"(?i)^(con|prn|aux|nul|com\d|lpt\d|index|import|conflicts)(\.|$)").unwrap();
    !reserved.is_match(id)
}

pub fn valid_helper_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 160
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | ':' | '@' | '-'))
}

pub fn is_busy_helper(row: &Value) -> bool {
    matches!(
        row.get("status").and_then(|v| v.as_str()),
        Some("working") | Some("queued")
    )
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatIndexEntry {
    pub id: String,
    pub rev: u64,
    #[serde(rename = "createdAt")]
    pub created_at: Option<Value>,
    #[serde(rename = "updatedAt")]
    pub updated_at: Option<Value>,
    pub bytes: u64,
    pub title: String,
}

struct ChatStoreInner {
    index: HashMap<String, ChatIndexEntry>,
    index_dirty: bool,
    damaged: HashSet<String>,
    newer: HashSet<String>,
}

pub struct ChatStore {
    pub root: PathBuf,
    conflicts_dir: PathBuf,
    inner: Mutex<ChatStoreInner>,
}

impl ChatStore {
    pub fn new(data_dir: &Path) -> Self {
        let root = data_dir.join("chats");
        let conflicts_dir = root.join("conflicts");
        let _ = private_mkdir(&root);

        let mut inner = ChatStoreInner {
            index: HashMap::new(),
            index_dirty: false,
            damaged: HashSet::new(),
            newer: HashSet::new(),
        };
        Self::load_sync(&root, &mut inner);

        Self {
            root,
            conflicts_dir,
            inner: Mutex::new(inner),
        }
    }

    fn file_of(&self, id: &str) -> PathBuf {
        self.root.join(format!("{id}.json"))
    }

    fn entry_of(id: &str, rev: u64, session: &Value, bytes: u64) -> ChatIndexEntry {
        let title = session
            .get("title")
            .and_then(|v| v.as_str())
            .map(|s| s.chars().take(200).collect::<String>())
            .unwrap_or_default();
        ChatIndexEntry {
            id: id.to_string(),
            rev,
            created_at: session.get("createdAt").cloned(),
            updated_at: session.get("updatedAt").cloned(),
            bytes,
            title,
        }
    }

    fn load_sync(root: &Path, inner: &mut ChatStoreInner) {
        let Ok(rd) = fs::read_dir(root) else { return };
        let mut chat_ids = Vec::new();
        for ent in rd.flatten() {
            let name = ent.file_name().to_string_lossy().into_owned();
            if name.contains(".tmp-") {
                let _ = fs::remove_file(ent.path());
                continue;
            }
            if name.ends_with(".json") && name != "index.json" {
                let stem = &name[..name.len() - 5];
                if valid_chat_id(stem) {
                    chat_ids.push(stem.to_string());
                }
            }
        }

        let index_path = root.join("index.json");
        let mut saved_index: HashMap<String, ChatIndexEntry> = HashMap::new();
        let mut index_mtime_ms: Option<u128> = None;
        if let Ok(raw_idx) = fs::read_to_string(&index_path) {
            if let Ok(parsed) = serde_json::from_str::<Value>(&raw_idx) {
                if parsed.get("v").and_then(|v| v.as_u64()) == Some(CHAT_FORMAT) {
                    if let Some(arr) = parsed.get("chats").and_then(|v| v.as_array()) {
                        for item in arr {
                            if let Ok(entry) = serde_json::from_value::<ChatIndexEntry>(item.clone()) {
                                if valid_chat_id(&entry.id) {
                                    saved_index.insert(entry.id.clone(), entry);
                                }
                            }
                        }
                        index_mtime_ms = fs::metadata(&index_path)
                            .ok()
                            .and_then(|m| m.modified().ok())
                            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                            .map(|d| d.as_millis());
                    }
                }
            }
        }

        for id in chat_ids {
            let fpath = root.join(format!("{id}.json"));
            if let (Some(known), Some(idx_ms)) = (saved_index.get(&id), index_mtime_ms) {
                if let Ok(meta) = fs::metadata(&fpath) {
                    let f_ms = meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map(|d| d.as_millis())
                        .unwrap_or(u128::MAX);
                    if f_ms < idx_ms && meta.len() == known.bytes && known.rev > 0 {
                        inner.index.insert(id, known.clone());
                        continue;
                    }
                }
            }

            match fs::read_to_string(&fpath) {
                Ok(raw) => match serde_json::from_str::<Value>(&raw) {
                    Ok(parsed) => {
                        let v = parsed.get("v").and_then(|v| v.as_u64());
                        if let Some(ver) = v {
                            if ver > CHAT_FORMAT {
                                inner.newer.insert(id);
                                continue;
                            }
                        }
                        let sess = parsed.get("session");
                        let sess_id = sess.and_then(|s| s.get("id")).and_then(|v| v.as_str());
                        if v != Some(CHAT_FORMAT) || sess_id != Some(id.as_str()) {
                            inner.damaged.insert(id);
                            continue;
                        }
                        let rev = parsed.get("rev").and_then(|v| v.as_u64()).unwrap_or(1).max(1);
                        let bytes = raw.len() as u64;
                        inner.index.insert(
                            id.clone(),
                            Self::entry_of(&id, rev, sess.unwrap(), bytes),
                        );
                    }
                    Err(_) => {
                        inner.damaged.insert(id);
                    }
                },
                Err(_) => {
                    inner.damaged.insert(id);
                }
            }
        }
    }

    fn write_index_locked(&self, inner: &mut ChatStoreInner) {
        inner.index_dirty = false;
        let list: Vec<&ChatIndexEntry> = inner.index.values().collect();
        let payload = json!({
            "v": CHAT_FORMAT,
            "savedAt": now_iso(),
            "chats": list,
        });
        if let Ok(bytes) = serde_json::to_vec(&payload) {
            if write_bytes_atomic(&self.root.join("index.json"), &bytes, true).is_err() {
                inner.index_dirty = true;
            }
        }
    }

    fn keep_displaced(&self, id: &str, rev: u64) -> Result<(), ChatStoreError> {
        fs::create_dir_all(&self.conflicts_dir).map_err(ChatStoreError::from_io)?;
        let dst = self.conflicts_dir.join(format!("{id}.rev{rev}.json"));
        fs::copy(self.file_of(id), &dst).map_err(ChatStoreError::from_io)?;

        let prefix = format!("{id}.rev");
        let mut mine: Vec<(u64, PathBuf)> = Vec::new();
        if let Ok(rd) = fs::read_dir(&self.conflicts_dir) {
            for ent in rd.flatten() {
                let name = ent.file_name().to_string_lossy().into_owned();
                if let Some(rest) = name.strip_prefix(&prefix) {
                    if let Some(num_s) = rest.strip_suffix(".json") {
                        if let Ok(r_num) = num_s.parse::<u64>() {
                            mine.push((r_num, ent.path()));
                        }
                    }
                }
            }
        }
        mine.sort_by_key(|(n, _)| *n);
        if mine.len() > KEEP_CONFLICTS {
            let excess = mine.len() - KEEP_CONFLICTS;
            for (_, old_path) in mine.into_iter().take(excess) {
                let _ = fs::remove_file(old_path);
            }
        }
        Ok(())
    }

    pub fn list(&self) -> Value {
        let inner = self.inner.lock();
        let mut chats: Vec<ChatIndexEntry> = inner.index.values().cloned().collect();
        chats.sort_by(|a, b| {
            let ca = a
                .created_at
                .as_ref()
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let cb = b
                .created_at
                .as_ref()
                .and_then(|v| v.as_str())
                .unwrap_or("");
            cb.cmp(ca).then_with(|| a.id.cmp(&b.id))
        });
        let mut damaged: Vec<String> = inner.damaged.iter().cloned().collect();
        damaged.sort();
        let mut newer: Vec<String> = inner.newer.iter().cloned().collect();
        newer.sort();
        json!({
            "v": CHAT_FORMAT,
            "chats": chats,
            "damaged": damaged,
            "newer": newer,
        })
    }

    pub fn rev(&self, id: &str) -> u64 {
        self.inner
            .lock()
            .index
            .get(id)
            .map(|e| e.rev)
            .unwrap_or(0)
    }

    pub fn ids(&self) -> HashSet<String> {
        self.inner.lock().index.keys().cloned().collect()
    }

    /// Read the stored envelope text (`{"v":1,"rev":...,"savedAt":...,"session":...}`) verbatim.
    pub fn read(&self, id: &str) -> Result<Option<String>, ChatStoreError> {
        if !valid_chat_id(id) {
            return Ok(None);
        }
        {
            let inner = self.inner.lock();
            if !inner.index.contains_key(id) {
                return Ok(None);
            }
        }
        match fs::read_to_string(self.file_of(id)) {
            Ok(text) => Ok(Some(text)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                self.inner.lock().index.remove(id);
                Ok(None)
            }
            Err(e) => Err(ChatStoreError::from_io(e)),
        }
    }

    /// Parse and return the `session` object of a saved chat, if present.
    pub fn read_session_value(&self, id: &str) -> Option<Value> {
        let text = self.read(id).ok()??;
        let parsed: Value = serde_json::from_str(&text).ok()?;
        parsed.get("session").cloned()
    }

    /// Save a chat session verbatim (text splice, preserving every property and interaction deletion).
    pub fn save(
        &self,
        id: &str,
        session_text: &str,
        base_rev: Option<u64>,
        durable: bool,
    ) -> Result<Value, ChatStoreError> {
        if !valid_chat_id(id) {
            return Err(ChatStoreError::new(
                StatusCode::BAD_REQUEST,
                "That is not a chat id.",
                "bad-id",
            ));
        }
        let session: Value = serde_json::from_str(session_text).map_err(|_| {
            ChatStoreError::new(
                StatusCode::BAD_REQUEST,
                "The chat must be JSON.",
                "bad-json",
            )
        })?;
        let Some(sess_obj) = session.as_object() else {
            return Err(ChatStoreError::new(
                StatusCode::BAD_REQUEST,
                "The chat does not match its id.",
                "bad-chat",
            ));
        };
        if sess_obj.get("id").and_then(|v| v.as_str()) != Some(id) {
            return Err(ChatStoreError::new(
                StatusCode::BAD_REQUEST,
                "The chat does not match its id.",
                "bad-chat",
            ));
        }

        let trimmed_body = session_text.trim();
        let mut inner = self.inner.lock();
        if inner.newer.contains(id) {
            return Err(ChatStoreError::new(
                StatusCode::CONFLICT,
                NEWER_TEXT,
                "newer-format",
            ));
        }

        let current_rev = inner.index.get(id).map(|e| e.rev);
        let next_rev = current_rev.unwrap_or(0) + 1;
        let mut conflict = false;
        if let (Some(cur_r), Some(base_r)) = (current_rev, base_rev) {
            if base_r != cur_r {
                conflict = true;
                self.keep_displaced(id, cur_r)?;
            }
        }

        let saved_at_json =
            serde_json::to_string(&now_iso()).unwrap_or_else(|_| "\"\"".to_string());
        let envelope = format!(
            "{{\"v\":{CHAT_FORMAT},\"rev\":{next_rev},\"savedAt\":{saved_at_json},\"session\":{trimmed_body}}}"
        );

        write_bytes_atomic(&self.file_of(id), envelope.as_bytes(), durable)
            .map_err(ChatStoreError::from_io)?;

        let bytes = envelope.len() as u64;
        let existed = current_rev.is_some();
        inner
            .index
            .insert(id.to_string(), Self::entry_of(id, next_rev, &session, bytes));
        inner.damaged.remove(id);

        if !durable && existed {
            inner.index_dirty = true;
        } else {
            self.write_index_locked(&mut inner);
        }

        Ok(json!({
            "id": id,
            "rev": next_rev,
            "bytes": bytes,
            "conflict": conflict,
        }))
    }

    pub fn remove(&self, id: &str) -> Result<Value, ChatStoreError> {
        if !valid_chat_id(id) {
            return Err(ChatStoreError::new(
                StatusCode::BAD_REQUEST,
                "That is not a chat id.",
                "bad-id",
            ));
        }
        let mut inner = self.inner.lock();
        if inner.newer.contains(id) {
            return Err(ChatStoreError::new(
                StatusCode::CONFLICT,
                NEWER_TEXT,
                "newer-format",
            ));
        }
        match fs::remove_file(self.file_of(id)) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(ChatStoreError::from_io(e)),
        }

        let prefix = format!("{id}.rev");
        if let Ok(rd) = fs::read_dir(&self.conflicts_dir) {
            for ent in rd.flatten() {
                let name = ent.file_name().to_string_lossy().into_owned();
                if let Some(rest) = name.strip_prefix(&prefix) {
                    if let Some(num_s) = rest.strip_suffix(".json") {
                        if !num_s.is_empty() && num_s.bytes().all(|b| b.is_ascii_digit()) {
                            let _ = fs::remove_file(ent.path());
                        }
                    }
                }
            }
        }

        let had = inner.index.remove(id).is_some();
        inner.damaged.remove(id);
        self.write_index_locked(&mut inner);
        Ok(json!({
            "id": id,
            "removed": had,
        }))
    }

    pub fn import_many(&self, sessions: Option<&Vec<Value>>) -> Value {
        let mut imported = Vec::new();
        let mut skipped = Vec::new();
        let mut failed = Vec::new();

        for session in sessions.into_iter().flatten() {
            let id = session
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if !valid_chat_id(id) {
                failed.push(json!({ "id": id, "error": "not a chat id" }));
                continue;
            }
            if self.inner.lock().index.contains_key(id) {
                skipped.push(Value::String(id.to_string()));
                continue;
            }
            let raw = match serde_json::to_string(session) {
                Ok(s) => s,
                Err(e) => {
                    failed.push(json!({ "id": id, "error": e.to_string() }));
                    continue;
                }
            };
            match self.save(id, &raw, None, true) {
                Ok(_) => imported.push(Value::String(id.to_string())),
                Err(err) => {
                    let is_full = err.code == "disk-full";
                    failed.push(json!({
                        "id": id,
                        "error": err.message,
                        "code": err.code,
                    }));
                    if is_full {
                        break;
                    }
                }
            }
        }

        json!({
            "imported": imported,
            "skipped": skipped,
            "failed": failed,
        })
    }

    pub fn flush_index(&self) {
        let mut inner = self.inner.lock();
        if inner.index_dirty {
            self.write_index_locked(&mut inner);
        }
    }
}

/// Host-owned helper records (`<chats_root>/helpers/<chatId>.json`, `chat-helper-records.mjs`).
pub struct HelperRecords {
    dir: PathBuf,
    lock: Mutex<()>,
}

impl HelperRecords {
    pub fn new(chats_root: &Path) -> Self {
        Self {
            dir: chats_root.join("helpers"),
            lock: Mutex::new(()),
        }
    }

    fn file_of(&self, chat_id: &str) -> Result<PathBuf, String> {
        if !valid_chat_id(chat_id) {
            return Err("That is not a chat id.".to_string());
        }
        Ok(self.dir.join(format!("{chat_id}.json")))
    }

    pub fn read(&self, chat_id: &str) -> Result<Map<String, Value>, String> {
        let path = self.file_of(chat_id)?;
        let _g = self.lock.lock();
        match fs::read_to_string(&path) {
            Ok(raw) => serde_json::from_str::<Map<String, Value>>(&raw)
                .map_err(|e| format!("Corrupt helper record: {e}")),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Map::new()),
            Err(e) => Err(e.to_string()),
        }
    }

    pub fn record_message(
        &self,
        chat_id: &str,
        helper_id: &str,
        message_id: Option<&str>,
        delivery: Option<&str>,
        text: &str,
    ) -> Result<Value, String> {
        let path = self.file_of(chat_id)?;
        let _g = self.lock.lock();
        let _ = private_mkdir(&self.dir);
        let mut records: Map<String, Value> = fs::read_to_string(&path)
            .ok()
            .and_then(|r| serde_json::from_str(&r).ok())
            .unwrap_or_default();

        let msg_id = message_id
            .filter(|s| !s.is_empty())
            .map(String::from)
            .unwrap_or_else(|| Uuid::new_v4().to_string());
        let msg = json!({
            "id": msg_id,
            "text": text,
            "at": now_iso(),
            "delivery": delivery,
        });

        let mut prev = records
            .get(helper_id)
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();
        let mut msgs = prev
            .get("messages")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        if !msgs
            .iter()
            .any(|m| m.get("id").and_then(|v| v.as_str()) == Some(msg_id.as_str()))
        {
            msgs.push(msg.clone());
            prev.insert("messages".to_string(), Value::Array(msgs));
            records.insert(helper_id.to_string(), Value::Object(prev));
        }

        write_json_atomic(&path, &Value::Object(records), false).map_err(|e| e.to_string())?;
        Ok(msg)
    }

    pub fn archive(
        &self,
        chat_id: &str,
        ids: &[String],
        archived: bool,
    ) -> Result<Map<String, Value>, String> {
        let path = self.file_of(chat_id)?;
        let _g = self.lock.lock();
        let _ = private_mkdir(&self.dir);
        let mut records: Map<String, Value> = fs::read_to_string(&path)
            .ok()
            .and_then(|r| serde_json::from_str(&r).ok())
            .unwrap_or_default();

        for id in ids {
            let prev = records.get(id).and_then(|v| v.as_object()).cloned();
            let msgs = prev
                .as_ref()
                .and_then(|p| p.get("messages"))
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            if !archived && msgs.is_empty() {
                records.remove(id);
            } else {
                let mut row = Map::new();
                if !msgs.is_empty() {
                    row.insert("messages".to_string(), Value::Array(msgs));
                }
                if archived {
                    row.insert("archived".to_string(), Value::Bool(true));
                }
                records.insert(id.clone(), Value::Object(row));
            }
        }

        write_json_atomic(&path, &Value::Object(records.clone()), false)
            .map_err(|e| e.to_string())?;
        Ok(records)
    }

    pub fn forget(&self, chat_id: &str) {
        if let Ok(path) = self.file_of(chat_id) {
            let _g = self.lock.lock();
            let _ = fs::remove_file(path);
        }
    }
}
