//! Chat uploads (`chat-uploads.mjs`), native window file drops (`native-drop.mjs`),
//! per-chat folders & file operations (`chat-files.mjs`, `artifacts.mjs`, `oversize.mjs`),
//! user rules (`user-rules.mjs`), and skills materialization & selection (`skill-files.mjs`, `skill-selection.mjs`).

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant, UNIX_EPOCH};

use anyhow::{bail, Result};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode};
use base64::Engine as _;
use parking_lot::{Mutex, RwLock};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use strata_core::paths::home_dir;
use url::Url;
use uuid::Uuid;

use crate::hub::EventHub;
use crate::store::HostStore;
use crate::util::{compact_timestamp, now_iso, path_to_file_url, write_bytes_atomic, write_json_atomic};

pub const MAX_UPLOAD_BYTES: usize = 100 * 1024 * 1024;
pub const MAX_IMAGE_BYTES: usize = 6 * 1024 * 1024;
pub const MAX_IMAGES: usize = 4;
pub const RULES_MAX_BYTES: usize = 65_536;
const MAX_PREVIEW_TEXT: u64 = 1_000_000;
const DROP_MAX_FILES: usize = 10;
const DROP_KEEP_DURATION: Duration = Duration::from_secs(120);

/// Recorded external opener invocations when `STRATA_OPENER=record` is active (for unit/integration tests).
static RECORDED_OPENS: OnceLock<Mutex<Vec<Vec<String>>>> = OnceLock::new();

pub fn recorded_opens() -> Vec<Vec<String>> {
    RECORDED_OPENS
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .clone()
}

pub fn clear_recorded_opens() {
    RECORDED_OPENS
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .clear();
}

// ============================================================================
// 1. Pending Chat Attachments (`chat-files.mjs::createAttachments`)
// ============================================================================

#[derive(Default)]
pub struct ChatAttachments {
    table: Mutex<HashMap<String, Vec<String>>>,
}

impl ChatAttachments {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn list(&self, chat_id: &str) -> Vec<String> {
        self.table
            .lock()
            .get(chat_id)
            .cloned()
            .unwrap_or_default()
    }

    pub fn add(&self, chat_id: &str, file: String) -> Vec<String> {
        let mut guard = self.table.lock();
        let list = guard.entry(chat_id.to_string()).or_default();
        if !list.contains(&file) {
            list.push(file);
        }
        if list.len() > 10 {
            let drain_n = list.len() - 10;
            list.drain(0..drain_n);
        }
        list.clone()
    }

    pub fn remove(&self, chat_id: &str, file: &str) -> Vec<String> {
        let mut guard = self.table.lock();
        let list = guard.entry(chat_id.to_string()).or_default();
        list.retain(|f| f != file);
        list.clone()
    }

    pub fn take(&self, chat_id: &str) -> Vec<String> {
        self.table.lock().remove(chat_id).unwrap_or_default()
    }
}

pub fn with_attachments_prefix(message: &str, files: &[String]) -> String {
    if files.is_empty() {
        return message.to_string();
    }
    let refs: Vec<String> = files
        .iter()
        .map(|f| {
            if f.chars().any(char::is_whitespace) {
                format!("@\"{f}\"")
            } else {
                format!("@{f}")
            }
        })
        .collect();
    format!("{} {}", refs.join(" "), message)
}

// ============================================================================
// 2. Chat Uploads (`chat-uploads.mjs`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct UploadError {
    pub status: StatusCode,
    pub code: &'static str,
    pub message: String,
}

impl UploadError {
    fn bad(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            code: "bad-upload",
            message: message.into(),
        }
    }

    fn bad_image(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            code: "bad-image",
            message: message.into(),
        }
    }

    fn too_big(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::PAYLOAD_TOO_LARGE,
            code: "too-big",
            message: message.into(),
        }
    }
}

struct RawUploadItem {
    name: String,
    mime_type: String,
    bytes: Vec<u8>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredImageMeta {
    pub id: String,
    #[serde(rename = "chatId")]
    pub chat_id: String,
    pub name: String,
    #[serde(rename = "type")]
    pub mime_type: String,
    pub size: usize,
    pub file: String,
    pub kind: String,
}

pub struct ChatUploads {
    dir: PathBuf,
    index: Mutex<HashMap<String, StoredImageMeta>>,
}

impl ChatUploads {
    pub fn new(uploads_dir: PathBuf) -> Self {
        let _ = fs::create_dir_all(&uploads_dir);
        Self {
            dir: uploads_dir,
            index: Mutex::new(HashMap::new()),
        }
    }

    fn meta_file(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.json"))
    }

    fn load_meta(&self, id: &str) -> Option<StoredImageMeta> {
        {
            let guard = self.index.lock();
            if let Some(m) = guard.get(id) {
                return Some(m.clone());
            }
        }
        let raw = fs::read_to_string(self.meta_file(id)).ok()?;
        let meta: StoredImageMeta = serde_json::from_str(&raw).ok()?;
        self.index.lock().insert(id.to_string(), meta.clone());
        Some(meta)
    }

    fn valid_upload_id(id: &str) -> bool {
        (8..=128).contains(&id.len())
            && id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
    }

    pub fn accept(
        &self,
        chat_id: &str,
        body: &[u8],
        content_type: Option<&str>,
        query_name: Option<&str>,
        preferred_id: Option<&str>,
        as_file: bool,
        chat_root: &Path,
        attachments: &ChatAttachments,
    ) -> Result<Vec<Value>, UploadError> {
        let ct = content_type.unwrap_or("").trim();
        let ct_lower = ct.to_ascii_lowercase();

        let files: Vec<RawUploadItem> = if ct_lower.starts_with("multipart/form-data") {
            parse_multipart_body(body, ct)?
        } else if ct_lower.starts_with("application/json") {
            let text = std::str::from_utf8(body)
                .map_err(|_| UploadError::bad("This upload is not valid UTF-8 JSON."))?;
            let parsed: Value = serde_json::from_str(if text.trim().is_empty() { "{}" } else { text })
                .map_err(|_| UploadError::bad("Body must be JSON."))?;
            let list: Vec<Value> = if let Some(arr) = parsed.get("files").and_then(|v| v.as_array()) {
                arr.clone()
            } else {
                vec![parsed]
            };
            let data_re = Regex::new(r"^data:([^;,]+);base64,([A-Za-z0-9+/=\s]+)$").unwrap();
            let mut items = Vec::with_capacity(list.len());
            for item in list {
                let raw_url = item
                    .get("dataUrl")
                    .or_else(|| item.get("url"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                let Some(caps) = data_re.captures(raw_url.trim()) else {
                    return Err(UploadError::bad(
                        "A picture must be sent as a data address (data:image/png;base64,...).",
                    ));
                };
                let mime = caps[1].trim().to_ascii_lowercase();
                let b64_clean: String = caps[2].chars().filter(|c| !c.is_whitespace()).collect();
                let decoded = base64::engine::general_purpose::STANDARD
                    .decode(b64_clean)
                    .map_err(|_| {
                        UploadError::bad(
                            "A picture must be sent as a data address (data:image/png;base64,...).",
                        )
                    })?;
                let name = item
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Picture")
                    .to_string();
                items.push(RawUploadItem {
                    name,
                    mime_type: mime,
                    bytes: decoded,
                });
            }
            items
        } else {
            let mime = ct
                .split(';')
                .next()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("application/octet-stream")
                .to_ascii_lowercase();
            vec![RawUploadItem {
                name: query_name.unwrap_or("file").to_string(),
                mime_type: mime,
                bytes: body.to_vec(),
            }]
        };

        if files.len() > 10 {
            return Err(UploadError::bad("Drop up to ten files at a time."));
        }

        let single_preferred = if files.len() == 1 {
            preferred_id.filter(|id| Self::valid_upload_id(id))
        } else {
            None
        };
        let mut results = Vec::with_capacity(files.len());
        for f in files {
            results.push(self.save_one(chat_id, f, single_preferred, as_file, chat_root, attachments)?);
        }
        Ok(results)
    }

    fn save_one(
        &self,
        chat_id: &str,
        f: RawUploadItem,
        preferred_id: Option<&str>,
        as_file: bool,
        chat_root: &Path,
        attachments: &ChatAttachments,
    ) -> Result<Value, UploadError> {
        let sname = safe_upload_name(&f.name);
        if f.bytes.len() > MAX_UPLOAD_BYTES {
            return Err(UploadError::too_big(format!(
                "\"{sname}\" is bigger than {} MB.",
                MAX_UPLOAD_BYTES / 1024 / 1024
            )));
        }

        let magic_image = if as_file {
            None
        } else {
            detect_image_magic(&f.bytes)
        };

        if let Some((real_mime, ext)) = magic_image {
            if f.bytes.len() > MAX_IMAGE_BYTES {
                return Err(UploadError::too_big(format!(
                    "The picture \"{sname}\" is bigger than {} MB. Choose a smaller one.",
                    MAX_IMAGE_BYTES / 1024 / 1024
                )));
            }
            let id = preferred_id
                .map(String::from)
                .unwrap_or_else(|| Uuid::new_v4().to_string());
            let file_path = self.dir.join(format!("{id}.{ext}"));
            if let Some(prev) = self.load_meta(&id) {
                let prev_path = PathBuf::from(&prev.file);
                if prev_path != file_path {
                    let _ = fs::remove_file(prev_path);
                }
            }
            fs::write(&file_path, &f.bytes)
                .map_err(|e| UploadError::bad(format!("Could not save upload: {e}")))?;
            let meta = StoredImageMeta {
                id: id.clone(),
                chat_id: chat_id.to_string(),
                name: sname.clone(),
                mime_type: real_mime.to_string(),
                size: f.bytes.len(),
                file: file_path.to_string_lossy().into_owned(),
                kind: "image".to_string(),
            };
            if let Ok(meta_bytes) = serde_json::to_vec(&meta) {
                let _ = fs::write(self.meta_file(&id), meta_bytes);
            }
            self.index.lock().insert(id.clone(), meta);
            return Ok(json!({
                "id": id,
                "kind": "image",
                "name": sname,
                "type": real_mime,
                "size": f.bytes.len(),
                "url": format!("/api/chat/upload/{id}"),
            }));
        }

        if !as_file && f.mime_type.starts_with("image/") && !is_file_image_mime(&f.mime_type) {
            return Err(UploadError::bad_image(format!(
                "\"{sname}\" is a picture type the model cannot read. Use PNG, JPEG or WebP."
            )));
        }

        let target_dir = chat_root.join(".strata").join("attachments");
        fs::create_dir_all(&target_dir)
            .map_err(|e| UploadError::bad(format!("Could not create attachment directory: {e}")))?;

        let (stem, ext) = split_stem_and_ext(&sname);
        let mut candidate_name = sname.clone();
        let mut counter = 1usize;
        while target_dir.join(&candidate_name).exists() {
            counter += 1;
            candidate_name = if ext.is_empty() {
                format!("{stem}-{counter}")
            } else {
                format!("{stem}-{counter}.{ext}")
            };
        }

        let dest_path = target_dir.join(&candidate_name);
        fs::write(&dest_path, &f.bytes)
            .map_err(|e| UploadError::bad(format!("Could not write attachment: {e}")))?;
        let dest_str = dest_path.to_string_lossy().into_owned();
        attachments.add(chat_id, dest_str.clone());

        Ok(json!({
            "id": Value::Null,
            "kind": "file",
            "name": candidate_name,
            "type": f.mime_type,
            "size": f.bytes.len(),
            "path": dest_str,
            "attached": true,
        }))
    }

    pub fn get_image(&self, id: &str) -> Option<(Vec<u8>, String, String, String)> {
        let meta = self.load_meta(id)?;
        if meta.kind != "image" {
            return None;
        }
        let bytes = fs::read(&meta.file).ok()?;
        Some((bytes, meta.mime_type, meta.name, meta.chat_id))
    }

    pub fn data_urls(&self, chat_id: &str, ids: &[String]) -> Result<Vec<Value>> {
        if ids.len() > MAX_IMAGES {
            bail!("Attach up to {MAX_IMAGES} pictures per message.");
        }
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            let Some((bytes, mime, name, owner_chat)) = self.get_image(id) else {
                bail!("A picture is no longer available. Attach it again.");
            };
            if !owner_chat.is_empty()
                && owner_chat != "new"
                && !chat_id.is_empty()
                && owner_chat != chat_id
            {
                bail!("A picture is no longer available. Attach it again.");
            }
            let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
            out.push(json!({
                "url": format!("data:{mime};base64,{b64}"),
                "name": name,
            }));
        }
        Ok(out)
    }

    pub fn remove_image(&self, id: &str) -> bool {
        if !Self::valid_upload_id(id) {
            return false;
        }
        let mut removed = false;
        let meta = self.index.lock().remove(id).or_else(|| {
            let raw = fs::read_to_string(self.meta_file(id)).ok()?;
            serde_json::from_str::<StoredImageMeta>(&raw).ok()
        });
        if let Some(m) = meta {
            if fs::remove_file(&m.file).is_ok() {
                removed = true;
            }
        }
        if fs::remove_file(self.meta_file(id)).is_ok() {
            removed = true;
        }
        removed
    }

    pub fn remove_for_chat(&self, chat_id: &str) {
        if chat_id.is_empty() {
            return;
        }
        let mut to_remove = Vec::new();
        if let Ok(rd) = fs::read_dir(&self.dir) {
            for ent in rd.flatten() {
                let path = ent.path();
                if path.extension().and_then(|s| s.to_str()) != Some("json") {
                    continue;
                }
                if let Ok(raw) = fs::read_to_string(&path) {
                    if let Ok(meta) = serde_json::from_str::<StoredImageMeta>(&raw) {
                        if meta.chat_id == chat_id {
                            to_remove.push((meta.id, meta.file, path));
                        }
                    }
                }
            }
        }
        if to_remove.is_empty() {
            return;
        }
        let mut guard = self.index.lock();
        for (id, file, meta_path) in to_remove {
            guard.remove(&id);
            let _ = fs::remove_file(file);
            let _ = fs::remove_file(meta_path);
        }
    }

    /// Sweep orphaned uploads older than 24 hours while preserving every image
    /// that still belongs to a saved chat in `keep_chats`.
    pub fn sweep_old(&self, keep_chats: &std::collections::HashSet<String>) {
        let Ok(rd) = fs::read_dir(&self.dir) else { return };
        let entries: Vec<_> = rd.flatten().collect();
        let mut protected: std::collections::HashSet<PathBuf> = std::collections::HashSet::new();
        for ent in &entries {
            let path = ent.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            if let Ok(raw) = fs::read_to_string(&path) {
                if let Ok(meta) = serde_json::from_str::<StoredImageMeta>(&raw) {
                    if !meta.chat_id.is_empty() && keep_chats.contains(&meta.chat_id) {
                        protected.insert(path);
                        protected.insert(PathBuf::from(&meta.file));
                    }
                }
            }
        }
        let now = std::time::SystemTime::now();
        for ent in entries {
            let path = ent.path();
            if protected.contains(&path) {
                continue;
            }
            if let Ok(meta) = ent.metadata() {
                if let Ok(mtime) = meta.modified() {
                    if now.duration_since(mtime).unwrap_or_default() > Duration::from_secs(86_400) {
                        let _ = fs::remove_file(path);
                    }
                }
            }
        }
    }
}

pub fn validate_chat_images(images: &[Value]) -> Result<Vec<Value>> {
    if images.len() > MAX_IMAGES {
        bail!("Attach up to four pictures per message.");
    }
    let re = Regex::new(r"^data:image/(png|jpeg|webp);base64,([A-Za-z0-9+/]+={0,2})$").unwrap();
    let mut out = Vec::with_capacity(images.len());
    for img in images {
        let Some(url) = img.get("url").and_then(|v| v.as_str()) else {
            bail!("Pictures must be attached PNG, JPEG or WebP files.");
        };
        let Some(caps) = re.captures(url) else {
            bail!("Pictures must be attached PNG, JPEG or WebP files.");
        };
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(&caps[2])
            .map_err(|_| anyhow::anyhow!("Pictures must be attached PNG, JPEG or WebP files."))?;
        if decoded.len() > MAX_IMAGE_BYTES {
            bail!("Choose pictures smaller than 6 MB.");
        }
        let name: String = img
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("Picture")
            .chars()
            .take(256)
            .collect();
        out.push(json!({ "url": url, "name": name }));
    }
    Ok(out)
}

fn detect_image_magic(b: &[u8]) -> Option<(&'static str, &'static str)> {
    if b.len() >= 8 && &b[..8] == b"\x89PNG\r\n\x1a\n" {
        Some(("image/png", "png"))
    } else if b.len() >= 3 && &b[..3] == b"\xff\xd8\xff" {
        Some(("image/jpeg", "jpg"))
    } else if b.len() >= 12 && &b[..4] == b"RIFF" && &b[8..12] == b"WEBP" {
        Some(("image/webp", "webp"))
    } else {
        None
    }
}

fn is_file_image_mime(mime: &str) -> bool {
    let lower = mime.trim().to_ascii_lowercase();
    lower.starts_with("image/vnd.adobe.photoshop")
        || lower.starts_with("image/x-photoshop")
        || lower.starts_with("image/psd")
        || lower.starts_with("image/x-psd")
}

fn safe_upload_name(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if matches!(c, '\\' | '/' | ':' | '*' | '?' | '"' | '<' | '>' | '|') || (c as u32) < 32 {
                '_'
            } else {
                c
            }
        })
        .collect();
    let trimmed = cleaned.trim_start_matches('.');
    let capped: String = trimmed.chars().take(120).collect();
    if capped.is_empty() {
        "file".to_string()
    } else {
        capped
    }
}

fn split_stem_and_ext(name: &str) -> (String, String) {
    match name.rfind('.') {
        Some(idx) if idx > 0 && idx + 1 < name.len() => {
            (name[..idx].to_string(), name[idx + 1..].to_string())
        }
        _ => (name.to_string(), String::new()),
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || from + needle.len() > haystack.len() {
        return None;
    }
    haystack[from..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|p| from + p)
}

fn parse_multipart_body(body: &[u8], content_type: &str) -> Result<Vec<RawUploadItem>, UploadError> {
    let b_re = Regex::new(r#"(?i)boundary=(?:"([^"]+)"|([^;]+))"#).unwrap();
    let Some(caps) = b_re.captures(content_type) else {
        return Err(UploadError::bad("This upload is not readable. Try again."));
    };
    let raw_b = caps
        .get(1)
        .or_else(|| caps.get(2))
        .map(|m| m.as_str().trim())
        .unwrap_or("");
    if raw_b.is_empty() {
        return Err(UploadError::bad("This upload is not readable. Try again."));
    }
    let boundary = format!("--{raw_b}").into_bytes();
    let fname_re = Regex::new(r#"(?i)filename="([^"]*)""#).unwrap();
    let ct_re = Regex::new(r"(?i)content-type:\s*([^\r\n;]+)").unwrap();

    let mut files = Vec::new();
    let mut at = match find_subslice(body, &boundary, 0) {
        Some(p) => p,
        None => return Err(UploadError::bad("No file was in this upload.")),
    };

    while let Some(next) = find_subslice(body, &boundary, at + boundary.len()) {
        let mut part = &body[at + boundary.len()..next];
        if part.starts_with(b"\r\n") {
            part = &part[2..];
        } else if part.starts_with(b"\n") {
            part = &part[1..];
        }
        if let Some(head_end) = find_subslice(part, b"\r\n\r\n", 0) {
            let headers_str = String::from_utf8_lossy(&part[..head_end]);
            let mut data = &part[head_end + 4..];
            if data.ends_with(b"\r\n") {
                data = &data[..data.len() - 2];
            }
            if let Some(fcaps) = fname_re.captures(&headers_str) {
                let raw_name = fcaps.get(1).map(|m| m.as_str()).unwrap_or("file");
                let name = if raw_name.is_empty() {
                    "file".to_string()
                } else {
                    raw_name.to_string()
                };
                let mime = ct_re
                    .captures(&headers_str)
                    .and_then(|c| c.get(1))
                    .map(|m| m.as_str().trim().to_ascii_lowercase())
                    .unwrap_or_else(|| "application/octet-stream".to_string());
                files.push(RawUploadItem {
                    name,
                    mime_type: mime,
                    bytes: data.to_vec(),
                });
            }
        }
        at = next;
    }

    if files.is_empty() {
        return Err(UploadError::bad("No file was in this upload."));
    }
    Ok(files)
}

// ============================================================================
// 3. Native Drops (`native-drop.mjs`)
// ============================================================================

pub struct HeldDropFile {
    pub name: String,
    pub mime_type: String,
    pub bytes: Vec<u8>,
    pub at: Instant,
}

#[derive(Default)]
pub struct NativeDrops {
    held: Mutex<HashMap<String, HeldDropFile>>,
}

impl NativeDrops {
    pub fn new() -> Self {
        Self::default()
    }

    fn sweep_locked(map: &mut HashMap<String, HeldDropFile>) {
        map.retain(|_, f| f.at.elapsed() <= DROP_KEEP_DURATION);
    }

    pub fn add(&self, paths: &[String]) -> Vec<Value> {
        let mut guard = self.held.lock();
        Self::sweep_locked(&mut guard);
        let mut out = Vec::new();

        for raw in paths.iter().take(DROP_MAX_FILES) {
            if raw.is_empty() || raw.contains('\0') {
                continue;
            }
            let p = Path::new(raw);
            if !p.is_absolute() {
                continue;
            }
            let Ok(meta) = fs::metadata(p) else { continue };
            if !meta.is_file() || meta.len() > MAX_UPLOAD_BYTES as u64 {
                continue;
            }
            let Ok(bytes) = fs::read(p) else { continue };
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "file".to_string());
            let mime = drop_mime_for_name(&name).to_string();
            let id = Uuid::new_v4().to_string();
            let size = bytes.len();
            guard.insert(
                id.clone(),
                HeldDropFile {
                    name: name.clone(),
                    mime_type: mime.clone(),
                    bytes,
                    at: Instant::now(),
                },
            );
            out.push(json!({
                "id": id,
                "name": name,
                "type": mime,
                "size": size,
            }));
        }
        out
    }

    pub fn take(&self, id: &str) -> Option<HeldDropFile> {
        let mut guard = self.held.lock();
        Self::sweep_locked(&mut guard);
        guard.remove(id)
    }
}

pub fn drop_mime_for_name(name: &str) -> &'static str {
    let ext = Path::new(name)
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "bmp" => "image/bmp",
        "svg" => "image/svg+xml",
        "tif" | "tiff" => "image/tiff",
        "psd" | "psb" => "image/vnd.adobe.photoshop",
        "txt" | "log" => "text/plain",
        "md" | "markdown" => "text/markdown",
        "csv" => "text/csv",
        "tsv" => "text/tab-separated-values",
        "json" => "application/json",
        "html" | "htm" => "text/html",
        "xml" | "sdlxliff" | "tmx" | "tbx" => "application/xml",
        "xliff" | "xlf" => "application/xliff+xml",
        "yaml" | "yml" => "text/yaml",
        "pdf" => "application/pdf",
        "rtf" => "application/rtf",
        "doc" => "application/msword",
        "docx" => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "xls" => "application/vnd.ms-excel",
        "xlsx" => "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "ppt" => "application/vnd.ms-powerpoint",
        "pptx" => "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "odt" => "application/vnd.oasis.opendocument.text",
        "ods" => "application/vnd.oasis.opendocument.spreadsheet",
        "odp" => "application/vnd.oasis.opendocument.presentation",
        "sdlppx" | "zip" => "application/zip",
        "7z" => "application/x-7z-compressed",
        "tar" => "application/x-tar",
        "gz" => "application/gzip",
        "rar" => "application/vnd.rar",
        "mp3" => "audio/mpeg",
        "wav" => "audio/wav",
        "mp4" => "video/mp4",
        "mkv" => "video/x-matroska",
        "webm" => "video/webm",
        _ => "application/octet-stream",
    }
}

// ============================================================================
// 4. Chat Folders & File Operations (`chat-files.mjs`, `artifacts.mjs`, `oversize.mjs`)
// ============================================================================

pub struct ChatFolders {
    file: PathBuf,
    table: Mutex<HashMap<String, String>>,
}

impl ChatFolders {
    pub fn new(file: PathBuf) -> Self {
        let table: HashMap<String, String> = fs::read_to_string(&file)
            .ok()
            .and_then(|r| serde_json::from_str(&r).ok())
            .unwrap_or_default();
        Self {
            file,
            table: Mutex::new(table),
        }
    }

    fn save_locked(&self, map: &HashMap<String, String>) {
        if let Ok(val) = serde_json::to_value(map) {
            let _ = write_json_atomic(&self.file, &val, false);
        }
    }

    pub fn get(&self, chat_id: &str) -> Option<PathBuf> {
        let p = self.table.lock().get(chat_id).cloned()?;
        let pb = PathBuf::from(&p);
        if pb.is_dir() {
            Some(pb)
        } else {
            None
        }
    }

    pub fn info(&self, chat_id: &str) -> Option<Value> {
        let p = self.table.lock().get(chat_id).cloned()?;
        let pb = PathBuf::from(&p);
        let name = pb
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| p.clone());
        Some(json!({
            "path": p,
            "name": name,
            "exists": pb.is_dir(),
        }))
    }

    pub fn set(&self, chat_id: &str, raw_dir: &str) -> Result<Value> {
        let trimmed = raw_dir.trim();
        if trimmed.is_empty() {
            bail!("Choose a folder first.");
        }
        let target = PathBuf::from(trimmed);
        if !target.is_absolute() {
            bail!("Choose a folder first.");
        }
        let meta = fs::metadata(&target).map_err(|_| anyhow::anyhow!("That folder doesn't exist."))?;
        if !meta.is_dir() {
            bail!("That's a file, not a folder.");
        }
        let resolved = strata_core::paths::canonicalize_plain(&target).unwrap_or(target);
        if let Some(reason) = refused_chat_folder(&resolved) {
            bail!("{reason}");
        }
        let path_str = resolved.to_string_lossy().into_owned();
        let name = resolved
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| path_str.clone());

        let mut guard = self.table.lock();
        guard.insert(chat_id.to_string(), path_str.clone());
        self.save_locked(&guard);

        Ok(json!({
            "path": path_str,
            "name": name,
            "exists": true,
        }))
    }

    pub fn clear(&self, chat_id: &str) {
        let mut guard = self.table.lock();
        guard.remove(chat_id);
        self.save_locked(&guard);
    }
}

pub fn refused_chat_folder(dir: &Path) -> Option<&'static str> {
    if dir.parent().is_none() {
        return Some("Choose a folder inside a drive, not the whole drive.");
    }
    let s = dir.to_string_lossy();
    if cfg!(windows) {
        let lower = s.to_ascii_lowercase().replace('/', "\\");
        let win_root = env::var("SystemRoot")
            .unwrap_or_else(|_| "C:\\Windows".to_string())
            .to_ascii_lowercase();
        if lower == win_root || lower.starts_with(&format!("{win_root}\\")) {
            return Some("That is a system folder. Choose one of your own folders.");
        }
        let pf_re = Regex::new(r"^[a-z]:\\(program files( \(x86\))?|programdata)(\\|$)")
            .unwrap();
        if pf_re.is_match(&lower) {
            return Some("That is a system folder. Choose one of your own folders.");
        }
    } else {
        let media_re = Regex::new(r"^/run/media/[^/]+/.").unwrap();
        let sys_re =
            Regex::new(r"^/(bin|boot|dev|etc|lib|lib64|proc|root|run|sbin|sys|usr|var)(/|$)")
                .unwrap();
        if sys_re.is_match(&s) && !media_re.is_match(&s) {
            return Some("That is a system folder. Choose one of your own folders.");
        }
    }
    None
}

pub fn chat_root_of(
    chosen: Option<PathBuf>,
    used: Option<PathBuf>,
    fallback: PathBuf,
) -> PathBuf {
    for cand in [chosen, used] {
        if let Some(p) = cand {
            if p.is_dir() {
                return p;
            }
        }
    }
    fallback
}

#[derive(Debug, Clone)]
pub struct FileOpError {
    pub status: StatusCode,
    pub code: &'static str,
    pub message: String,
}

impl FileOpError {
    fn bad(code: &'static str, msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            code,
            message: msg.into(),
        }
    }

    fn outside(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::FORBIDDEN,
            code: "outside",
            message: msg.into(),
        }
    }
}

pub fn resolve_chat_file(root: &Path, raw_path: Option<&str>) -> Result<PathBuf, FileOpError> {
    let given = raw_path.unwrap_or("").trim();
    if given.is_empty() {
        return Err(FileOpError::bad("file-missing", "Which file?"));
    }
    let full = if Path::new(given).is_absolute() {
        PathBuf::from(given)
    } else {
        root.join(given)
    };
    let real = strata_core::paths::canonicalize_plain(&full)
        .map_err(|_| FileOpError::bad("file-missing", "That file is no longer there."))?;
    let real_root = strata_core::paths::canonicalize_plain(root).unwrap_or_else(|_| root.to_path_buf());
    if real != real_root && !real.starts_with(&real_root) {
        return Err(FileOpError::outside(
            "That file is outside this chat's folder, so it was not opened.",
        ));
    }
    Ok(real)
}

pub fn deliverable_file_type(path: &Path) -> &'static str {
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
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

pub fn preview_mime_of(path: &Path) -> &'static str {
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "svg" => "image/svg+xml",
        "bmp" => "image/bmp",
        "ico" => "image/x-icon",
        "pdf" => "application/pdf",
        _ => "application/octet-stream",
    }
}

pub fn parse_csv(text: &str, delimiter: char, max_rows: usize) -> Vec<Vec<String>> {
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut cell = String::new();
    let mut quoted = false;
    let mut chars = text.chars().peekable();

    while let Some(ch) = chars.next() {
        if rows.len() >= max_rows {
            break;
        }
        if quoted {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    cell.push('"');
                    chars.next();
                } else {
                    quoted = false;
                }
            } else {
                cell.push(ch);
            }
        } else if ch == '"' {
            quoted = true;
        } else if ch == delimiter {
            row.push(std::mem::take(&mut cell));
        } else if ch == '\n' || ch == '\r' {
            if ch == '\r' && chars.peek() == Some(&'\n') {
                chars.next();
            }
            row.push(std::mem::take(&mut cell));
            rows.push(std::mem::take(&mut row));
        } else {
            cell.push(ch);
        }
    }
    if rows.len() < max_rows && (!cell.is_empty() || !row.is_empty()) {
        row.push(cell);
        rows.push(row);
    }
    rows
}

pub fn preview_file(root: &Path, raw_path: Option<&str>, session_id: &str) -> Result<Value, FileOpError> {
    let file = resolve_chat_file(root, raw_path)?;
    let meta = fs::metadata(&file)
        .map_err(|_| FileOpError::bad("file-missing", "That file is no longer there."))?;
    let kind = deliverable_file_type(&file);
    let name = file
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let file_str = file.to_string_lossy().into_owned();
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let file_url = path_to_file_url(&file);

    let raw_url = format!(
        "/api/files/raw?sessionId={}&path={}",
        urlencoding::encode(session_id),
        urlencoding::encode(&file_str)
    );

    if kind == "image" || kind == "pdf" {
        return Ok(json!({
            "kind": kind,
            "name": name,
            "path": file_str,
            "size": meta.len(),
            "mtime": mtime,
            "url": file_url,
            "rawUrl": raw_url,
            "mime": preview_mime_of(&file),
        }));
    }
    if kind == "other" {
        return Ok(json!({
            "kind": kind,
            "name": name,
            "path": file_str,
            "size": meta.len(),
            "mtime": mtime,
            "url": file_url,
            "note": "This kind of file has no preview. Open it in its own app.",
        }));
    }
    if meta.len() > MAX_PREVIEW_TEXT {
        return Ok(json!({
            "kind": kind,
            "name": name,
            "path": file_str,
            "size": meta.len(),
            "mtime": mtime,
            "url": file_url,
            "note": "This file is too big to show here. Open it in its own app.",
        }));
    }

    let buf = fs::read(&file)
        .map_err(|_| FileOpError::bad("file-missing", "That file is no longer there."))?;
    let probe_len = buf.len().min(2048);
    if buf[..probe_len].contains(&0) {
        return Ok(json!({
            "kind": "other",
            "name": name,
            "path": file_str,
            "size": meta.len(),
            "mtime": mtime,
            "url": file_url,
            "note": "This file is not text, so it has no preview.",
        }));
    }

    let text = String::from_utf8_lossy(&buf).into_owned();
    if kind == "csv" {
        let delim = if file_str.to_ascii_lowercase().ends_with(".tsv") {
            '\t'
        } else {
            ','
        };
        let rows = parse_csv(&text, delim, 500);
        let truncated = text.lines().count() > 500;
        return Ok(json!({
            "kind": kind,
            "name": name,
            "path": file_str,
            "size": meta.len(),
            "mtime": mtime,
            "url": file_url,
            "rows": rows,
            "truncated": truncated,
        }));
    }

    Ok(json!({
        "kind": kind,
        "name": name,
        "path": file_str,
        "size": meta.len(),
        "mtime": mtime,
        "url": file_url,
        "text": text,
    }))
}

pub fn raw_file(root: &Path, raw_path: Option<&str>) -> Result<(Vec<u8>, &'static str), FileOpError> {
    let file = resolve_chat_file(root, raw_path)?;
    let mime = preview_mime_of(&file);
    if mime == "application/octet-stream" {
        return Err(FileOpError::bad(
            "bad-type",
            "Only pictures and PDFs are served this way.",
        ));
    }
    let bytes = fs::read(&file)
        .map_err(|_| FileOpError::bad("file-missing", "That file is no longer there."))?;
    Ok((bytes, mime))
}

/// Apply `x-content-type-options: nosniff` and `sandbox` CSP for SVG/HTML/XML active documents (`chat-files.mjs:216`).
pub fn apply_file_response_headers(headers: &mut HeaderMap, mime: &str, length: usize) {
    if let Ok(ct) = HeaderValue::from_str(mime) {
        headers.insert(header::CONTENT_TYPE, ct);
    }
    if let Ok(cl) = HeaderValue::from_str(&length.to_string()) {
        headers.insert(header::CONTENT_LENGTH, cl);
    }
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    headers.insert(
        HeaderName::from_static("x-content-type-options"),
        HeaderValue::from_static("nosniff"),
    );

    let lower = mime.to_ascii_lowercase();
    let is_active = lower.starts_with("image/svg+xml")
        || lower.starts_with("text/html")
        || lower.starts_with("application/xhtml+xml")
        || lower.starts_with("text/xml")
        || lower.starts_with("application/xml");
    if is_active {
        headers.insert(
            HeaderName::from_static("content-security-policy"),
            HeaderValue::from_static(
                "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:",
            ),
        );
    }
}

pub fn launch_detached_opener(cmd: &str, args: &[String]) {
    if env::var("STRATA_OPENER").ok().as_deref() == Some("record") {
        let mut entry = Vec::with_capacity(1 + args.len());
        entry.push(cmd.to_string());
        entry.extend(args.iter().cloned());
        RECORDED_OPENS
            .get_or_init(|| Mutex::new(Vec::new()))
            .lock()
            .push(entry);
        return;
    }

    let mut command = Command::new(cmd);
    command
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let _ = command.spawn();
}

pub fn open_command_for(how: &str, file: &Path) -> (String, Vec<String>) {
    let url = path_to_file_url(file);
    let file_str = file.to_string_lossy().into_owned();
    if how == "folder" {
        if cfg!(windows) {
            return ("explorer.exe".to_string(), vec![format!("/select,{file_str}")]);
        }
        if cfg!(target_os = "macos") {
            return ("open".to_string(), vec!["-R".to_string(), file_str]);
        }
        let parent = file
            .parent()
            .unwrap_or(file)
            .to_string_lossy()
            .into_owned();
        return ("xdg-open".to_string(), vec![parent]);
    }
    if how == "browser" {
        if cfg!(windows) {
            return (
                "rundll32.exe".to_string(),
                vec!["url.dll,FileProtocolHandler".to_string(), url],
            );
        }
        if cfg!(target_os = "macos") {
            return ("open".to_string(), vec![url]);
        }
        return ("xdg-open".to_string(), vec![url]);
    }
    if cfg!(windows) {
        return (
            "rundll32.exe".to_string(),
            vec!["url.dll,FileProtocolHandler".to_string(), file_str],
        );
    }
    if cfg!(target_os = "macos") {
        return ("open".to_string(), vec![file_str]);
    }
    ("xdg-open".to_string(), vec![file_str])
}

pub fn open_chat_file(root: &Path, raw_path: Option<&str>, how: &str) -> Result<Value, FileOpError> {
    if !matches!(how, "browser" | "app" | "folder") {
        return Err(FileOpError::bad(
            "bad-how",
            "That way of opening is not known.",
        ));
    }
    let file = resolve_chat_file(root, raw_path)?;
    let (cmd, args) = open_command_for(how, &file);

    if cfg!(target_os = "linux")
        && how == "folder"
        && env::var("STRATA_OPENER").ok().as_deref() != Some("record")
    {
        let uri = path_to_file_url(&file).replace(',', "%2C");
        let status = Command::new("dbus-send")
            .args([
                "--session",
                "--print-reply",
                "--dest=org.freedesktop.FileManager1",
                "/org/freedesktop/FileManager1",
                "org.freedesktop.FileManager1.ShowItems",
                &format!("array:string:{uri}"),
                "string:",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        if !status.map(|s| s.success()).unwrap_or(false) {
            launch_detached_opener(&cmd, &args);
        }
    } else {
        launch_detached_opener(&cmd, &args);
    }

    Ok(json!({
        "ok": true,
        "started": true,
        "path": file.to_string_lossy(),
        "url": path_to_file_url(&file),
        "how": how,
    }))
}

/// Reveal any existing local file or directory in the OS file explorer (Explorer / Finder / Nautilus / Dolphin / Thunar).
pub fn reveal_path_in_explorer(target: &Path) -> Result<Value> {
    let resolved = target.canonicalize().unwrap_or_else(|_| target.to_path_buf());
    if !resolved.exists() {
        bail!("Path does not exist on disk: {}", resolved.display());
    }
    let is_dir = resolved.is_dir();
    let path_str = resolved.to_string_lossy().into_owned();
    let record_mode = env::var("STRATA_OPENER").ok().as_deref() == Some("record");

    if cfg!(windows) {
        if is_dir {
            launch_detached_opener("explorer.exe", &[path_str.clone()]);
        } else {
            launch_detached_opener("explorer.exe", &[format!("/select,{path_str}")]);
        }
    } else if cfg!(target_os = "macos") {
        if is_dir {
            launch_detached_opener("open", &[path_str.clone()]);
        } else {
            launch_detached_opener("open", &["-R".to_string(), path_str.clone()]);
        }
    } else if !record_mode {
        let uri = path_to_file_url(&resolved).replace(',', "%2C");
        let method = if is_dir {
            "org.freedesktop.FileManager1.ShowFolders"
        } else {
            "org.freedesktop.FileManager1.ShowItems"
        };
        let status = Command::new("dbus-send")
            .args([
                "--session",
                "--print-reply",
                "--dest=org.freedesktop.FileManager1",
                "/org/freedesktop/FileManager1",
                method,
                &format!("array:string:{uri}"),
                "string:",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        if !status.map(|s| s.success()).unwrap_or(false) {
            let fallback_dir = if is_dir {
                path_str.clone()
            } else {
                resolved
                    .parent()
                    .unwrap_or(&resolved)
                    .to_string_lossy()
                    .into_owned()
            };
            launch_detached_opener("xdg-open", &[fallback_dir]);
        }
    } else {
        let arg = if is_dir {
            path_str.clone()
        } else {
            resolved
                .parent()
                .unwrap_or(&resolved)
                .to_string_lossy()
                .into_owned()
        };
        launch_detached_opener("xdg-open", &[arg]);
    }

    Ok(json!({
        "ok": true,
        "started": true,
        "path": path_str,
        "isDir": is_dir,
    }))
}

pub fn download_chat_file(root: &Path, raw_path: Option<&str>) -> Result<Value, FileOpError> {
    let source = resolve_chat_file(root, raw_path)?;
    let meta = fs::metadata(&source)
        .map_err(|_| FileOpError::bad("file-missing", "Choose a file to download."))?;
    if !meta.is_file() {
        return Err(FileOpError::bad("not-file", "Choose a file to download."));
    }
    let downloads = home_dir().join("Downloads");
    fs::create_dir_all(&downloads)
        .map_err(|e| FileOpError::bad("mkdir", format!("Could not open Downloads: {e}")))?;

    let file_name = source
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "download".to_string());
    let (stem, ext) = split_stem_and_ext(&file_name);

    for i in 0..10_000usize {
        let candidate_name = if i == 0 {
            file_name.clone()
        } else if ext.is_empty() {
            format!("{stem} ({i})")
        } else {
            format!("{stem} ({i}).{ext}")
        };
        let dst = downloads.join(candidate_name);
        match OpenOptions::new().write(true).create_new(true).open(&dst) {
            Ok(mut out_f) => {
                let bytes = fs::read(&source)
                    .map_err(|e| FileOpError::bad("read", format!("Read failed: {e}")))?;
                out_f
                    .write_all(&bytes)
                    .map_err(|e| FileOpError::bad("write", format!("Write failed: {e}")))?;
                return Ok(json!({ "path": dst.to_string_lossy() }));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(FileOpError::bad("copy", e.to_string())),
        }
    }
    Err(FileOpError::bad("copy", "Could not allocate unique filename in Downloads."))
}

pub fn open_artifact(body: &Value, previews_dir: &Path) -> Result<Value> {
    let action = body.get("action").and_then(|v| v.as_str()).unwrap_or("");
    if !matches!(action, "open" | "reveal") {
        bail!("Choose Open or Show in file explorer.");
    }
    if let Some(raw_url) = body.get("url").and_then(|v| v.as_str()) {
        if action != "open" {
            bail!("A web address can only be opened.");
        }
        let parsed = Url::parse(raw_url).map_err(|_| anyhow::anyhow!("This is not a web address."))?;
        if !matches!(parsed.scheme(), "http" | "https") || raw_url.len() > 4096 {
            bail!("Only http and https addresses can be opened.");
        }
        let href = parsed.to_string();
        if cfg!(target_os = "macos") {
            launch_detached_opener("open", &[href]);
        } else if cfg!(windows) {
            launch_detached_opener(
                "rundll32.exe",
                &["url.dll,FileProtocolHandler".to_string(), href],
            );
        } else {
            launch_detached_opener("xdg-open", &[href]);
        }
        return Ok(json!({ "ok": true }));
    }

    let allowed_exts: HashSet<&str> = [
        "md", "txt", "pdf", "html", "htm", "png", "jpg", "jpeg", "webp", "gif", "svg", "csv", "ts",
        "tsx", "js", "jsx", "py", "json", "css", "rs", "go", "sh", "mp4", "webm",
    ]
    .into_iter()
    .collect();

    let raw_name = body
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or("document.txt");
    let base_name = Path::new(raw_name)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "document.txt".to_string());
    let clean_name: String = base_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | ' ' | '-') {
                c
            } else {
                '_'
            }
        })
        .take(120)
        .collect();
    let ext = Path::new(&clean_name)
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    if !allowed_exts.contains(ext.as_str()) {
        bail!("This file type cannot be opened from a preview.");
    }

    let bytes = if let Some(b64) = body.get("base64").and_then(|v| v.as_str()) {
        base64::engine::general_purpose::STANDARD
            .decode(b64.trim())
            .map_err(|_| anyhow::anyhow!("Invalid base64 artifact content."))?
    } else if let Some(content) = body.get("content").and_then(|v| v.as_str()) {
        content.as_bytes().to_vec()
    } else {
        bail!("No file content was supplied.");
    };

    if bytes.len() > 20 * 1024 * 1024 {
        bail!("Choose a file smaller than 20 MB.");
    }

    fs::create_dir_all(previews_dir)?;
    let folder = previews_dir.join(format!("preview-{}", Uuid::new_v4().simple()));
    fs::create_dir_all(&folder)?;
    let file_path = folder.join(&clean_name);
    write_bytes_atomic(&file_path, &bytes, false)?;

    let (cmd, args) = open_command_for(if action == "reveal" { "folder" } else { "app" }, &file_path);
    launch_detached_opener(&cmd, &args);
    Ok(json!({ "ok": true }))
}

pub fn prepare_oversized(
    mode: &str,
    text: &str,
    root: &Path,
    context_window: usize,
) -> Result<Value> {
    let counted = (text.len() + 2) / 3;
    let window = context_window.max(8192);
    if mode == "file" {
        fs::create_dir_all(root)?;
        let path = root.join(format!("pasted-message-{}.txt", compact_timestamp()));
        fs::write(&path, text)?;
        let path_str = path.to_string_lossy().into_owned();
        let msg = format!(
            "@\"{}\" I saved my long pasted text ({} characters) to this file because it exceeds the context window. Read it in sections to answer.",
            path_str,
            text.chars().count()
        );
        return Ok(json!({
            "mode": "file",
            "tokens": counted,
            "kept": window / 2,
            "path": path_str,
            "message": msg,
        }));
    }

    let max_chars = (window / 2).saturating_mul(3).max(1200);
    let total_chars = text.chars().count();
    let preview_msg = if total_chars <= max_chars {
        text.to_string()
    } else {
        let half = max_chars / 2;
        let head: String = text.chars().take(half).collect();
        let tail: String = text
            .chars()
            .rev()
            .take(half)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        format!(
            "{head}\n\n[... {} characters omitted to fit the context window ...]\n\n{tail}",
            total_chars.saturating_sub(max_chars)
        )
    };
    Ok(json!({
        "mode": "preview",
        "tokens": counted,
        "kept": (preview_msg.len() + 2) / 3,
        "message": preview_msg,
    }))
}

// ============================================================================
// 5. User Rules (`user-rules.mjs`, `<data_dir>/agent/home/AGENTS.md`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct RulesError {
    pub status: StatusCode,
    pub code: &'static str,
    pub message: String,
}

pub struct UserRules {
    pub file: PathBuf,
    lock: Mutex<()>,
}

impl UserRules {
    pub fn new(data_dir: &Path) -> Self {
        Self {
            file: data_dir.join("agent").join("home").join("AGENTS.md"),
            lock: Mutex::new(()),
        }
    }

    fn current_text(&self) -> String {
        fs::read_to_string(&self.file)
            .map(|s| s.trim_start_matches('\u{feff}').to_string())
            .unwrap_or_default()
    }

    fn revision_of(text: &str) -> String {
        let hex_digest = hex::encode(Sha256::digest(text.as_bytes()));
        hex_digest[..16].to_string()
    }

    pub fn read(&self) -> Value {
        let _g = self.lock.lock();
        let text = self.current_text();
        let rev = Self::revision_of(&text);
        json!({
            "text": text,
            "revision": rev,
            "bytes": text.len(),
            "maxBytes": RULES_MAX_BYTES,
            "path": self.file.to_string_lossy(),
        })
    }

    pub fn write(&self, raw_text: Option<&str>, given_revision: Option<&str>) -> Result<Value, RulesError> {
        let Some(t) = raw_text else {
            return Err(RulesError {
                status: StatusCode::BAD_REQUEST,
                code: "bad-text",
                message: "The rules must be text.".to_string(),
            });
        };
        let normalized = t.replace("\r\n", "\n").replace('\r', "\n");
        if normalized.len() > RULES_MAX_BYTES {
            return Err(RulesError {
                status: StatusCode::PAYLOAD_TOO_LARGE,
                code: "too-long",
                message: "These rules are too long. Make them shorter than 64 KB, then save again."
                    .to_string(),
            });
        }
        let _g = self.lock.lock();
        let cur = self.current_text();
        let cur_rev = Self::revision_of(&cur);
        if given_revision != Some(cur_rev.as_str()) {
            return Err(RulesError {
                status: StatusCode::CONFLICT,
                code: "changed",
                message: "The rules were changed in another window. Close this and open them again to see the newest version.".to_string(),
            });
        }
        write_bytes_atomic(&self.file, normalized.as_bytes(), true).map_err(|e| RulesError {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            code: "write-failed",
            message: e.to_string(),
        })?;
        let next_rev = Self::revision_of(&normalized);
        Ok(json!({
            "text": normalized,
            "revision": next_rev,
            "bytes": normalized.len(),
            "maxBytes": RULES_MAX_BYTES,
            "path": self.file.to_string_lossy(),
        }))
    }

    pub fn prompt_block(&self) -> Option<String> {
        let trimmed = self.current_text().trim().to_string();
        if trimmed.is_empty() {
            None
        } else {
            Some(format!(
                "The person you are helping set these rules for every answer:\n{trimmed}"
            ))
        }
    }
}

// ============================================================================
// 6. Skills Manager (`skill-files.mjs` & `skill-selection.mjs`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillRecord {
    pub id: String,
    pub name: String,
    pub description: String,
    pub body: String,
    pub source: String,
    pub enabled: bool,
    pub triggers: Vec<String>,
    #[serde(rename = "sizeKb")]
    pub size_kb: f64,
    #[serde(rename = "onlyIn")]
    pub only_in: Option<String>,
    #[serde(rename = "useCount")]
    pub use_count: u64,
    #[serde(rename = "lastUsedAt")]
    pub last_used_at: Option<String>,
}

pub struct SkillsManager {
    pub created_dir: PathBuf,
    pub agent_skills_dir: PathBuf,
    pub removed_dir: PathBuf,
    skills: RwLock<Vec<SkillRecord>>,
    skill_folders: RwLock<HashMap<String, PathBuf>>,
    active_workspace_id: RwLock<String>,
}

impl SkillsManager {
    pub fn new(store: &HostStore) -> Self {
        let created_dir = store.data_dir.join("skills");
        let agent_skills_dir = store.data_dir.join("agent").join("skills-live");
        let removed_dir = store.data_dir.join("skills-removed");

        let mgr = Self {
            created_dir,
            agent_skills_dir,
            removed_dir,
            skills: RwLock::new(Vec::new()),
            skill_folders: RwLock::new(HashMap::new()),
            active_workspace_id: RwLock::new("root".to_string()),
        };
        mgr.rescan(store);
        mgr
    }

    pub fn rescan(&self, store: &HostStore) -> Vec<SkillRecord> {
        let st = store.get_state();
        let removed: HashSet<String> = st
            .get("removedSkills")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        let prefs = st
            .get("skillPreferences")
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();
        let edits = st
            .get("skillEdits")
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();

        let previous: HashMap<String, SkillRecord> = self
            .skills
            .read()
            .iter()
            .map(|s| (s.id.clone(), s.clone()))
            .collect();

        let mut folders = HashMap::new();
        let mut scanned: Vec<SkillRecord> = bundled_skills()
            .into_iter()
            .filter(|s| !removed.contains(&s.id))
            .collect();

        let ws_skills_dir = store.primary_workspace().join("skills");
        for (dir, source, prefix) in [
            (&self.created_dir, "created", "my-"),
            (&ws_skills_dir, "workspace", "ws-"),
        ] {
            if !dir.is_dir() {
                continue;
            }
            let Ok(rd) = fs::read_dir(dir) else { continue };
            let mut entries: Vec<_> = rd.flatten().collect();
            entries.sort_by_key(|e| e.file_name());
            for ent in entries {
                let full = ent.path();
                if !full.is_dir() {
                    continue;
                }
                let folder_name = ent.file_name().to_string_lossy().into_owned();
                let md_path = full.join("SKILL.md");
                let text = fs::read_to_string(&md_path).unwrap_or_default();
                let size_kb = fs::metadata(&md_path)
                    .map(|m| ((m.len() as f64 / 1024.0).max(0.1) * 10.0).round() / 10.0)
                    .unwrap_or(1.0);
                let parsed = parse_skill_file(&text);
                let id = format!("{prefix}{folder_name}");
                folders.insert(id.clone(), full);

                let fallback_name = {
                    let words = folder_name.replace('-', " ");
                    let mut chars = words.chars();
                    match chars.next() {
                        Some(c) => c.to_uppercase().collect::<String>() + chars.as_str(),
                        None => folder_name.clone(),
                    }
                };
                scanned.push(SkillRecord {
                    id,
                    name: parsed.title.unwrap_or(fallback_name),
                    description: parsed.description.unwrap_or_else(|| {
                        if source == "created" {
                            "A skill you wrote.".to_string()
                        } else {
                            format!("Workspace skill loaded from {folder_name}/SKILL.md")
                        }
                    }),
                    body: parsed.body,
                    source: source.to_string(),
                    enabled: true,
                    triggers: vec![folder_name.replace('-', " ")],
                    size_kb,
                    only_in: None,
                    use_count: 0,
                    last_used_at: None,
                });
            }
        }

        for s in &mut scanned {
            if let Some(edit_obj) = edits.get(&s.id).and_then(|v| v.as_object()) {
                if let Some(n) = edit_obj.get("name").and_then(|v| v.as_str()) {
                    s.name = n.to_string();
                }
                if let Some(d) = edit_obj.get("description").and_then(|v| v.as_str()) {
                    s.description = d.to_string();
                }
                if let Some(b) = edit_obj.get("body").and_then(|v| v.as_str()) {
                    s.body = b.to_string();
                }
                if let Some(tr) = edit_obj.get("triggers").and_then(|v| v.as_array()) {
                    s.triggers = tr
                        .iter()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect();
                }
            }
            if let Some(prev) = previous.get(&s.id) {
                s.enabled = prev.enabled;
                s.only_in = prev.only_in.clone();
                s.use_count = prev.use_count;
                s.last_used_at = prev.last_used_at.clone();
            } else if let Some(pref_obj) = prefs.get(&s.id).and_then(|v| v.as_object()) {
                if let Some(en) = pref_obj.get("enabled").and_then(|v| v.as_bool()) {
                    s.enabled = en;
                }
                s.only_in = pref_obj
                    .get("onlyIn")
                    .and_then(|v| v.as_str())
                    .map(String::from);
            }
        }

        *self.skill_folders.write() = folders;
        *self.skills.write() = scanned.clone();
        self.sync_agent_skills(None);
        scanned
    }

    pub fn list_value(&self, store: &HostStore) -> Value {
        let list = self.rescan(store);
        serde_json::to_value(list).unwrap_or_else(|_| json!([]))
    }

    pub fn current_skills(&self) -> Vec<SkillRecord> {
        self.skills.read().clone()
    }

    pub fn sync_agent_skills(&self, workspace_id: Option<&str>) {
        if let Some(ws) = workspace_id.filter(|s| !s.is_empty()) {
            *self.active_workspace_id.write() = ws.to_string();
        }
        let active_ws = self.active_workspace_id.read().clone();
        let skills = self.skills.read().clone();
        let folders = self.skill_folders.read().clone();

        let scoped: Vec<SkillRecord> = skills
            .into_iter()
            .map(|mut s| {
                if let Some(ref only) = s.only_in {
                    if only != &active_ws {
                        s.enabled = false;
                    }
                }
                s
            })
            .collect();
        let _ = materialize_skills(&self.agent_skills_dir, &scoped, &folders);
    }

    pub fn create_skill(&self, store: &HostStore, body: &Value, hub: &EventHub) -> Result<Value> {
        let name: String = body
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .chars()
            .take(80)
            .collect();
        let instructions: String = body
            .get("body")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .chars()
            .take(40_000)
            .collect();
        if name.is_empty() {
            bail!("Give the skill a name.");
        }
        if instructions.is_empty() {
            bail!("Write the instructions the assistant should follow.");
        }
        let only_in = body
            .get("onlyIn")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(String::from);
        if let Some(ref ws_id) = only_in {
            if !store.workspaces_list().iter().any(|w| &w.id == ws_id) {
                bail!("Choose an available workspace.");
            }
        }
        let triggers = if body.get("triggers").is_some() {
            validate_skill_triggers(body.get("triggers").unwrap())?
        } else {
            Vec::new()
        };
        let description: String = body
            .get("description")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .chars()
            .take(400)
            .collect();

        let slug = skill_slug(&name);
        if slug.is_empty() {
            bail!("Give the skill a name with letters or numbers in it.");
        }
        let skill_dir = self.created_dir.join(&slug);
        if skill_dir.exists() {
            bail!("You already have a skill called \"{slug}\". Choose another name, or edit the one you have.");
        }
        fs::create_dir_all(&skill_dir)?;
        let md_text = format_skill_file(&slug, Some(&name), &description, &instructions, false);
        fs::write(skill_dir.join("SKILL.md"), md_text)?;

        let new_id = format!("my-{slug}");
        let enabled = body.get("enabled").and_then(|v| v.as_bool()) != Some(false);

        if !enabled || only_in.is_some() || !triggers.is_empty() {
            let st = store.get_state();
            let mut patch = serde_json::Map::new();
            if !enabled || only_in.is_some() {
                let mut prefs = st
                    .get("skillPreferences")
                    .and_then(|v| v.as_object())
                    .cloned()
                    .unwrap_or_default();
                prefs.insert(
                    new_id.clone(),
                    json!({ "enabled": enabled, "onlyIn": only_in }),
                );
                patch.insert("skillPreferences".to_string(), Value::Object(prefs));
            }
            if !triggers.is_empty() {
                let mut edits = st
                    .get("skillEdits")
                    .and_then(|v| v.as_object())
                    .cloned()
                    .unwrap_or_default();
                edits.insert(new_id.clone(), json!({ "triggers": triggers }));
                patch.insert("skillEdits".to_string(), Value::Object(edits));
            }
            store.update_state(patch);
        }

        let updated = self.rescan(store);
        let val = serde_json::to_value(&updated)?;
        hub.send("skills", val.clone());
        Ok(json!({
            "id": new_id,
            "skills": val,
        }))
    }

    pub fn patch_skill(
        &self,
        store: &HostStore,
        skill_id: &str,
        body: &Value,
        hub: &EventHub,
    ) -> Result<Option<Value>> {
        let mut list = self.skills.write();
        if !list.iter().any(|s| s.id == skill_id) {
            return Ok(None);
        }

        let mut edit_map = serde_json::Map::new();
        for (key, max_len, req) in [
            ("name", 120usize, true),
            ("description", 500usize, false),
            ("body", 64_000usize, true),
        ] {
            if let Some(val) = body.get(key) {
                let Some(s) = val.as_str() else {
                    bail!(
                        "Invalid {key}: {}maximum {max_len} characters.",
                        if req { "enter text, " } else { "" }
                    );
                };
                if s.chars().count() > max_len || (req && s.trim().is_empty()) {
                    bail!(
                        "Invalid {key}: {}maximum {max_len} characters.",
                        if req { "enter text, " } else { "" }
                    );
                }
                let cleaned = if key == "body" {
                    s.to_string()
                } else {
                    s.trim().to_string()
                };
                edit_map.insert(key.to_string(), Value::String(cleaned));
            }
        }
        if let Some(tr_val) = body.get("triggers") {
            let triggers = validate_skill_triggers(tr_val)?;
            edit_map.insert("triggers".to_string(), json!(triggers));
        }

        if let Some(only_val) = body.get("onlyIn") {
            if !only_val.is_null() {
                let ws_id = only_val.as_str().unwrap_or("");
                if !ws_id.is_empty() && !store.workspaces_list().iter().any(|w| w.id == ws_id) {
                    bail!("Choose an available workspace.");
                }
            }
        }

        for s in list.iter_mut() {
            if s.id == skill_id {
                if let Some(n) = edit_map.get("name").and_then(|v| v.as_str()) {
                    s.name = n.to_string();
                }
                if let Some(d) = edit_map.get("description").and_then(|v| v.as_str()) {
                    s.description = d.to_string();
                }
                if let Some(b) = edit_map.get("body").and_then(|v| v.as_str()) {
                    s.body = b.to_string();
                }
                if let Some(tr) = edit_map.get("triggers").and_then(|v| v.as_array()) {
                    s.triggers = tr
                        .iter()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect();
                }
                if let Some(en) = body.get("enabled").and_then(|v| v.as_bool()) {
                    s.enabled = en;
                }
                if let Some(only_val) = body.get("onlyIn") {
                    s.only_in = only_val
                        .as_str()
                        .filter(|x| !x.is_empty())
                        .map(String::from);
                }
            }
        }

        let st = store.get_state();
        let mut prefs = serde_json::Map::new();
        for s in list.iter() {
            prefs.insert(
                s.id.clone(),
                json!({ "enabled": s.enabled, "onlyIn": s.only_in }),
            );
        }
        let mut edits = st
            .get("skillEdits")
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();
        if !edit_map.is_empty() {
            let mut cur_edit = edits
                .get(skill_id)
                .and_then(|v| v.as_object())
                .cloned()
                .unwrap_or_default();
            for (k, v) in edit_map {
                cur_edit.insert(k, v);
            }
            edits.insert(skill_id.to_string(), Value::Object(cur_edit));
        }

        let mut patch = serde_json::Map::new();
        patch.insert("skillPreferences".to_string(), Value::Object(prefs));
        patch.insert("skillEdits".to_string(), Value::Object(edits));
        store.update_state(patch);

        let snapshot = list.clone();
        drop(list);
        self.sync_agent_skills(None);
        let out = serde_json::to_value(snapshot)?;
        hub.send("skills", out.clone());
        Ok(Some(out))
    }

    pub fn delete_skill(
        &self,
        store: &HostStore,
        skill_id: &str,
        hub: &EventHub,
    ) -> Result<Option<Value>> {
        let found = self.skills.read().iter().find(|s| s.id == skill_id).cloned();
        let Some(skill) = found else {
            return Ok(None);
        };

        let st = store.get_state();
        let mut removed: Vec<String> = st
            .get("removedSkills")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|x| x.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();

        if skill.source == "bundled" {
            if !removed.contains(&skill.id) {
                removed.push(skill.id.clone());
            }
        } else {
            let base_dir = if skill.source == "created" {
                self.created_dir.clone()
            } else if skill.source == "workspace" {
                store.primary_workspace().join("skills")
            } else {
                bail!("Only skills you added or wrote can be removed from this page.");
            };
            let slug = skill
                .id
                .strip_prefix("my-")
                .or_else(|| skill.id.strip_prefix("ws-"))
                .unwrap_or("");
            if slug.is_empty() || slug.contains('/') || slug.contains('\\') || slug.contains("..") {
                bail!("That skill folder cannot be removed safely.");
            }
            let target_dir = base_dir.join(slug);
            if target_dir.exists() {
                archive_skill_folder(&target_dir, &self.removed_dir);
            }
        }

        let mut prefs = st
            .get("skillPreferences")
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();
        prefs.remove(&skill.id);
        let mut edits = st
            .get("skillEdits")
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();
        edits.remove(&skill.id);

        let mut patch = serde_json::Map::new();
        patch.insert("skillPreferences".to_string(), Value::Object(prefs));
        patch.insert("skillEdits".to_string(), Value::Object(edits));
        patch.insert("removedSkills".to_string(), json!(removed));
        store.update_state(patch);

        self.skills.write().retain(|s| s.id != skill.id);
        self.sync_agent_skills(None);
        let out = serde_json::to_value(&*self.skills.read())?;
        hub.send("skills", out.clone());
        Ok(Some(out))
    }

    pub fn add_skill_from_folder(&self, store: &HostStore, raw_path: &str) -> Result<Value> {
        let trimmed = raw_path.trim();
        if trimmed.is_empty() {
            bail!("Choose a skill folder (it should contain SKILL.md).");
        }
        let chosen = PathBuf::from(trimmed);
        if !chosen.is_absolute() || !chosen.is_dir() {
            bail!("Choose an existing skill folder.");
        }
        let md_path = chosen.join("SKILL.md");
        if !md_path.is_file() {
            bail!(
                "That folder has no SKILL.md, so there is nothing for the model to read. A skill folder holds a SKILL.md with its instructions."
            );
        }
        let base = chosen
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let ws_skills = store.primary_workspace().join("skills");
        let dest = ws_skills.join(&base);
        if dest.exists() {
            bail!(
                "A skill called \"{base}\" is already in this workspace. Rename the folder, or remove the existing one first."
            );
        }
        fs::create_dir_all(&ws_skills)?;
        copy_dir_recursive(&chosen, &dest)?;
        self.rescan(store);
        Ok(json!({ "added": base }))
    }

    pub fn note_skill_use(&self, selected_ids: &[String], hub: &EventHub) {
        if selected_ids.is_empty() {
            return;
        }
        let hit: HashSet<&str> = selected_ids.iter().map(String::as_str).collect();
        let mut guard = self.skills.write();
        let mut changed = false;
        let ts = now_iso();
        for s in guard.iter_mut() {
            if hit.contains(s.id.as_str()) {
                s.use_count += 1;
                s.last_used_at = Some(ts.clone());
                changed = true;
            }
        }
        if changed {
            if let Ok(val) = serde_json::to_value(&*guard) {
                hub.send("skills", val);
            }
        }
    }
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dst)?;
    for ent in fs::read_dir(src)?.flatten() {
        let sp = ent.path();
        let dp = dst.join(ent.file_name());
        if sp.is_dir() {
            copy_dir_recursive(&sp, &dp)?;
        } else if sp.is_file() {
            fs::copy(&sp, &dp)?;
        }
    }
    Ok(())
}

fn validate_skill_triggers(val: &Value) -> Result<Vec<String>> {
    let Some(arr) = val.as_array() else {
        bail!("Use up to 32 trigger phrases, at most 160 characters each.");
    };
    if arr.len() > 32 {
        bail!("Use up to 32 trigger phrases, at most 160 characters each.");
    }
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for item in arr {
        let Some(s) = item.as_str() else {
            bail!("Use up to 32 trigger phrases, at most 160 characters each.");
        };
        if s.chars().count() > 160 {
            bail!("Use up to 32 trigger phrases, at most 160 characters each.");
        }
        let t = s.trim().to_string();
        if !t.is_empty() && seen.insert(t.clone()) {
            out.push(t);
        }
    }
    Ok(out)
}

pub fn skill_slug(name: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in name.to_ascii_lowercase().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
        if out.len() >= 60 {
            break;
        }
    }
    out.trim_matches('-').to_string()
}

pub fn format_skill_file(
    name: &str,
    title: Option<&str>,
    description: &str,
    body: &str,
    hidden: bool,
) -> String {
    let yaml_str = |s: &str| -> String {
        let collapsed = s.split_whitespace().collect::<Vec<_>>().join(" ");
        serde_json::to_string(&collapsed).unwrap_or_else(|_| "\"\"".to_string())
    };
    let slug = skill_slug(name);
    let title_line = title
        .filter(|t| !t.trim().is_empty())
        .map(|t| format!("title: {}\n", yaml_str(t)))
        .unwrap_or_default();
    let desc_val = if description.trim().is_empty() {
        name
    } else {
        description
    };
    let hidden_line = if hidden {
        "disable-model-invocation: true\n"
    } else {
        ""
    };
    format!(
        "---\nname: {slug}\n{title_line}description: {}\n{hidden_line}---\n\n{}\n",
        yaml_str(desc_val),
        body.trim()
    )
}

struct ParsedSkill {
    title: Option<String>,
    description: Option<String>,
    body: String,
}

fn parse_skill_file(text: &str) -> ParsedSkill {
    let raw = text.trim_start_matches('\u{feff}').replace("\r\n", "\n");
    if let Some(rest) = raw.strip_prefix("---\n") {
        if let Some(end_idx) = rest.find("\n---") {
            let fm = &rest[..end_idx];
            let after = &rest[end_idx + 4..];
            let body = after.strip_prefix('\n').unwrap_or(after).trim().to_string();

            let extract = |key: &str| -> Option<String> {
                let prefix = format!("{key}:");
                for line in fm.lines() {
                    let trimmed = line.trim();
                    if trimmed.to_ascii_lowercase().starts_with(&prefix) {
                        let val = trimmed[prefix.len()..].trim();
                        if val.starts_with('"') && val.ends_with('"') {
                            if let Ok(s) = serde_json::from_str::<String>(val) {
                                return Some(s);
                            }
                        }
                        if val.starts_with('\'') && val.ends_with('\'') && val.len() >= 2 {
                            return Some(val[1..val.len() - 1].to_string());
                        }
                        return Some(val.to_string());
                    }
                }
                None
            };

            return ParsedSkill {
                title: extract("title"),
                description: extract("description"),
                body,
            };
        }
    }
    ParsedSkill {
        title: None,
        description: None,
        body: raw.trim().to_string(),
    }
}

pub fn archive_skill_folder(source_dir: &Path, removed_root: &Path) {
    let _ = fs::create_dir_all(removed_root);
    let base = source_dir
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "skill".to_string());
    let clean: String = base
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '-'
            }
        })
        .take(64)
        .collect();
    let dest = removed_root.join(format!(
        "{}-{}-{}",
        if clean.is_empty() { "skill" } else { &clean },
        compact_timestamp(),
        &Uuid::new_v4().simple().to_string()[..4]
    ));
    if fs::rename(source_dir, &dest).is_err() {
        let _ = copy_dir_recursive(source_dir, &dest);
        let _ = fs::remove_dir_all(source_dir);
    }
}

pub fn materialize_skills(
    root: &Path,
    skills: &[SkillRecord],
    folders: &HashMap<String, PathBuf>,
) -> std::io::Result<Vec<String>> {
    fs::create_dir_all(root)?;
    let owned_file = root.join(".strata-skills.json");
    let manifest: Option<HashSet<String>> = fs::read_to_string(&owned_file)
        .ok()
        .and_then(|r| serde_json::from_str::<Value>(&r).ok())
        .and_then(|v| v.get("folders").and_then(|f| f.as_array()).cloned())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(String::from))
                .collect()
        });

    let mut keep = HashSet::new();
    for s in skills {
        let stripped = s
            .id
            .strip_prefix("my-")
            .or_else(|| s.id.strip_prefix("ws-"))
            .unwrap_or(&s.id);
        let base_slug = {
            let sl = skill_slug(stripped);
            if sl.is_empty() {
                skill_slug(&s.name)
            } else {
                sl
            }
        };
        if base_slug.is_empty() || s.body.trim().is_empty() {
            continue;
        }
        let mut unique = base_slug.clone();
        let mut n = 2usize;
        while keep.contains(&unique) || is_foreign_skill_dir(root, &unique, manifest.as_ref()) {
            unique = format!("{base_slug}-{n}");
            n += 1;
        }
        keep.insert(unique.clone());

        let dir = root.join(&unique);
        fs::create_dir_all(&dir)?;

        let base_desc = format!("{}. {}", s.name, s.description).trim().to_string();
        let base_lower = base_desc.to_ascii_lowercase();
        let extra_triggers: Vec<String> = s
            .triggers
            .iter()
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty() && !base_lower.contains(&t.to_ascii_lowercase()))
            .take(6)
            .collect();
        let full_desc = if extra_triggers.is_empty() {
            base_desc
        } else {
            format!("{base_desc} (Triggers: {})", extra_triggers.join(", "))
        };
        let md_text = format_skill_file(&unique, None, &full_desc, &s.body, !s.enabled);
        let md_file = dir.join("SKILL.md");
        let existing = fs::read_to_string(&md_file).unwrap_or_default();
        if existing != md_text {
            fs::write(&md_file, md_text)?;
        }

        if let Some(src_folder) = folders.get(&s.id) {
            let _ = copy_skill_extras(src_folder, &dir);
        }
    }

    if let Ok(rd) = fs::read_dir(root) {
        let removed_aside = root
            .parent()
            .unwrap_or(root)
            .join("skills-removed");
        for ent in rd.flatten() {
            let name = ent.file_name().to_string_lossy().into_owned();
            if !ent.path().is_dir() || keep.contains(&name) {
                continue;
            }
            if is_owned_skill_dir(root, &name, manifest.as_ref()) {
                archive_skill_folder(&ent.path(), &removed_aside);
            }
        }
    }

    let mut sorted_keep: Vec<String> = keep.into_iter().collect();
    sorted_keep.sort();
    let note = serde_json::to_string(&json!({ "folders": sorted_keep })).unwrap_or_default();
    if fs::read_to_string(&owned_file).unwrap_or_default() != note {
        let _ = fs::write(&owned_file, note);
    }
    Ok(sorted_keep)
}

fn is_owned_skill_dir(root: &Path, name: &str, manifest: Option<&HashSet<String>>) -> bool {
    manifest.map(|m| m.contains(name)).unwrap_or(false)
        || root.join(name).join(".strata-copied.json").exists()
}

fn is_foreign_skill_dir(root: &Path, name: &str, manifest: Option<&HashSet<String>>) -> bool {
    let dir = root.join(name);
    if !dir.exists() {
        return false;
    }
    if is_owned_skill_dir(root, name, manifest) {
        return false;
    }
    manifest.is_some()
}

fn copy_skill_extras(from: &Path, to: &Path) -> std::io::Result<()> {
    let mut found = Vec::new();
    let mut total_bytes = 0u64;

    fn walk_extras(
        dir: &Path,
        rel: &str,
        depth: usize,
        found: &mut Vec<String>,
        total_bytes: &mut u64,
    ) {
        if depth > 6 || found.len() >= 500 {
            return;
        }
        let Ok(rd) = fs::read_dir(dir) else { return };
        for ent in rd.flatten() {
            if found.len() >= 500 {
                return;
            }
            let name = ent.file_name().to_string_lossy().into_owned();
            if rel.is_empty() && name.eq_ignore_ascii_case("skill.md") {
                continue;
            }
            let next_rel = if rel.is_empty() {
                name.clone()
            } else {
                format!("{rel}/{name}")
            };
            let path = ent.path();
            if path.is_dir() {
                if !name.starts_with('.') && name != "node_modules" {
                    walk_extras(&path, &next_rel, depth + 1, found, total_bytes);
                }
            } else if path.is_file() && !name.starts_with('.') {
                if let Ok(m) = path.metadata() {
                    if m.len() <= 16 * 1024 * 1024 && *total_bytes + m.len() <= 64 * 1024 * 1024 {
                        *total_bytes += m.len();
                        found.push(next_rel);
                    }
                }
            }
        }
    }

    walk_extras(from, "", 0, &mut found, &mut total_bytes);
    for rel in &found {
        let src = from.join(rel);
        let dst = to.join(rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        let _ = fs::copy(&src, &dst);
    }
    let copied_note = to.join(".strata-copied.json");
    if let Ok(s) = serde_json::to_string(&found) {
        let _ = fs::write(copied_note, s);
    }
    Ok(())
}

/// Select matching enabled skills (`skill-selection.mjs::selectSkills`).
pub fn select_skills(
    skills: &[SkillRecord],
    message: &str,
    workspace_id: Option<&str>,
) -> Vec<SkillRecord> {
    let text_lower = message.to_lowercase();
    let msg_feats = content_features(&text_lower);

    skills
        .iter()
        .filter(|skill| {
            if !skill.enabled {
                return false;
            }
            if let Some(ref only) = skill.only_in {
                if workspace_id != Some(only.as_str()) {
                    return false;
                }
            }
            if skill.body.trim().is_empty() {
                return false;
            }
            if skill
                .triggers
                .iter()
                .any(|tr| !tr.is_empty() && text_lower.contains(&tr.to_lowercase()))
            {
                return true;
            }
            matches_skill_semantically(skill, &msg_feats)
        })
        .cloned()
        .collect()
}

pub fn with_skills(skills: &[SkillRecord], message: &str, workspace_id: Option<&str>) -> String {
    let selected = select_skills(skills, message, workspace_id);
    if selected.is_empty() {
        return message.to_string();
    }
    let block = selected
        .iter()
        .map(|s| format!("Skill: {}\n{}", s.name, s.body.trim()))
        .collect::<Vec<_>>()
        .join("\n\n");
    format!("{message}\n\n[Instructions for this message]\n{block}")
}

pub fn history_with_skills(
    skills: &[SkillRecord],
    history: &[Value],
    workspace_id: Option<&str>,
) -> Vec<Value> {
    if skills.is_empty() {
        return history.to_vec();
    }
    history
        .iter()
        .map(|m| {
            if m.get("role").and_then(|v| v.as_str()) == Some("user") {
                if let Some(content) = m.get("content").and_then(|v| v.as_str()) {
                    let mut cloned = m.clone();
                    cloned["content"] = Value::String(with_skills(skills, content, workspace_id));
                    return cloned;
                }
            }
            m.clone()
        })
        .collect()
}

struct ContentFeatures {
    word_count: usize,
    features: HashSet<String>,
}

fn stem_token(w: &str) -> String {
    if w.chars().count() <= 4 {
        return w.to_string();
    }
    let mut s = w.to_string();
    for suf in ["ing", "tion", "sion", "ment", "ness"] {
        if let Some(stripped) = s.strip_suffix(suf) {
            s = stripped.to_string();
            break;
        }
    }
    if let Some(stripped) = s.strip_suffix("ies") {
        s = format!("{stripped}y");
    } else {
        for suf in ["es", "ed", "s"] {
            if let Some(stripped) = s.strip_suffix(suf) {
                s = stripped.to_string();
                break;
            }
        }
    }
    s
}

fn content_features(text: &str) -> ContentFeatures {
    let stopwords: HashSet<&str> = [
        "the", "and", "for", "with", "this", "that", "from", "into", "over", "after", "before",
        "what", "when", "where", "which", "would", "could", "should", "have", "has", "had",
        "please", "thanks", "now", "just", "only", "also", "again", "some", "more", "make", "give",
        "tell", "show", "look", "check", "plain", "question", "hello", "there", "about", "file",
        "files", "code", "using", "used", "need", "want", "like",
    ]
    .into_iter()
    .collect();

    let intent_groups: &[&[&str]] = &[
        &[
            "review",
            "audit",
            "inspect",
            "correctness",
            "defect",
            "defects",
            "bug",
            "bugs",
            "leak",
            "leaks",
            "boundary",
        ],
        &[
            "readme",
            "documentation",
            "docstring",
            "docstrings",
            "changelog",
            "guide",
        ],
        &["commit", "commits", "git", "conventional"],
        &[
            "refactor",
            "cleanup",
            "simplify",
            "restructure",
            "modularize",
        ],
        &[
            "test",
            "tests",
            "testing",
            "spec",
            "fuzz",
            "invariant",
            "invariants",
            "coverage",
        ],
    ];

    let words: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|w| w.chars().count() >= 3 && !stopwords.contains(w))
        .map(String::from)
        .collect();

    let mut features = HashSet::new();
    for w in &words {
        let stem = stem_token(w);
        if !stopwords.contains(stem.as_str()) {
            features.insert(format!("s:{stem}"));
        }
        for (idx, grp) in intent_groups.iter().enumerate() {
            if grp.contains(&w.as_str()) || grp.contains(&stem.as_str()) {
                features.insert(format!("intent:{idx}"));
            }
        }
    }

    ContentFeatures {
        word_count: words.len(),
        features,
    }
}

fn matches_skill_semantically(skill: &SkillRecord, msg_info: &ContentFeatures) -> bool {
    if msg_info.word_count < 4 || msg_info.features.len() < 2 {
        return false;
    }
    let combined = format!(
        "{} {} {}",
        skill.name,
        skill.description,
        skill.triggers.join(" ")
    )
    .to_lowercase();
    let skill_info = content_features(&combined);
    if skill_info.features.is_empty() {
        return false;
    }
    let mut overlap = 0usize;
    let mut has_intent = false;
    for feat in &msg_info.features {
        if skill_info.features.contains(feat) {
            overlap += 1;
            if feat.starts_with("intent:") {
                has_intent = true;
            }
        }
    }
    overlap >= 3 || (has_intent && overlap >= 2)
}

fn bundled_skills() -> Vec<SkillRecord> {
    vec![
        SkillRecord {
            id: "commit-messages".to_string(),
            name: "Commit messages".to_string(),
            description: "Writes conventional-commit messages from a diff, with a scope line and a why-paragraph.".to_string(),
            body: "Write the commit message for the staged change.\n\nSubject line: conventional commits, imperative mood, at most 72 characters.\nBody: one paragraph explaining why the change was made, not what changed —\nthe diff already says what changed. Wrap at 72 columns.\n\nIf the diff contains more than one unrelated change, say so instead of\ninventing a single narrative for it.".to_string(),
            source: "bundled".to_string(),
            enabled: true,
            triggers: vec!["commit".to_string(), "git message".to_string(), "stage these changes".to_string()],
            size_kb: 3.2,
            only_in: None,
            use_count: 0,
            last_used_at: None,
        },
        SkillRecord {
            id: "code-review".to_string(),
            name: "Code review".to_string(),
            description: "Reviews a file or diff for correctness first, style second, and reports findings with line numbers.".to_string(),
            body: "Review the code that follows and report findings.\n\nCorrectness first: wrong results, unhandled cases, races, resource leaks.\nThen security. Then clarity. Style last, and only where it hides a bug.\n\nFor each finding give the line, what is wrong, and what would fix it. If the\ncode is fine, say that plainly rather than inventing minor notes to seem\nuseful. Never restate what the code does.".to_string(),
            source: "bundled".to_string(),
            enabled: true,
            triggers: vec!["review this".to_string(), "find bugs".to_string(), "check my code".to_string()],
            size_kb: 5.6,
            only_in: None,
            use_count: 0,
            last_used_at: None,
        },
        SkillRecord {
            id: "release-notes".to_string(),
            name: "Release notes".to_string(),
            description: "Turns merged commits into user-facing release notes grouped by feature, fix and breaking change.".to_string(),
            body: "Turn the merged commits into release notes a user would understand.\n\nGroup by Feature, Fix, and Breaking change. Write for someone who uses the\nproduct, not someone who wrote it: no commit hashes, no internal file names,\nno \"refactored X\".\n\nOmit anything with no user-visible effect. If nothing user-visible shipped,\nsay so in one line rather than padding.".to_string(),
            source: "bundled".to_string(),
            enabled: false,
            triggers: vec!["release notes".to_string(), "changelog".to_string(), "what shipped".to_string()],
            size_kb: 2.8,
            only_in: None,
            use_count: 0,
            last_used_at: None,
        },
        SkillRecord {
            id: "hardware-report".to_string(),
            name: "Hardware report".to_string(),
            description: "Explains what this machine can run, in plain language, from the detected CPU, GPU and memory.".to_string(),
            body: "Explain what this machine can run, in plain language.\n\nLead with the verdict: which model classes will run comfortably, which will be\ntight, which will not fit. Then the evidence — CPU, accelerator, memory — in\nthat order of importance to the reader.\n\nAvoid jargon a non-technical person would not know: \"unified memory\", not\n\"UMA\"; \"graphics memory\", not \"VRAM\". Give sizes in GB and say what they mean\nfor the choice being made.".to_string(),
            source: "bundled".to_string(),
            enabled: true,
            triggers: vec!["can this run".to_string(), "my hardware".to_string(), "how fast".to_string()],
            size_kb: 2.1,
            only_in: None,
            use_count: 0,
            last_used_at: None,
        },
    ]
}
