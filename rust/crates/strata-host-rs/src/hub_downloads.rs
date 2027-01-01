//! HuggingFace Hub search, split-GGUF/.strata file grouping, Range-header GGUF architecture
//! inspection (`hugging-face.mjs`), and sequential resumable HTTP Range download queue
//! (`hub-transfer.mjs`), matching the exact `ModelManager.tsx` / `hub-fit.ts` frontend contracts.

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use parking_lot::Mutex;
use regex::Regex;
use reqwest::header::{ACCEPT_ENCODING, AUTHORIZATION, CONTENT_RANGE, RANGE, USER_AGENT};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use strata_core::agent_api::CancelToken;
use strata_core::gguf::poly_arch_spec;
use tokio::sync::Notify;

use crate::hub::EventHub;
use crate::util::{now_iso, read_json_or, rename_replace, uid, write_json_atomic, write_json_atomic_sync};

const HUB_PINS_JSON: &str = include_str!("../data/hub-pins.json");
const HF_USER_AGENT: &str = "PolyStrata-Host/0.2.28";
const ACCESS_ERROR: &str = "Check your Hugging Face read token and repository access.";
const DOWNLOAD_ERROR: &str = "Hugging Face download failed.";
const CHANGED_ERROR: &str = "The repository changed. Search again.";
const INCOMPATIBLE_ERROR: &str = "This model is not supported by the installed engine.";
const LISTING_CACHE_TTL: Duration = Duration::from_secs(180);
const LISTING_CACHE_MAX: usize = 16;

pub fn hf_base_url() -> String {
    env::var("STRATA_HF_BASE_URL")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "https://huggingface.co".to_string())
}

pub fn validate_repo_id(repo: &str) -> Result<String> {
    let trimmed = repo.trim();
    if trimmed.is_empty()
        || trimmed.len() > 200
        || trimmed.contains("..")
        || trimmed
            .chars()
            .any(|c| c.is_control() || c.is_whitespace() || c == '\\')
    {
        bail!("Enter a valid Hugging Face repository (owner/model).");
    }
    let parts: Vec<&str> = trimmed.split('/').collect();
    if parts.len() != 2 || parts[0].is_empty() || parts[1].is_empty() {
        bail!("Enter a valid Hugging Face repository (owner/model).");
    }
    for part in &parts {
        let mut chars = part.chars();
        let Some(first) = chars.next() else {
            bail!("Enter a valid Hugging Face repository (owner/model).");
        };
        if !first.is_ascii_alphanumeric() {
            bail!("Enter a valid Hugging Face repository (owner/model).");
        }
        if !chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')) {
            bail!("Enter a valid Hugging Face repository (owner/model).");
        }
    }
    Ok(trimmed.to_string())
}

pub fn validate_hub_rel_path(rel: &str) -> Result<String> {
    let trimmed = rel.trim().trim_start_matches('/');
    if trimmed.is_empty()
        || trimmed.len() > 512
        || trimmed.contains("..")
        || trimmed.contains('\\')
        || trimmed.chars().any(|c| c.is_control())
    {
        bail!("Invalid file path in Hugging Face repository.");
    }
    for seg in trimmed.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            bail!("Invalid file path in Hugging Face repository.");
        }
    }
    Ok(trimmed.to_string())
}

fn is_hex40(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn build_hf_client(timeout_secs: u64) -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .user_agent(HF_USER_AGENT)
        .connect_timeout(Duration::from_secs(20))
        .timeout(Duration::from_secs(timeout_secs))
        .build()?)
}

fn auth_header(token: Option<&str>) -> Option<String> {
    let t = token
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .or_else(|| {
            env::var("HF_TOKEN")
                .ok()
                .or_else(|| env::var("HUGGING_FACE_HUB_TOKEN").ok())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })?;
    Some(format!("Bearer {t}"))
}

fn token_cache_key(repo: &str, token: Option<&str>) -> String {
    let mut h = Sha256::new();
    h.update(token.unwrap_or("").trim().as_bytes());
    format!("{}@{}", repo.to_ascii_lowercase(), hex::encode(h.finalize()))
}

// ============================================================================
// Hub File Grouping, Projector Discovery & Listing Cache
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HubPart {
    pub path: String,
    pub index: usize,
    pub bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hash: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HubFileSet {
    pub name: String,
    pub path: String,
    pub bytes: u64,
    pub count: usize,
    pub parts: Vec<HubPart>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HubProjector {
    pub path: String,
    pub bytes: u64,
    pub hash: String,
}

#[derive(Debug, Clone)]
pub struct CachedListing {
    pub repo: String,
    pub revision: String,
    pub files: Vec<HubFileSet>,
    pub projectors: Vec<HubProjector>,
    pub restricted: bool,
    pub fetched_at: Instant,
}

fn listing_cache() -> &'static Mutex<HashMap<String, CachedListing>> {
    static CACHE: OnceLock<Mutex<HashMap<String, CachedListing>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn get_cached_listing(repo: &str, token: Option<&str>) -> Option<CachedListing> {
    let key = token_cache_key(repo, token);
    let cache = listing_cache().lock();
    let entry = cache.get(&key)?;
    if entry.fetched_at.elapsed() < LISTING_CACHE_TTL {
        Some(entry.clone())
    } else {
        None
    }
}

fn put_cached_listing(repo: &str, token: Option<&str>, listing: CachedListing) {
    let key = token_cache_key(repo, token);
    let mut cache = listing_cache().lock();
    if cache.len() >= LISTING_CACHE_MAX && !cache.contains_key(&key) {
        if let Some(oldest) = cache
            .iter()
            .min_by_key(|(_, v)| v.fetched_at)
            .map(|(k, _)| k.clone())
        {
            cache.remove(&oldest);
        }
    }
    cache.insert(key, listing);
}

fn is_model_extension(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".gguf") || lower.ends_with(".strata")
}

fn is_projector_path(path: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"(?i)(?:^|[-_. /])(?:mmproj\w*|vision|projector)(?:$|[-_. /])").unwrap()
    });
    is_model_extension(path) && re.is_match(path)
}

fn is_excluded_aux_path(path: &str) -> bool {
    static AUX_RE: OnceLock<Regex> = OnceLock::new();
    static MTP_MARKER_RE: OnceLock<Regex> = OnceLock::new();
    static EMBEDDED_MTP_RE: OnceLock<Regex> = OnceLock::new();

    let aux_re = AUX_RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:^|[-_. /])(?:mmproj\w*|dflash2?|draft(?:er)?|lora|adapter|imatrix|projector|vision|tokenizer|vocab|clip|embedding|ple|loop)(?:$|[-_. /])",
        )
        .unwrap()
    });
    if aux_re.is_match(path) {
        return true;
    }
    let mtp_marker = MTP_MARKER_RE
        .get_or_init(|| Regex::new(r"(?i)(?:^|[-_. /])mtp(?:$|[-_. /])").unwrap());
    let embedded_mtp = EMBEDDED_MTP_RE.get_or_init(|| {
        Regex::new(r"(?i)(?:^|[-_])MTP[-_](?:UD[-_])?(?:I?Q\d|BF16|F16|F32|MXFP4)").unwrap()
    });
    let base = path.rsplit('/').next().unwrap_or(path);
    mtp_marker.is_match(path) && !embedded_mtp.is_match(base)
}

/// Group raw repository file entries `(path, bytes, sha256)` into complete model `HubFileSet`s
/// and companion `HubProjector`s matching `hugging-face.mjs::groupedModelFiles` / `projectorFiles`.
pub fn group_repo_files(
    entries: &[(String, u64, Option<String>)],
) -> (Vec<HubFileSet>, Vec<HubProjector>) {
    static SHARD_RE: OnceLock<Regex> = OnceLock::new();
    let shard_re =
        SHARD_RE.get_or_init(|| Regex::new(r"(?i)^(.*)-(\d{5})-of-(\d{5})\.gguf$").unwrap());

    let mut projectors = Vec::new();
    let mut groups: HashMap<String, (String, usize, Vec<HubPart>)> = HashMap::new();

    for (path, bytes, sha) in entries {
        if validate_hub_rel_path(path).is_err() || !is_model_extension(path) || *bytes == 0 {
            continue;
        }
        let clean_sha = sha
            .as_deref()
            .filter(|s| is_hex64(s))
            .map(|s| s.to_ascii_lowercase());

        if is_projector_path(path) {
            if let Some(hash) = clean_sha {
                projectors.push(HubProjector {
                    path: path.clone(),
                    bytes: *bytes,
                    hash,
                });
            }
            continue;
        }

        if is_excluded_aux_path(path) {
            continue;
        }

        if let Some(caps) = shard_re.captures(path) {
            let prefix = caps[1].to_string();
            let index: usize = caps[2].parse().unwrap_or(0);
            let count: usize = caps[3].parse().unwrap_or(0);
            if index < 1 || index > count || count > 1024 {
                continue;
            }
            let key = format!("split:{prefix}:{count}");
            let entry = groups
                .entry(key)
                .or_insert_with(|| (format!("{prefix}.gguf"), count, Vec::new()));
            entry.2.push(HubPart {
                path: path.clone(),
                index,
                bytes: *bytes,
                hash: clean_sha,
            });
        } else {
            let entry = groups
                .entry(path.clone())
                .or_insert_with(|| (path.clone(), 1, Vec::new()));
            entry.2.push(HubPart {
                path: path.clone(),
                index: 1,
                bytes: *bytes,
                hash: clean_sha,
            });
        }
    }

    let mut files = Vec::new();
    for (_, (name, count, mut parts)) in groups {
        parts.sort_by_key(|p| p.index);
        if parts.len() != count {
            continue;
        }
        let valid = parts
            .iter()
            .enumerate()
            .all(|(i, p)| p.index == i + 1 && p.bytes > 0);
        if !valid {
            continue;
        }
        let total_bytes: u64 = parts.iter().map(|p| p.bytes).sum();
        let primary_path = parts[0].path.clone();
        files.push(HubFileSet {
            name,
            path: primary_path,
            bytes: total_bytes,
            count,
            parts,
        });
    }

    files.sort_by(|a, b| a.bytes.cmp(&b.bytes).then_with(|| a.path.cmp(&b.path)));
    (files, projectors)
}

fn extract_repo_from_query(text: &str) -> Option<String> {
    static LINK_RE: OnceLock<Regex> = OnceLock::new();
    let re = LINK_RE.get_or_init(|| {
        Regex::new(
            r"(?i)^https?://huggingface\.co/([^/?#]+/[^/?#]+)(?:/(?:tree|blob|resolve)/[^?#]*|/?)$",
        )
        .unwrap()
    });
    if let Some(caps) = re.captures(text) {
        let candidate = &caps[1];
        if let Ok(valid) = validate_repo_id(candidate) {
            return Some(valid);
        }
    }
    if let Ok(valid) = validate_repo_id(text) {
        return Some(valid);
    }
    None
}

async fn fetch_hub_listing_inner(
    repo_raw: &str,
    revision: Option<&str>,
    token: Option<&str>,
) -> Result<CachedListing> {
    let repo = validate_repo_id(repo_raw)?;
    let rev_clean = revision
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.contains('/') && !s.contains(".."));
    let base = hf_base_url();
    let client = build_hf_client(25)?;
    let auth = auth_header(token);

    let meta_url = match rev_clean {
        Some(r) if r != "main" => {
            format!("{base}/api/models/{repo}/revision/{}?blobs=true", urlencoding::encode(r))
        }
        _ => format!("{base}/api/models/{repo}?blobs=true"),
    };
    let mut meta_req = client.get(&meta_url);
    if let Some(ref a) = auth {
        meta_req = meta_req.header(AUTHORIZATION, a.clone());
    }
    let resp = meta_req
        .send()
        .await
        .context("Could not read the Hugging Face repository.")?;
    let status = resp.status().as_u16();
    if status == 401 || status == 403 {
        bail!("{ACCESS_ERROR}");
    }
    if !resp.status().is_success() {
        bail!("Could not read the public Hugging Face repository (HTTP {status}).");
    }
    let meta: Value = resp.json().await.context("Invalid Hugging Face JSON")?;
    let is_private = meta
        .get("private")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let is_gated = meta
        .get("gated")
        .map(|v| !v.is_null() && v != &Value::Bool(false))
        .unwrap_or(false);
    let restricted = is_private || is_gated;
    if restricted && auth.is_none() {
        bail!("{ACCESS_ERROR}");
    }

    let resolved_rev = meta
        .get("sha")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or(rev_clean)
        .unwrap_or("main")
        .to_string();

    // Extract `(path, size, sha256)` from `siblings` (returned directly by `?blobs=true`).
    let mut file_entries: Vec<(String, u64, Option<String>)> = Vec::new();
    let mut need_tree_fallback = false;
    if let Some(siblings) = meta.get("siblings").and_then(Value::as_array) {
        for sib in siblings {
            let Some(p) = sib.get("rfilename").and_then(Value::as_str) else {
                continue;
            };
            if !is_model_extension(p) {
                continue;
            }
            let size = sib
                .get("size")
                .and_then(Value::as_u64)
                .or_else(|| {
                    sib.get("lfs")
                        .and_then(|l| l.get("size"))
                        .and_then(Value::as_u64)
                })
                .unwrap_or(0);
            let sha = sib
                .get("lfs")
                .and_then(|l| l.get("sha256").or_else(|| l.get("oid")))
                .and_then(Value::as_str)
                .filter(|s| is_hex64(s))
                .map(|s| s.to_ascii_lowercase());
            if size == 0 {
                need_tree_fallback = true;
            }
            file_entries.push((p.to_string(), size, sha));
        }
    } else {
        need_tree_fallback = true;
    }

    // Fallback to `/tree/{rev}?recursive=true` if `?blobs=true` didn't include sizes or siblings.
    if file_entries.is_empty() || need_tree_fallback {
        let tree_url = format!(
            "{base}/api/models/{repo}/tree/{}?recursive=true",
            urlencoding::encode(&resolved_rev)
        );
        let mut tree_req = client.get(&tree_url);
        if let Some(ref a) = auth {
            tree_req = tree_req.header(AUTHORIZATION, a.clone());
        }
        if let Ok(tree_resp) = tree_req.send().await {
            if tree_resp.status().is_success() {
                if let Ok(tree_rows) = tree_resp.json::<Vec<Value>>().await {
                    let mut tree_entries = Vec::new();
                    for item in tree_rows {
                        if item.get("type").and_then(Value::as_str) != Some("file") {
                            continue;
                        }
                        let Some(p) = item.get("path").and_then(Value::as_str) else {
                            continue;
                        };
                        if !is_model_extension(p) {
                            continue;
                        }
                        let size = item
                            .get("lfs")
                            .and_then(|l| l.get("size"))
                            .and_then(Value::as_u64)
                            .or_else(|| item.get("size").and_then(Value::as_u64))
                            .unwrap_or(0);
                        let sha = item
                            .get("lfs")
                            .and_then(|l| l.get("oid").or_else(|| l.get("sha256")))
                            .and_then(Value::as_str)
                            .filter(|s| is_hex64(s))
                            .map(|s| s.to_ascii_lowercase());
                        tree_entries.push((p.to_string(), size, sha));
                    }
                    if !tree_entries.is_empty() {
                        file_entries = tree_entries;
                    }
                }
            }
        }
    }

    let (files, projectors) = group_repo_files(&file_entries);
    let listing = CachedListing {
        repo: repo.clone(),
        revision: resolved_rev,
        files,
        projectors,
        restricted,
        fetched_at: Instant::now(),
    };
    if rev_clean.is_none() || rev_clean == Some("main") {
        put_cached_listing(&repo, token, listing.clone());
    }
    Ok(listing)
}

fn listing_to_json(listing: &CachedListing) -> Value {
    json!({
        "repo": listing.repo,
        "revision": listing.revision,
        "files": listing.files,
        "projectors": listing.projectors,
        "restricted": listing.restricted,
    })
}

/// `POST /api/native/hub/search`
/// Returns either a repo `Listing` (`{ repo, revision, files, projectors, restricted }`) when the
/// user pasted a Hugging Face URL or `owner/model` ID, or `{ results: [{ id, downloads }] }`.
pub async fn search_hub(query: &str, token: Option<&str>, limit: usize) -> Result<Value> {
    let q = query.trim();
    if q.is_empty() || q.len() > 512 {
        bail!("Enter a search query or Hugging Face repository URL.");
    }

    if let Some(repo) = extract_repo_from_query(q) {
        let listing = fetch_hub_listing_inner(&repo, None, token).await?;
        return Ok(listing_to_json(&listing));
    }

    if q.contains('/') || q.contains(':') {
        bail!("Invalid Hugging Face repository or URL.");
    }

    let lim = limit.clamp(1, 40);
    let base = hf_base_url();
    let url = format!(
        "{base}/api/models?search={}&filter=gguf&sort=downloads&direction=-1&limit={lim}",
        urlencoding::encode(q)
    );
    let client = build_hf_client(25)?;
    let auth = auth_header(token);
    let mut req = client.get(&url);
    if let Some(ref a) = auth {
        req = req.header(AUTHORIZATION, a.clone());
    }
    let resp = req.send().await.context("Failed to reach Hugging Face Hub.")?;
    let status = resp.status().as_u16();
    if status == 401 || status == 403 {
        bail!("{ACCESS_ERROR}");
    }
    if !resp.status().is_success() {
        bail!("Hugging Face Hub returned HTTP {status}.");
    }
    let rows: Vec<Value> = resp.json().await.unwrap_or_default();
    let has_token = auth.is_some();

    let mut results = Vec::with_capacity(rows.len());
    for row in rows {
        let repo = row
            .get("id")
            .or_else(|| row.get("modelId"))
            .and_then(Value::as_str)
            .unwrap_or("");
        if validate_repo_id(repo).is_err() {
            continue;
        }
        let is_private = row
            .get("private")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let is_gated = row
            .get("gated")
            .map(|v| !v.is_null() && v != &Value::Bool(false))
            .unwrap_or(false);
        if !has_token && (is_private || is_gated) {
            continue;
        }
        results.push(json!({
            "id": repo,
            "downloads": row.get("downloads").and_then(Value::as_u64).unwrap_or(0),
        }));
    }

    Ok(json!({ "results": results }))
}

/// `POST /api/native/hub/files`
pub async fn hub_files(repo_raw: &str, revision: Option<&str>, token: Option<&str>) -> Result<Value> {
    let listing = fetch_hub_listing_inner(repo_raw, revision, token).await?;
    Ok(listing_to_json(&listing))
}

// ============================================================================
// GGUF Prefix Inspection, Hub Pins, PolyHub Catalog Match & Compatibility Check
// ============================================================================

#[derive(Debug, Clone)]
struct HubPinRow {
    family: String,
    model: String,
    parts: Vec<(String, u64)>,
    extra: u64,
    companion: bool,
    projectors: Vec<(String, u64, String)>,
}

fn load_hub_pins() -> Vec<HubPinRow> {
    let raw: Value = serde_json::from_str(HUB_PINS_JSON).unwrap_or_else(|_| json!([]));
    let mut rows = Vec::new();
    let Some(arr) = raw.as_array() else {
        return rows;
    };
    for item in arr {
        let Some(family) = item.get("family").and_then(Value::as_str) else {
            continue;
        };
        let Some(model) = item.get("model").and_then(Value::as_str) else {
            continue;
        };
        let mut parts = Vec::new();
        if let Some(parr) = item.get("parts").and_then(Value::as_array) {
            for p in parr {
                if let Some(tup) = p.as_array() {
                    if let (Some(h), Some(sz)) = (
                        tup.first().and_then(Value::as_str),
                        tup.get(1).and_then(Value::as_u64),
                    ) {
                        parts.push((h.to_ascii_lowercase(), sz));
                    }
                }
            }
        }
        let mut projectors = Vec::new();
        if let Some(proj_arr) = item.get("projectors").and_then(Value::as_array) {
            for p in proj_arr {
                if let Some(tup) = p.as_array() {
                    if let (Some(h), Some(sz), Some(n)) = (
                        tup.first().and_then(Value::as_str),
                        tup.get(1).and_then(Value::as_u64),
                        tup.get(2).and_then(Value::as_str),
                    ) {
                        projectors.push((h.to_ascii_lowercase(), sz, n.to_string()));
                    }
                }
            }
        }
        rows.push(HubPinRow {
            family: family.to_string(),
            model: model.to_string(),
            parts,
            extra: item.get("extra").and_then(Value::as_u64).unwrap_or(0),
            companion: item
                .get("companion")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            projectors,
        });
    }
    rows
}

fn read_tagged_scalar_int(head: &[u8], key: &str) -> Option<u64> {
    let tag = key.as_bytes();
    if tag.is_empty() || head.len() < tag.len() + 16 {
        return None;
    }
    let mut from = 0usize;
    while from + tag.len() <= head.len() {
        let rel = head[from..]
            .windows(tag.len())
            .position(|w| w == tag)?;
        let pos = from + rel;
        from = pos + 1;
        if pos < 8 {
            continue;
        }
        let key_len = u64::from_le_bytes(head[pos - 8..pos].try_into().ok()?);
        if key_len != tag.len() as u64 {
            continue;
        }
        let type_at = pos + tag.len();
        if type_at + 8 > head.len() {
            return None;
        }
        let vtype = u32::from_le_bytes(head[type_at..type_at + 4].try_into().ok()?);
        let val_at = type_at + 4;
        match vtype {
            4 if val_at + 4 <= head.len() => {
                return Some(u32::from_le_bytes(head[val_at..val_at + 4].try_into().ok()?) as u64);
            }
            5 if val_at + 4 <= head.len() => {
                let v = i32::from_le_bytes(head[val_at..val_at + 4].try_into().ok()?);
                if v >= 0 {
                    return Some(v as u64);
                }
            }
            10 if val_at + 8 <= head.len() => {
                return Some(u64::from_le_bytes(head[val_at..val_at + 8].try_into().ok()?));
            }
            11 if val_at + 8 <= head.len() => {
                let v = i64::from_le_bytes(head[val_at..val_at + 8].try_into().ok()?);
                if v >= 0 {
                    return Some(v as u64);
                }
            }
            _ => {}
        }
    }
    None
}

fn read_tagged_string(head: &[u8], key: &str) -> Option<String> {
    let tag = key.as_bytes();
    if tag.is_empty() || head.len() < tag.len() + 20 {
        return None;
    }
    let mut from = 0usize;
    while from + tag.len() <= head.len() {
        let rel = head[from..]
            .windows(tag.len())
            .position(|w| w == tag)?;
        let pos = from + rel;
        from = pos + 1;
        if pos < 8 {
            continue;
        }
        let key_len = u64::from_le_bytes(head[pos - 8..pos].try_into().ok()?);
        if key_len != tag.len() as u64 {
            continue;
        }
        let type_at = pos + tag.len();
        if type_at + 12 > head.len() {
            return None;
        }
        let vtype = u32::from_le_bytes(head[type_at..type_at + 4].try_into().ok()?);
        if vtype != 8 {
            continue;
        }
        let slen = u64::from_le_bytes(head[type_at + 4..type_at + 12].try_into().ok()?) as usize;
        if slen > 0 && type_at + 12 + slen <= head.len() {
            return Some(String::from_utf8_lossy(&head[type_at + 12..type_at + 12 + slen]).into_owned());
        }
    }
    None
}

/// Best-effort in-memory GGUF v2/v3 KV parser for a partial HTTP `Range: bytes=0-65535` probe.
/// Combines sequential KV reading with direct tagged-key scanning so large early metadata values
/// cannot prevent reading `general.architecture` or layer/embedding geometry.
pub fn parse_gguf_header_slice(slice: &[u8]) -> Result<(u32, u64, HashMap<String, Value>)> {
    if slice.len() < 24 || &slice[0..4] != b"GGUF" {
        bail!("File does not begin with a valid GGUF header.");
    }
    let version = u32::from_le_bytes(slice[4..8].try_into().unwrap());
    if !matches!(version, 2 | 3) {
        bail!("Unsupported GGUF format version {version}.");
    }
    let n_tensors = u64::from_le_bytes(slice[8..16].try_into().unwrap());
    let n_kv = u64::from_le_bytes(slice[16..24].try_into().unwrap());

    let mut off = 24usize;
    let mut meta = HashMap::new();

    fn rd_u32(buf: &[u8], off: &mut usize) -> Option<u32> {
        let end = off.checked_add(4)?;
        let val = u32::from_le_bytes(buf.get(*off..end)?.try_into().ok()?);
        *off = end;
        Some(val)
    }
    fn rd_i32(buf: &[u8], off: &mut usize) -> Option<i32> {
        rd_u32(buf, off).map(|v| v as i32)
    }
    fn rd_u64(buf: &[u8], off: &mut usize) -> Option<u64> {
        let end = off.checked_add(8)?;
        let val = u64::from_le_bytes(buf.get(*off..end)?.try_into().ok()?);
        *off = end;
        Some(val)
    }
    fn rd_str(buf: &[u8], off: &mut usize) -> Option<String> {
        let len = rd_u64(buf, off)? as usize;
        let end = off.checked_add(len)?;
        let bytes = buf.get(*off..end)?;
        *off = end;
        Some(String::from_utf8_lossy(bytes).into_owned())
    }
    fn rd_val(buf: &[u8], off: &mut usize, vt: u32, depth: usize) -> Option<Value> {
        if depth > 3 {
            return None;
        }
        Some(match vt {
            0 => {
                let b = *buf.get(*off)?;
                *off += 1;
                json!(b)
            }
            1 => {
                let b = *buf.get(*off)? as i8;
                *off += 1;
                json!(b)
            }
            2 => {
                let end = off.checked_add(2)?;
                let v = u16::from_le_bytes(buf.get(*off..end)?.try_into().ok()?);
                *off = end;
                json!(v)
            }
            3 => {
                let end = off.checked_add(2)?;
                let v = i16::from_le_bytes(buf.get(*off..end)?.try_into().ok()?);
                *off = end;
                json!(v)
            }
            4 => json!(rd_u32(buf, off)?),
            5 => json!(rd_i32(buf, off)?),
            6 => {
                let bits = rd_u32(buf, off)?;
                json!(f32::from_bits(bits))
            }
            7 => {
                let b = *buf.get(*off)?;
                *off += 1;
                json!(b != 0)
            }
            8 => json!(rd_str(buf, off)?),
            9 => {
                let elem_vt = rd_u32(buf, off)?;
                let count = rd_u64(buf, off)? as usize;
                let fixed_w = match elem_vt {
                    0 | 1 | 7 => Some(1usize),
                    2 | 3 => Some(2usize),
                    4 | 5 | 6 => Some(4usize),
                    10 | 11 | 12 => Some(8usize),
                    _ => None,
                };
                if count > 64 {
                    if let Some(w) = fixed_w {
                        let skip = w.checked_mul(count)?;
                        let end = off.checked_add(skip)?;
                        if end > buf.len() {
                            return None;
                        }
                        *off = end;
                        return Some(json!({ "arrayCount": count }));
                    }
                    for _ in 0..count {
                        let _ = rd_val(buf, off, elem_vt, depth + 1)?;
                    }
                    return Some(json!({ "arrayCount": count }));
                }
                let mut arr = Vec::with_capacity(count);
                for _ in 0..count {
                    arr.push(rd_val(buf, off, elem_vt, depth + 1)?);
                }
                Value::Array(arr)
            }
            10 => json!(rd_u64(buf, off)?),
            11 => json!(rd_u64(buf, off)? as i64),
            12 => {
                let bits = rd_u64(buf, off)?;
                json!(f64::from_bits(bits))
            }
            _ => return None,
        })
    }

    for _ in 0..(n_kv.min(512)) {
        if off >= slice.len() {
            break;
        }
        let Some(key) = rd_str(slice, &mut off) else {
            break;
        };
        let Some(vt) = rd_u32(slice, &mut off) else {
            break;
        };
        if key.starts_with("tokenizer.ggml.") && vt == 9 {
            meta.insert(key.clone(), json!({ "present": true }));
            if rd_val(slice, &mut off, vt, 0).is_none() {
                break;
            }
            continue;
        }
        let Some(val) = rd_val(slice, &mut off, vt, 0) else {
            break;
        };
        meta.insert(key, val);
    }

    // Direct tagged fallback for key fields if sequential walk stopped early on a large KV entry.
    if !meta.contains_key("general.architecture") {
        if let Some(arch) = read_tagged_string(slice, "general.architecture") {
            meta.insert("general.architecture".to_string(), Value::String(arch));
        }
    }
    if !meta.contains_key("general.type") {
        if let Some(gtype) = read_tagged_string(slice, "general.type") {
            meta.insert("general.type".to_string(), Value::String(gtype));
        }
    }
    if let Some(arch) = meta
        .get("general.architecture")
        .and_then(Value::as_str)
        .map(String::from)
    {
        for suffix in [
            "block_count",
            "embedding_length",
            "context_length",
            "nextn_predict_layers",
            "expert_count",
        ] {
            let k = format!("{arch}.{suffix}");
            if !meta.contains_key(&k) {
                if let Some(v) = read_tagged_scalar_int(slice, &k) {
                    meta.insert(k, json!(v));
                }
            }
        }
    }

    Ok((version, n_tensors, meta))
}

fn hub_arch_candidates(arch: &str, meta: &HashMap<String, Value>) -> Vec<&'static str> {
    if arch == "qwen4exp" {
        let blocks = meta.get("qwen4exp.block_count").and_then(Value::as_u64);
        let nextn = meta
            .get("qwen4exp.nextn_predict_layers")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let embd = meta
            .get("qwen4exp.embedding_length")
            .and_then(Value::as_u64);
        let net_layers = blocks.map(|b| b.saturating_sub(nextn));
        if net_layers == Some(40) && embd == Some(4096) {
            return vec!["nemochonk"];
        }
        return vec![
            "qwen4-35b-a3b",
            "thinkingcap-qwen4",
            "qwen4-gsq",
            "qwen",
            "unsloth",
            "swift",
            "gyro",
            "coder",
        ];
    }
    match arch {
        "nemochonk" => vec!["nemochonk"],
        "muse-glimmer" | "muse_glimmer" => vec!["muse-glimmer"],
        "qwen35moe" => vec!["qwen36", "ornith", "ornith122", "tiel"],
        "qwen3next" | "qwen3_next" => vec!["qwen"],
        "clover_moe" => vec!["clover"],
        "inkling2" | "inkling2_loop" => vec!["inkling-2-mini", "inkling-poly"],
        "gemma4" => vec!["gemma4"],
        "glm5-next" | "glm5next" | "glm_moe_dsa" => vec!["glm"],
        "deepseek4" | "deepseek_v2" => vec!["deepseek"],
        "lfm2moe" => vec!["lfm25"],
        "flint" => vec!["flint"],
        "kolibri1" => vec!["kolibri", "minicpmv"],
        "laguna" => vec!["groot"],
        "hy_v4_flash" | "hy4flash" | "hy4-flash" => vec!["hy4-flash"],
        "bailing_moe_v3" | "ling32" => vec!["ling-3.2-air"],
        _ => Vec::new(),
    }
}

fn direct_poly_family_for_arch(arch: &str) -> Option<&'static str> {
    if arch == "nemochonk" {
        return Some("nemochonk");
    }
    poly_arch_spec(arch).map(|s| s.family)
}

#[derive(Debug, Clone)]
pub struct ResolvedHubInspection {
    pub file: HubFileSet,
    pub projector: Option<HubProjector>,
    pub restricted: bool,
    pub status: String,
    pub family: Option<String>,
    pub model: Option<String>,
    pub arch: Option<String>,
    pub extra: u64,
}

fn find_catalog_poly_match(
    catalog: Option<&Value>,
    repo: &str,
    file: &HubFileSet,
    projectors: &[HubProjector],
) -> Option<(String, String, String, Option<String>, Option<HubProjector>)> {
    let families = catalog?.get("families")?.as_array()?;
    for fam in families {
        let fam_id = fam.get("family").and_then(Value::as_str)?;
        let fam_avail = fam.get("available").and_then(Value::as_bool) != Some(false);
        let Some(sizes) = fam.get("sizes").and_then(Value::as_array) else {
            continue;
        };
        for ver in sizes {
            if ver.get("polyEngine").and_then(Value::as_bool) != Some(true) {
                continue;
            }
            let Some(src) = ver.get("polyHub") else {
                continue;
            };
            let src_repo = src.get("repo").and_then(Value::as_str).unwrap_or("");
            let src_arch = src.get("arch").and_then(Value::as_str).map(String::from);
            let by_digest = src_arch.as_deref() == Some("nemochonk");
            if !by_digest && !src_repo.eq_ignore_ascii_case(repo) {
                continue;
            }
            let Some(sibs) = src.get("siblings").and_then(Value::as_array) else {
                continue;
            };
            if sibs.len() != file.parts.len() {
                continue;
            }
            let mut entries = Vec::with_capacity(sibs.len());
            for s in sibs {
                let p = s.get("rfilename").and_then(Value::as_str).unwrap_or("");
                let sz = s
                    .get("size")
                    .and_then(Value::as_u64)
                    .or_else(|| s.get("lfs").and_then(|l| l.get("size")).and_then(Value::as_u64))
                    .unwrap_or(0);
                let h = s
                    .get("lfs")
                    .and_then(|l| l.get("sha256").or_else(|| l.get("oid")))
                    .and_then(Value::as_str)
                    .map(|x| x.to_ascii_lowercase());
                entries.push((p.to_string(), sz, h));
            }
            let (expected_sets, _) = group_repo_files(&entries);
            let Some(exp) = expected_sets.first() else {
                continue;
            };
            if exp.parts.len() != file.parts.len() {
                continue;
            }
            let all_match = exp.parts.iter().zip(file.parts.iter()).all(|(ep, fp)| {
                (by_digest || ep.path == fp.path)
                    && ep.bytes == fp.bytes
                    && ep.hash.is_some()
                    && ep.hash == fp.hash
            });
            if !all_match {
                continue;
            }
            let needs_newer = ver
                .get("needsNewerEngine")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let offered = ver.get("offered").and_then(Value::as_bool) != Some(false);
            let status = if !fam_avail || needs_newer || !offered {
                "unsupported"
            } else {
                "verified"
            };
            let model = ver
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let mut matched_proj = None;
            if ver.get("imagesCapable").and_then(Value::as_bool) != Some(false)
                && ver.get("images").and_then(Value::as_bool) != Some(false)
            {
                if let Some(p) = src.get("projector") {
                    let p_sz = p
                        .get("size")
                        .and_then(Value::as_u64)
                        .or_else(|| p.get("lfs").and_then(|l| l.get("size")).and_then(Value::as_u64))
                        .unwrap_or(0);
                    let p_hash = p
                        .get("lfs")
                        .and_then(|l| l.get("sha256").or_else(|| l.get("oid")))
                        .and_then(Value::as_str)
                        .map(|s| s.to_ascii_lowercase());
                    if let Some(h) = p_hash {
                        matched_proj = projectors
                            .iter()
                            .find(|rp| rp.hash == h && rp.bytes == p_sz)
                            .cloned();
                    }
                }
            }
            return Some((status.to_string(), fam_id.to_string(), model, src_arch, matched_proj));
        }
    }
    None
}

async fn probe_first_64k(
    repo: &str,
    revision: &str,
    part: &HubPart,
    token: Option<&str>,
) -> Result<Vec<u8>> {
    let want = (part.bytes.min(65536)) as usize;
    let want = if want == 0 { 65536 } else { want };
    let base = hf_base_url();
    let encoded_path = part
        .path
        .split('/')
        .map(|s| urlencoding::encode(s).into_owned())
        .collect::<Vec<_>>()
        .join("/");
    let url = format!(
        "{base}/{repo}/resolve/{}/{encoded_path}",
        urlencoding::encode(revision)
    );

    let client = build_hf_client(20)?;
    let mut req = client
        .get(&url)
        .header(ACCEPT_ENCODING, "identity")
        .header(RANGE, format!("bytes=0-{}", want - 1));
    if let Some(auth) = auth_header(token) {
        req = req.header(AUTHORIZATION, auth);
    }
    let resp = req.send().await.context("Failed to probe GGUF header.")?;
    let status = resp.status().as_u16();
    if status == 401 || status == 403 {
        bail!("{ACCESS_ERROR}");
    }
    if !matches!(status, 200 | 206) {
        bail!("{DOWNLOAD_ERROR}");
    }
    if status == 206 && part.bytes > 0 {
        if let Some(cr) = resp.headers().get(CONTENT_RANGE).and_then(|h| h.to_str().ok()) {
            let expected = format!("bytes 0-{}/{}", want - 1, part.bytes);
            if cr != expected {
                bail!("{CHANGED_ERROR}");
            }
        }
    }

    // Stream ONLY up to `want` bytes so a CDN ignoring Range never pulls gigabytes into RAM.
    let mut buf = Vec::with_capacity(want);
    let mut stream = resp.bytes_stream();
    while let Some(chunk_res) = stream.next().await {
        let chunk = chunk_res.context("Stream interrupted while probing model header.")?;
        let remaining = want - buf.len();
        if chunk.len() >= remaining {
            buf.extend_from_slice(&chunk[..remaining]);
            break;
        }
        buf.extend_from_slice(&chunk);
    }
    if buf.len() < 16 {
        bail!("{DOWNLOAD_ERROR}");
    }
    Ok(buf)
}

pub async fn resolve_hub_file_inspection(
    repo_raw: &str,
    revision: Option<&str>,
    path_raw: &str,
    token: Option<&str>,
    catalog: Option<&Value>,
    fresh: bool,
) -> Result<ResolvedHubInspection> {
    let repo = validate_repo_id(repo_raw)?;
    let path = validate_hub_rel_path(path_raw)?;
    let wanted_rev = revision
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let mut listing = if !fresh {
        get_cached_listing(&repo, token)
    } else {
        None
    };
    if listing.is_none() {
        listing = Some(fetch_hub_listing_inner(&repo, wanted_rev, token).await?);
    }
    let mut listing = listing.unwrap();
    if let Some(wrev) = wanted_rev {
        if wrev != "main" && listing.revision != wrev && is_hex40(wrev) {
            listing = fetch_hub_listing_inner(&repo, Some(wrev), token).await?;
        }
    }

    let file = listing
        .files
        .iter()
        .find(|f| f.path == path || f.name == path)
        .cloned()
        .context(CHANGED_ERROR)?;

    // 1. Catalog polyHub exact digest match (highest trust).
    if let Some((status, family, model, arch, projector)) =
        find_catalog_poly_match(catalog, &repo, &file, &listing.projectors)
    {
        return Ok(ResolvedHubInspection {
            file,
            projector,
            restricted: listing.restricted,
            status,
            family: Some(family),
            model: Some(model),
            arch,
            extra: 0,
        });
    }

    // 2. Bundled hub-pins.json exact digest + size match.
    let pins = load_hub_pins();
    let pin = pins.iter().find(|row| {
        row.parts.len() == file.count
            && row
                .parts
                .iter()
                .zip(file.parts.iter())
                .all(|((h, sz), fp)| fp.bytes == *sz && fp.hash.as_deref() == Some(h.as_str()))
    });

    let available_families: Vec<&Value> = catalog
        .and_then(|c| c.get("families"))
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter(|f| {
                    f.get("available").and_then(Value::as_bool) != Some(false)
                        && f.get("sizes")
                            .and_then(Value::as_array)
                            .map(|s| !s.is_empty())
                            .unwrap_or(false)
                })
                .collect()
        })
        .unwrap_or_default();

    let find_cat_ver = |fam: &str, mdl: &str| -> Option<&Value> {
        available_families
            .iter()
            .find(|f| f.get("family").and_then(Value::as_str) == Some(fam))
            .and_then(|f| f.get("sizes").and_then(Value::as_array))
            .and_then(|sizes| {
                sizes
                    .iter()
                    .find(|v| v.get("model").and_then(Value::as_str) == Some(mdl))
            })
    };

    let mut status = "unknown".to_string();
    let mut family: Option<String> = None;
    let mut model: Option<String> = None;
    let mut arch: Option<String> = None;
    let mut extra = 0u64;

    if let Some(p) = pin {
        family = Some(p.family.clone());
        model = Some(p.model.clone());
        extra = p.extra;
        if p.companion {
            status = "companion".to_string();
        } else if catalog.is_none() {
            status = "verified".to_string();
        } else if let Some(v) = find_cat_ver(&p.family, &p.model) {
            let needs_newer = v
                .get("needsNewerEngine")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let offered = v.get("offered").and_then(Value::as_bool) != Some(false);
            let q4_ok = v
                .get("qwen4")
                .and_then(|q| q.get("engine_exists"))
                .and_then(Value::as_bool)
                != Some(false);
            let ling_ok = v
                .get("ling32")
                .and_then(|l| l.get("engine_exists"))
                .and_then(Value::as_bool)
                != Some(false);
            status = if !needs_newer && offered && q4_ok && ling_ok {
                "verified".to_string()
            } else {
                "unsupported".to_string()
            };
        } else {
            status = "unsupported".to_string();
        }
    } else {
        // 3. Probe first 64 KiB of shard 0 via HTTP Range.
        let prefix = probe_first_64k(&repo, &listing.revision, &file.parts[0], token).await?;
        if file.path.to_ascii_lowercase().ends_with(".gguf") {
            match parse_gguf_header_slice(&prefix) {
                Ok((_, _, meta)) => {
                    let gtype = meta
                        .get("general.type")
                        .and_then(Value::as_str)
                        .unwrap_or("model");
                    let detected_arch = meta
                        .get("general.architecture")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if gtype != "model" {
                        status = "unsupported".to_string();
                    } else if !detected_arch.is_empty() {
                        arch = Some(detected_arch.to_string());
                        let candidates = hub_arch_candidates(detected_arch, &meta);
                        let direct_fam = direct_poly_family_for_arch(detected_arch);
                        let mut picked_fam = candidates
                            .iter()
                            .find(|cid| {
                                available_families.iter().any(|f| {
                                    f.get("family").and_then(Value::as_str) == Some(**cid)
                                })
                            })
                            .copied();
                        let poly_ready = catalog.is_none()
                            || available_families.iter().any(|f| {
                                f.get("sizes")
                                    .and_then(Value::as_array)
                                    .map(|s| {
                                        s.iter().any(|v| {
                                            v.get("polyEngine").and_then(Value::as_bool)
                                                == Some(true)
                                        })
                                    })
                                    .unwrap_or(false)
                            });
                        if picked_fam.is_none() && poly_ready {
                            picked_fam = direct_fam.or_else(|| candidates.first().copied());
                        }
                        family = picked_fam.map(String::from);

                        // Size-only layout match against pins if architecture agrees.
                        let layout = pins.iter().find(|row| {
                            row.parts.len() == file.count
                                && row
                                    .parts
                                    .iter()
                                    .zip(file.parts.iter())
                                    .all(|((_, sz), fp)| fp.bytes == *sz)
                                && candidates.contains(&row.family.as_str())
                        });
                        if let Some(lay) = layout {
                            family = Some(lay.family.clone());
                            model = Some(lay.model.clone());
                            extra = lay.extra;
                        }

                        if detected_arch == "hy_v4_flash" || file.count > 128 {
                            status = "unsupported".to_string();
                        } else if family.is_some() {
                            status = "likely".to_string();
                        } else if !candidates.is_empty() || direct_fam.is_none() {
                            status = "unsupported".to_string();
                        }
                    } else {
                        status = "unknown".to_string();
                    }
                }
                Err(_) => {
                    status = "unsupported".to_string();
                }
            }
        } else if prefix.starts_with(b"STRATA") {
            status = "likely".to_string();
        } else {
            status = "unsupported".to_string();
        }
    }

    // Match companion vision projector if the repo provides one and it aligns with pins.
    let mut matched_proj: Option<HubProjector> = None;
    if matches!(status.as_str(), "verified" | "likely") && !listing.projectors.is_empty() {
        let mut matches: Vec<HubProjector> = Vec::new();
        let wanted_ext = file.path.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
        let pin_iter: Vec<&HubPinRow> = if let Some(p) = pin {
            vec![p]
        } else if let Some(ref fam) = family {
            pins.iter()
                .filter(|r| {
                    r.family == *fam
                        && model.as_deref().map(|m| r.model == m).unwrap_or(true)
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut seen_hashes = HashSet::new();
        for prow in pin_iter {
            for (phash, pbytes, pname) in &prow.projectors {
                let pext = pname.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
                if pext != wanted_ext {
                    continue;
                }
                if let Some(rp) = listing
                    .projectors
                    .iter()
                    .find(|x| x.hash == *phash && x.bytes == *pbytes)
                {
                    if seen_hashes.insert(rp.hash.clone()) {
                        matches.push(rp.clone());
                    }
                }
            }
        }
        if matches.len() == 1 {
            matched_proj = matches.into_iter().next();
        }
    }

    Ok(ResolvedHubInspection {
        file,
        projector: matched_proj,
        restricted: listing.restricted,
        status,
        family,
        model,
        arch,
        extra,
    })
}

/// `POST /api/native/hub/check`
/// Returns the exact `Check` contract expected by `app/host/src/lib/hub-fit.ts`:
/// `{ status: 'verified'|'likely'|'unknown'|'unsupported'|'companion', family?, model?, projectorBytes?, extra?, arch? }`.
pub async fn inspect_hub(body: &Value, catalog: Option<&Value>) -> Result<Value> {
    let repo_raw = body
        .get("repo")
        .and_then(Value::as_str)
        .context("Missing Hugging Face repository.")?;
    let rev = body.get("revision").and_then(Value::as_str);
    let token = body.get("token").and_then(Value::as_str);
    let primary_path = if let Some(p) = body.get("path").and_then(Value::as_str) {
        p.to_string()
    } else if let Some(arr) = body.get("files").and_then(Value::as_array) {
        arr.first()
            .and_then(|x| {
                x.as_str()
                    .or_else(|| x.get("path").and_then(Value::as_str))
            })
            .context("Choose a GGUF file to inspect.")?
            .to_string()
    } else {
        bail!("Choose a GGUF file to inspect.");
    };

    let inspected =
        resolve_hub_file_inspection(repo_raw, rev, &primary_path, token, catalog, false).await?;

    let mut out = json!({
        "status": inspected.status,
        "extra": inspected.extra,
    });
    if let Some(fam) = inspected.family {
        out["family"] = json!(fam);
    }
    if let Some(mdl) = inspected.model {
        out["model"] = json!(mdl);
    }
    if let Some(arch) = inspected.arch {
        out["arch"] = json!(arch);
    }
    if let Some(proj) = inspected.projector {
        out["projectorBytes"] = json!(proj.bytes);
    }
    Ok(out)
}

// ============================================================================
// Sequential Resumable Hub Transfer Queue (`hub-transfer.mjs`)
// ============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HubTransferFile {
    pub path: String,
    pub name: String,
    pub size: u64,
    #[serde(default)]
    pub downloaded: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default)]
    pub done: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HubTransferRecord {
    pub id: String,
    pub repo: String,
    pub revision: String,
    pub pack_key: String,
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_label: Option<String>,
    #[serde(default)]
    pub restricted: bool,
    pub target_dir: String,
    /// `"queued" | "checking" | "downloading" | "waiting" | "preparing" | "paused" | "done" | "error"`
    pub state: String,
    #[serde(default)]
    pub current_file: String,
    pub total_bytes: u64,
    pub downloaded_bytes: u64,
    #[serde(default)]
    pub speed_bps: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eta_sec: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub started_at: String,
    pub updated_at: String,
    pub files: Vec<HubTransferFile>,
}

pub type HubPrepareCallback =
    Arc<dyn Fn(HubTransferRecord) -> Result<Value> + Send + Sync + 'static>;
pub type HubStateChangeCallback = Arc<dyn Fn() + Send + Sync + 'static>;

struct HubTransferInner {
    active: Option<HubTransferRecord>,
    queue: Vec<HubTransferRecord>,
    tokens: HashMap<String, String>, // in-memory only, NEVER persisted to disk
    cancel: Option<CancelToken>,
    done_notify: Arc<Notify>,
}

pub struct HubTransferManager {
    active_file: PathBuf,
    queue_file: PathBuf,
    models_root: Arc<dyn Fn() -> PathBuf + Send + Sync>,
    hub: EventHub,
    prepare_cb: Mutex<Option<HubPrepareCallback>>,
    on_change_cb: Mutex<Option<HubStateChangeCallback>>,
    inner: Mutex<HubTransferInner>,
}

impl HubTransferManager {
    pub fn new(
        data_dir: &Path,
        models_root: Arc<dyn Fn() -> PathBuf + Send + Sync>,
        hub: EventHub,
    ) -> Arc<Self> {
        let active_file = data_dir.join("hub-transfer.json");
        let queue_file = data_dir.join("hub-transfer-queue.json");

        let mut active: Option<HubTransferRecord> = if active_file.is_file() {
            let v = read_json_or(&active_file, Value::Null);
            serde_json::from_value(v).ok()
        } else {
            None
        };
        if let Some(ref mut act) = active {
            if matches!(
                act.state.as_str(),
                "checking" | "downloading" | "waiting" | "preparing"
            ) {
                act.state = "paused".to_string();
                act.speed_bps = 0;
                act.eta_sec = None;
            }
        }
        let queue: Vec<HubTransferRecord> = if queue_file.is_file() {
            let v = read_json_or(&queue_file, json!([]));
            serde_json::from_value(v).unwrap_or_default()
        } else {
            Vec::new()
        };

        let mgr = Arc::new(Self {
            active_file,
            queue_file,
            models_root,
            hub,
            prepare_cb: Mutex::new(None),
            on_change_cb: Mutex::new(None),
            inner: Mutex::new(HubTransferInner {
                active,
                queue,
                tokens: HashMap::new(),
                cancel: None,
                done_notify: Arc::new(Notify::new()),
            }),
        });
        mgr.persist_locked(&mgr.inner.lock());
        mgr
    }

    pub fn set_prepare_callback(&self, cb: HubPrepareCallback) {
        *self.prepare_cb.lock() = Some(cb);
    }

    pub fn set_on_change_callback(&self, cb: HubStateChangeCallback) {
        *self.on_change_cb.lock() = Some(cb);
    }

    fn persist_locked(&self, inner: &HubTransferInner) {
        self.persist_locked_sync(inner, true);
    }

    fn persist_locked_sync(&self, inner: &HubTransferInner, sync: bool) {
        if let Some(ref act) = inner.active {
            if let Ok(val) = serde_json::to_value(act) {
                let _ = write_json_atomic_sync(&self.active_file, &val, true, sync);
            }
        } else {
            let _ = fs::remove_file(&self.active_file);
        }

        if inner.queue.is_empty() {
            let _ = fs::remove_file(&self.queue_file);
        } else if let Ok(val) = serde_json::to_value(&inner.queue) {
            let _ = write_json_atomic_sync(&self.queue_file, &val, true, sync);
        }
    }

    /// Format the flat `NativeState['hubTransfer']` view expected by `ModelManager.tsx` & `native.ts`.
    fn public_state_locked(inner: &HubTransferInner) -> Option<Value> {
        let act = inner.active.as_ref()?;
        let phase = match act.state.as_str() {
            "checking" => "checking",
            "downloading" => "downloading",
            "waiting" | "preparing" => "waiting",
            "paused" | "error" => "paused",
            _ => "downloading",
        };
        let cur_file = if !act.current_file.is_empty() {
            act.current_file.clone()
        } else {
            act.files
                .iter()
                .find(|f| !f.done)
                .or_else(|| act.files.first())
                .map(|f| f.name.clone())
                .unwrap_or_default()
        };
        let queue: Vec<Value> = inner
            .queue
            .iter()
            .map(|q| {
                json!({
                    "id": q.id,
                    "repo": q.repo,
                    "path": q.pack_key,
                    "revision": q.revision,
                    "restricted": q.restricted,
                })
            })
            .collect();
        let mut obj = json!({
            "id": act.id,
            "phase": phase,
            "repo": act.repo,
            "path": act.pack_key,
            "bytes": act.downloaded_bytes,
            "total": act.total_bytes,
            "file": cur_file,
            "restricted": act.restricted,
            "queue": queue,
        });
        if let Some(ref err) = act.error {
            if !err.is_empty() {
                obj["error"] = json!(err);
            }
        }
        Some(obj)
    }

    pub fn state(&self) -> Option<Value> {
        let guard = self.inner.lock();
        Self::public_state_locked(&guard)
    }

    pub fn state_or_empty(&self) -> Value {
        self.state().unwrap_or(Value::Null)
    }

    fn notify_ui(&self) {
        let st = self.state_or_empty();
        self.hub.send("download", st);
        if let Some(cb) = self.on_change_cb.lock().clone() {
            cb();
        }
    }

    pub async fn start(self: &Arc<Self>, args: &Value, catalog: Option<&Value>) -> Result<Value> {
        let repo_raw = args
            .get("repo")
            .and_then(Value::as_str)
            .context("Choose a Hugging Face repository.")?;
        let repo = validate_repo_id(repo_raw)?;
        let requested_rev = args
            .get("revision")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let token = args
            .get("token")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);

        let mut files: Vec<HubTransferFile> = Vec::new();
        let mut resolved_rev = requested_rev.unwrap_or("main").to_string();
        let mut restricted = token.is_some();
        let mut family = args
            .get("family")
            .and_then(Value::as_str)
            .map(String::from);
        let mut model = args.get("model").and_then(Value::as_str).map(String::from);
        let mut pack_key = args
            .get("path")
            .or_else(|| args.get("packKey"))
            .and_then(Value::as_str)
            .map(String::from);

        if let Some(arr) = args.get("files").and_then(Value::as_array) {
            for item in arr {
                let p = item
                    .as_str()
                    .map(String::from)
                    .or_else(|| {
                        item.get("path")
                            .or_else(|| item.get("rfilename"))
                            .and_then(Value::as_str)
                            .map(String::from)
                    })
                    .context("Missing file path in transfer request.")?;
                let clean = validate_hub_rel_path(&p)?;
                let fname = clean.rsplit('/').next().unwrap_or(&clean).to_string();
                let size = item.get("size").and_then(Value::as_u64).unwrap_or(0);
                let sha256 = item
                    .get("sha256")
                    .or_else(|| item.get("hash"))
                    .and_then(Value::as_str)
                    .filter(|s| is_hex64(s))
                    .map(|s| s.to_ascii_lowercase());
                files.push(HubTransferFile {
                    path: clean,
                    name: fname,
                    size,
                    downloaded: 0,
                    sha256,
                    done: false,
                });
            }
        } else {
            // Normal ModelManager.tsx flow: `{ repo, revision, path, token }` -> resolve ALL shards,
            // exact sizes, LFS SHA-256 digests, family/model metadata, and any companion projector!
            let target_path = if let Some(ref p) = pack_key {
                validate_hub_rel_path(p)?
            } else {
                let listing = fetch_hub_listing_inner(&repo, requested_rev, token.as_deref()).await?;
                resolved_rev = listing.revision.clone();
                restricted = restricted || listing.restricted;
                if listing.files.len() == 1 {
                    listing.files[0].path.clone()
                } else {
                    bail!("Select a model file to download.");
                }
            };

            let inspected = resolve_hub_file_inspection(
                &repo,
                Some(&resolved_rev),
                &target_path,
                token.as_deref(),
                catalog,
                false,
            )
            .await?;

            if matches!(inspected.status.as_str(), "unsupported" | "companion") {
                bail!("{INCOMPATIBLE_ERROR}");
            }
            if let Some(cached) = get_cached_listing(&repo, token.as_deref()) {
                if resolved_rev == "main" || !is_hex40(&resolved_rev) {
                    resolved_rev = cached.revision;
                }
            }
            restricted = restricted || inspected.restricted;
            if family.is_none() {
                family = inspected.family;
            }
            if model.is_none() {
                model = inspected.model;
            }
            pack_key = Some(inspected.file.path.clone());

            for part in &inspected.file.parts {
                let fname = part.path.rsplit('/').next().unwrap_or(&part.path).to_string();
                files.push(HubTransferFile {
                    path: part.path.clone(),
                    name: fname,
                    size: part.bytes,
                    downloaded: 0,
                    sha256: part.hash.clone(),
                    done: false,
                });
            }
            if let Some(proj) = inspected.projector {
                let fname = proj.path.rsplit('/').next().unwrap_or(&proj.path).to_string();
                if !files.iter().any(|f| f.name == fname) {
                    files.push(HubTransferFile {
                        path: proj.path,
                        name: fname,
                        size: proj.bytes,
                        downloaded: 0,
                        sha256: Some(proj.hash),
                        done: false,
                    });
                }
            }
        }

        if files.is_empty() {
            bail!("No GGUF or .strata files selected for download.");
        }

        let pack_key = pack_key.unwrap_or_else(|| files[0].path.clone());
        let mut dir_hasher = Sha256::new();
        dir_hasher.update(format!("{repo}:{resolved_rev}:{pack_key}").as_bytes());
        let folder_tag = format!("hf-{}", &hex::encode(dir_hasher.finalize())[..12]);
        let target_dir = (self.models_root)().join(&folder_tag);
        fs::create_dir_all(&target_dir)?;

        let mut downloaded_total = 0u64;
        for f in &mut files {
            let final_path = target_dir.join(&f.name);
            let part_path = target_dir.join(format!("{}.part", f.name));
            if final_path.is_file() {
                let sz = fs::metadata(&final_path).map(|m| m.len()).unwrap_or(0);
                if f.size == 0 || sz == f.size {
                    f.downloaded = sz;
                    if f.size == 0 {
                        f.size = sz;
                    }
                    f.done = true;
                    downloaded_total += sz;
                    continue;
                }
            }
            if part_path.is_file() {
                let have = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
                f.downloaded = have;
                downloaded_total += have;
            }
        }

        let total_bytes: u64 = files.iter().map(|f| f.size).sum();
        let now = now_iso();
        let id = uid("hub");
        let first_name = files[0].name.clone();
        let label = args
            .get("label")
            .or_else(|| args.get("custom_label"))
            .and_then(Value::as_str)
            .map(String::from)
            .unwrap_or_else(|| {
                let repo_short = repo
                    .rsplit('/')
                    .next()
                    .unwrap_or(&repo)
                    .trim_end_matches("-GGUF")
                    .trim_end_matches("-gguf");
                let stem = first_name
                    .trim_end_matches(".gguf")
                    .trim_end_matches(".GGUF")
                    .trim_end_matches(".strata")
                    .trim_end_matches(".STRATA");
                if stem.is_empty() {
                    repo_short.to_string()
                } else {
                    stem.to_string()
                }
            });

        let mut record = HubTransferRecord {
            id: id.clone(),
            repo: repo.clone(),
            revision: resolved_rev,
            pack_key: pack_key.clone(),
            label,
            family,
            model,
            custom_label: args
                .get("custom_label")
                .and_then(Value::as_str)
                .map(String::from),
            restricted,
            target_dir: target_dir.to_string_lossy().to_string(),
            state: "queued".to_string(),
            current_file: first_name,
            total_bytes,
            downloaded_bytes: downloaded_total,
            speed_bps: 0,
            eta_sec: None,
            error: None,
            started_at: now.clone(),
            updated_at: now,
            files,
        };

        let should_launch;
        {
            let mut guard = self.inner.lock();
            let duplicate_active = guard
                .active
                .as_ref()
                .map(|a| a.repo == repo && a.pack_key == pack_key)
                .unwrap_or(false);
            let duplicate_queued = guard
                .queue
                .iter()
                .any(|q| q.repo == repo && q.pack_key == pack_key);
            if duplicate_active {
                let needs_resume = guard
                    .active
                    .as_ref()
                    .map(|a| matches!(a.state.as_str(), "paused" | "error"))
                    .unwrap_or(false)
                    || guard.cancel.is_none();
                if needs_resume {
                    if let Some(act_id) = guard.active.as_ref().map(|a| a.id.clone()) {
                        if let Some(tok) = token {
                            guard.tokens.insert(act_id, tok);
                        }
                    }
                    if let Some(ref mut act) = guard.active {
                        act.state = "downloading".to_string();
                        act.error = None;
                        act.updated_at = now_iso();
                    }
                    guard.cancel = Some(CancelToken::new());
                    self.persist_locked(&guard);
                    should_launch = true;
                } else {
                    return Ok(Self::public_state_locked(&guard).unwrap_or(Value::Null));
                }
            } else if duplicate_queued {
                return Ok(Self::public_state_locked(&guard).unwrap_or(Value::Null));
            } else {
                if let Some(tok) = token {
                    guard.tokens.insert(id.clone(), tok);
                }
                let active_is_idle = guard
                    .active
                    .as_ref()
                    .map(|a| matches!(a.state.as_str(), "paused" | "error"))
                    .unwrap_or(false);
                if guard.active.is_none() || active_is_idle {
                    if let Some(prev_paused) = guard.active.take() {
                        guard.queue.push(prev_paused);
                    }
                    record.state = "downloading".to_string();
                    let cancel = CancelToken::new();
                    guard.active = Some(record);
                    guard.cancel = Some(cancel);
                    should_launch = true;
                } else {
                    guard.queue.push(record);
                    should_launch = false;
                }
                self.persist_locked(&guard);
            }
        }

        if should_launch {
            self.spawn_worker();
        }
        self.notify_ui();
        Ok(self.state_or_empty())
    }

    pub fn pause(&self) -> Result<Value> {
        let mut guard = self.inner.lock();
        let Some(ref mut act) = guard.active else {
            bail!("No active download to pause.");
        };
        if matches!(act.state.as_str(), "checking" | "downloading" | "waiting") {
            act.state = "paused".to_string();
            act.speed_bps = 0;
            act.eta_sec = None;
            act.updated_at = now_iso();
            if let Some(cancel) = guard.cancel.take() {
                cancel.cancel();
            }
            self.persist_locked(&guard);
        }
        drop(guard);
        self.notify_ui();
        Ok(self.state_or_empty())
    }

    pub fn resume(self: &Arc<Self>, token: Option<&str>) -> Result<Value> {
        let should_launch;
        {
            let mut guard = self.inner.lock();
            let Some(ref act) = guard.active else {
                bail!("No paused download to resume.");
            };
            if !matches!(act.state.as_str(), "paused" | "error") {
                bail!("Download is already running.");
            }
            let act_id = act.id.clone();
            if let Some(tok) = token.map(str::trim).filter(|s| !s.is_empty()) {
                guard.tokens.insert(act_id, tok.to_string());
            }
            if let Some(ref mut act_mut) = guard.active {
                act_mut.state = "downloading".to_string();
                act_mut.error = None;
                act_mut.updated_at = now_iso();
            }
            guard.cancel = Some(CancelToken::new());
            self.persist_locked(&guard);
            should_launch = true;
        }
        if should_launch {
            self.spawn_worker();
        }
        self.notify_ui();
        Ok(self.state_or_empty())
    }

    pub fn discard(self: &Arc<Self>) -> Result<Value> {
        let discarded_dir;
        let should_launch_next;
        {
            let mut guard = self.inner.lock();
            let Some(act) = guard.active.take() else {
                bail!("No active or paused download to discard.");
            };
            guard.tokens.remove(&act.id);
            if let Some(cancel) = guard.cancel.take() {
                cancel.cancel();
            }
            discarded_dir = PathBuf::from(&act.target_dir);
            if !guard.queue.is_empty() {
                let mut next = guard.queue.remove(0);
                next.state = "downloading".to_string();
                next.updated_at = now_iso();
                guard.active = Some(next);
                guard.cancel = Some(CancelToken::new());
                should_launch_next = true;
            } else {
                should_launch_next = false;
            }
            self.persist_locked(&guard);
        }

        if discarded_dir.is_dir() {
            if let Ok(entries) = fs::read_dir(&discarded_dir) {
                for ent in entries.flatten() {
                    let p = ent.path();
                    if p.file_name()
                        .map(|n| n.to_string_lossy().ends_with(".part"))
                        .unwrap_or(false)
                    {
                        let _ = fs::remove_file(&p);
                    }
                }
            }
            let _ = fs::remove_dir(&discarded_dir);
        }

        if should_launch_next {
            self.spawn_worker();
        }
        self.notify_ui();
        Ok(self.state_or_empty())
    }

    pub fn dequeue(&self, id: &str) -> Result<Value> {
        let mut guard = self.inner.lock();
        let before = guard.queue.len();
        guard.queue.retain(|q| q.id != id);
        if guard.queue.len() == before {
            bail!("Queued download not found.");
        }
        guard.tokens.remove(id);
        self.persist_locked(&guard);
        drop(guard);
        self.notify_ui();
        Ok(self.state_or_empty())
    }

    pub async fn close(&self) {
        let notify = {
            let mut guard = self.inner.lock();
            if let Some(ref mut act) = guard.active {
                if matches!(act.state.as_str(), "checking" | "downloading" | "waiting") {
                    act.state = "paused".to_string();
                    act.speed_bps = 0;
                    act.eta_sec = None;
                }
            }
            let had_cancel = guard.cancel.take();
            self.persist_locked(&guard);
            if let Some(c) = had_cancel {
                c.cancel();
                Some(guard.done_notify.clone())
            } else {
                None
            }
        };
        if let Some(n) = notify {
            let _ = tokio::time::timeout(Duration::from_secs(2), n.notified()).await;
        }
    }

    fn spawn_worker(self: &Arc<Self>) {
        let mgr = Arc::clone(self);
        tokio::spawn(async move {
            loop {
                let (record, token, cancel, done_notify) = {
                    let guard = mgr.inner.lock();
                    let Some(ref act) = guard.active else {
                        break;
                    };
                    if act.state != "downloading" {
                        break;
                    }
                    let Some(ref c) = guard.cancel else {
                        break;
                    };
                    let tok = guard.tokens.get(&act.id).cloned();
                    (act.clone(), tok, c.clone(), guard.done_notify.clone())
                };

                let outcome = mgr
                    .run_single_transfer(&record, token.as_deref(), &cancel)
                    .await;
                done_notify.notify_waiters();

                let mut launch_next = false;
                {
                    let mut guard = mgr.inner.lock();
                    let still_same = guard
                        .active
                        .as_ref()
                        .map(|a| a.id == record.id)
                        .unwrap_or(false);
                    if !still_same {
                        break;
                    }
                    match outcome {
                        Ok(_finished_rec) => {
                            guard.tokens.remove(&record.id);
                            guard.cancel = None;
                            if !guard.queue.is_empty() {
                                let mut next = guard.queue.remove(0);
                                next.state = "downloading".to_string();
                                next.updated_at = now_iso();
                                guard.active = Some(next);
                                guard.cancel = Some(CancelToken::new());
                                launch_next = true;
                            } else {
                                guard.active = None;
                            }
                            mgr.persist_locked(&guard);
                            drop(guard);
                            mgr.notify_ui();
                        }
                        Err(err) => {
                            guard.cancel = None;
                            if let Some(ref mut act) = guard.active {
                                if cancel.is_cancelled() || act.state == "paused" {
                                    act.state = "paused".to_string();
                                    act.speed_bps = 0;
                                    act.eta_sec = None;
                                } else {
                                    act.state = "paused".to_string();
                                    act.error = Some(err.to_string());
                                    act.speed_bps = 0;
                                    act.eta_sec = None;
                                }
                                act.updated_at = now_iso();
                            }
                            mgr.persist_locked(&guard);
                            drop(guard);
                            mgr.notify_ui();
                            break;
                        }
                    }
                }
                if !launch_next {
                    break;
                }
            }
        });
    }

    async fn run_single_transfer(
        &self,
        initial: &HubTransferRecord,
        token: Option<&str>,
        cancel: &CancelToken,
    ) -> Result<HubTransferRecord> {
        let make_download_client = || -> Result<reqwest::Client> {
            Ok(reqwest::Client::builder()
                .user_agent(HF_USER_AGENT)
                .connect_timeout(Duration::from_secs(15))
                .read_timeout(Duration::from_secs(30))
                .tcp_keepalive(Some(Duration::from_secs(15)))
                .pool_max_idle_per_host(0)
                .build()?)
        };
        let base = hf_base_url();
        let auth = auth_header(token);
        let target_dir = PathBuf::from(&initial.target_dir);
        fs::create_dir_all(&target_dir)?;

        let mut files = initial.files.clone();
        let mut last_emit = Instant::now();
        let mut emitted_first_chunk = false;
        let started_instant = Instant::now();
        let initial_bytes = initial.downloaded_bytes;

        for idx in 0..files.len() {
            if cancel.is_cancelled() {
                bail!("Download paused.");
            }
            let cur_name = files[idx].name.clone();
            {
                let mut guard = self.inner.lock();
                if let Some(ref mut act) = guard.active {
                    if act.id == initial.id {
                        act.current_file = cur_name.clone();
                    }
                }
            }

            let final_path = target_dir.join(&files[idx].name);
            let part_path = target_dir.join(format!("{}.part", files[idx].name));

            if final_path.is_file() {
                let sz = fs::metadata(&final_path).map(|m| m.len()).unwrap_or(0);
                if files[idx].size == 0 || sz == files[idx].size {
                    files[idx].downloaded = sz;
                    if files[idx].size == 0 {
                        files[idx].size = sz;
                    }
                    files[idx].done = true;
                    continue;
                }
            }

            let mut have = if part_path.is_file() {
                fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0)
            } else {
                0
            };
            if files[idx].size > 0 && have > files[idx].size {
                let _ = fs::remove_file(&part_path);
                have = 0;
            }

            let encoded_path = files[idx]
                .path
                .split('/')
                .map(|s| urlencoding::encode(s).into_owned())
                .collect::<Vec<_>>()
                .join("/");
            let url = format!(
                "{base}/{}/resolve/{}/{encoded_path}",
                initial.repo,
                urlencoding::encode(&initial.revision)
            );

            let mut attempt = 0u32;
            const MAX_ATTEMPTS: u32 = 6;
            loop {
                attempt += 1;
                if cancel.is_cancelled() {
                    bail!("Download paused.");
                }
                // Build a fresh client per attempt so any wedged TLS/CDN socket on Windows is discarded.
                let client = make_download_client()?;
                let mut req = client
                    .get(&url)
                    .header(USER_AGENT, HF_USER_AGENT)
                    .header(ACCEPT_ENCODING, "identity");
                if let Some(ref a) = auth {
                    req = req.header(AUTHORIZATION, a.clone());
                }
                if have > 0 {
                    req = req.header(RANGE, format!("bytes={have}-"));
                }

                // Bound header/redirect wait (20s on first try, 30s on retries) so a stalled first
                // Windows connection to Hugging Face's CDN auto-retries instead of hanging at 0%.
                let head_timeout = Duration::from_secs(if attempt == 1 { 20 } else { 30 });
                let resp_res = tokio::select! {
                    _ = cancel.cancelled() => bail!("Download paused."),
                    r = tokio::time::timeout(head_timeout, req.send()) => r,
                };
                let resp = match resp_res {
                    Ok(Ok(r)) => r,
                    Ok(Err(_e)) if attempt < MAX_ATTEMPTS => {
                        tokio::time::sleep(Duration::from_secs((attempt as u64).min(5))).await;
                        continue;
                    }
                    Err(_elapsed) if attempt < MAX_ATTEMPTS => {
                        tokio::time::sleep(Duration::from_secs((attempt as u64).min(3))).await;
                        continue;
                    }
                    Ok(Err(e)) => {
                        return Err(e).context("Network error starting Hugging Face file stream")
                    }
                    Err(_) => bail!("Timed out waiting for Hugging Face download response."),
                };

                let status = resp.status().as_u16();
                if status == 401 || status == 403 {
                    bail!("{ACCESS_ERROR}");
                }
                if matches!(status, 408 | 429 | 500 | 502 | 503 | 504) && attempt < MAX_ATTEMPTS {
                    tokio::time::sleep(Duration::from_secs(((attempt * 2) as u64).min(10))).await;
                    continue;
                }
                if status == 416 && files[idx].size > 0 && have == files[idx].size {
                    break;
                }
                if !resp.status().is_success() {
                    bail!("Hugging Face download failed with HTTP {status}.");
                }

                let resumed = status == 206 && have > 0;
                if !resumed {
                    have = 0;
                }
                if files[idx].size == 0 {
                    if let Some(cl) = resp.content_length() {
                        files[idx].size = have + cl;
                    }
                }

                let mut out = OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(!resumed)
                    .append(resumed)
                    .open(&part_path)?;

                let mut stream = resp.bytes_stream();
                let mut stream_err: Option<String> = None;
                let mut bytes_this_attempt = 0u64;
                loop {
                    let chunk_timeout = Duration::from_secs(if bytes_this_attempt == 0 { 20 } else { 30 });
                    let next_chunk = tokio::select! {
                        _ = cancel.cancelled() => {
                            let _ = out.flush();
                            bail!("Download paused.");
                        }
                        chunk = tokio::time::timeout(chunk_timeout, stream.next()) => chunk,
                    };
                    let Some(chunk_res) = (match next_chunk {
                        Ok(item) => item,
                        Err(_) => {
                            stream_err = Some("Download stream stalled waiting for data from Hugging Face.".to_string());
                            break;
                        }
                    }) else {
                        break;
                    };
                    let chunk = match chunk_res {
                        Ok(c) => c,
                        Err(e) => {
                            stream_err = Some(e.to_string());
                            break;
                        }
                    };
                    if chunk.is_empty() {
                        continue;
                    }
                    out.write_all(&chunk)?;
                    have += chunk.len() as u64;
                    bytes_this_attempt += chunk.len() as u64;
                    files[idx].downloaded = have;

                    if !emitted_first_chunk || last_emit.elapsed() >= Duration::from_millis(350) {
                        emitted_first_chunk = true;
                        last_emit = Instant::now();
                        let downloaded_bytes: u64 = files.iter().map(|f| f.downloaded).sum();
                        let total_bytes: u64 = files.iter().map(|f| f.size).sum();
                        let elapsed = started_instant.elapsed().as_secs_f64().max(0.05);
                        let delta = downloaded_bytes.saturating_sub(initial_bytes);
                        let speed = (delta as f64 / elapsed) as u64;
                        let eta = if speed > 0 && total_bytes > downloaded_bytes {
                            Some((total_bytes - downloaded_bytes) / speed)
                        } else {
                            None
                        };
                        {
                            let mut guard = self.inner.lock();
                            if let Some(ref mut act) = guard.active {
                                if act.id == initial.id {
                                    act.files = files.clone();
                                    act.current_file = cur_name.clone();
                                    act.downloaded_bytes = downloaded_bytes;
                                    act.total_bytes = total_bytes;
                                    act.speed_bps = speed;
                                    act.eta_sec = eta;
                                    act.updated_at = now_iso();
                                    self.persist_locked_sync(&guard, false);
                                }
                            }
                        }
                        self.notify_ui();
                    }
                }
                out.flush()?;
                if let Some(e) = stream_err {
                    // If we made progress before stalling, reset attempt budget so large multi-GB
                    // downloads survive intermittent ISP/CDN drops without aborting early.
                    if bytes_this_attempt > 0 && attempt >= 2 {
                        attempt = 1;
                    }
                    if attempt < MAX_ATTEMPTS {
                        tokio::time::sleep(Duration::from_secs((attempt as u64).min(5))).await;
                        continue;
                    }
                    bail!("Stream interrupted while downloading GGUF: {e}");
                }
                out.sync_all()?;
                break;
            }

            if let Some(ref expected_sha) = files[idx].sha256 {
                let verify_path = part_path.clone();
                let want = expected_sha.to_ascii_lowercase();
                let got = tokio::task::spawn_blocking(move || -> Result<String> {
                    let mut f = fs::File::open(&verify_path)?;
                    let mut hasher = Sha256::new();
                    std::io::copy(&mut f, &mut hasher)?;
                    Ok(hex::encode(hasher.finalize()))
                })
                .await??;
                if got != want {
                    let _ = fs::remove_file(&part_path);
                    bail!(
                        "SHA-256 checksum mismatch for {} (expected {}, got {}).",
                        files[idx].name,
                        &want[..12],
                        &got[..12]
                    );
                }
            }

            rename_replace(&part_path, &final_path)?;
            files[idx].downloaded = fs::metadata(&final_path).map(|m| m.len()).unwrap_or(have);
            if files[idx].size == 0 {
                files[idx].size = files[idx].downloaded;
            }
            files[idx].done = true;
        }

        let final_total: u64 = files.iter().map(|f| f.downloaded).sum();
        let mut completed = initial.clone();
        completed.files = files;
        completed.downloaded_bytes = final_total;
        completed.total_bytes = final_total;
        completed.speed_bps = 0;
        completed.eta_sec = Some(0);
        completed.state = "preparing".to_string();
        completed.updated_at = now_iso();

        {
            let mut guard = self.inner.lock();
            if let Some(ref mut act) = guard.active {
                if act.id == initial.id {
                    *act = completed.clone();
                    self.persist_locked(&guard);
                }
            }
        }
        self.notify_ui();

        let cb_opt = self.prepare_cb.lock().clone();
        if let Some(cb) = cb_opt {
            let rec_for_cb = completed.clone();
            let _ = tokio::task::spawn_blocking(move || cb(rec_for_cb)).await??;
        }

        completed.state = "done".to_string();
        completed.updated_at = now_iso();
        Ok(completed)
    }
}

// ============================================================================
// Hub Receipts (`hubReceipts`)
// ============================================================================

#[derive(Debug)]
pub struct HubReceipts {
    file: PathBuf,
    records: Mutex<HashMap<String, Value>>,
}

impl HubReceipts {
    pub fn new(data_dir: &Path) -> Self {
        let file = data_dir.join("hub-receipts.json");
        let map: HashMap<String, Value> = if file.is_file() {
            let v = read_json_or(&file, json!({}));
            serde_json::from_value(v).unwrap_or_default()
        } else {
            HashMap::new()
        };
        Self {
            file,
            records: Mutex::new(map),
        }
    }

    pub fn remember(&self, model_id: &str, transfer: &HubTransferRecord) {
        let mut guard = self.records.lock();
        guard.insert(
            model_id.to_string(),
            json!({
                "repo": transfer.repo,
                "revision": transfer.revision,
                "targetDir": transfer.target_dir,
                "files": transfer.files.iter().map(|f| f.name.clone()).collect::<Vec<_>>(),
                "savedAt": now_iso(),
            }),
        );
        if let Ok(v) = serde_json::to_value(&*guard) {
            let _ = write_json_atomic(&self.file, &v, true);
        }
    }

    pub fn remove(&self, model_id: &str) {
        let mut guard = self.records.lock();
        if guard.remove(model_id).is_some() {
            if let Ok(v) = serde_json::to_value(&*guard) {
                let _ = write_json_atomic(&self.file, &v, true);
            }
        }
    }

    pub fn managed_ids(&self) -> HashSet<String> {
        self.records.lock().keys().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_repo_files_handles_split_gguf_strata_mtp_and_projectors() {
        let sha_a = "a".repeat(64);
        let sha_b = "b".repeat(64);
        let sha_p = "c".repeat(64);
        let sha_s = "d".repeat(64);
        let entries = vec![
            (
                "Model-MTP-Q4_K_M-00001-of-00002.gguf".to_string(),
                1000,
                Some(sha_a.clone()),
            ),
            (
                "Model-MTP-Q4_K_M-00002-of-00002.gguf".to_string(),
                2000,
                Some(sha_b.clone()),
            ),
            ("mmproj-BF16.gguf".to_string(), 500, Some(sha_p.clone())),
            ("mtp-draft.gguf".to_string(), 400, Some(sha_p.clone())),
            ("Qwen4-Balanced.strata".to_string(), 5000, Some(sha_s.clone())),
        ];
        let (files, projectors) = group_repo_files(&entries);
        assert_eq!(projectors.len(), 1);
        assert_eq!(projectors[0].path, "mmproj-BF16.gguf");

        assert_eq!(files.len(), 2);
        assert_eq!(files[0].name, "Model-MTP-Q4_K_M.gguf");
        assert_eq!(files[0].path, "Model-MTP-Q4_K_M-00001-of-00002.gguf");
        assert_eq!(files[0].count, 2);
        assert_eq!(files[0].bytes, 3000);
        assert_eq!(files[0].parts.len(), 2);

        assert_eq!(files[1].name, "Qwen4-Balanced.strata");
        assert_eq!(files[1].count, 1);
        assert_eq!(files[1].bytes, 5000);
    }

    #[test]
    fn extract_repo_id_from_url_and_plain_id() {
        assert_eq!(
            extract_repo_from_query("https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main"),
            Some("unsloth/Qwen3.6-35B-A3B-GGUF".to_string())
        );
        assert_eq!(
            extract_repo_from_query("unsloth/Qwen3.6-35B-A3B-GGUF"),
            Some("unsloth/Qwen3.6-35B-A3B-GGUF".to_string())
        );
        assert_eq!(extract_repo_from_query("qwen 35b"), None);
    }

    #[test]
    fn gguf_header_slice_detects_nemochonk_geometry() {
        // Build a minimal GGUF v3 header with general.architecture=qwen4exp, block_count=42, nextn=2, embd=4096.
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&0u64.to_le_bytes()); // n_tensors
        buf.extend_from_slice(&4u64.to_le_bytes()); // n_kv

        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "qwen4exp");

        push_str(&mut buf, "qwen4exp.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&42u32.to_le_bytes());

        push_str(&mut buf, "qwen4exp.nextn_predict_layers");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());

        push_str(&mut buf, "qwen4exp.embedding_length");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&4096u32.to_le_bytes());

        let (_, _, meta) = parse_gguf_header_slice(&buf).expect("parse_gguf_header_slice");
        assert_eq!(hub_arch_candidates("qwen4exp", &meta), vec!["nemochonk"]);
    }
}
