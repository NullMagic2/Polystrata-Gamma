//! HuggingFace Hub search, split-GGUF file grouping, Range-header GGUF architecture inspection
//! (`hugging-face.mjs`), and sequential resumable HTTP Range download queue (`hub-transfer.mjs`).

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use parking_lot::Mutex;
use regex::Regex;
use reqwest::header::{AUTHORIZATION, CONTENT_RANGE, RANGE, USER_AGENT};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use strata_core::agent_api::CancelToken;
use strata_core::gguf::poly_arch_spec;
use tokio::sync::Notify;

use crate::hub::EventHub;
use crate::util::{now_iso, read_json_or, round_f64, uid, write_json_atomic};

const HUB_PINS_JSON: &str = include_str!("../data/hub-pins.json");
const HF_USER_AGENT: &str = "PolyStrata-Host/0.2.28";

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
        || trimmed.chars().any(|c| c.is_control() || c.is_whitespace() || c == '\\')
    {
        bail!("Enter a valid Hugging Face repository (owner/model).");
    }
    let parts: Vec<&str> = trimmed.split('/').collect();
    if parts.len() != 2 || parts[0].is_empty() || parts[1].is_empty() {
        bail!("Enter a valid Hugging Face repository (owner/model).");
    }
    for part in &parts {
        if !part
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        {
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

fn load_hub_pins() -> Value {
    serde_json::from_str(HUB_PINS_JSON).unwrap_or_else(|_| json!({}))
}

fn match_pinned_repo(pins: &Value, repo: &str) -> Option<(String, Value)> {
    let lower = repo.to_ascii_lowercase();
    if let Some(obj) = pins.as_object() {
        for (k, v) in obj {
            if k.to_ascii_lowercase() == lower {
                return Some((k.clone(), v.clone()));
            }
            if let Some(r) = v.get("repo").and_then(|x| x.as_str()) {
                if r.eq_ignore_ascii_case(repo) {
                    return Some((k.clone(), v.clone()));
                }
            }
        }
    } else if let Some(arr) = pins.as_array() {
        for item in arr {
            if let Some(r) = item.get("repo").and_then(|x| x.as_str()) {
                if r.eq_ignore_ascii_case(repo) {
                    let fam = item
                        .get("family")
                        .and_then(|x| x.as_str())
                        .unwrap_or("custom")
                        .to_string();
                    return Some((fam, item.clone()));
                }
            }
        }
    }
    None
}

fn extract_quant_tag(filename: &str) -> Option<String> {
    let stem = filename
        .rsplit('/')
        .next()
        .unwrap_or(filename)
        .trim_end_matches(".gguf")
        .trim_end_matches(".GGUF");
    let shard_re = Regex::new(r"(?i)-\d{5}-of-\d{5}$").unwrap();
    let clean = shard_re.replace(stem, "");
    let quant_re = Regex::new(
        r"(?i)(UD-I?Q[0-9][A-Z0-9_]*|GSQ-[A-Z0-9_-]+|I?Q[1-8]_[A-Z0-9_]+|Q[2-8]_[01KM][A-Z0-9_]*|BF16|F16|FP16|F32|NVFP4|MXFP4)",
    )
    .unwrap();
    quant_re
        .captures(&clean)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_uppercase())
}

fn is_aux_filename(name: &str) -> bool {
    let base = name.rsplit('/').next().unwrap_or(name).to_ascii_lowercase();
    base.starts_with("mmproj")
        || base.contains("-mmproj")
        || base.starts_with("mtp-")
        || base.starts_with("dflash")
        || base.contains("lora")
        || base.contains("adapter")
        || base.contains("imatrix")
}

fn build_hf_client(timeout_secs: u64) -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .user_agent(HF_USER_AGENT)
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

/// `POST /api/native/hub/search`
pub async fn search_hub(query: &str, token: Option<&str>, limit: usize) -> Result<Value> {
    let q = query.trim();
    let lim = limit.clamp(1, 40);
    let pins = load_hub_pins();
    let base = hf_base_url();
    let url = format!(
        "{base}/api/models?search={}&filter=gguf&sort=downloads&direction=-1&limit={lim}",
        urlencoding::encode(q)
    );
    let client = build_hf_client(20)?;
    let mut req = client.get(&url);
    if let Some(auth) = auth_header(token) {
        req = req.header(AUTHORIZATION, auth);
    }
    let resp = req.send().await.context("Failed to reach Hugging Face Hub")?;
    if !resp.status().is_success() {
        bail!("Hugging Face Hub returned HTTP {}", resp.status().as_u16());
    }
    let rows: Vec<Value> = resp.json().await.unwrap_or_default();

    let mut items = Vec::with_capacity(rows.len());
    for row in rows {
        let repo = row
            .get("id")
            .or_else(|| row.get("modelId"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if repo.is_empty() {
            continue;
        }
        let mut split = repo.splitn(2, '/');
        let author = split.next().unwrap_or("").to_string();
        let name = split.next().unwrap_or(&repo).to_string();
        let pinned = match_pinned_repo(&pins, &repo);
        let family = pinned
            .as_ref()
            .and_then(|(k, v)| {
                v.get("family")
                    .and_then(|x| x.as_str())
                    .map(String::from)
                    .or_else(|| Some(k.clone()))
            });
        items.push(json!({
            "repo": repo,
            "id": repo,
            "author": author,
            "name": name,
            "downloads": row.get("downloads").and_then(|v| v.as_u64()).unwrap_or(0),
            "likes": row.get("likes").and_then(|v| v.as_u64()).unwrap_or(0),
            "gated": row.get("gated").map(|v| !v.is_null() && v != &Value::Bool(false)).unwrap_or(false),
            "private": row.get("private").and_then(|v| v.as_bool()).unwrap_or(false),
            "updatedAt": row.get("lastModified").or_else(|| row.get("updatedAt")).cloned().unwrap_or(Value::Null),
            "tags": row.get("tags").cloned().unwrap_or_else(|| json!([])),
            "pinned": pinned.is_some(),
            "family": family,
        }));
    }

    Ok(json!({
        "ok": true,
        "query": q,
        "items": items,
    }))
}

/// `POST /api/native/hub/files`
pub async fn hub_files(repo_raw: &str, revision: Option<&str>, token: Option<&str>) -> Result<Value> {
    let repo = validate_repo_id(repo_raw)?;
    let rev = revision
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.contains('/') && !s.contains(".."))
        .unwrap_or("main");
    let base = hf_base_url();
    let client = build_hf_client(25)?;
    let auth = auth_header(token);

    let meta_url = format!(
        "{base}/api/models/{repo}/revision/{}",
        urlencoding::encode(rev)
    );
    let mut meta_req = client.get(&meta_url);
    if let Some(ref a) = auth {
        meta_req = meta_req.header(AUTHORIZATION, a.clone());
    }
    let mut resp = meta_req.send().await.context("Failed to fetch repository metadata")?;
    if resp.status().as_u16() == 404 && rev == "main" {
        let fallback_url = format!("{base}/api/models/{repo}");
        let mut fb = client.get(&fallback_url);
        if let Some(ref a) = auth {
            fb = fb.header(AUTHORIZATION, a.clone());
        }
        resp = fb.send().await.context("Failed to fetch repository metadata")?;
    }
    if resp.status().as_u16() == 401 || resp.status().as_u16() == 403 {
        bail!("Access denied by Hugging Face (gated or private repository — provide an access token).");
    }
    if !resp.status().is_success() {
        bail!("Repository not found on Hugging Face (HTTP {}).", resp.status().as_u16());
    }
    let meta: Value = resp.json().await.context("Invalid Hugging Face JSON")?;
    let resolved_rev = meta
        .get("sha")
        .and_then(|v| v.as_str())
        .unwrap_or(rev)
        .to_string();

    // Fetch recursive tree for accurate byte sizes and LFS SHA-256 digests when available.
    let tree_url = format!(
        "{base}/api/models/{repo}/tree/{}?recursive=true",
        urlencoding::encode(&resolved_rev)
    );
    let mut tree_req = client.get(&tree_url);
    if let Some(ref a) = auth {
        tree_req = tree_req.header(AUTHORIZATION, a.clone());
    }
    let mut file_entries: Vec<(String, u64, Option<String>)> = Vec::new();
    if let Ok(tree_resp) = tree_req.send().await {
        if tree_resp.status().is_success() {
            if let Ok(tree_rows) = tree_resp.json::<Vec<Value>>().await {
                for item in tree_rows {
                    if item.get("type").and_then(|v| v.as_str()) != Some("file") {
                        continue;
                    }
                    let Some(p) = item.get("path").and_then(|v| v.as_str()) else {
                        continue;
                    };
                    if !p.to_ascii_lowercase().ends_with(".gguf") {
                        continue;
                    }
                    let size = item
                        .get("lfs")
                        .and_then(|l| l.get("size"))
                        .and_then(|v| v.as_u64())
                        .or_else(|| item.get("size").and_then(|v| v.as_u64()))
                        .unwrap_or(0);
                    let sha = item
                        .get("lfs")
                        .and_then(|l| l.get("oid"))
                        .and_then(|v| v.as_str())
                        .filter(|s| s.len() == 64)
                        .map(|s| s.to_ascii_lowercase());
                    file_entries.push((p.to_string(), size, sha));
                }
            }
        }
    }

    if file_entries.is_empty() {
        if let Some(siblings) = meta.get("siblings").and_then(|v| v.as_array()) {
            for sib in siblings {
                let Some(p) = sib.get("rfilename").and_then(|v| v.as_str()) else {
                    continue;
                };
                if !p.to_ascii_lowercase().ends_with(".gguf") {
                    continue;
                }
                let size = sib
                    .get("lfs")
                    .and_then(|l| l.get("size"))
                    .and_then(|v| v.as_u64())
                    .or_else(|| sib.get("size").and_then(|v| v.as_u64()))
                    .unwrap_or(0);
                let sha = sib
                    .get("lfs")
                    .and_then(|l| l.get("sha256").or_else(|| l.get("oid")))
                    .and_then(|v| v.as_str())
                    .filter(|s| s.len() == 64)
                    .map(|s| s.to_ascii_lowercase());
                file_entries.push((p.to_string(), size, sha));
            }
        }
    }

    file_entries.sort_by(|a, b| a.0.cmp(&b.0));

    let shard_re = Regex::new(r"(?i)^(.*)-(\d{5})-of-(\d{5})\.gguf$").unwrap();
    let mut grouped: HashMap<String, (usize, Vec<(usize, String, u64, Option<String>)>)> =
        HashMap::new();
    let mut singles: Vec<(String, u64, Option<String>)> = Vec::new();
    let mut auxiliaries: Vec<Value> = Vec::new();

    for (path, size, sha) in file_entries {
        if is_aux_filename(&path) {
            auxiliaries.push(json!({
                "path": path,
                "name": path.rsplit('/').next().unwrap_or(&path),
                "size": size,
                "sha256": sha,
            }));
            continue;
        }
        if let Some(caps) = shard_re.captures(&path) {
            let prefix = caps[1].to_string();
            let idx: usize = caps[2].parse().unwrap_or(0);
            let total: usize = caps[3].parse().unwrap_or(0);
            let entry = grouped.entry(prefix).or_insert_with(|| (total, Vec::new()));
            entry.1.push((idx, path, size, sha));
        } else {
            singles.push((path, size, sha));
        }
    }

    let mut packs: Vec<Value> = Vec::new();
    for (path, size, sha) in singles {
        let fname = path.rsplit('/').next().unwrap_or(&path).to_string();
        let quant = extract_quant_tag(&fname);
        packs.push(json!({
            "key": path,
            "label": fname,
            "quant": quant,
            "split": false,
            "shardCount": 1,
            "complete": true,
            "totalBytes": size,
            "totalGb": round_f64(size as f64 / 1e9, 2),
            "primaryPath": path,
            "files": [{
                "path": path,
                "name": fname,
                "size": size,
                "sha256": sha,
            }],
        }));
    }

    let mut prefixes: Vec<String> = grouped.keys().cloned().collect();
    prefixes.sort();
    for prefix in prefixes {
        let (declared, mut list) = grouped.remove(&prefix).unwrap();
        list.sort_by_key(|x| x.0);
        let complete = declared > 0
            && list.len() == declared
            && list.iter().enumerate().all(|(i, item)| item.0 == i + 1);
        let total_bytes: u64 = list.iter().map(|x| x.2).sum();
        let primary = list
            .first()
            .map(|x| x.1.clone())
            .unwrap_or_else(|| format!("{prefix}-00001-of-{declared:05}.gguf"));
        let base_label = prefix.rsplit('/').next().unwrap_or(&prefix).to_string();
        let quant = extract_quant_tag(&base_label);
        let files_json: Vec<Value> = list
            .into_iter()
            .map(|(_, p, sz, sha)| {
                let n = p.rsplit('/').next().unwrap_or(&p).to_string();
                json!({
                    "path": p,
                    "name": n,
                    "size": sz,
                    "sha256": sha,
                })
            })
            .collect();
        packs.push(json!({
            "key": format!("{prefix}.gguf"),
            "label": format!("{base_label}.gguf ({declared} shards)"),
            "quant": quant,
            "split": true,
            "shardCount": declared,
            "complete": complete,
            "totalBytes": total_bytes,
            "totalGb": round_f64(total_bytes as f64 / 1e9, 2),
            "primaryPath": primary,
            "files": files_json,
        }));
    }

    Ok(json!({
        "ok": true,
        "repo": repo,
        "revision": resolved_rev,
        "gated": meta.get("gated").map(|v| !v.is_null() && v != &Value::Bool(false)).unwrap_or(false),
        "private": meta.get("private").and_then(|v| v.as_bool()).unwrap_or(false),
        "packs": packs,
        "auxiliaries": auxiliaries,
    }))
}

/// Best-effort in-memory GGUF v2/v3 KV parser for a partial HTTP `Range: bytes=0-65535` probe.
/// Reads all complete KV pairs available in `slice` without failing if truncated inside huge tokenizer arrays.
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

    Ok((version, n_tensors, meta))
}

fn map_arch_support(arch: &str) -> Option<(&'static str, &'static str)> {
    if let Some(spec) = poly_arch_spec(arch) {
        return Some((spec.family, spec.title));
    }
    Some(match arch {
        "qwen3next" | "qwen3_next" => ("qwen", "Qwen3.8-Flash-Next"),
        "nemochonk" => ("nemochonk", "NemoChonk Nano 95B A7B"),
        "hy4flash" | "hy4-flash" => ("hy4-flash", "HY-4 Flash"),
        "ling32" => ("ling-3.2-air", "Ling-3.2-Air"),
        _ => return None,
    })
}

/// `POST /api/native/hub/check`
pub async fn inspect_hub(body: &Value, hardware: &Value) -> Result<Value> {
    let repo_raw = body
        .get("repo")
        .and_then(|v| v.as_str())
        .context("Missing Hugging Face repository.")?;
    let repo = validate_repo_id(repo_raw)?;
    let rev = body
        .get("revision")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("main");
    let token = body.get("token").and_then(|v| v.as_str());

    let primary_path = if let Some(p) = body.get("path").and_then(|v| v.as_str()) {
        validate_hub_rel_path(p)?
    } else if let Some(arr) = body.get("files").and_then(|v| v.as_array()) {
        let first = arr
            .first()
            .and_then(|x| {
                x.as_str()
                    .or_else(|| x.get("path").and_then(|p| p.as_str()))
            })
            .context("Choose a GGUF file to inspect.")?;
        validate_hub_rel_path(first)?
    } else {
        bail!("Choose a GGUF file to inspect.");
    };

    let total_bytes = body
        .get("totalBytes")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);

    let base = hf_base_url();
    let encoded_path = primary_path
        .split('/')
        .map(|s| urlencoding::encode(s).into_owned())
        .collect::<Vec<_>>()
        .join("/");
    let url = format!(
        "{base}/{repo}/resolve/{}/{encoded_path}",
        urlencoding::encode(rev)
    );
    let client = build_hf_client(25)?;
    let mut req = client.get(&url).header(RANGE, "bytes=0-65535");
    if let Some(auth) = auth_header(token) {
        req = req.header(AUTHORIZATION, auth);
    }
    let resp = req.send().await.context("Failed to probe GGUF header")?;
    if resp.status().as_u16() == 401 || resp.status().as_u16() == 403 {
        bail!("Access denied while probing GGUF header (token required).");
    }
    if !resp.status().is_success() {
        bail!("Failed to read GGUF header (HTTP {}).", resp.status().as_u16());
    }

    let content_total = resp
        .headers()
        .get(CONTENT_RANGE)
        .and_then(|h| h.to_str().ok())
        .and_then(|s| s.rsplit('/').next())
        .and_then(|n| n.parse::<u64>().ok())
        .unwrap_or(total_bytes);
    let effective_bytes = if total_bytes > 0 {
        total_bytes
    } else {
        content_total
    };

    let bytes = resp.bytes().await.context("Failed reading GGUF header slice")?;
    let slice = if bytes.len() > 65536 {
        &bytes[..65536]
    } else {
        &bytes[..]
    };
    let (version, n_tensors, meta) = parse_gguf_header_slice(slice)?;

    let arch = meta
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let gtype = meta
        .get("general.type")
        .and_then(|v| v.as_str())
        .unwrap_or("model");

    let (compatible, family, family_title, reason) = if gtype != "model" {
        (
            false,
            None,
            None,
            Some(format!("This GGUF is a {gtype}, not a runnable language model.")),
        )
    } else if arch.is_empty() {
        (
            false,
            None,
            None,
            Some("Could not read general.architecture from GGUF header.".to_string()),
        )
    } else if let Some((fam, title)) = map_arch_support(&arch) {
        (true, Some(fam), Some(title), None)
    } else {
        (
            false,
            None,
            None,
            Some(format!(
                "Architecture '{arch}' is not supported by PolyStrata engines."
            )),
        )
    };

    let ctx_key = format!("{arch}.context_length");
    let block_key = format!("{arch}.block_count");
    let context_length = meta
        .get(&ctx_key)
        .and_then(|v| v.as_u64())
        .unwrap_or(32768);
    let layer_count = meta.get(&block_key).and_then(|v| v.as_u64());
    let model_name = meta
        .get("general.name")
        .and_then(|v| v.as_str())
        .map(String::from)
        .unwrap_or_else(|| {
            primary_path
                .rsplit('/')
                .next()
                .unwrap_or(&primary_path)
                .trim_end_matches(".gguf")
                .to_string()
        });

    let vram_gb = hardware
        .get("accelerator")
        .and_then(|a| a.get("vramGb"))
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let ram_gb = hardware
        .get("memory")
        .and_then(|m| m.get("totalGb"))
        .and_then(|v| v.as_f64())
        .unwrap_or(16.0);
    let model_gb = effective_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let fits_vram = vram_gb > 0.0 && model_gb > 0.0 && (model_gb + 1.5) <= vram_gb;
    let fits_hybrid = model_gb <= (vram_gb + ram_gb * 0.75);
    let recommended_mode = if fits_vram {
        "gpu"
    } else if fits_hybrid {
        "hybrid"
    } else if model_gb <= ram_gb * 1.5 {
        "mmap"
    } else {
        "too_large"
    };

    Ok(json!({
        "ok": true,
        "compatible": compatible,
        "reason": reason,
        "repo": repo,
        "revision": rev,
        "path": primary_path,
        "ggufVersion": version,
        "tensorCount": n_tensors,
        "architecture": if arch.is_empty() { Value::Null } else { json!(arch) },
        "family": family,
        "familyTitle": family_title,
        "name": model_name,
        "quant": extract_quant_tag(&primary_path),
        "contextLength": context_length,
        "layerCount": layer_count,
        "totalBytes": effective_bytes,
        "totalGb": round_f64(effective_bytes as f64 / 1e9, 2),
        "fit": {
            "fitsVram": fits_vram,
            "fitsHybrid": fits_hybrid,
            "recommendedMode": recommended_mode,
            "vramGb": round_f64(vram_gb, 1),
            "ramGb": round_f64(ram_gb, 1),
        },
    }))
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
    pub target_dir: String,
    pub state: String, // "queued" | "downloading" | "preparing" | "paused" | "done" | "error"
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
            if act.state == "downloading" || act.state == "preparing" {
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

    fn persist_locked(&self, inner: &HubTransferInner) {
        if let Some(ref act) = inner.active {
            if let Ok(val) = serde_json::to_value(act) {
                let _ = write_json_atomic(&self.active_file, &val, true);
            }
        } else {
            let _ = fs::remove_file(&self.active_file);
        }

        if inner.queue.is_empty() {
            let _ = fs::remove_file(&self.queue_file);
        } else if let Ok(val) = serde_json::to_value(&inner.queue) {
            let _ = write_json_atomic(&self.queue_file, &val, true);
        }
    }

    pub fn state(&self) -> Option<Value> {
        let guard = self.inner.lock();
        if guard.active.is_none() && guard.queue.is_empty() {
            return None;
        }
        Some(json!({
            "active": guard.active,
            "queue": guard.queue,
        }))
    }

    pub fn state_or_empty(&self) -> Value {
        let guard = self.inner.lock();
        json!({
            "active": guard.active,
            "queue": guard.queue,
        })
    }

    fn emit_progress(&self, payload: Value) {
        self.hub.send("download", payload);
    }

    pub async fn start(self: &Arc<Self>, args: &Value) -> Result<Value> {
        let repo_raw = args
            .get("repo")
            .and_then(|v| v.as_str())
            .context("Choose a Hugging Face repository.")?;
        let repo = validate_repo_id(repo_raw)?;
        let revision = args
            .get("revision")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("main")
            .to_string();
        let token = args
            .get("token")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);

        let mut files: Vec<HubTransferFile> = Vec::new();
        if let Some(arr) = args.get("files").and_then(|v| v.as_array()) {
            for item in arr {
                let p = item
                    .as_str()
                    .map(String::from)
                    .or_else(|| {
                        item.get("path")
                            .or_else(|| item.get("rfilename"))
                            .and_then(|v| v.as_str())
                            .map(String::from)
                    })
                    .context("Missing file path in transfer request.")?;
                let clean = validate_hub_rel_path(&p)?;
                let fname = clean.rsplit('/').next().unwrap_or(&clean).to_string();
                let size = item.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
                let sha256 = item
                    .get("sha256")
                    .and_then(|v| v.as_str())
                    .filter(|s| s.len() == 64)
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
        } else if let Some(single) = args.get("path").and_then(|v| v.as_str()) {
            let clean = validate_hub_rel_path(single)?;
            let fname = clean.rsplit('/').next().unwrap_or(&clean).to_string();
            let size = args.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
            let sha256 = args
                .get("sha256")
                .and_then(|v| v.as_str())
                .filter(|s| s.len() == 64)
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

        if files.is_empty() {
            // Auto-resolve pack from hub_files when only `packKey` or `repo` was passed
            let listing = hub_files(&repo, Some(&revision), token.as_deref()).await?;
            let wanted_key = args.get("packKey").and_then(|v| v.as_str());
            let packs = listing
                .get("packs")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            let chosen = if let Some(wk) = wanted_key {
                packs
                    .into_iter()
                    .find(|p| p.get("key").and_then(|v| v.as_str()) == Some(wk))
            } else if packs.len() == 1 {
                packs.into_iter().next()
            } else {
                None
            }
            .context("Select a GGUF file pack to download.")?;
            if let Some(farr) = chosen.get("files").and_then(|v| v.as_array()) {
                for item in farr {
                    let p = item.get("path").and_then(|v| v.as_str()).unwrap_or("");
                    let clean = validate_hub_rel_path(p)?;
                    let fname = clean.rsplit('/').next().unwrap_or(&clean).to_string();
                    files.push(HubTransferFile {
                        path: clean,
                        name: fname,
                        size: item.get("size").and_then(|v| v.as_u64()).unwrap_or(0),
                        downloaded: 0,
                        sha256: item
                            .get("sha256")
                            .and_then(|v| v.as_str())
                            .map(String::from),
                        done: false,
                    });
                }
            }
        }

        if files.is_empty() {
            bail!("No GGUF files selected for download.");
        }

        let pack_key = args
            .get("packKey")
            .and_then(|v| v.as_str())
            .map(String::from)
            .unwrap_or_else(|| files[0].path.clone());
        let mut dir_hasher = Sha256::new();
        dir_hasher.update(format!("{repo}:{revision}:{pack_key}").as_bytes());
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
        let label = args
            .get("label")
            .or_else(|| args.get("custom_label"))
            .and_then(|v| v.as_str())
            .map(String::from)
            .unwrap_or_else(|| format!("{repo} ({})", files[0].name));

        let mut record = HubTransferRecord {
            id: id.clone(),
            repo: repo.clone(),
            revision,
            pack_key: pack_key.clone(),
            label,
            family: args
                .get("family")
                .and_then(|v| v.as_str())
                .map(String::from),
            model: args.get("model").and_then(|v| v.as_str()).map(String::from),
            custom_label: args
                .get("custom_label")
                .and_then(|v| v.as_str())
                .map(String::from),
            target_dir: target_dir.to_string_lossy().to_string(),
            state: "queued".to_string(),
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
            if duplicate_active || duplicate_queued {
                bail!("This model pack is already in the download queue.");
            }
            if let Some(tok) = token {
                guard.tokens.insert(id.clone(), tok);
            }
            if guard.active.is_none() {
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

        if should_launch {
            self.spawn_worker();
        }
        let st = self.state_or_empty();
        self.emit_progress(st.clone());
        Ok(st)
    }

    pub fn pause(&self) -> Result<Value> {
        let mut guard = self.inner.lock();
        let Some(ref mut act) = guard.active else {
            bail!("No active download to pause.");
        };
        if act.state == "downloading" {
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
        let st = self.state_or_empty();
        self.emit_progress(st.clone());
        Ok(st)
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
        let st = self.state_or_empty();
        self.emit_progress(st.clone());
        Ok(st)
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

        // Remove `.part` files and clean up staging directory if empty.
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
        let st = self.state_or_empty();
        self.emit_progress(st.clone());
        Ok(st)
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
        let st = self.state_or_empty();
        self.emit_progress(st.clone());
        Ok(st)
    }

    pub async fn close(&self) {
        let notify = {
            let mut guard = self.inner.lock();
            if let Some(ref mut act) = guard.active {
                if act.state == "downloading" {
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

                let outcome = mgr.run_single_transfer(&record, token.as_deref(), &cancel).await;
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
                        // Discard already advanced or cleared `active`.
                        break;
                    }
                    match outcome {
                        Ok(finished_rec) => {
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
                            mgr.emit_progress(json!({
                                "completed": finished_rec,
                                "active": mgr.inner.lock().active,
                                "queue": mgr.inner.lock().queue,
                            }));
                        }
                        Err(err) => {
                            guard.cancel = None;
                            if let Some(ref mut act) = guard.active {
                                if cancel.is_cancelled() || act.state == "paused" {
                                    act.state = "paused".to_string();
                                    act.speed_bps = 0;
                                    act.eta_sec = None;
                                } else {
                                    act.state = "error".to_string();
                                    act.error = Some(err.to_string());
                                    act.speed_bps = 0;
                                    act.eta_sec = None;
                                }
                                act.updated_at = now_iso();
                            }
                            mgr.persist_locked(&guard);
                            drop(guard);
                            mgr.emit_progress(mgr.state_or_empty());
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
        let client = reqwest::Client::builder()
            .user_agent(HF_USER_AGENT)
            .connect_timeout(Duration::from_secs(20))
            .build()?;
        let base = hf_base_url();
        let auth = auth_header(token);
        let target_dir = PathBuf::from(&initial.target_dir);
        fs::create_dir_all(&target_dir)?;

        let mut files = initial.files.clone();
        let mut last_emit = Instant::now();
        let started_instant = Instant::now();
        let initial_bytes = initial.downloaded_bytes;

        for idx in 0..files.len() {
            if cancel.is_cancelled() {
                bail!("Download paused.");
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

            let mut req = client.get(&url).header(USER_AGENT, HF_USER_AGENT);
            if let Some(ref a) = auth {
                req = req.header(AUTHORIZATION, a.clone());
            }
            if have > 0 {
                req = req.header(RANGE, format!("bytes={have}-"));
            }

            let resp = tokio::select! {
                _ = cancel.cancelled() => bail!("Download paused."),
                r = req.send() => r.context("Network error starting Hugging Face file stream")?,
            };

            let status = resp.status().as_u16();
            if status == 416 && files[idx].size > 0 && have == files[idx].size {
                // Already fully downloaded in `.part`
            } else if !resp.status().is_success() {
                bail!("Hugging Face download failed with HTTP {status}.");
            } else {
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
                loop {
                    let next_chunk = tokio::select! {
                        _ = cancel.cancelled() => {
                            let _ = out.flush();
                            bail!("Download paused.");
                        }
                        chunk = stream.next() => chunk,
                    };
                    let Some(chunk_res) = next_chunk else {
                        break;
                    };
                    let chunk = chunk_res.context("Stream interrupted while downloading GGUF")?;
                    out.write_all(&chunk)?;
                    have += chunk.len() as u64;
                    files[idx].downloaded = have;

                    if last_emit.elapsed() >= Duration::from_millis(350) {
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
                                    act.downloaded_bytes = downloaded_bytes;
                                    act.total_bytes = total_bytes;
                                    act.speed_bps = speed;
                                    act.eta_sec = eta;
                                    act.updated_at = now_iso();
                                    self.persist_locked(&guard);
                                }
                            }
                        }
                        self.emit_progress(self.state_or_empty());
                    }
                }
                out.flush()?;
                out.sync_all()?;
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

            fs::rename(&part_path, &final_path)?;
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
        self.emit_progress(self.state_or_empty());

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

/// Receipt store tracking Hub-installed custom models (`<data_dir>/hub-receipts.json`).
pub struct HubReceipts {
    file: PathBuf,
    records: Mutex<Map<String, Value>>,
}

impl HubReceipts {
    pub fn new(data_dir: &Path) -> Self {
        let file = data_dir.join("hub-receipts.json");
        let val = read_json_or(&file, json!({}));
        let map = val.as_object().cloned().unwrap_or_default();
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
                "packKey": transfer.pack_key,
                "targetDir": transfer.target_dir,
                "savedAt": now_iso(),
            }),
        );
        let _ = write_json_atomic(&self.file, &Value::Object(guard.clone()), true);
    }

    pub fn remove(&self, model_id: &str) -> Option<Value> {
        let mut guard = self.records.lock();
        let removed = guard.remove(model_id);
        if removed.is_some() {
            let _ = write_json_atomic(&self.file, &Value::Object(guard.clone()), true);
        }
        removed
    }

    pub fn managed_ids(&self) -> HashSet<String> {
        self.records.lock().keys().cloned().collect()
    }
}
