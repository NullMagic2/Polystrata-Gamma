//! Checksum-pinned model resource fetcher, Range-resumable HTTP & `file://` downloader,
//! ROCm runtime archive extractor, DFlash2 `.safetensors` -> `DF2P` packer, Qwen4 MTP runtime
//! converter, and NemoChonk external MTP range fetcher.
//! Exact Rust port of `packaging/linux/gamma_model_resources.py` + `nemo_mtp.py`.

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use flate2::read::GzDecoder;
use reqwest::blocking::Client;
use reqwest::StatusCode;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha1::Sha1;
use sha2::{Digest, Sha256};
use strata_core::dflash2_pack::pack_dflash2;
use strata_core::gguf::read_gguf_header;
use strata_core::paths::FileLock;

use crate::catalog::load_nemochonk_specs;

pub const DEFAULT_MODEL_RESOURCES_JSON: &str =
    include_str!("../../../../packaging/linux/model-resources.json");

pub const RETRYABLE_HTTP: &[u16] = &[408, 429, 500, 502, 503, 504];
pub const FETCH_ATTEMPTS: usize = 6;
pub const FETCH_BACKOFF_S: &[u64] = &[1, 2, 4, 8, 12];

pub const NEMO_MTP_START: u64 = 13_995_133_632;
pub const NEMO_MTP_LENGTH: u64 = 1_878_470_656;
pub const NEMO_MTP_NAME: &str = "mtp-nemochonk-preview-07bc6cda.gguf";
pub const NEMO_MTP_FIRST_64_SHA256: &str =
    "05ba40a211d010bef922d9127323dc6e432e04cb3a23f47e546e82a077c68874";

const NEMO_MTP_TENSORS: &[(&str, &[u64], u32, u64)] = &[
    ("indexer.k_norm.bias", &[128], 30, 0),
    ("indexer.k_norm.weight", &[128], 30, 256),
    ("indexer.q_norm.bias", &[3072], 30, 512),
    ("indexer.q_norm.weight", &[3072], 30, 6656),
    ("indexer.proj.weight", &[3072, 4], 30, 12800),
    ("indexer.attn_k.weight", &[3072, 128], 30, 37376),
    ("indexer.attn_q_b.weight", &[3072, 512], 30, 1020416),
    ("attn_k.weight", &[3072, 256], 30, 4264448),
    ("attn_output.weight", &[4096, 3072], 30, 7410176),
    ("attn_q.weight", &[3072, 4096], 30, 34148864),
    ("attn_v.weight", &[3072, 256], 30, 59412992),
    ("attn_norm.weight", &[3072], 30, 60985856),
    ("ffn_up_exps.weight", &[768, 4096, 512], 39, 60992000),
    ("ffn_down_exps.weight", &[4096, 768, 512], 39, 916630016),
    ("ffn_norm.weight", &[3072], 30, 1772268032),
    ("ffn_gate_inp.weight", &[3072, 512], 30, 1772274176),
    ("ffn_latent_down.weight", &[3072, 768], 30, 1775419904),
    ("ffn_routed_norm.weight", &[768], 30, 1780138496),
    ("ffn_latent_up.weight", &[768, 3072], 30, 1780140032),
    ("exp_probs_b.bias", &[512], 0, 1784858624),
    ("ffn_up_shexp.weight", &[3072, 4096], 30, 1786433536),
    ("ffn_down_shexp.weight", &[4096, 3072], 30, 1813172224),
    ("ffn_pre_exp_norm.weight", &[3072], 30, 1838338048),
    ("nextn.eh_proj.weight", &[6144, 3072], 30, 1840703488),
    ("nextn.shared_head_norm.weight", &[3072], 30, 1878452224),
    ("nextn.enorm.weight", &[3072], 30, 1878458368),
    ("nextn.hnorm.weight", &[3072], 30, 1878464512),
];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResourceFileRow {
    pub name: String,
    pub url: String,
    pub bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_sha1: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ReadyFileSpec {
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ResourceRecipe {
    pub mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    pub files: Vec<ResourceFileRow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ready_files: Option<BTreeMap<String, ReadyFileSpec>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub q4: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub q4_selector: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

pub fn load_manifest(package: &Path) -> Result<BTreeMap<String, Value>> {
    let disk_path = package.join("integrations/model-resources.json");
    let raw = if disk_path.is_file() {
        fs::read_to_string(&disk_path)
            .with_context(|| format!("Failed to read {}", disk_path.display()))?
    } else {
        DEFAULT_MODEL_RESOURCES_JSON.to_string()
    };
    let parsed: BTreeMap<String, Value> =
        serde_json::from_str(&raw).context("Malformed model-resources.json")?;
    Ok(parsed)
}

pub fn file_digest(path: &Path, row: &ResourceFileRow) -> Result<String> {
    let mut file = File::open(path)
        .with_context(|| format!("Failed to open {} for digest", path.display()))?;
    let mut buf = vec![0u8; 1024 * 1024];
    if row.sha256.is_some() {
        let mut hasher = Sha256::new();
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        Ok(hex::encode(hasher.finalize()))
    } else {
        let mut hasher = Sha1::new();
        if row.git_sha1.is_some() {
            hasher.update(format!("blob {}\0", row.bytes).as_bytes());
        }
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        Ok(hex::encode(hasher.finalize()))
    }
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(h), Some(l)) = (
                (bytes[i + 1] as char).to_digit(16),
                (bytes[i + 2] as char).to_digit(16),
            ) {
                out.push(((h << 4) | l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn file_url_to_path(url: &str) -> Option<PathBuf> {
    let rest = url.strip_prefix("file://")?;
    let path_str = if let Some(after_localhost) = rest.strip_prefix("localhost/") {
        format!("/{after_localhost}")
    } else {
        rest.to_string()
    };
    Some(PathBuf::from(percent_decode(&path_str)))
}

fn is_offline_enabled() -> bool {
    matches!(
        env::var("STRATA_OFFLINE")
            .unwrap_or_default()
            .trim()
            .to_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    )
}

fn emit_progress<F: FnMut(&Value)>(cb: &mut F, name: &str, expected: u64, done: u64) {
    let ev = json!({
        "file": name,
        "bytes": expected,
        "done": done,
    });
    cb(&ev);
}

pub fn fetch_resource_file<F: FnMut(&Value)>(
    row: &ResourceFileRow,
    dest: &Path,
    on_progress: &mut F,
) -> Result<()> {
    let expected_bytes = row.bytes;
    let expected_hash = row
        .sha256
        .as_deref()
        .or(row.git_sha1.as_deref())
        .context("Resource row lacks sha256 and git_sha1")?;
    let url_low = row.url.to_lowercase();
    let is_http = url_low.starts_with("http://") || url_low.starts_with("https://");
    let step = 8 * 1024 * 1024u64;

    if dest.is_file() {
        let size = dest.metadata()?.len();
        if size == expected_bytes && file_digest(dest, row)? == expected_hash {
            emit_progress(on_progress, &row.name, expected_bytes, expected_bytes);
            return Ok(());
        }
        if size > expected_bytes || !is_http {
            let _ = fs::remove_file(dest);
        }
    }

    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }

    let initial_done = if dest.is_file() {
        dest.metadata().map(|m| m.len()).unwrap_or(0)
    } else {
        0
    };
    emit_progress(on_progress, &row.name, expected_bytes, initial_done);

    if let Some(src_path) = file_url_to_path(&row.url) {
        let mut src = File::open(&src_path)
            .with_context(|| format!("Failed to open file URL source {}", src_path.display()))?;
        let mut out = File::create(dest)?;
        let mut buf = vec![0u8; 1024 * 1024];
        let mut done = 0u64;
        let mut reported = 0u64;
        loop {
            let n = src.read(&mut buf)?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n])?;
            done += n as u64;
            if done - reported >= step || done >= expected_bytes {
                reported = done;
                emit_progress(
                    on_progress,
                    &row.name,
                    expected_bytes,
                    done.min(expected_bytes),
                );
            }
        }
        out.flush()?;
    } else if is_http {
        let mut last_err: Option<anyhow::Error> = None;
        for attempt in 0..FETCH_ATTEMPTS {
            let mut done = if dest.is_file() {
                dest.metadata().map(|m| m.len()).unwrap_or(0)
            } else {
                0
            };
            if done >= expected_bytes {
                break;
            }
            let timeout = Duration::from_secs(if attempt == 0 { 30 } else { 60 });
            let attempt_res: Result<(bool, anyhow::Error)> = (|| {
                let client = Client::builder()
                    .user_agent("Polystrata-Gamma/1.0")
                    .connect_timeout(timeout)
                    .timeout(Duration::from_secs(3600))
                    .build()?;
                let mut req = client.get(&row.url);
                if done > 0 {
                    req = req.header("Range", format!("bytes={done}-"));
                }
                let mut resp = match req.send() {
                    Ok(r) => r,
                    Err(e) => return Ok((true, e.into())),
                };
                let status = resp.status();
                if !status.is_success() && status != StatusCode::PARTIAL_CONTENT {
                    let retryable = RETRYABLE_HTTP.contains(&status.as_u16());
                    return Ok((retryable, anyhow::anyhow!("HTTP {} for {}", status, row.url)));
                }
                let append = if done > 0 && status == StatusCode::PARTIAL_CONTENT {
                    resp.headers()
                        .get("content-range")
                        .and_then(|v| v.to_str().ok())
                        .map(|cr| cr.starts_with(&format!("bytes {done}-")))
                        .unwrap_or(false)
                } else {
                    false
                };
                let mut out = if append {
                    OpenOptions::new().create(true).append(true).open(dest)?
                } else {
                    done = 0;
                    File::create(dest)?
                };
                let mut reported = done;
                let mut buf = vec![0u8; 1024 * 1024];
                loop {
                    match resp.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            out.write_all(&buf[..n])?;
                            done += n as u64;
                            if done - reported >= step || done >= expected_bytes {
                                reported = done;
                                emit_progress(
                                    on_progress,
                                    &row.name,
                                    expected_bytes,
                                    done.min(expected_bytes),
                                );
                            }
                        }
                        Err(e) => {
                            let _ = out.flush();
                            return Ok((true, e.into()));
                        }
                    }
                }
                out.flush()?;
                if done == expected_bytes {
                    Err(anyhow::anyhow!("__DONE__"))
                } else {
                    Ok((
                        true,
                        anyhow::anyhow!(
                            "Incomplete transfer for {}: got {done} of {expected_bytes} bytes",
                            row.name
                        ),
                    ))
                }
            })();

            match attempt_res {
                Err(sentinel) if sentinel.to_string() == "__DONE__" => {
                    last_err = None;
                    break;
                }
                Err(fatal) => return Err(fatal),
                Ok((retryable, err)) => {
                    last_err = Some(err);
                    if !retryable || attempt + 1 >= FETCH_ATTEMPTS {
                        return Err(last_err.unwrap());
                    }
                    let wait = FETCH_BACKOFF_S[attempt.min(FETCH_BACKOFF_S.len() - 1)];
                    eprintln!(
                        "[gamma_model_resources] retry {}/{} for {} (wait={}s)",
                        attempt + 1,
                        FETCH_ATTEMPTS - 1,
                        row.name,
                        wait
                    );
                    std::thread::sleep(Duration::from_secs(wait));
                }
            }
        }
        if let Some(err) = last_err {
            if !dest.is_file() || dest.metadata().map(|m| m.len()).unwrap_or(0) != expected_bytes {
                return Err(err);
            }
        }
    } else {
        bail!("Unsupported resource URL scheme: {}", row.url);
    }

    if !dest.is_file()
        || dest.metadata()?.len() != expected_bytes
        || file_digest(dest, row)? != expected_hash
    {
        let _ = fs::remove_file(dest);
        bail!("Downloaded resource checksum mismatch: {}", row.name);
    }
    Ok(())
}

/// Build the exact GGUF v3 header for `mtp-nemochonk-preview-07bc6cda.gguf` (32-byte aligned).
pub fn nemo_mtp_header() -> Vec<u8> {
    fn push_str(out: &mut Vec<u8>, s: &str) {
        let raw = s.as_bytes();
        out.extend_from_slice(&(raw.len() as u64).to_le_bytes());
        out.extend_from_slice(raw);
    }
    fn push_u32_kv(out: &mut Vec<u8>, k: &str, v: u32) {
        push_str(out, k);
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    }
    fn push_f32_kv(out: &mut Vec<u8>, k: &str, v: f32) {
        push_str(out, k);
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    }
    fn push_bool_kv(out: &mut Vec<u8>, k: &str, v: bool) {
        push_str(out, k);
        out.extend_from_slice(&7u32.to_le_bytes());
        out.push(u8::from(v));
    }
    fn push_str_kv(out: &mut Vec<u8>, k: &str, v: &str) {
        push_str(out, k);
        out.extend_from_slice(&8u32.to_le_bytes());
        push_str(out, v);
    }
    fn push_i32_arr_kv(out: &mut Vec<u8>, k: &str, arr: &[i32]) {
        push_str(out, k);
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&5u32.to_le_bytes());
        out.extend_from_slice(&(arr.len() as u64).to_le_bytes());
        for &val in arr {
            out.extend_from_slice(&val.to_le_bytes());
        }
    }

    let mut ffn_len = vec![0i32; 41];
    ffn_len[0] = 12288;
    ffn_len[1] = 12288;
    ffn_len[38] = 12288;
    ffn_len[39] = 12288;

    let mut head_kv = vec![0i32; 41];
    for idx in [3usize, 7, 13, 18, 23, 28, 33, 37, 40] {
        head_kv[idx] = 1;
    }

    let mut exp_ffn = vec![4096i32; 41];
    for idx in [0usize, 1, 2, 6, 11, 16, 21, 26, 31, 36, 38, 39] {
        exp_ffn[idx] = 0;
    }

    let n_kv = 26u64; // general.architecture + 25 nemochonk.* keys
    let mut data = Vec::with_capacity(4096);
    data.extend_from_slice(b"GGUF");
    data.extend_from_slice(&3u32.to_le_bytes());
    data.extend_from_slice(&(NEMO_MTP_TENSORS.len() as u64).to_le_bytes());
    data.extend_from_slice(&n_kv.to_le_bytes());

    push_str_kv(&mut data, "general.architecture", "nemochonk");
    push_u32_kv(&mut data, "nemochonk.block_count", 41);
    push_u32_kv(&mut data, "nemochonk.nextn_predict_layers", 1);
    push_u32_kv(&mut data, "nemochonk.vocab_size", 262144);
    push_u32_kv(&mut data, "nemochonk.context_length", 1048576);
    push_u32_kv(&mut data, "nemochonk.embedding_length", 3072);
    push_u32_kv(&mut data, "nemochonk.attention.head_count", 16);
    push_u32_kv(&mut data, "nemochonk.attention.key_length", 256);
    push_u32_kv(&mut data, "nemochonk.attention.value_length", 256);
    push_f32_kv(&mut data, "nemochonk.attention.layer_norm_rms_epsilon", 1e-5);
    push_f32_kv(&mut data, "nemochonk.attention.layer_norm_epsilon", 1e-6);
    push_u32_kv(&mut data, "nemochonk.expert_count", 512);
    push_u32_kv(&mut data, "nemochonk.expert_used_count", 10);
    push_u32_kv(&mut data, "nemochonk.expert_shared_count", 1);
    push_bool_kv(&mut data, "nemochonk.expert_weights_norm", true);
    push_u32_kv(&mut data, "nemochonk.expert_gating_func", 2);
    push_str_kv(&mut data, "nemochonk.router_bias_space", "score");
    push_u32_kv(&mut data, "nemochonk.moe_latent_size", 768);
    push_u32_kv(&mut data, "nemochonk.attention.indexer.head_count", 4);
    push_u32_kv(&mut data, "nemochonk.attention.indexer.key_length", 128);
    push_u32_kv(&mut data, "nemochonk.attention.indexer.top_k", 2048);
    push_u32_kv(&mut data, "nemochonk.ssm.conv_kernel", 4);
    push_u32_kv(&mut data, "nemochonk.ssm.group_count", 24);
    push_u32_kv(&mut data, "nemochonk.ssm.state_size", 128);
    push_u32_kv(&mut data, "nemochonk.ssm.time_step_rank", 24);
    push_u32_kv(&mut data, "nemochonk.ssm.inner_size", 1536);
    push_u32_kv(&mut data, "nemochonk.hyper_connection.count", 3);
    push_i32_arr_kv(&mut data, "nemochonk.feed_forward_length", &ffn_len);
    push_i32_arr_kv(&mut data, "nemochonk.attention.head_count_kv", &head_kv);
    push_i32_arr_kv(&mut data, "nemochonk.expert_feed_forward_length", &exp_ffn);

    // Exact KV count: 1 (`general.architecture`) + 29 (`nemochonk.*` keys) = 30.
    let actual_kv: u64 = 30;
    data[16..24].copy_from_slice(&actual_kv.to_le_bytes());

    for (name, dims, kind, offset) in NEMO_MTP_TENSORS {
        push_str(&mut data, &format!("blk.40.{name}"));
        data.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in *dims {
            data.extend_from_slice(&d.to_le_bytes());
        }
        data.extend_from_slice(&kind.to_le_bytes());
        data.extend_from_slice(&offset.to_le_bytes());
    }
    let pad = (32 - (data.len() % 32)) % 32;
    data.resize(data.len() + pad, 0);
    data
}

pub fn ensure_nemo_mtp<F: FnMut(&Value)>(
    package: &Path,
    root: &Path,
    on_progress: &mut F,
) -> Result<()> {
    let specs = load_nemochonk_specs(Some(package));
    let spec = specs
        .get("nemochonk-maya")
        .context("Missing nemochonk-maya in nemochonk.json")?;
    let mxfp4 = spec
        .builds
        .get("MXFP4")
        .context("Missing MXFP4 build in nemochonk-maya")?;
    if mxfp4.len() < 2 {
        bail!("nemochonk-maya MXFP4 requires 2 shards");
    }
    let (ref shard, total, _) = mxfp4[1];
    if spec.revision != "07bc6cda6a4b8149bf088eb9fd6693f765dfaf98"
        || NEMO_MTP_START + NEMO_MTP_LENGTH != total
    {
        bail!("NemoChonk MTP index does not match the source revision");
    }

    let prefix = nemo_mtp_header();
    let target = root.join(NEMO_MTP_NAME);
    if target.is_file() && target.metadata()?.len() == (prefix.len() as u64) + NEMO_MTP_LENGTH {
        let mut src = File::open(&target)?;
        let mut head = vec![0u8; prefix.len()];
        if src.read_exact(&mut head).is_ok() && head == prefix {
            return Ok(());
        }
    }

    if is_offline_enabled() {
        bail!("NemoChonk MTP requires a one-time 1.88 GB download. Choose Off to work offline.");
    }

    let hf_base = env::var("HF_ENDPOINT")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "https://huggingface.co".to_string());
    let url = format!("{hf_base}/{}/resolve/{}/{}", spec.repo, spec.revision, shard);

    fs::create_dir_all(root)?;
    let tmp = tempfile::Builder::new().prefix(".nemo-mtp-").tempdir_in(root)?;
    let part = tmp.path().join(NEMO_MTP_NAME);

    let client = Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(3600))
        .build()?;
    let range_hdr = format!("bytes={NEMO_MTP_START}-{}", total - 1);
    let expected_cr = format!("bytes {NEMO_MTP_START}-{}/{total}", total - 1);
    let mut resp = client
        .get(&url)
        .header("Range", range_hdr)
        .header("Accept-Encoding", "identity")
        .send()?;

    let cr = resp
        .headers()
        .get("content-range")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if resp.status() != StatusCode::PARTIAL_CONTENT || cr != expected_cr {
        bail!("Unexpected NemoChonk MTP byte range");
    }

    let mut out = File::create(&part)?;
    out.write_all(&prefix)?;

    let mut done = 0u64;
    let mut buf = vec![0u8; 4 << 20];
    while done < NEMO_MTP_LENGTH {
        let want = ((NEMO_MTP_LENGTH - done) as usize).min(buf.len());
        let n = resp.read(&mut buf[..want])?;
        if n == 0 {
            bail!("Incomplete NemoChonk MTP download");
        }
        if done == 0 {
            if n < 64 {
                bail!("Unexpected short first chunk in NemoChonk MTP download");
            }
            let mut h = Sha256::new();
            h.update(&buf[..64]);
            if hex::encode(h.finalize()) != NEMO_MTP_FIRST_64_SHA256 {
                bail!("Unexpected NemoChonk MTP start tensor");
            }
        }
        out.write_all(&buf[..n])?;
        done += n as u64;
        emit_progress(on_progress, NEMO_MTP_NAME, NEMO_MTP_LENGTH, done);
    }
    out.flush()?;
    fs::rename(&part, &target)?;
    Ok(())
}

fn extract_rocm_archive(archive_path: &Path, out_dir: &Path) -> Result<()> {
    let f = File::open(archive_path)?;
    let name_low = archive_path
        .file_name()
        .map(|n| n.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    if name_low.ends_with(".tar.gz") || name_low.ends_with(".tgz") {
        let gz = GzDecoder::new(BufReader::new(f));
        extract_rocm_tar_stream(gz, out_dir)?;
    } else {
        extract_rocm_tar_stream(BufReader::new(f), out_dir)?;
    }
    if !out_dir.join("rocm/lib/libamdhip64.so.7").exists() {
        bail!("The hardware runtime archive has an unexpected layout");
    }
    Ok(())
}

fn extract_rocm_tar_stream<R: Read>(reader: R, out_dir: &Path) -> Result<()> {
    let mut archive = tar::Archive::new(reader);
    for entry in archive.entries()? {
        let mut entry = entry?;
        let raw_path = entry.path()?.into_owned();
        let raw_str = raw_path.to_string_lossy();
        let stripped = raw_str.strip_prefix("./").unwrap_or(&raw_str);
        if !stripped.starts_with("rocm/") {
            continue;
        }
        let rel = Path::new(stripped);
        if rel.is_absolute()
            || rel
                .components()
                .any(|c| matches!(c, Component::ParentDir | Component::RootDir | Component::Prefix(_)))
        {
            bail!("Unsafe path in runtime archive: {stripped}");
        }
        let target = out_dir.join(rel);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        entry.unpack(&target)?;
    }
    Ok(())
}

/// Pure-Rust converter for `qwen4_mtp_rt.py --experts native` (`mode == "mtp"`).
pub fn convert_qwen4_mtp_native(gguf_path: &Path, out_dir: &Path) -> Result<()> {
    let hdr = read_gguf_header(gguf_path, false, true)?;
    let md = &hdr.metadata;
    let arch = md
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if arch != "qwen4exp" {
        bail!("expected general.architecture='qwen4exp', got {arch:?}");
    }
    let get_int = |k: &str| -> Result<usize> {
        Ok(md
            .get(k)
            .and_then(|v| v.as_i64())
            .with_context(|| format!("missing GGUF key {k}"))? as usize)
    };
    let block_count = get_int("qwen4exp.block_count")?;
    let n_mtp = md
        .get("qwen4exp.nextn_predict_layers")
        .and_then(|v| v.as_i64())
        .unwrap_or(0) as usize;
    if n_mtp < 1 {
        bail!("GGUF has no in-file MTP block");
    }
    let trunk = block_count - n_mtp;
    let prefix = format!("blk.{trunk}.");
    let n_embd = get_int("qwen4exp.embedding_length")?;
    let ff = get_int("qwen4exp.expert_feed_forward_length")?;
    let ff_sh = md
        .get("qwen4exp.expert_shared_feed_forward_length")
        .and_then(|v| v.as_i64())
        .map(|v| v as usize)
        .unwrap_or(ff);
    let ne = get_int("qwen4exp.expert_count")?;
    let hc = get_int("qwen4exp.hyper_connection.count")?;
    let lr = get_int("qwen4exp.hyper_connection.low_rank")?;
    let nh = get_int("qwen4exp.attention.head_count")?;
    let nkv = get_int("qwen4exp.attention.head_count_kv")?;
    let hd = get_int("qwen4exp.attention.key_length")?;
    let hc_dim = hc * n_embd;

    let alignment = md
        .get("general.alignment")
        .and_then(|v| v.as_i64())
        .unwrap_or(32) as u64;

    // Locate tensor data start in GGUF file by scanning header end.
    let data_base = gguf_tensor_data_offset(gguf_path, alignment)?;
    let mut file = File::open(gguf_path)?;

    let mut tensor_map = HashMap::new();
    for t in &hdr.tensors {
        tensor_map.insert(t.name.clone(), t.clone());
    }

    let quant_block_size = |ggml_type: u32| -> Result<(usize, usize)> {
        Ok(match ggml_type {
            0 => (1, 4),   // F32
            1 => (1, 2),   // F16
            8 => (32, 34), // Q8_0
            2 => (32, 18), // Q4_0
            20 => (32, 18), // IQ4_NL
            30 => (1, 2),  // BF16
            other => bail!("Unsupported GGML quant type {other} in MTP GGUF"),
        })
    };

    let read_tensor_raw = |file: &mut File, full_name: &str| -> Result<(u32, Vec<u8>)> {
        let info = tensor_map
            .get(full_name)
            .with_context(|| format!("missing required MTP tensor: {full_name}"))?;
        let elems: usize = info.dims.iter().map(|&d| d as usize).product();
        let (blk, bsz) = quant_block_size(info.ggml_type)?;
        let nbytes = (elems / blk) * bsz;
        file.seek(SeekFrom::Start(data_base + info.offset))?;
        let mut buf = vec![0u8; nbytes];
        file.read_exact(&mut buf)?;
        Ok((info.ggml_type, buf))
    };

    let dequant_to_f32 = |ggml_type: u32, raw: &[u8], elems: usize| -> Result<Vec<f32>> {
        let mut out = Vec::with_capacity(elems);
        match ggml_type {
            0 => {
                for c in raw.chunks_exact(4) {
                    out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
            }
            30 => {
                for c in raw.chunks_exact(2) {
                    let bits = (u16::from_le_bytes([c[0], c[1]]) as u32) << 16;
                    out.push(f32::from_bits(bits));
                }
            }
            8 => {
                for blk in raw.chunks_exact(34) {
                    // IEEE f16 scale -> f32
                    let h = u16::from_le_bytes([blk[0], blk[1]]);
                    let d = f16_bits_to_f32(h);
                    for &q in &blk[2..34] {
                        out.push((q as i8 as f32) * d);
                    }
                }
            }
            other => bail!("Unsupported dequant type {other} in MTP converter"),
        }
        if out.len() != elems {
            bail!("Dequantized size mismatch: {} != {}", out.len(), elems);
        }
        Ok(out)
    };

    let f32_to_bf16_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            let bits = v.to_bits();
            let rounding = 0x7FFFu32 + ((bits >> 16) & 1);
            let bf = ((bits.wrapping_add(rounding)) >> 16) as u16;
            out.extend_from_slice(&bf.to_le_bytes());
        }
        out
    };

    let to_q8_0_bytes = |file: &mut File, suffix: &str, rows: usize, cols: usize| -> Result<Vec<u8>> {
        let (ty, raw) = read_tensor_raw(file, &format!("{prefix}{suffix}"))?;
        if ty == 8 {
            let expected = rows * (cols / 32) * 34;
            if raw.len() != expected {
                bail!("{suffix}: Q8_0 raw size {} != {expected}", raw.len());
            }
            return Ok(raw);
        }
        let vals = dequant_to_f32(ty, &raw, rows * cols)?;
        strata_core::dflash2_pack::quant_q8_0(&vals, rows, cols)
    };

    fs::create_dir_all(out_dir)?;
    let mut entries: Vec<(String, &'static str, usize, usize, Vec<u8>)> = Vec::new();

    let mut add_norm = |dst: &str, suffix: &str, size: usize| -> Result<()> {
        let (ty, raw) = read_tensor_raw(&mut file, &format!("{prefix}{suffix}"))?;
        let vals = dequant_to_f32(ty, &raw, size)?;
        let mut b = Vec::with_capacity(size * 4);
        for v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        entries.push((dst.to_string(), "f32", 1, size, b));
        Ok(())
    };

    add_norm("pre_fc_norm_embedding.weight", "nextn.enorm.weight", n_embd)?;
    add_norm("pre_fc_norm_hidden.weight", "nextn.hnorm.weight", hc_dim)?;

    // Split eh_proj [2*N, N] into fc_embedding [N, N] and fc_hidden [N, N]
    {
        let (ty, raw) = read_tensor_raw(&mut file, &format!("{prefix}nextn.eh_proj.weight"))?;
        let (fc_emb, fc_hid) = if ty == 8 {
            let row_bytes = (2 * n_embd / 32) * 34;
            let half_bytes = (n_embd / 32) * 34;
            let mut emb = Vec::with_capacity(n_embd * half_bytes);
            let mut hid = Vec::with_capacity(n_embd * half_bytes);
            for row in raw.chunks_exact(row_bytes) {
                emb.extend_from_slice(&row[..half_bytes]);
                hid.extend_from_slice(&row[half_bytes..]);
            }
            (emb, hid)
        } else {
            let vals = dequant_to_f32(ty, &raw, n_embd * 2 * n_embd)?;
            let mut emb_f = Vec::with_capacity(n_embd * n_embd);
            let mut hid_f = Vec::with_capacity(n_embd * n_embd);
            for row in vals.chunks_exact(2 * n_embd) {
                emb_f.extend_from_slice(&row[..n_embd]);
                hid_f.extend_from_slice(&row[n_embd..]);
            }
            (
                strata_core::dflash2_pack::quant_q8_0(&emb_f, n_embd, n_embd)?,
                strata_core::dflash2_pack::quant_q8_0(&hid_f, n_embd, n_embd)?,
            )
        };
        entries.push(("fc_embedding.weight".to_string(), "q8_0", n_embd, n_embd, fc_emb));
        entries.push(("fc_hidden.weight".to_string(), "q8_0", n_embd, n_embd, fc_hid));
    }

    let add_bf16_pair = |file: &mut File,
                         entries: &mut Vec<(String, &'static str, usize, usize, Vec<u8>)>,
                         dst_prefix: &str,
                         src_prefix: &str|
     -> Result<()> {
        let merged_name = format!("{prefix}{src_prefix}_down_inject.weight");
        let (down, inj) = if tensor_map.contains_key(&merged_name) {
            let (ty, raw) = read_tensor_raw(file, &merged_name)?;
            let arr = dequant_to_f32(ty, &raw, (lr + hc) * hc_dim)?;
            let split_at = lr * hc_dim;
            (arr[..split_at].to_vec(), arr[split_at..].to_vec())
        } else {
            let (ty1, raw1) = read_tensor_raw(file, &format!("{prefix}{src_prefix}_down.weight"))?;
            let (ty2, raw2) =
                read_tensor_raw(file, &format!("{prefix}{src_prefix}_inject.weight"))?;
            (
                dequant_to_f32(ty1, &raw1, lr * hc_dim)?,
                dequant_to_f32(ty2, &raw2, hc * hc_dim)?,
            )
        };
        let (ty_up, raw_up) = read_tensor_raw(file, &format!("{prefix}{src_prefix}_up.weight"))?;
        let up = dequant_to_f32(ty_up, &raw_up, hc_dim * lr)?;
        entries.push((
            format!("{dst_prefix}.input_mix_weight_down.weight"),
            "bf16",
            lr,
            hc_dim,
            f32_to_bf16_bytes(&down),
        ));
        entries.push((
            format!("{dst_prefix}.block_inject_weight.weight"),
            "bf16",
            hc,
            hc_dim,
            f32_to_bf16_bytes(&inj),
        ));
        entries.push((
            format!("{dst_prefix}.input_mix_weight_up.weight"),
            "bf16",
            hc_dim,
            lr,
            f32_to_bf16_bytes(&up),
        ));
        Ok(())
    };

    // Attention hyper-connection + projections
    {
        let (ty, raw) = read_tensor_raw(&mut file, &format!("{prefix}hc_attn_norm.weight"))?;
        let vals = dequant_to_f32(ty, &raw, hc_dim)?;
        let b: Vec<u8> = vals.into_iter().flat_map(|v| v.to_le_bytes()).collect();
        entries.push((
            "attn_hyper_connection.hc_norm.weight".to_string(),
            "f32",
            1,
            hc_dim,
            b,
        ));
    }
    add_bf16_pair(&mut file, &mut entries, "attn_hyper_connection", "hc_attn")?;
    let q_bytes = to_q8_0_bytes(&mut file, "attn_q.weight", nh * 2 * hd, n_embd)?;
    entries.push(("self_attn.q_proj.weight".to_string(), "q8_0", nh * 2 * hd, n_embd, q_bytes));
    let k_bytes = to_q8_0_bytes(&mut file, "attn_k.weight", nkv * hd, n_embd)?;
    entries.push(("self_attn.k_proj.weight".to_string(), "q8_0", nkv * hd, n_embd, k_bytes));
    let v_bytes = to_q8_0_bytes(&mut file, "attn_v.weight", nkv * hd, n_embd)?;
    entries.push(("self_attn.v_proj.weight".to_string(), "q8_0", nkv * hd, n_embd, v_bytes));
    let o_bytes = to_q8_0_bytes(&mut file, "attn_output.weight", n_embd, nh * hd)?;
    entries.push(("self_attn.o_proj.weight".to_string(), "q8_0", n_embd, nh * hd, o_bytes));

    for (dst, src, sz) in [
        ("self_attn.q_norm.weight", "attn_q_norm.weight", hd),
        ("self_attn.k_norm.weight", "attn_k_norm.weight", hd),
        ("mlp_hyper_connection.hc_norm.weight", "hc_ffn_norm.weight", hc_dim),
    ] {
        let (ty, raw) = read_tensor_raw(&mut file, &format!("{prefix}{src}"))?;
        let vals = dequant_to_f32(ty, &raw, sz)?;
        let b: Vec<u8> = vals.into_iter().flat_map(|v| v.to_le_bytes()).collect();
        entries.push((dst.to_string(), "f32", 1, sz, b));
    }
    add_bf16_pair(&mut file, &mut entries, "mlp_hyper_connection", "hc_ffn")?;

    {
        let (ty, raw) = read_tensor_raw(&mut file, &format!("{prefix}ffn_gate_inp.weight"))?;
        let vals = dequant_to_f32(ty, &raw, ne * n_embd)?;
        entries.push((
            "mlp.gate.weight".to_string(),
            "bf16",
            ne,
            n_embd,
            f32_to_bf16_bytes(&vals),
        ));
    }
    {
        let (ty, raw) =
            read_tensor_raw(&mut file, &format!("{prefix}ffn_gate_inp_shexp.weight"))?;
        let vals = dequant_to_f32(ty, &raw, n_embd)?;
        entries.push((
            "mlp.shared_expert_gate.weight".to_string(),
            "bf16",
            1,
            n_embd,
            f32_to_bf16_bytes(&vals),
        ));
    }
    let sg = to_q8_0_bytes(&mut file, "ffn_gate_shexp.weight", ff_sh, n_embd)?;
    entries.push(("mlp.shared_expert.gate_proj.weight".to_string(), "q8_0", ff_sh, n_embd, sg));
    let su = to_q8_0_bytes(&mut file, "ffn_up_shexp.weight", ff_sh, n_embd)?;
    entries.push(("mlp.shared_expert.up_proj.weight".to_string(), "q8_0", ff_sh, n_embd, su));
    let sd = to_q8_0_bytes(&mut file, "ffn_down_shexp.weight", n_embd, ff_sh)?;
    entries.push(("mlp.shared_expert.down_proj.weight".to_string(), "q8_0", n_embd, ff_sh, sd));

    {
        let (ty, raw) =
            read_tensor_raw(&mut file, &format!("{prefix}nextn.hc_head_norm.weight"))?;
        let vals = dequant_to_f32(ty, &raw, hc_dim)?;
        let b: Vec<u8> = vals.into_iter().flat_map(|v| v.to_le_bytes()).collect();
        entries.push((
            "hyper_connection_mixer.hc_norm.weight".to_string(),
            "f32",
            1,
            hc_dim,
            b,
        ));
    }
    {
        let (ty, raw) =
            read_tensor_raw(&mut file, &format!("{prefix}nextn.hc_head_down.weight"))?;
        let vals = dequant_to_f32(ty, &raw, lr * hc_dim)?;
        entries.push((
            "hyper_connection_mixer.input_mix_weight_down.weight".to_string(),
            "bf16",
            lr,
            hc_dim,
            f32_to_bf16_bytes(&vals),
        ));
    }
    {
        let (ty, raw) = read_tensor_raw(&mut file, &format!("{prefix}nextn.hc_head_up.weight"))?;
        let vals = dequant_to_f32(ty, &raw, hc_dim * lr)?;
        entries.push((
            "hyper_connection_mixer.input_mix_weight_up.weight".to_string(),
            "bf16",
            hc_dim,
            lr,
            f32_to_bf16_bytes(&vals),
        ));
    }

    let mut dense_lines = Vec::with_capacity(entries.len());
    let mut off = 0usize;
    {
        let mut df = File::create(out_dir.join("dense.bin"))?;
        for (name, kind, rows, cols, raw) in &entries {
            let pad = (256 - (off % 256)) % 256;
            if pad > 0 {
                df.write_all(&vec![0u8; pad])?;
                off += pad;
            }
            df.write_all(raw)?;
            dense_lines.push(format!("{name} {kind} {rows} {cols} {off} {}", raw.len()));
            off += raw.len();
        }
        df.flush()?;
    }
    fs::write(out_dir.join("dense.txt"), dense_lines.join("\n") + "\n")?;

    let (g_type, g_raw) = read_tensor_raw(&mut file, &format!("{prefix}ffn_gate_exps.weight"))?;
    let (u_type, u_raw) = read_tensor_raw(&mut file, &format!("{prefix}ffn_up_exps.weight"))?;
    let (d_type, d_raw) = read_tensor_raw(&mut file, &format!("{prefix}ffn_down_exps.weight"))?;
    if g_type != u_type {
        bail!("native experts require gate_type == up_type, got {g_type} vs {u_type}");
    }
    let (gu_blk, gu_bsz) = quant_block_size(g_type)?;
    let (d_blk, d_bsz) = quant_block_size(d_type)?;
    let gu_row = (n_embd / gu_blk) * gu_bsz;
    let d_row = (ff / d_blk) * d_bsz;
    let g_exp_bytes = ff * gu_row;
    let d_exp_bytes = n_embd * d_row;
    let blob_bytes = 2 * g_exp_bytes + d_exp_bytes;

    {
        let mut ef = File::create(out_dir.join("experts.bin"))?;
        for e in 0..ne {
            let gs = e * g_exp_bytes;
            let ds = e * d_exp_bytes;
            ef.write_all(&g_raw[gs..gs + g_exp_bytes])?;
            ef.write_all(&u_raw[gs..gs + g_exp_bytes])?;
            ef.write_all(&d_raw[ds..ds + d_exp_bytes])?;
        }
        ef.flush()?;
    }
    fs::write(
        out_dir.join("experts.txt"),
        format!(
            "format native\ngu_type {g_type}\nd_type {d_type}\nn_expert {ne}\nn_embd {n_embd}\nn_ff {ff}\nblob_bytes {blob_bytes}\n"
        ),
    )?;
    Ok(())
}

fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn gguf_tensor_data_offset(path: &Path, alignment: u64) -> Result<u64> {
    let file = File::open(path)?;
    let mut r = BufReader::new(file);
    let mut head = [0u8; 24];
    r.read_exact(&mut head)?;
    let n_tensors = u64::from_le_bytes(head[8..16].try_into().unwrap());
    let n_kv = u64::from_le_bytes(head[16..24].try_into().unwrap());
    for _ in 0..n_kv {
        skip_gguf_str(&mut r)?;
        let mut vt = [0u8; 4];
        r.read_exact(&mut vt)?;
        let vtype = u32::from_le_bytes(vt);
        skip_gguf_val(&mut r, vtype)?;
    }
    for _ in 0..n_tensors {
        skip_gguf_str(&mut r)?;
        let mut nd = [0u8; 4];
        r.read_exact(&mut nd)?;
        let ndims = u32::from_le_bytes(nd) as i64;
        r.seek(SeekFrom::Current(ndims * 8 + 4 + 8))?;
    }
    let pos = r.stream_position()?;
    let align = alignment.max(1);
    let pad = (align - (pos % align)) % align;
    Ok(pos + pad)
}

fn skip_gguf_str<R: Read + Seek>(r: &mut R) -> io::Result<()> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    let len = u64::from_le_bytes(b) as i64;
    r.seek(SeekFrom::Current(len))?;
    Ok(())
}

fn skip_gguf_val<R: Read + Seek>(r: &mut R, vtype: u32) -> Result<()> {
    match vtype {
        0 | 1 | 7 => {
            r.seek(SeekFrom::Current(1))?;
        }
        2 | 3 => {
            r.seek(SeekFrom::Current(2))?;
        }
        4 | 5 | 6 => {
            r.seek(SeekFrom::Current(4))?;
        }
        10 | 11 | 12 => {
            r.seek(SeekFrom::Current(8))?;
        }
        8 => skip_gguf_str(r)?,
        9 => {
            let mut b = [0u8; 12];
            r.read_exact(&mut b)?;
            let elem = u32::from_le_bytes(b[0..4].try_into().unwrap());
            let count = u64::from_le_bytes(b[4..12].try_into().unwrap());
            for _ in 0..count {
                skip_gguf_val(r, elem)?;
            }
        }
        other => bail!("Unknown GGUF type {other}"),
    }
    Ok(())
}

pub fn ensure_resource(package: &Path, root: &Path, kind: &str) -> Result<()> {
    ensure_resource_with_progress(package, root, kind, |ev| {
        println!("{}", serde_json::to_string(ev).unwrap_or_default());
    })
}

/// Exact port of `gamma_model_resources.py::ensure(package, root, kind)` (caller or `run_resources_cli` holds `.prepare.lock`).
pub fn ensure_resource_with_progress<F: FnMut(&Value)>(
    package: &Path,
    root: &Path,
    kind: &str,
    mut on_progress: F,
) -> Result<()> {
    fs::create_dir_all(root)?;
    if kind == "nemoMtp" {
        return ensure_nemo_mtp(package, root, &mut on_progress);
    }

    let manifest = load_manifest(package)?;
    let raw_recipe_val = manifest
        .get(kind)
        .with_context(|| format!("Unknown model resource kind: {kind}"))?
        .clone();
    let recipe: ResourceRecipe = serde_json::from_value(raw_recipe_val.clone())
        .with_context(|| format!("Malformed recipe for {kind}"))?;

    let marker = root.join(format!(".{kind}.json"));
    if !kind.ends_with("Vision") && marker.is_file() {
        if let Ok(stamp_text) = fs::read_to_string(&marker) {
            if let Ok(stamp) = serde_json::from_str::<Value>(&stamp_text) {
                if stamp.get("recipe") == Some(&raw_recipe_val) {
                    if let Some(files_obj) = stamp.get("files").and_then(|v| v.as_object()) {
                        let all_ok = files_obj.iter().all(|(rel, sz_val)| {
                            let Some(expected_sz) = sz_val.as_u64() else {
                                return false;
                            };
                            root.join(rel)
                                .metadata()
                                .map(|m| m.is_file() && m.len() == expected_sz)
                                .unwrap_or(false)
                        });
                        if all_ok {
                            return Ok(());
                        }
                    }
                }
            }
        }
    }

    // Check `ready_files` (or derived copy destinations) by exact size + SHA-256 before checking STRATA_OFFLINE!
    let mut ready_check: BTreeMap<String, (u64, Option<String>)> = BTreeMap::new();
    if recipe.mode == "copy" {
        let pfx = recipe.prefix.as_deref().unwrap_or("");
        for row in &recipe.files {
            let rel = if pfx.is_empty() {
                row.name.clone()
            } else {
                format!("{}/{}", pfx.trim_end_matches('/'), row.name)
            };
            ready_check.insert(rel, (row.bytes, row.sha256.clone()));
        }
    } else if let Some(ref rf) = recipe.ready_files {
        for (rel, spec) in rf {
            ready_check.insert(rel.clone(), (spec.bytes, Some(spec.sha256.clone())));
        }
    }

    if !ready_check.is_empty() {
        let mut valid = true;
        for (rel, (expected_sz, expected_sha_opt)) in &ready_check {
            let fp = root.join(rel);
            let Ok(meta) = fp.metadata() else {
                valid = false;
                break;
            };
            if !meta.is_file() || meta.len() != *expected_sz {
                valid = false;
                break;
            }
            if let Some(ref expected_sha) = expected_sha_opt {
                if sha256_file(&fp).ok().as_deref() != Some(expected_sha.as_str()) {
                    valid = false;
                    break;
                }
            }
        }
        if valid {
            if recipe.mode == "mtp" {
                let src_json = root.join("mtp-20261207/source.json");
                if let Some(p) = src_json.parent() {
                    fs::create_dir_all(p)?;
                }
                fs::write(&src_json, serde_json::to_string(&raw_recipe_val)?)?;
            }
            let files_map: BTreeMap<String, u64> = ready_check
                .into_iter()
                .map(|(k, (sz, _))| (k, sz))
                .collect();
            let stamp = json!({
                "recipe": raw_recipe_val,
                "files": files_map,
            });
            write_marker_atomic(&marker, &serde_json::to_vec(&stamp)?)?;
            return Ok(());
        }
    }

    if is_offline_enabled() {
        bail!("The selected feature needs model resources. Disable offline mode to download them.");
    }

    let _ = fs::remove_file(&marker);
    let raw_dir = root.join(format!(".partial-{kind}"));
    fs::create_dir_all(&raw_dir)?;

    let stage = tempfile::Builder::new()
        .prefix(".prepare-")
        .tempdir_in(root)?;
    let out = stage.path().join("out");
    fs::create_dir_all(&out)?;

    for row in &recipe.files {
        fetch_resource_file(row, &raw_dir.join(&row.name), &mut on_progress)?;
    }

    match recipe.mode.as_str() {
        "gpu" => {
            let archive_name = &recipe
                .files
                .first()
                .context("gpu recipe has no files")?
                .name;
            extract_rocm_archive(&raw_dir.join(archive_name), &out)?;
        }
        "draft" => {
            let output_rel = recipe
                .output
                .as_deref()
                .context("draft recipe missing output")?;
            let out_file = out.join(output_rel);
            if let Some(p) = out_file.parent() {
                fs::create_dir_all(p)?;
            }
            pack_dflash2(
                &raw_dir.join("model.safetensors"),
                &raw_dir.join("config.json"),
                &out_file,
                recipe.q4.unwrap_or(false),
                recipe.q4_selector.unwrap_or(false),
                recipe.source.as_deref(),
            )?;
        }
        "mtp" => {
            let gguf_name = &recipe
                .files
                .first()
                .context("mtp recipe has no files")?
                .name;
            let mtp_out = out.join("mtp-20261207");
            convert_qwen4_mtp_native(&raw_dir.join(gguf_name), &mtp_out)?;
            fs::write(
                mtp_out.join("source.json"),
                serde_json::to_string(&raw_recipe_val)?,
            )?;
        }
        "copy" => {
            let pfx = recipe.prefix.as_deref().unwrap_or("");
            for row in &recipe.files {
                let dest = if pfx.is_empty() {
                    out.join(&row.name)
                } else {
                    out.join(pfx).join(&row.name)
                };
                if let Some(p) = dest.parent() {
                    fs::create_dir_all(p)?;
                }
                if !dest.exists() {
                    fs::rename(raw_dir.join(&row.name), &dest)?;
                }
            }
        }
        other => bail!("Unsupported resource recipe mode: {other}"),
    }

    let mut installed_files: BTreeMap<String, u64> = BTreeMap::new();
    for entry in walkdir::WalkDir::new(&out).sort_by_file_name() {
        let entry = entry?;
        let ft = entry.file_type();
        if ft.is_file() || ft.is_symlink() {
            let rel = entry.path().strip_prefix(&out)?;
            let dest = root.join(rel);
            if let Some(p) = dest.parent() {
                fs::create_dir_all(p)?;
            }
            fs::rename(entry.path(), &dest)?;
            let sz = fs::symlink_metadata(&dest)?.len();
            installed_files.insert(rel.to_string_lossy().to_string(), sz);
        }
    }

    let stamp = json!({
        "recipe": raw_recipe_val,
        "files": installed_files,
    });
    write_marker_atomic(&marker, &serde_json::to_vec(&stamp)?)?;
    let _ = fs::remove_dir_all(&raw_dir);
    Ok(())
}

fn write_marker_atomic(marker: &Path, bytes: &[u8]) -> Result<()> {
    let pending = marker.with_extension("tmp");
    fs::write(&pending, bytes)?;
    fs::rename(&pending, marker)?;
    Ok(())
}

pub fn run_resources_cli(package: &Path, root: &Path, kinds: &[String]) -> Result<()> {
    fs::create_dir_all(root)?;
    let _lock = FileLock::acquire_exclusive(&root.join(".prepare.lock"))?;
    for kind in kinds {
        ensure_resource(package, root, kind)?;
    }
    Ok(())
}

/// Exact port of `gamma_model_resources.py::gpu_environment(config, env)`.
pub fn gpu_environment(cfg: &Value, env: &mut HashMap<String, String>) -> Result<()> {
    if cfg.get("backend").and_then(|v| v.as_str()) != Some("hip") {
        return Ok(());
    }
    let Some(pkg_str) = env.get("POLYSTRATA_PACKAGE_ROOT").cloned() else {
        return Ok(());
    };
    let Some(shared) = env.get("POLYSTRATA_GPU_RUNTIME_DIR").cloned() else {
        return Ok(());
    };
    if pkg_str.is_empty() || shared.is_empty() {
        return Ok(());
    }
    let package = PathBuf::from(pkg_str);
    let shared_path = PathBuf::from(&shared);
    let Some(root) = shared_path.parent().and_then(|p| p.parent()) else {
        return Ok(());
    };
    fs::create_dir_all(root)?;
    {
        let _lock = FileLock::acquire_exclusive(&root.join(".prepare.lock"))?;
        ensure_resource(&package, root, "gpu")?;
    }
    let var_name = if cfg!(windows) { "PATH" } else { "LD_LIBRARY_PATH" };
    let sep = if cfg!(windows) { ';' } else { ':' };
    let existing = if cfg!(windows) {
        let key = env.keys().find(|k| k.eq_ignore_ascii_case("path")).cloned();
        let val = key.as_ref().and_then(|k| env.get(k)).cloned().unwrap_or_default();
        env.retain(|k, _| !k.eq_ignore_ascii_case("path"));
        val
    } else {
        env.get(var_name).cloned().unwrap_or_default()
    };
    let parts: Vec<&str> = existing.split(sep).filter(|s| !s.is_empty()).collect();
    if !parts.contains(&shared.as_str()) {
        let mut next = Vec::with_capacity(parts.len() + 1);
        next.push(shared.as_str());
        next.extend(parts);
        env.insert(var_name.to_string(), next.join(&sep.to_string()));
    } else if cfg!(windows) && !existing.is_empty() {
        env.insert(var_name.to_string(), existing);
    }
    Ok(())
}
