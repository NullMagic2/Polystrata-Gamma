//! Cognitive Memory & Hybrid Workspace Code/Symbol Index (`memory.rs`).
//!
//! Replaces `app/host/server/cognitive-memory.mjs` and `app/host/server/workspace-index.mjs`:
//! - `<data_dir>/cognitive-memory.sqlite`: WAL + FTS5 BM25 + 256-dim L2-normalized Int8 semantic
//!   feature-hashed embeddings, Reciprocal Rank Fusion (RRF), file citation staleness checks,
//!   Turn-1 cache-safe recall (`first-turn`), and post-turn `consolidate`.
//! - `<data_dir>/workspace-index.sqlite`: WAL + FTS5 BM25 + AST-lite symbol definitions + 256-dim
//!   Int8 semantic vectors + gitignore-aware `ignore::WalkBuilder` traversal fused via RRF.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use ignore::WalkBuilder;
use parking_lot::Mutex;
use regex::Regex;
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use uuid::Uuid;

const VECTOR_DIM: usize = 256;
const RRF_K: f64 = 60.0;
const MAX_MEMORIES_PER_SCOPE: usize = 500;
const MAX_WORKSPACE_FILES: usize = 2_500;
const MAX_WORKSPACE_FILE_BYTES: u64 = 512 * 1024;
const CHUNK_LINES: usize = 45;
const CHUNK_OVERLAP: usize = 6;
const SYNC_TTL_MS: u64 = 3_000;

const VALID_SCOPES: &[&str] = &["workspace", "global"];
const VALID_KINDS: &[&str] = &[
    "convention",
    "architecture",
    "decision",
    "bugfix",
    "preference",
    "fact",
];

const SYNONYM_CONCEPTS: &[&[&str]] = &[
    &["error", "err", "exception", "failure", "fault", "code", "prefix"],
    &["convention", "rule", "standard", "style", "naming", "policy", "must", "always"],
    &["cache", "lru", "ttl", "expire", "expiry", "evict", "eviction", "stale"],
    &["test", "spec", "verify", "check", "assert", "fuzz", "invariant", "pytest"],
    &["auth", "token", "key", "secret", "bearer", "permission", "credential"],
    &["memory", "remember", "recall", "persist", "session", "history", "context"],
    &["review", "audit", "inspect", "bug", "defect", "leak", "boundary"],
    &["build", "compile", "bundle", "package", "deploy", "release"],
    &["database", "sqlite", "sql", "query", "index", "schema", "table"],
    &["ui", "sidebar", "modal", "button", "header", "theme", "dark", "light", "css"],
];

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn now_iso_approx() -> String {
    // Deterministic ISO-8601 UTC timestamp computed purely from UNIX_EPOCH
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    unix_secs_to_iso8601(secs)
}

pub fn unix_secs_to_iso8601(secs: i64) -> String {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;

    // Civil-from-days algorithm (Howard Hinnant)
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

pub fn normalize_workspace_key(workspace_path: &str) -> String {
    let trimmed = workspace_path.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let resolved = strata_core::paths::canonicalize_plain(trimmed)
        .unwrap_or_else(|_| PathBuf::from(trimmed))
        .to_string_lossy()
        .replace('\\', "/")
        .trim_end_matches('/')
        .to_string();
    if cfg!(windows) {
        resolved.to_lowercase()
    } else {
        resolved
    }
}

fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.to_lowercase().chars() {
        if ch.is_alphanumeric() || ch == '_' {
            cur.push(ch);
        } else {
            if cur.chars().count() >= 2 {
                out.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.chars().count() >= 2 {
        out.push(cur);
    }
    out
}

fn light_stem(word: &str) -> String {
    if word.chars().count() <= 4 {
        return word.to_string();
    }
    let mut s = word.to_string();
    for suffix in ["ing", "tion", "sion", "ment", "ness", "able", "ible"] {
        if s.len() > suffix.len() + 2 && s.ends_with(suffix) {
            s.truncate(s.len() - suffix.len());
            break;
        }
    }
    if s.len() > 5 && s.ends_with("ies") {
        s.truncate(s.len() - 3);
        s.push('y');
    } else {
        for suffix in ["es", "ed", "s"] {
            if s.len() > suffix.len() + 2 && s.ends_with(suffix) {
                s.truncate(s.len() - suffix.len());
                break;
            }
        }
    }
    s
}

fn concept_of(word: &str) -> Option<usize> {
    for (idx, group) in SYNONYM_CONCEPTS.iter().enumerate() {
        if group.contains(&word) {
            return Some(idx);
        }
    }
    None
}

fn hash_feature(feature: &str, seed: u32) -> u32 {
    let mut h = 0x811c9dc5u32 ^ seed;
    for b in feature.as_bytes() {
        h ^= u32::from(*b);
        h = h.wrapping_mul(0x01000193);
    }
    h
}

/// Deterministic 256-dim L2-normalized Int8 semantic embedding.
pub fn embed_text_int8(text: &str) -> [i8; VECTOR_DIM] {
    let mut accum = [0.0f32; VECTOR_DIM];
    let words = tokenize(text);
    let mut add = |feat: &str, weight: f32| {
        let h1 = hash_feature(feat, 17);
        let h2 = hash_feature(feat, 131);
        let idx = (h1 as usize) % VECTOR_DIM;
        let sign = if (h2 & 1) == 0 { 1.0 } else { -1.0 };
        accum[idx] += sign * weight;
    };

    for (i, w) in words.iter().enumerate() {
        add(&format!("w:{w}"), 2.0);
        let stem = light_stem(w);
        if stem != *w {
            add(&format!("s:{stem}"), 1.4);
        }
        if let Some(cidx) = concept_of(w).or_else(|| concept_of(&stem)) {
            add(&format!("concept:{cidx}"), 1.8);
        }
        if i + 1 < words.len() {
            let next_stem = light_stem(&words[i + 1]);
            add(&format!("bi:{stem}_{next_stem}"), 1.2);
        }
        let chars: Vec<char> = w.chars().collect();
        if chars.len() >= 4 {
            let max_j = (chars.len() - 4).min(20);
            for j in 0..=max_j {
                let gram: String = chars[j..j + 4].iter().collect();
                add(&format!("g:{gram}"), 0.55);
            }
        }
    }

    let norm_sq: f32 = accum.iter().map(|v| v * v).sum();
    let mut out = [0i8; VECTOR_DIM];
    if norm_sq <= 1e-9 {
        return out;
    }
    let inv_norm = 127.0 / norm_sq.sqrt();
    for i in 0..VECTOR_DIM {
        let scaled = (accum[i] * inv_norm).round().clamp(-127.0, 127.0) as i8;
        out[i] = scaled;
    }
    out
}

pub fn cosine_int8(a: &[i8], b: &[i8]) -> f64 {
    if a.len() != VECTOR_DIM || b.len() != VECTOR_DIM {
        return 0.0;
    }
    let mut dot = 0i64;
    let mut na = 0i64;
    let mut nb = 0i64;
    for i in 0..VECTOR_DIM {
        let va = i64::from(a[i]);
        let vb = i64::from(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    if na == 0 || nb == 0 {
        return 0.0;
    }
    (dot as f64) / ((na as f64) * (nb as f64)).sqrt()
}

fn vec_to_bytes(v: &[i8; VECTOR_DIM]) -> Vec<u8> {
    v.iter().map(|&x| x as u8).collect()
}

fn bytes_to_vec(b: &[u8]) -> Option<[i8; VECTOR_DIM]> {
    if b.len() < VECTOR_DIM {
        return None;
    }
    let mut out = [0i8; VECTOR_DIM];
    for i in 0..VECTOR_DIM {
        out[i] = b[i] as i8;
    }
    Some(out)
}

fn to_fts_query(query: &str) -> String {
    let mut seen = HashSet::new();
    let mut terms = Vec::new();
    for t in tokenize(query) {
        let clean: String = t
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if clean.len() >= 2 && seen.insert(clean.clone()) {
            terms.push(format!("\"{clean}\"*"));
            if terms.len() >= 16 {
                break;
            }
        }
    }
    terms.join(" OR ")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FileCitation {
    path: String,
    #[serde(rename = "mtimeMs")]
    mtime_ms: Option<u64>,
    size: Option<u64>,
    hash: Option<String>,
}

fn snapshot_file_citation(file_path: &str, workspace_path: &str) -> Option<FileCitation> {
    let raw = file_path.trim();
    if raw.is_empty() {
        return None;
    }
    let p = Path::new(raw);
    let full = if p.is_absolute() {
        p.to_path_buf()
    } else if !workspace_path.trim().is_empty() {
        Path::new(workspace_path).join(p)
    } else {
        return Some(FileCitation {
            path: raw.to_string(),
            mtime_ms: None,
            size: None,
            hash: None,
        });
    };

    let Ok(meta) = fs::metadata(&full) else {
        return Some(FileCitation {
            path: raw.to_string(),
            mtime_ms: None,
            size: None,
            hash: None,
        });
    };
    if !meta.is_file() {
        return Some(FileCitation {
            path: raw.to_string(),
            mtime_ms: None,
            size: None,
            hash: None,
        });
    }
    let mtime_ms = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64);
    let size = Some(meta.len());
    let hash = if meta.len() <= 262_144 {
        fs::read(&full).ok().map(|bytes| {
            let mut hasher = Sha256::new();
            hasher.update(&bytes);
            hex::encode(&hasher.finalize()[..8])
        })
    } else {
        None
    };
    Some(FileCitation {
        path: raw.to_string(),
        mtime_ms,
        size,
        hash,
    })
}

fn verify_citations(citations: &[FileCitation], workspace_path: &str) -> (bool, Vec<String>) {
    let mut stale_files = Vec::new();
    for cite in citations {
        if cite.path.is_empty() {
            continue;
        }
        let p = Path::new(&cite.path);
        let full = if p.is_absolute() {
            p.to_path_buf()
        } else if !workspace_path.trim().is_empty() {
            Path::new(workspace_path).join(p)
        } else {
            continue;
        };
        if !full.exists() {
            if cite.mtime_ms.is_some() {
                stale_files.push(format!("{} (deleted)", cite.path));
            }
            continue;
        }
        let Ok(meta) = fs::metadata(&full) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        if let Some(ref expected_hash) = cite.hash {
            if meta.len() <= 262_144 {
                if let Ok(bytes) = fs::read(&full) {
                    let mut hasher = Sha256::new();
                    hasher.update(&bytes);
                    let now_hash = hex::encode(&hasher.finalize()[..8]);
                    if &now_hash != expected_hash {
                        stale_files.push(format!("{} (modified)", cite.path));
                    }
                }
            } else if cite.size != Some(meta.len()) {
                stale_files.push(format!("{} (modified)", cite.path));
            }
        } else if let Some(sz) = cite.size {
            if sz != meta.len() {
                stale_files.push(format!("{} (modified)", cite.path));
            }
        }
    }
    (!stale_files.is_empty(), stale_files)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryRecord {
    pub id: String,
    pub scope: String,
    #[serde(rename = "workspacePath")]
    pub workspace_path: Option<String>,
    pub kind: String,
    pub title: String,
    pub content: String,
    pub tags: Vec<String>,
    #[serde(rename = "citedFiles")]
    pub cited_files: Vec<String>,
    pub stale: bool,
    #[serde(rename = "staleFiles")]
    pub stale_files: Vec<String>,
    pub source: String,
    #[serde(rename = "useCount")]
    pub use_count: i64,
    #[serde(rename = "createdAt")]
    pub created_at: String,
    #[serde(rename = "updatedAt")]
    pub updated_at: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,
}

pub fn memory_tool_text(items: &[MemoryRecord], titles_only: bool) -> String {
    let note = "\n\nMore matches omitted. Narrow the search with memory_recall.";
    let mut text = String::new();
    for m in items {
        let stale = if m.stale {
            let joined = m.stale_files.join(", ");
            let clipped: String = joined.chars().take(512).collect();
            format!(", verify: {clipped}")
        } else {
            String::new()
        };
        let entry = if titles_only {
            format!("[{}] ({}, {}{}) {}", m.id, m.kind, m.scope, stale, m.title)
        } else {
            format!(
                "[{}] ({}, {}{}) {}\n  {}",
                m.id, m.kind, m.scope, stale, m.title, m.content
            )
        };
        let next = if text.is_empty() {
            entry
        } else {
            format!("{text}\n\n{entry}")
        };
        if next.len() + note.len() > 6000 {
            return format!("{text}{note}");
        }
        text = next;
    }
    text
}

fn subjects(text: &str) -> HashSet<String> {
    static FILLER: std::sync::OnceLock<HashSet<&'static str>> = std::sync::OnceLock::new();
    let filler = FILLER.get_or_init(|| {
        "about after again also before could from have help into just like line lines make need nice please tell that their them then these this want what when where which with would write your ainda algo com como conte esse essa esta fazer mais para pode quero sobre uma voce escreva linhas"
            .split_whitespace()
            .collect()
    });
    tokenize(text)
        .into_iter()
        .filter(|w| {
            !filler.contains(w.as_str())
                && w.chars().any(char::is_alphabetic)
                && (w.chars().count() >= 3 || concept_of(w).is_some())
        })
        .map(|w| light_stem(&w))
        .collect()
}

fn relevant_memory(memory: &MemoryRecord, message: &str) -> bool {
    static PROJECT_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let project_re = PROJECT_RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:code|coding|debug|file|folder|project|repository|repo|build|compile|bug|api|database|test|tests|function|validation|implementation|commit|git|python|javascript|rust)\b|[\w-]+\.\w{1,7}\b|\w+\(\)")
            .expect("valid project regex")
    });
    let about_project = project_re.is_match(message);
    let standing = memory.kind == "convention" || memory.kind == "preference";
    if standing
        && (about_project
            || (memory.scope == "global"
                && !project_re.is_match(&format!("{} {}", memory.title, memory.content))))
    {
        return true;
    }
    let query = subjects(message);
    let topic = subjects(&format!("{} {}", memory.title, memory.tags.join(" ")));
    if topic.iter().any(|t| query.contains(t)) {
        return true;
    }
    let body = subjects(&memory.content);
    query.iter().filter(|t| body.contains(*t)).count() >= 2
}

// ---------------------------------------------------------------------------
// Workspace Hybrid Code & Symbol Index Helpers
// ---------------------------------------------------------------------------

const INDEXABLE_EXTS: &[&str] = &[
    "js", "mjs", "cjs", "ts", "tsx", "jsx", "py", "pyi", "c", "cc", "cpp", "cxx", "h", "hh",
    "hpp", "cu", "cuh", "metal", "rs", "go", "java", "kt", "swift", "cs", "rb", "php", "lua",
    "sh", "ps1", "sql", "graphql", "proto", "toml", "yaml", "yml", "json", "md", "mdx", "txt",
    "css", "html",
];

const SKIP_DIRS: &[&str] = &[
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "dist",
    "build",
    "out",
    "target",
    ".next",
    ".nuxt",
    ".svelte-kit",
    ".turbo",
    ".cache",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "coverage",
    "vendor",
];

#[derive(Debug, Clone)]
pub struct ExtractedSymbol {
    pub name: String,
    pub kind: &'static str,
    pub line: usize,
}

#[derive(Debug, Clone)]
pub struct SourceChunk {
    pub rel_path: String,
    pub scope: String,
    pub start_line: usize,
    pub end_line: usize,
    pub header: String,
    pub body: String,
}

pub fn extract_symbols_and_scopes(rel_path: &str, lines: &[&str]) -> Vec<ExtractedSymbol> {
    static CLASS_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static FN_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static CONST_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static HEADING_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();

    let class_re = CLASS_RE.get_or_init(|| {
        Regex::new(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:export\s+(?:default\s+)?)?(?:abstract\s+)?(?:class|struct|interface|enum|trait)\s+([A-Za-z_][A-Za-z0-9_]*)")
            .expect("class regex")
    });
    let fn_re = FN_RE.get_or_init(|| {
        Regex::new(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:export\s+(?:default\s+)?)?(?:async\s+)?(?:function\*?|def|fn|func)\s+([A-Za-z_][A-Za-z0-9_]*)")
            .expect("fn regex")
    });
    let const_re = CONST_RE.get_or_init(|| {
        Regex::new(r"^\s*(?:pub\s+const|export\s+(?:const|let|var|type))\s+([A-Za-z_][A-Za-z0-9_]*)")
            .expect("const regex")
    });
    let heading_re = HEADING_RE
        .get_or_init(|| Regex::new(r"^#{1,3}\s+(.+?)\s*$").expect("heading regex"));

    let is_markdown = rel_path.ends_with(".md") || rel_path.ends_with(".mdx");
    let mut symbols = Vec::new();
    for (idx, &line) in lines.iter().enumerate() {
        if line.is_empty() || line.len() > 240 {
            continue;
        }
        if is_markdown {
            if let Some(cap) = heading_re.captures(line) {
                let name: String = cap[1].trim().chars().take(100).collect();
                if !name.is_empty() {
                    symbols.push(ExtractedSymbol {
                        name,
                        kind: "heading",
                        line: idx + 1,
                    });
                }
            }
            continue;
        }
        for (kind, re) in [
            ("class", class_re),
            ("function", fn_re),
            ("const", const_re),
        ] {
            if let Some(cap) = re.captures(line) {
                let name = cap[1].trim().to_string();
                if !name.is_empty()
                    && !matches!(
                        name.as_str(),
                        "if" | "for" | "while" | "switch" | "catch" | "return" | "sizeof"
                    )
                {
                    symbols.push(ExtractedSymbol {
                        name,
                        kind,
                        line: idx + 1,
                    });
                    break;
                }
            }
        }
    }
    symbols
}

pub fn chunk_source_file(rel_path: &str, content: &str) -> (Vec<ExtractedSymbol>, Vec<SourceChunk>) {
    let lines: Vec<&str> = content.lines().collect();
    let symbols = extract_symbols_and_scopes(rel_path, &lines);
    let mut chunks = Vec::new();
    if lines.is_empty() || content.trim().is_empty() {
        return (symbols, chunks);
    }

    let mut start = 0usize;
    while start < lines.len() {
        let mut end = (start + CHUNK_LINES).min(lines.len());
        if end < lines.len() {
            let floor = start + (CHUNK_LINES * 6 / 10);
            for probe in ((floor + 1)..=end).rev() {
                if lines[probe - 1].trim().is_empty() {
                    end = probe;
                    break;
                }
            }
        }
        let start_line = start + 1;
        let end_line = end;
        let mut active_scope = String::new();
        for sym in symbols.iter().rev() {
            if sym.line <= end_line {
                active_scope = format!("{} {}", sym.kind, sym.name);
                break;
            }
        }
        let body_raw = lines[start..end].join("\n");
        let body_trimmed = body_raw.trim();
        if !body_trimmed.is_empty() {
            let scope_part = if active_scope.is_empty() {
                String::new()
            } else {
                format!(" | Scope: {active_scope}")
            };
            let header = format!("File: {rel_path}{scope_part} | Lines: L{start_line}-L{end_line}");
            let clipped_body: String = body_trimmed.chars().take(3200).collect();
            chunks.push(SourceChunk {
                rel_path: rel_path.to_string(),
                scope: active_scope,
                start_line,
                end_line,
                header,
                body: clipped_body,
            });
        }
        if end >= lines.len() {
            break;
        }
        start = (start + 1).max(end.saturating_sub(CHUNK_OVERLAP));
    }
    (symbols, chunks)
}

fn is_blocked_path(abs_path: &Path, blocked_folders: &[String]) -> bool {
    if blocked_folders.is_empty() {
        return false;
    }
    let norm = abs_path
        .to_string_lossy()
        .replace('\\', "/")
        .trim_end_matches('/')
        .to_lowercase();
    for b in blocked_folders {
        let bn = b.replace('\\', "/").trim_end_matches('/').to_lowercase();
        if !bn.is_empty() && (norm == bn || norm.starts_with(&format!("{bn}/"))) {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone, Default)]
pub struct RememberParams<'a> {
    pub title: Option<&'a str>,
    pub content: &'a str,
    pub kind: Option<&'a str>,
    pub scope: Option<&'a str>,
    pub workspace_path: &'a str,
    pub tags: &'a [String],
    pub cited_files: &'a [String],
    pub source: &'a str,
}

/// Thread-safe manager owning `<data_dir>/cognitive-memory.sqlite` and `<data_dir>/workspace-index.sqlite`.
pub struct MemoryManager {
    cognitive_db_path: PathBuf,
    workspace_db_path: PathBuf,
    cognitive_conn: Mutex<Option<Connection>>,
    workspace_conn: Mutex<Option<Connection>>,
    workspace_last_sync: Mutex<HashMap<String, u64>>,
}

impl MemoryManager {
    pub fn new(data_dir: &Path) -> Self {
        let _ = fs::create_dir_all(data_dir);
        Self {
            cognitive_db_path: data_dir.join("cognitive-memory.sqlite"),
            workspace_db_path: data_dir.join("workspace-index.sqlite"),
            cognitive_conn: Mutex::new(None),
            workspace_conn: Mutex::new(None),
            workspace_last_sync: Mutex::new(HashMap::new()),
        }
    }

    pub fn cognitive_db_path(&self) -> &Path {
        &self.cognitive_db_path
    }

    pub fn workspace_db_path(&self) -> &Path {
        &self.workspace_db_path
    }

    fn with_cognitive<T>(&self, f: impl FnOnce(&Connection) -> Result<T>) -> Result<T> {
        let mut guard = self.cognitive_conn.lock();
        if guard.is_none() {
            if let Some(p) = self.cognitive_db_path.parent() {
                fs::create_dir_all(p)?;
            }
            let conn = Connection::open(&self.cognitive_db_path).with_context(|| {
                format!(
                    "Failed to open cognitive memory DB at {}",
                    self.cognitive_db_path.display()
                )
            })?;
            conn.execute_batch(
                "
                PRAGMA journal_mode = WAL;
                PRAGMA synchronous = NORMAL;
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    scope TEXT NOT NULL,
                    workspace_key TEXT NOT NULL,
                    workspace_path TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    source TEXT NOT NULL DEFAULT 'tool',
                    embedding BLOB NOT NULL,
                    use_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_memories_scope_ws ON memories(scope, workspace_key);
                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    id UNINDEXED,
                    title,
                    content,
                    tags,
                    kind
                );
                ",
            )?;
            *guard = Some(conn);
        }
        f(guard.as_ref().expect("cognitive db initialized"))
    }

    fn with_workspace<T>(&self, f: impl FnOnce(&Connection) -> Result<T>) -> Result<T> {
        let mut guard = self.workspace_conn.lock();
        if guard.is_none() {
            if let Some(p) = self.workspace_db_path.parent() {
                fs::create_dir_all(p)?;
            }
            let conn = Connection::open(&self.workspace_db_path).with_context(|| {
                format!(
                    "Failed to open workspace index DB at {}",
                    self.workspace_db_path.display()
                )
            })?;
            conn.execute_batch(
                "
                PRAGMA journal_mode = WAL;
                PRAGMA synchronous = NORMAL;
                CREATE TABLE IF NOT EXISTS files (
                    workspace_key TEXT NOT NULL,
                    rel_path TEXT NOT NULL,
                    mtime_ms INTEGER NOT NULL,
                    size INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    PRIMARY KEY (workspace_key, rel_path)
                );
                CREATE TABLE IF NOT EXISTS symbols (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workspace_key TEXT NOT NULL,
                    rel_path TEXT NOT NULL,
                    name TEXT NOT NULL,
                    name_lower TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    line INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_symbols_ws_lower ON symbols(workspace_key, name_lower);
                CREATE INDEX IF NOT EXISTS idx_symbols_ws_path ON symbols(workspace_key, rel_path);
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workspace_key TEXT NOT NULL,
                    rel_path TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    header TEXT NOT NULL,
                    body TEXT NOT NULL,
                    embedding BLOB NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_ws_path ON chunks(workspace_key, rel_path);
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    workspace_key UNINDEXED,
                    rel_path,
                    scope,
                    body
                );
                ",
            )?;
            *guard = Some(conn);
        }
        f(guard.as_ref().expect("workspace db initialized"))
    }

    fn hydrate_row(row: &rusqlite::Row<'_>, override_ws: Option<&str>) -> rusqlite::Result<(MemoryRecord, Vec<u8>)> {
        let id: String = row.get("id")?;
        let scope: String = row.get("scope")?;
        let ws_path_db: String = row.get("workspace_path")?;
        let kind: String = row.get("kind")?;
        let title: String = row.get("title")?;
        let content: String = row.get("content")?;
        let tags_json: String = row.get("tags_json")?;
        let citations_json: String = row.get("citations_json")?;
        let source: String = row.get("source")?;
        let embedding: Vec<u8> = row.get("embedding")?;
        let use_count: i64 = row.get("use_count")?;
        let created_at: String = row.get("created_at")?;
        let updated_at: String = row.get("updated_at")?;

        let tags: Vec<String> = serde_json::from_str(&tags_json).unwrap_or_default();
        let citations: Vec<FileCitation> = serde_json::from_str(&citations_json).unwrap_or_default();
        let check_ws = override_ws.filter(|s| !s.is_empty()).unwrap_or(&ws_path_db);
        let (stale, stale_files) = verify_citations(&citations, check_ws);
        let cited_files = citations.into_iter().map(|c| c.path).collect();

        Ok((
            MemoryRecord {
                id,
                scope,
                workspace_path: if ws_path_db.is_empty() {
                    None
                } else {
                    Some(ws_path_db)
                },
                kind,
                title,
                content,
                tags,
                cited_files,
                stale,
                stale_files,
                source,
                use_count,
                created_at,
                updated_at,
                score: None,
            },
            embedding,
        ))
    }

    pub fn remember(&self, params: RememberParams<'_>) -> Result<(String, MemoryRecord)> {
        let clean_content: String = params.content.trim().chars().take(4000).collect();
        if clean_content.is_empty() {
            bail!("Memory content cannot be empty.");
        }
        let default_title = clean_content.lines().next().unwrap_or("Note");
        let clean_title: String = params
            .title
            .filter(|t| !t.trim().is_empty())
            .unwrap_or(default_title)
            .trim()
            .chars()
            .take(160)
            .collect();
        let clean_title = if clean_title.is_empty() {
            "Note".to_string()
        } else {
            clean_title
        };

        let raw_scope = params.scope.unwrap_or(if params.workspace_path.trim().is_empty() {
            "global"
        } else {
            "workspace"
        });
        let norm_scope = if VALID_SCOPES.contains(&raw_scope) {
            raw_scope
        } else if !params.workspace_path.trim().is_empty() {
            "workspace"
        } else {
            "global"
        };
        let ws_key = if norm_scope == "workspace" {
            normalize_workspace_key(params.workspace_path)
        } else {
            String::new()
        };
        let final_scope = if norm_scope == "workspace" && ws_key.is_empty() {
            "global"
        } else {
            norm_scope
        };

        let raw_kind = params.kind.unwrap_or("fact");
        let norm_kind = if VALID_KINDS.contains(&raw_kind) {
            raw_kind
        } else {
            "fact"
        };

        let mut seen_tags = HashSet::new();
        let mut clean_tags = Vec::new();
        for t in params.tags {
            let ct: String = t.trim().chars().take(48).collect();
            if !ct.is_empty() && seen_tags.insert(ct.clone()) {
                clean_tags.push(ct);
                if clean_tags.len() >= 12 {
                    break;
                }
            }
        }

        let citations: Vec<FileCitation> = params
            .cited_files
            .iter()
            .filter_map(|f| snapshot_file_citation(f, params.workspace_path))
            .take(12)
            .collect();

        let combined = format!("{clean_title}\n{clean_content}\n{}", clean_tags.join(" "));
        let vec = embed_text_int8(&combined);
        let vec_bytes = vec_to_bytes(&vec);
        let now = now_iso_approx();
        let tags_json = serde_json::to_string(&clean_tags)?;
        let citations_json = serde_json::to_string(&citations)?;
        let source = if params.source.is_empty() {
            "tool"
        } else {
            params.source
        };

        self.with_cognitive(|conn| {
            let mut stmt = conn.prepare(
                "SELECT * FROM memories WHERE scope = ?1 AND workspace_key = ?2 ORDER BY updated_at DESC",
            )?;
            let existing: Vec<(MemoryRecord, Vec<u8>)> = stmt
                .query_map(params![final_scope, ws_key], |r| {
                    Self::hydrate_row(r, Some(params.workspace_path))
                })?
                .flatten()
                .collect();

            let mut dup_id: Option<(String, String)> = None;
            for (rec, emb) in &existing {
                if rec.title.eq_ignore_ascii_case(&clean_title)
                    || rec.content.trim().eq_ignore_ascii_case(&clean_content)
                {
                    dup_id = Some((rec.id.clone(), rec.source.clone()));
                    break;
                }
                if let Some(row_vec) = bytes_to_vec(emb) {
                    if cosine_int8(&vec, &row_vec) >= 0.94 {
                        dup_id = Some((rec.id.clone(), rec.source.clone()));
                        break;
                    }
                }
            }

            if let Some((did, old_src)) = dup_id {
                let merged_src = if old_src == "user" || source == "user" {
                    "user"
                } else if source == "tool" {
                    "tool"
                } else {
                    old_src.as_str()
                };
                conn.execute(
                    "UPDATE memories
                     SET kind = ?1, title = ?2, content = ?3, tags_json = ?4, citations_json = ?5,
                         source = ?6, embedding = ?7, updated_at = ?8
                     WHERE id = ?9",
                    params![
                        norm_kind,
                        clean_title,
                        clean_content,
                        tags_json,
                        citations_json,
                        merged_src,
                        vec_bytes,
                        now,
                        did
                    ],
                )?;
                conn.execute("DELETE FROM memories_fts WHERE id = ?1", params![did])?;
                conn.execute(
                    "INSERT INTO memories_fts (id, title, content, tags, kind) VALUES (?1, ?2, ?3, ?4, ?5)",
                    params![did, clean_title, clean_content, clean_tags.join(" "), norm_kind],
                )?;
                let updated = conn.query_row(
                    "SELECT * FROM memories WHERE id = ?1",
                    params![did],
                    |r| Self::hydrate_row(r, Some(params.workspace_path)),
                )?.0;
                return Ok(("updated".to_string(), updated));
            }

            let id = format!("mem_{}", &Uuid::new_v4().simple().to_string()[..12]);
            let ws_stored = if final_scope == "workspace" {
                params.workspace_path.trim()
            } else {
                ""
            };
            conn.execute(
                "INSERT INTO memories
                 (id, scope, workspace_key, workspace_path, kind, title, content, tags_json, citations_json, source, embedding, use_count, created_at, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, 0, ?12, ?13)",
                params![
                    id,
                    final_scope,
                    ws_key,
                    ws_stored,
                    norm_kind,
                    clean_title,
                    clean_content,
                    tags_json,
                    citations_json,
                    source,
                    vec_bytes,
                    now,
                    now
                ],
            )?;
            conn.execute(
                "INSERT INTO memories_fts (id, title, content, tags, kind) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![id, clean_title, clean_content, clean_tags.join(" "), norm_kind],
            )?;

            // Enforce per-scope cap (500)
            let mut cap_stmt = conn.prepare(
                "SELECT id FROM memories
                 WHERE scope = ?1 AND workspace_key = ?2
                 ORDER BY CASE WHEN source = 'auto' THEN 0 ELSE 1 END ASC, use_count ASC, updated_at ASC",
            )?;
            let ids: Vec<String> = cap_stmt
                .query_map(params![final_scope, ws_key], |r| r.get(0))?
                .flatten()
                .collect();
            if ids.len() > MAX_MEMORIES_PER_SCOPE {
                for evict_id in &ids[..ids.len() - MAX_MEMORIES_PER_SCOPE] {
                    let _ = conn.execute("DELETE FROM memories WHERE id = ?1", params![evict_id]);
                    let _ = conn.execute("DELETE FROM memories_fts WHERE id = ?1", params![evict_id]);
                }
            }

            let created = conn.query_row(
                "SELECT * FROM memories WHERE id = ?1",
                params![id],
                |r| Self::hydrate_row(r, Some(params.workspace_path)),
            )?.0;
            Ok(("created".to_string(), created))
        })
    }

    pub fn recall(
        &self,
        query: &str,
        workspace_path: &str,
        kind: Option<&str>,
        limit: usize,
        touch: bool,
    ) -> Result<Vec<MemoryRecord>> {
        if !self.cognitive_db_path.exists() && self.cognitive_conn.lock().is_none() {
            return Ok(Vec::new());
        }
        let ws_key = normalize_workspace_key(workspace_path);
        let max_out = limit.clamp(1, 25);

        self.with_cognitive(|conn| {
            let mut stmt = conn.prepare(
                "SELECT * FROM memories
                 WHERE scope = 'global' OR (scope = 'workspace' AND workspace_key = ?1)
                 ORDER BY updated_at DESC",
            )?;
            let candidates: Vec<(MemoryRecord, Vec<u8>)> = stmt
                .query_map(params![ws_key], |r| {
                    Self::hydrate_row(r, Some(workspace_path))
                })?
                .flatten()
                .filter(|(rec, _)| kind.map(|k| rec.kind == k).unwrap_or(true))
                .collect();

            if candidates.is_empty() {
                return Ok(Vec::new());
            }

            let trimmed = query.trim();
            if trimmed.is_empty() {
                let priority = |k: &str| -> usize {
                    match k {
                        "convention" => 0,
                        "preference" => 1,
                        "architecture" => 2,
                        "decision" => 3,
                        "bugfix" => 4,
                        "fact" => 5,
                        _ => 9,
                    }
                };
                let mut sorted: Vec<MemoryRecord> =
                    candidates.into_iter().map(|(r, _)| r).collect();
                sorted.sort_by(|a, b| {
                    priority(&a.kind)
                        .cmp(&priority(&b.kind))
                        .then_with(|| b.updated_at.cmp(&a.updated_at))
                });
                sorted.truncate(max_out);
                return Ok(sorted);
            }

            let mut by_id: HashMap<String, (MemoryRecord, Vec<u8>)> = HashMap::new();
            for item in &candidates {
                by_id.insert(item.0.id.clone(), item.clone());
            }

            let mut rrf: HashMap<String, f64> = HashMap::new();
            let mut add_rank = |id: &str, rank: usize, weight: f64| {
                if by_id.contains_key(id) {
                    *rrf.entry(id.to_string()).or_insert(0.0) += weight / (RRF_K + rank as f64);
                }
            };

            // 1. Lexical FTS5 BM25
            let fts_q = to_fts_query(trimmed);
            if !fts_q.is_empty() {
                if let Ok(mut fts_stmt) = conn.prepare(
                    "SELECT id, bm25(memories_fts, 0.0, 3.0, 1.5, 2.0, 1.0) AS score
                     FROM memories_fts
                     WHERE memories_fts MATCH ?1
                     ORDER BY score ASC
                     LIMIT 40",
                ) {
                    if let Ok(rows) = fts_stmt.query_map(params![fts_q], |r| r.get::<_, String>(0))
                    {
                        for (idx, id) in rows.flatten().enumerate() {
                            add_rank(&id, idx + 1, 1.35);
                        }
                    }
                }
            }

            // 2. Dense Int8 Semantic Vector similarity
            let q_vec = embed_text_int8(trimmed);
            let mut vec_scored: Vec<(String, f64)> = candidates
                .iter()
                .filter_map(|(rec, emb)| {
                    let rv = bytes_to_vec(emb)?;
                    let sim = cosine_int8(&q_vec, &rv);
                    if sim > 0.08 {
                        Some((rec.id.clone(), sim))
                    } else {
                        None
                    }
                })
                .collect();
            vec_scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            for (idx, (id, sim)) in vec_scored.into_iter().take(40).enumerate() {
                add_rank(&id, idx + 1, 1.0 + sim * 0.5);
            }

            // 3. Title substring & standing convention/preference mild boost
            let q_lower = trimmed.to_lowercase();
            for (idx, (rec, _)) in candidates.iter().enumerate() {
                let tl = rec.title.to_lowercase();
                if tl.contains(&q_lower) || q_lower.contains(&tl) {
                    add_rank(&rec.id, 1, 0.9);
                } else if rec.kind == "convention" || rec.kind == "preference" {
                    add_rank(&rec.id, 25 + idx, 0.25);
                }
            }

            let mut ranked: Vec<(String, f64)> = rrf.into_iter().collect();
            ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

            let mut out = Vec::new();
            for (id, score) in ranked.into_iter().take(max_out) {
                if touch {
                    let _ = conn.execute(
                        "UPDATE memories SET use_count = use_count + 1 WHERE id = ?1",
                        params![id],
                    );
                }
                if let Some((mut rec, _)) = by_id.remove(&id) {
                    rec.score = Some((score * 10000.0).round() / 10000.0);
                    out.push(rec);
                }
            }
            Ok(out)
        })
    }

    pub fn list(
        &self,
        workspace_path: &str,
        include_all_workspaces: bool,
        limit: usize,
    ) -> Result<Vec<MemoryRecord>> {
        if !self.cognitive_db_path.exists() && self.cognitive_conn.lock().is_none() {
            return Ok(Vec::new());
        }
        let cap = limit.clamp(1, 200);
        let ws_key = normalize_workspace_key(workspace_path);
        self.with_cognitive(|conn| {
            if include_all_workspaces {
                let mut stmt =
                    conn.prepare("SELECT * FROM memories ORDER BY updated_at DESC LIMIT ?1")?;
                let rows = stmt
                    .query_map(params![cap as i64], |r| {
                        Self::hydrate_row(r, Some(workspace_path))
                    })?
                    .flatten()
                    .map(|(r, _)| r)
                    .collect();
                Ok(rows)
            } else {
                let mut stmt = conn.prepare(
                    "SELECT * FROM memories
                     WHERE scope = 'global' OR (scope = 'workspace' AND workspace_key = ?1)
                     ORDER BY updated_at DESC
                     LIMIT ?2",
                )?;
                let rows = stmt
                    .query_map(params![ws_key, cap as i64], |r| {
                        Self::hydrate_row(r, Some(workspace_path))
                    })?
                    .flatten()
                    .map(|(r, _)| r)
                    .collect();
                Ok(rows)
            }
        })
    }

    pub fn forget(
        &self,
        id: Option<&str>,
        query: Option<&str>,
        workspace_path: &str,
    ) -> Result<(usize, Vec<String>)> {
        if !self.cognitive_db_path.exists() && self.cognitive_conn.lock().is_none() {
            return Ok((0, Vec::new()));
        }
        if let Some(exact_id) = id.filter(|s| !s.trim().is_empty()) {
            return self.with_cognitive(|conn| {
                let exists: Option<String> = conn
                    .query_row(
                        "SELECT id FROM memories WHERE id = ?1",
                        params![exact_id],
                        |r| r.get(0),
                    )
                    .optional()?;
                if let Some(found) = exists {
                    conn.execute("DELETE FROM memories WHERE id = ?1", params![found])?;
                    conn.execute("DELETE FROM memories_fts WHERE id = ?1", params![found])?;
                    Ok((1, vec![found]))
                } else {
                    Ok((0, Vec::new()))
                }
            });
        }
        if let Some(q) = query.filter(|s| !s.trim().is_empty()) {
            let hits = self.recall(q, workspace_path, None, 1, false)?;
            if let Some(top) = hits.first() {
                return self.with_cognitive(|conn| {
                    conn.execute("DELETE FROM memories WHERE id = ?1", params![top.id])?;
                    conn.execute("DELETE FROM memories_fts WHERE id = ?1", params![top.id])?;
                    Ok((1, vec![top.id.clone()]))
                });
            }
        }
        Ok((0, Vec::new()))
    }

    /// Turn-1 cache-safe recall (`<= max_chars`, attached to Turn 1 user message, never mutating `system`).
    pub fn recall_for_first_turn(
        &self,
        message: &str,
        workspace_path: &str,
        max_chars: usize,
    ) -> Result<(Option<String>, Vec<Value>)> {
        let standing: Vec<MemoryRecord> = self
            .recall("", workspace_path, None, 4, false)?
            .into_iter()
            .filter(|m| m.kind == "convention" || m.kind == "preference")
            .collect();
        let query_hits = if !message.trim().is_empty() {
            self.recall(message, workspace_path, None, 10, false)?
        } else {
            Vec::new()
        };

        let mut seen = HashSet::new();
        let mut merged = Vec::new();
        for m in standing.into_iter().chain(query_hits) {
            if seen.insert(m.id.clone()) && relevant_memory(&m, message) {
                merged.push(m);
            }
        }
        if merged.is_empty() {
            return Ok((None, Vec::new()));
        }

        let mut lines = vec![
            "[Saved workspace & user memory — historical context; verify against current files if marked modified]"
                .to_string(),
        ];
        let mut used = Vec::new();
        for m in merged {
            let stale_tag = if m.stale {
                format!(" [Verify: {}]", m.stale_files.join(", "))
            } else {
                String::new()
            };
            let clean_body = m.content.split_whitespace().collect::<Vec<_>>().join(" ");
            let entry = format!("- ({}) {}: {}{}", m.kind, m.title, clean_body, stale_tag);
            if lines.join("\n").len() + entry.len() + 1 > max_chars {
                continue;
            }
            lines.push(entry);
            let _ = self.with_cognitive(|conn| {
                conn.execute(
                    "UPDATE memories SET use_count = use_count + 1 WHERE id = ?1",
                    params![m.id],
                )?;
                Ok(())
            });
            used.push(json!({
                "id": m.id,
                "title": m.title,
                "kind": m.kind,
                "stale": m.stale,
            }));
            if used.len() == 5 {
                break;
            }
        }

        if used.is_empty() {
            return Ok((None, Vec::new()));
        }
        Ok((Some(lines.join("\n")), used))
    }

    /// Post-turn procedural & episodic auto-consolidator.
    pub fn consolidate_turn(
        &self,
        user_message: &str,
        assistant_answer: &str,
        tools: &[Value],
        workspace_path: &str,
    ) -> Result<Vec<MemoryRecord>> {
        static CONV_RE1: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
        static CONV_RE2: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
        let re1 = CONV_RE1.get_or_init(|| {
            Regex::new(r"(?i)(?:remember(?:\s+(?:our|this|the))?\s+(?:project\s+)?convention|project\s+convention|naming\s+convention|coding\s+rule)\s*[:\-–]?\s*([^\r\n]{8,280})")
                .expect("conv regex 1")
        });
        let re2 = CONV_RE2.get_or_init(|| {
            Regex::new(r"(?i)\b(?:from now on|in this (?:repo|project|workspace),?\s+always|all\s+[a-z0-9_-]+\s+(?:codes?|names?|files?|functions?)\s+must\s+(?:start|end|use)\b)([^\r\n]{4,240})")
                .expect("conv regex 2")
        });

        let mut saved = Vec::new();
        let msg = user_message.trim();
        let already_called_memory = tools.iter().any(|t| {
            t.get("name")
                .and_then(Value::as_str)
                .map(|n| n.contains("memory_remember"))
                .unwrap_or(false)
        });

        if !msg.is_empty() && msg.len() <= 2000 && !msg.starts_with("SCRIPT:") && !already_called_memory {
            for re in [re1, re2] {
                if let Some(m) = re.find(msg) {
                    let raw_rule = m.as_str().trim();
                    let stripped = raw_rule
                        .strip_prefix("remember that ")
                        .or_else(|| raw_rule.strip_prefix("Remember that "))
                        .or_else(|| raw_rule.strip_prefix("remember "))
                        .or_else(|| raw_rule.strip_prefix("Remember "))
                        .unwrap_or(raw_rule)
                        .trim();
                    let rule_text: String = stripped.chars().take(320).collect();
                    if rule_text.len() >= 12 {
                        let title: String = rule_text
                            .chars()
                            .take(72)
                            .collect::<String>()
                            .trim_end_matches(['.', ':', ';', ',', ' '])
                            .to_string();
                        let (_, rec) = self.remember(RememberParams {
                            title: Some(&title),
                            content: &rule_text,
                            kind: Some("convention"),
                            scope: Some(if workspace_path.trim().is_empty() {
                                "global"
                            } else {
                                "workspace"
                            }),
                            workspace_path,
                            tags: &[],
                            cited_files: &[],
                            source: "auto",
                        })?;
                        saved.push(rec);
                    }
                    break;
                }
            }
        }

        if tools.len() >= 4 && !workspace_path.trim().is_empty() {
            let mut edited_files = Vec::new();
            let mut seen_files = HashSet::new();
            let mut ran_shell_ok = false;
            for t in tools {
                let name = t.get("name").and_then(Value::as_str).unwrap_or("");
                let state = t.get("state").and_then(Value::as_str).unwrap_or("");
                if state != "done" {
                    continue;
                }
                if name == "edit" || name == "write" {
                    if let Some(p) = t
                        .get("preview")
                        .or_else(|| t.get("args").and_then(|a| a.get("file_path")))
                        .and_then(Value::as_str)
                    {
                        let trimmed = p.trim();
                        if !trimmed.is_empty() && seen_files.insert(trimmed.to_string()) {
                            edited_files.push(trimmed.to_string());
                        }
                    }
                } else if name == "bash" || name == "pwsh" {
                    ran_shell_ok = true;
                }
            }
            let ans = assistant_answer.trim();
            let ans_lower = ans.to_lowercase();
            let verified_word = ["fixed", "pass", "resolved", "added", "updated", "verified"]
                .iter()
                .any(|w| ans_lower.contains(w));
            if !edited_files.is_empty() && ran_shell_ok && ans.len() >= 24 && verified_word {
                let summary: String = ans
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .chars()
                    .take(260)
                    .collect();
                let title_files: Vec<String> = edited_files.iter().take(2).cloned().collect();
                let title = format!("Updated {}", title_files.join(", "));
                let cited: Vec<String> = edited_files.into_iter().take(6).collect();
                let (_, rec) = self.remember(RememberParams {
                    title: Some(&title),
                    content: &summary,
                    kind: Some("bugfix"),
                    scope: Some("workspace"),
                    workspace_path,
                    tags: &[],
                    cited_files: &cited,
                    source: "auto",
                })?;
                saved.push(rec);
            }
        }
        Ok(saved)
    }

    // -----------------------------------------------------------------------
    // Gitignore-Aware Hybrid Workspace Code & Symbol Search
    // -----------------------------------------------------------------------

    pub fn sync_workspace(
        &self,
        workspace_path: &Path,
        blocked_folders: &[String],
        force: bool,
    ) -> Result<Value> {
        if !workspace_path.exists() {
            return Ok(json!({ "indexedFiles": 0, "updatedFiles": 0, "totalChunks": 0 }));
        }
        let root_path = strata_core::paths::canonicalize_plain(workspace_path).unwrap_or_else(|_| workspace_path.to_path_buf());
        let ws_key = normalize_workspace_key(&root_path.to_string_lossy());
        if ws_key.is_empty() {
            bail!("A valid workspace folder is required for workspace_search.");
        }

        let now = now_ms();
        if !force {
            let last = self
                .workspace_last_sync
                .lock()
                .get(&ws_key)
                .copied()
                .unwrap_or(0);
            if now.saturating_sub(last) < SYNC_TTL_MS {
                return self.with_workspace(|conn| {
                    let files_cnt: i64 = conn.query_row(
                        "SELECT COUNT(*) FROM files WHERE workspace_key = ?1",
                        params![ws_key],
                        |r| r.get(0),
                    )?;
                    let chunks_cnt: i64 = conn.query_row(
                        "SELECT COUNT(*) FROM chunks WHERE workspace_key = ?1",
                        params![ws_key],
                        |r| r.get(0),
                    )?;
                    Ok(json!({
                        "indexedFiles": files_cnt,
                        "updatedFiles": 0,
                        "totalChunks": chunks_cnt,
                    }))
                });
            }
        }

        // Walk workspace respecting `.gitignore` via `ignore::WalkBuilder`
        let mut disk_files: Vec<(PathBuf, String, i64, i64)> = Vec::new();
        let mut builder = WalkBuilder::new(&root_path);
        builder
            .max_depth(Some(9))
            .hidden(true)
            .git_ignore(true)
            .git_global(false)
            .git_exclude(true);
        let root_clone = root_path.clone();
        let blocked_clone = blocked_folders.to_vec();
        builder.filter_entry(move |entry| {
            let path = entry.path();
            if path == root_clone {
                return true;
            }
            if is_blocked_path(path, &blocked_clone) {
                return false;
            }
            if entry.file_type().map(|ft| ft.is_dir()).unwrap_or(false) {
                if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                    if SKIP_DIRS.contains(&name) {
                        return false;
                    }
                }
            }
            true
        });

        for result in builder.build() {
            if disk_files.len() >= MAX_WORKSPACE_FILES {
                break;
            }
            let Ok(entry) = result else { continue };
            if !entry.file_type().map(|ft| ft.is_file()).unwrap_or(false) {
                continue;
            }
            let full = entry.path();
            let ext = full
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if !INDEXABLE_EXTS.contains(&ext.as_str()) {
                continue;
            }
            let Ok(meta) = entry.metadata() else { continue };
            let sz = meta.len();
            if sz == 0 || sz > MAX_WORKSPACE_FILE_BYTES {
                continue;
            }
            let Ok(rel_os) = full.strip_prefix(&root_path) else {
                continue;
            };
            let rel = rel_os.to_string_lossy().replace('\\', "/");
            if rel.is_empty() || rel.starts_with("..") {
                continue;
            }
            let mtime_ms = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_millis() as i64)
                .unwrap_or(0);
            disk_files.push((full.to_path_buf(), rel, mtime_ms, sz as i64));
        }

        let stats = self.with_workspace(|conn| {
            let mut ex_stmt = conn.prepare(
                "SELECT rel_path, mtime_ms, size, sha256 FROM files WHERE workspace_key = ?1",
            )?;
            let existing_rows: Vec<(String, i64, i64, String)> = ex_stmt
                .query_map(params![ws_key], |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
                })?
                .flatten()
                .collect();
            let existing_map: HashMap<String, (i64, i64, String)> = existing_rows
                .iter()
                .map(|(p, m, s, h)| (p.clone(), (*m, *s, h.clone())))
                .collect();

            let mut seen_paths = HashSet::new();
            let mut updated_files = 0usize;

            let drop_file_chunks = |conn: &Connection, rel: &str| -> Result<()> {
                let mut cid_stmt = conn.prepare(
                    "SELECT id FROM chunks WHERE workspace_key = ?1 AND rel_path = ?2",
                )?;
                let cids: Vec<i64> = cid_stmt
                    .query_map(params![ws_key, rel], |r| r.get(0))?
                    .flatten()
                    .collect();
                for cid in cids {
                    conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?1", params![cid])?;
                }
                conn.execute(
                    "DELETE FROM chunks WHERE workspace_key = ?1 AND rel_path = ?2",
                    params![ws_key, rel],
                )?;
                conn.execute(
                    "DELETE FROM symbols WHERE workspace_key = ?1 AND rel_path = ?2",
                    params![ws_key, rel],
                )?;
                Ok(())
            };

            let tx = conn.unchecked_transaction()?;
            for (full, rel, mtime_ms, size) in &disk_files {
                seen_paths.insert(rel.clone());
                if let Some((pm, ps, _)) = existing_map.get(rel) {
                    if *pm == *mtime_ms && *ps == *size {
                        continue;
                    }
                }
                let Ok(bytes) = fs::read(full) else { continue };
                if bytes.contains(&0) {
                    continue;
                }
                let Ok(content) = String::from_utf8(bytes.clone()) else {
                    continue;
                };
                let mut hasher = Sha256::new();
                hasher.update(&bytes);
                let sha = hex::encode(&hasher.finalize()[..12]);
                if let Some((_, _, psha)) = existing_map.get(rel) {
                    if psha == &sha {
                        conn.execute(
                            "INSERT OR REPLACE INTO files (workspace_key, rel_path, mtime_ms, size, sha256)
                             VALUES (?1, ?2, ?3, ?4, ?5)",
                            params![ws_key, rel, mtime_ms, size, sha],
                        )?;
                        continue;
                    }
                }

                drop_file_chunks(conn, rel)?;
                let (symbols, chunks) = chunk_source_file(rel, &content);
                conn.execute(
                    "INSERT OR REPLACE INTO files (workspace_key, rel_path, mtime_ms, size, sha256)
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                    params![ws_key, rel, mtime_ms, size, sha],
                )?;
                for sym in symbols {
                    conn.execute(
                        "INSERT INTO symbols (workspace_key, rel_path, name, name_lower, kind, line)
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                        params![
                            ws_key,
                            rel,
                            sym.name,
                            sym.name.to_lowercase(),
                            sym.kind,
                            sym.line as i64
                        ],
                    )?;
                }
                for ch in chunks {
                    let vec = embed_text_int8(&format!("{}\n{}", ch.header, ch.body));
                    let vec_bytes = vec_to_bytes(&vec);
                    conn.execute(
                        "INSERT INTO chunks (workspace_key, rel_path, scope, start_line, end_line, header, body, embedding)
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                        params![
                            ws_key,
                            ch.rel_path,
                            ch.scope,
                            ch.start_line as i64,
                            ch.end_line as i64,
                            ch.header,
                            ch.body,
                            vec_bytes
                        ],
                    )?;
                    let cid = conn.last_insert_rowid();
                    conn.execute(
                        "INSERT INTO chunks_fts (chunk_id, workspace_key, rel_path, scope, body)
                         VALUES (?1, ?2, ?3, ?4, ?5)",
                        params![cid, ws_key, ch.rel_path, ch.scope, ch.body],
                    )?;
                }
                updated_files += 1;
            }

            for (old_rel, _, _, _) in &existing_rows {
                if !seen_paths.contains(old_rel) {
                    drop_file_chunks(conn, old_rel)?;
                    conn.execute(
                        "DELETE FROM files WHERE workspace_key = ?1 AND rel_path = ?2",
                        params![ws_key, old_rel],
                    )?;
                    updated_files += 1;
                }
            }
            tx.commit()?;

            let total_chunks: i64 = conn.query_row(
                "SELECT COUNT(*) FROM chunks WHERE workspace_key = ?1",
                params![ws_key],
                |r| r.get(0),
            )?;
            Ok(json!({
                "indexedFiles": disk_files.len(),
                "updatedFiles": updated_files,
                "totalChunks": total_chunks,
            }))
        })?;

        self.workspace_last_sync.lock().insert(ws_key, now);
        Ok(stats)
    }

    pub fn search_workspace(
        &self,
        workspace_path: &Path,
        query: &str,
        path_filter: Option<&str>,
        limit: usize,
        blocked_folders: &[String],
    ) -> Result<Value> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            bail!("Enter a search query for workspace_search.");
        }
        let root_path =
            strata_core::paths::canonicalize_plain(workspace_path).unwrap_or_else(|_| workspace_path.to_path_buf());
        if is_blocked_path(&root_path, blocked_folders) {
            bail!("This folder is blocked in Settings → Tools.");
        }
        let stats = self.sync_workspace(&root_path, blocked_folders, false)?;
        let ws_key = normalize_workspace_key(&root_path.to_string_lossy());
        let max_out = limit.clamp(1, 20);
        let filter_norm = path_filter
            .map(|s| s.replace('\\', "/").to_lowercase())
            .filter(|s| !s.is_empty());

        self.with_workspace(|conn| {
            #[derive(Clone)]
            struct LightChunk {
                id: i64,
                rel_path: String,
                scope: String,
                start_line: i64,
                end_line: i64,
                embedding: Vec<u8>,
            }

            let mut stmt = conn.prepare(
                "SELECT id, rel_path, scope, start_line, end_line, embedding
                 FROM chunks WHERE workspace_key = ?1",
            )?;
            let valid_chunks: Vec<LightChunk> = stmt
                .query_map(params![ws_key], |r| {
                    Ok(LightChunk {
                        id: r.get(0)?,
                        rel_path: r.get(1)?,
                        scope: r.get(2)?,
                        start_line: r.get(3)?,
                        end_line: r.get(4)?,
                        embedding: r.get(5)?,
                    })
                })?
                .flatten()
                .filter(|c| {
                    if let Some(ref f) = filter_norm {
                        if !c.rel_path.to_lowercase().contains(f) {
                            return false;
                        }
                    }
                    !is_blocked_path(&root_path.join(&c.rel_path), blocked_folders)
                })
                .collect();

            if valid_chunks.is_empty() {
                return Ok(json!({ "stats": stats, "results": [] }));
            }

            let chunk_by_id: HashMap<i64, LightChunk> =
                valid_chunks.iter().map(|c| (c.id, c.clone())).collect();
            let mut rrf: HashMap<i64, f64> = HashMap::new();
            let mut add_rank = |id: i64, rank: usize, weight: f64| {
                if chunk_by_id.contains_key(&id) {
                    *rrf.entry(id).or_insert(0.0) += weight / (RRF_K + rank as f64);
                }
            };

            // 1. Symbol-Graph exact & prefix match boost
            let q_tokens: Vec<String> = tokenize(trimmed).into_iter().take(8).collect();
            if !q_tokens.is_empty() {
                let mut sym_stmt = conn.prepare(
                    "SELECT rel_path, name_lower, line FROM symbols
                     WHERE workspace_key = ?1 AND (name_lower = ?2 OR name_lower LIKE ?3)
                     LIMIT 25",
                )?;
                for tok in &q_tokens {
                    let prefix = format!("{tok}%");
                    if let Ok(rows) = sym_stmt.query_map(params![ws_key, tok, prefix], |r| {
                        Ok((
                            r.get::<_, String>(0)?,
                            r.get::<_, String>(1)?,
                            r.get::<_, i64>(2)?,
                        ))
                    }) {
                        for (s_idx, (s_path, s_name, s_line)) in rows.flatten().enumerate() {
                            let exact = &s_name == tok;
                            for ch in &valid_chunks {
                                if ch.rel_path == s_path
                                    && s_line >= ch.start_line
                                    && s_line <= ch.end_line
                                {
                                    add_rank(ch.id, s_idx + 1, if exact { 1.8 } else { 1.1 });
                                }
                            }
                        }
                    }
                }
            }

            // 2. Lexical FTS5 BM25
            let fts_q = to_fts_query(trimmed);
            if !fts_q.is_empty() {
                if let Ok(mut fts_stmt) = conn.prepare(
                    "SELECT chunk_id, bm25(chunks_fts, 0.0, 0.0, 2.5, 2.0, 1.0) AS score
                     FROM chunks_fts
                     WHERE chunks_fts MATCH ?1 AND workspace_key = ?2
                     ORDER BY score ASC
                     LIMIT 60",
                ) {
                    if let Ok(rows) = fts_stmt.query_map(params![fts_q, ws_key], |r| r.get::<_, i64>(0))
                    {
                        for (idx, cid) in rows.flatten().enumerate() {
                            add_rank(cid, idx + 1, 1.4);
                        }
                    }
                }
            }

            // 3. Dense 256-dim Int8 Semantic Vector similarity
            let q_vec = embed_text_int8(trimmed);
            let mut vec_ranked: Vec<(i64, f64)> = valid_chunks
                .iter()
                .filter_map(|ch| {
                    let cv = bytes_to_vec(&ch.embedding)?;
                    let sim = cosine_int8(&q_vec, &cv);
                    if sim > 0.08 {
                        Some((ch.id, sim))
                    } else {
                        None
                    }
                })
                .collect();
            vec_ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            for (idx, (cid, sim)) in vec_ranked.into_iter().take(60).enumerate() {
                add_rank(cid, idx + 1, 1.0 + sim * 0.5);
            }

            // 4. Filename match boost
            let q_lower = trimmed.to_lowercase();
            for ch in &valid_chunks {
                let pl = ch.rel_path.to_lowercase();
                if pl.contains(&q_lower)
                    || q_tokens.iter().any(|t| t.len() >= 4 && pl.contains(t))
                {
                    add_rank(ch.id, 3, 0.75);
                }
            }

            let mut sorted_rrf: Vec<(i64, f64)> = rrf.into_iter().collect();
            sorted_rrf.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

            let mut per_file: HashMap<String, usize> = HashMap::new();
            let mut winners = Vec::new();
            for (cid, score) in sorted_rrf {
                let Some(ch) = chunk_by_id.get(&cid) else {
                    continue;
                };
                let cnt = per_file.entry(ch.rel_path.clone()).or_insert(0);
                if filter_norm.is_none() && *cnt >= 2 {
                    continue;
                }
                *cnt += 1;
                winners.push((cid, score, ch.clone()));
                if winners.len() >= max_out {
                    break;
                }
            }

            let mut results = Vec::new();
            for (cid, score, ch) in winners {
                if let Ok((header, body)) = conn.query_row(
                    "SELECT header, body FROM chunks WHERE id = ?1",
                    params![cid],
                    |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
                ) {
                    results.push(json!({
                        "file": ch.rel_path,
                        "scope": if ch.scope.is_empty() { Value::Null } else { Value::String(ch.scope) },
                        "startLine": ch.start_line,
                        "endLine": ch.end_line,
                        "header": header,
                        "score": (score * 10000.0).round() / 10000.0,
                        "snippet": body,
                    }));
                }
            }
            Ok(json!({ "stats": stats, "results": results }))
        })
    }

    /// Execute an agent tool (`memory_remember`, `memory_recall`, `memory_list`, `memory_forget`, `workspace_search`).
    pub fn execute_tool(
        &self,
        raw_name: &str,
        args: &Value,
        fallback_workspace: &Path,
        blocked_folders: &[String],
    ) -> Result<String> {
        let name = raw_name
            .strip_prefix("mcp__strata-memory__")
            .unwrap_or(raw_name);
        let ws_str = args
            .get("workspace_path")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| fallback_workspace.to_string_lossy().into_owned());

        match name {
            "memory_remember" => {
                let content = args
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let title = args.get("title").and_then(Value::as_str);
                let kind = args.get("kind").and_then(Value::as_str).or(Some("convention"));
                let scope = args.get("scope").and_then(Value::as_str);
                let cited: Vec<String> = args
                    .get("cited_files")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(ToString::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                let (action, mem) = self.remember(RememberParams {
                    title,
                    content,
                    kind,
                    scope,
                    workspace_path: &ws_str,
                    tags: &[],
                    cited_files: &cited,
                    source: "tool",
                })?;
                let verb = if action == "updated" { "Updated" } else { "Saved" };
                Ok(format!(
                    "{verb} memory [{}] ({}, {}): {}",
                    mem.id, mem.kind, mem.scope, mem.title
                ))
            }
            "memory_recall" => {
                let query = args.get("query").and_then(Value::as_str).unwrap_or("");
                let kind = args.get("kind").and_then(Value::as_str);
                let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(6) as usize;
                let hits = self.recall(query, &ws_str, kind, limit, true)?;
                if hits.is_empty() {
                    Ok("No matching saved memories found.".to_string())
                } else {
                    Ok(memory_tool_text(&hits, false))
                }
            }
            "memory_list" => {
                let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(20) as usize;
                let items = self.list(&ws_str, false, limit)?;
                if items.is_empty() {
                    Ok("No saved memories in this workspace or global scope.".to_string())
                } else {
                    Ok(memory_tool_text(&items, true))
                }
            }
            "memory_forget" => {
                let id = args.get("id").and_then(Value::as_str);
                let query = args.get("query").and_then(Value::as_str);
                let (removed, ids) = self.forget(id, query, &ws_str)?;
                if removed > 0 {
                    Ok(format!("Removed memory {}.", ids.join(", ")))
                } else {
                    Ok("No matching memory found to remove.".to_string())
                }
            }
            "workspace_search" => {
                let query = args
                    .get("query")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let path_filter = args
                    .get("path_filter")
                    .or_else(|| args.get("pathFilter"))
                    .and_then(Value::as_str);
                let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(6) as usize;
                let res = self.search_workspace(
                    Path::new(&ws_str),
                    query,
                    path_filter,
                    limit,
                    blocked_folders,
                )?;
                let indexed = res
                    .get("stats")
                    .and_then(|s| s.get("indexedFiles"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let results = res
                    .get("results")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                if results.is_empty() {
                    return Ok(format!(
                        "No matching code excerpts in {indexed} indexed files."
                    ));
                }
                let formatted: Vec<String> = results
                    .iter()
                    .enumerate()
                    .map(|(idx, r)| {
                        let header = r.get("header").and_then(Value::as_str).unwrap_or("");
                        let score = r.get("score").and_then(Value::as_f64).unwrap_or(0.0);
                        let snippet = r.get("snippet").and_then(Value::as_str).unwrap_or("");
                        format!("[#{}] {} (score {:.4})\n{}", idx + 1, header, score, snippet)
                    })
                    .collect();
                Ok(format!(
                    "Found {} hybrid match(es) across {indexed} indexed files:\n\n{}",
                    results.len(),
                    formatted.join("\n\n---\n\n")
                ))
            }
            other => bail!("Unknown PolyStrata memory tool: {other}"),
        }
    }

    /// Dispatch `AgentBackend::memory_action(action, payload)` from `strata-host-rs`.
    pub fn handle_action(&self, action: &str, payload: Value) -> Result<Value> {
        let ws = payload
            .get("workspacePath")
            .or_else(|| payload.get("workspace_path"))
            .and_then(Value::as_str)
            .unwrap_or("");
        match action {
            "list" => {
                let all = payload
                    .get("includeAllWorkspaces")
                    .or_else(|| payload.get("all"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let limit = payload.get("limit").and_then(Value::as_u64).unwrap_or(50) as usize;
                let items = self.list(ws, all, limit)?;
                Ok(json!({ "memories": items }))
            }
            "recall" => {
                let query = payload.get("query").and_then(Value::as_str).unwrap_or("");
                let kind = payload.get("kind").and_then(Value::as_str);
                let limit = payload.get("limit").and_then(Value::as_u64).unwrap_or(20) as usize;
                let touch = payload.get("touch").and_then(Value::as_bool).unwrap_or(false);
                let items = self.recall(query, ws, kind, limit, touch)?;
                Ok(json!({ "memories": items }))
            }
            "remember" | "create" | "save" => {
                let content = payload.get("content").and_then(Value::as_str).unwrap_or("");
                let title = payload.get("title").and_then(Value::as_str);
                let kind = payload.get("kind").and_then(Value::as_str);
                let scope = payload.get("scope").and_then(Value::as_str);
                let source = payload
                    .get("source")
                    .and_then(Value::as_str)
                    .unwrap_or("user");
                let tags: Vec<String> = payload
                    .get("tags")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(ToString::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                let cited: Vec<String> = payload
                    .get("citedFiles")
                    .or_else(|| payload.get("cited_files"))
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_str().map(ToString::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                let (act, mem) = self.remember(RememberParams {
                    title,
                    content,
                    kind,
                    scope,
                    workspace_path: ws,
                    tags: &tags,
                    cited_files: &cited,
                    source,
                })?;
                Ok(json!({ "action": act, "memory": mem }))
            }
            "forget" | "delete" => {
                let id = payload.get("id").and_then(Value::as_str);
                let query = payload.get("query").and_then(Value::as_str);
                let (removed, ids) = self.forget(id, query, ws)?;
                Ok(json!({ "removed": removed, "ids": ids }))
            }
            "first-turn" => {
                let msg = payload.get("message").and_then(Value::as_str).unwrap_or("");
                let max_chars = payload
                    .get("maxChars")
                    .and_then(Value::as_u64)
                    .unwrap_or(2200) as usize;
                let (block, memories) = self.recall_for_first_turn(msg, ws, max_chars)?;
                Ok(json!({
                    "block": block,
                    "memories": memories,
                }))
            }
            "consolidate" => {
                let user_msg = payload
                    .get("userMessage")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let ans = payload
                    .get("assistantAnswer")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let tools = payload
                    .get("tools")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                let saved = self.consolidate_turn(user_msg, ans, &tools, ws)?;
                Ok(json!({ "saved": saved }))
            }
            "workspace-search" | "search" => {
                let query = payload.get("query").and_then(Value::as_str).unwrap_or("");
                let path_filter = payload
                    .get("pathFilter")
                    .or_else(|| payload.get("path_filter"))
                    .and_then(Value::as_str);
                let limit = payload.get("limit").and_then(Value::as_u64).unwrap_or(8) as usize;
                let blocked: Vec<String> = payload
                    .get("blockedFolders")
                    .and_then(Value::as_array)
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| {
                                v.as_str()
                                    .or_else(|| v.get("shown").and_then(Value::as_str))
                                    .map(ToString::to_string)
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                self.search_workspace(Path::new(ws), query, path_filter, limit, &blocked)
            }
            "call" => {
                let name = payload.get("name").and_then(Value::as_str).unwrap_or("");
                let args = payload.get("args").cloned().unwrap_or_else(|| json!({}));
                let text = self.execute_tool(name, &args, Path::new(ws), &[])?;
                Ok(json!({ "text": text }))
            }
            other => bail!("Unknown memory action: {other}"),
        }
    }
}

/// JSON Schema definitions for cognitive memory and hybrid workspace search tools.
pub fn memory_tool_schemas() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "memory_remember",
                "description": "Save a durable project convention, user preference, architectural decision, or verified bugfix lesson so future chat sessions remember it automatically.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": { "type": "string", "description": "Short summary title." },
                        "content": { "type": "string", "description": "Clear, self-contained convention, decision, or lesson to persist." },
                        "kind": { "type": "string", "enum": ["convention", "preference", "architecture", "decision", "bugfix", "fact"] },
                        "scope": { "type": "string", "enum": ["workspace", "global"] },
                        "workspace_path": { "type": "string" },
                        "cited_files": { "type": "array", "items": { "type": "string" } }
                    },
                    "required": ["content"],
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "memory_recall",
                "description": "Search saved cross-session workspace and global memories using hybrid BM25 + semantic vector retrieval.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Keywords or question to recall relevant conventions, past decisions, or bugfixes." },
                        "kind": { "type": "string", "enum": ["convention", "preference", "architecture", "decision", "bugfix", "fact"] },
                        "workspace_path": { "type": "string" },
                        "limit": { "type": "integer" }
                    },
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "memory_list",
                "description": "List saved cross-session memories for the current workspace and global scope.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "workspace_path": { "type": "string" },
                        "limit": { "type": "integer" }
                    },
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "memory_forget",
                "description": "Delete an outdated or unwanted saved memory by ID or matching query.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "id": { "type": "string" },
                        "query": { "type": "string" },
                        "workspace_path": { "type": "string" }
                    },
                    "additionalProperties": false
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "workspace_search",
                "description": "Hybrid codebase search combining AST symbol definitions, SQLite FTS5 BM25, and semantic vectors via Reciprocal Rank Fusion (RRF). Returns ranked file + scope + line-range code excerpts in one call.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Symbol name, concept, error message, or architectural question to search for." },
                        "workspace_path": { "type": "string" },
                        "path_filter": { "type": "string", "description": "Optional substring filter on relative file path." },
                        "limit": { "type": "integer" }
                    },
                    "required": ["query"],
                    "additionalProperties": false
                }
            }
        }),
    ]
}
