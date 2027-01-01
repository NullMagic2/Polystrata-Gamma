//! Browser CSRF, DNS-rebinding `Host` guard, Origin/Sec-Fetch-Site checks (`request-guard.mjs`),
//! and SPA static asset server with CSRF `<meta>` injection and HTTP `206 Partial Content` Range support.

use std::collections::HashSet;
use std::env;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

use axum::body::Body;
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::response::Response;
use regex::Regex;
use url::Url;

use crate::util::{err_resp, err_resp_extra, json_resp, random_hex, same_token};

pub const TOKEN_HEADER: &str = "x-strata-token";
const DEV_PORTS: &[u16] = &[5199];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardRefusal {
    pub status: StatusCode,
    pub message: String,
    pub code: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OriginKind {
    SelfOrigin,
    DevOrigin,
}

pub fn is_loopback_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    if lower == "localhost" || lower == "[::1]" || lower == "::1" {
        return true;
    }
    let parts: Vec<&str> = lower.split('.').collect();
    if parts.len() == 4 && parts[0] == "127" {
        return parts.iter().all(|p| !p.is_empty() && p.len() <= 3 && p.bytes().all(|b| b.is_ascii_digit()));
    }
    false
}

pub fn is_docker_host_name(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    if lower == "host.docker.internal" || lower == "gateway.docker.internal" {
        return true;
    }
    if let Some(prefix) = lower.strip_suffix(".docker.internal") {
        return !prefix.is_empty()
            && prefix
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
    }
    false
}

pub fn is_loopback_bind(bind: &str) -> bool {
    let lower = bind.trim().to_ascii_lowercase();
    matches!(lower.as_str(), "127.0.0.1" | "localhost" | "::1" | "[::1]")
        || is_loopback_name(&lower)
}

/// Extract normalized lowercase hostname from a `Host` header value, or `None` if malformed.
/// Note: IPv6 literal hosts in `Url::host_str()` retain `[::1]`.
pub fn parse_host_header(host_header: &str) -> Option<String> {
    let trimmed = host_header.trim();
    if trimmed.is_empty()
        || trimmed
            .chars()
            .any(|c| c.is_whitespace() || matches!(c, '/' | '?' | '#' | '@' | '\\'))
    {
        return None;
    }
    let u = Url::parse(&format!("http://{trimmed}")).ok()?;
    if !u.username().is_empty()
        || u.password().is_some()
        || u.query().is_some()
        || u.fragment().is_some()
        || u.path() != "/"
    {
        return None;
    }
    u.host_str().map(|h| h.to_ascii_lowercase())
}

fn parse_origin(value: &str) -> Option<Url> {
    let u = Url::parse(value.trim()).ok()?;
    if !matches!(u.scheme(), "http" | "https") || u.host_str().is_none() {
        return None;
    }
    Some(u)
}

fn url_host_with_port(u: &Url) -> String {
    let host = u.host_str().unwrap_or("").to_ascii_lowercase();
    match u.port() {
        Some(p) => format!("{host}:{p}"),
        None => host,
    }
}

#[derive(Debug, Clone)]
pub struct RequestGuard {
    pub token: String,
    pub port: u16,
    pub loopback_only: bool,
    pub packaged: bool,
    pub allow_docker_host: bool,
    pub allowed_hosts: HashSet<String>,
    pub dev_origins: HashSet<String>,
}

impl RequestGuard {
    pub fn new(port: u16, bind: &str) -> Self {
        Self::with_token(port, bind, random_hex(32))
    }

    pub fn with_token(port: u16, bind: &str, token: String) -> Self {
        let packaged = env::var("STRATA_PACKAGED").ok().as_deref() == Some("1");
        let loopback_only = is_loopback_bind(bind);
        let allow_docker_host = env::var("STRATA_ALLOW_DOCKER_HOST").ok().as_deref() == Some("1");
        let allowed_hosts: HashSet<String> = env::var("STRATA_ALLOWED_HOSTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();

        let mut dev_origins = HashSet::new();
        if !packaged {
            for p in DEV_PORTS {
                for n in ["localhost", "127.0.0.1", "[::1]"] {
                    dev_origins.insert(format!("http://{n}:{p}"));
                }
            }
            for o in env::var("STRATA_DEV_ORIGINS")
                .unwrap_or_default()
                .split(',')
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
            {
                dev_origins.insert(o);
            }
        }

        Self {
            token,
            port,
            loopback_only,
            packaged,
            allow_docker_host,
            allowed_hosts,
            dev_origins,
        }
    }

    /// Check if `Host` header itself is syntactically invalid (`400 {"error":"bad_host"}`).
    pub fn has_malformed_host(&self, headers: &HeaderMap) -> bool {
        let Some(raw) = headers.get(header::HOST) else {
            return false;
        };
        let Ok(s) = raw.to_str() else {
            return true;
        };
        parse_host_header(s).is_none()
    }

    pub fn origin_kind(&self, origin_val: &str, headers: &HeaderMap) -> Option<OriginKind> {
        let u = parse_origin(origin_val)?;
        let host_name = u.host_str()?.to_ascii_lowercase();
        let effective_port = u
            .port_or_known_default()
            .unwrap_or(if u.scheme() == "https" { 443 } else { 80 });
        if u.scheme() == "http" && is_loopback_name(&host_name) && effective_port == self.port {
            return Some(OriginKind::SelfOrigin);
        }
        if let Some(req_host) = headers.get(header::HOST).and_then(|v| v.to_str().ok()) {
            let origin_authority = url_host_with_port(&u);
            if origin_authority == req_host.trim().to_ascii_lowercase()
                && (!self.loopback_only
                    || is_loopback_name(&host_name)
                    || self.allowed_hosts.contains(&host_name))
            {
                return Some(OriginKind::SelfOrigin);
            }
        }
        let key = format!("{}://{}", u.scheme(), url_host_with_port(&u));
        if self.dev_origins.contains(&key) {
            return Some(OriginKind::DevOrigin);
        }
        None
    }

    fn host_refusal<F>(&self, headers: &HeaderMap, path: &str, allow_v1_auth: F) -> Option<GuardRefusal>
    where
        F: FnOnce(&HeaderMap) -> bool,
    {
        if !self.loopback_only {
            return None;
        }
        let Some(host_val) = headers.get(header::HOST) else {
            return None;
        };
        let name = host_val.to_str().ok().and_then(parse_host_header);
        if let Some(ref n) = name {
            if is_loopback_name(n) || self.allowed_hosts.contains(n) {
                return None;
            }
        }
        if path.starts_with("/v1/") {
            let docker_ok = self.allow_docker_host
                && name
                    .as_deref()
                    .map(is_docker_host_name)
                    .unwrap_or(false);
            if docker_ok || allow_v1_auth(headers) {
                return None;
            }
        }
        Some(GuardRefusal {
            status: StatusCode::FORBIDDEN,
            message: "Open the local PolyStrata app to use host controls.".to_string(),
            code: "bad-host",
        })
    }

    fn api_refusal(&self, headers: &HeaderMap, method: &Method) -> Option<GuardRefusal> {
        let origin = headers
            .get(header::ORIGIN)
            .and_then(|v| v.to_str().ok());
        let site = headers
            .get("sec-fetch-site")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();

        let mut kind = None;
        if let Some(orig) = origin {
            kind = self.origin_kind(orig, headers);
            if kind.is_none() {
                return Some(GuardRefusal {
                    status: StatusCode::FORBIDDEN,
                    message: "Open the local PolyStrata app to use host controls.".to_string(),
                    code: "bad-origin",
                });
            }
        }
        if (site == "cross-site" || site == "same-site") && kind != Some(OriginKind::DevOrigin) {
            return Some(GuardRefusal {
                status: StatusCode::FORBIDDEN,
                message: "Open the local PolyStrata app to use host controls.".to_string(),
                code: "bad-site",
            });
        }

        let changes = !matches!(*method, Method::GET | Method::HEAD | Method::OPTIONS);
        let browser = origin.is_some() || !site.is_empty();
        if changes && browser && kind != Some(OriginKind::DevOrigin) {
            let given = headers
                .get(TOKEN_HEADER)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("");
            if !same_token(given, &self.token) {
                return Some(GuardRefusal {
                    status: StatusCode::FORBIDDEN,
                    message: "Reload the PolyStrata page and try again.".to_string(),
                    code: "bad-token",
                });
            }
        }
        None
    }

    pub fn refusal<F>(
        &self,
        headers: &HeaderMap,
        path: &str,
        method: &Method,
        allow_v1_auth: F,
    ) -> Option<GuardRefusal>
    where
        F: FnOnce(&HeaderMap) -> bool,
    {
        if let Some(r) = self.host_refusal(headers, path, allow_v1_auth) {
            return Some(r);
        }
        if path.starts_with("/api/") {
            return self.api_refusal(headers, method);
        }
        None
    }

    pub fn apply_cors(&self, req_headers: &HeaderMap, path: &str, resp_headers: &mut HeaderMap) {
        if path.starts_with("/v1/") {
            resp_headers.insert(
                header::ACCESS_CONTROL_ALLOW_ORIGIN,
                HeaderValue::from_static("*"),
            );
            resp_headers.insert(
                header::ACCESS_CONTROL_ALLOW_HEADERS,
                HeaderValue::from_static("content-type, authorization, x-api-key, x-strata-client"),
            );
            resp_headers.insert(
                header::ACCESS_CONTROL_ALLOW_METHODS,
                HeaderValue::from_static("GET, POST, PATCH, DELETE, OPTIONS"),
            );
            return;
        }
        if path.starts_with("/api/") {
            if let Some(orig) = req_headers.get(header::ORIGIN).and_then(|v| v.to_str().ok()) {
                if self.origin_kind(orig, req_headers).is_some() {
                    if let Ok(hv) = HeaderValue::from_str(orig) {
                        resp_headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, hv);
                    }
                    resp_headers.insert(header::VARY, HeaderValue::from_static("Origin"));
                    resp_headers.insert(
                        header::ACCESS_CONTROL_ALLOW_HEADERS,
                        HeaderValue::from_static(
                            "content-type, x-strata-client, x-strata-window, x-strata-base-rev, x-strata-save-mode, x-strata-token",
                        ),
                    );
                    resp_headers.insert(
                        header::ACCESS_CONTROL_ALLOW_METHODS,
                        HeaderValue::from_static("GET, POST, PUT, PATCH, DELETE, OPTIONS"),
                    );
                }
            }
        }
    }

    /// May this static HTML request receive the launch CSRF token?
    pub fn may_have_token(&self, headers: &HeaderMap) -> bool {
        let site = headers
            .get("sec-fetch-site")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        if site == "cross-site" || site == "same-site" {
            return false;
        }
        match headers.get(header::ORIGIN).and_then(|v| v.to_str().ok()) {
            None => true,
            Some(orig) => self.origin_kind(orig, headers).is_some(),
        }
    }

    /// Inject `<meta name="strata-token" content="...">` before `</head>` (case-insensitive).
    pub fn inject_html(&self, html: &str) -> String {
        let tag = format!("<meta name=\"strata-token\" content=\"{}\">", self.token);
        let re = Regex::new(r"(?i)</head>").unwrap();
        if let Some(m) = re.find(html) {
            let mut out = String::with_capacity(html.len() + tag.len());
            out.push_str(&html[..m.start()]);
            out.push_str(&tag);
            out.push_str(&html[m.start()..]);
            out
        } else {
            format!("{tag}{html}")
        }
    }
}

pub fn static_mime_for(path: &Path) -> &'static str {
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" | "map" => "application/json; charset=utf-8",
        "webmanifest" => "application/manifest+json; charset=utf-8",
        "svg" => "image/svg+xml",
        "woff2" => "font/woff2",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "mp4" => "video/mp4",
        "webm" => "video/webm",
        "ico" => "image/x-icon",
        "pdf" => "application/pdf",
        "md" => "text/markdown; charset=utf-8",
        _ => "application/octet-stream",
    }
}

fn sanitize_relative_url_path(url_path: &str) -> Option<PathBuf> {
    let trimmed = url_path.trim_start_matches('/');
    let mut clean = PathBuf::new();
    for comp in Path::new(trimmed).components() {
        match comp {
            Component::Normal(seg) => clean.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return None,
        }
    }
    Some(clean)
}

fn parse_byte_range(range_hdr: &str, size: u64) -> Option<(u64, u64)> {
    let rest = range_hdr.trim().strip_prefix("bytes=")?;
    if rest.contains(',') {
        return None;
    }
    let (start_s, end_s) = rest.split_once('-')?;
    if size == 0 {
        return None;
    }
    if !start_s.is_empty() {
        let start: u64 = start_s.parse().ok()?;
        let end: u64 = if !end_s.is_empty() {
            end_s.parse::<u64>().ok()?.min(size - 1)
        } else {
            size - 1
        };
        if start <= end && start < size {
            Some((start, end))
        } else {
            None
        }
    } else if !end_s.is_empty() {
        let suffix: u64 = end_s.parse().ok()?;
        if suffix == 0 {
            return None;
        }
        let start = size.saturating_sub(suffix);
        Some((start, size - 1))
    } else {
        None
    }
}

/// Serve SPA static files from `dist_dir` with `index.html` CSRF token injection and HTTP `206` Range support.
pub fn serve_static_asset(
    dist_dir: &Path,
    guard: &RequestGuard,
    method: &Method,
    headers: &HeaderMap,
    raw_path: &str,
) -> Response {
    if !matches!(*method, Method::GET | Method::HEAD) {
        return err_resp(StatusCode::NOT_FOUND, format!("No route for {method} {raw_path}"));
    }

    if !dist_dir.exists() {
        let html = format!(
            "<!doctype html><meta charset=\"utf-8\"><title>Polystrata-γ</title>\n\
             <body style=\"font:16px/1.6 -apple-system,system-ui;background:#0e1113;color:#eef1f3;padding:48px\">\n\
             <h1 style=\"margin:0 0 8px\">Polystrata-γ host is running</h1>\n\
             <p style=\"color:#8e979f\">No built web app found at <code>{}</code>.</p>\n\
             <p>For development run <code>npm run dev</code> (Vite on :5199 proxies /api here).<br>\n\
             For a single port run <code>npm run build:web &amp;&amp; npm run serve</code>.</p>\n\
             <p style=\"color:#8e979f\">API: <a style=\"color:#4ade80\" href=\"/api/health\">/api/health</a> ·\n\
             <a style=\"color:#4ade80\" href=\"/api/hardware\">/api/hardware</a> ·\n\
             <a style=\"color:#4ade80\" href=\"/v1/models\">/v1/models</a></p></body>",
            dist_dir.display()
        );
        let mut resp = Response::new(Body::from(if *method == Method::HEAD {
            Vec::new()
        } else {
            html.into_bytes()
        }));
        *resp.status_mut() = StatusCode::OK;
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/html; charset=utf-8"),
        );
        return resp;
    }

    let decoded = urlencoding::decode(raw_path)
        .map(|c| c.into_owned())
        .unwrap_or_else(|_| raw_path.to_string());
    if decoded.contains('\0') {
        return err_resp(StatusCode::FORBIDDEN, "Forbidden");
    }
    let Some(rel) = sanitize_relative_url_path(&decoded) else {
        return err_resp(StatusCode::FORBIDDEN, "Forbidden");
    };

    let mut file_path = dist_dir.join(&rel);
    let has_ext = Path::new(&decoded).extension().is_some();

    if !file_path.exists() || file_path.is_dir() {
        if has_ext {
            return err_resp(StatusCode::NOT_FOUND, "Asset not found");
        }
        let index_path = dist_dir.join("index.html");
        if !index_path.is_file() {
            return err_resp(StatusCode::NOT_FOUND, "Not found");
        }
        file_path = index_path;
    }

    // Verify canonical containment inside `dist_dir` when resolvable.
    if let (Ok(canon_dist), Ok(canon_file)) = (strata_core::paths::canonicalize_plain(dist_dir), strata_core::paths::canonicalize_plain(&file_path)) {
        if !canon_file.starts_with(&canon_dist) {
            return err_resp(StatusCode::FORBIDDEN, "Forbidden");
        }
    }

    let is_index = file_path
        .file_name()
        .map(|n| n == "index.html")
        .unwrap_or(false);

    if is_index {
        let Ok(raw_html) = fs::read_to_string(&file_path) else {
            return err_resp(StatusCode::NOT_FOUND, "Not found");
        };
        let body_str = if guard.may_have_token(headers) {
            guard.inject_html(&raw_html)
        } else {
            raw_html
        };
        let len = body_str.len();
        let body_bytes = if *method == Method::HEAD {
            Vec::new()
        } else {
            body_str.into_bytes()
        };
        let mut resp = Response::new(Body::from(body_bytes));
        *resp.status_mut() = StatusCode::OK;
        let h = resp.headers_mut();
        h.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/html; charset=utf-8"),
        );
        h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
        if let Ok(cl) = HeaderValue::from_str(&len.to_string()) {
            h.insert(header::CONTENT_LENGTH, cl);
        }
        h.insert(
            HeaderName::from_static("x-frame-options"),
            HeaderValue::from_static("SAMEORIGIN"),
        );
        h.insert(
            HeaderName::from_static("content-security-policy"),
            HeaderValue::from_static("frame-ancestors 'self'"),
        );
        return resp;
    }

    let Ok(meta) = fs::metadata(&file_path) else {
        return err_resp(StatusCode::NOT_FOUND, "Asset not found");
    };
    let size = meta.len();
    let mime = static_mime_for(&file_path);

    if let Some(range_val) = headers.get(header::RANGE).and_then(|v| v.to_str().ok()) {
        let Some((start, end)) = parse_byte_range(range_val, size) else {
            let mut resp = Response::new(Body::empty());
            *resp.status_mut() = StatusCode::RANGE_NOT_SATISFIABLE;
            if let Ok(cr) = HeaderValue::from_str(&format!("bytes */{size}")) {
                resp.headers_mut().insert(header::CONTENT_RANGE, cr);
            }
            return resp;
        };
        let chunk_len = end - start + 1;
        let mut buf = Vec::new();
        if *method != Method::HEAD {
            let Ok(mut f) = File::open(&file_path) else {
                return err_resp(StatusCode::INTERNAL_SERVER_ERROR, "Failed to open asset");
            };
            if f.seek(SeekFrom::Start(start)).is_err() {
                return err_resp(StatusCode::INTERNAL_SERVER_ERROR, "Failed to seek asset");
            }
            buf.resize(chunk_len as usize, 0);
            if f.read_exact(&mut buf).is_err() {
                return err_resp(StatusCode::INTERNAL_SERVER_ERROR, "Failed to read asset range");
            }
        }
        let mut resp = Response::new(Body::from(buf));
        *resp.status_mut() = StatusCode::PARTIAL_CONTENT;
        let h = resp.headers_mut();
        h.insert(header::CONTENT_TYPE, HeaderValue::from_static(mime));
        h.insert(
            header::CACHE_CONTROL,
            HeaderValue::from_static("public, max-age=3600"),
        );
        h.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
        if let Ok(cr) = HeaderValue::from_str(&format!("bytes {start}-{end}/{size}")) {
            h.insert(header::CONTENT_RANGE, cr);
        }
        if let Ok(cl) = HeaderValue::from_str(&chunk_len.to_string()) {
            h.insert(header::CONTENT_LENGTH, cl);
        }
        return resp;
    }

    let bytes = if *method == Method::HEAD {
        Vec::new()
    } else {
        match fs::read(&file_path) {
            Ok(b) => b,
            Err(_) => return err_resp(StatusCode::NOT_FOUND, "Asset not found"),
        }
    };
    let mut resp = Response::new(Body::from(bytes));
    *resp.status_mut() = StatusCode::OK;
    let h = resp.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static(mime));
    h.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static("public, max-age=3600"),
    );
    h.insert(header::ACCEPT_RANGES, HeaderValue::from_static("bytes"));
    if let Ok(cl) = HeaderValue::from_str(&size.to_string()) {
        h.insert(header::CONTENT_LENGTH, cl);
    }
    resp
}

/// Standard `400 {"error":"bad_host"}` response for malformed `Host` headers (`#4397`).
pub fn bad_host_response() -> Response {
    let mut resp = json_resp(StatusCode::BAD_REQUEST, serde_json::json!({ "error": "bad_host" }));
    resp.headers_mut()
        .insert(header::CONNECTION, HeaderValue::from_static("close"));
    resp
}

/// Convert a `GuardRefusal` into an HTTP JSON error response.
pub fn refusal_response(r: GuardRefusal) -> Response {
    err_resp_extra(r.status, r.message, Some(r.code), None)
}
