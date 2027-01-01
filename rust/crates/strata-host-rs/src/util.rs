//! Cross-platform utilities: constant-time secret comparison, RFC3339 timestamps,
//! atomic JSON persistence, disk space probing, parent-process liveness, and HTTP helpers.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::Response;
use rand::RngCore;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use uuid::Uuid;

/// Generate `n_bytes` of cryptographically random data encoded as lowercase hex.
pub fn random_hex(n_bytes: usize) -> String {
    let mut buf = vec![0u8; n_bytes];
    rand::thread_rng().fill_bytes(&mut buf);
    hex::encode(buf)
}

/// Short prefixed identifier matching `util.mjs::uid`.
pub fn uid(prefix: &str) -> String {
    let id = Uuid::new_v4().to_string();
    let short = &id[..8];
    format!("{prefix}_{short}")
}

/// Constant-time comparison of two non-empty secret strings via fixed-size SHA-256 digests (`#4535`).
pub fn same_secret(given: &str, wanted: &str) -> bool {
    let non_empty = !given.is_empty() && !wanted.is_empty();
    let dg = Sha256::digest(given.as_bytes());
    let dw = Sha256::digest(wanted.as_bytes());
    let mut diff = 0u8;
    for (a, b) in dg.iter().zip(dw.iter()) {
        diff |= a ^ b;
    }
    diff == 0 && non_empty
}

/// Constant-time exact token comparison for launch CSRF tokens.
pub fn same_token(given: &str, token: &str) -> bool {
    let a = given.as_bytes();
    let b = token.as_bytes();
    if a.len() != b.len() || b.is_empty() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Format `SystemTime::now()` as an ISO-8601 UTC string (`YYYY-MM-DDTHH:MM:SS.mmmZ`).
pub fn now_iso() -> String {
    system_time_to_iso(SystemTime::now())
}

/// Convert any `SystemTime` into `YYYY-MM-DDTHH:MM:SS.mmmZ` using Howard Hinnant's civil-from-days algorithm.
pub fn system_time_to_iso(t: SystemTime) -> String {
    let dur = t.duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = dur.as_secs() as i64;
    let millis = dur.subsec_millis();
    unix_ms_to_iso(secs * 1000 + millis as i64)
}

/// Convert Unix epoch milliseconds to `YYYY-MM-DDTHH:MM:SS.mmmZ`.
pub fn unix_ms_to_iso(ms: i64) -> String {
    let secs = ms.div_euclid(1000);
    let millis = ms.rem_euclid(1000);
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    let hour = sod / 3600;
    let minute = (sod % 3600) / 60;
    let second = sod % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365; // [0, 399]
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    let year = if m <= 2 { y + 1 } else { y };

    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

/// Current compact timestamp `YYYYMMDD-HHMMSS` in UTC for filenames.
pub fn compact_timestamp() -> String {
    let iso = now_iso();
    // "2026-12-31T06:44:24.123Z" -> "20261231-064424"
    let date = iso.get(0..10).unwrap_or("20260101").replace('-', "");
    let time = iso.get(11..19).unwrap_or("000000").replace(':', "");
    format!("{date}-{time}")
}

/// Round floating-point number to `decimals` places.
pub fn round_f64(val: f64, decimals: u32) -> f64 {
    if !val.is_finite() {
        return 0.0;
    }
    let factor = 10f64.powi(decimals as i32);
    (val * factor).round() / factor
}

/// Current Unix epoch milliseconds.
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Atomic private JSON file writer (`0600` on Unix).
pub fn write_json_atomic(path: &Path, value: &Value, trailing_newline: bool) -> std::io::Result<()> {
    write_json_atomic_sync(path, value, trailing_newline, true)
}

/// Atomic private JSON file writer with explicit `sync_all` control (avoid `fsync` on 350ms progress ticks).
pub fn write_json_atomic_sync(
    path: &Path,
    value: &Value,
    trailing_newline: bool,
    sync: bool,
) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut bytes = serde_json::to_vec_pretty(value)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    if trailing_newline {
        bytes.push(b'\n');
    }
    write_bytes_atomic(path, &bytes, sync)
}

/// Rename `src` to `dst`, retrying briefly on Windows where Defender/indexers can momentarily
/// hold a handle on newly written or destination files.
pub fn rename_replace(src: &Path, dst: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        let mut last_err = None;
        for attempt in 0..8 {
            match fs::rename(src, dst) {
                Ok(()) => return Ok(()),
                Err(e) => {
                    if dst.exists() {
                        let _ = fs::remove_file(dst);
                    }
                    last_err = Some(e);
                    std::thread::sleep(std::time::Duration::from_millis(40 * (attempt + 1)));
                }
            }
        }
        return Err(last_err.unwrap_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::Other, "rename failed")
        }));
    }
    #[cfg(not(windows))]
    {
        fs::rename(src, dst)
    }
}

/// Atomic private byte writer (`0600` on Unix), optionally calling `sync_all`.
pub fn write_bytes_atomic(path: &Path, bytes: &[u8], sync: bool) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_file_name(format!(
        "{}.tmp-{}-{}",
        path.file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "file".to_string()),
        std::process::id(),
        Uuid::new_v4().simple()
    ));
    let write_res = (|| -> std::io::Result<()> {
        let mut opts = OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp)?;
        f.write_all(bytes)?;
        if sync {
            f.sync_all()?;
        }
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    match rename_replace(&tmp, path) {
        Ok(()) => Ok(()),
        Err(err) => {
            let _ = fs::remove_file(&tmp);
            Err(err)
        }
    }
}

/// Read a JSON file or return `fallback` on missing/corrupt data.
pub fn read_json_or(path: &Path, fallback: Value) -> Value {
    match fs::read_to_string(path) {
        Ok(raw) => serde_json::from_str(raw.trim_start_matches('\u{feff}')).unwrap_or(fallback),
        Err(_) => fallback,
    }
}

/// Cross-platform disk `(free_bytes, total_bytes)` for the filesystem containing `path`.
pub fn disk_space_bytes(path: &Path) -> Option<(u64, u64)> {
    let mut probe = path.to_path_buf();
    while !probe.exists() {
        let Some(parent) = probe.parent() else { break };
        if parent == probe {
            break;
        }
        probe = parent.to_path_buf();
    }

    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let c_path = CString::new(probe.as_os_str().as_bytes()).ok()?;
        let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) };
        if rc == 0 {
            let frsize = if stat.f_frsize > 0 {
                stat.f_frsize as u64
            } else {
                stat.f_bsize as u64
            };
            let free = (stat.f_bavail as u64).saturating_mul(frsize);
            let total = (stat.f_blocks as u64).saturating_mul(frsize);
            return Some((free, total));
        }
        None
    }

    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        #[link(name = "kernel32")]
        extern "system" {
            fn GetDiskFreeSpaceExW(
                lpDirectoryName: *const u16,
                lpFreeBytesAvailableToCaller: *mut u64,
                lpTotalNumberOfBytes: *mut u64,
                lpTotalNumberOfFreeBytes: *mut u64,
            ) -> i32;
        }
        let mut wide: Vec<u16> = probe.as_os_str().encode_wide().collect();
        wide.push(0);
        let mut free_avail = 0u64;
        let mut total = 0u64;
        let mut total_free = 0u64;
        let ok = unsafe {
            GetDiskFreeSpaceExW(
                wide.as_ptr(),
                &mut free_avail,
                &mut total,
                &mut total_free,
            )
        };
        if ok != 0 {
            Some((free_avail, total))
        } else {
            None
        }
    }

    #[cfg(not(any(unix, windows)))]
    {
        let _ = probe;
        None
    }
}

/// Find a free loopback port starting at `preferred`, skipping `skip`.
pub fn find_free_port(preferred: u16, skip: &[u16]) -> u16 {
    let mut cand = if preferred >= 1024 { preferred } else { 18500 };
    for _ in 0..200 {
        if !skip.contains(&cand) {
            if let Ok(listener) = TcpListener::bind(("127.0.0.1", cand)) {
                let bound = listener.local_addr().map(|a| a.port()).unwrap_or(cand);
                drop(listener);
                return bound;
            }
        }
        cand = cand.saturating_add(1);
        if cand >= 65500 {
            break;
        }
    }
    if let Ok(listener) = TcpListener::bind(("127.0.0.1", 0)) {
        if let Ok(addr) = listener.local_addr() {
            return addr.port();
        }
    }
    preferred
}

/// Best-effort LAN IPv4 address via UDP socket routing check (no packets sent).
pub fn local_lan_ipv4() -> String {
    if let Ok(sock) = std::net::UdpSocket::bind("0.0.0.0:0") {
        if sock.connect("192.0.2.1:80").is_ok() {
            if let Ok(addr) = sock.local_addr() {
                let ip = addr.ip();
                if !ip.is_loopback() && !ip.is_unspecified() {
                    return ip.to_string();
                }
            }
        }
    }
    "127.0.0.1".to_string()
}

/// Capture initial parent PID so `STRATA_EXIT_WITH_PARENT=1` can detect parent exit.
#[cfg(unix)]
pub fn current_parent_pid() -> Option<u32> {
    let ppid = unsafe { libc::getppid() };
    if ppid > 1 {
        Some(ppid as u32)
    } else {
        None
    }
}

#[cfg(windows)]
pub fn current_parent_pid() -> Option<u32> {
    std::env::var("STRATA_PARENT_PID")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .or_else(strata_core::process::win::parent_pid)
}

#[cfg(not(any(unix, windows)))]
pub fn current_parent_pid() -> Option<u32> {
    std::env::var("STRATA_PARENT_PID")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
}

/// Check if the recorded parent PID has exited.
#[cfg(unix)]
pub fn is_parent_gone(initial_ppid: u32) -> bool {
    let now_ppid = unsafe { libc::getppid() };
    if now_ppid <= 1 || (now_ppid as u32) != initial_ppid {
        return true;
    }
    let rc = unsafe { libc::kill(initial_ppid as libc::pid_t, 0) };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ESRCH) {
            return true;
        }
    }
    false
}

#[cfg(windows)]
pub fn is_parent_gone(initial_ppid: u32) -> bool {
    !strata_core::process::win::pid_is_alive(initial_ppid)
}

#[cfg(not(any(unix, windows)))]
pub fn is_parent_gone(_initial_ppid: u32) -> bool {
    false
}

/// Convert an absolute filesystem path to a `file://` URL string.
pub fn path_to_file_url(path: &Path) -> String {
    if let Ok(u) = url::Url::from_file_path(path) {
        return u.to_string();
    }
    let s = path.to_string_lossy().replace('\\', "/");
    if s.starts_with('/') {
        format!("file://{s}")
    } else {
        format!("file:///{s}")
    }
}

/// Expand leading `~` or `~/` using `strata_core::paths::home_dir()`.
pub fn expand_tilde_path(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if trimmed == "~" {
        return strata_core::paths::home_dir();
    }
    if let Some(rest) = trimmed.strip_prefix("~/").or_else(|| trimmed.strip_prefix("~\\")) {
        return strata_core::paths::home_dir().join(rest);
    }
    PathBuf::from(trimmed)
}

/// Build a JSON `axum::response::Response` with `cache-control: no-store`.
pub fn json_resp(status: StatusCode, body: Value) -> Response {
    let bytes = serde_json::to_vec(&body).unwrap_or_else(|_| b"{}".to_vec());
    let mut resp = Response::new(Body::from(bytes));
    *resp.status_mut() = status;
    let headers = resp.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json; charset=utf-8"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

/// Build an error JSON response `{"error": message}`.
pub fn err_resp(status: StatusCode, message: impl Into<String>) -> Response {
    json_resp(status, json!({ "error": message.into() }))
}

/// Build an error JSON response `{"error": message, "code": code, ...extra}`.
pub fn err_resp_extra(
    status: StatusCode,
    message: impl Into<String>,
    code: Option<&str>,
    extra: Option<Map<String, Value>>,
) -> Response {
    let mut obj = Map::new();
    obj.insert("error".to_string(), Value::String(message.into()));
    if let Some(c) = code {
        obj.insert("code".to_string(), Value::String(c.to_string()));
    }
    if let Some(ext) = extra {
        for (k, v) in ext {
            obj.insert(k, v);
        }
    }
    json_resp(status, Value::Object(obj))
}
