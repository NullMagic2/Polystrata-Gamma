//! Native Rust Linux X11 preview screenshot runner (`polystrata-preview` / `polystrata-rs preview`)
//! and GNOME dock integration (`polystrata-rs dock-pin`), replacing `packaging/linux/polystrata-preview`
//! and `integrations/polystrata-dock.py` without `python3`, `python3-gi`, or `gir1.2-gtk-3.0`.

use std::io::Write;

use anyhow::{bail, Context, Result};
use flate2::write::ZlibEncoder;
use flate2::Compression;

pub const DESKTOP_ID: &str = "ai.polystrata.desktop.desktop";
pub const LEGACY_DESKTOP_ID: &str = "polystrata.desktop";
#[cfg(target_os = "linux")]
const DOCK_MARKER_V2: &str = "dock-integration-v2.json";
#[cfg(target_os = "linux")]
const DOCK_MARKER_V1: &str = "dock-integration-v1.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureMethod {
    Auto,
    X11,
    Cli,
}

#[derive(Debug, Clone)]
pub struct PreviewOptions {
    pub wait_secs: f64,
    pub timeout_secs: f64,
    pub capture: CaptureMethod,
    pub inner_runtime: Option<String>,
    pub command: Vec<String>,
}

const PREVIEW_USAGE: &str = "\
Usage: polystrata-preview [--wait SECS] [--timeout SECS] [--capture auto|gdk|x11|cli] [--] COMMAND [ARGS...]

Launch a foreground GUI on a private X11 display, capture its window to PNG, then close it.

Options:
  --wait SECS      Seconds to allow for drawing after mapping (0..=20, default: 1.0)
  --timeout SECS   Maximum total wait in seconds (1..=60, default: 15.0)
  --capture MODE   Capture method on the private display: auto, gdk/x11, or cli (default: auto)
  -h, --help       Print this help message";

pub fn parse_preview_args(args: &[String]) -> Result<Option<PreviewOptions>> {
    let mut wait_secs = 1.0_f64;
    let mut timeout_secs = 15.0_f64;
    let mut capture = CaptureMethod::Auto;
    let mut inner_runtime: Option<String> = None;
    let mut command: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("{PREVIEW_USAGE}");
                return Ok(None);
            }
            "--__inner" => {
                i += 1;
                let rt = args
                    .get(i)
                    .context("--__inner requires a runtime directory")?;
                inner_runtime = Some(rt.clone());
            }
            "--wait" => {
                i += 1;
                let val = args.get(i).context("--wait requires seconds")?;
                wait_secs = val.parse::<f64>().context("invalid --wait float")?;
            }
            s if s.starts_with("--wait=") => {
                wait_secs = s["--wait=".len()..]
                    .parse::<f64>()
                    .context("invalid --wait float")?;
            }
            "--timeout" => {
                i += 1;
                let val = args.get(i).context("--timeout requires seconds")?;
                timeout_secs = val.parse::<f64>().context("invalid --timeout float")?;
            }
            s if s.starts_with("--timeout=") => {
                timeout_secs = s["--timeout=".len()..]
                    .parse::<f64>()
                    .context("invalid --timeout float")?;
            }
            "--capture" => {
                i += 1;
                let val = args.get(i).context("--capture requires a mode")?;
                capture = parse_capture_method(val)?;
            }
            s if s.starts_with("--capture=") => {
                capture = parse_capture_method(&s["--capture=".len()..])?;
            }
            "--" => {
                command.extend_from_slice(&args[i + 1..]);
                break;
            }
            other if other.starts_with('-') => {
                bail!("polystrata-preview: unrecognized option '{other}'");
            }
            _ => {
                command.extend_from_slice(&args[i..]);
                break;
            }
        }
        i += 1;
    }

    if command.is_empty()
        || !(0.0..=20.0).contains(&wait_secs)
        || !(1.0..=60.0).contains(&timeout_secs)
        || wait_secs >= timeout_secs
    {
        bail!("polystrata-preview: specify a program and a wait (0..=20) shorter than the timeout (1..=60)");
    }

    Ok(Some(PreviewOptions {
        wait_secs,
        timeout_secs,
        capture,
        inner_runtime,
        command,
    }))
}

fn parse_capture_method(s: &str) -> Result<CaptureMethod> {
    match s {
        "auto" => Ok(CaptureMethod::Auto),
        "gdk" | "x11" => Ok(CaptureMethod::X11),
        "cli" => Ok(CaptureMethod::Cli),
        other => bail!("invalid --capture mode '{other}' (expected auto, gdk, x11, or cli)"),
    }
}

fn crc32_ieee(chunks: &[&[u8]]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for slice in chunks {
        for &b in *slice {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
    }
    !crc
}

fn write_png_chunk(out: &mut Vec<u8>, ctype: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(ctype);
    out.extend_from_slice(payload);
    let crc = crc32_ieee(&[ctype, payload]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Encode an 8-bit RGB image (`rgb.len() == width * height * 3`) into a standard PNG byte buffer.
pub fn encode_png_rgb(width: u32, height: u32, rgb: &[u8]) -> Result<Vec<u8>> {
    if width == 0 || height == 0 {
        bail!("PNG dimensions must be positive");
    }
    let row_bytes = (width as usize)
        .checked_mul(3)
        .context("PNG width overflow")?;
    let expected = row_bytes
        .checked_mul(height as usize)
        .context("PNG size overflow")?;
    if rgb.len() != expected {
        bail!(
            "RGB buffer length mismatch: got {}, expected {}",
            rgb.len(),
            expected
        );
    }

    let mut out = Vec::with_capacity(64 + expected / 2);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth 8
    ihdr[9] = 2; // color type 2 (Truecolor RGB)
    ihdr[10] = 0; // deflate
    ihdr[11] = 0; // standard adaptive filtering
    ihdr[12] = 0; // non-interlaced
    write_png_chunk(&mut out, b"IHDR", &ihdr);

    let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
    for row in rgb.chunks_exact(row_bytes) {
        enc.write_all(&[0u8])?; // filter type 0 (None)
        enc.write_all(row)?;
    }
    let idat = enc.finish()?;
    write_png_chunk(&mut out, b"IDAT", &idat);
    write_png_chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

/// Check whether an RGB image contains more than a single solid uniform fill color.
pub fn is_non_blank_rgb(width: u32, height: u32, rgb: &[u8]) -> bool {
    let px_count = (width as usize).saturating_mul(height as usize);
    if width == 0 || height == 0 || rgb.len() < px_count.saturating_mul(3) || px_count == 0 {
        return false;
    }
    let first = [rgb[0], rgb[1], rgb[2]];
    rgb[..px_count * 3]
        .chunks_exact(3)
        .any(|px| px[0] != first[0] || px[1] != first[1] || px[2] != first[2])
}

fn scale_channel(raw: u32, mask: u32) -> u8 {
    if mask == 0 {
        return 0;
    }
    let shift = mask.trailing_zeros();
    let max_val = mask >> shift;
    if max_val == 0 {
        return 0;
    }
    let val = (raw & mask) >> shift;
    if max_val == 255 {
        val as u8
    } else {
        (((val as u64) * 255 + (max_val as u64) / 2) / (max_val as u64)) as u8
    }
}

/// Decode an X11 Window Dump (`xwd -silent`) `ZPixmap` stream into `(width, height, rgb_bytes)`.
pub fn decode_xwd_rgb(data: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    if data.len() < 100 {
        bail!("Truncated XWD header ({} bytes)", data.len());
    }
    let rd_u32 = |off: usize| -> u32 {
        u32::from_be_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
    };
    let header_size = rd_u32(0) as usize;
    let file_version = rd_u32(4);
    let pixmap_format = rd_u32(8);
    let width = rd_u32(16);
    let height = rd_u32(20);
    let byte_order = rd_u32(28); // 0 = LSBFirst, 1 = MSBFirst
    let bits_per_pixel = rd_u32(44);
    let bytes_per_line = rd_u32(48) as usize;
    let visual_class = rd_u32(52); // 4 = TrueColor, 5 = DirectColor
    let red_mask = rd_u32(56);
    let green_mask = rd_u32(60);
    let blue_mask = rd_u32(64);
    let ncolors = rd_u32(76) as usize;

    if file_version != 7 || header_size < 100 {
        bail!("Unsupported XWD version={file_version} header_size={header_size}");
    }
    if pixmap_format != 2 {
        bail!("Unsupported XWD pixmap_format={pixmap_format} (expected ZPixmap=2)");
    }
    if width == 0 || height == 0 {
        bail!("Invalid XWD dimensions {width}x{height}");
    }
    if !matches!(bits_per_pixel, 16 | 24 | 32) {
        bail!("Unsupported XWD bits_per_pixel={bits_per_pixel}");
    }

    let cmap_bytes = ncolors
        .checked_mul(12)
        .context("XWD colormap size overflow")?;
    let pixel_offset = header_size
        .checked_add(cmap_bytes)
        .context("XWD pixel offset overflow")?;
    let min_stride = ((width as usize) * (bits_per_pixel as usize)).div_ceil(8);
    let stride = if bytes_per_line >= min_stride {
        bytes_per_line
    } else {
        min_stride
    };
    let total_px_bytes = stride
        .checked_mul(height as usize)
        .context("XWD payload overflow")?;
    if data.len() < pixel_offset.saturating_add(total_px_bytes) {
        bail!(
            "Truncated XWD pixel payload: have {}, need {}",
            data.len(),
            pixel_offset + total_px_bytes
        );
    }

    // Optional DirectColor / PseudoColor colormap lookup table.
    let mut cmap: Vec<[u8; 3]> = Vec::new();
    if ncolors > 0 && visual_class != 4 {
        cmap.resize(ncolors, [0, 0, 0]);
        for idx in 0..ncolors {
            let base = header_size + idx * 12;
            let r16 = u16::from_be_bytes([data[base + 4], data[base + 5]]);
            let g16 = u16::from_be_bytes([data[base + 6], data[base + 7]]);
            let b16 = u16::from_be_bytes([data[base + 8], data[base + 9]]);
            cmap[idx] = [(r16 >> 8) as u8, (g16 >> 8) as u8, (b16 >> 8) as u8];
        }
    }

    let r_mask = if red_mask != 0 { red_mask } else { 0x00FF_0000 };
    let g_mask = if green_mask != 0 {
        green_mask
    } else {
        0x0000_FF00
    };
    let b_mask = if blue_mask != 0 {
        blue_mask
    } else {
        0x0000_00FF
    };
    let r_shift = r_mask.trailing_zeros();
    let g_shift = g_mask.trailing_zeros();
    let b_shift = b_mask.trailing_zeros();

    let w = width as usize;
    let h = height as usize;
    let bpp_bytes = (bits_per_pixel / 8) as usize;
    let mut rgb = vec![0u8; w * h * 3];

    for y in 0..h {
        let row = &data[pixel_offset + y * stride..pixel_offset + (y + 1) * stride];
        let dst = &mut rgb[y * w * 3..(y + 1) * w * 3];
        for x in 0..w {
            let p = &row[x * bpp_bytes..x * bpp_bytes + bpp_bytes];
            let raw = match (bpp_bytes, byte_order) {
                (4, 0) => u32::from_le_bytes([p[0], p[1], p[2], p[3]]),
                (4, _) => u32::from_be_bytes([p[0], p[1], p[2], p[3]]),
                (3, 0) => (p[0] as u32) | ((p[1] as u32) << 8) | ((p[2] as u32) << 16),
                (3, _) => ((p[0] as u32) << 16) | ((p[1] as u32) << 8) | (p[2] as u32),
                (2, 0) => u16::from_le_bytes([p[0], p[1]]) as u32,
                (2, _) => u16::from_be_bytes([p[0], p[1]]) as u32,
                _ => 0,
            };
            if visual_class == 5 && !cmap.is_empty() {
                let ri = ((raw & r_mask) >> r_shift) as usize;
                let gi = ((raw & g_mask) >> g_shift) as usize;
                let bi = ((raw & b_mask) >> b_shift) as usize;
                dst[x * 3] = cmap.get(ri).map(|c| c[0]).unwrap_or_else(|| scale_channel(raw, r_mask));
                dst[x * 3 + 1] = cmap.get(gi).map(|c| c[1]).unwrap_or_else(|| scale_channel(raw, g_mask));
                dst[x * 3 + 2] = cmap.get(bi).map(|c| c[2]).unwrap_or_else(|| scale_channel(raw, b_mask));
            } else if visual_class < 4 && (raw as usize) < cmap.len() {
                let c = cmap[raw as usize];
                dst[x * 3] = c[0];
                dst[x * 3 + 1] = c[1];
                dst[x * 3 + 2] = c[2];
            } else {
                dst[x * 3] = scale_channel(raw, r_mask);
                dst[x * 3 + 1] = scale_channel(raw, g_mask);
                dst[x * 3 + 2] = scale_channel(raw, b_mask);
            }
        }
    }
    Ok((width, height, rgb))
}

/// Crop a sub-rectangle `(left, top, crop_w, crop_h)` out of an RGB buffer of `(src_w, src_h)`.
pub fn crop_rgb(
    src_w: u32,
    src_h: u32,
    src_rgb: &[u8],
    left: u32,
    top: u32,
    crop_w: u32,
    crop_h: u32,
) -> Result<Vec<u8>> {
    if crop_w == 0 || crop_h == 0 || left + crop_w > src_w || top + crop_h > src_h {
        bail!("Invalid crop bounds ({left},{top} {crop_w}x{crop_h}) for {src_w}x{src_h}");
    }
    let mut out = vec![0u8; (crop_w as usize) * (crop_h as usize) * 3];
    for y in 0..(crop_h as usize) {
        let src_row_off = ((top as usize + y) * (src_w as usize) + (left as usize)) * 3;
        let dst_row_off = y * (crop_w as usize) * 3;
        let row_len = (crop_w as usize) * 3;
        out[dst_row_off..dst_row_off + row_len]
            .copy_from_slice(&src_rgb[src_row_off..src_row_off + row_len]);
    }
    Ok(out)
}

/// Composite a child window shot `(shot_w, shot_h)` located at `(win_x, win_y)` onto `canvas` covering `(left, top, width, height)`.
pub fn blit_window_onto_canvas(
    canvas: &mut [u8],
    bounds: (i32, i32, u32, u32),
    win_pos: (i32, i32),
    shot_w: u32,
    shot_h: u32,
    shot_rgb: &[u8],
) {
    let (left, top, width, height) = bounds;
    let (x, y) = win_pos;
    let sx = (left - x).max(0) as i64;
    let sy = (top - y).max(0) as i64;
    let dx = (x - left).max(0) as i64;
    let dy = (y - top).max(0) as i64;
    let cw = ((shot_w as i64) - sx).min((width as i64) - dx);
    let ch = ((shot_h as i64) - sy).min((height as i64) - dy);
    if cw <= 0 || ch <= 0 {
        return;
    }
    let cw = cw as usize;
    let ch = ch as usize;
    for row in 0..ch {
        let s_off = (((sy as usize) + row) * (shot_w as usize) + (sx as usize)) * 3;
        let d_off = (((dy as usize) + row) * (width as usize) + (dx as usize)) * 3;
        let len = cw * 3;
        if s_off + len <= shot_rgb.len() && d_off + len <= canvas.len() {
            canvas[d_off..d_off + len].copy_from_slice(&shot_rgb[s_off..s_off + len]);
        }
    }
}

/// Parse a GVariant string array as printed by `gsettings get` (e.g. `['a.desktop', 'b.desktop']` or `@as []`).
pub fn parse_gvariant_strv(text: &str) -> Result<Vec<String>> {
    let trimmed = text.trim();
    if trimmed == "@as []" || trimmed == "[]" {
        return Ok(Vec::new());
    }
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .with_context(|| format!("Unexpected GVariant string list: {trimmed}"))?;

    let mut items = Vec::new();
    let mut chars = inner.chars().peekable();
    while let Some(&ch) = chars.peek() {
        if ch.is_whitespace() || ch == ',' {
            chars.next();
            continue;
        }
        if ch != '\'' && ch != '"' {
            bail!("Unexpected token '{ch}' in GVariant string list");
        }
        let quote = ch;
        chars.next();
        let mut s = String::new();
        let mut closed = false;
        while let Some(c) = chars.next() {
            if c == '\\' {
                if let Some(esc) = chars.next() {
                    s.push(esc);
                }
            } else if c == quote {
                closed = true;
                break;
            } else {
                s.push(c);
            }
        }
        if !closed {
            bail!("Unterminated string literal in GVariant string list");
        }
        items.push(s);
    }
    Ok(items)
}

/// Format a `Vec<String>` as a GVariant string array accepted by `gsettings set`.
pub fn format_gvariant_strv(items: &[String]) -> String {
    if items.is_empty() {
        return "@as []".to_string();
    }
    let parts: Vec<String> = items
        .iter()
        .map(|s| {
            let escaped = s.replace('\\', "\\\\").replace('\'', "\\'");
            format!("'{escaped}'")
        })
        .collect();
    format!("[{}]", parts.join(", "))
}

/// Compute updated GNOME dock `favorite-apps`, migrating `polystrata.desktop` -> `ai.polystrata.desktop.desktop`
/// and respecting a previous manual unpin when `has_v1_marker` is true.
pub fn compute_target_favorites(favorites: &[String], has_v1_marker: bool) -> Vec<String> {
    let mut target = Vec::with_capacity(favorites.len() + 1);
    let mut found = false;
    for item in favorites {
        if item == DESKTOP_ID || item == LEGACY_DESKTOP_ID {
            if !found {
                target.push(DESKTOP_ID.to_string());
                found = true;
            }
        } else {
            target.push(item.clone());
        }
    }
    if !found && !has_v1_marker {
        target.push(DESKTOP_ID.to_string());
    }
    target
}

// ============================================================================
// Linux Runtime Implementation (`polystrata-preview` & `dock-pin`)
// ============================================================================

#[cfg(target_os = "linux")]
mod imp {
    use super::*;
    use std::env;
    use std::fs::{self, File, OpenOptions};
    use std::os::unix::fs::{DirBuilderExt, FileTypeExt, OpenOptionsExt, PermissionsExt};
    use std::os::unix::process::CommandExt;
    use std::path::{Path, PathBuf};
    use std::process::{Child, Command, Stdio};
    use std::thread;
    use std::time::{Duration, Instant};

    use rand::Rng;
    use regex::Regex;
    use serde_json::json;
    use strata_core::paths::FileLock;

    struct PrivateDirGuard(PathBuf);

    impl PrivateDirGuard {
        fn create(prefix: &str) -> Result<Self> {
            let mut rng = rand::thread_rng();
            for _ in 0..64 {
                let suffix: String = (0..8)
                    .map(|_| {
                        const CHARS: &[u8] =
                            b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
                        CHARS[rng.gen_range(0..CHARS.len())] as char
                    })
                    .collect();
                let path = PathBuf::from(format!("/tmp/{prefix}{suffix}"));
                match fs::DirBuilder::new().mode(0o700).create(&path) {
                    Ok(()) => {
                        let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o700));
                        return Ok(Self(path));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(e) => return Err(e).context("Failed to create private runtime dir"),
                }
            }
            bail!("Could not allocate unique private runtime directory in /tmp");
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for PrivateDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct ProcessGroupGuard {
        child: Child,
    }

    impl Drop for ProcessGroupGuard {
        fn drop(&mut self) {
            let pid = self.child.id() as i32;
            for sig in [libc::SIGTERM, libc::SIGKILL] {
                let rc = unsafe { libc::kill(-pid, sig) };
                if rc != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
                    break;
                }
                let deadline = Instant::now() + Duration::from_millis(500);
                while Instant::now() < deadline {
                    if let Ok(Some(_)) = self.child.try_wait() {
                        return;
                    }
                    thread::sleep(Duration::from_millis(25));
                }
            }
            let _ = self.child.wait();
        }
    }

    fn is_executable(p: &Path) -> bool {
        fs::metadata(p)
            .map(|m| m.is_file() && (m.permissions().mode() & 0o111 != 0))
            .unwrap_or(false)
    }

    fn find_gamescope() -> Option<PathBuf> {
        if let Ok(custom) = env::var("POLYSTRATA_PREVIEW_GAMESCOPE") {
            let p = PathBuf::from(custom);
            if !p.as_os_str().is_empty() && is_executable(&p) {
                return Some(p);
            }
        }
        for cand in ["/usr/games/gamescope", "/usr/bin/gamescope"] {
            let p = PathBuf::from(cand);
            if is_executable(&p) {
                return Some(p);
            }
        }
        if let Ok(path_var) = env::var("PATH") {
            for dir in path_var.split(':') {
                if !dir.is_empty() {
                    let p = Path::new(dir).join("gamescope");
                    if is_executable(&p) {
                        return Some(p);
                    }
                }
            }
        }
        None
    }

    fn run_cmd_timeout(cmd: &mut Command, timeout: Duration) -> Result<Option<std::process::Output>> {
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = cmd.spawn()?;
        let mut stdout_pipe = child.stdout.take();
        let mut stderr_pipe = child.stderr.take();
        let out_handle = thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut r) = stdout_pipe.take() {
                let _ = std::io::Read::read_to_end(&mut r, &mut buf);
            }
            buf
        });
        let err_handle = thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut r) = stderr_pipe.take() {
                let _ = std::io::Read::read_to_end(&mut r, &mut buf);
            }
            buf
        });

        let deadline = Instant::now() + timeout;
        loop {
            if let Some(status) = child.try_wait()? {
                let stdout = out_handle.join().unwrap_or_default();
                let stderr = err_handle.join().unwrap_or_default();
                return Ok(Some(std::process::Output {
                    status,
                    stdout,
                    stderr,
                }));
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                return Ok(None);
            }
            thread::sleep(Duration::from_millis(15));
        }
    }

    fn apply_isolated_x11_env(cmd: &mut Command, runtime: &Path) {
        cmd.env_remove("DISPLAY")
            .env_remove("WAYLAND_DISPLAY")
            .env_remove("WAYLAND_SOCKET")
            .env_remove("DBUS_SESSION_BUS_ADDRESS")
            .env("XDG_RUNTIME_DIR", runtime)
            .env("XDG_SESSION_TYPE", "x11")
            .env("GDK_BACKEND", "x11")
            .env("QT_QPA_PLATFORM", "xcb")
            .env("SDL_VIDEODRIVER", "x11")
            .env("GIO_USE_VFS", "local")
            .env("GSETTINGS_BACKEND", "memory")
            .env("NO_AT_BRIDGE", "1");
    }

    fn shell_quote(s: &str) -> String {
        format!("'{}'", s.replace('\'', "'\\''"))
    }

    pub fn run_preview_outer(raw_args: &[String], _opts: &PreviewOptions) -> Result<i32> {
        let runtime = PrivateDirGuard::create("polystrata-display.")?;
        let self_exe = env::current_exe().context("Could not resolve polystrata-rs binary path")?;
        let backend = env::var("POLYSTRATA_PREVIEW_BACKEND").unwrap_or_else(|_| "auto".to_string());

        let mut forwarded = Vec::with_capacity(raw_args.len() + 3);
        forwarded.push("preview".to_string());
        forwarded.push("--__inner".to_string());
        forwarded.push(runtime.path().to_string_lossy().into_owned());
        forwarded.extend_from_slice(raw_args);

        if backend == "auto" || backend == "gamescope" {
            if let Some(gamescope_bin) = find_gamescope() {
                let inner_sh = runtime.path().join("run-inner.sh");
                let quoted_cmd: String = std::iter::once(self_exe.to_string_lossy().into_owned())
                    .chain(forwarded.iter().cloned())
                    .map(|a| shell_quote(&a))
                    .collect::<Vec<_>>()
                    .join(" ");
                let rt_q = shell_quote(&runtime.path().to_string_lossy());
                let script = format!(
                    "#!/bin/sh\n\
                     unset WAYLAND_DISPLAY WAYLAND_SOCKET DBUS_SESSION_BUS_ADDRESS\n\
                     export XDG_SESSION_TYPE=x11 GDK_BACKEND=x11 QT_QPA_PLATFORM=xcb SDL_VIDEODRIVER=x11\n\
                     export GIO_USE_VFS=local GSETTINGS_BACKEND=memory NO_AT_BRIDGE=1\n\
                     set +e\n\
                     touch {rt_q}/started\n\
                     /usr/bin/dbus-run-session -- {quoted_cmd} >{rt_q}/stdout 2>{rt_q}/stderr\n\
                     printf '%s\\n' \"$?\" > {rt_q}/rc\n"
                );
                fs::write(&inner_sh, script)?;
                fs::set_permissions(&inner_sh, fs::Permissions::from_mode(0o700))?;

                let comp_log = File::create(runtime.path().join("compositor.log"))?;
                let comp_err = comp_log.try_clone()?;
                let mut gs = Command::new(&gamescope_bin);
                apply_isolated_x11_env(&mut gs, runtime.path());
                gs.args([
                    "--backend",
                    "headless",
                    "-W",
                    "1600",
                    "-H",
                    "1000",
                    "-w",
                    "1600",
                    "-h",
                    "1000",
                    "--",
                    "/bin/sh",
                ])
                .arg(&inner_sh)
                .stdin(Stdio::null())
                .stdout(Stdio::from(comp_log))
                .stderr(Stdio::from(comp_err));

                let _ = gs.status();
                let rc_path = runtime.path().join("rc");
                if rc_path.is_file() {
                    if let Ok(err_bytes) = fs::read(runtime.path().join("stderr")) {
                        if !err_bytes.is_empty() {
                            let _ = std::io::stderr().write_all(&err_bytes);
                        }
                    }
                    if let Ok(out_bytes) = fs::read(runtime.path().join("stdout")) {
                        if !out_bytes.is_empty() {
                            let _ = std::io::stdout().write_all(&out_bytes);
                        }
                    }
                    let rc = fs::read_to_string(&rc_path)
                        .unwrap_or_default()
                        .trim()
                        .parse::<i32>()
                        .unwrap_or(1);
                    return Ok(rc);
                }
                if backend == "gamescope" || runtime.path().join("started").exists() {
                    if let Ok(clog) = fs::read(runtime.path().join("compositor.log")) {
                        if !clog.is_empty() {
                            let _ = std::io::stderr().write_all(&clog);
                        }
                    }
                    eprintln!("Could not start headless gamescope display.");
                    return Ok(1);
                }
            } else if backend == "gamescope" {
                eprintln!("gamescope is not installed.");
                return Ok(1);
            }
        }

        // Software-only Xvfb fallback when gamescope/DRI3 is unavailable.
        let mut xvfb = Command::new("/usr/bin/xvfb-run");
        apply_isolated_x11_env(&mut xvfb, runtime.path());
        let hextk_gpu = env::var("HEXTK_GPU").unwrap_or_else(|_| "cpu".to_string());
        xvfb.env("GSK_RENDERER", "cairo")
            .env("LIBGL_ALWAYS_SOFTWARE", "1")
            .env("HEXTK_GPU", hextk_gpu)
            .args([
                "-a",
                "-s",
                "-screen 0 1600x1000x24 -nolisten tcp",
                "/usr/bin/dbus-run-session",
                "--",
            ])
            .arg(&self_exe)
            .args(&forwarded);

        let status = xvfb
            .status()
            .context("Failed to execute /usr/bin/xvfb-run")?;
        Ok(status.code().unwrap_or(1))
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct VisibleWindow {
        xid: u64,
        x: i32,
        y: i32,
        w: u32,
        h: u32,
    }

    fn xwininfo_query(args: &[&str]) -> Result<Option<String>> {
        let mut cmd = Command::new("/usr/bin/xwininfo");
        cmd.args(args).env("LC_ALL", "C");
        let Some(out) = run_cmd_timeout(&mut cmd, Duration::from_secs(2))? else {
            return Ok(None);
        };
        if !out.status.success() {
            return Ok(None);
        }
        Ok(Some(String::from_utf8_lossy(&out.stdout).into_owned()))
    }

    fn parse_geom_fields(info: &str) -> Option<(i32, i32, u32, u32)> {
        let mut ax: Option<i32> = None;
        let mut ay: Option<i32> = None;
        let mut w: Option<u32> = None;
        let mut h: Option<u32> = None;
        for line in info.lines() {
            let t = line.trim();
            if let Some(v) = t.strip_prefix("Absolute upper-left X:") {
                ax = v.trim().parse().ok();
            } else if let Some(v) = t.strip_prefix("Absolute upper-left Y:") {
                ay = v.trim().parse().ok();
            } else if let Some(v) = t.strip_prefix("Width:") {
                w = v.trim().parse().ok();
            } else if let Some(v) = t.strip_prefix("Height:") {
                h = v.trim().parse().ok();
            }
        }
        Some((ax?, ay?, w?, h?))
    }

    fn query_root_dimensions() -> Result<(u32, u32)> {
        let Some(info) = xwininfo_query(&["-root"])? else {
            bail!("Could not open the private X11 display.");
        };
        let (_, _, w, h) =
            parse_geom_fields(&info).context("Could not read private X11 root dimensions.")?;
        if w == 0 || h == 0 {
            bail!("Invalid private X11 root dimensions.");
        }
        Ok((w, h))
    }

    fn visible_windows(
        root_w: u32,
        root_h: u32,
    ) -> Result<Option<(Vec<VisibleWindow>, (i32, i32, u32, u32))>> {
        let Some(tree) = xwininfo_query(&["-root", "-children"])? else {
            return Ok(None);
        };
        let re_xid = Regex::new(r"(?m)^\s+(0x[0-9a-fA-F]+)\s")?;
        let xids: Vec<String> = re_xid
            .captures_iter(&tree)
            .filter_map(|c| c.get(1).map(|m| m.as_str().to_string()))
            .collect();

        let mut windows = Vec::new();
        // xwininfo lists topmost first; composite back to front.
        for xid_str in xids.into_iter().rev() {
            let Some(info) = xwininfo_query(&["-id", &xid_str])? else {
                continue;
            };
            if !info.contains("Map State: IsViewable") || !info.contains("Class: InputOutput") {
                continue;
            }
            let Some((x, y, w, h)) = parse_geom_fields(&info) else {
                continue;
            };
            if w >= 16 && h >= 16 {
                let Ok(xid) = u64::from_str_radix(xid_str.trim_start_matches("0x"), 16) else {
                    continue;
                };
                windows.push(VisibleWindow { xid, x, y, w, h });
            }
        }
        if windows.is_empty() {
            return Ok(None);
        }
        let left = windows.iter().map(|w| w.x).min().unwrap_or(0).max(0);
        let top = windows.iter().map(|w| w.y).min().unwrap_or(0).max(0);
        let right = windows
            .iter()
            .map(|w| w.x.saturating_add(w.w as i32))
            .max()
            .unwrap_or(0)
            .min(root_w as i32);
        let bottom = windows
            .iter()
            .map(|w| w.y.saturating_add(w.h as i32))
            .max()
            .unwrap_or(0)
            .min(root_h as i32);
        if right > left && bottom > top {
            let bounds = (left, top, (right - left) as u32, (bottom - top) as u32);
            Ok(Some((windows, bounds)))
        } else {
            Ok(None)
        }
    }

    fn grab_xwd_target(args: &[&str]) -> Option<(u32, u32, Vec<u8>)> {
        let mut cmd = Command::new("/usr/bin/xwd");
        cmd.arg("-silent").args(args).env("LC_ALL", "C");
        let out = run_cmd_timeout(&mut cmd, Duration::from_secs(2)).ok()??;
        if !out.status.success() || out.stdout.is_empty() {
            return None;
        }
        decode_xwd_rgb(&out.stdout).ok()
    }

    fn grab_windows_x11(
        windows: &[VisibleWindow],
        bounds: (i32, i32, u32, u32),
    ) -> Option<(u32, u32, Vec<u8>)> {
        let (left, top, width, height) = bounds;
        if windows.len() == 1 {
            let win = &windows[0];
            if win.x == left && win.y == top && win.w == width && win.h == height {
                let id_arg = format!("0x{:x}", win.xid);
                if let Some((w, h, rgb)) = grab_xwd_target(&["-id", &id_arg]) {
                    if w == width && h == height && is_non_blank_rgb(w, h, &rgb) {
                        return Some((w, h, rgb));
                    }
                }
            }
        }

        let mut canvas = vec![0u8; (width as usize) * (height as usize) * 3];
        let mut complete = true;
        for win in windows {
            let id_arg = format!("0x{:x}", win.xid);
            let Some((sw, sh, srgb)) = grab_xwd_target(&["-id", &id_arg]) else {
                complete = false;
                break;
            };
            blit_window_onto_canvas(&mut canvas, bounds, (win.x, win.y), sw, sh, &srgb);
        }
        if complete && is_non_blank_rgb(width, height, &canvas) {
            return Some((width, height, canvas));
        }

        if let Some((rw, rh, rrgb)) = grab_xwd_target(&["-root"]) {
            if let Ok(cropped) =
                crop_rgb(rw, rh, &rrgb, left as u32, top as u32, width, height)
            {
                if is_non_blank_rgb(width, height, &cropped) {
                    return Some((width, height, cropped));
                }
            }
        }
        None
    }

    fn cli_capture(
        runtime: &Path,
        root_w: u32,
        root_h: u32,
        bounds: (i32, i32, u32, u32),
        deadline: Instant,
    ) -> Option<(u32, u32, Vec<u8>)> {
        let (left, top, width, height) = bounds;
        let display = env::var("DISPLAY").unwrap_or_else(|_| ":0".to_string());
        let tmp = tempfile::Builder::new()
            .prefix("cli-cap-")
            .tempdir_in(runtime)
            .ok()?;
        let screen_png = tmp.path().join("screen.png");
        let screen_str = screen_png.to_string_lossy().into_owned();
        let size_str = format!("{root_w}x{root_h}");

        let candidates: [Vec<String>; 3] = [
            vec![
                "/usr/bin/import".into(),
                "-window".into(),
                "root".into(),
                screen_str.clone(),
            ],
            vec!["/usr/bin/scrot".into(), "-o".into(), screen_str.clone()],
            vec![
                "/usr/bin/ffmpeg".into(),
                "-nostdin".into(),
                "-loglevel".into(),
                "error".into(),
                "-f".into(),
                "x11grab".into(),
                "-video_size".into(),
                size_str,
                "-i".into(),
                display,
                "-frames:v".into(),
                "1".into(),
                "-threads".into(),
                "1".into(),
                "-y".into(),
                screen_str,
            ],
        ];

        for argv in &candidates {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let bin = Path::new(&argv[0]);
            if !is_executable(bin) {
                continue;
            }
            let _ = fs::remove_file(&screen_png);
            let budget = (deadline - now).min(Duration::from_secs(2));
            let mut cmd = Command::new(bin);
            cmd.args(&argv[1..]);
            if let Ok(Some(out)) = run_cmd_timeout(&mut cmd, budget) {
                if out.status.success() {
                    if let Ok(bytes) = fs::read(&screen_png) {
                        if let Ok((fw, fh, frgb)) = strata_serve_rs::vision::decode_rgb_image(&bytes)
                        {
                            if fw == root_w && fh == root_h {
                                if let Ok(cropped) = crop_rgb(
                                    fw,
                                    fh,
                                    &frgb,
                                    left as u32,
                                    top as u32,
                                    width,
                                    height,
                                ) {
                                    if is_non_blank_rgb(width, height, &cropped) {
                                        return Some((width, height, cropped));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let _ = fs::remove_file(&screen_png);
        }
        None
    }

    fn write_preview_png(png_bytes: &[u8]) -> Result<PathBuf> {
        let mut rng = rand::thread_rng();
        for _ in 0..64 {
            let suffix: String = (0..8)
                .map(|_| {
                    const CHARS: &[u8] =
                        b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
                    CHARS[rng.gen_range(0..CHARS.len())] as char
                })
                .collect();
            let path = PathBuf::from(format!("/tmp/polystrata-preview-{suffix}.png"));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&path)
            {
                Ok(mut f) => {
                    if let Err(e) = f.write_all(png_bytes) {
                        drop(f);
                        let _ = fs::remove_file(&path);
                        return Err(e.into());
                    }
                    return Ok(path);
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e).context("Failed to create preview screenshot in /tmp"),
            }
        }
        bail!("Could not create unique preview screenshot file in /tmp");
    }

    pub fn run_preview_inner(opts: &PreviewOptions, runtime_str: &str) -> Result<i32> {
        let (root_w, root_h) = query_root_dimensions()?;
        let runtime = Path::new(runtime_str);

        let mut child_cmd = Command::new(&opts.command[0]);
        child_cmd
            .args(&opts.command[1..])
            .stdin(Stdio::null())
            .stdout(Stdio::from(std::io::stderr()))
            .stderr(Stdio::inherit())
            .process_group(0);

        let child = match child_cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("Cannot launch preview: {e}");
                return Ok(1);
            }
        };
        let mut guard = ProcessGroupGuard { child };

        let deadline = Instant::now() + Duration::from_secs_f64(opts.timeout_secs);
        let wait_dur = Duration::from_secs_f64(opts.wait_secs);
        let mut next_cli = Instant::now();
        let mut previous: Option<(Vec<VisibleWindow>, (i32, i32, u32, u32))> = None;
        let mut mapped_at = Instant::now();

        while Instant::now() < deadline {
            if let Some(status) = guard.child.try_wait()? {
                let code = status.code().unwrap_or(-1);
                eprintln!(
                    "Program exited before capture (status {code}). Run the GUI executable in the foreground."
                );
                return Ok(1);
            }
            let found = visible_windows(root_w, root_h).unwrap_or(None);
            let now = Instant::now();
            if found != previous {
                previous = found.clone();
                mapped_at = now;
            }
            if let Some((ref wins, bounds)) = found {
                if now.saturating_duration_since(mapped_at) >= wait_dur {
                    let mut captured = None;
                    if opts.capture != CaptureMethod::Cli {
                        captured = grab_windows_x11(wins, bounds);
                    }
                    if captured.is_none() && opts.capture != CaptureMethod::X11 && now >= next_cli {
                        captured = cli_capture(runtime, root_w, root_h, bounds, deadline);
                        next_cli = Instant::now() + Duration::from_secs(1);
                    }
                    if let Some((cw, ch, rgb)) = captured {
                        let png = encode_png_rgb(cw, ch, &rgb)?;
                        let path = write_preview_png(&png)?;
                        println!(
                            "Captured {}x{}. Inspect with read_image: {}",
                            bounds.2,
                            bounds.3,
                            path.display()
                        );
                        return Ok(0);
                    }
                }
            }
            thread::sleep(Duration::from_millis(150));
        }

        if previous.is_some() {
            eprintln!("Window did not finish drawing or stayed blank. No screenshot saved.");
        } else {
            eprintln!("No visible window appeared on the private display. No screenshot saved.");
        }
        Ok(1)
    }

    // ========================================================================
    // GNOME Dock Pinning (`dock-pin`)
    // ========================================================================

    fn resolve_uid_account(uid: u32) -> Option<(String, String)> {
        if let Ok(passwd) = fs::read_to_string("/etc/passwd") {
            for line in passwd.lines() {
                let parts: Vec<&str> = line.split(':').collect();
                if parts.len() >= 6 && parts[2].parse::<u32>().ok() == Some(uid) {
                    return Some((parts[0].to_string(), parts[5].to_string()));
                }
            }
        }
        if let Ok(out) = Command::new("/usr/bin/getent")
            .args(["passwd", &uid.to_string()])
            .output()
        {
            if out.status.success() {
                let line = String::from_utf8_lossy(&out.stdout);
                let parts: Vec<&str> = line.trim().split(':').collect();
                if parts.len() >= 6 {
                    return Some((parts[0].to_string(), parts[5].to_string()));
                }
            }
        }
        None
    }

    fn gnome_shell_has_owner() -> bool {
        let mut cmd = Command::new("/usr/bin/gdbus");
        cmd.args([
            "call",
            "--session",
            "--dest",
            "org.freedesktop.DBus",
            "--object-path",
            "/org/freedesktop/DBus",
            "--method",
            "org.freedesktop.DBus.NameHasOwner",
            "org.gnome.Shell",
        ]);
        let Ok(Some(out)) = run_cmd_timeout(&mut cmd, Duration::from_secs(3)) else {
            return false;
        };
        out.status.success() && String::from_utf8_lossy(&out.stdout).contains("true")
    }

    fn gsettings_get_favorites() -> Option<Vec<String>> {
        let mut cmd = Command::new("/usr/bin/gsettings");
        cmd.args(["get", "org.gnome.shell", "favorite-apps"]);
        let out = run_cmd_timeout(&mut cmd, Duration::from_secs(3)).ok()??;
        if !out.status.success() {
            return None;
        }
        parse_gvariant_strv(&String::from_utf8_lossy(&out.stdout)).ok()
    }

    fn gsettings_is_writable() -> bool {
        let mut cmd = Command::new("/usr/bin/gsettings");
        cmd.args(["writable", "org.gnome.shell", "favorite-apps"]);
        let Ok(Some(out)) = run_cmd_timeout(&mut cmd, Duration::from_secs(3)) else {
            return false;
        };
        out.status.success() && String::from_utf8_lossy(&out.stdout).trim() == "true"
    }

    fn gsettings_set_favorites(items: &[String]) -> bool {
        let formatted = format_gvariant_strv(items);
        let mut cmd = Command::new("/usr/bin/gsettings");
        cmd.args(["set", "org.gnome.shell", "favorite-apps", &formatted]);
        let Ok(Some(out)) = run_cmd_timeout(&mut cmd, Duration::from_secs(3)) else {
            return false;
        };
        out.status.success()
    }

    fn pin_for_account(active_session: bool) -> Result<()> {
        if active_session && !gnome_shell_has_owner() {
            return Ok(());
        }
        // Probe schema availability before creating state directories on non-GNOME desktops.
        if gsettings_get_favorites().is_none() {
            return Ok(());
        }

        let home = strata_core::paths::home_dir();
        let state_home = env::var("XDG_STATE_HOME")
            .ok()
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .unwrap_or_else(|| home.join(".local/state"));
        let state = state_home.join("polystrata");
        fs::create_dir_all(&state)?;

        let _lock = FileLock::acquire_exclusive(&state.join(".dock-integration.lock"))?;
        let marker = state.join(DOCK_MARKER_V2);
        if marker.exists() {
            return Ok(());
        }
        let Some(favorites) = gsettings_get_favorites() else {
            return Ok(());
        };
        let has_v1 = state.join(DOCK_MARKER_V1).exists();
        let target = compute_target_favorites(&favorites, has_v1);
        if target != favorites {
            if !gsettings_is_writable() {
                return Ok(());
            }
            if !gsettings_set_favorites(&target) {
                return Ok(());
            }
            if gsettings_get_favorites().as_deref() != Some(target.as_slice()) {
                return Ok(());
            }
        }
        let payload = json!({
            "schema": 2,
            "desktop_id": DESKTOP_ID,
        });
        fs::write(&marker, format!("{}\n", serde_json::to_string(&payload)?))?;
        println!("PolyStrata dock integration completed.");
        Ok(())
    }

    fn integrate_logged_in_accounts() -> Result<()> {
        let euid = unsafe { libc::geteuid() };
        if euid != 0 {
            return pin_for_account(true);
        }
        let self_exe = env::current_exe().context("Could not resolve polystrata-rs path")?;
        let Ok(entries) = fs::read_dir("/run/user") else {
            return Ok(());
        };
        let mut runtimes: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        runtimes.sort();

        for runtime in runtimes {
            let Some(name) = runtime.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !name.chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
            let Ok(uid) = name.parse::<u32>() else {
                continue;
            };
            if uid == 0 {
                continue;
            }
            let bus = runtime.join("bus");
            let is_sock = fs::symlink_metadata(&bus)
                .map(|m| m.file_type().is_socket())
                .unwrap_or(false);
            if !is_sock {
                continue;
            }
            let Some((pw_name, pw_dir)) = resolve_uid_account(uid) else {
                continue;
            };
            let mut cmd = Command::new("/usr/sbin/runuser");
            cmd.args([
                "-u",
                &pw_name,
                "--",
                "/usr/bin/env",
                "-i",
                &format!("HOME={pw_dir}"),
                &format!("USER={pw_name}"),
                &format!("LOGNAME={pw_name}"),
                "PATH=/usr/bin:/bin",
                &format!("XDG_RUNTIME_DIR={}", runtime.display()),
                &format!("DBUS_SESSION_BUS_ADDRESS=unix:path={}", bus.display()),
            ])
            .arg(&self_exe)
            .args(["dock-pin", "--active-session"]);

            if let Ok(Some(out)) = run_cmd_timeout(&mut cmd, Duration::from_secs(15)) {
                if out.status.success() {
                    let s = String::from_utf8_lossy(&out.stdout);
                    let trimmed = s.trim();
                    if !trimmed.is_empty() {
                        println!("{trimmed}");
                    }
                }
            }
        }
        Ok(())
    }

    pub fn run_dock_pin(args: &[String]) -> Result<i32> {
        let is_install = args.iter().any(|a| a == "--install");
        let is_active = args.iter().any(|a| a == "--active-session");
        let res = if is_install {
            integrate_logged_in_accounts()
        } else {
            pin_for_account(is_active)
        };
        match res {
            Ok(()) => Ok(0),
            Err(err) => {
                eprintln!("PolyStrata dock integration deferred: {err:#}");
                Ok(1)
            }
        }
    }
}

pub fn run_preview_cli(args: &[String]) -> Result<i32> {
    let Some(opts) = parse_preview_args(args)? else {
        return Ok(0);
    };
    #[cfg(target_os = "linux")]
    {
        if let Some(ref rt) = opts.inner_runtime {
            imp::run_preview_inner(&opts, rt)
        } else {
            imp::run_preview_outer(args, &opts)
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = opts;
        bail!("polystrata-preview requires a Linux X11 host (Xvfb or gamescope)")
    }
}

pub fn run_dock_pin_cli(args: &[String]) -> Result<i32> {
    #[cfg(target_os = "linux")]
    {
        imp::run_dock_pin(args)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = args;
        Ok(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_encode_roundtrip_and_non_blank_detection() {
        let blank = vec![12u8; 4 * 3 * 3];
        assert!(!is_non_blank_rgb(4, 3, &blank));

        let mut rgb = blank.clone();
        rgb[0] = 240;
        rgb[1] = 64;
        rgb[2] = 32;
        assert!(is_non_blank_rgb(4, 3, &rgb));

        let png = encode_png_rgb(4, 3, &rgb).expect("encode_png_rgb");
        let (w, h, decoded) =
            strata_serve_rs::vision::decode_rgb_image(&png).expect("decode_rgb_image");
        assert_eq!((w, h), (4, 3));
        assert_eq!(decoded, rgb);
    }

    #[test]
    fn xwd_32bpp_truecolor_decode_and_window_composite() {
        // Construct a synthetic 3x2 32-bpp LSBFirst TrueColor XWD stream.
        let width = 3u32;
        let height = 2u32;
        let stride = 12u32;
        let mut xwd = Vec::new();
        let header_fields: [u32; 25] = [
            104,         // header_size (100 + 4-byte window name)
            7,           // XWD_FILE_VERSION
            2,           // ZPixmap
            24,          // depth
            width,       // width
            height,      // height
            0,           // xoffset
            0,           // LSBFirst
            32,          // bitmap_unit
            0,           // bitmap_bit_order
            32,          // bitmap_pad
            32,          // bits_per_pixel
            stride,      // bytes_per_line
            4,           // TrueColor
            0x00FF_0000, // red_mask
            0x0000_FF00, // green_mask
            0x0000_00FF, // blue_mask
            8,           // bits_per_rgb
            256,         // colormap_entries
            0,           // ncolors
            width,
            height,
            0,
            0,
            0,
        ];
        for v in header_fields {
            xwd.extend_from_slice(&v.to_be_bytes());
        }
        xwd.extend_from_slice(b"win\0"); // 4 bytes -> header_size = 104
        for y in 0..height {
            for x in 0..width {
                let r = (10 + x * 40) as u32;
                let g = (20 + y * 80) as u32;
                let b = 150u32;
                let px: u32 = (r << 16) | (g << 8) | b;
                xwd.extend_from_slice(&px.to_le_bytes());
            }
        }

        let (dw, dh, rgb) = decode_xwd_rgb(&xwd).expect("decode_xwd_rgb");
        assert_eq!((dw, dh), (3, 2));
        assert_eq!(&rgb[0..3], &[10, 20, 150]);
        assert_eq!(&rgb[3..6], &[50, 20, 150]);
        assert_eq!(&rgb[15..18], &[90, 100, 150]);

        let mut canvas = vec![0u8; 4 * 4 * 3];
        blit_window_onto_canvas(&mut canvas, (10, 20, 4, 4), (11, 21), dw, dh, &rgb);
        // (1,1) in canvas corresponds to (0,0) in shot -> [10, 20, 150]
        let off = (1 * 4 + 1) * 3;
        assert_eq!(&canvas[off..off + 3], &[10, 20, 150]);
    }

    #[test]
    fn gvariant_favorites_parse_format_and_dedup() {
        assert_eq!(parse_gvariant_strv("@as []").unwrap(), Vec::<String>::new());
        let parsed = parse_gvariant_strv(
            "['org.gnome.Nautilus.desktop', 'polystrata.desktop', 'firefox.desktop']",
        )
        .unwrap();
        assert_eq!(
            parsed,
            vec![
                "org.gnome.Nautilus.desktop",
                "polystrata.desktop",
                "firefox.desktop"
            ]
        );

        let migrated = compute_target_favorites(&parsed, false);
        assert_eq!(
            migrated,
            vec![
                "org.gnome.Nautilus.desktop",
                "ai.polystrata.desktop.desktop",
                "firefox.desktop"
            ]
        );
        let formatted = format_gvariant_strv(&migrated);
        assert_eq!(parse_gvariant_strv(&formatted).unwrap(), migrated);

        // Respect manual unpin after v1 integration
        let unpinned = vec!["firefox.desktop".to_string()];
        assert_eq!(compute_target_favorites(&unpinned, true), unpinned);
        assert_eq!(
            compute_target_favorites(&unpinned, false),
            vec![
                "firefox.desktop".to_string(),
                "ai.polystrata.desktop.desktop".to_string()
            ]
        );
    }

    #[test]
    fn preview_cli_arg_validation() {
        let opts = parse_preview_args(&[
            "--wait".into(),
            "0.5".into(),
            "--timeout=10".into(),
            "--capture".into(),
            "gdk".into(),
            "--".into(),
            "/usr/bin/xclock".into(),
            "-digital".into(),
        ])
        .unwrap()
        .unwrap();
        assert_eq!(opts.wait_secs, 0.5);
        assert_eq!(opts.timeout_secs, 10.0);
        assert_eq!(opts.capture, CaptureMethod::X11);
        assert_eq!(opts.command, vec!["/usr/bin/xclock", "-digital"]);

        // wait >= timeout must error
        assert!(parse_preview_args(&[
            "--wait".into(),
            "15".into(),
            "--timeout".into(),
            "10".into(),
            "xclock".into()
        ])
        .is_err());
    }
}
