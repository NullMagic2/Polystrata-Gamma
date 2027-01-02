//! Multimodal image loading, RFC 4648 Base64 codec, SHA-256 `img_keys`, private RAII temp
//! staging, Maya-L embedded `--mmproj` + `MMI1` RGB/grid encoder, and external `strata-vision` /
//! `strata-vision-muse` subprocess driver.
//! Port of `serve/nemochonk_vision.py` and `Vision` in `serve/server.py`.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use strata_core::paths::private_mkdir;
use strata_core::tokenizer::Tokenizer;
use tempfile::TempDir;

pub const IMAGE_URL_MAX_BYTES: usize = 50 * 1024 * 1024;

// ============================================================================
// RFC 4648 Standard & URL-Safe Base64 Codec (zero external base64 crate needed)
// ============================================================================

const B64_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn base64_encode(input: &[u8]) -> String {
    let mut out = Vec::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_ALPHABET[((n >> 18) & 63) as usize]);
        out.push(B64_ALPHABET[((n >> 12) & 63) as usize]);
        if chunk.len() > 1 {
            out.push(B64_ALPHABET[((n >> 6) & 63) as usize]);
        } else {
            out.push(b'=');
        }
        if chunk.len() > 2 {
            out.push(B64_ALPHABET[(n & 63) as usize]);
        } else {
            out.push(b'=');
        }
    }
    String::from_utf8(out).unwrap_or_default()
}

pub fn base64_decode(input: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut acc = 0u32;
    let mut bits = 0u32;
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            break;
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => bail!("Invalid base64 byte: 0x{b:02x}"),
        };
        acc = (acc << 6) | (val as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((acc >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

// ============================================================================
// Image Source Extraction, SHA-256 `img_keys`, and RAII Private Temp Staging
// ============================================================================

/// Compute the 32-hex-char SHA-256 digest key used by PolyStrata vision caches and `img_keys=`.
pub fn sha256_img_key(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let hex_full = hex::encode(hasher.finalize());
    hex_full[..32].to_string()
}

fn is_network_unc_path(path: &str) -> bool {
    path.starts_with("\\\\") || path.starts_with("//")
}

/// Load raw image bytes from a `data:image/...;base64,...` URI, `file://...` URI, local file path,
/// or (when `!offline`) `http(s)://` URL.
pub async fn load_image_source(source: &str, offline: bool) -> Result<Vec<u8>> {
    let trimmed = source.trim();
    if trimmed.is_empty() {
        bail!("Empty image source");
    }
    if let Some(after_data) = trimmed.strip_prefix("data:") {
        let Some((_, payload)) = after_data.split_once(',') else {
            bail!("the image's data: URL is missing a comma separator");
        };
        let bytes = base64_decode(payload)
            .with_context(|| "the image's data: URL could not be base64-decoded")?;
        if bytes.is_empty() {
            bail!("the image's data: URL decoded to 0 bytes");
        }
        return Ok(bytes);
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        if offline {
            bail!("offline mode cannot download an image URL; send a data: image instead");
        }
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(60))
            .user_agent("strata")
            .build()?;
        let resp = client
            .get(trimmed)
            .send()
            .await
            .with_context(|| format!("the image URL could not be read: {trimmed}"))?;
        if !resp.status().is_success() {
            bail!("the image URL returned HTTP {}", resp.status());
        }
        if let Some(cl) = resp.content_length() {
            if cl as usize > IMAGE_URL_MAX_BYTES {
                bail!("the image URL's file is over 50 MiB");
            }
        }
        let bytes = resp.bytes().await?;
        if bytes.len() > IMAGE_URL_MAX_BYTES {
            bail!("the image URL's file is over 50 MiB");
        }
        return Ok(bytes.to_vec());
    }

    let path_str = if let Some(rest) = trimmed.strip_prefix("file://") {
        let host_end = rest.find(['/', '\\']).unwrap_or(rest.len());
        let host = &rest[..host_end];
        if !host.is_empty()
            && !host.eq_ignore_ascii_case("localhost")
            && !(host.len() == 2 && host.as_bytes()[1] == b':')
        {
            bail!(
                "an image file must be on this computer: network paths (file://{host}/...) are not read"
            );
        }
        if host.eq_ignore_ascii_case("localhost") {
            &rest[host_end..]
        } else {
            rest
        }
    } else {
        trimmed
    };

    if is_network_unc_path(path_str) {
        bail!("an image file must be on this computer: network paths (\\\\host\\share, //host/share) are not read");
    }
    let p = Path::new(path_str);
    if !p.is_file() {
        bail!("an image must be a data: URL, an http(s) URL or an existing local file path");
    }
    let meta = fs::metadata(p)?;
    if meta.len() as usize > IMAGE_URL_MAX_BYTES {
        bail!("the image file is over 50 MiB");
    }
    Ok(fs::read(p)?)
}

/// RAII wrapper for a temporary embeddings or staged image file that removes the file on `Drop`.
#[derive(Debug)]
pub struct StagedVisionFile {
    pub path: PathBuf,
    pub pad_token: Option<i32>,
    pub img_keys: Vec<String>,
}

impl Drop for StagedVisionFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Stage raw decoded images into a private temporary directory (RAII cleaned up on drop)
/// and return `(TempDir, Vec<(PathBuf, img_key_32hex)>)`.
pub fn stage_decoded_images(images: &[Vec<u8>]) -> Result<(TempDir, Vec<(PathBuf, String)>)> {
    let dir = tempfile::Builder::new()
        .prefix("strata-img-")
        .tempdir()?;
    private_mkdir(dir.path())?;
    let mut staged = Vec::with_capacity(images.len());
    for (idx, bytes) in images.iter().enumerate() {
        let key = sha256_img_key(bytes);
        let ext = sniff_image_ext(bytes);
        let file_path = dir.path().join(format!("{idx}_{key}.{ext}"));
        fs::write(&file_path, bytes)?;
        staged.push((file_path, key));
    }
    Ok((dir, staged))
}

fn sniff_image_ext(data: &[u8]) -> &'static str {
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        "png"
    } else if data.starts_with(b"\xff\xd8\xff") {
        "jpg"
    } else if data.starts_with(b"BM") {
        "bmp"
    } else if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
        "gif"
    } else if data.starts_with(b"RIFF") && data.len() >= 12 && &data[8..12] == b"WEBP" {
        "webp"
    } else {
        "img"
    }
}

/// Fast header dimension reader `(width, height)` for PNG, GIF, BMP, and JPEG.
pub fn image_dimensions_fast(data: &[u8]) -> Option<(u32, u32)> {
    if data.len() >= 24 && data.starts_with(b"\x89PNG\r\n\x1a\n") && &data[12..16] == b"IHDR" {
        let w = u32::from_be_bytes(data[16..20].try_into().ok()?);
        let h = u32::from_be_bytes(data[20..24].try_into().ok()?);
        if w > 0 && h > 0 {
            return Some((w, h));
        }
    }
    if data.len() >= 10 && (data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a")) {
        let w = u16::from_le_bytes([data[6], data[7]]) as u32;
        let h = u16::from_le_bytes([data[8], data[9]]) as u32;
        if w > 0 && h > 0 {
            return Some((w, h));
        }
    }
    if data.len() >= 26 && data.starts_with(b"BM") {
        let w = i32::from_le_bytes(data[18..22].try_into().ok()?).unsigned_abs();
        let h = i32::from_le_bytes(data[22..26].try_into().ok()?).unsigned_abs();
        if w > 0 && h > 0 {
            return Some((w, h));
        }
    }
    if data.len() >= 4 && data.starts_with(b"\xff\xd8") {
        let mut pos = 2usize;
        while pos < data.len() {
            while pos < data.len() && data[pos] == 0xFF {
                pos += 1;
            }
            if pos >= data.len() {
                break;
            }
            let marker = data[pos];
            pos += 1;
            if marker == 0xD9 || marker == 0xDA || marker == 0x00 {
                break;
            }
            if (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
                continue;
            }
            if pos + 2 > data.len() {
                break;
            }
            let seg_len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
            if seg_len < 2 || pos + seg_len > data.len() {
                break;
            }
            if matches!(
                marker,
                0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
            ) && seg_len >= 7
            {
                let h = u16::from_be_bytes([data[pos + 3], data[pos + 4]]) as u32;
                let w = u16::from_be_bytes([data[pos + 5], data[pos + 6]]) as u32;
                if w > 0 && h > 0 {
                    return Some((w, h));
                }
            }
            pos += seg_len;
        }
    }
    None
}

// ============================================================================
// Pure-Rust RGB Decoder (PNG w/ RFC 1950/1951 Inflate, BMP, PPM + ffmpeg fallback)
// ============================================================================

/// Decode an image buffer into `(width, height, rgb_bytes)` where `rgb_bytes.len() == width * height * 3`.
/// Supports PNG (8-bit RGB/RGBA/Grayscale/Grayscale+Alpha/Palette), 24/32-bit BMP, binary PPM (P6)
/// natively in pure safe Rust, with an optional `ffmpeg` subprocess fallback for JPEG/WebP on Linux.
pub fn decode_rgb_image(data: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        return decode_png_rgb(data);
    }
    if data.starts_with(b"BM") {
        return decode_bmp_rgb(data);
    }
    if data.starts_with(b"P6") {
        return decode_ppm_rgb(data);
    }
    if let Some((w, h)) = image_dimensions_fast(data) {
        if let Ok(rgb) = decode_via_ffmpeg(data, w, h) {
            return Ok((w, h, rgb));
        }
    }
    bail!("Unsupported image format for in-process RGB decoding (send PNG, BMP, PPM, or install ffmpeg for JPEG/WebP)")
}

fn decode_ppm_rgb(data: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    let mut i = 2usize;
    let next_token = |buf: &[u8], pos: &mut usize| -> Option<usize> {
        while *pos < buf.len() {
            if buf[*pos] == b'#' {
                while *pos < buf.len() && buf[*pos] != b'\n' {
                    *pos += 1;
                }
            } else if buf[*pos].is_ascii_whitespace() {
                *pos += 1;
            } else {
                break;
            }
        }
        let start = *pos;
        while *pos < buf.len() && buf[*pos].is_ascii_digit() {
            *pos += 1;
        }
        if *pos == start {
            return None;
        }
        std::str::from_utf8(&buf[start..*pos]).ok()?.parse().ok()
    };
    let w = next_token(data, &mut i).context("Invalid PPM width")? as u32;
    let h = next_token(data, &mut i).context("Invalid PPM height")? as u32;
    let maxv = next_token(data, &mut i).context("Invalid PPM maxval")?;
    if maxv != 255 || i >= data.len() {
        bail!("Unsupported PPM maxval {maxv}");
    }
    i += 1; // single whitespace byte after maxval
    let needed = (w as usize)
        .checked_mul(h as usize)
        .and_then(|n| n.checked_mul(3))
        .context("PPM dimensions overflow")?;
    if data.len() < i + needed {
        bail!("Truncated PPM pixel payload");
    }
    Ok((w, h, data[i..i + needed].to_vec()))
}

fn decode_bmp_rgb(data: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    if data.len() < 54 {
        bail!("Truncated BMP header");
    }
    let pixel_offset = u32::from_le_bytes(data[10..14].try_into().unwrap()) as usize;
    let width_i = i32::from_le_bytes(data[18..22].try_into().unwrap());
    let height_i = i32::from_le_bytes(data[22..26].try_into().unwrap());
    let bpp = u16::from_le_bytes([data[28], data[29]]);
    let compression = u32::from_le_bytes(data[30..34].try_into().unwrap());
    if width_i <= 0 || height_i == 0 {
        bail!("Invalid BMP dimensions");
    }
    if compression != 0 || !matches!(bpp, 24 | 32) {
        bail!("Unsupported BMP bpp={bpp} compression={compression}");
    }
    let w = width_i as usize;
    let h = height_i.unsigned_abs() as usize;
    let top_down = height_i < 0;
    let bytes_per_px = (bpp / 8) as usize;
    let row_stride = (w * bytes_per_px).div_ceil(4) * 4;
    if data.len() < pixel_offset + row_stride * h {
        bail!("Truncated BMP pixel array");
    }

    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        let src_y = if top_down { y } else { h - 1 - y };
        let row = &data[pixel_offset + src_y * row_stride..];
        let dst_row = &mut rgb[y * w * 3..(y + 1) * w * 3];
        for x in 0..w {
            let b = row[x * bytes_per_px];
            let g = row[x * bytes_per_px + 1];
            let r = row[x * bytes_per_px + 2];
            if bytes_per_px == 4 {
                let a = row[x * bytes_per_px + 3] as u32;
                dst_row[x * 3] = (((r as u32) * a + 255 * (255 - a) + 127) / 255) as u8;
                dst_row[x * 3 + 1] = (((g as u32) * a + 255 * (255 - a) + 127) / 255) as u8;
                dst_row[x * 3 + 2] = (((b as u32) * a + 255 * (255 - a) + 127) / 255) as u8;
            } else {
                dst_row[x * 3] = r;
                dst_row[x * 3 + 1] = g;
                dst_row[x * 3 + 2] = b;
            }
        }
    }
    Ok((w as u32, h as u32, rgb))
}

fn decode_png_rgb(data: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    if data.len() < 33 {
        bail!("Truncated PNG");
    }
    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut plte: Vec<[u8; 3]> = Vec::new();
    let mut idat = Vec::new();

    while pos + 8 <= data.len() {
        let len = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        let ctype = &data[pos + 4..pos + 8];
        if pos + 12 + len > data.len() {
            bail!("Truncated PNG chunk");
        }
        let chunk = &data[pos + 8..pos + 8 + len];
        pos += 12 + len;
        match ctype {
            b"IHDR" => {
                if len < 13 {
                    bail!("Invalid PNG IHDR");
                }
                width = u32::from_be_bytes(chunk[0..4].try_into().unwrap());
                height = u32::from_be_bytes(chunk[4..8].try_into().unwrap());
                bit_depth = chunk[8];
                color_type = chunk[9];
                interlace = chunk[12];
            }
            b"PLTE" => {
                for rgb in chunk.chunks_exact(3) {
                    plte.push([rgb[0], rgb[1], rgb[2]]);
                }
            }
            b"IDAT" => idat.extend_from_slice(chunk),
            b"IEND" => break,
            _ => {}
        }
    }

    if width == 0 || height == 0 {
        bail!("PNG missing IHDR dimensions");
    }
    if bit_depth != 8 || interlace != 0 {
        bail!("Unsupported PNG bit_depth={bit_depth} interlace={interlace}");
    }
    let bpp: usize = match color_type {
        0 => 1, // Grayscale
        2 => 3, // RGB
        3 => 1, // Indexed PLTE
        4 => 2, // Grayscale + Alpha
        6 => 4, // RGBA
        _ => bail!("Unsupported PNG color_type={color_type}"),
    };

    let raw = zlib_decompress(&idat)?;
    let w = width as usize;
    let h = height as usize;
    let stride = w * bpp;
    let expected_raw = h
        .checked_mul(stride + 1)
        .context("PNG size overflow")?;
    if raw.len() < expected_raw {
        bail!("Truncated PNG decompressed scanlines");
    }

    let mut prev_row = vec![0u8; stride];
    let mut cur_row = vec![0u8; stride];
    let mut rgb = vec![0u8; w * h * 3];

    for y in 0..h {
        let filter = raw[y * (stride + 1)];
        let src = &raw[y * (stride + 1) + 1..(y + 1) * (stride + 1)];
        for i in 0..stride {
            let left = if i >= bpp { cur_row[i - bpp] } else { 0 };
            let up = prev_row[i];
            let up_left = if i >= bpp { prev_row[i - bpp] } else { 0 };
            cur_row[i] = match filter {
                0 => src[i],
                1 => src[i].wrapping_add(left),
                2 => src[i].wrapping_add(up),
                3 => src[i].wrapping_add((((left as u16) + (up as u16)) / 2) as u8),
                4 => src[i].wrapping_add(paeth_predictor(left, up, up_left)),
                _ => bail!("Invalid PNG filter type {filter}"),
            };
        }
        let dst = &mut rgb[y * w * 3..(y + 1) * w * 3];
        for x in 0..w {
            match color_type {
                2 => {
                    dst[x * 3] = cur_row[x * 3];
                    dst[x * 3 + 1] = cur_row[x * 3 + 1];
                    dst[x * 3 + 2] = cur_row[x * 3 + 2];
                }
                6 => {
                    let r = cur_row[x * 4] as u32;
                    let g = cur_row[x * 4 + 1] as u32;
                    let b = cur_row[x * 4 + 2] as u32;
                    let a = cur_row[x * 4 + 3] as u32;
                    dst[x * 3] = ((r * a + 255 * (255 - a) + 127) / 255) as u8;
                    dst[x * 3 + 1] = ((g * a + 255 * (255 - a) + 127) / 255) as u8;
                    dst[x * 3 + 2] = ((b * a + 255 * (255 - a) + 127) / 255) as u8;
                }
                0 => {
                    let v = cur_row[x];
                    dst[x * 3] = v;
                    dst[x * 3 + 1] = v;
                    dst[x * 3 + 2] = v;
                }
                4 => {
                    let v = cur_row[x * 2] as u32;
                    let a = cur_row[x * 2 + 1] as u32;
                    let c = ((v * a + 255 * (255 - a) + 127) / 255) as u8;
                    dst[x * 3] = c;
                    dst[x * 3 + 1] = c;
                    dst[x * 3 + 2] = c;
                }
                3 => {
                    let idx = cur_row[x] as usize;
                    let p = plte.get(idx).copied().unwrap_or([0, 0, 0]);
                    dst[x * 3] = p[0];
                    dst[x * 3 + 1] = p[1];
                    dst[x * 3 + 2] = p[2];
                }
                _ => {}
            }
        }
        std::mem::swap(&mut prev_row, &mut cur_row);
    }
    Ok((width, height, rgb))
}

fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let p = (a as i32) + (b as i32) - (c as i32);
    let pa = (p - (a as i32)).abs();
    let pb = (p - (b as i32)).abs();
    let pc = (p - (c as i32)).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Minimal RFC 1950 (zlib) + RFC 1951 (DEFLATE: uncompressed, fixed Huffman, dynamic Huffman) decoder.
fn zlib_decompress(data: &[u8]) -> Result<Vec<u8>> {
    if data.len() < 6 {
        bail!("Truncated zlib stream");
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0F) != 8 || (((cmf as u16) << 8 | (flg as u16)) % 31) != 0 {
        bail!("Invalid zlib header");
    }
    let start = if (flg & 0x20) != 0 { 6 } else { 2 };
    inflate_raw(&data[start..])
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_pos: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_pos: 0,
        }
    }

    fn read_bit(&mut self) -> Result<u32> {
        if self.byte_pos >= self.data.len() {
            bail!("Unexpected EOF in DEFLATE bitstream");
        }
        let b = (self.data[self.byte_pos] >> self.bit_pos) & 1;
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
        Ok(b as u32)
    }

    fn read_bits(&mut self, count: u8) -> Result<u32> {
        let mut v = 0u32;
        for i in 0..count {
            v |= self.read_bit()? << i;
        }
        Ok(v)
    }

    fn align_byte(&mut self) {
        if self.bit_pos != 0 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        self.align_byte();
        if self.byte_pos + n > self.data.len() {
            bail!("Unexpected EOF in uncompressed DEFLATE block");
        }
        let s = &self.data[self.byte_pos..self.byte_pos + n];
        self.byte_pos += n;
        Ok(s)
    }
}

struct HuffTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn build(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l as usize >= 16 {
                bail!("Invalid Huffman code length {l}");
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for bits in 1..16 {
            offsets[bits] = total;
            total += counts[bits];
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let idx = offsets[l as usize] as usize;
                offsets[l as usize] += 1;
                symbols[idx] = sym as u16;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for bits in 1..16 {
            code |= br.read_bit()? as i32;
            let count = self.counts[bits] as i32;
            if code - count < first {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        bail!("Invalid Huffman code in DEFLATE stream")
    }
}

fn inflate_raw(data: &[u8]) -> Result<Vec<u8>> {
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let mut br = BitReader::new(data);
    let mut out = Vec::new();
    loop {
        let bfinal = br.read_bit()?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let hdr = br.read_bytes(4)?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]) as usize;
                if (len ^ 0xFFFF) != nlen {
                    bail!("Corrupt uncompressed DEFLATE LEN/NLEN");
                }
                let raw = br.read_bytes(len)?;
                out.extend_from_slice(raw);
            }
            1 | 2 => {
                let (lit_table, dist_table) = if btype == 1 {
                    let mut ll = vec![0u8; 288];
                    ll[0..=143].fill(8);
                    ll[144..=255].fill(9);
                    ll[256..=279].fill(7);
                    ll[280..=287].fill(8);
                    let dl = vec![5u8; 32];
                    (HuffTable::build(&ll)?, HuffTable::build(&dl)?)
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_table = HuffTable::build(&cl_lens)?;
                    let mut lens = Vec::with_capacity(hlit + hdist);
                    while lens.len() < hlit + hdist {
                        let sym = cl_table.decode(&mut br)?;
                        match sym {
                            0..=15 => lens.push(sym as u8),
                            16 => {
                                let prev = *lens.last().context("Repeat without previous length")?;
                                let rep = br.read_bits(2)? as usize + 3;
                                lens.extend(std::iter::repeat(prev).take(rep));
                            }
                            17 => {
                                let rep = br.read_bits(3)? as usize + 3;
                                lens.extend(std::iter::repeat(0).take(rep));
                            }
                            18 => {
                                let rep = br.read_bits(7)? as usize + 11;
                                lens.extend(std::iter::repeat(0).take(rep));
                            }
                            _ => bail!("Invalid code-length symbol {sym}"),
                        }
                    }
                    (
                        HuffTable::build(&lens[..hlit])?,
                        HuffTable::build(&lens[hlit..hlit + hdist])?,
                    )
                };

                loop {
                    let sym = lit_table.decode(&mut br)? as usize;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let lidx = sym - 257;
                        if lidx >= LEN_BASE.len() {
                            bail!("Invalid length symbol {sym}");
                        }
                        let length = LEN_BASE[lidx] + br.read_bits(LEN_EXTRA[lidx])? as usize;
                        let dsym = dist_table.decode(&mut br)? as usize;
                        if dsym >= DIST_BASE.len() {
                            bail!("Invalid distance symbol {dsym}");
                        }
                        let dist = DIST_BASE[dsym] + br.read_bits(DIST_EXTRA[dsym])? as usize;
                        if dist == 0 || dist > out.len() {
                            bail!("DEFLATE lookback distance {dist} exceeds output {}", out.len());
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    }
                }
            }
            _ => bail!("Invalid DEFLATE block type {btype}"),
        }
        if bfinal == 1 {
            break;
        }
    }
    Ok(out)
}

fn decode_via_ffmpeg(data: &[u8], w: u32, h: u32) -> Result<Vec<u8>> {
    let dir = tempfile::Builder::new().prefix("strata-ff-").tempdir()?;
    private_mkdir(dir.path())?;
    let in_path = dir.path().join("input.img");
    fs::write(&in_path, data)?;
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(&in_path)
        .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .output()?;
    if !output.status.success() {
        bail!("ffmpeg exited with {}", output.status);
    }
    let expected = (w as usize) * (h as usize) * 3;
    if output.stdout.len() != expected {
        bail!("ffmpeg output length mismatch");
    }
    Ok(output.stdout)
}

// ============================================================================
// 1. Maya-L / NemoChonk Embedded Vision (`vision.embedded == true` & `MMI1`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MayaVisionGeometry {
    pub patch: usize,
    pub merge: usize,
    pub max_size: usize,
    pub image_token: i32,
    pub image_break: i32,
    pub image_end: i32,
}

impl Default for MayaVisionGeometry {
    fn default() -> Self {
        Self {
            patch: 14,
            merge: 2,
            max_size: 1540,
            image_token: 10,
            image_break: 12,
            image_end: 13,
        }
    }
}

impl MayaVisionGeometry {
    pub fn from_engine_info(info: &HashMap<String, Value>) -> Self {
        let mut g = Self::default();
        if let Some(v) = info.get("vision_patch").and_then(|v| v.as_i64()) {
            g.patch = v.max(1) as usize;
        }
        if let Some(v) = info.get("vision_merge").and_then(|v| v.as_i64()) {
            g.merge = v.max(1) as usize;
        }
        if let Some(v) = info.get("vision_max_size").and_then(|v| v.as_i64()) {
            g.max_size = v.max(1) as usize;
        }
        if let Some(v) = info.get("image_token").and_then(|v| v.as_i64()) {
            g.image_token = v as i32;
        }
        if let Some(v) = info.get("image_break").and_then(|v| v.as_i64()) {
            g.image_break = v as i32;
        }
        if let Some(v) = info.get("image_end").and_then(|v| v.as_i64()) {
            g.image_end = v as i32;
        }
        g
    }

    pub fn factor(&self) -> usize {
        self.patch * self.merge
    }
}

#[derive(Debug, Clone)]
pub struct MayaPicture {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
    pub nx: usize,
    pub ny: usize,
    pub img_key: String,
}

impl MayaPicture {
    pub fn tokens(&self) -> usize {
        self.ny * (self.nx + 1)
    }
}

fn round_half_to_even(x: f64) -> usize {
    let f = x.floor();
    let diff = x - f;
    let rounded = if (diff - 0.5).abs() < 1e-12 {
        let fi = f as i64;
        if fi % 2 == 0 {
            f
        } else {
            f + 1.0
        }
    } else {
        x.round()
    };
    (rounded as isize).max(1) as usize
}

/// Mistral `ImageEncoder._image_to_num_tokens` target dimensions `(new_height, new_width)`.
pub fn maya_target_size(height: u32, width: u32, g: &MayaVisionGeometry) -> Result<(usize, usize)> {
    if height == 0 || width == 0 {
        bail!("a picture needs real pixels");
    }
    let mut w = width as usize;
    let mut h = height as usize;
    let ratio = (h as f64 / g.max_size as f64).max(w as f64 / g.max_size as f64);
    if ratio > 1.0 {
        w = round_half_to_even(w as f64 / ratio);
        h = round_half_to_even(h as f64 / ratio);
    }
    let f = g.factor();
    let ncols = (w - 1) / f + 1;
    let nrows = (h - 1) / f + 1;
    Ok((nrows * f, ncols * f))
}

pub fn prepare_maya_picture(data: &[u8], g: &MayaVisionGeometry) -> Result<MayaPicture> {
    let img_key = sha256_img_key(data);
    let (w, h, rgb) = decode_rgb_image(data)?;
    let (new_h, new_w) = maya_target_size(h, w, g)?;
    let f = g.factor();
    Ok(MayaPicture {
        width: w,
        height: h,
        rgb,
        nx: new_w / f,
        ny: new_h / f,
        img_key,
    })
}

/// Expand each `[IMG]` (`g.image_token`) placeholder in `ids` to
/// `([IMG] * nx + [IMG_BREAK]) * (ny - 1) + [IMG] * nx + [IMG_END]`
/// and return `(expanded_ids, picture_token_starts)`.
pub fn expand_maya_tokens(
    ids: &[i32],
    pictures: &[MayaPicture],
    g: &MayaVisionGeometry,
) -> Result<(Vec<i32>, Vec<i64>)> {
    if g.image_token < 0 || g.image_break < 0 || g.image_end < 0 {
        bail!("this engine did not report its image token ids (INFO image_token/image_break/image_end)");
    }
    let positions: Vec<usize> = ids
        .iter()
        .enumerate()
        .filter_map(|(i, &t)| (t == g.image_token).then_some(i))
        .collect();
    if positions.len() != pictures.len() {
        bail!(
            "the prompt holds {} image placeholders and the request {} pictures",
            positions.len(),
            pictures.len()
        );
    }
    let mut out = Vec::with_capacity(ids.len() + pictures.iter().map(MayaPicture::tokens).sum::<usize>());
    let mut starts = Vec::with_capacity(pictures.len());
    let mut keep = 0usize;
    for (&pos, pic) in positions.iter().zip(pictures.iter()) {
        out.extend_from_slice(&ids[keep..pos]);
        starts.push(out.len() as i64);
        for row in 0..pic.ny {
            out.extend(std::iter::repeat(g.image_token).take(pic.nx));
            if row + 1 < pic.ny {
                out.push(g.image_break);
            } else {
                out.push(g.image_end);
            }
        }
        keep = pos + 1;
    }
    out.extend_from_slice(&ids[keep..]);
    Ok((out, starts))
}

/// Write an `MMI1` multimodal file (`<4si` `"MMI1"`, `count`, per-image `<qii` `start`, `width`, `height`, `rgb`)
/// into a private temp directory and return an RAII `StagedVisionFile`.
pub fn write_mmi1_staged(
    dir: &Path,
    pictures: &[MayaPicture],
    starts: &[i64],
    image_token: i32,
) -> Result<StagedVisionFile> {
    private_mkdir(dir)?;
    let path = dir.join(format!("mmi1-{}.mmi1", uuid::Uuid::new_v4().simple()));
    {
        let mut f = File::create(&path)?;
        f.write_all(b"MMI1")?;
        f.write_all(&(pictures.len() as i32).to_le_bytes())?;
        for (pic, &start) in pictures.iter().zip(starts.iter()) {
            f.write_all(&start.to_le_bytes())?;
            f.write_all(&(pic.width as i32).to_le_bytes())?;
            f.write_all(&(pic.height as i32).to_le_bytes())?;
            f.write_all(&pic.rgb)?;
        }
        f.flush()?;
    }
    let img_keys = pictures.iter().map(|p| p.img_key[..16].to_string()).collect();
    Ok(StagedVisionFile {
        path,
        pad_token: Some(image_token),
        img_keys,
    })
}

// ============================================================================
// 2. External `strata-vision` / `strata-vision-muse` Subprocess Driver
// ============================================================================

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VisionConfig {
    #[serde(default)]
    pub embedded: bool,
    #[serde(default)]
    pub mmproj: Option<String>,
    #[serde(default)]
    pub exe: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub gpu: Option<bool>,
    #[serde(default)]
    pub threads: Option<usize>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub elastic: Option<bool>,
}

impl VisionConfig {
    pub fn from_json(v: Option<&Value>) -> Option<Self> {
        let val = v?;
        if val.is_null() || val == &Value::Bool(false) {
            return None;
        }
        serde_json::from_value(val.clone()).ok()
    }

    pub fn is_embedded_mmproj(&self) -> bool {
        self.embedded && self.mmproj.as_deref().map(|s| !s.is_empty()).unwrap_or(false)
    }

    pub fn has_external_encoder(&self) -> bool {
        !self.embedded
            && self.exe.as_deref().map(|s| !s.is_empty()).unwrap_or(false)
            && self.mmproj.as_deref().map(|s| !s.is_empty()).unwrap_or(false)
    }
}

struct VisionProc {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

/// Subprocess driver for `strata-vision` and `strata-vision-muse`.
pub struct ExternalVisionEncoder {
    cfg: VisionConfig,
    lib_dirs: Vec<PathBuf>,
    work_dir: TempDir,
    proc: Mutex<Option<VisionProc>>,
    cache: Mutex<HashMap<String, (PathBuf, usize)>>,
}

impl ExternalVisionEncoder {
    pub fn new(cfg: VisionConfig, lib_dirs: Vec<PathBuf>) -> Result<Self> {
        let work_dir = tempfile::Builder::new()
            .prefix("strata-vision-")
            .tempdir()?;
        private_mkdir(work_dir.path())?;
        Ok(Self {
            cfg,
            lib_dirs,
            work_dir,
            proc: Mutex::new(None),
            cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn work_dir(&self) -> &Path {
        self.work_dir.path()
    }

    pub fn ensure_started(&self) -> Result<()> {
        let mut guard = self.proc.lock();
        if let Some(ref mut vp) = *guard {
            if vp.child.try_wait()?.is_none() {
                return Ok(());
            }
        }
        *guard = None;

        let use_gpu = self.cfg.gpu.unwrap_or(true);
        match self.spawn_once(use_gpu) {
            Ok(vp) => {
                *guard = Some(vp);
                Ok(())
            }
            Err(gpu_err) if use_gpu => {
                // Automatic CPU fallback when GPU vision encoder lacks VRAM
                let vp = self.spawn_once(false).with_context(|| {
                    format!("vision encoder failed on GPU ({gpu_err}) and CPU fallback")
                })?;
                *guard = Some(vp);
                Ok(())
            }
            Err(err) => Err(err),
        }
    }

    fn spawn_once(&self, use_gpu: bool) -> Result<VisionProc> {
        let exe = self
            .cfg
            .exe
            .as_deref()
            .context("vision.exe is not configured")?;
        let mmproj = self
            .cfg
            .mmproj
            .as_deref()
            .context("vision.mmproj is not configured")?;

        let mut cmd = Command::new(exe);
        cmd.arg("--mmproj").arg(mmproj);
        if let Some(ref model) = self.cfg.model {
            if !model.is_empty() {
                cmd.arg("--model").arg(model);
            }
        }
        if use_gpu {
            cmd.arg("--gpu");
        }
        if let Some(t) = self.cfg.threads {
            if t > 0 {
                cmd.arg("--threads").arg(t.to_string());
            }
        }
        if let Some(mt) = self.cfg.max_tokens {
            if mt > 0 {
                cmd.arg("--max-tokens").arg(mt.to_string());
            }
        }

        if !self.lib_dirs.is_empty() {
            let var_name = if cfg!(windows) { "PATH" } else { "LD_LIBRARY_PATH" };
            let sep = if cfg!(windows) { ";" } else { ":" };
            let mut paths: Vec<String> = self
                .lib_dirs
                .iter()
                .map(|p| strata_core::paths::strip_verbatim_path(p.clone()).to_string_lossy().into_owned())
                .collect();
            if let Ok(existing) = std::env::var(var_name) {
                if !existing.is_empty() {
                    paths.push(existing);
                }
            }
            cmd.env(var_name, paths.join(sep));
        }

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(strata_core::process::win::CREATE_NO_WINDOW);
        }

        cmd.current_dir(strata_core::paths::strip_verbatim_path(self.work_dir.path().to_path_buf()))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());

        let mut child = cmd
            .spawn()
            .with_context(|| format!("Failed to spawn vision encoder {exe}"))?;
        let stdin = child.stdin.take().context("vision stdin missing")?;
        let stdout_raw = child.stdout.take().context("vision stdout missing")?;
        let mut stdout = BufReader::new(stdout_raw);

        let deadline = Instant::now() + Duration::from_secs(90);
        let mut line = String::new();
        loop {
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                bail!("vision encoder timed out waiting for READY");
            }
            line.clear();
            let n = stdout.read_line(&mut line)?;
            if n == 0 {
                let _ = child.wait();
                bail!("vision encoder exited before READY");
            }
            let trimmed = line.trim();
            if trimmed.starts_with("READY") {
                break;
            }
            if trimmed.starts_with("ERR") {
                let _ = child.kill();
                let _ = child.wait();
                bail!("vision encoder error: {trimmed}");
            }
        }

        Ok(VisionProc {
            child,
            stdin,
            stdout,
        })
    }

    /// Encode one image buffer to `(sve_path, n_tokens, img_key_32hex)`.
    pub fn encode_one(&self, image_bytes: &[u8]) -> Result<(PathBuf, usize, String)> {
        let key = sha256_img_key(image_bytes);
        if let Some((cached_path, tokens)) = self.cache.lock().get(&key).cloned() {
            if cached_path.is_file() {
                return Ok((cached_path, tokens, key));
            }
        }

        self.ensure_started()?;
        let img_name = format!("{key}.img");
        let out_name = format!("{key}.sve");
        let img_path = self.work_dir.path().join(&img_name);
        let out_path = self.work_dir.path().join(&out_name);
        fs::write(&img_path, image_bytes)?;

        let tokens = {
            let mut guard = self.proc.lock();
            let vp = guard.as_mut().context("vision encoder is not running")?;
            writeln!(vp.stdin, "ENC {img_name} {out_name}")?;
            vp.stdin.flush()?;

            let mut resp = String::new();
            let n = vp.stdout.read_line(&mut resp)?;
            let _ = fs::remove_file(&img_path);
            if n == 0 {
                *guard = None;
                bail!("vision encoder exited during ENC");
            }
            let trimmed = resp.trim();
            if !trimmed.starts_with("OK") {
                bail!("vision encoder refused image: {trimmed}");
            }
            let tok_str = trimmed
                .split_whitespace()
                .nth(1)
                .context("vision encoder OK line missing token count")?;
            tok_str.parse::<usize>()?
        };

        self.cache.lock().insert(key.clone(), (out_path.clone(), tokens));
        Ok((out_path, tokens, key))
    }

    /// Encode multiple images, expand `<|image_pad|>` (or `<|image|>`) tokens in `ids`,
    /// and write a combined temporary `.sve` embeddings file for `GENI`.
    pub fn encode_and_stage(
        &self,
        tokenizer: &Tokenizer,
        ids: &[i32],
        images: &[Vec<u8>],
    ) -> Result<(Vec<i32>, StagedVisionFile)> {
        let mut encoded = Vec::with_capacity(images.len());
        for img in images {
            encoded.push(self.encode_one(img)?);
        }

        // Resolve image pad token ID, preferring whichever single-token marker actually appears
        // in `ids` with the expected image count (`<|image_pad|>`, `<|image|>`, `<|image_soft_token|>`, `[IMG]`).
        let candidates: Vec<i32> = ["<|image_pad|>", "<|image|>", "<|image_soft_token|>", "[IMG]"]
            .iter()
            .filter_map(|s| {
                let v = tokenizer.encode(s, true, &[]);
                (v.len() == 1).then(|| v[0])
            })
            .collect();
        let pad_tok = candidates
            .iter()
            .copied()
            .find(|&tok| ids.iter().filter(|&&t| t == tok).count() == encoded.len())
            .or_else(|| {
                candidates
                    .iter()
                    .copied()
                    .find(|&tok| ids.contains(&tok))
            })
            .or_else(|| candidates.first().copied())
            .context("Tokenizer has no single-token image pad marker (<|image_pad|> / <|image|>)")?;

        let mut expanded = Vec::with_capacity(
            ids.len() + encoded.iter().map(|(_, n, _)| *n).sum::<usize>(),
        );
        let mut k = 0usize;
        for &t in ids {
            if t == pad_tok && k < encoded.len() {
                let count = encoded[k].1;
                expanded.extend(std::iter::repeat(pad_tok).take(count));
                k += 1;
            } else {
                expanded.push(t);
            }
        }
        if k != encoded.len() {
            bail!(
                "the prompt holds {k} image placeholders and the request {} images",
                encoded.len()
            );
        }

        let combined_path = self
            .work_dir
            .path()
            .join(format!("combined-{}.sve", uuid::Uuid::new_v4().simple()));
        {
            let mut out = File::create(&combined_path)?;
            for (p, _, _) in &encoded {
                let bytes = fs::read(p)?;
                out.write_all(&bytes)?;
            }
            out.flush()?;
        }
        let img_keys = encoded
            .into_iter()
            .map(|(_, _, key)| key[..16].to_string())
            .collect();

        Ok((
            expanded,
            StagedVisionFile {
                path: combined_path,
                pad_token: Some(pad_tok),
                img_keys,
            },
        ))
    }

    pub fn unload(&self) {
        if let Some(mut vp) = self.proc.lock().take() {
            let _ = vp.stdin.write_all(b"QUIT\n");
            let _ = vp.stdin.flush();
            drop(vp.stdin);
            let deadline = Instant::now() + Duration::from_secs(3);
            while Instant::now() < deadline {
                if let Ok(Some(_)) = vp.child.try_wait() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            let _ = vp.child.kill();
            let _ = vp.child.wait();
        }
    }
}

impl Drop for ExternalVisionEncoder {
    fn drop(&mut self) {
        self.unload();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_base64_roundtrip_and_data_uri() {
        let raw = b"\x89PNG\r\n\x1a\nhello-multimodal-world-12345";
        let b64 = base64_encode(raw);
        let decoded = base64_decode(&b64).unwrap();
        assert_eq!(decoded, raw);
    }

    #[tokio::test]
    async fn test_png_decode_maya_mmi1_and_raii_cleanup() {
        // Construct a valid 2x2 RGB PNG (zlib uncompressed DEFLATE block)
        // Scanlines: 2 rows of (filter=0 + 2 * 3 RGB bytes = 7 bytes) -> 14 bytes raw
        let raw_scanlines: [u8; 14] = [
            0, 255, 0, 0, 0, 255, 0, // row 0: red, green
            0, 0, 0, 255, 255, 255, 255, // row 1: blue, white
        ];
        // Zlib wrapper around uncompressed DEFLATE block (BFINAL=1, BTYPE=00 -> 0x01, LEN=14, NLEN=!14)
        let mut zlib = vec![0x78, 0x01, 0x01, 14, 0, !14u8, 0xFF];
        zlib.extend_from_slice(&raw_scanlines);
        // Adler32 trailer (4 placeholder bytes; inflate_raw stops at BFINAL=1)
        zlib.extend_from_slice(&[0, 0, 0, 0]);

        let mut png = Vec::from(&b"\x89PNG\r\n\x1a\n"[..]);
        let write_chunk = |buf: &mut Vec<u8>, ctype: &[u8; 4], payload: &[u8]| {
            buf.extend_from_slice(&(payload.len() as u32).to_be_bytes());
            buf.extend_from_slice(ctype);
            buf.extend_from_slice(payload);
            buf.extend_from_slice(&0u32.to_be_bytes()); // CRC ignored by reader
        };
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&2u32.to_be_bytes()); // width = 2
        ihdr.extend_from_slice(&2u32.to_be_bytes()); // height = 2
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
        write_chunk(&mut png, b"IHDR", &ihdr);
        write_chunk(&mut png, b"IDAT", &zlib);
        write_chunk(&mut png, b"IEND", &[]);

        assert_eq!(image_dimensions_fast(&png), Some((2, 2)));

        let data_uri = format!("data:image/png;base64,{}", base64_encode(&png));
        let loaded = load_image_source(&data_uri, true).await.unwrap();
        assert_eq!(loaded, png);

        let g = MayaVisionGeometry::default();
        let pic = prepare_maya_picture(&loaded, &g).unwrap();
        assert_eq!(pic.width, 2);
        assert_eq!(pic.height, 2);
        assert_eq!(pic.nx, 1);
        assert_eq!(pic.ny, 1);
        assert_eq!(pic.rgb.len(), 12);
        assert_eq!(&pic.rgb[0..3], &[255, 0, 0]);

        let prompt_ids = vec![1, 10, 2]; // 10 == g.image_token (`[IMG]`)
        let (expanded, starts) = expand_maya_tokens(&prompt_ids, &[pic.clone()], &g).unwrap();
        // ny=1, nx=1 -> [10, 13] (`[IMG]`, `[IMG_END]`)
        assert_eq!(expanded, vec![1, 10, 13, 2]);
        assert_eq!(starts, vec![1]);

        let tmp = tempfile::tempdir().unwrap();
        let staged_path;
        {
            let staged = write_mmi1_staged(tmp.path(), &[pic], &starts, g.image_token).unwrap();
            staged_path = staged.path.clone();
            assert!(staged_path.is_file());
            let mmi1_bytes = fs::read(&staged_path).unwrap();
            assert_eq!(&mmi1_bytes[0..4], b"MMI1");
            assert_eq!(i32::from_le_bytes(mmi1_bytes[4..8].try_into().unwrap()), 1);
            assert_eq!(staged.img_keys.len(), 1);
            assert_eq!(staged.img_keys[0].len(), 16);
        }
        // RAII drop cleans up `.mmi1` file immediately!
        assert!(!staged_path.exists());
    }
}
