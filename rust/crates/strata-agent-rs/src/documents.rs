//! Native Rich File & Binary Extractor (`documents.rs`) for the `read` tool.
//!
//! Supports line-numbered UTF-8 text reading (`offset`, `limit`) PLUS native structured
//! extraction for every non-text format Polystrata-Gamma accepts:
//! - PDF (`.pdf`): page count + text via `pdf-extract` and `lopdf` fallback.
//! - Word (`.docx`): ZIP + `word/document.xml` via `quick-xml`, preserving paragraph breaks and table rows.
//! - Excel (`.xlsx`): ZIP + `xl/sharedStrings.xml` + `xl/worksheets/sheet*.xml` into TSV tables.
//! - PowerPoint (`.pptx`): ZIP + `ppt/slides/slide*.xml` (+ `ppt/notesSlides/*.xml`) ordered by slide number.
//! - Trados Studio / Localization CAT (`.sdlppx`, `.sdlrpx`, `.wsxz`, `.sdlxliff`, `.xliff`, `.xlf`, `.tmx`):
//!   extracts embedded or direct XLIFF/SDLXLIFF/TMX into `[TU #id | status] Source -> Target` segments.
//! - Adobe Photoshop (`.psd`, `.psb`): binary `8BPS` header + layer count, names, bounds, blend modes, visibility.
//! - Archives & Arbitrary Binaries (`.zip`, `.tar`, `.tar.gz`, `.tgz`, `.zst`, `.gz`, `.sqlite`/`.db`,
//!   ELF/PE/Mach-O/GGUF/PNG/JPEG/WASM/raw binary): archive entry listing, read-only SQLite schema inspection,
//!   or magic-byte format identification + file size + printable strings + 256-byte hex header preview.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Cursor, Read};
use std::path::Path;

use anyhow::{bail, Context, Result};
use flate2::read::GzDecoder;
use quick_xml::events::Event;
use quick_xml::Reader;
use rusqlite::{Connection, OpenFlags};
use zip::ZipArchive;

const DEFAULT_LINE_LIMIT: usize = 2_000;
const MAX_LINE_CHARS: usize = 2_000;
const MAX_OUTPUT_CHARS: usize = 64_000;
const MAX_DECOMPRESS_BYTES: u64 = 4 * 1024 * 1024;

fn clip_one_line(text: &str, max_chars: usize) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= max_chars {
        collapsed
    } else {
        let kept: String = collapsed.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{kept}…")
    }
}

#[derive(Debug, Clone)]
pub struct ReadDocumentOutput {
    pub text: String,
    pub total_lines: usize,
    pub lines: Vec<(usize, String)>,
}

/// Read a text, rich document, archive, or binary file with 1-based `offset` and `limit` lines.
pub fn read_document(
    path: &Path,
    offset: Option<usize>,
    limit: Option<usize>,
) -> Result<ReadDocumentOutput> {
    let meta = fs::metadata(path)
        .with_context(|| format!("Cannot read '{}': file not found", path.display()))?;
    if meta.is_dir() {
        let mut entries = Vec::new();
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let ft = entry.file_type()?;
            if ft.is_dir() {
                entries.push(format!("{name}/"));
            } else {
                let sz = entry.metadata().map(|m| m.len()).unwrap_or(0);
                entries.push(format!("{name}\t({sz} bytes)"));
            }
        }
        entries.sort();
        let body = format!(
            "Directory: {} ({} entries)\n{}",
            path.display(),
            entries.len(),
            entries.join("\n")
        );
        return Ok(paginate_text(&body, offset, limit));
    }

    let file_size = meta.len();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let file_name_lower = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    // Read header first to detect magic bytes and avoid reading gigabyte binaries completely into RAM
    let mut file = File::open(path)?;
    let read_cap = file_size.min(32 * 1024 * 1024) as usize;
    let mut data = Vec::with_capacity(read_cap.min(1024 * 1024));
    (&mut file).take(read_cap as u64).read_to_end(&mut data)?;

    // 1. SQLite database (`.sqlite`, `.sqlite3`, `.db`, or `SQLite format 3\0` magic)
    if data.starts_with(b"SQLite format 3\0")
        || matches!(ext.as_str(), "sqlite" | "sqlite3" | "db") && data.starts_with(b"SQLite")
    {
        if let Ok(summary) = extract_sqlite_summary(path, file_size) {
            return Ok(paginate_text(&summary, offset, limit));
        }
    }

    // 2. Adobe Photoshop (`.psd`, `.psb`, or `8BPS` magic)
    if data.starts_with(b"8BPS") || matches!(ext.as_str(), "psd" | "psb") && data.len() >= 26 {
        if let Ok(psd_text) = extract_psd(&data, file_size) {
            return Ok(paginate_text(&psd_text, offset, limit));
        }
    }

    // 3. PDF (`.pdf` or `%PDF-` magic)
    if data.starts_with(b"%PDF-") || ext == "pdf" {
        if let Ok(pdf_text) = extract_pdf(&data) {
            return Ok(paginate_text(&pdf_text, offset, limit));
        }
    }

    // 4. Direct XML CAT Localization formats (`.sdlxliff`, `.xliff`, `.xlf`, `.tmx`)
    if matches!(ext.as_str(), "sdlxliff" | "xliff" | "xlf") {
        let xml_str = String::from_utf8_lossy(&data);
        let extracted = extract_xliff(&xml_str, path.file_name().and_then(|s| s.to_str()).unwrap_or("file"))?;
        return Ok(paginate_text(&extracted, offset, limit));
    }
    if ext == "tmx" {
        let xml_str = String::from_utf8_lossy(&data);
        let extracted = extract_tmx(&xml_str, path.file_name().and_then(|s| s.to_str()).unwrap_or("file"))?;
        return Ok(paginate_text(&extracted, offset, limit));
    }

    // 5. ZIP-based formats (`.docx`, `.xlsx`, `.pptx`, `.sdlppx`, `.sdlrpx`, `.wsxz`, `.zip`, or PK\x03\x04 magic)
    let is_zip_magic = data.starts_with(b"PK\x03\x04") || data.starts_with(b"PK\x05\x06");
    if is_zip_magic
        || matches!(
            ext.as_str(),
            "docx" | "xlsx" | "pptx" | "sdlppx" | "sdlrpx" | "wsxz" | "zip"
        )
    {
        if let Ok(extracted) = extract_zip_based(&data, &ext) {
            return Ok(paginate_text(&extracted, offset, limit));
        }
    }

    // 6. Tar / Tar.gz / Tgz / Gz / Zst archives
    if file_name_lower.ends_with(".tar.gz")
        || ext == "tgz"
        || (ext == "gz" && data.starts_with(&[0x1f, 0x8b]))
        || data.starts_with(&[0x1f, 0x8b])
    {
        if let Ok(extracted) = extract_gzip(&data, &file_name_lower) {
            return Ok(paginate_text(&extracted, offset, limit));
        }
    }
    if ext == "zst" || data.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]) {
        if let Ok(extracted) = extract_zstd(&data, &file_name_lower) {
            return Ok(paginate_text(&extracted, offset, limit));
        }
    }
    if ext == "tar" || is_tar_ustar(&data) {
        if let Ok(extracted) = extract_tar_entries(Cursor::new(&data), "TAR archive") {
            return Ok(paginate_text(&extracted, offset, limit));
        }
    }

    // 7. Plain UTF-8 text (or UTF-16 BOM text) vs Arbitrary Binary
    if data.starts_with(&[0xFF, 0xFE]) && data.len() >= 2 {
        let u16s: Vec<u16> = data[2..]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        if let Ok(decoded) = String::from_utf16(&u16s) {
            if !decoded.contains('\0') {
                return Ok(paginate_text(&decoded, offset, limit));
            }
        }
    } else if data.starts_with(&[0xFE, 0xFF]) && data.len() >= 2 {
        let u16s: Vec<u16> = data[2..]
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        if let Ok(decoded) = String::from_utf16(&u16s) {
            if !decoded.contains('\0') {
                return Ok(paginate_text(&decoded, offset, limit));
            }
        }
    }

    let check_window = &data[..data.len().min(8192)];
    let has_nul = check_window.contains(&0);
    if !has_nul && !is_known_binary_magic(&data) {
        if let Ok(utf8) = std::str::from_utf8(&data) {
            return Ok(paginate_text(utf8, offset, limit));
        }
    }

    // 8. Fallback: Arbitrary Binary Inspector (magic format ID + size + hex header + printable strings)
    let binary_report = inspect_binary(path, &data, file_size);
    Ok(paginate_text(&binary_report, offset, limit))
}

/// Apply 1-based `offset` and `limit` pagination with line numbers (`1\t...`).
pub fn paginate_text(
    text: &str,
    offset: Option<usize>,
    limit: Option<usize>,
) -> ReadDocumentOutput {
    let normalized = text.replace("\r\n", "\n");
    let raw_lines: Vec<&str> = if normalized.is_empty() {
        Vec::new()
    } else {
        let trimmed = normalized.strip_suffix('\n').unwrap_or(&normalized);
        trimmed.split('\n').collect()
    };
    let total_lines = raw_lines.len();
    if total_lines == 0 {
        return ReadDocumentOutput {
            text: "(empty file — 0 lines)".to_string(),
            total_lines: 0,
            lines: Vec::new(),
        };
    }

    let start_line = offset.unwrap_or(1).max(1);
    let max_lines = limit.unwrap_or(DEFAULT_LINE_LIMIT).clamp(1, 5_000);
    if start_line > total_lines {
        return ReadDocumentOutput {
            text: format!(
                "(offset {start_line} exceeds file length of {total_lines} lines)"
            ),
            total_lines,
            lines: Vec::new(),
        };
    }

    let end_idx = (start_line - 1 + max_lines).min(total_lines);
    let mut formatted = Vec::new();
    let mut recorded_lines = Vec::new();
    let mut char_acc = 0usize;
    let mut stopped_at = end_idx;

    for (idx, &line) in raw_lines[(start_line - 1)..end_idx].iter().enumerate() {
        let line_no = start_line + idx;
        let display_line = if line.chars().count() > MAX_LINE_CHARS {
            let head: String = line.chars().take(MAX_LINE_CHARS).collect();
            format!("{head}… [line truncated]")
        } else {
            line.to_string()
        };
        let entry = format!("{line_no:>6}\t{display_line}");
        if char_acc + entry.len() > MAX_OUTPUT_CHARS && !formatted.is_empty() {
            stopped_at = line_no - 1;
            break;
        }
        char_acc += entry.len() + 1;
        recorded_lines.push((line_no, line.to_string()));
        formatted.push(entry);
    }

    if stopped_at < total_lines {
        formatted.push(format!(
            "\n[Showing lines {start_line}..{stopped_at} of {total_lines}. Pass offset={} to read more.]",
            stopped_at + 1
        ));
    }

    ReadDocumentOutput {
        text: formatted.join("\n"),
        total_lines,
        lines: recorded_lines,
    }
}

// ---------------------------------------------------------------------------
// PDF Extractor (`pdf-extract` + `lopdf`)
// ---------------------------------------------------------------------------

fn extract_pdf(bytes: &[u8]) -> Result<String> {
    let mut page_count = 0usize;
    let mut lopdf_text = String::new();

    if let Ok(doc) = lopdf::Document::load_mem(bytes) {
        let pages = doc.get_pages();
        page_count = pages.len();
        let mut page_nums: Vec<u32> = pages.keys().copied().collect();
        page_nums.sort_unstable();
        let mut per_page = Vec::new();
        for pno in page_nums {
            if let Ok(txt) = doc.extract_text(&[pno]) {
                let cleaned = txt.trim();
                if !cleaned.is_empty() {
                    per_page.push(format!("--- Page {pno} ---\n{cleaned}"));
                }
            }
        }
        lopdf_text = per_page.join("\n\n");
    }

    let extracted = match pdf_extract::extract_text_from_mem(bytes) {
        Ok(t) if !t.trim().is_empty() => t.trim().to_string(),
        _ => lopdf_text,
    };

    if page_count == 0 && extracted.is_empty() {
        bail!("Unable to parse PDF structure");
    }

    let mut out = format!("[PDF Document · {page_count} page(s)]");
    if extracted.is_empty() {
        out.push_str("\n(No extractable text layer found in PDF; pages may be scanned images.)");
    } else {
        out.push_str("\n\n");
        out.push_str(&extracted);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// ZIP-based Extractors (`.docx`, `.xlsx`, `.pptx`, `.sdlppx`/`.sdlrpx`/`.wsxz`, `.zip`)
// ---------------------------------------------------------------------------

fn read_zip_entry_string(archive: &mut ZipArchive<Cursor<&[u8]>>, name: &str) -> Result<String> {
    let mut entry = archive.by_name(name)?;
    let mut buf = Vec::new();
    (&mut entry)
        .take(MAX_DECOMPRESS_BYTES)
        .read_to_end(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn extract_zip_based(bytes: &[u8], ext: &str) -> Result<String> {
    let mut archive = ZipArchive::new(Cursor::new(bytes))?;
    let mut names = Vec::with_capacity(archive.len());
    for i in 0..archive.len() {
        if let Ok(f) = archive.by_index(i) {
            names.push(f.name().to_string());
        }
    }

    // Detect Office / Trados packages either by extension or internal manifest paths
    if ext == "docx" || names.iter().any(|n| n == "word/document.xml") {
        return extract_docx(&mut archive);
    }
    if ext == "xlsx"
        || names
            .iter()
            .any(|n| n.starts_with("xl/worksheets/sheet") && n.ends_with(".xml"))
    {
        return extract_xlsx(&mut archive, &names);
    }
    if ext == "pptx"
        || names
            .iter()
            .any(|n| n.starts_with("ppt/slides/slide") && n.ends_with(".xml"))
    {
        return extract_pptx(&mut archive, &names);
    }

    let cat_entries: Vec<String> = names
        .iter()
        .filter(|n| {
            let l = n.to_ascii_lowercase();
            l.ends_with(".sdlxliff")
                || l.ends_with(".xliff")
                || l.ends_with(".xlf")
                || l.ends_with(".tmx")
        })
        .cloned()
        .collect();
    if matches!(ext, "sdlppx" | "sdlrpx" | "wsxz") || !cat_entries.is_empty() && ext != "zip" {
        return extract_cat_package(&mut archive, &cat_entries, &names);
    }
    // Even if `.sdlppx` was renamed to `.zip`, if user explicitly passed `.sdlppx`/`.sdlrpx`/`.wsxz` we handled above;
    // for `.zip`, list entries cleanly!
    list_zip_entries(&mut archive)
}

fn xml_decode_bytes(raw: &str) -> Option<String> {
    Some(
        quick_xml::escape::unescape(raw)
            .map(|c| c.into_owned())
            .unwrap_or_else(|_| raw.to_string()),
    )
}

fn extract_docx(archive: &mut ZipArchive<Cursor<&[u8]>>) -> Result<String> {
    let xml = read_zip_entry_string(archive, "word/document.xml")?;
    let mut reader = Reader::from_str(&xml);
    let mut buf = Vec::new();

    let mut paragraphs: Vec<String> = Vec::new();
    let mut cur_para = String::new();
    let mut in_text = false;
    let mut in_table = false;
    let mut cur_row: Vec<String> = Vec::new();
    let mut cur_cell: Vec<String> = Vec::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => {
                let local = e.local_name();
                match local.as_ref() {
                    "tbl" => in_table = true,
                    "tr" if in_table => cur_row.clear(),
                    "tc" if in_table => cur_cell.clear(),
                    "p" => cur_para.clear(),
                    "t" => in_text = true,
                    "tab" => cur_para.push('\t'),
                    "br" | "cr" => cur_para.push('\n'),
                    _ => {}
                }
            }
            Ok(Event::Empty(e)) => {
                let local = e.local_name();
                match local.as_ref() {
                    "tab" => cur_para.push('\t'),
                    "br" | "cr" => cur_para.push('\n'),
                    _ => {}
                }
            }
            Ok(Event::Text(t)) if in_text => {
                if let Some(unescaped) = xml_decode_bytes(t.as_ref()) {
                    cur_para.push_str(&unescaped);
                }
            }
            Ok(Event::End(e)) => {
                let local = e.local_name();
                match local.as_ref() {
                    "t" => in_text = false,
                    "p" => {
                        let trimmed = cur_para.trim();
                        if in_table {
                            if !trimmed.is_empty() {
                                cur_cell.push(trimmed.to_string());
                            }
                        } else if !trimmed.is_empty() {
                            paragraphs.push(trimmed.to_string());
                        }
                        cur_para.clear();
                    }
                    "tc" if in_table => {
                        cur_row.push(cur_cell.join(" "));
                        cur_cell.clear();
                    }
                    "tr" if in_table => {
                        if cur_row.iter().any(|c| !c.is_empty()) {
                            paragraphs.push(cur_row.join("\t"));
                        }
                        cur_row.clear();
                    }
                    "tbl" => in_table = false,
                    _ => {}
                }
            }
            Ok(Event::Eof) => break,
            Err(_) => break,
            _ => {}
        }
        buf.clear();
    }

    Ok(format!(
        "[Word Document (.docx) · {} paragraph/row block(s)]\n\n{}",
        paragraphs.len(),
        paragraphs.join("\n\n")
    ))
}

fn col_index_from_cell_ref(cell_ref: &str) -> usize {
    let mut idx = 0usize;
    for b in cell_ref.bytes() {
        if b.is_ascii_uppercase() {
            idx = idx * 26 + usize::from(b - b'A' + 1);
        } else if b.is_ascii_lowercase() {
            idx = idx * 26 + usize::from(b - b'a' + 1);
        } else {
            break;
        }
    }
    idx.saturating_sub(1)
}

fn extract_xlsx(archive: &mut ZipArchive<Cursor<&[u8]>>, names: &[String]) -> Result<String> {
    // 1. Shared strings
    let mut shared_strings: Vec<String> = Vec::new();
    if let Ok(ss_xml) = read_zip_entry_string(archive, "xl/sharedStrings.xml") {
        let mut reader = Reader::from_str(&ss_xml);
        let mut buf = Vec::new();
        let mut in_si = false;
        let mut in_t = false;
        let mut cur = String::new();
        loop {
            match reader.read_event_into(&mut buf) {
                Ok(Event::Start(e)) => match e.local_name().as_ref() {
                    "si" => {
                        in_si = true;
                        cur.clear();
                    }
                    "t" if in_si => in_t = true,
                    _ => {}
                },
                Ok(Event::Text(t)) if in_si && in_t => {
                    if let Some(unescaped) = xml_decode_bytes(t.as_ref()) {
                        cur.push_str(&unescaped);
                    }
                }
                Ok(Event::End(e)) => match e.local_name().as_ref() {
                    "t" => in_t = false,
                    "si" => {
                        in_si = false;
                        shared_strings.push(std::mem::take(&mut cur));
                    }
                    _ => {}
                },
                Ok(Event::Eof) | Err(_) => break,
                _ => {}
            }
            buf.clear();
        }
    }

    // 2. Optional sheet display names from `xl/workbook.xml`
    let mut workbook_sheet_names = Vec::new();
    if let Ok(wb_xml) = read_zip_entry_string(archive, "xl/workbook.xml") {
        let mut reader = Reader::from_str(&wb_xml);
        let mut buf = Vec::new();
        loop {
            match reader.read_event_into(&mut buf) {
                Ok(Event::Start(e) | Event::Empty(e)) if e.local_name().as_ref() == "sheet" => {
                    for attr in e.attributes().flatten() {
                        if attr.key.local_name().as_ref() == "name" {
                            if let Some(val) = xml_decode_bytes(attr.value.as_ref()) {
                                workbook_sheet_names.push(val);
                            }
                        }
                    }
                }
                Ok(Event::Eof) | Err(_) => break,
                _ => {}
            }
            buf.clear();
        }
    }

    // 3. Worksheets sorted numerically (`sheet1.xml`, `sheet2.xml`, ...)
    let mut sheet_files: Vec<(usize, String)> = names
        .iter()
        .filter_map(|n| {
            let rest = n.strip_prefix("xl/worksheets/sheet")?.strip_suffix(".xml")?;
            let num = rest.parse::<usize>().ok()?;
            Some((num, n.clone()))
        })
        .collect();
    sheet_files.sort_by_key(|(num, _)| *num);

    let mut sections = Vec::new();
    for (pos, (num, path)) in sheet_files.iter().enumerate() {
        let Ok(xml) = read_zip_entry_string(archive, path) else {
            continue;
        };
        let sheet_title = workbook_sheet_names
            .get(pos)
            .cloned()
            .unwrap_or_else(|| format!("Sheet{num}"));
        let mut reader = Reader::from_str(&xml);
        let mut buf = Vec::new();

        let mut rows_out = Vec::new();
        let mut cur_row: Vec<String> = Vec::new();
        let mut cell_col = 0usize;
        let mut cell_type = String::new();
        let mut in_v = false;
        let mut in_inline_t = false;
        let mut cell_val = String::new();

        loop {
            match reader.read_event_into(&mut buf) {
                Ok(Event::Start(e)) => match e.local_name().as_ref() {
                    "row" => {
                        cur_row.clear();
                        cell_col = 0;
                    }
                    "c" => {
                        cell_type.clear();
                        cell_val.clear();
                        let mut explicit_col = None;
                        for attr in e.attributes().flatten() {
                            match attr.key.local_name().as_ref() {
                                "r" => {
                                    if let Some(r) = xml_decode_bytes(attr.value.as_ref()) {
                                        explicit_col = Some(col_index_from_cell_ref(&r));
                                    }
                                }
                                "t" => {
                                    if let Some(t) = xml_decode_bytes(attr.value.as_ref()) {
                                        cell_type = t;
                                    }
                                }
                                _ => {}
                            }
                        }
                        if let Some(c) = explicit_col {
                            cell_col = c;
                        }
                    }
                    "v" => in_v = true,
                    "t" if cell_type == "inlineStr" => in_inline_t = true,
                    _ => {}
                },
                Ok(Event::Text(t)) if in_v || in_inline_t => {
                    if let Some(unescaped) = xml_decode_bytes(t.as_ref()) {
                        cell_val.push_str(&unescaped);
                    }
                }
                Ok(Event::End(e)) => match e.local_name().as_ref() {
                    "v" => in_v = false,
                    "t" => in_inline_t = false,
                    "c" => {
                        let resolved = match cell_type.as_str() {
                            "s" => cell_val
                                .trim()
                                .parse::<usize>()
                                .ok()
                                .and_then(|i| shared_strings.get(i).cloned())
                                .unwrap_or_else(|| cell_val.clone()),
                            "b" => {
                                if cell_val.trim() == "1" {
                                    "TRUE".to_string()
                                } else {
                                    "FALSE".to_string()
                                }
                            }
                            _ => cell_val.clone(),
                        };
                        if cur_row.len() <= cell_col {
                            cur_row.resize(cell_col + 1, String::new());
                        }
                        cur_row[cell_col] = resolved.replace(['\t', '\r', '\n'], " ");
                        cell_col += 1;
                    }
                    "row" => {
                        if cur_row.iter().any(|c| !c.is_empty()) {
                            rows_out.push(cur_row.join("\t"));
                        }
                    }
                    _ => {}
                },
                Ok(Event::Eof) | Err(_) => break,
                _ => {}
            }
            buf.clear();
        }

        sections.push(format!(
            "=== Sheet: {sheet_title} ({} row(s)) ===\n{}",
            rows_out.len(),
            rows_out.join("\n")
        ));
    }

    Ok(format!(
        "[Excel Workbook (.xlsx) · {} sheet(s)]\n\n{}",
        sections.len(),
        sections.join("\n\n")
    ))
}

fn extract_drawingml_text(xml: &str) -> Vec<String> {
    let mut reader = Reader::from_str(xml);
    let mut buf = Vec::new();
    let mut lines = Vec::new();
    let mut cur_p = String::new();
    let mut in_t = false;
    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => match e.local_name().as_ref() {
                "p" => cur_p.clear(),
                "t" => in_t = true,
                "br" => cur_p.push('\n'),
                _ => {}
            },
            Ok(Event::Empty(e)) if e.local_name().as_ref() == "br" => cur_p.push('\n'),
            Ok(Event::Text(t)) if in_t => {
                if let Some(unescaped) = xml_decode_bytes(t.as_ref()) {
                    cur_p.push_str(&unescaped);
                }
            }
            Ok(Event::End(e)) => match e.local_name().as_ref() {
                "t" => in_t = false,
                "p" => {
                    let trimmed = cur_p.trim();
                    if !trimmed.is_empty() {
                        lines.push(trimmed.to_string());
                    }
                    cur_p.clear();
                }
                _ => {}
            },
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
        buf.clear();
    }
    lines
}

fn extract_pptx(archive: &mut ZipArchive<Cursor<&[u8]>>, names: &[String]) -> Result<String> {
    let mut slides: Vec<(usize, String)> = names
        .iter()
        .filter_map(|n| {
            let rest = n.strip_prefix("ppt/slides/slide")?.strip_suffix(".xml")?;
            let num = rest.parse::<usize>().ok()?;
            Some((num, n.clone()))
        })
        .collect();
    slides.sort_by_key(|(num, _)| *num);

    let mut sections = Vec::new();
    for (num, path) in &slides {
        let Ok(xml) = read_zip_entry_string(archive, path) else {
            continue;
        };
        let mut slide_lines = extract_drawingml_text(&xml);
        let notes_path = format!("ppt/notesSlides/notesSlide{num}.xml");
        if names.iter().any(|n| n == &notes_path) {
            if let Ok(notes_xml) = read_zip_entry_string(archive, &notes_path) {
                let notes = extract_drawingml_text(&notes_xml);
                if !notes.is_empty() {
                    slide_lines.push(format!("[Speaker Notes] {}", notes.join(" ")));
                }
            }
        }
        sections.push(format!("=== Slide {num} ===\n{}", slide_lines.join("\n")));
    }

    Ok(format!(
        "[PowerPoint Presentation (.pptx) · {} slide(s)]\n\n{}",
        sections.len(),
        sections.join("\n\n")
    ))
}

// ---------------------------------------------------------------------------
// Trados Studio / Localization CAT Extractors (`.sdlppx`, `.sdlrpx`, `.wsxz`, `.sdlxliff`, `.xliff`, `.xlf`, `.tmx`)
// ---------------------------------------------------------------------------

fn extract_cat_package(
    archive: &mut ZipArchive<Cursor<&[u8]>>,
    cat_entries: &[String],
    all_names: &[String],
) -> Result<String> {
    if cat_entries.is_empty() {
        return Ok(format!(
            "[Localization CAT Package · 0 bilingual files found]\nEntries:\n{}",
            all_names.join("\n")
        ));
    }
    let mut blocks = Vec::new();
    for entry_name in cat_entries {
        let Ok(xml) = read_zip_entry_string(archive, entry_name) else {
            continue;
        };
        if entry_name.to_ascii_lowercase().ends_with(".tmx") {
            if let Ok(parsed) = extract_tmx(&xml, entry_name) {
                blocks.push(parsed);
            }
        } else if let Ok(parsed) = extract_xliff(&xml, entry_name) {
            blocks.push(parsed);
        }
    }
    Ok(format!(
        "[Localization CAT Package · {} bilingual file(s)]\n\n{}",
        blocks.len(),
        blocks.join("\n\n")
    ))
}

fn extract_xliff(xml: &str, label: &str) -> Result<String> {
    let mut reader = Reader::from_str(xml);
    let mut buf = Vec::new();

    let mut src_lang = String::new();
    let mut tgt_lang = String::new();
    let mut segments_out = Vec::new();

    let mut in_tu = false;
    let mut tu_id = String::new();
    let mut translate_no = false;
    let mut in_source = false;
    let mut in_seg_source = false;
    let mut in_target = false;
    let mut target_state = String::new();

    let mut source_text = String::new();
    let mut seg_source_text = String::new();
    let mut target_text = String::new();

    let mut cur_mrk_id: Option<String> = None;
    let mut cur_mrk_text = String::new();
    let mut seg_source_mrks: Vec<(String, String)> = Vec::new();
    let mut target_mrks: HashMap<String, String> = HashMap::new();
    let mut sdl_seg_status: HashMap<String, String> = HashMap::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => match e.local_name().as_ref() {
                "file" => {
                    for attr in e.attributes().flatten() {
                        match attr.key.local_name().as_ref() {
                            "source-language" | "srcLang" => {
                                if let Some(v) = xml_decode_bytes(attr.value.as_ref()) {
                                    src_lang = v;
                                }
                            }
                            "target-language" | "trgLang" => {
                                if let Some(v) = xml_decode_bytes(attr.value.as_ref()) {
                                    tgt_lang = v;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                "trans-unit" | "unit" => {
                    in_tu = true;
                    tu_id.clear();
                    translate_no = false;
                    source_text.clear();
                    seg_source_text.clear();
                    target_text.clear();
                    target_state.clear();
                    seg_source_mrks.clear();
                    target_mrks.clear();
                    sdl_seg_status.clear();
                    for attr in e.attributes().flatten() {
                        match attr.key.local_name().as_ref() {
                            "id" => {
                                if let Some(v) = xml_decode_bytes(attr.value.as_ref()) {
                                    tu_id = v;
                                }
                            }
                            "translate" => {
                                if let Some(v) = xml_decode_bytes(attr.value.as_ref()) {
                                    if v.eq_ignore_ascii_case("no") {
                                        translate_no = true;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                "source" if in_tu => in_source = true,
                "seg-source" if in_tu => in_seg_source = true,
                "target" if in_tu => {
                    in_target = true;
                    for attr in e.attributes().flatten() {
                        if matches!(attr.key.local_name().as_ref(), "state" | "conf") {
                            if let Some(v) = xml_decode_bytes(attr.value.as_ref()) {
                                target_state = v;
                            }
                        }
                    }
                }
                "mrk" if in_tu && (in_seg_source || in_target) => {
                    let mut is_seg = false;
                    let mut mid = String::new();
                    for attr in e.attributes().flatten() {
                        match attr.key.local_name().as_ref() {
                            "mtype" => {
                                if let Some(v) = xml_decode_bytes(attr.value.as_ref()) {
                                    is_seg = v == "seg";
                                }
                            }
                            "mid" => {
                                if let Some(v) = xml_decode_bytes(attr.value.as_ref()) {
                                    mid = v;
                                }
                            }
                            _ => {}
                        }
                    }
                    if is_seg && !mid.is_empty() {
                        cur_mrk_id = Some(mid);
                        cur_mrk_text.clear();
                    }
                }
                "seg" if in_tu && !in_source && !in_target && !in_seg_source => {
                    // SDL `<sdl:seg id="1" conf="Translated" ...>`
                    let mut sid = String::new();
                    let mut conf = String::new();
                    for attr in e.attributes().flatten() {
                        match attr.key.local_name().as_ref() {
                            "id" => {
                                if let Some(v) = xml_decode_bytes(attr.value.as_ref()) {
                                    sid = v;
                                }
                            }
                            "conf" | "origin" => {
                                if conf.is_empty() {
                                    if let Some(v) = xml_decode_bytes(attr.value.as_ref()) {
                                        conf = v;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    if !sid.is_empty() && !conf.is_empty() {
                        sdl_seg_status.insert(sid, conf);
                    }
                }
                _ => {}
            },
            Ok(Event::Empty(e)) if in_tu && e.local_name().as_ref() == "seg" => {
                let mut sid = String::new();
                let mut conf = String::new();
                for attr in e.attributes().flatten() {
                    match attr.key.local_name().as_ref() {
                        "id" => {
                            if let Some(v) = xml_decode_bytes(attr.value.as_ref()) {
                                sid = v;
                            }
                        }
                        "conf" | "origin" => {
                            if conf.is_empty() {
                                if let Some(v) = xml_decode_bytes(attr.value.as_ref()) {
                                    conf = v;
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if !sid.is_empty() && !conf.is_empty() {
                    sdl_seg_status.insert(sid, conf);
                }
            }
            Ok(Event::Text(t)) if in_tu && (in_source || in_seg_source || in_target) => {
                if let Some(unescaped) = xml_decode_bytes(t.as_ref()) {
                    if cur_mrk_id.is_some() {
                        cur_mrk_text.push_str(&unescaped);
                    }
                    if in_source {
                        source_text.push_str(&unescaped);
                    } else if in_seg_source {
                        seg_source_text.push_str(&unescaped);
                    } else if in_target {
                        target_text.push_str(&unescaped);
                    }
                }
            }
            Ok(Event::End(e)) => match e.local_name().as_ref() {
                "mrk" if cur_mrk_id.is_some() => {
                    let mid = cur_mrk_id.take().unwrap_or_default();
                    let cleaned = cur_mrk_text.split_whitespace().collect::<Vec<_>>().join(" ");
                    if in_seg_source {
                        seg_source_mrks.push((mid, cleaned));
                    } else if in_target {
                        target_mrks.insert(mid, cleaned);
                    }
                    cur_mrk_text.clear();
                }
                "source" => in_source = false,
                "seg-source" => in_seg_source = false,
                "target" => in_target = false,
                "trans-unit" | "unit" if in_tu => {
                    in_tu = false;
                    if translate_no && target_text.trim().is_empty() && target_mrks.is_empty() {
                        continue;
                    }
                    let id_disp = if tu_id.is_empty() {
                        format!("{}", segments_out.len() + 1)
                    } else {
                        tu_id.clone()
                    };
                    if !seg_source_mrks.is_empty() {
                        for (mid, s_txt) in &seg_source_mrks {
                            if s_txt.is_empty() {
                                continue;
                            }
                            let t_txt = target_mrks
                                .get(mid)
                                .cloned()
                                .unwrap_or_else(|| "(untranslated)".to_string());
                            let status = sdl_seg_status
                                .get(mid)
                                .cloned()
                                .or_else(|| {
                                    if !target_state.is_empty() {
                                        Some(target_state.clone())
                                    } else if t_txt == "(untranslated)" || t_txt.is_empty() {
                                        Some("Untranslated".to_string())
                                    } else {
                                        Some("Translated".to_string())
                                    }
                                })
                                .unwrap_or_else(|| "Draft".to_string());
                            segments_out.push(format!(
                                "[TU #{id_disp}.{mid} | {status}] {s_txt} -> {}",
                                if t_txt.is_empty() {
                                    "(untranslated)"
                                } else {
                                    &t_txt
                                }
                            ));
                        }
                    } else {
                        let s_clean = if !source_text.trim().is_empty() {
                            source_text.split_whitespace().collect::<Vec<_>>().join(" ")
                        } else {
                            seg_source_text
                                .split_whitespace()
                                .collect::<Vec<_>>()
                                .join(" ")
                        };
                        if !s_clean.is_empty() {
                            let t_clean =
                                target_text.split_whitespace().collect::<Vec<_>>().join(" ");
                            let status = if !target_state.is_empty() {
                                target_state.clone()
                            } else if let Some(st) = sdl_seg_status.values().next() {
                                st.clone()
                            } else if t_clean.is_empty() {
                                "Untranslated".to_string()
                            } else {
                                "Translated".to_string()
                            };
                            segments_out.push(format!(
                                "[TU #{id_disp} | {status}] {s_clean} -> {}",
                                if t_clean.is_empty() {
                                    "(untranslated)"
                                } else {
                                    &t_clean
                                }
                            ));
                        }
                    }
                }
                _ => {}
            },
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
        buf.clear();
    }

    let langs = if !src_lang.is_empty() || !tgt_lang.is_empty() {
        format!(" · {src_lang} -> {tgt_lang}")
    } else {
        String::new()
    };
    Ok(format!(
        "[Bilingual XLIFF ({label}){langs} · {} segment(s)]\n{}",
        segments_out.len(),
        segments_out.join("\n")
    ))
}

fn extract_tmx(xml: &str, label: &str) -> Result<String> {
    let mut reader = Reader::from_str(xml);
    let mut buf = Vec::new();
    let mut units = Vec::new();

    let mut in_tu = false;
    let mut tu_id = String::new();
    let mut cur_lang = String::new();
    let mut in_seg = false;
    let mut cur_seg = String::new();
    let mut tuvs: Vec<(String, String)> = Vec::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => match e.local_name().as_ref() {
                "tu" => {
                    in_tu = true;
                    tu_id.clear();
                    tuvs.clear();
                    for attr in e.attributes().flatten() {
                        if matches!(attr.key.local_name().as_ref(), "tuid" | "id") {
                            if let Some(v) = xml_decode_bytes(attr.value.as_ref()) {
                                tu_id = v;
                            }
                        }
                    }
                }
                "tuv" if in_tu => {
                    cur_lang.clear();
                    for attr in e.attributes().flatten() {
                        if attr.key.local_name().as_ref() == "lang" {
                            if let Some(v) = xml_decode_bytes(attr.value.as_ref()) {
                                cur_lang = v;
                            }
                        }
                    }
                }
                "seg" if in_tu => {
                    in_seg = true;
                    cur_seg.clear();
                }
                _ => {}
            },
            Ok(Event::Text(t)) if in_tu && in_seg => {
                if let Some(unescaped) = xml_decode_bytes(t.as_ref()) {
                    cur_seg.push_str(&unescaped);
                }
            }
            Ok(Event::End(e)) => match e.local_name().as_ref() {
                "seg" if in_tu => {
                    in_seg = false;
                    let cleaned = cur_seg.split_whitespace().collect::<Vec<_>>().join(" ");
                    tuvs.push((cur_lang.clone(), cleaned));
                }
                "tu" if in_tu => {
                    in_tu = false;
                    let id = if tu_id.is_empty() {
                        format!("{}", units.len() + 1)
                    } else {
                        tu_id.clone()
                    };
                    if tuvs.len() >= 2 {
                        units.push(format!(
                            "[TU #{id} | TMX] ({}) {} -> ({}) {}",
                            tuvs[0].0, tuvs[0].1, tuvs[1].0, tuvs[1].1
                        ));
                    } else if tuvs.len() == 1 {
                        units.push(format!("[TU #{id} | TMX] ({}) {}", tuvs[0].0, tuvs[0].1));
                    }
                }
                _ => {}
            },
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
        buf.clear();
    }

    Ok(format!(
        "[Translation Memory TMX ({label}) · {} unit(s)]\n{}",
        units.len(),
        units.join("\n")
    ))
}

// ---------------------------------------------------------------------------
// Adobe Photoshop (`.psd` / `.psb`) Binary `8BPS` Parser
// ---------------------------------------------------------------------------

fn read_u16_be(b: &[u8], off: usize) -> Option<u16> {
    Some(u16::from_be_bytes(b.get(off..off + 2)?.try_into().ok()?))
}

fn read_i16_be(b: &[u8], off: usize) -> Option<i16> {
    Some(i16::from_be_bytes(b.get(off..off + 2)?.try_into().ok()?))
}

fn read_u32_be(b: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_be_bytes(b.get(off..off + 4)?.try_into().ok()?))
}

fn read_i32_be(b: &[u8], off: usize) -> Option<i32> {
    Some(i32::from_be_bytes(b.get(off..off + 4)?.try_into().ok()?))
}

fn read_u64_be(b: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_be_bytes(b.get(off..off + 8)?.try_into().ok()?))
}

fn extract_psd(bytes: &[u8], file_size: u64) -> Result<String> {
    if bytes.len() < 26 || &bytes[0..4] != b"8BPS" {
        bail!("Not a valid 8BPS Photoshop file");
    }
    let version = read_u16_be(bytes, 4).context("missing PSD version")?;
    if version != 1 && version != 2 {
        bail!("Unsupported PSD version {version}");
    }
    let is_psb = version == 2;
    let channels = read_u16_be(bytes, 12).unwrap_or(0);
    let height = read_u32_be(bytes, 14).unwrap_or(0);
    let width = read_u32_be(bytes, 18).unwrap_or(0);
    let depth = read_u16_be(bytes, 22).unwrap_or(0);
    let color_mode_id = read_u16_be(bytes, 24).unwrap_or(0);
    let color_mode = match color_mode_id {
        0 => "Bitmap",
        1 => "Grayscale",
        2 => "Indexed",
        3 => "RGB",
        4 => "CMYK",
        7 => "Multichannel",
        8 => "Duotone",
        9 => "Lab",
        _ => "Unknown",
    };

    let mut pos = 26usize;
    // Skip Color Mode Data section
    if let Some(cm_len) = read_u32_be(bytes, pos) {
        pos = pos.saturating_add(4 + cm_len as usize);
    }
    // Skip Image Resources section
    if let Some(ir_len) = read_u32_be(bytes, pos) {
        pos = pos.saturating_add(4 + ir_len as usize);
    }

    let mut layer_count_total = 0usize;
    let mut layer_lines = Vec::new();

    if pos < bytes.len() {
        let lm_sec_len = if is_psb {
            read_u64_be(bytes, pos).map(|v| {
                pos += 8;
                v as usize
            })
        } else {
            read_u32_be(bytes, pos).map(|v| {
                pos += 4;
                v as usize
            })
        };

        if let Some(sec_len) = lm_sec_len {
            if sec_len > 0 && pos < bytes.len() {
                let layer_info_len = if is_psb {
                    read_u64_be(bytes, pos).map(|v| {
                        pos += 8;
                        v as usize
                    })
                } else {
                    read_u32_be(bytes, pos).map(|v| {
                        pos += 4;
                        v as usize
                    })
                };

                if let Some(li_len) = layer_info_len {
                    if li_len >= 2 {
                        if let Some(raw_count) = read_i16_be(bytes, pos) {
                            pos += 2;
                            layer_count_total = raw_count.unsigned_abs() as usize;
                            let ch_entry_size = if is_psb { 10usize } else { 6usize };

                            for idx in 0..layer_count_total.min(512) {
                                if pos + 18 > bytes.len() {
                                    break;
                                }
                                let top = read_i32_be(bytes, pos).unwrap_or(0);
                                let left = read_i32_be(bytes, pos + 4).unwrap_or(0);
                                let bottom = read_i32_be(bytes, pos + 8).unwrap_or(0);
                                let right = read_i32_be(bytes, pos + 12).unwrap_or(0);
                                let num_ch = read_u16_be(bytes, pos + 16).unwrap_or(0) as usize;
                                pos += 18 + num_ch * ch_entry_size;

                                if pos + 16 > bytes.len() {
                                    break;
                                }
                                let blend_sig = &bytes[pos..pos + 4];
                                if blend_sig != b"8BIM" {
                                    break;
                                }
                                let blend_key =
                                    String::from_utf8_lossy(&bytes[pos + 4..pos + 8]).to_string();
                                let opacity = bytes[pos + 8];
                                let flags = bytes[pos + 10];
                                let visible = (flags & 0x02) == 0;
                                let extra_len =
                                    read_u32_be(bytes, pos + 12).unwrap_or(0) as usize;
                                pos += 16;

                                let extra_end = (pos + extra_len).min(bytes.len());
                                let mut sub = pos;
                                let mut layer_name = String::new();

                                // Mask data + blending ranges
                                if let Some(mask_len) = read_u32_be(bytes, sub) {
                                    sub += 4 + mask_len as usize;
                                }
                                if let Some(br_len) = read_u32_be(bytes, sub) {
                                    sub += 4 + br_len as usize;
                                }
                                // Pascal layer name (padded to multiple of 4 bytes)
                                if sub < extra_end {
                                    let nlen = bytes[sub] as usize;
                                    if sub + 1 + nlen <= extra_end {
                                        layer_name = String::from_utf8_lossy(
                                            &bytes[sub + 1..sub + 1 + nlen],
                                        )
                                        .into_owned();
                                    }
                                    let padded = ((1 + nlen) + 3) & !3;
                                    sub += padded;
                                }
                                // Check Additional Layer Information blocks for Unicode layer name (`luni`)
                                while sub + 12 <= extra_end {
                                    let sig = &bytes[sub..sub + 4];
                                    if sig != b"8BIM" && sig != b"8B64" {
                                        break;
                                    }
                                    let key = &bytes[sub + 4..sub + 8];
                                    let use_u64 = is_psb
                                        && matches!(
                                            key,
                                            b"LMsk" | b"Lr16" | b"Lr32" | b"Layr" | b"Mt16" | b"Mt32" | b"Mtrn" | b"Alph" | b"FMsk" | b"lnk2" | b"FEid" | b"FXid" | b"PxSD"
                                        );
                                    let (dlen, hdr) = if use_u64 {
                                        (
                                            read_u64_be(bytes, sub + 8).unwrap_or(0) as usize,
                                            16usize,
                                        )
                                    } else {
                                        (
                                            read_u32_be(bytes, sub + 8).unwrap_or(0) as usize,
                                            12usize,
                                        )
                                    };
                                    let dstart = sub + hdr;
                                    if key == b"luni" && dstart + 4 <= extra_end {
                                        let u16_count =
                                            read_u32_be(bytes, dstart).unwrap_or(0) as usize;
                                        let byte_end = (dstart + 4 + u16_count * 2).min(extra_end);
                                        if byte_end >= dstart + 4 {
                                            let units: Vec<u16> = bytes[dstart + 4..byte_end]
                                                .chunks_exact(2)
                                                .map(|c| u16::from_be_bytes([c[0], c[1]]))
                                                .collect();
                                            if let Ok(uni) = String::from_utf16(&units) {
                                                let trimmed = uni.trim_end_matches('\0');
                                                if !trimmed.is_empty() {
                                                    layer_name = trimmed.to_string();
                                                }
                                            }
                                        }
                                    }
                                    sub = dstart.saturating_add((dlen + 1) & !1);
                                }

                                if layer_name.is_empty() {
                                    layer_name = format!("Layer {}", idx + 1);
                                }
                                let lw = right.saturating_sub(left);
                                let lh = bottom.saturating_sub(top);
                                let vis_str = if visible { "visible" } else { "hidden" };
                                let op_pct = ((u32::from(opacity) * 100) + 127) / 255;
                                layer_lines.push(format!(
                                    "  {}. \"{}\" [{} · {}x{} at ({},{}) · blend={} · opacity={}%]",
                                    idx + 1,
                                    layer_name,
                                    vis_str,
                                    lw,
                                    lh,
                                    left,
                                    top,
                                    blend_key.trim(),
                                    op_pct
                                ));
                                pos = extra_end;
                            }
                        }
                    }
                }
            }
        }
    }

    let fmt_name = if is_psb {
        "Adobe Photoshop Large Document (PSB / 8BPS v2)"
    } else {
        "Adobe Photoshop Document (PSD / 8BPS v1)"
    };
    let mut lines = vec![
        format!("[{fmt_name} · {file_size} bytes]"),
        format!("Dimensions: {width} x {height} px"),
        format!("Color Mode: {color_mode} ({depth}-bit, {channels} channel(s))"),
        format!("Layers: {layer_count_total}"),
    ];
    if !layer_lines.is_empty() {
        lines.push("Layer Stack:".to_string());
        lines.extend(layer_lines);
    }
    Ok(lines.join("\n"))
}

// ---------------------------------------------------------------------------
// Archives (`.zip`, `.tar`, `.tar.gz`/`.tgz`, `.zst`) & SQLite Inspector
// ---------------------------------------------------------------------------

fn list_zip_entries(archive: &mut ZipArchive<Cursor<&[u8]>>) -> Result<String> {
    let total = archive.len();
    let mut total_uncompressed = 0u64;
    let mut rows = Vec::new();
    for i in 0..total.min(500) {
        let entry = archive.by_index(i)?;
        let size = entry.size();
        let csize = entry.compressed_size();
        total_uncompressed += size;
        rows.push(format!(
            "  {:>10} bytes  (compressed {:>10} B)  {}",
            size,
            csize,
            entry.name()
        ));
    }
    if total > 500 {
        rows.push(format!("  ... ({} more entries)", total - 500));
    }
    Ok(format!(
        "[ZIP Archive · {total} entries · {total_uncompressed} bytes uncompressed]\n{}",
        rows.join("\n")
    ))
}

fn is_tar_ustar(bytes: &[u8]) -> bool {
    bytes.len() >= 263 && &bytes[257..262] == b"ustar"
}

fn extract_tar_entries<R: Read>(reader: R, label: &str) -> Result<String> {
    let mut tar = tar::Archive::new(reader);
    let mut rows = Vec::new();
    let mut count = 0usize;
    let mut total_bytes = 0u64;
    for entry in tar.entries()? {
        let entry = entry?;
        let size = entry.size();
        let path = entry.path()?.to_string_lossy().into_owned();
        count += 1;
        total_bytes += size;
        if rows.len() < 500 {
            rows.push(format!("  {:>10} bytes  {}", size, path));
        }
    }
    if count == 0 {
        bail!("Empty or invalid tar stream");
    }
    if count > 500 {
        rows.push(format!("  ... ({} more entries)", count - 500));
    }
    Ok(format!(
        "[{label} · {count} entries · {total_bytes} bytes]\n{}",
        rows.join("\n")
    ))
}

fn extract_gzip(bytes: &[u8], file_name_lower: &str) -> Result<String> {
    let mut dec = GzDecoder::new(Cursor::new(bytes));
    let mut out = Vec::new();
    (&mut dec).take(MAX_DECOMPRESS_BYTES).read_to_end(&mut out)?;
    if file_name_lower.ends_with(".tar.gz")
        || file_name_lower.ends_with(".tgz")
        || is_tar_ustar(&out)
    {
        if let Ok(tar_list) = extract_tar_entries(Cursor::new(&out), "TAR.GZ Archive") {
            return Ok(tar_list);
        }
    }
    if !out.contains(&0) {
        if let Ok(text) = std::str::from_utf8(&out) {
            return Ok(format!(
                "[Gzip Compressed Text · {} bytes decompressed]\n\n{text}",
                out.len()
            ));
        }
    }
    Ok(inspect_binary(
        Path::new(file_name_lower),
        &out,
        out.len() as u64,
    ))
}

fn extract_zstd(bytes: &[u8], file_name_lower: &str) -> Result<String> {
    let mut dec = ruzstd::decoding::StreamingDecoder::new(Cursor::new(bytes))
        .map_err(|e| anyhow::anyhow!("zstd decode error: {e}"))?;
    let mut out = Vec::new();
    (&mut dec).take(MAX_DECOMPRESS_BYTES).read_to_end(&mut out)?;
    if file_name_lower.ends_with(".tar.zst") || is_tar_ustar(&out) {
        if let Ok(tar_list) = extract_tar_entries(Cursor::new(&out), "TAR.ZST Archive") {
            return Ok(tar_list);
        }
    }
    if !out.contains(&0) {
        if let Ok(text) = std::str::from_utf8(&out) {
            return Ok(format!(
                "[Zstandard Compressed Text · {} bytes decompressed]\n\n{text}",
                out.len()
            ));
        }
    }
    Ok(inspect_binary(
        Path::new(file_name_lower),
        &out,
        out.len() as u64,
    ))
}

fn extract_sqlite_summary(path: &Path, file_size: u64) -> Result<String> {
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    let mut stmt = conn.prepare(
        "SELECT type, name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY type, name LIMIT 100",
    )?;
    let items: Vec<(String, String, String)> = stmt
        .query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, Option<String>>(2)?.unwrap_or_default(),
            ))
        })?
        .flatten()
        .collect();

    let mut lines = vec![format!(
        "[SQLite 3 Database · {file_size} bytes · {} schema object(s)]",
        items.len()
    )];
    for (kind, name, sql) in items {
        if kind == "table" {
            let safe_name = name.replace('"', "\"\"");
            let row_count: i64 = conn
                .query_row(&format!("SELECT COUNT(*) FROM \"{safe_name}\""), [], |r| {
                    r.get(0)
                })
                .unwrap_or(-1);
            let count_str = if row_count >= 0 {
                format!("{row_count} rows")
            } else {
                "virtual/external".to_string()
            };
            lines.push(format!("\nTable `{name}` ({count_str}):\n  {sql}"));
        } else {
            lines.push(format!("\n{kind} `{name}`:\n  {sql}"));
        }
    }
    Ok(lines.join("\n"))
}

// ---------------------------------------------------------------------------
// Arbitrary Binary Inspector (Magic ID + Printable Strings + 256-Byte Hex Preview)
// ---------------------------------------------------------------------------

fn is_known_binary_magic(b: &[u8]) -> bool {
    b.starts_with(b"\x7fELF")
        || b.starts_with(b"MZ")
        || b.starts_with(&[0xfe, 0xed, 0xfa, 0xce])
        || b.starts_with(&[0xfe, 0xed, 0xfa, 0xcf])
        || b.starts_with(&[0xce, 0xfa, 0xed, 0xfe])
        || b.starts_with(&[0xcf, 0xfa, 0xed, 0xfe])
        || b.starts_with(b"GGUF")
        || b.starts_with(b"\x89PNG\r\n\x1a\n")
        || b.starts_with(&[0xff, 0xd8, 0xff])
        || (b.len() >= 12 && &b[0..4] == b"RIFF" && &b[8..12] == b"WEBP")
        || b.starts_with(b"GIF87a")
        || b.starts_with(b"GIF89a")
        || b.starts_with(b"\0asm")
}

fn identify_magic(b: &[u8]) -> &'static str {
    if b.starts_with(b"\x7fELF") {
        match b.get(4) {
            Some(2) => "ELF 64-bit Executable / Shared Object",
            Some(1) => "ELF 32-bit Executable / Shared Object",
            _ => "ELF Binary",
        }
    } else if b.starts_with(b"MZ") {
        "Windows PE / DOS Executable (MZ)"
    } else if b.starts_with(&[0xfe, 0xed, 0xfa, 0xcf]) || b.starts_with(&[0xcf, 0xfa, 0xed, 0xfe])
    {
        "macOS Mach-O 64-bit Binary"
    } else if b.starts_with(&[0xfe, 0xed, 0xfa, 0xce]) || b.starts_with(&[0xce, 0xfa, 0xed, 0xfe])
    {
        "macOS Mach-O 32-bit Binary"
    } else if b.starts_with(b"GGUF") {
        "GGUF Tensor Model File"
    } else if b.starts_with(b"\x89PNG\r\n\x1a\n") {
        "PNG Raster Image (use `read_image` for vision inspection)"
    } else if b.starts_with(&[0xff, 0xd8, 0xff]) {
        "JPEG Raster Image (use `read_image` for vision inspection)"
    } else if b.len() >= 12 && &b[0..4] == b"RIFF" && &b[8..12] == b"WEBP" {
        "WebP Raster Image (use `read_image` for vision inspection)"
    } else if b.starts_with(b"GIF87a") || b.starts_with(b"GIF89a") {
        "GIF Raster Image"
    } else if b.starts_with(b"\0asm") {
        "WebAssembly Binary Module (.wasm)"
    } else if b.starts_with(b"RIFF") {
        "RIFF Media Container (WAV / AVI)"
    } else if b.len() >= 8 && &b[4..8] == b"ftyp" {
        "ISO Base Media Container (MP4 / MOV / M4A)"
    } else if b.starts_with(b"OggS") {
        "Ogg Audio/Video Container"
    } else if b.starts_with(b"fLaC") {
        "FLAC Lossless Audio"
    } else if b.starts_with(b"ID3") {
        "MP3 Audio (ID3)"
    } else {
        "Raw Binary File"
    }
}

fn inspect_binary(path: &Path, bytes: &[u8], file_size: u64) -> String {
    let format_name = identify_magic(bytes);
    let mut lines = vec![
        format!("[Binary File: {}]", path.display()),
        format!("Format: {format_name}"),
        format!("Size: {file_size} bytes"),
        String::new(),
        "Header Hex Preview (first 256 bytes):".to_string(),
    ];

    let preview_len = bytes.len().min(256);
    for (row_idx, chunk) in bytes[..preview_len].chunks(16).enumerate() {
        let offset = row_idx * 16;
        let hex_part: String = chunk
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<Vec<_>>()
            .join(" ");
        let ascii_part: String = chunk
            .iter()
            .map(|&b| {
                if (0x20..=0x7e).contains(&b) {
                    b as char
                } else {
                    '.'
                }
            })
            .collect();
        lines.push(format!("  {offset:04x}:  {hex_part:<47}  |{ascii_part}|"));
    }

    // Extract printable ASCII/UTF-8 strings (>= 4 chars)
    let mut strings = Vec::new();
    let mut cur = Vec::new();
    let scan_cap = bytes.len().min(512 * 1024);
    for &b in &bytes[..scan_cap] {
        if (0x20..=0x7e).contains(&b) || b == b'\t' {
            cur.push(b);
        } else {
            if cur.len() >= 4 {
                let s = String::from_utf8_lossy(&cur).trim().to_string();
                if s.len() >= 4 {
                    strings.push(clip_one_line(&s, 160));
                    if strings.len() >= 120 {
                        break;
                    }
                }
            }
            cur.clear();
        }
    }
    if cur.len() >= 4 && strings.len() < 120 {
        let s = String::from_utf8_lossy(&cur).trim().to_string();
        if s.len() >= 4 {
            strings.push(clip_one_line(&s, 160));
        }
    }

    if !strings.is_empty() {
        lines.push(String::new());
        lines.push(format!("Extracted Printable Strings ({}):", strings.len()));
        for s in strings {
            lines.push(format!("  {s}"));
        }
    }

    lines.join("\n")
}
