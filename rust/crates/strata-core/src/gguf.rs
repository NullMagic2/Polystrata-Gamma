//! Binary GGUF v2/v3 metadata & tensor-directory parser (never reads multi-GB weight payloads),
//! Maya-L GGUF layout/MTP detection, and generalized `poly_gguf` architecture inspection.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum GgufValue {
    UInt8(u8),
    Int8(i8),
    UInt16(u16),
    Int16(i16),
    UInt32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    UInt64(u64),
    Int64(i64),
    Float64(f64),
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            GgufValue::UInt8(v) => Some(*v as i64),
            GgufValue::Int8(v) => Some(*v as i64),
            GgufValue::UInt16(v) => Some(*v as i64),
            GgufValue::Int16(v) => Some(*v as i64),
            GgufValue::UInt32(v) => Some(*v as i64),
            GgufValue::Int32(v) => Some(*v as i64),
            GgufValue::UInt64(v) => Some(*v as i64),
            GgufValue::Int64(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_string_vec(&self) -> Option<Vec<String>> {
        match self {
            GgufValue::Array(arr) => {
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    out.push(item.as_str()?.to_string());
                }
                Some(out)
            }
            _ => None,
        }
    }

    pub fn as_i32_vec(&self) -> Option<Vec<i32>> {
        match self {
            GgufValue::Array(arr) => {
                let mut out = Vec::with_capacity(arr.len());
                for item in arr {
                    out.push(item.as_i64()? as i32);
                }
                Some(out)
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub rank: usize,
    pub ggml_type: u32,
    pub offset: u64,
}

#[derive(Debug, Clone)]
pub struct GgufHeader {
    pub version: u32,
    pub n_tensors: u64,
    pub n_kv: u64,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: Vec<GgufTensorInfo>,
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_i32<R: Read>(r: &mut R) -> io::Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_i64<R: Read>(r: &mut R) -> io::Result<i64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(i64::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R) -> Result<String> {
    let len = read_u64(r)? as usize;
    if len > (256 << 20) {
        bail!("GGUF string exceeds 256 MiB safety limit");
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn scalar_width(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}

fn skip_gguf_value<R: Read + Seek>(r: &mut R, vtype: u32, depth: usize) -> Result<()> {
    if depth > 4 {
        bail!("Nested GGUF array depth exceeded");
    }
    if vtype == 8 {
        let slen = read_u64(r)?;
        r.seek(SeekFrom::Current(slen as i64))?;
    } else if vtype == 9 {
        let elem = read_u32(r)?;
        let count = read_u64(r)?;
        if let Some(w) = scalar_width(elem) {
            let skip = w.checked_mul(count).context("GGUF array size overflow")?;
            r.seek(SeekFrom::Current(skip as i64))?;
        } else {
            for _ in 0..count {
                skip_gguf_value(r, elem, depth + 1)?;
            }
        }
    } else if let Some(w) = scalar_width(vtype) {
        r.seek(SeekFrom::Current(w as i64))?;
    } else {
        bail!("Unknown GGUF metadata type: {vtype}");
    }
    Ok(())
}

fn read_gguf_value<R: Read>(r: &mut R, vtype: u32, depth: usize) -> Result<GgufValue> {
    if depth > 4 {
        bail!("Nested GGUF array depth exceeded");
    }
    Ok(match vtype {
        0 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            GgufValue::UInt8(b[0])
        }
        1 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            GgufValue::Int8(b[0] as i8)
        }
        2 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            GgufValue::UInt16(u16::from_le_bytes(b))
        }
        3 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            GgufValue::Int16(i16::from_le_bytes(b))
        }
        4 => GgufValue::UInt32(read_u32(r)?),
        5 => GgufValue::Int32(read_i32(r)?),
        6 => {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            GgufValue::Float32(f32::from_le_bytes(b))
        }
        7 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            GgufValue::Bool(b[0] != 0)
        }
        8 => GgufValue::String(read_string(r)?),
        9 => {
            let elem = read_u32(r)?;
            let count = read_u64(r)? as usize;
            if count > 4_000_000 {
                bail!("GGUF array count exceeds 4M limit");
            }
            let mut arr = Vec::with_capacity(count);
            for _ in 0..count {
                arr.push(read_gguf_value(r, elem, depth + 1)?);
            }
            GgufValue::Array(arr)
        }
        10 => GgufValue::UInt64(read_u64(r)?),
        11 => GgufValue::Int64(read_i64(r)?),
        12 => {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            GgufValue::Float64(f64::from_le_bytes(b))
        }
        other => bail!("Unknown GGUF metadata type: {other}"),
    })
}

/// Read GGUF header, optionally skipping large tokenizer arrays when `include_tokenizer_arrays` is false,
/// and optionally reading the tensor directory when `include_tensors` is true.
pub fn read_gguf_header(
    path: &Path,
    include_tokenizer_arrays: bool,
    include_tensors: bool,
) -> Result<GgufHeader> {
    let file = File::open(path).with_context(|| format!("Failed to open GGUF: {}", path.display()))?;
    let mut r = BufReader::with_capacity(256 * 1024, file);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        bail!("Not a GGUF file: {}", path.display());
    }
    let version = read_u32(&mut r)?;
    let n_tensors = read_u64(&mut r)?;
    let n_kv = read_u64(&mut r)?;
    if !matches!(version, 2 | 3) || n_tensors > 2_000_000 || n_kv > 100_000 {
        bail!("Unsupported GGUF header (version={version}, tensors={n_tensors}, kv={n_kv})");
    }

    let mut metadata = HashMap::new();
    for _ in 0..n_kv {
        let key = read_string(&mut r)?;
        let vtype = read_u32(&mut r)?;
        if !include_tokenizer_arrays && vtype == 9 && key.starts_with("tokenizer.ggml.") {
            // Record presence with an empty placeholder array so callers know `tokenizer.ggml.tokens` exists.
            skip_gguf_value(&mut r, vtype, 0)?;
            metadata.insert(key, GgufValue::Array(Vec::new()));
        } else {
            let val = read_gguf_value(&mut r, vtype, 0)?;
            metadata.insert(key, val);
        }
    }

    let mut tensors = Vec::new();
    if include_tensors {
        tensors.reserve(n_tensors as usize);
        for _ in 0..n_tensors {
            let tname = read_string(&mut r)?;
            let ndims = read_u32(&mut r)? as usize;
            if !(1..=4).contains(&ndims) {
                bail!("Invalid GGUF tensor ndims={ndims} for {tname}");
            }
            let mut dims = Vec::with_capacity(ndims);
            let mut rank = 1usize;
            for idx in 0..ndims {
                let d = read_u64(&mut r)?;
                if d > 1 {
                    rank = idx + 1;
                }
                dims.push(d);
            }
            let ggml_type = read_u32(&mut r)?;
            let offset = read_u64(&mut r)?;
            tensors.push(GgufTensorInfo {
                name: tname,
                dims,
                rank,
                ggml_type,
                offset,
            });
        }
    }

    Ok(GgufHeader {
        version,
        n_tensors,
        n_kv,
        metadata,
        tensors,
    })
}

const MAYA_L_TOKEN_EMBD_TYPES: &[u32] = &[0, 8, 12, 14, 30];
const MAYA_L_MATRIX_TYPES: &[u32] = &[0, 8, 10, 11, 12, 14, 16, 17, 18, 21, 22, 23, 30, 39];
const MAYA_L_EXPERT_TYPES: &[u32] = &[10, 11, 12, 14, 16, 17, 18, 21, 22, 23, 39];
const MAYA_L_SCALAR_TYPES: &[u32] = &[0, 1, 8, 10, 11, 12, 14, 16, 17, 18, 21, 22, 23, 30, 39];

/// Inspect GGUF tensor directories (never weights) to detect Maya-L 1.2.48-gamma layouts and embedded MTP blocks.
/// Exact port of `nemochonk.py:inspect_maya_l_gguf`.
pub fn inspect_maya_l_gguf<P: AsRef<Path>>(files: &[P]) -> (bool, bool) {
    let mut saw_experts = false;
    let mut has_mtp = false;
    for path in files {
        let Ok(hdr) = read_gguf_header(path.as_ref(), false, true) else {
            return (false, false);
        };
        if hdr.n_tensors == 0 {
            return (false, false);
        }
        if let Some(arch) = hdr.metadata.get("general.architecture").and_then(|v| v.as_str()) {
            if arch != "nemochonk" {
                return (false, false);
            }
        }
        for t in &hdr.tensors {
            if t.name == "mtp_norm.weight"
                || t.name.contains(".nextn.")
                || t.name.starts_with("blk.40.")
                || t.name.starts_with("mtp_layers.")
                || t.name.starts_with("mtp.")
                || t.name.starts_with("nextn.")
            {
                has_mtp = true;
            }
            if t.name == "token_embd.weight" {
                if !MAYA_L_TOKEN_EMBD_TYPES.contains(&t.ggml_type) {
                    return (false, false);
                }
            } else if t.name.ends_with("ffn_up_exps.weight")
                || t.name.ends_with("ffn_down_exps.weight")
                || t.name.ends_with("ffn_gate_exps.weight")
                || t.name.ends_with("routed_expert_up_proj.weight")
                || t.name.ends_with("routed_expert_down_proj.weight")
            {
                if !MAYA_L_EXPERT_TYPES.contains(&t.ggml_type) {
                    return (false, false);
                }
                saw_experts = true;
            } else if t.rank >= 2 {
                if !MAYA_L_MATRIX_TYPES.contains(&t.ggml_type) {
                    return (false, false);
                }
            } else if !MAYA_L_SCALAR_TYPES.contains(&t.ggml_type) {
                return (false, false);
            }
        }
    }
    (saw_experts, has_mtp)
}

#[derive(Debug, Clone)]
pub struct PolyArchSpec {
    pub family: &'static str,
    pub arch: &'static str,
    pub title: &'static str,
    pub kv_int8: &'static str,
    pub default_context: u64,
    pub max_context: u64,
}

pub fn poly_arch_spec(arch: &str) -> Option<PolyArchSpec> {
    Some(match arch {
        "muse-glimmer" | "muse_glimmer" => PolyArchSpec {
            family: "muse-glimmer",
            arch: "muse-glimmer",
            title: "Muse Glimmer 1.5",
            kv_int8: "q8_0",
            default_context: 32768,
            max_context: 4_194_304,
        },
        "inkling2" => PolyArchSpec {
            family: "inkling-2-mini",
            arch: "inkling2",
            title: "Inkling-2-Mini",
            kv_int8: "q8_0",
            default_context: 32768,
            max_context: 16_777_216,
        },
        "inkling2_loop" => PolyArchSpec {
            family: "inkling-2-mini",
            arch: "inkling2_loop",
            title: "Inkling-2-Mini",
            kv_int8: "q8_0",
            default_context: 32768,
            max_context: 16_777_216,
        },
        "gemma4" => PolyArchSpec {
            family: "gemma4",
            arch: "gemma4",
            title: "Gemma 4",
            kv_int8: "int8",
            default_context: 32768,
            max_context: 4_194_304,
        },
        "qwen4exp" => PolyArchSpec {
            family: "thinkingcap-qwen4",
            arch: "qwen4exp",
            title: "Qwen4 MoE",
            kv_int8: "q8_0",
            default_context: 131072,
            max_context: 4_194_304,
        },
        "qwen35moe" => PolyArchSpec {
            family: "ornith122",
            arch: "qwen35moe",
            title: "Qwen3.6 / Ornith MoE",
            kv_int8: "q8_0",
            default_context: 131072,
            max_context: 4_194_304,
        },
        "clover_moe" => PolyArchSpec {
            family: "clover",
            arch: "clover_moe",
            title: "Clover MoE",
            kv_int8: "q8_0",
            default_context: 131072,
            max_context: 4_194_304,
        },
        "glm5-next" => PolyArchSpec {
            family: "glm",
            arch: "glm5-next",
            title: "GLM-5 Next",
            kv_int8: "fp16",
            default_context: 131072,
            max_context: 4_194_304,
        },
        "glm5next" => PolyArchSpec {
            family: "glm",
            arch: "glm5next",
            title: "GLM-5 Next",
            kv_int8: "fp16",
            default_context: 131072,
            max_context: 4_194_304,
        },
        "glm_moe_dsa" => PolyArchSpec {
            family: "glm",
            arch: "glm_moe_dsa",
            title: "GLM-5 Next",
            kv_int8: "fp16",
            default_context: 131072,
            max_context: 4_194_304,
        },
        "deepseek4" => PolyArchSpec {
            family: "deepseek",
            arch: "deepseek4",
            title: "DeepSeek v4",
            kv_int8: "fp16",
            default_context: 131072,
            max_context: 4_194_304,
        },
        "deepseek_v2" => PolyArchSpec {
            family: "deepseek",
            arch: "deepseek_v2",
            title: "DeepSeek v4",
            kv_int8: "fp16",
            default_context: 131072,
            max_context: 4_194_304,
        },
        "lfm2moe" => PolyArchSpec {
            family: "lfm25",
            arch: "lfm2moe",
            title: "LFM 2.5 MoE",
            kv_int8: "q8_0",
            default_context: 32768,
            max_context: 4_194_304,
        },
        "flint" => PolyArchSpec {
            family: "flint",
            arch: "flint",
            title: "Flint",
            kv_int8: "q8_0",
            default_context: 131072,
            max_context: 4_194_304,
        },
        "kolibri1" => PolyArchSpec {
            family: "kolibri",
            arch: "kolibri1",
            title: "Kolibri",
            kv_int8: "q8_0",
            default_context: 32768,
            max_context: 4_194_304,
        },
        "laguna" => PolyArchSpec {
            family: "groot",
            arch: "laguna",
            title: "Laguna",
            kv_int8: "q8_0",
            default_context: 131072,
            max_context: 4_194_304,
        },
        _ => return None,
    })
}

pub fn family_allowed_archs(family: &str) -> Option<&'static [&'static str]> {
    Some(match family {
        "muse-glimmer" => &["muse-glimmer", "muse_glimmer"],
        "inkling-2-mini" | "inkling-poly" => &["inkling2", "inkling2_loop"],
        "gemma4" => &["gemma4"],
        "thinkingcap-qwen4" | "qwen4-gsq" | "qwen4-35b-a3b" => &["qwen4exp"],
        "ornith122" | "qwen36" | "ornith" | "tiel" => &["qwen35moe"],
        "clover" => &["clover_moe"],
        "glm" => &["glm5-next", "glm5next", "glm_moe_dsa"],
        "deepseek" => &["deepseek4", "deepseek_v2"],
        "lfm25" => &["lfm2moe"],
        "flint" => &["flint"],
        "kolibri" | "minicpmv" => &["kolibri1"],
        "groot" => &["laguna"],
        _ => return None,
    })
}

pub fn resolve_poly_kv_flag(spec: &PolyArchSpec, kv_raw: &str) -> Result<String> {
    let clean = kv_raw.trim().to_lowercase();
    let clean = if clean.is_empty() { "int8" } else { clean.as_str() };
    match clean {
        "int8" | "q8_0" | "int8k" => Ok(spec.kv_int8.to_string()),
        "q4_0" | "k8v4" => {
            if matches!(
                spec.arch,
                "qwen4exp" | "qwen35moe" | "clover_moe" | "inkling2" | "inkling2_loop"
            ) {
                Ok("q4_0".to_string())
            } else {
                Ok(spec.kv_int8.to_string())
            }
        }
        "fp16" => Ok("fp16".to_string()),
        _ => bail!("Unsupported KV cache format for {}: {kv_raw}", spec.title),
    }
}

pub fn is_auxiliary_gguf(candidate: &Path) -> bool {
    if let Ok(hdr) = read_gguf_header(candidate, false, false) {
        let gtype = hdr
            .metadata
            .get("general.type")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let arch = hdr
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if !gtype.is_empty() && gtype != "model" {
            return true;
        }
        if matches!(arch, "clip" | "adapter" | "lora")
            || hdr.metadata.contains_key("clip.projector_type")
        {
            return true;
        }
        if !hdr.metadata.contains_key("tokenizer.ggml.tokens") {
            return true;
        }
        return false;
    }
    let lower = candidate
        .file_name()
        .map(|s| s.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    lower.starts_with("mmproj-") || lower.starts_with("mtp-") || lower.starts_with("dflash")
}

pub fn collect_gguf_files(source: &Path, allow_symlinks: bool) -> Result<(PathBuf, Vec<PathBuf>)> {
    let split_re = Regex::new(r"(?i)^(.+)-(\d{5})-of-(\d{5})\.gguf$").unwrap();
    let (folder, files) = if source.is_file() {
        let parent = crate::paths::canonicalize_plain(
            source.parent().context("Missing parent folder")?,
        )?;
        let fname = source
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        if let Some(caps) = split_re.captures(&fname) {
            let prefix = &caps[1];
            let count: usize = caps[3].parse().unwrap_or(0);
            if !(1..=1024).contains(&count) {
                bail!("Invalid split GGUF shard count.");
            }
            let list = (1..=count)
                .map(|i| parent.join(format!("{prefix}-{i:05}-of-{count:05}.gguf")))
                .collect();
            (parent, list)
        } else {
            if !fname.to_lowercase().ends_with(".gguf") {
                bail!("Invalid GGUF model file.");
            }
            (parent.clone(), vec![parent.join(fname)])
        }
    } else {
        let folder = crate::paths::canonicalize_plain(source)?;
        let mut candidates: Vec<PathBuf> = fs::read_dir(&folder)?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .map(|e| e.to_string_lossy().eq_ignore_ascii_case("gguf"))
                    .unwrap_or(false)
            })
            .collect();
        candidates.sort();
        let list: Vec<PathBuf> = candidates
            .into_iter()
            .filter(|p| !is_auxiliary_gguf(p))
            .collect();
        (folder, list)
    };

    if files.is_empty() {
        bail!("Missing or incomplete model files.");
    }
    for p in &files {
        if !p.is_file() {
            bail!("Missing or incomplete model files.");
        }
        if !allow_symlinks && !source.is_file() {
            if let Ok(meta) = fs::symlink_metadata(p) {
                if meta.file_type().is_symlink() {
                    bail!("Unexpected symlink in model directory: {}", p.display());
                }
            }
        }
    }
    Ok((folder, files))
}

pub fn inspect_poly_gguf(first: &Path, expected_family: Option<&str>) -> Result<(GgufHeader, PolyArchSpec)> {
    let hdr = read_gguf_header(first, false, false)?;
    let arch = hdr
        .metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let Some(spec) = poly_arch_spec(arch) else {
        bail!("Unsupported strata-poly GGUF architecture: {arch:?}.");
    };
    if let Some(fam) = expected_family {
        if let Some(allowed) = family_allowed_archs(fam) {
            if !allowed.contains(&arch) {
                bail!("Expected {fam} GGUF architecture ({allowed:?}), got {arch:?}.");
            }
        }
    }
    if let Some(gtype) = hdr.metadata.get("general.type").and_then(|v| v.as_str()) {
        if gtype != "model" {
            bail!("This GGUF is an auxiliary file or adapter, not a full language model.");
        }
    }
    if !hdr.metadata.contains_key("tokenizer.ggml.tokens") {
        bail!("GGUF is missing embedded tokenizer metadata.");
    }
    let tok_model = hdr
        .metadata
        .get("tokenizer.ggml.model")
        .and_then(|v| v.as_str())
        .unwrap_or("gpt2");
    if tok_model == "gpt2" && !hdr.metadata.contains_key("tokenizer.ggml.merges") {
        bail!("GGUF is missing embedded tokenizer metadata.");
    }
    Ok((hdr, spec))
}
