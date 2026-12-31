//! Model catalog, PolyStrata Hub manifests (`polyHub`), NemoChonk family discovery,
//! hardware recommendations (`ISTA-DASLab -> Unsloth -> Gyro`), and DFlash2/MTP drafting plans.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Result;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use strata_core::hardware::{GpuDevice, HardwareReport};

pub const DEFAULT_NEMOCHONK_JSON: &str =
    include_str!("../../../../packaging/linux/nemochonk.json");
pub const THINKINGCAP_QWEN4_JSON: &str =
    include_str!("../../../../upstream/polystrata/terminal/data/thinkingcap-qwen4.json");

pub const NEMOCHONK_NOTICE: &str =
    "Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya";

pub const FALLBACK_CONTEXTS: &[u64] = &[
    8192, 32768, 65536, 131072, 204800, 262144, 393216, 524288,
];

pub const POLY_FAMILIES: &[&str] = &[
    "glm",
    "deepseek",
    "lfm25",
    "flint",
    "clover",
    "gemma4",
    "tiel",
    "minicpmv",
    "kolibri",
    "groot",
    "ornith122",
    "qwen4-gsq",
    "thinkingcap-qwen4",
    "nemochonk",
    "nemochonk-uncensored",
    "nemochonk-maya",
    "muse-glimmer",
    "inkling-poly",
];

pub const DRAFTER_MIB: &[(&str, u64)] = &[
    ("dflash2", 890),
    ("dflash2_selq4", 715),
    ("mtp", 1082),
    ("off", 0),
];

pub const TIER_SYSTEM_RESERVE_GB: f64 = 5.0;
pub const GYRO_ROOM_GB: f64 = 4.0;
pub const MTP_FETCH_GB: f64 = 2.01;

pub const PACK_NAME: &str = "qwen3.8-flash-next-dflash2.q4_0.pack";
pub const PACK_BYTES: u64 = 522_458_112;
pub const CONVERTED_NAME: &str = "qwen3.8-flash-next-dflash2.q4_0-selq4.pack";
pub const CONVERTED_BYTES: u64 = 339_694_592;
pub const TUNED_NAME: &str = "qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack";
pub const TUNED_BYTES: u64 = 339_694_592;
pub const TUNED_BF16_NAME: &str = "qwen3.8-flash-next-dflash2.strata1.q4_0-bf16sel.pack";
pub const TUNED_BF16_BYTES: u64 = 522_458_112;
pub const LEGACY_PACK_NAME: &str = "qwen3.8-flash-next-dflash2.q8.pack";

pub fn drafter_mib(kind: &str) -> u64 {
    DRAFTER_MIB
        .iter()
        .find(|(k, _)| *k == kind)
        .map(|(_, v)| *v)
        .unwrap_or(0)
}

pub fn drafter_gb(kind: &str) -> f64 {
    let mib = drafter_mib(kind) as f64;
    ((mib / 10.0 + 0.5).floor()) / 100.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelBuildSpec {
    pub model: String,
    pub about: String,
    pub download_gb: f64,
    pub ram_gb: f64,
    pub arena_gb: Option<f64>,
    pub ple_gb: Option<f64>,
    pub vision: Option<bool>,
    pub mem_total: bool,
    pub experimental: bool,
    pub engine_min: Option<String>,
    pub draft: Option<String>,
    pub draft_model: Option<String>,
    pub shards: Option<usize>,
    pub file_template: Option<String>,
    pub hf: Option<String>,
    pub mmproj_hf: Option<String>,
    pub sha256: HashMap<String, (u64, String)>,
}

impl ModelBuildSpec {
    fn simple(model: &str, about: &str, download_gb: f64, ram_gb: f64, arena_gb: f64) -> Self {
        Self {
            model: model.to_string(),
            about: about.to_string(),
            download_gb,
            ram_gb,
            arena_gb: Some(arena_gb),
            ple_gb: None,
            vision: None,
            mem_total: false,
            experimental: false,
            engine_min: None,
            draft: None,
            draft_model: None,
            shards: None,
            file_template: None,
            hf: None,
            mmproj_hf: None,
            sha256: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FamilySpec {
    pub family: String,
    pub title: String,
    pub about: String,
    pub tag: String,
    pub engine: Option<String>,
    pub arch: Option<String>,
    pub vision: bool,
    pub experimental: bool,
    pub draft: Option<String>,
    pub has_dflash2: bool,
    pub hf: Option<String>,
    pub file_template: Option<String>,
    pub shards: Option<usize>,
    pub shard2_file: Option<String>,
    pub mmproj: Option<String>,
    pub mmproj_hf: Option<String>,
    pub sha256: HashMap<String, (u64, String)>,
    pub models: Vec<ModelBuildSpec>,
}

#[derive(Debug, Clone, Deserialize)]
struct ThinkingCapJson {
    repo: String,
    revision: String,
    files: BTreeMap<String, (u64, String)>,
    sizes: BTreeMap<String, ThinkingCapSize>,
}

#[derive(Debug, Clone, Deserialize)]
struct ThinkingCapSize {
    about: String,
    download_gb: f64,
    arena_gb: f64,
    ple_gb: Option<f64>,
    ram_gb: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NemoChonkFamilySpec {
    pub title: String,
    pub repo: String,
    pub revision: String,
    pub builds: BTreeMap<String, Vec<(String, u64, String)>>,
    #[serde(default)]
    pub projector: Option<(String, u64, String)>,
}

pub fn load_nemochonk_specs(package_or_root: Option<&Path>) -> BTreeMap<String, NemoChonkFamilySpec> {
    if let Some(base) = package_or_root {
        let candidates = [
            base.join("integrations/nemochonk.json"),
            base.join("nemochonk.json"),
            base.parent()
                .map(|p| p.join("integrations/nemochonk.json"))
                .unwrap_or_default(),
        ];
        for cand in candidates {
            if cand.is_file() {
                if let Ok(raw) = fs::read_to_string(&cand) {
                    if let Ok(parsed) = serde_json::from_str(&raw) {
                        return parsed;
                    }
                }
            }
        }
    }
    serde_json::from_str(DEFAULT_NEMOCHONK_JSON).unwrap_or_default()
}

pub fn nemochonk_cards(hw: &HardwareReport) -> Vec<usize> {
    hw.gpus
        .iter()
        .filter(|g| {
            g.usable
                && g.vendor.eq_ignore_ascii_case("amd")
                && strata_core::hardware::is_supported_hip_arch(&g.arch)
        })
        .map(|g| g.index)
        .collect()
}

pub fn nemochonk_cards_from_value(hw: &Value) -> Vec<usize> {
    let Some(gpus) = hw.get("gpus").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for g in gpus {
        let usable = g.get("usable").and_then(|v| v.as_bool()).unwrap_or(true);
        let vendor = g.get("vendor").and_then(|v| v.as_str()).unwrap_or("amd");
        let arch = g.get("arch").and_then(|v| v.as_str()).unwrap_or("");
        if usable
            && vendor.eq_ignore_ascii_case("amd")
            && strata_core::hardware::is_supported_hip_arch(arch)
        {
            if let Some(idx) = g.get("index").and_then(|v| v.as_u64()) {
                out.push(idx as usize);
            }
        }
    }
    out
}

pub fn nemochonk_engine(root: &Path, family: &str) -> PathBuf {
    let exe_name = if cfg!(windows) {
        "maya-nemochonk.exe"
    } else {
        "maya-nemochonk"
    };
    if let Ok(explicit) = std::env::var("STRATA_NEMOCHONK_ENGINE") {
        let p = PathBuf::from(explicit.trim());
        if p.is_file() {
            return p;
        }
    }
    let mut dir = root.join("engine-poly");
    if family == "nemochonk-maya" {
        dir = dir.join("maya-l");
    }
    let direct = dir.join(exe_name);
    if direct.is_file() {
        return direct;
    }
    let comp_engine = strata_core::paths::components_dir().join("engine");
    if let Ok(entries) = fs::read_dir(&comp_engine) {
        for entry in entries.flatten() {
            let mut cdir = entry.path();
            if family == "nemochonk-maya" {
                let maya = cdir.join("maya-l").join(exe_name);
                if maya.is_file() {
                    return maya;
                }
            }
            cdir = cdir.join(exe_name);
            if cdir.is_file() {
                return cdir;
            }
        }
    }
    direct
}

/// Exact port of `nemochonk.py::catalog(root, install, hw)`.
pub fn nemochonk_catalog(
    root: &Path,
    install: &Path,
    hw: &Value,
    package_override: Option<&Path>,
) -> Vec<Value> {
    if nemochonk_cards_from_value(hw).is_empty() {
        return Vec::new();
    }
    let specs = load_nemochonk_specs(package_override.or(Some(root)));
    let order = ["nemochonk", "nemochonk-uncensored", "nemochonk-maya"];
    let mut keys: Vec<String> = order
        .iter()
        .filter(|k| specs.contains_key(**k))
        .map(|k| (*k).to_string())
        .collect();
    for k in specs.keys() {
        if !keys.contains(k) {
            keys.push(k.clone());
        }
    }

    let mut out = Vec::new();
    for family in keys {
        let Some(spec) = specs.get(&family) else {
            continue;
        };
        if !nemochonk_engine(root, &family).is_file() {
            continue;
        }
        let maya = family == "nemochonk-maya";
        let maya_engine_present = nemochonk_engine(root, "nemochonk-maya").is_file();

        // Preserve build ordering from nemochonk.json (Q2_K, Q3_K_M, Q4_K_M, Q6_K, Q8_0, MXFP4).
        let build_order = ["Q2_K", "Q3_K_M", "Q4_K_M", "Q6_K", "Q8_0", "MXFP4"];
        let mut quant_keys: Vec<String> = build_order
            .iter()
            .filter(|q| spec.builds.contains_key(**q))
            .map(|q| (*q).to_string())
            .collect();
        for q in spec.builds.keys() {
            if !quant_keys.contains(q) {
                quant_keys.push(q.clone());
            }
        }

        let mut sizes = Vec::new();
        for quant in quant_keys {
            let Some(parts) = spec.builds.get(&quant) else {
                continue;
            };
            let tag = format!("{family}-{}", quant.to_lowercase());
            let mut siblings = Vec::with_capacity(parts.len());
            let mut weights_bytes = 0u64;
            for (name, size, sha) in parts {
                weights_bytes += *size;
                siblings.push(json!({
                    "rfilename": name,
                    "size": size,
                    "lfs": { "sha256": sha },
                }));
            }
            let mut total_bytes = weights_bytes;
            let mut hub = Map::new();
            hub.insert("repo".to_string(), json!(spec.repo));
            hub.insert("revision".to_string(), json!(spec.revision));
            hub.insert("arch".to_string(), json!("nemochonk"));
            hub.insert("siblings".to_string(), Value::Array(siblings));
            if maya {
                if let Some((ref p_path, p_size, ref p_sha)) = spec.projector {
                    hub.insert(
                        "projector".to_string(),
                        json!({
                            "rfilename": p_path,
                            "size": p_size,
                            "lfs": { "sha256": p_sha },
                        }),
                    );
                    total_bytes += p_size;
                }
            }
            let embedded =
                maya || (matches!(quant.as_str(), "Q4_K_M" | "Q6_K") && maya_engine_present);
            let installed = install.join(format!("strata-{tag}.json")).is_file();
            let mut size_obj = Map::new();
            size_obj.insert("model".to_string(), json!(quant));
            size_obj.insert("id".to_string(), json!(tag));
            size_obj.insert("about".to_string(), json!(quant));
            size_obj.insert("experimental".to_string(), json!(true));
            size_obj.insert("images".to_string(), json!(embedded));
            size_obj.insert(
                "polyDraft".to_string(),
                json!(if embedded { "mtp" } else { "none" }),
            );
            if embedded {
                size_obj.insert("imagesCapable".to_string(), json!(true));
            }
            size_obj.insert("installed".to_string(), json!(installed));
            size_obj.insert("polyEngine".to_string(), json!(true));
            size_obj.insert("download_gb".to_string(), json!((total_bytes as f64) / 1e9));
            size_obj.insert(
                "memory_gb".to_string(),
                json!((weights_bytes as f64) / (1024.0 * 1024.0 * 1024.0) + 1.0),
            );
            size_obj.insert("polyHub".to_string(), Value::Object(hub));
            sizes.push(Value::Object(size_obj));
        }
        let any_images = sizes
            .iter()
            .any(|s| s.get("images").and_then(|v| v.as_bool()) == Some(true));
        out.push(json!({
            "family": family,
            "title": spec.title,
            "about": NEMOCHONK_NOTICE,
            "experimental": true,
            "images": any_images,
            "sizes": sizes,
        }));
    }
    out
}

/// Exact port of `polystrata_bridge.py::hub_shards(spec, model)`.
pub fn hub_shards(spec: &FamilySpec, model: &str) -> Option<Value> {
    if spec.engine.as_deref() != Some("poly") || !spec.vision || spec.shard2_file.is_some() {
        return None;
    }
    let build = spec.models.iter().find(|m| m.model == model)?;
    let source = build.hf.as_deref().or(spec.hf.as_deref()).unwrap_or("");
    let (repo, revision) = parse_hf_resolve_source(source)?;
    let shards = build.shards.or(spec.shards)?;
    let file_tpl = build
        .file_template
        .as_deref()
        .or(spec.file_template.as_deref())?;
    if shards == 0 {
        return None;
    }

    let lookup_pin = |name: &str| -> Option<(u64, String)> {
        if let Some(p) = build.sha256.get(name).or_else(|| spec.sha256.get(name)) {
            return Some(p.clone());
        }
        let base = Path::new(name).file_name()?.to_string_lossy();
        build
            .sha256
            .get(base.as_ref())
            .or_else(|| spec.sha256.get(base.as_ref()))
            .cloned()
    };

    let mut siblings = Vec::with_capacity(shards);
    for i in 1..=shards {
        let name = file_tpl
            .replace("{q}", model)
            .replace("{i}", &i.to_string());
        let (sz, sha) = lookup_pin(&name)?;
        siblings.push(json!({
            "rfilename": name,
            "size": sz,
            "lfs": { "sha256": sha },
        }));
    }

    let mmproj_name = spec.mmproj.as_deref()?;
    let mmproj_source = build
        .mmproj_hf
        .as_deref()
        .or(spec.mmproj_hf.as_deref())
        .unwrap_or("");
    if mmproj_source != source {
        return None;
    }
    let (p_sz, p_sha) = lookup_pin(mmproj_name)?;

    let mut manifest = Map::new();
    manifest.insert("repo".to_string(), json!(repo));
    manifest.insert("revision".to_string(), json!(revision));
    manifest.insert("siblings".to_string(), Value::Array(siblings));
    if let Some(ref arch) = spec.arch {
        manifest.insert("arch".to_string(), json!(arch));
    }
    manifest.insert(
        "projector".to_string(),
        json!({
            "rfilename": mmproj_name,
            "size": p_sz,
            "lfs": { "sha256": p_sha },
        }),
    );
    Some(Value::Object(manifest))
}

fn parse_hf_resolve_source(source: &str) -> Option<(String, String)> {
    // Strip scheme + authority if present, then split on `/resolve/`.
    let path_part = if let Some(idx) = source.find("://") {
        let after_scheme = &source[idx + 3..];
        let slash = after_scheme.find('/')?;
        &after_scheme[slash..]
    } else {
        source
    };
    let trimmed = path_part.trim_matches('/');
    let (repo, rest) = trimmed.split_once("/resolve/")?;
    let rev = rest.split('/').next().unwrap_or(rest);
    if repo.is_empty() || rev.is_empty() {
        return None;
    }
    Some((repo.to_string(), rev.to_string()))
}

pub fn builtin_families() -> Vec<FamilySpec> {
    let shared_flash_next = |include_q2_0: bool| -> Vec<ModelBuildSpec> {
        let mut v = Vec::new();
        if include_q2_0 {
            v.push(ModelBuildSpec::simple(
                "Q2_0",
                "2-bit, the fastest",
                66.4,
                48.0,
                34.0,
            ));
        }
        v.push(ModelBuildSpec::simple(
            "IQ2_XS",
            "2-bit i-quant, a little better quality, close in speed",
            68.0,
            48.0,
            35.5,
        ));
        v.push(ModelBuildSpec::simple(
            "IQ3_XXS",
            "3-bit i-quant, better quality, slower (more CPU work per token)",
            75.8,
            60.0,
            42.9,
        ));
        v.push(ModelBuildSpec::simple(
            "IQ3_S",
            "3.5-bit i-quant, the best quality (matches the full model), the slowest; needs a 64 GB PC with little else running",
            83.6,
            62.0,
            50.3,
        ));
        v
    };

    let unsloth_models = vec![
        ModelBuildSpec::simple("UD-IQ1_M", "~1-bit (Unsloth Dynamic v3.1), the smallest download", 68.0, 48.0, 34.8),
        ModelBuildSpec::simple("UD-Q2_0", "2-bit (Unsloth Dynamic v3.1)", 70.5, 48.0, 37.4),
        ModelBuildSpec::simple("UD-IQ2_XS", "2-bit i-quant (Unsloth Dynamic v3.1)", 75.8, 48.0, 42.3),
        ModelBuildSpec::simple("UD-Q2_K_XL", "2-bit (Unsloth Dynamic v3.1) with some 3-bit experts", 79.6, 48.0, 46.0),
        ModelBuildSpec::simple("UD-IQ3_XXS", "3-bit i-quant (Unsloth Dynamic v3.1)", 83.6, 48.0, 50.3),
        ModelBuildSpec::simple("UD-Q3_K_XL", "3-bit (Unsloth Dynamic v3.1) with some 4-bit experts", 89.5, 48.0, 56.2),
        ModelBuildSpec::simple("UD-IQ4_XS", "~4-bit i-quant (Unsloth Dynamic), between IQ3_S and UD-Q4_K_XL in quality", 93.7, 48.0, 59.5),
        ModelBuildSpec::simple("UD-IQ4_XS-v31", "~4-bit i-quant (Unsloth Dynamic v3.1), a newer file than UD-IQ4_XS with other tensor types", 93.7, 48.0, 60.4),
        ModelBuildSpec::simple("UD-Q4_K_XL", "4-bit (Unsloth Dynamic): K-quant experts, between UD-IQ4_XS and UD-Q5_K_XL in quality", 111.3, 48.0, 77.0),
        ModelBuildSpec::simple("UD-Q5_K_XL", "5-bit (Unsloth Dynamic): Q5_K experts with Q8_0 downs, close to Q8_0 in quality", 158.3, 108.0, 98.4),
        ModelBuildSpec::simple("UD-Q6_K_XL", "6-bit (Unsloth Dynamic): Q6_K experts with Q8_0 downs", 169.2, 118.0, 109.2),
        ModelBuildSpec::simple("Q8_0", "8-bit, the reference quality (every expert Q8_0); for a 192 GB PC", 188.2, 136.0, 128.3),
    ];

    let mut gyro_s = ModelBuildSpec::simple(
        "Gyro-S",
        "the smallest option, for PCs with little memory (27.6 GB of VRAM + RAM together); lower quality than the 2-3-bit sizes, and the 2-bit Q2_0 decodes faster",
        58.5,
        27.6,
        25.8,
    );
    gyro_s.mem_total = true;
    gyro_s.engine_min = Some("0.1.45.1".to_string());
    let mut gyro_m = ModelBuildSpec::simple(
        "Gyro-M",
        "about IQ3_XXS quality with about 20% less GPU memory (35 GB of VRAM + RAM together); decodes about 16-21% slower than Q2_0 on 12 GB cards",
        92.0,
        35.0,
        32.1,
    );
    gyro_m.mem_total = true;
    gyro_m.engine_min = Some("0.1.45.1".to_string());

    let tc: ThinkingCapJson = serde_json::from_str(THINKINGCAP_QWEN4_JSON).expect("thinkingcap-qwen4.json");
    let tc_hf = format!("https://huggingface.co/{}/resolve/{}/", tc.repo, tc.revision);
    let tc_order = ["IQ4_XS", "Q4_K_M", "Q6_K", "Q8_0", "BF16"];
    let mut tc_models = Vec::new();
    for q in tc_order {
        if let Some(sz) = tc.sizes.get(q) {
            let mut m = ModelBuildSpec::simple(q, &sz.about, sz.download_gb, sz.ram_gb, sz.arena_gb);
            m.ple_gb = sz.ple_gb;
            m.draft = Some("own".to_string());
            tc_models.push(m);
        }
    }
    let tc_hashes: HashMap<String, (u64, String)> = tc.files.into_iter().collect();

    let mut muse_q4 = ModelBuildSpec::simple(
        "UD-Q4_K_XL",
        "4-bit Unsloth Dynamic GGUF for Muse Glimmer 1.5 30B",
        18.6,
        22.0,
        16.5,
    );
    muse_q4.draft_model = Some("model.safetensors".to_string());
    let mut muse_q8 = ModelBuildSpec::simple(
        "Q8_0",
        "8-bit GGUF for Muse Glimmer 1.5 30B",
        32.4,
        36.0,
        30.1,
    );
    muse_q8.draft_model = Some("model.safetensors".to_string());

    vec![
        FamilySpec {
            family: "qwen".to_string(),
            title: "Qwen3.8-Flash-Next".to_string(),
            about: "the original model (ISTA-DASLab GSQ-RCO)".to_string(),
            tag: String::new(),
            engine: None,
            arch: Some("qwen4exp".to_string()),
            vision: true,
            experimental: false,
            draft: Some("mtp".to_string()),
            has_dflash2: true,
            hf: None,
            file_template: None,
            shards: None,
            shard2_file: None,
            mmproj: None,
            mmproj_hf: None,
            sha256: HashMap::new(),
            models: shared_flash_next(true),
        },
        FamilySpec {
            family: "swift".to_string(),
            title: "Swift 1.5".to_string(),
            about: "thinks much shorter (-63% thinking tokens, 1.8x sooner answers by its authors' numbers)".to_string(),
            tag: "swift-".to_string(),
            engine: None,
            arch: Some("qwen4exp".to_string()),
            vision: true,
            experimental: false,
            draft: Some("mtp".to_string()),
            has_dflash2: false,
            hf: None,
            file_template: None,
            shards: None,
            shard2_file: None,
            mmproj: None,
            mmproj_hf: None,
            sha256: HashMap::new(),
            models: shared_flash_next(false),
        },
        FamilySpec {
            family: "coder".to_string(),
            title: "Qwen3.8-Flash-Next Coder".to_string(),
            about: "half the experts (code, tools, images kept): needs ~32 GB of RAM, faster; weaker outside coding".to_string(),
            tag: "coder-".to_string(),
            engine: None,
            arch: Some("qwen4exp".to_string()),
            vision: true,
            experimental: false,
            draft: Some("mtp".to_string()),
            has_dflash2: false,
            hf: None,
            file_template: None,
            shards: None,
            shard2_file: None,
            mmproj: None,
            mmproj_hf: None,
            sha256: HashMap::new(),
            models: vec![ModelBuildSpec::simple(
                "IQ1_M",
                "the Coder's only size: half the experts, stored like IQ3_S (3.5 bits)",
                58.4,
                32.0,
                23.4,
            )],
        },
        FamilySpec {
            family: "unsloth".to_string(),
            title: "Qwen3.8-Flash-Next (Unsloth)".to_string(),
            about: "Unsloth Dynamic 1- to 8-bit files: every expert in RAM where they fit, else part of them read from the SSD".to_string(),
            tag: "unsloth-".to_string(),
            engine: None,
            arch: Some("qwen4exp".to_string()),
            vision: true,
            experimental: false,
            draft: Some("mtp".to_string()),
            has_dflash2: true,
            hf: None,
            file_template: None,
            shards: None,
            shard2_file: None,
            mmproj: None,
            mmproj_hf: None,
            sha256: HashMap::new(),
            models: unsloth_models,
        },
        FamilySpec {
            family: "gyro".to_string(),
            title: "Qwen3.8-Flash-Next (Gyro)".to_string(),
            about: "Gyro-S (27.6 GB of memory) and Gyro-M (35 GB): memory-saving fallback sizes for PCs with little memory".to_string(),
            tag: "gyro-".to_string(),
            engine: None,
            arch: Some("qwen4exp".to_string()),
            vision: true,
            experimental: false,
            draft: Some("mtp".to_string()),
            has_dflash2: true,
            hf: None,
            file_template: None,
            shards: None,
            shard2_file: None,
            mmproj: None,
            mmproj_hf: None,
            sha256: HashMap::new(),
            models: vec![gyro_s, gyro_m],
        },
        FamilySpec {
            family: "nvfp4".to_string(),
            title: "Qwen3.8-Flash-Next (NVFP4)".to_string(),
            about: "4-bit NVFP4 experts, NVIDIA cards; a 128 GB download, ~80 GB of RAM to keep every expert in RAM".to_string(),
            tag: "nvfp4-".to_string(),
            engine: None,
            arch: Some("qwen4exp".to_string()),
            vision: true,
            experimental: false,
            draft: Some("mtp".to_string()),
            has_dflash2: false,
            hf: None,
            file_template: None,
            shards: None,
            shard2_file: None,
            mmproj: None,
            mmproj_hf: None,
            sha256: HashMap::new(),
            models: vec![
                ModelBuildSpec::simple("NVFP4", "4-bit NVFP4 experts, GPTQ", 128.0, 80.0, 68.0),
                ModelBuildSpec::simple("NVFP4-NVIDIA", "NVIDIA's own NVFP4 checkpoint", 128.0, 80.0, 68.0),
                ModelBuildSpec::simple("NVFP4-QAD", "NVIDIA's FP4, trained for FP4", 102.2, 80.0, 68.0),
            ],
        },
        FamilySpec {
            family: "glm".to_string(),
            title: "GLM 5.3 Flash".to_string(),
            about: "on strata-poly: Linux, one GPU, 64-128 GB of RAM".to_string(),
            tag: "glm-".to_string(),
            engine: Some("poly".to_string()),
            arch: Some("glm5next".to_string()),
            vision: false,
            experimental: true,
            draft: Some("own".to_string()),
            has_dflash2: false,
            hf: None,
            file_template: None,
            shards: None,
            shard2_file: None,
            mmproj: None,
            mmproj_hf: None,
            sha256: HashMap::new(),
            models: vec![
                ModelBuildSpec::simple("3.0BIT", "the whole model: 3-bit GSQ-RCO experts, Q4_K attention", 113.6, 96.0, 107.2),
                ModelBuildSpec::simple("UD-IQ2_XXS", "the whole model at about 2 bits (Unsloth)", 101.8, 82.0, 92.5),
                ModelBuildSpec::simple("REAP50-Q3_K_M", "half the routed experts (REAP50), 3-bit K-quant", 78.8, 60.0, 72.1),
            ],
        },
        FamilySpec {
            family: "deepseek".to_string(),
            title: "DeepSeek V4 Flash".to_string(),
            about: "on strata-poly: ~72 GB of RAM beside a 32 GB card; a 91 GB download, no images".to_string(),
            tag: "dsv4-".to_string(),
            engine: Some("poly".to_string()),
            arch: Some("deepseek4".to_string()),
            vision: false,
            experimental: true,
            draft: Some("own".to_string()),
            has_dflash2: false,
            hf: None,
            file_template: None,
            shards: None,
            shard2_file: None,
            mmproj: None,
            mmproj_hf: None,
            sha256: HashMap::new(),
            models: vec![ModelBuildSpec::simple(
                "UD-IQ2_XXS",
                "2-bit i-quant experts (Unsloth Dynamic), 3-bit and MXFP4 where they write",
                90.9,
                72.0,
                83.9,
            )],
        },
        FamilySpec {
            family: "lfm25".to_string(),
            title: "LFM2.5-24B-A2B".to_string(),
            about: "on the strata-poly engine: a 15 GB file, ~20 GB of RAM beside an 8 GB card; no images".to_string(),
            tag: "lfm25-".to_string(),
            engine: Some("poly".to_string()),
            arch: Some("lfm2moe".to_string()),
            vision: false,
            experimental: true,
            draft: None,
            has_dflash2: false,
            hf: None,
            file_template: None,
            shards: None,
            shard2_file: None,
            mmproj: None,
            mmproj_hf: None,
            sha256: HashMap::new(),
            models: vec![
                ModelBuildSpec::simple("UD-Q4_K_XL", "4-bit experts (Unsloth Dynamic)", 14.9, 20.0, 14.0),
                ModelBuildSpec::simple("UD-Q3_K_XL", "3-bit i-quant experts: the least RAM", 10.9, 16.0, 10.2),
                ModelBuildSpec::simple("QAD-Q4_0", "Liquid AI's 4-bit file, trained for that quantization", 13.6, 18.0, 12.9),
                ModelBuildSpec::simple("UD-Q6_K_XL", "6-bit experts, 8-bit where they write", 21.9, 27.0, 20.9),
                ModelBuildSpec::simple("Q8_0", "8-bit throughout", 25.5, 31.0, 24.4),
            ],
        },
        FamilySpec {
            family: "inkling".to_string(),
            title: "Inkling 2 Mini".to_string(),
            about: "experimental, on the strata-poly engine; reads pictures; 9.7 to 18.2 GB".to_string(),
            tag: "inkling-".to_string(),
            engine: Some("poly".to_string()),
            arch: Some("inkling2".to_string()),
            vision: true,
            experimental: true,
            draft: Some("dflash2".to_string()),
            has_dflash2: false,
            hf: None,
            file_template: None,
            shards: None,
            shard2_file: None,
            mmproj: None,
            mmproj_hf: None,
            sha256: HashMap::new(),
            models: vec![
                ModelBuildSpec::simple("IQ3_S", "3.5-bit GSQ-RCO mixed quantization (ISTA-DASLab)", 12.0, 15.0, 9.52),
                ModelBuildSpec::simple("UD-Q4_K_XL", "4-bit experts (Unsloth Dynamic)", 18.2, 21.0, 15.80),
                ModelBuildSpec::simple("UD-Q3_K_XL", "3-bit i-quant and 4-bit experts mixed", 14.2, 17.0, 12.20),
                ModelBuildSpec::simple("UD-Q2_K_XL", "1- to 2-bit experts: the smallest", 9.7, 13.0, 7.89),
            ],
        },
        FamilySpec {
            family: "inkling-poly".to_string(),
            title: "Inkling 2 Mini (Poly)".to_string(),
            about: "Inkling 2 Mini GGUF builds on strata-poly".to_string(),
            tag: "inkling-poly-".to_string(),
            engine: Some("poly".to_string()),
            arch: Some("inkling2".to_string()),
            vision: true,
            experimental: true,
            draft: Some("dflash2".to_string()),
            has_dflash2: false,
            hf: None,
            file_template: None,
            shards: None,
            shard2_file: None,
            mmproj: None,
            mmproj_hf: None,
            sha256: HashMap::new(),
            models: vec![
                ModelBuildSpec::simple("IQ3_S", "3.5-bit GSQ-RCO mixed quantization (ISTA-DASLab)", 12.0, 15.0, 9.52),
                ModelBuildSpec::simple("UD-Q4_K_XL", "4-bit experts (Unsloth Dynamic)", 18.2, 21.0, 15.80),
            ],
        },
        FamilySpec {
            family: "flint".to_string(),
            title: "Flint 40B-A2.5B".to_string(),
            about: "on the strata-poly engine: a 25 GB file, ~29 GB of RAM beside an 8 GB card; no images".to_string(),
            tag: "flint-".to_string(),
            engine: Some("poly".to_string()),
            arch: Some("flint".to_string()),
            vision: false,
            experimental: true,
            draft: None,
            has_dflash2: false,
            hf: None,
            file_template: None,
            shards: None,
            shard2_file: None,
            mmproj: None,
            mmproj_hf: None,
            sha256: HashMap::new(),
            models: vec![
                ModelBuildSpec::simple("UD-Q4_K_XL", "4- and 5-bit experts (Unsloth Dynamic)", 25.1, 29.0, 23.1),
                ModelBuildSpec::simple("UD-Q3_K_XL", "3-bit i-quant experts: the least RAM", 18.5, 22.0, 16.5),
                ModelBuildSpec::simple("UD-Q6_K_XL", "6-bit experts, 8-bit where they write", 36.3, 40.0, 34.2),
                ModelBuildSpec::simple("Q8_0", "8-bit throughout", 42.3, 46.0, 40.2),
            ],
        },
        FamilySpec {
            family: "kolibri".to_string(),
            title: "Kolibri 1".to_string(),
            about: "on the strata-poly engine: a 48 GB file, ~52 GB of RAM beside an 8 GB card; no images".to_string(),
            tag: "kolibri1-".to_string(),
            engine: Some("poly".to_string()),
            arch: Some("kolibri1".to_string()),
            vision: false,
            experimental: true,
            draft: None,
            has_dflash2: false,
            hf: None,
            file_template: None,
            shards: None,
            shard2_file: None,
            mmproj: None,
            mmproj_hf: None,
            sha256: HashMap::new(),
            models: vec![
                ModelBuildSpec::simple("Q4_K_M", "4-bit: Q4_K gate/up, Q6_K down on half the layers", 47.5, 52.0, 45.7),
                ModelBuildSpec::simple("Q2_K", "2-bit, the fastest: the least RAM", 28.6, 33.0, 26.9),
                ModelBuildSpec::simple("Q3_K_M", "3-bit: the least RAM that still reads well", 37.5, 42.0, 35.8),
            ],
        },
        FamilySpec {
            family: "groot".to_string(),
            title: "Groot 19B-A3B 261023".to_string(),
            about: "experimental laguna/qwen35moe on strata-poly; 3 sizes, 12.5 to 20.2 GB".to_string(),
            tag: "groot-".to_string(),
            engine: Some("poly".to_string()),
            arch: Some("laguna".to_string()),
            vision: true,
            experimental: true,
            draft: Some("own".to_string()),
            has_dflash2: false,
            hf: None,
            file_template: None,
            shards: None,
            shard2_file: None,
            mmproj: None,
            mmproj_hf: None,
            sha256: HashMap::new(),
            models: vec![
                ModelBuildSpec::simple("Q4_K_M", "4-bit mixed precision; the default, with embedded MTP", 12.5, 17.0, 9.94),
                ModelBuildSpec::simple("Q6_K", "6-bit K-quant, with embedded MTP", 16.8, 21.0, 14.12),
                ModelBuildSpec::simple("Q8_0", "8-bit throughout, including MTP", 20.2, 24.0, 17.54),
            ],
        },
        FamilySpec {
            family: "qwen36".to_string(),
            title: "Qwen3.6-35B-A3B".to_string(),
            about: "on the strata-poly engine: a 17 GB file, ~21 GB of RAM beside an 8 GB card".to_string(),
            tag: "qwen36-".to_string(),
            engine: Some("poly".to_string()),
            arch: Some("qwen35moe".to_string()),
            vision: true,
            experimental: true,
            draft: Some("own".to_string()),
            has_dflash2: false,
            hf: None,
            file_template: None,
            shards: None,
            shard2_file: None,
            mmproj: None,
            mmproj_hf: None,
            sha256: HashMap::new(),
            models: vec![
                ModelBuildSpec::simple("UD-Q3_K_M", "3-bit experts (Unsloth Dynamic), its draft block in the file", 17.1, 21.0, 14.6),
                ModelBuildSpec::simple("UD-Q2_K_XL", "2- and 3-bit i-quant experts (Unsloth Dynamic): the least RAM", 12.6, 17.0, 10.8),
                ModelBuildSpec::simple("UD-Q4_K_M", "4-bit experts (Unsloth Dynamic), 5- and 6-bit where they write", 22.7, 27.0, 20.1),
            ],
        },
        FamilySpec {
            family: "clover".to_string(),
            title: "Clover-35B-A3B-Preview".to_string(),
            about: "on the strata-poly engine: a 17 GB file, ~20 GB of RAM beside an 8 GB card; no images".to_string(),
            tag: "clover-".to_string(),
            engine: Some("poly".to_string()),
            arch: Some("clover_moe".to_string()),
            vision: false,
            experimental: true,
            draft: None,
            has_dflash2: false,
            hf: None,
            file_template: None,
            shards: None,
            shard2_file: None,
            mmproj: None,
            mmproj_hf: None,
            sha256: HashMap::new(),
            models: vec![
                ModelBuildSpec::simple("Q3_K_M", "3-bit experts, 4- and 5-bit where they write", 16.8, 20.0, 15.3),
                ModelBuildSpec::simple("APEX-I-NANOPLUS", "2- and 3-bit experts (APEX): the least RAM", 12.6, 16.0, 10.8),
                ModelBuildSpec::simple("Q4_K_M", "4-bit experts, 6-bit where they write", 21.2, 25.0, 19.5),
            ],
        },
        FamilySpec {
            family: "ornith".to_string(),
            title: "Ornith 1.5 35B-A3B".to_string(),
            about: "Qwen3.6-35B-A3B's architecture, other weights; 14.4 to 23.7 GB".to_string(),
            tag: "ornith-".to_string(),
            engine: Some("poly".to_string()),
            arch: Some("qwen35moe".to_string()),
            vision: true,
            experimental: true,
            draft: Some("own".to_string()),
            has_dflash2: false,
            hf: None,
            file_template: None,
            shards: None,
            shard2_file: None,
            mmproj: None,
            mmproj_hf: None,
            sha256: HashMap::new(),
            models: vec![
                ModelBuildSpec::simple("APEX-I-COMPACT", "3- and 4-bit K-quant experts (APEX), its draft block in the file", 17.4, 22.0, 15.8),
                ModelBuildSpec::simple("APEX-I-MINI", "2- and 3-bit experts (APEX): the least RAM", 14.4, 18.0, 12.9),
                ModelBuildSpec::simple("APEX-I-QUALITY", "4- to 6-bit experts (APEX)", 23.7, 28.0, 21.6),
            ],
        },
        FamilySpec {
            family: "tiel".to_string(),
            title: "Tiel Coder 35B-A3B".to_string(),
            about: "Ornith 1.5 quantized for coding, with the Sharp chat template".to_string(),
            tag: "tiel-".to_string(),
            engine: Some("poly".to_string()),
            arch: Some("qwen35moe".to_string()),
            vision: true,
            experimental: true,
            draft: Some("own".to_string()),
            has_dflash2: false,
            hf: None,
            file_template: None,
            shards: None,
            shard2_file: None,
            mmproj: None,
            mmproj_hf: None,
            sha256: HashMap::new(),
            models: vec![
                ModelBuildSpec::simple("UD-Q3_K_XL", "3-bit i-quant experts, 4-bit where they write; its draft block in the file", 17.2, 21.0, 14.6),
                ModelBuildSpec::simple("UD-IQ3_XXS", "2-bit i-quant experts, 3-bit where they write: the least RAM", 13.6, 18.0, 11.5),
                ModelBuildSpec::simple("UD-Q4_K_XL", "4-bit experts, 5- and 6-bit where they write", 22.7, 27.0, 20.0),
            ],
        },
        FamilySpec {
            family: "minicpmv".to_string(),
            title: "MiniCPM-V 4.7 35B-A3B".to_string(),
            about: "Qwen3.6-35B-A3B's architecture, OpenBMB's weights, reads pictures too".to_string(),
            tag: "minicpmv-".to_string(),
            engine: Some("poly".to_string()),
            arch: Some("kolibri1".to_string()),
            vision: true,
            experimental: true,
            draft: None,
            has_dflash2: false,
            hf: None,
            file_template: None,
            shards: None,
            shard2_file: None,
            mmproj: None,
            mmproj_hf: None,
            sha256: HashMap::new(),
            models: vec![
                ModelBuildSpec::simple("Q4_K_M", "4-bit experts (K-quant), 5- and 6-bit where they write", 21.2, 25.0, 19.5),
                ModelBuildSpec::simple("mix_q3gud_im", "3- and 4-bit experts (imatrix mix): the least RAM", 15.5, 19.0, 13.8),
                ModelBuildSpec::simple("Q6_K", "6-bit experts (K-quant)", 28.5, 31.0, 26.4),
            ],
        },
        FamilySpec {
            family: "ornith122".to_string(),
            title: "Ornith 1.5 122B".to_string(),
            about: "on the strata-poly engine: a 60 GB file, ~47 GB of RAM beside a 24 GB card; 5 sizes, images".to_string(),
            tag: "ornith122-".to_string(),
            engine: Some("poly".to_string()),
            arch: Some("qwen35moe".to_string()),
            vision: true,
            experimental: true,
            draft: None,
            has_dflash2: false,
            hf: None,
            file_template: None,
            shards: None,
            shard2_file: None,
            mmproj: None,
            mmproj_hf: None,
            sha256: HashMap::new(),
            models: vec![
                ModelBuildSpec::simple("UD-Q3_K_XL", "3-bit i-quant experts, 4-bit where they write: the daily choice", 59.8, 47.0, 53.3),
                ModelBuildSpec::simple("UD-Q2_K_XL", "2-bit i-quant experts (Unsloth Dynamic): the least RAM", 44.5, 32.0, 38.5),
                ModelBuildSpec::simple("UD-IQ3_XXS", "2- and 3-bit i-quant experts: less RAM than UD-Q3_K_XL", 49.5, 37.0, 43.2),
                ModelBuildSpec::simple("UD-Q4_K_XL", "4-bit experts (Unsloth Dynamic), 5- and 6-bit where they write", 79.7, 66.0, 73.0),
                ModelBuildSpec::simple("Q8_0", "8-bit throughout", 132.6, 119.0, 125.8),
            ],
        },
        FamilySpec {
            family: "gemma4".to_string(),
            title: "Gemma 4 26B-A4B".to_string(),
            about: "on the strata-poly engine; a 13 GB file, ~18 GB of RAM beside an 8 GB card".to_string(),
            tag: "gemma4-".to_string(),
            engine: Some("poly".to_string()),
            arch: Some("gemma4".to_string()),
            vision: true,
            experimental: true,
            draft: Some("external".to_string()),
            has_dflash2: false,
            hf: None,
            file_template: None,
            shards: None,
            shard2_file: None,
            mmproj: None,
            mmproj_hf: None,
            sha256: HashMap::new(),
            models: vec![
                ModelBuildSpec::simple("UD-Q3_K_M", "3-bit experts (Unsloth Dynamic), and Google's draft model for it", 13.2, 18.0, 10.3),
                ModelBuildSpec::simple("UD-Q2_K_XL", "2-bit i-quant experts (Unsloth Dynamic): the least RAM", 11.0, 15.0, 8.7),
                ModelBuildSpec::simple("UD-Q4_K_M", "4- and 5-bit experts (Unsloth Dynamic)", 17.4, 21.0, 14.3),
                ModelBuildSpec::simple("QAT-UD-Q4_K_XL", "Google's QAT weights, 4-bit (Unsloth Dynamic)", 14.7, 19.0, 12.8),
            ],
        },
        FamilySpec {
            family: "thinkingcap-qwen4".to_string(),
            title: "ThinkingCap Qwen4-35B-A3B".to_string(),
            about: "ThinkingCap reasoning fine-tune of Qwen4-35B-A3B with embedded MTP.".to_string(),
            tag: "thinkingcap-qwen4-35b-a3b-".to_string(),
            engine: Some("poly".to_string()),
            arch: Some("qwen4exp".to_string()),
            vision: true,
            experimental: true,
            draft: Some("own".to_string()),
            has_dflash2: true,
            hf: Some(tc_hf.clone()),
            file_template: Some("ThinkingCap-Qwen4-35B-A3B-{q}-0000{i}-of-00003.gguf".to_string()),
            shards: Some(3),
            shard2_file: None,
            mmproj: Some("mmproj-ThinkingCap-Qwen4-35B-A3B-f16.gguf".to_string()),
            mmproj_hf: Some(tc_hf),
            sha256: tc_hashes,
            models: tc_models,
        },
        FamilySpec {
            family: "qwen4-gsq".to_string(),
            title: "Qwen4-35B-A3B GSQ-RCO".to_string(),
            about: "35B mixture-of-experts (3B active, 40 layers + PLE n-gram table) in ISTA-DASLab's 2-3 bit GSQ-RCO builds".to_string(),
            tag: "qwen4-gsq-".to_string(),
            engine: Some("poly".to_string()),
            arch: Some("qwen4exp".to_string()),
            vision: true,
            experimental: true,
            draft: None,
            has_dflash2: true,
            hf: Some("https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d0645bfce69cab202c1077fad1243e25bed/".to_string()),
            file_template: Some("Qwen4-35B-A3B-GSQ-RCO-{q}-0000{i}-of-00002.gguf".to_string()),
            shards: Some(2),
            shard2_file: Some("Qwen4-35B-A3B-ngram-Q8_0.gguf".to_string()),
            mmproj: Some("mmproj-Qwen4-35B-A3B-BF16.gguf".to_string()),
            mmproj_hf: Some("https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/5ad37d0645bfce69cab202c1077fad1243e25bed/".to_string()),
            sha256: HashMap::new(),
            models: vec![
                ModelBuildSpec::simple("IQ3_XXS", "3.25 bits per weight, the model card's best score", 37.3, 24.0, 12.11),
                ModelBuildSpec::simple("IQ3_S", "3.50 bits per weight, the largest of the four", 38.4, 32.0, 13.12),
                ModelBuildSpec::simple("Q2_K_XL", "3.00 bits per weight, a little more headroom for 8-12 GB cards", 36.2, 20.0, 11.08),
                ModelBuildSpec::simple("IQ2_S", "2.75 bits per weight, the smallest; 13.4 GB model file", 35.1, 16.0, 10.08),
            ],
        },
        FamilySpec {
            family: "muse-glimmer".to_string(),
            title: "Muse Glimmer 1.5".to_string(),
            about: "Meta Muse Glimmer 1.5 30B GGUF models on strata-poly with vision and DFlash2 support".to_string(),
            tag: "muse-glimmer-".to_string(),
            engine: Some("poly".to_string()),
            arch: Some("muse-glimmer".to_string()),
            vision: true,
            experimental: true,
            draft: Some("dflash2".to_string()),
            has_dflash2: false,
            hf: None,
            file_template: None,
            shards: None,
            shard2_file: None,
            mmproj: Some("mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf".to_string()),
            mmproj_hf: None,
            sha256: HashMap::new(),
            models: vec![muse_q4, muse_q8],
        },
    ]
}

fn engine_gpus(hw: &HardwareReport) -> Vec<&GpuDevice> {
    let want_vendor = hw.engine_vendor.to_lowercase();
    hw.gpus
        .iter()
        .filter(|g| g.usable && (want_vendor == "cpu" || g.vendor.to_lowercase() == want_vendor))
        .collect()
}

pub fn card_room_gb(gpus: &[&GpuDevice]) -> f64 {
    gpus.iter()
        .filter(|g| g.uma != Some(true))
        .map(|g| g.vram_gb)
        .fold(0.0f64, f64::max)
}

pub fn fit_verdict(fit_gb: f64, ram_gb: f64, card_room: f64) -> &'static str {
    let available = (ram_gb + card_room - TIER_SYSTEM_RESERVE_GB).max(0.0);
    if fit_gb <= available {
        "fits"
    } else {
        "may run slower"
    }
}

/// Hardware recommendation policy: `ISTA-DASLab (qwen) -> Unsloth (unsloth) -> Gyro (gyro)`.
pub fn recommend_for_hardware(hw: &HardwareReport) -> Value {
    let usable = engine_gpus(hw);
    if usable.is_empty() {
        return json!({
            "family": Value::Null,
            "model": Value::Null,
            "title": Value::Null,
            "context": Value::Null,
            "why": "no supported GPU with at least 4 GB of VRAM was detected on this PC",
        });
    }
    let best = usable
        .iter()
        .copied()
        .max_by(|a, b| a.vram_gb.partial_cmp(&b.vram_gb).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap();
    let non_uma_vram = if best.uma == Some(true) { 0.0 } else { best.vram_gb };
    let total_mem = hw.ram_gb + non_uma_vram;
    let tier_pool = (total_mem - TIER_SYSTEM_RESERVE_GB).max(0.0);
    let ctx = 131072u64;

    // 1. ISTA-DASLab (qwen) -> 2. Unsloth (unsloth) -> 3. Gyro (gyro)
    let pick: Option<(&str, &str, &str, f64, String)> = if tier_pool >= 62.0 {
        Some((
            "qwen",
            "IQ3_S",
            "Qwen3.8-Flash-Next IQ3_S",
            83.6,
            format!(
                "ISTA-DASLab 3.5-bit pack fits {:.1} GB RAM + {:.1} GB VRAM",
                hw.ram_gb, best.vram_gb
            ),
        ))
    } else if tier_pool >= 46.0 {
        Some((
            "qwen",
            "IQ3_XXS",
            "Qwen3.8-Flash-Next IQ3_XXS",
            75.8,
            format!(
                "ISTA-DASLab 3-bit pack fits {:.1} GB RAM + {:.1} GB VRAM",
                hw.ram_gb, best.vram_gb
            ),
        ))
    } else if tier_pool >= 42.0 {
        Some((
            "qwen",
            "Q2_0",
            "Qwen3.8-Flash-Next Q2_0",
            66.4,
            format!(
                "ISTA-DASLab 2-bit pack fits {:.1} GB RAM + {:.1} GB VRAM",
                hw.ram_gb, best.vram_gb
            ),
        ))
    } else if hw.ram_gb >= 44.0 || tier_pool >= 38.0 {
        Some((
            "unsloth",
            "UD-IQ2_XS",
            "Qwen3.8-Flash-Next (Unsloth) UD-IQ2_XS",
            75.8,
            format!(
                "Unsloth Dynamic pack streams cleanly on {:.1} GB RAM + {:.1} GB VRAM",
                hw.ram_gb, best.vram_gb
            ),
        ))
    } else if total_mem >= 35.0 + GYRO_ROOM_GB {
        Some((
            "gyro",
            "Gyro-M",
            "Qwen3.8-Flash-Next (Gyro) Gyro-M",
            92.0,
            format!(
                "Gyro-M memory-saving pack fits {:.1} GB combined memory",
                total_mem
            ),
        ))
    } else if total_mem >= 27.6 + GYRO_ROOM_GB {
        Some((
            "gyro",
            "Gyro-S",
            "Qwen3.8-Flash-Next (Gyro) Gyro-S",
            58.5,
            format!(
                "Gyro-S memory-saving fallback fits {:.1} GB combined memory",
                total_mem
            ),
        ))
    } else {
        None
    };

    let Some((fam, model, title, dl_gb, why)) = pick else {
        return json!({
            "family": Value::Null,
            "model": Value::Null,
            "title": Value::Null,
            "context": Value::Null,
            "why": format!(
                "Qwen3.8-Flash-Next needs at least 31.6 GB of RAM + VRAM (detected {:.1} GB RAM, {:.1} GB VRAM)",
                hw.ram_gb, best.vram_gb
            ),
        });
    };

    let backend_flag = if matches!(hw.backend.as_str(), "hip" | "sycl") {
        format!(" --backend {}", hw.backend)
    } else {
        String::new()
    };
    let setup_cmd = format!(
        "./setup.sh --setup --yes --family {fam} --model {model} --context {ctx}{backend_flag}"
    );

    json!({
        "family": fam,
        "model": model,
        "title": title,
        "context": ctx,
        "backend": hw.backend,
        "gpu": {
            "index": best.index,
            "name": best.name,
            "vram_gb": best.vram_gb,
        },
        "download_gb": dl_gb,
        "why": why,
        "notes": [],
        "setup_command": setup_cmd,
    })
}

/// Build the full `families` array for `strata_models` / `polystrata_bridge`, including `polyHub`,
/// `polyEngine`, `polyDraft`, `images`/`imagesCapable`, `installed`, and NemoChonk families when present.
pub fn build_catalog_families(
    root: &Path,
    install: &Path,
    hw: &HardwareReport,
    include_poly_decorations: bool,
    package_override: Option<&Path>,
) -> Vec<Value> {
    let usable = engine_gpus(hw);
    let max_vram = usable.iter().map(|g| g.vram_gb).fold(0.0f64, f64::max);
    let room = card_room_gb(&usable);
    let default_reader = if max_vram >= 24.0 { "gpu" } else { "cpu" };

    let mut out = Vec::new();
    for spec in builtin_families() {
        let is_poly = spec.engine.as_deref() == Some("poly");
        let cpu_images = matches!(spec.family.as_str(), "thinkingcap-qwen4" | "qwen4-gsq")
            && spec.vision
            && hw.engine_vendor.eq_ignore_ascii_case("amd");

        let mut sizes = Vec::with_capacity(spec.models.len());
        for build in &spec.models {
            let tag = format!("{}{}", spec.tag, build.model).to_lowercase();
            let installed = install.join(format!("strata-{tag}.json")).is_file();
            let memory_gb = if build.mem_total {
                (build.ram_gb * 10.0).round() / 10.0
            } else {
                ((build.arena_gb.unwrap_or(build.ram_gb) + 1.0) * 10.0).round() / 10.0
            };
            let fit_gb = memory_gb;
            let verdict = fit_verdict(fit_gb, hw.ram_gb, room);
            let mut images = build.vision.unwrap_or(spec.vision);
            let mut reader = default_reader;
            if cpu_images {
                images = true;
                reader = "cpu";
            }

            let mut s = Map::new();
            s.insert("model".to_string(), json!(build.model));
            s.insert("id".to_string(), json!(tag));
            s.insert("about".to_string(), json!(build.about));
            s.insert("download_gb".to_string(), json!(build.download_gb));
            s.insert("experimental".to_string(), json!(build.experimental || spec.experimental));
            s.insert("images".to_string(), json!(images));
            if images {
                s.insert("imagesCapable".to_string(), json!(true));
            }
            s.insert("images_reader".to_string(), json!(reader));
            s.insert("ram_needed_gb".to_string(), json!(build.ram_gb));
            s.insert("experts_gb".to_string(), json!(build.arena_gb));
            s.insert("mem_total".to_string(), json!(build.mem_total));
            s.insert("multi_file".to_string(), json!(false));
            s.insert("disk_gb".to_string(), Value::Null);
            s.insert("engine_min".to_string(), json!(build.engine_min));
            s.insert("memory_gb".to_string(), json!(memory_gb));
            s.insert("fit_gb".to_string(), json!(fit_gb));
            s.insert("on_this_pc".to_string(), json!(verdict));
            s.insert("installed".to_string(), json!(installed));
            s.insert("rdna4_faster".to_string(), Value::Null);
            s.insert("gpu_options".to_string(), Value::Null);

            if include_poly_decorations && is_poly {
                s.insert("polyEngine".to_string(), json!(true));
                if spec.has_dflash2
                    && matches!(hw.engine_vendor.to_lowercase().as_str(), "amd" | "nvidia")
                {
                    s.insert("polyDflash2".to_string(), json!(true));
                    s.insert("polyDraft".to_string(), json!("mtp"));
                }
                if let Some(shards) = hub_shards(&spec, &build.model) {
                    s.insert("polyHub".to_string(), shards);
                }
                let ext_draft = build.draft_model.is_some()
                    || (spec.draft.is_some()
                        && spec.draft.as_deref() != Some("own")
                        && build.draft.as_deref() != Some("own"));
                if ext_draft {
                    s.insert("polyDraftExternal".to_string(), json!(true));
                }
                if build.draft_model.is_some()
                    || build.draft.as_deref() == Some("own")
                    || spec.draft.is_some()
                {
                    let dm = build.draft_model.as_deref().unwrap_or("");
                    let pd = if dm.ends_with(".safetensors")
                        || spec.draft.as_deref() == Some("dflash2")
                    {
                        "dflash2"
                    } else {
                        "mtp"
                    };
                    s.insert("polyDraft".to_string(), json!(pd));
                } else if !s.contains_key("polyDraft") {
                    s.insert("polyDraft".to_string(), json!("none"));
                }
            }

            sizes.push(Value::Object(s));
        }

        let fam_images = if cpu_images {
            true
        } else if !sizes.is_empty() {
            sizes
                .iter()
                .any(|x| x.get("images").and_then(|v| v.as_bool()) == Some(true))
        } else {
            spec.vision
        };

        out.push(json!({
            "family": spec.family,
            "title": spec.title,
            "about": spec.about,
            "experimental": spec.experimental,
            "images": fam_images,
            "sizes": sizes,
        }));
    }

    if include_poly_decorations {
        let hw_val = serde_json::to_value(hw).unwrap_or_else(|_| json!({}));
        out.extend(nemochonk_catalog(root, install, &hw_val, package_override));
    }
    out
}

pub fn build_strata_models_response(
    root: &Path,
    install: &Path,
    hw: &HardwareReport,
    include_poly_decorations: bool,
    package_override: Option<&Path>,
) -> Value {
    let rec = recommend_for_hardware(hw);
    let summary = if let Some(title) = rec.get("title").and_then(|v| v.as_str()) {
        let ctx_k = rec.get("context").and_then(|v| v.as_u64()).unwrap_or(131072) / 1024;
        format!("Model families and sizes setup offers; recommended for this PC: {title}, {ctx_k}K context")
    } else {
        let why = rec
            .get("why")
            .and_then(|v| v.as_str())
            .unwrap_or("insufficient hardware");
        format!("Model families and sizes setup offers; no model fits this PC: {why}")
    };

    let gpus: Vec<Value> = hw
        .gpus
        .iter()
        .map(|g| {
            json!({
                "index": g.index,
                "name": g.name,
                "vram_gb": g.vram_gb,
                "usable": g.usable,
                "vendor": g.vendor,
            })
        })
        .collect();

    json!({
        "summary": summary,
        "families": build_catalog_families(root, install, hw, include_poly_decorations, package_override),
        "contexts": FALLBACK_CONTEXTS,
        "context_note": "longer contexts need more VRAM (fewer experts fit on the GPU); past 262144 setup adds rope scaling (experimental)",
        "recommendation": rec,
        "source": "strata-control-rs",
        "this_pc": {
            "ram_gb": hw.ram_gb,
            "gpus": gpus,
            "engine_vendor": hw.engine_vendor,
        }
    })
}

#[derive(Debug, Clone, Default)]
pub struct DraftingPlanRequest {
    pub config_path: Option<PathBuf>,
    pub mode: Option<String>,
    pub family: Option<String>,
    pub model: Option<String>,
    pub data_dir: Option<PathBuf>,
    pub no_split: bool,
    pub engines_unloading: bool,
}

pub fn normalize_drafting_mode(raw: Option<&str>) -> &'static str {
    match raw.unwrap_or("auto").trim().to_lowercase().as_str() {
        "mtp" => "mtp",
        "dflash2" => "dflash2",
        "off" | "none" | "false" => "off",
        _ => "auto",
    }
}

pub fn is_dflash2_supported_model(
    model_name: Option<&str>,
    family: Option<&str>,
    named: bool,
) -> bool {
    if let Some(fam) = family {
        let low = fam.trim().to_lowercase();
        if matches!(low.as_str(), "qwen" | "gyro" | "unsloth") {
            return true;
        }
        if named && low == "coder" {
            return true;
        }
        return false;
    }
    let Some(name) = model_name else {
        return false;
    };
    let supported_re = Regex::new(
        r"(?i)^qwen3\.8-flash-next(-gyro-[a-z0-9._-]+|-unsloth-[a-z0-9._-]+|-(q|iq|tq)\d[a-z0-9_.]*)?$",
    )
    .unwrap();
    let named_re = Regex::new(r"(?i)^qwen3\.8-flash-next-coder-[a-z0-9._-]+$").unwrap();
    supported_re.is_match(name) || (named && named_re.is_match(name))
}

fn hardware_support(backend: &str, first_arch: &str) -> (bool, &'static str, &'static str) {
    let b = backend.trim().to_lowercase();
    let a = first_arch.trim().to_lowercase();
    if !matches!(b.as_str(), "cuda" | "hip" | "metal" | "sycl") {
        return (false, "none", "");
    }
    if b == "hip" && a == "gfx1201" {
        return (
            true,
            "tested",
            "DFlash2 is off by default on this graphics card for now; choose it in Drafting to use it.",
        );
    }
    if (b == "cuda" && matches!(a.as_str(), "sm_120" | "sm_121"))
        || (b == "hip" && a == "gfx1151")
        || (b == "sycl" && a == "arc_a")
    {
        return (
            true,
            "tested",
            "On graphics cards like yours, DFlash2 was faster than MTP on some kinds of text and slower on others in our tests.",
        );
    }
    if b == "cuda" && a == "sm_86" {
        return (
            true,
            "slower",
            "On graphics cards like yours, DFlash2 was slower than MTP in our tests.",
        );
    }
    (
        true,
        "untested",
        "DFlash2 has not been tested on your graphics card yet.",
    )
}

fn infer_data_dir_from_args(args: &[String]) -> Option<PathBuf> {
    let mut i = 0;
    while i + 1 < args.len() {
        if args[i] == "--pack" {
            let p = PathBuf::from(&args[i + 1]);
            if let Some(packs) = p.parent() {
                if packs.file_name().map(|n| n.to_string_lossy().eq_ignore_ascii_case("packs"))
                    == Some(true)
                {
                    return packs.parent().map(Path::to_path_buf);
                }
            }
        } else if args[i] == "--mtp" {
            let p = PathBuf::from(&args[i + 1]);
            if p.file_name().map(|n| n.to_string_lossy().eq_ignore_ascii_case("rt")) == Some(true) {
                if let Some(mtp_dir) = p.parent() {
                    return mtp_dir.parent().map(Path::to_path_buf);
                }
            }
        }
        i += 1;
    }
    None
}

fn find_existing_dflash2_pack(data_dir: &Path) -> Option<PathBuf> {
    let df_dir = data_dir.join("dflash2");
    for name in [
        TUNED_NAME,
        CONVERTED_NAME,
        PACK_NAME,
        TUNED_BF16_NAME,
        LEGACY_PACK_NAME,
    ] {
        let p = df_dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    // Also check Polystrata-Gamma resource_home flash-next-loop/dflash2.pack
    let pkg = strata_core::paths::package_root();
    if let Ok(res_home) = strata_core::paths::resource_home(&pkg) {
        let gamma_pack = res_home.join("flash-next-loop/dflash2.pack");
        if gamma_pack.is_file() {
            return Some(gamma_pack);
        }
    }
    None
}

fn check_mtp_here(args: &[String], config_dir: Option<&Path>) -> Option<bool> {
    let mut i = 0;
    while i + 1 < args.len() {
        if args[i] == "--mtp" {
            let val = &args[i + 1];
            if val.chars().all(|c| c.is_ascii_digit()) || val.starts_with("--") {
                i += 1;
                continue;
            }
            let p = PathBuf::from(val);
            let resolved = if p.is_absolute() {
                p
            } else if let Some(base) = config_dir {
                base.join(p)
            } else {
                p
            };
            return Some(resolved.exists());
        }
        i += 1;
    }
    None
}

fn resolve_planned_model_name(family: Option<&str>, model: Option<&str>) -> Option<String> {
    let m = model?;
    if m.to_lowercase().starts_with("qwen3.8-flash-next-") {
        return Some(m.to_lowercase());
    }
    let fam = family.unwrap_or("qwen").to_lowercase();
    let tag = match fam.as_str() {
        "qwen" => "",
        "swift" => "swift-",
        "coder" => "coder-",
        "unsloth" => "unsloth-",
        "gyro" => "gyro-",
        "nvfp4" => "nvfp4-",
        other => return Some(format!("{other}-{}", m.to_lowercase())),
    };
    Some(format!("qwen3.8-flash-next-{tag}{}", m.to_lowercase()))
}

/// Exact port of `strata drafting plan` JSON payload expected by `control-runtime.mjs`.
pub fn drafting_plan(req: &DraftingPlanRequest, hw: &HardwareReport) -> Result<Value> {
    let mut cfg = json!({});
    let mut config_dir: Option<PathBuf> = None;
    if let Some(ref cp) = req.config_path {
        if let Ok(raw) = fs::read_to_string(cp) {
            let clean = raw.trim_start_matches('\u{feff}');
            if let Ok(parsed) = serde_json::from_str::<Value>(clean) {
                cfg = parsed;
            }
        }
        config_dir = cp.parent().map(Path::to_path_buf);
    }

    // Hy4-Flash check
    let fam_low = req.family.as_deref().unwrap_or("").trim().to_lowercase();
    let mod_low = req.model.as_deref().unwrap_or("").trim().to_lowercase();
    let cfg_arch = cfg
        .get("arch")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_lowercase();
    if fam_low == "hy4-flash"
        || mod_low.starts_with("hy4-flash")
        || matches!(mod_low.as_str(), "sq-32" | "sq-64" | "sq-96" | "sq-128")
        || cfg_arch == "hy4flash"
    {
        let line = "Tencent Hy4-Flash has its DFly2 drafter built into the model file; no separate drafter download is needed.";
        let choice = if req.mode.as_deref() == Some("off") {
            "off"
        } else {
            "auto"
        };
        return Ok(json!({
            "schema_version": 1,
            "ok": true,
            "needed": false,
            "tuned_needed": false,
            "mtp_here": false,
            "mtp_needed": false,
            "mtp_gb": 0.0,
            "serves": false,
            "ready": true,
            "gb": 0.0,
            "drafter_gb": 0.0,
            "tuned": false,
            "file": Value::Null,
            "drafter": "dfly2",
            "choice": choice,
            "split": false,
            "note": "",
            "line": line,
            "text": line,
            "support": "none",
            "support_line": line,
        }));
    }

    let args_vec: Vec<String> = cfg
        .get("args")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();

    let data_dir = req
        .data_dir
        .clone()
        .or_else(|| infer_data_dir_from_args(&args_vec))
        .unwrap_or_else(strata_core::paths::install_dir);

    let backend = cfg
        .get("backend")
        .and_then(|v| v.as_str())
        .unwrap_or(&hw.backend)
        .to_string();
    let first_arch = hw
        .gpus
        .iter()
        .find(|g| {
            if backend == "cuda" {
                g.vendor == "nvidia"
            } else if backend == "hip" {
                g.vendor == "amd"
            } else {
                true
            }
        })
        .map(|g| g.arch.as_str())
        .unwrap_or("");

    let model_name = cfg
        .get("model_name")
        .and_then(|v| v.as_str())
        .map(String::from)
        .or_else(|| resolve_planned_model_name(req.family.as_deref(), req.model.as_deref()));

    let mut raw_mode = req
        .mode
        .as_deref()
        .or_else(|| cfg.get("drafting").and_then(|v| v.as_str()));
    if cfg.get("mtp") == Some(&Value::Bool(false)) && normalize_drafting_mode(raw_mode) == "auto" {
        raw_mode = Some("off");
    }
    let mode = normalize_drafting_mode(raw_mode);
    let named_dflash2 = mode == "dflash2";

    let (can_run_df2, support_level, support_line) = hardware_support(&backend, first_arch);
    let supported_for_df2 =
        is_dflash2_supported_model(model_name.as_deref(), req.family.as_deref(), named_dflash2);
    let auto_mtp = backend.eq_ignore_ascii_case("hip")
        && first_arch.split(':').next().unwrap_or("") == "gfx1201";

    let parallel = cfg.get("parallel").and_then(|v| v.as_u64()).unwrap_or(1);
    let multi_slot_blocks_auto = mode == "auto" && parallel > 1;

    let choice = match mode {
        "off" => "off",
        "mtp" => "mtp",
        "dflash2" => {
            if can_run_df2 && supported_for_df2 {
                "dflash2"
            } else {
                "mtp"
            }
        }
        _ => {
            if can_run_df2 && supported_for_df2 && !auto_mtp && !multi_slot_blocks_auto {
                "dflash2"
            } else {
                "mtp"
            }
        }
    };

    let existing_pack = find_existing_dflash2_pack(&data_dir);
    let pack_ready = existing_pack.is_some();
    let mtp_here = if req.config_path.is_some() {
        check_mtp_here(&args_vec, config_dir.as_deref())
    } else {
        None
    };

    let set_name = model_name
        .as_deref()
        .unwrap_or("")
        .strip_prefix("qwen3.8-flash-next-")
        .unwrap_or(model_name.as_deref().unwrap_or(""));
    let tuned = (backend == "hip"
        && first_arch == "gfx1151"
        && matches!(
            set_name,
            "iq3_s" | "unsloth-ud-q4_k_xl" | "unsloth-ud-iq4_xs" | "unsloth-ud-iq4_xs-v31"
        ))
        || (backend == "cuda"
            && matches!(set_name, "iq3_s" | "unsloth-ud-iq4_xs-v31")
            && hw.gpus.first().map(|g| g.vram_gb >= 24.0).unwrap_or(false));

    let needed = choice == "dflash2" && !pack_ready;
    let tuned_needed = needed && tuned;
    let mtp_needed = choice == "mtp" && mtp_here == Some(false);

    let active_drafter = if choice == "dflash2" {
        if pack_ready {
            "dflash2"
        } else if mtp_here != Some(false) {
            "dflash2"
        } else {
            "off"
        }
    } else if choice == "mtp" {
        if mtp_here == Some(false) {
            "off"
        } else {
            "mtp"
        }
    } else {
        "off"
    };

    let drafter_vram_gb = match choice {
        "dflash2" => drafter_gb("dflash2_selq4"),
        "mtp" => drafter_gb("mtp"),
        _ => 0.0,
    };
    let download_gb = if needed {
        if tuned {
            0.34
        } else {
            1.2
        }
    } else {
        0.0
    };
    let target_file = existing_pack.clone().unwrap_or_else(|| {
        data_dir
            .join("dflash2")
            .join(if tuned { TUNED_NAME } else { CONVERTED_NAME })
    });

    let line = match choice {
        "dflash2" => {
            if pack_ready {
                "DFlash2 drafter is ready.".to_string()
            } else {
                format!("Downloads the DFlash2 drafter ({download_gb:.2} GB once).")
            }
        }
        "mtp" => "Uses the model's MTP draft layer.".to_string(),
        _ => "Drafting is off.".to_string(),
    };
    let text = if !needed && !pack_ready {
        "Nothing to download.".to_string()
    } else {
        line.clone()
    };

    Ok(json!({
        "schema_version": 1,
        "ok": true,
        "needed": needed,
        "tuned_needed": tuned_needed,
        "mtp_here": mtp_here,
        "mtp_needed": mtp_needed,
        "mtp_gb": if mtp_needed { MTP_FETCH_GB } else { 0.0 },
        "serves": can_run_df2,
        "ready": pack_ready,
        "gb": download_gb,
        "drafter_gb": drafter_vram_gb,
        "tuned": tuned,
        "file": target_file.to_string_lossy(),
        "pack": existing_pack.map(|p| p.to_string_lossy().to_string()),
        "drafter": active_drafter,
        "choice": choice,
        "split": false,
        "note": "",
        "line": line,
        "text": text,
        "support": support_level,
        "support_line": support_line,
    }))
}
