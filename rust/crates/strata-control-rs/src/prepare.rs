//! GGUF model preparation for NemoChonk (`nemochonk.py::prepare`) and generalized
//! `strata-poly` architectures (`poly_gguf.py` & `muse_glimmer.py`), including Maya-L
//! layout inspection, engine `--info`/`--check-model` verification, pure-Rust GGUF
//! tokenizer extraction, and atomic `strata-<tag>.json` generation.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{bail, Context, Result};
use regex::Regex;
use serde_json::{json, Map, Value};
use strata_core::gguf::{
    collect_gguf_files, family_allowed_archs, inspect_maya_l_gguf, inspect_poly_gguf,
    poly_arch_spec, resolve_poly_kv_flag,
};
use strata_core::paths::atomic_write_private;
use strata_core::tokenizer::Tokenizer;

use crate::catalog::{load_nemochonk_specs, nemochonk_cards_from_value, nemochonk_engine};

pub const NEMOCHONK_FAMILIES: &[&str] = &["nemochonk", "nemochonk-uncensored", "nemochonk-maya"];

pub const POLY_GGUF_FAMILIES: &[&str] = &[
    "muse-glimmer",
    "inkling-2-mini",
    "inkling-poly",
    "gemma4",
    "thinkingcap-qwen4",
    "qwen4-gsq",
    "qwen4-35b-a3b",
    "ornith122",
    "qwen36",
    "ornith",
    "tiel",
    "clover",
    "glm",
    "deepseek",
    "lfm25",
    "flint",
    "kolibri",
    "minicpmv",
    "groot",
];

pub fn poly_engine_path(root: &Path) -> PathBuf {
    let exe_name = if cfg!(windows) {
        "strata-poly.exe"
    } else {
        "strata-poly"
    };
    for var in ["STRATA_POLY_ENGINE", "STRATA_ENGINE_BIN"] {
        if let Ok(raw) = env::var(var) {
            let cand = PathBuf::from(raw.trim());
            if cand.is_file() {
                return cand;
            }
        }
    }
    let direct = root.join("engine-poly").join(exe_name);
    if direct.is_file() {
        return direct;
    }
    let nested = root.join("terminal").join("engine-poly").join(exe_name);
    if nested.is_file() {
        return nested;
    }
    let bundled = root
        .join("engines")
        .join("qwen4-dflash2")
        .join(exe_name);
    if bundled.is_file() {
        return bundled;
    }
    let comp_engine = strata_core::paths::components_dir().join("engine");
    if let Ok(raw) = fs::read_to_string(comp_engine.join("active.json")) {
        if let Ok(val) = serde_json::from_str::<Value>(&raw) {
            for key in ["version", "active", "current", "primary", "folder"] {
                if let Some(sub) = val.get(key).and_then(|v| v.as_str()) {
                    let cand = comp_engine.join(sub.trim()).join(exe_name);
                    if cand.is_file() {
                        return cand;
                    }
                }
            }
        }
    }
    if let Ok(entries) = fs::read_dir(&comp_engine) {
        let mut dirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        dirs.sort();
        dirs.reverse();
        for dir in dirs {
            let cand = dir.join(exe_name);
            if cand.is_file() {
                return cand;
            }
        }
    }
    let pkg_bundled = strata_core::paths::package_root()
        .join("engines")
        .join("qwen4-dflash2")
        .join(exe_name);
    if pkg_bundled.is_file() {
        return pkg_bundled;
    }
    if let Ok(cur_exe) = env::current_exe() {
        if let Some(dir) = cur_exe.parent() {
            for rel in [
                dir.join("engines").join("qwen4-dflash2").join(exe_name),
                dir.join("engine-poly").join(exe_name),
                dir.join("terminal").join("engine-poly").join(exe_name),
                dir.join(exe_name),
            ] {
                if rel.is_file() {
                    return rel;
                }
            }
        }
    }
    if let Ok(path_env) = env::var("PATH") {
        let sep = if cfg!(windows) { ';' } else { ':' };
        for dir in path_env.split(sep) {
            if dir.is_empty() {
                continue;
            }
            let cand = Path::new(dir).join(exe_name);
            if cand.is_file() {
                return cand;
            }
        }
    }
    direct
}

/// Exact port of `poly_gguf.py::handles_custom_install(raw_args, catalog_families)`.
pub fn handles_custom_install(raw_args: &Value) -> bool {
    let family = raw_args
        .get("family")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if family_allowed_archs(family).is_none() {
        return false;
    }
    if matches!(family, "muse-glimmer" | "inkling-poly") {
        return true;
    }
    let model = raw_args.get("model").and_then(|v| v.as_str()).unwrap_or("");
    let has_gguf_dir = raw_args
        .get("gguf_dir")
        .and_then(|v| v.as_str())
        .map(|s| !s.is_empty())
        .unwrap_or(false);
    let has_custom_label = raw_args
        .get("custom_label")
        .and_then(|v| v.as_str())
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false);
    if model.starts_with("hf-")
        || model.starts_with("studio-")
        || model.starts_with("local-")
        || has_custom_label
    {
        return has_gguf_dir;
    }
    if has_gguf_dir {
        let known = crate::catalog::builtin_families()
            .into_iter()
            .find(|f| f.family == family)
            .map(|f| f.models.iter().any(|m| m.model == model))
            .unwrap_or(false);
        if !known {
            return true;
        }
    }
    false
}

fn poly_tokenizer_ready(tok_dir: &Path) -> bool {
    let core = ["tokenizer.json", "vocab.json", "token_type.json"];
    let has_merges = tok_dir.join("merges.txt").is_file() || tok_dir.join("merges.json").is_file();
    core.iter().all(|f| tok_dir.join(f).is_file()) && has_merges
}

fn nemo_tokenizer_ready(tok_dir: &Path) -> bool {
    let required = [
        "tokenizer.json",
        "vocab.json",
        "merges.txt",
        "token_type.json",
        "chat_template.jinja",
    ];
    required.iter().all(|f| tok_dir.join(f).is_file())
}

fn extract_tokenizer_staged(gguf_first: &Path, packs_dir: &Path, pack_dir: &Path) -> Result<()> {
    fs::create_dir_all(packs_dir)?;
    let stage = tempfile::Builder::new()
        .prefix(".tok-stage-")
        .tempdir_in(packs_dir)?;
    Tokenizer::extract_from_gguf(gguf_first, stage.path())?;
    let tok_dest = pack_dir.join("tokenizer");
    fs::create_dir_all(&tok_dest)?;
    let staged_tok = stage.path().join("tokenizer");
    for fname in [
        "tokenizer.json",
        "vocab.json",
        "token_type.json",
        "merges.txt",
        "merges.json",
        "chat_template.jinja",
    ] {
        let src = staged_tok.join(fname);
        if src.is_file() {
            if fname == "merges.txt" && src.metadata().map(|m| m.len()).unwrap_or(0) == 0 {
                fs::write(&src, b"\n")?;
            }
            fs::rename(&src, tok_dest.join(fname))?;
        }
    }
    Ok(())
}

fn usable_gpus_for_poly(hw: &Value, requested_backend: Option<&str>) -> (Vec<usize>, String) {
    let ev = hw
        .get("engine_vendor")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_lowercase();
    let default_backend = match ev.as_str() {
        "nvidia" => "cuda",
        "amd" => "hip",
        "intel" => "sycl",
        "apple" => "metal",
        _ => "hip",
    };
    let want = requested_backend
        .filter(|s| !s.is_empty() && *s != "auto")
        .unwrap_or(default_backend)
        .to_string();
    let vendor = match want.as_str() {
        "cuda" => "nvidia",
        "hip" => "amd",
        "sycl" => "intel",
        "metal" => "apple",
        _ if !ev.is_empty() => ev.as_str(),
        _ => "amd",
    };
    let mut usable = Vec::new();
    if let Some(gpus) = hw.get("gpus").and_then(|v| v.as_array()) {
        for g in gpus {
            let is_usable = g.get("usable").and_then(|v| v.as_bool()).unwrap_or(true);
            let g_vendor = g.get("vendor").and_then(|v| v.as_str()).unwrap_or(vendor);
            if is_usable && g_vendor.eq_ignore_ascii_case(vendor) {
                if let Some(idx) = g.get("index").and_then(|v| v.as_u64()) {
                    usable.push(idx as usize);
                }
            }
        }
    }
    (usable, want)
}

fn strip_shard_suffix(stem: &str) -> String {
    let re = Regex::new(r"-\d{5}-of-\d{5}$").unwrap();
    re.replace(stem, "").into_owned()
}

/// Exact port of `nemochonk.py::prepare(root, install, hw, args, runtime)`.
pub fn prepare_nemochonk(
    root: &Path,
    install: &Path,
    hw: &Value,
    args: &Value,
    runtime: &str,
) -> Result<Value> {
    let family = args
        .get("family")
        .and_then(|v| v.as_str())
        .context("Missing family")?;
    let quant = args
        .get("model")
        .and_then(|v| v.as_str())
        .context("Missing model")?;
    let specs = load_nemochonk_specs(Some(root));
    let spec = specs
        .get(family)
        .with_context(|| format!("Unknown NemoChonk family: {family}"))?;

    let studio_re = Regex::new(r"^studio-[0-9a-f]{16}$").unwrap();
    let local_re = Regex::new(r"^local-[0-9a-f]{16}$").unwrap();
    let hf_re = Regex::new(r"^hf-[0-9a-f]{16}$").unwrap();

    let studio = family == "nemochonk" && studio_re.is_match(quant);
    let local_import = family == "nemochonk" && local_re.is_match(quant);
    let custom = studio || local_import || (family == "nemochonk" && hf_re.is_match(quant));

    let parts = if custom {
        Vec::new()
    } else {
        spec.builds
            .get(quant)
            .cloned()
            .with_context(|| format!("Unknown NemoChonk build {quant} for {family}"))?
    };
    let maya = family == "nemochonk-maya";
    let tag = format!("{family}-{}", quant.to_lowercase());

    let gpus = nemochonk_cards_from_value(hw);
    let backend_opt = args.get("backend").and_then(|v| v.as_str());
    if gpus.is_empty() || !matches!(backend_opt, None | Some("hip") | Some("auto")) {
        bail!("NemoChonk requires a supported AMD RDNA GPU (gfx1030–gfx1250). Build a matching engine with `polystrata engine build --auto --install`.");
    }
    let gpu = args
        .get("gpu")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(gpus[0]);
    if !gpus.contains(&gpu) {
        bail!("Select a supported AMD GPU for NemoChonk.");
    }

    let context = args
        .get("context")
        .and_then(|v| v.as_i64())
        .unwrap_or(32768);
    if !(1024..=1_048_576).contains(&context) {
        bail!("Invalid NemoChonk context length.");
    }

    let confirm = args
        .get("confirm")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if !confirm {
        let mut total: u64 = parts.iter().map(|p| p.1).sum();
        if maya {
            if let Some((_, p_sz, _)) = spec.projector {
                total += p_sz;
            }
        }
        return Ok(json!({
            "summary": format!("{} {}", spec.title, quant),
            "download_gb": (total as f64) / 1e9,
        }));
    }

    let gguf_dir_str = args
        .get("gguf_dir")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .context("Download this build from Hugging Face in the model manager.")?;
    let source = PathBuf::from(gguf_dir_str);

    let split_re = Regex::new(r"(?i)^(.+)-(\d{5})-of-(\d{5})\.gguf$").unwrap();
    let (folder, files): (PathBuf, Vec<PathBuf>) = if studio || source.is_file() {
        let parent = strata_core::paths::canonicalize_plain(
            source.parent().context("Invalid NemoChonk model path")?,
        )
        .context("Missing NemoChonk model directory")?;
        let fname = source
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        if let Some(caps) = split_re.captures(&fname) {
            let count: usize = caps[3].parse().unwrap_or(0);
            if !(1..=1024).contains(&count) {
                bail!("Invalid split NemoChonk model file.");
            }
            let pfx = &caps[1];
            let list = (1..=count)
                .map(|i| parent.join(format!("{pfx}-{i:05}-of-{count:05}.gguf")))
                .collect();
            (parent, list)
        } else {
            if !fname.to_lowercase().ends_with(".gguf") {
                bail!("Invalid NemoChonk model file.");
            }
            (parent.clone(), vec![parent.join(fname)])
        }
    } else {
        let folder = strata_core::paths::canonicalize_plain(&source)
            .context("Missing NemoChonk model folder")?;
        if custom {
            let mut list: Vec<PathBuf> = fs::read_dir(&folder)?
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    let name = p
                        .file_name()
                        .map(|s| s.to_string_lossy().to_lowercase())
                        .unwrap_or_default();
                    name.ends_with(".gguf")
                        && !name.starts_with("mmproj-")
                        && !name.starts_with("mtp-")
                })
                .collect();
            list.sort();
            (folder, list)
        } else {
            let list = parts
                .iter()
                .map(|(name, _, _)| {
                    let base = Path::new(name)
                        .file_name()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_else(|| name.clone());
                    folder.join(base)
                })
                .collect();
            (folder, list)
        }
    };

    if files.is_empty() {
        bail!("Missing or incomplete model files.");
    }
    for p in &files {
        if !p.is_file() {
            bail!("Missing or incomplete model files.");
        }
        if !studio && !local_import && !source.is_file() {
            if let Ok(meta) = fs::symlink_metadata(p) {
                if meta.file_type().is_symlink() {
                    bail!("Missing or incomplete model files.");
                }
            }
        }
    }
    for (file, (_, expected_size, _)) in files.iter().zip(parts.iter()) {
        let actual_size = file.metadata()?.len();
        if actual_size != *expected_size {
            let fname = file.file_name().unwrap_or_default().to_string_lossy();
            bail!("Missing or incomplete model file: {fname}");
        }
    }

    let first = &files[0];
    let first_name = first
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let (maya_l_ok, mut builtin_mtp) = inspect_maya_l_gguf(&files);
    let k_re = Regex::new(r"(?i)(?:^|[-_.])Q(?:4_K(?:_[MS])?|6_K)(?:[.-]|$)").unwrap();
    let ud_re = Regex::new(r"(?i)(?:^|[-_.])UD-Q[48]_K_XL[.-]").unwrap();
    let mut k_quant = k_re.is_match(&first_name);
    if ud_re.is_match(&first_name) || maya_l_ok {
        k_quant = true;
    }

    let exe = nemochonk_engine(root, if k_quant { "nemochonk-maya" } else { family });
    let lib_var = if cfg!(windows) { "PATH" } else { "LD_LIBRARY_PATH" };
    let lib_sep = if cfg!(windows) { ";" } else { ":" };
    let mut ld_parts = Vec::new();
    if let Some(exe_dir) = exe.parent().filter(|p| p.is_dir()) {
        ld_parts.push(exe_dir.to_string_lossy().into_owned());
    }
    if !runtime.is_empty() {
        ld_parts.push(runtime.to_string());
    }
    if let Ok(existing_ld) = env::var(lib_var) {
        if !existing_ld.is_empty() {
            ld_parts.push(existing_ld);
        }
    }
    let ld_library_path = ld_parts.join(lib_sep);

    let check_flag = if maya || k_quant {
        "--info"
    } else {
        "--check-model"
    };
    let mut check_cmd = Command::new(&exe);
    check_cmd.arg(check_flag).arg("--model").arg(first);
    if !ld_library_path.is_empty() {
        check_cmd.env(lib_var, &ld_library_path);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        check_cmd.creation_flags(strata_core::process::win::CREATE_NO_WINDOW);
    }
    let check_out = check_cmd
        .output()
        .with_context(|| format!("Failed to execute NemoChonk engine {}", exe.display()))?;
    if !check_out.status.success() {
        let stderr = String::from_utf8_lossy(&check_out.stderr);
        let tail: String = stderr
            .chars()
            .rev()
            .take(1024)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let msg = if tail.trim().is_empty() {
            "NemoChonk model validation failed.".to_string()
        } else {
            tail
        };
        bail!("{msg}");
    }
    let stdout = String::from_utf8_lossy(&check_out.stdout);
    if maya && !stdout.contains("mtp usable: MTP block built into model") {
        bail!("Maya-L requires the built-in NemoChonk MTP block.");
    }
    if (maya || k_quant) && stdout.contains("mtp usable: MTP block built into model") {
        builtin_mtp = true;
    }

    let packs = install.join("packs");
    fs::create_dir_all(&packs)?;
    let pack = packs.join(&tag);
    let tok_dir = pack.join("tokenizer");
    if !nemo_tokenizer_ready(&tok_dir) && !poly_tokenizer_ready(&tok_dir) {
        extract_tokenizer_staged(first, &packs, &pack)?;
    }

    let first_str = first.to_string_lossy().to_string();
    let flags = vec![
        "--model".to_string(),
        first_str.clone(),
        "--max-context".to_string(),
        context.to_string(),
    ];

    let port = args.get("port").and_then(|v| v.as_u64()).unwrap_or(8080);
    let mut cfg = Map::new();
    cfg.insert("exe".to_string(), json!(exe.to_string_lossy()));
    cfg.insert("args".to_string(), json!(flags));
    cfg.insert("args_written".to_string(), json!(flags));
    cfg.insert("cwd".to_string(), json!(root.to_string_lossy()));
    cfg.insert("tokenizer".to_string(), json!(tok_dir.to_string_lossy()));
    cfg.insert("model_name".to_string(), json!(tag));
    cfg.insert("state_epoch".to_string(), json!(1));
    cfg.insert("effort_position".to_string(), json!("start"));
    cfg.insert("arch".to_string(), json!("nemochonk"));
    cfg.insert("backend".to_string(), json!("hip"));
    cfg.insert("lib_dirs".to_string(), json!([runtime]));
    cfg.insert("port".to_string(), json!(port));
    cfg.insert("gpu".to_string(), json!(gpu));
    cfg.insert("mtp".to_string(), json!(false));
    cfg.insert("drafting".to_string(), json!("off"));
    cfg.insert("own_gguf_dir".to_string(), json!(folder.to_string_lossy()));
    cfg.insert("ui_context_chosen".to_string(), json!(true));
    cfg.insert(
        "log".to_string(),
        json!(install.join(format!("strata-{tag}.log")).to_string_lossy()),
    );

    let mtp_arg_off = args.get("mtp") == Some(&Value::Bool(false))
        || args.get("mtp").and_then(|v| v.as_str()) == Some("off");
    let drafting_arg = args.get("drafting").and_then(|v| v.as_str());

    if k_quant {
        cfg.insert("nemo_k".to_string(), json!(true));
        if builtin_mtp {
            cfg.insert("nemo_builtin_mtp".to_string(), json!(true));
        }
        if !mtp_arg_off && drafting_arg != Some("off") {
            cfg.insert("mtp".to_string(), json!(true));
            cfg.insert("drafting".to_string(), json!("auto"));
        }
    }

    if let Some(low_ram) = args.get("low_ram").and_then(|v| v.as_str()) {
        if matches!(low_ram, "auto" | "resident" | "mmap") {
            cfg.insert("ui_low_ram_mode".to_string(), json!(low_ram));
        }
    }

    if studio && k_quant && !builtin_mtp {
        let mut candidate_dirs = vec![folder.clone()];
        if let Some(parent) = folder.parent() {
            candidate_dirs.push(parent.to_path_buf());
        }
        for dir in candidate_dirs {
            let head = dir.join("mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf");
            if head.is_file() {
                let mut info_cmd = Command::new(&exe);
                info_cmd
                    .arg("--info")
                    .arg("--model")
                    .arg(first)
                    .arg("--mtp")
                    .arg(&head)
                    .arg("--drafting")
                    .arg("mtp");
                if !ld_library_path.is_empty() {
                    info_cmd.env(lib_var, &ld_library_path);
                }
                #[cfg(windows)]
                {
                    use std::os::windows::process::CommandExt;
                    info_cmd.creation_flags(strata_core::process::win::CREATE_NO_WINDOW);
                }
                if let Ok(info_out) = info_cmd.output() {
                    let info_stdout = String::from_utf8_lossy(&info_out.stdout);
                    if info_out.status.success()
                        && info_stdout.contains("mtp usable: MTP block from")
                    {
                        cfg.insert("studio_mtp".to_string(), json!(head.to_string_lossy()));
                        cfg.insert("mtp".to_string(), json!(true));
                        cfg.insert("drafting".to_string(), json!("auto"));
                    }
                }
                break;
            }
        }
    }

    if k_quant
        && matches!(
            args.get("mtp").and_then(|v| v.as_str()),
            Some("on") | Some("mtp")
        )
    {
        cfg.insert("mtp".to_string(), json!(true));
        cfg.insert("drafting".to_string(), json!("mtp"));
    }

    if maya {
        cfg.insert("nemo_k".to_string(), json!(true));
        cfg.insert("nemo_builtin_mtp".to_string(), json!(true));
        cfg.insert("mtp".to_string(), json!(true));
        let d_mode = if args.get("mtp").and_then(|v| v.as_str()) == Some("off") {
            "off"
        } else {
            "auto"
        };
        cfg.insert("drafting".to_string(), json!(d_mode));

        if let Some((ref proj_name, proj_size, _)) = spec.projector {
            let proj_base = Path::new(proj_name)
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| proj_name.clone());
            let projector = folder.join(&proj_base);
            let is_link = fs::symlink_metadata(&projector)
                .map(|m| m.file_type().is_symlink())
                .unwrap_or(false);
            if is_link
                || (projector.exists()
                    && (!projector.is_file() || projector.metadata()?.len() != proj_size))
            {
                bail!("Missing or incomplete projector: {proj_base}");
            }
            if projector.is_file() {
                let vision_arg = args.get("vision").and_then(|v| v.as_str()).unwrap_or("yes");
                cfg.insert(
                    "vision".to_string(),
                    json!({
                        "exe": exe.to_string_lossy(),
                        "model": first_str,
                        "mmproj": projector.to_string_lossy(),
                        "gpu": vision_arg != "cpu",
                        "embedded": true,
                    }),
                );
                cfg.insert("ui_vision_enabled".to_string(), json!(vision_arg != "no"));
            }
        }
    }

    if custom {
        let stem = first
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        let raw_label = args
            .get("custom_label")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        let label = if raw_label.is_empty() {
            strip_shard_suffix(&stem)
        } else {
            raw_label.to_string()
        };
        let total_bytes: u64 = files
            .iter()
            .filter_map(|p| p.metadata().ok().map(|m| m.len()))
            .sum();
        cfg.insert("custom".to_string(), json!(true));
        cfg.insert("display_name".to_string(), json!(label));
        cfg.insert("base_family".to_string(), json!(family));
        cfg.insert("base_model".to_string(), json!(quant));
        cfg.insert("custom_bytes".to_string(), json!(total_bytes));
        cfg.insert("custom_source".to_string(), json!(first_str));
    }

    fs::create_dir_all(install)?;
    let target = install.join(format!("strata-{tag}.json"));
    let formatted = serde_json::to_vec_pretty(&Value::Object(cfg))?;
    atomic_write_private(&target, &formatted)?;

    Ok(json!({
        "summary": "Model preparation complete.",
        "install": {
            "family": family,
            "model": quant,
            "run_id": tag,
            "running": false,
            "exit_code": 0,
        }
    }))
}

fn primary_gpu_vram_gb(hw: &Value, gpu_idx: usize) -> Option<f64> {
    let gpus = hw.get("gpus").and_then(|v| v.as_array())?;
    let entry = gpus
        .iter()
        .find(|g| g.get("index").and_then(|v| v.as_u64()) == Some(gpu_idx as u64))
        .or_else(|| gpus.first())?;
    entry.get("vram_gb").and_then(|v| v.as_f64())
}

/// Exact port of `poly_gguf.py::prepare(root, install, hw, args, runtime)` (also covers `muse_glimmer.py::prepare`).
pub fn prepare_poly_gguf(
    root: &Path,
    install: &Path,
    hw: &Value,
    args: &Value,
    runtime: &str,
) -> Result<Value> {
    let requested_family = args
        .get("family")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let quant = args.get("model").and_then(|v| v.as_str()).unwrap_or("");

    let Some(allowed_archs) = family_allowed_archs(requested_family) else {
        bail!("Unsupported PolyStrata family: {requested_family}");
    };
    let quant_re = Regex::new(r"^[a-zA-Z0-9._-]{1,120}$").unwrap();
    if !quant_re.is_match(quant) {
        bail!("Invalid model identifier.");
    }

    let exe = poly_engine_path(root);
    let engine_present = exe.is_file();

    let (gpus, backend) =
        usable_gpus_for_poly(hw, args.get("backend").and_then(|v| v.as_str()));
    let gpu = if backend == "cpu" || gpus.is_empty() {
        0usize
    } else {
        let g = args
            .get("gpu")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(gpus[0]);
        if !gpus.contains(&g) {
            gpus[0]
        } else {
            g
        }
    };

    let base_spec = poly_arch_spec(allowed_archs[0]).expect("valid base arch");
    let tight_vram = backend != "cpu"
        && primary_gpu_vram_gb(hw, gpu)
            .map(|gb| gb > 0.0 && gb <= 8.5)
            .unwrap_or(false);
    let default_ctx = if tight_vram {
        base_spec.default_context.min(16384)
    } else {
        base_spec.default_context
    };
    let context = args
        .get("context")
        .and_then(|v| v.as_u64())
        .unwrap_or(default_ctx);
    if context < 1024 {
        bail!("Invalid context length.");
    }

    let default_kv = if tight_vram && resolve_poly_kv_flag(&base_spec, "q4_0").is_ok() {
        "q4_0"
    } else {
        "int8"
    };
    let kv_raw = args.get("kv").and_then(|v| v.as_str()).unwrap_or(default_kv);
    let confirm = args
        .get("confirm")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if !confirm {
        if context > base_spec.max_context {
            bail!("Invalid context length.");
        }
        resolve_poly_kv_flag(&base_spec, kv_raw)?;
        return Ok(json!({
            "summary": format!("{} ({quant})", base_spec.title),
            "download_gb": 0,
        }));
    }

    let gguf_dir_str = args
        .get("gguf_dir")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .context(
            "Download this build from Hugging Face or choose a local GGUF in the model manager.",
        )?;
    let studio_re = Regex::new(r"^studio-[0-9a-f]{16}$").unwrap();
    let studio = studio_re.is_match(quant);
    let source = PathBuf::from(gguf_dir_str);
    let (folder, files) = collect_gguf_files(&source, studio)?;
    let first = &files[0];

    let (hdr, spec) = inspect_poly_gguf(first, Some(requested_family))?;
    let raw_arch = hdr
        .metadata
        .get("general.architecture")
        .and_then(|v| v.as_str())
        .unwrap_or(spec.arch);
    let declared_ctx = hdr
        .metadata
        .get(&format!("{raw_arch}.context_length"))
        .and_then(|v| v.as_i64())
        .filter(|&v| v > 0)
        .map(|v| v as u64)
        .unwrap_or(0);
    let max_ctx = spec.max_context.max(declared_ctx);
    if !(1024..=max_ctx).contains(&context) {
        bail!("Invalid context length.");
    }

    let kv_flag = resolve_poly_kv_flag(&spec, kv_raw)?;
    let tag = format!("{requested_family}-{}", quant.to_lowercase());
    let packs = install.join("packs");
    fs::create_dir_all(&packs)?;
    let pack = packs.join(&tag);
    let tok_dir = pack.join("tokenizer");
    if !poly_tokenizer_ready(&tok_dir) {
        extract_tokenizer_staged(first, &packs, &pack)?;
    }

    let first_str = first.to_string_lossy().to_string();
    let mut flags = vec![
        "--model".to_string(),
        first_str.clone(),
        "--max-context".to_string(),
        context.to_string(),
    ];
    if kv_flag != "fp16" {
        flags.push("--kv".to_string());
        flags.push(kv_flag);
    }

    let declared_name = hdr
        .metadata
        .get("general.name")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let stem = first
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let fallback_stem = strip_shard_suffix(&stem);
    let custom_label = args
        .get("custom_label")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    let label = if !custom_label.is_empty() {
        custom_label.to_string()
    } else if !fallback_stem.is_empty() {
        fallback_stem
    } else {
        declared_name.to_string()
    };

    let lib_dirs: Vec<String> = if runtime.is_empty() {
        Vec::new()
    } else {
        vec![runtime.to_string()]
    };
    let port = args.get("port").and_then(|v| v.as_u64()).unwrap_or(8080);
    let mtp_enabled = if spec.arch == "muse-glimmer" {
        false
    } else {
        args.get("mtp") != Some(&Value::Bool(false))
            && args.get("mtp").and_then(|v| v.as_str()) != Some("off")
    };
    let drafting = args
        .get("drafting")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("auto");
    let custom_bytes: u64 = files
        .iter()
        .filter_map(|p| p.metadata().ok().map(|m| m.len()))
        .sum();

    let mut cfg = Map::new();
    cfg.insert("exe".to_string(), json!(exe.to_string_lossy()));
    cfg.insert("args".to_string(), json!(flags));
    cfg.insert("args_written".to_string(), json!(flags));
    cfg.insert("cwd".to_string(), json!(root.to_string_lossy()));
    cfg.insert("tokenizer".to_string(), json!(tok_dir.to_string_lossy()));
    cfg.insert("model_name".to_string(), json!(tag));
    cfg.insert("state_epoch".to_string(), json!(1));
    cfg.insert("arch".to_string(), json!(spec.arch));
    cfg.insert("backend".to_string(), json!(backend));
    cfg.insert("lib_dirs".to_string(), json!(lib_dirs));
    cfg.insert("port".to_string(), json!(port));
    cfg.insert("gpu".to_string(), json!(gpu));
    cfg.insert("mtp".to_string(), json!(mtp_enabled));
    cfg.insert("drafting".to_string(), json!(drafting));
    cfg.insert("vram_elastic".to_string(), json!(true));
    if tight_vram {
        cfg.insert("ui_vision_enabled".to_string(), json!(false));
    }
    cfg.insert("own_gguf_dir".to_string(), json!(folder.to_string_lossy()));
    cfg.insert("ui_context_chosen".to_string(), json!(true));
    cfg.insert(
        "log".to_string(),
        json!(install.join(format!("strata-{tag}.log")).to_string_lossy()),
    );
    cfg.insert("custom".to_string(), json!(true));
    cfg.insert("display_name".to_string(), json!(label));
    cfg.insert("base_family".to_string(), json!(requested_family));
    cfg.insert("base_model".to_string(), json!(quant));
    cfg.insert("custom_bytes".to_string(), json!(custom_bytes));
    cfg.insert("custom_source".to_string(), json!(first_str));

    if let Some(low_ram) = args.get("low_ram").and_then(|v| v.as_str()) {
        if matches!(low_ram, "auto" | "resident" | "mmap") {
            cfg.insert("ui_low_ram_mode".to_string(), json!(low_ram));
        }
    }
    if let Some(attn) = args.get("attention_mode").and_then(|v| v.as_str()) {
        if matches!(attn, "standard" | "subquadratic") {
            cfg.insert("attention_mode".to_string(), json!(attn));
        }
    }

    fs::create_dir_all(install)?;
    let target = install.join(format!("strata-{tag}.json"));
    let formatted = serde_json::to_vec_pretty(&Value::Object(cfg))?;
    atomic_write_private(&target, &formatted)?;

    Ok(json!({
        "summary": if engine_present {
            "Model preparation complete."
        } else {
            "Model registered on disk. Install or build the PolyStrata engine to load it."
        },
        "engine_installed": engine_present,
        "install": {
            "family": requested_family,
            "model": quant,
            "run_id": tag,
            "running": false,
            "exit_code": 0,
        }
    }))
}

/// Dispatch `prepare` to either `prepare_nemochonk` or `prepare_poly_gguf`.
pub fn prepare_model(
    root: &Path,
    install: &Path,
    hw: &Value,
    args: &Value,
    runtime: &str,
) -> Result<Value> {
    let family = args.get("family").and_then(|v| v.as_str()).unwrap_or("");
    if NEMOCHONK_FAMILIES.contains(&family) {
        prepare_nemochonk(root, install, hw, args, runtime)
    } else {
        prepare_poly_gguf(root, install, hw, args, runtime)
    }
}
