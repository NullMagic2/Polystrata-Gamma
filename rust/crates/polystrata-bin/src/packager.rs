//! Native Rust Linux distribution packager & GitHub release publisher (`polystrata-rs package ...`),
//! replacing `packaging/linux/{build.py,distro_packages.py,media_tools.py,publish.py}`.

use std::collections::BTreeSet;
use std::env;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{bail, Context, Result};
use regex::Regex;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use walkdir::WalkDir;

pub const DEFAULT_VERSION: &str = "0.2.28+poly.14-112";
pub const POLY_COMMIT: &str = "88dcc0ab182b7d8c4f74eea74d8712d57bbb4d9d";
pub const LLAMA_CPP_COMMIT: &str = "3cf03257f219afbe7334045ff7c6a06ac68c627d";
pub const DESKTOP_SHA: &str = "239428dfc98d725902470ff1d7403c9c975661521b597648235f5885be250f6b";
pub const POLY_TAG: &str = "v0.2.20-poly.14";
pub const SEED_SHA: &str = "560f0a72c65311e280c11359215faa073180accbc8a2727fc35b168af433811f";

pub const TARGETS: &[(&str, &str)] = &[
    ("ubuntu", "Ubuntu 24.04 and 26.04 LTS"),
    ("linuxmint22.3", "Linux Mint 22.3"),
    ("debian13", "Debian 13"),
];

const ENGINE_SOURCES: &[&str] = &[
    "CMakeLists.txt",
    "cmake",
    "src",
    "include",
    "third_party/ggml",
    "third_party/strata-ggml",
];

fn active_version() -> String {
    env::var("POLYSTRATA_PACKAGE_VERSION")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_VERSION.to_string())
}

pub fn deb_filename(version: &str, target: &str) -> String {
    format!("polystrata-gamma_{version}+{target}_amd64.deb")
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn save_json(path: &Path, data: &Value) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, format!("{}\n", serde_json::to_string_pretty(data)?))?;
    Ok(())
}

fn run_checked(cmd: &mut Command, what: &str) -> Result<()> {
    let status = cmd.status().with_context(|| format!("Failed to spawn {what}"))?;
    if !status.success() {
        bail!("{what} exited with status {status}");
    }
    Ok(())
}

fn run_stdout(cmd: &mut Command, what: &str) -> Result<String> {
    let out = cmd.output().with_context(|| format!("Failed to spawn {what}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!("{what} failed ({}): {}", out.status, stderr.trim());
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn set_exec(path: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o755))?;
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
    Ok(())
}

fn symlink_rel(link: &Path, target: &str) -> Result<()> {
    if link.exists() || link.symlink_metadata().is_ok() {
        let _ = fs::remove_file(link);
    }
    if let Some(parent) = link.parent() {
        fs::create_dir_all(parent)?;
    }
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(target, link)?;
        Ok(())
    }
    #[cfg(not(unix))]
    {
        bail!("Linux .deb symlink assembly requires a Unix host ({} -> {target})", link.display());
    }
}

fn copy_tree_filtered(src: &Path, dst: &Path) -> Result<()> {
    if dst.exists() {
        fs::remove_dir_all(dst)?;
    }
    fs::create_dir_all(dst)?;
    for entry in WalkDir::new(src).follow_links(false) {
        let entry = entry?;
        let rel = entry.path().strip_prefix(src)?;
        if rel.as_os_str().is_empty() {
            continue;
        }
        let skip = rel.components().any(|c| {
            let s = c.as_os_str().to_string_lossy();
            s == "__pycache__" || s == ".git" || s.ends_with(".pyc") || s.ends_with(".d.mts")
        });
        if skip {
            continue;
        }
        let target = dst.join(rel);
        let ft = entry.file_type();
        if ft.is_dir() {
            fs::create_dir_all(&target)?;
        } else if ft.is_symlink() {
            let link_to = fs::read_link(entry.path())?;
            #[cfg(unix)]
            std::os::unix::fs::symlink(link_to, &target)?;
            #[cfg(not(unix))]
            let _ = link_to;
        } else if ft.is_file() {
            if let Some(p) = target.parent() {
                fs::create_dir_all(p)?;
            }
            fs::copy(entry.path(), &target)?;
        }
    }
    Ok(())
}

pub fn compute_engine_source_hash(engine_dir: &Path) -> Result<String> {
    let mut hasher = Sha256::new();
    hasher.update(LLAMA_CPP_COMMIT.as_bytes());
    for part in ENGINE_SOURCES {
        let base = engine_dir.join(part);
        let mut files: Vec<PathBuf> = if base.is_file() {
            vec![base]
        } else if base.is_dir() {
            WalkDir::new(&base)
                .into_iter()
                .filter_map(|e| e.ok())
                .filter(|e| e.file_type().is_file())
                .map(|e| e.into_path())
                .collect()
        } else {
            Vec::new()
        };
        files.sort_by(|a, b| {
            let ra = a.strip_prefix(engine_dir).unwrap_or(a).to_string_lossy().replace('\\', "/");
            let rb = b.strip_prefix(engine_dir).unwrap_or(b).to_string_lossy().replace('\\', "/");
            ra.cmp(&rb)
        });
        for f in files {
            let rel = f
                .strip_prefix(engine_dir)
                .unwrap_or(&f)
                .to_string_lossy()
                .replace('\\', "/");
            hasher.update(rel.as_bytes());
            hasher.update([0u8]);
            let raw = fs::read(&f)?;
            let mut normalized = Vec::with_capacity(raw.len());
            let mut i = 0;
            while i < raw.len() {
                if raw[i] == b'\r' && raw.get(i + 1) == Some(&b'\n') {
                    normalized.push(b'\n');
                    i += 2;
                } else {
                    normalized.push(raw[i]);
                    i += 1;
                }
            }
            hasher.update(&normalized);
        }
    }
    let hex_str = hex::encode(hasher.finalize());
    Ok(hex_str[..16].to_string())
}

pub fn install_media_tools(lib: &Path) -> Result<Value> {
    struct MediaSpec {
        name: &'static str,
        version: &'static str,
        url: &'static str,
        archive_sha256: Option<&'static str>,
        archive_member: Option<&'static str>,
        binary_sha256: &'static str,
    }
    let specs = [
        MediaSpec {
            name: "yt-dlp",
            version: "2026.12.12",
            url: "https://github.com/yt-dlp/yt-dlp/releases/download/2026.12.12/yt-dlp_linux",
            archive_sha256: None,
            archive_member: None,
            binary_sha256: "57fb976d662123be366065e364f0f4a8924007c2988c7b1ca3b309201333cc7a",
        },
        MediaSpec {
            name: "deno",
            version: "2.9.10",
            url: "https://github.com/denoland/deno/releases/download/v2.9.10/deno-x86_64-unknown-linux-gnu.zip",
            archive_sha256: Some("8ce63c0f2940d01c56d01c24669876398f2308ace98791f0648e882e09cb2b63"),
            archive_member: Some("deno"),
            binary_sha256: "33a65bff89cc744cdd766078f37b5076e0b1f3b1b3b0c18d1ef1c0025c0638c2",
        },
    ];

    let bin_dir = lib.join("tools/bin");
    fs::create_dir_all(&bin_dir)?;
    let search_dirs = [
        strata_core::paths::home_dir().join(".local/bin"),
        PathBuf::from("/usr/lib/polystrata/tools/bin"),
    ];
    let mut provenance = serde_json::Map::new();

    for spec in specs {
        let target = bin_dir.join(spec.name);
        let mut reused = target.is_file()
            && sha256_file(&target).ok().as_deref() == Some(spec.binary_sha256);
        if !reused {
            for dir in &search_dirs {
                let cand = dir.join(spec.name);
                if cand.is_file() && sha256_file(&cand).ok().as_deref() == Some(spec.binary_sha256)
                {
                    fs::copy(&cand, &target)?;
                    reused = true;
                    break;
                }
            }
        }
        if !reused {
            let tmp = tempfile::Builder::new().prefix("media-").tempdir_in(&bin_dir)?;
            let staged = tmp.path().join("download");
            run_checked(
                Command::new("curl").args([
                    "--fail",
                    "--location",
                    "--silent",
                    "--show-error",
                    "--retry",
                    "3",
                    "--output",
                    &staged.to_string_lossy(),
                    spec.url,
                ]),
                &format!("download {}", spec.name),
            )?;
            if let Some(member) = spec.archive_member {
                if let Some(want_arc) = spec.archive_sha256 {
                    if sha256_file(&staged)? != want_arc {
                        bail!("{} archive checksum mismatch", spec.name);
                    }
                }
                let zf_file = File::open(&staged)?;
                let mut archive = zip::ZipArchive::new(zf_file)?;
                let mut entry = archive.by_name(member)?;
                let mut out = File::create(&target)?;
                io::copy(&mut entry, &mut out)?;
            } else {
                fs::rename(&staged, &target)?;
            }
        }
        if sha256_file(&target)? != spec.binary_sha256 {
            let _ = fs::remove_file(&target);
            bail!("{} binary checksum mismatch", spec.name);
        }
        set_exec(&target)?;
        provenance.insert(
            spec.name.to_string(),
            json!({
                "version": spec.version,
                "sha256": spec.binary_sha256,
            }),
        );
    }
    Ok(Value::Object(provenance))
}

pub fn compile_guard(lib: &Path) -> Result<()> {
    let integrations = lib.join("integrations");
    run_checked(
        Command::new("cc").args([
            "-shared",
            "-fPIC",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            &integrations.join("polystrata-memory-guard.c").to_string_lossy(),
            "-o",
            &integrations.join("libpolystrata-memory-guard.so").to_string_lossy(),
            "-ldl",
            "-pthread",
        ]),
        "compile libpolystrata-memory-guard.so",
    )
}

pub fn normalize_payload(root: &Path) -> Result<()> {
    run_checked(
        Command::new("chmod").args(["-R", "u=rwX,go=rX", &root.to_string_lossy()]),
        "chmod normalize payload",
    )
}

pub fn check_payload(deb_file: &Path) -> Result<()> {
    let listing = run_stdout(
        Command::new("dpkg-deb").args(["--contents", &deb_file.to_string_lossy()]),
        "dpkg-deb --contents",
    )?;
    for line in listing.lines() {
        let Some(mode) = line.split_whitespace().next() else {
            continue;
        };
        if mode.starts_with('l') {
            continue;
        }
        let expected = if mode.starts_with('d') || mode.contains('x') {
            "rwxr-xr-x"
        } else {
            "rw-r--r--"
        };
        if &mode[1..] != expected {
            bail!(
                "Unexpected permissions in {}: {line}",
                deb_file.file_name().unwrap_or_default().to_string_lossy()
            );
        }
    }
    Ok(())
}

pub fn package_distro(app: &Path, output: &Path, target: &str, base_version: &str) -> Result<PathBuf> {
    let Some((_, title)) = TARGETS.iter().find(|(t, _)| *t == target) else {
        bail!("Unsupported distribution target: {target}");
    };
    fs::create_dir_all(output)?;
    let version = format!("{base_version}+{target}");
    let out_deb = output.join(deb_filename(base_version, target));
    let tmp = tempfile::Builder::new().prefix("distro-").tempdir_in(output)?;
    let root = tmp.path().join("app");
    run_checked(
        Command::new("cp").args([
            "-a",
            "--reflink=auto",
            &app.to_string_lossy(),
            &root.to_string_lossy(),
        ]),
        "copy staged app tree",
    )?;
    let lib = root.join("usr/lib/polystrata");
    let pkg_ver = fs::read_to_string(lib.join("PACKAGE_VERSION"))
        .unwrap_or_default()
        .trim()
        .to_string();
    if pkg_ver != base_version {
        bail!("Desktop version ({pkg_ver}) differs from packaging version ({base_version})");
    }
    compile_guard(&lib)?;
    fs::write(lib.join("PACKAGE_VERSION"), format!("{version}\n"))?;
    let mut provenance: Value = serde_json::from_str(&fs::read_to_string(lib.join("PROVENANCE.json"))?)?;
    provenance["backports"] = json!({
        "Niko1221/Strata": {
            "split_gguf": "6310bc5891bee508be842264f81e3f73a9b96946",
            "qwen4_min_p": "c65f7f2e4eca88556c5b47a047bc6ddcb4ee1853",
        },
        "simplexai-labs/PolyStrata": {
            "prefill_yield": "4fb9abfabbaca638da3a92ea24baa25dd6678c6e",
            "reasoning_budget": "18ee3654f6e7075d3688421cb95ea130b73aaaec",
        },
    });
    provenance["version"] = json!(version);
    provenance["distribution"] = json!(title);
    provenance["memory_guard_sha256"] = json!(sha256_file(&lib.join("integrations/libpolystrata-memory-guard.so"))?);
    save_json(&lib.join("PROVENANCE.json"), &provenance)?;
    save_json(&root.join("usr/share/doc/polystrata/provenance.json"), &provenance)?;

    let readme = root.join("usr/share/doc/polystrata/README.Debian");
    let old_readme = fs::read_to_string(&readme)?;
    let rest = old_readme.split_once('\n').map(|(_, r)| r).unwrap_or("");
    fs::write(
        &readme,
        format!("Polystrata-γ {version} for {title} (amd64).\n{rest}"),
    )?;

    let control_path = root.join("DEBIAN/control");
    let mut fields = fs::read_to_string(&control_path)?.replace(base_version, &version);
    fields = Regex::new(r"(?m)^Description: .*")?
        .replace_all(&fields, format!("Description: Polystrata-γ for {title} with AMD RDNA3 engine"))
        .into_owned();
    let du_out = run_stdout(
        Command::new("du").args(["-sk", "--apparent-size", &root.join("usr").to_string_lossy()]),
        "du Installed-Size",
    )?;
    let size = du_out.split_whitespace().next().unwrap_or("0");
    fields = Regex::new(r"(?m)^Installed-Size: .*")?
        .replace_all(&fields, format!("Installed-Size: {size}"))
        .into_owned();
    fs::write(&control_path, fields)?;

    normalize_payload(&root)?;
    run_checked(
        Command::new("dpkg-deb").args([
            "--root-owner-group",
            "-Zzstd",
            "-z6",
            "--threads-max=2",
            "--build",
            &root.to_string_lossy(),
            &out_deb.to_string_lossy(),
        ]),
        "dpkg-deb --build",
    )?;
    if fs::metadata(&out_deb)?.len() >= (1u64 << 31) {
        bail!("{} exceeds GitHub's 2 GiB release asset limit", out_deb.display());
    }
    check_payload(&out_deb)?;
    Ok(out_deb)
}

pub fn verify_and_format_checksums(output: &Path, base_version: &str) -> Result<String> {
    let expected: BTreeSet<String> = TARGETS
        .iter()
        .map(|(t, _)| deb_filename(base_version, t))
        .collect();
    let mut found = BTreeSet::new();
    for entry in fs::read_dir(output)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.ends_with(".deb") {
            found.insert(name);
        }
    }
    if found != expected {
        bail!("Expected one Ubuntu, one Linux Mint and one Debian installer in {}", output.display());
    }
    let mut lines = String::new();
    for (target, _) in TARGETS {
        let file = output.join(deb_filename(base_version, target));
        for (key, val) in [
            ("Package", "polystrata-gamma".to_string()),
            ("Version", format!("{base_version}+{target}")),
            ("Architecture", "amd64".to_string()),
        ] {
            let actual = run_stdout(
                Command::new("dpkg-deb").args(["-f", &file.to_string_lossy(), key]),
                "dpkg-deb -f",
            )?;
            if actual.trim() != val {
                bail!("Incorrect {key} in {}: got {}, expected {val}", file.display(), actual.trim());
            }
        }
        check_payload(&file)?;
        lines.push_str(&format!(
            "{}  {}\n",
            sha256_file(&file)?,
            file.file_name().unwrap_or_default().to_string_lossy()
        ));
    }
    Ok(lines)
}

pub fn build_packages(
    repo: &Path,
    seed: &Path,
    output: &Path,
    ui_dist: &Path,
    unpacked: bool,
    only_target: Option<&str>,
) -> Result<()> {
    let base_version = active_version();
    let seed_sha = sha256_file(seed)?;
    let is_raw_seed = seed_sha == SEED_SHA;
    if !ui_dist.join("index.html").is_file() {
        bail!("Build the desktop frontend (index.html) before assembling packages: {}", ui_dist.display());
    }
    let here = repo.join("packaging/linux");
    fs::create_dir_all(output)?;
    let stage = tempfile::Builder::new().prefix("stage-").tempdir_in(output)?;
    let app = stage.path().join("app");
    run_checked(
        Command::new("dpkg-deb").args(["-R", &seed.to_string_lossy(), &app.to_string_lossy()]),
        "dpkg-deb -R seed",
    )?;

    let lib = app.join("usr/lib/polystrata");
    let upstream = repo.join("upstream/polystrata");

    let terminal = lib.join("terminal");
    if upstream.join("terminal/data").is_dir() {
        copy_tree_filtered(&upstream.join("terminal/data"), &terminal.join("data"))?;
    }
    for root_dir in [&lib, &terminal] {
        fs::write(root_dir.join("COMMIT"), format!("{POLY_COMMIT}\n"))?;
    }
    for b_dir in [&terminal, &lib.join("control")] {
        fs::create_dir_all(b_dir)?;
        let bf = b_dir.join("BUNDLE.json");
        let mut bundle: Value = fs::read_to_string(&bf)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_else(|| json!({"version": "0.2.28"}));
        bundle["native_rust"] = json!(true);
        bundle["source_commit"] = json!(POLY_COMMIT);
        save_json(&bf, &bundle)?;
    }
    fs::copy(repo.join("README.md"), lib.join("README.md"))?;

    // Unpack verified desktop shell (or locally compiled Tauri desktop if present and requested).
    let desktop = lib.join("polystrata-desktop");
    let shell_new = desktop.with_extension("new");
    run_checked(
        Command::new("zstd").args([
            "-qdf",
            &here.join("desktop.zst").to_string_lossy(),
            "-o",
            &shell_new.to_string_lossy(),
        ]),
        "unpack desktop.zst",
    )?;
    if sha256_file(&shell_new)? != DESKTOP_SHA {
        bail!("Desktop shell checksum mismatch");
    }
    set_exec(&shell_new)?;
    fs::rename(&shell_new, &desktop)?;

    // Install compiled Vite React UI into host/dist.
    let host_dir = lib.join("host");
    copy_tree_filtered(ui_dist, &host_dir.join("dist"))?;

    // Patch & verify GPU C++/HIP engine binaries.
    let info_path = lib.join("engines/qwen4-dflash2/BUILD.json");
    let mut info: Value = serde_json::from_str(&fs::read_to_string(&info_path)?)?;
    let engines_dir = info_path.parent().unwrap();
    const FINAL_STRATA_SHA: &str = "94ee7df876b0b2ec0b8bd133a439362ecea254c1e5fc09f6ad64ed07b8d9a00f";
    const FINAL_FLASH_NEXT_SHA: &str = "a5ec7336f6d950db21c31410fa1ea0d5f65743a4e8593ac8d9faa87accd9ec2c";
    const FINAL_POLY_SHA: &str = "969e0b9df863a010b3f40f50ea3876e4d3855c249d957dca6935be6a668533d8";

    let poly = engines_dir.join("strata-poly");
    run_checked(
        Command::new("zstd").args([
            "-qdf",
            &here.join("strata-poly.zst").to_string_lossy(),
            "-o",
            &poly.to_string_lossy(),
        ]),
        "unpack strata-poly",
    )?;
    if sha256_file(&poly)? != "3fc6566a98ea83f6a90f369ce4fcdb110518a5db96ca5ca3f3e86e11e7cefdfb" {
        bail!("Rebuilt engine checksum failed: strata-poly");
    }
    set_exec(&poly)?;
    {
        let new_poly = poly.with_extension("new");
        run_checked(
            Command::new("zstd").args([
                "-qdf",
                "--memory=256MB",
                &format!("--patch-from={}", poly.display()),
                &here.join("strata-poly-offload.zst").to_string_lossy(),
                "-o",
                &new_poly.to_string_lossy(),
            ]),
            "offload patch strata-poly",
        )?;
        if sha256_file(&new_poly)? != FINAL_POLY_SHA {
            bail!("Offload engine checksum failed: strata-poly");
        }
        set_exec(&new_poly)?;
        fs::rename(&new_poly, &poly)?;
        info["strata-poly_sha256"] = json!(FINAL_POLY_SHA);
    }

    if is_raw_seed {
        for (name, expected) in [
            ("strata", "c1f75df7b8d8cc3a5973152370319ceb2bae927bf7dc7d8867e43d3d5e94043b"),
            ("strata-flash-next", "db2f92bb88d8fcd406b840f6201ead3a32de6a3e99e00508b250ec30c1dbf98c"),
        ] {
            let eng = engines_dir.join(name);
            let new_eng = eng.with_extension("new");
            let base_key = format!("{name}_sha256");
            if Some(sha256_file(&eng)?.as_str()) != info.get(&base_key).and_then(|v| v.as_str()) {
                bail!("Unexpected base engine checksum: {name}");
            }
            run_checked(
                Command::new("zstd").args([
                    "-qdf",
                    &format!("--patch-from={}", eng.display()),
                    &here.join(format!("{name}.zst")).to_string_lossy(),
                    "-o",
                    &new_eng.to_string_lossy(),
                ]),
                &format!("patch {name}"),
            )?;
            if sha256_file(&new_eng)? != expected {
                bail!("Rebuilt engine checksum failed: {name}");
            }
            set_exec(&new_eng)?;
            fs::rename(&new_eng, &eng)?;
            info[base_key] = json!(expected);
        }

        for (target_eng, expected) in [
            (engines_dir.join("strata-flash-next"), "a142bb13723c5eec1539820cb1f464831fd6c0d428e375a0103a5cfd91a97dd3"),
            (engines_dir.join("strata"), FINAL_STRATA_SHA),
        ] {
            let name = target_eng.file_name().unwrap().to_string_lossy().into_owned();
            let new_eng = target_eng.with_extension("new");
            run_checked(
                Command::new("zstd").args([
                    "-qdf",
                    "--memory=256MB",
                    &format!("--patch-from={}", target_eng.display()),
                    &here.join(format!("{name}-offload.zst")).to_string_lossy(),
                    "-o",
                    &new_eng.to_string_lossy(),
                ]),
                &format!("offload patch {name}"),
            )?;
            if sha256_file(&new_eng)? != expected {
                bail!("Offload engine checksum failed: {name}");
            }
            set_exec(&new_eng)?;
            fs::rename(&new_eng, &target_eng)?;
            info[format!("{name}_sha256")] = json!(expected);
        }

        let flash_eng = engines_dir.join("strata-flash-next");
        let new_flash = flash_eng.with_extension("new");
        run_checked(
            Command::new("zstd").args([
                "-qdf",
                &format!("--patch-from={}", flash_eng.display()),
                &here.join("strata-flash-next-lora.zst").to_string_lossy(),
                "-o",
                &new_flash.to_string_lossy(),
            ]),
            "routed LoRA patch strata-flash-next",
        )?;
        if sha256_file(&new_flash)? != FINAL_FLASH_NEXT_SHA {
            bail!("Flash Next routed LoRA engine checksum mismatch");
        }
        set_exec(&new_flash)?;
        fs::rename(&new_flash, &flash_eng)?;
    } else {
        if sha256_file(&engines_dir.join("strata"))? != FINAL_STRATA_SHA {
            bail!("Seed package strata engine checksum mismatch (neither raw seed nor verified polystrata-gamma seed)");
        }
        if sha256_file(&engines_dir.join("strata-flash-next"))? != FINAL_FLASH_NEXT_SHA {
            bail!("Seed package strata-flash-next engine checksum mismatch (neither raw seed nor verified polystrata-gamma seed)");
        }
        set_exec(&engines_dir.join("strata"))?;
        set_exec(&engines_dir.join("strata-flash-next"))?;
    }
    info["strata_sha256"] = json!(FINAL_STRATA_SHA);
    info["strata-flash-next_sha256"] = json!(FINAL_FLASH_NEXT_SHA);
    info["flash_next_routed_lora"] = json!(true);
    info["engram_ssd_bytes"] = json!(true);
    info["strata-poly_source_commit"] = json!(POLY_COMMIT);
    info["model_resources_bundled"] = json!(false);
    save_json(&info_path, &info)?;

    let poly_home = terminal.join("engine-poly");
    fs::create_dir_all(&poly_home)?;
    fs::copy(&poly, poly_home.join("strata-poly"))?;

    let vision_muse = poly_home.join("strata-vision-muse");
    run_checked(
        Command::new("zstd").args([
            "-qdf",
            &here.join("strata-vision-muse.zst").to_string_lossy(),
            "-o",
            &vision_muse.to_string_lossy(),
        ]),
        "unpack strata-vision-muse",
    )?;
    if sha256_file(&vision_muse)? != "79f5bafae75c314eb65fdce867454f93a1689271e86b18bd3a4a8e94c33e48e2" {
        bail!("Muse Glimmer vision encoder checksum mismatch");
    }
    set_exec(&vision_muse)?;

    let src_hash = compute_engine_source_hash(&upstream.join("engine"))?;
    let stamp_file = poly_home.join("BUILD.json");
    let mut stamp: Value = fs::read_to_string(&stamp_file)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| json!({}));
    stamp["src"] = json!(src_hash);
    stamp["archs"] = json!(["gfx1100", "gfx1101", "gfx1102", "gfx1151"]);
    stamp["commit"] = json!(POLY_COMMIT);
    save_json(&stamp_file, &stamp)?;

    let doc_dir = app.join("usr/share/doc/polystrata");
    fs::create_dir_all(&doc_dir)?;
    let mut provenance: Value = serde_json::from_str(&fs::read_to_string(lib.join("PROVENANCE.json"))?)?;
    let maya = here.join("nemochonk");
    let nemo = poly_home.join("maya-nemochonk");
    run_checked(
        Command::new("zstd").args([
            "-qdf",
            &maya.join("engine.zst").to_string_lossy(),
            "-o",
            &nemo.to_string_lossy(),
        ]),
        "unpack maya-nemochonk",
    )?;
    let want_nemo = fs::read_to_string(maya.join("engine.sha256"))?.trim().to_string();
    if sha256_file(&nemo)? != want_nemo {
        bail!("NemoChonk engine checksum mismatch");
    }
    set_exec(&nemo)?;
    for name in ["LICENSE", "LICENSE.qwen4moe", "README.md"] {
        fs::copy(maya.join(name), doc_dir.join(format!("maya-{name}")))?;
    }
    provenance["maya_nemochonk"] = json!({
        "commit": "1b8ae087f146187806072715f0a8a6f9b164c385",
        "sha256": want_nemo,
        "arch": "gfx1100",
    });

    let maya_l_dir = maya.join("maya-l");
    let maya_l_bin = poly_home.join("maya-l/maya-nemochonk");
    fs::create_dir_all(maya_l_bin.parent().unwrap())?;
    run_checked(
        Command::new("zstd").args([
            "-qdf",
            &maya_l_dir.join("engine.zst").to_string_lossy(),
            "-o",
            &maya_l_bin.to_string_lossy(),
        ]),
        "unpack maya-l",
    )?;
    let want_maya_l = fs::read_to_string(maya_l_dir.join("engine.sha256"))?.trim().to_string();
    if sha256_file(&maya_l_bin)? != want_maya_l {
        bail!("Maya-L engine checksum mismatch");
    }
    set_exec(&maya_l_bin)?;
    fs::copy(maya_l_dir.join("LICENSE"), doc_dir.join("maya-l-LICENSE"))?;
    provenance["maya_l"] = json!({
        "commit": "580ba5b5aeb9c1d21c952ab5e4ce896f2374d0a8",
        "version": "1.2.48",
        "patch_sha256": sha256_file(&maya_l_dir.join("gamma.patch"))?,
        "sha256": want_maya_l,
        "arch": "gfx1100",
    });
    provenance["media_tools"] = install_media_tools(&lib)?;
    provenance["package"] = json!("polystrata-gamma");
    provenance["native_rust_stack"] = json!(true);
    provenance["draft_model_bundled"] = json!(false);
    provenance["model_resources_bundled"] = json!(false);
    provenance["gpu_runtime_bundled"] = json!(false);
    provenance["version"] = json!(base_version);
    provenance["desktop_sha256"] = json!(DESKTOP_SHA);
    provenance["tag"] = json!(POLY_TAG);
    provenance["commit"] = json!(POLY_COMMIT);
    provenance["engine_sha256"] = json!(sha256_file(&poly)?);
    provenance["vision_muse_sha256"] = json!(sha256_file(&vision_muse)?);
    provenance["dflash2"] = info.clone();
    provenance["seed_package_sha256"] = json!(seed_sha);
    save_json(&lib.join("PROVENANCE.json"), &provenance)?;
    save_json(&doc_dir.join("provenance.json"), &provenance)?;

    fs::write(lib.join("PACKAGE_VERSION"), format!("{base_version}\n"))?;
    let readme_ub = doc_dir.join("README.Ubuntu");
    let readme_deb = doc_dir.join("README.Debian");
    if readme_ub.is_file() {
        let old = fs::read_to_string(&readme_ub)?;
        let rest = old.split_once('\n').map(|(_, r)| r).unwrap_or("");
        fs::write(
            &readme_deb,
            format!("Polystrata-γ {base_version} (amd64).\n{rest}"),
        )?;
        fs::remove_file(&readme_ub)?;
    } else if readme_deb.is_file() {
        let old = fs::read_to_string(&readme_deb)?;
        let rest = old.split_once('\n').map(|(_, r)| r).unwrap_or("");
        fs::write(
            &readme_deb,
            format!("Polystrata-γ {base_version} (amd64).\n{rest}"),
        )?;
    }
    // Update .desktop, DEBIAN maintainer scripts, autostart & DEBIAN/control metadata idempotently across raw or Gamma seed packages.
    let postinst_path = app.join("DEBIAN/postinst");
    if postinst_path.is_file() {
        let postinst = fs::read_to_string(&postinst_path)?.replace(
            "/usr/bin/python3 /usr/lib/polystrata/integrations/polystrata-dock.py --install",
            "/usr/lib/polystrata/bin/polystrata-rs dock-pin --install",
        );
        fs::write(&postinst_path, postinst)?;
        set_exec(&postinst_path)?;
    }
    let autostart_dock = app.join("etc/xdg/autostart/polystrata-dock.desktop");
    if autostart_dock.is_file() {
        let desktop_txt = fs::read_to_string(&autostart_dock)?.replace(
            "Exec=/usr/bin/python3 /usr/lib/polystrata/integrations/polystrata-dock.py",
            "Exec=/usr/lib/polystrata/bin/polystrata-rs dock-pin",
        );
        fs::write(&autostart_dock, desktop_txt)?;
    }
    if let Ok(entries) = fs::read_dir(app.join("usr/share/applications")) {
        for e in entries.flatten() {
            if e.path().extension().and_then(|x| x.to_str()) == Some("desktop") {
                let text = fs::read_to_string(e.path())?.replace("Name=PolyStrata\n", "Name=Polystrata-γ\n");
                fs::write(e.path(), text)?;
            }
        }
    }
    let control_path = app.join("DEBIAN/control");
    let mut fields = fs::read_to_string(&control_path)?
        .replace("Description: PolyStrata ", "Description: Polystrata-γ ")
        .replace("pinned Python runtime", "native Rust runtime")
        .replace("v0.2.20-poly.12", POLY_TAG)
        .replace("Package: polystrata\n", "Package: polystrata-gamma\n")
        .replace("libstdc++6 (>= 12)", "libstdc++6 (>= 14)")
        .replace(
            "https://github.com/simplexai-labs/PolyStrata",
            "https://github.com/NullMagic2/Polystrata-Gamma",
        );
    fields = Regex::new(r"(?m)^Version: .*")?
        .replace_all(&fields, format!("Version: {base_version}"))
        .into_owned();
    fields = Regex::new(r"(?m)^Conflicts:.*")?
        .replace_all(&fields, "Conflicts: strata-desktop, polystrata, polystrata-qwen4-mtp")
        .into_owned();
    fields = Regex::new(r"(?m)^(?:Replaces|Provides): .*\n?")?
        .replace_all(&fields, "")
        .into_owned();
    if !fields.ends_with('\n') {
        fields.push('\n');
    }
    fields.push_str(&format!(
        "Replaces: polystrata (<< {base_version})\nProvides: polystrata (= {base_version})\n"
    ));
    let re_depends = Regex::new(r"(?m)^Depends:\s*(.*)$")?;
    if let Some(cap) = re_depends.captures(&fields) {
        let existing_deps = cap.get(1).map(|m| m.as_str()).unwrap_or("");
        let mut clean_deps: Vec<String> = vec![
            "xvfb".to_string(),
            "xauth".to_string(),
            "x11-utils".to_string(),
            "dbus-daemon".to_string(),
        ];
        for raw_dep in existing_deps.split(',') {
            let dep = raw_dep.trim();
            if dep.is_empty() {
                continue;
            }
            let pkg_name = dep.split_whitespace().next().unwrap_or(dep);
            if matches!(pkg_name, "python3" | "python3-gi" | "gir1.2-gtk-3.0") {
                continue;
            }
            if !clean_deps.iter().any(|d| d == dep) {
                clean_deps.push(dep.to_string());
            }
        }
        let new_depends = format!("Depends: {}", clean_deps.join(", "));
        fields = re_depends.replace(&fields, new_depends.as_str()).into_owned();
    }
    if !fields.contains("Recommends: gamescope") {
        if Regex::new(r"(?m)^Recommends: ")?.is_match(&fields) {
            fields = Regex::new(r"(?m)^Recommends: ")?
                .replace_all(&fields, "Recommends: gamescope, ")
                .into_owned();
        } else {
            fields.push_str("Recommends: gamescope\n");
        }
    }
    fs::write(&control_path, fields)?;

    // Compact: keep only active GPU engines, hardlink strata-poly, and remove ALL legacy Python + Node + Harness runtimes!
    let keep_engines = ["strata", "strata-flash-next", "strata-poly", "BUILD.json", "loop-supported.json"];
    for entry in fs::read_dir(engines_dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if keep_engines.contains(&name.as_str()) {
            continue;
        }
        if entry.path().is_dir() {
            fs::remove_dir_all(entry.path())?;
        } else {
            fs::remove_file(entry.path())?;
        }
    }
    fs::remove_file(engines_dir.join("strata-poly"))?;
    fs::hard_link(poly_home.join("strata-poly"), engines_dir.join("strata-poly"))?;
    let flash_loop = engines_dir.join("flash-next-loop");
    fs::create_dir_all(&flash_loop)?;
    fs::copy(
        here.join("flash-next-loop-supported.json"),
        flash_loop.join("flash-next-loop-supported.json"),
    )?;
    let _ = fs::remove_dir_all(poly_home.join("rocm"));

    // Strip all legacy CPython, Node.js, @deepseek-ai/dsh Harness, uncompiled C++ engine sources, and JS/Python directories!
    for rel in [
        "engine",
        "node",
        "harness",
        "host/server",
        "terminal/python",
        "terminal/serve",
        "terminal/strata_control",
        "terminal/strata_cli",
        "terminal/tools",
        "terminal/tests",
        "terminal/bench",
        "terminal/ref",
        "terminal/crates",
        "terminal/integrations",
        "control/python",
        "control/serve",
        "control/strata_control",
        "control/strata_cli",
        "control/tools",
        "control/tests",
        "control/third_party",
        "control/metal",
        "control/docs",
        "docs",
        "integrations",
    ] {
        let _ = fs::remove_dir_all(lib.join(rel));
    }
    let _ = fs::remove_file(host_dir.join("package.json"));
    let _ = fs::remove_file(lib.join("polystrata.py"));
    let _ = fs::remove_file(lib.join("setup.sh"));
    for dir in [&lib, &terminal, &lib.join("control")] {
        if let Ok(entries) = fs::read_dir(dir) {
            for e in entries.flatten() {
                if e.file_type().map(|t| t.is_file()).unwrap_or(false) {
                    let n = e.file_name().to_string_lossy().into_owned();
                    if n.ends_with(".py") || (n.starts_with("requirements") && n.ends_with(".txt")) {
                        let _ = fs::remove_file(e.path());
                    }
                }
            }
        }
    }

    // Install unified `polystrata-rs` binary and zero-overhead carrier symlinks for desktop.zst.
    let current_exe = env::current_exe()?;
    let rust_release = repo.join("rust/target/release/polystrata-rs");
    let src_bin = if rust_release.is_file() {
        rust_release
    } else {
        current_exe
    };
    let bin_dir = lib.join("bin");
    fs::create_dir_all(&bin_dir)?;
    let installed_bin = bin_dir.join("polystrata-rs");
    fs::copy(&src_bin, &installed_bin)?;
    set_exec(&installed_bin)?;

    symlink_rel(&app.join("usr/bin/polystrata"), "../lib/polystrata/bin/polystrata-rs")?;
    symlink_rel(&app.join("usr/bin/polystrata-preview"), "../lib/polystrata/bin/polystrata-rs")?;
    symlink_rel(&lib.join("control/polystrata-rs"), "../bin/polystrata-rs")?;
    symlink_rel(&lib.join("control/python/bin/python3"), "../../../bin/polystrata-rs")?;
    fs::write(lib.join("control/strata.py"), "# replaced by polystrata-rs\n")?;
    symlink_rel(&lib.join("node/node"), "../bin/polystrata-rs")?;
    fs::create_dir_all(lib.join("host/server"))?;
    fs::write(lib.join("host/server/index.mjs"), "// replaced by polystrata-rs host\n")?;

    // Copy 4 lean user docs & 3 integration data/guard files.
    fs::create_dir_all(lib.join("docs"))?;
    for name in ["INSTALL.md", "TERMINAL.md", "SOURCE_INSTALL.md"] {
        let s = upstream.join("docs").join(name);
        if s.is_file() {
            fs::copy(&s, lib.join("docs").join(name))?;
        }
    }
    fs::copy(
        repo.join("docs/GAMMA_RENDERING.md"),
        lib.join("docs/GAMMA_RENDERING.md"),
    )?;
    fs::create_dir_all(lib.join("integrations"))?;
    for name in ["nemochonk.json", "model-resources.json", "polystrata-memory-guard.c"] {
        fs::copy(here.join(name), lib.join("integrations").join(name))?;
    }

    run_checked(
        Command::new(&installed_bin).arg("--version"),
        "verify staged polystrata-rs",
    )?;

    if unpacked {
        compile_guard(&lib)?;
        normalize_payload(&app)?;
        let dst = output.join("app");
        if dst.exists() {
            fs::remove_dir_all(&dst)?;
        }
        fs::rename(&app, &dst)?;
        return Ok(());
    }

    if let Some(single) = only_target {
        package_distro(&app, output, single, &base_version)?;
        return Ok(());
    }

    for (target, _) in TARGETS {
        package_distro(&app, output, target, &base_version)?;
    }
    let _ = verify_and_format_checksums(output, &base_version)?;
    Ok(())
}

pub fn publish_release(packages: &Path) -> Result<()> {
    let base_version = active_version();
    let sums_file = packages.join("SHA256SUMS");
    let _ = fs::remove_file(&sums_file);
    let _ = verify_and_format_checksums(packages, &base_version)?;
    let assets: Vec<PathBuf> = TARGETS
        .iter()
        .map(|(t, _)| packages.join(deb_filename(&base_version, t)))
        .collect();
    if let Ok(repo_env) = env::var("GITHUB_REPOSITORY") {
        env::set_var("GH_REPO", repo_env);
    }
    let commit = match env::var("GITHUB_SHA") {
        Ok(s) if !s.trim().is_empty() => s,
        _ => run_stdout(Command::new("git").args(["rev-parse", "HEAD"]), "git rev-parse HEAD")?
            .trim()
            .to_string(),
    };
    let tag = format!("v{}", base_version.replace('+', "-"));
    let revision = base_version.rsplit_once('-').map(|(_, r)| r).unwrap_or("107");
    let title = format!("Polystrata-γ · Revision {revision} for Ubuntu, Linux Mint and Debian");
    let rows: String = TARGETS
        .iter()
        .map(|(target, name)| format!("| {name} | `{}` |", deb_filename(&base_version, target)))
        .collect::<Vec<_>>()
        .join("\n");
    let notes = format!(
        "Choose **one** installer for your amd64 desktop.\n\n\
         | Distribution | File under Assets |\n\
         | --- | --- |\n\
         {rows}\n\n\
         ## What’s new in revision {revision}\n\n\
         - **Zero Python Dependencies & Smaller Installers (`-75.3 MiB` Installed, `168 MB` `.deb`)**:\n\
           - Ports `/usr/bin/polystrata-preview` (isolated `gamescope`/`xvfb-run` X11 capture + `xwd` `ZPixmap` compositing + PNG encoding) and GNOME dock pinning (`dock-pin`) into native Rust (`polystrata-rs`), removing `python3`, `python3-gi`, and `gir1.2-gtk-3.0` from `.deb` `Depends:`.\n\
           - Strips the uncompiled `73.7 MiB` `/usr/lib/polystrata/engine` source copy and legacy Python files from the `.deb` packages and deletes all remaining dead `.py` scripts from the repository (`-49.4K` LOC), while porting macOS Metal build generators (`q36_host.cpp`, `embed_metal.cpp`) to C++ so macOS Metal and Rust builds require zero Python.\n\
         - **HuggingFace Hub Browser, Multi-Shard Downloader & Visual Browser Fixes**:\n\
           - Fixes `/api/native/hub/{{search,files,check}}` response schemas to match `ModelManager.tsx` / `hub-fit.ts` (`results` array, direct URL/`owner/repo` lookup, `.gguf`/`.strata` grouping with embedded `-MTP-` support, bounded 64 KiB Range header probing, `polyHub` + `hub-pins.json` verification, and NemoChonk 95B geometry detection).\n\
           - Fixes `hubTransfer` flat progress state & live `native` SSE updates, full multi-shard + companion `mmproj` projector downloading with `Accept-Encoding: identity` & SHA-256 verification, and post-download model registration for both `strata-poly` and `nemochonk` families.\n\
           - Fixes Visual Automation Browser `/api/visual-browser/stage/:id` preview lookup (`id` vs `token`), Automation Browser start page rendering on `open`, `hostPort` injection, navigation/tab metadata & frame sync, and Linux browser discovery (Flatpak/Vivaldi/Opera + AppArmor `--no-sandbox` retry).\n\n\
         Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya\n\n\
         ## Install or upgrade\n\n\
         ```bash\n\
         sudo apt install ./polystrata-gamma_*.deb\n\
         ```\n"
    );

    let notes_tmp = tempfile::NamedTempFile::new()?;
    fs::write(notes_tmp.path(), &notes)?;
    let exists = Command::new("gh")
        .args(["release", "view", &tag])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()?
        .success();
    if !exists {
        run_checked(
            Command::new("gh").args([
                "release",
                "create",
                &tag,
                "--draft",
                "--target",
                &commit,
                "--title",
                &title,
                "--notes-file",
                &notes_tmp.path().to_string_lossy(),
            ]),
            "gh release create",
        )?;
    }
    // Upload ONLY .deb packages (never SHA256SUMS or source archives).
    let mut upload_cmd = Command::new("gh");
    upload_cmd.args(["release", "upload", &tag]);
    for asset in &assets {
        upload_cmd.arg(asset);
    }
    upload_cmd.arg("--clobber");
    run_checked(&mut upload_cmd, "gh release upload")?;
    run_checked(
        Command::new("gh").args([
            "release",
            "edit",
            &tag,
            "--draft=false",
            "--prerelease=false",
            "--latest",
            "--notes-file",
            &notes_tmp.path().to_string_lossy(),
            "--title",
            &title,
        ]),
        "gh release edit publish",
    )?;
    let url = run_stdout(
        Command::new("gh").args(["release", "view", &tag, "--json", "url", "--jq", ".url"]),
        "gh release view url",
    )?;
    println!("{}", url.trim());
    Ok(())
}

pub fn run_package_cli(args: &[String]) -> Result<i32> {
    if args.is_empty() {
        bail!("Usage: polystrata-rs package <build|distro|checksums|publish> ...");
    }
    match args[0].as_str() {
        "build" => {
            let mut pos = Vec::new();
            let mut ui_dist: Option<PathBuf> = None;
            let mut unpacked = false;
            let mut only_target: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--ui-dist" => {
                        i += 1;
                        ui_dist = Some(PathBuf::from(args.get(i).context("--ui-dist requires a path")?));
                    }
                    "--unpacked" => unpacked = true,
                    "--target" => {
                        i += 1;
                        only_target = Some(args.get(i).context("--target requires a name")?.clone());
                    }
                    other => pos.push(PathBuf::from(other)),
                }
                i += 1;
            }
            if pos.len() != 2 {
                bail!("Usage: polystrata-rs package build <seed.deb> <output_dir> [--ui-dist DIR] [--unpacked] [--target ubuntu|linuxmint22.3|debian13]");
            }
            let repo = env::current_dir()?;
            let dist = ui_dist.unwrap_or_else(|| repo.join("app/host/dist"));
            build_packages(
                &repo,
                &pos[0],
                &pos[1],
                &dist,
                unpacked,
                only_target.as_deref(),
            )?;
            Ok(0)
        }
        "distro" => {
            if args.len() != 4 {
                bail!("Usage: polystrata-rs package distro <unpacked_app_dir> <output_dir> <ubuntu|linuxmint22.3|debian13>");
            }
            let ver = active_version();
            package_distro(Path::new(&args[1]), Path::new(&args[2]), &args[3], &ver)?;
            Ok(0)
        }
        "checksums" => {
            if args.len() != 2 {
                bail!("Usage: polystrata-rs package checksums <output_dir>");
            }
            let ver = active_version();
            let sums = verify_and_format_checksums(Path::new(&args[1]), &ver)?;
            fs::write(Path::new(&args[1]).join("SHA256SUMS"), &sums)?;
            print!("{sums}");
            Ok(0)
        }
        "publish" => {
            if args.len() != 2 {
                bail!("Usage: polystrata-rs package publish <packages_dir>");
            }
            publish_release(Path::new(&args[1]))?;
            Ok(0)
        }
        other => bail!("Unknown package subcommand: {other}"),
    }
}
