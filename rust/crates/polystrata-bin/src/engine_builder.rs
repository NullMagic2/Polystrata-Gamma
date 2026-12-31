//! Cross-platform generic & native engine builder (`polystrata engine info|build`).
//!
//! Builds `strata` and `strata-poly` from `upstream/polystrata/engine` for:
//! - AMD HIP (generic RDNA2/RDNA3/RDNA4 including RX 6600 `gfx1032`, or targeted `--arch`)
//! - NVIDIA CUDA (generic `sm_75..sm_90`, or targeted `--arch`)
//! - Apple Silicon Metal (macOS)
//! - Intel SYCL
//! - Portable CPU fallback (no GPU SDK required)

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{bail, Context, Result};
use serde_json::json;
use strata_core::hardware::{
    is_supported_hip_arch, probe_hardware, HardwareReport, GENERIC_CUDA_ARCHS, GENERIC_HIP_ARCHS,
};
use strata_core::paths::{atomic_write_private, components_dir, package_root};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineBuildPlan {
    pub backend: String,
    pub archs: String,
    pub generic: bool,
    pub source_dir: PathBuf,
    pub build_dir: PathBuf,
    pub cmake_args: Vec<String>,
    pub targets: Vec<String>,
    pub install_label: String,
}

fn find_engine_source(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit {
        if p.join("CMakeLists.txt").is_file() {
            return Some(p.to_path_buf());
        }
    }
    let mut candidates = Vec::new();
    if let Ok(cwd) = env::current_dir() {
        candidates.push(cwd.join("upstream/polystrata/engine"));
        candidates.push(cwd.join("engine"));
        candidates.push(cwd.clone());
    }
    let pkg = package_root();
    candidates.push(pkg.join("upstream/polystrata/engine"));
    candidates.push(pkg.join("engine"));
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("upstream/polystrata/engine"));
            candidates.push(dir.join("../upstream/polystrata/engine"));
            candidates.push(dir.join("../../upstream/polystrata/engine"));
        }
    }
    candidates
        .into_iter()
        .find(|p| p.join("CMakeLists.txt").is_file())
}

fn has_tool_on_path(name: &str) -> bool {
    let exe_name = if cfg!(windows) && !name.ends_with(".exe") {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    env::var("PATH")
        .unwrap_or_default()
        .split(if cfg!(windows) { ';' } else { ':' })
        .filter(|d| !d.is_empty())
        .any(|d| Path::new(d).join(&exe_name).is_file())
}

pub fn plan_engine_build(
    hw: &HardwareReport,
    source_dir: &Path,
    backend_override: Option<&str>,
    arch_override: Option<&str>,
    generic: bool,
    native_only: bool,
    build_dir_override: Option<&Path>,
    use_ninja: bool,
) -> Result<EngineBuildPlan> {
    let backend = match backend_override
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty() && s != "auto")
    {
        Some(b) => b,
        None => {
            if matches!(hw.backend.as_str(), "hip" | "cuda" | "metal" | "sycl" | "cpu") {
                hw.backend.clone()
            } else {
                "cpu".to_string()
            }
        }
    };

    if !matches!(backend.as_str(), "hip" | "cuda" | "metal" | "sycl" | "cpu") {
        bail!("Unsupported backend '{backend}'. Choose one of: hip, cuda, metal, sycl, cpu.");
    }

    let effective_source = if backend == "metal" && source_dir.join("metal/CMakeLists.txt").is_file() {
        source_dir.join("metal")
    } else {
        source_dir.to_path_buf()
    };

    let (archs, label_suffix) = match backend.as_str() {
        "hip" => {
            if let Some(a) = arch_override.map(str::trim).filter(|s| !s.is_empty()) {
                (a.to_string(), a.replace(';', "-"))
            } else if native_only {
                let detected: Vec<String> = hw
                    .gpus
                    .iter()
                    .filter(|g| g.vendor.eq_ignore_ascii_case("amd") && is_supported_hip_arch(&g.arch))
                    .map(|g| g.arch.split(':').next().unwrap_or("").to_string())
                    .collect();
                if detected.is_empty() {
                    (GENERIC_HIP_ARCHS.to_string(), "generic".to_string())
                } else {
                    let joined = detected.join(";");
                    let tag = detected.join("-");
                    (joined, tag)
                }
            } else {
                // Default / --generic: build a generic multi-arch HIP binary covering RDNA2/3/4
                // (including RX 6600 gfx1032) plus any extra detected AMD arch.
                let mut list: Vec<String> = GENERIC_HIP_ARCHS
                    .split(';')
                    .map(String::from)
                    .collect();
                for g in &hw.gpus {
                    if g.vendor.eq_ignore_ascii_case("amd") && is_supported_hip_arch(&g.arch) {
                        let base = g.arch.split(':').next().unwrap_or("").to_string();
                        if !base.is_empty() && !list.iter().any(|x| x == &base) {
                            list.push(base);
                        }
                    }
                }
                (list.join(";"), "generic".to_string())
            }
        }
        "cuda" => {
            if let Some(a) = arch_override.map(str::trim).filter(|s| !s.is_empty()) {
                (a.to_string(), a.replace(';', "-"))
            } else if native_only {
                let detected: Vec<String> = hw
                    .gpus
                    .iter()
                    .filter(|g| g.vendor.eq_ignore_ascii_case("nvidia"))
                    .filter_map(|g| g.arch.strip_prefix("sm_").map(|s| format!("{s}-real")))
                    .collect();
                if detected.is_empty() {
                    (GENERIC_CUDA_ARCHS.to_string(), "generic".to_string())
                } else {
                    let joined = detected.join(";");
                    (joined, "native".to_string())
                }
            } else {
                (GENERIC_CUDA_ARCHS.to_string(), "generic".to_string())
            }
        }
        "metal" => ("arm64".to_string(), "metal".to_string()),
        "sycl" => ("sycl".to_string(), "generic".to_string()),
        _ => ("portable".to_string(), "generic".to_string()),
    };

    let build_dir = build_dir_override
        .map(Path::to_path_buf)
        .unwrap_or_else(|| {
            source_dir
                .join("build")
                .join(format!("{backend}-{label_suffix}"))
        });

    let mut cmake_args = vec![
        "-S".to_string(),
        effective_source.to_string_lossy().into_owned(),
        "-B".to_string(),
        build_dir.to_string_lossy().into_owned(),
        "-DCMAKE_BUILD_TYPE=Release".to_string(),
        "-DSTRATA_BUILD_TESTS=OFF".to_string(),
        "-DSTRATA_PORTABLE=ON".to_string(),
    ];
    if use_ninja {
        cmake_args.push("-G".to_string());
        cmake_args.push("Ninja".to_string());
    }

    let targets = match backend.as_str() {
        "hip" => {
            cmake_args.push("-DSTRATA_ENABLE_HIP=ON".to_string());
            cmake_args.push("-DSTRATA_ENABLE_CUDA=OFF".to_string());
            cmake_args.push("-DSTRATA_BUILD_POLY=ON".to_string());
            cmake_args.push("-DSTRATA_NATIVE_EXPERTS=ON".to_string());
            cmake_args.push(format!("-DCMAKE_HIP_ARCHITECTURES={archs}"));
            vec!["strata".to_string(), "strata-poly".to_string()]
        }
        "cuda" => {
            cmake_args.push("-DSTRATA_ENABLE_CUDA=ON".to_string());
            cmake_args.push("-DSTRATA_ENABLE_HIP=OFF".to_string());
            cmake_args.push("-DSTRATA_BUILD_POLY=ON".to_string());
            cmake_args.push("-DSTRATA_NATIVE_EXPERTS=ON".to_string());
            cmake_args.push("-DSTRATA_Q6K_EXPERTS=ON".to_string());
            cmake_args.push(format!("-DCMAKE_CUDA_ARCHITECTURES={archs}"));
            vec!["strata".to_string(), "strata-poly".to_string()]
        }
        "sycl" => {
            cmake_args.push("-DSTRATA_ENABLE_SYCL=ON".to_string());
            cmake_args.push("-DSTRATA_ENABLE_CUDA=OFF".to_string());
            cmake_args.push("-DSTRATA_ENABLE_HIP=OFF".to_string());
            cmake_args.push("-DSTRATA_NATIVE_EXPERTS=ON".to_string());
            vec!["strata".to_string()]
        }
        "metal" => {
            vec!["strata".to_string()]
        }
        _ => {
            cmake_args.push("-DSTRATA_ENABLE_CUDA=OFF".to_string());
            cmake_args.push("-DSTRATA_ENABLE_HIP=OFF".to_string());
            cmake_args.push("-DSTRATA_NATIVE_EXPERTS=ON".to_string());
            vec!["strata".to_string()]
        }
    };

    let install_label = format!("{backend}-{label_suffix}");

    Ok(EngineBuildPlan {
        backend,
        archs,
        generic: generic || !native_only,
        source_dir: effective_source,
        build_dir,
        cmake_args,
        targets,
        install_label,
    })
}

fn find_built_binary(build_dir: &Path, name: &str) -> Option<PathBuf> {
    let exe = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    let candidates = [
        build_dir.join(&exe),
        build_dir.join("Release").join(&exe),
        build_dir.join("bin").join(&exe),
        build_dir.join("bin/Release").join(&exe),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

fn install_built_binaries(plan: &EngineBuildPlan) -> Result<PathBuf> {
    let engine_root = components_dir().join("engine");
    let dest = engine_root.join(&plan.install_label);
    fs::create_dir_all(&dest)?;

    let mut installed = Vec::new();
    for target in &plan.targets {
        if let Some(src) = find_built_binary(&plan.build_dir, target) {
            let fname = src.file_name().unwrap();
            let dst = dest.join(fname);
            fs::copy(&src, &dst).with_context(|| {
                format!("Failed to copy {} to {}", src.display(), dst.display())
            })?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(&dst, fs::Permissions::from_mode(0o755));
            }
            installed.push(dst.to_string_lossy().into_owned());
        }
    }
    if installed.is_empty() {
        bail!(
            "No compiled engine binaries found in {}.",
            plan.build_dir.display()
        );
    }

    let build_meta = json!({
        "backend": plan.backend,
        "architectures": plan.archs.split(';').collect::<Vec<_>>(),
        "generic": plan.generic,
        "targets": plan.targets,
        "installed": installed,
        "os": env::consts::OS,
        "cpu_arch": env::consts::ARCH,
    });
    atomic_write_private(
        &dest.join("BUILD.json"),
        format!("{}\n", serde_json::to_string_pretty(&build_meta)?).as_bytes(),
    )?;

    let active = json!({
        "version": plan.install_label,
        "backend": plan.backend,
        "generic": plan.generic,
    });
    atomic_write_private(
        &engine_root.join("active.json"),
        format!("{}\n", serde_json::to_string_pretty(&active)?).as_bytes(),
    )?;

    Ok(dest)
}

pub fn run_engine_cli(args: &[String]) -> Result<i32> {
    let sub = args.first().map(String::as_str).unwrap_or("info");
    match sub {
        "help" | "-h" | "--help" => {
            println!(
                "Usage:\n  \
                 polystrata engine info\n  \
                 polystrata engine build [--auto | --backend hip|cuda|metal|sycl|cpu] [--generic | --native-only] [--arch <archs>] [--source <dir>] [--build-dir <dir>] [--install] [--dry-run]"
            );
            Ok(0)
        }
        "info" => {
            let hw = probe_hardware();
            let pkg = package_root();
            let root = pkg.join("terminal");
            let poly = strata_control_rs::prepare::poly_engine_path(&root);
            let source = find_engine_source(None);
            let info = json!({
                "os": env::consts::OS,
                "cpuArch": env::consts::ARCH,
                "hardware": hw,
                "polyEnginePath": poly.to_string_lossy(),
                "polyEnginePresent": poly.is_file(),
                "engineSourceDir": source.map(|p| p.to_string_lossy().into_owned()),
                "genericHipArchs": GENERIC_HIP_ARCHS.split(';').collect::<Vec<_>>(),
                "genericCudaArchs": GENERIC_CUDA_ARCHS.split(';').collect::<Vec<_>>(),
                "componentsEngineDir": components_dir().join("engine").to_string_lossy(),
                "recommendedCommand": "polystrata engine build --auto --generic --install",
            });
            println!("{}", serde_json::to_string_pretty(&info)?);
            Ok(0)
        }
        "build" => {
            let mut backend: Option<String> = None;
            let mut arch: Option<String> = None;
            let mut source: Option<PathBuf> = None;
            let mut build_dir: Option<PathBuf> = None;
            let mut generic = true;
            let mut native_only = false;
            let mut install = false;
            let mut dry_run = false;

            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--auto" => backend = None,
                    "--generic" => {
                        generic = true;
                        native_only = false;
                    }
                    "--native-only" => {
                        native_only = true;
                        generic = false;
                    }
                    "--install" => install = true,
                    "--dry-run" => dry_run = true,
                    "--backend" if i + 1 < args.len() => {
                        i += 1;
                        backend = Some(args[i].clone());
                    }
                    "--arch" if i + 1 < args.len() => {
                        i += 1;
                        arch = Some(args[i].clone());
                    }
                    "--source" if i + 1 < args.len() => {
                        i += 1;
                        source = Some(PathBuf::from(&args[i]));
                    }
                    "--build-dir" if i + 1 < args.len() => {
                        i += 1;
                        build_dir = Some(PathBuf::from(&args[i]));
                    }
                    other => bail!("Unknown option for `engine build`: {other}"),
                }
                i += 1;
            }

            let src_dir = find_engine_source(source.as_deref()).context(
                "Could not locate engine CMakeLists.txt. Pass --source <path/to/upstream/polystrata/engine>.",
            )?;
            let hw = probe_hardware();
            let use_ninja = has_tool_on_path("ninja");
            let plan = plan_engine_build(
                &hw,
                &src_dir,
                backend.as_deref(),
                arch.as_deref(),
                generic,
                native_only,
                build_dir.as_deref(),
                use_ninja,
            )?;

            println!(
                "Engine build plan: backend={} archs={} targets={:?} source={} build={}",
                plan.backend,
                plan.archs,
                plan.targets,
                plan.source_dir.display(),
                plan.build_dir.display()
            );
            if dry_run {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "backend": plan.backend,
                        "archs": plan.archs,
                        "targets": plan.targets,
                        "cmakeConfigureArgs": plan.cmake_args,
                        "installLabel": plan.install_label,
                    }))?
                );
                return Ok(0);
            }

            let cfg_status = Command::new("cmake")
                .args(&plan.cmake_args)
                .status()
                .context("Failed to run `cmake` (is CMake installed and on PATH?)")?;
            if !cfg_status.success() {
                bail!("cmake configure failed with status {cfg_status}");
            }

            let mut build_cmd = Command::new("cmake");
            build_cmd
                .arg("--build")
                .arg(&plan.build_dir)
                .arg("--config")
                .arg("Release")
                .arg("--parallel")
                .arg("--target");
            for t in &plan.targets {
                build_cmd.arg(t);
            }
            let build_status = build_cmd.status().context("Failed to run `cmake --build`")?;
            if !build_status.success() {
                bail!("cmake build failed with status {build_status}");
            }

            if install {
                let dest = install_built_binaries(&plan)?;
                println!("Installed generic/native engine into {}", dest.display());
            } else {
                println!("Build complete in {}", plan.build_dir.display());
            }
            Ok(0)
        }
        other => bail!("Unknown engine subcommand '{other}'. Try `polystrata engine info` or `polystrata engine build --auto --generic --install`."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use strata_core::hardware::{CpuInfo, GpuDevice};

    fn rx_6600_hw() -> HardwareReport {
        HardwareReport {
            ram_gb: 32.0,
            avail_ram_mib: 16384,
            cpu: CpuInfo {
                name: "AMD Ryzen 5 5600".to_string(),
                cores: 6,
                threads: 12,
            },
            engine_vendor: "amd".to_string(),
            backend: "hip".to_string(),
            gpus: vec![GpuDevice {
                index: 0,
                name: "AMD Radeon RX 6600".to_string(),
                vendor: "amd".to_string(),
                arch: "gfx1032".to_string(),
                vram_gb: 8.0,
                usable: true,
                uma: Some(false),
                integrated: Some(false),
                drives_display: None,
                reservation_driver: None,
                speed: None,
            }],
        }
    }

    #[test]
    fn plans_generic_hip_engine_including_rx_6600() {
        let hw = rx_6600_hw();
        let plan = plan_engine_build(
            &hw,
            Path::new("/tmp/engine"),
            None,
            None,
            true,
            false,
            None,
            true,
        )
        .unwrap();
        assert_eq!(plan.backend, "hip");
        assert!(plan.archs.contains("gfx1032"));
        assert!(plan.archs.contains("gfx1100"));
        assert!(plan.archs.contains("gfx1201"));
        assert_eq!(plan.targets, vec!["strata", "strata-poly"]);
        assert!(plan.cmake_args.iter().any(|a| a == "-DSTRATA_BUILD_POLY=ON"));
    }

    #[test]
    fn plans_native_only_rx_6600_and_cpu_fallback() {
        let hw = rx_6600_hw();
        let native = plan_engine_build(
            &hw,
            Path::new("/tmp/engine"),
            None,
            None,
            false,
            true,
            None,
            false,
        )
        .unwrap();
        assert_eq!(native.archs, "gfx1032");
        assert_eq!(native.install_label, "hip-gfx1032");

        let cpu = plan_engine_build(
            &hw,
            Path::new("/tmp/engine"),
            Some("cpu"),
            None,
            true,
            false,
            None,
            false,
        )
        .unwrap();
        assert_eq!(cpu.backend, "cpu");
        assert_eq!(cpu.targets, vec!["strata"]);
        assert!(cpu.cmake_args.iter().any(|a| a == "-DSTRATA_PORTABLE=ON"));
    }
}
