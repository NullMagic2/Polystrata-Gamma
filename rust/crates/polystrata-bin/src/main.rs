//! Unified native Rust executable (`polystrata-rs` / `/usr/bin/polystrata`) replacing:
//! - `/usr/bin/polystrata` (`polystrata-launcher.py`)
//! - `strata.py` (`strata_control` + `strata_cli`)
//! - `tools/strata_mcp.py` (`mcp` stdio server)
//! - `integrations/polystrata_bridge.py` (`bridge` JSONL server)
//! - `integrations/gamma_model_resources.py` (`resources` downloader & packer)
//! - `tools/strata_tokenizer.py` (`tokenizer` extractor & checker)
//! - `tools/dflash2_pack.py` (`dflash2-pack` packer)
//! - `serve/server.py` (`serve` / `server` OpenAI/Anthropic/Responses HTTP+SSE server)
//! - `app/host/server/index.mjs` + `@deepseek-ai/dsh` (`host` App Host + native Rust Agent Harness)
//! - `packaging/linux/{build.py,distro_packages.py,media_tools.py,publish.py}` (`package` builder)
//! - `packaging/linux/polystrata-preview` (`preview` / `/usr/bin/polystrata-preview`)
//! - `integrations/polystrata-dock.py` (`dock-pin` GNOME dock integration)

mod engine_builder;
#[cfg_attr(not(unix), allow(dead_code))]
mod linux_desktop;
mod packager;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{bail, Context, Result};
use strata_core::dflash2_pack::pack_dflash2;
use strata_core::paths::{package_root, resource_home, xdg_data_home, FileLock};
use strata_core::tokenizer::Tokenizer;

const HELP_TEXT: &str = "\
PolyStrata — local AI models
Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

  polystrata                     Open the graphical desktop
  polystrata gui [options]       Open the restored upstream desktop
  polystrata terminal            Open the terminal interface
  polystrata setup [options]     Set up a model (asks before downloads)
  polystrata check               Check hardware without installing models
  polystrata catalog             List available models
  polystrata chat [options]      Chat or list installed models (--list-models)
  polystrata benchmark [options] Benchmark an installed model
  polystrata server [options]    Run the local API and web monitor
  polystrata engine [info|build] Inspect or build a generic/native engine (HIP/CUDA/Metal/CPU)
  polystrata <command>           Other Control / CLI commands
  polystrata --version           Print the package version

State: $XDG_DATA_HOME/polystrata/app (default ~/.local/share/polystrata/app).
Models and settings from Strata are preserved separately.
Server default: http://127.0.0.1:8080. No server starts on installation.";

fn build_tool_path(current: &str, package: &Path) -> String {
    let mut preferred: Vec<String> = Vec::new();
    let local_bin = strata_core::paths::home_dir().join(".local/bin");
    if local_bin.is_dir() {
        preferred.push(local_bin.to_string_lossy().into_owned());
    }
    let bundled_bin = package.join("tools/bin");
    if bundled_bin.is_dir() {
        preferred.push(bundled_bin.to_string_lossy().into_owned());
    }
    let sep = if cfg!(windows) { ';' } else { ':' };
    for part in current.split(sep) {
        if !part.is_empty() && !preferred.iter().any(|p| p == part) {
            preferred.push(part.to_string());
        }
    }
    preferred.join(&sep.to_string())
}

fn read_package_version(package: &Path) -> String {
    fs::read_to_string(package.join("PACKAGE_VERSION"))
        .map(|s| s.trim().to_string())
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string())
}

fn launch_desktop_gui(package: &Path, gui_args: &[String]) -> Result<i32> {
    let data = xdg_data_home();
    let shared = data.join("strata");
    let res_home = resource_home(package)?;
    let defaults = [
        ("POLYSTRATA_LOCAL_PACKAGE", "1".to_string()),
        ("POLYSTRATA_CATALOG", "1".to_string()),
        (
            "POLYSTRATA_QWEN4_DFLASH2_DIR",
            res_home.to_string_lossy().into_owned(),
        ),
        (
            "POLYSTRATA_MEMORY_GUARD_LIBRARY",
            package
                .join("integrations/libpolystrata-memory-guard.so")
                .to_string_lossy()
                .into_owned(),
        ),
        (
            "POLYSTRATA_ROOT",
            package.join("terminal").to_string_lossy().into_owned(),
        ),
        (
            "POLYSTRATA_GPU_RUNTIME_DIR",
            res_home
                .join("rocm/lib")
                .to_string_lossy()
                .into_owned(),
        ),
        ("STRATA_NO_HANDOVER", "1".to_string()),
        (
            "STRATA_HOME",
            strata_core::paths::home_dir()
                .join(".strata")
                .to_string_lossy()
                .into_owned(),
        ),
        (
            "STRATA_COMPONENTS_DIR",
            shared.join("components").to_string_lossy().into_owned(),
        ),
        (
            "STRATA_INSTALL_DIR",
            shared.join("install").to_string_lossy().into_owned(),
        ),
        (
            "STRATA_SETTINGS_FILE",
            shared
                .join("app-settings.json")
                .to_string_lossy()
                .into_owned(),
        ),
        (
            "STRATA_CONTROL_DIR",
            package.join("control").to_string_lossy().into_owned(),
        ),
        (
            "STRATA_HARNESS_DIR",
            package.join("harness").to_string_lossy().into_owned(),
        ),
        (
            "STRATA_APP_SESSION_FILE",
            data.join("polystrata/app-session.json")
                .to_string_lossy()
                .into_owned(),
        ),
        (
            "STRATA_DESKTOP_DATA_DIR",
            data.join("ai.polystrata.desktop")
                .to_string_lossy()
                .into_owned(),
        ),
        (
            "STRATA_RUNTIME_DIR",
            data.join("polystrata/runtime")
                .to_string_lossy()
                .into_owned(),
        ),
    ];
    for (k, v) in defaults {
        if env::var_os(k).is_none() {
            env::set_var(k, v);
        }
    }

    let binary = if cfg!(windows) {
        package.join("polystrata-desktop.exe")
    } else {
        package.join("polystrata-desktop")
    };
    if !binary.exists() {
        bail!("Desktop binary not found at {}", binary.display());
    }

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let err = Command::new(&binary).args(gui_args).exec();
        bail!("Failed to exec {}: {err}", binary.display());
    }
    #[cfg(not(unix))]
    {
        let status = Command::new(&binary).args(gui_args).status()?;
        Ok(status.code().unwrap_or(1))
    }
}

fn prepare_user_account_tree(package: &Path, version: &str) -> Result<PathBuf> {
    let base = xdg_data_home().join("polystrata");
    let app = base.join("app");
    let _lock = FileLock::acquire_exclusive(&base.join(".prepare.lock"))?;
    let marker = app.join("PACKAGE_VERSION");
    let current = fs::read_to_string(&marker)
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    if current != version {
        println!("Preparing PolyStrata for your account…");
        let _ = resource_home(package);
        fs::create_dir_all(&app)?;
        let status = Command::new("cp")
            .args([
                "-r",
                "--reflink=auto",
                "--no-preserve=ownership",
                &format!("{}/.", package.display()),
                &app.to_string_lossy(),
            ])
            .status();
        if let Ok(st) = status {
            if !st.success() {
                let _ = fs::remove_file(&marker);
                bail!("Failed to sync user app directory");
            }
        }
        fs::write(&marker, format!("{version}\n"))?;
    }
    Ok(app.join("terminal"))
}

fn run_tokenizer_cli(args: &[String]) -> Result<i32> {
    let mut gguf: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut check = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--gguf" => {
                i += 1;
                gguf = Some(PathBuf::from(
                    args.get(i).context("--gguf requires a path")?,
                ));
            }
            "--out" => {
                i += 1;
                out = Some(PathBuf::from(args.get(i).context("--out requires a dir")?));
            }
            "--check" => check = true,
            other => bail!("Unrecognized tokenizer argument: {other}"),
        }
        i += 1;
    }
    let gguf_path = gguf.context("--gguf is required")?;
    let out_dir = out.context("--out is required")?;
    let cfg = Tokenizer::extract_from_gguf(&gguf_path, &out_dir)?;
    println!(
        "tokenizer/: vocab {}, merges {}, pre {}",
        cfg["vocab_size"], cfg["n_merges"], cfg["pre"]
    );
    if check {
        let tk = Tokenizer::from_gguf(&gguf_path)?;
        for s in [
            "",
            "Hello, world!",
            "  leading and trailing  ",
            "def f(x):\n\treturn x  # comment\n",
            "你好，世界",
            "😀🚀🇺🇸",
        ] {
            let ids = tk.encode(s, false, &[]);
            if tk.decode(&ids) != s {
                bail!("Tokenizer round-trip failed on {s:?}");
            }
        }
    }
    Ok(0)
}

fn run_dflash2_pack_cli(args: &[String]) -> Result<i32> {
    let mut pos = Vec::new();
    let mut q4 = false;
    let mut q4_sel = false;
    for a in args {
        match a.as_str() {
            "--q4_0" => q4 = true,
            "--q4_0-selector" => q4_sel = true,
            other => pos.push(other),
        }
    }
    if pos.len() != 3 {
        bail!("Usage: polystrata-rs dflash2-pack <model.safetensors> <config.json> <out.pack> [--q4_0] [--q4_0-selector]");
    }
    pack_dflash2(
        Path::new(pos[0]),
        Path::new(pos[1]),
        Path::new(pos[2]),
        q4,
        q4_sel,
        None,
    )?;
    Ok(0)
}

fn dispatch() -> Result<i32> {
    let raw_args: Vec<String> = env::args().collect();
    let exe_name = raw_args
        .first()
        .and_then(|s| Path::new(s).file_stem())
        .map(|s| s.to_string_lossy().to_lowercase())
        .unwrap_or_else(|| "polystrata-rs".to_string());

    // Multicall entrypoint when invoked via `/usr/bin/polystrata-preview` symlink.
    if exe_name == "polystrata-preview" {
        return linux_desktop::run_preview_cli(&raw_args[1..]);
    }

    // Carrier compatibility when invoked as `<res>/node/node` by prebuilt `desktop.zst`.
    if exe_name == "node" {
        let rest = &raw_args[1..];
        if rest.first().map(|s| s.as_str()) == Some("--version") || rest.first().map(|s| s.as_str()) == Some("-v") {
            println!("v24.12.0 (polystrata-rs)");
            return Ok(0);
        }
        if !matches!(
            rest.first().map(|s| s.as_str()),
            Some(
                "serve"
                    | "server"
                    | "mcp"
                    | "bridge"
                    | "resources"
                    | "tokenizer"
                    | "dflash2-pack"
                    | "-B"
                    | "-m"
            )
        ) {
            let host_args: Vec<String> = match rest.first() {
                Some(first) if first.ends_with("index.mjs") => rest[1..].to_vec(),
                _ => rest.to_vec(),
            };
            return strata_host_rs::run_host_cli(
                &host_args,
                Box::new(strata_agent_rs::create_default_backend),
            );
        }
    }

    // Strip leading Python-compat flags (-B, -u, -E, -s) or legacy script/module invocations (`-m serve.server`, `.../strata.py`, `.../server.py`, etc.).
    let mut slice = &raw_args[1..];
    let mut was_strata_py = false;
    let mut mapped_subcommand: Option<&'static str> = None;
    while let Some(first) = slice.first() {
        if matches!(first.as_str(), "-B" | "-u" | "-E" | "-s") {
            slice = &slice[1..];
        } else if first == "-m" && slice.len() >= 2 {
            let module = slice[1].as_str();
            slice = &slice[2..];
            was_strata_py = true;
            mapped_subcommand = match module {
                "serve.server" | "serve" => Some("serve"),
                "tools.strata_mcp" | "strata_mcp" => Some("mcp"),
                "tools.strata_tokenizer" | "strata_tokenizer" => Some("tokenizer"),
                "tools.dflash2_pack" | "dflash2_pack" => Some("dflash2-pack"),
                _ => None,
            };
            break;
        } else if first == "strata.py"
            || first.ends_with("/strata.py")
            || first.ends_with("\\strata.py")
        {
            was_strata_py = true;
            slice = &slice[1..];
            break;
        } else if first == "server.py"
            || first.ends_with("/server.py")
            || first.ends_with("\\server.py")
        {
            was_strata_py = true;
            mapped_subcommand = Some("serve");
            slice = &slice[1..];
            break;
        } else if first.ends_with("/strata_mcp.py") || first.ends_with("\\strata_mcp.py") {
            was_strata_py = true;
            mapped_subcommand = Some("mcp");
            slice = &slice[1..];
            break;
        } else if first.ends_with("/polystrata_bridge.py")
            || first.ends_with("\\polystrata_bridge.py")
        {
            was_strata_py = true;
            mapped_subcommand = Some("bridge");
            slice = &slice[1..];
            break;
        } else if first.ends_with("/gamma_model_resources.py")
            || first.ends_with("\\gamma_model_resources.py")
        {
            was_strata_py = true;
            mapped_subcommand = Some("resources");
            slice = &slice[1..];
            break;
        } else if first.ends_with("/strata_tokenizer.py")
            || first.ends_with("\\strata_tokenizer.py")
        {
            was_strata_py = true;
            mapped_subcommand = Some("tokenizer");
            slice = &slice[1..];
            break;
        } else if first.ends_with("/dflash2_pack.py") || first.ends_with("\\dflash2_pack.py") {
            was_strata_py = true;
            mapped_subcommand = Some("dflash2-pack");
            slice = &slice[1..];
            break;
        } else if first.ends_with("/polystrata-dock.py") || first.ends_with("\\polystrata-dock.py")
        {
            was_strata_py = true;
            mapped_subcommand = Some("dock-pin");
            slice = &slice[1..];
            break;
        } else {
            break;
        }
    }

    let synthesized: Vec<String>;
    if let Some(sub) = mapped_subcommand {
        let mut v = Vec::with_capacity(slice.len() + 1);
        v.push(sub.to_string());
        v.extend_from_slice(slice);
        synthesized = v;
        slice = &synthesized;
    }

    // Compatibility shim for `control-runtime.mjs` `BOOT.pictures` (`-c "import ... pictures.main..." fetch ...`)
    if slice.len() >= 2 && slice[0] == "-c" && slice[1].contains("pictures.main") {
        let forwarded: Vec<String> = slice[2..].to_vec();
        return strata_control_rs::run_cli(&forwarded);
    }

    let package = package_root();
    let current_path = env::var("PATH").unwrap_or_default();
    env::set_var("PATH", build_tool_path(&current_path, &package));
    if env::var_os("POLYSTRATA_PACKAGE_ROOT").is_none() && package.exists() {
        env::set_var("POLYSTRATA_PACKAGE_ROOT", &package);
    }
    if env::var_os("POLYSTRATA_GPU_RUNTIME_DIR").is_none() {
        let gpu_rt = xdg_data_home().join("polystrata/model-resources/rocm/lib");
        env::set_var("POLYSTRATA_GPU_RUNTIME_DIR", gpu_rt);
    }

    let is_launcher_persona = exe_name == "polystrata" && !was_strata_py;

    if slice.is_empty() {
        if is_launcher_persona {
            return launch_desktop_gui(&package, &[]);
        }
        println!("{HELP_TEXT}");
        return Ok(0);
    }

    match slice[0].as_str() {
        "--version" | "-V" if is_launcher_persona || slice.len() == 1 => {
            let ver = read_package_version(&package);
            if is_launcher_persona {
                println!("PolyStrata {ver}");
                println!("Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya");
            } else {
                let cwd = env::current_dir().unwrap_or_else(|_| package.clone());
                println!(
                    "PolyStrata Control {ver} (polystrata-rs, python 3.12 compat, {})",
                    cwd.display()
                );
            }
            Ok(0)
        }
        "--help" | "-h" if is_launcher_persona && slice.len() == 1 => {
            println!("{HELP_TEXT}");
            Ok(0)
        }
        "gui" => launch_desktop_gui(&package, &slice[1..]),
        "host" => strata_host_rs::run_host_cli(
            &slice[1..],
            Box::new(strata_agent_rs::create_default_backend),
        ),
        "package" => packager::run_package_cli(&slice[1..]),
        "preview" => linux_desktop::run_preview_cli(&slice[1..]),
        "dock-pin" => linux_desktop::run_dock_pin_cli(&slice[1..]),
        "prepare" if is_launcher_persona => {
            let ver = read_package_version(&package);
            let term = prepare_user_account_tree(&package, &ver)?;
            println!("{}", term.display());
            Ok(0)
        }
        "serve" | "server" => strata_serve_rs::run_server_cli(&slice[1..]),
        "mcp" => {
            let mut root = None;
            let mut src = None;
            let mut i = 1;
            while i < slice.len() {
                match slice[i].as_str() {
                    "--root" if i + 1 < slice.len() => {
                        i += 1;
                        root = Some(PathBuf::from(&slice[i]));
                    }
                    "--src" if i + 1 < slice.len() => {
                        i += 1;
                        src = Some(PathBuf::from(&slice[i]));
                    }
                    _ => {}
                }
                i += 1;
            }
            strata_control_rs::run_mcp_stdio(root, src)?;
            Ok(0)
        }
        "bridge" => {
            if slice.len() < 3 {
                bail!("Usage: polystrata-rs bridge <root> <install_dir>");
            }
            strata_control_rs::run_bridge_stdio(Path::new(&slice[1]), Path::new(&slice[2]))?;
            Ok(0)
        }
        "resources" => {
            if slice.len() < 4 {
                bail!("Usage: polystrata-rs resources <package_root> <resource_root> <kinds...>");
            }
            let kinds: Vec<String> = slice[3..].to_vec();
            strata_control_rs::run_resources_cli(
                Path::new(&slice[1]),
                Path::new(&slice[2]),
                &kinds,
            )?;
            Ok(0)
        }
        "tokenizer" => run_tokenizer_cli(&slice[1..]),
        "dflash2-pack" => run_dflash2_pack_cli(&slice[1..]),
        "engine" => engine_builder::run_engine_cli(&slice[1..]),
        "check" => {
            let hw = strata_core::hardware::probe_hardware();
            println!("{}", serde_json::to_string_pretty(&hw)?);
            Ok(0)
        }
        "catalog" => {
            let hw = strata_core::hardware::probe_hardware();
            let root = package.join("terminal");
            let install = strata_core::paths::install_dir();
            let cat = strata_control_rs::catalog::build_strata_models_response(
                &root,
                &install,
                &hw,
                true,
                Some(&package),
            );
            println!("{}", serde_json::to_string_pretty(&cat)?);
            Ok(0)
        }
        "terminal" => {
            let mut forwarded = vec!["launch".to_string()];
            forwarded.extend_from_slice(&slice[1..]);
            strata_control_rs::run_cli(&forwarded)
        }
        _ => {
            let forwarded: Vec<String> = slice.to_vec();
            strata_control_rs::run_cli(&forwarded)
        }
    }
}

fn main() {
    match dispatch() {
        Ok(code) => std::process::exit(code),
        Err(err) => {
            eprintln!("{err:#}");
            std::process::exit(1);
        }
    }
}
