use std::collections::HashMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

use serde_json::{json, Value};
use strata_core::tokenizer::bytes_to_unicode_tables;

fn write_test_tokenizer(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    let (b2u, _) = bytes_to_unicode_tables();
    let mut vocab = HashMap::new();
    let mut token_types = Vec::new();
    for b in 0..256 {
        vocab.insert(b2u[b].to_string(), b as i32);
        token_types.push(1i32);
    }
    let specials = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"];
    for (idx, sp) in specials.iter().enumerate() {
        vocab.insert((*sp).to_string(), (256 + idx) as i32);
        token_types.push(3i32);
    }
    fs::write(dir.join("vocab.json"), serde_json::to_vec(&vocab).unwrap()).unwrap();
    fs::write(dir.join("merges.txt"), "").unwrap();
    fs::write(
        dir.join("token_type.json"),
        serde_json::to_vec(&token_types).unwrap(),
    )
    .unwrap();
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&json!({
            "eos_id": 257,
            "bos_id": 256,
            "add_bos": false,
            "pre": "qwen2"
        }))
        .unwrap(),
    )
    .unwrap();
}

#[test]
fn test_polystrata_python_shims_and_runtime_start_sigterm_drain_e2e() {
    let bin = env!("CARGO_BIN_EXE_polystrata-rs");

    // 1. Verify legacy Python CLI shims (`-B -m serve.server --help`, `.../server.py --help`)
    let out_mod = Command::new(bin)
        .args(["-B", "-m", "serve.server", "--help"])
        .output()
        .unwrap();
    assert!(out_mod.status.success());
    assert!(String::from_utf8_lossy(&out_mod.stdout).contains("--shutdown-timeout"));

    let out_script = Command::new(bin)
        .args(["/usr/lib/polystrata/terminal/serve/server.py", "--help"])
        .output()
        .unwrap();
    assert!(out_script.status.success());
    assert!(String::from_utf8_lossy(&out_script.stdout).contains("--shutdown-timeout"));

    // 2. End-to-end `runtime_start` -> `polystrata-rs serve` -> `maya-nemochonk` -> `/v1/chat/completions` -> `runtime_stop` (SIGTERM graceful drain + QUIT)
    let tmp = tempfile::tempdir().unwrap();
    let install_dir = tmp.path().join("install");
    let runtime_dir = tmp.path().join("runtime");
    let tok_dir = tmp.path().join("tok");
    fs::create_dir_all(&install_dir).unwrap();
    fs::create_dir_all(&runtime_dir).unwrap();
    write_test_tokenizer(&tok_dir);

    let args_record = tmp.path().join("maya_args.txt");
    let quit_marker = tmp.path().join("maya_quit_received");
    let maya_dir = tmp.path().join("maya-l");
    fs::create_dir_all(&maya_dir).unwrap();
    let mock_maya = maya_dir.join("maya-nemochonk");
    fs::write(
        &mock_maya,
        format!(
            r#"#!/bin/sh
printf "%s\n" "$@" > "{0}"
for arg in "$@"; do
  case "$arg" in
    --vram-reserve-mib|--attention*|--shutdown-timeout)
      echo "FATAL: unsupported maya-nemochonk flag leaked: $arg" >&2
      exit 2
      ;;
  esac
done
echo "INFO version=1.2.48 backend=hip"
echo "READY 65536"
while IFS= read -r line; do
  case "$line" in
    GEN*)
      echo "T 79"
      echo "T 75"
      echo "DONE 2 8 1.0 2.0 stop"
      ;;
    STOP*)
      ;;
    QUIT*)
      touch "{1}"
      exit 0
      ;;
  esac
done
"#,
            args_record.display(),
            quit_marker.display()
        ),
    )
    .unwrap();
    fs::set_permissions(&mock_maya, fs::Permissions::from_mode(0o755)).unwrap();

    let model_file = tmp
        .path()
        .join("NemoChonk-Nano-95B-A7B-Abliterated-APEX-Quality.gguf");
    fs::write(&model_file, b"GGUF").unwrap();

    // Pick a free port below Linux's ip_local_port_range (32768..60999) so ephemeral client sockets cannot collide
    let port = (21000..31000)
        .find(|&p| std::net::TcpListener::bind(("127.0.0.1", p)).is_ok())
        .unwrap();

    let cfg_path = install_dir.join("strata-nemochonk-e2e.json");
    fs::write(
        &cfg_path,
        serde_json::to_vec_pretty(&json!({
            "exe": mock_maya.to_string_lossy(),
            "tokenizer": tok_dir.to_string_lossy(),
            "model_name": "nemochonk-maya-e2e",
            "family": "qwen3",
            "arch": "nemochonk",
            "nemo_k": true,
            "nemo_builtin_mtp": true,
            "backend": "hip",
            "host": "127.0.0.1",
            "port": port,
            "api_key": "e2e-key",
            "args": [
                "--model", model_file.to_string_lossy(),
                "--max-context", "65536",
                "--kv", "q8_0",
                "--vram-reserve-mib", "1024"
            ]
        }))
        .unwrap(),
    )
    .unwrap();

    std::env::set_var("XDG_DATA_HOME", tmp.path());
    std::env::set_var("POLYSTRATA_BIN_EXE", bin);
    std::env::set_var("STRATA_INSTALL_DIR", &install_dir);
    std::env::set_var("STRATA_RUNTIME_DIR", &runtime_dir);

    let profile = "e2e-nemo";
    strata_control_rs::create_profile(profile, &cfg_path).unwrap();
    strata_control_rs::runtime::set_profile_overrides(
        profile,
        &[
            "host=127.0.0.1".to_string(),
            format!("port={port}"),
            "parallel=2".to_string(),
            "batch_groups=auto".to_string(),
            "max_queue=4".to_string(),
            "queue_timeout=5.0".to_string(),
            "batch_telemetry=true".to_string(),
        ],
    )
    .unwrap();

    let started = strata_control_rs::runtime_start(profile, 15.0, 15.0, None)
        .expect("runtime_start must launch polystrata-rs serve cleanly with --shutdown-timeout 15");
    assert_eq!(started["ok"], json!(true));
    assert_eq!(started["state"], json!("ready"));

    // Verify `/v1/chat/completions` succeeds against the spawned server subprocess!
    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async {
        let client = reqwest::Client::new();
        let resp: Value = client
            .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
            .bearer_auth("e2e-key")
            .json(&json!({
                "messages": [{"role": "user", "content": "Ping"}]
            }))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(resp["choices"][0]["message"]["content"], "OK");
    });

    // Verify translated Maya-L args were passed to `maya-nemochonk`
    let recorded_args = fs::read_to_string(&args_record).unwrap();
    assert!(recorded_args.contains("--serve"));
    assert!(recorded_args.contains("--drafting"));
    assert!(recorded_args.contains("--reserve-gb"));
    assert!(!recorded_args.contains("--vram-reserve-mib"));

    // Now stop via `runtime_stop` (sends SIGTERM -> graceful drain -> `QUIT\n` to maya-nemochonk)
    let stopped = strata_control_rs::runtime_stop(profile, 15.0).unwrap();
    assert_eq!(stopped["ok"], json!(true));
    assert_eq!(stopped["drained"], json!(true));

    // Confirm `maya-nemochonk` received `QUIT` on stdin during SIGTERM teardown!
    for _ in 0..20 {
        if quit_marker.exists() {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(
        quit_marker.exists(),
        "SIGTERM shutdown must send QUIT to maya-nemochonk so .ncslots conversations are saved"
    );
}
