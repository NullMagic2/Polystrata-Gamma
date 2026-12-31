use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use flate2::write::GzEncoder;
use flate2::Compression;
use parking_lot::Mutex;
use serde_json::{json, Value};
use sha1::{Digest, Sha1};
use strata_core::gguf::read_gguf_header;
use strata_core::hardware::{CpuInfo, GpuDevice, HardwareReport};
use strata_core::tokenizer::{bytes_to_unicode_tables, Tokenizer};
use tempfile::TempDir;

use crate::bridge::PolyBridge;
use crate::catalog::{
    build_strata_models_response, drafter_mib, drafting_plan, nemochonk_catalog,
    recommend_for_hardware, DraftingPlanRequest, DRAFTER_MIB,
};
use crate::cli::{execute_cli_to_writer, EXIT_OK, EXIT_REFUSED};
use crate::doctor::{inspect, installed_models};
use crate::mcp::{tool_definitions, McpServer, MODEL_ID_PATTERN};
use crate::prepare::{handles_custom_install, prepare_nemochonk, prepare_poly_gguf};
use crate::resources::{
    ensure_resource_with_progress, gpu_environment, nemo_mtp_header, run_resources_cli, sha256_file,
};

/// Serialize tests that temporarily mutate process-wide environment variables.
static ENV_LOCK: Mutex<()> = Mutex::new(());

struct ScopedEnv {
    saved: Vec<(String, Option<String>)>,
}

impl ScopedEnv {
    fn set(vars: &[(&str, Option<&str>)]) -> Self {
        let mut saved = Vec::with_capacity(vars.len());
        for &(k, v) in vars {
            saved.push((k.to_string(), env::var(k).ok()));
            match v {
                Some(val) => env::set_var(k, val),
                None => env::remove_var(k),
            }
        }
        Self { saved }
    }
}

impl Drop for ScopedEnv {
    fn drop(&mut self) {
        for (k, prev) in self.saved.drain(..).rev() {
            match prev {
                Some(v) => env::set_var(k, v),
                None => env::remove_var(k),
            }
        }
    }
}

fn make_executable_file(path: &Path, script_body: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, script_body).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(path).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(path, perms).unwrap();
    }
}

fn write_dummy_tokenizer_dir(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("vocab.json"), r#"{"a":0,"b":1,"ab":2}"#).unwrap();
    fs::write(dir.join("merges.txt"), "a b\n").unwrap();
    fs::write(dir.join("token_type.json"), "[1,1,1]").unwrap();
    fs::write(dir.join("tokenizer.json"), r#"{"model":"gpt2"}"#).unwrap();
}

enum SyntheticKv<'a> {
    Str(&'a str, &'a str),
    U32(&'a str, u32),
    StrArr(&'a str, Vec<String>),
    I32Arr(&'a str, Vec<i32>),
}

struct SyntheticTensor<'a> {
    name: &'a str,
    dims: &'a [u64],
    ggml_type: u32,
    offset: u64,
}

fn build_synthetic_gguf(
    kvs: &[SyntheticKv<'_>],
    tensors: &[SyntheticTensor<'_>],
    pad_to_size: Option<usize>,
) -> Vec<u8> {
    fn push_str(out: &mut Vec<u8>, s: &str) {
        let b = s.as_bytes();
        out.extend_from_slice(&(b.len() as u64).to_le_bytes());
        out.extend_from_slice(b);
    }

    let mut data = Vec::new();
    data.extend_from_slice(b"GGUF");
    data.extend_from_slice(&3u32.to_le_bytes());
    data.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    data.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

    for kv in kvs {
        match kv {
            SyntheticKv::Str(k, v) => {
                push_str(&mut data, k);
                data.extend_from_slice(&8u32.to_le_bytes());
                push_str(&mut data, v);
            }
            SyntheticKv::U32(k, v) => {
                push_str(&mut data, k);
                data.extend_from_slice(&4u32.to_le_bytes());
                data.extend_from_slice(&v.to_le_bytes());
            }
            SyntheticKv::StrArr(k, arr) => {
                push_str(&mut data, k);
                data.extend_from_slice(&9u32.to_le_bytes());
                data.extend_from_slice(&8u32.to_le_bytes());
                data.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for s in arr {
                    push_str(&mut data, s);
                }
            }
            SyntheticKv::I32Arr(k, arr) => {
                push_str(&mut data, k);
                data.extend_from_slice(&9u32.to_le_bytes());
                data.extend_from_slice(&5u32.to_le_bytes());
                data.extend_from_slice(&(arr.len() as u64).to_le_bytes());
                for &v in arr {
                    data.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
    }

    for t in tensors {
        push_str(&mut data, t.name);
        data.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for &d in t.dims {
            data.extend_from_slice(&d.to_le_bytes());
        }
        data.extend_from_slice(&t.ggml_type.to_le_bytes());
        data.extend_from_slice(&t.offset.to_le_bytes());
    }

    let align_pad = (32 - (data.len() % 32)) % 32;
    data.resize(data.len() + align_pad + 64, 0);
    if let Some(sz) = pad_to_size {
        if data.len() < sz {
            data.resize(sz, 0);
        }
    }
    data
}

fn build_byte_level_vocab() -> (Vec<String>, Vec<String>, Vec<i32>) {
    let (b2u, _) = bytes_to_unicode_tables();
    let mut tokens: Vec<String> = (0..256).map(|b| b2u[b].to_string()).collect();
    let mut types = vec![1i32; 256];
    tokens.push("He".to_string());
    types.push(1);
    tokens.push("<|im_start|>".to_string());
    types.push(3);
    tokens.push("<|im_end|>".to_string());
    types.push(3);
    let merges = vec!["H e".to_string()];
    (tokens, merges, types)
}

fn mock_amd_gfx1100_hardware() -> HardwareReport {
    HardwareReport {
        ram_gb: 64.0,
        avail_ram_mib: 56_000,
        cpu: CpuInfo {
            name: "AMD Ryzen 9".to_string(),
            cores: 16,
            threads: 32,
        },
        gpus: vec![GpuDevice {
            index: 0,
            name: "AMD Radeon RX 7900 XTX".to_string(),
            vendor: "amd".to_string(),
            arch: "gfx1100".to_string(),
            vram_gb: 24.0,
            usable: true,
            uma: None,
            integrated: Some(false),
            drives_display: None,
            reservation_driver: Some("amdgpu".to_string()),
            speed: None,
        }],
        engine_vendor: "amd".to_string(),
        backend: "hip".to_string(),
    }
}

fn run_cli_capture(args: &[&str]) -> (i32, String, String) {
    let owned: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
    let mut out = Vec::new();
    let mut err = Vec::new();
    let code = execute_cli_to_writer(&owned, &mut out, &mut err);
    (
        code,
        String::from_utf8(out).unwrap(),
        String::from_utf8(err).unwrap(),
    )
}

// ===========================================================================
// 1. `doctor` unit tests
// ===========================================================================

#[test]
fn test_doctor_split_gguf_shards_and_missing_shard() {
    let tmp = TempDir::new().unwrap();
    let exe = tmp.path().join("engine-poly/strata-poly");
    make_executable_file(&exe, "#!/bin/sh\nexit 0\n");
    fs::write(
        exe.parent().unwrap().join("BUILD.json"),
        r#"{"version":"0.1.74","backend":"hip"}"#,
    )
    .unwrap();

    let tok_dir = tmp.path().join("packs/test/tokenizer");
    write_dummy_tokenizer_dir(&tok_dir);

    let models_dir = tmp.path().join("models");
    fs::create_dir_all(&models_dir).unwrap();
    let s1 = models_dir.join("Muse-00001-of-00003.gguf");
    let s2 = models_dir.join("Muse-00002-of-00003.gguf");
    let s3 = models_dir.join("Muse-00003-of-00003.gguf");
    fs::write(&s1, b"GGUF-shard1").unwrap();
    fs::write(&s2, b"GGUF-shard2").unwrap();
    fs::write(&s3, b"GGUF-shard3").unwrap();

    let cfg_path = tmp.path().join("strata-muse-test.json");
    let cfg = json!({
        "exe": exe.to_string_lossy(),
        "tokenizer": tok_dir.to_string_lossy(),
        "backend": "hip",
        "model_name": "muse-test",
        "args": [
            "--model", s1.to_string_lossy(),
            "--max-context", "32768",
            "--mtp", "2"
        ]
    });
    fs::write(&cfg_path, serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();

    // All 3 shards present + `--mtp 2` integer skipped -> ok == true.
    let rep_ok = inspect(Some(&cfg_path), Some("web-1"), false).unwrap();
    assert_eq!(rep_ok["ok"], json!(true));
    let comps = rep_ok["components"].as_array().unwrap();
    assert!(comps.iter().any(|c| c["name"] == "model" && c["status"] == "ok"));
    assert!(comps.iter().any(|c| c["name"] == "model/2" && c["status"] == "ok"));
    assert!(comps.iter().any(|c| c["name"] == "model/3" && c["status"] == "ok"));
    assert!(!comps.iter().any(|c| c["name"] == "mtp"));

    // Remove shard 2 -> ok == false, issue COMPONENT_MISSING on model/2.
    fs::remove_file(&s2).unwrap();
    let rep_bad = inspect(Some(&cfg_path), None, false).unwrap();
    assert_eq!(rep_bad["ok"], json!(false));
    assert!(rep_bad["issues"]
        .as_array()
        .unwrap()
        .iter()
        .any(|i| i["code"] == "COMPONENT_MISSING" && i["component"] == "model/2"));
}

#[test]
fn test_doctor_expert_profile_poly_vs_strata_and_missing_vision_mmproj() {
    let tmp = TempDir::new().unwrap();
    let install = tmp.path().join("install");
    fs::create_dir_all(&install).unwrap();

    let poly_exe = tmp.path().join("bin/strata-poly");
    let strata_exe = tmp.path().join("bin/strata");
    make_executable_file(&poly_exe, "#!/bin/sh\nexit 0\n");
    make_executable_file(&strata_exe, "#!/bin/sh\nexit 0\n");

    let tok_dir = tmp.path().join("tok");
    write_dummy_tokenizer_dir(&tok_dir);
    let model_file = tmp.path().join("weights.gguf");
    fs::write(&model_file, b"GGUF-weights").unwrap();
    let missing_profile = tmp.path().join("missing-expert-profile.bin");
    let missing_mmproj = tmp.path().join("missing-mmproj.gguf");

    // 1. `strata-poly` treats `--expert-profile` as optional (`optional_missing`, ok: true).
    let poly_cfg_path = install.join("strata-poly-model.json");
    fs::write(
        &poly_cfg_path,
        serde_json::to_vec_pretty(&json!({
            "exe": poly_exe.to_string_lossy(),
            "tokenizer": tok_dir.to_string_lossy(),
            "backend": "hip",
            "args": [
                "--model", model_file.to_string_lossy(),
                "--expert-profile", missing_profile.to_string_lossy(),
                "--max-context", "65536"
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let poly_rep = inspect(Some(&poly_cfg_path), None, false).unwrap();
    assert_eq!(poly_rep["ok"], json!(true));
    assert!(poly_rep["components"]
        .as_array()
        .unwrap()
        .iter()
        .any(|c| c["name"] == "expert-profile"
            && c["required"] == false
            && c["status"] == "optional_missing"));

    // 2. `strata` requires `--expert-profile` (`missing`, ok: false).
    let strata_cfg_path = tmp.path().join("strata-main-ep.json");
    fs::write(
        &strata_cfg_path,
        serde_json::to_vec_pretty(&json!({
            "exe": strata_exe.to_string_lossy(),
            "tokenizer": tok_dir.to_string_lossy(),
            "backend": "hip",
            "args": [
                "--model", model_file.to_string_lossy(),
                "--expert-profile", missing_profile.to_string_lossy()
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let strata_rep = inspect(Some(&strata_cfg_path), None, false).unwrap();
    assert_eq!(strata_rep["ok"], json!(false));
    assert!(strata_rep["issues"]
        .as_array()
        .unwrap()
        .iter()
        .any(|i| i["code"] == "COMPONENT_MISSING" && i["component"] == "expert-profile"));

    // 3. Missing `vision/mmproj` produces `part: "vision/mmproj"` and `issue_codes: ["COMPONENT_MISSING"]`
    // in `installed_models` so `onlyPicturesMissing` in `native-control.mjs` works.
    let vis_cfg_path = install.join("strata-q2_0.json");
    fs::write(
        &vis_cfg_path,
        serde_json::to_vec_pretty(&json!({
            "exe": strata_exe.to_string_lossy(),
            "tokenizer": tok_dir.to_string_lossy(),
            "backend": "hip",
            "model_name": "qwen3.8-flash-next-q2_0",
            "args": [
                "--model", model_file.to_string_lossy(),
                "--max-context", "131072"
            ],
            "vision": {
                "exe": strata_exe.to_string_lossy(),
                "model": model_file.to_string_lossy(),
                "mmproj": missing_mmproj.to_string_lossy(),
                "gpu": false
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let listed = installed_models(Some(&install)).unwrap();
    assert_eq!(listed["model_count"], json!(2));
    let q2 = listed["models"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == "q2_0")
        .expect("q2_0 in installed_models");
    assert_eq!(q2["component_status"], json!("missing_or_invalid"));
    assert_eq!(q2["issue_codes"], json!(["COMPONENT_MISSING"]));
    assert_eq!(q2["missing"][0]["part"], json!("vision/mmproj"));
    assert_eq!(q2["missing"][0]["file"], json!("missing-mmproj.gguf"));
}

// ===========================================================================
// 2. `resources` unit tests (`file://`, `DF2P` draft packing, `copy`, bad hash, `gpu`)
// ===========================================================================

fn build_synthetic_dflash2_safetensors(dir: &Path) -> (PathBuf, PathBuf) {
    let cfg = json!({
        "hidden_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "intermediate_size": 32,
        "sliding_window": 128,
        "rope_parameters": { "rope_theta": 10000.0 },
        "rms_norm_eps": 1e-6,
        "vocab_size": 64,
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": 1,
            "conv_kernel_size": 4,
            "mask_token_id": 0,
            "selector_rank": 32,
            "selector_top_k": 16,
            "target_layer_ids": [2, 6]
        }
    });
    let cfg_path = dir.join("config.json");
    fs::write(&cfg_path, serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();

    // Build SafeTensors binary with BF16 matrices/vectors matching `pack_dflash2`.
    let mat_specs: &[(&str, [usize; 2])] = &[
        ("fc.weight", [32, 64]),
        ("layers.0.self_attn.q_proj.weight", [32, 32]),
        ("layers.0.self_attn.k_proj.weight", [32, 32]),
        ("layers.0.self_attn.v_proj.weight", [32, 32]),
        ("layers.0.self_attn.o_proj.weight", [32, 32]),
        ("layers.0.mlp.gate_proj.weight", [32, 32]),
        ("layers.0.mlp.up_proj.weight", [32, 32]),
        ("layers.0.mlp.down_proj.weight", [32, 32]),
        ("layers.0.attention_conv.kernel_projection.weight", [4, 32]),
        ("layers.0.mlp_conv.kernel_projection.weight", [4, 32]),
        ("candidate_selector.hidden_projection.weight", [32, 32]),
        ("candidate_selector.predecessor_codebook", [64, 32]),
        ("candidate_selector.successor_codebook", [64, 32]),
    ];
    let vec_specs: &[(&str, usize)] = &[
        ("hidden_norm.weight", 32),
        ("norm.weight", 32),
        ("layers.0.input_layernorm.weight", 32),
        ("layers.0.post_attention_layernorm.weight", 32),
        ("layers.0.self_attn.q_norm.weight", 32),
        ("layers.0.self_attn.k_norm.weight", 32),
        ("layers.0.attention_conv.base_kernel", 4),
        ("layers.0.mlp_conv.base_kernel", 4),
    ];

    let mut header_map = serde_json::Map::new();
    let mut payload = Vec::new();
    // 0x3F80 is BF16 for 1.0f32.
    let bf16_one = 0x3F80u16.to_le_bytes();

    for &(name, shape) in mat_specs {
        let start = payload.len();
        let elems = shape[0] * shape[1];
        for i in 0..elems {
            let val = if i % 2 == 0 {
                bf16_one
            } else {
                0x3F00u16.to_le_bytes()
            };
            payload.extend_from_slice(&val);
        }
        let end = payload.len();
        header_map.insert(
            name.to_string(),
            json!({
                "dtype": "BF16",
                "shape": [shape[0], shape[1]],
                "data_offsets": [start, end]
            }),
        );
    }

    for &(name, len) in vec_specs {
        let start = payload.len();
        for _ in 0..len {
            payload.extend_from_slice(&bf16_one);
        }
        let end = payload.len();
        header_map.insert(
            name.to_string(),
            json!({
                "dtype": "BF16",
                "shape": [len],
                "data_offsets": [start, end]
            }),
        );
    }

    let hdr_bytes = serde_json::to_vec(&Value::Object(header_map)).unwrap();
    let mut st_bytes = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
    st_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    st_bytes.extend_from_slice(&hdr_bytes);
    st_bytes.extend_from_slice(&payload);

    let st_path = dir.join("model.safetensors");
    fs::write(&st_path, st_bytes).unwrap();
    (st_path, cfg_path)
}

#[test]
fn test_resources_file_urls_df2p_packing_copy_bad_hash_and_gpu() {
    let _guard = ENV_LOCK.lock();
    let _env = ScopedEnv::set(&[("STRATA_OFFLINE", None)]);

    let tmp = TempDir::new().unwrap();
    let src_dir = tmp.path().join("sources");
    let pkg_dir = tmp.path().join("pkg");
    let res_root = tmp.path().join("res-cache");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(pkg_dir.join("integrations")).unwrap();

    // 1. Prepare DFlash2 safetensors + config.json
    let (st_path, cfg_path) = build_synthetic_dflash2_safetensors(&src_dir);
    let st_bytes = st_path.metadata().unwrap().len();
    let st_sha = sha256_file(&st_path).unwrap();
    let cfg_bytes_raw = fs::read(&cfg_path).unwrap();
    let mut git_h = Sha1::new();
    git_h.update(format!("blob {}\0", cfg_bytes_raw.len()).as_bytes());
    git_h.update(&cfg_bytes_raw);
    let cfg_git_sha1 = hex::encode(git_h.finalize());

    // 2. Prepare Vision copy source + bad-hash source + ROCm tar.gz source
    let vis_src = src_dir.join("mmproj-vision.gguf");
    let vis_content = b"GGUF-synthetic-vision-projector-payload";
    fs::write(&vis_src, vis_content).unwrap();
    let vis_sha = sha256_file(&vis_src).unwrap();

    let bad_src = src_dir.join("corrupted.bin");
    fs::write(&bad_src, b"corrupted-contents!!").unwrap();

    let rocm_tgz = src_dir.join("rocm-runtime.tar.gz");
    {
        let f = fs::File::create(&rocm_tgz).unwrap();
        let gz = GzEncoder::new(f, Compression::fast());
        let mut tar_builder = tar::Builder::new(gz);
        let hip_payload = b"ELF-mock-libamdhip64";
        let mut header = tar::Header::new_gnu();
        header.set_size(hip_payload.len() as u64);
        header.set_mode(0o755);
        header.set_cksum();
        tar_builder
            .append_data(&mut header, "rocm/lib/libamdhip64.so.7", &hip_payload[..])
            .unwrap();
        tar_builder.into_inner().unwrap().finish().unwrap();
    }
    let rocm_sz = rocm_tgz.metadata().unwrap().len();
    let rocm_sha = sha256_file(&rocm_tgz).unwrap();

    let manifest = json!({
        "flashdraft": {
            "mode": "draft",
            "output": "flash-next-loop/dflash2.pack",
            "q4": true,
            "q4_selector": true,
            "source": "unit-test-dflash2",
            "files": [
                {
                    "name": "model.safetensors",
                    "url": format!("file://{}", st_path.display()),
                    "bytes": st_bytes,
                    "sha256": st_sha,
                },
                {
                    "name": "config.json",
                    "url": format!("file://{}", cfg_path.display()),
                    "bytes": cfg_bytes_raw.len(),
                    "git_sha1": cfg_git_sha1,
                }
            ]
        },
        "testVision": {
            "mode": "copy",
            "prefix": "vision",
            "files": [
                {
                    "name": "mmproj-vision.gguf",
                    "url": format!("file://{}", vis_src.display()),
                    "bytes": vis_content.len(),
                    "sha256": vis_sha,
                }
            ]
        },
        "badHash": {
            "mode": "copy",
            "files": [
                {
                    "name": "corrupted.bin",
                    "url": format!("file://{}", bad_src.display()),
                    "bytes": 20,
                    "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
                }
            ]
        },
        "gpu": {
            "mode": "gpu",
            "files": [
                {
                    "name": "rocm-runtime.tar.gz",
                    "url": format!("file://{}", rocm_tgz.display()),
                    "bytes": rocm_sz,
                    "sha256": rocm_sha,
                }
            ]
        }
    });
    fs::write(
        pkg_dir.join("integrations/model-resources.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    // Run `flashdraft` + `testVision`
    let mut events = Vec::new();
    ensure_resource_with_progress(&pkg_dir, &res_root, "flashdraft", |ev| {
        events.push(ev.clone());
    })
    .unwrap();
    assert!(!events.is_empty());

    let packed = res_root.join("flash-next-loop/dflash2.pack");
    assert!(packed.is_file());
    let pack_head = fs::read(&packed).unwrap();
    assert_eq!(&pack_head[..4], b"DF2P");
    assert_eq!(u32::from_le_bytes([pack_head[4], pack_head[5], pack_head[6], pack_head[7]]), 1);
    assert!(res_root.join(".flashdraft.json").is_file());

    // Run `testVision` via `run_resources_cli`, then corrupt installed file with same byte count and verify repair!
    run_resources_cli(&pkg_dir, &res_root, &["testVision".to_string()]).unwrap();
    let installed_vis = res_root.join("vision/mmproj-vision.gguf");
    assert_eq!(fs::read(&installed_vis).unwrap(), vis_content);

    fs::write(&installed_vis, vec![b'X'; vis_content.len()]).unwrap();
    run_resources_cli(&pkg_dir, &res_root, &["testVision".to_string()]).unwrap();
    assert_eq!(
        fs::read(&installed_vis).unwrap(),
        vis_content,
        "*Vision same-size corruption must be repaired even when .testVision.json marker exists"
    );

    // `STRATA_OFFLINE=1` succeeds when `testVision` is already valid on disk!
    {
        let _off = ScopedEnv::set(&[("STRATA_OFFLINE", Some("1"))]);
        run_resources_cli(&pkg_dir, &res_root, &["testVision".to_string()]).unwrap();
    }

    // `badHash` is rejected and leaves no installed file!
    let err = run_resources_cli(&pkg_dir, &res_root, &["badHash".to_string()]).unwrap_err();
    assert!(err.to_string().contains("checksum mismatch"));
    assert!(!res_root.join("corrupted.bin").exists());

    // `gpu_environment` extracts `rocm/lib/libamdhip64.so.7` and prepends `LD_LIBRARY_PATH`!
    let rocm_lib = res_root.join("rocm/lib");
    let mut env_map = HashMap::new();
    env_map.insert(
        "POLYSTRATA_PACKAGE_ROOT".to_string(),
        pkg_dir.to_string_lossy().to_string(),
    );
    env_map.insert(
        "POLYSTRATA_GPU_RUNTIME_DIR".to_string(),
        rocm_lib.to_string_lossy().to_string(),
    );
    env_map.insert("LD_LIBRARY_PATH".to_string(), "/usr/lib".to_string());
    gpu_environment(&json!({ "backend": "hip" }), &mut env_map).unwrap();
    assert!(rocm_lib.join("libamdhip64.so.7").is_file());
    assert_eq!(
        env_map.get("LD_LIBRARY_PATH").unwrap(),
        &format!("{}:/usr/lib", rocm_lib.display())
    );

    // Verify `nemo_mtp_header` produces a valid 32-byte-aligned GGUF v3 header with 30 KVs and 27 tensors.
    let nemo_hdr_bytes = nemo_mtp_header();
    assert_eq!(nemo_hdr_bytes.len() % 32, 0);
    let nemo_hdr_file = tmp.path().join("nemo-mtp-head.gguf");
    fs::write(&nemo_hdr_file, &nemo_hdr_bytes).unwrap();
    let parsed_nemo = read_gguf_header(&nemo_hdr_file, false, true).unwrap();
    assert_eq!(parsed_nemo.version, 3);
    assert_eq!(parsed_nemo.n_kv, 30);
    assert_eq!(parsed_nemo.n_tensors, 27);
}

// ===========================================================================
// 3. `prepare` unit tests (`muse-glimmer` & `nemochonk` Maya-L + Tokenizer roundtrip)
// ===========================================================================

#[test]
fn test_prepare_muse_glimmer_and_nemochonk_with_tokenizer_extraction() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("control");
    let install = tmp.path().join("install");
    let gguf_dir = tmp.path().join("muse-gguf");
    fs::create_dir_all(&gguf_dir).unwrap();

    // Create mock `strata-poly` and `maya-nemochonk` engine binaries
    make_executable_file(
        &root.join("engine-poly/strata-poly"),
        "#!/bin/sh\nexit 0\n",
    );
    make_executable_file(
        &root.join("engine-poly/maya-nemochonk"),
        "#!/bin/sh\necho 'model ok'\nexit 0\n",
    );
    make_executable_file(
        &root.join("engine-poly/maya-l/maya-nemochonk"),
        "#!/bin/sh\necho 'mtp usable: MTP block built into model'\nexit 0\n",
    );

    // 1. Build synthetic `muse-glimmer` GGUF (`llama4` pre-tokenizer)
    let (tokens, merges, types) = build_byte_level_vocab();
    let muse_bytes = build_synthetic_gguf(
        &[
            SyntheticKv::Str("general.architecture", "muse-glimmer"),
            SyntheticKv::Str("general.name", "Muse Glimmer 1.5 30B"),
            SyntheticKv::U32("muse-glimmer.context_length", 131072),
            SyntheticKv::Str("tokenizer.ggml.model", "gpt2"),
            SyntheticKv::Str("tokenizer.ggml.pre", "llama4"),
            SyntheticKv::StrArr("tokenizer.ggml.tokens", tokens.clone()),
            SyntheticKv::StrArr("tokenizer.ggml.merges", merges.clone()),
            SyntheticKv::I32Arr("tokenizer.ggml.token_type", types.clone()),
            SyntheticKv::Str("tokenizer.chat_template", "{{ messages[0].content }}"),
        ],
        &[SyntheticTensor {
            name: "token_embd.weight",
            dims: &[259, 64],
            ggml_type: 8,
            offset: 0,
        }],
        None,
    );
    let muse_gguf = gguf_dir.join("Muse-Glimmer-1.5-UD-Q4_K_XL.gguf");
    fs::write(&muse_gguf, muse_bytes).unwrap();

    let hw_json = serde_json::to_value(mock_amd_gfx1100_hardware()).unwrap();
    let muse_args_plan = json!({
        "family": "muse-glimmer",
        "model": "UD-Q4_K_XL",
        "confirm": false
    });
    assert!(handles_custom_install(&muse_args_plan));
    let plan_res = prepare_poly_gguf(&root, &install, &hw_json, &muse_args_plan, "").unwrap();
    assert!(plan_res["summary"]
        .as_str()
        .unwrap()
        .contains("Muse Glimmer 1.5"));

    let muse_args_confirm = json!({
        "family": "muse-glimmer",
        "model": "UD-Q4_K_XL",
        "gguf_dir": gguf_dir.to_string_lossy(),
        "context": 65536,
        "kv": "int8",
        "low_ram": "mmap",
        "attention_mode": "subquadratic",
        "custom_label": "Muse Glimmer Custom",
        "confirm": true
    });
    let prep_muse =
        prepare_poly_gguf(&root, &install, &hw_json, &muse_args_confirm, "/opt/rocm/lib").unwrap();
    assert_eq!(
        prep_muse["install"]["run_id"],
        json!("muse-glimmer-ud-q4_k_xl")
    );

    let muse_cfg_path = install.join("strata-muse-glimmer-ud-q4_k_xl.json");
    let muse_cfg: Value = serde_json::from_slice(&fs::read(&muse_cfg_path).unwrap()).unwrap();
    assert_eq!(muse_cfg["arch"], json!("muse-glimmer"));
    assert_eq!(muse_cfg["mtp"], json!(false));
    assert_eq!(muse_cfg["ui_low_ram_mode"], json!("mmap"));
    assert_eq!(muse_cfg["attention_mode"], json!("subquadratic"));
    assert_eq!(muse_cfg["display_name"], json!("Muse Glimmer Custom"));
    let muse_flags: Vec<&str> = muse_cfg["args"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    assert!(muse_flags.windows(2).any(|w| w == ["--kv", "q8_0"]));

    // Load extracted tokenizer via `strata_core::tokenizer::Tokenizer::from_dir` and roundtrip!
    let muse_tok_dir = PathBuf::from(muse_cfg["tokenizer"].as_str().unwrap());
    let muse_tok = Tokenizer::from_dir(&muse_tok_dir).unwrap();
    let encoded = muse_tok.encode("Hello, Muse Glimmer 1.5!", false, &[]);
    assert_eq!(muse_tok.decode(&encoded), "Hello, Muse Glimmer 1.5!");

    // 2. Build synthetic NemoChonk Maya-L GGUF + custom `nemochonk.json` + embedded projector
    let nemo_folder = tmp.path().join("nemo-maya-files");
    fs::create_dir_all(&nemo_folder).unwrap();
    let nemo_bytes = build_synthetic_gguf(
        &[
            SyntheticKv::Str("general.architecture", "nemochonk"),
            SyntheticKv::Str("tokenizer.ggml.model", "gpt2"),
            SyntheticKv::Str("tokenizer.ggml.pre", "qwen35"),
            SyntheticKv::StrArr("tokenizer.ggml.tokens", tokens),
            SyntheticKv::StrArr("tokenizer.ggml.merges", merges),
            SyntheticKv::I32Arr("tokenizer.ggml.token_type", types),
            SyntheticKv::Str("tokenizer.chat_template", "<|im_start|>user\n{{ messages[0].content }}<|im_end|>"),
        ],
        &[
            SyntheticTensor {
                name: "token_embd.weight",
                dims: &[259, 64, 1, 1],
                ggml_type: 8, // Q8_0
                offset: 0,
            },
            SyntheticTensor {
                name: "blk.0.ffn_up_exps.weight",
                dims: &[64, 128, 16, 1],
                ggml_type: 12, // Q4_K -> Maya-L expert type!
                offset: 0,
            },
            SyntheticTensor {
                name: "blk.40.nextn.eh_proj.weight",
                dims: &[128, 64],
                ggml_type: 30, // BF16 -> built-in MTP block!
                offset: 0,
            },
        ],
        None,
    );
    let nemo_gguf = nemo_folder.join("NemoChonk-Maya-Q4_K_M.gguf");
    fs::write(&nemo_gguf, &nemo_bytes).unwrap();
    let proj_file = nemo_folder.join("mmproj-maya-bf16.gguf");
    let proj_bytes = b"GGUF-maya-projector-mock";
    fs::write(&proj_file, proj_bytes).unwrap();

    let custom_nemo_json = json!({
        "nemochonk-maya": {
            "title": "NemoChonk Maya-L Test",
            "repo": "test/nemochonk-maya",
            "revision": "07bc6cda6a4b8149bf088eb9fd6693f765dfaf98",
            "builds": {
                "Q4_K_M": [
                    ["NemoChonk-Maya-Q4_K_M.gguf", nemo_bytes.len(), "abcd"]
                ]
            },
            "projector": ["mmproj-maya-bf16.gguf", proj_bytes.len(), "ef01"]
        }
    });
    fs::write(
        root.join("nemochonk.json"),
        serde_json::to_vec_pretty(&custom_nemo_json).unwrap(),
    )
    .unwrap();

    let nemo_res = prepare_nemochonk(
        &root,
        &install,
        &hw_json,
        &json!({
            "family": "nemochonk-maya",
            "model": "Q4_K_M",
            "gguf_dir": nemo_folder.to_string_lossy(),
            "context": 65536,
            "vision": "gpu",
            "confirm": true
        }),
        "/opt/rocm/lib",
    )
    .unwrap();
    assert_eq!(
        nemo_res["install"]["run_id"],
        json!("nemochonk-maya-q4_k_m")
    );

    let nemo_cfg_path = install.join("strata-nemochonk-maya-q4_k_m.json");
    let nemo_cfg: Value = serde_json::from_slice(&fs::read(&nemo_cfg_path).unwrap()).unwrap();
    assert!(nemo_cfg["exe"]
        .as_str()
        .unwrap()
        .ends_with("engine-poly/maya-l/maya-nemochonk"));
    assert_eq!(nemo_cfg["nemo_k"], json!(true));
    assert_eq!(nemo_cfg["nemo_builtin_mtp"], json!(true));
    assert_eq!(nemo_cfg["mtp"], json!(true));
    assert_eq!(nemo_cfg["vision"]["embedded"], json!(true));
    assert_eq!(nemo_cfg["vision"]["gpu"], json!(true));

    let nemo_tok_dir = PathBuf::from(nemo_cfg["tokenizer"].as_str().unwrap());
    let nemo_tok = Tokenizer::from_dir(&nemo_tok_dir).unwrap();
    let nemo_ids = nemo_tok.encode("Hello, NemoChonk!", false, &[]);
    assert_eq!(nemo_tok.decode(&nemo_ids), "Hello, NemoChonk!");
    assert!(nemo_tok.chat_template.as_deref().unwrap().contains("<|im_start|>"));
}

// ===========================================================================
// 4. `catalog` recommendation, `polyHub`, and `DRAFTER_MIB` tests
// ===========================================================================

#[test]
fn test_catalog_recommendation_drafter_table_and_nemochonk_polyhub() {
    assert_eq!(DRAFTER_MIB.len(), 4);
    assert_eq!(drafter_mib("dflash2"), 890);
    assert_eq!(drafter_mib("dflash2_selq4"), 715);
    assert_eq!(drafter_mib("mtp"), 1082);
    assert_eq!(drafter_mib("off"), 0);

    // High-memory PC -> recommends ISTA-DASLab (`qwen`) first per AGENTS.md!
    let hw_high = mock_amd_gfx1100_hardware();
    let rec_high = recommend_for_hardware(&hw_high);
    assert_eq!(rec_high["family"], json!("qwen"));
    assert_eq!(rec_high["model"], json!("IQ3_S"));

    // Medium-memory PC (36 GB RAM + 8 GB VRAM = 44 GB, tier_pool = 39 GB) -> Unsloth!
    let mut hw_mid = mock_amd_gfx1100_hardware();
    hw_mid.ram_gb = 36.0;
    hw_mid.gpus[0].vram_gb = 8.0;
    let rec_mid = recommend_for_hardware(&hw_mid);
    assert_eq!(rec_mid["family"], json!("unsloth"));
    assert_eq!(rec_mid["model"], json!("UD-IQ2_XS"));

    // Tight-memory PC (30 GB RAM + 10 GB VRAM = 40 GB -> tier_pool 35 < 38, total >= 39) -> Gyro-M!
    let mut hw_gyro_m = mock_amd_gfx1100_hardware();
    hw_gyro_m.ram_gb = 30.0;
    hw_gyro_m.gpus[0].vram_gb = 10.0;
    let rec_gyro_m = recommend_for_hardware(&hw_gyro_m);
    assert_eq!(rec_gyro_m["family"], json!("gyro"));
    assert_eq!(rec_gyro_m["model"], json!("Gyro-M"));

    // Minimal-memory PC (28 GB RAM + 8 GB VRAM = 36 GB >= 31.6 GB) -> Gyro-S fallback!
    let mut hw_low = mock_amd_gfx1100_hardware();
    hw_low.ram_gb = 28.0;
    hw_low.gpus[0].vram_gb = 8.0;
    let rec_low = recommend_for_hardware(&hw_low);
    assert_eq!(rec_low["family"], json!("gyro"));
    assert_eq!(rec_low["model"], json!("Gyro-S"));

    // NemoChonk catalog with embedded default `nemochonk.json`
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("control");
    let install = tmp.path().join("install");
    fs::create_dir_all(&install).unwrap();
    make_executable_file(&root.join("engine-poly/maya-nemochonk"), "");
    make_executable_file(&root.join("engine-poly/maya-l/maya-nemochonk"), "");
    fs::write(install.join("strata-nemochonk-maya-mxfp4.json"), "{}").unwrap();

    let hw_val = serde_json::to_value(&hw_high).unwrap();
    let nemo_fams = nemochonk_catalog(&root, &install, &hw_val, None);
    assert_eq!(nemo_fams.len(), 3);
    let maya_fam = nemo_fams
        .iter()
        .find(|f| f["family"] == "nemochonk-maya")
        .unwrap();
    assert_eq!(maya_fam["images"], json!(true));
    let mxfp4 = maya_fam["sizes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["model"] == "MXFP4")
        .unwrap();
    assert_eq!(mxfp4["installed"], json!(true));
    assert_eq!(mxfp4["polyEngine"], json!(true));
    assert_eq!(mxfp4["polyDraft"], json!("mtp"));
    assert!(mxfp4["polyHub"]["projector"].is_object());

    // Also verify `nemochonk` Q4_K_M gets `polyDraft: "mtp"` while Q2_K gets `polyDraft: "none"`
    let base_nemo = nemo_fams
        .iter()
        .find(|f| f["family"] == "nemochonk")
        .unwrap();
    let q4_base = base_nemo["sizes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["model"] == "Q4_K_M")
        .unwrap();
    let q2_base = base_nemo["sizes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["model"] == "Q2_K")
        .unwrap();
    assert_eq!(q4_base["polyDraft"], json!("mtp"));
    assert_eq!(q4_base["imagesCapable"], json!(true));
    assert_eq!(q2_base["polyDraft"], json!("none"));
    assert_eq!(q2_base["images"], json!(false));

    let full_models = build_strata_models_response(&root, &install, &hw_high, true, None);
    assert!(full_models["families"].as_array().unwrap().len() >= 20);
}

// ===========================================================================
// 5. `cli` JSON responses tests
// ===========================================================================

#[test]
fn test_cli_components_models_drafting_and_profiles_json() {
    let _guard = ENV_LOCK.lock();
    let tmp = TempDir::new().unwrap();
    let xdg_data = tmp.path().join("xdg-data");
    let xdg_cfg = tmp.path().join("xdg-config");
    let comp_dir = tmp.path().join("components");
    let inst_dir = tmp.path().join("install");
    fs::create_dir_all(&comp_dir).unwrap();
    fs::create_dir_all(&inst_dir).unwrap();

    let _env = ScopedEnv::set(&[
        ("XDG_DATA_HOME", Some(&xdg_data.to_string_lossy())),
        ("XDG_CONFIG_HOME", Some(&xdg_cfg.to_string_lossy())),
        ("STRATA_COMPONENTS_DIR", Some(&comp_dir.to_string_lossy())),
        ("STRATA_INSTALL_DIR", Some(&inst_dir.to_string_lossy())),
    ]);

    // 1. `components engine` when no engine is installed -> exit 5 with valid JSON (`usable: false`).
    let (code_empty, out_empty, _) = run_cli_capture(&[
        "components",
        "engine",
        "--components-dir",
        &comp_dir.to_string_lossy(),
        "--output",
        "json",
    ]);
    assert_eq!(code_empty, EXIT_REFUSED);
    let json_empty: Value = serde_json::from_str(&out_empty).unwrap();
    assert_eq!(json_empty["usable"], json!(false));

    // Install an engine folder + BUILD.json and re-check -> exit 0, `usable: true`, `version: "0.1.74"`.
    let eng_v1 = comp_dir.join("engine/0.1.74-hip");
    make_executable_file(&eng_v1.join("strata"), "#!/bin/sh\nexit 0\n");
    fs::write(
        eng_v1.join("BUILD.json"),
        r#"{"version":"0.1.74","backend":"hip","platform":"linux-x86_64"}"#,
    )
    .unwrap();

    let (code_eng, out_eng, _) = run_cli_capture(&[
        "components",
        "engine",
        "--backend",
        "hip",
        "--components-dir",
        &comp_dir.to_string_lossy(),
        "--output",
        "json",
    ]);
    assert_eq!(code_eng, EXIT_OK);
    let json_eng: Value = serde_json::from_str(&out_eng).unwrap();
    assert_eq!(json_eng["ok"], json!(true));
    assert_eq!(json_eng["usable"], json!(true));
    assert_eq!(json_eng["engine"]["version"], json!("0.1.74"));

    // 2. Write a valid run config and test `models list --installed` + `profile create/list/use-config`
    let tok_dir = inst_dir.join("packs/q2_0/tokenizer");
    write_dummy_tokenizer_dir(&tok_dir);
    let weights = inst_dir.join("models/q2_0.gguf");
    let (tokens, merges, types) = build_byte_level_vocab();
    let gguf_bytes = build_synthetic_gguf(
        &[
            SyntheticKv::Str("general.architecture", "muse-glimmer"),
            SyntheticKv::Str("tokenizer.ggml.model", "gpt2"),
            SyntheticKv::Str("tokenizer.ggml.pre", "llama4"),
            SyntheticKv::StrArr("tokenizer.ggml.tokens", tokens),
            SyntheticKv::StrArr("tokenizer.ggml.merges", merges),
            SyntheticKv::I32Arr("tokenizer.ggml.token_type", types),
        ],
        &[],
        None,
    );
    fs::create_dir_all(weights.parent().unwrap()).unwrap();
    fs::write(&weights, gguf_bytes).unwrap();

    let cfg1 = inst_dir.join("strata-q2_0.json");
    fs::write(
        &cfg1,
        serde_json::to_vec_pretty(&json!({
            "exe": eng_v1.join("strata").to_string_lossy(),
            "tokenizer": tok_dir.to_string_lossy(),
            "backend": "hip",
            "model_name": "qwen3.8-flash-next-q2_0",
            "args": ["--model", weights.to_string_lossy(), "--max-context", "131072"]
        }))
        .unwrap(),
    )
    .unwrap();
    let cfg2 = inst_dir.join("strata-iq3_s.json");
    fs::copy(&cfg1, &cfg2).unwrap();

    let (code_ml, out_ml, _) = run_cli_capture(&[
        "models",
        "list",
        "--installed",
        "--install-dir",
        &inst_dir.to_string_lossy(),
        "--output",
        "json",
    ]);
    assert_eq!(code_ml, EXIT_OK);
    let json_ml: Value = serde_json::from_str(&out_ml).unwrap();
    assert_eq!(json_ml["model_count"], json!(2));
    assert_eq!(json_ml["models"][0]["component_status"], json!("present"));

    // `models import <gguf> --plan` + `scan --verify sha --output jsonl`
    let (code_imp, out_imp, _) = run_cli_capture(&[
        "models",
        "import",
        &weights.to_string_lossy(),
        "--plan",
        "--output",
        "json",
    ]);
    assert_eq!(code_imp, EXIT_OK);
    let json_imp: Value = serde_json::from_str(&out_imp).unwrap();
    assert_eq!(json_imp["plan"]["family"], json!("muse-glimmer"));

    let (code_scan, out_scan, _) = run_cli_capture(&[
        "scan",
        &weights.parent().unwrap().to_string_lossy(),
        "--verify",
        "sha",
        "--output",
        "jsonl",
    ]);
    assert_eq!(code_scan, EXIT_OK);
    let scan_lines: Vec<Value> = out_scan
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert!(scan_lines.iter().any(|l| l["event"] == "verify"));
    assert_eq!(scan_lines.last().unwrap()["event"], json!("result"));
    assert_eq!(scan_lines.last().unwrap()["writes_nothing"], json!(true));

    // 3. `drafting plan`
    let (code_dp, out_dp, _) = run_cli_capture(&[
        "drafting",
        "plan",
        "--config",
        &cfg1.to_string_lossy(),
        "--mode",
        "dflash2",
        "--data-dir",
        &inst_dir.to_string_lossy(),
        "--output",
        "json",
    ]);
    assert_eq!(code_dp, EXIT_OK);
    let json_dp: Value = serde_json::from_str(&out_dp).unwrap();
    assert_eq!(json_dp["ok"], json!(true));
    assert!(json_dp.get("drafter_gb").is_some());

    // Also test direct `drafting_plan` on `hy4-flash`
    let hy4_plan = drafting_plan(
        &DraftingPlanRequest {
            family: Some("hy4-flash".to_string()),
            model: Some("sq-32".to_string()),
            ..Default::default()
        },
        &mock_amd_gfx1100_hardware(),
    )
    .unwrap();
    assert_eq!(hy4_plan["drafter"], json!("dfly2"));
    assert_eq!(hy4_plan["needed"], json!(false));

    // 4. `profile create`, `profile list`, `profile use-config`, `runtime status`, `split-engine apply`, `repair-access`
    let (code_pc, out_pc, _) = run_cli_capture(&[
        "profile",
        "create",
        "web-1",
        "--from-config",
        &cfg1.to_string_lossy(),
        "--output",
        "json",
    ]);
    assert_eq!(code_pc, EXIT_OK);
    let json_pc: Value = serde_json::from_str(&out_pc).unwrap();
    assert_eq!(json_pc["ok"], json!(true));
    assert_eq!(json_pc["profile"]["id"], json!("web-1"));

    let (code_pl, out_pl, _) = run_cli_capture(&["profile", "list", "--output", "json"]);
    assert_eq!(code_pl, EXIT_OK);
    let json_pl: Value = serde_json::from_str(&out_pl).unwrap();
    assert_eq!(json_pl["profiles"].as_array().unwrap().len(), 1);

    let (code_pu, out_pu, _) = run_cli_capture(&[
        "profile",
        "use-config",
        "web-1",
        "--from-config",
        &cfg2.to_string_lossy(),
        "--output",
        "json",
    ]);
    assert_eq!(code_pu, EXIT_OK);
    let json_pu: Value = serde_json::from_str(&out_pu).unwrap();
    assert_ne!(json_pu["previous_revision"], json_pu["revision"]);

    let (code_rs, out_rs, _) = run_cli_capture(&[
        "runtime",
        "status",
        "--profile",
        "web-1",
        "--output",
        "json",
    ]);
    assert_eq!(code_rs, EXIT_OK);
    let json_rs: Value = serde_json::from_str(&out_rs).unwrap();
    assert_eq!(json_rs["state"], json!("stopped"));

    let (code_se, out_se, _) = run_cli_capture(&[
        "split-engine",
        "apply",
        "--config",
        &cfg1.to_string_lossy(),
        "--output",
        "json",
    ]);
    assert_eq!(code_se, EXIT_OK);
    let json_se: Value = serde_json::from_str(&out_se).unwrap();
    assert_eq!(json_se["ok"], json!(true));
    assert_eq!(json_se["split"], json!(false));

    let (code_ra, out_ra, _) = run_cli_capture(&["repair-access", "--output", "json"]);
    assert_eq!(code_ra, EXIT_OK);
    let json_ra: Value = serde_json::from_str(&out_ra).unwrap();
    assert_eq!(json_ra["ok"], json!(true));
}

// ===========================================================================
// 6. `mcp` & `bridge` JSON-RPC / JSON-lines roundtrip tests
// ===========================================================================

#[test]
fn test_mcp_and_bridge_stdio_roundtrips() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("control");
    let install = tmp.path().join("install");
    let gguf_dir = tmp.path().join("gguf");
    fs::create_dir_all(&install).unwrap();
    fs::create_dir_all(&gguf_dir).unwrap();

    make_executable_file(&root.join("engine-poly/strata-poly"), "#!/bin/sh\nexit 0\n");
    make_executable_file(&root.join("engine-poly/maya-nemochonk"), "#!/bin/sh\nexit 0\n");
    make_executable_file(&root.join("engine-poly/maya-l/maya-nemochonk"), "#!/bin/sh\nexit 0\n");

    // Verify tool definitions schemas (`MODEL_ID_PATTERN` maxLength 255 & `custom_label` maxLength 255)
    let defs = tool_definitions();
    assert_eq!(defs.len(), 9);
    let install_def = defs.iter().find(|d| d["name"] == "strata_install").unwrap();
    assert_eq!(
        install_def["inputSchema"]["properties"]["model"]["pattern"],
        json!(MODEL_ID_PATTERN)
    );
    assert_eq!(
        install_def["inputSchema"]["properties"]["model"]["maxLength"],
        json!(255)
    );
    assert_eq!(
        install_def["inputSchema"]["properties"]["custom_label"]["maxLength"],
        json!(255)
    );

    // 1. Test MCP stream roundtrip (`initialize` -> `notifications/initialized` -> `tools/list` -> `tools/call`)
    let mut mcp = McpServer::new(install.clone(), root.clone())
        .with_hardware(mock_amd_gfx1100_hardware());

    let requests = [
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": { "name": "test-client", "version": "1.0" }
            }
        }),
        // Notification (no `id`) MUST NOT produce a response line!
        json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {}
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "strata_status",
                "arguments": { "port": 59999, "hardware": true }
            }
        }),
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "strata_connect_info",
                "arguments": { "port": 59999 }
            }
        }),
    ];
    let input_stream = requests
        .iter()
        .map(|r| serde_json::to_string(r).unwrap())
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";

    let mut output_buf = Vec::new();
    mcp.serve_streams(Cursor::new(input_stream.into_bytes()), &mut output_buf)
        .unwrap();

    let responses: Vec<Value> = String::from_utf8(output_buf)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    // Exactly 4 responses for 4 requests (notification emitted 0 lines).
    assert_eq!(responses.len(), 4);
    assert_eq!(responses[0]["id"], json!(1));
    assert_eq!(responses[0]["result"]["protocolVersion"], json!("2025-06-18"));
    assert_eq!(responses[1]["id"], json!(2));
    assert_eq!(
        responses[1]["result"]["tools"].as_array().unwrap().len(),
        9
    );
    assert_eq!(responses[2]["id"], json!(3));
    assert_eq!(responses[2]["result"]["isError"], json!(false));
    assert_eq!(
        responses[2]["result"]["structuredContent"]["recommendation"]["family"],
        json!("qwen")
    );
    assert_eq!(responses[3]["id"], json!(4));
    assert_eq!(
        responses[3]["result"]["structuredContent"]["openai_base_url"],
        json!("http://127.0.0.1:59999/v1")
    );

    // 2. Test `PolyBridge` JSON-lines roundtrip (`strata_models`, `strata_install` plan & confirm, follow-up `strata_status`)
    let (tokens, merges, types) = build_byte_level_vocab();
    let muse_gguf_path = gguf_dir.join("Muse-Bridge-Test.gguf");
    fs::write(
        &muse_gguf_path,
        build_synthetic_gguf(
            &[
                SyntheticKv::Str("general.architecture", "muse-glimmer"),
                SyntheticKv::Str("tokenizer.ggml.model", "gpt2"),
                SyntheticKv::Str("tokenizer.ggml.pre", "llama4"),
                SyntheticKv::StrArr("tokenizer.ggml.tokens", tokens),
                SyntheticKv::StrArr("tokenizer.ggml.merges", merges),
                SyntheticKv::I32Arr("tokenizer.ggml.token_type", types),
            ],
            &[],
            None,
        ),
    )
    .unwrap();

    let mut bridge = PolyBridge::with_hardware(
        root.clone(),
        install.clone(),
        mock_amd_gfx1100_hardware(),
    );

    let bridge_reqs = [
        json!({ "id": "m1", "name": "strata_models", "args": {} }),
        json!({
            "id": "i1",
            "name": "strata_install",
            "args": {
                "family": "muse-glimmer",
                "model": "UD-Q4_K_XL",
                "confirm": false
            }
        }),
        json!({
            "id": "i2",
            "name": "strata_install",
            "args": {
                "family": "muse-glimmer",
                "model": "UD-Q4_K_XL",
                "gguf_dir": gguf_dir.to_string_lossy(),
                "custom_label": "Bridge Muse",
                "attention_mode": "standard",
                "low_ram": "resident",
                "confirm": true
            }
        }),
        json!({ "id": "i3", "name": "strata_install", "args": {} }),
        json!({ "id": "s1", "name": "strata_status", "args": { "port": 59999 } }),
    ];
    let bridge_in = bridge_reqs
        .iter()
        .map(|r| serde_json::to_string(r).unwrap())
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    let mut bridge_out = Vec::new();
    bridge
        .serve_streams(Cursor::new(bridge_in.into_bytes()), &mut bridge_out)
        .unwrap();

    let bridge_resps: Vec<Value> = String::from_utf8(bridge_out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(bridge_resps.len(), 5);
    assert_eq!(bridge_resps[0]["id"], json!("m1"));
    assert!(bridge_resps[0]["result"]["families"]
        .as_array()
        .unwrap()
        .iter()
        .any(|f| f["family"] == "nemochonk-maya"));
    assert_eq!(bridge_resps[1]["id"], json!("i1"));
    assert!(bridge_resps[1]["result"]["summary"]
        .as_str()
        .unwrap()
        .contains("Muse Glimmer"));
    assert_eq!(bridge_resps[2]["id"], json!("i2"));
    assert_eq!(
        bridge_resps[2]["result"]["install"]["run_id"],
        json!("muse-glimmer-ud-q4_k_xl")
    );
    // Empty `strata_install` returns remembered `nemo_result`
    assert_eq!(bridge_resps[3]["id"], json!("i3"));
    assert_eq!(
        bridge_resps[3]["result"]["install"]["run_id"],
        json!("muse-glimmer-ud-q4_k_xl")
    );
    // `strata_status` includes `install` from `nemo_result` and lists the newly prepared model!
    assert_eq!(bridge_resps[4]["id"], json!("s1"));
    assert_eq!(
        bridge_resps[4]["result"]["install"]["run_id"],
        json!("muse-glimmer-ud-q4_k_xl")
    );
    assert_eq!(
        bridge_resps[4]["result"]["installed"]["models"][0]["model"],
        json!("muse-glimmer-ud-q4_k_xl")
    );
}

#[test]
fn test_mcp_remove_preserves_shared_files_and_kfd_release_barrier() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path().join("control");
    let install = tmp.path().join("install");
    fs::create_dir_all(&install).unwrap();

    let exe = root.join("engine-poly/strata-poly");
    make_executable_file(&exe, "#!/bin/sh\nexit 0\n");

    let shared_mmproj = tmp.path().join("shared-mmproj.gguf");
    fs::write(&shared_mmproj, b"shared-projector-bytes").unwrap();

    let m1 = tmp.path().join("m1/model1.gguf");
    let m2 = tmp.path().join("m2/model2.gguf");
    fs::create_dir_all(m1.parent().unwrap()).unwrap();
    fs::create_dir_all(m2.parent().unwrap()).unwrap();
    fs::write(&m1, b"model1-bytes").unwrap();
    fs::write(&m2, b"model2-bytes").unwrap();

    let tok1 = install.join("packs/m1/tokenizer");
    let tok2 = install.join("packs/m2/tokenizer");
    write_dummy_tokenizer_dir(&tok1);
    write_dummy_tokenizer_dir(&tok2);

    fs::write(
        install.join("strata-m1.json"),
        serde_json::to_vec_pretty(&json!({
            "exe": exe.to_string_lossy(),
            "tokenizer": tok1.to_string_lossy(),
            "args": ["--model", m1.to_string_lossy()],
            "vision": { "mmproj": shared_mmproj.to_string_lossy() }
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        install.join("strata-m2.json"),
        serde_json::to_vec_pretty(&json!({
            "exe": exe.to_string_lossy(),
            "tokenizer": tok2.to_string_lossy(),
            "args": ["--model", m2.to_string_lossy()],
            "vision": { "mmproj": shared_mmproj.to_string_lossy() }
        }))
        .unwrap(),
    )
    .unwrap();

    let mut mcp = McpServer::new(install.clone(), root);
    let plan_res = mcp
        .call_tool(
            "strata_remove",
            Some(&json!({ "model": "m1", "confirm": false })),
        )
        .unwrap();
    assert_eq!(plan_res["plan"]["keep"].as_array().unwrap().len(), 1);

    let del_res = mcp
        .call_tool(
            "strata_remove",
            Some(&json!({ "model": "m1", "confirm": true })),
        )
        .unwrap();
    assert!(del_res["failed"].as_array().unwrap().is_empty());
    assert!(!m1.exists(), "m1's own GGUF should be deleted");
    assert!(!install.join("strata-m1.json").exists());
    assert!(
        shared_mmproj.is_file(),
        "shared mmproj used by m2 MUST be preserved"
    );
    assert!(m2.is_file());

    // Test KFD release marker barrier (`remember_releasing` + `wait_kfd_release`) on a non-existent PID
    let marker = tmp.path().join("web-1.releasing");
    crate::runtime::remember_releasing(
        &marker,
        &[crate::runtime::ReleasingRecord {
            pid: 999_999_999,
            token: Some("linux:12345".to_string()),
        }],
    )
    .unwrap();
    assert!(marker.is_file());
    crate::runtime::wait_kfd_release("web-1", &marker, 1.0).unwrap();
    assert!(!marker.exists(), "marker must be unlinked once released");
}

