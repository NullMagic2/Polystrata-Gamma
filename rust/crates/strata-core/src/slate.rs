//! Discretionary launch reservations and HIP transfer staging for Slate-XTX 7900.
//! Exact Rust port of `serve/slate_memory.py`.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

pub const DRIVER: &str = "slate_xtx_7900";
const FLAGS: &[&str] = &[
    "--vram-reserve-mib",
    "--vram-reserve",
    "--vram-reserve-later-mib",
];

pub fn main_uses_slate(cfg: &Value, env: &HashMap<String, String>, sysfs: &Path) -> bool {
    if sysfs == Path::new("/sys") && !cfg!(target_os = "linux") {
        return false;
    }
    if cfg.get("backend").and_then(|v| v.as_str()) != Some("hip") {
        return false;
    }
    if cfg.get("gpu_none").and_then(|v| v.as_bool()) == Some(true) {
        return false;
    }
    if env
        .get("ROCR_VISIBLE_DEVICES")
        .map(|s| !s.is_empty())
        .unwrap_or(false)
    {
        return false;
    }
    let visible = env
        .get("HIP_VISIBLE_DEVICES")
        .or_else(|| env.get("CUDA_VISIBLE_DEVICES"));

    let base = sysfs.join("class/kfd/kfd/topology/nodes");
    let Ok(entries) = fs::read_dir(&base) else {
        return false;
    };
    let mut nodes: Vec<(usize, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let s = name.to_string_lossy();
        if s.chars().all(|c| c.is_ascii_digit()) && !s.is_empty() {
            if let Ok(idx) = s.parse::<usize>() {
                nodes.push((idx, entry.path()));
            }
        }
    }
    nodes.sort_by_key(|(idx, _)| *idx);

    let mut minors = Vec::new();
    for (_, node) in nodes {
        let Ok(text) = fs::read_to_string(node.join("properties")) else {
            return false;
        };
        let mut simd = 0i64;
        let mut gfx = 0i64;
        let mut minor: Option<u32> = None;
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let mut it = line.splitn(2, char::is_whitespace);
            let k = it.next().unwrap_or("");
            let v = it.next().unwrap_or("").trim();
            match k {
                "simd_count" => simd = v.parse().unwrap_or(0),
                "gfx_target_version" => gfx = v.parse().unwrap_or(0),
                "drm_render_minor" => minor = v.parse().ok(),
                _ => {}
            }
        }
        if simd != 0 && gfx != 0 {
            let Some(m) = minor else { return false };
            minors.push(m);
        }
    }

    let main_idx = match visible {
        None => {
            if minors.len() != 1 {
                return false;
            }
            0usize
        }
        Some(vis) => {
            let devices: Vec<&str> = vis.split(',').collect();
            if devices.is_empty() {
                return false;
            }
            let mut parsed = Vec::with_capacity(devices.len());
            for d in devices {
                let d = d.trim();
                if d.is_empty() || !d.chars().all(|c| c.is_ascii_digit()) {
                    return false;
                }
                let Ok(idx) = d.parse::<usize>() else {
                    return false;
                };
                if idx >= minors.len() {
                    return false;
                }
                parsed.push(idx);
            }
            // HIP stages run from helpers to the main GPU (the last entry).
            *parsed.last().unwrap()
        }
    };

    let driver = sysfs.join(format!("class/drm/renderD{}/device/driver", minors[main_idx]));
    let Ok(resolved) = fs::canonicalize(&driver) else {
        return false;
    };
    resolved
        .file_name()
        .map(|s| s.to_string_lossy() == DRIVER)
        .unwrap_or(false)
}

pub fn apply_env(cfg: &Value, env: &mut HashMap<String, String>, sysfs: &Path) -> bool {
    env.remove("POLYSTRATA_DRIVER_RESERVE");
    if !main_uses_slate(cfg, env, sysfs) {
        return false;
    }
    env.insert("POLYSTRATA_DRIVER_RESERVE".to_string(), "1".to_string());
    for (k, v) in [
        ("STRATA_ARENA_PIN_GIB", "none"),
        ("STRATA_ARENA_LOCK", "0"),
        ("STRATA_NO_ARENA_THP", "1"),
        ("GPU_PINNED_MIN_XFER_SIZE", "1000000"),
    ] {
        let empty = env.get(k).map(|s| s.is_empty()).unwrap_or(true);
        if empty {
            env.insert(k.to_string(), v.to_string());
        }
    }
    true
}

pub fn launch_args(exe: &str, args: &[String]) -> Vec<String> {
    let mut result = args.to_vec();
    let engine = Path::new(exe)
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    let stem = Path::new(exe)
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    if engine == "strata-flash-next" || stem == "strata-flash-next" {
        return result;
    }
    let mut i = 0;
    while i < result.len() {
        if FLAGS.contains(&result[i].as_str()) && i + 1 < result.len() {
            result[i + 1] = "0".to_string();
        } else if let Some((name, _)) = result[i].split_once('=') {
            if FLAGS.contains(&name) {
                result[i] = format!("{name}=0");
            }
        }
        i += 1;
    }
    let default_flag = match stem.as_str() {
        "strata-poly" | "strata" => Some("--vram-reserve-mib"),
        "strata-q4-lite" => Some("--vram-reserve"),
        _ => None,
    };
    if let Some(flag) = default_flag {
        let has_flag = result
            .iter()
            .any(|a| a.split('=').next().unwrap_or("") == flag);
        if !has_flag {
            result.push(flag.to_string());
            result.push("0".to_string());
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_slate_reservation_parity() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let topology = root.join("class/kfd/kfd/topology/nodes");
        for (index, driver) in ["amdgpu", "slate_xtx_7900"].iter().enumerate() {
            let node = topology.join(index.to_string());
            fs::create_dir_all(&node).unwrap();
            let minor = 133 - index;
            fs::write(
                node.join("properties"),
                format!("simd_count 192\ngfx_target_version 110000\ndrm_render_minor {minor}\n"),
            )
            .unwrap();
            let device = root.join(format!("class/drm/renderD{minor}/device"));
            fs::create_dir_all(&device).unwrap();
            let drv_dir = root.join(driver);
            fs::create_dir_all(&drv_dir).unwrap();
            #[cfg(unix)]
            std::os::unix::fs::symlink(&drv_dir, device.join("driver")).unwrap();
        }

        let cfg = json!({"backend": "hip"});
        for (mask, expected) in [
            ("0,1", true),
            ("1,0", false),
            ("0", false),
            ("1", true),
            ("", false),
            ("2", false),
            ("bad", false),
        ] {
            let env = HashMap::from([("HIP_VISIBLE_DEVICES".to_string(), mask.to_string())]);
            assert_eq!(main_uses_slate(&cfg, &env, root), expected, "mask={mask}");
        }
        assert!(!main_uses_slate(&cfg, &HashMap::new(), root));
        assert!(!main_uses_slate(
            &json!({"backend": "cuda"}),
            &HashMap::from([("HIP_VISIBLE_DEVICES".to_string(), "1".to_string())]),
            root
        ));

        let saved: Vec<String> = ["--vram-reserve-mib", "5120", "--ram-reserve-mib=24576", "--ctx", "131072"]
            .into_iter()
            .map(String::from)
            .collect();
        let want: Vec<String> = ["--vram-reserve-mib", "0", "--ram-reserve-mib=24576", "--ctx", "131072"]
            .into_iter()
            .map(String::from)
            .collect();
        assert_eq!(launch_args("strata", &saved), want);
        assert_eq!(
            launch_args("strata-poly", &[]),
            vec!["--vram-reserve-mib".to_string(), "0".to_string()]
        );
        assert_eq!(launch_args("other-engine", &[]), Vec::<String>::new());

        let mut slate_env = HashMap::from([
            ("HIP_VISIBLE_DEVICES".to_string(), "1".to_string()),
            ("STRATA_ARENA_PIN_GIB".to_string(), "2".to_string()),
            ("STRATA_RAM_KEEP_GIB".to_string(), "24".to_string()),
        ]);
        assert!(apply_env(&cfg, &mut slate_env, root));
        assert_eq!(slate_env.get("POLYSTRATA_DRIVER_RESERVE").unwrap(), "1");
        assert_eq!(slate_env.get("STRATA_ARENA_PIN_GIB").unwrap(), "2");
        assert_eq!(slate_env.get("STRATA_ARENA_LOCK").unwrap(), "0");
    }
}
