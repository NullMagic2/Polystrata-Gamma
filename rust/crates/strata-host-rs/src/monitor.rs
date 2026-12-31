//! Hardware detection (`/api/hardware`) and live 2-second system/GPU telemetry monitor
//! (`/api/monitor`, `POST /api/monitor/snapshot`, and background SSE `event: monitor` frames).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use base64::Engine as _;
use parking_lot::Mutex;
use serde_json::{json, Value};
use strata_core::hardware::{host_memory_mib, probe_hardware, GpuDevice, HardwareReport};

use crate::hub::EventHub;
use crate::util::{disk_space_bytes, now_iso, now_ms, round_f64};

const HISTORY_CAP: usize = 60;

#[allow(dead_code)]
#[derive(Debug, Clone, Default)]
struct CpuTickSample {
    total: u64,
    idle: u64,
}

#[derive(Debug, Clone)]
pub struct LiveTelemetryState {
    pub phase: String,
    pub phase_label: String,
    pub variant_id: Option<String>,
    pub prompt_done: usize,
    pub prompt_total: usize,
    pub prompt_pct: f64,
    pub gen_done: Option<usize>,
    pub gen_total: Option<usize>,
    pub output_tps: f64,
    pub prompt_tps: f64,
    pub queue_running: usize,
    pub queue_waiting: usize,
    pub context_used: usize,
    pub context_max: usize,
    pub history: Vec<Value>,
    pub tokens_in_total: u64,
    pub tokens_out_total: u64,
    pub requests_total: u64,
    pub avg_tps: f64,
    pub ttft_ms_avg: u64,
    pub cached_tokens_total: u64,
    pub uncached_tokens_total: u64,
    pub usage_requests: u64,
    pub latency_requests: u64,
    pub since: String,
    pub energy_wh: f64,
    pub last_energy_at: Instant,
    prev_cpu: Option<CpuTickSample>,
    prev_per_cpu: Vec<CpuTickSample>,
}

impl Default for LiveTelemetryState {
    fn default() -> Self {
        Self {
            phase: "idle".to_string(),
            phase_label: "Waiting for a request".to_string(),
            variant_id: None,
            prompt_done: 0,
            prompt_total: 0,
            prompt_pct: 0.0,
            gen_done: None,
            gen_total: None,
            output_tps: 0.0,
            prompt_tps: 0.0,
            queue_running: 0,
            queue_waiting: 0,
            context_used: 0,
            context_max: 32768,
            history: Vec::new(),
            tokens_in_total: 0,
            tokens_out_total: 0,
            requests_total: 0,
            avg_tps: 0.0,
            ttft_ms_avg: 0,
            cached_tokens_total: 0,
            uncached_tokens_total: 0,
            usage_requests: 0,
            latency_requests: 0,
            since: now_iso(),
            energy_wh: 0.0,
            last_energy_at: Instant::now(),
            prev_cpu: None,
            prev_per_cpu: Vec::new(),
        }
    }
}

pub struct MonitorService {
    cached_hw: Mutex<Option<(Instant, Value, HardwareReport)>>,
    telemetry: Mutex<LiveTelemetryState>,
}

impl MonitorService {
    pub fn new() -> Self {
        Self {
            cached_hw: Mutex::new(None),
            telemetry: Mutex::new(LiveTelemetryState::default()),
        }
    }

    pub fn raw_hardware_report(&self, models_dir: &Path, force: bool) -> HardwareReport {
        let (_, report) = self.detect_hardware_inner(models_dir, force);
        report
    }

    /// Return the frontend `/api/hardware` payload matching `app/host/server/hardware.mjs`.
    pub fn detect_hardware(&self, models_dir: &Path, force: bool) -> Value {
        self.detect_hardware_inner(models_dir, force).0
    }

    fn detect_hardware_inner(&self, models_dir: &Path, force: bool) -> (Value, HardwareReport) {
        if !force {
            if let Some((at, ref val, ref rep)) = *self.cached_hw.lock() {
                if at.elapsed() < Duration::from_secs(30) {
                    return (val.clone(), rep.clone());
                }
            }
        }

        let mut report = probe_hardware();
        let (total_mib, avail_mib) = host_memory_mib();
        let mut total_gb = round_f64(total_mib as f64 / 1024.0, 1);
        let mut free_gb = round_f64(avail_mib as f64 / 1024.0, 1);

        // Support `STRATA_TEST_HARDWARE` override for deterministic tests (`hardware.mjs:36`).
        let mut forced_gpus: Option<Vec<Value>> = None;
        if let Ok(raw_forced) = env::var("STRATA_TEST_HARDWARE") {
            if let Ok(parsed) = serde_json::from_str::<Value>(&raw_forced) {
                if let Some(t) = parsed.get("totalGb").and_then(|v| v.as_f64()) {
                    total_gb = round_f64(t, 1);
                    report.ram_gb = total_gb;
                }
                if let Some(f) = parsed.get("freeGb").and_then(|v| v.as_f64()) {
                    free_gb = round_f64(f, 1);
                    report.avail_ram_mib = (free_gb * 1024.0) as u64;
                }
                if let Some(arr) = parsed.get("gpus").and_then(|v| v.as_array()) {
                    forced_gpus = Some(arr.clone());
                }
            }
        }

        let used_gb = round_f64((total_gb - free_gb).max(0.0), 1);
        let pressure = if total_gb > 0.0 && free_gb / total_gb > 0.35 {
            "low"
        } else if total_gb > 0.0 && free_gb / total_gb > 0.18 {
            "medium"
        } else {
            "high"
        };

        let (disk_free_bytes, disk_total_bytes) = disk_space_bytes(models_dir).unwrap_or((0, 0));
        let disk_free_gb = (disk_free_bytes as f64 / (1024.0 * 1024.0 * 1024.0)).round();
        let disk_total_gb = (disk_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)).round();

        let gpus_json: Vec<Value> = if let Some(fg) = forced_gpus {
            fg
        } else {
            report
                .gpus
                .iter()
                .map(|g| gpu_to_frontend_value(g))
                .collect()
        };

        let accelerator = pick_accelerator(&gpus_json, &report.cpu.name, total_gb);
        let cpu_ghz = detect_cpu_ghz();
        let arch = std::env::consts::ARCH;
        let processors = vec![json!({
            "id": "socket-0",
            "socket": "0",
            "model": report.cpu.name,
            "cores": report.cpu.cores,
            "threads": report.cpu.threads,
            "arch": arch,
            "ghz": cpu_ghz,
            "logicalIds": (0..report.cpu.threads).collect::<Vec<_>>(),
        })];

        let cpu_obj = json!({
            "model": report.cpu.name,
            "cores": report.cpu.cores,
            "threads": report.cpu.threads,
            "arch": arch,
            "ghz": cpu_ghz,
            "processors": processors,
            "topologyKnown": true,
        });

        let checks = build_hardware_checks(&accelerator, total_gb, report.cpu.cores, disk_free_gb);
        let verdict = build_hardware_verdict(&checks);
        let recommended = recommend_variant_id(&accelerator, total_gb);

        let models_dir_str = models_dir.to_string_lossy().into_owned();
        let hw = json!({
            "probedAt": now_iso(),
            "host": {
                "name": read_hostname(),
                "platform": platform_label(),
                "release": read_os_release(),
                "arch": arch,
                "app": format!("rust-{}", env!("CARGO_PKG_VERSION")),
            },
            "cpu": cpu_obj,
            "processors": processors,
            "memory": {
                "totalGb": total_gb,
                "freeGb": free_gb,
                "availableGb": free_gb,
                "usedGb": used_gb,
                "pressure": pressure,
            },
            "disk": {
                "path": models_dir_str,
                "totalGb": disk_total_gb,
                "freeGb": disk_free_gb,
                "modelsDir": models_dir.to_string_lossy(),
            },
            "gpus": gpus_json,
            "accelerator": accelerator,
            "checks": checks,
            "verdict": verdict,
            "recommendedVariantId": recommended,
        });

        *self.cached_hw.lock() = Some((Instant::now(), hw.clone(), report.clone()));
        (hw, report)
    }

    pub fn record_turn(
        &self,
        tokens_in: Option<u64>,
        tokens_out: Option<u64>,
        ttft_ms: Option<u64>,
        cached_tokens: Option<u64>,
        tps: Option<f64>,
    ) {
        let mut st = self.telemetry.lock();
        if let Some(ti) = tokens_in {
            st.tokens_in_total += ti;
        }
        if let Some(to) = tokens_out {
            st.tokens_out_total += to;
        }
        st.requests_total += 1;
        if let Some(speed) = tps.filter(|v| v.is_finite() && *v > 0.0) {
            st.usage_requests += 1;
            let n = st.usage_requests as f64;
            st.avg_tps = round_f64((st.avg_tps * (n - 1.0) + speed) / n, 1);
        }
        if let Some(ttft) = ttft_ms {
            st.latency_requests += 1;
            let n = st.latency_requests;
            st.ttft_ms_avg = (st.ttft_ms_avg * (n - 1) + ttft) / n;
        }
        if let (Some(cached), Some(ti)) = (cached_tokens, tokens_in) {
            let c = cached.min(ti);
            st.cached_tokens_total += c;
            st.uncached_tokens_total += ti.saturating_sub(c);
        }
        if let (Some(ti), Some(to)) = (tokens_in, tokens_out) {
            st.context_used = (ti + to) as usize;
        }
    }

    pub fn record_request(
        &self,
        tokens_in: Option<u64>,
        tokens_out: Option<u64>,
        tps: Option<f64>,
        ttft_ms: Option<u64>,
        cached_tokens: Option<u64>,
    ) {
        self.record_turn(tokens_in, tokens_out, ttft_ms, cached_tokens, tps);
    }

    /// Sample live CPU/RAM/GPU/VRAM/temperature metrics and produce the `/api/monitor` & SSE `monitor` snapshot.
    pub fn sample_and_snapshot(
        &self,
        models_dir: &Path,
        serving_requests: Vec<Value>,
        active_native: Option<Value>,
    ) -> Value {
        let hw = self.detect_hardware(models_dir, false);
        let mut st = self.telemetry.lock();

        let (total_mib, avail_mib) = host_memory_mib();
        let ram_total_gb = round_f64(total_mib as f64 / 1024.0, 1);
        let ram_used_gb = round_f64(total_mib.saturating_sub(avail_mib) as f64 / 1024.0, 1);

        let st_ref = &mut *st;
        let (cpu_load, per_cpu_loads) =
            sample_linux_cpu_utilization(&mut st_ref.prev_cpu, &mut st_ref.prev_per_cpu);
        let cpu_temp_c = read_linux_cpu_temp_c();

        let hw_gpus = hw
            .get("gpus")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();
        let gpu_readings = sample_gpu_readings(&hw_gpus);

        let vram_total_gb: f64 = hw_gpus
            .iter()
            .map(|g| g.get("vramGb").and_then(|v| v.as_f64()).unwrap_or(0.0))
            .sum();
        let vram_used_gb: Option<f64> = if gpu_readings.is_empty() {
            None
        } else {
            let mut sum = 0.0;
            let mut any = false;
            for r in &gpu_readings {
                if let Some(u) = r.get("memoryUsedGb").and_then(|v| v.as_f64()) {
                    sum += u;
                    any = true;
                }
            }
            if any {
                Some(round_f64(sum, 2))
            } else {
                None
            }
        };

        let gpu_load: Option<f64> = {
            let vals: Vec<f64> = gpu_readings
                .iter()
                .filter_map(|g| g.get("utilizationPct").and_then(|v| v.as_f64()))
                .collect();
            if vals.is_empty() {
                None
            } else {
                Some(round_f64(vals.iter().sum::<f64>() / vals.len() as f64, 0))
            }
        };

        let gpu_temp_c: Option<f64> = gpu_readings
            .iter()
            .filter_map(|g| g.get("temperatureC").and_then(|v| v.as_f64()))
            .reduce(f64::max);

        let power_w: Option<f64> = {
            let vals: Vec<f64> = gpu_readings
                .iter()
                .filter_map(|g| g.get("powerW").and_then(|v| v.as_f64()))
                .collect();
            if vals.is_empty() {
                None
            } else {
                Some(round_f64(vals.iter().sum::<f64>(), 1))
            }
        };

        let now = Instant::now();
        let dt_hours = now.duration_since(st.last_energy_at).as_secs_f64() / 3600.0;
        st.last_energy_at = now;
        if let Some(pw) = power_w {
            if dt_hours > 0.0 && dt_hours < 0.1 {
                st.energy_wh += pw * dt_hours;
            }
        }

        // Incorporate active native instance metrics if running.
        if let Some(ref inst) = active_native {
            let inst_phase = inst
                .get("phase")
                .and_then(|v| v.as_str())
                .unwrap_or("idle");
            st.phase = inst_phase.to_string();
            st.phase_label = match inst_phase {
                "loading" => "Loading model into memory",
                "reading" => "Reading prompt",
                "thinking" => "Thinking",
                "generating" => "Generating response",
                _ => "Waiting for a request",
            }
            .to_string();
            if let Some(ctx) = inst.get("context").and_then(|v| v.as_u64()) {
                if ctx > 0 {
                    st.context_max = ctx as usize;
                }
            }
            if let Some(tps) = inst
                .pointer("/metrics/live/output_tps")
                .or_else(|| inst.pointer("/metrics/outputTps"))
                .and_then(|v| v.as_f64())
            {
                st.output_tps = round_f64(tps, 1);
            } else if inst_phase == "idle" {
                st.output_tps = 0.0;
            }
            if let Some(ptps) = inst
                .pointer("/metrics/live/prompt_tps")
                .or_else(|| inst.pointer("/metrics/promptTps"))
                .and_then(|v| v.as_f64())
            {
                st.prompt_tps = round_f64(ptps, 0);
            } else if inst_phase == "idle" {
                st.prompt_tps = 0.0;
            }
        }

        let unified = hw
            .pointer("/accelerator/unified")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let temp_limit_c = if unified { 105 } else { 90 };

        let hardware_snap = json!({
            "gpus": gpu_readings,
            "cpus": per_cpu_loads,
            "cpuLoad": cpu_load,
            "gpuLoad": gpu_load,
            "vramUsedGb": vram_used_gb,
            "vramTotalGb": round_f64(vram_total_gb, 1),
            "ramUsedGb": ram_used_gb,
            "ramTotalGb": ram_total_gb,
            "gpuTempC": gpu_temp_c,
            "tempLimitC": temp_limit_c,
            "powerW": power_w,
            "powerLimitW": Value::Null,
            "pcieRxMbs": Value::Null,
            "cpuTempC": cpu_temp_c,
            "ssdTempC": Value::Null,
            "energyWh": round_f64(st.energy_wh, 3),
            "diskReadGbs": Value::Null,
            "diskWriteMbs": Value::Null,
        });

        let mut hist_point = hardware_snap.as_object().cloned().unwrap_or_default();
        hist_point.insert("t".to_string(), json!(now_ms()));
        hist_point.insert("outputTps".to_string(), json!(st.output_tps));
        hist_point.insert("promptTps".to_string(), json!(st.prompt_tps));
        st.history.push(Value::Object(hist_point));
        if st.history.len() > HISTORY_CAP {
            let drain_n = st.history.len() - HISTORY_CAP;
            st.history.drain(0..drain_n);
        }

        let ctx_pct = if st.context_max > 0 {
            ((st.context_used as f64 / st.context_max as f64) * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        };

        let running_reqs = serving_requests
            .iter()
            .filter(|r| r.get("state").and_then(|v| v.as_str()) == Some("generating"))
            .count();
        let waiting_reqs = serving_requests
            .iter()
            .filter(|r| r.get("state").and_then(|v| v.as_str()) == Some("queued"))
            .count();

        json!({
            "phase": st.phase,
            "phaseLabel": st.phase_label,
            "variantId": st.variant_id,
            "prompt": {
                "done": st.prompt_done,
                "total": st.prompt_total,
                "pct": st.prompt_pct,
            },
            "generation": {
                "done": st.gen_done,
                "total": st.gen_total,
            },
            "outputTps": st.output_tps,
            "promptTps": st.prompt_tps,
            "queue": {
                "running": running_reqs,
                "waiting": waiting_reqs,
            },
            "context": {
                "usedTokens": st.context_used,
                "maxTokens": st.context_max,
                "pct": round_f64(ctx_pct, 1),
                "parts": { "system": 0, "tools": 0, "messages": st.context_used },
            },
            "expertCache": { "used": 0, "total": 64, "source": "none" },
            "hardware": hardware_snap,
            "requests": serving_requests,
            "conversationCache": { "source": "unavailable" },
            "history": st.history,
            "totals": {
                "tokensIn": st.tokens_in_total,
                "tokensOut": st.tokens_out_total,
                "requests": st.requests_total,
                "avgTps": st.avg_tps,
                "since": st.since,
                "ttftMs": st.ttft_ms_avg,
                "cachedTokens": st.cached_tokens_total,
                "uncachedTokens": st.uncached_tokens_total,
                "usageRequests": st.usage_requests,
                "latencyRequests": st.latency_requests,
            },
            "telemetry": {
                "throughput": if active_native.is_some() { "engine" } else { "none" },
                "thermals": if gpu_temp_c.is_some() || cpu_temp_c.is_some() { "sensor" } else { "none" },
                "memory": if vram_used_gb.is_some() { "sensor" } else { "none" },
                "system": if cpu_load.is_some() { "sensor" } else { "none" },
                "ttftMs": Value::Null,
            },
            "engine": {
                "status": if active_native.is_some() { "running" } else { "stopped" },
                "running": active_native.is_some(),
                "pid": Value::Null,
                "port": active_native.as_ref().and_then(|i| i.get("port")).cloned().unwrap_or(Value::Null),
                "modelId": active_native.as_ref().and_then(|i| i.get("apiModelId")).cloned().unwrap_or(Value::Null),
                "metricsSource": if active_native.is_some() { "engine" } else { "none" },
                "command": "",
                "binary": Value::Null,
                "startedAt": active_native.as_ref().and_then(|i| i.get("loadedAt")).cloned().unwrap_or(Value::Null),
                "logCount": 0,
            }
        })
    }
}

fn gpu_to_frontend_value(g: &GpuDevice) -> Value {
    let backend = match g.vendor.as_str() {
        "nvidia" => "cuda",
        "amd" => "hip",
        "apple" => "metal",
        "intel" => "sycl",
        _ => "vulkan",
    };
    let unified = g.uma.unwrap_or(false);
    json!({
        "id": format!("{}:{}", g.vendor, g.index),
        "index": g.index,
        "vendor": g.vendor,
        "name": g.name,
        "arch": g.arch,
        "vramGb": g.vram_gb,
        "vram_gb": g.vram_gb,
        "usable": g.usable,
        "unified": unified,
        "uma": unified,
        "backend": backend,
    })
}

fn pick_accelerator(gpus: &[Value], cpu_model: &str, total_gb: f64) -> Value {
    let best = gpus
        .iter()
        .filter(|g| g.get("backend").and_then(|v| v.as_str()) != Some("cpu"))
        .max_by(|a, b| {
            let va = a.get("vramGb").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let vb = b.get("vramGb").and_then(|v| v.as_f64()).unwrap_or(0.0);
            va.partial_cmp(&vb).unwrap_or(std::cmp::Ordering::Equal)
        });

    if let Some(b) = best {
        let vram = b.get("vramGb").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let unified = b.get("unified").and_then(|v| v.as_bool()).unwrap_or(false);
        let vendor = b
            .get("vendor")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");
        let backend = b.get("backend").and_then(|v| v.as_str()).unwrap_or("hip");
        let label = b
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("GPU Accelerator");
        json!({
            "label": label,
            "vendor": vendor,
            "backend": backend,
            "vramGb": vram,
            "usableVramGb": vram,
            "unified": unified,
        })
    } else {
        let short_cpu = cpu_model.split('@').next().unwrap_or(cpu_model).trim();
        let usable = round_f64(total_gb * 0.5, 1);
        json!({
            "label": format!("{short_cpu} (CPU only)"),
            "vendor": "cpu",
            "backend": "cpu",
            "vramGb": usable,
            "usableVramGb": usable,
            "unified": true,
        })
    }
}

fn build_hardware_checks(
    accel: &Value,
    total_gb: f64,
    cores: usize,
    free_disk_gb: f64,
) -> Vec<Value> {
    let backend = accel
        .get("backend")
        .and_then(|v| v.as_str())
        .unwrap_or("cpu");
    let label = accel
        .get("label")
        .and_then(|v| v.as_str())
        .unwrap_or("CPU");

    let gpu_check = if backend == "cpu" {
        json!({
            "id": "gpu",
            "label": "GPU and driver",
            "state": "warn",
            "detail": "No GPU accelerator found — PolyStrata will run on the CPU",
            "value": label,
        })
    } else {
        json!({
            "id": "gpu",
            "label": "GPU and driver",
            "state": "pass",
            "detail": "Compatible GPU found",
            "value": format!("{label} · {backend}"),
        })
    };

    let mem_val = format!("{} GB", total_gb.round() as u64);
    let mem_check = if total_gb >= 32.0 {
        json!({ "id": "memory", "label": "System memory", "state": "pass", "detail": "Enough for recommended model", "value": mem_val })
    } else if total_gb >= 16.0 {
        json!({ "id": "memory", "label": "System memory", "state": "pass", "detail": "Enough for the smallest model", "value": mem_val })
    } else {
        json!({ "id": "memory", "label": "System memory", "state": "fail", "detail": "Below the 16 GB minimum", "value": mem_val })
    };

    let cpu_val = format!("{cores} cores");
    let cpu_check = if cores >= 8 {
        json!({ "id": "cpu", "label": "CPU", "state": "pass", "detail": "Supported", "value": cpu_val })
    } else if cores >= 4 {
        json!({ "id": "cpu", "label": "CPU", "state": "pass", "detail": "Supported, slower prompt reading", "value": cpu_val })
    } else {
        json!({ "id": "cpu", "label": "CPU", "state": "warn", "detail": "Few cores — expect slow prompt reading", "value": cpu_val })
    };

    let disk_val = format!("{} GB free", free_disk_gb.round() as u64);
    let disk_check = if free_disk_gb >= 60.0 {
        json!({ "id": "storage", "label": "Free storage", "state": "pass", "detail": "Space available", "value": disk_val })
    } else if free_disk_gb >= 25.0 {
        json!({ "id": "storage", "label": "Free storage", "state": "pass", "detail": "Enough for one model", "value": disk_val })
    } else {
        json!({ "id": "storage", "label": "Free storage", "state": "warn", "detail": "Tight — pick the smallest variant", "value": disk_val })
    };

    vec![gpu_check, mem_check, cpu_check, disk_check]
}

fn build_hardware_verdict(checks: &[Value]) -> Value {
    let failed: Vec<&str> = checks
        .iter()
        .filter(|c| c.get("state").and_then(|v| v.as_str()) == Some("fail"))
        .filter_map(|c| c.get("label").and_then(|v| v.as_str()))
        .collect();
    if !failed.is_empty() {
        return json!({
            "ok": false,
            "headline": "This computer is below the minimum.",
            "detail": format!("{} need attention before a model will fit.", failed.join(" and ")),
        });
    }
    let warned: Vec<&str> = checks
        .iter()
        .filter(|c| c.get("state").and_then(|v| v.as_str()) == Some("warn"))
        .filter_map(|c| c.get("label").and_then(|v| v.as_str()))
        .collect();
    if !warned.is_empty() {
        let verb = if warned.len() > 1 { "are" } else { "is" };
        return json!({
            "ok": true,
            "headline": "This computer can run PolyStrata.",
            "detail": format!("{} {verb} a limit — PolyStrata will pick a lighter model.", warned.join(" and ")),
        });
    }
    json!({
        "ok": true,
        "headline": "This computer can run PolyStrata comfortably.",
        "detail": "Everything needed for the recommended model is present.",
    })
}

fn recommend_variant_id(accel: &Value, total_gb: f64) -> &'static str {
    let unified = accel
        .get("unified")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let vram = accel
        .get("usableVramGb")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let usable = if unified {
        total_gb * 0.72
    } else {
        vram + total_gb * 0.35
    };
    if usable >= 32.0 {
        "qwen38-q4_k_m"
    } else if usable >= 22.0 {
        "qwen38-q3_k_m"
    } else {
        "qwen38-q2_k"
    }
}

fn platform_label() -> &'static str {
    if cfg!(target_os = "macos") {
        "macOS"
    } else if cfg!(target_os = "windows") {
        "Windows"
    } else if cfg!(target_os = "linux") {
        "Linux"
    } else {
        std::env::consts::OS
    }
}

fn read_hostname() -> String {
    if let Ok(h) = fs::read_to_string("/etc/hostname") {
        let t = h.trim();
        if !t.is_empty() {
            return t.trim_end_matches(".local").to_string();
        }
    }
    env::var("HOSTNAME")
        .or_else(|_| env::var("COMPUTERNAME"))
        .unwrap_or_else(|_| "localhost".to_string())
        .trim_end_matches(".local")
        .to_string()
}

fn read_os_release() -> String {
    #[cfg(target_os = "linux")]
    {
        if let Ok(rel) = fs::read_to_string("/proc/sys/kernel/osrelease") {
            let t = rel.trim();
            if !t.is_empty() {
                return t.to_string();
            }
        }
    }
    std::env::consts::OS.to_string()
}

fn detect_cpu_ghz() -> f64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(s) = fs::read_to_string("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq") {
            if let Ok(khz) = s.trim().parse::<f64>() {
                if khz > 0.0 {
                    return round_f64(khz / 1_000_000.0, 2);
                }
            }
        }
        if let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") {
            for line in cpuinfo.lines() {
                if let Some((k, v)) = line.split_once(':') {
                    if k.trim() == "cpu MHz" {
                        if let Ok(mhz) = v.trim().parse::<f64>() {
                            return round_f64(mhz / 1000.0, 2);
                        }
                    }
                }
            }
        }
    }
    0.0
}

#[allow(dead_code)]
fn parse_proc_stat_line(line: &str) -> Option<CpuTickSample> {
    let mut parts = line.split_whitespace();
    let _name = parts.next()?;
    let nums: Vec<u64> = parts.filter_map(|p| p.parse::<u64>().ok()).collect();
    if nums.len() < 4 {
        return None;
    }
    let total: u64 = nums.iter().sum();
    let idle = nums[3] + nums.get(4).copied().unwrap_or(0);
    Some(CpuTickSample { total, idle })
}

fn sample_linux_cpu_utilization(
    prev_total: &mut Option<CpuTickSample>,
    prev_cores: &mut Vec<CpuTickSample>,
) -> (Option<f64>, Vec<f64>) {
    #[cfg(target_os = "linux")]
    {
        let Ok(stat) = fs::read_to_string("/proc/stat") else {
            return (None, Vec::new());
        };
        let mut cur_total: Option<CpuTickSample> = None;
        let mut cur_cores: Vec<CpuTickSample> = Vec::new();
        for line in stat.lines() {
            if line.starts_with("cpu ") {
                cur_total = parse_proc_stat_line(line);
            } else if line.starts_with("cpu") {
                let after = &line[3..];
                if after.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false) {
                    if let Some(s) = parse_proc_stat_line(line) {
                        cur_cores.push(s);
                    }
                }
            }
        }

        let overall = match (&*prev_total, &cur_total) {
            (Some(old), Some(now)) if now.total > old.total => {
                let dt = (now.total - old.total) as f64;
                let di = now.idle.saturating_sub(old.idle) as f64;
                Some(round_f64(((dt - di) / dt * 100.0).clamp(0.0, 100.0), 1))
            }
            _ => None,
        };

        let mut per_core = Vec::with_capacity(cur_cores.len());
        if prev_cores.len() == cur_cores.len() {
            for (old, now) in prev_cores.iter().zip(cur_cores.iter()) {
                if now.total > old.total {
                    let dt = (now.total - old.total) as f64;
                    let di = now.idle.saturating_sub(old.idle) as f64;
                    per_core.push(round_f64(((dt - di) / dt * 100.0).clamp(0.0, 100.0), 0));
                } else {
                    per_core.push(0.0);
                }
            }
        }

        *prev_total = cur_total;
        *prev_cores = cur_cores;
        return (overall, per_core);
    }

    #[cfg(not(target_os = "linux"))]
    {
        let _ = (prev_total, prev_cores);
        (None, Vec::new())
    }
}

fn read_linux_cpu_temp_c() -> Option<f64> {
    #[cfg(target_os = "linux")]
    {
        let hwmon_root = Path::new("/sys/class/hwmon");
        if let Ok(entries) = fs::read_dir(hwmon_root) {
            for entry in entries.flatten() {
                let p = entry.path();
                let name = fs::read_to_string(p.join("name"))
                    .unwrap_or_default()
                    .trim()
                    .to_ascii_lowercase();
                if matches!(
                    name.as_str(),
                    "k10temp" | "coretemp" | "zenpower" | "cpu_thermal" | "acpitz"
                ) {
                    if let Ok(t_raw) = fs::read_to_string(p.join("temp1_input")) {
                        if let Ok(milli) = t_raw.trim().parse::<f64>() {
                            if milli > 1000.0 && milli < 130_000.0 {
                                return Some(round_f64(milli / 1000.0, 0));
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

fn sample_gpu_readings(hw_gpus: &[Value]) -> Vec<Value> {
    #[allow(unused_mut)]
    let mut drm_cards: Vec<PathBuf> = Vec::new();
    #[cfg(target_os = "linux")]
    {
        if let Ok(entries) = fs::read_dir("/sys/class/drm") {
            let mut pairs: Vec<(usize, PathBuf)> = Vec::new();
            for e in entries.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                if let Some(rest) = name.strip_prefix("card") {
                    if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                        let dev = e.path().join("device");
                        if dev.join("mem_info_vram_used").exists() || dev.join("gpu_busy_percent").exists() {
                            if let Ok(idx) = rest.parse::<usize>() {
                                pairs.push((idx, dev));
                            }
                        }
                    }
                }
            }
            pairs.sort_by_key(|(idx, _)| *idx);
            drm_cards = pairs.into_iter().map(|(_, p)| p).collect();
        }
    }

    let mut out = Vec::with_capacity(hw_gpus.len());
    let sampled_at = now_iso();
    for (idx, gpu) in hw_gpus.iter().enumerate() {
        let id = gpu
            .get("id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("gpu:{idx}"));

        let mut util_pct: Option<f64> = None;
        let mut mem_used_gb: Option<f64> = None;
        let mut temp_c: Option<f64> = None;
        let mut power_w: Option<f64> = None;

        if let Some(dev) = drm_cards.get(idx) {
            if let Ok(s) = fs::read_to_string(dev.join("gpu_busy_percent")) {
                if let Ok(v) = s.trim().parse::<f64>() {
                    util_pct = Some(v.clamp(0.0, 100.0));
                }
            }
            if let Ok(s) = fs::read_to_string(dev.join("mem_info_vram_used")) {
                if let Ok(bytes) = s.trim().parse::<u64>() {
                    mem_used_gb = Some(round_f64(bytes as f64 / (1024.0 * 1024.0 * 1024.0), 2));
                }
            }
            if let Ok(hwmons) = fs::read_dir(dev.join("hwmon")) {
                for hm in hwmons.flatten() {
                    let hp = hm.path();
                    if temp_c.is_none() {
                        if let Ok(ts) = fs::read_to_string(hp.join("temp1_input")) {
                            if let Ok(milli) = ts.trim().parse::<f64>() {
                                if milli > 0.0 {
                                    temp_c = Some(round_f64(milli / 1000.0, 0));
                                }
                            }
                        }
                    }
                    if power_w.is_none() {
                        for pfile in ["power1_average", "power1_input"] {
                            if let Ok(ps) = fs::read_to_string(hp.join(pfile)) {
                                if let Ok(micro) = ps.trim().parse::<f64>() {
                                    if micro > 0.0 {
                                        power_w = Some(round_f64(micro / 1_000_000.0, 1));
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        out.push(json!({
            "id": id,
            "source": if util_pct.is_some() || mem_used_gb.is_some() { "sysfs" } else { "none" },
            "sampledAt": sampled_at,
            "utilizationPct": util_pct,
            "temperatureC": temp_c,
            "memoryUsedGb": mem_used_gb,
            "powerW": power_w,
            "powerLimitW": Value::Null,
            "pcieGen": Value::Null,
            "pcieGenMax": Value::Null,
            "pcieWidth": Value::Null,
            "pcieRxMbs": Value::Null,
            "fanPct": Value::Null,
            "clockMhz": Value::Null,
        }));
    }
    out
}

/// Save a PNG screenshot snapshot (`POST /api/monitor/snapshot`, `snapshot.mjs`).
pub fn save_monitor_snapshot(data_url: &str, home_dir: &Path) -> Result<Value> {
    let Some(b64) = data_url.strip_prefix("data:image/png;base64,") else {
        bail!("Expected a PNG data URL (data:image/png;base64,...).");
    };
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(b64.trim())
        .map_err(|_| anyhow::anyhow!("Invalid base64 PNG snapshot."))?;
    if bytes.len() < 8 || &bytes[..8] != b"\x89PNG\r\n\x1a\n" {
        bail!("Snapshot is not a valid PNG image.");
    }
    let dir = strata_core::paths::home_dir().join("Downloads");
    let target_dir = if fs::create_dir_all(&dir).is_ok() {
        dir
    } else {
        let fallback = home_dir.join("snapshots");
        fs::create_dir_all(&fallback)?;
        fallback
    };
    let filename = format!("strata-monitor-{}.png", crate::util::compact_timestamp());
    let path = target_dir.join(filename);
    fs::write(&path, &bytes)?;
    Ok(json!({
        "path": path.to_string_lossy(),
        "bytes": bytes.len(),
    }))
}

/// Spawn the 2-second background monitor task that broadcasts `event: monitor` whenever at least 1 SSE client is connected.
pub fn spawn_monitor_loop<F>(
    monitor: Arc<MonitorService>,
    hub: EventHub,
    state_getter: F,
) -> tokio::task::JoinHandle<()>
where
    F: Fn() -> (PathBuf, Vec<Value>, Option<Value>) + Send + Sync + 'static,
{
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(Duration::from_secs(2));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            ticker.tick().await;
            if hub.client_count() == 0 {
                continue;
            }
            let (models_dir, reqs, active_native) = state_getter();
            let snap = monitor.sample_and_snapshot(&models_dir, reqs, active_native);
            hub.send("monitor", snap);
        }
    })
}
