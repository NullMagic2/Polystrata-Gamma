//! Desktop-wide sampling defaults, logit-bias normalization, history-aware DRY
//! repetition penalty calculator, and loading-engine drain helper.
//! Port of `serve/global_sampling.py` and `serve/logit_bias.py`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use strata_core::paths::xdg_config_home;
use strata_core::tokenizer::Tokenizer;

pub const DEFAULT_TEMPERATURE: f64 = 0.6;

/// Validated sampling defaults (`dry_multiplier = 0.0` out of the box when no override is active).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingDefaults {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    pub dry_multiplier: f64,
    pub dry_base: f64,
    pub dry_allowed_length: i32,
    pub dry_penalty_last_n: i32,
}

pub const DEFAULTS: SamplingDefaults = SamplingDefaults {
    temperature: Some(DEFAULT_TEMPERATURE),
    dry_multiplier: 0.0,
    dry_base: 1.75,
    dry_allowed_length: 2,
    dry_penalty_last_n: -1,
};

impl Default for SamplingDefaults {
    fn default() -> Self {
        DEFAULTS
    }
}

impl SamplingDefaults {
    pub fn to_json_map(&self) -> Map<String, Value> {
        let mut m = Map::new();
        if let Some(t) = self.temperature {
            m.insert("temperature".to_string(), json!(t));
        }
        m.insert("dry_multiplier".to_string(), json!(self.dry_multiplier));
        m.insert("dry_base".to_string(), json!(self.dry_base));
        m.insert(
            "dry_allowed_length".to_string(),
            json!(self.dry_allowed_length),
        );
        m.insert(
            "dry_penalty_last_n".to_string(),
            json!(self.dry_penalty_last_n),
        );
        m
    }
}

/// Unforgeable server-only marker carrying native DRY protocol keys (`_gamma_dry_keys`).
/// Client-supplied JSON maps cannot construct a `WireDry` value directly when going through HTTP JSON,
/// preventing arbitrary protocol key injection.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WireDry(String);

impl WireDry {
    pub(crate) fn new(keys: String) -> Self {
        Self(keys)
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Container for per-generation sampling parameters, keeping server-generated `WireDry` separate
/// from untrusted JSON fields so user payloads cannot inject raw wire keys.
#[derive(Debug, Clone, Default)]
pub struct SamplingParams {
    pub fields: Map<String, Value>,
    pub wire_dry: Option<WireDry>,
    pub normalized_logit_bias: Option<BTreeMap<i32, f64>>,
    pub hold: Option<(usize, i32)>,
}

impl SamplingParams {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_map(mut fields: Map<String, Value>) -> Self {
        // Strip any client-supplied `_gamma_dry_keys` so untrusted strings are never honored.
        fields.remove("_gamma_dry_keys");
        Self {
            fields,
            wire_dry: None,
            normalized_logit_bias: None,
            hold: None,
        }
    }

    pub fn wire_keys(&self) -> &str {
        self.wire_dry.as_ref().map(|w| w.as_str()).unwrap_or("")
    }

    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.fields.get(key).and_then(|v| {
            if v.is_boolean() {
                None
            } else {
                v.as_f64()
            }
        })
    }

    pub fn get_i64(&self, key: &str) -> Option<i64> {
        self.fields.get(key).and_then(|v| {
            if v.is_boolean() {
                None
            } else {
                v.as_i64().or_else(|| {
                    v.as_f64().and_then(|f| {
                        if f.fract() == 0.0 && f >= (i64::MIN as f64) && f <= (i64::MAX as f64) {
                            Some(f as i64)
                        } else {
                            None
                        }
                    })
                })
            }
        })
    }
}

/// Extract server-trusted native DRY wire keys from `SamplingParams`.
pub fn wire_keys(params: &SamplingParams) -> &str {
    params.wire_keys()
}

/// Format native DRY wire keys for engines advertising `INFO dry_sampling=1` (single-slot).
pub fn build_wire_dry(settings: &SamplingDefaults, breakers: &BTreeSet<i32>) -> Option<WireDry> {
    if settings.dry_multiplier <= 0.0 || settings.dry_penalty_last_n == 0 {
        return None;
    }
    let mut keys = format!(
        " dry_multiplier={} dry_base={} dry_allowed_length={} dry_penalty_last_n={}",
        format_wire_float(settings.dry_multiplier),
        format_wire_float(settings.dry_base),
        settings.dry_allowed_length,
        settings.dry_penalty_last_n
    );
    if !breakers.is_empty() {
        let joined: Vec<String> = breakers.iter().map(|b| b.to_string()).collect();
        keys.push_str(" dry_breakers=");
        keys.push_str(&joined.join(","));
    }
    Some(WireDry::new(keys))
}

fn format_wire_float(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{v:.1}")
    } else {
        format!("{v}")
    }
}

/// Validate a JSON object of sampling settings against `DEFAULTS`.
/// When `partial` is true, omitted/null keys remain unset in the returned map;
/// when `partial` is false, omitted/null keys fall back to `DEFAULTS`.
pub fn validate_map(data: &Value, partial: bool) -> Result<Map<String, Value>> {
    let Some(obj) = data.as_object() else {
        bail!("Sampling settings must be an object");
    };
    let mut result = if partial {
        Map::new()
    } else {
        DEFAULTS.to_json_map()
    };

    for key in [
        "temperature",
        "dry_multiplier",
        "dry_base",
        "dry_allowed_length",
        "dry_penalty_last_n",
    ] {
        let Some(val) = obj.get(key) else { continue };
        if val.is_null() {
            continue;
        }
        if val.is_boolean() {
            bail!("Invalid sampling setting: {key}");
        }
        let min_f = match key {
            "dry_penalty_last_n" => -1.0,
            "dry_base" => 1.0,
            _ => 0.0,
        };
        let is_int = matches!(key, "dry_allowed_length" | "dry_penalty_last_n");
        if is_int {
            let Some(iv) = val.as_i64() else {
                bail!("Invalid sampling setting: {key}");
            };
            let min_i = min_f as i64;
            if iv < min_i || iv > (i32::MAX as i64) {
                bail!("Invalid sampling setting: {key}");
            }
            result.insert(key.to_string(), json!(iv as i32));
        } else {
            let Some(fv) = val.as_f64() else {
                bail!("Invalid sampling setting: {key}");
            };
            if !fv.is_finite() || fv < min_f || fv > 3.4028234e38 {
                bail!("Invalid sampling setting: {key}");
            }
            result.insert(key.to_string(), json!(fv));
        }
    }
    Ok(result)
}

/// Validate a JSON object of sampling settings into a `SamplingDefaults` struct.
pub fn validate(data: &Value) -> Result<SamplingDefaults> {
    let m = validate_map(data, false)?;
    Ok(SamplingDefaults {
        temperature: m.get("temperature").and_then(|v| v.as_f64()),
        dry_multiplier: m
            .get("dry_multiplier")
            .and_then(|v| v.as_f64())
            .unwrap_or(DEFAULTS.dry_multiplier),
        dry_base: m
            .get("dry_base")
            .and_then(|v| v.as_f64())
            .unwrap_or(DEFAULTS.dry_base),
        dry_allowed_length: m
            .get("dry_allowed_length")
            .and_then(|v| v.as_i64())
            .unwrap_or(DEFAULTS.dry_allowed_length as i64) as i32,
        dry_penalty_last_n: m
            .get("dry_penalty_last_n")
            .and_then(|v| v.as_i64())
            .unwrap_or(DEFAULTS.dry_penalty_last_n as i64) as i32,
    })
}

/// Path to `$XDG_CONFIG_HOME/polystrata/sampling.json`.
pub fn sampling_config_path() -> PathBuf {
    xdg_config_home().join("polystrata").join("sampling.json")
}

/// Read desktop-wide sampling defaults from `$XDG_CONFIG_HOME/polystrata/sampling.json`
/// (or an explicit config root directory in tests).
/// When the file is absent or `model_temperature` is `true`, `temperature` is `None`
/// so the model card chooses the temperature based on thinking state.
pub fn read_defaults() -> Result<SamplingDefaults> {
    read_defaults_from(&sampling_config_path())
}

pub fn read_defaults_from(path: &Path) -> Result<SamplingDefaults> {
    let mut data: Value = match fs::read_to_string(path) {
        Ok(raw) => serde_json::from_str(&raw)
            .map_err(|e| anyhow::anyhow!("Invalid JSON in {}: {e}", path.display()))?,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            json!({
                "temperature": DEFAULT_TEMPERATURE,
                "dry_multiplier": 0.0,
                "dry_base": DEFAULTS.dry_base,
                "dry_allowed_length": DEFAULTS.dry_allowed_length,
                "dry_penalty_last_n": DEFAULTS.dry_penalty_last_n,
                "model_temperature": true,
            })
        }
        Err(err) => return Err(err.into()),
    };

    if let Some(obj) = data.as_object_mut() {
        for (key, min_f) in [("dry_allowed_length", 0.0), ("dry_penalty_last_n", -1.0)] {
            if let Some(val) = obj.get(key) {
                if !val.is_boolean() && val.as_i64().is_none() {
                    if let Some(fv) = val.as_f64() {
                        if fv.is_finite() && fv >= min_f && fv <= (i32::MAX as f64) {
                            let rounded = (fv + 0.5).floor() as i64;
                            obj.insert(key.to_string(), json!(rounded));
                        }
                    }
                }
            }
        }
    }

    let mut values = validate(&data)?;
    if data
        .as_object()
        .and_then(|o| o.get("model_temperature"))
        .and_then(|v| v.as_bool())
        == Some(true)
    {
        values.temperature = None;
    }
    Ok(values)
}

/// Compute single-token sequence breaker IDs (`'\n'`, `':'`, `'"'`, `'*'`) for DRY repetition penalties.
pub fn dry_breakers(tok: &Tokenizer) -> BTreeSet<i32> {
    let mut breakers = BTreeSet::new();
    for text in ["\n", ":", "\"", "*"] {
        let ids = tok.encode(text, false, &[]);
        if ids.len() == 1 {
            breakers.insert(ids[0]);
        }
    }
    breakers
}

/// Index earlier occurrences of the current suffix's final token, including overlapping matches,
/// to compute per-token DRY repetition penalties identically to `global_sampling.DryHistory`.
#[derive(Debug, Clone)]
pub struct DryHistory {
    pub tokens: Vec<i32>,
    positions: HashMap<i32, Vec<usize>>,
    base: f64,
    multiplier: f64,
    allowed: usize,
    window: i32,
    breakers: HashSet<i32>,
    segment_start: usize,
}

impl DryHistory {
    pub fn new(
        initial_tokens: &[i32],
        settings: &SamplingDefaults,
        breakers: impl IntoIterator<Item = i32>,
    ) -> Self {
        let mut hist = Self {
            tokens: Vec::with_capacity(initial_tokens.len() + 64),
            positions: HashMap::new(),
            base: settings.dry_base,
            multiplier: settings.dry_multiplier,
            allowed: settings.dry_allowed_length.max(0) as usize,
            window: settings.dry_penalty_last_n,
            breakers: breakers.into_iter().collect(),
            segment_start: 0,
        };
        for &tok in initial_tokens {
            hist.append(tok);
        }
        hist
    }

    pub fn append(&mut self, token: i32) {
        let index = self.tokens.len();
        self.tokens.push(token);
        self.positions.entry(token).or_default().push(index);
        if self.breakers.contains(&token) {
            self.segment_start = index + 1;
        }
    }

    pub fn penalties(&self) -> HashMap<i32, f64> {
        let n = self.tokens.len();
        let window_start = if self.window >= 0 {
            n.saturating_sub(self.window as usize)
        } else {
            0
        };
        let min_match = self.allowed.max(1);
        let suffix_start = self.segment_start.max(window_start);
        if self.multiplier <= 0.0
            || n.saturating_sub(suffix_start) < min_match
            || n.saturating_sub(window_start) <= min_match
        {
            return HashMap::new();
        }
        let last_tok = *self.tokens.last().unwrap();
        let Some(ends) = self.positions.get(&last_tok) else {
            return HashMap::new();
        };
        if ends.len() < 2 {
            return HashMap::new();
        }

        let target = window_start + min_match - 1;
        let lower = ends.partition_point(|&pos| pos < target);
        let mut limit = min_match;
        if self.base > 1.0 && self.multiplier < 200.0 {
            let extra = ((200.0_f64.ln() - self.multiplier.ln()) / self.base.ln()).ceil();
            if extra > 0.0 {
                limit = limit.saturating_add(extra as usize);
            }
        }

        let mut lengths: HashMap<i32, usize> = HashMap::new();
        let upper = ends.len() - 1;
        for &end in &ends[lower..upper] {
            let following = self.tokens[end + 1];
            if self.breakers.contains(&following)
                || lengths.get(&following).copied().unwrap_or(0) >= limit
            {
                continue;
            }
            let cap = (n - suffix_start)
                .min(end + 1 - window_start)
                .min(limit);
            let mut length = 1usize;
            while length < cap && self.tokens[end - length] == self.tokens[n - 1 - length] {
                length += 1;
            }
            if length >= min_match {
                let entry = lengths.entry(following).or_insert(0);
                if length > *entry {
                    *entry = length;
                }
            }
        }

        let ln_200 = 200.0_f64.ln();
        let ln_mult = self.multiplier.ln();
        let ln_base = self.base.ln();
        let allowed_f = self.allowed as f64;
        let mut out = HashMap::with_capacity(lengths.len());
        for (token, length) in lengths {
            let exp_arg = ln_200.min(ln_mult + ((length as f64) - allowed_f) * ln_base);
            out.insert(token, exp_arg.exp());
        }
        out
    }
}

/// Normalize OpenAI `{token_id: bias}` or llama.cpp `[[token_id, bias_or_false], ...]`
/// into a validated sorted map of `token_id -> bias` (`[-100.0, 100.0]`).
pub fn normalize_logit_bias(
    raw: Option<&Value>,
    vocab_size: Option<usize>,
) -> Result<BTreeMap<i32, f64>> {
    let Some(val) = raw else {
        return Ok(BTreeMap::new());
    };
    if val.is_null() {
        return Ok(BTreeMap::new());
    }
    let mut pairs: Vec<(Value, Value)> = Vec::new();
    if let Some(obj) = val.as_object() {
        for (k, v) in obj {
            pairs.push((Value::String(k.clone()), v.clone()));
        }
    } else if let Some(arr) = val.as_array() {
        for item in arr {
            let Some(pair) = item.as_array() else {
                bail!("logit_bias list entries must be [token_id, bias] pairs");
            };
            if pair.len() != 2 {
                bail!("logit_bias list entries must be [token_id, bias] pairs");
            }
            pairs.push((pair[0].clone(), pair[1].clone()));
        }
    } else {
        bail!("logit_bias must be an object mapping token IDs to biases");
    }

    if pairs.len() > 2048 {
        bail!("logit_bias supports at most 2048 tokens");
    }

    let mut out = BTreeMap::new();
    for (raw_tid, raw_bias) in pairs {
        let tid: i64 = if raw_tid.is_boolean() {
            bail!("logit_bias token ID must be an integer");
        } else if let Some(i) = raw_tid.as_i64() {
            i
        } else if let Some(s) = raw_tid.as_str() {
            let st = s.trim();
            if st.is_empty() || !st.chars().all(|c| c.is_ascii_digit() || c == '+' || c == '-') {
                bail!("logit_bias token ID must be an integer, got {raw_tid}");
            }
            st.parse::<i64>()
                .map_err(|_| anyhow::anyhow!("logit_bias token ID out of range: {raw_tid}"))?
        } else {
            bail!("logit_bias token ID must be an integer, got {raw_tid}");
        };

        if tid < 0 || tid > (i32::MAX as i64) {
            bail!("logit_bias token ID must be >= 0, got {tid}");
        }
        if let Some(vs) = vocab_size {
            if (tid as usize) >= vs {
                bail!("logit_bias token ID {tid} is outside vocabulary (0..{})", vs.saturating_sub(1));
            }
        }

        let bias: f64 = if raw_bias == Value::Bool(false) {
            -100.0
        } else if raw_bias.is_boolean() {
            bail!("logit_bias value for token {tid} must be a number or false");
        } else if let Some(f) = raw_bias.as_f64() {
            f
        } else {
            bail!("logit_bias value for token {tid} must be a number, got {raw_bias}");
        };

        if !bias.is_finite() || !(-100.0..=100.0).contains(&bias) {
            bail!("logit_bias for token {tid} must be in [-100, 100], got {bias}");
        }
        if bias != 0.0 {
            out.insert(tid as i32, bias);
        }
    }
    Ok(out)
}

/// Merge fixed `logit_bias` entries with dynamic `DryHistory::penalties()`.
/// Explicit `-100.0` bans stay `-100.0`; finite DRY penalties clamp at `-99.999`.
pub fn merge_dry_into_logit_bias(
    fixed: &BTreeMap<i32, f64>,
    dry_penalties: &HashMap<i32, f64>,
) -> BTreeMap<i32, f64> {
    let mut merged = fixed.clone();
    for (&tok, &penalty) in dry_penalties {
        if merged.get(&tok).copied() != Some(-100.0) {
            let cur = merged.get(&tok).copied().unwrap_or(0.0);
            merged.insert(tok, (-99.999_f64).max(cur - penalty));
        }
    }
    merged
}

/// Format a normalized `logit_bias` map onto the engine wire (`" logit_bias=id:val,..."`).
pub fn logit_bias_engine_key(bias: &BTreeMap<i32, f64>) -> String {
    if bias.is_empty() {
        return String::new();
    }
    let mut parts = Vec::with_capacity(bias.len());
    for (&tid, &val) in bias {
        if val != 0.0 {
            parts.push(format!("{tid}:{val:.6}"));
        }
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!(" logit_bias={}", parts.join(","))
    }
}

/// Default model-card sampling presets `(thinking_enabled, thinking_disabled)` matching `server.py`.
pub fn model_card_sampling(family: &str, thinking: bool) -> Map<String, Value> {
    let f = family.to_ascii_lowercase();
    let mut m = Map::new();
    if f.contains("nemochonk") {
        m.insert("temperature".into(), json!(1.0));
        m.insert("top_p".into(), json!(1.0));
        m.insert("min_p".into(), json!(0.005));
    } else if f.contains("muse") {
        m.insert("temperature".into(), json!(1.0));
        m.insert("top_p".into(), json!(0.95));
        m.insert("top_k".into(), json!(64));
    } else if f.contains("hy4") {
        m.insert("temperature".into(), json!(0.9));
        m.insert("top_p".into(), json!(1.0));
    } else if f.contains("qwen4") {
        m.insert("temperature".into(), json!(if thinking { 1.0 } else { 0.7 }));
        m.insert("top_p".into(), json!(if thinking { 0.95 } else { 0.8 }));
        m.insert("top_k".into(), json!(20));
        if !thinking {
            m.insert("presence_penalty".into(), json!(1.5));
        }
    } else if f.contains("qwen35") || f.contains("qwen3.6") || f.contains("qwen36") {
        m.insert("temperature".into(), json!(if thinking { 1.0 } else { 0.7 }));
        m.insert("top_p".into(), json!(if thinking { 0.95 } else { 0.8 }));
        m.insert("top_k".into(), json!(20));
        m.insert("presence_penalty".into(), json!(1.5));
    } else if f.contains("gemma4") || f.contains("gemma-4") {
        m.insert("temperature".into(), json!(1.0));
        m.insert("top_p".into(), json!(0.95));
        m.insert("top_k".into(), json!(64));
    } else if f.contains("glm5") || f.contains("glm-5") {
        m.insert("temperature".into(), json!(if thinking { 1.0 } else { 0.7 }));
        m.insert("top_p".into(), json!(0.95));
    } else if f.contains("deepseek") {
        m.insert("temperature".into(), json!(0.6));
        m.insert("top_p".into(), json!(0.95));
    } else {
        m.insert("temperature".into(), json!(if thinking { 1.0 } else { 0.7 }));
        m.insert("top_p".into(), json!(if thinking { 0.95 } else { 0.8 }));
        m.insert("top_k".into(), json!(20));
    }
    m
}

/// Remove model-card penalties when greedy decoding (`temperature <= 0`) is requested so MTP greedy drafting stays active.
pub fn strip_card_penalties_if_greedy(card: &mut Map<String, Value>, greedy: bool) {
    if greedy {
        for key in ["presence_penalty", "frequency_penalty", "repetition_penalty"] {
            card.remove(key);
        }
    }
}

/// Gracefully drain and terminate a loading or active `std::process::Child` engine:
/// writes `STOP\nQUIT\n`, closes stdin, waits up to `timeout` (default 12s), then kills and reaps.
pub fn drain_loading_engine(proc: &mut std::process::Child) {
    drain_loading_engine_timeout(proc, Duration::from_secs(12));
}

pub fn drain_loading_engine_timeout(proc: &mut std::process::Child, timeout: Duration) {
    if let Ok(Some(_)) = proc.try_wait() {
        return;
    }
    if let Some(mut stdin) = proc.stdin.take() {
        let _ = stdin.write_all(b"STOP\nQUIT\n");
        let _ = stdin.flush();
        drop(stdin);
    }
    let deadline = Instant::now() + timeout;
    loop {
        match proc.try_wait() {
            Ok(Some(_)) => return,
            Ok(None) => {
                if Instant::now() >= deadline {
                    break;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            Err(_) => break,
        }
    }
    let _ = proc.kill();
    let _ = proc.wait();
}

/// Async variant of `drain_loading_engine` for `tokio::process::Child`.
pub async fn drain_loading_engine_async(proc: &mut tokio::process::Child, timeout: Duration) {
    if let Ok(Some(_)) = proc.try_wait() {
        return;
    }
    if let Some(mut stdin) = proc.stdin.take() {
        use tokio::io::AsyncWriteExt;
        let _ = stdin.write_all(b"STOP\nQUIT\n").await;
        let _ = stdin.flush().await;
        drop(stdin);
    }
    if tokio::time::timeout(timeout, proc.wait()).await.is_err() {
        let _ = proc.kill().await;
        let _ = proc.wait().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    #[test]
    fn test_defaults_and_validation() {
        assert_eq!(DEFAULTS.dry_multiplier, 0.0);
        assert_eq!(DEFAULTS.dry_base, 1.75);
        assert_eq!(DEFAULTS.dry_allowed_length, 2);
        assert_eq!(DEFAULTS.dry_penalty_last_n, -1);

        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("polystrata/sampling.json");

        // Missing file -> temperature omitted (model_temperature=true), dry_multiplier = 0.0
        let missing = read_defaults_from(&path).unwrap();
        assert_eq!(missing.temperature, None);
        assert_eq!(missing.dry_multiplier, 0.0);

        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(
            &path,
            serde_json::to_string(&json!({
                "temperature": 0.0,
                "dry_multiplier": 0.8,
                "dry_base": 1.75,
                "dry_allowed_length": 4,
                "dry_penalty_last_n": -1
            }))
            .unwrap(),
        )
        .unwrap();
        let d1 = read_defaults_from(&path).unwrap();
        assert_eq!(d1.temperature, Some(0.0));
        assert_eq!(d1.dry_allowed_length, 4);
        assert_eq!(d1.dry_multiplier, 0.8);

        // Fractional rounding on disk
        fs::write(
            &path,
            serde_json::to_string(&json!({
                "dry_allowed_length": 2.5,
                "dry_penalty_last_n": -0.9
            }))
            .unwrap(),
        )
        .unwrap();
        let d2 = read_defaults_from(&path).unwrap();
        assert_eq!(d2.dry_allowed_length, 3);
        assert_eq!(d2.dry_penalty_last_n, -1);

        // Direct validate rejects fractional integers, booleans, negative multiplier, base < 1, last_n < -1
        assert!(validate(&json!({"dry_allowed_length": 2.5})).is_err());
        assert!(validate(&json!({"dry_multiplier": -1.0})).is_err());
        assert!(validate(&json!({"dry_base": 0.5})).is_err());
        assert!(validate(&json!({"dry_allowed_length": true})).is_err());
        assert!(validate(&json!({"dry_penalty_last_n": -2})).is_err());
    }

    #[test]
    fn test_dry_history_matches_brute_force() {
        let mut rng = StdRng::seed_from_u64(12);
        for window in [0i32, 1, 4, -1] {
            for allowed in [0i32, 1, 2, 3] {
                let settings = SamplingDefaults {
                    temperature: Some(0.6),
                    dry_multiplier: 0.8,
                    dry_base: 1.75,
                    dry_allowed_length: allowed,
                    dry_penalty_last_n: window,
                };
                let mut sequence: Vec<i32> = Vec::new();
                let mut history = DryHistory::new(&[], &settings, [0]);
                for _ in 0..120 {
                    let token = rng.gen_range(0..4);
                    sequence.push(token);
                    history.append(token);

                    let recent: &[i32] = if window < 0 {
                        &sequence
                    } else {
                        let start = sequence.len().saturating_sub(window as usize);
                        &sequence[start..]
                    };

                    let mut expected: HashMap<i32, f64> = HashMap::new();
                    let min_len = (allowed.max(1)) as usize;
                    if recent.len() > min_len {
                        for length in min_len..recent.len() {
                            let suffix = &recent[recent.len() - length..];
                            if suffix.contains(&0) {
                                break;
                            }
                            for start in 0..(recent.len() - length) {
                                let following = recent[start + length];
                                if &recent[start..start + length] == suffix && following != 0 {
                                    let pen =
                                        0.8 * 1.75_f64.powi((length as i32) - allowed);
                                    expected.insert(following, pen.min(200.0));
                                }
                            }
                        }
                    }

                    let actual = history.penalties();
                    assert_eq!(
                        actual.len(),
                        expected.len(),
                        "window={window}, allowed={allowed}, recent={recent:?}"
                    );
                    for (tok, pen) in &actual {
                        let exp = expected[tok];
                        assert!(
                            (pen - exp).abs() < 1e-9,
                            "tok={tok}: got {pen}, want {exp}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_wire_keys_unforgeable_and_logit_bias_merge() {
        let mut raw_map = Map::new();
        raw_map.insert("_gamma_dry_keys".into(), json!(" unsafe=1"));
        let mut params = SamplingParams::from_map(raw_map);
        assert_eq!(wire_keys(&params), "");

        let settings = SamplingDefaults {
            temperature: Some(0.6),
            dry_multiplier: 0.8,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_penalty_last_n: -1,
        };
        let breakers = BTreeSet::from([10, 25]);
        params.wire_dry = build_wire_dry(&settings, &breakers);
        let wk = wire_keys(&params);
        assert!(wk.contains(" dry_multiplier=0.8"));
        assert!(wk.contains(" dry_base=1.75"));
        assert!(wk.contains(" dry_allowed_length=2"));
        assert!(wk.contains(" dry_penalty_last_n=-1"));
        assert!(wk.contains(" dry_breakers=10,25"));

        // Logit bias normalization & DRY merge
        let fixed = normalize_logit_bias(Some(&json!([[3, 1.0], [5, false]])), Some(100)).unwrap();
        assert_eq!(fixed[&3], 1.0);
        assert_eq!(fixed[&5], -100.0);
        let delta = HashMap::from([(3, 1.8), (5, 20.0), (7, 200.0)]);
        let merged = merge_dry_into_logit_bias(&fixed, &delta);
        assert!((merged[&3] - (-0.8)).abs() < 1e-9);
        assert_eq!(merged[&5], -100.0);
        assert_eq!(merged[&7], -99.999);
        let wire_lb = logit_bias_engine_key(&merged);
        assert!(wire_lb.starts_with(" logit_bias=3:-0.800000,5:-100.000000,7:-99.999000"));
    }

    #[test]
    fn test_drain_loading_engine() {
        let mut child = std::process::Command::new("sh")
            .arg("-c")
            .arg("while IFS= read -r line; do [ \"$line\" = \"QUIT\" ] && exit 0; done")
            .stdin(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        drain_loading_engine_timeout(&mut child, Duration::from_secs(2));
        assert!(child.try_wait().unwrap().is_some());
    }
}
