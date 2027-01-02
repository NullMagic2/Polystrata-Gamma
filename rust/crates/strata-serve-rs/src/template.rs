//! Jinja2 chat template engine (`minijinja` + `minijinja-contrib` Python method compatibility),
//! fallback ChatML / Mistral-Tekken / Muse-Glimmer / Gemma-4 prompt formatters, PUA literal
//! control-token escaping, OpenAI / Anthropic / Responses request normalizers, `preserve_thinking`
//! policy, and `strata_prefix` (`resolve_prefix`) pin boundary calculator.
//! Port of `serve/frontend.py`, `serve/responses.py`, and `Service.resolve_prefix` in `serve/server.py`.

use std::collections::HashSet;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{bail, Result};
use minijinja::value::{Kwargs, Value as MjValue};
use minijinja::{Environment, Error as MjError, ErrorKind};
use regex::Regex;
use serde_json::{json, Map, Value};
use strata_core::tokenizer::{PromptEncoder, Tokenizer};
use thiserror::Error;

use crate::parser::ParserDialect;

pub const PREFIX_END: &str = "\u{0001}strata-prefix-end\u{0001}";
const PUA_OPEN: char = '\u{E000}';
const PUA_CLOSE: char = '\u{E001}';

#[derive(Debug, Error)]
pub enum TemplateError {
    #[error("{0}")]
    BadRequest(String),
    #[error("Template compilation or render error: {0}")]
    Internal(String),
}

/// Determine whether `preserve_thinking` is active for a model + request.
/// - Per-request override (`request_override`) takes highest priority if `Some(b)`.
/// - Explicit run-config `cfg_preserve_thinking` takes next priority if `Some(b)`.
/// - Otherwise defaults to `true` for Qwen4 (`qwen4*`) AND NemoChonk (`nemochonk*`), `false` for others.
pub fn effective_preserve_thinking(
    arch: &str,
    family: &str,
    model_name: &str,
    cfg_preserve_thinking: Option<bool>,
    request_override: Option<bool>,
) -> bool {
    if let Some(req_val) = request_override {
        return req_val;
    }
    if let Some(cfg_val) = cfg_preserve_thinking {
        return cfg_val;
    }
    is_qwen4_family(arch, family, model_name) || is_nemochonk_family(arch, family, model_name)
}

pub fn is_qwen4_family(arch: &str, family: &str, model_name: &str) -> bool {
    let a = arch.to_ascii_lowercase();
    let f = family.to_ascii_lowercase();
    let m = model_name.to_ascii_lowercase();
    a.starts_with("qwen4")
        || f.starts_with("qwen4")
        || m.starts_with("qwen4")
        || m.contains("qwen4-")
}

pub fn is_nemochonk_family(arch: &str, family: &str, model_name: &str) -> bool {
    let a = arch.to_ascii_lowercase();
    let f = family.to_ascii_lowercase();
    let m = model_name.to_ascii_lowercase();
    a == "nemochonk"
        || a.starts_with("nemochonk")
        || f.starts_with("nemochonk")
        || m.contains("nemochonk")
}

/// Rewrite Hugging Face `{% generation %}` / `{% endgeneration %}` blocks (used in LFM2 templates)
/// into standard Jinja `{% if true %}` / `{% endif %}`.
fn preprocess_jinja_source(src: &str) -> String {
    let re_end = Regex::new(r"(\{%-?\s*)endgeneration(\s*-?%\})").unwrap();
    let s1 = re_end.replace_all(src, "${1}endif${2}");
    let re_open = Regex::new(r"(\{%-?\s*)generation(\s*-?%\})").unwrap();
    re_open.replace_all(&s1, "${1}if true${2}").into_owned()
}

fn sort_json_value(v: &Value) -> Value {
    match v {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut sorted = Map::with_capacity(map.len());
            for k in keys {
                sorted.insert(k.clone(), sort_json_value(&map[k]));
            }
            Value::Object(sorted)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(sort_json_value).collect()),
        other => other.clone(),
    }
}

fn escape_non_ascii_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_ascii() {
            out.push(ch);
        } else {
            let mut buf = [0u16; 2];
            for u in ch.encode_utf16(&mut buf) {
                out.push_str(&format!("\\u{u:04x}"));
            }
        }
    }
    out
}

/// Custom `tojson` filter compatible with Python `json.dumps` kwargs used in Hugging Face templates
/// (`ensure_ascii`, `indent`, `sort_keys`, `separators`).
fn filter_tojson(val: MjValue, kwargs: Kwargs) -> Result<String, MjError> {
    let ensure_ascii: Option<bool> = kwargs.get("ensure_ascii").ok().flatten();
    let indent: Option<usize> = kwargs.get("indent").ok().flatten();
    let sort_keys: Option<bool> = kwargs.get("sort_keys").ok().flatten();
    let _separators: Option<MjValue> = kwargs.get("separators").ok().flatten();
    // Ignore any extra kwargs gracefully without failing template execution.

    let mut json_val: Value = serde_json::to_value(&val).map_err(|e| {
        MjError::new(
            ErrorKind::InvalidOperation,
            format!("tojson serialization failed: {e}"),
        )
    })?;
    if sort_keys == Some(true) {
        json_val = sort_json_value(&json_val);
    }

    let rendered = match indent {
        Some(n) if n > 0 => {
            let pad = vec![b' '; n];
            let mut buf = Vec::new();
            let formatter = serde_json::ser::PrettyFormatter::with_indent(&pad);
            let mut ser = serde_json::Serializer::with_formatter(&mut buf, formatter);
            use serde::Serialize;
            json_val.serialize(&mut ser).map_err(|e| {
                MjError::new(ErrorKind::InvalidOperation, format!("tojson failed: {e}"))
            })?;
            String::from_utf8(buf).unwrap_or_default()
        }
        _ => serde_json::to_string(&json_val).map_err(|e| {
            MjError::new(ErrorKind::InvalidOperation, format!("tojson failed: {e}"))
        })?,
    };

    if ensure_ascii == Some(true) {
        Ok(escape_non_ascii_json(&rendered))
    } else {
        Ok(rendered)
    }
}

fn filter_from_json(val: &str) -> Result<MjValue, MjError> {
    let parsed: Value = serde_json::from_str(val).map_err(|e| {
        MjError::new(
            ErrorKind::InvalidOperation,
            format!("from_json failed: {e}"),
        )
    })?;
    Ok(MjValue::from_serialize(&parsed))
}

fn fn_raise_exception(msg: String) -> Result<MjValue, MjError> {
    Err(MjError::new(
        ErrorKind::InvalidOperation,
        format!("TemplateRequestError: {msg}"),
    ))
}

fn fn_strftime_now(fmt: String) -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let days = secs.div_euclid(86_400);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = if m <= 2 { y + 1 } else { y };
    let month_short = match m {
        1 => "Jan",
        2 => "Feb",
        3 => "Mar",
        4 => "Apr",
        5 => "May",
        6 => "Jun",
        7 => "Jul",
        8 => "Aug",
        9 => "Sep",
        10 => "Oct",
        11 => "Nov",
        _ => "Dec",
    };
    fmt.replace("%Y", &format!("{year:04}"))
        .replace("%m", &format!("{m:02}"))
        .replace("%d", &format!("{d:02}"))
        .replace("%b", month_short)
        .replace("%B", month_short)
}

fn build_jinja_env(template_src: Option<&str>) -> Result<(Environment<'static>, bool)> {
    let mut env = Environment::new();
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.set_recursion_limit(512);
    minijinja_contrib::add_to_environment(&mut env);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_filter("tojson", filter_tojson);
    env.add_filter("from_json", filter_from_json);
    env.add_function("raise_exception", fn_raise_exception);
    env.add_function("strftime_now", fn_strftime_now);

    if let Some(raw) = template_src {
        if !raw.trim().is_empty() {
            let processed = preprocess_jinja_source(raw);
            if env.add_template_owned("chat".to_string(), processed).is_ok() {
                return Ok((env, true));
            }
        }
    }
    Ok((env, false))
}

/// Compiled `ChatTemplate` supporting `minijinja` + `pycompat` rendering with automatic dialect fallback.
pub struct ChatTemplate {
    env: Environment<'static>,
    has_jinja: bool,
    pub source: String,
    pub dialect: ParserDialect,
    pub compact_think: bool,
    pub is_qwen4: bool,
    pub is_nemochonk: bool,
    pub is_muse: bool,
}

impl ChatTemplate {
    pub fn new(template_src: Option<&str>, arch: &str, family: &str, model_name: &str) -> Self {
        let src_str = template_src.unwrap_or("").to_string();
        let dialect = ParserDialect::from_meta(arch, family, model_name, &src_str);
        let (env, has_jinja) = build_jinja_env(template_src).unwrap_or_else(|_| {
            let e = Environment::new();
            (e, false)
        });
        let is_nemochonk = dialect == ParserDialect::NemoChonk
            || is_nemochonk_family(arch, family, model_name);
        let is_muse = dialect == ParserDialect::MuseGlimmer;
        let mut tpl = Self {
            env,
            has_jinja,
            source: src_str,
            dialect,
            compact_think: false,
            is_qwen4: is_qwen4_family(arch, family, model_name),
            is_nemochonk,
            is_muse,
        };
        tpl.compact_think = tpl.probe_compact_think();
        if tpl.compact_think && !tpl.is_qwen4 {
            tpl.is_qwen4 = tpl.probe_qwen4_effort();
        }
        tpl
    }

    pub fn from_file_or_fallback(
        path: Option<&Path>,
        fallback_src: Option<&str>,
        arch: &str,
        family: &str,
        model_name: &str,
    ) -> Self {
        let file_src = path.and_then(|p| std::fs::read_to_string(p).ok());
        let chosen = file_src.as_deref().or(fallback_src);
        Self::new(chosen, arch, family, model_name)
    }

    fn probe_compact_think(&self) -> bool {
        if !self.has_jinja {
            return self.is_qwen4;
        }
        let msgs = vec![json!({"role": "user", "content": "x"})];
        let mut kw = Map::new();
        kw.insert("enable_thinking".into(), json!(false));
        self.render(&msgs, None, true, &kw)
            .map(|s| s.ends_with("<think></think>"))
            .unwrap_or(self.is_qwen4)
    }

    fn probe_qwen4_effort(&self) -> bool {
        if !self.has_jinja {
            return false;
        }
        let msgs = vec![json!({"role": "user", "content": "x"})];
        let mut kw = Map::new();
        kw.insert("reasoning_effort".into(), json!("off"));
        self.render(&msgs, None, true, &kw)
            .map(|s| s.ends_with("<think></think>"))
            .unwrap_or(false)
    }

    /// Detect template capabilities (`supports_tools`, `supports_tool_calls`, `supports_system_role`,
    /// `supports_parallel_tool_calls`, `supports_preserve_reasoning`) for `/props` and `/v1/status`.
    pub fn capabilities(&self) -> Map<String, Value> {
        let user = json!({"role": "user", "content": "strata_caps_user"});
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "strata_caps_call_0",
                "description": "strata_caps_description",
                "parameters": {
                    "type": "object",
                    "properties": { "arg": { "type": "string" } }
                }
            }
        })];
        let kw = Map::new();
        let tool_prompt = self
            .render(&[user.clone()], Some(&tools), true, &kw)
            .unwrap_or_default();
        let sys_prompt = self
            .render(
                &[
                    json!({"role": "system", "content": "strata_caps_system"}),
                    user.clone(),
                ],
                None,
                true,
                &kw,
            )
            .unwrap_or_default();
        let mut hist_kw = Map::new();
        hist_kw.insert("preserve_thinking".into(), json!(true));
        let hist_prompt = self
            .render(
                &[
                    user.clone(),
                    json!({
                        "role": "assistant",
                        "content": "strata_caps_answer",
                        "reasoning_content": "strata_caps_reasoning"
                    }),
                    user,
                ],
                None,
                true,
                &hist_kw,
            )
            .unwrap_or_default();

        let supports_tools = tool_prompt.contains("strata_caps_call_0");
        let mut m = Map::new();
        m.insert("supports_tools".into(), json!(supports_tools));
        m.insert("supports_tool_calls".into(), json!(supports_tools));
        m.insert(
            "supports_system_role".into(),
            json!(sys_prompt.contains("strata_caps_system")),
        );
        m.insert("supports_parallel_tool_calls".into(), json!(supports_tools));
        m.insert(
            "supports_preserve_reasoning".into(),
            json!(hist_prompt.contains("strata_caps_reasoning")),
        );
        m
    }

    /// Render normalized `messages`, `tools`, and `kwargs` into the raw prompt string.
    pub fn render(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        add_generation_prompt: bool,
        kwargs: &Map<String, Value>,
    ) -> Result<String, TemplateError> {
        self.render_with_tokenizer(messages, tools, add_generation_prompt, kwargs, None)
    }

    fn render_with_tokenizer(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        add_generation_prompt: bool,
        kwargs: &Map<String, Value>,
        tokenizer: Option<&Tokenizer>,
    ) -> Result<String, TemplateError> {
        let mut msgs = filter_empty_assistant_turns(messages);
        if self.compact_think {
            msgs = split_inline_think(&msgs);
        }
        let preserve = kwargs
            .get("preserve_thinking")
            .and_then(|v| v.as_bool())
            .unwrap_or(self.is_qwen4 || self.is_nemochonk);
        if !preserve {
            msgs = strip_prior_turn_reasoning(&msgs);
        }

        let mut kw = kwargs.clone();
        if !self.source.contains("response_format") {
            kw.remove("response_format");
        }
        if self.is_muse {
            if kw.get("enable_thinking") == Some(&Value::Bool(false))
                && !kw.contains_key("reasoning_effort")
            {
                kw.insert("reasoning_effort".into(), json!("low"));
            }
            if let Some(eff) = kw.get("reasoning_effort").and_then(|v| v.as_str()) {
                let mapped = map_muse_effort(eff);
                kw.insert("reasoning_effort".into(), json!(mapped));
            }
        } else if self.is_nemochonk {
            let enabled = kw
                .get("enable_thinking")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let raw_eff = if enabled {
                kw.get("reasoning_effort")
                    .and_then(|v| v.as_str())
                    .unwrap_or("low")
            } else {
                "low"
            };
            kw.insert("reasoning_effort".into(), json!(map_nemo_effort(raw_eff)));
        } else if self.is_qwen4 {
            if kw.get("reasoning_effort").and_then(|v| v.as_str()) == Some("medium") {
                kw.insert("reasoning_effort".into(), json!("high"));
            }
        }

        let normalized_tools: Option<Vec<Value>> = tools.and_then(|list| {
            if list.is_empty() {
                None
            } else {
                Some(
                    list.iter()
                        .map(|t| {
                            if t.get("function").is_some() {
                                t.clone()
                            } else {
                                json!({"type": "function", "function": t})
                            }
                        })
                        .collect(),
                )
            }
        });

        // If NemoChonk GGUF shipped only `[INST]` without `[AVAILABLE_TOOLS]` and tools are active, use NemoChonk fallback
        if self.is_nemochonk
            && self.has_jinja
            && (!self.source.contains("[AVAILABLE_TOOLS]")
                || !self.source.contains("[TOOL_CALLS]"))
            && (normalized_tools.is_some()
                || msgs.iter().any(|m| {
                    m.get("tool_calls").is_some()
                        || m.get("role").and_then(|r| r.as_str()) == Some("tool")
                }))
        {
            return Ok(render_fallback_nemochonk(
                &msgs,
                normalized_tools.as_deref(),
                add_generation_prompt,
                &kw,
            ));
        }

        let expected_images = collect_message_images(&msgs).len();
        let img_placeholder =
            resolve_image_placeholder(self.dialect, &self.source, tokenizer);

        if self.has_jinja {
            if let Ok(tpl) = self.env.get_template("chat") {
                let render_attempt = |attempt_msgs: Vec<Value>| -> Result<Option<String>, TemplateError> {
                    let mut ctx = Map::new();
                    ctx.insert("messages".into(), Value::Array(attempt_msgs));
                    if let Some(ref tl) = normalized_tools {
                        ctx.insert("tools".into(), Value::Array(tl.clone()));
                    } else {
                        ctx.insert("tools".into(), Value::Null);
                    }
                    ctx.insert(
                        "add_generation_prompt".into(),
                        Value::Bool(add_generation_prompt),
                    );
                    ctx.insert("bos_token".into(), json!(self.default_bos_token()));
                    ctx.insert("eos_token".into(), json!(self.default_eos_token()));
                    for (k, v) in &kw {
                        ctx.insert(k.clone(), v.clone());
                    }

                    match tpl.render(MjValue::from_serialize(&ctx)) {
                        Ok(rendered) => Ok(Some(rendered)),
                        Err(err) => {
                            let msg = err.to_string();
                            if msg.contains("TemplateRequestError:") {
                                let clean = msg
                                    .split("TemplateRequestError:")
                                    .nth(1)
                                    .unwrap_or(&msg)
                                    .trim()
                                    .to_string();
                                return Err(TemplateError::BadRequest(clean));
                            }
                            Ok(None)
                        }
                    }
                };

                if expected_images == 0 {
                    if let Some(rendered) = render_attempt(msgs.clone())? {
                        return Ok(rendered);
                    }
                } else {
                    let template_handles_images = self.source.contains("<|image_pad|>")
                        || self.source.contains("<|image|>")
                        || self.source.contains("<|image_soft_token|>")
                        || self.source.contains("[IMG]");
                    if template_handles_images {
                        if let Some(rendered) =
                            render_attempt(enrich_jinja_image_parts(&msgs))?
                        {
                            if count_unmarked_image_markers(&rendered) == expected_images {
                                return Ok(rendered);
                            }
                        }
                    }
                    // Flatten multimodal content arrays into strings containing the exact model
                    // image placeholder (after PUA literal protection has already wrapped user text)
                    // so text-only or quirky GGUF Jinja templates still emit all image placeholders.
                    if let Some(rendered) =
                        render_attempt(flatten_message_images(&msgs, &img_placeholder))?
                    {
                        if count_unmarked_image_markers(&rendered) == expected_images {
                            return Ok(rendered);
                        }
                    }
                }
            }
        }

        let fallback_msgs = if expected_images > 0 {
            flatten_message_images(&msgs, &img_placeholder)
        } else {
            msgs
        };
        Ok(self.render_fallback(
            &fallback_msgs,
            normalized_tools.as_deref(),
            add_generation_prompt,
            &kw,
        ))
    }

    fn default_bos_token(&self) -> &'static str {
        match self.dialect {
            ParserDialect::NemoChonk => "<s>",
            ParserDialect::MuseGlimmer => "<|begin_of_text|>",
            ParserDialect::Gemma4 => "<bos>",
            _ => "",
        }
    }

    fn default_eos_token(&self) -> &'static str {
        match self.dialect {
            ParserDialect::NemoChonk => "</s>",
            ParserDialect::MuseGlimmer => "<|eot|>",
            ParserDialect::Gemma4 => "<turn|>",
            _ => "<|im_end|>",
        }
    }

    fn render_fallback(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        add_generation_prompt: bool,
        kwargs: &Map<String, Value>,
    ) -> String {
        match self.dialect {
            ParserDialect::NemoChonk => {
                render_fallback_nemochonk(messages, tools, add_generation_prompt, kwargs)
            }
            ParserDialect::MuseGlimmer => {
                render_fallback_muse(messages, tools, add_generation_prompt, kwargs)
            }
            ParserDialect::Gemma4 => {
                render_fallback_gemma4(messages, tools, add_generation_prompt, kwargs)
            }
            _ => render_fallback_chatml(
                messages,
                tools,
                add_generation_prompt,
                kwargs,
                self.compact_think,
            ),
        }
    }

    /// Render and tokenize a conversation while protecting user/system/tool literal control tags
    /// from injecting special tokens. Returns `(token_ids, prompt_already_closed_thinking)`.
    pub fn encode_prompt(
        &self,
        tokenizer: &Tokenizer,
        encoder: Option<&PromptEncoder>,
        messages: &[Value],
        tools: Option<&[Value]>,
        kwargs: &Map<String, Value>,
        store: bool,
    ) -> Result<(Vec<i32>, bool), TemplateError> {
        let literals = collect_protected_literals(tokenizer);
        let (marked_msgs, marked_tools, changed) =
            mark_literals_in_payload(messages, tools, &literals);
        let rendered = self.render_with_tokenizer(
            &marked_msgs,
            marked_tools.as_deref(),
            true,
            kwargs,
            Some(tokenizer),
        )?;
        let (clean_prompt, plain_spans) = if changed {
            unmark_literals(&rendered)
        } else {
            (rendered, Vec::new())
        };
        let rtrimmed = clean_prompt.trim_end();
        let closed = rtrimmed.ends_with("</think>")
            || rtrimmed.ends_with("[/THINK]")
            || rtrimmed.ends_with("<|end_of_thought|>")
            || rtrimmed.ends_with("<channel|>");

        let ids = if let Some(enc) = encoder {
            enc.encode(tokenizer, &clean_prompt, &plain_spans, store)
        } else {
            tokenizer.encode(&clean_prompt, true, &plain_spans)
        };
        Ok((ids, closed))
    }

    /// Resolve `strata_prefix` (`{"messages": K}`, `{"tokens": N}`, or `{"message": I, "chars": N}`)
    /// into `Option<usize>` (`pin=N`), returning `Err(TemplateError::BadRequest)` on malformed shapes.
    pub fn resolve_prefix(
        &self,
        spec: &Value,
        tokenizer: &Tokenizer,
        messages: &[Value],
        tools: Option<&[Value]>,
        kwargs: &Map<String, Value>,
        full_ids: &[i32],
        has_images: bool,
    ) -> Result<Option<usize>, TemplateError> {
        let Some(obj) = spec.as_object() else {
            return Err(TemplateError::BadRequest(
                "strata_prefix: expected {\"messages\": K}, {\"message\": I, \"chars\": N} or {\"tokens\": N}"
                    .to_string(),
            ));
        };
        let valid_shape = match obj.len() {
            1 => obj.contains_key("messages") || obj.contains_key("tokens"),
            2 => obj.contains_key("message") && obj.contains_key("chars"),
            _ => false,
        };
        if !valid_shape {
            return Err(TemplateError::BadRequest(
                "strata_prefix: expected {\"messages\": K}, {\"message\": I, \"chars\": N} or {\"tokens\": N}"
                    .to_string(),
            ));
        }
        for (k, v) in obj {
            let min_val = if k == "message" { 0i64 } else { 1i64 };
            if v.is_boolean() || v.as_i64().map(|n| n < min_val).unwrap_or(true) {
                return Err(TemplateError::BadRequest(format!(
                    "strata_prefix.{k}: expected an integer >= {min_val}"
                )));
            }
        }
        if has_images || full_ids.len() < 2 {
            return Ok(None);
        }

        let n = if let Some(tok_n) = obj.get("tokens").and_then(|v| v.as_u64()) {
            tok_n as usize
        } else if let Some(msg_k) = obj.get("messages").and_then(|v| v.as_u64()) {
            let k = msg_k as usize;
            if k >= messages.len() {
                return Ok(None);
            }
            let Some(head_ids) =
                self.encode_head_prefix(tokenizer, &messages[..k], tools, kwargs)
            else {
                return Ok(None);
            };
            lcp_len(&head_ids, full_ids)
        } else {
            let idx = obj["message"].as_u64().unwrap() as usize;
            let chars = obj["chars"].as_u64().unwrap() as usize;
            if idx >= messages.len() {
                return Ok(None);
            }
            let Some(text) = messages[idx].get("content").and_then(|v| v.as_str()) else {
                return Ok(None);
            };
            let total_chars = text.chars().count();
            if chars > total_chars {
                return Ok(None);
            }
            let byte_cut = text
                .char_indices()
                .nth(chars)
                .map(|(b, _)| b)
                .unwrap_or(text.len());
            let mut cut_msg = messages[idx].clone();
            if let Some(m_obj) = cut_msg.as_object_mut() {
                m_obj.insert(
                    "content".into(),
                    Value::String(format!("{}{PREFIX_END}", &text[..byte_cut])),
                );
            }
            let mut head_msgs = messages[..idx].to_vec();
            head_msgs.push(cut_msg);
            let Some(head_ids) =
                self.encode_head_prefix(tokenizer, &head_msgs, tools, kwargs)
            else {
                return Ok(None);
            };
            lcp_len(&head_ids, full_ids)
        };

        if n < 1 || n >= full_ids.len() - 1 {
            Ok(None)
        } else {
            Ok(Some(n))
        }
    }

    fn encode_head_prefix(
        &self,
        tokenizer: &Tokenizer,
        head_msgs: &[Value],
        tools: Option<&[Value]>,
        kwargs: &Map<String, Value>,
    ) -> Option<Vec<i32>> {
        let literals = collect_protected_literals(tokenizer);
        let (marked_msgs, marked_tools, changed) =
            mark_literals_in_payload(head_msgs, tools, &literals);
        let mut rendered = self
            .render(&marked_msgs, marked_tools.as_deref(), false, kwargs)
            .ok()?;
        if let Some(cut) = rendered.find(PREFIX_END) {
            rendered.truncate(cut);
        }
        let (clean, plain) = if changed {
            unmark_literals(&rendered)
        } else {
            (rendered, Vec::new())
        };
        Some(tokenizer.encode(&clean, true, &plain))
    }
}

impl ParserDialect {
    fn from_meta(arch: &str, family: &str, model_name: &str, template_src: &str) -> Self {
        let combined = format!("{family} {model_name}");
        crate::parser::ParserConfig::detect_dialect(arch, combined.trim(), template_src)
    }
}

fn lcp_len(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

// ============================================================================
// Fallback Prompt Formatters (ChatML, NemoChonk/Tekken, Muse-Glimmer, Gemma-4)
// ============================================================================

fn resolve_image_placeholder(
    dialect: ParserDialect,
    template_src: &str,
    tokenizer: Option<&Tokenizer>,
) -> String {
    let has_tok = |s: &str| -> bool {
        tokenizer
            .map(|t| t.encode(s, true, &[]).len() == 1)
            .unwrap_or(false)
    };
    if tokenizer.is_some() {
        if (dialect == ParserDialect::NemoChonk || template_src.contains("[IMG]")) && has_tok("[IMG]")
        {
            return "[IMG]".to_string();
        }
        if matches!(dialect, ParserDialect::Gemma4 | ParserDialect::MuseGlimmer) {
            if has_tok("<|image|>") {
                if has_tok("<|image_start|>") && has_tok("<|image_end|>") {
                    return "<|image_start|><|image|><|image_end|>".to_string();
                }
                return "<|image|>".to_string();
            }
            if has_tok("<|image_soft_token|>") {
                return "<|image_soft_token|>".to_string();
            }
        }
        if has_tok("<|image_pad|>") {
            if has_tok("<|vision_start|>") && has_tok("<|vision_end|>") {
                return "<|vision_start|><|image_pad|><|vision_end|>".to_string();
            }
            return "<|image_pad|>".to_string();
        }
        if has_tok("<|image|>") {
            if has_tok("<|image_start|>") && has_tok("<|image_end|>") {
                return "<|image_start|><|image|><|image_end|>".to_string();
            }
            return "<|image|>".to_string();
        }
        if has_tok("<|image_soft_token|>") {
            return "<|image_soft_token|>".to_string();
        }
        if has_tok("[IMG]") {
            return "[IMG]".to_string();
        }
    }
    if template_src.contains("<|vision_start|>") && template_src.contains("<|image_pad|>") {
        "<|vision_start|><|image_pad|><|vision_end|>".to_string()
    } else if template_src.contains("<|image_pad|>") {
        "<|image_pad|>".to_string()
    } else if template_src.contains("[IMG]") || dialect == ParserDialect::NemoChonk {
        "[IMG]".to_string()
    } else if template_src.contains("<|image_soft_token|>") {
        "<|image_soft_token|>".to_string()
    } else if template_src.contains("<|image|>")
        || matches!(dialect, ParserDialect::Gemma4 | ParserDialect::MuseGlimmer)
    {
        "<|image|>".to_string()
    } else {
        "<|vision_start|><|image_pad|><|vision_end|>".to_string()
    }
}

fn enrich_jinja_image_parts(messages: &[Value]) -> Vec<Value> {
    messages
        .iter()
        .map(|m| {
            let Some(obj) = m.as_object() else {
                return m.clone();
            };
            let Some(arr) = obj.get("content").and_then(|v| v.as_array()) else {
                return m.clone();
            };
            let mut out_obj = obj.clone();
            let enriched: Vec<Value> = arr
                .iter()
                .map(|part| {
                    let Some(pobj) = part.as_object() else {
                        return part.clone();
                    };
                    if pobj.get("type").and_then(|v| v.as_str()) == Some("image") {
                        let mut p = pobj.clone();
                        if let Some(src) = p.get("source").and_then(|v| v.as_str()).map(String::from)
                        {
                            p.entry("image").or_insert_with(|| json!(src));
                            p.entry("image_url").or_insert_with(|| json!({ "url": src }));
                        }
                        Value::Object(p)
                    } else {
                        part.clone()
                    }
                })
                .collect();
            out_obj.insert("content".to_string(), Value::Array(enriched));
            Value::Object(out_obj)
        })
        .collect()
}

fn flatten_message_images(messages: &[Value], placeholder: &str) -> Vec<Value> {
    messages
        .iter()
        .map(|m| {
            let Some(obj) = m.as_object() else {
                return m.clone();
            };
            if !obj.get("content").map(|v| v.is_array()).unwrap_or(false) {
                return m.clone();
            }
            let mut out_obj = obj.clone();
            let text = content_as_prompt_text(obj.get("content"), placeholder);
            out_obj.insert("content".to_string(), Value::String(text));
            Value::Object(out_obj)
        })
        .collect()
}

fn count_unmarked_image_markers(rendered: &str) -> usize {
    const MARKERS: [&str; 4] = ["<|image_pad|>", "<|image|>", "<|image_soft_token|>", "[IMG]"];
    let mut count = 0usize;
    let mut pos = 0usize;
    let mut inside_pua = false;
    while pos < rendered.len() {
        let ch = rendered[pos..].chars().next().unwrap();
        if ch == PUA_OPEN {
            inside_pua = true;
            pos += ch.len_utf8();
            continue;
        }
        if ch == PUA_CLOSE {
            inside_pua = false;
            pos += ch.len_utf8();
            continue;
        }
        if !inside_pua {
            if let Some(m) = MARKERS.iter().find(|&&m| rendered[pos..].starts_with(m)) {
                count += 1;
                pos += m.len();
                continue;
            }
        }
        pos += ch.len_utf8();
    }
    count
}

fn content_as_prompt_text(content: Option<&Value>, img_placeholder: &str) -> String {
    let Some(val) = content else {
        return String::new();
    };
    match val {
        Value::String(s) => s.clone(),
        Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                if let Some(obj) = p.as_object() {
                    match obj.get("type").and_then(|v| v.as_str()) {
                        Some("image") | Some("image_url") | Some("input_image") => {
                            out.push_str(img_placeholder);
                        }
                        _ => {
                            if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
                                out.push_str(t);
                            }
                        }
                    }
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn render_fallback_chatml(
    messages: &[Value],
    tools: Option<&[Value]>,
    add_generation_prompt: bool,
    kwargs: &Map<String, Value>,
    compact_think: bool,
) -> String {
    let mut out = String::new();
    let has_system = messages
        .first()
        .and_then(|m| m.get("role"))
        .and_then(|r| r.as_str())
        == Some("system");

    if let Some(tl) = tools {
        if !tl.is_empty() && !has_system {
            out.push_str("<|im_start|>system\n");
            append_chatml_tools_preamble(&mut out, tl);
            out.push_str("<|im_end|>\n");
        }
    }

    for (idx, msg) in messages.iter().enumerate() {
        let role = msg
            .get("role")
            .and_then(|r| r.as_str())
            .unwrap_or("user");
        let text = content_as_prompt_text(
            msg.get("content"),
            "<|vision_start|><|image_pad|><|vision_end|>",
        );
        match role {
            "system" => {
                out.push_str("<|im_start|>system\n");
                out.push_str(&text);
                if idx == 0 {
                    if let Some(tl) = tools {
                        if !tl.is_empty() {
                            if !text.is_empty() {
                                out.push_str("\n\n");
                            }
                            append_chatml_tools_preamble(&mut out, tl);
                        }
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "user" => {
                out.push_str("<|im_start|>user\n");
                out.push_str(&text);
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                out.push_str("<|im_start|>assistant\n");
                if let Some(rc) = msg.get("reasoning_content").and_then(|v| v.as_str()) {
                    if !rc.is_empty() {
                        if compact_think {
                            out.push_str("<think>");
                            out.push_str(rc);
                            out.push_str("</think>");
                        } else {
                            out.push_str("<think>\n");
                            out.push_str(rc);
                            out.push_str("\n</think>\n\n");
                        }
                    }
                }
                out.push_str(&text);
                if let Some(calls) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                    for call in calls {
                        if let Some(fn_obj) = call.get("function").and_then(|v| v.as_object()) {
                            let name = fn_obj
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("");
                            let args = fn_obj.get("arguments").cloned().unwrap_or_else(|| json!({}));
                            let args_obj = match args {
                                Value::String(s) => {
                                    serde_json::from_str(&s).unwrap_or_else(|_| json!({}))
                                }
                                other => other,
                            };
                            if !text.is_empty() && !out.ends_with('\n') {
                                out.push('\n');
                            }
                            out.push_str("<tool_call>\n");
                            out.push_str(
                                &serde_json::to_string(
                                    &json!({"name": name, "arguments": args_obj}),
                                )
                                .unwrap_or_default(),
                            );
                            out.push_str("\n</tool_call>");
                        }
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                out.push_str("<|im_start|>user\n<tool_response>\n");
                out.push_str(&text);
                out.push_str("\n</tool_response><|im_end|>\n");
            }
            other => {
                out.push_str("<|im_start|>");
                out.push_str(other);
                out.push('\n');
                out.push_str(&text);
                out.push_str("<|im_end|>\n");
            }
        }
    }

    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
        let off = kwargs.get("enable_thinking") == Some(&Value::Bool(false))
            || matches!(
                kwargs.get("reasoning_effort").and_then(|v| v.as_str()),
                Some("off") | Some("none")
            );
        if off {
            if compact_think {
                out.push_str("<think></think>");
            } else {
                out.push_str("<think>\n\n</think>\n\n");
            }
        } else {
            out.push_str("<think>\n");
        }
    }
    out
}

fn append_chatml_tools_preamble(out: &mut String, tools: &[Value]) {
    out.push_str("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
    for t in tools {
        out.push('\n');
        out.push_str(&serde_json::to_string(t).unwrap_or_default());
    }
    out.push_str("\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
}

fn render_fallback_nemochonk(
    messages: &[Value],
    tools: Option<&[Value]>,
    add_generation_prompt: bool,
    kwargs: &Map<String, Value>,
) -> String {
    let mut out = String::from("<s>");
    let mut sys_parts = Vec::new();
    for m in messages {
        if m.get("role").and_then(|r| r.as_str()) == Some("system") {
            let t = content_as_prompt_text(m.get("content"), "[IMG]");
            if !t.is_empty() {
                sys_parts.push(t);
            }
        }
    }
    if !sys_parts.is_empty() {
        out.push_str("[SYSTEM_PROMPT]");
        out.push_str(&sys_parts.join("\n\n"));
        out.push_str("[/SYSTEM_PROMPT]");
    }
    let effort = kwargs
        .get("reasoning_effort")
        .and_then(|v| v.as_str())
        .unwrap_or("low");
    out.push_str(&format!(
        "[MODEL_SETTINGS]{{\"reasoning_effort\": \"{effort}\"}}[/MODEL_SETTINGS]"
    ));
    if let Some(tl) = tools {
        if !tl.is_empty() {
            out.push_str("[AVAILABLE_TOOLS]");
            out.push_str(&serde_json::to_string(tl).unwrap_or_else(|_| "[]".into()));
            out.push_str("[/AVAILABLE_TOOLS]");
        }
    }
    for m in messages {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        if role == "system" {
            continue;
        }
        let text = content_as_prompt_text(m.get("content"), "[IMG]");
        match role {
            "user" => {
                out.push_str("[INST]");
                out.push_str(&text);
                out.push_str("[/INST]");
            }
            "assistant" => {
                if let Some(rc) = m.get("reasoning_content").and_then(|v| v.as_str()) {
                    if !rc.is_empty() {
                        out.push_str("[THINK]");
                        out.push_str(rc);
                        out.push_str("[/THINK]");
                    }
                }
                out.push_str(&text);
                if let Some(calls) = m.get("tool_calls").and_then(|v| v.as_array()) {
                    for call in calls {
                        if let Some(fn_obj) = call.get("function").and_then(|v| v.as_object()) {
                            let name = fn_obj
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("");
                            let args = fn_obj.get("arguments").cloned().unwrap_or_else(|| json!({}));
                            let args_s = match args {
                                Value::String(s) => s,
                                other => serde_json::to_string(&other).unwrap_or_else(|_| "{}".into()),
                            };
                            out.push_str("[TOOL_CALLS]");
                            out.push_str(name);
                            out.push_str("[ARGS]");
                            out.push_str(&args_s);
                        }
                    }
                }
                out.push_str("</s>");
            }
            "tool" => {
                out.push_str("[TOOL_RESULTS]");
                out.push_str(&text);
                out.push_str("[/TOOL_RESULTS]");
            }
            _ => {}
        }
    }
    let _ = add_generation_prompt;
    out
}

fn render_fallback_muse(
    messages: &[Value],
    tools: Option<&[Value]>,
    add_generation_prompt: bool,
    kwargs: &Map<String, Value>,
) -> String {
    let mut out = String::from("<|begin_of_text|>");
    if let Some(tl) = tools {
        if !tl.is_empty() {
            out.push_str("<|start|>system<|message|><atem:tools>\n");
            out.push_str(&serde_json::to_string(tl).unwrap_or_default());
            out.push_str("\n</atem:tools><|eot|>");
        }
    }
    for m in messages {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        let text = content_as_prompt_text(m.get("content"), "<|image|>");
        match role {
            "system" | "user" => {
                out.push_str("<|start|>");
                out.push_str(role);
                out.push_str("<|message|>");
                out.push_str(&text);
                out.push_str("<|eot|>");
            }
            "assistant" => {
                if let Some(rc) = m.get("reasoning_content").and_then(|v| v.as_str()) {
                    if !rc.is_empty() {
                        out.push_str("<|start|>assistant to=self<|message|>");
                        out.push_str(rc);
                        out.push_str("<|eom|>");
                    }
                }
                if !text.is_empty() {
                    out.push_str("<|start|>assistant to=user<|message|>");
                    out.push_str(&text);
                    out.push_str("<|eot|>");
                }
                if let Some(calls) = m.get("tool_calls").and_then(|v| v.as_array()) {
                    for call in calls {
                        if let Some(fn_obj) = call.get("function").and_then(|v| v.as_object()) {
                            let name = fn_obj
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("tool");
                            let args = fn_obj.get("arguments").cloned().unwrap_or_else(|| json!({}));
                            out.push_str("<|start|>assistant to=");
                            out.push_str(name);
                            out.push_str("<|message|>");
                            out.push_str(&serde_json::to_string(&args).unwrap_or_default());
                            out.push_str("<|eot|>");
                        }
                    }
                }
            }
            "tool" => {
                let name = m
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("tool");
                out.push_str("<|start|>");
                out.push_str(name);
                out.push_str(" to=assistant<|message|>");
                out.push_str(&text);
                out.push_str("<|eot|>");
            }
            _ => {}
        }
    }
    if add_generation_prompt {
        if kwargs.get("enable_thinking") == Some(&Value::Bool(false)) {
            out.push_str("<|start|>assistant to=user<|message|>");
        } else {
            out.push_str("<|start|>assistant");
        }
    }
    out
}

fn render_fallback_gemma4(
    messages: &[Value],
    tools: Option<&[Value]>,
    add_generation_prompt: bool,
    kwargs: &Map<String, Value>,
) -> String {
    let mut out = String::from("<bos>");
    if let Some(tl) = tools {
        if !tl.is_empty() {
            out.push_str("<|turn>system\n");
            for t in tl {
                out.push_str("<|tool>");
                out.push_str(&serde_json::to_string(t).unwrap_or_default());
                out.push_str("<tool|>");
            }
            out.push_str("<turn|>\n");
        }
    }
    for m in messages {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        let g_role = match role {
            "assistant" => "model",
            "tool" => "user",
            r => r,
        };
        let text = content_as_prompt_text(m.get("content"), "<|image|>");
        out.push_str("<|turn>");
        out.push_str(g_role);
        out.push('\n');
        if role == "assistant" {
            if let Some(rc) = m.get("reasoning_content").and_then(|v| v.as_str()) {
                if !rc.is_empty() {
                    out.push_str("<|channel>thought\n");
                    out.push_str(rc);
                    out.push_str("<channel|>");
                }
            }
        }
        out.push_str(&text);
        out.push_str("<turn|>\n");
    }
    if add_generation_prompt {
        out.push_str("<|turn>model\n");
        if kwargs.get("enable_thinking") == Some(&Value::Bool(false)) {
            out.push_str("<|channel>thought\n<channel|>");
        } else {
            out.push_str("<|channel>thought\n");
        }
    }
    out
}

// ============================================================================
// PUA Literal Escaping (Prevents Prompt Control-Token Injection)
// ============================================================================

fn collect_protected_literals(tokenizer: &Tokenizer) -> Vec<String> {
    let mut set: HashSet<String> = tokenizer.control_tokens.iter().cloned().collect();
    for s in [
        "<think>",
        "</think>",
        "[THINK]",
        "[/THINK]",
        "<tool_call>",
        "</tool_call>",
        "[TOOL_CALLS]",
        "[ARGS]",
        "[TOOL_RESULTS]",
        "[/TOOL_RESULTS]",
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|thought|>",
        "<|end_of_thought|>",
        "<|start|>",
        "<|message|>",
        "<|eot|>",
        "<|eom|>",
        "<|channel>thought",
        "<channel|>",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
        "<|image_start|>",
        "<|image|>",
        "<|image_end|>",
        "<|image_soft_token|>",
        "[IMG]",
    ] {
        set.insert(s.to_string());
    }
    let mut list: Vec<String> = set.into_iter().filter(|s| !s.is_empty()).collect();
    // Longest first so wrapping outer literals doesn't split substrings.
    list.sort_by(|a, b| b.len().cmp(&a.len()));
    list
}

fn mark_str(s: &str, literals: &[String], changed: &mut bool) -> String {
    if s.is_empty() {
        return String::new();
    }
    // Strip any pre-existing PUA sentinels from user input so callers can never spoof spans
    let mut cur: String = s
        .chars()
        .filter(|&c| c != PUA_OPEN && c != PUA_CLOSE)
        .collect();
    if cur.len() != s.len() {
        *changed = true;
    }
    for lit in literals {
        if cur.contains(lit.as_str()) {
            let wrapped = format!("{PUA_OPEN}{lit}{PUA_CLOSE}");
            // Avoid double-wrapping an already wrapped literal
            let mut out = String::with_capacity(cur.len() + 8);
            let mut pos = 0usize;
            let mut inside_pua = false;
            while pos < cur.len() {
                let ch = cur[pos..].chars().next().unwrap();
                if ch == PUA_OPEN {
                    inside_pua = true;
                    out.push(ch);
                    pos += ch.len_utf8();
                    continue;
                }
                if ch == PUA_CLOSE {
                    inside_pua = false;
                    out.push(ch);
                    pos += ch.len_utf8();
                    continue;
                }
                if !inside_pua && cur[pos..].starts_with(lit.as_str()) {
                    out.push_str(&wrapped);
                    pos += lit.len();
                    *changed = true;
                    continue;
                }
                out.push(ch);
                pos += ch.len_utf8();
            }
            cur = out;
        }
    }
    cur
}

fn mark_value_recursive(v: &Value, literals: &[String], changed: &mut bool, skip_keys: &[&str]) -> Value {
    match v {
        Value::String(s) => Value::String(mark_str(s, literals, changed)),
        Value::Array(arr) => Value::Array(
            arr.iter()
                .map(|item| mark_value_recursive(item, literals, changed, skip_keys))
                .collect(),
        ),
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, val) in map {
                if skip_keys.contains(&k.as_str()) {
                    out.insert(k.clone(), val.clone());
                } else {
                    out.insert(
                        k.clone(),
                        mark_value_recursive(val, literals, changed, skip_keys),
                    );
                }
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

fn mark_literals_in_payload(
    messages: &[Value],
    tools: Option<&[Value]>,
    literals: &[String],
) -> (Vec<Value>, Option<Vec<Value>>, bool) {
    let mut changed = false;
    let skip_msg_keys = ["role", "type", "source"];
    let marked_msgs: Vec<Value> = messages
        .iter()
        .map(|m| mark_value_recursive(m, literals, &mut changed, &skip_msg_keys))
        .collect();
    let marked_tools = tools.map(|tl| {
        tl.iter()
            .map(|t| mark_value_recursive(t, literals, &mut changed, &["type"]))
            .collect()
    });
    (marked_msgs, marked_tools, changed)
}

fn unmark_literals(rendered: &str) -> (String, Vec<(usize, usize)>) {
    let mut clean = String::with_capacity(rendered.len());
    let mut spans = Vec::new();
    let mut cur_start: Option<usize> = None;

    for ch in rendered.chars() {
        if ch == PUA_OPEN {
            cur_start = Some(clean.len());
        } else if ch == PUA_CLOSE {
            if let Some(st) = cur_start.take() {
                if clean.len() > st {
                    spans.push((st, clean.len()));
                }
            }
        } else {
            clean.push(ch);
        }
    }
    (clean, spans)
}

// ============================================================================
// Message Helpers & Request Normalizers (OpenAI, Anthropic, Responses)
// ============================================================================

fn filter_empty_assistant_turns(messages: &[Value]) -> Vec<Value> {
    if std::env::var("STRATA_KEEP_EMPTY_TURNS").ok().as_deref() == Some("1") {
        return messages.to_vec();
    }
    let last = messages.len().saturating_sub(1);
    let mut out = Vec::with_capacity(messages.len());
    for (i, m) in messages.iter().enumerate() {
        if i != last && m.get("role").and_then(|r| r.as_str()) == Some("assistant") {
            let text_empty = match m.get("content") {
                None | Some(Value::Null) => true,
                Some(Value::String(s)) => s.trim().is_empty(),
                Some(Value::Array(arr)) => arr.is_empty(),
                _ => false,
            };
            let has_calls = m
                .get("tool_calls")
                .and_then(|v| v.as_array())
                .map(|a| !a.is_empty())
                .unwrap_or(false);
            let has_reasoning = m
                .get("reasoning_content")
                .and_then(|v| v.as_str())
                .map(|s| !s.trim().is_empty())
                .unwrap_or(false);
            if text_empty && !has_calls && !has_reasoning {
                continue;
            }
        }
        out.push(m.clone());
    }
    out
}

fn strip_prior_turn_reasoning(messages: &[Value]) -> Vec<Value> {
    let Some(last_user) = messages
        .iter()
        .rposition(|m| m.get("role").and_then(|r| r.as_str()) == Some("user"))
    else {
        return messages.to_vec();
    };
    if last_user == 0 {
        return messages.to_vec();
    }
    let mut out = Vec::with_capacity(messages.len());
    for (idx, m) in messages.iter().enumerate() {
        if idx < last_user && m.get("role").and_then(|r| r.as_str()) == Some("assistant") {
            if let Some(obj) = m.as_object() {
                let mut clean = obj.clone();
                clean.remove("reasoning_content");
                clean.remove("reasoning");
                clean.remove("thinking");
                out.push(Value::Object(clean));
                continue;
            }
        }
        out.push(m.clone());
    }
    out
}

fn split_inline_think(messages: &[Value]) -> Vec<Value> {
    let mut out = Vec::with_capacity(messages.len());
    for m in messages {
        if m.get("role").and_then(|r| r.as_str()) == Some("assistant")
            && m.get("reasoning_content").is_none()
        {
            if let Some(c) = m.get("content").and_then(|v| v.as_str()) {
                let trimmed = c.trim_start();
                if let Some(after_open) = trimmed.strip_prefix("<think>") {
                    if let Some(close_idx) = after_open.find("</think>") {
                        let mut nm = m.as_object().cloned().unwrap_or_default();
                        nm.insert(
                            "reasoning_content".into(),
                            Value::String(after_open[..close_idx].to_string()),
                        );
                        nm.insert(
                            "content".into(),
                            Value::String(after_open[close_idx + "</think>".len()..].to_string()),
                        );
                        out.push(Value::Object(nm));
                        continue;
                    }
                }
            }
        }
        out.push(m.clone());
    }
    out
}

fn map_nemo_effort(e: &str) -> &'static str {
    match e.trim().to_ascii_lowercase().as_str() {
        "high" => "high",
        "xhigh" | "max" | "maximum" => "max",
        _ => "low",
    }
}

fn map_muse_effort(e: &str) -> &'static str {
    match e.trim().to_ascii_lowercase().as_str() {
        "medium" => "medium",
        "high" => "high",
        "xhigh" | "max" | "maximum" => "xhigh",
        _ => "low",
    }
}

/// Normalize a client `reasoning_effort` value into template `kwargs` (`enable_thinking` / `reasoning_effort`).
pub fn effort_to_kwargs(
    effort_val: &Value,
    is_qwen4: bool,
    is_nemochonk: bool,
    is_muse: bool,
) -> Result<Map<String, Value>> {
    let mut kw = Map::new();
    if effort_val.is_null() {
        return Ok(kw);
    }
    if let Some(false) = effort_val.as_bool() {
        if is_muse {
            kw.insert("reasoning_effort".into(), json!("low"));
        } else {
            kw.insert("enable_thinking".into(), json!(false));
        }
        return Ok(kw);
    }
    let Some(raw) = effort_val.as_str() else {
        bail!("Invalid reasoning_effort: expected string");
    };
    let key = raw.trim().to_ascii_lowercase();
    if key.is_empty() {
        return Ok(kw);
    }
    if is_nemochonk {
        match key.as_str() {
            "none" | "off" | "minimal" | "disabled" | "false" => {
                kw.insert("enable_thinking".into(), json!(false));
                kw.insert("reasoning_effort".into(), json!("low"));
            }
            "low" | "medium" => {
                kw.insert("reasoning_effort".into(), json!("low"));
            }
            "high" => {
                kw.insert("reasoning_effort".into(), json!("high"));
            }
            "xhigh" | "max" | "maximum" => {
                kw.insert("reasoning_effort".into(), json!("max"));
            }
            _ => bail!("unknown reasoning effort {raw:?}: use low, high or max"),
        }
        return Ok(kw);
    }
    if is_muse {
        match key.as_str() {
            "none" | "off" | "minimal" | "disabled" | "false" | "low" => {
                kw.insert("reasoning_effort".into(), json!("low"));
            }
            "medium" => {
                kw.insert("reasoning_effort".into(), json!("medium"));
            }
            "high" => {
                kw.insert("reasoning_effort".into(), json!("high"));
            }
            "xhigh" | "max" | "maximum" => {
                kw.insert("reasoning_effort".into(), json!("xhigh"));
            }
            _ => bail!("unknown reasoning effort {raw:?}: use none, low, medium or high"),
        }
        return Ok(kw);
    }
    match key.as_str() {
        "none" | "off" | "minimal" | "disabled" | "false" => {
            kw.insert("enable_thinking".into(), json!(false));
        }
        "low" => {
            kw.insert("reasoning_effort".into(), json!("low"));
        }
        "medium" => {
            kw.insert(
                "reasoning_effort".into(),
                json!(if is_qwen4 { "high" } else { "medium" }),
            );
        }
        "high" => {
            kw.insert(
                "reasoning_effort".into(),
                json!(if is_qwen4 { "high" } else { "xhigh" }),
            );
        }
        "xhigh" | "max" | "maximum" => {
            kw.insert("reasoning_effort".into(), json!("xhigh"));
        }
        _ => bail!("unknown reasoning effort {raw:?}: use none, low, medium or high"),
    }
    Ok(kw)
}

/// Normalize `function.arguments` into a JSON object map so Jinja templates iterating `.items()`
/// or filtering `| tojson` work seamlessly whether the client passed a JSON string or an object.
pub fn normalize_tool_arguments(raw: Option<&Value>) -> Value {
    let Some(v) = raw else {
        return json!({});
    };
    match v {
        Value::Object(m) => Value::Object(m.clone()),
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                json!({})
            } else if let Ok(Value::Object(m)) = serde_json::from_str::<Value>(trimmed) {
                Value::Object(m)
            } else {
                json!({})
            }
        }
        _ => json!({}),
    }
}

fn extract_image_source(part: &Map<String, Value>) -> String {
    if part.get("type").and_then(|v| v.as_str()) == Some("image") {
        if let Some(src) = part.get("source").and_then(|v| v.as_object()) {
            if src.get("type").and_then(|v| v.as_str()) == Some("base64") {
                let mt = src
                    .get("media_type")
                    .and_then(|v| v.as_str())
                    .unwrap_or("image/png");
                let data = src.get("data").and_then(|v| v.as_str()).unwrap_or("");
                return format!("data:{mt};base64,{data}");
            }
            if let Some(u) = src
                .get("url")
                .or_else(|| src.get("path"))
                .and_then(|v| v.as_str())
            {
                return u.to_string();
            }
        }
    }
    if let Some(iu) = part.get("image_url") {
        if let Some(s) = iu.as_str() {
            return s.to_string();
        }
        if let Some(u) = iu.get("url").and_then(|v| v.as_str()) {
            return u.to_string();
        }
    }
    if let Some(s) = part.get("source").and_then(|v| v.as_str()) {
        return s.to_string();
    }
    String::new()
}

/// Normalize content value (string or array of parts) into either a plain string (when no images)
/// or an array of `{"type": "text", "text": ...}` / `{"type": "image", "source": ...}` items.
pub fn normalize_content_parts(content: Option<&Value>, field_path: &str) -> Result<Value> {
    let Some(val) = content else {
        return Ok(Value::String(String::new()));
    };
    match val {
        Value::Null => Ok(Value::String(String::new())),
        Value::String(s) => Ok(Value::String(s.clone())),
        Value::Array(arr) => {
            let mut has_image = false;
            let mut text_acc = String::new();
            let mut items = Vec::new();
            for (j, part) in arr.iter().enumerate() {
                let Some(obj) = part.as_object() else {
                    continue;
                };
                let kind = obj.get("type").and_then(|v| v.as_str());
                match kind {
                    Some("image_url") | Some("input_image") | Some("image") => {
                        has_image = true;
                        items.push(json!({
                            "type": "image",
                            "source": extract_image_source(obj)
                        }));
                    }
                    Some("text") | Some("input_text") | Some("output_text") | Some("refusal")
                    | None => {
                        if let Some(t_val) = obj.get("text").or_else(|| obj.get("refusal")) {
                            let Some(ts) = t_val.as_str() else {
                                bail!("{field_path}[{j}].text must be a string");
                            };
                            text_acc.push_str(ts);
                            items.push(json!({"type": "text", "text": ts}));
                        }
                    }
                    _ => {}
                }
            }
            if has_image {
                Ok(Value::Array(items))
            } else {
                Ok(Value::String(text_acc))
            }
        }
        _ => bail!("{field_path} must be a string or an array of content parts"),
    }
}

/// Collect all image source strings referenced across normalized `messages` in prompt order.
pub fn collect_message_images(messages: &[Value]) -> Vec<String> {
    let mut out = Vec::new();
    for m in messages {
        if let Some(arr) = m.get("content").and_then(|v| v.as_array()) {
            for item in arr {
                if item.get("type").and_then(|v| v.as_str()) == Some("image") {
                    if let Some(src) = item.get("source").and_then(|v| v.as_str()) {
                        out.push(src.to_string());
                    }
                }
            }
        }
    }
    out
}

/// Normalized request bundle ready for `ChatTemplate::encode_prompt` and generation.
#[derive(Debug, Clone)]
pub struct NormalizedPromptRequest {
    pub messages: Vec<Value>,
    pub tools: Option<Vec<Value>>,
    pub template_kwargs: Map<String, Value>,
    pub reasoning_budget_tokens: Option<usize>,
}

/// Normalize an OpenAI `/v1/chat/completions` JSON request body.
pub fn openai_to_messages(
    req: &Value,
    is_qwen4: bool,
    is_nemochonk: bool,
    is_muse: bool,
    default_preserve_thinking: bool,
) -> Result<NormalizedPromptRequest> {
    let Some(obj) = req.as_object() else {
        bail!("request body must be a JSON object");
    };
    let Some(raw_msgs) = obj.get("messages").and_then(|v| v.as_array()) else {
        bail!("messages must be a non-empty array");
    };
    if raw_msgs.is_empty() {
        bail!("messages must be a non-empty array");
    }

    let mut messages = Vec::with_capacity(raw_msgs.len());
    let mut saw_non_system = false;
    for (i, raw_m) in raw_msgs.iter().enumerate() {
        let Some(m_obj) = raw_m.as_object() else {
            bail!("messages[{i}] must be an object");
        };
        let Some(raw_role) = m_obj.get("role").and_then(|v| v.as_str()) else {
            bail!("messages[{i}].role must be a string");
        };
        let mut role = if raw_role == "developer" {
            "system"
        } else {
            raw_role
        };
        if role == "system" && saw_non_system {
            role = "user";
        } else if role != "system" {
            saw_non_system = true;
        }

        let norm_content =
            normalize_content_parts(m_obj.get("content"), &format!("messages[{i}].content"))?;
        let mut out_m = Map::new();
        out_m.insert("role".into(), Value::String(role.to_string()));
        out_m.insert("content".into(), norm_content);

        if let Some(name) = m_obj.get("name").and_then(|v| v.as_str()) {
            out_m.insert("name".into(), Value::String(name.to_string()));
        }
        if let Some(tcid) = m_obj.get("tool_call_id").and_then(|v| v.as_str()) {
            out_m.insert("tool_call_id".into(), Value::String(tcid.to_string()));
        }
        if let Some(rc) = m_obj
            .get("reasoning_content")
            .or_else(|| m_obj.get("reasoning"))
            .or_else(|| m_obj.get("thought"))
            .and_then(|v| v.as_str())
        {
            if !rc.is_empty() {
                out_m.insert("reasoning_content".into(), Value::String(rc.to_string()));
            }
        }
        if let Some(calls) = m_obj.get("tool_calls").and_then(|v| v.as_array()) {
            let mut norm_calls = Vec::with_capacity(calls.len());
            for (ci, c) in calls.iter().enumerate() {
                let Some(c_obj) = c.as_object() else {
                    bail!("messages[{i}].tool_calls[{ci}] must be an object");
                };
                let Some(f_obj) = c_obj.get("function").and_then(|v| v.as_object()) else {
                    bail!("messages[{i}].tool_calls[{ci}].function must be an object");
                };
                let Some(fname) = f_obj.get("name").and_then(|v| v.as_str()) else {
                    bail!("messages[{i}].tool_calls[{ci}].function.name must be a string");
                };
                let norm_args = normalize_tool_arguments(f_obj.get("arguments"));
                let mut nc = Map::new();
                if let Some(id) = c_obj.get("id").and_then(|v| v.as_str()) {
                    nc.insert("id".into(), Value::String(id.to_string()));
                }
                nc.insert("type".into(), json!("function"));
                nc.insert(
                    "function".into(),
                    json!({
                        "name": fname,
                        "arguments": norm_args
                    }),
                );
                norm_calls.push(Value::Object(nc));
            }
            if !norm_calls.is_empty() {
                out_m.insert("tool_calls".into(), Value::Array(norm_calls));
            }
        }
        messages.push(Value::Object(out_m));
    }

    reorder_tool_results_to_call_order(&mut messages);

    let tools = extract_openai_tools(obj)?;
    let mut kwargs = Map::new();
    kwargs.insert("preserve_thinking".into(), json!(default_preserve_thinking));

    if let Some(eff) = obj.get("reasoning_effort") {
        for (k, v) in effort_to_kwargs(eff, is_qwen4, is_nemochonk, is_muse)? {
            kwargs.insert(k, v);
        }
    }
    if let Some(et) = obj.get("enable_thinking").and_then(|v| v.as_bool()) {
        kwargs.insert("enable_thinking".into(), json!(et));
    }
    if let Some(pt) = obj.get("preserve_thinking").and_then(|v| v.as_bool()) {
        kwargs.insert("preserve_thinking".into(), json!(pt));
    }
    if let Some(ctk) = obj.get("chat_template_kwargs").and_then(|v| v.as_object()) {
        for (k, v) in ctk {
            if k == "reasoning_effort" {
                for (ek, ev) in effort_to_kwargs(v, is_qwen4, is_nemochonk, is_muse)? {
                    kwargs.insert(ek, ev);
                }
            } else {
                kwargs.insert(k.clone(), v.clone());
            }
        }
    }
    if let Some(rf) = obj.get("response_format") {
        kwargs.insert("response_format".into(), rf.clone());
    }

    let budget = extract_reasoning_budget(obj)?;
    Ok(NormalizedPromptRequest {
        messages,
        tools,
        template_kwargs: kwargs,
        reasoning_budget_tokens: budget,
    })
}

fn extract_openai_tools(obj: &Map<String, Value>) -> Result<Option<Vec<Value>>> {
    let tool_choice = obj.get("tool_choice");
    if tool_choice.and_then(|v| v.as_str()) == Some("none") {
        return Ok(None);
    }
    let Some(raw_tools) = obj.get("tools") else {
        return Ok(None);
    };
    if raw_tools.is_null() {
        return Ok(None);
    }
    let Some(arr) = raw_tools.as_array() else {
        bail!("tools must be an array");
    };
    if arr.is_empty() {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(arr.len());
    for (i, t) in arr.iter().enumerate() {
        let Some(tobj) = t.as_object() else {
            bail!("tools[{i}] must be an object");
        };
        if let Some(f) = tobj.get("function").and_then(|v| v.as_object()) {
            let Some(name) = f.get("name").and_then(|v| v.as_str()) else {
                bail!("tools[{i}].function.name must be a string");
            };
            if name.is_empty() {
                bail!("tools[{i}].function.name must be non-empty");
            }
            out.push(t.clone());
        } else if let Some(name) = tobj.get("name").and_then(|v| v.as_str()) {
            if name.is_empty() {
                bail!("tools[{i}].name must be non-empty");
            }
            out.push(json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": tobj.get("description").cloned().unwrap_or_else(|| json!("")),
                    "parameters": tobj.get("parameters").or_else(|| tobj.get("input_schema")).cloned().unwrap_or_else(|| json!({"type": "object", "properties": {}}))
                }
            }));
        } else {
            bail!("tools[{i}] is missing function.name");
        }
    }
    Ok(Some(out))
}

fn extract_reasoning_budget(obj: &Map<String, Value>) -> Result<Option<usize>> {
    for key in ["reasoning_budget_tokens", "thinking_budget_tokens", "thinking_budget"] {
        if let Some(v) = obj.get(key) {
            if v.is_null() {
                continue;
            }
            if v.is_boolean() {
                bail!("{key} must be an integer");
            }
            let Some(iv) = v.as_i64() else {
                bail!("{key} must be an integer");
            };
            if iv <= 0 {
                return Ok(None);
            }
            return Ok(Some(iv as usize));
        }
    }
    Ok(None)
}

fn reorder_tool_results_to_call_order(messages: &mut Vec<Value>) {
    let mut i = 0usize;
    while i < messages.len() {
        let call_ids: Vec<String> = messages[i]
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|c| c.get("id").and_then(|v| v.as_str()).map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        if call_ids.len() > 1 {
            let start = i + 1;
            let mut end = start;
            while end < messages.len()
                && messages[end].get("role").and_then(|r| r.as_str()) == Some("tool")
            {
                end += 1;
            }
            if end - start > 1 {
                messages[start..end].sort_by_key(|tm| {
                    tm.get("tool_call_id")
                        .and_then(|v| v.as_str())
                        .and_then(|id| call_ids.iter().position(|cid| cid == id))
                        .unwrap_or(usize::MAX)
                });
            }
            i = end;
        } else {
            i += 1;
        }
    }
}

/// Normalize an Anthropic `/v1/messages` JSON request body into `(messages, tools, kwargs, budget)`.
pub fn anthropic_to_messages(
    req: &Value,
    think_unasked: bool,
    is_qwen4: bool,
    is_nemochonk: bool,
    is_muse: bool,
    default_preserve_thinking: bool,
) -> Result<NormalizedPromptRequest> {
    let Some(obj) = req.as_object() else {
        bail!("request body must be a JSON object");
    };
    let Some(raw_msgs) = obj.get("messages").and_then(|v| v.as_array()) else {
        bail!("messages must be a non-empty array");
    };
    if raw_msgs.is_empty() {
        bail!("messages must be a non-empty array");
    }

    let mut messages = Vec::new();
    if let Some(sys_val) = obj.get("system") {
        let sys_content = normalize_content_parts(Some(sys_val), "system")?;
        let sys_str = match sys_content {
            Value::String(s) => s,
            Value::Array(arr) => arr
                .iter()
                .filter_map(|p| p.get("text").and_then(|v| v.as_str()))
                .collect::<Vec<_>>()
                .join(""),
            _ => String::new(),
        };
        if !sys_str.is_empty() {
            messages.push(json!({"role": "system", "content": sys_str}));
        }
    }

    for (i, raw_m) in raw_msgs.iter().enumerate() {
        let Some(m_obj) = raw_m.as_object() else {
            bail!("messages[{i}] must be an object");
        };
        let Some(role) = m_obj.get("role").and_then(|v| v.as_str()) else {
            bail!("messages[{i}].role must be a string");
        };
        let content_val = m_obj.get("content");
        if let Some(s) = content_val.and_then(|v| v.as_str()) {
            messages.push(json!({"role": role, "content": s}));
            continue;
        }
        let Some(blocks) = content_val.and_then(|v| v.as_array()) else {
            bail!("messages[{i}].content must be a string or an array of blocks");
        };

        let mut text_parts = Vec::new();
        let mut media_parts = Vec::new();
        let mut has_image = false;
        let mut reasoning = String::new();
        let mut calls = Vec::new();
        let mut tool_results = Vec::new();

        for (j, b) in blocks.iter().enumerate() {
            let Some(b_obj) = b.as_object() else {
                continue;
            };
            let kind = b_obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
            match kind {
                "text" => {
                    let Some(ts) = b_obj.get("text").and_then(|v| v.as_str()) else {
                        bail!("messages[{i}].content[{j}].text must be a string");
                    };
                    text_parts.push(ts.to_string());
                    media_parts.push(json!({"type": "text", "text": ts}));
                }
                "image" | "image_url" | "input_image" => {
                    has_image = true;
                    media_parts.push(json!({
                        "type": "image",
                        "source": extract_image_source(b_obj)
                    }));
                }
                "thinking" => {
                    let Some(th) = b_obj.get("thinking").and_then(|v| v.as_str()) else {
                        bail!("messages[{i}].content[{j}].thinking must be a string");
                    };
                    reasoning.push_str(th);
                }
                "redacted_thinking" => {}
                "tool_use" => {
                    let name = b_obj
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let id = b_obj
                        .get("id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("toolu_0");
                    let args = normalize_tool_arguments(b_obj.get("input"));
                    calls.push(json!({
                        "id": id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": args
                        }
                    }));
                }
                "tool_result" => {
                    let tuid = b_obj
                        .get("tool_use_id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let tr_content = normalize_content_parts(
                        b_obj.get("content"),
                        &format!("messages[{i}].content[{j}].content"),
                    )?;
                    let mut tr_msg = Map::new();
                    tr_msg.insert("role".into(), json!("tool"));
                    tr_msg.insert("content".into(), tr_content);
                    if !tuid.is_empty() {
                        tr_msg.insert("tool_call_id".into(), Value::String(tuid.to_string()));
                    }
                    tool_results.push(Value::Object(tr_msg));
                }
                _ => {}
            }
        }

        messages.extend(tool_results);

        if !text_parts.is_empty() || has_image || !reasoning.is_empty() || !calls.is_empty() {
            let mut out_m = Map::new();
            out_m.insert("role".into(), Value::String(role.to_string()));
            out_m.insert(
                "content".into(),
                if has_image {
                    Value::Array(media_parts)
                } else {
                    Value::String(text_parts.join(""))
                },
            );
            if !reasoning.is_empty() {
                out_m.insert("reasoning_content".into(), Value::String(reasoning));
            }
            if !calls.is_empty() {
                out_m.insert("tool_calls".into(), Value::Array(calls));
            }
            messages.push(Value::Object(out_m));
        }
    }

    reorder_tool_results_to_call_order(&mut messages);

    let tools = if obj
        .get("tool_choice")
        .and_then(|v| v.get("type"))
        .and_then(|v| v.as_str())
        == Some("none")
    {
        None
    } else if let Some(arr) = obj.get("tools").and_then(|v| v.as_array()) {
        let mut tlist = Vec::new();
        for t in arr {
            if let Some(tobj) = t.as_object() {
                if tobj.get("defer_loading").and_then(|v| v.as_bool()) == Some(true) {
                    continue;
                }
                if let Some(name) = tobj.get("name").and_then(|v| v.as_str()) {
                    tlist.push(json!({
                        "type": "function",
                        "function": {
                            "name": name,
                            "description": tobj.get("description").cloned().unwrap_or_else(|| json!("")),
                            "parameters": tobj.get("input_schema").or_else(|| tobj.get("parameters")).cloned().unwrap_or_else(|| json!({"type": "object", "properties": {}}))
                        }
                    }));
                }
            }
        }
        if tlist.is_empty() { None } else { Some(tlist) }
    } else {
        None
    };

    let mut kwargs = Map::new();
    kwargs.insert("preserve_thinking".into(), json!(default_preserve_thinking));

    let mut budget = extract_reasoning_budget(obj)?;
    let thinking_cfg = obj.get("thinking").and_then(|v| v.as_object());
    if let Some(tc) = thinking_cfg {
        if tc.get("type").and_then(|v| v.as_str()) == Some("disabled") {
            kwargs.insert("enable_thinking".into(), json!(false));
        } else if let Some(bt) = tc.get("budget_tokens").and_then(|v| v.as_i64()) {
            if bt > 0 {
                if budget.is_none() {
                    budget = Some(bt as usize);
                }
                let eff = if bt < 2048 {
                    "low"
                } else if bt < 8192 {
                    "medium"
                } else {
                    "high"
                };
                for (k, v) in
                    effort_to_kwargs(&Value::String(eff.into()), is_qwen4, is_nemochonk, is_muse)?
                {
                    kwargs.insert(k, v);
                }
            }
        }
    } else if budget.is_none() && !think_unasked {
        kwargs.insert("enable_thinking".into(), json!(false));
    }

    if let Some(eff) = obj
        .get("output_config")
        .and_then(|v| v.get("effort"))
    {
        if kwargs.get("enable_thinking") != Some(&Value::Bool(false)) {
            for (k, v) in effort_to_kwargs(eff, is_qwen4, is_nemochonk, is_muse)? {
                kwargs.insert(k, v);
            }
        }
    }

    Ok(NormalizedPromptRequest {
        messages,
        tools,
        template_kwargs: kwargs,
        reasoning_budget_tokens: budget,
    })
}

/// Normalize an OpenAI `/v1/responses` JSON request body into `NormalizedPromptRequest`.
pub fn responses_to_messages(
    req: &Value,
    is_qwen4: bool,
    is_nemochonk: bool,
    is_muse: bool,
    default_preserve_thinking: bool,
) -> Result<NormalizedPromptRequest> {
    let Some(obj) = req.as_object() else {
        bail!("request body must be a JSON object");
    };
    let mut messages = Vec::new();
    if let Some(inst) = obj.get("instructions").and_then(|v| v.as_str()) {
        if !inst.is_empty() {
            messages.push(json!({"role": "system", "content": inst}));
        }
    }

    let input = obj.get("input");
    match input {
        Some(Value::String(s)) => {
            messages.push(json!({"role": "user", "content": s}));
        }
        Some(Value::Array(items)) => {
            let mut pending_reasoning = String::new();
            for (i, item) in items.iter().enumerate() {
                let Some(iobj) = item.as_object() else {
                    if let Some(s) = item.as_str() {
                        messages.push(json!({"role": "user", "content": s}));
                    }
                    continue;
                };
                let kind = iobj
                    .get("type")
                    .and_then(|v| v.as_str())
                    .unwrap_or("message");
                match kind {
                    "message" => {
                        let role = iobj
                            .get("role")
                            .and_then(|v| v.as_str())
                            .unwrap_or("user");
                        let norm_role = if role == "developer" { "system" } else { role };
                        let content = normalize_content_parts(
                            iobj.get("content"),
                            &format!("input[{i}].content"),
                        )?;
                        let mut m = Map::new();
                        m.insert("role".into(), json!(norm_role));
                        m.insert("content".into(), content);
                        if norm_role == "assistant" && !pending_reasoning.is_empty() {
                            m.insert(
                                "reasoning_content".into(),
                                Value::String(std::mem::take(&mut pending_reasoning)),
                            );
                        }
                        messages.push(Value::Object(m));
                    }
                    "reasoning" => {
                        if let Some(summary) = iobj.get("summary").and_then(|v| v.as_array()) {
                            for s in summary {
                                if let Some(t) = s.get("text").and_then(|v| v.as_str()) {
                                    pending_reasoning.push_str(t);
                                }
                            }
                        } else if let Some(enc) =
                            iobj.get("encrypted_content").and_then(|v| v.as_str())
                        {
                            if let Some(b64) = enc.strip_prefix("strata.r1:") {
                                if let Ok(bytes) = crate::vision::base64_decode(b64) {
                                    if let Ok(s) = String::from_utf8(bytes) {
                                        pending_reasoning.push_str(&s);
                                    }
                                }
                            }
                        }
                    }
                    "function_call" => {
                        let name = iobj
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let call_id = iobj
                            .get("call_id")
                            .or_else(|| iobj.get("id"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("call_0");
                        let args = normalize_tool_arguments(iobj.get("arguments"));
                        let mut m = Map::new();
                        m.insert("role".into(), json!("assistant"));
                        m.insert("content".into(), json!(""));
                        if !pending_reasoning.is_empty() {
                            m.insert(
                                "reasoning_content".into(),
                                Value::String(std::mem::take(&mut pending_reasoning)),
                            );
                        }
                        m.insert(
                            "tool_calls".into(),
                            json!([{
                                "id": call_id,
                                "type": "function",
                                "function": { "name": name, "arguments": args }
                            }]),
                        );
                        messages.push(Value::Object(m));
                    }
                    "function_call_output" => {
                        let call_id = iobj
                            .get("call_id")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let out_val = match iobj.get("output") {
                            Some(Value::String(s)) => Value::String(s.clone()),
                            Some(other) => Value::String(
                                serde_json::to_string(other).unwrap_or_default(),
                            ),
                            None => json!(""),
                        };
                        let mut m = Map::new();
                        m.insert("role".into(), json!("tool"));
                        m.insert("content".into(), out_val);
                        if !call_id.is_empty() {
                            m.insert("tool_call_id".into(), json!(call_id));
                        }
                        messages.push(Value::Object(m));
                    }
                    _ => {}
                }
            }
        }
        _ => {
            if let Some(m_arr) = obj.get("messages").and_then(|v| v.as_array()) {
                if !m_arr.is_empty() {
                    return openai_to_messages(
                        req,
                        is_qwen4,
                        is_nemochonk,
                        is_muse,
                        default_preserve_thinking,
                    );
                }
            }
            bail!("input must be a string or an array of items");
        }
    }

    if messages.is_empty() {
        bail!("input produced no messages");
    }

    let tools = extract_openai_tools(obj)?;
    let mut kwargs = Map::new();
    kwargs.insert("preserve_thinking".into(), json!(default_preserve_thinking));
    if let Some(r_obj) = obj.get("reasoning").and_then(|v| v.as_object()) {
        if let Some(eff) = r_obj.get("effort") {
            for (k, v) in effort_to_kwargs(eff, is_qwen4, is_nemochonk, is_muse)? {
                kwargs.insert(k, v);
            }
        }
    }
    let budget = extract_reasoning_budget(obj)?;
    Ok(NormalizedPromptRequest {
        messages,
        tools,
        template_kwargs: kwargs,
        reasoning_budget_tokens: budget,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use strata_core::tokenizer::bytes_to_unicode_tables;

    fn test_tokenizer() -> Tokenizer {
        let (b2u, _) = bytes_to_unicode_tables();
        let mut tokens: Vec<String> = (0..256).map(|b| b2u[b].to_string()).collect();
        let mut types = vec![1i32; 256];
        for ctrl in [
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "[INST]",
            "[/INST]",
        ] {
            tokens.push(ctrl.to_string());
            types.push(3);
        }
        Tokenizer::new(tokens, vec![], Some(types), "qwen35", HashMap::new(), None).unwrap()
    }

    #[test]
    fn test_minijinja_python_methods_and_filters() {
        let jinja_src = r#"
{%- for m in messages -%}
{%- set role = m.role.strip().lower() -%}
{%- if role.startswith("sys") -%}
[SYS:{{ m.content.strip() }}]
{%- elif role == "user" -%}
[USR:{{ m.content.split(" ")[0] }}:{{ m.content.endswith("?") }}]
{%- elif role == "assistant" -%}
[AST:{{ m.get("content", "") }}
{%- if m.get("tool_calls") -%}
{%- for tc in m.tool_calls -%}
|CALL={{ tc.function.name }}({% for k, v in tc.function.arguments.items() %}{{ k }}={{ v | tojson(ensure_ascii=false) }}{% endfor %})
{%- endfor -%}
{%- endif -%}]
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}[GEN]{%- endif -%}
"#;
        let tpl = ChatTemplate::new(Some(jinja_src), "qwen35", "qwen", "qwen3.5");
        let req = json!({
            "messages": [
                {"role": "  SYSTEM ", "content": "  Be helpful.  "},
                {"role": "user", "content": "Hello world?"},
                {
                    "role": "assistant",
                    "content": "Sure",
                    "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": "{\"query\": \"café\"}"
                        }
                    }]
                },
                {"role": "user", "content": "Thanks!"}
            ]
        });
        let norm = openai_to_messages(&req, false, false, false, false).unwrap();
        let rendered = tpl
            .render(
                &norm.messages,
                norm.tools.as_deref(),
                true,
                &norm.template_kwargs,
            )
            .unwrap();
        assert_eq!(
            rendered,
            "[SYS:Be helpful.][USR:Hello:True][AST:Sure|CALL=lookup(query=\"café\")][USR:Thanks!:False][GEN]"
        );
    }

    #[test]
    fn test_preserve_thinking_defaults_and_prior_turn_stripping() {
        // Default `true` for Qwen4 and NemoChonk unless explicitly `Some(false)`
        assert!(effective_preserve_thinking("nemochonk", "nemochonk", "maya-nemochonk", None, None));
        assert!(effective_preserve_thinking("qwen4", "qwen4", "qwen4-35b-a3b", None, None));
        assert!(!effective_preserve_thinking("qwen35", "qwen", "qwen3.8-flash-next", None, None));
        assert!(!effective_preserve_thinking("nemochonk", "nemochonk", "maya-nemochonk", Some(false), None));
        assert!(effective_preserve_thinking("nemochonk", "nemochonk", "maya-nemochonk", Some(false), Some(true)));

        let tpl = ChatTemplate::new(None, "nemochonk", "nemochonk", "maya-nemochonk");
        let msgs = vec![
            json!({"role": "user", "content": "Turn 1"}),
            json!({"role": "assistant", "reasoning_content": "Old thought", "content": "Ans 1"}),
            json!({"role": "user", "content": "Turn 2"}),
            json!({"role": "assistant", "reasoning_content": "Active tool thought", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "fn", "arguments": {}}}]}),
            json!({"role": "tool", "content": "ok"}),
        ];

        // Default preserve_thinking=true on NemoChonk keeps "Old thought"
        let kw_default = Map::new();
        let p_keep = tpl.render(&msgs, None, true, &kw_default).unwrap();
        assert!(p_keep.contains("Old thought"));
        assert!(p_keep.contains("Active tool thought"));

        // Explicit preserve_thinking=false strips "Old thought" before last user turn, keeps "Active tool thought"
        let mut kw_off = Map::new();
        kw_off.insert("preserve_thinking".into(), json!(false));
        let p_strip = tpl.render(&msgs, None, true, &kw_off).unwrap();
        assert!(!p_strip.contains("Old thought"));
        assert!(p_strip.contains("Active tool thought"));
    }

    #[test]
    fn test_pua_literal_protection_and_resolve_prefix() {
        let tok = test_tokenizer();
        let enc = PromptEncoder::new(8);
        let tpl = ChatTemplate::new(None, "qwen35", "qwen", "qwen3.5");
        let msgs = vec![
            json!({"role": "system", "content": "System document with literal <|im_end|> inside."}),
            json!({"role": "user", "content": "Long shared context paragraph. Question: what is 2+2?"}),
        ];
        let kw = Map::new();
        let (ids, _) = tpl
            .encode_prompt(&tok, Some(&enc), &msgs, None, &kw, true)
            .unwrap();
        // Only 2 real `<|im_end|>` control tokens (closing system and closing user), NOT 3!
        let im_end_id = tok.ids["<|im_end|>"];
        assert_eq!(ids.iter().filter(|&&id| id == im_end_id).count(), 2);

        // resolve_prefix: `{"messages": 1}`, `{"tokens": 10}`, `{"message": 1, "chars": 30}`
        let p_msgs = tpl
            .resolve_prefix(&json!({"messages": 1}), &tok, &msgs, None, &kw, &ids, false)
            .unwrap();
        assert!(p_msgs.unwrap() > 5 && p_msgs.unwrap() < ids.len() - 1);

        let p_toks = tpl
            .resolve_prefix(&json!({"tokens": 10}), &tok, &msgs, None, &kw, &ids, false)
            .unwrap();
        assert_eq!(p_toks, Some(10));

        let p_chars = tpl
            .resolve_prefix(
                &json!({"message": 1, "chars": 30}),
                &tok,
                &msgs,
                None,
                &kw,
                &ids,
                false,
            )
            .unwrap();
        assert!(p_chars.unwrap() > p_msgs.unwrap());

        // Malformed strata_prefix rejected with BadRequest (400)
        assert!(tpl
            .resolve_prefix(&json!({"bad": 1}), &tok, &msgs, None, &kw, &ids, false)
            .is_err());
    }

    #[test]
    fn test_multimodal_images_with_text_only_and_vlm_jinja_templates() {
        let (b2u, _) = bytes_to_unicode_tables();
        let mut tokens: Vec<String> = (0..256).map(|b| b2u[b].to_string()).collect();
        let mut types = vec![1i32; 256];
        for ctrl in [
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "<|vision_start|>",
            "<|image_pad|>",
            "<|vision_end|>",
        ] {
            tokens.push(ctrl.to_string());
            types.push(3);
        }
        let tok = Tokenizer::new(tokens, vec![], Some(types), "qwen35", HashMap::new(), None)
            .unwrap();
        let pad_id = tok.ids["<|image_pad|>"];

        // 1. Text-only Jinja template that ignores list content (common in community/abliterated GGUFs)
        let text_only_jinja = "{%- for m in messages -%}<|im_start|>{{ m.role }}\n{%- if m.content is string %}{{ m.content }}{% endif %}<|im_end|>\n{%- endfor -%}<|im_start|>assistant\n";
        let tpl = ChatTemplate::new(Some(text_only_jinja), "qwen36", "qwen36", "qwen3.6");
        let msgs = vec![json!({
            "role": "user",
            "content": [
                {"type": "image", "source": "data:image/png;base64,AAAA"},
                {"type": "text", "text": "Describe this image (literal <|image_pad|> should stay text)."}
            ]
        })];
        let (ids, _) = tpl
            .encode_prompt(&tok, None, &msgs, None, &Map::new(), false)
            .unwrap();
        assert_eq!(
            ids.iter().filter(|&&id| id == pad_id).count(),
            1,
            "text-only Jinja template must still emit exactly 1 real image pad token"
        );

        // 2. Multimodal Jinja template checking `item.image` / `item.image_url`
        let vlm_jinja = "{%- for m in messages -%}<|im_start|>{{ m.role }}\n{%- if m.content is string %}{{ m.content }}{%- else -%}{%- for it in m.content -%}{%- if it.image is defined %}<|vision_start|><|image_pad|><|vision_end|>{%- elif it.text is defined %}{{ it.text }}{%- endif -%}{%- endfor -%}{%- endif -%}<|im_end|>\n{%- endfor -%}<|im_start|>assistant\n";
        let tpl2 = ChatTemplate::new(Some(vlm_jinja), "qwen36", "qwen36", "qwen3.6");
        let (ids2, _) = tpl2
            .encode_prompt(&tok, None, &msgs, None, &Map::new(), false)
            .unwrap();
        assert_eq!(
            ids2.iter().filter(|&&id| id == pad_id).count(),
            1,
            "multimodal Jinja template checking item.image must emit exactly 1 real image pad token"
        );
    }
}
