//! Streaming multi-dialect `OutputParser` state machines (`NemoChonk`, `Qwen3.5`/`Qwen4`/ChatML,
//! `Muse Glimmer`, `Gemma 4`, `DeepSeek DSML`, `GLM-5`, `Inkling 2`) and reasoning budget /
//! repetition-loop recovery detector.
//! Port of `serve/frontend.py`, `serve/muse_dialect.py`, and `serve/server_parts/base.py`.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use strata_core::tokenizer::Tokenizer;
use uuid::Uuid;

use crate::steering::{LiveParserState, LiveTurnDialect};

/// Streaming event emitted by an `OutputParser`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ParseEvent {
    Reasoning(String),
    Content(String),
    ToolStart {
        id: String,
        name: String,
    },
    ToolArgs {
        id: String,
        delta: String,
    },
    ToolCall {
        id: String,
        name: String,
        arguments: Value,
    },
}

/// Normalized tool schema summary extracted from OpenAI/Anthropic/Responses tool declarations.
#[derive(Debug, Clone, Default)]
pub struct ToolSchema {
    pub name: String,
    pub properties: HashMap<String, Value>,
    pub required: HashSet<String>,
}

impl ToolSchema {
    pub fn from_tool_json(tool: &Value) -> Option<Self> {
        let obj = tool.as_object()?;
        let (name, params) = if let Some(fn_obj) = obj.get("function").and_then(|v| v.as_object())
        {
            let n = fn_obj.get("name")?.as_str()?;
            let p = fn_obj
                .get("parameters")
                .or_else(|| fn_obj.get("input_schema"));
            (n, p)
        } else {
            let n = obj.get("name")?.as_str()?;
            let p = obj
                .get("parameters")
                .or_else(|| obj.get("input_schema"));
            (n, p)
        };
        let mut properties = HashMap::new();
        let mut required = HashSet::new();
        if let Some(p_obj) = params.and_then(|v| v.as_object()) {
            if let Some(props) = p_obj.get("properties").and_then(|v| v.as_object()) {
                for (k, v) in props {
                    properties.insert(k.clone(), v.clone());
                }
            }
            if let Some(reqs) = p_obj.get("required").and_then(|v| v.as_array()) {
                for r in reqs {
                    if let Some(s) = r.as_str() {
                        required.insert(s.to_string());
                    }
                }
            }
        }
        Some(Self {
            name: name.to_string(),
            properties,
            required,
        })
    }

    pub fn map_from_tools(tools: Option<&[Value]>) -> Option<HashMap<String, ToolSchema>> {
        let list = tools?;
        if list.is_empty() {
            return None;
        }
        let mut map = HashMap::new();
        for t in list {
            if let Some(ts) = Self::from_tool_json(t) {
                map.insert(ts.name.clone(), ts);
            }
        }
        Some(map)
    }
}

fn new_call_id() -> String {
    let hex = Uuid::new_v4().simple().to_string();
    format!("call_{}", &hex[..12])
}

/// Supported model parser dialects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParserDialect {
    ChatMl,
    NemoChonk,
    MuseGlimmer,
    Gemma4,
    DeepSeekDsml,
    Glm5,
    Inkling2,
}

/// Configuration for building an `OutputParser` for a generation turn.
#[derive(Debug, Clone)]
pub struct ParserConfig {
    pub dialect: ParserDialect,
    pub start_in_thinking: bool,
    pub compact_think: bool,
    pub allow_tools: bool,
    pub tool_schemas: Option<HashMap<String, ToolSchema>>,
}

impl Default for ParserConfig {
    fn default() -> Self {
        Self {
            dialect: ParserDialect::ChatMl,
            start_in_thinking: false,
            compact_think: false,
            allow_tools: true,
            tool_schemas: None,
        }
    }
}

impl ParserConfig {
    /// Detect the appropriate `ParserDialect` from architecture, family, and Jinja template source.
    pub fn detect_dialect(arch: &str, family: &str, template_src: &str) -> ParserDialect {
        let a = arch.to_ascii_lowercase();
        let f = family.to_ascii_lowercase();
        if a == "nemochonk"
            || f.starts_with("nemochonk")
            || f.contains("nemochonk")
            || (template_src.contains("[TOOL_CALLS]") && template_src.contains("[THINK]"))
            || (template_src.contains("[MODEL_SETTINGS]") && template_src.contains("[INST]"))
        {
            return ParserDialect::NemoChonk;
        }
        if a.contains("muse")
            || f.contains("muse-glimmer")
            || f.contains("muse_glimmer")
            || f.contains("glimmer")
            || template_src.contains("atem:function_calls")
            || template_src.contains("<|thought|>")
            || (template_src.contains("<|start|>") && template_src.contains("<|message|>"))
        {
            return ParserDialect::MuseGlimmer;
        }
        if a.contains("gemma4")
            || f.contains("gemma4")
            || f.contains("gemma-4")
            || template_src.contains("<|channel>thought")
        {
            return ParserDialect::Gemma4;
        }
        if a.contains("inkling")
            || f.contains("inkling")
            || template_src.contains("<|content_invoke_tool_json|>")
        {
            return ParserDialect::Inkling2;
        }
        if a.contains("deepseek")
            || f.contains("deepseek")
            || template_src.contains("DSML")
        {
            return ParserDialect::DeepSeekDsml;
        }
        if a == "glm5"
            || f.starts_with("glm5")
            || f.contains("glm-5")
            || template_src.contains("<arg_key>")
        {
            return ParserDialect::Glm5;
        }
        ParserDialect::ChatMl
    }
}

/// Streaming output parser trait across all supported model families.
pub trait OutputParser: Send {
    /// Feed a newly detokenized UTF-8 text piece into the parser.
    fn feed(&mut self, piece: &str) -> Vec<ParseEvent>;
    /// Flush any held trailing text at end-of-generation.
    fn finish(&mut self) -> Vec<ParseEvent>;
    /// Current high-level parser state (`Reasoning` vs `Content`) for live steering and loop wrap.
    fn live_state(&self) -> LiveParserState;
    /// Dialect framing for mid-stream `gamma_live_id` user follow-ups.
    fn live_dialect(&self) -> LiveTurnDialect;
    /// Reset parser state at the start of a continued mid-stream reply (e.g. NemoChonk `[/INST]`).
    fn start_reply(&mut self);
    /// Whether the parser is currently inside a clean thinking stretch where wrap-up text can be injected.
    fn can_wrap_reasoning(&self) -> bool;
    /// Dialect-appropriate closing wrap-up text to exit thinking cleanly when budget or loop fires.
    fn wrap_up_text(&self, budget_zero: bool) -> &'static str;
}

/// Factory creating the concrete `OutputParser` for `cfg`.
pub fn create_parser(cfg: ParserConfig) -> Box<dyn OutputParser> {
    match cfg.dialect {
        ParserDialect::NemoChonk => Box::new(NemoChonkOutputParser::new(cfg)),
        ParserDialect::MuseGlimmer => Box::new(MuseGlimmerOutputParser::new(cfg)),
        ParserDialect::Gemma4 => Box::new(Gemma4OutputParser::new(cfg)),
        ParserDialect::Inkling2 => Box::new(Inkling2OutputParser::new(cfg)),
        ParserDialect::DeepSeekDsml | ParserDialect::Glm5 | ParserDialect::ChatMl => {
            Box::new(ChatMlOutputParser::new(cfg))
        }
    }
}

// ============================================================================
// Shared Schema Coercion & Prefix Matching Helpers
// ============================================================================

/// Collect all JSON Schema types declared on a property (`type` string/array + `anyOf`/`oneOf`).
pub fn schema_types(prop: &Value) -> HashSet<String> {
    let mut out = HashSet::new();
    let Some(obj) = prop.as_object() else {
        return out;
    };
    if let Some(t) = obj.get("type") {
        if let Some(s) = t.as_str() {
            out.insert(s.to_string());
        } else if let Some(arr) = t.as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    out.insert(s.to_string());
                }
            }
        }
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(arr) = obj.get(key).and_then(|v| v.as_array()) {
            for sub in arr {
                out.extend(schema_types(sub));
            }
        }
    }
    out
}

/// Longest suffix of `buf` that is a strict prefix of `tag` (up to `tag.len() - 1` bytes).
/// Always returns a valid UTF-8 char boundary split point `(safe_end, hold_len)`.
fn split_partial_tag_tail(buf: &str, tags: &[&str]) -> usize {
    let mut max_hold = 0usize;
    for tag in tags {
        let max_k = (tag.len().saturating_sub(1)).min(buf.len());
        for k in (1..=max_k).rev() {
            let start = buf.len() - k;
            if buf.is_char_boundary(start) && tag.starts_with(&buf[start..]) {
                if k > max_hold {
                    max_hold = k;
                }
                break;
            }
        }
    }
    buf.len() - max_hold
}

/// Resolve a model-emitted tool name against declared tool schemas, including unambiguous
/// namespace/prefix stripping (`tools.foo`, `functions__foo`, `mcp__srv__foo`).
fn resolve_tool_name(raw: &str, schemas: Option<&HashMap<String, ToolSchema>>) -> Option<String> {
    let clean: String = raw
        .trim()
        .chars()
        .filter(|c| !is_unicode_format_char(*c))
        .collect();
    if clean.is_empty() {
        return None;
    }
    let Some(map) = schemas else {
        return Some(clean);
    };
    if map.contains_key(&clean) {
        return Some(clean);
    }
    // Unambiguous suffix match across `.`, `/`, `:` or `__` boundaries.
    let mut matches: Vec<&String> = Vec::new();
    for declared in map.keys() {
        if clean.ends_with(declared.as_str()) {
            let prefix = &clean[..clean.len() - declared.len()];
            if prefix.ends_with('.')
                || prefix.ends_with('/')
                || prefix.ends_with(':')
                || prefix.ends_with("__")
            {
                matches.push(declared);
            }
        } else if declared.ends_with(clean.as_str()) {
            let prefix = &declared[..declared.len() - clean.len()];
            if prefix.ends_with('.')
                || prefix.ends_with('/')
                || prefix.ends_with(':')
                || prefix.ends_with("__")
            {
                matches.push(declared);
            }
        }
    }
    if matches.len() == 1 {
        Some(matches[0].clone())
    } else {
        None
    }
}

fn is_unicode_format_char(c: char) -> bool {
    matches!(
        c as u32,
        0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x206F | 0xFEFF
    )
}

fn emit_tool_events(out: &mut Vec<ParseEvent>, name: String, arguments: Value) {
    let id = new_call_id();
    let serialized = serde_json::to_string(&arguments).unwrap_or_else(|_| "{}".to_string());
    out.push(ParseEvent::ToolStart {
        id: id.clone(),
        name: name.clone(),
    });
    out.push(ParseEvent::ToolArgs {
        id: id.clone(),
        delta: serialized,
    });
    out.push(ParseEvent::ToolCall {
        id,
        name,
        arguments,
    });
}

// ============================================================================
// 1. NemoChonk Output Parser (`[THINK]...[/THINK]` & `[TOOL_CALLS]<name>[ARGS]{...}`)
// ============================================================================

const NEMO_THINK: &str = "[THINK]";
const NEMO_THINK_END: &str = "[/THINK]";
const NEMO_TC: &str = "[TOOL_CALLS]";
const NEMO_CALL_ID: &str = "[CALL_ID]";
const NEMO_ARGS: &str = "[ARGS]";

/// Exact port of `_nemo_coerce_args(args, schema)` from `frontend.py`.
/// - Aliases undeclared `code` / `js` / `javascript` to required `script` when `script` is omitted.
/// - Never modifies properties whose schema allows `"string"` (or has no declared types).
/// - Wraps single strings into `[val]` when `"array"` of strings is declared (e.g. `web_search`).
/// - Parses JSON-encoded arrays/objects when `"array"`/`"object"` is declared.
/// - Coerces clean `"true"`/`"false"` booleans and integer/float strings when `"string"` is not allowed.
pub fn nemo_coerce_args(mut args: Map<String, Value>, schema: Option<&ToolSchema>) -> Map<String, Value> {
    let Some(schema) = schema else {
        return args;
    };
    if schema.required.contains("script") && !args.contains_key("script") {
        for alias in ["code", "js", "javascript"] {
            if !schema.properties.contains_key(alias) {
                let non_empty = args
                    .get(alias)
                    .and_then(|v| v.as_str())
                    .map(|s| !s.is_empty())
                    .unwrap_or(false);
                if non_empty {
                    if let Some(val) = args.remove(alias) {
                        args.insert("script".to_string(), val);
                        break;
                    }
                }
            }
        }
    }

    let keys: Vec<String> = args.keys().cloned().collect();
    for key in keys {
        let Some(prop) = schema.properties.get(&key) else {
            continue;
        };
        let Some(raw_str) = args.get(&key).and_then(|v| v.as_str()).map(str::to_string) else {
            continue;
        };
        let types = schema_types(prop);
        if types.is_empty() || types.contains("string") {
            continue;
        }
        let st = raw_str.trim();
        if types.contains("array") {
            if st.starts_with('[') {
                if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(st) {
                    args.insert(key, Value::Array(arr));
                    continue;
                }
            }
            let item_types = prop
                .get("items")
                .map(schema_types)
                .unwrap_or_default();
            if item_types.is_empty() || item_types.contains("string") {
                args.insert(key, Value::Array(vec![Value::String(raw_str)]));
                continue;
            }
        }
        if types.contains("object") && st.starts_with('{') {
            if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(st) {
                args.insert(key, Value::Object(obj));
                continue;
            }
        }
        if types.contains("boolean") {
            if st.eq_ignore_ascii_case("true") {
                args.insert(key, Value::Bool(true));
                continue;
            } else if st.eq_ignore_ascii_case("false") {
                args.insert(key, Value::Bool(false));
                continue;
            }
        }
        if types.contains("integer") && is_clean_int_str(st) {
            if let Ok(iv) = st.parse::<i64>() {
                args.insert(key, json!(iv));
                continue;
            }
        }
        if types.contains("number") {
            if is_clean_int_str(st) {
                if let Ok(iv) = st.parse::<i64>() {
                    args.insert(key, json!(iv));
                    continue;
                }
            }
            if let Ok(fv) = st.parse::<f64>() {
                if fv.is_finite() {
                    args.insert(key, json!(fv));
                    continue;
                }
            }
        }
    }
    args
}

fn is_clean_int_str(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    let digits = s.strip_prefix('+').or_else(|| s.strip_prefix('-')).unwrap_or(s);
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

#[derive(Debug)]
pub enum NemoJsonScan {
    Ok(Map<String, Value>, usize),
    Wait,
    Bad(usize),
}

fn nemo_preceded_by_scalar(buf: &str, quote_pos: usize) -> bool {
    let mut k = quote_pos;
    while k > 0 {
        let b = buf.as_bytes()[k - 1];
        if matches!(b, b' ' | b'\t') {
            k -= 1;
        } else {
            break;
        }
    }
    let end = k;
    while k > 0 {
        let b = buf.as_bytes()[k - 1];
        if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'+' | b'-') {
            k -= 1;
        } else {
            break;
        }
    }
    if k == end {
        return false;
    }
    let tok = &buf[k..end];
    if !matches!(tok, "true" | "false" | "null") {
        let ok_num = tok.parse::<f64>().map(|f| f.is_finite()).unwrap_or(false);
        if !ok_num {
            return false;
        }
    }
    let mut p = k;
    while p > 0 {
        let b = buf.as_bytes()[p - 1];
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            p -= 1;
        } else {
            break;
        }
    }
    p > 0 && matches!(buf.as_bytes()[p - 1], b':' | b',' | b'[')
}

/// Repair narrow NemoChonk JSON defects: unbracketed list items (`{"queries": "a", "b"}` -> `{"queries": ["a", "b"]}`)
/// and trailing commas before `}` or `]`.
pub fn nemo_repair_object_json(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = String::with_capacity(raw.len() + 16);
    let mut stack: Vec<char> = Vec::new();
    let mut val_starts: Vec<Option<usize>> = Vec::new();
    let mut auto_list: Vec<bool> = Vec::new();
    let mut expecting_value = false;
    let mut in_str = false;
    let mut esc = false;

    let mut i = 0usize;
    while i < bytes.len() {
        let c = raw[i..].chars().next().unwrap();
        let clen = c.len_utf8();
        if in_str {
            out.push(c);
            if esc {
                esc = false;
            } else if c == '\\' {
                esc = true;
            } else if c == '"' {
                in_str = false;
            }
            i += clen;
            continue;
        }
        if c.is_whitespace() {
            out.push(c);
            i += clen;
            continue;
        }
        if expecting_value {
            if !val_starts.is_empty() {
                *val_starts.last_mut().unwrap() = Some(out.len());
            }
            expecting_value = false;
        }
        match c {
            '"' => {
                // Check if we are in an object after a `,` and this string is NOT followed by `:`!
                if stack.last() == Some(&'{') {
                    // Look back in `out` for previous non-whitespace char: if `,` and we have a `val_start`,
                    // and after this string literal there is `,` or `}` (not `:`), open an implicit `[` at `val_start`!
                    let prev_non_ws = out.trim_end().chars().last();
                    if prev_non_ws == Some(',') {
                        if let Some(Some(vs)) = val_starts.last().copied() {
                            if let Some(after_str) = skip_json_string(raw, i) {
                                let next_non_ws = raw[after_str..].trim_start().chars().next();
                                if matches!(next_non_ws, Some(',') | Some('}')) {
                                    out.insert(vs, '[');
                                    stack.push('[');
                                    val_starts.push(None);
                                    auto_list.push(true);
                                }
                            }
                        }
                    }
                }
                in_str = true;
                out.push(c);
            }
            '{' => {
                stack.push('{');
                val_starts.push(None);
                auto_list.push(false);
                out.push('{');
            }
            '[' => {
                stack.push('[');
                val_starts.push(None);
                auto_list.push(false);
                out.push('[');
            }
            ':' => {
                if stack.last() == Some(&'{') {
                    expecting_value = true;
                }
                out.push(':');
            }
            ',' => {
                // If inside an auto-opened `[` and the next token is `"key":`, close the auto `[` before `,`!
                if auto_list.last() == Some(&true) {
                    let rest = raw[i + clen..].trim_start();
                    if rest.starts_with('"') {
                        if let Some(after_k) = skip_json_string(rest, 0) {
                            if rest[after_k..].trim_start().starts_with(':') {
                                out.push(']');
                                stack.pop();
                                val_starts.pop();
                                auto_list.pop();
                            }
                        }
                    }
                }
                out.push(',');
            }
            '}' => {
                while auto_list.last() == Some(&true) {
                    strip_trailing_comma(&mut out);
                    out.push(']');
                    stack.pop();
                    val_starts.pop();
                    auto_list.pop();
                }
                strip_trailing_comma(&mut out);
                if stack.last() == Some(&'{') {
                    stack.pop();
                    val_starts.pop();
                    auto_list.pop();
                }
                out.push('}');
            }
            ']' => {
                strip_trailing_comma(&mut out);
                if stack.last() == Some(&'[') {
                    stack.pop();
                    val_starts.pop();
                    auto_list.pop();
                }
                out.push(']');
            }
            _ => {
                out.push(c);
            }
        }
        i += clen;
    }
    out
}

fn skip_json_string(s: &str, quote_idx: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.get(quote_idx) != Some(&b'"') {
        return None;
    }
    let mut i = quote_idx + 1;
    let mut esc = false;
    while i < bytes.len() {
        let b = bytes[i];
        if esc {
            esc = false;
        } else if b == b'\\' {
            esc = true;
        } else if b == b'"' {
            return Some(i + 1);
        }
        i += 1;
    }
    None
}

fn strip_trailing_comma(out: &mut String) {
    let trimmed_len = out.trim_end().len();
    if trimmed_len > 0 && out.as_bytes()[trimmed_len - 1] == b',' {
        let ws = out[trimmed_len..].to_string();
        out.truncate(trimmed_len - 1);
        out.push_str(&ws);
    }
}

/// Exact port of `_nemo_scan_json_object(buf, start, final, cut)` from `frontend.py`.
pub fn nemo_scan_json_object(
    buf: &str,
    start: usize,
    final_chunk: bool,
    cut: Option<usize>,
) -> NemoJsonScan {
    let end_limit = cut.unwrap_or(buf.len()).min(buf.len());
    if start >= end_limit {
        return if final_chunk || cut.is_some() {
            NemoJsonScan::Bad(end_limit)
        } else {
            NemoJsonScan::Wait
        };
    }
    if buf.as_bytes()[start] != b'{' {
        return NemoJsonScan::Bad((start + 1).min(buf.len()));
    }

    let mut stack: Vec<char> = vec!['{'];
    let mut in_str = false;
    let mut esc = false;
    let mut clean = String::from("{");
    let mut i = start + 1;

    while i < end_limit {
        let ch = buf[i..end_limit].chars().next().unwrap();
        let clen = ch.len_utf8();
        if in_str {
            clean.push(ch);
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
            i += clen;
            continue;
        }
        if ch == '"' {
            // Defect repair: stray quote after scalar (`"max_tokens": 290"}` or `290",\n`)
            if nemo_preceded_by_scalar(buf, i) {
                let mut k = i + 1;
                while k < end_limit && matches!(buf.as_bytes()[k], b' ' | b'\t') {
                    k += 1;
                }
                if k >= end_limit && !final_chunk && cut.is_none() {
                    return NemoJsonScan::Wait;
                }
                if k < end_limit
                    && matches!(buf.as_bytes()[k], b',' | b'}' | b']' | b'\r' | b'\n')
                {
                    i += 1;
                    continue;
                }
            }
            in_str = true;
            clean.push(ch);
        } else if ch == '{' || ch == '[' {
            stack.push(ch);
            clean.push(ch);
        } else if ch == '}' || ch == ']' {
            // Defect repair: unclosed `[` right before `}` (only when not cut by a next `[TOOL_CALLS]`)
            if ch == '}'
                && cut.is_none()
                && stack.len() >= 2
                && stack.last() == Some(&'[')
                && stack[stack.len() - 2] == '{'
                && !clean.trim_end().ends_with(']')
            {
                clean.push(']');
                stack.pop();
            }
            let want = if ch == '}' { '{' } else { '[' };
            if stack.last() != Some(&want) {
                return NemoJsonScan::Bad(i + clen);
            }
            stack.pop();
            clean.push(ch);
            if stack.is_empty() {
                let end = i + clen;
                let tail = &buf[end..end_limit];
                let tail_lstrip = tail.trim_start_matches([' ', '\t']);
                if tail_lstrip.is_empty() && end_limit == buf.len() && !final_chunk && cut.is_none()
                {
                    return NemoJsonScan::Wait;
                }
                if let Some(first_tail) = tail_lstrip.chars().next() {
                    if matches!(first_tail, ',' | ':' | ']' | '}') {
                        return NemoJsonScan::Bad(end);
                    }
                }
                if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(&clean) {
                    return NemoJsonScan::Ok(obj, end);
                }
                let repaired = nemo_repair_object_json(&clean);
                if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(&repaired) {
                    return NemoJsonScan::Ok(obj, end);
                }
                return NemoJsonScan::Bad(end);
            }
        } else {
            clean.push(ch);
        }
        i += clen;
    }

    if final_chunk || cut.is_some() {
        NemoJsonScan::Bad(end_limit)
    } else {
        NemoJsonScan::Wait
    }
}

/// Find the earliest `needle` in `buf` that lies outside Markdown fenced code blocks and inline backticks.
fn find_outside_markdown_code(
    buf: &str,
    needle: &str,
    init_fence: Option<(char, usize)>,
    init_at_line_start: bool,
) -> Option<usize> {
    let bytes = buf.as_bytes();
    let mut fence = init_fence;
    let mut at_line_start = init_at_line_start;
    let mut inline_ticks = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        if inline_ticks == 0 && at_line_start {
            let mut k = i;
            let mut spaces = 0usize;
            while k < bytes.len() && bytes[k] == b' ' && spaces < 3 {
                k += 1;
                spaces += 1;
            }
            if k < bytes.len() && (bytes[k] == b'`' || bytes[k] == b'~') {
                let fch = bytes[k] as char;
                let mut count = 0usize;
                while k + count < bytes.len() && bytes[k + count] == fch as u8 {
                    count += 1;
                }
                if count >= 3 {
                    if let Some((open_ch, open_n)) = fence {
                        if open_ch == fch && count >= open_n {
                            let mut eol = k + count;
                            while eol < bytes.len() && matches!(bytes[eol], b' ' | b'\t' | b'\r') {
                                eol += 1;
                            }
                            if eol >= bytes.len() || bytes[eol] == b'\n' {
                                fence = None;
                                i = if eol < bytes.len() { eol + 1 } else { eol };
                                at_line_start = true;
                                continue;
                            }
                        }
                    } else {
                        fence = Some((fch, count));
                        while k < bytes.len() && bytes[k] != b'\n' {
                            k += 1;
                        }
                        i = if k < bytes.len() { k + 1 } else { k };
                        at_line_start = true;
                        continue;
                    }
                }
            }
        }

        if fence.is_none() {
            if bytes[i] == b'`' {
                let mut count = 0usize;
                while i + count < bytes.len() && bytes[i + count] == b'`' {
                    count += 1;
                }
                if inline_ticks == 0 {
                    inline_ticks = count;
                } else if count == inline_ticks {
                    inline_ticks = 0;
                }
                at_line_start = false;
                i += count;
                continue;
            }
            if inline_ticks == 0 && buf[i..].starts_with(needle) {
                return Some(i);
            }
        }

        let ch = buf[i..].chars().next().unwrap();
        if ch == '\n' {
            at_line_start = true;
            inline_ticks = 0;
        } else {
            at_line_start = false;
        }
        i += ch.len_utf8();
    }
    None
}

fn advance_fence_state(
    emitted: &str,
    fence: &mut Option<(char, usize)>,
    at_line_start: &mut bool,
) {
    let bytes = emitted.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if *at_line_start {
            let mut k = i;
            let mut spaces = 0usize;
            while k < bytes.len() && bytes[k] == b' ' && spaces < 3 {
                k += 1;
                spaces += 1;
            }
            if k < bytes.len() && (bytes[k] == b'`' || bytes[k] == b'~') {
                let fch = bytes[k] as char;
                let mut count = 0usize;
                while k + count < bytes.len() && bytes[k + count] == fch as u8 {
                    count += 1;
                }
                if count >= 3 {
                    if let Some((open_ch, open_n)) = *fence {
                        if open_ch == fch && count >= open_n {
                            *fence = None;
                        }
                    } else {
                        *fence = Some((fch, count));
                    }
                }
            }
        }
        let ch = emitted[i..].chars().next().unwrap();
        *at_line_start = ch == '\n';
        i += ch.len_utf8();
    }
}

/// Streaming parser for NemoChonk (`[THINK]...[/THINK]` + `[TOOL_CALLS]<name>[ARGS]{...}`).
pub struct NemoChonkOutputParser {
    cfg: ParserConfig,
    in_reasoning: bool,
    opening: bool,
    lead_reasoning: bool,
    strip_after_think: bool,
    buf: String,
    fence: Option<(char, usize)>,
    at_line_start: bool,
}

impl NemoChonkOutputParser {
    pub fn new(cfg: ParserConfig) -> Self {
        let start_think = cfg.start_in_thinking;
        Self {
            cfg,
            in_reasoning: start_think,
            opening: !start_think,
            lead_reasoning: start_think,
            strip_after_think: false,
            buf: String::new(),
            fence: None,
            at_line_start: true,
        }
    }

    fn emit_content(&mut self, text: &str, out: &mut Vec<ParseEvent>) {
        if !text.is_empty() {
            advance_fence_state(text, &mut self.fence, &mut self.at_line_start);
            out.push(ParseEvent::Content(text.to_string()));
        }
    }

    fn drain(&mut self, final_chunk: bool) -> Vec<ParseEvent> {
        let mut out = Vec::new();
        loop {
            if self.buf.is_empty() {
                break;
            }
            if self.in_reasoning {
                if self.lead_reasoning {
                    if self.buf.starts_with("\r\n") {
                        self.buf.drain(..2);
                    } else if self.buf.starts_with('\n') {
                        self.buf.drain(..1);
                    } else if self.buf == "\r" && !final_chunk {
                        break;
                    }
                    self.lead_reasoning = false;
                    if self.buf.is_empty() {
                        break;
                    }
                }
                if let Some(idx) = self.buf.find(NEMO_THINK_END) {
                    let thought = self.buf[..idx].to_string();
                    if !thought.is_empty() {
                        out.push(ParseEvent::Reasoning(thought));
                    }
                    self.buf.drain(..idx + NEMO_THINK_END.len());
                    self.in_reasoning = false;
                    self.opening = false;
                    self.strip_after_think = true;
                    continue;
                }
                if final_chunk {
                    let rest = std::mem::take(&mut self.buf);
                    if !rest.is_empty() {
                        out.push(ParseEvent::Reasoning(rest));
                    }
                    break;
                }
                let safe = split_partial_tag_tail(&self.buf, &[NEMO_THINK_END]);
                if safe == 0 {
                    break;
                }
                let chunk = self.buf[..safe].to_string();
                self.buf.drain(..safe);
                out.push(ParseEvent::Reasoning(chunk));
                break;
            }

            // Strip leading blank line immediately following `[/THINK]`
            if self.strip_after_think {
                let trimmed = self.buf.trim_start_matches([' ', '\t', '\r', '\n']);
                if trimmed.is_empty() && !final_chunk {
                    self.buf.clear();
                    break;
                }
                let cut = self.buf.len() - trimmed.len();
                if cut > 0 {
                    self.buf.drain(..cut);
                }
                self.strip_after_think = false;
                if self.buf.is_empty() {
                    break;
                }
            }

            // Opening check: strip any stray unassigned Tekken `<SPECIAL_\d+>` placeholders, then check `[THINK]`
            if self.opening {
                loop {
                    let trimmed = self.buf.trim_start_matches([' ', '\t', '\r', '\n']);
                    if let Some(sp_len) = match_leading_tekken_special(trimmed) {
                        let ws_len = self.buf.len() - trimmed.len();
                        self.buf.drain(..ws_len + sp_len);
                        continue;
                    }
                    if is_partial_tekken_special_prefix(trimmed) && !final_chunk {
                        return out;
                    }
                    break;
                }
                let trimmed = self.buf.trim_start_matches([' ', '\t', '\r', '\n']);
                if trimmed.is_empty() {
                    if final_chunk {
                        let rest = std::mem::take(&mut self.buf);
                        self.emit_content(&rest, &mut out);
                    }
                    break;
                }
                if trimmed.starts_with(NEMO_THINK) {
                    let ws_len = self.buf.len() - trimmed.len();
                    self.buf.drain(..ws_len + NEMO_THINK.len());
                    self.in_reasoning = true;
                    self.lead_reasoning = true;
                    self.opening = false;
                    continue;
                }
                if NEMO_THINK.starts_with(trimmed) && !final_chunk {
                    // Wait for more bytes to see if `[THINK]` completes
                    break;
                }
                self.opening = false;
            }

            // Content mode: scan for `[TOOL_CALLS]` (or reopened `[THINK]`) outside code fences/backticks
            let tc_pos = find_outside_markdown_code(
                &self.buf,
                NEMO_TC,
                self.fence,
                self.at_line_start,
            );
            let think_pos = find_outside_markdown_code(
                &self.buf,
                NEMO_THINK,
                self.fence,
                self.at_line_start,
            );

            // Handle reopened `[THINK]` if it appears before any `[TOOL_CALLS]`
            if let Some(tp) = think_pos {
                if tc_pos.map(|c| tp < c).unwrap_or(true) {
                    if tp > 0 {
                        let before = self.buf[..tp].to_string();
                        self.buf.drain(..tp);
                        self.emit_content(&before, &mut out);
                    }
                    self.buf.drain(..NEMO_THINK.len());
                    self.in_reasoning = true;
                    self.lead_reasoning = true;
                    continue;
                }
            }

            let Some(pos) = tc_pos else {
                if final_chunk {
                    let rest = std::mem::take(&mut self.buf);
                    self.emit_content(&rest, &mut out);
                    break;
                }
                let safe = split_partial_tag_tail(&self.buf, &[NEMO_TC, NEMO_THINK]);
                // Also hold trailing backticks at end of buffer so code fence detection isn't split mid-fence
                let safe = hold_trailing_backticks(&self.buf, safe);
                if safe == 0 {
                    break;
                }
                let chunk = self.buf[..safe].to_string();
                self.buf.drain(..safe);
                self.emit_content(&chunk, &mut out);
                break;
            };

            if pos > 0 {
                // Trim horizontal whitespace right before `[TOOL_CALLS]` if at start of line or trailing space
                let before = self.buf[..pos].to_string();
                self.buf.drain(..pos);
                self.emit_content(&before, &mut out);
                // Now `[TOOL_CALLS]` is at index 0
            }

            // Now `self.buf` begins with `[TOOL_CALLS]`!
            let after_tc = NEMO_TC.len();
            let next_tc = self.buf[after_tc..]
                .find(NEMO_TC)
                .map(|rel| after_tc + rel);
            let search_end = next_tc.unwrap_or(self.buf.len());
            let header_slice = &self.buf[after_tc..search_end];

            let Some(args_rel) = header_slice.find(NEMO_ARGS) else {
                if final_chunk || next_tc.is_some() {
                    // Malformed `[TOOL_CALLS]` without `[ARGS]` before EOF or next `[TOOL_CALLS]`
                    let cut_len = next_tc.unwrap_or(self.buf.len());
                    let raw = self.buf[..cut_len].to_string();
                    self.buf.drain(..cut_len);
                    self.emit_content(&raw, &mut out);
                    continue;
                }
                // Wait for `[ARGS]` to arrive; guard against runaway non-header (>256 chars or newline)
                if header_slice.len() > 256 || header_slice.contains('\n') {
                    let raw = self.buf[..after_tc].to_string();
                    self.buf.drain(..after_tc);
                    self.emit_content(&raw, &mut out);
                    continue;
                }
                break;
            };

            let raw_header = &header_slice[..args_rel];
            let raw_name = if let Some(cid_idx) = raw_header.find(NEMO_CALL_ID) {
                raw_header[..cid_idx].trim()
            } else {
                raw_header.trim()
            };

            let mut json_start = after_tc + args_rel + NEMO_ARGS.len();
            while json_start < search_end
                && matches!(
                    self.buf.as_bytes()[json_start],
                    b' ' | b'\t' | b'\r' | b'\n'
                )
            {
                json_start += 1;
            }
            if json_start >= search_end {
                if final_chunk || next_tc.is_some() {
                    let cut_len = next_tc.unwrap_or(self.buf.len());
                    let raw = self.buf[..cut_len].to_string();
                    self.buf.drain(..cut_len);
                    self.emit_content(&raw, &mut out);
                    continue;
                }
                break;
            }

            match nemo_scan_json_object(&self.buf, json_start, final_chunk, next_tc) {
                NemoJsonScan::Wait => break,
                NemoJsonScan::Bad(bad_end) => {
                    let cut_len = bad_end.max(after_tc).min(self.buf.len());
                    let raw = self.buf[..cut_len].to_string();
                    self.buf.drain(..cut_len);
                    self.emit_content(&raw, &mut out);
                }
                NemoJsonScan::Ok(args_map, obj_end) => {
                    let resolved = if self.cfg.allow_tools {
                        resolve_tool_name(raw_name, self.cfg.tool_schemas.as_ref())
                    } else {
                        None
                    };
                    if let Some(tool_name) = resolved {
                        let schema = self
                            .cfg
                            .tool_schemas
                            .as_ref()
                            .and_then(|m| m.get(&tool_name));
                        let coerced = nemo_coerce_args(args_map, schema);
                        self.buf.drain(..obj_end);
                        // Consume single trailing newline after tool call if present
                        if self.buf.starts_with("\r\n") {
                            self.buf.drain(..2);
                        } else if self.buf.starts_with('\n') {
                            self.buf.drain(..1);
                        }
                        emit_tool_events(&mut out, tool_name, Value::Object(coerced));
                    } else {
                        let raw = self.buf[..obj_end].to_string();
                        self.buf.drain(..obj_end);
                        self.emit_content(&raw, &mut out);
                    }
                }
            }
        }
        out
    }
}

fn match_leading_tekken_special(s: &str) -> Option<usize> {
    let rest = s.strip_prefix("<SPECIAL_")?;
    let digits = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if (1..=4).contains(&digits) && rest.as_bytes().get(digits) == Some(&b'>') {
        Some("<SPECIAL_".len() + digits + 1)
    } else {
        None
    }
}

fn is_partial_tekken_special_prefix(s: &str) -> bool {
    const PFX: &str = "<SPECIAL_";
    if s.is_empty() {
        return false;
    }
    if s.len() <= PFX.len() {
        return PFX.starts_with(s);
    }
    if let Some(rest) = s.strip_prefix(PFX) {
        return rest.len() <= 4 && rest.bytes().all(|b| b.is_ascii_digit());
    }
    false
}

fn hold_trailing_backticks(buf: &str, safe: usize) -> usize {
    let mut end = safe;
    while end > 0 && matches!(buf.as_bytes()[end - 1], b'`' | b'~' | b' ') {
        if safe - end >= 6 {
            break;
        }
        end -= 1;
    }
    while end > 0 && !buf.is_char_boundary(end) {
        end -= 1;
    }
    end
}

impl OutputParser for NemoChonkOutputParser {
    fn feed(&mut self, piece: &str) -> Vec<ParseEvent> {
        if piece.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(piece);
        self.drain(false)
    }

    fn finish(&mut self) -> Vec<ParseEvent> {
        self.drain(true)
    }

    fn live_state(&self) -> LiveParserState {
        if self.in_reasoning {
            LiveParserState::Reasoning
        } else {
            LiveParserState::Content
        }
    }

    fn live_dialect(&self) -> LiveTurnDialect {
        LiveTurnDialect::NemoChonk
    }

    fn start_reply(&mut self) {
        self.in_reasoning = false;
        self.opening = true;
        self.lead_reasoning = false;
        self.strip_after_think = false;
        self.fence = None;
        self.at_line_start = true;
    }

    fn can_wrap_reasoning(&self) -> bool {
        self.in_reasoning
            && !self
                .buf
                .trim_end()
                .ends_with(['[', '/', 'T', 'H', 'I', 'N', 'K'])
    }

    fn wrap_up_text(&self, budget_zero: bool) -> &'static str {
        if budget_zero {
            "[/THINK]"
        } else {
            "\n\nI have thought about this long enough; time to give my answer.\n[/THINK]"
        }
    }
}

// ============================================================================
// 2. Qwen3.5 / Qwen4 / ChatML / DeepSeek DSML / GLM-5 Output Parser
// ============================================================================

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TC_OPEN: &str = "<tool_call>";
const TC_CLOSE: &str = "</tool_call>";
const DSML_FC_OPEN: &str = "<｜DSML｜function_calls>";
const DSML_FC_CLOSE: &str = "</｜DSML｜function_calls>";
const DSML_TC_OPEN: &str = "<｜DSML｜tool_calls>";
const DSML_TC_CLOSE: &str = "</｜DSML｜tool_calls>";
const DSML_ASCII_OPEN: &str = "<|DSML|function_calls>";
const DSML_ASCII_CLOSE: &str = "</|DSML|function_calls>";

/// Coerce an XML/string tool parameter value according to a JSON Schema property (for Qwen3.5 XML, GLM-5, DSML, Muse).
pub fn coerce_xml_param_value(raw: &str, prop: Option<&Value>) -> Value {
    // Strip single leading/trailing formatting newline added around XML parameter bodies.
    let stripped = raw
        .strip_prefix("\r\n")
        .or_else(|| raw.strip_prefix('\n'))
        .unwrap_or(raw);
    let stripped = stripped
        .strip_suffix("\r\n")
        .or_else(|| stripped.strip_suffix('\n'))
        .unwrap_or(stripped);

    let types = prop.map(schema_types).unwrap_or_default();
    if types.contains("string") && types.len() == 1 {
        return Value::String(stripped.to_string());
    }
    let st = stripped.trim();
    if !types.is_empty() && !types.contains("string") {
        if types.contains("boolean") {
            if st.eq_ignore_ascii_case("true") {
                return Value::Bool(true);
            }
            if st.eq_ignore_ascii_case("false") {
                return Value::Bool(false);
            }
        }
        if types.contains("integer") && is_clean_int_str(st) {
            if let Ok(iv) = st.parse::<i64>() {
                return json!(iv);
            }
        }
        if types.contains("number") {
            if is_clean_int_str(st) {
                if let Ok(iv) = st.parse::<i64>() {
                    return json!(iv);
                }
            }
            if let Ok(fv) = st.parse::<f64>() {
                if fv.is_finite() {
                    return json!(fv);
                }
            }
        }
        if (types.contains("array") && st.starts_with('['))
            || (types.contains("object") && st.starts_with('{'))
        {
            if let Ok(v) = serde_json::from_str::<Value>(st) {
                return v;
            }
            let repaired = nemo_repair_object_json(st);
            if let Ok(v) = serde_json::from_str::<Value>(&repaired) {
                return v;
            }
        }
        if types.contains("array") {
            let item_types = prop
                .and_then(|p| p.get("items"))
                .map(schema_types)
                .unwrap_or_default();
            if item_types.is_empty() || item_types.contains("string") {
                return Value::Array(vec![Value::String(stripped.to_string())]);
            }
        }
    } else if types.is_empty() {
        // Untyped schema fallback: parse clean JSON literals if valid
        if (st.starts_with('{') && st.ends_with('}'))
            || (st.starts_with('[') && st.ends_with(']'))
            || st == "true"
            || st == "false"
            || is_clean_int_str(st)
        {
            if let Ok(v) = serde_json::from_str::<Value>(st) {
                return v;
            }
        }
    } else if types.contains("string") && types.len() > 1 {
        // Union type (e.g. `["array", "string"]` or `["null", "integer"]`): prefer structured non-string if exact
        if types.contains("null") && (st.is_empty() || st == "null") {
            return Value::Null;
        }
        if (types.contains("array") && st.starts_with('['))
            || (types.contains("object") && st.starts_with('{'))
        {
            if let Ok(v) = serde_json::from_str::<Value>(st) {
                return v;
            }
        }
    }
    Value::String(stripped.to_string())
}

/// Parse `<tool_call>...</tool_call>` body supporting:
/// 1. JSON `{"name": "...", "arguments": {...}}` (with optional markdown code fence and stringified arguments)
/// 2. Qwen3.5 XML `<function=name><parameter=k>v</parameter>...</function>`
/// 3. GLM-5 `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value>...</tool_call>`
/// 4. `<invoke name="..."><parameter name="...">...</parameter></invoke>`
pub fn parse_tool_call_body(
    raw_body: &str,
    schemas: Option<&HashMap<String, ToolSchema>>,
) -> Option<(String, Value)> {
    let mut body = raw_body.trim();
    if body.starts_with("```") {
        if let Some(nl) = body.find('\n') {
            body = &body[nl + 1..];
            if let Some(end_fence) = body.rfind("```") {
                body = body[..end_fence].trim();
            }
        }
    }

    // 1. Qwen3.5 XML: `<function=NAME>...</function>`
    if let Some(fn_pos) = body.find("<function=") {
        let after = &body[fn_pos + "<function=".len()..];
        let gt = after.find('>')?;
        let raw_name = after[..gt].trim().trim_matches(['"', '\'']);
        let name = resolve_tool_name(raw_name, schemas)?;
        let schema = schemas.and_then(|m| m.get(&name));
        let inner_all = &after[gt + 1..];
        let inner = if let Some(end_fn) = inner_all.rfind("</function>") {
            &inner_all[..end_fn]
        } else {
            inner_all
        };
        let mut args = Map::new();
        let mut cur = inner;
        while let Some(p_pos) = cur.find("<parameter=") {
            let p_after = &cur[p_pos + "<parameter=".len()..];
            let Some(p_gt) = p_after.find('>') else {
                break;
            };
            let param_name = p_after[..p_gt].trim().trim_matches(['"', '\'']).to_string();
            let val_rest = &p_after[p_gt + 1..];
            let (raw_val, next_cur) = if let Some(close_p) = val_rest.find("</parameter>") {
                (&val_rest[..close_p], &val_rest[close_p + "</parameter>".len()..])
            } else if let Some(next_p) = val_rest.find("<parameter=") {
                (&val_rest[..next_p], &val_rest[next_p..])
            } else {
                (val_rest, "")
            };
            let prop = schema.and_then(|s| s.properties.get(&param_name));
            args.insert(param_name, coerce_xml_param_value(raw_val, prop));
            cur = next_cur;
        }
        return Some((name, Value::Object(args)));
    }

    // 2. GLM-5 `<arg_key>K</arg_key><arg_value>V</arg_value>`
    if body.contains("<arg_key>") {
        let first_ak = body.find("<arg_key>")?;
        let raw_name = body[..first_ak].trim();
        let name = resolve_tool_name(raw_name, schemas)?;
        let schema = schemas.and_then(|m| m.get(&name));
        let mut args = Map::new();
        let mut cur = &body[first_ak..];
        while let Some(ak) = cur.find("<arg_key>") {
            let after_ak = &cur[ak + "<arg_key>".len()..];
            let Some(ak_end) = after_ak.find("</arg_key>") else {
                break;
            };
            let key = after_ak[..ak_end].trim().to_string();
            let after_key = &after_ak[ak_end + "</arg_key>".len()..];
            let Some(av) = after_key.find("<arg_value>") else {
                break;
            };
            let val_start = &after_key[av + "<arg_value>".len()..];
            let (raw_val, next_cur) = if let Some(av_end) = val_start.find("</arg_value>") {
                (&val_start[..av_end], &val_start[av_end + "</arg_value>".len()..])
            } else {
                (val_start, "")
            };
            let prop = schema.and_then(|s| s.properties.get(&key));
            args.insert(key, coerce_xml_param_value(raw_val, prop));
            cur = next_cur;
        }
        return Some((name, Value::Object(args)));
    }

    // 3. `<invoke name="...">` XML recovery
    if body.contains("<invoke ") {
        let calls = parse_invoke_blocks(body, "invoke", "parameter", schemas);
        return calls.into_iter().next();
    }

    // 4. JSON `{"name": "...", "arguments": {...}}` (or `"parameters"`)
    let parsed_json: Value = serde_json::from_str(body).or_else(|_| {
        let repaired = nemo_repair_object_json(body);
        serde_json::from_str(&repaired)
    }).ok()?;
    let obj = parsed_json.as_object()?;
    let raw_name = obj
        .get("name")
        .or_else(|| obj.get("tool"))
        .and_then(|v| v.as_str())?;
    let name = resolve_tool_name(raw_name, schemas)?;
    let raw_args = obj
        .get("arguments")
        .or_else(|| obj.get("parameters"))
        .or_else(|| obj.get("args"))
        .cloned()
        .unwrap_or_else(|| json!({}));
    let args_val = match raw_args {
        Value::Object(m) => Value::Object(m),
        Value::String(s) => serde_json::from_str::<Value>(&s)
            .ok()
            .filter(|v| v.is_object())
            .unwrap_or_else(|| json!({})),
        Value::Null => json!({}),
        other => other,
    };
    Some((name, args_val))
}

fn parse_invoke_blocks(
    body: &str,
    invoke_tag: &str,
    param_tag: &str,
    schemas: Option<&HashMap<String, ToolSchema>>,
) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    let open_pat = format!("<{invoke_tag}");
    let close_pat = format!("</{invoke_tag}>");
    let p_open = format!("<{param_tag}");
    let p_close = format!("</{param_tag}>");

    let mut cur = body;
    while let Some(idx) = cur.find(&open_pat) {
        let after = &cur[idx + open_pat.len()..];
        let Some(gt) = after.find('>') else { break };
        let attrs = &after[..gt];
        let Some(raw_name) = extract_xml_attr(attrs, "name") else {
            cur = &after[gt + 1..];
            continue;
        };
        let rest = &after[gt + 1..];
        let (inv_body, next_cur) = if let Some(end_idx) = rest.find(&close_pat) {
            (&rest[..end_idx], &rest[end_idx + close_pat.len()..])
        } else {
            (rest, "")
        };
        cur = next_cur;

        let Some(name) = resolve_tool_name(&raw_name, schemas) else {
            continue;
        };
        let schema = schemas.and_then(|m| m.get(&name));
        let mut args = Map::new();
        let mut pcur = inv_body;
        while let Some(pidx) = pcur.find(&p_open) {
            let pafter = &pcur[pidx + p_open.len()..];
            let Some(pgt) = pafter.find('>') else { break };
            let pattrs = &pafter[..pgt];
            let pname = extract_xml_attr(pattrs, "name").unwrap_or_default();
            let force_str = extract_xml_attr(pattrs, "string")
                .map(|v| v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            let prest = &pafter[pgt + 1..];
            // Parameter-aware closing scan: find next `</param_tag>`.
            let (pval, pnext) = if let Some(pend) = prest.find(&p_close) {
                (&prest[..pend], &prest[pend + p_close.len()..])
            } else {
                (prest, "")
            };
            pcur = pnext;
            if !pname.is_empty() {
                let val = if force_str {
                    Value::String(pval.to_string())
                } else {
                    let prop = schema.and_then(|s| s.properties.get(&pname));
                    coerce_xml_param_value(pval, prop)
                };
                args.insert(pname, val);
            }
        }
        out.push((name, Value::Object(args)));
    }
    out
}

fn extract_xml_attr(attrs: &str, key: &str) -> Option<String> {
    let pat = format!("{key}=");
    let pos = attrs.find(&pat)?;
    let rest = attrs[pos + pat.len()..].trim_start();
    let quote = rest.chars().next()?;
    if quote == '"' || quote == '\'' {
        let inner = &rest[1..];
        let end = inner.find(quote)?;
        Some(inner[..end].to_string())
    } else {
        let end = rest
            .find(|c: char| c.is_whitespace() || c == '>' || c == '/')
            .unwrap_or(rest.len());
        Some(rest[..end].to_string())
    }
}

/// Check whether `</think>` at `pos` is quoted inline on the same line (e.g. `` `</think>` `` or `"</think>"`),
/// taking `emitted_line_prefix` (already-drained text on the current line) into account.
fn is_quoted_think_close(emitted_line_prefix: &str, buf: &str, pos: usize) -> bool {
    let before_owned: String;
    let before: &str = if let Some(nl) = buf[..pos].rfind('\n') {
        &buf[nl + 1..pos]
    } else {
        before_owned = format!("{emitted_line_prefix}{}", &buf[..pos]);
        &before_owned
    };
    let after_pos = pos + THINK_CLOSE.len();
    let line_end = buf[after_pos..]
        .find('\n')
        .map(|i| after_pos + i)
        .unwrap_or(buf.len());
    let after = &buf[after_pos..line_end];
    for q in ['`', '"', '\''] {
        let b_trimmed = before.trim_end_matches(' ');
        let a_trimmed = after.trim_start_matches(' ');
        if b_trimmed.ends_with(q) && a_trimmed.starts_with(q) {
            return true;
        }
    }
    false
}

fn update_line_prefix(prefix: &mut String, emitted: &str) {
    if let Some(nl) = emitted.rfind('\n') {
        prefix.clear();
        prefix.push_str(&emitted[nl + 1..]);
    } else {
        prefix.push_str(emitted);
    }
}

pub struct ChatMlOutputParser {
    cfg: ParserConfig,
    in_reasoning: bool,
    opening: bool,
    lead_reasoning: bool,
    strip_after_think: bool,
    in_tool: Option<&'static str>, // expected closing tag
    buf: String,
    reasoning_line_prefix: String,
}

impl ChatMlOutputParser {
    pub fn new(cfg: ParserConfig) -> Self {
        let start_think = cfg.start_in_thinking;
        Self {
            cfg,
            in_reasoning: start_think,
            opening: !start_think,
            lead_reasoning: start_think,
            strip_after_think: false,
            in_tool: None,
            buf: String::new(),
            reasoning_line_prefix: String::new(),
        }
    }

    fn find_unquoted_think_close(&self, final_chunk: bool) -> Result<Option<usize>, ()> {
        let mut search_from = 0usize;
        while let Some(rel) = self.buf[search_from..].find(THINK_CLOSE) {
            let pos = search_from + rel;
            let after_pos = pos + THINK_CLOSE.len();
            if !final_chunk {
                let before_owned: String;
                let before: &str = if let Some(nl) = self.buf[..pos].rfind('\n') {
                    &self.buf[nl + 1..pos]
                } else {
                    before_owned = format!("{}{}", self.reasoning_line_prefix, &self.buf[..pos]);
                    &before_owned
                };
                let before_trimmed = before.trim_end_matches(' ');
                let after = &self.buf[after_pos..];
                if before_trimmed.ends_with(['`', '"', '\''])
                    && !after.contains('\n')
                    && after.trim_matches(' ').is_empty()
                {
                    return Err(());
                }
            }
            if is_quoted_think_close(&self.reasoning_line_prefix, &self.buf, pos) {
                search_from = after_pos;
                continue;
            }
            return Ok(Some(pos));
        }
        Ok(None)
    }

    fn drain(&mut self, final_chunk: bool) -> Vec<ParseEvent> {
        let mut out = Vec::new();
        loop {
            if self.buf.is_empty() {
                break;
            }
            if self.in_reasoning {
                if self.lead_reasoning {
                    if self.buf.starts_with("\r\n") {
                        self.buf.drain(..2);
                    } else if self.buf.starts_with('\n') {
                        self.buf.drain(..1);
                    } else if self.buf == "\r" && !final_chunk {
                        break;
                    }
                    self.lead_reasoning = false;
                    if self.buf.is_empty() {
                        break;
                    }
                }
                match self.find_unquoted_think_close(final_chunk) {
                    Err(()) => break,
                    Ok(Some(idx)) => {
                        let thought = self.buf[..idx].to_string();
                        if !thought.is_empty() {
                            out.push(ParseEvent::Reasoning(thought));
                        }
                        self.buf.drain(..idx + THINK_CLOSE.len());
                        self.reasoning_line_prefix.clear();
                        self.in_reasoning = false;
                        self.opening = false;
                        self.strip_after_think = true;
                        continue;
                    }
                    Ok(None) => {}
                }
                if final_chunk {
                    let rest = std::mem::take(&mut self.buf);
                    if !rest.is_empty() {
                        out.push(ParseEvent::Reasoning(rest));
                    }
                    self.reasoning_line_prefix.clear();
                    break;
                }
                let safe = split_partial_tag_tail(&self.buf, &[THINK_CLOSE]);
                if safe == 0 {
                    break;
                }
                let chunk = self.buf[..safe].to_string();
                self.buf.drain(..safe);
                update_line_prefix(&mut self.reasoning_line_prefix, &chunk);
                out.push(ParseEvent::Reasoning(chunk));
                break;
            }

            if self.strip_after_think {
                let trimmed = self.buf.trim_start_matches(['\r', '\n']);
                if trimmed.is_empty() && !final_chunk {
                    self.buf.clear();
                    break;
                }
                let cut = self.buf.len() - trimmed.len();
                if cut > 0 {
                    self.buf.drain(..cut);
                }
                self.strip_after_think = false;
                if self.buf.is_empty() {
                    break;
                }
            }

            if let Some(close_tag) = self.in_tool {
                if let Some(end_idx) = self.buf.find(close_tag) {
                    let raw_body = self.buf[..end_idx].to_string();
                    self.buf.drain(..end_idx + close_tag.len());
                    self.in_tool = None;
                    if self.buf.starts_with("\r\n") {
                        self.buf.drain(..2);
                    } else if self.buf.starts_with('\n') {
                        self.buf.drain(..1);
                    }
                    if close_tag == TC_CLOSE {
                        if let Some((name, args)) =
                            parse_tool_call_body(&raw_body, self.cfg.tool_schemas.as_ref())
                        {
                            emit_tool_events(&mut out, name, args);
                        } else {
                            out.push(ParseEvent::Content(format!(
                                "{TC_OPEN}{raw_body}{TC_CLOSE}"
                            )));
                        }
                    } else {
                        // DSML block (`<｜DSML｜invoke ...>`)
                        let invoke_tag = if raw_body.contains("<｜DSML｜invoke") {
                            ("｜DSML｜invoke", "｜DSML｜parameter")
                        } else {
                            ("|DSML|invoke", "|DSML|parameter")
                        };
                        let calls = parse_invoke_blocks(
                            &raw_body,
                            invoke_tag.0,
                            invoke_tag.1,
                            self.cfg.tool_schemas.as_ref(),
                        );
                        if calls.is_empty() {
                            out.push(ParseEvent::Content(raw_body));
                        } else {
                            for (name, args) in calls {
                                emit_tool_events(&mut out, name, args);
                            }
                        }
                    }
                    continue;
                }
                if final_chunk {
                    // Try lenient recovery on unclosed tool call at EOF
                    let raw_body = std::mem::take(&mut self.buf);
                    self.in_tool = None;
                    if let Some((name, args)) =
                        parse_tool_call_body(&raw_body, self.cfg.tool_schemas.as_ref())
                    {
                        emit_tool_events(&mut out, name, args);
                    } else {
                        out.push(ParseEvent::Content(raw_body));
                    }
                }
                break;
            }

            if self.opening {
                let trimmed = self.buf.trim_start_matches([' ', '\t', '\r', '\n']);
                if trimmed.is_empty() {
                    if final_chunk {
                        let rest = std::mem::take(&mut self.buf);
                        if !rest.is_empty() {
                            out.push(ParseEvent::Content(rest));
                        }
                    }
                    break;
                }
                if trimmed.starts_with(THINK_OPEN) {
                    let ws_len = self.buf.len() - trimmed.len();
                    self.buf.drain(..ws_len + THINK_OPEN.len());
                    self.in_reasoning = true;
                    self.lead_reasoning = true;
                    self.opening = false;
                    continue;
                }
                if THINK_OPEN.starts_with(trimmed) && !final_chunk {
                    break;
                }
                self.opening = false;
            }

            // Strip stray leading `</think>` in content
            if let Some(stray) = self.buf.find(THINK_CLOSE) {
                let tool_first = self
                    .earliest_tool_open()
                    .map(|(p, _, _)| p < stray)
                    .unwrap_or(false);
                if !tool_first && !is_quoted_think_close("", &self.buf, stray) {
                    if stray > 0 {
                        out.push(ParseEvent::Content(self.buf[..stray].to_string()));
                    }
                    self.buf.drain(..stray + THINK_CLOSE.len());
                    continue;
                }
            }

            if let Some((pos, open_len, close_tag)) = self.earliest_tool_open() {
                if pos > 0 {
                    out.push(ParseEvent::Content(self.buf[..pos].to_string()));
                }
                self.buf.drain(..pos + open_len);
                self.in_tool = Some(close_tag);
                continue;
            }

            if final_chunk {
                let rest = std::mem::take(&mut self.buf);
                if !rest.is_empty() {
                    out.push(ParseEvent::Content(rest));
                }
                break;
            }
            let safe = split_partial_tag_tail(
                &self.buf,
                &[
                    TC_OPEN,
                    THINK_OPEN,
                    THINK_CLOSE,
                    DSML_FC_OPEN,
                    DSML_TC_OPEN,
                    DSML_ASCII_OPEN,
                ],
            );
            if safe == 0 {
                break;
            }
            let chunk = self.buf[..safe].to_string();
            self.buf.drain(..safe);
            out.push(ParseEvent::Content(chunk));
            break;
        }
        out
    }

    fn earliest_tool_open(&self) -> Option<(usize, usize, &'static str)> {
        if !self.cfg.allow_tools {
            return None;
        }
        let candidates: &[(&str, &'static str)] = &[
            (TC_OPEN, TC_CLOSE),
            (DSML_FC_OPEN, DSML_FC_CLOSE),
            (DSML_TC_OPEN, DSML_TC_CLOSE),
            (DSML_ASCII_OPEN, DSML_ASCII_CLOSE),
        ];
        let mut best: Option<(usize, usize, &'static str)> = None;
        for &(open, close) in candidates {
            if let Some(pos) = self.buf.find(open) {
                if best.map(|(bp, _, _)| pos < bp).unwrap_or(true) {
                    best = Some((pos, open.len(), close));
                }
            }
        }
        best
    }
}

impl OutputParser for ChatMlOutputParser {
    fn feed(&mut self, piece: &str) -> Vec<ParseEvent> {
        if piece.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(piece);
        self.drain(false)
    }

    fn finish(&mut self) -> Vec<ParseEvent> {
        self.drain(true)
    }

    fn live_state(&self) -> LiveParserState {
        if self.in_reasoning {
            LiveParserState::Reasoning
        } else {
            LiveParserState::Content
        }
    }

    fn live_dialect(&self) -> LiveTurnDialect {
        LiveTurnDialect::ChatMl {
            compact_think: self.cfg.compact_think,
        }
    }

    fn start_reply(&mut self) {
        self.in_reasoning = false;
        self.opening = true;
        self.in_tool = None;
    }

    fn can_wrap_reasoning(&self) -> bool {
        self.in_reasoning && self.in_tool.is_none() && !self.buf.trim_end().ends_with('<')
    }

    fn wrap_up_text(&self, budget_zero: bool) -> &'static str {
        if budget_zero && self.cfg.compact_think {
            "</think>"
        } else if budget_zero {
            "</think>\n\n"
        } else {
            "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n"
        }
    }
}

// ============================================================================
// 3. Muse Glimmer Output Parser (`<|thought|>...` & `<|start|>assistant to=...` ATEM)
// ============================================================================

const MUSE_THOUGHT_OPEN: &str = "<|thought|>";
const MUSE_THOUGHT_CLOSE: &str = "<|end_of_thought|>";
const MUSE_TC_OPEN: &str = "<|tool_call|>";
const MUSE_TC_CLOSE: &str = "<|tool_call_end|>";
const MUSE_START: &str = "<|start|>";
const MUSE_MSG: &str = "<|message|>";
const MUSE_EOM: &str = "<|eom|>";
const MUSE_EOT: &str = "<|eot|>";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MuseMode {
    Idle,
    TagThought,
    TagTool(&'static str),
    ChannelHeader,
    ChannelSelf,
    ChannelUser,
    ChannelTool,
}

pub struct MuseGlimmerOutputParser {
    cfg: ParserConfig,
    mode: MuseMode,
    channel_recipient: String,
    buf: String,
    emitted_any: bool,
}

fn looks_like_bare_muse_header(buf: &str) -> bool {
    let trimmed = buf.trim_start_matches([' ', '\t', '\r', '\n']);
    trimmed.starts_with("to=")
        || trimmed.starts_with("assistant ")
        || trimmed.starts_with("assistant\t")
        || trimmed.starts_with(MUSE_START)
}

fn is_partial_bare_muse_header(buf: &str) -> bool {
    let trimmed = buf.trim_start_matches([' ', '\t', '\r', '\n']);
    if trimmed.is_empty() {
        return true;
    }
    ["to=", "assistant ", MUSE_START]
        .iter()
        .any(|prefix| prefix.starts_with(trimmed))
}

impl MuseGlimmerOutputParser {
    pub fn new(cfg: ParserConfig) -> Self {
        let mode = if cfg.start_in_thinking {
            MuseMode::TagThought
        } else {
            MuseMode::Idle
        };
        Self {
            cfg,
            mode,
            channel_recipient: String::new(),
            buf: String::new(),
            emitted_any: false,
        }
    }

    fn drain(&mut self, final_chunk: bool) -> Vec<ParseEvent> {
        let mut out = Vec::new();
        loop {
            if self.buf.is_empty() {
                break;
            }
            match self.mode {
                MuseMode::TagThought => {
                    // When the prompt ends with `<|start|>assistant` (or `<|start|>assistant `),
                    // Muse Glimmer 1.5 starts generating `to=self<|message|>...` or `<|start|>...`
                    // even though `start_in_thinking` was set. Detect that header before emitting
                    // anything as TagThought so channel tags never leak into reasoning.
                    if !self.emitted_any {
                        let trimmed = self.buf.trim_start_matches([' ', '\t', '\r', '\n']);
                        if trimmed.starts_with(MUSE_START) {
                            let lead = self.buf.len() - trimmed.len();
                            self.buf.drain(..lead + MUSE_START.len());
                            self.mode = MuseMode::ChannelHeader;
                            continue;
                        }
                        if looks_like_bare_muse_header(&self.buf) {
                            if self.buf.contains(MUSE_MSG) {
                                self.mode = MuseMode::ChannelHeader;
                                continue;
                            } else if !final_chunk && self.buf.len() < 96 {
                                break;
                            }
                        } else if !final_chunk
                            && self.buf.len() < 32
                            && is_partial_bare_muse_header(&self.buf)
                        {
                            break;
                        }
                    }

                    let close_match = [
                        MUSE_THOUGHT_CLOSE,
                        THINK_CLOSE,
                        MUSE_EOM,
                        MUSE_EOT,
                        MUSE_START,
                    ]
                    .iter()
                    .filter_map(|t| self.buf.find(t).map(|p| (p, *t)))
                    .min_by_key(|(p, _)| *p);
                    if let Some((idx, tag)) = close_match {
                        let thought = self.buf[..idx].to_string();
                        if !thought.is_empty() {
                            self.emitted_any = true;
                            out.push(ParseEvent::Reasoning(thought));
                        }
                        self.buf.drain(..idx + tag.len());
                        if tag == MUSE_START {
                            self.mode = MuseMode::ChannelHeader;
                        } else {
                            let trimmed_len =
                                self.buf.len() - self.buf.trim_start_matches(['\r', '\n']).len();
                            if trimmed_len > 0 {
                                self.buf.drain(..trimmed_len);
                            }
                            self.mode = MuseMode::Idle;
                        }
                        continue;
                    }
                    if final_chunk {
                        let rest = std::mem::take(&mut self.buf);
                        if !rest.is_empty() {
                            self.emitted_any = true;
                            out.push(ParseEvent::Reasoning(rest));
                        }
                        break;
                    }
                    let safe = split_partial_tag_tail(
                        &self.buf,
                        &[
                            MUSE_THOUGHT_CLOSE,
                            THINK_CLOSE,
                            MUSE_EOM,
                            MUSE_EOT,
                            MUSE_START,
                        ],
                    );
                    if safe == 0 {
                        break;
                    }
                    let chunk = self.buf[..safe].to_string();
                    self.buf.drain(..safe);
                    self.emitted_any = true;
                    out.push(ParseEvent::Reasoning(chunk));
                    break;
                }
                MuseMode::TagTool(close_tag) => {
                    if let Some(idx) = self.buf.find(close_tag) {
                        let body = self.buf[..idx].to_string();
                        self.buf.drain(..idx + close_tag.len());
                        self.mode = MuseMode::Idle;
                        self.emitted_any = true;
                        if let Some((name, args)) =
                            parse_tool_call_body(&body, self.cfg.tool_schemas.as_ref())
                        {
                            emit_tool_events(&mut out, name, args);
                        } else if body.contains("<atem:invoke") {
                            for (name, args) in parse_invoke_blocks(
                                &body,
                                "atem:invoke",
                                "atem:parameter",
                                self.cfg.tool_schemas.as_ref(),
                            ) {
                                emit_tool_events(&mut out, name, args);
                            }
                        } else {
                            out.push(ParseEvent::Content(body));
                        }
                        continue;
                    }
                    if final_chunk {
                        let body = std::mem::take(&mut self.buf);
                        self.mode = MuseMode::Idle;
                        self.emitted_any = true;
                        if let Some((name, args)) =
                            parse_tool_call_body(&body, self.cfg.tool_schemas.as_ref())
                        {
                            emit_tool_events(&mut out, name, args);
                        } else {
                            out.push(ParseEvent::Content(body));
                        }
                    }
                    break;
                }
                MuseMode::ChannelHeader => {
                    if let Some(idx) = self.buf.find(MUSE_MSG) {
                        let hdr = self.buf[..idx].trim().to_string();
                        self.buf.drain(..idx + MUSE_MSG.len());
                        self.emitted_any = true;
                        let to = hdr
                            .split_whitespace()
                            .find_map(|tok| tok.strip_prefix("to="))
                            .unwrap_or("user")
                            .to_ascii_lowercase();
                        self.channel_recipient = to.clone();
                        self.mode = if matches!(to.as_str(), "self" | "thought") {
                            MuseMode::ChannelSelf
                        } else if matches!(to.as_str(), "user" | "commentary" | "final") {
                            MuseMode::ChannelUser
                        } else {
                            MuseMode::ChannelTool
                        };
                        continue;
                    }
                    if final_chunk {
                        let rest = std::mem::take(&mut self.buf);
                        self.mode = MuseMode::Idle;
                        if !rest.is_empty() {
                            self.emitted_any = true;
                            out.push(ParseEvent::Content(rest));
                        }
                    }
                    break;
                }
                MuseMode::ChannelSelf => {
                    let close_match = [MUSE_EOM, MUSE_EOT, MUSE_START]
                        .iter()
                        .filter_map(|t| self.buf.find(t).map(|p| (p, *t)))
                        .min_by_key(|(p, _)| *p);
                    if let Some((idx, tag)) = close_match {
                        let thought = self.buf[..idx].to_string();
                        if !thought.is_empty() {
                            self.emitted_any = true;
                            out.push(ParseEvent::Reasoning(thought));
                        }
                        if tag == MUSE_START {
                            self.buf.drain(..idx + MUSE_START.len());
                            self.mode = MuseMode::ChannelHeader;
                        } else {
                            self.buf.drain(..idx + tag.len());
                            self.mode = MuseMode::Idle;
                        }
                        continue;
                    }
                    if final_chunk {
                        let rest = std::mem::take(&mut self.buf);
                        if !rest.is_empty() {
                            self.emitted_any = true;
                            out.push(ParseEvent::Reasoning(rest));
                        }
                        break;
                    }
                    let safe =
                        split_partial_tag_tail(&self.buf, &[MUSE_EOM, MUSE_EOT, MUSE_START]);
                    if safe == 0 {
                        break;
                    }
                    let chunk = self.buf[..safe].to_string();
                    self.buf.drain(..safe);
                    self.emitted_any = true;
                    out.push(ParseEvent::Reasoning(chunk));
                    break;
                }
                MuseMode::ChannelTool => {
                    let close_match = [MUSE_EOT, MUSE_EOM, MUSE_START]
                        .iter()
                        .filter_map(|t| self.buf.find(t).map(|p| (p, *t)))
                        .min_by_key(|(p, _)| *p);
                    if let Some((idx, tag)) = close_match {
                        let body = self.buf[..idx].to_string();
                        self.buf.drain(..idx + tag.len());
                        self.mode = if tag == MUSE_START {
                            MuseMode::ChannelHeader
                        } else {
                            MuseMode::Idle
                        };
                        self.emitted_any = true;
                        self.parse_muse_tool_channel(&body, &mut out);
                        continue;
                    }
                    if final_chunk {
                        let body = std::mem::take(&mut self.buf);
                        self.mode = MuseMode::Idle;
                        self.emitted_any = true;
                        self.parse_muse_tool_channel(&body, &mut out);
                    }
                    break;
                }
                MuseMode::Idle | MuseMode::ChannelUser => {
                    // Check for opening tags
                    let mut tags: Vec<(&str, MuseMode)> = vec![
                        (MUSE_THOUGHT_OPEN, MuseMode::TagThought),
                        (THINK_OPEN, MuseMode::TagThought),
                        (MUSE_START, MuseMode::ChannelHeader),
                    ];
                    if self.cfg.allow_tools {
                        tags.push((MUSE_TC_OPEN, MuseMode::TagTool(MUSE_TC_CLOSE)));
                        tags.push((TC_OPEN, MuseMode::TagTool(TC_CLOSE)));
                        tags.push((
                            "<atem:function_calls>",
                            MuseMode::TagTool("</atem:function_calls>"),
                        ));
                    }
                    // Strip standalone `<|eot|>` / `<|eom|>` channel terminators
                    let noise_pos = [MUSE_EOT, MUSE_EOM]
                        .iter()
                        .filter_map(|t| self.buf.find(t).map(|p| (p, t.len())))
                        .min_by_key(|(p, _)| *p);
                    let open_pos = tags
                        .iter()
                        .filter_map(|(t, m)| self.buf.find(t).map(|p| (p, t.len(), *m)))
                        .min_by_key(|(p, _, _)| *p);

                    if let Some((np, nlen)) = noise_pos {
                        if open_pos.map(|(op, _, _)| np < op).unwrap_or(true) {
                            if np > 0 {
                                self.emitted_any = true;
                                out.push(ParseEvent::Content(self.buf[..np].to_string()));
                            }
                            self.buf.drain(..np + nlen);
                            self.mode = MuseMode::Idle;
                            continue;
                        }
                    }

                    if let Some((op, olen, next_mode)) = open_pos {
                        if op > 0 {
                            self.emitted_any = true;
                            out.push(ParseEvent::Content(self.buf[..op].to_string()));
                        }
                        self.buf.drain(..op + olen);
                        self.mode = next_mode;
                        continue;
                    }

                    // Also detect bare `to=...<|message|>` or `assistant to=...<|message|>`
                    // when the prompt already emitted `<|start|>assistant` / `<|start|>assistant `.
                    if self.mode == MuseMode::Idle {
                        if looks_like_bare_muse_header(&self.buf) {
                            if self.buf.contains(MUSE_MSG) {
                                self.mode = MuseMode::ChannelHeader;
                                continue;
                            } else if !final_chunk && self.buf.len() < 96 {
                                break;
                            }
                        } else if !final_chunk
                            && self.buf.len() < 32
                            && is_partial_bare_muse_header(&self.buf)
                        {
                            break;
                        }
                    }

                    if final_chunk {
                        let rest = std::mem::take(&mut self.buf);
                        if !rest.is_empty() {
                            self.emitted_any = true;
                            out.push(ParseEvent::Content(rest));
                        }
                        break;
                    }
                    let safe = split_partial_tag_tail(
                        &self.buf,
                        &[
                            MUSE_THOUGHT_OPEN,
                            THINK_OPEN,
                            MUSE_START,
                            MUSE_TC_OPEN,
                            TC_OPEN,
                            "<atem:function_calls>",
                            MUSE_EOT,
                            MUSE_EOM,
                        ],
                    );
                    if safe == 0 {
                        break;
                    }
                    let chunk = self.buf[..safe].to_string();
                    self.buf.drain(..safe);
                    self.emitted_any = true;
                    out.push(ParseEvent::Content(chunk));
                    break;
                }
            }
        }
        out
    }

    fn parse_muse_tool_channel(&self, body: &str, out: &mut Vec<ParseEvent>) {
        if body.contains("<atem:invoke") {
            let calls = parse_invoke_blocks(
                body,
                "atem:invoke",
                "atem:parameter",
                self.cfg.tool_schemas.as_ref(),
            );
            for (name, args) in calls {
                emit_tool_events(out, name, args);
            }
            return;
        }
        if let Some((name, args)) = parse_tool_call_body(body, self.cfg.tool_schemas.as_ref()) {
            emit_tool_events(out, name, args);
            return;
        }
        // Direct JSON payload addressed to `to=<tool_name>`
        if let Some(name) =
            resolve_tool_name(&self.channel_recipient, self.cfg.tool_schemas.as_ref())
        {
            if let Ok(Value::Object(m)) = serde_json::from_str::<Value>(body.trim()) {
                emit_tool_events(out, name, Value::Object(m));
                return;
            }
        }
        if !body.is_empty() {
            out.push(ParseEvent::Content(body.to_string()));
        }
    }
}

impl OutputParser for MuseGlimmerOutputParser {
    fn feed(&mut self, piece: &str) -> Vec<ParseEvent> {
        if piece.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(piece);
        self.drain(false)
    }

    fn finish(&mut self) -> Vec<ParseEvent> {
        self.drain(true)
    }

    fn live_state(&self) -> LiveParserState {
        if matches!(self.mode, MuseMode::TagThought | MuseMode::ChannelSelf) {
            LiveParserState::Reasoning
        } else {
            LiveParserState::Content
        }
    }

    fn live_dialect(&self) -> LiveTurnDialect {
        LiveTurnDialect::MuseGlimmer
    }

    fn start_reply(&mut self) {
        self.mode = MuseMode::Idle;
        self.emitted_any = false;
    }

    fn can_wrap_reasoning(&self) -> bool {
        matches!(self.mode, MuseMode::TagThought | MuseMode::ChannelSelf)
            && !self.buf.trim_end().ends_with('<')
    }

    fn wrap_up_text(&self, budget_zero: bool) -> &'static str {
        match self.mode {
            MuseMode::ChannelSelf => {
                if budget_zero {
                    "<|eom|><|start|>assistant to=user<|message|>"
                } else {
                    "\n\nEnough deliberation; answering directly.<|eom|><|start|>assistant to=user<|message|>"
                }
            }
            _ => {
                if budget_zero {
                    "<|end_of_thought|>\n"
                } else {
                    "\n\nI have thought about this long enough; time to give my answer.\n<|end_of_thought|>\n"
                }
            }
        }
    }
}

// ============================================================================
// 4. Gemma 4 Output Parser (`<|channel>thought\n...<channel|>` & `<|tool_call>call:NAME{...}<tool_call|>`)
// ============================================================================

const GEMMA_THOUGHT_OPEN: &str = "<|channel>thought";
const GEMMA_THOUGHT_CLOSE: &str = "<channel|>";
const GEMMA_TC_OPEN: &str = "<|tool_call>";
const GEMMA_TC_CLOSE: &str = "<tool_call|>";
const GEMMA_QUOTE: &str = "<|\"|>";

pub struct Gemma4OutputParser {
    cfg: ParserConfig,
    in_reasoning: bool,
    in_tool: bool,
    buf: String,
}

impl Gemma4OutputParser {
    pub fn new(cfg: ParserConfig) -> Self {
        let start = cfg.start_in_thinking;
        Self {
            cfg,
            in_reasoning: start,
            in_tool: false,
            buf: String::new(),
        }
    }

    fn drain(&mut self, final_chunk: bool) -> Vec<ParseEvent> {
        let mut out = Vec::new();
        loop {
            if self.buf.is_empty() {
                break;
            }
            if self.in_reasoning {
                if let Some(idx) = self.buf.find(GEMMA_THOUGHT_CLOSE) {
                    let thought = self.buf[..idx].trim_start_matches('\n').to_string();
                    if !thought.is_empty() {
                        out.push(ParseEvent::Reasoning(thought));
                    }
                    self.buf.drain(..idx + GEMMA_THOUGHT_CLOSE.len());
                    self.in_reasoning = false;
                    continue;
                }
                if final_chunk {
                    let rest = std::mem::take(&mut self.buf);
                    if !rest.is_empty() {
                        out.push(ParseEvent::Reasoning(rest));
                    }
                    break;
                }
                let safe = split_partial_tag_tail(&self.buf, &[GEMMA_THOUGHT_CLOSE]);
                if safe == 0 {
                    break;
                }
                let chunk = self.buf[..safe].to_string();
                self.buf.drain(..safe);
                out.push(ParseEvent::Reasoning(chunk));
                break;
            }

            if self.in_tool {
                if let Some(idx) = self.buf.find(GEMMA_TC_CLOSE) {
                    let body = self.buf[..idx].to_string();
                    self.buf.drain(..idx + GEMMA_TC_CLOSE.len());
                    self.in_tool = false;
                    if let Some((name, args)) =
                        parse_gemma4_tool_body(&body, self.cfg.tool_schemas.as_ref())
                    {
                        emit_tool_events(&mut out, name, args);
                    } else {
                        out.push(ParseEvent::Content(body));
                    }
                    continue;
                }
                if final_chunk {
                    let body = std::mem::take(&mut self.buf);
                    self.in_tool = false;
                    if let Some((name, args)) =
                        parse_gemma4_tool_body(&body, self.cfg.tool_schemas.as_ref())
                    {
                        emit_tool_events(&mut out, name, args);
                    } else {
                        out.push(ParseEvent::Content(body));
                    }
                }
                break;
            }

            // Strip Gemma control noise (`<turn|>`, `<eos>`)
            for noise in ["<turn|>", "<eos>"] {
                if let Some(np) = self.buf.find(noise) {
                    if np == 0 {
                        self.buf.drain(..noise.len());
                    }
                }
            }
            if self.buf.is_empty() {
                break;
            }

            let thought_pos = self.buf.find(GEMMA_THOUGHT_OPEN);
            let tool_pos = if self.cfg.allow_tools {
                self.buf.find(GEMMA_TC_OPEN)
            } else {
                None
            };

            match (thought_pos, tool_pos) {
                (Some(tp), maybe_tc) if maybe_tc.map(|c| tp < c).unwrap_or(true) => {
                    if tp > 0 {
                        out.push(ParseEvent::Content(self.buf[..tp].to_string()));
                    }
                    self.buf.drain(..tp + GEMMA_THOUGHT_OPEN.len());
                    if self.buf.starts_with('\n') {
                        self.buf.drain(..1);
                    }
                    self.in_reasoning = true;
                    continue;
                }
                (_, Some(cp)) => {
                    if cp > 0 {
                        out.push(ParseEvent::Content(self.buf[..cp].to_string()));
                    }
                    self.buf.drain(..cp + GEMMA_TC_OPEN.len());
                    self.in_tool = true;
                    continue;
                }
                _ => {}
            }

            if final_chunk {
                let rest = std::mem::take(&mut self.buf);
                if !rest.is_empty() {
                    out.push(ParseEvent::Content(rest));
                }
                break;
            }
            let safe = split_partial_tag_tail(
                &self.buf,
                &[GEMMA_THOUGHT_OPEN, GEMMA_TC_OPEN, "<turn|>", "<eos>"],
            );
            if safe == 0 {
                break;
            }
            let chunk = self.buf[..safe].to_string();
            self.buf.drain(..safe);
            out.push(ParseEvent::Content(chunk));
            break;
        }
        out
    }
}

fn parse_gemma4_tool_body(
    body: &str,
    schemas: Option<&HashMap<String, ToolSchema>>,
) -> Option<(String, Value)> {
    let trimmed = body.trim();
    let rest = trimmed.strip_prefix("call:").unwrap_or(trimmed);
    let brace = rest.find('{')?;
    let raw_name = rest[..brace].trim();
    let name = resolve_tool_name(raw_name, schemas)?;
    let (val, _) = parse_gemma_value(&rest[brace..])?;
    Some((name, val))
}

fn parse_gemma_value(mut s: &str) -> Option<(Value, &str)> {
    s = s.trim_start();
    if let Some(after_q) = s.strip_prefix(GEMMA_QUOTE) {
        let end = after_q.find(GEMMA_QUOTE)?;
        return Some((
            Value::String(after_q[..end].to_string()),
            &after_q[end + GEMMA_QUOTE.len()..],
        ));
    }
    if s.starts_with('"') {
        let end = skip_json_string(s, 0)?;
        let v: Value = serde_json::from_str(&s[..end]).ok()?;
        return Some((v, &s[end..]));
    }
    if let Some(mut cur) = s.strip_prefix('{') {
        let mut map = Map::new();
        loop {
            cur = cur.trim_start();
            if let Some(after) = cur.strip_prefix('}') {
                return Some((Value::Object(map), after));
            }
            let colon = cur.find(':')?;
            let key = cur[..colon].trim().trim_matches('"').to_string();
            let (val, rest) = parse_gemma_value(&cur[colon + 1..])?;
            map.insert(key, val);
            cur = rest.trim_start();
            if let Some(after_comma) = cur.strip_prefix(',') {
                cur = after_comma;
            }
        }
    }
    if let Some(mut cur) = s.strip_prefix('[') {
        let mut arr = Vec::new();
        loop {
            cur = cur.trim_start();
            if let Some(after) = cur.strip_prefix(']') {
                return Some((Value::Array(arr), after));
            }
            let (val, rest) = parse_gemma_value(cur)?;
            arr.push(val);
            cur = rest.trim_start();
            if let Some(after_comma) = cur.strip_prefix(',') {
                cur = after_comma;
            }
        }
    }
    let end = s
        .find(|c: char| matches!(c, ',' | '}' | ']'))
        .unwrap_or(s.len());
    let tok = s[..end].trim();
    let val = match tok {
        "true" => Value::Bool(true),
        "false" => Value::Bool(false),
        "null" => Value::Null,
        _ => {
            if let Ok(iv) = tok.parse::<i64>() {
                json!(iv)
            } else if let Ok(fv) = tok.parse::<f64>() {
                json!(fv)
            } else {
                Value::String(tok.to_string())
            }
        }
    };
    Some((val, &s[end..]))
}

impl OutputParser for Gemma4OutputParser {
    fn feed(&mut self, piece: &str) -> Vec<ParseEvent> {
        if piece.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(piece);
        self.drain(false)
    }

    fn finish(&mut self) -> Vec<ParseEvent> {
        self.drain(true)
    }

    fn live_state(&self) -> LiveParserState {
        if self.in_reasoning {
            LiveParserState::Reasoning
        } else {
            LiveParserState::Content
        }
    }

    fn live_dialect(&self) -> LiveTurnDialect {
        LiveTurnDialect::Gemma4
    }

    fn start_reply(&mut self) {
        self.in_reasoning = false;
        self.in_tool = false;
    }

    fn can_wrap_reasoning(&self) -> bool {
        self.in_reasoning && !self.buf.trim_end().ends_with('<')
    }

    fn wrap_up_text(&self, budget_zero: bool) -> &'static str {
        if budget_zero {
            "<channel|>"
        } else {
            "\n\nI have thought about this long enough; time to give my answer.\n<channel|>"
        }
    }
}

// ============================================================================
// 5. Inkling 2 Output Parser (`<|message_model|><|content_thinking|>...<|end_message|>`)
// ============================================================================

const INK_MSG: &str = "<|message_model|>";
const INK_THINK: &str = "<|content_thinking|>";
const INK_TEXT: &str = "<|content_text|>";
const INK_TOOL: &str = "<|content_invoke_tool_json|>";
const INK_END: &str = "<|end_message|>";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InkMode {
    Header,
    Thinking,
    Text,
    Tool,
}

pub struct Inkling2OutputParser {
    cfg: ParserConfig,
    mode: InkMode,
    tool_prefix_name: String,
    buf: String,
}

impl Inkling2OutputParser {
    pub fn new(cfg: ParserConfig) -> Self {
        Self {
            mode: if cfg.start_in_thinking {
                InkMode::Thinking
            } else {
                InkMode::Header
            },
            cfg,
            tool_prefix_name: String::new(),
            buf: String::new(),
        }
    }

    fn drain(&mut self, final_chunk: bool) -> Vec<ParseEvent> {
        let mut out = Vec::new();
        loop {
            if self.buf.is_empty() {
                break;
            }
            match self.mode {
                InkMode::Header => {
                    if let Some(rest) = self.buf.strip_prefix(INK_MSG) {
                        self.buf = rest.to_string();
                        continue;
                    }
                    if self.buf.starts_with(INK_THINK) {
                        self.buf.drain(..INK_THINK.len());
                        self.mode = InkMode::Thinking;
                        continue;
                    }
                    if self.buf.starts_with(INK_TEXT) {
                        self.buf.drain(..INK_TEXT.len());
                        self.mode = InkMode::Text;
                        continue;
                    }
                    if let Some(tpos) = self.buf.find(INK_TOOL) {
                        self.tool_prefix_name = self.buf[..tpos].trim().to_string();
                        self.buf.drain(..tpos + INK_TOOL.len());
                        self.mode = InkMode::Tool;
                        continue;
                    }
                    if !final_chunk && self.buf.len() < 96 {
                        break;
                    }
                    self.mode = InkMode::Text;
                }
                InkMode::Thinking => {
                    if let Some(idx) = self.buf.find(INK_END) {
                        let thought = self.buf[..idx].to_string();
                        if !thought.is_empty() {
                            out.push(ParseEvent::Reasoning(thought));
                        }
                        self.buf.drain(..idx + INK_END.len());
                        self.mode = InkMode::Header;
                        continue;
                    }
                    if final_chunk {
                        let rest = std::mem::take(&mut self.buf);
                        if !rest.is_empty() {
                            out.push(ParseEvent::Reasoning(rest));
                        }
                        break;
                    }
                    let safe = split_partial_tag_tail(&self.buf, &[INK_END]);
                    if safe == 0 {
                        break;
                    }
                    let chunk = self.buf[..safe].to_string();
                    self.buf.drain(..safe);
                    out.push(ParseEvent::Reasoning(chunk));
                    break;
                }
                InkMode::Text => {
                    if let Some(idx) = self.buf.find(INK_END) {
                        let txt = self.buf[..idx].to_string();
                        if !txt.is_empty() {
                            out.push(ParseEvent::Content(txt));
                        }
                        self.buf.drain(..idx + INK_END.len());
                        self.mode = InkMode::Header;
                        continue;
                    }
                    if final_chunk {
                        let rest = std::mem::take(&mut self.buf);
                        if !rest.is_empty() {
                            out.push(ParseEvent::Content(rest));
                        }
                        break;
                    }
                    let safe = split_partial_tag_tail(&self.buf, &[INK_END]);
                    if safe == 0 {
                        break;
                    }
                    let chunk = self.buf[..safe].to_string();
                    self.buf.drain(..safe);
                    out.push(ParseEvent::Content(chunk));
                    break;
                }
                InkMode::Tool => {
                    let end_opt = self.buf.find(INK_END);
                    if end_opt.is_none() && !final_chunk {
                        break;
                    }
                    let body = if let Some(idx) = end_opt {
                        let b = self.buf[..idx].to_string();
                        self.buf.drain(..idx + INK_END.len());
                        b
                    } else {
                        std::mem::take(&mut self.buf)
                    };
                    self.mode = InkMode::Header;
                    if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(body.trim()) {
                        let raw_name = obj
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or(&self.tool_prefix_name);
                        if let Some(name) =
                            resolve_tool_name(raw_name, self.cfg.tool_schemas.as_ref())
                        {
                            let args = obj
                                .get("args")
                                .or_else(|| obj.get("arguments"))
                                .cloned()
                                .unwrap_or_else(|| json!({}));
                            emit_tool_events(&mut out, name, args);
                            continue;
                        }
                    }
                    out.push(ParseEvent::Content(body));
                }
            }
        }
        out
    }
}

impl OutputParser for Inkling2OutputParser {
    fn feed(&mut self, piece: &str) -> Vec<ParseEvent> {
        if piece.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(piece);
        self.drain(false)
    }

    fn finish(&mut self) -> Vec<ParseEvent> {
        self.drain(true)
    }

    fn live_state(&self) -> LiveParserState {
        if self.mode == InkMode::Thinking {
            LiveParserState::Reasoning
        } else {
            LiveParserState::Content
        }
    }

    fn live_dialect(&self) -> LiveTurnDialect {
        LiveTurnDialect::ChatMl {
            compact_think: true,
        }
    }

    fn start_reply(&mut self) {
        self.mode = InkMode::Header;
    }

    fn can_wrap_reasoning(&self) -> bool {
        self.mode == InkMode::Thinking && !self.buf.trim_end().ends_with('<')
    }

    fn wrap_up_text(&self, budget_zero: bool) -> &'static str {
        if budget_zero {
            "<|end_message|><|message_model|><|content_text|>"
        } else {
            "\n\nEnough deliberation; answering directly.<|end_message|><|message_model|><|content_text|>"
        }
    }
}

// ============================================================================
// Reasoning Budget & Repetition Loop Recovery (`server_parts/base.py`)
// ============================================================================

/// Compute 12-word shingle repetition coverage and short character-period tail score on reasoning text.
/// Returns `1.0` for exact tail periodic loops or `[0.0, 1.0]` shingle repetition fraction.
pub fn reasoning_repeat_coverage(text: &str) -> f64 {
    // 1. Character-level periodic tail check (last up to 2048 bytes, periods 1..=64)
    if text.len() >= 192 {
        let start = text.len().saturating_sub(2048);
        let tail = &text.as_bytes()[start..];
        for period in 1..=64usize {
            let min_cycles = (192 / period).max(3);
            let span = period * min_cycles;
            if tail.len() >= span {
                let base = &tail[tail.len() - period..];
                // Ignore pure whitespace repeats
                if base.iter().all(|b| b.is_ascii_whitespace()) {
                    continue;
                }
                let mut all_eq = true;
                for c in 2..=min_cycles {
                    let slice = &tail[tail.len() - c * period..tail.len() - (c - 1) * period];
                    if slice != base {
                        all_eq = false;
                        break;
                    }
                }
                if all_eq {
                    return 1.0;
                }
            }
        }
    }

    // 2. 12-word shingle repetition coverage over recent window vs prior reasoning history
    let words: Vec<&str> = text.split_whitespace().collect();
    const K: usize = 12;
    const RECENT_WORDS: usize = 2_000;
    const MAX_WORDS: usize = 30_000;

    if words.len() < K * 6 {
        return 0.0;
    }
    let slice_start = words.len().saturating_sub(MAX_WORDS);
    let w = &words[slice_start..];
    let recent_len = RECENT_WORDS.min(w.len() / 2).max(K * 2);
    if w.len() <= recent_len + K {
        return 0.0;
    }
    let split = w.len() - recent_len;

    let mut history_shingles: HashSet<[&str; K]> = HashSet::with_capacity(split);
    for i in 0..=(split - K) {
        let mut sh = [""; K];
        sh.copy_from_slice(&w[i..i + K]);
        history_shingles.insert(sh);
    }

    let mut seen_recent: HashSet<[&str; K]> = HashSet::new();
    let recent_windows = w.len() - split - K + 1;
    let mut repeated = 0usize;
    for i in split..=(w.len() - K) {
        let mut sh = [""; K];
        sh.copy_from_slice(&w[i..i + K]);
        if history_shingles.contains(&sh) || !seen_recent.insert(sh) {
            repeated += 1;
        }
    }
    (repeated as f64) / (recent_windows.max(1) as f64)
}

/// Detect exact periodic token-ID cycles in reasoning tokens (`period in 2..=256`, `>= 3` cycles, span `>= 96`).
pub fn reasoning_token_loop_period(
    tokens: &[i32],
    tokenizer: Option<&Tokenizer>,
) -> Option<usize> {
    if tokens.len() < 96 {
        return None;
    }
    for period in 2..=256usize {
        let cycles = (96usize.div_ceil(period)).max(3);
        let needed = period * cycles;
        if tokens.len() < needed {
            continue;
        }
        let base = &tokens[tokens.len() - period..];
        let mut matches = true;
        for c in 2..=cycles {
            let chunk = &tokens[tokens.len() - c * period..tokens.len() - (c - 1) * period];
            if chunk != base {
                matches = false;
                break;
            }
        }
        if matches {
            if let Some(tok) = tokenizer {
                let decoded = tok.decode(base);
                if !decoded.chars().any(|ch| ch.is_alphanumeric()) {
                    continue;
                }
            }
            return Some(period);
        }
    }
    None
}

/// Detect short-line hesitation / self-correction loops (`"Wait,"`, `"Actually,"`, `"Hmm,"`) in last 16 lines.
pub fn reasoning_hesitation_score(text: &str) -> f64 {
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.len() < 16 {
        return 0.0;
    }
    let recent = &lines[lines.len() - 16..];
    let mut hits = 0usize;
    for &line in recent {
        if line.len() <= 140 {
            let lower = line.to_ascii_lowercase();
            if [
                "wait,",
                "wait —",
                "wait -",
                "wait.",
                "actually,",
                "hmm,",
                "let me re-check",
                "let's re-check",
                "no, wait",
                "hold on",
            ]
            .iter()
            .any(|p| lower.starts_with(p))
            {
                hits += 1;
            }
        }
    }
    (hits as f64) / 16.0
}

/// Tracks thinking tokens, reasoning text, and fenced codeblocks during generation, triggering
/// clean wrap-up recovery when `reasoning_budget_tokens` or a repetition loop is reached.
pub struct ReasoningTracker {
    pub budget_tokens: Option<usize>,
    pub loop_recovery: String, // "wrap" (default), "stop", "off"
    pub max_codeblocks: Option<usize>,
    pub thought_tokens: usize,
    pub reasoning_text: String,
    pub reasoning_token_ids: Vec<i32>,
    pub wrapped: bool,
    last_loop_check_tokens: usize,
}

impl ReasoningTracker {
    pub fn new(
        budget_tokens: Option<usize>,
        loop_recovery: impl Into<String>,
        max_codeblocks: Option<usize>,
    ) -> Self {
        Self {
            budget_tokens,
            loop_recovery: loop_recovery.into(),
            max_codeblocks,
            thought_tokens: 0,
            reasoning_text: String::new(),
            reasoning_token_ids: Vec::new(),
            wrapped: false,
            last_loop_check_tokens: 0,
        }
    }

    /// Record a generated token and any `ParseEvent::Reasoning` deltas emitted for it.
    pub fn observe_token(&mut self, token_id: i32, events: &[ParseEvent], in_reasoning: bool) {
        let mut saw_reasoning = in_reasoning;
        for ev in events {
            if let ParseEvent::Reasoning(s) = ev {
                self.reasoning_text.push_str(s);
                saw_reasoning = true;
            }
        }
        if saw_reasoning {
            self.thought_tokens += 1;
            self.reasoning_token_ids.push(token_id);
        }
    }

    /// Check if reasoning should wrap up now (returns `Some(reason)` such as `"budget"`, `"loop"`, `"codeblocks"`).
    pub fn should_wrap(
        &mut self,
        parser: &dyn OutputParser,
        detok_pending: bool,
        tokenizer: Option<&Tokenizer>,
    ) -> Option<&'static str> {
        if self.wrapped || detok_pending || !parser.can_wrap_reasoning() {
            return None;
        }
        if let Some(budget) = self.budget_tokens {
            if self.thought_tokens >= budget {
                self.wrapped = true;
                return Some("budget");
            }
        }
        if let Some(max_cb) = self.max_codeblocks {
            if max_cb > 0 {
                let fences = self.reasoning_text.matches("```").count();
                if fences / 2 >= max_cb {
                    self.wrapped = true;
                    return Some("codeblocks");
                }
            }
        }
        if self.loop_recovery == "wrap"
            && self.thought_tokens >= 96
            && self.thought_tokens - self.last_loop_check_tokens >= 32
        {
            self.last_loop_check_tokens = self.thought_tokens;
            if reasoning_token_loop_period(&self.reasoning_token_ids, tokenizer).is_some()
                || reasoning_repeat_coverage(&self.reasoning_text) >= 0.25
                || reasoning_hesitation_score(&self.reasoning_text) >= 0.65
            {
                self.wrapped = true;
                return Some("loop");
            }
        }
        None
    }

    /// Apply clean wrap-up to `parser` and return `(wrap_events, wrap_tokens_to_append)`.
    pub fn apply_wrap(
        &mut self,
        parser: &mut dyn OutputParser,
        tokenizer: Option<&Tokenizer>,
    ) -> (Vec<ParseEvent>, Vec<i32>) {
        self.wrapped = true;
        let budget_zero = self.budget_tokens == Some(0);
        let wrap_str = parser.wrap_up_text(budget_zero);
        let events = parser.feed(wrap_str);
        let tokens = tokenizer
            .map(|t| t.encode(wrap_str, true, &[]))
            .unwrap_or_default();
        (events, tokens)
    }
}

/// Guard for degenerate exact-repetition stalls in visible content output.
#[derive(Default)]
pub struct DegenerateContentGuard {
    tokens: Vec<i32>,
}

impl DegenerateContentGuard {
    pub fn new() -> Self {
        Self { tokens: Vec::new() }
    }

    pub fn push_and_check(&mut self, token_id: i32) -> bool {
        self.tokens.push(token_id);
        let n = self.tokens.len();
        // Single-token repeat >= 64 times
        if n >= 64 {
            let tail = &self.tokens[n - 64..];
            if tail.iter().all(|&t| t == token_id) {
                return true;
            }
        }
        // Short period 2..=32 repeated across >= 160 tokens (>= 5 cycles)
        if n >= 160 {
            for p in 2..=32usize {
                let cycles = (160 / p).max(5);
                let span = p * cycles;
                if n >= span {
                    let base = &self.tokens[n - p..];
                    if (2..=cycles).all(|c| &self.tokens[n - c * p..n - (c - 1) * p] == base) {
                        return true;
                    }
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_schemas() -> HashMap<String, ToolSchema> {
        let tools = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "web_search",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "queries": {
                                "type": "array",
                                "items": { "type": "string" }
                            },
                            "limit": { "type": "integer" },
                            "safe": { "type": "boolean" }
                        },
                        "required": ["queries"]
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "run_js",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "script": { "type": "string" },
                            "timeout": { "type": "number" }
                        },
                        "required": ["script"]
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "echo_str",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "payload": { "type": "string" }
                        }
                    }
                }
            }),
        ];
        ToolSchema::map_from_tools(Some(&tools)).unwrap()
    }

    #[test]
    fn test_nemochonk_think_coercion_alias_and_chunk_boundaries() {
        let schemas = test_schemas();
        let raw_stream = concat!(
            "[THINK]\nLet me search and run JS.\n[/THINK]\n",
            "Checking now.\n",
            "[TOOL_CALLS]web_search[ARGS]{\"queries\": \"single query\", \"limit\": \"5\", \"safe\": \"true\"}\n",
            "[TOOL_CALLS]functions.run_js[CALL_ID]abc123[ARGS]{\"code\": \"return {a: [1, 2, {b: '}' }]};\", \"timeout\": 2.5\"}"
        );

        for chunk_size in [1usize, 3, 7, 19, raw_stream.len()] {
            let mut parser = create_parser(ParserConfig {
                dialect: ParserDialect::NemoChonk,
                start_in_thinking: false,
                compact_think: false,
                allow_tools: true,
                tool_schemas: Some(schemas.clone()),
            });

            let mut events = Vec::new();
            let chars: Vec<char> = raw_stream.chars().collect();
            for ch_slice in chars.chunks(chunk_size) {
                let s: String = ch_slice.iter().collect();
                events.extend(parser.feed(&s));
            }
            events.extend(parser.finish());

            let mut reasoning = String::new();
            let mut content = String::new();
            let mut calls = Vec::new();
            for ev in events {
                match ev {
                    ParseEvent::Reasoning(r) => reasoning.push_str(&r),
                    ParseEvent::Content(c) => content.push_str(&c),
                    ParseEvent::ToolCall {
                        name, arguments, ..
                    } => calls.push((name, arguments)),
                    _ => {}
                }
            }

            assert_eq!(reasoning, "Let me search and run JS.\n");
            assert_eq!(content, "Checking now.\n");
            assert_eq!(calls.len(), 2, "chunk_size={chunk_size}");
            assert_eq!(calls[0].0, "web_search");
            assert_eq!(
                calls[0].1,
                json!({
                    "queries": ["single query"],
                    "limit": 5,
                    "safe": true
                })
            );
            assert_eq!(calls[1].0, "run_js");
            assert_eq!(
                calls[1].1,
                json!({
                    "script": "return {a: [1, 2, {b: '}' }]};",
                    "timeout": 2.5
                })
            );
        }

        // Verify leading unassigned Tekken `<SPECIAL_\d+>` placeholders never block `[THINK]` detection across arbitrary chunk splits
        let special_stream = "<SPECIAL_739><SPECIAL_953>[THINK]\nClean thought.\n[/THINK]\nVisible reply.";
        for chunk_size in [1usize, 2, 5, special_stream.len()] {
            let mut sp_parser = create_parser(ParserConfig {
                dialect: ParserDialect::NemoChonk,
                start_in_thinking: false,
                compact_think: false,
                allow_tools: true,
                tool_schemas: Some(schemas.clone()),
            });
            let mut sp_events = Vec::new();
            let chars: Vec<char> = special_stream.chars().collect();
            for ch_slice in chars.chunks(chunk_size) {
                let s: String = ch_slice.iter().collect();
                sp_events.extend(sp_parser.feed(&s));
            }
            sp_events.extend(sp_parser.finish());
            let mut r = String::new();
            let mut c = String::new();
            for ev in sp_events {
                match ev {
                    ParseEvent::Reasoning(s) => r.push_str(&s),
                    ParseEvent::Content(s) => c.push_str(&s),
                    _ => {}
                }
            }
            assert_eq!(r, "Clean thought.\n", "chunk_size={chunk_size}");
            assert_eq!(c, "Visible reply.", "chunk_size={chunk_size}");
        }

        // Direct answer without `[THINK]` and string property untouched (`echo_str`)
        let mut direct_parser = create_parser(ParserConfig {
            dialect: ParserDialect::NemoChonk,
            tool_schemas: Some(schemas),
            ..Default::default()
        });
        let mut evs = direct_parser.feed("Direct answer! [TOOL_CALLS]echo_str[ARGS]{\"payload\": \"true\"}");
        evs.extend(direct_parser.finish());
        assert!(evs.iter().any(|e| e == &ParseEvent::Content("Direct answer! ".into())));
        assert!(evs.iter().any(|e| matches!(
            e,
            ParseEvent::ToolCall { name, arguments, .. }
            if name == "echo_str" && arguments == &json!({"payload": "true"})
        )));
    }

    #[test]
    fn test_qwen_chatml_xml_and_json_tool_calls() {
        let schemas = test_schemas();
        let mut parser = create_parser(ParserConfig {
            dialect: ParserDialect::ChatMl,
            start_in_thinking: true,
            compact_think: false,
            allow_tools: true,
            tool_schemas: Some(schemas),
        });
        let stream = concat!(
            "Thinking about `</think>` inline.\n</think>\n",
            "Answer prefix.\n",
            "<tool_call>\n<function=web_search>\n<parameter=queries>\n[\"rust\", \"axum\"]\n</parameter>\n<parameter=limit>\n3\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>{\"name\": \"run_js\", \"arguments\": {\"script\": \"1+1\"}}</tool_call>"
        );
        let mut evs = Vec::new();
        for ch in stream.chars() {
            evs.extend(parser.feed(&ch.to_string()));
        }
        evs.extend(parser.finish());

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        for ev in evs {
            match ev {
                ParseEvent::Reasoning(r) => reasoning.push_str(&r),
                ParseEvent::Content(c) => content.push_str(&c),
                ParseEvent::ToolCall { name, arguments, .. } => calls.push((name, arguments)),
                _ => {}
            }
        }
        assert_eq!(reasoning, "Thinking about `</think>` inline.\n");
        assert_eq!(content, "Answer prefix.\n");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, "web_search");
        assert_eq!(calls[0].1, json!({"queries": ["rust", "axum"], "limit": 3}));
        assert_eq!(calls[1].0, "run_js");
        assert_eq!(calls[1].1, json!({"script": "1+1"}));
    }

    #[test]
    fn test_muse_glimmer_thought_and_atem_channels() {
        let schemas = test_schemas();
        // 1. `<|thought|>` + `<|tool_call|>` form
        let mut p1 = create_parser(ParserConfig {
            dialect: ParserDialect::MuseGlimmer,
            tool_schemas: Some(schemas.clone()),
            ..Default::default()
        });
        let mut evs1 = p1.feed("<|thought|>Muse thinking<|end_of_thought|>\nHello!<|tool_call|>{\"name\":\"echo_str\",\"arguments\":{\"payload\":\"hi\"}}<|tool_call_end|>");
        evs1.extend(p1.finish());
        assert!(evs1.contains(&ParseEvent::Reasoning("Muse thinking".into())));
        assert!(evs1.contains(&ParseEvent::Content("Hello!".into())));
        assert!(evs1.iter().any(|e| matches!(e, ParseEvent::ToolCall { name, .. } if name == "echo_str")));

        // 2. `<|start|>assistant to=...` ATEM form
        let mut p2 = create_parser(ParserConfig {
            dialect: ParserDialect::MuseGlimmer,
            tool_schemas: Some(schemas),
            ..Default::default()
        });
        let mut evs2 = p2.feed(concat!(
            "<|start|>assistant to=self<|message|>Plan step<|eom|>",
            "<|start|>assistant to=web_search<|message|><atem:function_calls><atem:invoke name=\"web_search\"><atem:parameter name=\"queries\">[\"muse\"]</atem:parameter></atem:invoke></atem:function_calls><|eot|>"
        ));
        evs2.extend(p2.finish());
        assert!(evs2.contains(&ParseEvent::Reasoning("Plan step".into())));
        assert!(evs2.iter().any(|e| matches!(
            e,
            ParseEvent::ToolCall { name, arguments, .. }
            if name == "web_search" && arguments == &json!({"queries": ["muse"]})
        )));

        // 3. Compressed/uncensored Muse Glimmer 1.5 with `start_in_thinking: true`
        // emitting bare `to=self<|message|>...<|eom|><|start|>assistant to=commentary<|message|>...<|eom|><|start|>assistant to=glob<|message|><atem:function_calls>...<|eot|>`
        let mut p3 = create_parser(ParserConfig {
            dialect: ParserDialect::MuseGlimmer,
            start_in_thinking: true,
            allow_tools: true,
            ..Default::default()
        });
        let stream = concat!(
            "to=self<|message|>Hello. What's up? We should explore workspace.<|eom|>",
            "<|start|>assistant to=commentary<|message|>Hello — checking what's in the workspace.\n<|eom|>",
            "<|start|>assistant to=glob<|message|><atem:function_calls>\n",
            "<atem:invoke name=\"glob\">\n",
            "<atem:parameter name=\"pattern\">**/*</atem:parameter>\n",
            "</atem:invoke>\n",
            "</atem:function_calls><|eot|>"
        );
        // Feed token-by-token (3 bytes at a time) to verify chunk boundary handling
        let mut evs3 = Vec::new();
        let mut pos = 0;
        while pos < stream.len() {
            let mut next = (pos + 3).min(stream.len());
            while !stream.is_char_boundary(next) {
                next += 1;
            }
            evs3.extend(p3.feed(&stream[pos..next]));
            pos = next;
        }
        evs3.extend(p3.finish());
        let mut r3 = String::new();
        let mut c3 = String::new();
        let mut t3 = Vec::new();
        for e in evs3 {
            match e {
                ParseEvent::Reasoning(s) => r3.push_str(&s),
                ParseEvent::Content(s) => c3.push_str(&s),
                ParseEvent::ToolCall { name, arguments, .. } => t3.push((name, arguments)),
                _ => {}
            }
        }
        assert_eq!(r3, "Hello. What's up? We should explore workspace.");
        assert_eq!(c3, "Hello — checking what's in the workspace.\n");
        assert_eq!(t3.len(), 1);
        assert_eq!(t3[0].0, "glob");
        assert_eq!(t3[0].1, json!({"pattern": "**/*"}));
    }

    #[test]
    fn test_reasoning_loop_wrap_recovery() {
        let mut parser = create_parser(ParserConfig {
            dialect: ParserDialect::NemoChonk,
            start_in_thinking: true,
            ..Default::default()
        });
        let mut tracker = ReasoningTracker::new(Some(500), "wrap", None);

        // Simulate a repeating 12+ word reasoning loop across 100+ tokens
        let repeated_sentence =
            "Wait let me double check whether the matrix dimension matches the expected hidden state size again. ";
        let mut triggered = None;
        for i in 0..130 {
            let evs = parser.feed(repeated_sentence);
            tracker.observe_token(10 + (i % 8) as i32, &evs, parser.live_state() == LiveParserState::Reasoning);
            if let Some(reason) = tracker.should_wrap(parser.as_ref(), false, None) {
                triggered = Some(reason);
                let (wrap_evs, _) = tracker.apply_wrap(parser.as_mut(), None);
                assert!(wrap_evs.iter().any(|e| matches!(e, ParseEvent::Reasoning(s) if s.contains("long enough"))));
                break;
            }
        }
        assert_eq!(triggered, Some("loop"));
        assert_eq!(parser.live_state(), LiveParserState::Content);

        // Subsequent model tokens now emit directly as visible `Content`!
        let post = parser.feed("Here is the final answer.");
        assert_eq!(post, vec![ParseEvent::Content("Here is the final answer.".into())]);
    }
}
