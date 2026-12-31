//! Pure-Rust GGUF Tokenizer extractor, Byte-Level BPE & SentencePiece (`gemma4`) encoder/decoder,
//! incremental UTF-8 `Detokenizer`, and prefix-reusing `PromptEncoder`.
//! Exact port of `tools/strata_tokenizer.py`.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::path::Path;

use aho_corasick::{AhoCorasick, MatchKind};
use anyhow::{bail, Context, Result};
use fancy_regex::Regex as FancyRegex;
use parking_lot::Mutex;
use serde_json::{json, Value};

use crate::gguf::read_gguf_header;

const SPACE: char = '\u{2581}';
const HEAP_MIN: usize = 64;
const PIECE_CACHE_MAX: usize = 200_000;

pub const QWEN35_PATTERN: &str = concat!(
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

pub const GLM4_PATTERN: &str = concat!(
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])",
    r"|[^\r\n\p{L}\p{N}]?\p{L}+",
    r"|\p{N}{1,3}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

pub const GEMMA4_PATTERN: &str = r"[^\n]+|\n+";

pub const QWEN2_PATTERN: &str = concat!(
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])",
    r"|[^\r\n\p{L}\p{N}]?\p{L}+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

pub const GPT4O_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|\p{N}{1,3}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

pub const TEKKEN_NUM3_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

pub const DEEPSEEK3_SEQUENCE: &[&str] = &[
    r"\p{N}{1,3}",
    r"[一-龥぀-ゟ゠-ヿ]+",
    concat!(
        r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+"##,
        r"|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+",
        r"| ?[\p{P}\p{S}]+[\r\n]*",
        r"|\s*[\r\n]+",
        r"|\s+(?!\S)",
        r"|\s+",
    ),
];

pub const FLINT_SEQUENCE: &[&str] = &[
    r"\p{N}{1,3}",
    r"[一-龥぀-ゟ゠-ヿ]+",
    concat!(
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
        r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?",
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
        r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?",
        r"| ?[\p{P}\p{S}]+[\r\n]*",
        r"|\s*[\r\n]+",
        r"|\s+(?!\S)",
        r"|\s+",
    ),
];

pub const LAGUNA_SEQUENCE: &[&str] = &[r"[^\n]+|[\n]+", QWEN2_PATTERN];

pub fn bytes_to_unicode_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut in_base = [false; 256];
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in (0x21u8..=0x7E).chain(0xA1u8..=0xAC).chain(0xAEu8..=0xFF) {
        in_base[b as usize] = true;
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u16..256 {
        if !in_base[b as usize] {
            bs.push(b as u8);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2u = ['\0'; 256];
    let mut u2b = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap();
        b2u[b as usize] = ch;
        u2b.insert(ch, b);
    }
    (b2u, u2b)
}

fn pre_pattern_for(pre: &str) -> Result<(Option<&'static [&'static str]>, &'static str, bool, bool)> {
    let p = if pre.is_empty() { "qwen35" } else { pre };
    let is_raw = p == "gemma4";
    let ignore_merges = matches!(
        p,
        "tekken-num3" | "glm4" | "glm5" | "lfm2" | "inkling2" | "qwen4"
    );
    if let Some(seq) = match p {
        "joyai-llm" | "deepseek-v3" => Some(DEEPSEEK3_SEQUENCE),
        "flint" => Some(FLINT_SEQUENCE),
        "laguna" => Some(LAGUNA_SEQUENCE),
        _ if p.starts_with("deepseek") => Some(DEEPSEEK3_SEQUENCE),
        _ => None,
    } {
        return Ok((Some(seq), *seq.last().unwrap(), ignore_merges, is_raw));
    }
    let pat = match p {
        "qwen35" | "qwen4" => QWEN35_PATTERN,
        "tekken-num3" => TEKKEN_NUM3_PATTERN,
        "glm4" | "glm5" | "lfm2" | "llama3" | "llama-bpe" => GLM4_PATTERN,
        "gemma4" => GEMMA4_PATTERN,
        "kolibri1" | "qwen2" => QWEN2_PATTERN,
        "inkling2" | "llama4" | "gpt-4o" => GPT4O_PATTERN,
        other => bail!(
            "This model splits text with a rule PolyStrata doesn't have yet ({other:?}), so it isn't loaded."
        ),
    };
    Ok((None, pat, ignore_merges, is_raw))
}

struct LiteralMatcher {
    ac: AhoCorasick,
    ids: Vec<i32>,
}

impl LiteralMatcher {
    fn build(mut pairs: Vec<(String, i32)>) -> Option<Self> {
        if pairs.is_empty() {
            return None;
        }
        // Longest literal first so Aho-Corasick LeftmostLongest matches exact tie-breaking.
        pairs.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let patterns: Vec<&str> = pairs.iter().map(|(s, _)| s.as_str()).collect();
        let ids: Vec<i32> = pairs.iter().map(|(_, id)| *id).collect();
        let ac = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(patterns)
            .ok()?;
        Some(Self { ac, ids })
    }
}

pub struct Tokenizer {
    pub tokens: Vec<String>,
    pub pre: String,
    pub raw: bool,
    pub ignore_merges: bool,
    pub token_types: Option<Vec<i32>>,
    pub special_ids: HashMap<String, i32>,
    pub ids: HashMap<String, i32>,
    pub special_tokens: HashMap<String, i32>,
    pub control_tokens: Vec<String>,
    pub max_special_len: usize,
    pub chat_template: Option<String>,
    merges_ordered: Vec<(String, String)>,
    ranks: HashMap<(String, String), usize>,
    pre_pattern: String,
    pre_sequence_strs: Option<Vec<String>>,
    re: FancyRegex,
    seq: Option<Vec<FancyRegex>>,
    always_matcher: Option<LiteralMatcher>,
    special_matcher: Option<LiteralMatcher>,
    b2u: [char; 256],
    bytes_table: Vec<Vec<u8>>,
    piece_cache: Mutex<HashMap<String, Vec<i32>>>,
}

impl Tokenizer {
    pub fn new(
        tokens: Vec<String>,
        merges: Vec<String>,
        token_types: Option<Vec<i32>>,
        pre: &str,
        special_ids: HashMap<String, i32>,
        chat_template: Option<String>,
    ) -> Result<Self> {
        let (seq_opt, pat_str, ignore_merges, raw) = pre_pattern_for(pre)?;
        let mut ids = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            ids.insert(t.clone(), i as i32);
        }
        if ids.len() != tokens.len() {
            bail!(
                "vocabulary has duplicate tokens: {} entries, {} unique",
                tokens.len(),
                ids.len()
            );
        }

        let mut ranks = HashMap::with_capacity(merges.len());
        let mut merges_ordered = Vec::with_capacity(merges.len());
        for (i, m) in merges.iter().enumerate() {
            if m.is_empty() {
                continue;
            }
            let mut parts = m.split(' ');
            let (Some(left), Some(right), None) = (parts.next(), parts.next(), parts.next()) else {
                bail!("merge {i} is not a pair: {m:?}");
            };
            if !raw && (!ids.contains_key(left) || !ids.contains_key(right)) {
                bail!("merge {i} names a token outside the vocabulary: {m:?}");
            }
            let pair = (left.to_string(), right.to_string());
            ranks.insert(pair.clone(), merges_ordered.len());
            merges_ordered.push(pair);
        }

        let re = FancyRegex::new(pat_str)
            .with_context(|| format!("Failed to compile pre-tokenizer pattern for {pre}"))?;
        let (seq, pre_sequence_strs) = if let Some(s) = seq_opt {
            let mut compiled = Vec::with_capacity(s.len());
            let mut strs = Vec::with_capacity(s.len());
            for item in s {
                compiled.push(FancyRegex::new(item)?);
                strs.push((*item).to_string());
            }
            (Some(compiled), Some(strs))
        } else {
            (None, None)
        };

        let mut special_tokens = HashMap::new();
        let mut always_pairs = Vec::new();
        let mut all_special_pairs = Vec::new();
        let mut control_tokens = Vec::new();
        if let Some(ref tt) = token_types {
            for (i, &ty) in tt.iter().enumerate() {
                if i >= tokens.len() {
                    break;
                }
                if ty == 3 || ty == 4 {
                    let tok = tokens[i].clone();
                    special_tokens.insert(tok.clone(), i as i32);
                    all_special_pairs.push((tok.clone(), i as i32));
                    if ty == 4 {
                        always_pairs.push((tok, i as i32));
                    } else {
                        control_tokens.push(tok);
                    }
                }
            }
        }
        let max_special_len = special_tokens.keys().map(|s| s.len()).max().unwrap_or(1);
        let always_matcher = LiteralMatcher::build(always_pairs);
        let special_matcher = LiteralMatcher::build(all_special_pairs);

        let (b2u, u2b) = bytes_to_unicode_tables();
        let mut bytes_table = Vec::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            let ty = token_types
                .as_ref()
                .and_then(|tt| tt.get(i).copied())
                .unwrap_or(1);
            let raw_bytes = if raw {
                if ty == 6 && t.len() == 6 && t.starts_with("<0x") && t.ends_with('>') {
                    if let Ok(b) = u8::from_str_radix(&t[3..5], 16) {
                        vec![b]
                    } else {
                        t.replace(SPACE, " ").into_bytes()
                    }
                } else {
                    t.replace(SPACE, " ").into_bytes()
                }
            } else if ty == 3 || ty == 4 {
                t.as_bytes().to_vec()
            } else {
                let mut buf = Vec::with_capacity(t.len());
                let mut fallback_utf8 = false;
                for ch in t.chars() {
                    if let Some(&b) = u2b.get(&ch) {
                        buf.push(b);
                    } else {
                        fallback_utf8 = true;
                        break;
                    }
                }
                if fallback_utf8 {
                    t.as_bytes().to_vec()
                } else {
                    buf
                }
            };
            bytes_table.push(raw_bytes);
        }

        Ok(Self {
            tokens,
            pre: if pre.is_empty() {
                "qwen35".to_string()
            } else {
                pre.to_string()
            },
            raw,
            ignore_merges,
            token_types,
            special_ids,
            ids,
            special_tokens,
            control_tokens,
            max_special_len,
            chat_template,
            merges_ordered,
            ranks,
            pre_pattern: pat_str.to_string(),
            pre_sequence_strs,
            re,
            seq,
            always_matcher,
            special_matcher,
            b2u,
            bytes_table,
            piece_cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn from_gguf(path: &Path) -> Result<Self> {
        let hdr = read_gguf_header(path, true, false)?;
        let md = &hdr.metadata;
        let tokens = md
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_string_vec())
            .context("GGUF is missing tokenizer.ggml.tokens")?;
        let model = md
            .get("tokenizer.ggml.model")
            .and_then(|v| v.as_str())
            .unwrap_or("gpt2");
        if !matches!(model, "gpt2" | "gemma4") {
            bail!("expected a BPE tokenizer (model 'gpt2' or 'gemma4'), got {model:?}");
        }
        let merges = md
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.as_string_vec())
            .unwrap_or_default();
        if model == "gpt2" && merges.is_empty() {
            bail!("GGUF is missing tokenizer.ggml.merges");
        }
        let token_types = md
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_i32_vec());
        let mut special_ids = HashMap::new();
        for (k, v) in md {
            if k.starts_with("tokenizer.ggml.") && k.ends_with("_token_id") {
                if let Some(id) = v.as_i64() {
                    special_ids.insert(k.clone(), id as i32);
                }
            }
        }
        let mut pre = if model == "gemma4" {
            "gemma4".to_string()
        } else {
            md.get("tokenizer.ggml.pre")
                .and_then(|v| v.as_str())
                .unwrap_or("qwen35")
                .to_string()
        };
        if md.get("general.architecture").and_then(|v| v.as_str()) == Some("nemochonk")
            && pre == "tekken"
        {
            pre = "tekken-num3".to_string();
        }
        let chat_template = md
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        Self::new(tokens, merges, token_types, &pre, special_ids, chat_template)
    }

    pub fn from_dir(path: &Path) -> Result<Self> {
        let vocab_text = fs::read_to_string(path.join("vocab.json"))
            .with_context(|| format!("Missing vocab.json in {}", path.display()))?;
        let vocab_map: HashMap<String, usize> = serde_json::from_str(&vocab_text)?;
        let mut tokens = vec![String::new(); vocab_map.len()];
        for (tok, idx) in vocab_map {
            if idx >= tokens.len() {
                bail!("vocab.json index {idx} out of bounds");
            }
            tokens[idx] = tok;
        }
        let merges: Vec<String> = if path.join("merges.json").is_file() {
            serde_json::from_str(&fs::read_to_string(path.join("merges.json"))?)?
        } else if path.join("merges.txt").is_file() {
            let raw = fs::read_to_string(path.join("merges.txt"))?;
            if raw.is_empty() {
                Vec::new()
            } else {
                raw.split('\n').map(String::from).collect()
            }
        } else {
            Vec::new()
        };
        let token_types: Option<Vec<i32>> = if path.join("token_type.json").is_file() {
            serde_json::from_str(&fs::read_to_string(path.join("token_type.json"))?)?
        } else {
            None
        };
        let meta: Value = if path.join("tokenizer.json").is_file() {
            serde_json::from_str(&fs::read_to_string(path.join("tokenizer.json"))?)?
        } else {
            json!({})
        };
        let pre = meta
            .get("pre")
            .and_then(|v| v.as_str())
            .unwrap_or("qwen35");
        let mut special_ids = HashMap::new();
        if let Some(obj) = meta.get("special_ids").and_then(|v| v.as_object()) {
            for (k, v) in obj {
                if let Some(id) = v.as_i64() {
                    special_ids.insert(k.clone(), id as i32);
                }
            }
        }
        let chat_template = fs::read_to_string(path.join("chat_template.jinja")).ok();
        Self::new(tokens, merges, token_types, pre, special_ids, chat_template)
    }

    pub fn extract_from_gguf(gguf_path: &Path, out_dir: &Path) -> Result<Value> {
        let out = out_dir.join("tokenizer");
        fs::create_dir_all(&out)?;
        let tk = Self::from_gguf(gguf_path)?;
        let cfg = json!({
            "model": if tk.raw { "gemma4" } else { "gpt2" },
            "pre": tk.pre,
            "vocab_size": tk.tokens.len(),
            "n_merges": tk.merges_ordered.len(),
            "special_ids": tk.special_ids,
            "add_bos_token": false,
            "pre_pattern": tk.pre_pattern,
            "pre_sequence": tk.pre_sequence_strs,
            "ignore_merges": tk.ignore_merges,
        });
        let merges_lines: Vec<String> = tk
            .merges_ordered
            .iter()
            .map(|(l, r)| format!("{l} {r}"))
            .collect();
        if tk.raw {
            fs::write(out.join("merges.json"), serde_json::to_string(&merges_lines)?)?;
        } else {
            fs::write(out.join("merges.txt"), merges_lines.join("\n"))?;
        }
        fs::write(
            out.join("token_type.json"),
            serde_json::to_string(&tk.token_types)?,
        )?;
        fs::write(
            out.join("tokenizer.json"),
            serde_json::to_string_pretty(&cfg)?,
        )?;
        if let Some(ref tpl) = tk.chat_template {
            let normalized = tpl.replace("\r\n", "\n");
            fs::write(out.join("chat_template.jinja"), normalized)?;
        }
        // Write vocab.json last as completion marker.
        fs::write(out.join("vocab.json"), serde_json::to_string(&tk.ids)?)?;
        Ok(cfg)
    }

    fn bpe(&self, word: &str) -> Vec<String> {
        let chars: Vec<char> = word.chars().collect();
        if chars.len() <= 1 {
            return chars.into_iter().map(|c| c.to_string()).collect();
        }
        if chars.len() > HEAP_MIN {
            return self.bpe_heap(&chars);
        }
        let mut parts: Vec<String> = chars.into_iter().map(|c| c.to_string()).collect();
        while parts.len() > 1 {
            let mut best: Option<(usize, usize)> = None;
            for i in 0..parts.len() - 1 {
                if let Some(&r) = self.ranks.get(&(parts[i].clone(), parts[i + 1].clone())) {
                    if best.map(|(_, br)| r < br).unwrap_or(true) {
                        best = Some((i, r));
                    }
                }
            }
            let Some((idx, _)) = best else { break };
            let merged = format!("{}{}", parts[idx], parts[idx + 1]);
            parts.splice(idx..idx + 2, std::iter::once(merged));
        }
        parts
    }

    fn bpe_heap(&self, chars: &[char]) -> Vec<String> {
        let n = chars.len();
        let mut parts: Vec<Option<String>> = chars.iter().map(|c| Some(c.to_string())).collect();
        let mut nxt: Vec<isize> = (1..=n as isize).collect();
        nxt[n - 1] = -1;
        let mut prv: Vec<isize> = (-1..(n as isize - 1)).collect();
        let mut heap: BinaryHeap<Reverse<(usize, usize, String, String)>> = BinaryHeap::new();
        for i in 0..n - 1 {
            let l = parts[i].as_ref().unwrap().clone();
            let r = parts[i + 1].as_ref().unwrap().clone();
            if let Some(&rank) = self.ranks.get(&(l.clone(), r.clone())) {
                heap.push(Reverse((rank, i, l, r)));
            }
        }
        while let Some(Reverse((_, i, left, right))) = heap.pop() {
            let j_isize = nxt[i];
            if j_isize < 0 {
                continue;
            }
            let j = j_isize as usize;
            if parts[i].as_deref() != Some(left.as_str())
                || parts[j].as_deref() != Some(right.as_str())
            {
                continue;
            }
            let merged = format!("{left}{right}");
            parts[i] = Some(merged.clone());
            parts[j] = None;
            let k = nxt[j];
            nxt[i] = k;
            if k >= 0 {
                let ku = k as usize;
                prv[ku] = i as isize;
                if let Some(ref right_tok) = parts[ku] {
                    if let Some(&r2) = self.ranks.get(&(merged.clone(), right_tok.clone())) {
                        heap.push(Reverse((r2, i, merged.clone(), right_tok.clone())));
                    }
                }
            }
            let p = prv[i];
            if p >= 0 {
                let pu = p as usize;
                if let Some(ref left_tok) = parts[pu] {
                    if let Some(&r2) = self.ranks.get(&(left_tok.clone(), merged.clone())) {
                        heap.push(Reverse((r2, pu, left_tok.clone(), merged)));
                    }
                }
            }
        }
        parts.into_iter().flatten().collect()
    }

    fn pieces<'a>(&self, text: &'a str) -> Vec<&'a str> {
        if let Some(ref seq) = self.seq {
            let mut cur = vec![text];
            for pat in seq {
                let mut out = Vec::new();
                for piece in cur {
                    let mut at = 0usize;
                    let mut iter = pat.find_iter(piece);
                    while let Some(Ok(m)) = iter.next() {
                        if m.start() > at {
                            out.push(&piece[at..m.start()]);
                        }
                        if m.end() > m.start() {
                            out.push(m.as_str());
                        }
                        at = m.end();
                    }
                    if at < piece.len() {
                        out.push(&piece[at..]);
                    }
                }
                cur = out;
            }
            cur
        } else {
            let mut out = Vec::new();
            let mut iter = self.re.find_iter(text);
            while let Some(Ok(m)) = iter.next() {
                out.push(m.as_str());
            }
            out
        }
    }

    fn encode_raw(&self, text: &str) -> Vec<i32> {
        let replaced = text.replace(' ', &SPACE.to_string());
        let mut out = Vec::new();
        let mut iter = self.re.find_iter(&replaced);
        while let Some(Ok(m)) = iter.next() {
            let piece = m.as_str();
            if let Some(cached) = self.piece_cache.lock().get(piece).cloned() {
                out.extend(cached);
                continue;
            }
            let got = if piece.starts_with('\n') && self.ids.contains_key(piece) {
                vec![self.ids[piece]]
            } else {
                let mut ids = Vec::new();
                for tok in self.bpe(piece) {
                    if let Some(&id) = self.ids.get(&tok) {
                        ids.push(id);
                    } else {
                        for b in tok.as_bytes() {
                            let hex_tok = format!("<0x{b:02X}>");
                            if let Some(&id) = self.ids.get(&hex_tok) {
                                ids.push(id);
                            }
                        }
                    }
                }
                ids
            };
            let mut cache = self.piece_cache.lock();
            if cache.len() < PIECE_CACHE_MAX {
                cache.insert(piece.to_string(), got.clone());
            }
            out.extend(got);
        }
        out
    }

    fn encode_plain(&self, text: &str) -> Vec<i32> {
        if text.is_empty() {
            return Vec::new();
        }
        if self.raw {
            return self.encode_raw(text);
        }
        let mut out = Vec::new();
        for piece in self.pieces(text) {
            if let Some(cached) = self.piece_cache.lock().get(piece).cloned() {
                out.extend(cached);
                continue;
            }
            let mut mapped = String::with_capacity(piece.len() * 2);
            for &b in piece.as_bytes() {
                mapped.push(self.b2u[b as usize]);
            }
            let direct = if self.ignore_merges {
                self.ids.get(&mapped).copied().filter(|&id| {
                    self.token_types
                        .as_ref()
                        .and_then(|tt| tt.get(id as usize).copied())
                        .map(|ty| !matches!(ty, 3..=5))
                        .unwrap_or(true)
                })
            } else {
                None
            };
            let got = if let Some(id) = direct {
                vec![id]
            } else {
                let mut ids = Vec::new();
                for tok in self.bpe(&mapped) {
                    if let Some(&id) = self.ids.get(&tok) {
                        ids.push(id);
                    }
                }
                ids
            };
            let mut cache = self.piece_cache.lock();
            if cache.len() < PIECE_CACHE_MAX {
                cache.insert(piece.to_string(), got.clone());
            }
            out.extend(got);
        }
        out
    }

    pub fn encode_marked(
        &self,
        text: &str,
        parse_special: bool,
        plain: &[(usize, usize)],
    ) -> (Vec<i32>, Vec<(usize, usize)>) {
        let matcher = if parse_special {
            self.special_matcher.as_ref()
        } else {
            self.always_matcher.as_ref()
        };
        let Some(m) = matcher else {
            return (self.encode_plain(text), Vec::new());
        };
        let mut sorted_plain = plain.to_vec();
        sorted_plain.sort_unstable();
        let mut span_idx = 0usize;
        let mut plain_end = 0usize;

        let mut out = Vec::new();
        let mut marks = Vec::new();
        let mut pos = 0usize;
        for mat in m.ac.find_iter(text) {
            let start = mat.start();
            while span_idx < sorted_plain.len() && sorted_plain[span_idx].0 <= start {
                plain_end = plain_end.max(sorted_plain[span_idx].1);
                span_idx += 1;
            }
            if start < plain_end {
                continue;
            }
            if start > pos {
                out.extend(self.encode_plain(&text[pos..start]));
            }
            out.push(m.ids[mat.pattern().as_usize()]);
            pos = mat.end();
            marks.push((pos, out.len()));
        }
        if pos < text.len() {
            out.extend(self.encode_plain(&text[pos..]));
        }
        (out, marks)
    }

    pub fn encode(&self, text: &str, parse_special: bool, plain: &[(usize, usize)]) -> Vec<i32> {
        self.encode_marked(text, parse_special, plain).0
    }

    pub fn token_bytes(&self, id: i32) -> &[u8] {
        if id < 0 || (id as usize) >= self.bytes_table.len() {
            return &[];
        }
        &self.bytes_table[id as usize]
    }

    pub fn decode(&self, ids: &[i32]) -> String {
        let mut raw = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            raw.extend_from_slice(self.token_bytes(id));
        }
        String::from_utf8_lossy(&raw).into_owned()
    }

    pub fn eos_ids(&self) -> Vec<i32> {
        let mut out = Vec::new();
        if let Some(&id) = self.special_ids.get("tokenizer.ggml.eos_token_id") {
            out.push(id);
        }
        for name in [
            "<|im_end|>",
            "<|endoftext|>",
            "</s>",
            "<|eot_id|>",
            "<end_of_turn>",
            "<turn|>",
            "<｜end▁of▁sentence｜>",
        ] {
            if let Some(&id) = self.ids.get(name) {
                if !out.contains(&id) {
                    out.push(id);
                }
            }
        }
        out
    }

    pub fn turn_ids(&self) -> Vec<i32> {
        let mut out = Vec::new();
        for name in [
            "<|im_start|>",
            "[INST]",
            "<start_of_turn>",
            "<|turn>",
            "<|start_header_id|>",
            "<｜User｜>",
        ] {
            if let Some(&id) = self.ids.get(name) {
                if !out.contains(&id) {
                    out.push(id);
                }
            }
        }
        out
    }
}

/// Incremental streaming UTF-8 detokenizer that holds trailing partial UTF-8 bytes across tokens.
#[derive(Default)]
pub struct Detokenizer {
    buf: Vec<u8>,
}

impl Detokenizer {
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    pub fn pending(&self) -> bool {
        !self.buf.is_empty()
    }

    pub fn push(&mut self, tok: &Tokenizer, id: i32) -> String {
        self.buf.extend_from_slice(tok.token_bytes(id));
        match std::str::from_utf8(&self.buf) {
            Ok(s) => {
                let out = s.to_string();
                self.buf.clear();
                out
            }
            Err(err) => {
                let valid = err.valid_up_to();
                let mut out = String::new();
                if valid > 0 {
                    out.push_str(unsafe { std::str::from_utf8_unchecked(&self.buf[..valid]) });
                    self.buf.drain(..valid);
                }
                if let Some(bad_len) = err.error_len() {
                    out.push('\u{FFFD}');
                    self.buf.drain(..bad_len);
                    if !self.buf.is_empty() {
                        if let Ok(rest) = std::str::from_utf8(&self.buf) {
                            out.push_str(rest);
                            self.buf.clear();
                        }
                    }
                }
                out
            }
        }
    }

    pub fn finish(&mut self) -> String {
        if self.buf.is_empty() {
            return String::new();
        }
        let out = String::from_utf8_lossy(&self.buf).into_owned();
        self.buf.clear();
        out
    }
}

struct PromptCacheEntry {
    text: String,
    plain: Vec<(usize, usize)>,
    ids: Vec<i32>,
    ends: Vec<usize>,
    counts: Vec<usize>,
}

pub struct PromptEncoder {
    keep: usize,
    entries: Mutex<Vec<PromptCacheEntry>>,
}

impl PromptEncoder {
    pub fn new(keep: usize) -> Self {
        Self {
            keep: keep.max(1),
            entries: Mutex::new(Vec::new()),
        }
    }

    pub fn encode(
        &self,
        tok: &Tokenizer,
        text: &str,
        plain: &[(usize, usize)],
        store: bool,
    ) -> Vec<i32> {
        let mut sorted_plain = plain.to_vec();
        sorted_plain.sort_unstable();

        let (ids, ends, counts, reused_idx) = {
            let guard = self.entries.lock();
            for e in guard.iter() {
                if e.text == text && e.plain == sorted_plain {
                    return e.ids.clone();
                }
            }
            let margin = tok.max_special_len.saturating_sub(1);
            let mut best: Option<(usize, usize)> = None;
            for (idx, e) in guard.iter().enumerate() {
                let lcp = e
                    .text
                    .as_bytes()
                    .iter()
                    .zip(text.as_bytes().iter())
                    .take_while(|(a, b)| a == b)
                    .count();
                let same = plain_agree_until(&e.plain, &sorted_plain, lcp);
                if same >= margin {
                    let limit = same - margin;
                    let k = e.ends.partition_point(|&end| end <= limit);
                    if k > 0 {
                        let cut_k = k - 1;
                        if best
                            .map(|(bi, bk)| e.ends[cut_k] > guard[bi].ends[bk])
                            .unwrap_or(true)
                        {
                            best = Some((idx, cut_k));
                        }
                    }
                }
            }
            if let Some((idx, cut_k)) = best {
                let e = &guard[idx];
                let c = e.ends[cut_k];
                let n = e.counts[cut_k];
                let rest: Vec<(usize, usize)> = sorted_plain
                    .iter()
                    .filter(|&&(_, y)| y > c)
                    .map(|&(x, y)| (x.saturating_sub(c), y - c))
                    .collect();
                let (tail, marks) = tok.encode_marked(&text[c..], true, &rest);
                let mut ids = e.ids[..n].to_vec();
                ids.extend(tail);
                let mut ends = e.ends[..=cut_k].to_vec();
                ends.extend(marks.iter().map(|(end, _)| c + *end));
                let mut counts = e.counts[..=cut_k].to_vec();
                counts.extend(marks.iter().map(|(_, cnt)| n + *cnt));
                let replace = if 2 * c > e.text.len() {
                    Some(idx)
                } else {
                    None
                };
                (ids, ends, counts, replace)
            } else {
                drop(guard);
                let (ids, marks) = tok.encode_marked(text, true, &sorted_plain);
                let ends = marks.iter().map(|m| m.0).collect();
                let counts = marks.iter().map(|m| m.1).collect();
                (ids, ends, counts, None)
            }
        };

        if !store {
            return ids;
        }
        let mut guard = self.entries.lock();
        if let Some(idx) = reused_idx {
            if idx < guard.len() {
                guard.remove(idx);
            }
        }
        guard.insert(
            0,
            PromptCacheEntry {
                text: text.to_string(),
                plain: sorted_plain,
                ids: ids.clone(),
                ends,
                counts,
            },
        );
        if guard.len() > self.keep {
            guard.truncate(self.keep);
        }
        ids
    }
}

fn plain_agree_until(a: &[(usize, usize)], b: &[(usize, usize)], limit: usize) -> usize {
    let ca: Vec<(usize, usize)> = a
        .iter()
        .filter(|&&(x, y)| x < limit && y > x)
        .map(|&(x, y)| (x, y.min(limit)))
        .collect();
    let cb: Vec<(usize, usize)> = b
        .iter()
        .filter(|&&(x, y)| x < limit && y > x)
        .map(|&(x, y)| (x, y.min(limit)))
        .collect();
    for (&(xa, ya), &(xb, yb)) in ca.iter().zip(cb.iter()) {
        if (xa, ya) != (xb, yb) {
            return if xa != xb { xa.min(xb) } else { ya.min(yb) };
        }
    }
    if ca.len() != cb.len() {
        let shorter = ca.len().min(cb.len());
        return if ca.len() > cb.len() {
            ca[shorter].0
        } else {
            cb[shorter].0
        };
    }
    limit
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bpe_special_and_roundtrip() {
        let (b2u, _) = bytes_to_unicode_tables();
        let mut tokens: Vec<String> = (0..256).map(|b| b2u[b].to_string()).collect();
        let mut types = vec![1i32; 256];
        // Add a simple merge: 'H' + 'e' -> "He"
        tokens.push("He".to_string());
        types.push(1);
        // Control token (type 3) and User-defined token (type 4)
        tokens.push("<|im_start|>".to_string());
        types.push(3);
        tokens.push("<|im_end|>".to_string());
        types.push(3);
        tokens.push("<think>".to_string());
        types.push(4);

        let merges = vec!["H e".to_string()];
        let tk = Tokenizer::new(
            tokens,
            merges,
            Some(types),
            "qwen35",
            HashMap::new(),
            None,
        )
        .unwrap();

        for s in [
            "",
            "Hello, world!",
            "  leading and trailing  ",
            "你好，世界 😀🚀",
            "e\u{0301}\u{0301} combining \x00\x01\x7f 1234567890",
        ] {
            let ids = tk.encode(s, false, &[]);
            assert_eq!(tk.decode(&ids), s);
        }

        // Type 4 (<think>) matches even with parse_special=false; Type 3 (<|im_end|>) only with parse_special=true.
        let ids_no_special = tk.encode("<think><|im_end|>", false, &[]);
        assert_eq!(ids_no_special[0], 259);
        assert!(ids_no_special.len() > 2);

        let ids_special = tk.encode("<think><|im_end|>", true, &[]);
        assert_eq!(ids_special, vec![259, 258]);

        // Plain span suppresses special matching
        let ids_plain = tk.encode("<think>", true, &[(0, 7)]);
        assert!(ids_plain.len() > 1);
    }
}
