//! Web Search (`web_search`) and SSRF-Guarded Web Fetch (`web_fetch`) (`web.rs`).
//!
//! Replaces `app/host/server/web-search-ddg.mjs`, `web-search-bing.mjs`, `web-search-open.mjs`,
//! `web-search-keyed.mjs`, and `@deepseek-ai/dsh-tool-web`:
//! - Keyless smart search: polite paced DuckDuckGo HTML/Lite -> Bing HTML -> Wikipedia MediaWiki
//!   + OpenLibrary JSON APIs fallback, with 30-min session caching and exponential backoff on
//!   rate-limit/challenge responses (never attempting to solve or bypass CAPTCHAs).
//! - Keyed/configured providers from `tools_settings`: Brave, Tavily, Serper, Google Custom Search,
//!   SearXNG, Exa, and Perplexity.
//! - `web_fetch`: HTTP GET with DNS/IP SSRF validation across redirects (blocking loopback,
//!   RFC1918 private networks, link-local, CGNAT, and cloud metadata addresses) and clean
//!   HTML-to-readable-text/Markdown extraction.

use std::collections::{HashMap, HashSet};
use std::net::{IpAddr, Ipv4Addr};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use base64::Engine;
use parking_lot::Mutex;
use regex::Regex;
use reqwest::redirect::Policy;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use url::Url;

const BROWSER_UA: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";
const OPEN_API_UA: &str = "PolyStrata/0.2 (+https://github.com/Niko1221/Strata)";
const CACHE_TTL: Duration = Duration::from_secs(30 * 60);
const MAX_FETCH_BYTES: usize = 2 * 1024 * 1024;
const MAX_FETCH_TEXT_CHARS: usize = 32_000;

pub const LIMITED_SENTENCE: &str = "Web search is limited right now. Try again in a minute, or add a search key (Brave, Tavily, Serper, Exa or Perplexity) in Settings → Tools → Web search.";
pub const BLOCKED_MESSAGE: &str = "Web search is limited right now. Try again in a minute, or add a search key in Settings → Tools → Web search. Do not retry this search: go on with what you know and tell the person, in one plain sentence, that web search was limited.";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchSource {
    pub url: String,
    pub title: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snippet: Option<String>,
    #[serde(rename = "publishedAt", skip_serializing_if = "Option::is_none")]
    pub published_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    pub sources: Vec<SearchSource>,
    pub truncated: bool,
}

// ---------------------------------------------------------------------------
// HTML Entity Decoding & Clean HTML -> Readable Text/Markdown Extraction
// ---------------------------------------------------------------------------

pub fn decode_html_entities(input: &str) -> String {
    static ENT_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let re = ENT_RE
        .get_or_init(|| Regex::new(r"&(#x?[0-9a-fA-F]+|[a-zA-Z]+);").expect("entity regex"));
    re.replace_all(input, |caps: &regex::Captures<'_>| {
        let key = &caps[1];
        if let Some(hex_str) = key.strip_prefix("#x").or_else(|| key.strip_prefix("#X")) {
            if let Ok(code) = u32::from_str_radix(hex_str, 16) {
                if let Some(ch) = char::from_u32(code) {
                    return ch.to_string();
                }
            }
            return caps[0].to_string();
        }
        if let Some(dec_str) = key.strip_prefix('#') {
            if let Ok(code) = dec_str.parse::<u32>() {
                if let Some(ch) = char::from_u32(code) {
                    return ch.to_string();
                }
            }
            return caps[0].to_string();
        }
        match key.to_ascii_lowercase().as_str() {
            "amp" => "&".to_string(),
            "lt" => "<".to_string(),
            "gt" => ">".to_string(),
            "quot" => "\"".to_string(),
            "apos" => "'".to_string(),
            "nbsp" => " ".to_string(),
            "mdash" => "—".to_string(),
            "ndash" => "–".to_string(),
            "hellip" => "…".to_string(),
            "middot" => "·".to_string(),
            "copy" => "©".to_string(),
            _ => caps[0].to_string(),
        }
    })
    .into_owned()
}

pub fn strip_html_inline(html: &str) -> String {
    static TAG_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let tag_re = TAG_RE.get_or_init(|| Regex::new(r"<[^>]*>").expect("tag regex"));
    let stripped = tag_re.replace_all(html, " ");
    let decoded = decode_html_entities(&stripped);
    decoded.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Strip scripts/styles/comments and convert HTML structure into clean readable Markdown/text.
pub fn html_to_readable_markdown(html: &str) -> (Option<String>, String) {
    static TITLE_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static DROP_BLOCKS_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static COMMENT_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static HEADING_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static LINK_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static LI_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static BLOCK_BR_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static TAG_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();

    let title_re =
        TITLE_RE.get_or_init(|| Regex::new(r"(?is)<title\b[^>]*>(.*?)</title>").expect("title re"));
    let drop_re = DROP_BLOCKS_RE.get_or_init(|| {
        Regex::new(r"(?is)<(script|style|noscript|svg|template|iframe)\b[^>]*>.*?</(?:script|style|noscript|svg|template|iframe)>")
            .expect("drop blocks re")
    });
    let comment_re =
        COMMENT_RE.get_or_init(|| Regex::new(r"(?s)<!--.*?-->").expect("comment re"));
    let heading_re = HEADING_RE
        .get_or_init(|| Regex::new(r"(?is)<h([1-6])\b[^>]*>(.*?)</h[1-6]>").expect("heading re"));
    let link_re = LINK_RE.get_or_init(|| {
        Regex::new(r#"(?is)<a\b[^>]*\bhref=["']([^"'#][^"']*)["'][^>]*>(.*?)</a>"#)
            .expect("link re")
    });
    let li_re = LI_RE.get_or_init(|| Regex::new(r"(?is)<li\b[^>]*>").expect("li re"));
    let block_br_re = BLOCK_BR_RE.get_or_init(|| {
        Regex::new(r"(?i)</?(?:p|div|section|article|header|footer|main|aside|blockquote|pre|tr|table|ul|ol|br|hr)\b[^>]*>")
            .expect("block br re")
    });
    let tag_re = TAG_RE.get_or_init(|| Regex::new(r"<[^>]+>").expect("tag re"));

    let title = title_re
        .captures(html)
        .map(|c| strip_html_inline(&c[1]))
        .filter(|t| !t.is_empty());

    let mut working = comment_re.replace_all(html, "").into_owned();
    working = drop_re.replace_all(&working, " ").into_owned();
    working = heading_re
        .replace_all(&working, |caps: &regex::Captures<'_>| {
            let level = caps[1].parse::<usize>().unwrap_or(2).clamp(1, 6);
            let txt = strip_html_inline(&caps[2]);
            if txt.is_empty() {
                String::new()
            } else {
                format!("\n\n{} {}\n\n", "#".repeat(level), txt)
            }
        })
        .into_owned();
    working = link_re
        .replace_all(&working, |caps: &regex::Captures<'_>| {
            let href = caps[1].trim();
            let label = strip_html_inline(&caps[2]);
            if label.is_empty() {
                String::new()
            } else if href.starts_with("http://") || href.starts_with("https://") {
                format!("[{label}]({href})")
            } else {
                label
            }
        })
        .into_owned();
    working = li_re.replace_all(&working, "\n- ").into_owned();
    working = block_br_re.replace_all(&working, "\n").into_owned();
    working = tag_re.replace_all(&working, " ").into_owned();
    working = decode_html_entities(&working);

    let mut lines = Vec::new();
    let mut blank_run = 0usize;
    for raw_line in working.lines() {
        let cleaned = raw_line.split_whitespace().collect::<Vec<_>>().join(" ");
        if cleaned.is_empty() {
            blank_run += 1;
            if blank_run == 1 && !lines.is_empty() {
                lines.push(String::new());
            }
        } else {
            blank_run = 0;
            lines.push(cleaned);
        }
    }
    while lines.last().map(|l| l.is_empty()).unwrap_or(false) {
        lines.pop();
    }
    (title, lines.join("\n"))
}

// ---------------------------------------------------------------------------
// DuckDuckGo & Bing Result Parsers
// ---------------------------------------------------------------------------

pub fn unwrap_ddg_url(href: &str) -> Option<String> {
    let mut val = decode_html_entities(href).trim().to_string();
    if val.starts_with("//") {
        val = format!("https:{val}");
    }
    let base = Url::parse("https://duckduckgo.com/").ok()?;
    let parsed = base.join(&val).ok()?;
    for (k, v) in parsed.query_pairs() {
        if k == "uddg" {
            if let Ok(real) = Url::parse(&v) {
                if matches!(real.scheme(), "http" | "https") {
                    return Some(real.to_string());
                }
            }
        }
    }
    if parsed
        .host_str()
        .map(|h| h.ends_with("duckduckgo.com"))
        .unwrap_or(true)
    {
        return None;
    }
    if matches!(parsed.scheme(), "http" | "https") {
        Some(parsed.to_string())
    } else {
        None
    }
}

pub fn parse_ddg_html_results(html: &str) -> Vec<SearchSource> {
    static LINK_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static HREF_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static SNIP_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let link_re = LINK_RE.get_or_init(|| {
        Regex::new(r#"(?i)<a\b[^>]*class="[^"]*\bresult__a\b[^"]*"[^>]*>"#).expect("ddg link re")
    });
    let href_re =
        HREF_RE.get_or_init(|| Regex::new(r#"(?i)href="([^"]*)""#).expect("ddg href re"));
    let snip_re = SNIP_RE.get_or_init(|| {
        Regex::new(r#"(?is)<(?:a|td|div)\b[^>]*class="[^"]*\bresult__snippet\b[^"]*"[^>]*>(.*?)</(?:a|td|div)>"#)
            .expect("ddg snip re")
    });

    let matches: Vec<_> = link_re.find_iter(html).collect();
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    for (i, m) in matches.iter().enumerate() {
        let start = m.end();
        let next = matches.get(i + 1).map(|nm| nm.start()).unwrap_or(html.len());
        let chunk = &html[start..next];
        let Some(close) = chunk.find("</a>") else {
            continue;
        };
        let Some(href) = href_re.captures(m.as_str()).map(|c| c[1].to_string()) else {
            continue;
        };
        let Some(url) = unwrap_ddg_url(&href) else {
            continue;
        };
        let title = strip_html_inline(&chunk[..close]);
        if title.is_empty() {
            continue;
        }
        if let Some(block_idx) = html[..m.start()].rfind("<div class=\"result") {
            let tag_end = html[block_idx..]
                .find('>')
                .map(|o| block_idx + o + 1)
                .unwrap_or(m.start());
            let open_tag = &html[block_idx..tag_end];
            if open_tag.contains("result--ad") || open_tag.contains("result__ad") {
                continue;
            }
        }
        if !seen.insert(url.clone()) {
            continue;
        }
        let snippet = snip_re
            .captures(chunk)
            .map(|c| strip_html_inline(&c[1]))
            .filter(|s| !s.is_empty());
        out.push(SearchSource {
            url,
            title,
            snippet,
            published_at: None,
        });
    }
    out
}

pub fn parse_ddg_lite_results(html: &str) -> Vec<SearchSource> {
    static LINK_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static HREF_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static SNIP_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let link_re = LINK_RE.get_or_init(|| {
        Regex::new(r#"(?i)<a\b[^>]*class=['"][^'"]*\bresult-link\b[^'"]*['"][^>]*>"#)
            .expect("lite link re")
    });
    let href_re =
        HREF_RE.get_or_init(|| Regex::new(r#"(?i)href=['"]([^'"]*)['"]"#).expect("lite href re"));
    let snip_re = SNIP_RE.get_or_init(|| {
        Regex::new(r#"(?is)<td\b[^>]*class=['"][^'"]*\bresult-snippet\b[^'"]*['"][^>]*>(.*?)</td>"#)
            .expect("lite snip re")
    });

    let matches: Vec<_> = link_re.find_iter(html).collect();
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for (i, m) in matches.iter().enumerate() {
        let start = m.end();
        let next = matches.get(i + 1).map(|nm| nm.start()).unwrap_or(html.len());
        let chunk = &html[start..next];
        let Some(close) = chunk.find("</a>") else {
            continue;
        };
        let Some(href) = href_re.captures(m.as_str()).map(|c| c[1].to_string()) else {
            continue;
        };
        let Some(url) = unwrap_ddg_url(&href) else {
            continue;
        };
        let title = strip_html_inline(&chunk[..close]);
        if title.is_empty() || !seen.insert(url.clone()) {
            continue;
        }
        let snippet = snip_re
            .captures(chunk)
            .map(|c| strip_html_inline(&c[1]))
            .filter(|s| !s.is_empty());
        out.push(SearchSource {
            url,
            title,
            snippet,
            published_at: None,
        });
    }
    out
}

pub fn ddg_looks_blocked(status: u16, html: &str) -> bool {
    if matches!(status, 202 | 403 | 418 | 429) {
        return true;
    }
    static BLOCK_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static RES_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let block_re = BLOCK_RE.get_or_init(|| {
        Regex::new(r"(?i)anomaly-modal|anomaly\.js|unusual traffic|are you a (?:robot|human)|captcha|challenge-form")
            .expect("ddg block re")
    });
    let res_re =
        RES_RE.get_or_init(|| Regex::new(r#"class="[^"]*\bresult__a\b"#).expect("ddg res re"));
    let head: String = html.chars().take(60_000).collect();
    block_re.is_match(&head) && !res_re.is_match(html)
}

pub fn unwrap_bing_url(href: &str) -> Option<String> {
    let val = decode_html_entities(href).trim().to_string();
    let base = Url::parse("https://www.bing.com/").ok()?;
    let parsed = base.join(&val).ok()?;
    let host = parsed.host_str().unwrap_or("").to_ascii_lowercase();
    if host == "bing.com" || host.ends_with(".bing.com") {
        for (k, v) in parsed.query_pairs() {
            if k == "u" && v.starts_with("a1") {
                let b64 = &v[2..];
                let decoded = URL_SAFE_NO_PAD
                    .decode(b64.trim_end_matches('='))
                    .or_else(|_| {
                        let std_b64 = b64.replace('-', "+").replace('_', "/");
                        STANDARD.decode(std_b64)
                    })
                    .ok()?;
                let target_str = String::from_utf8(decoded).ok()?;
                let real = Url::parse(&target_str).ok()?;
                if matches!(real.scheme(), "http" | "https") {
                    return Some(real.to_string());
                }
            }
        }
        return None;
    }
    if matches!(parsed.scheme(), "http" | "https") {
        Some(parsed.to_string())
    } else {
        None
    }
}

pub fn parse_bing_results(html: &str) -> Vec<SearchSource> {
    static SPLIT_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static H2_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static HREF_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    static SNIP_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let split_re = SPLIT_RE.get_or_init(|| {
        Regex::new(r#"(?i)<li\b[^>]*\bclass="[^"]*\bb_algo\b[^"]*""#).expect("bing split re")
    });
    let h2_re = H2_RE.get_or_init(|| {
        Regex::new(r"(?is)<h2\b[^>]*>\s*<a\b([^>]*)>(.*?)</a>").expect("bing h2 re")
    });
    let href_re =
        HREF_RE.get_or_init(|| Regex::new(r#"(?i)\bhref="([^"]*)""#).expect("bing href re"));
    let snip_re = SNIP_RE.get_or_init(|| {
        Regex::new(r#"(?is)<div\b[^>]*\bclass="[^"]*\bb_caption\b[^"]*"[^>]*>.*?<p\b[^>]*>(.*?)</p>"#)
            .expect("bing snip re")
    });

    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for block in split_re.split(html).skip(1) {
        let Some(h2) = h2_re.captures(block) else {
            continue;
        };
        let Some(href) = href_re.captures(&h2[1]).map(|c| c[1].to_string()) else {
            continue;
        };
        let Some(url) = unwrap_bing_url(&href) else {
            continue;
        };
        let title = strip_html_inline(&h2[2]);
        if title.is_empty() || !seen.insert(url.clone()) {
            continue;
        }
        let snippet = snip_re
            .captures(block)
            .map(|c| strip_html_inline(&c[1]))
            .filter(|s| !s.is_empty());
        out.push(SearchSource {
            url,
            title,
            snippet,
            published_at: None,
        });
    }
    out
}

pub fn bing_looks_blocked(status: u16, html: &str) -> bool {
    if matches!(status, 403 | 429 | 503) {
        return true;
    }
    if html.contains("b_algo") {
        return false;
    }
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"(?i)captcha|unusual traffic|are you a robot|verify you are (?:a )?human|\bcf-chl|challenge-platform")
            .expect("bing block re")
    });
    let head: String = html.chars().take(80_000).collect();
    re.is_match(&head)
}

// ---------------------------------------------------------------------------
// SSRF IP / Hostname Guard for `web_fetch`
// ---------------------------------------------------------------------------

pub fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_public_ipv4(v4),
        IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return is_public_ipv4(mapped);
            }
            if v6.is_loopback() || v6.is_unspecified() || v6.is_multicast() {
                return false;
            }
            let seg0 = v6.segments()[0];
            // Unique local fc00::/7 or link-local fe80::/10
            if (seg0 & 0xfe00) == 0xfc00 || (seg0 & 0xffc0) == 0xfe80 {
                return false;
            }
            true
        }
    }
}

fn is_public_ipv4(v4: Ipv4Addr) -> bool {
    let o = v4.octets();
    if v4.is_loopback()
        || v4.is_private()
        || v4.is_link_local()
        || v4.is_broadcast()
        || v4.is_documentation()
        || v4.is_unspecified()
        || v4.is_multicast()
    {
        return false;
    }
    // 0.0.0.0/8, 100.64.0.0/10 (CGNAT), 192.0.0.0/24, 198.18.0.0/15, 240.0.0.0/4
    if o[0] == 0
        || (o[0] == 100 && (64..=127).contains(&o[1]))
        || (o[0] == 192 && o[1] == 0 && o[2] == 0)
        || (o[0] == 198 && (o[1] == 18 || o[1] == 19))
        || o[0] >= 240
    {
        return false;
    }
    true
}

pub async fn validate_public_url(raw_url: &str) -> Result<Url> {
    let parsed = Url::parse(raw_url.trim())
        .with_context(|| format!("Invalid URL '{raw_url}' (expected http:// or https://)"))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        bail!("Unsupported URL scheme '{}' (only http and https are allowed).", parsed.scheme());
    }
    let Some(host) = parsed.host_str() else {
        bail!("URL is missing a hostname.");
    };
    let lower = host.trim_matches(['[', ']']).to_ascii_lowercase();
    if lower == "localhost"
        || lower.ends_with(".localhost")
        || lower.ends_with(".local")
        || lower.ends_with(".internal")
        || lower == "metadata.google.internal"
    {
        bail!("Web fetch blocked: non-public IP or local hostname '{host}'.");
    }
    if let Ok(ip) = lower.parse::<IpAddr>() {
        if !is_public_ip(ip) {
            bail!("Web fetch blocked: non-public IP address '{ip}'.");
        }
        return Ok(parsed);
    }

    let port = parsed.port_or_known_default().unwrap_or(80);
    let addrs: Vec<_> = tokio::net::lookup_host((lower.as_str(), port))
        .await
        .with_context(|| format!("ENOTFOUND: could not resolve '{host}'"))?
        .collect();
    if addrs.is_empty() {
        bail!("ENOTFOUND: hostname '{host}' resolved to no addresses.");
    }
    for sa in addrs {
        if !is_public_ip(sa.ip()) {
            bail!(
                "Web fetch blocked: '{host}' resolved to non-public IP address '{}'.",
                sa.ip()
            );
        }
    }
    Ok(parsed)
}

// ---------------------------------------------------------------------------
// Stateful WebClient (Search + Fetch)
// ---------------------------------------------------------------------------

struct SourceBackoff {
    last_req: Option<Instant>,
    blocked_until: Option<Instant>,
    strikes: u32,
}

impl Default for SourceBackoff {
    fn default() -> Self {
        Self {
            last_req: None,
            blocked_until: None,
            strikes: 0,
        }
    }
}

pub struct WebClient {
    http: Client,
    no_redirect_http: Client,
    cache: Mutex<HashMap<String, (Instant, Vec<SearchSource>)>>,
    ddg_state: Mutex<SourceBackoff>,
    bing_state: Mutex<SourceBackoff>,
}

impl Default for WebClient {
    fn default() -> Self {
        Self::new()
    }
}

impl WebClient {
    pub fn new() -> Self {
        let http = Client::builder()
            .timeout(Duration::from_secs(18))
            .user_agent(BROWSER_UA)
            .build()
            .unwrap_or_else(|_| Client::new());
        let no_redirect_http = Client::builder()
            .timeout(Duration::from_secs(20))
            .redirect(Policy::none())
            .user_agent(OPEN_API_UA)
            .build()
            .unwrap_or_else(|_| Client::new());
        Self {
            http,
            no_redirect_http,
            cache: Mutex::new(HashMap::new()),
            ddg_state: Mutex::new(SourceBackoff::default()),
            bing_state: Mutex::new(SourceBackoff::default()),
        }
    }

    pub async fn search(
        &self,
        query: &str,
        max_results: usize,
        tools_settings: &Value,
    ) -> Result<SearchResponse> {
        let q = query.trim();
        if q.is_empty() {
            bail!("Type what to search for.");
        }
        let q_clipped: String = q.chars().take(400).collect();
        let want = max_results.clamp(1, 15);

        let search_cfg = tools_settings.get("search").unwrap_or(tools_settings);
        let provider = search_cfg
            .get("provider")
            .and_then(Value::as_str)
            .unwrap_or("builtin")
            .trim()
            .to_ascii_lowercase();
        let key = search_cfg
            .get("key")
            .or_else(|| search_cfg.get("apiKey"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let custom_url = search_cfg
            .get("url")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_string();

        match provider.as_str() {
            "tavily" if !key.is_empty() => return self.search_tavily(&q_clipped, want, &key).await,
            "brave" if !key.is_empty() => return self.search_brave(&q_clipped, want, &key).await,
            "serper" if !key.is_empty() => return self.search_serper(&q_clipped, want, &key).await,
            "google" if !key.is_empty() => {
                let cx = search_cfg
                    .get("cx")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                return self.search_google(&q_clipped, want, &key, cx).await;
            }
            "exa" if !key.is_empty() => return self.search_exa(&q_clipped, want, &key).await,
            "perplexity" if !key.is_empty() => {
                return self.search_perplexity(&q_clipped, &key).await
            }
            "searxng" => {
                let base = if custom_url.is_empty() {
                    "http://127.0.0.1:8888"
                } else {
                    custom_url.as_str()
                };
                return self.search_searxng(&q_clipped, want, base).await;
            }
            _ => {}
        }

        self.search_builtin_smart(&q_clipped, want).await
    }

    async fn search_builtin_smart(&self, query: &str, want: usize) -> Result<SearchResponse> {
        let cache_key = query.to_lowercase().split_whitespace().collect::<Vec<_>>().join(" ");
        {
            let guard = self.cache.lock();
            if let Some((at, sources)) = guard.get(&cache_key) {
                if at.elapsed() < CACHE_TTL {
                    return Ok(SearchResponse {
                        content: None,
                        sources: sources.iter().take(want).cloned().collect(),
                        truncated: false,
                    });
                }
            }
        }

        let mut rate_limited = false;
        // 1. Polite DuckDuckGo
        if let Some(sources) = self.try_ddg(query, &mut rate_limited).await {
            if !sources.is_empty() {
                self.remember_cache(cache_key, &sources);
                return Ok(SearchResponse {
                    content: None,
                    sources: sources.into_iter().take(want).collect(),
                    truncated: false,
                });
            }
        }

        // 2. Polite Bing fallback
        if let Some(sources) = self.try_bing(query, &mut rate_limited).await {
            if !sources.is_empty() {
                self.remember_cache(cache_key, &sources);
                return Ok(SearchResponse {
                    content: None,
                    sources: sources.into_iter().take(want).collect(),
                    truncated: false,
                });
            }
        }

        // 3. Official zero-CAPTCHA Open JSON APIs (Wikipedia + OpenLibrary)
        let open_sources = self.search_open_apis(query, want).await;
        if !open_sources.is_empty() {
            self.remember_cache(cache_key, &open_sources);
            return Ok(SearchResponse {
                content: None,
                sources: open_sources.into_iter().take(want).collect(),
                truncated: false,
            });
        }

        if rate_limited {
            bail!("{BLOCKED_MESSAGE}");
        }
        Ok(SearchResponse {
            content: None,
            sources: Vec::new(),
            truncated: false,
        })
    }

    fn remember_cache(&self, key: String, sources: &[SearchSource]) {
        let mut guard = self.cache.lock();
        if guard.len() >= 120 {
            if let Some(first) = guard.keys().next().cloned() {
                guard.remove(&first);
            }
        }
        guard.insert(key, (Instant::now(), sources.to_vec()));
    }

    async fn pace_source(state: &Mutex<SourceBackoff>) -> bool {
        let wait_dur = {
            let mut st = state.lock();
            if let Some(until) = st.blocked_until {
                if Instant::now() < until {
                    return false;
                }
                st.blocked_until = None;
            }
            let wait = st
                .last_req
                .and_then(|last| Duration::from_millis(2500).checked_sub(last.elapsed()))
                .unwrap_or(Duration::ZERO);
            st.last_req = Some(Instant::now() + wait);
            wait
        };
        if !wait_dur.is_zero() {
            tokio::time::sleep(wait_dur).await;
        }
        true
    }

    fn note_refusal(state: &Mutex<SourceBackoff>) {
        let mut st = state.lock();
        st.strikes = st.strikes.saturating_add(1);
        let secs = (60u64.saturating_mul(1u64 << st.strikes.saturating_sub(1).min(4))).min(600);
        st.blocked_until = Some(Instant::now() + Duration::from_secs(secs));
    }

    fn note_accepted(state: &Mutex<SourceBackoff>) {
        let mut st = state.lock();
        st.strikes = 0;
        st.blocked_until = None;
    }

    async fn try_ddg(&self, query: &str, rate_limited: &mut bool) -> Option<Vec<SearchSource>> {
        if !Self::pace_source(&self.ddg_state).await {
            *rate_limited = true;
            return None;
        }
        let form = format!(
            "q={}&b=&kl=wt-wt&df=",
            urlencoding::encode(query)
        );
        for (endpoint, origin, is_lite) in [
            ("https://html.duckduckgo.com/html/", "https://html.duckduckgo.com", false),
            ("https://lite.duckduckgo.com/lite/", "https://lite.duckduckgo.com", true),
        ] {
            let resp = self
                .http
                .post(endpoint)
                .header("content-type", "application/x-www-form-urlencoded")
                .header("accept", "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8")
                .header("accept-language", "en-US,en;q=0.9")
                .header("origin", origin)
                .header("referer", format!("{origin}/"))
                .body(form.clone())
                .send()
                .await
                .ok()?;
            let status = resp.status().as_u16();
            let html = resp.text().await.ok()?;
            if ddg_looks_blocked(status, &html) {
                Self::note_refusal(&self.ddg_state);
                *rate_limited = true;
                return None;
            }
            let parsed = if is_lite {
                parse_ddg_lite_results(&html)
            } else {
                parse_ddg_html_results(&html)
            };
            if !parsed.is_empty() {
                Self::note_accepted(&self.ddg_state);
                return Some(parsed);
            }
        }
        Self::note_accepted(&self.ddg_state);
        Some(Vec::new())
    }

    async fn try_bing(&self, query: &str, rate_limited: &mut bool) -> Option<Vec<SearchSource>> {
        if !Self::pace_source(&self.bing_state).await {
            *rate_limited = true;
            return None;
        }
        let url = format!(
            "https://www.bing.com/search?q={}&setlang=en",
            urlencoding::encode(query)
        );
        let resp = self
            .http
            .get(&url)
            .header("accept", "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8")
            .header("accept-language", "en-US,en;q=0.9")
            .send()
            .await
            .ok()?;
        let status = resp.status().as_u16();
        let html = resp.text().await.ok()?;
        if bing_looks_blocked(status, &html) {
            Self::note_refusal(&self.bing_state);
            *rate_limited = true;
            return None;
        }
        Self::note_accepted(&self.bing_state);
        Some(parse_bing_results(&html))
    }

    async fn search_open_apis(&self, query: &str, want: usize) -> Vec<SearchSource> {
        let mut out = Vec::new();
        let wiki_url = format!(
            "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={}&srlimit={}&utf8=1&format=json",
            urlencoding::encode(query),
            want.clamp(3, 8)
        );
        if let Ok(resp) = self
            .http
            .get(&wiki_url)
            .header("user-agent", OPEN_API_UA)
            .header("accept", "application/json")
            .send()
            .await
        {
            if resp.status().is_success() {
                if let Ok(body) = resp.json::<Value>().await {
                    if let Some(hits) = body
                        .get("query")
                        .and_then(|q| q.get("search"))
                        .and_then(Value::as_array)
                    {
                        for h in hits {
                            let Some(title) = h.get("title").and_then(Value::as_str) else {
                                continue;
                            };
                            let slug = title.replace(' ', "_");
                            let page_url = format!(
                                "https://en.wikipedia.org/wiki/{}",
                                urlencoding::encode(&slug)
                            );
                            let snippet = h
                                .get("snippet")
                                .and_then(Value::as_str)
                                .map(strip_html_inline)
                                .filter(|s| !s.is_empty());
                            let pub_at = h
                                .get("timestamp")
                                .and_then(Value::as_str)
                                .map(|s| s.chars().take(10).collect());
                            out.push(SearchSource {
                                url: page_url,
                                title: format!("{title} — Wikipedia (EN)"),
                                snippet,
                                published_at: pub_at,
                            });
                        }
                    }
                }
            }
        }

        if out.len() < want {
            let ol_url = format!(
                "https://openlibrary.org/search.json?q={}&limit=4&fields=key,title,author_name,first_publish_year",
                urlencoding::encode(query)
            );
            if let Ok(resp) = self
                .http
                .get(&ol_url)
                .header("user-agent", OPEN_API_UA)
                .header("accept", "application/json")
                .send()
                .await
            {
                if resp.status().is_success() {
                    if let Ok(body) = resp.json::<Value>().await {
                        if let Some(docs) = body.get("docs").and_then(Value::as_array) {
                            for d in docs {
                                let (Some(k), Some(t)) = (
                                    d.get("key").and_then(Value::as_str),
                                    d.get("title").and_then(Value::as_str),
                                ) else {
                                    continue;
                                };
                                let authors = d
                                    .get("author_name")
                                    .and_then(Value::as_array)
                                    .map(|a| {
                                        a.iter()
                                            .filter_map(Value::as_str)
                                            .take(3)
                                            .collect::<Vec<_>>()
                                            .join(", ")
                                    })
                                    .unwrap_or_default();
                                let year = d.get("first_publish_year").and_then(Value::as_i64);
                                out.push(SearchSource {
                                    url: format!("https://openlibrary.org{k}"),
                                    title: if authors.is_empty() {
                                        format!("{t} (OpenLibrary)")
                                    } else {
                                        format!("{t} — {authors} (OpenLibrary)")
                                    },
                                    snippet: year.map(|y| format!("First published ({y}).")),
                                    published_at: year.map(|y| y.to_string()),
                                });
                            }
                        }
                    }
                }
            }
        }
        out
    }

    async fn search_tavily(&self, query: &str, want: usize, key: &str) -> Result<SearchResponse> {
        let resp = self
            .http
            .post("https://api.tavily.com/search")
            .bearer_auth(key)
            .json(&json!({
                "api_key": key,
                "query": query,
                "search_depth": "basic",
                "include_answer": true,
                "max_results": want,
            }))
            .send()
            .await
            .context("Could not reach Tavily search API")?;
        if !resp.status().is_success() {
            bail!("Tavily search returned HTTP {}", resp.status());
        }
        let body: Value = resp.json().await?;
        let sources = body
            .get("results")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|r| {
                        let url = r.get("url").and_then(Value::as_str)?.to_string();
                        let title = r
                            .get("title")
                            .and_then(Value::as_str)
                            .unwrap_or(&url)
                            .to_string();
                        let snippet = r
                            .get("content")
                            .or_else(|| r.get("snippet"))
                            .and_then(Value::as_str)
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty());
                        let published_at = r
                            .get("published_date")
                            .and_then(Value::as_str)
                            .map(ToString::to_string);
                        Some(SearchSource {
                            url,
                            title,
                            snippet,
                            published_at,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        Ok(SearchResponse {
            content: body
                .get("answer")
                .and_then(Value::as_str)
                .map(ToString::to_string),
            sources,
            truncated: false,
        })
    }

    async fn search_brave(&self, query: &str, want: usize, key: &str) -> Result<SearchResponse> {
        let url = format!(
            "https://api.search.brave.com/res/v1/web/search?q={}&count={want}",
            urlencoding::encode(query)
        );
        let resp = self
            .http
            .get(&url)
            .header("x-subscription-token", key)
            .header("accept", "application/json")
            .send()
            .await
            .context("Could not reach Brave Search API")?;
        if !resp.status().is_success() {
            bail!("Brave Search returned HTTP {}", resp.status());
        }
        let body: Value = resp.json().await?;
        let sources = body
            .get("web")
            .and_then(|w| w.get("results"))
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|r| {
                        let url = r.get("url").and_then(Value::as_str)?.to_string();
                        let title = r
                            .get("title")
                            .and_then(Value::as_str)
                            .unwrap_or(&url)
                            .to_string();
                        let snippet = r
                            .get("description")
                            .and_then(Value::as_str)
                            .map(|s| strip_html_inline(s))
                            .filter(|s| !s.is_empty());
                        Some(SearchSource {
                            url,
                            title,
                            snippet,
                            published_at: None,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        Ok(SearchResponse {
            content: None,
            sources,
            truncated: false,
        })
    }

    async fn search_serper(&self, query: &str, want: usize, key: &str) -> Result<SearchResponse> {
        let resp = self
            .http
            .post("https://google.serper.dev/search")
            .header("X-API-KEY", key)
            .json(&json!({ "q": query, "num": want }))
            .send()
            .await
            .context("Could not reach Serper search API")?;
        if !resp.status().is_success() {
            bail!("Serper search returned HTTP {}", resp.status());
        }
        let body: Value = resp.json().await?;
        let sources = body
            .get("organic")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|r| {
                        let url = r.get("link").and_then(Value::as_str)?.to_string();
                        let title = r
                            .get("title")
                            .and_then(Value::as_str)
                            .unwrap_or(&url)
                            .to_string();
                        let snippet = r
                            .get("snippet")
                            .and_then(Value::as_str)
                            .map(ToString::to_string);
                        Some(SearchSource {
                            url,
                            title,
                            snippet,
                            published_at: r
                                .get("date")
                                .and_then(Value::as_str)
                                .map(ToString::to_string),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        Ok(SearchResponse {
            content: None,
            sources,
            truncated: false,
        })
    }

    async fn search_google(
        &self,
        query: &str,
        want: usize,
        key: &str,
        cx_override: &str,
    ) -> Result<SearchResponse> {
        let (api_key, cx) = if !cx_override.is_empty() {
            (key, cx_override)
        } else if let Some((k, c)) = key.split_once(':') {
            (k, c)
        } else {
            bail!("Google Custom Search requires `key:cx` or `cx` in search settings.");
        };
        let url = format!(
            "https://www.googleapis.com/customsearch/v1?key={}&cx={}&q={}&num={}",
            urlencoding::encode(api_key),
            urlencoding::encode(cx),
            urlencoding::encode(query),
            want.min(10)
        );
        let resp = self
            .http
            .get(&url)
            .send()
            .await
            .context("Could not reach Google Custom Search API")?;
        if !resp.status().is_success() {
            bail!("Google Custom Search returned HTTP {}", resp.status());
        }
        let body: Value = resp.json().await?;
        let sources = body
            .get("items")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|r| {
                        let url = r.get("link").and_then(Value::as_str)?.to_string();
                        let title = r
                            .get("title")
                            .and_then(Value::as_str)
                            .unwrap_or(&url)
                            .to_string();
                        let snippet = r
                            .get("snippet")
                            .and_then(Value::as_str)
                            .map(ToString::to_string);
                        Some(SearchSource {
                            url,
                            title,
                            snippet,
                            published_at: None,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        Ok(SearchResponse {
            content: None,
            sources,
            truncated: false,
        })
    }

    async fn search_exa(&self, query: &str, want: usize, key: &str) -> Result<SearchResponse> {
        let resp = self
            .http
            .post("https://api.exa.ai/search")
            .bearer_auth(key)
            .json(&json!({
                "query": query,
                "type": "auto",
                "numResults": want,
                "contents": { "highlights": { "highlightsPerUrl": 1 } }
            }))
            .send()
            .await
            .context("Could not reach Exa search API")?;
        if !resp.status().is_success() {
            bail!("Exa search returned HTTP {}", resp.status());
        }
        let body: Value = resp.json().await?;
        let sources = body
            .get("results")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(|r| {
                        let url = r.get("url").and_then(Value::as_str)?.to_string();
                        let title = r
                            .get("title")
                            .and_then(Value::as_str)
                            .unwrap_or(&url)
                            .to_string();
                        let snippet = r
                            .get("highlights")
                            .and_then(Value::as_array)
                            .and_then(|h| h.first())
                            .and_then(Value::as_str)
                            .map(ToString::to_string);
                        Some(SearchSource {
                            url,
                            title,
                            snippet,
                            published_at: r
                                .get("publishedDate")
                                .and_then(Value::as_str)
                                .map(ToString::to_string),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        Ok(SearchResponse {
            content: None,
            sources,
            truncated: false,
        })
    }

    async fn search_perplexity(&self, query: &str, key: &str) -> Result<SearchResponse> {
        let resp = self
            .http
            .post("https://api.perplexity.ai/chat/completions")
            .bearer_auth(key)
            .json(&json!({
                "model": "sonar",
                "max_tokens": 1024,
                "messages": [{ "role": "user", "content": query }]
            }))
            .send()
            .await
            .context("Could not reach Perplexity API")?;
        if !resp.status().is_success() {
            bail!("Perplexity search returned HTTP {}", resp.status());
        }
        let body: Value = resp.json().await?;
        let content = body
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            .map(ToString::to_string);
        let sources = if let Some(sr) = body.get("search_results").and_then(Value::as_array) {
            sr.iter()
                .filter_map(|r| {
                    let url = r.get("url").and_then(Value::as_str)?.to_string();
                    let title = r
                        .get("title")
                        .and_then(Value::as_str)
                        .unwrap_or(&url)
                        .to_string();
                    let snippet = r
                        .get("snippet")
                        .and_then(Value::as_str)
                        .map(ToString::to_string);
                    Some(SearchSource {
                        url,
                        title,
                        snippet,
                        published_at: r
                            .get("date")
                            .and_then(Value::as_str)
                            .map(ToString::to_string),
                    })
                })
                .collect()
        } else {
            body.get("citations")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|u| {
                            let s = u.as_str()?.to_string();
                            Some(SearchSource {
                                title: s.clone(),
                                url: s,
                                snippet: None,
                                published_at: None,
                            })
                        })
                        .collect()
                })
                .unwrap_or_default()
        };
        Ok(SearchResponse {
            content,
            sources,
            truncated: false,
        })
    }

    async fn search_searxng(&self, query: &str, want: usize, base: &str) -> Result<SearchResponse> {
        let base_clean = base.trim_end_matches('/').trim_end_matches("/search");
        let url = format!(
            "{base_clean}/search?q={}&format=json",
            urlencoding::encode(query)
        );
        let resp = self
            .http
            .get(&url)
            .header("accept", "application/json")
            .header("user-agent", OPEN_API_UA)
            .send()
            .await
            .with_context(|| format!("Could not reach SearXNG at {base_clean}"))?;
        if !resp.status().is_success() {
            bail!("SearXNG at {base_clean} returned HTTP {}", resp.status());
        }
        let body: Value = resp.json().await?;
        let sources = body
            .get("results")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .take(want)
                    .filter_map(|r| {
                        let url = r.get("url").and_then(Value::as_str)?.to_string();
                        let title = r
                            .get("title")
                            .and_then(Value::as_str)
                            .unwrap_or(&url)
                            .to_string();
                        let snippet = r
                            .get("content")
                            .or_else(|| r.get("snippet"))
                            .and_then(Value::as_str)
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty());
                        Some(SearchSource {
                            url,
                            title,
                            snippet,
                            published_at: None,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        Ok(SearchResponse {
            content: None,
            sources,
            truncated: false,
        })
    }

    /// Format a `SearchResponse` into readable text for the agent's `web_search` tool result.
    pub fn format_search_output(query: &str, res: &SearchResponse) -> String {
        if res.sources.is_empty() && res.content.is_none() {
            return format!("No web search results found for \"{query}\".");
        }
        let mut lines = Vec::new();
        if let Some(ref ans) = res.content {
            if !ans.trim().is_empty() {
                lines.push(format!("Summary: {}", ans.trim()));
                lines.push(String::new());
            }
        }
        lines.push(format!(
            "Search results for \"{query}\" ({} source(s)):",
            res.sources.len()
        ));
        for (idx, s) in res.sources.iter().enumerate() {
            let date_tag = s
                .published_at
                .as_ref()
                .map(|d| format!(" [{d}]"))
                .unwrap_or_default();
            lines.push(format!("\n{}. {}{}\n   URL: {}", idx + 1, s.title, date_tag, s.url));
            if let Some(ref snip) = s.snippet {
                if !snip.is_empty() {
                    lines.push(format!("   {snip}"));
                }
            }
        }
        lines.join("\n")
    }

    /// Fetch a web page with SSRF verification on every redirect hop, stripping HTML into clean text.
    pub async fn fetch_url(&self, raw_url: &str, max_chars: Option<usize>) -> Result<String> {
        let mut current = validate_public_url(raw_url).await?;
        let mut resp = None;

        for _hop in 0..=5 {
            let r = self
                .no_redirect_http
                .get(current.clone())
                .header(
                    "accept",
                    "text/html,application/xhtml+xml,text/plain,application/json;q=0.9,*/*;q=0.5",
                )
                .send()
                .await
                .with_context(|| format!("Web fetch failed for {current}"))?;

            if r.status().is_redirection() {
                if let Some(loc) = r.headers().get(reqwest::header::LOCATION) {
                    let loc_str = loc.to_str().unwrap_or("");
                    let next_url = current
                        .join(loc_str)
                        .with_context(|| format!("Invalid redirect target '{loc_str}'"))?;
                    current = validate_public_url(next_url.as_str()).await?;
                    continue;
                }
            }
            resp = Some(r);
            break;
        }

        let Some(resp) = resp else {
            bail!("Web fetch failed: too many redirects.");
        };
        let status = resp.status();
        if !status.is_success() {
            bail!("Web fetch failed: HTTP {} for {}", status.as_u16(), current);
        }

        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();

        let bytes = resp.bytes().await?;
        let slice = &bytes[..bytes.len().min(MAX_FETCH_BYTES)];
        let raw_text = String::from_utf8_lossy(slice);

        let (title, body_text) = if content_type.contains("html")
            || raw_text.trim_start().starts_with("<!")
            || raw_text.contains("<html")
            || raw_text.contains("<body")
        {
            html_to_readable_markdown(&raw_text)
        } else {
            (None, raw_text.into_owned())
        };

        let cap = max_chars.unwrap_or(MAX_FETCH_TEXT_CHARS).clamp(500, 100_000);
        let total_chars = body_text.chars().count();
        let clipped_body: String = if total_chars > cap {
            let head: String = body_text.chars().take(cap).collect();
            format!(
                "{head}\n\n[… truncated after {cap} of {total_chars} characters …]"
            )
        } else {
            body_text
        };

        let mut header = format!("URL: {current}");
        if let Some(t) = title {
            header.push_str(&format!("\nTitle: {t}"));
        }
        Ok(format!("{header}\n\n{clipped_body}"))
    }
}
