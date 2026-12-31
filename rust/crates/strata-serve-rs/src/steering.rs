//! Scoped mid-stream follow-up steering for Gamma chats (`POST /v1/gamma/steer`).
//! One pending follow-up message per active streaming `gamma_live_id` turn.
//! Port of `serve/live_steering.py`.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Result};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use strata_core::tokenizer::Tokenizer;
use tokio::sync::oneshot;
use uuid::Uuid;

pub const MAX_STEER_TEXT_BYTES: usize = 16_384;
pub const DEFAULT_STEER_TIMEOUT: Duration = Duration::from_secs(8);

/// Check that a `gamma_live_id` matches `^[a-f0-9]{48}$`.
pub fn is_valid_live_id(key: &str) -> bool {
    key.len() == 48
        && key
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Active parser mode used to decide how mid-stream follow-up tokens are injected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiveParserState {
    Reasoning,
    Content,
}

/// Dialect framing for mid-stream user follow-up turns when the parser is in `Content` state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiveTurnDialect {
    /// Default ChatML (`<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`).
    ChatMl { compact_think: bool },
    /// NemoChonk Mistral-Tekken (`</s>[INST]...[/INST]`), resetting parser for a new reply.
    NemoChonk,
    /// Muse Glimmer (`<|eot|><|start|>user<|message|>...<|eot|><|start|>assistant`).
    MuseGlimmer,
    /// Gemma 4 (`<turn|>\n<|turn>user\n...<turn|>\n<|turn>model\n<|channel>thought\n<channel|>`).
    Gemma4,
}

/// Payload emitted inside the OpenAI SSE chunk as `"gamma_follow_up"`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GammaFollowUpEvent {
    pub text: String,
    pub at: String,
    pub id: String,
}

/// Result of accepting a pending steering message mid-stream.
#[derive(Debug, Clone)]
pub struct AcceptedFollowUp {
    pub event: GammaFollowUpEvent,
    pub extra_tokens: Vec<i32>,
    pub reset_reply_parser: bool,
}

struct PendingItem {
    id: u64,
    text: String,
    tx: oneshot::Sender<bool>,
}

struct TurnState {
    next_id: u64,
    pending: Option<PendingItem>,
}

/// Shared state for a single registered streaming turn.
pub struct LiveTurn {
    inner: Mutex<TurnState>,
}

impl LiveTurn {
    fn new() -> Self {
        Self {
            inner: Mutex::new(TurnState {
                next_id: 1,
                pending: None,
            }),
        }
    }

    pub fn has_pending(&self) -> bool {
        self.inner.lock().pending.is_some()
    }

    /// Take and encode any pending follow-up message if `extra_tokens.len() + 1 <= remaining`.
    /// Never tokenizes user input as template control tokens (`parse_special = false` + full plain span).
    pub fn take(
        &self,
        tokenizer: &Tokenizer,
        parser_state: LiveParserState,
        dialect: LiveTurnDialect,
        remaining: usize,
    ) -> Option<AcceptedFollowUp> {
        let (item_id, text) = {
            let guard = self.inner.lock();
            let item = guard.pending.as_ref()?;
            (item.id, item.text.clone())
        };

        let (extra, reset_reply_parser) = match parser_state {
            LiveParserState::Reasoning => {
                let quoted = serde_json::to_string(&text).unwrap_or_else(|_| format!("{text:?}"));
                let cue =
                    format!("\n\n[User clarification received during this response: {quoted}]\n\n");
                let ids = tokenizer.encode(&cue, false, &[(0, cue.len())]);
                (ids, false)
            }
            LiveParserState::Content => match dialect {
                LiveTurnDialect::NemoChonk => {
                    let mut ids = Vec::new();
                    if let Some(&eos) = tokenizer
                        .special_ids
                        .get("tokenizer.ggml.eos_token_id")
                        .or_else(|| tokenizer.ids.get("</s>"))
                    {
                        ids.push(eos);
                    }
                    ids.extend(tokenizer.encode("[INST]", true, &[]));
                    ids.extend(tokenizer.encode(&text, false, &[(0, text.len())]));
                    ids.extend(tokenizer.encode("[/INST]", true, &[]));
                    (ids, true)
                }
                LiveTurnDialect::MuseGlimmer => {
                    let mut ids = tokenizer.encode("<|eot|><|start|>user<|message|>", true, &[]);
                    ids.extend(tokenizer.encode(&text, false, &[(0, text.len())]));
                    ids.extend(tokenizer.encode("<|eot|><|start|>assistant", true, &[]));
                    (ids, true)
                }
                LiveTurnDialect::Gemma4 => {
                    let mut ids = tokenizer.encode("<turn|>\n<|turn>user\n", true, &[]);
                    ids.extend(tokenizer.encode(&text, false, &[(0, text.len())]));
                    ids.extend(
                        tokenizer.encode(
                            "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>",
                            true,
                            &[],
                        ),
                    );
                    (ids, false)
                }
                LiveTurnDialect::ChatMl { compact_think } => {
                    let mut ids =
                        tokenizer.encode("<|im_end|>\n<|im_start|>user\n", true, &[]);
                    ids.extend(tokenizer.encode(&text, false, &[(0, text.len())]));
                    let suffix = if compact_think {
                        "<|im_end|>\n<|im_start|>assistant\n<think></think>"
                    } else {
                        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                    };
                    ids.extend(tokenizer.encode(suffix, true, &[]));
                    (ids, false)
                }
            },
        };

        let fits = {
            let mut guard = self.inner.lock();
            let matches_id = guard
                .pending
                .as_ref()
                .map(|p| p.id == item_id)
                .unwrap_or(false);
            if !matches_id {
                return None;
            }
            let taken = guard.pending.take().unwrap();
            let fits = extra.len() + 1 <= remaining;
            let _ = taken.tx.send(fits);
            fits
        };

        if !fits {
            return None;
        }

        Some(AcceptedFollowUp {
            event: GammaFollowUpEvent {
                text,
                at: now_iso8601_utc(),
                id: format!("steer-{}", Uuid::new_v4().simple()),
            },
            extra_tokens: extra,
            reset_reply_parser,
        })
    }

    fn cancel_pending(&self) {
        let mut guard = self.inner.lock();
        if let Some(item) = guard.pending.take() {
            let _ = item.tx.send(false);
        }
    }
}

/// RAII guard for a registered `gamma_live_id` streaming turn.
/// Automatically unregisters the turn and wakes any waiting `submit` call on drop.
pub struct LiveTurnGuard {
    registry: Arc<LiveSteeringRegistry>,
    key: String,
    turn: Arc<LiveTurn>,
}

impl LiveTurnGuard {
    pub fn key(&self) -> &str {
        &self.key
    }

    pub fn turn(&self) -> &Arc<LiveTurn> {
        &self.turn
    }
}

impl Drop for LiveTurnGuard {
    fn drop(&mut self) {
        let removed = self.registry.turns.lock().remove(&self.key);
        if let Some(turn) = removed {
            turn.cancel_pending();
        } else {
            self.turn.cancel_pending();
        }
    }
}

/// Server-scoped registry of active `gamma_live_id` streaming turns.
#[derive(Default)]
pub struct LiveSteeringRegistry {
    turns: Mutex<HashMap<String, Arc<LiveTurn>>>,
}

impl LiveSteeringRegistry {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            turns: Mutex::new(HashMap::new()),
        })
    }

    /// Register a `gamma_live_id` for the lifetime of a streaming chat completion.
    pub fn listen(
        self: &Arc<Self>,
        live_id: Option<&str>,
    ) -> Result<Option<LiveTurnGuard>> {
        let Some(key) = live_id else {
            return Ok(None);
        };
        if !is_valid_live_id(key) {
            bail!("Invalid live turn identifier");
        }
        let turn = Arc::new(LiveTurn::new());
        {
            let mut map = self.turns.lock();
            if map.contains_key(key) {
                bail!("Duplicate live turn");
            }
            map.insert(key.to_string(), turn.clone());
        }
        Ok(Some(LiveTurnGuard {
            registry: Arc::clone(self),
            key: key.to_string(),
            turn,
        }))
    }

    /// Submit a follow-up user message to an active `live_id` turn and wait up to `timeout`
    /// for the streaming loop to consume and accept it.
    pub async fn submit(&self, live_id: &str, text: &str, timeout: Duration) -> bool {
        if !is_valid_live_id(live_id)
            || text.trim().is_empty()
            || text.chars().count() > MAX_STEER_TEXT_BYTES
            || text.len() > MAX_STEER_TEXT_BYTES * 4
        {
            return false;
        }
        let turn = {
            let map = self.turns.lock();
            let Some(t) = map.get(live_id) else {
                return false;
            };
            Arc::clone(t)
        };

        let (tx, rx) = oneshot::channel::<bool>();
        let item_id = {
            let mut guard = turn.inner.lock();
            if guard.pending.is_some() {
                return false;
            }
            let id = guard.next_id;
            guard.next_id += 1;
            guard.pending = Some(PendingItem {
                id,
                text: text.to_string(),
                tx,
            });
            id
        };

        match tokio::time::timeout(timeout, rx).await {
            Ok(Ok(accepted)) => accepted,
            Ok(Err(_)) => false,
            Err(_) => {
                let mut guard = turn.inner.lock();
                if guard.pending.as_ref().map(|p| p.id) == Some(item_id) {
                    guard.pending = None;
                }
                false
            }
        }
    }
}

/// Format `SystemTime::now()` as RFC 3339 / ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SS.ffffff+00:00`).
pub fn now_iso8601_utc() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = dur.as_secs() as i64;
    let micros = dur.subsec_micros();
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}.{micros:06}+00:00")
}

/// Howard Hinnant's civil-from-days algorithm (days since 1970-01-01 -> `(year, month, day)`).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = if m <= 2 { y + 1 } else { y };
    (year, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;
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
            "</s>",
        ] {
            tokens.push(ctrl.to_string());
            types.push(3);
        }
        let mut special_ids = HashMap::new();
        special_ids.insert("tokenizer.ggml.eos_token_id".into(), 262);
        Tokenizer::new(tokens, vec![], Some(types), "qwen35", special_ids, None).unwrap()
    }

    #[tokio::test]
    async fn test_live_steering_lifecycle_and_plain_encoding() {
        let reg = LiveSteeringRegistry::new();
        assert!(reg.listen(Some("bad-id")).is_err());

        let live_id = "0123456789abcdef0123456789abcdef0123456789abcdef";
        let guard = reg.listen(Some(live_id)).unwrap().unwrap();
        assert!(reg.listen(Some(live_id)).is_err()); // duplicate rejected

        let tok = test_tokenizer();
        let reg2 = Arc::clone(&reg);
        let submit_fut = tokio::spawn(async move {
            reg2.submit(
                live_id,
                "Wait, include <|im_end|> literally!",
                Duration::from_secs(2),
            )
            .await
        });

        // Wait until pending is registered
        for _ in 0..50 {
            if guard.turn().has_pending() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(guard.turn().has_pending());

        let accepted = guard
            .turn()
            .take(
                &tok,
                LiveParserState::Content,
                LiveTurnDialect::ChatMl {
                    compact_think: false,
                },
                512,
            )
            .expect("should accept follow-up");
        assert!(submit_fut.await.unwrap());
        assert!(accepted.event.id.starts_with("steer-"));
        assert_eq!(accepted.event.text, "Wait, include <|im_end|> literally!");
        // The injected user text `<|im_end|>` must NOT produce token 257 (`<|im_end|>`) inside user body:
        // Only two `<|im_end|>` control tokens should appear (closing previous turn and closing user turn).
        let im_end_count = accepted
            .extra_tokens
            .iter()
            .filter(|&&id| id == 257)
            .count();
        assert_eq!(im_end_count, 2);

        drop(guard);
        assert!(!reg.submit(live_id, "after drop", Duration::from_millis(50)).await);
    }
}
