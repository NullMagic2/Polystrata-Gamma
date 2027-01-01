//! Server-Sent Events (`/api/events`) broadcaster supporting all 21 UI event types
//! and tracking active SSE subscriber count for `/api/health` and live monitor pacing.

use std::convert::Infallible;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use axum::body::Body;
use axum::http::{header, HeaderName, HeaderValue, StatusCode};
use axum::response::Response;
use bytes::Bytes;
use futures_util::Stream;
use serde_json::Value;
use strata_core::agent_api::HubEventFn;
use tokio::sync::broadcast;
use tokio::time::{interval, Interval, MissedTickBehavior};
use tokio_stream::wrappers::{errors::BroadcastStreamRecvError, BroadcastStream};

/// All 21 UI event names subscribed by `app/host/src/lib/client.ts`.
pub const UI_EVENT_NAMES: &[&str] = &[
    "engine",
    "monitor",
    "models",
    "native",
    "image-models",
    "runtime",
    "providers",
    "serving",
    "download",
    "log",
    "setup",
    "skills",
    "task",
    "goal",
    "timeskip",
    "plan",
    "queue",
    "chats",
    "chat-wake",
    "browser-view",
    "browser-frame",
];

#[derive(Clone, Debug)]
pub struct SseFrame {
    pub event: String,
    pub raw: Bytes,
}

#[derive(Clone)]
pub struct EventHub {
    tx: broadcast::Sender<SseFrame>,
    close_tx: broadcast::Sender<()>,
    closed: Arc<AtomicBool>,
    clients: Arc<AtomicUsize>,
}

impl Default for EventHub {
    fn default() -> Self {
        Self::new()
    }
}

impl EventHub {
    pub fn new() -> Self {
        let (tx, _) = broadcast::channel(512);
        let (close_tx, _) = broadcast::channel(4);
        Self {
            tx,
            close_tx,
            closed: Arc::new(AtomicBool::new(false)),
            clients: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Close all active `/api/events` SSE streams immediately so graceful HTTP shutdown never blocks.
    pub fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        let _ = self.close_tx.send(());
    }

    pub fn client_count(&self) -> usize {
        self.clients.load(Ordering::Relaxed)
    }

    /// Broadcast an event frame `event: <name>\ndata: <json>\n\n` to all connected SSE clients.
    pub fn send(&self, event: &str, payload: Value) {
        let normalized_event = if event == "engine-log" { "log" } else { event };
        if self.client_count() == 0 && self.tx.receiver_count() == 0 {
            return;
        }
        let json_str = serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string());
        let formatted = format!("event: {normalized_event}\ndata: {json_str}\n\n");
        let _ = self.tx.send(SseFrame {
            event: normalized_event.to_string(),
            raw: Bytes::from(formatted),
        });
    }

    /// Subscribe directly to `SseFrame` items (used in unit/integration tests).
    pub fn subscribe_raw(&self) -> broadcast::Receiver<SseFrame> {
        self.tx.subscribe()
    }

    /// Build a `HubEventFn` callback closure for `strata-agent-rs` (`AgentFactory`).
    pub fn as_callback(&self) -> HubEventFn {
        let hub = self.clone();
        Arc::new(move |event: &str, data: Value| {
            hub.send(event, data);
        })
    }

    /// Create an HTTP `text/event-stream` response for `GET /api/events`.
    pub fn sse_response(&self) -> Response {
        self.clients.fetch_add(1, Ordering::SeqCst);
        let rx = BroadcastStream::new(self.tx.subscribe());
        let mut ping = interval(Duration::from_secs(15));
        ping.set_missed_tick_behavior(MissedTickBehavior::Delay);

        let stream = SseClientStream {
            rx,
            close_rx: BroadcastStream::new(self.close_tx.subscribe()),
            closed: self.closed.clone(),
            clients: self.clients.clone(),
            sent_connected: false,
            first_ping_skipped: false,
            ping,
        };

        let mut resp = Response::new(Body::from_stream(stream));
        *resp.status_mut() = StatusCode::OK;
        let h = resp.headers_mut();
        h.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream; charset=utf-8"),
        );
        h.insert(
            header::CACHE_CONTROL,
            HeaderValue::from_static("no-cache, no-transform"),
        );
        h.insert(header::CONNECTION, HeaderValue::from_static("keep-alive"));
        h.insert(
            HeaderName::from_static("x-accel-buffering"),
            HeaderValue::from_static("no"),
        );
        resp
    }
}

struct SseClientStream {
    rx: BroadcastStream<SseFrame>,
    close_rx: BroadcastStream<()>,
    closed: Arc<AtomicBool>,
    clients: Arc<AtomicUsize>,
    sent_connected: bool,
    first_ping_skipped: bool,
    ping: Interval,
}

impl Drop for SseClientStream {
    fn drop(&mut self) {
        self.clients.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Stream for SseClientStream {
    type Item = Result<Bytes, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.closed.load(Ordering::SeqCst) {
            return Poll::Ready(None);
        }
        if Pin::new(&mut self.close_rx).poll_next(cx).is_ready() {
            return Poll::Ready(None);
        }
        if !self.sent_connected {
            self.sent_connected = true;
            return Poll::Ready(Some(Ok(Bytes::from_static(b": connected\n\n"))));
        }

        loop {
            match Pin::new(&mut self.rx).poll_next(cx) {
                Poll::Ready(Some(Ok(frame))) => return Poll::Ready(Some(Ok(frame.raw))),
                Poll::Ready(Some(Err(BroadcastStreamRecvError::Lagged(_)))) => {
                    // Drop lagged snapshot frames so slow clients never accumulate unbounded heap (#6153).
                    continue;
                }
                Poll::Ready(None) => return Poll::Ready(None),
                Poll::Pending => break,
            }
        }

        while self.ping.poll_tick(cx).is_ready() {
            if !self.first_ping_skipped {
                self.first_ping_skipped = true;
                continue;
            }
            return Poll::Ready(Some(Ok(Bytes::from_static(b": ping\n\n"))));
        }

        Poll::Pending
    }
}
