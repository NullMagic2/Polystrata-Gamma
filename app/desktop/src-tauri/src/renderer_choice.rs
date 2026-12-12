//! Let WebKit negotiate DMA-BUF on the current display. The supervisor can retry the window once
//! with shared-memory transport if negotiation repeatedly fails or the window dies during startup.
//! GPU names and kernel module names do not describe EGL/GBM capabilities; WebKit checks those itself.
use std::time::Duration;

pub const FORCE_SHM: &str = "WEBKIT_DMABUF_RENDERER_FORCE_SHM";
pub const OVERRIDES: &[&str] = &[
    "WEBKIT_DISABLE_DMABUF_RENDERER", FORCE_SHM, "WEBKIT_DISABLE_COMPOSITING_MODE",
    "LIBGL_ALWAYS_SOFTWARE", "__NV_DISABLE_EXPLICIT_SYNC",
];

/// Even an explicit "0" is a choice. Automatic recovery must not override it.
pub fn manually_configured(mut present: impl FnMut(&str) -> bool) -> bool {
    OVERRIDES.iter().any(|name| present(name))
}

pub fn may_retry(elapsed: Duration, attempted: bool, configured: bool) -> bool {
    !attempted && !configured && elapsed < STARTUP
}
pub const STARTUP: Duration = Duration::from_secs(10);

/// WebKitGTK can keep the native window alive while failing to produce buffers. A single failure
/// may be recoverable (for example, WebKit tries another format).
pub fn repeated_buffer_failure(lines: &[String]) -> bool {
    lines.iter().filter(|line| {
        ["Failed to create GBM buffer of size ", "Failed to create EGL image from DMABuf of size ",
         "Failed to create EGL image for DMABufs with size ", "Failed to import DMABuf with file descriptor "]
            .iter().any(|prefix| line.trim_start().starts_with(prefix))
    }).take(2).count() == 2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manual_renderer_choices_and_a_completed_retry_are_respected() {
        assert!(!manually_configured(|_| false));
        for name in OVERRIDES {
            assert!(manually_configured(|candidate| candidate == *name));
        }
        assert!(may_retry(Duration::ZERO, false, false));
        assert!(!may_retry(STARTUP, false, false));
        assert!(!may_retry(Duration::ZERO, true, false));
        assert!(!may_retry(Duration::ZERO, false, true));
    }

    #[test]
    fn only_repeated_buffer_failures_trigger_a_retry() {
        let failure = "Failed to create GBM buffer of size 800x600: no valid format found".to_owned();
        assert!(!repeated_buffer_failure(&[failure.clone(), "unrelated warning".into()]));
        assert!(repeated_buffer_failure(&[failure, "Failed to import DMABuf with file descriptor 9".into()]));
    }
}
