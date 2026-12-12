//! Linux window rendering is automatic on every fresh start. Only the replacement
//! window gets software rendering. The host and inference engine keep their environment.
use std::process::Command;
use std::time::Duration;

pub const STARTUP: Duration = Duration::from_secs(10);
pub const FORCE_SHM: &str = "WEBKIT_DMABUF_RENDERER_FORCE_SHM";

pub fn configure_window(cmd: &mut Command, software: bool) {
    // An inherited desktop workaround must neither disable negotiation nor veto recovery.
    for name in [
        "WEBKIT_DISABLE_DMABUF_RENDERER", FORCE_SHM, "WEBKIT_DISABLE_COMPOSITING_MODE",
        "LIBGL_ALWAYS_SOFTWARE", "__NV_DISABLE_EXPLICIT_SYNC",
    ] {
        cmd.env_remove(name);
    }
    if software {
        // Set both before GTK starts. Shared transport alone still permits GPU rendering.
        cmd.env("LIBGL_ALWAYS_SOFTWARE", "true").env(FORCE_SHM, "1");
    }
}

pub fn use_software(view: &webkit2gtk::WebView) {
    use webkit2gtk::{HardwareAccelerationPolicy, SettingsExt, UserContentInjectedFrames,
        UserContentManagerExt, UserStyleLevel, UserStyleSheet, WebViewExt};
    if let Some(settings) = view.settings() {
        settings.set_hardware_acceleration_policy(HardwareAccelerationPolicy::Never);
        settings.set_enable_smooth_scrolling(true);
        eprintln!("Software window: WebKit acceleration {:?}, smooth scrolling {}",
            settings.hardware_acceleration_policy(), settings.enables_smooth_scrolling());
    }
    if let Some(manager) = view.user_content_manager() {
        manager.add_style_sheet(&UserStyleSheet::new(
            include_str!("software-window.css"), UserContentInjectedFrames::TopFrame,
            UserStyleLevel::User, &[], &[],
        ));
    }
}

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
    fn stale_overrides_cannot_disable_automatic_selection_or_recovery() {
        for software in [false, true] {
            let mut cmd = Command::new("window");
            cmd.env("WEBKIT_DISABLE_DMABUF_RENDERER", "1").env(FORCE_SHM, "0")
                .env("LIBGL_ALWAYS_SOFTWARE", "0").env("STRATA_WINDOW_PORT", "47831");
            configure_window(&mut cmd, software);
            let values: std::collections::HashMap<_, _> = cmd.get_envs()
                .map(|(k, v)| (k.to_str().unwrap(), v.and_then(|v| v.to_str()))).collect();
            assert_eq!(values["WEBKIT_DISABLE_DMABUF_RENDERER"], None);
            assert_eq!(values["LIBGL_ALWAYS_SOFTWARE"], software.then_some("true"));
            assert_eq!(values[FORCE_SHM], software.then_some("1"));
            assert_eq!(values["STRATA_WINDOW_PORT"], Some("47831"));
        }
    }

    #[test]
    fn only_repeated_buffer_failures_trigger_a_retry() {
        let failure = "Failed to create GBM buffer of size 800x600: no valid format found".to_owned();
        assert!(!repeated_buffer_failure(&[failure.clone(), "unrelated warning".into()]));
        assert!(repeated_buffer_failure(&[failure, "Failed to import DMABuf with file descriptor 9".into()]));
    }
}
