# Desktop rendering on Linux

Gamma lets the system WebKitGTK renderer negotiate EGL, GBM and DMA-BUF support. It does not classify graphics cards by kernel driver name. Mesa-supported hardware, including the Slate-XTX 7900 driver, can use the accelerated path when the display stack supports it. Gamma does not force a Mesa library or GPU, so the system’s normal graphics selection still applies.

During the first ten seconds, a crashed window or repeated buffer allocation/import failures can trigger one retry with `WEBKIT_DMABUF_RENDERER_FORCE_SHM=1`. This changes buffer transport while keeping WebKit’s renderer enabled. If that retry fails, Gamma keeps the host running and opens its browser interface. A normal window close does not retry. Recovery does not unload or reload the model.

Explicit environment settings take precedence, including `WEBKIT_DISABLE_DMABUF_RENDERER`, `WEBKIT_DMABUF_RENDERER_FORCE_SHM`, `WEBKIT_DISABLE_COMPOSITING_MODE`, `LIBGL_ALWAYS_SOFTWARE` and `__NV_DISABLE_EXPLICIT_SYNC`. Even a value of `0` counts as an explicit choice. Gamma does not persist automatic fallback settings between launches.

The desktop startup log records automatic negotiation, explicit settings or a shared-memory retry. **Save logs** in diagnostics includes the rendering environment. Setting an explicit software-rendering override may still reduce performance.

This removes Gamma’s blanket fallback for unknown drivers. It cannot guarantee accelerated rendering when WebKit, Mesa, the display server or the kernel driver cannot provide it. Frame-rate gains depend on the system and workload.

WebKit documents its [hardware acceleration policy](https://webkitgtk.org/reference/webkit2gtk/stable/property.Settings.hardware-acceleration-policy.html). Its [buffer transport implementation](https://sources.debian.org/src/webkit2gtk/2.52.6-1/Source/WebKit/UIProcess/gtk/AcceleratedBackingStore.cpp/) checks EGL/GBM capabilities and provides the shared-memory transport setting.
