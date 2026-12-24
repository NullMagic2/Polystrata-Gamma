# Desktop rendering on Linux

Gamma asks WebKitGTK to choose how to draw the window each time you open the app. WebKit checks which graphics features are available on your display. This works with custom kernel driver names such as Slate-XTX 7900.

If the window or web process crashes during the first ten seconds, or WebKit repeatedly fails to create or import display buffers, Gamma retries once using the CPU. The second window keeps smooth scrolling enabled and removes backdrop blur and decorative scanning animations. Your saved appearance preferences stay intact. Scrolling speed depends on your CPU, display resolution and page content.

If the desktop disconnects while Gamma is running, Gamma reopens its window with the same host, model and session. If the display is still unavailable after the retry, launch Gamma again when your desktop is ready. Closing a normal desktop window still ends the session.

To open a browser tab explicitly, run `polystrata gui --browser` or set `STRATA_UI=browser`. To stop a session left running in the background, run `polystrata gui --quit`.

Gamma clears the five previous WebKit, Mesa and NVIDIA rendering overrides for its own window at launch. This keeps old workarounds from blocking automatic selection or recovery. Gamma leaves the system environment, host and inference engine alone.

The startup log records when the window retries and which WebKit acceleration policy it used. You can collect it with **Save logs** in diagnostics.

See [WebKit’s hardware acceleration policy](https://webkitgtk.org/reference/webkit2gtk/stable/property.Settings.hardware-acceleration-policy.html) and [Mesa’s software rendering setting](https://docs.mesa3d.org/envvars.html#envvar-LIBGL_ALWAYS_SOFTWARE).
