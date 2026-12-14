"""Desktop smoke test. Run with /usr/bin/python3 scripts/test-webkit-paste.py.
Requires WebKit2 4.1 GI, xvfb-run and xdotool. Only the virtual display's
clipboard is touched. Synthetic ClipboardEvents miss WebKitGTK's empty paste.
"""
import os
from pathlib import Path
import subprocess
import sys

if __name__ != "__main__":
    raise SystemExit("Run as a standalone test")
if len(sys.argv) == 1:
    env = dict(os.environ, GDK_BACKEND="x11", WEBKIT_DISABLE_DMABUF_RENDERER="1")
    env.pop("WAYLAND_DISPLAY", None)
    # Always start our own display before importing GTK.
    subprocess.run(["xvfb-run", "-a", sys.executable, __file__, "--isolated"],
                   env=env, check=True)
    sys.exit(0)
if sys.argv[1:] != ["--isolated"] or not os.environ.get("XAUTHORITY"):
    raise SystemExit("Expected an isolated Xvfb display")

import gi
gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
gi.require_version("WebKit2", "4.1")
from gi.repository import Gdk, GdkPixbuf, GLib, Gtk, WebKit2

bundle = subprocess.check_output(["node", "-e", r"""
const fs = require("node:fs");
require("esbuild").build({
  stdin: { resolveDir: process.cwd(), loader: "tsx", contents: `
    import { createRoot } from "react-dom/client";
    import { Composer } from "./src/screens/Chat";
    import { pendingChatPhotos, photoData } from "./src/lib/chat-photos";
    const noop = () => {};
    createRoot(document.getElementById("root")).render(
      <Composer session={null} composerRef={{current:null}} textareaRef={{current:null}}
        onPreview={noop} onSubmit={noop} onKey={noop} loaded streaming />
    );
    const check = setInterval(async () => {
      const editor = document.querySelector("textarea");
      if (!editor) return;
      if (!document.title) { editor.focus(); document.title = "text"; }
      if (document.title === "text" && editor.value === "keep this") document.title = "picture";
      const photos = pendingChatPhotos(null);
      if (!photos.length) return;
      clearInterval(check);
      const { url } = await photoData(photos[0]);
      const image = new Image();
      image.src = url;
      await image.decode();
      document.title = photos.length === 1 && image.width === 200 && image.height === 100 &&
        editor.value === "keep this" ? "pass" : "fail";
    }, 100);
  ` },
  jsx: "automatic", bundle: true, outfile: "test.js", write: false, loader: { ".css": "empty" },
  plugins: [{ name: "composer", setup(b) {
    b.onLoad({ filter: /pdf.worker/ }, () => ({ contents: "export default null" }));
    b.onLoad({ filter: /screens\/Chat.tsx$/ }, ({path}) => ({
      contents: fs.readFileSync(path, "utf8") + "\nexport {Composer}", loader: "tsx"
    }));
  }}],
}).then(result => process.stdout.write(result.outputFiles[0].text));
"""], cwd=Path(__file__).resolve().parents[1], text=True)

window = Gtk.Window()
view = WebKit2.WebView.new_with_context(WebKit2.WebContext.new_ephemeral())
window.add(view)
window.show_all()
window.present()
view.grab_focus()
clipboard = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
picture = GdkPixbuf.Pixbuf.new(GdkPixbuf.Colorspace.RGB, False, 8, 200, 100)
picture.fill(0x4455BBFF)


def step(browser, _spec):
    state = browser.get_title()
    if state in ("pass", "fail"):
        Gtk.main_quit()
        return
    if state == "text":
        clipboard.set_text("keep this", -1)
    elif state == "picture":
        clipboard.set_image(picture)
    else:
        return
    subprocess.run(["xdotool", "key", "ctrl+v"], check=True)


view.connect("notify::title", step)
view.load_html('<div id="root"></div><script>' + bundle.replace("</script>", r"<\/script>") + "</script>",
               "http://localhost/")
GLib.timeout_add_seconds(15, Gtk.main_quit)
Gtk.main()
if view.get_title() != "pass":
    raise SystemExit(f"WebKit paste failed at {view.get_title()!r}")
print("PASS: Ctrl+V preserves text and attaches one decodable screenshot during streaming")
