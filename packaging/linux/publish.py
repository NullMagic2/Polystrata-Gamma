"""Publish a single stable release once all three distribution packages pass."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from distro_packages import TARGETS, VERSION, checksums, digest, filename

packages = Path(sys.argv[1])
sums = packages / "SHA256SUMS"
if sums.read_text() != checksums(packages):
    raise ValueError("Package checksums do not match the tested installers")
assets = [packages / filename(target) for target in TARGETS] + [sums]
expected = {asset.name: "sha256:" + digest(asset) for asset in assets}
os.environ["GH_REPO"] = os.environ["GITHUB_REPOSITORY"]
commit = os.environ["GITHUB_SHA"]
tag = "v" + VERSION.replace("+", "-")
revision = VERSION.rsplit("-", 1)[1]
title = f"Polystrata-γ · Revision {revision} for Ubuntu, Linux Mint and Debian"
rows = "\n".join(f"| {name} | `{filename(target)}` |" for target, name in TARGETS.items())
notes = f"""Choose **one** installer for your amd64 desktop.

| Distribution | File under Assets |
| --- | --- |
{rows}

## What’s new in revision {revision}

- **Faster Live Sidebar Visual Browser & Multi-Window / Popup Support**:
  - Added browser-level CDP target tracking (`Target.setDiscoverTargets`) so clicking `window.open(...)` or `target="_blank"` controls (such as file manager popups) automatically attaches and switches to the new window while keeping the parent window (`window.opener`) alive, with a compact tab strip for switching/closing tabs and a Back navigation button.
  - Eliminated per-input `Page.captureScreenshot` compositor stalls in `interact()`, moved live screencast updates to a dedicated `browser-frame` SSE channel (~42 FPS cap with trailing-edge flush) that updates the viewport `<img>` directly without re-rendering the chat tree, and added Chromium non-throttling flags with viewport-matched JPEG streaming.
- **Includes all Revision 83–84 upgrades**:
  - Direct pointer, keyboard, paste, wheel scroll, and password-safe form interaction inside the Live Sidebar Visual Browser.
  - **NemoChonk Nano 95B (`maya-nemochonk` 1.2.35-gamma)**: parallel `MADV_HUGEPAGE` RAM loading, two-shot cold-session hot-expert VRAM rebalancing + periodic `.nc_eprof` saving (`59.1–73.3 tok/s` decode and `465–518 tok/s` prefill on RX 7900 XTX + Ryzen 7 8700G, `UD-Q4_K_XL` at 204.8K context), and automatic `--kv q8` above 32K context.
  - **Muse Glimmer 1.5 30B (`strata-poly` DFlash2 + RDNA3 `Q4_K` verify)**: `hidden_size=6656` DFlash2 fixes, BF16 selector codebooks, auto `Q4_0` draft head, dense-GPU verify slope tuning, and RDNA3 LDS-staged `Q4_K`/`Q5_K` verification (`46.6–50.4 tok/s` with `68–73%` draft acceptance on RX 7900 XTX).
  - **Agent context & stability**: bundled `strata-vision-muse`, Muse Glimmer thinking/vision support, improved context-window budgeting, automatic conversation parking, and IPv4/SSL retry for model resource downloads.

Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

## Install or upgrade

Download the matching `.deb` and `SHA256SUMS` into an empty folder. Open a terminal there and run

```bash
sha256sum --check --ignore-missing SHA256SUMS && sudo apt install ./polystrata-gamma_*.deb
```

Quit and reopen **Polystrata-γ**. Model files, the AMD runtime and optional drafting resources are downloaded separately as needed.

## Compatibility

Browser tools require an installed Chrome, Edge or Chromium. You can set `STRATA_BROWSER_PATH` to a specific executable. Development tools use programs installed on your system. The bundled PolyStrata engine targets gfx1100, gfx1101, gfx1102 and gfx1151. Gamma’s extra Qwen4 DFlash2 and Loop builds target gfx1100.
"""


def gh(*args):
    return subprocess.check_output(["gh", *args], text=True)


def verify_release():
    url = gh("release", "view", tag, "--json", "apiUrl", "--jq", ".apiUrl").strip()
    data = json.loads(gh("api", url))
    if data["target_commitish"] != commit:
        raise ValueError("Existing release targets a different source revision")
    remote = {asset["name"]: asset["digest"] for asset in data["assets"]}
    return data["draft"], remote


exists = subprocess.run(["gh", "release", "view", tag], stdout=subprocess.DEVNULL)
with tempfile.NamedTemporaryFile("w") as file:
    file.write(notes)
    file.flush()
    if exists.returncode:
        gh("release", "create", tag, "--draft", "--target", commit, "--title", title, "--notes-file", file.name)
    draft, remote = verify_release()
    if remote != expected:
        if not draft or remote.keys() - expected.keys():
            raise ValueError("Unexpected release assets. Refusing to overwrite.")
        gh("release", "upload", tag, *assets, "--clobber")
        draft, remote = verify_release()
        if remote != expected:
            raise ValueError("Uploaded files do not match the tested packages")
    if draft:
        gh("release", "edit", tag, "--draft=false", "--prerelease=false", "--latest",
           "--notes-file", file.name, "--title", title)
print(gh("release", "view", tag, "--json", "url", "--jq", ".url"))
