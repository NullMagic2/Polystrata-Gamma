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

- **Desktop Window Recovery & Reconnect (`polystrata-desktop`)**:
  - Bundles the updated desktop supervisor (`desktop.zst`) so Wayland/display disconnects automatically reopen the desktop window instead of leaving a headless background session that refuses to open on relaunch.
- **Robot-Friendly, Zero-CAPTCHA Web Search**:
  - Default free search follows the polite parent PolyStrata DuckDuckGo → Bing strategy first and automatically falls back to official open JSON APIs (**Wikipedia MediaWiki API** + **OpenLibrary API**) when rate-limited, while steering the agent away from opening `google.com`/`bing.com` pages directly.
  - Adds **Tavily**, **Brave Search**, and **Local SearXNG** (no key required) in **Settings → Tools → Web search**, and wires `browser_search` to always use the configured search provider.
- **Configurable Active Text-Only RAM-RAG Context Cap (`context_recall`)**:
  - Configurable **Active context cap (RAM-RAG)** directly in **Settings → Context and memory → Chat context** (`Automatic (24K)`, `12K`–`128K` presets, custom token limit `8,192`–`131,072`, or `Off`), plus an **Advanced** toggle for RAM-RAG archiving.
  - Keeps local-model prompts fast by archiving older turns, bulky tool dumps (>18 KB), and older screenshots (as text-only pointers) into an in-RAM SQLite FTS5 + 256-dim Int8 vector store in **< 25 ms with 0 LLM calls**, preserving 99%+ KV cache reuse between rollovers.
  - Registers `context_recall` stably from Turn 1 (zero mid-turn KV-prefix invalidation) and preserves the current user question verbatim across multi-rollover tool-heavy turns.
- **Persistent Automation Browser & Native Chrome Sign-In**:
  - One-click **Open Automation Browser** button in the chat toolbar with editable URL bar, Back/Forward/Refresh, tab strip with **`+` New tab**, and persistent `<dataDir>/automation-browser-profile` so cookies and logins survive closing the browser, switching chats, and restarting the app.
  - **Sign in** button opens a real, unmodified Chrome / Edge / Chromium window (zero `--headless` / `--remote-debugging-port` flags) on the shared profile so Google Sign-In, passkeys, 2FA, and strict SSO work natively, automatically reconnecting the sidebar browser when closed.
  - Fixes Chromium exit code `21` (`RESULT_CODE_PROFILE_IN_USE`) via stale `SingletonLock` cleanup, orphan headless process reaping, serialized lifecycle locking, and automatic temporary-profile fallback.
- **Model & Settings Persistence, NemoChonk Speed Stability & UI Polish**:
  - Remembers the last-used model across restarts (no longer resets to Qwen 3.8 Flash Next) and automatically persists UI toggles and per-model settings.
  - **NemoChonk 95B (`maya-nemochonk`)**: leaves physical CPU core headroom (`6T` in Work mode / `7T` in Performance mode on 8-core CPUs) to prevent MoE spin-wait stalls under background load (`57–75 tok/s`).
  - Generation settings now auto-save without a manual Save button, redundant "Downloaded models" list removed from Settings → Storage, run-config validator updated for custom/GGUF keys, and Settings grid alignment fixed.
- **Includes all Revision 83–85 upgrades**:
  - Interactive, 40 FPS zero-rerender Live Sidebar Visual Browser with multi-window / popup (`window.open` / `target="_blank"`) tab strip and Back/Refresh controls.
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
