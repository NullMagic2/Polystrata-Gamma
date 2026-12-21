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

- **NemoChonk Nano 95B (`maya-nemochonk` 1.2.35-gamma)**:
  - Restored parallel `MADV_HUGEPAGE` RAM loading for off-VRAM experts on systems with sufficient RAM (opt-in `MAYA_NC_CPU_MMAP=1` for low-RAM mmap), eliminating Turn-1 4 KiB page-fault stalls (measured on RX 7900 XTX + Ryzen 7 8700G, `UD-Q4_K_XL` at 204.8K context: 471-token prompt prefill improved from `15.0 s / 31.9 tok/s` to `0.91–1.01 s / 465–518 tok/s`).
  - Added two-shot cold-session hot-expert VRAM rebalancing (when no `.nc_eprof` exists yet) plus periodic `.nc_eprof` saving, lifting even a cold first session from `24.4%` to `82.0%` VRAM expert hits and `59.1–73.3 tok/s` decode (up from `27.9–34.8 tok/s`).
  - Automatically passes `--kv q8` to `maya-nemochonk` above 32K context, halving KV VRAM (`2.20 → 1.17 GiB` at 204.8K) to keep ~350 additional hot experts resident in VRAM.
- **Muse Glimmer 1.5 30B (`strata-poly` DFlash2 + RDNA3 `Q4_K` verify)**:
  - Fixed three DFlash2 bugs on `hidden_size=6656`: lifted `conv_rms_quant_kernel`'s 3072-channel cap to 8192, fixed `MuseGlimmer` DFlash2 KV-cache population/multi-turn lifecycle callbacks (`record_df2_tap`, `on_read_done`, `on_eval_done`, `on_keep`, `begin_step`), and forwarded `logit_scale` + `final_logit_softcapping` into the candidate selector.
  - Switched Muse Glimmer DFlash2 selector codebooks to BF16 (`2.2×` higher acceptance), auto-enabled the `Q4_0` draft head on 24 GiB GPUs, lowered the dense-GPU verify slope floor in `Guesses`, and optimized RDNA3 `Q4_K`/`Q5_K` multi-column verification (`rdna_mmvq.cu`) with LDS activation staging and `Q81.ds` sum reuse (measured on RX 7900 XTX, `UD-Q4_K_XL`: `46.6–50.4 tok/s` with `68–73%` draft acceptance across prose and multi-turn code, up from `28–36 tok/s`).
- **Agent context & stability**: includes all Revision 82 upgrades (bundled `strata-vision-muse`, Muse Glimmer thinking/vision support, improved context-window budgeting, automatic conversation parking, and IPv4/SSL retry for model resource downloads).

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
