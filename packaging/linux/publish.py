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

- **Flash Next memory use.** On supported AMD engines, Auto now reads Engram rows from SSD on demand and keeps a small, bounded cache in RAM. This avoids loading a large portion of the table into RAM alongside the expert weights. Manual SSD and context settings remain available.
- **RAM reserves.** Flash Next accounts for free RAM when loading experts and caching conversations, including on Slate. Temporary launch limits stay out of saved model settings.
- **LoRA on AMD.** The gfx1100 build supports routed expert weights. Gamma selects the compatible **Abliteration adapter** for Qwen3.8 Flash Next when available. Choose **Off** in the LoRA menu to disable it.
- **Model management.** Gamma handles model IDs up to 255 characters and improves detection of split GGUF downloads and models from Unsloth Studio.
- **NemoChonk tools.** Auto mode can call tools with compatible NemoChonk GGUFs, including those with text-only chat templates.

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
