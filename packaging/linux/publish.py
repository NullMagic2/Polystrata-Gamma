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

- **Lighter Auto chats.** Local models with tool support start ordinary chats with a small set of tools. They can open a web page, check the current time, run installed Python, compilers and profilers, and request additional tools when needed. The browser uses a separate profile.
- **Cleaner conversation history.** Gamma keeps approval and clock notices out of user messages, filters unrelated memories and carries complete visible messages into a new agent session. Earlier thinking stays in the saved chat.
- **Model settings.** Use model-specific sampling defaults or keep your saved overrides. Reasoning choices follow the supported Qwen4 and NemoChonk effort levels.
- **Local models.** Gamma discovers compatible GGUFs in Unsloth Studio and the Hugging Face cache and reuses the existing files.
- **Experimental NemoChonk on AMD gfx1100.** Maya-L supports hybrid CPU and GPU inference for compatible Q4_K_M and Q6_K downloads. Select **Drafting → MTP** to fetch the separate 1.88 GB head. The Maya-L catalog model also supports optional vision. [Model details](https://github.com/NullMagic2/Polystrata-Gamma/blob/{tag}/packaging/linux/nemochonk/README.md)
- **Live corrections.** Press **Ctrl+Enter** to clarify a request while a supported local Qwen4 or NemoChonk text reply is streaming.
- **Installer fixes.** Required interface files remain readable after installation, including when the package was built with restrictive permissions.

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
