"""Publish the same verified desktop package under each supported distribution's release tag."""
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile

packages = Path(sys.argv[1])
sums = packages / "SHA256SUMS"
assets = [*sorted(packages.glob("*.deb")), sums]
expected = {name: "sha256:" + digest for digest, name in (line.split() for line in sums.read_text().splitlines())}
if len(expected) != 1 or {path.name for path in assets[:-1]} != set(expected):
    raise ValueError("Expected the desktop package and its checksums")
for asset in assets[:-1]:
    with asset.open("rb") as stream:
        actual = "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected[asset.name]:
        raise ValueError(f"Local package checksum mismatch: {asset.name}")
with sums.open("rb") as stream:
    expected[sums.name] = "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()
if assets[0].name != "polystrata-gamma_0.2.28+poly.14-35_amd64.deb":
    raise ValueError("Expected the revision 35 package")
os.environ["GH_REPO"] = os.environ["GITHUB_REPOSITORY"]
for distro, title in (("debian", "Debian 13"), ("mint", "Linux Mint 22.3"), ("ubuntu", "Ubuntu 24.04 and 26.04 LTS")):
    tag = f"v0.2.28-poly.14-35-{distro}"
    release_title = f"Polystrata-γ · Revision 35 for {title}"
    notes = f"""Run local language models and chat on **{title} (amd64)** with Polystrata-γ. This release includes the Studio desktop interface and the PolyStrata poly.14 engine.

## What’s new in revision 35

- Choose **Offload context to RAM** in Models or Expert settings to keep a smaller portion of the conversation on the GPU. Your selected conversation length stays intact, up to the model’s maximum.
- **Offload Engram to SSD** lets you choose the amount in 1 GiB steps or stream the entire table on compatible Qwen4 and Qwen3.8 Flash Next builds. The selector shows how much stays in RAM.
- When Slate drives the primary GPU, the Poly engine allows a 4 GiB margin when sizing its GPU expert cache for the first prompt and other GPU work. System RAM remains driver-managed.
- If the model server fails to answer the startup check, the desktop explains the problem in your language and keeps the diagnostic code under Details.

This build passed automated tests and checks against local GGUF files. Live GPU generation has yet to be verified on revision 35.

## Install or upgrade

Download the `.deb` and `SHA256SUMS` from **Assets** below. Open a terminal in the download folder and run

```bash
sha256sum -c SHA256SUMS && sudo apt install ./{assets[0].name}
```

Quit any running copy and reopen **Polystrata-γ** from Applications. Open **Manage models** to add a model or **Models** to load one you already have. The AMD runtime and optional drafting and Loop resources are fetched separately when needed. Your existing Strata model library can be reused.

The same amd64 package is provided on the Ubuntu, Linux Mint and Debian release pages. The bundled PolyStrata engine targets gfx1100, gfx1101, gfx1102 and gfx1151. Gamma’s extra Qwen4 DFlash2 and Loop builds target gfx1100.
"""
    def gh(*args):
        return subprocess.check_output(["gh", *args], text=True)

    def release():
        api_url = gh("release", "view", tag, "--json", "apiUrl", "--jq", ".apiUrl").strip()
        data = json.loads(gh("api", api_url))
        return {"assets": data["assets"], "isDraft": data["draft"]}

    existing = subprocess.run(["gh", "release", "view", tag], capture_output=True)
    if existing.returncode:
        with tempfile.NamedTemporaryFile("w") as file:
            file.write(notes)
            file.flush()
            gh("release", "create", tag, "--draft", "--target", os.environ["GITHUB_SHA"],
               "--title", release_title, "--notes-file", file.name)
    info = release()
    remote = {a["name"]: a["digest"] for a in info["assets"]}
    if any(remote.get(name) != value for name, value in expected.items()) or sums.name not in remote:
        if not info["isDraft"]:
            raise ValueError(f"Published package hashes do not match for {tag}")
        gh("release", "upload", tag, *assets, "--clobber")
        info = release()
        remote = {a["name"]: a["digest"] for a in info["assets"]}
    if any(remote.get(name) != value for name, value in expected.items()) or sums.name not in remote:
        raise ValueError(f"Uploaded files do not match the tested packages for {tag}")
    with tempfile.NamedTemporaryFile("w") as file:
        file.write(notes)
        file.flush()
        gh("release", "edit", tag, "--notes-file", file.name)
    gh("release", "edit", tag, "--draft=false", "--prerelease=false",
       "--latest=" + str(distro == "ubuntu").lower(),
       "--title", release_title)
    print(f"https://github.com/{os.environ['GH_REPO']}/releases/tag/{tag}", flush=True)
