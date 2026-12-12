"""Publish the same verified desktop package under each supported distribution's release tag."""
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
import hashlib
for asset in assets[:-1]:
    with asset.open("rb") as stream:
        actual = "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected[asset.name]:
        raise ValueError(f"Local package checksum mismatch: {asset.name}")
with sums.open("rb") as stream:
    expected[sums.name] = "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()
repo = os.environ["GITHUB_REPOSITORY"]
for distro, title in (("ubuntu", "Ubuntu 24.04 and 26.04 LTS"), ("mint", "Linux Mint 22.3"), ("debian", "Debian 13")):
    tag = f"v0.2.28-poly.14-rc.1-20-{distro}"
    download_base = f"https://github.com/{repo}/releases/download/v0.2.28-poly.14-rc.1-20-ubuntu"
    links = "\n".join(f"- [{asset.name}]({download_base}/{asset.name})" for asset in assets)
    notes = f"""Run **Polystrata-gamma 0.2.28+poly.14~rc.1-20** on **{title} (amd64)**. This fork of PolyStrata brings the model manager and chat back to the Linux desktop.

This release integrates **PolyStrata poly.14-rc.1** with Gamma’s desktop interface.

- Let WebKit and Mesa negotiate desktop rendering from EGL/GBM capabilities, including custom kernel drivers such as Slate-XTX 7900. Gamma now clears the old rendering overrides for its window. If startup fails, it retries once with CPU rendering, smooth scrolling and simpler visual effects.
- Choose **ThinkingCap Qwen4-35B-A3B** in Models, with IQ4_XS, Q4_K_M, Q6_K, Q8_0 and BF16 GGUF versions and its embedded MTP head. All three shards are pinned to a published revision and verified by size and SHA-256.
- Browse Qwen4 GSQ-RCO builds in the graphical model picker.
- Gamma’s automatic updates, background release checks and release notices have been removed. Install Gamma releases with your system package manager.
- When the main HIP GPU is bound to **Slate-XTX 7900**, discretionary RAM and VRAM reservations are handled by the driver. Engine workspace requirements still apply.
- Fix empty chat answers when the end of thinking meets a code fence, and prevent a saved launch from overwriting a different model’s settings.

Compatible engines support in-memory LoRA. Drafting choices depend on the model, file format and hardware. The bundled PolyStrata engine covers gfx1100, gfx1101, gfx1102 and gfx1151. Gamma’s additional Qwen4 DFlash2 and Loop engine builds target gfx1100.

The same packages support Ubuntu, Mint and Debian. Download the shared assets hosted on the Ubuntu release.

{links}

Download the desktop `.deb` file and `SHA256SUMS`. Open a terminal in the download folder and run

```bash
sha256sum -c SHA256SUMS && sudo apt install ./polystrata-gamma_0.2.28+poly.14.rc.1-20_amd64.deb
```

The **polystrata-gamma** installer contains PolyStrata, the GUI and their required software runtimes. It bundles no model weights or adapters. Python has one shared runtime. The hardware-specific AMD runtime is fetched separately on first use and cached. The installer replaces the older `polystrata` package and removes its mandatory `polystrata-qwen4-mtp` companion.

Choosing DFlash2, Loop or explicit Qwen4 MTP prepares only the corresponding checksum-pinned resources in `$XDG_DATA_HOME/polystrata/model-resources`. Preparation is cached and cancellation stops the converter before another load proceeds. The first download may include the original checkpoint used to generate the smaller runtime file.

All 56 Rust desktop tests passed. In a 3840 × 2160 virtual display test, Gamma recovered from a simulated WebKit process crash with one software window, smooth scrolling enabled and the original host still running. The desktop patch and package checksums were verified. Accelerated window rendering and frame-rate improvements have not been verified on the custom Slate driver. No model inference benchmark was run. The same Debian package is supplied for the listed distributions; Mint and Debian container tests were not rerun. The full repository check reports existing documentation link and release-manifest failures; ten other steps could not run because the default environment lacks npm, Ninja or pytest. The frontend and inference binaries are unchanged from Gamma -19.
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
               "--title", f"Polystrata-gamma 0.2.28+poly.14~rc.1-20 for {title}", "--notes-file", file.name)
    info = release()
    if distro == "ubuntu":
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
       "--title", f"Polystrata-gamma 0.2.28+poly.14~rc.1-20 for {title}")
    print(f"https://github.com/{repo}/releases/tag/{tag}", flush=True)
