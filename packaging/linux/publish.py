"""Publish the same verified .deb pair under each supported distribution's release tag."""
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
if len(expected) != 2 or {path.name for path in assets[:-1]} != set(expected):
    raise ValueError("Expected both packages and their checksums")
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
    tag = f"v0.2.28-poly.14-rc.1-17-{distro}"
    download_base = f"https://github.com/{repo}/releases/download/v0.2.28-poly.14-rc.1-17-ubuntu"
    links = "\n".join(f"- [{asset.name}]({download_base}/{asset.name})" for asset in assets)
    notes = f"""Run **Polystrata-gamma 0.2.28+poly.14~rc.1-17** on **{title} (amd64)**. This fork of PolyStrata brings the model manager and chat back to the Linux desktop.

This release integrates **PolyStrata poly.14-rc.1** with Gamma’s desktop interface.

- Choose **ThinkingCap Qwen4-35B-A3B** in Models, with IQ4_XS, Q4_K_M, Q6_K, Q8_0 and BF16 GGUF versions and its embedded MTP head. All three shards are pinned to a published revision and verified by size and SHA-256.
- Browse Qwen4 GSQ-RCO builds in the graphical model picker.
- Gamma’s automatic updates, background release checks and release notices have been removed. Install Gamma releases with your system package manager.
- When the main HIP GPU is bound to **Slate-XTX 7900**, discretionary RAM and VRAM reservations are handled by the driver. Engine workspace requirements still apply.
- Fix empty chat answers when the end of thinking meets a code fence, and prevent a saved launch from overwriting a different model’s settings.

Compatible engines support in-memory LoRA. Drafting choices depend on the model, file format and hardware. The bundled PolyStrata engine covers gfx1100, gfx1101, gfx1102 and gfx1151. Gamma’s additional Qwen4 DFlash2 and Loop engine builds target gfx1100.

The same packages support Ubuntu, Mint and Debian. Download the shared assets hosted on the Ubuntu release.

{links}

Download both `.deb` files and `SHA256SUMS`. Open a terminal in the download folder and run

```bash
sha256sum -c SHA256SUMS && sudo apt install ./polystrata-gamma_0.2.28+poly.14.rc.1-17_amd64.deb ./polystrata-gamma-qwen4-mtp_0.2.28+poly.14.rc.1-17_all.deb
```

The **polystrata-gamma** desktop installer supports all model families exposed by the app. Open **PolyStrata** from Applications and choose your model under **Models**. The companion package contains the Unsloth Qwen4 MTP layer. The current desktop package requires this companion during installation, including for people choosing other models. Your base model and personal LoRA adapters are installed separately.

Verified locally on Ubuntu with both packages installed, the desktop host self-test, the installed ThinkingCap catalog and download plans, native-control regressions, and package checksums. ThinkingCap inference was not benchmarked and its weights are not bundled. The same Debian packages are supplied for the listed distributions. This build has not been retested in Mint or Debian containers. The full repository check reports documentation link and release-manifest failures; several other steps could not run because the default environment lacks npm, Ninja and pytest. The packaged desktop self-test, TypeScript check, frontend build and targeted regressions were run separately.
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
               "--title", f"Polystrata-gamma 0.2.28+poly.14~rc.1-17 for {title}", "--notes-file", file.name)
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
       "--title", f"Polystrata-gamma 0.2.28+poly.14~rc.1-17 for {title}")
    print(f"https://github.com/{repo}/releases/tag/{tag}", flush=True)
