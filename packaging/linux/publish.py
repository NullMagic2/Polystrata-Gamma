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
repo = os.environ["GITHUB_REPOSITORY"]
for distro, title in (("mint", "Linux Mint 22.3"), ("debian", "Debian 13"), ("ubuntu", "Ubuntu 24.04 and 26.04 LTS")):
    tag = f"v0.2.28-poly.12-15-{distro}"
    notes = f"""Run PolyStrata Gamma on **{title} (amd64)**. The desktop includes the model manager, chat, and Gemini Neon GGUF LoRA support. The Qwen4 GPU extensions target AMD gfx1100 cards.

Under **Models → Generation settings**, use the plus and minus buttons or the arrow keys to adjust temperature and all four DRY controls in steps of 0.1. The app shows the whole-token value it uses for fractional token counts. Save once to apply your choices to all local models.

Cancelling a load keeps the model manager busy until the previous engine finishes shutting down. On Linux, the runtime checks for remaining processes and AMD compute resources before reusing the profile.

Download both `.deb` files and `SHA256SUMS` from this page. Open a terminal in the download folder and run

```bash
sha256sum -c SHA256SUMS && sudo apt install ./polystrata_0.2.28+poly.12-15_amd64.deb ./polystrata-qwen4-mtp_0.2.28+poly.12-15_all.deb
```

Open **PolyStrata** from Applications and choose your model under **Models**. The companion package contains the Unsloth Qwen4 MTP layer. Your base model and personal LoRA adapters are installed separately.

The release checks cover apt installation, the desktop host self-test, engine startup and the MTP data checksums. GPU inference requires compatible hardware.
"""
    def gh(*args):
        return subprocess.check_output(["gh", *args], text=True)

    def release():
        return json.loads(gh("release", "view", tag, "--json", "assets,isDraft,targetCommitish"))

    existing = subprocess.run(["gh", "release", "view", tag], capture_output=True)
    if existing.returncode:
        with tempfile.NamedTemporaryFile("w") as file:
            file.write(notes)
            file.flush()
            gh("release", "create", tag, "--draft", "--target", os.environ["GITHUB_SHA"],
               "--title", f"PolyStrata Gamma 0.2.28+poly.12-15 for {title}", "--notes-file", file.name)
    info = release()
    if info["isDraft"]:
        gh("release", "upload", tag, *assets, "--clobber")
        info = release()
    remote = {a["name"]: a["digest"] for a in info["assets"]}
    if any(remote.get(name) != value for name, value in expected.items()) or sums.name not in remote:
        raise ValueError(f"Uploaded files do not match the tested packages for {tag}")
    if info["isDraft"]:
        gh("release", "edit", tag, "--draft=false", "--latest=" + str(distro == "ubuntu").lower())
    print(f"https://github.com/{repo}/releases/tag/{tag}", flush=True)
