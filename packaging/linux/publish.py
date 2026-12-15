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
if assets[0].name != "polystrata-gamma_0.2.28+poly.14-46_amd64.deb":
    raise ValueError("Expected the revision 46 package")
os.environ["GH_REPO"] = os.environ["GITHUB_REPOSITORY"]
for distro, title in (("debian", "Debian 13"), ("mint", "Linux Mint 22.3"), ("ubuntu", "Ubuntu 24.04 and 26.04 LTS")):
    tag = f"v0.2.28-poly.14-46-{distro}"
    release_title = f"Polystrata-γ · Revision 46 for {title}"
    notes = f"""Run local language models and chat on **{title} (amd64)** with Polystrata-γ. This release includes the Studio desktop interface and the PolyStrata poly.14 engine.

## What’s new in revision 46

- **Inference power** now has its own entry in the Settings sidebar, just below **Context and memory**. The lightning bolt opens the mode selector directly. Your saved mode carries over from revision 45.

## Revision 45

- In **Settings → Context and memory**, choose when to summarize and how much recent conversation to retain in tokens. Saved targets adapt to the available context.
- Follow-ups omit earlier thinking. Live reasoning and saved chats remain available. Memory search returns a bounded set of relevant notes.
- Under **Settings → Appearance → General**, choose Quiet, Balanced or Maximum performance for local inference. Quiet and Balanced shorten CPU worker waits on compatible engines after the next load.

## Revision 44

- On **Slate-XTX 7900**, `strata-poly` now allocates the full GPU VRAM (`--vram-reserve-mib 0`) instead of leaving 4 GiB idle, while preserving host system RAM reserves and keeping **Settings → Context and memory → System RAM** available.
- Local follow-ups keep the cached prompt intact across tool screenshots without proxy-side image pruning, and retain more cached history when plain chats pass 40 messages.
- The reading meter counts uncached tokens only and distinguishes mid-turn context prefill (`Reading context…`) from reading a new user message.
- Native Linux previews capture HiDPI windows at their actual pixel size and can fall back to a private framebuffer capture.

## Revision 42

- Long local chats can resume without rereading earlier reasoning. The saved transcript is unchanged.
- Chat shows reading progress for the active prompt and keeps the correction button compact.

## Earlier improvements

- Chat clears Stop and saves the final reply when the completion event arrives, even if the connection stays open.
- Reopening a chat can recover a finished reply from a running host when the last saved token count was an estimate.
- An earlier goal can no longer keep an ordinary completed reply open.
- Use **Ctrl+V** to paste screenshots and prepare attachments while a reply streams. Compatible models can load a vision projector through **Read pictures**.
- Set a shared RAM budget for context and Engram offloading. Automatic uses 40% of system RAM and you can choose a custom limit up to 90%.
- The assistant can preview Linux GUI applications in a private display.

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
