"""Pinned media downloader (yt-dlp) and JavaScript runtime (Deno) for Linux packages."""
from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile

TOOLS = {
    "yt-dlp": {
        "version": "2026.12.12",
        "url": "https://github.com/yt-dlp/yt-dlp/releases/download/2026.12.12/yt-dlp_linux",
        "binary_sha256": "57fb976d662123be366065e364f0f4a8924007c2988c7b1ca3b309201333cc7a",
    },
    "deno": {
        "version": "2.9.10",
        "url": "https://github.com/denoland/deno/releases/download/v2.9.10/deno-x86_64-unknown-linux-gnu.zip",
        "archive_sha256": "8ce63c0f2940d01c56d01c24669876398f2308ace98791f0648e882e09cb2b63",
        "archive_member": "deno",
        "binary_sha256": "33a65bff89cc744cdd766078f37b5076e0b1f3b1b3b0c18d1ef1c0025c0638c2",
    },
}


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _download(url: str, dest: Path) -> None:
    curl = shutil.which("curl")
    if curl:
        subprocess.run(
            [curl, "--fail", "--location", "--silent", "--show-error", "--retry", "3", "--output", str(dest), url],
            check=True,
        )
        return
    req = urllib.request.Request(url, headers={"User-Agent": "Polystrata-Gamma-Builder/1.0"})
    with urllib.request.urlopen(req, timeout=180) as response, dest.open("wb") as out:
        shutil.copyfileobj(response, out)


def install_media_tools(
    lib: Path,
    *,
    tools: dict[str, dict] | None = None,
    search_dirs: tuple[Path, ...] | list[Path] | None = None,
    fetcher=None,
) -> dict[str, dict[str, str]]:
    """Install verified yt-dlp and Deno binaries into `<lib>/tools/bin` and return provenance metadata."""
    spec_map = tools if tools is not None else TOOLS
    dirs = list(search_dirs) if search_dirs is not None else [Path.home() / ".local/bin"]
    fetch = fetcher or _download
    bin_dir = lib / "tools/bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    provenance: dict[str, dict[str, str]] = {}

    for name, spec in spec_map.items():
        target = bin_dir / name
        want_bin = spec["binary_sha256"]
        reused = False
        for folder in dirs:
            candidate = Path(folder) / name
            if candidate.is_file() and sha256_file(candidate) == want_bin:
                shutil.copy2(candidate, target)
                reused = True
                break
        if not reused:
            with tempfile.TemporaryDirectory(dir=bin_dir) as stage:
                staged = Path(stage) / "download"
                fetch(spec["url"], staged)
                if "archive_member" in spec:
                    want_arc = spec.get("archive_sha256")
                    if want_arc and sha256_file(staged) != want_arc:
                        raise ValueError(f"{name} archive checksum mismatch")
                    with zipfile.ZipFile(staged) as zf:
                        zf.extract(spec["archive_member"], stage)
                    extracted = Path(stage) / spec["archive_member"]
                    shutil.move(str(extracted), str(target))
                else:
                    shutil.move(str(staged), str(target))
        if sha256_file(target) != want_bin:
            target.unlink(missing_ok=True)
            raise ValueError(f"{name} binary checksum mismatch")
        target.chmod(0o755)
        provenance[name] = {"version": spec["version"], "sha256": want_bin}
    return provenance
