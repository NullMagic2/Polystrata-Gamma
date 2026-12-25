"""Tests for bundled yt-dlp + Deno installation and launcher PATH ordering."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import media_tools  # noqa: E402


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class MediaToolsTests(unittest.TestCase):
    def test_reuses_verified_local_binaries_and_extracts_verified_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "local-bin"
            cache.mkdir()
            yt_bytes = b"#!/bin/sh\necho 2026.12.12\n"
            (cache / "yt-dlp").write_bytes(yt_bytes)

            deno_bytes = b"#!/bin/sh\necho deno 2.9.10\n"
            zip_path = root / "deno.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("deno", deno_bytes)
            zip_bytes = zip_path.read_bytes()

            specs = {
                "yt-dlp": {
                    "version": "2026.12.12",
                    "url": "https://example.invalid/yt-dlp_linux",
                    "binary_sha256": _sha256(yt_bytes),
                },
                "deno": {
                    "version": "2.9.10",
                    "url": "https://example.invalid/deno.zip",
                    "archive_sha256": _sha256(zip_bytes),
                    "archive_member": "deno",
                    "binary_sha256": _sha256(deno_bytes),
                },
            }
            fetched: list[str] = []

            def fake_fetch(url: str, dest: Path) -> None:
                fetched.append(url)
                dest.write_bytes(zip_bytes)

            lib = root / "lib"
            prov = media_tools.install_media_tools(lib, tools=specs, search_dirs=[cache], fetcher=fake_fetch)
            self.assertEqual(fetched, ["https://example.invalid/deno.zip"])
            self.assertEqual(prov["yt-dlp"], {"version": "2026.12.12", "sha256": _sha256(yt_bytes)})
            self.assertEqual(prov["deno"], {"version": "2.9.10", "sha256": _sha256(deno_bytes)})
            self.assertEqual((lib / "tools/bin/yt-dlp").read_bytes(), yt_bytes)
            self.assertEqual((lib / "tools/bin/deno").read_bytes(), deno_bytes)
            self.assertTrue((lib / "tools/bin/yt-dlp").stat().st_mode & 0o111)
            self.assertTrue((lib / "tools/bin/deno").stat().st_mode & 0o111)

    def test_rejects_corrupted_download_without_leaving_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            specs = {
                "yt-dlp": {
                    "version": "2026.12.12",
                    "url": "https://example.invalid/yt-dlp_linux",
                    "binary_sha256": "0" * 64,
                },
            }
            lib = root / "lib"
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                media_tools.install_media_tools(
                    lib,
                    tools=specs,
                    search_dirs=[],
                    fetcher=lambda _url, dest: dest.write_bytes(b"bad"),
                )
            self.assertFalse((lib / "tools/bin/yt-dlp").exists())

    def test_launcher_prepends_local_bin_and_bundled_tools_ahead_of_usr_bin(self):
        src = (HERE / "polystrata-launcher.py").read_text(encoding="utf-8")
        # Extract and test build_tool_path directly without executing launcher main body
        ns: dict = {}
        exec(compile(src.split("\nPACKAGE =")[0], "polystrata-launcher.py", "exec"), ns)
        build_tool_path = ns["build_tool_path"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            local_bin = home / ".local/bin"
            local_bin.mkdir(parents=True)
            pkg = root / "pkg"
            tools_bin = pkg / "tools/bin"
            tools_bin.mkdir(parents=True)

            out = build_tool_path(f"/usr/local/bin:/usr/bin:{tools_bin}", pkg, home=home)
            self.assertEqual(out.split(":"), [str(local_bin), str(tools_bin), "/usr/local/bin", "/usr/bin"])


if __name__ == "__main__":
    unittest.main()
