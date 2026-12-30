"""Assemble distribution packages from the verified Gamma desktop tree."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

VERSION = "0.2.28+poly.14-103"
TARGETS = {
    "ubuntu": "Ubuntu 24.04 and 26.04 LTS",
    "linuxmint22.3": "Linux Mint 22.3",
    "debian13": "Debian 13",
}
LIB = Path("usr/lib/polystrata")
DOC = Path("usr/share/doc/polystrata")


def filename(target):
    return f"polystrata-gamma_{VERSION}+{target}_amd64.deb"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compile_guard(lib):
    integrations = lib / "integrations"
    subprocess.run(["cc", "-shared", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror",
                    integrations / "polystrata-memory-guard.c", "-o", integrations / "libpolystrata-memory-guard.so",
                    "-ldl", "-pthread"], check=True)


def normalize_payload(root):
    # dpkg installs the staged package as root. Ignore the builder's umask
    # and source modes, preserving execute access only for programs and directories.
    subprocess.run(["chmod", "-R", "u=rwX,go=rX", root], check=True)


def check_payload(file):
    # Inspect archive modes directly. The build user owns any local extraction.
    listing = subprocess.check_output(["dpkg-deb", "--contents", file], text=True)
    for line in listing.splitlines():
        mode = line.split(maxsplit=1)[0]
        if mode.startswith("l"):
            continue
        expected = "rwxr-xr-x" if mode[0] == "d" or "x" in mode else "rw-r--r--"
        if mode[1:] != expected:
            raise ValueError(f"Unexpected permissions in {file.name}: {line}")


def package(app, output, target):
    title = TARGETS[target]
    version = f"{VERSION}+{target}"
    file = output / filename(target)
    # Keep the input read-only so each target starts with identical sources.
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        root = Path(tmp) / "app"
        subprocess.run(["cp", "-a", "--reflink=auto", app, root], check=True)
        lib = root / LIB
        if (lib / "PACKAGE_VERSION").read_text().strip() != VERSION:
            raise ValueError("Desktop version differs from packaging version")
        compile_guard(lib)
        (lib / "PACKAGE_VERSION").write_text(version + "\n")
        provenance = json.loads((lib / "PROVENANCE.json").read_text())
        # Selected backports, separate from the base runtime and engine revisions.
        provenance["backports"] = {
            "Niko1221/Strata": {"split_gguf": "6310bc5891bee508be842264f81e3f73a9b96946",
                                "qwen4_min_p": "c65f7f2e4eca88556c5b47a047bc6ddcb4ee1853"},
            "simplexai-labs/PolyStrata": {"prefill_yield": "4fb9abfabbaca638da3a92ea24baa25dd6678c6e",
                                          "reasoning_budget": "18ee3654f6e7075d3688421cb95ea130b73aaaec"},
        }
        provenance.update(version=version, distribution=title,
                          memory_guard_sha256=digest(lib / "integrations/libpolystrata-memory-guard.so"))
        for path in (lib / "PROVENANCE.json", root / DOC / "provenance.json"):
            path.write_text(json.dumps(provenance, indent=2) + "\n")
        readme = root / DOC / "README.Debian"
        readme.write_text(f"Polystrata-γ {version} for {title} (amd64).\n" + readme.read_text().partition("\n")[2])
        control = root / "DEBIAN/control"
        fields = control.read_text().replace(VERSION, version)
        fields = re.sub(r"(?m)^Description: .*", f"Description: Polystrata-γ for {title} with AMD RDNA3 engine", fields)
        size = subprocess.check_output(["du", "-sk", "--apparent-size", root / "usr"], text=True).split()[0]
        control.write_text(re.sub(r"(?m)^Installed-Size: .*", f"Installed-Size: {size}", fields))
        normalize_payload(root)
        subprocess.run(["dpkg-deb", "--root-owner-group", "-Zzstd", "-z6", "--threads-max=2",
                        "--build", root, file], check=True)
    if file.stat().st_size >= 2**31:
        raise ValueError(f"{file} exceeds GitHub's release asset limit")


def checksums(output):
    expected = {filename(target) for target in TARGETS}
    if {file.name for file in output.glob("*.deb")} != expected:
        raise ValueError("Expected one Ubuntu, one Linux Mint and one Debian installer")
    lines = []
    for target in TARGETS:
        file = output / filename(target)
        for key, value in (("Package", "polystrata-gamma"), ("Version", f"{VERSION}+{target}"), ("Architecture", "amd64")):
            if subprocess.check_output(["dpkg-deb", "-f", file, key], text=True).strip() != value:
                raise ValueError(f"Incorrect {key} in {file.name}")
        check_payload(file)
        lines.append(f"{digest(file)}  {file.name}\n")
    return "".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("target", choices=TARGETS)
    args = parser.parse_args()
    package(args.app, args.output, args.target)
