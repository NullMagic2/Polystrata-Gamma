"""Build the Polystrata-gamma desktop package from the pinned Ubuntu release."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from sampling.platform_policy import apply as integrate_platform
from sampling.integrate import integrate
from sampling.steering import integrate_steering
from sampling.lifecycle import integrate_lifecycle

from distro_packages import TARGETS, VERSION, checksums, compile_guard, digest, normalize_payload, package
from media_tools import install_media_tools

POLY_COMMIT = "88dcc0ab182b7d8c4f74eea74d8712d57bbb4d9d"
DESKTOP_SHA = "239428dfc98d725902470ff1d7403c9c975661521b597648235f5885be250f6b"
POLY_TAG = "v0.2.20-poly.14"
SEED = "560f0a72c65311e280c11359215faa073180accbc8a2727fc35b168af433811f"
HERE = Path(__file__).resolve().parent
ENGINES = {
    "strata": "c1f75df7b8d8cc3a5973152370319ceb2bae927bf7dc7d8867e43d3d5e94043b",
    "strata-flash-next": "db2f92bb88d8fcd406b840f6201ead3a32de6a3e99e00508b250ec30c1dbf98c",
}
MTP = "polystrata-qwen4-mtp"
LIB = Path("usr/lib/polystrata")
DOC = Path("usr/share/doc/polystrata")
ENGINE_DIR = LIB / "engines/qwen4-dflash2"


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def add_routed_lora(engines, info):
    target = engines / "strata-flash-next"
    new = target.with_suffix(".new")
    subprocess.run(["zstd", "-qd", f"--patch-from={target}", HERE / "strata-flash-next-lora.zst",
                    "-o", new], check=True)
    expected = "a5ec7336f6d950db21c31410fa1ea0d5f65743a4e8593ac8d9faa87accd9ec2c"
    if digest(new) != expected:
        raise ValueError("Flash Next routed LoRA engine checksum mismatch")
    new.chmod(0o755)
    new.replace(target)
    info["strata-flash-next_sha256"] = expected
    info["flash_next_routed_lora"] = True


def compact(lib, repo):
    engines = lib / "engines/qwen4-dflash2"
    keep = {"strata", "strata-flash-next", "strata-poly", "BUILD.json", "loop-supported.json"}
    for item in engines.iterdir():
        if item.name in keep:
            continue
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()
    (engines / "strata-poly").unlink()
    os.link(lib / "terminal/engine-poly/strata-poly", engines / "strata-poly")
    flash = engines / "flash-next-loop"
    flash.mkdir()
    shutil.copy2(HERE / "flash-next-loop-supported.json", flash)
    # The GPU runtime is a hardware component fetched on first use.
    shutil.rmtree(lib / "terminal/engine-poly/rocm")
    python = lib / "terminal/python"
    shutil.rmtree(lib / "control/python")
    (lib / "control/python").symlink_to("../terminal/python")
    for name in ("share", "include"):
        shutil.rmtree(python / name, ignore_errors=True)
    for item in (python / "bin").iterdir():
        if not item.name.startswith("python"):
            item.unlink()
    # LLVM preserves the BOLT layout of the portable Python executable.
    strip = shutil.which("llvm-strip-21") or shutil.which("llvm-strip")
    if strip:
        for file in python.rglob("*"):
            if file.is_file() and not file.is_symlink():
                with file.open("rb") as stream:
                    elf = stream.read(4) == b"\x7fELF"
                if elf:
                    subprocess.run([strip, "--strip-debug", str(file)], check=True)
    for runtime_dir in (lib / "control", lib / "terminal"):
        for name in ("tests", "bench", "ref", "crates"):
            shutil.rmtree(runtime_dir / name, ignore_errors=True)
        for item in runtime_dir.rglob("__pycache__"):
            if python not in item.parents:
                shutil.rmtree(item, ignore_errors=True)
    shutil.rmtree(lib / "docs")
    (lib / "docs").mkdir()
    for name in ("INSTALL.md", "TERMINAL.md", "SOURCE_INSTALL.md"):
        source = repo / "upstream/polystrata/docs" / name
        if source.exists():
            shutil.copy2(source, lib / "docs" / name)
    shutil.copy2(repo / "docs/GAMMA_RENDERING.md", lib / "docs/GAMMA_RENDERING.md")
    integrations = lib / "integrations"
    for name in ("muse_glimmer.py", "poly_gguf.py", "nemochonk.py", "nemochonk.json", "nemo_mtp.py", "gamma_model_resources.py", "model-resources.json", "polystrata_bridge.py", "polystrata-memory-guard.c"):
        shutil.copy2(HERE / name, integrations / name)
    shutil.copy2(repo / "terminal/tools/qwen4_mtp_rt.py", lib / "control/tools/qwen4_mtp_rt.py")
    shutil.copy2(HERE / "polystrata-launcher.py", lib.parent.parent / "bin/polystrata")
    (lib.parent.parent / "bin/polystrata").chmod(0o755)
    build_file = engines / "BUILD.json"
    info = json.loads(build_file.read_text())
    info["model_resources_bundled"] = False
    save_json(build_file, info)


def install_control_prefix(server):
    """Use Gamma's prefix handling in the older Control server. Terminal already has the upstream fix."""
    source = (HERE.parents[1] / "terminal/serve/server.py").read_text()
    target = server.read_text()
    start, end = "    def resolve_prefix(", "    def drop_embeddings("
    def bounds(text):
        pos = text.index(start)
        return pos, text.index(end, pos)
    a, b = bounds(source)
    c, d = bounds(target)
    server.write_text(target[:c] + source[a:b] + target[d:])


def build(seed, output, ui_dist, *, unpacked=False):
    if digest(seed) != SEED:
        raise ValueError("Seed Ubuntu package checksum mismatch")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as stage:
        app, data = Path(stage) / "app", Path(stage) / "data"
        subprocess.run(["dpkg-deb", "-R", seed, app], check=True)
        repo = HERE.parents[1]
        lib = app / LIB
        upstream = repo / "upstream/polystrata"
        ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".git")
        for name in ("engine", "docs"):
            shutil.rmtree(lib / name)
            shutil.copytree(upstream / name, lib / name, ignore=ignore)
        terminal = lib / "terminal"
        for item in (upstream / "terminal").iterdir():
            if item.is_dir():
                target = terminal / item.name
                if target.is_dir():
                    shutil.rmtree(target)
                shutil.copytree(item, target, ignore=ignore)
            elif item.is_file():
                shutil.copy2(item, terminal / item.name)
        for root in (lib, terminal):
            (root / "COMMIT").write_text(POLY_COMMIT + "\n")
        bundle_file = terminal / "BUNDLE.json"
        bundle = json.loads(bundle_file.read_text())
        save_json(bundle_file, {**bundle, "source_commit": POLY_COMMIT})
        # Control comes from the pinned seed and has its own version of the installer.
        for name in ("strata_control/custom_models.py", "strata_control/model_scan.py", "strata_cli/launch/custom.py"):
            shutil.copy2(repo / "terminal" / name, lib / "control" / name)
        mcp = lib / "control/tools/strata_mcp.py"
        source = mcp.read_text()
        for old, new in (
            ("[A-Za-z0-9][A-Za-z0-9_.-]{0,48}", r"[A-Za-z0-9](?:[A-Za-z0-9_-]|\.(?!\.)){0,254}"),
            ('MODEL_ID_PATTERN, "maxLength": 49', 'MODEL_ID_PATTERN, "maxLength": 255'),
            ('"custom_label": {"type": "string", "maxLength": 80', '"custom_label": {"type": "string", "maxLength": 255'),
        ):
            if source.count(old) != 1:
                raise ValueError("Unexpected installed model ID schema in Control")
            source = source.replace(old, new)
        mcp.write_text(source)
        shutil.copy2(repo / "terminal/serve/frontend.py", lib / "control/serve/frontend.py")
        install_control_prefix(lib / "control/serve/server.py")
        shutil.copy2(repo / "terminal/strata_control/doctor.py", lib / "control/strata_control/doctor.py")
        shutil.copy2(repo / "README.md", lib / "README.md")
        for name in ("serve/server.py", "strata_control/retired.py"):
            target = lib / "control" / name
            old = '.name == "strata-poly":'
            if old not in target.read_text():
                raise ValueError(f"Unexpected Poly dispatch in {name}")
            target.write_text(target.read_text().replace(old, '.name in ("strata-poly", "maya-nemochonk"):'))
        desktop = lib / "polystrata-desktop"
        shell = desktop.with_suffix(".new")
        subprocess.run(["zstd", "-qd", HERE / "desktop.zst", "-o", shell], check=True)
        if digest(shell) != DESKTOP_SHA:
            raise ValueError("Desktop shell checksum mismatch")
        shell.chmod(0o755)
        shell.replace(desktop)
        host = app / LIB / "host"
        if not (ui_dist / "index.html").is_file():
            raise ValueError("Build the desktop frontend before assembling the packages")
        shutil.rmtree(host / "dist")
        shutil.copytree(ui_dist, host / "dist")
        shutil.rmtree(host / "server")
        shutil.copytree(repo / "app/host/server", host / "server",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.d.mts"))
        (host / "server/app-updater.mjs").unlink(missing_ok=True)
        for runtime in ("control", "terminal"):
            integrate(app / LIB / runtime / "serve")
            integrate_steering(app / LIB / runtime / "serve")
            integrate_lifecycle(app / LIB / runtime)
            integrate_platform(app / LIB / runtime)
        info_path = app / ENGINE_DIR / "BUILD.json"
        info = json.loads(info_path.read_text())
        for name, expected in ENGINES.items():
            engine = info_path.parent / name
            new = engine.with_suffix(".new")
            if digest(engine) != info[name + "_sha256"]:
                raise ValueError(f"Unexpected base engine: {name}")
            subprocess.run(["zstd", "-qd", f"--patch-from={engine}", HERE / (name + ".zst"),
                            "-o", new], check=True)
            if digest(new) != expected:
                raise ValueError(f"Rebuilt engine checksum failed: {name}")
            new.chmod(0o755)
            new.replace(engine)
            info[name + "_sha256"] = expected
        poly = info_path.parent / "strata-poly"
        subprocess.run(["zstd", "-qd", HERE / "strata-poly.zst", "-o", poly], check=True)
        if digest(poly) != "3fc6566a98ea83f6a90f369ce4fcdb110518a5db96ca5ca3f3e86e11e7cefdfb":
            raise ValueError("Rebuilt engine checksum failed: strata-poly")
        poly.chmod(0o755)
        # Apply the placement changes to the verified base engines.
        for target, expected in [
            (poly, "969e0b9df863a010b3f40f50ea3876e4d3855c249d957dca6935be6a668533d8"),
            (info_path.parent / "strata-flash-next", "a142bb13723c5eec1539820cb1f464831fd6c0d428e375a0103a5cfd91a97dd3"),
            (info_path.parent / "strata", "94ee7df876b0b2ec0b8bd133a439362ecea254c1e5fc09f6ad64ed07b8d9a00f"),
        ]:
            new = target.with_suffix(".new")
            subprocess.run(["zstd", "-qd", "--memory=256MB", f"--patch-from={target}", HERE / (target.name + "-offload.zst"),
                            "-o", new], check=True)
            if digest(new) != expected:
                raise ValueError(f"Offload engine checksum failed: {target.name}")
            new.chmod(0o755)
            new.replace(target)
            info[target.name + "_sha256"] = expected
        add_routed_lora(info_path.parent, info)
        info["engram_ssd_bytes"] = True
        info["strata-poly_source_commit"] = POLY_COMMIT
        save_json(info_path, info)
        poly_home = terminal / "engine-poly"
        shutil.copy2(poly, poly_home / "strata-poly")
        vision_muse = poly_home / "strata-vision-muse"
        subprocess.run(["zstd", "-qd", HERE / "strata-vision-muse.zst", "-o", vision_muse], check=True)
        if digest(vision_muse) != "79f5bafae75c314eb65fdce867454f93a1689271e86b18bd3a4a8e94c33e48e2":
            raise ValueError("Muse Glimmer vision encoder checksum mismatch")
        vision_muse.chmod(0o755)
        source_hash = subprocess.check_output([terminal / "python/bin/python3", "-B", "-c",
            "import setup; print(setup.source_hash(setup.ENGINE_SOURCES))"], cwd=terminal, text=True).strip()
        stamp_file = poly_home / "BUILD.json"
        stamp = json.loads(stamp_file.read_text())
        save_json(stamp_file, {**stamp, "src": source_hash, "archs": ["gfx1100", "gfx1101", "gfx1102", "gfx1151"], "commit": POLY_COMMIT})

        provenance = json.loads((app / LIB / "PROVENANCE.json").read_text())
        maya = HERE / "nemochonk"
        nemo = poly_home / "maya-nemochonk"
        subprocess.run(["zstd", "-qd", maya / "engine.zst", "-o", nemo], check=True)
        if digest(nemo) != (maya / "engine.sha256").read_text().strip():
            raise ValueError("NemoChonk engine checksum mismatch")
        nemo.chmod(0o755)
        for name in ("LICENSE", "LICENSE.qwen4moe", "README.md"):
            shutil.copy2(maya / name, app / DOC / ("maya-" + name))
        provenance["maya_nemochonk"] = dict(commit="1b8ae087f146187806072715f0a8a6f9b164c385",
                                             sha256=digest(nemo), arch="gfx1100")
        release = maya / "maya-l"
        binary = poly_home / "maya-l/maya-nemochonk"
        binary.parent.mkdir()
        subprocess.run(["zstd", "-qd", release / "engine.zst", "-o", binary], check=True)
        if digest(binary) != (release / "engine.sha256").read_text().strip():
            raise ValueError("Maya-L engine checksum mismatch")
        binary.chmod(0o755)
        shutil.copy2(release / "LICENSE", app / DOC / "maya-l-LICENSE")
        provenance["maya_l"] = dict(commit="db0d0a23bd89298e04249e95fef00c9a44aa09bc",
                                    version="1.2.45", patch_sha256=digest(release / "gamma.patch"), sha256=digest(binary), arch="gfx1100")
        provenance["media_tools"] = install_media_tools(lib)
        provenance.update(package="polystrata-gamma", draft_model_bundled=False, model_resources_bundled=False, gpu_runtime_bundled=False, version=VERSION, desktop_sha256=DESKTOP_SHA, tag=POLY_TAG, commit=POLY_COMMIT, engine_sha256=digest(poly), vision_muse_sha256=digest(vision_muse), dflash2=info, seed_package_sha256=SEED)
        for path in (app / LIB / "PROVENANCE.json", app / DOC / "provenance.json"):
            save_json(path, provenance)
        (app / LIB / "PACKAGE_VERSION").write_text(VERSION + "\n")
        readme = app / DOC / "README.Ubuntu"
        lines = readme.read_text().splitlines()
        (app / DOC / "README.Debian").write_text("\n".join([f"Polystrata-γ {VERSION} (amd64).", *lines[1:]]) + "\n")
        readme.unlink()
        preview = app / "usr/bin/polystrata-preview"
        shutil.copy2(HERE / "polystrata-preview", preview)
        preview.chmod(0o755)
        control = app / "DEBIAN/control"
        for entry in (app / "usr/share/applications").glob("*.desktop"):
            entry.write_text(entry.read_text().replace("Name=PolyStrata\n", "Name=Polystrata-γ\n"))
        fields = control.read_text().replace("Description: PolyStrata ", "Description: Polystrata-γ ").replace("0.2.28+poly.12-11", VERSION)
        fields = fields.replace("v0.2.20-poly.12", POLY_TAG)
        fields = fields.replace("Package: polystrata\n", "Package: polystrata-gamma\n")
        fields = re.sub(r"(?m)^Conflicts:.*", "Conflicts: strata-desktop, polystrata, polystrata-qwen4-mtp", fields)
        fields += f"Replaces: polystrata (<< {VERSION})\nProvides: polystrata (= {VERSION})\n"
        fields = fields.replace("libstdc++6 (>= 12)", "libstdc++6 (>= 14)")
        fields = fields.replace("https://github.com/simplexai-labs/PolyStrata", "https://github.com/NullMagic2/Polystrata-Gamma")
        fields = re.sub(r"(?m)^Depends: ", "Depends: xvfb, xauth, x11-utils, dbus-daemon, gir1.2-gtk-3.0, ", fields)
        if re.search(r"(?m)^Recommends: ", fields):
            fields = re.sub(r"(?m)^Recommends: ", "Recommends: gamescope, ", fields)
        else:
            fields += "Recommends: gamescope\n"
        control.write_text(fields)

        compact(lib, repo)
        subprocess.run([lib / "terminal/python/bin/python3", "-B", "-c",
                        "import numpy, ssl, jinja2, PIL; print('Shared Python runtime OK')"], check=True)
        if unpacked:
            compile_guard(lib)
            normalize_payload(app)
            app.rename(output / "app")
            return
        for target in TARGETS:
            package(app, output, target)
        (output / "SHA256SUMS").write_text(checksums(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ui-dist", type=Path, default=HERE.parents[1] / "app/host/dist")
    parser.add_argument("--unpacked", action="store_true", help="Keep the assembled desktop in OUTPUT/app instead of compressing it")
    args = parser.parse_args()
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1796755200")
    build(args.seed.resolve(), args.output.resolve(), args.ui_dist.resolve(), unpacked=args.unpacked)
