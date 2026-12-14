"""Build the Polystrata-gamma desktop package from the pinned Ubuntu release."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from lean import compact
from sampling.platform_policy import apply as integrate_platform
from sampling.integrate import integrate
from sampling.steering import integrate_steering
from sampling.lifecycle import integrate_lifecycle

VERSION = "0.2.28+poly.14-40"
FILE_VERSION = VERSION.replace("~", ".")
POLY_COMMIT = "88dcc0ab182b7d8c4f74eea74d8712d57bbb4d9d"
DESKTOP_SHA = "bcac6276f3f131f69cf163eb8ee229d5258c9926f98b6fdca1d380a474dbacf3"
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


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def pack(root, output):
    launcher = root / "usr/bin/polystrata"
    if launcher.exists():
        launcher.chmod(0o755)
    control = root / "DEBIAN/control"
    size = subprocess.check_output(["du", "-sk", "--apparent-size", root / "usr"], text=True).split()[0]
    control.write_text(re.sub(r"(?m)^Installed-Size: .*", f"Installed-Size: {size}", control.read_text()))
    subprocess.run(["dpkg-deb", "--root-owner-group", "-Zzstd", "-z6", "--threads-max=2",
                    "--build", root, output], check=True)
    if output.stat().st_size >= 2**31:
        raise ValueError(f"{output} exceeds GitHub's release asset limit")


def build(seed, output, ui_dist):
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
        shutil.copy2(repo / "terminal/serve/frontend.py", lib / "control/serve/frontend.py")
        shutil.copy2(repo / "terminal/strata_control/doctor.py", lib / "control/strata_control/doctor.py")
        desktop = lib / "polystrata-desktop"
        shell = desktop.with_suffix(".new")
        subprocess.run(["zstd", "-qd", f"--patch-from={desktop}", HERE / "desktop.zst", "-o", shell], check=True)
        if digest(shell) != DESKTOP_SHA:
            raise ValueError("Desktop shell checksum mismatch")
        shell.chmod(0o755)
        shell.replace(desktop)
        host = app / LIB / "host"
        if not (ui_dist / "index.html").is_file():
            raise ValueError("Build the desktop frontend before assembling the packages")
        shutil.rmtree(host / "dist")
        shutil.copytree(ui_dist, host / "dist")
        shutil.copy2(repo / "packaging/ubuntu/polystrata_bridge.py", app / LIB / "integrations/polystrata_bridge.py")
        for name in ("qwen4-work-policy.mjs", "poly-resources.mjs", "gguf.mjs", "native-settings.mjs", "lora-adapters.mjs", "global-sampling.mjs", "native-control.mjs", "hugging-face.mjs", "hub-transfer.mjs", "hub-pins.json", "index.mjs", "inference.mjs", "model-providers.mjs", "visual-agent-loop.mjs", "agent/agent-bridge.mjs", "agent/llm-shape.mjs", "agent/preset.mjs", "engine-step.mjs", "updates.mjs", "app-ui.mjs", "window-bridge.mjs", "polystrata-bridge.mjs", "model-resources.mjs", "qwen4-dflash2.mjs", "qwen4-loop-package.mjs", "flash-next-loop.mjs", "display-gpus.mjs"):
            shutil.copy2(repo / "app/host/server" / name, host / "server" / name)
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
            (poly, "22fb4b4752309c19f2347fc9657bab1a233a203caf87b7612b48c3750c33d63a"),
            (info_path.parent / "strata-flash-next", "a142bb13723c5eec1539820cb1f464831fd6c0d428e375a0103a5cfd91a97dd3"),
            (info_path.parent / "strata", "94ee7df876b0b2ec0b8bd133a439362ecea254c1e5fc09f6ad64ed07b8d9a00f"),
        ]:
            new = target.with_suffix(".new")
            subprocess.run(["zstd", "-qd", f"--patch-from={target}", HERE / (target.name + "-offload.zst"),
                            "-o", new], check=True)
            if digest(new) != expected:
                raise ValueError(f"Offload engine checksum failed: {target.name}")
            new.chmod(0o755)
            new.replace(target)
            info[target.name + "_sha256"] = expected
        info["engram_ssd_bytes"] = True
        info["strata-poly_source_commit"] = POLY_COMMIT
        save_json(info_path, info)
        poly_home = terminal / "engine-poly"
        shutil.copy2(poly, poly_home / "strata-poly")
        source_hash = subprocess.check_output([terminal / "python/bin/python3", "-B", "-c",
            "import setup; print(setup.source_hash(setup.ENGINE_SOURCES))"], cwd=terminal, text=True).strip()
        stamp_file = poly_home / "BUILD.json"
        stamp = json.loads(stamp_file.read_text())
        save_json(stamp_file, {**stamp, "src": source_hash, "archs": ["gfx1100", "gfx1101", "gfx1102", "gfx1151"], "commit": POLY_COMMIT})

        provenance = json.loads((app / LIB / "PROVENANCE.json").read_text())
        provenance.update(package="polystrata-gamma", draft_model_bundled=False, model_resources_bundled=False, gpu_runtime_bundled=False, version=VERSION, desktop_sha256=DESKTOP_SHA, tag=POLY_TAG, commit=POLY_COMMIT, engine_sha256=digest(poly), dflash2=info, seed_package_sha256=SEED)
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
        fields = fields.replace("Package: polystrata\n", "Package: polystrata-gamma\n")
        fields = re.sub(r"(?m)^Conflicts:.*", "Conflicts: strata-desktop, polystrata, polystrata-qwen4-mtp", fields)
        fields += f"Replaces: polystrata (<< {VERSION})\nProvides: polystrata (= {VERSION})\n"
        fields = fields.replace("libstdc++6 (>= 12)", "libstdc++6 (>= 14)")
        fields = fields.replace("https://github.com/simplexai-labs/PolyStrata", "https://github.com/NullMagic2/Polystrata-Gamma")
        fields = re.sub(r"(?m)^Depends: ", "Depends: xvfb, xauth, x11-utils, dbus-daemon, gir1.2-gtk-3.0, ", fields)
        control.write_text(fields)

        compact(lib, repo)
        subprocess.run([lib / "terminal/python/bin/python3", "-B", "-c",
                        "import numpy, ssl, jinja2, PIL; print('Shared Python runtime OK')"], check=True)
        file = output / f"polystrata-gamma_{FILE_VERSION}_amd64.deb"
        pack(app, file)
        sums = [f"{digest(file)}  {file.name}\n"]
        (output / "SHA256SUMS").write_text("".join(sums))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ui-dist", type=Path, default=HERE.parents[1] / "app/host/dist")
    args = parser.parse_args()
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1796755200")
    build(args.seed.resolve(), args.output.resolve(), args.ui_dist.resolve())
