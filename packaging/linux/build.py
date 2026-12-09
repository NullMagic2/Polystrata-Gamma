"""Build the desktop and its matching Qwen4 MTP data package from the pinned Ubuntu release."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from sampling.integrate import integrate
from sampling.lifecycle import integrate_lifecycle

VERSION = "0.2.28+poly.12-16"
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
        host = app / LIB / "host"
        if not (ui_dist / "index.html").is_file():
            raise ValueError("Build the desktop frontend before assembling the packages")
        shutil.rmtree(host / "dist")
        shutil.copytree(ui_dist, host / "dist")
        shutil.copy2(repo / "packaging/ubuntu/polystrata_bridge.py", app / LIB / "integrations/polystrata_bridge.py")
        for name in ("lora-adapters.mjs", "global-sampling.mjs", "native-control.mjs", "index.mjs", "inference.mjs", "agent/llm-shape.mjs"):
            shutil.copy2(repo / "app/host/server" / name, host / "server" / name)
        for runtime in ("control", "terminal"):
            integrate(app / LIB / runtime / "serve")
            integrate_lifecycle(app / LIB / runtime)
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
        if digest(poly) != "8d97e7416d560cde46f88afedef1bb3b1ecccd02d7dc2337a181f41aa9955a5f":
            raise ValueError("Rebuilt engine checksum failed: strata-poly")
        poly.chmod(0o755)
        info["strata-poly_sha256"] = digest(poly)
        save_json(info_path, info)
        provenance = json.loads((app / LIB / "PROVENANCE.json").read_text())
        provenance.update(version=VERSION, dflash2=info, seed_package_sha256=SEED)
        for path in (app / LIB / "PROVENANCE.json", app / DOC / "provenance.json"):
            save_json(path, provenance)
        (app / LIB / "PACKAGE_VERSION").write_text(VERSION + "\n")
        readme = app / DOC / "README.Ubuntu"
        lines = readme.read_text().splitlines()
        (app / DOC / "README.Debian").write_text("\n".join([f"PolyStrata Gamma {VERSION} (amd64).", *lines[1:]]) + "\n")
        readme.unlink()
        control = app / "DEBIAN/control"
        fields = control.read_text().replace("0.2.28+poly.12-11", VERSION)
        fields = fields.replace("Depends: ", f"Depends: {MTP} (= {VERSION}), ")
        fields = fields.replace("libstdc++6 (>= 12)", "libstdc++6 (>= 14)")
        fields = fields.replace("https://github.com/simplexai-labs/PolyStrata", "https://github.com/NullMagic2/Polystrata-Gamma")
        control.write_text(fields)

        mtp_dir = ENGINE_DIR / "mtp-20261207"
        (data / mtp_dir).parent.mkdir(parents=True)
        (app / mtp_dir).rename(data / mtp_dir)
        data_doc = data / "usr/share/doc" / MTP
        data_doc.mkdir(parents=True)
        shutil.copy(data / mtp_dir / "source.json", data_doc / "provenance.json")
        shutil.copy("/usr/share/common-licenses/Apache-2.0", data_doc / "copyright")
        (data / "DEBIAN").mkdir()
        (data / "DEBIAN/control").write_text(f"""Package: {MTP}
Version: {VERSION}
Architecture: all
Section: science
Priority: optional
Maintainer: PolyStrata Gamma <NullMagic2@users.noreply.github.com>
Installed-Size: 0
Breaks: polystrata (<< {VERSION})
Replaces: polystrata (<< {VERSION})
Description: Qwen4-35B-A3B MTP draft data for PolyStrata Gamma
 Unsloth Q8_0 multi-token prediction layer in PolyStrata runtime format.
""")
        sums = []
        for root, name, arch in ((app, "polystrata", "amd64"), (data, MTP, "all")):
            file = output / f"{name}_{VERSION}_{arch}.deb"
            pack(root, file)
            sums.append(f"{digest(file)}  {file.name}\n")
        (output / "SHA256SUMS").write_text("".join(sums))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ui-dist", type=Path, default=HERE.parents[1] / "app/host/dist")
    args = parser.parse_args()
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1796755200")
    build(args.seed.resolve(), args.output.resolve(), args.ui_dist.resolve())
