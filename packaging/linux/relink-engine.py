"""Relink an existing gfx1100 engine build against the Ubuntu 24.04 libm ABI."""
import argparse
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("build_dir", type=Path)
parser.add_argument("baseline_libm", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--target", choices=["strata", "strata-poly", "strata-vision-mtmd-oracle"], default="strata")
args = parser.parse_args()
build = args.build_dir.resolve()
out = args.output.resolve()
command = shlex.split((build / f"CMakeFiles/{args.target}.dir/link.txt").read_text())
if "-lm" in command:
    command[command.index("-lm")] = str(args.baseline_libm.resolve(strict=True))
command[command.index("-o") + 1] = str(out)
with tempfile.TemporaryDirectory() as directory:
    # clang also adds an implicit -lm after the explicit CMake libraries.
    (Path(directory) / "libm.so").symlink_to(args.baseline_libm.resolve(strict=True))
    command.insert(1, f"-L{directory}")
    subprocess.run(command, cwd=build, check=True)
subprocess.run(["patchelf", "--force-rpath", "--set-rpath", "$ORIGIN", str(out)], check=True)
symbols = subprocess.check_output(["readelf", "-WV", str(out)], text=True)
versions = [tuple(map(int, v.split("."))) for v in re.findall(r"Name: GLIBC_([0-9.]+)", symbols)]
if max(versions) > (2, 39):
    raise SystemExit(f"Unexpected glibc requirement: {max(versions)}")
