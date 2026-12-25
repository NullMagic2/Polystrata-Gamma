#!/bin/bash
set -euo pipefail
. /etc/os-release
target=${1:?Expected package target}
echo "Testing $target on $PRETTY_NAME"
cd /packages
sha256sum --check SHA256SUMS
export DEBIAN_FRONTEND=noninteractive
apt-get -o Acquire::Retries=3 update -qq
files=(/packages/polystrata-gamma_*+"${target}"_amd64.deb)
[[ ${#files[@]} == 1 && -f ${files[0]} ]]
version=$(dpkg-deb -f "${files[0]}" Version)
[[ $version == *+"$target" ]]
apt-get -y --no-install-recommends install "${files[0]}"
test "$(dpkg-query -W -f='${Version}' polystrata-gamma)" = "$version"
test "$(polystrata --version | head -1)" = "PolyStrata $version"
test -x /usr/lib/polystrata/terminal/engine-poly/maya-nemochonk
test -x /usr/lib/polystrata/terminal/engine-poly/maya-l/maya-nemochonk
test "$(/usr/lib/polystrata/tools/bin/yt-dlp --version)" = "2026.12.12"
/usr/lib/polystrata/tools/bin/deno --version | grep -q "^deno 2\.9\.10"
for flag in gb cn jp de fr es ru br pt kr il; do
    test -s "/usr/lib/polystrata/host/dist/flags/$flag.svg"
done
test -s /usr/share/applications/ai.polystrata.desktop.desktop || test -n "$(find /usr/share/applications -iname '*polystrata*.desktop' -print -quit)"
engine=/usr/lib/polystrata/engines/qwen4-dflash2
test ! -e /usr/lib/polystrata/terminal/engine-poly/rocm
test ! -e "$engine/mtp-20261207"
test ! -e "$engine/qwen4-dflash2.pack"
test ! -e "$engine/Qwen4-35B-A3B-Loop.safetensors"
test -L /usr/lib/polystrata/control/python
useradd --create-home gamma-test
runuser -u gamma-test -- python3 - <<'PYTEST'
from pathlib import Path
import ctypes
lib = Path("/usr/lib/polystrata")
assert (lib / "host/dist/index.html").read_bytes()
ctypes.CDLL(str(lib / "integrations/libpolystrata-memory-guard.so")).hipMemGetInfo
PYTEST
runuser -u gamma-test -- polystrata gui --self-test=/tmp/gamma-desktop.json
python3 -c 'import json; assert json.load(open("/tmp/gamma-desktop.json"))["ok"]'
