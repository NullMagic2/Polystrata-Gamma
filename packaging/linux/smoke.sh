#!/bin/bash
set -euo pipefail
. /etc/os-release
echo "Testing on $PRETTY_NAME"
cd /packages
sha256sum --check SHA256SUMS
export DEBIAN_FRONTEND=noninteractive
apt-get -o Acquire::Retries=3 update -qq
apt-get -y --no-install-recommends install /packages/*.deb
test "$(polystrata --version)" = 'PolyStrata 0.2.28+poly.14~rc.1-17'
test -s /usr/share/applications/ai.polystrata.desktop.desktop || test -n "$(find /usr/share/applications -iname '*polystrata*.desktop' -print -quit)"
engine=/usr/lib/polystrata/engines/qwen4-dflash2
for name in strata strata-flash-next; do
    "$engine/$name" --version
    "$engine/$name" --help >/dev/null 2>&1
done
# strata-poly prints usage and returns 2 for --help.
"$engine/strata-poly" --help > /tmp/poly-help 2>&1 || test "$?" -eq 2
grep -q '^usage: strata-poly ' /tmp/poly-help
grep -q -- '--lora ' /tmp/poly-help
cd "$engine/mtp-20261207"
python3 -c 'import json; print("".join(v + "  " + k + "\n" for k,v in json.load(open("source.json"))["runtime"].items()), end="")' | sha256sum --check -
useradd --create-home gamma-test
runuser -u gamma-test -- polystrata gui --self-test=/tmp/gamma-desktop.json
python3 -c 'import json; assert json.load(open("/tmp/gamma-desktop.json"))["ok"]'
