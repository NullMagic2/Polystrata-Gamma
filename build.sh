#!/usr/bin/env bash
# Assemble the unpacked Linux desktop without installing it.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/packaging/linux/local.sh"

check_desktop
build_gamma unpacked "$@"
touch "$stage/output/app/.gamma-build"
if [[ -d $desktop ]]; then mv -T -- "$desktop" "$stage/previous"; fi
mv -T -- "$stage/output/app" "$desktop"
echo "Built the Linux desktop in $desktop"
