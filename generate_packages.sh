#!/usr/bin/env bash
# Build a fresh release for Ubuntu, Linux Mint and Debian. No upload.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/packaging/linux/local.sh"

check_packages
for item in "$packages"/*.deb "$packages/SHA256SUMS"; do
    [[ -e $item || -L $item ]] || continue
    [[ -n $previous && ( $item == "$packages/$previous" || $item == "$packages/SHA256SUMS" ) ]] ||
        fail "Move the existing file before packaging: $item"
done
build_gamma package "$@"
cd "$stage/output"
sha256sum -c SHA256SUMS
files=(polystrata-gamma_*_amd64.deb)
[[ ${#files[@]} == 1 && -f ${files[0]} ]] || fail "Expected one Gamma installer."
deb=${files[0]}
dpkg-deb -f "$deb" Package Version Architecture
printf '%s\n' "$deb" > .gamma-package
mkdir -p -- "$packages"
mv -fT -- "$deb" "$packages/$deb"
mv -fT -- SHA256SUMS "$packages/SHA256SUMS"
mv -fT -- .gamma-package "$packages/.gamma-package"
if [[ -n $previous && $previous != "$deb" ]]; then rm -f -- "$packages/$previous"; fi
echo "Release ready in $packages"
