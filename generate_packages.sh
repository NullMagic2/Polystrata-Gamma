#!/usr/bin/env bash
# Build a fresh release for Ubuntu, Linux Mint and Debian. No upload.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/packaging/linux/local.sh"

check_packages
declare -A managed=()
for name in "${previous[@]}"; do managed[$name]=1; done
if (( ${#previous[@]} )); then managed[SHA256SUMS]=1; fi
for item in "$packages"/*.deb "$packages/SHA256SUMS"; do
    [[ -e $item || -L $item ]] || continue
    [[ ${managed[${item##*/}]:-} ]] || fail "Move the existing file before packaging: $item"
done
build_gamma package "$@"
cd "$stage/output"
sha256sum -c SHA256SUMS
files=(polystrata-gamma_*_amd64.deb)
[[ ${#files[@]} == 3 ]] || fail "Expected three Gamma installers."
printf '%s\n' "${files[@]}" > .gamma-package
mkdir -p -- "$packages"
for file in "${files[@]}" SHA256SUMS .gamma-package; do
    mv -fT -- "$file" "$packages/$file"
    unset 'managed[$file]'
done
for name in "${!managed[@]}"; do rm -f -- "$packages/$name"; done
echo "Release ready in $packages"
