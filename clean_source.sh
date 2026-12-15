#!/usr/bin/env bash
# Remove only the outputs managed by the local build scripts.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/packaging/linux/local.sh"

case "$*" in
    -h|--help) echo "Usage: $0 [--dry-run]"; exit 0 ;;
    ''|--dry-run) ;;
    *) fail "Usage: $0 [--dry-run]" ;;
esac
check_desktop
check_packages
# The lock also covers staging areas left behind by a killed build.
for dir in "$desktop" "$root"/.gamma-stage.????????; do
    [[ -d $dir && ! -L $dir ]] || continue
    [[ $dir == "$desktop" || ( -f $dir/.gamma-stage && ! -L $dir/.gamma-stage ) ]] || continue
    echo "$dir"
    if [[ $# == 0 ]]; then rm -rf -- "$dir"; fi
done
if (( ${#previous[@]} )); then
    files=("${previous[@]/#/$packages/}" "$packages/SHA256SUMS" "$packages/.gamma-package")
    printf '%s\n' "${files[@]}"
    if [[ $# == 0 ]]; then
        rm -f -- "${files[@]}"
        rmdir --ignore-fail-on-non-empty -- "$packages"
    fi
fi
