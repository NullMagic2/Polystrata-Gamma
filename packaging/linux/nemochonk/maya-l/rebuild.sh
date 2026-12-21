#!/usr/bin/env bash
# Build the standalone release backend without pulling any model weights.
set -euo pipefail
cd "$(dirname "$0")"
rev=48e7fc22b7821641eaef1f323f15aa414a63a418
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
archive=${1:-$tmp/maya.tar.gz}
if [[ $# == 0 ]]; then
    curl -fL "https://codeload.github.com/mw00/project-maya/tar.gz/$rev" -o "$archive"
fi
echo "333146da45bcaef92475de5992ad1cdd7a1384661b82cb046106f00670ebc3a3  $archive" | sha256sum -c -
mkdir "$tmp/src"
tar xzf "$archive" -C "$tmp/src" --strip-components=1
patch -d "$tmp/src" -p1 < gamma.patch
cp sqrt-compat.cpp "$tmp/src/src/nemochonk/"
cmake -S "$tmp/src/tests/nemochonk" -B "$tmp/build" -DMAYA_ENABLE_HIP=ON \
    -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER="${HIPCXX:-/usr/lib/llvm-21/bin/clang++}" \
    -DCMAKE_HIP_COMPILER_ROCM_ROOT="${ROCM_PATH:-/usr}" -DCMAKE_BUILD_TYPE=Release \
    -DNC_VERSION=1.2.35-gamma -DCMAKE_EXE_LINKER_FLAGS=-Wl,--wrap=sqrtf
cmake --build "$tmp/build" --target maya-nemochonk -j "${JOBS:-6}"
strip -o "$tmp/engine" "$tmp/build/maya-nemochonk"
"$tmp/engine" --version
"$tmp/engine" --backends | grep -w hip
zstd -f -19 "$tmp/engine" -o engine.zst
sha256sum "$tmp/engine" | cut -d' ' -f1 > engine.sha256
