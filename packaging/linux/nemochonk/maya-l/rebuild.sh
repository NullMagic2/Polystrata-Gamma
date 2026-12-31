#!/usr/bin/env bash
# Build the standalone release backend without pulling any model weights.
set -euo pipefail
cd "$(dirname "$0")"
rev=580ba5b5aeb9c1d21c952ab5e4ce896f2374d0a8
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
archive=${1:-$tmp/maya.tar.gz}
if [[ $# == 0 ]]; then
    curl -fL "https://codeload.github.com/mw00/project-maya/tar.gz/$rev" -o "$archive"
fi
echo "104cc4833e49c5fe072e284d2baaff743489dc3e22009df96ae72138dbdb8b24  $archive" | sha256sum -c -
mkdir "$tmp/src"
tar xzf "$archive" -C "$tmp/src" --strip-components=1
patch -d "$tmp/src" -p1 < gamma.patch
cp sqrt-compat.cpp "$tmp/src/src/nemochonk/"
cmake -S "$tmp/src/tests/nemochonk" -B "$tmp/build" -DMAYA_ENABLE_HIP=ON \
    -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER="${HIPCXX:-/usr/lib/llvm-21/bin/clang++}" \
    -DCMAKE_HIP_COMPILER_ROCM_ROOT="${ROCM_PATH:-/usr}" -DCMAKE_BUILD_TYPE=Release \
    -DNC_VERSION=1.2.48-gamma -DCMAKE_EXE_LINKER_FLAGS=-Wl,--wrap=sqrtf
cmake --build "$tmp/build" --target maya-nemochonk -j "${JOBS:-6}"
strip -o "$tmp/engine" "$tmp/build/maya-nemochonk"
"$tmp/engine" --version
"$tmp/engine" --backends | grep -w hip
zstd -f -19 "$tmp/engine" -o engine.zst
sha256sum "$tmp/engine" | cut -d' ' -f1 > engine.sha256
