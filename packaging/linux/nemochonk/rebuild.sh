#!/usr/bin/env bash
# Rebuild just the HIP engine from the pinned Project Maya source archive.
set -euo pipefail
cd "$(dirname "$0")"
rev=1b8ae087f146187806072715f0a8a6f9b164c385
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
archive=${1:-$tmp/maya.tar.gz}
if [[ $# == 0 ]]; then
    curl -fL "https://codeload.github.com/merbanan/project-maya/tar.gz/$rev" -o "$archive"
fi
echo "53d8da6fd60c22838d26f4aa8c566af0e01e5e0f8042be37e64f743fa49cee98  $archive" | sha256sum -c -
mkdir "$tmp/src"
tar xzf "$archive" -C "$tmp/src" --strip-components=1
patch -d "$tmp/src" -p1 < gamma.patch
cmake -S "$tmp/src" -B "$tmp/build" -DMAYA_QWEN4MOE_ONLY=ON -DMAYA_ENABLE_CUDA=OFF \
    -DMAYA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DQ4_HIP_ARCHITECTURES=gfx1100 \
    -DCMAKE_HIP_COMPILER="${HIPCXX:-/usr/lib/llvm-21/bin/clang++}" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_HIP_COMPILER_ROCM_ROOT="${ROCM_PATH:-/usr}" -DCMAKE_EXE_LINKER_FLAGS=-Wl,--wrap=sqrtf
cmake --build "$tmp/build" --target maya-nemochonk -j "${JOBS:-6}"
strip -o "$tmp/engine" "$tmp/build/maya-nemochonk"
"$tmp/engine" --version
zstd -f -19 "$tmp/engine" -o engine.zst
sha256sum "$tmp/engine" | cut -d' ' -f1 > engine.sha256
