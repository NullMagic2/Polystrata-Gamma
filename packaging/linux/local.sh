# Shared by the three Linux build scripts at the repository root.
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
linux="$root/packaging/linux"
desktop="$root/build-gamma"
packages="$root/packages"
seed_name=polystrata_0.2.28+poly.12-11_amd64.deb

fail() { echo "$*" >&2; exit 1; }

# Lock the directory itself so cleaning cannot race a build.
exec 9<"$root"
flock -n 9 || fail "Another Gamma build or cleanup is running."

check_desktop() {
    [[ ! -L $desktop ]] || fail "Refusing linked output: $desktop"
    if [[ -e $desktop ]]; then
        [[ -f $desktop/.gamma-build && ! -L $desktop/.gamma-build ]] ||
            fail "Unrecognized build directory: $desktop"
    fi
}

# Track the specific installers we wrote, even across a version change.
check_packages() {
    previous=()
    [[ ! -L $packages ]] || fail "Refusing linked output: $packages"
    [[ -e $packages ]] || return 0
    [[ -d $packages ]] || fail "Expected a directory: $packages"
    local marker="$packages/.gamma-package"
    [[ ! -L $marker ]] || fail "Refusing linked package marker."
    [[ -f $marker ]] || return 0
    mapfile -t previous < "$marker"
    local name
    for name in "${previous[@]}"; do
        [[ $name =~ ^polystrata-gamma_[0-9A-Za-z.+~-]+_amd64\.deb$ ]] ||
            fail "Invalid package marker: $marker"
    done
}

build_gamma() {
    local mode=$1 seed="$root/$seed_name"
    shift
    local -a options=()
    if [[ $mode == unpacked ]]; then options+=(--unpacked); fi
    case ${1:-} in
        -h|--help)
            echo "Usage: $0 [--seed PATH]"
            echo "Uses $seed_name in the project root or downloads a verified copy to .gamma-cache/."
            exit 0 ;;
        --seed) [[ $# == 2 ]] || fail "Expected --seed PATH"
            seed=$2
            [[ -f $seed ]] || fail "Missing seed package: $seed" ;;
        *) [[ $# == 0 ]] || fail "Usage: $0 [--seed PATH]" ;;
    esac
    [[ $(uname -sm) == "Linux x86_64" ]] || fail "Requires Linux x86-64."
    local tool
    for tool in node python3 dpkg-deb cc zstd sha256sum; do
        command -v "$tool" >/dev/null || fail "Missing build tool: $tool"
    done
    python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' || fail "Requires Python 3.11 or later."
    stage=$(mktemp -d "$root/.gamma-stage.XXXXXXXX")
    trap 'rm -rf -- "$stage"' EXIT
    touch "$stage/.gamma-stage"
    (
        cd "$root/app/host"
        if [[ ! -e node_modules && ! -L node_modules ]]; then
            command -v npm >/dev/null || fail "Install npm to set up the frontend dependencies."
            npm ci --include=dev
        fi
        [[ -f node_modules/typescript/bin/tsc && -f node_modules/vite/bin/vite.js ]] ||
            fail "Incomplete app/host/node_modules. Check the dependencies before rebuilding."
        node node_modules/typescript/bin/tsc --noEmit
        node node_modules/vite/bin/vite.js build --outDir "$stage/ui"
    )
    if [[ ! -f $seed ]]; then
        local cache="$root/.gamma-cache"
        [[ ! -L $cache ]] || fail "Refusing linked cache: $cache"
        mkdir -p -- "$cache"
        seed="$cache/$seed_name"
        if [[ ! -f $seed ]]; then
            command -v curl >/dev/null || fail "Install curl or pass --seed PATH."
            (cd "$cache" && sh "$linux/download-ubuntu.sh")
        fi
    fi
    python3 -B "$linux/build.py" "$seed" "$stage/output" --ui-dist "$stage/ui" "${options[@]}"
}
