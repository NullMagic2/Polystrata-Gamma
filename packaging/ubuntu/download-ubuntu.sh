#!/bin/sh
# Download PolyStrata Gamma into the current directory.
set -eu
deb=polystrata_0.2.28+poly.12-11_amd64.deb
base=https://github.com/NullMagic2/Polystrata-Gamma/releases/download/v0.2.28-poly.12-11
digest=560f0a72c65311e280c11359215faa073180accbc8a2727fc35b168af433811f

matches() {
  printf '%s  %s\n' "$digest" "$1" | sha256sum --check --status -
}
if [ -e "$deb" ]; then
  if matches "$deb"; then
    echo "Already verified: $deb"
    exit 0
  fi
  echo "A different file named $deb exists. Choose another download directory." >&2
  exit 1
fi

tmp=$(mktemp "./.$deb.XXXXXX")
trap 'rm -f -- "$tmp"' EXIT
trap 'exit 1' HUP INT TERM
for part in 001 002 003 004; do
  echo "Downloading part $part of 004" >&2
  # Stage each part so an HTTP retry cannot append duplicate data to the package.
  partfile="$tmp.part"
  trap 'rm -f -- "$tmp" "$partfile"' EXIT
  curl --fail --location --silent --show-error --retry 3 --output "$partfile" "$base/$deb.$part"
  cat "$partfile" >> "$tmp"
  rm -f -- "$partfile"
done
if ! matches "$tmp"; then
  echo 'The download failed its SHA-256 check.' >&2
  exit 1
fi
chmod 0644 "$tmp"
ln -- "$tmp" "$deb"
printf 'Verified %s\nInstall with: sudo apt install ./%s\n' "$deb" "$deb"
