# Linux packages

The release workflow starts with the checksummed Ubuntu package from the previous Gamma release. It retains the desktop and native dependencies, updates the gfx1100 executables, and puts the Unsloth MTP runtime files in a separate Debian package. Both packages install together with apt and preserve the paths used by the app.

To build on an amd64 Linux host with Node.js 24.12+, Python 3.11+, dpkg-deb and zstd, run these commands from the repository root in a directory with at least 12 GB free.

```bash
(cd app/host && npm ci && npm run typecheck && npm run build)
sh packaging/ubuntu/download-ubuntu.sh
python3 packaging/linux/build.py polystrata_0.2.28+poly.12-11_amd64.deb dist
```

The engine deltas are relative to the exact executable hashes in the seed package's BUILD.json. The executables were relinked with their existing CMake build objects, the Ubuntu 24.04 libm and an origin-relative runtime library path. The embedded help format string was also corrected to match the source. The build checks the input and output SHA-256 hashes before packaging.

The additional `strata-poly.zst` contains the compressed RDNA3 executable for PolyStrata GGUF models. Build the `strata-poly` target from `upstream/polystrata/engine` with HIP enabled for gfx1100, gfx1101, gfx1102 and gfx1151. The in-memory LoRA changes are included. Use `relink-engine.py --target strata-poly` for the Ubuntu 24.04 libm baseline.

The GitHub workflow installs the packages in Ubuntu 24.04, Ubuntu 26.04, Linux Mint 22.3 and Debian 13 environments. It runs the desktop host self-test, starts all three native engine binaries, and verifies the MTP data against the upstream-derived manifest.
