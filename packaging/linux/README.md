# Linux desktop package

Run the scripts from the project root on x86-64 Linux. Use Node.js 24 with npm, Python 3.11 or newer, a C compiler with development headers, dpkg-deb with zstd support, zstd, curl, flock and GNU coreutils. Allow about 10 GiB of free space for a first build.

| Command | Result |
| --- | --- |
| `./build.sh` | Type-checks and builds the interface, compiles the memory guard and assembles the unpacked Linux desktop in `build-gamma/`. |
| `./generate_packages.sh` | Rebuilds from the current checkout and writes the versioned amd64 installer and `SHA256SUMS` to `packages/`. |
| `./clean_source.sh --dry-run` | Lists the build and release outputs that cleanup will remove. |
| `./clean_source.sh` | Removes the managed desktop tree, interrupted staging directories, generated installer and checksum file. Keeps unrelated files in `packages/`, dependencies and the cached base package. |

Each build command works on its own. The release uses the version in `packaging/linux/build.py`. The same installer serves Ubuntu, Linux Mint and Debian. To verify it, run `(cd packages && sha256sum -c SHA256SUMS)`. Neither command installs the app, changes the revision or publishes to GitHub.

If `app/host/node_modules` is missing, the scripts run `npm ci`. They reuse existing dependencies, including linked directories. The first build downloads the pinned base package (about 2.5 GiB) to `.gamma-cache/` unless it is already in the project root. Both commands also accept `--seed /path/to/polystrata_0.2.28+poly.12-11_amd64.deb`. The packager verifies its SHA-256 before extraction.

The checksummed seed supplies the native GUI dependencies. The build overlays the current PolyStrata source and Gamma changes, shares Python between both interfaces, and removes the GPU runtime and all model-resource weights before generating one `polystrata-gamma` installer.

`packaging/linux/model-resources.json` pins the optional DFlash2, Loop and MTP sources. The launcher creates a per-user cache, and the model loader requests only the resources selected for that model. Conversion runs without loading the base model. Canceling preparation waits for its child to exit.

Run `python3 packaging/linux/test-model-resources.py` and `python3 packaging/linux/test-memory-guard.py` to check cached downloads, converter cancellation, and HIP memory-guard accounting using tiny fixtures. The release workflow also installs the desktop and runs its self-test in each supported distribution.

The engine binary patches are verified against the seed hashes. The PolyStrata source is in `upstream/polystrata/engine`; its HIP binary targets gfx1100, gfx1101, gfx1102 and gfx1151. `relink-engine.py --target strata-poly` sets the Ubuntu 24.04 libm baseline. No model weights are required to build the installer.

## Native GUI previews

Run `polystrata-preview -- ./program` for a foreground application. Inspect the resulting PNG with `read_image`. Use `--wait 3 --timeout 30` before `--` for a slow first paint.

The preview launches a private X11 display and session bus. GDK reads the window in physical pixels independently of the program's display scale. If the readback is blank or unavailable, the helper tries ImageMagick import, scrot and FFmpeg in that order when installed. It crops the private framebuffer to the visible windows and removes intermediate files. Use `--capture gdk` or `--capture cli` to test a particular path. The helper has no reason to connect to the user's desktop or request a desktop-wide screenshot.
