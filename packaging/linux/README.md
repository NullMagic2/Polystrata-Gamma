# Linux desktop package

Run the scripts from the project root on x86-64 Linux. Use Node.js 24 with npm, Python 3.11 or newer, a C compiler with development headers, dpkg-deb with zstd support, zstd, curl, flock and GNU coreutils. Allow about 10 GiB of free space for a first build.

| Command | Result |
| --- | --- |
| `./build.sh` | Type-checks and builds the interface, compiles the memory guard and assembles the unpacked Linux desktop in `build-gamma/`. |
| `./generate_packages.sh` | Rebuilds from the current checkout and writes three versioned amd64 installers and `SHA256SUMS` to `packages/`. |
| `./clean_source.sh --dry-run` | Lists the build and release outputs that cleanup will remove. |
| `./clean_source.sh` | Removes the managed desktop tree, interrupted staging directories, generated installers and checksum file. Keeps unrelated files in `packages/`, dependencies and the cached base package. |

Each build command works on its own. The release uses the version in `packaging/linux/distro_packages.py`. Ubuntu, Linux Mint and Debian have separate version suffixes and share the package name `polystrata-gamma` so an existing installation can upgrade in place. To verify it, run `(cd packages && sha256sum -c SHA256SUMS)`. Neither command installs the app, changes the revision or publishes to GitHub.

If `app/host/node_modules` is missing, the scripts run `npm ci`. They reuse existing dependencies, including linked directories. The first build downloads the pinned base package (about 2.5 GiB) to `.gamma-cache/` unless it is already in the project root. Both commands also accept `--seed /path/to/polystrata_0.2.28+poly.12-11_amd64.deb`. The packager verifies its SHA-256 before extraction.

The checksummed seed supplies the native GUI dependencies. The build overlays the current PolyStrata source and Gamma changes, shares Python between both interfaces, and removes the GPU runtime and all model-resource weights before packaging each target.

The Linux window launcher is stored in `packaging/linux/desktop.zst`. After changing the Rust shell, run `cargo build --release --locked --manifest-path app/desktop/src-tauri/Cargo.toml`, compress the resulting `strata-desktop` executable with `zstd -19 -f -o packaging/linux/desktop.zst`, and set `DESKTOP_SHA` in `packaging/linux/build.py` to the SHA-256 of the uncompressed executable.

Local builds use the host compiler and dpkg-deb. For published builds, the workflow compiles the memory guard and runs dpkg-deb inside the Ubuntu 24.04, Linux Mint 22.3 and Debian 13 images. The GUI and engine binaries are shared. APT resolves the declared dependencies from the installed distribution. The workflow tests each package in a fresh container, including a second test on Ubuntu 26.04 for the Ubuntu package, before publishing a single release. These checks cover installation, loading the memory guard and starting the application host. They do not exercise a real desktop or GPU inference.

`packaging/linux/model-resources.json` pins the optional DFlash2, Loop and MTP sources. The launcher creates a per-user cache, and the model loader requests only the resources selected for that model. Conversion runs without loading the base model. Canceling preparation waits for its child to exit.

Run `python3 packaging/linux/test-model-resources.py` and `python3 packaging/linux/test-memory-guard.py` to check cached downloads, converter cancellation, and HIP memory-guard accounting using tiny fixtures. The release workflow also installs the desktop and runs its self-test in each supported distribution.

The engine binary patches are verified against the seed hashes. The PolyStrata source is in `upstream/polystrata/engine`; its HIP binary targets gfx1100, gfx1101, gfx1102 and gfx1151. `relink-engine.py --target strata-poly` sets the Ubuntu 24.04 libm baseline. No model weights are required to build the installer.

## Native GUI previews

Run `polystrata-preview -- ./program` for a foreground application. Inspect the resulting PNG with `read_image`. Use `--wait 3 --timeout 30` before `--` for a slow first paint.

The preview launches a private X11 display and session bus. GDK reads the window in physical pixels independently of the program's display scale. If the readback is blank or unavailable, the helper tries ImageMagick import, scrot and FFmpeg in that order when installed. It crops the private framebuffer to the visible windows and removes intermediate files. Use `--capture gdk` or `--capture cli` to test a particular path. The helper has no reason to connect to the user's desktop or request a desktop-wide screenshot.

### Flash Next expert adapters on AMD

For a native Flash Next GGUF on gfx1100, choose the adapter under **LoRA adapter** before loading the model. To remove its effects, unload the model, choose **Off** and reload. Gamma leaves the base weights unchanged. A scale of zero also disables the adapter.

The bundled `strata-flash-next` uses the root `engine/` sources. The loader accepts routed `ffn_down_exps` A and B tensors with the model's expert count. The CPU and GPU each apply the update to their own expert outputs before routing weights are applied. Adapted prompt layers use the FP16 expert path, which can take more time and scratch space. Peer and remote expert caches, folded down weights and nibble-converted slots are unsupported for these updates.

For a GPU-free regression test on Linux after a HIP build, set `build` to the CMake build directory and run from the repository root with the HIP libraries on the loader path.

```sh
c++ -std=c++20 -Iengine/include -Iengine/third_party/ggml engine/tests/hip/routed_lora.cpp \
  "$build/CMakeFiles/strata_kernels.dir/src/kernels/cuda/gguf_lora.cu.o" \
  -Wl,--wrap=hipMalloc,--wrap=hipFree,--wrap=hipGetDevice,--wrap=hipSetDevice,--wrap=hipMemcpy,--wrap=hipblasCreate \
  -lhipblas -lamdhip64 -o "$build/routed-lora-test"
"$build/routed-lora-test" "$build/routed-lora-fixture.gguf"
```
