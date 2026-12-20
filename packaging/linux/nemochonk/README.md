# NemoChonk Nano 95B A7B on AMD gfx1100

Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

Gamma uses the experimental HIP backend from [Project Maya PR 1827](https://github.com/mw00/project-maya/pull/1827), pinned to 1b8ae087f146187806072715f0a8a6f9b164c385. The stripped engine shares Gamma’s existing ROCm runtime. The GGUF file stays in its download directory. Only the tokenizer and launch metadata are extracted. The engine maps weights from disk and keeps a subset of experts in VRAM.

For **Maya-L MXFP4**, choose the separate Maya-L entry in the catalog or use [the publisher’s repository](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF). The installer retrieves two shards (60 GB) and the matching projector (3.34 GB). Choose Auto, MTP or Off under Drafting. Auto enables MTP and lookup drafting. Vision can be disabled before loading. This build uses the standalone [Project Maya 1.2.23](https://github.com/mw00/project-maya/releases/tag/v1.2.23) engine, with its own built-in projector support. The same release backend includes Gamma’s Q4_K and Q6_K HIP kernels. Rebuild it with `maya-l/rebuild.sh`. The script verifies its source archive and builds for gfx1100. The server image processor comes from the same revision, adapted for Gamma’s file cleanup and image input.

For **vision on UD-Q4_K_XL, UD-Q8_K_XL, Q4_K and Q6_K**, enable image reading in Models and reload. Gamma verifies and reuses Unsloth’s `mmproj-F16.gguf` beside the shards or one folder above them, including Studio snapshots. If missing, it downloads one shared 3.34 GB projector on first use. Disabling image reading skips both the download and the encoder. Maya-L MXFP4 keeps its own BF16 projector.

For **NemoChonk Preview UD-Q4_K_XL, UD-Q8_K_XL, Q4_K_M and Q6_K** on one gfx1100 GPU, keep your installed GGUF shards. Choose **Models → Drafting → MTP** and load the model. Gamma retrieves a 1.88 GB range from the pinned Maya-L second shard, builds a shared external GGUF head and checks its geometry with Maya. Auto reuses a downloaded head. Off skips the head. The model files and the separate Maya-L installation are independent. For a synthetic CPU and GPU comparison, run `python3 maya-l/test-k.py PATH_TO_EXTRACTED_MAYA_SOURCE PATH_TO_ENGINE` with NumPy installed. The test covers GPU-resident, hybrid, mixed RAM/SSD and staged routed experts, with and without the external head. Run it on an idle GPU. Use `--cpu-only` when the GPU is in use.

### Hybrid expert scheduling

Gamma adapts [Strata’s resident-first scheduling](https://github.com/Niko1221/Strata/commit/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2) for the Maya-L GGUF engine. It queues GPU work before building the CPU expert pointer lists. The hybrid path counts expert hits during routing and reuses the same IDs for SSD reads. It also adopts [Strata’s bounded spin wait](https://github.com/Niko1221/Strata/commit/70cb1dd8d8af7c15cb5eca30660d1498a1204c59) and [affinity-aware loading](https://github.com/Niko1221/Strata/commit/ffb5620f0512bcc8ca574b7c9519b6e1c67804a9).

To test the worker pool and loader on Linux, set `src` to a copy of the pinned Maya checkout with `maya-l/gamma.patch` applied. Run these commands from this directory.

```sh
c++ -O2 -std=c++17 -pthread -I"$src/src/nemochonk" maya-l/test-workers.cpp "$src/src/nemochonk/nc_threads.cpp" -o "$src/test-workers"
"$src/test-workers"
```


On a single-socket system, Maya-L can read experts outside VRAM directly from the memory-mapped GGUF files. The CPU processes these experts while the GPU handles resident experts. Gamma lets Maya-L choose the RAM budget even when Slate or split files prevent registering the entire model with HIP. In the engine startup log, check the expert counts under VRAM, RAM and SSD to see the chosen placement.

**Tool calling.** Auto mode sends NemoChonk a small set of tools. The model can request more through `load_tools`. Gamma reads native `[TOOL_CALLS]name[ARGS]{...}` replies and returns results in call order. On GGUFs with a text-only template, Gamma supplies the missing tool sections in memory. The original template stays on disk. Chat mode keeps tools off.

For **other quantizations** use **Models → Manage models → Hugging Face** or **Catalog**. Start with Q3_K_M at the default 32K context. This is experimental, single-GPU text chat. These builds do not advertise a projector, drafter or LoRA adapter. On Slate, for multi-file downloads or with limited host memory, Gamma stages expert transfers to avoid pinning the whole file. This can reduce throughput. The model's 1M training limit does not imply it fits in memory. The manager identifies additional NemoChonk GGUFs by architecture and lists them as likely compatible. It checks each file against the publisher’s SHA-256, then runs the engine’s layout check before installation. Exact catalog matches retain their verified status. The HIP expert kernels also dispatch the shared IQ1, IQ2 and IQ3 decoders.

On the staged path, single-token decoding uses the GPU sparse expert kernels with the existing VRAM cache. The direct-transfer buffer is omitted so its space can hold more experts. Set NC_DEVROUTE=0 to compare with the grouped path. For a cold GPU prompt of at most one chunk, the server keeps the final retry checkpoint and skips automatic interior checkpoints. Explicit checkpoint requests are honored. Editing an earlier turn in a short prompt may require reading more of it again.

To reproduce the engine, run ./rebuild.sh from this directory on Ubuntu 26.04 with CMake, LLVM 21, HIP development files, curl, GNU patch, binutils and zstd. An optional local tarball path skips the source download. The script verifies the source archive, applies gamma.patch and builds only the required target. Review changes to engine.sha256 before packaging. The patch adds --check-model for structural validation without a GPU, uses unaligned-safe Q3 reads and links sqrtf using the baseline x86-64 libm ABI. The Tekken pre-tokenizer pattern also comes from Project Maya. See LICENSE and LICENSE.qwen4moe.
