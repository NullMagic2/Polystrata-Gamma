# Polystrata-γ

Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

The NemoChonk Maya-L catalog entry uses Project Maya 1.2.23 with MTP drafting and optional vision. NemoChonk Preview Q4_K_M and Q6_K downloads use the same Maya-L backend with hybrid CPU and GPU processing. Gamma reuses the installed GGUF files. Experimental [NemoChonk support](packaging/linux/nemochonk/README.md) for AMD gfx1100 is available through the model manager.

Polystrata-γ is a fork of [PolyStrata](https://github.com/simplexai-labs/PolyStrata) for running large language models on your Linux desktop. In Studio, you can choose a model, see how much RAM and graphics memory is free, and start a chat. If you already use Strata, Gamma can reuse your local model library.

- **Lightweight Auto mode.** On local models with tool support, Auto starts ordinary chats, including chats with inline pictures, with a small set of tools. It can open a web page, check the current time, run installed programs or load more tools as needed. Manual and Plan keep their permission checks.
- **Local GGUF discovery.** Compatible models already downloaded with Unsloth Studio or stored in the Hugging Face cache appear in the model picker. Gamma uses the existing files in place.
- **NemoChonk vision.** In **Models**, turn on **Read pictures** and reload a compatible model. Gamma reuses the matching projector or downloads it on first use. The encoder releases its temporary GPU buffers after processing an image. Turn the setting off and reload to skip the encoder entirely.
- **NemoChonk chat.** Auto mode offers the same core tools on Studio and standard GGUF downloads. Gamma supplies the native tool format when a GGUF has only a text template. Choose Chat mode for a conversation without tools.
- **Live corrections.** In a local Qwen4 or NemoChonk text chat, type a clarification while a response streams and press **Ctrl+Enter** or click the correction button. Gamma keeps the text already shown and continues the same response. Image and tool requests follow their existing workflows.
- **Token drafting.** Choose a drafting mode in **Models** or **Expert settings**. Depending on the model, format and hardware, you can use DFlash2, MTP or DFly2. A drafter proposes several tokens at a time for the main model to verify, which can speed up generation.
- **Integrated desktop and chat.** Gamma restores the graphical interface that upstream PolyStrata removed. You can open the app, choose a model from your existing Strata library, set aside memory for other apps, and chat in the same window. [Upstream release notes](https://github.com/simplexai-labs/PolyStrata/releases/tag/v0.2.20-poly.1)
- **LoRA adapters.** In **Models**, choose a GGUF adapter trained for your base model and set its strength. The model manager provides an adapter selector across model families. Compatible gfx1100 engines apply the adapter in memory, so you only need one copy of the model on disk. Support depends on the model format and the tensors the adapter changes.
- **Automatic desktop rendering.** Gamma lets WebKit and Mesa select rendering from the system’s EGL/GBM capabilities, including custom kernel drivers. If window startup fails, Gamma retries once with software rendering, smooth scrolling and simpler visual effects. [Rendering and troubleshooting](docs/GAMMA_RENDERING.md).
- **Generation settings.** Use the model’s default temperature or set your own temperature and DRY repetition penalty in **Models** or **Settings → Models**. The sliders move in steps of 0.1. Expand **DRY settings** to adjust the base, allowed repetition and history. Save once to use the settings across local models.

![Polystrata-γ Studio showing an installed Qwen4 model and live VRAM and RAM readings](docs/images/polystrata-gamma-model-manager.png)

## Install on Linux

Download **one** amd64 (x86-64) installer from [Gamma revision 69](https://github.com/NullMagic2/Polystrata-Gamma/releases/tag/v0.2.28-poly.14-69). All three include the [PolyStrata poly.14 engine](https://github.com/simplexai-labs/PolyStrata/releases/tag/v0.2.20-poly.14).

| Distribution | Installer |
| --- | --- |
| Ubuntu 24.04 LTS or 26.04 LTS | `polystrata-gamma_0.2.28+poly.14-69+ubuntu_amd64.deb` |
| Linux Mint 22.3 | `polystrata-gamma_0.2.28+poly.14-69+linuxmint22.3_amd64.deb` |
| Debian 13 | `polystrata-gamma_0.2.28+poly.14-69+debian13_amd64.deb` |

Save the matching installer and `SHA256SUMS` in an empty folder. Open a terminal there and run

```bash
sha256sum --check --ignore-missing SHA256SUMS && sudo apt install ./polystrata-gamma_*.deb
```

The bundled PolyStrata engine supports **gfx1100, gfx1101, gfx1102 and gfx1151**. Gamma’s additional Qwen4 DFlash2, Loop and LoRA engine builds target **gfx1100**, including the Radeon RX 7900 XTX. Install or select your base model in the app.

Open **Polystrata-γ** from Applications. To change the interface language, go to **More → Settings → Appearance → Language**. The 11 choices include **Português (Brasil)** and **Português (Portugal)**.

## What the download contains

The **polystrata-gamma** package contains PolyStrata, its desktop interface, and the software runtimes they need. The GPU runtime, model weights, DFlash2 drafters, Loop adapters and MTP layers are acquired separately for the selected model feature. Enabling a feature and loading the model prepares its pinned resources in `$XDG_DATA_HOME/polystrata/model-resources`, then reuses them on later loads.

The first preparation may download an original checkpoint and convert it to the runtime format. For example, the Qwen4 DFlash2 checkpoint is 790 MB and its prepared drafter is 539 MB. The Qwen3.8 Flash Next checkpoint is 1.21 GB and its prepared drafter is 340 MB.

## Choose a model

The **Models** picker shows installed models and versions. Select one, choose the conversation context and click **Load model** to start chatting.

To build your library, open **Manage models**.

- **Installed models** lets you use local files or remove a model from your library.
- **Hugging Face** lets you search for GGUF models or paste a repository URL. Compare quantizations, memory estimates and compatibility before downloading. You can pause and resume a download.
- **Catalog** lists the supported model families and their versions.

The catalog includes **ThinkingCap Qwen4-35B-A3B** with IQ4_XS, Q4_K_M, Q6_K, Q8_0 and BF16 GGUF versions. ThinkingCap can use its embedded MTP head or the matching Qwen4 DFlash2 drafter. Gamma verifies all three files for the version you choose. If a ThinkingCap download paused at 100%, select **Resume** in **Manage models → Hugging Face**. Gamma checks the files and installs the model in place. [ThinkingCap model card](https://huggingface.co/bottlecapai/ThinkingCap-Qwen4-35B-A3B-GGUF)

## Chat history and power use

In **Settings → Context and memory**, set **Summarize after (tokens)** and **Keep recent history (tokens)** for agent chats. For example, on a 384K window you can summarize at 96,000 tokens and keep the most recent 32,000 tokens alongside the summary. Gamma keeps tool calls with their results and leaves room for the next reply. Leave either field blank for automatic sizing. Switching to a smaller window adjusts the effective limits while preserving your saved targets.

You can still view earlier thinking in saved chats. Gamma leaves it out of follow-up prompts. The agent can search saved memories on demand and receives a limited set of relevant notes.

Under **Settings → Power saving**, choose **Quiet**, **Balanced** or **Maximum performance**. Quiet and Balanced let idle CPU workers sleep sooner on compatible engines. The change applies on the next local model load and leaves system power settings unchanged. Maximum performance keeps the engine defaults.

## Using tools in Auto

For coding tasks the agent uses the system shell. Install the programs you need, such as Python 3, a C or C++ compiler, Rust, gprof or Valgrind. The browser uses a separate profile in an installed Chrome, Edge or Chromium. To select a particular browser executable, set `STRATA_BROWSER_PATH` to its absolute path before starting Gamma. Chat-only mode stays tool-free.

## Memory and storage

In **Models**, choose your conversation length up to the model’s maximum. When **Offload context to RAM** is available, choose how much of that history stays on the GPU. For example, a 384K conversation can keep 32K on the GPU and use RAM for up to 352K more tokens. In Auto, the bundled Qwen4 Poly engine stages long prompt reads on the GPU and uses a block cache backed by RAM beyond 32K tokens. Manual splits keep the placement you select.

**RAM for offloading** sets a shared budget for context and Engram across local models. Automatic limits offloading to 40% of system RAM. You can choose a custom limit up to 90%, and Gamma remembers it.

**Offload Engram to SSD** controls how the engine reads a model’s Engram table. On supported AMD engines, Auto reads rows from SSD as needed and keeps a small, bounded row cache in RAM. On compatible builds, choose the amount to read from disk in 1 GiB steps or select **All** for the entire table. The selector shows how much remains in RAM. The engine manages MoE expert placement separately.

With the standard AMD driver, **Leave room for my work** reserves graphics memory for other applications and sets a free-RAM threshold for the PolyStrata conversation cache. For example, a 24 GiB display card gets 4,915 MiB of default headroom. Your custom limits take priority. The threshold governs cache growth and cannot cap total system memory use.

When your main GPU uses **Slate-XTX 7900**, the driver manages GPU memory protection and iGPU coordination, so PolyStrata allocates the full GPU VRAM (`--vram-reserve-mib 0`) while keeping your host system RAM reservation intact. Gamma keeps the live RAM and VRAM readings visible, and your saved GPU limits return when you switch to another driver. Gamma releases are installed through the system package manager.

## Build on Linux

Run `./build.sh` for the unpacked desktop or `./generate_packages.sh` to build the three installers and their checksums in `packages/`. Run `./clean_source.sh --dry-run` to preview cleanup, then `./clean_source.sh` to remove both outputs. See the [build requirements and offline options](packaging/linux/README.md).

## Explore the project

The [desktop app](app/), [PolyStrata inference engine](upstream/polystrata/engine/), and [Linux packaging sources](packaging/linux/) are available here. The [Gemini Neon GGUF LoRA patch](packaging/linux/gemini-neon-gguf-lora.patch) is already integrated into the source tree.

Polystrata-γ builds on [Strata](https://github.com/Niko1221/Strata) and [PolyStrata](https://github.com/simplexai-labs/PolyStrata). See the [license](LICENSE), [third-party notices](notices/), and [packaging guide](packaging/linux/) for credits and component revisions.
