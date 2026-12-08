# Polystrata-Gamma

Polystrata-Gamma is a fork of [PolyStrata](https://github.com/simplexai-labs/PolyStrata) for running large language models on your Linux desktop.
<br>Among its features, this edition contains:

- **DFlash2 drafting.** Select **DFlash2** in the model manager for supported Qwen4-35B-A3B GGUF models on AMD gfx1100 cards. A smaller model proposes several tokens at once and Qwen4 verifies them together, which can speed up text generation.
- **Integrated desktop and chat.** Gamma restores the graphical interface that upstream PolyStrata removed. You can open the app, choose a model from your existing Strata library, set aside memory for other apps, and chat in the same window. [Upstream release notes](https://github.com/simplexai-labs/PolyStrata/releases/tag/v0.2.20-poly.1)
- **LoRA adapters in the frontend.** In **Models**, choose a GGUF LoRA adapter trained for your Qwen4 base model and set its strength before loading. The app applies the adapter at runtime, so you can switch adapters while keeping a single copy of the base model.

![Polystrata-Gamma model manager showing model selection, GPU settings, and available memory](docs/images/polystrata-gamma-model-manager.png)

## Install on Linux

Choose the release for your **amd64 (x86-64)** desktop.

| Distribution | Download |
| --- | --- |
| Ubuntu 24.04 LTS or 26.04 LTS | [Ubuntu release](https://github.com/NullMagic2/Polystrata-Gamma/releases/tag/v0.2.28-poly.12-12-ubuntu) |
| Linux Mint 22.3 | [Mint release](https://github.com/NullMagic2/Polystrata-Gamma/releases/tag/v0.2.28-poly.12-12-mint) |
| Debian 13 | [Debian release](https://github.com/NullMagic2/Polystrata-Gamma/releases/tag/v0.2.28-poly.12-12-debian) |

Download the desktop package, the Qwen4 MTP data package, and `SHA256SUMS` from your release page. Open a terminal in the download folder and run

```bash
sha256sum -c SHA256SUMS && sudo apt install ./polystrata_0.2.28+poly.12-12_amd64.deb ./polystrata-qwen4-mtp_0.2.28+poly.12-12_all.deb
```

The Qwen4 GPU extensions target AMD RDNA 3 cards with the **gfx1100** architecture, including the Radeon RX 7900 XTX. Install or select your base model in the app.

Open **PolyStrata** from Applications. In **Models**, choose a model and quantization that fit your computer, then select **Load model**. When the model is ready, open a chat. The model files section shows the library folder PolyStrata is using.

## Make Qwen4 your own

- **Adapters.** To use a GGUF LoRA trained for your Qwen4 base model, choose its folder in the LoRA picker, select the adapter, set its strength, and load the model. Set the strength to zero or select **Off** to return to the base model.
- **Drafting.** For supported Qwen4-35B-A3B GGUF builds, the **Drafting** menu offers MTP and DFlash2. To try the bundled Unsloth Q8_0 MTP weights, select **MTP** with **Loop** set to **Off**.
- **Loop.** Choose **1 Pass** or **2 Passes** to add that many extra passes. On the supported Qwen4 AMD engine, Loop works with DFlash2 or with drafting off.
- **Memory.** **Leave room for my work** keeps headroom for the desktop. Explicit RAM and GPU memory reserves take priority.

## Explore the project

The [desktop app](app/), [inference engine](engine/), and [Linux packaging sources](packaging/linux/) are available here. The [Gemini Neon GGUF LoRA patch](packaging/ubuntu/patches/gemini-neon-gguf-lora.patch) is already integrated into the source tree.

Polystrata-Gamma builds on [Strata](https://github.com/Niko1221/Strata) and [PolyStrata](https://github.com/simplexai-labs/PolyStrata). See the [license](LICENSE), [third-party notices](notices/), and [package provenance](packaging/ubuntu/provenance.json) for credits and component revisions.
