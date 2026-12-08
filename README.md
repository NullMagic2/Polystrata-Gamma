# PolyStrata Gamma

Welcome to PolyStrata Gamma. Run a model on your own Ubuntu desktop, choose how much memory to leave for your other apps, and start a chat. If you already use Strata, the model manager can reuse your local library.

## Install on Ubuntu

The desktop package is built for **Ubuntu amd64**. Its Qwen4 GPU extensions target AMD RDNA 3 cards with the **gfx1100** architecture, including the Radeon RX 7900 XTX.

Download [download-ubuntu.sh](https://github.com/NullMagic2/Polystrata-Gamma/releases/download/v0.2.28-poly.12-11/download-ubuntu.sh) from the [Ubuntu release](https://github.com/NullMagic2/Polystrata-Gamma/releases/latest). Open a terminal in the folder where you saved it and run:

```bash
sh download-ubuntu.sh && sudo apt install ./polystrata_0.2.28+poly.12-11_amd64.deb
```

The helper downloads four parts and checks the assembled package against its SHA-256 checksum. You can also download the parts individually and follow the manual instructions on the release page.

Open **PolyStrata** from Applications. In **Models**, choose a model and quantization that fit your computer, then select **Load model**. When the model is ready, open a chat. The model files section shows the library folder PolyStrata is using.

## Make Qwen4 your own

- **Adapters.** To use a GGUF LoRA trained for your Qwen4 base model, choose its folder in the LoRA picker, select the adapter, set its strength, and load the model. Set the strength to zero or select **Off** to return to the base model.
- **Drafting.** For supported Qwen4-35B-A3B GGUF builds, the **Drafting** menu offers MTP and DFlash2. To try the bundled Unsloth Q8_0 MTP weights, select **MTP** with **Loop** set to **Off**.
- **Loop.** Choose **1 Pass** or **2 Passes** to add that many extra passes. On the supported Qwen4 AMD engine, Loop works with DFlash2 or with drafting off.
- **Memory.** **Leave room for my work** keeps headroom for the desktop. Explicit RAM and GPU memory reserves take priority.

## Explore the project

The [desktop app](app/), [inference engine](engine/), and [Ubuntu packaging sources](packaging/ubuntu/) are available here. The [Gemini Neon GGUF LoRA patch](packaging/ubuntu/patches/gemini-neon-gguf-lora.patch) is already integrated into the source tree.

PolyStrata Gamma builds on [Strata](https://github.com/Niko1221/Strata) and [PolyStrata](https://github.com/simplexai-labs/PolyStrata). See the [license](LICENSE), [third-party notices](notices/), and [package provenance](packaging/ubuntu/provenance.json) for credits and component revisions.
