# Ubuntu package sources

The desktop and engine at the repository root are the customized Strata v0.2.28 checkout used for this package. The Ubuntu launcher also ships the PolyStrata terminal backend. Its source is pinned in [the PolyStrata repository](https://github.com/simplexai-labs/PolyStrata/tree/461eeedf3863208539302fe731624cfc2dbfd16e).

- The [LoRA patch](patches/gemini-neon-gguf-lora.patch) captures the changes to the previous Gamma source for loading GGUF adapters, applying the GPU kernels, choosing an adapter in the GUI, and testing the settings. The release already includes these changes.
- [control-overlay](control-overlay/) contains files added or modified in the packaged Control 0.1.75.2 distribution. [provenance.json](provenance.json) records the upstream revisions, model component pins, and runtime archive checksums that accompanied the build.
- [build-deb.py](build-deb.py) and [build-latest-deb.py](build-latest-deb.py) are the original assembly recipes. They expect a populated release workspace with the upstream archives, compiled desktop, GPU libraries, and prepared draft weights. The latter recipe uses an existing `work/deb-root` staging tree. For installation from a clean Ubuntu system, use the binary assets in [Releases](https://github.com/NullMagic2/Polystrata-Gamma/releases).
- [debian](debian/) contains the installed package metadata and maintainer scripts. [desktop](desktop/) contains the application entries. The package metadata version comes from the Debian control file.

The desktop development commands are in [app/host/package.json](../../app/host/package.json). To exercise the adapter selection tests from a source checkout with Node.js 24 installed:

```bash
cd app/host
npm ci
node --test tests/lora-adapters.test.mjs
```
