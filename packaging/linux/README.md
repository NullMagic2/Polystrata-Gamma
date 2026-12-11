# Linux desktop package

Build the frontend, then run `python3 packaging/linux/build.py polystrata_0.2.28+poly.12-11_amd64.deb dist`. The checksummed seed supplies the native GUI dependencies. The build overlays the current PolyStrata source and Gamma changes, shares Python between both interfaces, and removes the GPU runtime and all model-resource weights before generating one `polystrata-gamma` installer.

`packaging/ubuntu/model-resources.json` pins the optional DFlash2, Loop and MTP sources. The launcher creates a per-user cache, and the model loader requests only the resources selected for that model. Conversion runs without loading the base model. Canceling preparation waits for its child to exit.

Run `python3 packaging/ubuntu/test-model-resources.py` to check cached downloads and converter cancellation using tiny fixtures. The release workflow also installs the desktop and runs its self-test in each supported distribution.

The engine binary patches are verified against the seed hashes. The PolyStrata source is in `upstream/polystrata/engine`; its HIP binary targets gfx1100, gfx1101, gfx1102 and gfx1151. `relink-engine.py --target strata-poly` sets the Ubuntu 24.04 libm baseline. No model weights are required to build the installer.
