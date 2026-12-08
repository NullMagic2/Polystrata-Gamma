# Qwen4 DFlash2 integration

Base: Strata v0.2.28, e654c31512de7dce66cd767c210ffb28d8e26fb9.

Requested upstream PR #8605: 5a3a67a62a2465541fcafd251ac6d3b33451184b (MoFaye).
Prerequisite/superset PR #7927: 7eb708d46c86da4aa6c6413ebc1ea621cf69ae44,
c7fa60f1401f61443923d7835a6fec889772b090, f07b03f4704e725cae695115e5400d3afb6d0309 (ferstar).
The current #7927 series already contains equivalent dynamic HIP WMMA/scalar attention
query-group, key-head and merge strides, dynamic convolution dimensions, and dynamic
ring-log dimensions from #8605. Applied the superset once, preserving its causal mask,
geometry validation, prompt block-input taps, stream ordering and rebuild fixes.
All three downloaded PR patches are retained beside this record, including #7797
(9ebb780e29a35106be4387cdaf075de3d1f33445), which #7927 incorporates.

Local changes: expose the Qwen4 regression target on HIP; exercise scalar/WMMA variants;
allow HIP in Qwen4 Control drafting; remove MTP options and prevent the family sidecar
from being re-added; expose opt-in bundled Qwen4 GGUF DFlash2 in the existing GUI;
keep stock engine/defaults for other choices and preserve explicit memory limits.

Draft checkpoint: RadixArk/Qwen4-35B-A3B-Dflash2,
revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8, Apache-2.0.
Quantized using upstream dflash2_pack.py (Q8 matrices, BF16 selector, 81 tensors).
No target-model weights downloaded or changed.


## PolyStrata revision 8: Loop with DFlash2

The bundled gfx1100 engine supports opt-in two-pass Loop with the DFlash2 drafter. The adapter is the Apache-2.0 upstream file, SHA256 072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2. Source: https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata . Only this packaged engine opts in; the upstream support table is unchanged.

Drafter histories are cleared whenever the target Loop cache key changes, and block-input decode taps now explicitly select the final pass, matching prefill. Control retains DFlash2 spec width while suppressing the separate MTP sidecar. The GUI offers DFlash2/Off with Loop. Thinking Off retains upstream single-pass bypass. MTP plus Loop and multi-card/multi-request combined execution remain unvalidated and blocked.

Validation includes 362 host Loop checks; actual two-pass generation, draft acceptance/rejection, longer prompts, parked conversation restoration, and 2→1→2 pass switching on RX 7900 XTX. Full app launches exercise standard Unsloth and SC117 IQ4_XS with explicit 32 GiB RAM and 6 GiB VRAM reserves. This establishes tested operation, not bitwise equivalence or a general quality/speed improvement.
