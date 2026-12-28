"""Gamma adapter for Meta Muse Glimmer 1.5 GGUF models on strata-poly (delegates to generalized poly_gguf)."""
from __future__ import annotations

import poly_gguf

FAMILIES = ("muse-glimmer",)


def engine(root):
    return poly_gguf.engine(root)


def prepare(root, install, hw, args, runtime):
    if args.get("family") not in FAMILIES:
        raise ValueError(f"Unsupported Muse Glimmer family: {args.get('family')}")
    return poly_gguf.prepare(root, install, hw, args, runtime)
