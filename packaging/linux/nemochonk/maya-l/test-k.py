"""Compare greedy CPU and gfx1100 generation on a synthetic K model and a separate MXFP4 head."""
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np

src, engine = sys.argv[1:3]
sys.path.insert(0, str(Path(src) / "tools/nemochonk"))
import make_tiny_gguf as tiny

params, add = tiny.S.make_params, tiny.GGUFWriter.add_tensor
rng = np.random.default_rng(42)


def wide(**kw):
    kw.update(dim=256, hidden_dim=256, moe_intermediate=256, moe_latent=256)
    return params(**kw)


def mixed(writer, name, data, ggml_type=None, ne=None):
    dims = ne or data.shape[::-1]
    if name.startswith("blk.6.") or len(dims) < 2 or dims[0] != 256:
        return add(writer, name, data, ggml_type, ne)
    q6 = "down" in name or name == "output.weight"
    blocks = rng.integers(0, 256, (math.prod(dims)//256, 210 if q6 else 144), dtype=np.uint8)
    if q6:
        blocks[:, 208:] = np.frombuffer(np.float16(0.00004).tobytes(), dtype=np.uint8)
    else:
        blocks[:, :4] = np.frombuffer(np.float16([0.0002, 0.0015]).tobytes(), dtype=np.uint8)
    return add(writer, name, blocks, "Q6_K" if q6 else "Q4_K", dims)


with tempfile.TemporaryDirectory() as folder:
    model, head = Path(folder)/"tiny.gguf", Path(folder)/"draft.gguf"
    with patch.object(tiny.S, "make_params", wide), patch.object(tiny.GGUFWriter, "add_tensor", mixed):
        tiny.write_tiny_gguf(model, seed=1, mtp=True, mtp_sidecar=head)
    reference = None
    for backend in ("cpu", "hip", "hybrid", "staged"):
        for mode in ("off", "mtp"):
            args = [engine, "--serve", "--model", model, "--backend", "cpu" if backend == "cpu" else "hip", "--kv", "f32",
                    "--max-context", "64", "--drafting", mode, "--spec-min-p", "0"]
            if backend != "cpu":
                args += ["--gpu-arch", "gfx1100"]
            if backend in ("hybrid", "staged"):
                args += ["--expert-cache", "1"]
            if backend == "staged":
                args += ["--ram-gb", "0"]
            if mode == "mtp":
                args += ["--mtp", head]
            with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
                lines = []
                for line in p.stdout:
                    lines.append(line)
                    if line.startswith("READY "):
                        p.stdin.write("GEN 10 temperature=0 spec=4 spec_n_min=3 spec_min_p=0 1,2,3,4,5\n")
                        p.stdin.flush()
                    if line.startswith("DONE "):
                        p.stdin.write("QUIT\n")
                        p.stdin.flush()
                        break
                p.wait(timeout=10)
            tokens = [int(s.split()[1]) for s in lines if s.startswith("T ")]
            dp = next((s for s in lines if s.startswith("DP ")), "")
            print(backend, mode, tokens, dp[:140], flush=True)
            assert p.returncode == 0 and len(tokens) == 10, lines[-5:]
            if mode == "mtp":
                assert "ds_offered=" in dp and "ds_kept=0 " not in dp
            if reference is None:
                reference = tokens
            assert tokens == reference
