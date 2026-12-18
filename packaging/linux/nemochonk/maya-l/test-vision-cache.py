"""Run with the pinned Maya source tree and the unpacked Gamma engine, on CPU."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

src, engine = sys.argv[1:3]
sys.path.insert(0, str(Path(src) / "tests/nemochonk"))
import test_vision as vision


def run(mode, pictures):
    args = [engine, "--serve", "--model", model, "--mmproj", projector, "--backend", "cpu",
            "--max-context", "128", "--drafting", mode, "--spec-min-p", "0"]
    flags = "spec=1" if mode == "off" else "spec=4 spec_mtp=1"
    tokens, answers = [], []
    with tempfile.TemporaryFile(mode="w+") as log, subprocess.Popen(
        args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
        env=dict(os.environ, MAYA_Q4_SLOT_KEEP="0", MAYA_Q4_SNAPSHOTS="8"),
    ) as proc:
        for line in proc.stdout:
            if line.startswith("T "):
                tokens.append(int(line.split()[1]))
            if line.startswith("DONE "):
                answers.append(tokens)
                tokens = []
            if line.startswith(("READY ", "DONE ")):
                if len(answers) == len(pictures):
                    print("QUIT", file=proc.stdin, flush=True)
                    break
                pic = pictures[len(answers)]
                print(f"GENI 8 temperature=0 {flags} {pic} {ids}", file=proc.stdin, flush=True)
            if line.startswith(("ERR ", "REFUSED ")):
                proc.kill()
                raise RuntimeError(line)
        assert proc.wait(timeout=15) == 0
        log.seek(0)
        reused = [int(n) for n in re.findall(r"prompt \d+ tokens \((\d+) reused", log.read())]
    assert len(answers) == len(pictures) and all(answers)
    return answers, reused


with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    model, projector = root / "tiny.gguf", root / "projector.gguf"
    vision.make_tiny_gguf.write_tiny_gguf(model, seed=0, mtp=True)
    vision.write_tiny_mmproj(projector, n_out=16)
    green, red = root / "green.mmi1", root / "red.mmi1"
    for path, color in [(green, (0, 255, 0)), (red, (255, 0, 0))]:
        vision.write_mmi1(path, [(2, np.full((16, 24, 3), color, dtype=np.uint8))])
    ids = "1,3,10,10,10,12,10,10,10,13,5,6,4"
    for drafting in ["off", "mtp"]:
        warm, counts = run(drafting, [green, green, red, green])
        cold, _ = run(drafting, [red])
        assert counts == [0, 12, 2, 2], counts
        assert warm[0] == warm[1] == warm[3] != warm[2] == cold[0]
        print(drafting, "OK", counts)
