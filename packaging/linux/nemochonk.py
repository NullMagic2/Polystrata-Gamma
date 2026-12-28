"""Gamma adapter for the pinned Maya gfx1100 engines. The Hub owns the GGUF files."""
import json
import os
import re
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

FAMILIES = json.loads(Path(__file__).with_suffix(".json").read_text())
NOTICE = "Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya"
MAYA_L_TOKEN_EMBD_TYPES = frozenset({0, 8, 12, 14, 30})
MAYA_L_MATRIX_TYPES = frozenset({0, 8, 10, 11, 12, 14, 16, 17, 18, 21, 22, 23, 30, 39})
MAYA_L_EXPERT_TYPES = frozenset({10, 11, 12, 14, 16, 17, 18, 21, 22, 23, 39})
MAYA_L_SCALAR_TYPES = frozenset({0, 1, 8, 10, 11, 12, 14, 16, 17, 18, 21, 22, 23, 30, 39})
_GGUF_SCALAR_WIDTHS = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def inspect_maya_l_gguf(files):
    """Inspect GGUF tensor directories (never weights) to detect Maya-L 1.2.45-gamma layouts and embedded MTP blocks."""
    saw_experts = False
    has_mtp = False
    try:
        for path in files:
            with Path(path).open("rb") as f:
                head = f.read(24)
                if len(head) < 24 or head[:4] != b"GGUF":
                    return False, False
                version, n_tensors, n_kv = struct.unpack("<IQQ", head[4:])
                if version not in (2, 3) or n_tensors == 0 or n_tensors > 2_000_000 or n_kv > 100_000:
                    return False, False

                def read_exact(n):
                    buf = f.read(n)
                    if len(buf) != n:
                        raise ValueError("Truncated GGUF header")
                    return buf

                def skip_value(vtype, depth=0):
                    if vtype == 8:
                        (slen,) = struct.unpack("<Q", read_exact(8))
                        f.seek(slen, os.SEEK_CUR)
                    elif vtype == 9:
                        if depth > 4:
                            raise ValueError("Nested GGUF array")
                        elem, count = struct.unpack("<IQ", read_exact(12))
                        w = _GGUF_SCALAR_WIDTHS.get(elem)
                        if w:
                            f.seek(w * count, os.SEEK_CUR)
                        else:
                            for _ in range(count):
                                skip_value(elem, depth + 1)
                    else:
                        w = _GGUF_SCALAR_WIDTHS.get(vtype)
                        if not w:
                            raise ValueError("Unknown GGUF metadata type")
                        f.seek(w, os.SEEK_CUR)

                for _ in range(n_kv):
                    (klen,) = struct.unpack("<Q", read_exact(8))
                    key = read_exact(klen).decode("utf-8", errors="replace")
                    (vtype,) = struct.unpack("<I", read_exact(4))
                    if key == "general.architecture" and vtype == 8:
                        (slen,) = struct.unpack("<Q", read_exact(8))
                        arch = read_exact(slen).decode("utf-8", errors="replace")
                        if arch != "nemochonk":
                            return False, False
                    else:
                        skip_value(vtype)

                for _ in range(n_tensors):
                    (nlen,) = struct.unpack("<Q", read_exact(8))
                    tname = read_exact(nlen).decode("utf-8", errors="replace")
                    (ndims,) = struct.unpack("<I", read_exact(4))
                    if not 1 <= ndims <= 4:
                        return False, False
                    dims = struct.unpack(f"<{ndims}Q", read_exact(8 * ndims))
                    rank = max((i + 1 for i, d in enumerate(dims) if d > 1), default=1)
                    ttype, _ = struct.unpack("<IQ", read_exact(12))
                    if (tname == "mtp_norm.weight" or ".nextn." in tname
                            or tname.startswith(("blk.40.", "mtp_layers.", "mtp.", "nextn."))):
                        has_mtp = True
                    if tname == "token_embd.weight":
                        if ttype not in MAYA_L_TOKEN_EMBD_TYPES:
                            return False, False
                    elif tname.endswith(("ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_exps.weight",
                                         "routed_expert_up_proj.weight", "routed_expert_down_proj.weight")):
                        if ttype not in MAYA_L_EXPERT_TYPES:
                            return False, False
                        saw_experts = True
                    elif rank >= 2:
                        if ttype not in MAYA_L_MATRIX_TYPES:
                            return False, False
                    else:
                        if ttype not in MAYA_L_SCALAR_TYPES:
                            return False, False
        return saw_experts, has_mtp
    except Exception:
        return False, False


def is_maya_l_gguf(files):
    return inspect_maya_l_gguf(files)[0]


def cards(hw):
    return [g["index"] for g in hw.get("gpus", []) if g.get("usable") is not False
            and g.get("vendor", "amd") == "amd" and str(g.get("arch", "")).split(":")[0] == "gfx1100"]


def engine(root, family):
    directory = root / "engine-poly"
    if family == "nemochonk-maya":
        directory /= "maya-l"
    return directory / "maya-nemochonk"


def catalog(root, install, hw):
    if not cards(hw):
        return
    for family, spec in FAMILIES.items():
        if not engine(root, family).is_file():
            continue
        maya = family == "nemochonk-maya"
        sizes = []
        for quant, parts in spec["builds"].items():
            tag = family + "-" + quant.lower()
            files = [dict(rfilename=name, size=size, lfs={"sha256": sha}) for name, size, sha in parts]
            hub = dict(repo=spec["repo"], revision=spec["revision"], arch="nemochonk", siblings=files)
            total = sum(f["size"] for f in files)
            if maya:
                path, size, sha = spec["projector"]
                hub["projector"] = dict(rfilename=path, size=size, lfs={"sha256": sha})
                total += size
            embedded = maya or (quant in ("Q4_K_M", "Q6_K") and engine(root, "nemochonk-maya").is_file())
            sizes.append(dict(model=quant, id=tag, about=quant, experimental=True, images=embedded,
                              polyDraft="mtp" if embedded else "none",
                              **({"imagesCapable": True} if embedded else {}),
                              installed=(install / f"strata-{tag}.json").is_file(), polyEngine=True,
                              download_gb=total / 1e9,
                              memory_gb=sum(f["size"] for f in files) / 2**30 + 1, polyHub=hub))
        yield dict(family=family, title=spec["title"], about=NOTICE, experimental=True, images=any(s["images"] for s in sizes), sizes=sizes)


def prepare(root, install, hw, args, runtime):
    family, quant = args["family"], args["model"]
    spec = FAMILIES[family]
    studio = family == "nemochonk" and bool(re.fullmatch(r"studio-[0-9a-f]{16}", quant))
    local_import = family == "nemochonk" and bool(re.fullmatch(r"local-[0-9a-f]{16}", quant))
    custom = studio or local_import or (family == "nemochonk" and bool(re.fullmatch(r"hf-[0-9a-f]{16}", quant)))
    parts = [] if custom else spec["builds"][quant]
    maya = family == "nemochonk-maya"
    tag = family + "-" + quant.lower()
    gpus = cards(hw)
    if not gpus or args.get("backend") not in (None, "hip"):
        raise ValueError("NemoChonk requires an AMD gfx1100 GPU.")
    gpu = args.get("gpu", gpus[0])
    if gpu not in gpus:
        raise ValueError("Select one gfx1100 GPU for NemoChonk.")
    context = int(args.get("context", 32768))
    if not 1024 <= context <= 1048576:
        raise ValueError("Invalid NemoChonk context length.")
    if not args.get("confirm"):
        total = sum(p[1] for p in parts) + (spec["projector"][1] if maya else 0)
        return {"summary": spec["title"] + " " + quant, "download_gb": total / 1e9}
    if not args.get("gguf_dir"):
        raise ValueError("Download this build from Hugging Face in the model manager.")
    source = Path(args["gguf_dir"])
    if studio or source.is_file():
        # Resolve the directory, never the shard names. Hugging Face uses a
        # symlink per shard and may keep other quantizations beside them.
        folder = source.parent.resolve(strict=True)
        split = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", source.name, re.I)
        if split:
            count = int(split[3])
            if not 1 <= count <= 1024:
                raise ValueError("Invalid split NemoChonk model file.")
            files = [folder / f"{split[1]}-{i:05d}-of-{count:05d}.gguf" for i in range(1, count + 1)]
        else:
            if source.suffix.lower() != ".gguf":
                raise ValueError("Invalid NemoChonk model file.")
            files = [folder / source.name]
    else:
        folder = source.resolve(strict=True)
        # Each Hub transfer owns one folder. Gamma has already hashed all parts.
        if custom:
            files = sorted(p for p in folder.iterdir() if p.suffix.lower() == ".gguf"
                           and not p.name.lower().startswith(("mmproj-", "mtp-")))
        else:
            files = [folder / Path(name).name for name, _, _ in parts]
    if not files or any((not studio and not local_import and p.is_symlink()) or not p.is_file() for p in files):
        raise ValueError("Missing or incomplete model files.")
    for file, (_, size, _) in zip(files, parts):
        if file.stat().st_size != size:
            raise ValueError(f"Missing or incomplete model file: {file.name}")
    first = files[0]
    maya_l_ok, builtin_mtp = inspect_maya_l_gguf(files)
    k_quant = bool(re.search(r"(?:^|[-_.])Q(?:4_K(?:_[MS])?|6_K)(?:[.-]|$)", first.name, re.I))
    # Unsloth UD-Q4/Q8_K_XL and any Maya-L-compatible IQ/K/MXFP4 build (e.g. APEX-Quality, IQ4_XS) use Maya-L.
    if re.search(r"(?:^|[-_.])UD-Q[48]_K_XL[.-]", first.name, re.I) or maya_l_ok:
        k_quant = True
    exe = engine(root, "nemochonk-maya" if k_quant else family)
    env = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join(filter(None, [str(runtime), os.getenv("LD_LIBRARY_PATH")])))
    check = subprocess.run([exe, "--info" if maya or k_quant else "--check-model", "--model", first], env=env,
                           capture_output=True, text=True, timeout=90)
    if check.returncode:
        raise ValueError(check.stderr[-1024:] or "NemoChonk model validation failed.")
    if maya and "mtp usable: MTP block built into model" not in check.stdout:
        raise ValueError("Maya-L requires the built-in NemoChonk MTP block.")
    if (maya or k_quant) and "mtp usable: MTP block built into model" in (check.stdout or ""):
        builtin_mtp = True
    packs = install / "packs"
    packs.mkdir(parents=True, exist_ok=True)
    pack = packs / tag
    tokenizer = pack / "tokenizer"
    required = ("tokenizer.json", "vocab.json", "merges.txt", "token_type.json", "chat_template.jinja")
    if not all((tokenizer / file).is_file() for file in required):
        with tempfile.TemporaryDirectory(dir=packs) as stage:
            result = subprocess.run([sys.executable, "-B", root / "tools/strata_tokenizer.py",
                                     "--gguf", first, "--out", stage], capture_output=True, text=True, timeout=90)
            if result.returncode:
                raise ValueError(result.stderr[-1024:])
            pack.mkdir(exist_ok=True)
            tokenizer.mkdir(exist_ok=True)
            for file in required:
                (Path(stage) / "tokenizer" / file).replace(tokenizer / file)
    flags = ["--model", str(first), "--max-context", str(context)]
    cfg = dict(exe=str(exe), args=flags, args_written=flags, cwd=str(root), tokenizer=str(pack / "tokenizer"),
               model_name=tag, state_epoch=1, effort_position="start", arch="nemochonk", backend="hip",
               lib_dirs=[str(runtime)], port=args.get("port", 8080), gpu=gpu, mtp=False, drafting="off",
               own_gguf_dir=str(folder), ui_context_chosen=True, log=str(install / f"strata-{tag}.log"))
    if k_quant:
        cfg["nemo_k"] = True
        if builtin_mtp:
            cfg["nemo_builtin_mtp"] = True
        if args.get("mtp") not in ("off", False) and args.get("drafting") != "off":
            cfg.update(mtp=True, drafting="auto")
    if args.get("low_ram") in ("auto", "resident", "mmap"):
        cfg["ui_low_ram_mode"] = args["low_ram"]
    if studio and k_quant and not builtin_mtp:
        # The optional Studio head is separate from the weight shards.
        for directory in (folder, folder.parent):
            head = directory / "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
            if head.is_file():
                info = subprocess.run([exe, "--info", "--model", first, "--mtp", head, "--drafting", "mtp"],
                                      env=env, capture_output=True, text=True, timeout=90)
                if info.returncode == 0 and "mtp usable: MTP block from" in info.stdout:
                    cfg.update(studio_mtp=str(head), mtp=True, drafting="auto")
                break
    if k_quant and args.get("mtp") in ("on", "mtp"):
        cfg.update(mtp=True, drafting="mtp")
    if maya:
        cfg["nemo_k"] = True
        cfg["nemo_builtin_mtp"] = True
        cfg.update(mtp=True, drafting="off" if args.get("mtp") == "off" else "auto")
        name, size, _ = spec["projector"]
        projector = folder / Path(name).name
        if projector.is_symlink() or (projector.exists() and (not projector.is_file() or projector.stat().st_size != size)):
            raise ValueError(f"Missing or incomplete projector: {projector.name}")
        if projector.is_file():
            # The engine reads MMI1 images itself. There is no separate encoder process.
            cfg["vision"] = dict(exe=str(exe), model=str(first), mmproj=str(projector),
                                 gpu=args.get("vision") != "cpu", embedded=True)
            cfg["ui_vision_enabled"] = args.get("vision") != "no"
    if custom:
        label = str(args.get("custom_label") or "").strip() or re.sub(r"-\d{5}-of-\d{5}$", "", first.stem)
        cfg.update(custom=True, display_name=label,
                   base_family=family, base_model=quant, custom_bytes=sum(p.stat().st_size for p in files),
                   custom_source=str(first))
    target = install / f"strata-{tag}.json"
    with tempfile.NamedTemporaryFile(mode="w", dir=install, delete=False) as output:
        json.dump(cfg, output, indent=2)
    Path(output.name).replace(target)
    return dict(summary="Model preparation complete.", install=dict(family=family, model=quant, run_id=tag,
                                                                    running=False, exit_code=0))
