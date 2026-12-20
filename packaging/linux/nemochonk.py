"""Gamma adapter for the pinned Maya gfx1100 engines. The Hub owns the GGUF files."""
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile

FAMILIES = json.loads(Path(__file__).with_suffix(".json").read_text())
NOTICE = "Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya"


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
                              **({"polyDraft": "mtp", "imagesCapable": True} if embedded else {}),
                              installed=(install / f"strata-{tag}.json").is_file(), polyEngine=True,
                              download_gb=total / 1e9,
                              memory_gb=sum(f["size"] for f in files) / 2**30 + 1, polyHub=hub))
        yield dict(family=family, title=spec["title"], about=NOTICE, experimental=True, images=any(s["images"] for s in sizes), sizes=sizes)


def prepare(root, install, hw, args, runtime):
    family, quant = args["family"], args["model"]
    spec = FAMILIES[family]
    studio = family == "nemochonk" and re.fullmatch(r"studio-[0-9a-f]{16}", quant)
    custom = studio or (family == "nemochonk" and re.fullmatch(r"hf-[0-9a-f]{16}", quant))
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
    if studio:
        # Resolve the directory, never the shard names. Hugging Face uses a
        # symlink per shard and may keep other quantizations beside them.
        folder = source.parent.resolve(strict=True)
        split = re.fullmatch(r"(.+)-00001-of-(\d{5})\.gguf", source.name, re.I)
        count = int(split[2]) if split else 1
        if not 1 <= count <= 1024 or source.suffix.lower() != ".gguf":
            raise ValueError("Invalid Studio model file.")
        files = [folder / source.name.replace("-00001-of-", f"-{i:05d}-of-") for i in range(1, count + 1)]
    else:
        folder = source.resolve(strict=True)
        # Each Hub transfer owns one folder. Gamma has already hashed all parts.
        if custom:
            files = sorted(p for p in folder.iterdir() if p.suffix.lower() == ".gguf"
                           and not p.name.lower().startswith(("mmproj-", "mtp-")))
        else:
            files = [folder / Path(name).name for name, _, _ in parts]
    if not files or any((not studio and p.is_symlink()) or not p.is_file() for p in files):
        raise ValueError("Missing or incomplete model files.")
    for file, (_, size, _) in zip(files, parts):
        if file.stat().st_size != size:
            raise ValueError(f"Missing or incomplete model file: {file.name}")
    first = files[0]
    k_quant = bool(re.search(r"(?:^|[-_.])Q(?:4_K(?:_[MS])?|6_K)(?:[.-]|$)", first.name, re.I))
    # These two Unsloth conversions use MXFP4 routed experts.
    if re.search(r"(?:^|[-_.])UD-Q[48]_K_XL[.-]", first.name, re.I):
        k_quant = True
    exe = engine(root, "nemochonk-maya" if k_quant else family)
    env = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join(filter(None, [str(runtime), os.getenv("LD_LIBRARY_PATH")])))
    check = subprocess.run([exe, "--info" if maya or k_quant else "--check-model", "--model", first], env=env,
                           capture_output=True, text=True, timeout=90)
    if check.returncode:
        raise ValueError(check.stderr[-1024:] or "NemoChonk model validation failed.")
    if maya and "mtp usable: MTP block built into model" not in check.stdout:
        raise ValueError("Maya-L requires the built-in NemoChonk MTP block.")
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
    if studio and k_quant:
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
        cfg.update(custom=True, display_name=re.sub(r"-\d{5}-of-\d{5}$", "", first.stem),
                   base_family=family, base_model=quant, custom_bytes=sum(p.stat().st_size for p in files),
                   custom_source=str(first))
    target = install / f"strata-{tag}.json"
    with tempfile.NamedTemporaryFile(mode="w", dir=install, delete=False) as output:
        json.dump(cfg, output, indent=2)
    Path(output.name).replace(target)
    return dict(summary="Model preparation complete.", install=dict(family=family, model=quant, run_id=tag,
                                                                    running=False, exit_code=0))
