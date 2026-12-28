"""Gamma adapter for Meta Muse Glimmer 1.5 GGUF models on strata-poly."""
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile

FAMILIES = ("muse-glimmer",)


def engine(root):
    return Path(root) / "engine-poly" / "strata-poly"


def _gpus(hw, backend):
    want = backend or ("cuda" if hw.get("engine_vendor") == "nvidia" else "hip")
    vendor = "nvidia" if want == "cuda" else "amd"
    usable = [
        g["index"]
        for g in hw.get("gpus", [])
        if g.get("usable") is not False and g.get("vendor", vendor) == vendor
    ]
    return usable, want


def _collect_gguf_files(source, studio=False):
    if source.is_file() or studio:
        folder = source.parent.resolve(strict=True)
        split = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", source.name, re.I)
        if split:
            count = int(split[3])
            if not 1 <= count <= 1024:
                raise ValueError("Invalid split GGUF shard count.")
            prefix = split[1]
            files = [folder / f"{prefix}-{i:05d}-of-{count:05d}.gguf" for i in range(1, count + 1)]
        else:
            if source.suffix.lower() != ".gguf":
                raise ValueError("Invalid Muse Glimmer model file.")
            files = [folder / source.name]
    else:
        folder = source.resolve(strict=True)
        files = sorted(
            p
            for p in folder.iterdir()
            if p.suffix.lower() == ".gguf"
            and not p.name.lower().startswith(("mmproj-", "mtp-", "dflash"))
        )
    if not files or any((not studio and not source.is_file() and p.is_symlink()) or not p.is_file() for p in files):
        raise ValueError("Missing or incomplete model files.")
    return folder, files


def _validate_gguf(root, first):
    tools_dir = str(Path(root) / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from gguf_reader import GGUFFile

    md = GGUFFile(first).metadata
    arch = md.get("general.architecture")
    if arch not in ("muse-glimmer", "muse_glimmer"):
        raise ValueError(f"Expected Muse Glimmer GGUF architecture, got {arch!r}.")
    if "tokenizer.ggml.tokens" not in md or "tokenizer.ggml.merges" not in md:
        raise ValueError("GGUF is missing embedded tokenizer metadata.")


def prepare(root, install, hw, args, runtime):
    root = Path(root)
    install = Path(install)
    family, quant = args["family"], args["model"]
    if family not in FAMILIES:
        raise ValueError(f"Unsupported Muse Glimmer family: {family}")
    if not re.fullmatch(r"[a-zA-Z0-9._-]{1,80}", quant):
        raise ValueError("Invalid Muse Glimmer model identifier.")
    exe = engine(root)
    if not exe.is_file():
        raise ValueError("Bundled strata-poly engine is not installed.")
    gpus, backend = _gpus(hw, args.get("backend"))
    if not gpus:
        raise ValueError("Muse Glimmer requires a supported GPU.")
    gpu = args.get("gpu", gpus[0])
    if gpu not in gpus:
        raise ValueError("Select a detected GPU for Muse Glimmer.")
    context = int(args.get("context", 32768))
    if not 1024 <= context <= 1048576:
        raise ValueError("Invalid Muse Glimmer context length.")
    kv_raw = str(args.get("kv") or "int8").strip().lower()
    if kv_raw in ("int8", "q8_0"):
        kv_flag = "q8_0"
    elif kv_raw == "fp16":
        kv_flag = "fp16"
    else:
        raise ValueError(f"Unsupported Muse Glimmer KV format: {kv_raw}")

    if not args.get("confirm"):
        return {"summary": f"Muse Glimmer 1.5 ({quant})", "download_gb": 0}
    if not args.get("gguf_dir"):
        raise ValueError("Download this build from Hugging Face in the model manager.")

    studio = bool(re.fullmatch(r"studio-[0-9a-f]{16}", quant))
    source = Path(args["gguf_dir"])
    folder, files = _collect_gguf_files(source, studio=studio)
    first = files[0]
    _validate_gguf(root, first)

    tag = f"{family}-{quant.lower()}"
    packs = install / "packs"
    packs.mkdir(parents=True, exist_ok=True)
    pack = packs / tag
    tokenizer = pack / "tokenizer"
    required = ("tokenizer.json", "vocab.json", "merges.txt", "token_type.json")
    if not all((tokenizer / file).is_file() for file in required):
        with tempfile.TemporaryDirectory(dir=packs) as stage:
            result = subprocess.run(
                [sys.executable, "-B", root / "tools/strata_tokenizer.py", "--gguf", first, "--out", stage],
                capture_output=True,
                text=True,
                timeout=90,
            )
            if result.returncode:
                raise ValueError((result.stderr or result.stdout)[-1024:] or "Tokenizer extraction failed.")
            pack.mkdir(exist_ok=True)
            tokenizer.mkdir(exist_ok=True)
            staged_tok = Path(stage) / "tokenizer"
            for file in required:
                (staged_tok / file).replace(tokenizer / file)
            tpl = staged_tok / "chat_template.jinja"
            if tpl.is_file():
                tpl.replace(tokenizer / "chat_template.jinja")

    flags = ["--model", str(first), "--max-context", str(context)]
    if kv_flag != "fp16":
        flags.extend(["--kv", kv_flag])
    label = str(args.get("custom_label") or "").strip() or re.sub(r"-\d{5}-of-\d{5}$", "", first.stem)
    cfg = dict(
        exe=str(exe),
        args=flags,
        args_written=list(flags),
        cwd=str(root),
        tokenizer=str(pack / "tokenizer"),
        model_name=tag,
        state_epoch=1,
        arch="muse-glimmer",
        backend=backend,
        lib_dirs=[str(runtime)] if runtime else [],
        port=args.get("port", 8080),
        gpu=gpu,
        mtp=False,
        drafting="auto",
        vram_elastic=True,
        own_gguf_dir=str(folder),
        ui_context_chosen=True,
        log=str(install / f"strata-{tag}.log"),
        custom=True,
        display_name=label,
        base_family=family,
        base_model=quant,
        custom_bytes=sum(p.stat().st_size for p in files),
        custom_source=str(first),
    )
    if args.get("low_ram") in ("auto", "resident", "mmap"):
        cfg["ui_low_ram_mode"] = args["low_ram"]
    target = install / f"strata-{tag}.json"
    with tempfile.NamedTemporaryFile(mode="w", dir=install, delete=False) as output:
        json.dump(cfg, output, indent=2)
    Path(output.name).replace(target)
    return dict(
        summary="Model preparation complete.",
        install=dict(family=family, model=quant, run_id=tag, running=False, exit_code=0),
    )
