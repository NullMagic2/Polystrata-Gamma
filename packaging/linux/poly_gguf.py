"""Generalized metadata-driven GGUF preparation for all strata-poly model families."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

# Canonical mapping from GGUF `general.architecture` (binary header metadata, never filenames)
# to PolyStrata family configuration and strata-poly KV cache capabilities.
ARCH_SPECS: dict[str, dict[str, object]] = {
    "muse-glimmer": {
        "family": "muse-glimmer",
        "arch": "muse-glimmer",
        "title": "Muse Glimmer 1.5",
        "kv_int8": "q8_0",
        "default_context": 32768,
        "max_context": 4_194_304,
    },
    "muse_glimmer": {
        "family": "muse-glimmer",
        "arch": "muse-glimmer",
        "title": "Muse Glimmer 1.5",
        "kv_int8": "q8_0",
        "default_context": 32768,
        "max_context": 4_194_304,
    },
    "inkling2": {
        "family": "inkling-2-mini",
        "arch": "inkling2",
        "title": "Inkling-2-Mini",
        "kv_int8": "q8_0",
        "default_context": 32768,
        "max_context": 16_777_216,
    },
    "inkling2_loop": {
        "family": "inkling-2-mini",
        "arch": "inkling2_loop",
        "title": "Inkling-2-Mini",
        "kv_int8": "q8_0",
        "default_context": 32768,
        "max_context": 16_777_216,
    },
    "gemma4": {
        "family": "gemma4",
        "arch": "gemma4",
        "title": "Gemma 4",
        "kv_int8": "int8",
        "default_context": 32768,
        "max_context": 4_194_304,
    },
    "qwen4exp": {
        "family": "thinkingcap-qwen4",
        "arch": "qwen4exp",
        "title": "Qwen4 MoE",
        "kv_int8": "q8_0",
        "default_context": 131072,
        "max_context": 4_194_304,
    },
    "qwen35moe": {
        "family": "ornith122",
        "arch": "qwen35moe",
        "title": "Qwen3.6 / Ornith MoE",
        "kv_int8": "q8_0",
        "default_context": 131072,
        "max_context": 4_194_304,
    },
    "clover_moe": {
        "family": "clover",
        "arch": "clover_moe",
        "title": "Clover MoE",
        "kv_int8": "q8_0",
        "default_context": 131072,
        "max_context": 4_194_304,
    },
    "glm5-next": {
        "family": "glm",
        "arch": "glm5-next",
        "title": "GLM-5 Next",
        "kv_int8": "fp16",
        "default_context": 131072,
        "max_context": 4_194_304,
    },
    "glm5next": {
        "family": "glm",
        "arch": "glm5next",
        "title": "GLM-5 Next",
        "kv_int8": "fp16",
        "default_context": 131072,
        "max_context": 4_194_304,
    },
    "glm_moe_dsa": {
        "family": "glm",
        "arch": "glm_moe_dsa",
        "title": "GLM-5 Next",
        "kv_int8": "fp16",
        "default_context": 131072,
        "max_context": 4_194_304,
    },
    "deepseek4": {
        "family": "deepseek",
        "arch": "deepseek4",
        "title": "DeepSeek v4",
        "kv_int8": "fp16",
        "default_context": 131072,
        "max_context": 4_194_304,
    },
    "deepseek_v2": {
        "family": "deepseek",
        "arch": "deepseek_v2",
        "title": "DeepSeek v4",
        "kv_int8": "fp16",
        "default_context": 131072,
        "max_context": 4_194_304,
    },
    "lfm2moe": {
        "family": "lfm25",
        "arch": "lfm2moe",
        "title": "LFM 2.5 MoE",
        "kv_int8": "q8_0",
        "default_context": 32768,
        "max_context": 4_194_304,
    },
    "flint": {
        "family": "flint",
        "arch": "flint",
        "title": "Flint",
        "kv_int8": "q8_0",
        "default_context": 131072,
        "max_context": 4_194_304,
    },
    "kolibri1": {
        "family": "kolibri",
        "arch": "kolibri1",
        "title": "Kolibri",
        "kv_int8": "q8_0",
        "default_context": 32768,
        "max_context": 4_194_304,
    },
    "laguna": {
        "family": "groot",
        "arch": "laguna",
        "title": "Laguna",
        "kv_int8": "q8_0",
        "default_context": 131072,
        "max_context": 4_194_304,
    },
}

FAMILY_ARCHS: dict[str, tuple[str, ...]] = {
    "muse-glimmer": ("muse-glimmer", "muse_glimmer"),
    "inkling-2-mini": ("inkling2", "inkling2_loop"),
    "inkling-poly": ("inkling2", "inkling2_loop"),
    "gemma4": ("gemma4",),
    "thinkingcap-qwen4": ("qwen4exp",),
    "qwen4-gsq": ("qwen4exp",),
    "qwen4-35b-a3b": ("qwen4exp",),
    "ornith122": ("qwen35moe",),
    "qwen36": ("qwen35moe",),
    "ornith": ("qwen35moe",),
    "tiel": ("qwen35moe",),
    "clover": ("clover_moe",),
    "glm": ("glm5-next", "glm5next", "glm_moe_dsa"),
    "deepseek": ("deepseek4", "deepseek_v2"),
    "lfm25": ("lfm2moe",),
    "flint": ("flint",),
    "kolibri": ("kolibri1",),
    "minicpmv": ("kolibri1",),
    "groot": ("laguna",),
}

FAMILIES = tuple(FAMILY_ARCHS.keys())

VENDOR_BACKENDS = {
    "nvidia": "cuda",
    "amd": "hip",
    "intel": "sycl",
    "apple": "metal",
}
BACKEND_VENDORS = {v: k for k, v in VENDOR_BACKENDS.items()}


def engine(root: Path | str) -> Path:
    return Path(root) / "engine-poly" / "strata-poly"


def handles_custom_install(raw_args: dict, catalog_families: dict | None = None) -> bool:
    """Return True when raw_args prepares a local/Hub/Studio GGUF on strata-poly."""
    family = str(raw_args.get("family") or "")
    if family not in FAMILY_ARCHS:
        return False
    if family in ("muse-glimmer", "inkling-poly"):
        return True
    model = str(raw_args.get("model") or "")
    if model.startswith(("hf-", "studio-", "local-")) or raw_args.get("custom_label"):
        return bool(raw_args.get("gguf_dir"))
    if catalog_families is not None:
        spec = catalog_families.get(family) or {}
        if model not in (spec.get("models") or {}) and raw_args.get("gguf_dir"):
            return True
    return False


def _gpus(hw: dict, backend: str | None) -> tuple[list[int], str]:
    ev = str(hw.get("engine_vendor") or "").lower()
    want = backend or VENDOR_BACKENDS.get(ev, "hip")
    vendor = BACKEND_VENDORS.get(want, ev or "amd")
    usable = [
        g["index"]
        for g in hw.get("gpus", [])
        if g.get("usable") is not False and g.get("vendor", vendor) == vendor
    ]
    return usable, want


def _is_auxiliary_gguf(root: Path, candidate: Path) -> bool:
    """Identify auxiliary mmproj / adapter / draft GGUFs from binary metadata first."""
    tools_dir = str(Path(root) / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    try:
        from gguf_reader import GGUFFile

        md = GGUFFile(candidate).metadata
        gtype = str(md.get("general.type") or "")
        arch = str(md.get("general.architecture") or "")
        if gtype and gtype != "model":
            return True
        if arch in ("clip", "adapter", "lora") or "clip.projector_type" in md:
            return True
        if "tokenizer.ggml.tokens" not in md:
            return True
        return False
    except Exception:
        return candidate.name.lower().startswith(("mmproj-", "mtp-", "dflash"))


def _collect_gguf_files(root: Path, source: Path, studio: bool = False) -> tuple[Path, list[Path]]:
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
                raise ValueError("Invalid GGUF model file.")
            files = [folder / source.name]
    else:
        folder = source.resolve(strict=True)
        candidates = sorted(p for p in folder.iterdir() if p.suffix.lower() == ".gguf")
        files = [p for p in candidates if not _is_auxiliary_gguf(root, p)]
    if not files or any((not studio and not source.is_file() and p.is_symlink()) or not p.is_file() for p in files):
        raise ValueError("Missing or incomplete model files.")
    return folder, files


def inspect_gguf(root: Path, first: Path, expected_family: str | None = None) -> tuple[dict, dict]:
    tools_dir = str(Path(root) / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from gguf_reader import GGUFFile

    md = GGUFFile(first).metadata
    arch = str(md.get("general.architecture") or "")
    spec = ARCH_SPECS.get(arch)
    if not spec:
        raise ValueError(f"Unsupported strata-poly GGUF architecture: {arch!r}.")
    if expected_family and expected_family in FAMILY_ARCHS and arch not in FAMILY_ARCHS[expected_family]:
        raise ValueError(
            f"Expected {expected_family} GGUF architecture ({FAMILY_ARCHS[expected_family]}), got {arch!r}."
        )
    if md.get("general.type") not in (None, "model"):
        raise ValueError("This GGUF is an auxiliary file or adapter, not a full language model.")
    if "tokenizer.ggml.tokens" not in md:
        raise ValueError("GGUF is missing embedded tokenizer metadata.")
    tok_model = str(md.get("tokenizer.ggml.model") or "gpt2")
    if tok_model == "gpt2" and "tokenizer.ggml.merges" not in md:
        raise ValueError("GGUF is missing embedded tokenizer metadata.")
    return md, spec


def _resolve_kv_flag(spec: dict, kv_raw: str) -> str:
    clean = str(kv_raw or "int8").strip().lower()
    if clean in ("int8", "q8_0", "int8k"):
        return str(spec["kv_int8"])
    if clean in ("q4_0", "k8v4"):
        if spec["arch"] in ("qwen4exp", "qwen35moe", "clover_moe", "inkling2", "inkling2_loop"):
            return "q4_0"
        return str(spec["kv_int8"])
    if clean == "fp16":
        return "fp16"
    raise ValueError(f"Unsupported KV cache format for {spec['title']}: {kv_raw}")


def _tokenizer_ready(tok_dir: Path) -> bool:
    core = ("tokenizer.json", "vocab.json", "token_type.json")
    has_merges = (tok_dir / "merges.txt").is_file() or (tok_dir / "merges.json").is_file()
    return all((tok_dir / f).is_file() for f in core) and has_merges


def prepare(root, install, hw, args, runtime):
    root = Path(root)
    install = Path(install)
    requested_family = str(args.get("family") or "")
    quant = str(args.get("model") or "")
    if requested_family not in FAMILY_ARCHS:
        raise ValueError(f"Unsupported PolyStrata family: {requested_family}")
    if not re.fullmatch(r"[a-zA-Z0-9._-]{1,120}", quant):
        raise ValueError("Invalid model identifier.")
    exe = engine(root)
    if not exe.is_file():
        raise ValueError("Bundled strata-poly engine is not installed.")
    gpus, backend = _gpus(hw, args.get("backend"))
    if not gpus:
        raise ValueError("This model requires a supported GPU.")
    gpu = args.get("gpu", gpus[0])
    if gpu not in gpus:
        raise ValueError("Select a detected GPU.")

    base_spec = ARCH_SPECS[FAMILY_ARCHS[requested_family][0]]
    context = int(args.get("context", base_spec["default_context"]))
    if context < 1024:
        raise ValueError("Invalid context length.")

    if not args.get("confirm"):
        if context > int(base_spec["max_context"]):
            raise ValueError("Invalid context length.")
        _resolve_kv_flag(base_spec, str(args.get("kv") or "int8"))
        return {"summary": f"{base_spec['title']} ({quant})", "download_gb": 0}
    if not args.get("gguf_dir"):
        raise ValueError("Download this build from Hugging Face or choose a local GGUF in the model manager.")

    studio = bool(re.fullmatch(r"studio-[0-9a-f]{16}", quant))
    source = Path(args["gguf_dir"])
    folder, files = _collect_gguf_files(root, source, studio=studio)
    first = files[0]
    md, spec = inspect_gguf(root, first, expected_family=requested_family)

    raw_arch = str(md.get("general.architecture") or spec["arch"])
    declared_ctx = md.get(f"{raw_arch}.context_length")
    max_ctx = max(
        int(spec["max_context"]),
        int(declared_ctx) if isinstance(declared_ctx, int) and declared_ctx > 0 else 0,
    )
    if not 1024 <= context <= max_ctx:
        raise ValueError("Invalid context length.")

    kv_flag = _resolve_kv_flag(spec, str(args.get("kv") or "int8"))
    family = requested_family

    tag = f"{family}-{quant.lower()}"
    packs = install / "packs"
    packs.mkdir(parents=True, exist_ok=True)
    pack = packs / tag
    tokenizer = pack / "tokenizer"
    if not _tokenizer_ready(tokenizer):
        with tempfile.TemporaryDirectory(dir=packs) as stage:
            result = subprocess.run(
                [sys.executable, "-B", root / "tools/strata_tokenizer.py", "--gguf", first, "--out", stage],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if result.returncode:
                raise ValueError((result.stderr or result.stdout)[-1024:] or "Tokenizer extraction failed.")
            pack.mkdir(exist_ok=True)
            tokenizer.mkdir(exist_ok=True)
            staged_tok = Path(stage) / "tokenizer"
            for fname in ("tokenizer.json", "vocab.json", "token_type.json", "merges.txt", "merges.json", "chat_template.jinja"):
                src = staged_tok / fname
                if src.is_file():
                    src.replace(tokenizer / fname)

    flags = ["--model", str(first), "--max-context", str(context)]
    if kv_flag != "fp16":
        flags.extend(["--kv", kv_flag])
    declared_name = str(md.get("general.name") or "").strip()
    fallback_stem = re.sub(r"-\d{5}-of-\d{5}$", "", first.stem)
    label = str(args.get("custom_label") or "").strip() or fallback_stem or declared_name
    cfg = dict(
        exe=str(exe),
        args=flags,
        args_written=list(flags),
        cwd=str(root),
        tokenizer=str(pack / "tokenizer"),
        model_name=tag,
        state_epoch=1,
        arch=str(spec["arch"]),
        backend=backend,
        lib_dirs=[str(runtime)] if runtime else [],
        port=args.get("port", 8080),
        gpu=gpu,
        mtp=args.get("mtp") not in (False, "off"),
        drafting=str(args.get("drafting") or "auto"),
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
    if spec["arch"] == "muse-glimmer":
        cfg["mtp"] = False
    if args.get("low_ram") in ("auto", "resident", "mmap"):
        cfg["ui_low_ram_mode"] = args["low_ram"]
    if args.get("attention_mode") in ("auto", "standard", "subquadratic"):
        if args["attention_mode"] != "auto":
            cfg["attention_mode"] = args["attention_mode"]

    target = install / f"strata-{tag}.json"
    with tempfile.NamedTemporaryFile(mode="w", dir=install, delete=False) as output:
        json.dump(cfg, output, indent=2)
    Path(output.name).replace(target)
    return dict(
        summary="Model preparation complete.",
        install=dict(family=family, model=quant, run_id=tag, running=False, exit_code=0),
    )
