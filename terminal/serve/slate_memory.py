"""Discretionary launch reservations and HIP transfer staging for Slate-XTX 7900."""
from pathlib import Path
import sys

DRIVER = "slate_xtx_7900"
DEFAULT_SYSFS = Path("/sys")
# Slate manages GPU VRAM protection and iGPU coordination; host system RAM
# reserves (--ram-reserve-mib, --ram-keep-gib, STRATA_RAM_KEEP_GIB) stay intact.
FLAGS = {"--vram-reserve-mib", "--vram-reserve", "--vram-reserve-later-mib"}
# Avoid multi-tens-of-GiB KFD USERPTR / HMM registrations and THP collapse
# invalidations that evict active KFD queues during large weight & KV staging.
HIP_STAGED_DEFAULTS = {
    "STRATA_ARENA_PIN_GIB": "none",
    "STRATA_ARENA_LOCK": "0",
    "STRATA_NO_ARENA_THP": "1",
    "GPU_PINNED_MIN_XFER_SIZE": "1000000",
}


def main_uses_slate(cfg, env, sysfs=DEFAULT_SYSFS):
    if sysfs == DEFAULT_SYSFS and not sys.platform.startswith("linux"):
        return False
    if cfg.get("backend") != "hip" or cfg.get("gpu_none") or env.get("ROCR_VISIBLE_DEVICES"):
        return False
    visible = env.get("HIP_VISIBLE_DEVICES", env.get("CUDA_VISIBLE_DEVICES"))
    try:
        base = sysfs / "class/kfd/kfd/topology/nodes"
        minors = []
        for node in sorted((p for p in base.iterdir() if p.name.isdecimal()), key=lambda p: int(p.name)):
            props = dict(line.split(maxsplit=1) for line in (node / "properties").read_text().splitlines() if line.strip())
            if int(props["simd_count"]) and int(props["gfx_target_version"]):
                minors.append(int(props["drm_render_minor"]))
        if visible is None:
            if len(minors) != 1:
                return False
            main = 0
        else:
            devices = visible.split(",")
            if not all(i.strip().isdecimal() and int(i) < len(minors) for i in devices):
                return False
            main = int(devices[-1])  # HIP stages run from helpers to the main GPU.
        driver = sysfs / f"class/drm/renderD{minors[main]}/device/driver"
        return driver.resolve(strict=True).name == DRIVER
    except (IndexError, KeyError, OSError, RuntimeError, ValueError):
        return False


def apply_env(cfg, env, sysfs=DEFAULT_SYSFS):
    env.pop("POLYSTRATA_DRIVER_RESERVE", None)
    if not main_uses_slate(cfg, env, sysfs):
        return False
    env["POLYSTRATA_DRIVER_RESERVE"] = "1"
    for key, value in HIP_STAGED_DEFAULTS.items():
        if not env.get(key):
            env[key] = value
    return True


def launch_args(exe, args):
    result = list(args)
    # Slate protects desktop VRAM; pass 0 for discretionary VRAM reserves across
    # all engines (including strata-poly, which still keeps its internal 256 MiB
    # floor and dynamically shrinks its expert cache when prompts need room)
    # while leaving system RAM reserves untouched.
    engine = Path(exe).name
    for i, arg in enumerate(result):
        if arg in FLAGS and i + 1 < len(result):
            result[i + 1] = "0"
        elif arg.partition("=")[0] in FLAGS and "=" in arg:
            name = arg.partition("=")[0]
            result[i] = name + "=0"
    # These engines select a discretionary default when the option is omitted.
    flag = {"strata-poly": "--vram-reserve-mib", "strata-q4-lite": "--vram-reserve",
            "strata": "--vram-reserve-mib", "strata-flash-next": "--vram-reserve-mib"}.get(engine)
    if flag and not any(a.partition("=")[0] == flag for a in result):
        result.extend([flag, "0"])
    return result
