"""Discretionary launch reservations for the Slate-XTX 7900 HIP driver."""
from pathlib import Path

DRIVER = "slate_xtx_7900"
FLAGS = {"--vram-reserve-mib", "--vram-reserve", "--ram-reserve-mib",
         "--ram-keep-gib", "--vram-reserve-later-mib"}


def main_uses_slate(cfg, env, sysfs=Path("/sys")):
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


def launch_args(exe, args):
    result = list(args)
    # Slate protects the desktop, but cannot size Poly's expert cache for its
    # first prefill. Leave room for that work without pinning any memory.
    engine = Path(exe).name
    def margin(flag):
        return "4096" if engine == "strata-poly" and flag == "--vram-reserve-mib" else "0"

    for i, arg in enumerate(result):
        if arg in FLAGS and i + 1 < len(result):
            result[i + 1] = margin(arg)
        elif arg.partition("=")[0] in FLAGS and "=" in arg:
            name = arg.partition("=")[0]
            result[i] = name + "=" + margin(name)
    # These engines select a discretionary default when the option is omitted.
    flag = {"strata-poly": "--vram-reserve-mib", "strata-q4-lite": "--vram-reserve",
            "strata": "--vram-reserve-mib", "strata-flash-next": "--vram-reserve-mib"}.get(engine)
    if flag and not any(a.partition("=")[0] == flag for a in result):
        result.extend([flag, margin(flag)])
    return result
