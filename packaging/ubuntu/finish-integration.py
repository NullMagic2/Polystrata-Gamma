from pathlib import Path
root=Path(__file__).resolve().parent
for control in (root/'latest-control',root/'Strata-latest/terminal'):
 p=control/'serve/server.py';s=p.read_text();anchor='from __future__ import annotations\n';dispatch='''# Preserve PolyStrata's engine/server for its additional model families.
import os as _poly_os, sys as _poly_sys, json as _poly_json
from pathlib import Path as _PolyPath
if _poly_os.environ.get("POLYSTRATA_ROOT") and "--config" in _poly_sys.argv:
    _poly_index = _poly_sys.argv.index("--config") + 1
    try:
        _poly_config = _poly_json.loads(_PolyPath(_poly_sys.argv[_poly_index]).read_text())
    except (OSError, ValueError, IndexError):
        _poly_config = {}
    if _PolyPath(str(_poly_config.get("exe", ""))).name == "strata-poly":
        _poly_root = _PolyPath(_poly_os.environ["POLYSTRATA_ROOT"])
        _poly_python = str(_poly_root / "python/bin/python3")
        _poly_os.execv(_poly_python, [_poly_python, str(_poly_root / "serve/server.py"), *_poly_sys.argv[1:]])
'''
 if dispatch not in s:s=s.replace(anchor,anchor+dispatch,1);p.write_text(s)
 p=control/'strata_control/retired.py';s=p.read_text();anchor='    arch = cfg.get("arch")';s=s.replace(anchor,'    if os.environ.get("POLYSTRATA_ROOT") and Path(str(cfg.get("exe", ""))).name == "strata-poly":\n        return None\n'+anchor,1);anchor='    stem = Path(str(path)).stem.lower() if path else ""\n    if stem.startswith("strata-" + TAG):';s=s.replace(anchor,'    if os.environ.get("POLYSTRATA_ROOT") and config_reason(read_config(path)) is None:\n        return None\n'+anchor,1);p.write_text(s)
p=root/'polystrata-launcher.py';s=p.read_text().replace("'POLYSTRATA_LOCAL_PACKAGE': '1',","'POLYSTRATA_LOCAL_PACKAGE': '1',\n        'POLYSTRATA_CATALOG': '1',\n        'POLYSTRATA_ROOT': str(PACKAGE / 'terminal'),");p.write_text(s)
p=root/'Strata-latest/app/host/server/native-control.mjs';s=p.read_text().replace("const retiredDeepSeek=config=>/^deepseek", "const retiredDeepSeek=config=>!isPolyConfig(config)&&(/^deepseek").replace("/strata-dsv41/i.test(String(config?.exe??''));","/strata-dsv41/i.test(String(config?.exe??'')));");p.write_text(s)
