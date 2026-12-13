"""Isolated JSON-lines bridge to PolyStrata's own installer and catalog."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit

root, install = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(root))
os.environ['STRATA_CONTROL_INSTALL'] = '1'
os.environ['STRATA_INSTALL_DIR'] = str(install)
os.environ['STRATA_NO_HANDOVER'] = '1'
from tools.strata_mcp import Strata, Tools

def hub_shards(spec, model):
    """Expose only complete numbered GGUF sets the Poly installer can use in place."""
    if spec.get("engine") != "poly" or spec.get("arch") != "qwen4exp" or spec.get("shard2_file"):
        return None
    repo, sep, revision = urlsplit(spec.get("hf", "")).path.strip("/").partition("/resolve/")
    if not sep or not spec.get("shards") or not spec.get("file"):
        return None
    files = []
    for i in range(1, spec["shards"] + 1):
        name = spec["file"].format(q=model, i=i)
        pin = spec.get("sha256", {}).get(name)
        if not pin:
            return None
        files.append({"rfilename": name, "size": pin[0], "lfs": {"sha256": pin[1]}})
    return {"repo": repo, "revision": revision, "siblings": files}


s = Strata(root=install, src=root)
tools = Tools(s)
try:
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(io.StringIO()):
                allowed = next(d for d in tools.defs() if d['name'] == request['name'])['inputSchema']['properties']
                args = {key: value for key, value in (request.get('args') or {}).items() if key in allowed}
                if os.environ.get('POLYSTRATA_LOCAL_PACKAGE') and request['name'] == 'strata_install' and args.get('confirm') is True:
                    setup = s.setup_module()
                    hip = args.get('backend') == 'hip' or (args.get('backend') is None and s.hardware().get('engine_vendor') == 'amd')
                    if setup and hip:
                        sys.path.insert(0, str(root.parent / 'integrations'))
                        import gamma_model_resources as resources
                        cache = resources.resource_home(root.parent)
                        with (cache / '.prepare.lock').open('w') as lock:
                            resources.fcntl.flock(lock, resources.fcntl.LOCK_EX)
                            resources.ensure(root.parent, cache, 'gpu')
                result = tools.call(request['name'], args)
                if request['name'] == 'strata_models':
                    families = s.tables()[1]
                    for family in result['families']:
                        spec = families.get(family['family'], {})
                        # The Poly Qwen4 installer has a CUDA-only image reader.
                        # Offering it on HIP forces a fresh setup on every Load.
                        text_only = spec.get('arch') == 'qwen4exp' and s.hardware().get('engine_vendor') == 'amd'
                        if text_only:
                            family['images'] = False
                        for size in family['sizes']:
                            if text_only:
                                size.update(images=False, images_reader=None)
                            build = spec.get('models', {}).get(size['model'], {})
                            size['polyEngine'] = True
                            if spec.get('dflash2_files') and s.hardware().get('engine_vendor') in ('amd','nvidia'):
                                size['polyDflash2'] = True
                                size['polyDraft'] = 'mtp'
                            shards = hub_shards(spec, size['model'])
                            if shards:
                                size['polyHub'] = shards
                            if build.get('draft_model') or (spec.get('draft') not in (None, 'own', False) and build.get('draft') != 'own'):
                                size['polyDraftExternal'] = True
                            if build.get('draft_model') or build.get('draft') == 'own' or spec.get('draft'):
                                size['polyDraft'] = 'dflash2' if str(build.get('draft_model', '')).endswith('.safetensors') else 'mtp'
            answer = {'id': request['id'], 'result': result}
        except Exception as error:
            answer = {'id': request.get('id'), 'error': str(error)}
        print(json.dumps(answer), flush=True)
finally:
    for child in s.children:
        if child.poll() is None:
            child.terminate()
