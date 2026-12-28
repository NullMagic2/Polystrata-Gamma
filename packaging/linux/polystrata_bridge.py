"""Isolated JSON-lines bridge to PolyStrata's own installer and catalog."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit

import muse_glimmer
import nemochonk
import poly_gguf

root, install = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(root))
os.environ['STRATA_CONTROL_INSTALL'] = '1'
os.environ['STRATA_INSTALL_DIR'] = str(install)
os.environ['STRATA_NO_HANDOVER'] = '1'
from tools.strata_mcp import Strata, Tools

def hub_shards(spec, model):
    """Publish complete image-capable GGUF builds that Poly can install in place."""
    if spec.get("engine") != "poly" or not spec.get("vision") or spec.get("shard2_file"):
        return None
    build = spec.get("models", {}).get(model, {})
    source = build.get("hf", spec.get("hf", ""))
    repo, sep, revision = urlsplit(source).path.strip("/").partition("/resolve/")
    hashes = {**spec.get("sha256", {}), **build.get("sha256", {})}
    if not sep or not spec.get("shards") or not spec.get("file"):
        return None
    files = []
    for i in range(1, build.get("shards", spec["shards"]) + 1):
        name = build.get("file", spec["file"]).format(q=model, i=i)
        pin = hashes.get(name) or hashes.get(Path(name).name)
        if not pin:
            return None
        files.append({"rfilename": name, "size": pin[0], "lfs": {"sha256": pin[1]}})
    manifest = {"repo": repo, "revision": revision, "siblings": files}
    name = spec.get("mmproj")
    pin = hashes.get(name)
    if not pin or build.get("mmproj_hf", spec.get("mmproj_hf")) != source:
        return None
    if spec.get("arch"):
        manifest["arch"] = spec["arch"]
    manifest["projector"] = {"rfilename": name, "size": pin[0], "lfs": {"sha256": pin[1]}}
    return manifest


s = Strata(root=install, src=root)
tools = Tools(s)
nemo_result = None
try:
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(io.StringIO()):
                allowed = next(d for d in tools.defs() if d['name'] == request['name'])['inputSchema']['properties']
                raw_args = request.get('args') or {}
                args = {key: value for key, value in raw_args.items() if key in allowed}
                catalog_tables = s.tables()[1] if request['name'] == 'strata_install' else None
                poly_custom = request['name'] == 'strata_install' and poly_gguf.handles_custom_install(raw_args, catalog_tables)
                if request['name'] == 'strata_install' and (poly_custom or raw_args.get('family') in nemochonk.FAMILIES):
                    for extra_key in ('custom_label', 'attention_mode', 'drafting', 'low_ram'):
                        if raw_args.get(extra_key) is not None:
                            args[extra_key] = raw_args[extra_key]
                direct_family = args.get("family") in nemochonk.FAMILIES or poly_custom
                if os.environ.get('POLYSTRATA_LOCAL_PACKAGE') and request['name'] == 'strata_install' and args.get('confirm') is True:
                    setup = s.setup_module()
                    hip = direct_family or args.get('backend') == 'hip' or (args.get('backend') is None and s.hardware().get('engine_vendor') == 'amd')
                    if hip and (setup or direct_family):
                        integrations = str(root.parent / 'integrations')
                        if integrations not in sys.path:
                            sys.path.insert(0, integrations)
                        import gamma_model_resources as resources
                        cache = resources.resource_home(root.parent)
                        with resources.prepare_lock(cache):
                            resources.ensure(root.parent, cache, 'gpu')
                if request['name'] == 'strata_install' and args.get("family") in nemochonk.FAMILIES:
                    runtime = os.getenv("POLYSTRATA_GPU_RUNTIME_DIR", "")
                    result = nemochonk.prepare(root, install, s.hardware(), args, runtime)
                    if args.get("confirm"):
                        nemo_result = result
                elif request['name'] == 'strata_install' and poly_custom:
                    runtime = os.getenv("POLYSTRATA_GPU_RUNTIME_DIR", "")
                    result = poly_gguf.prepare(root, install, s.hardware(), args, runtime)
                    if args.get("confirm"):
                        nemo_result = result
                elif request['name'] == 'strata_install' and not args and nemo_result:
                    result = nemo_result
                else:
                    if request['name'] == 'strata_install' and args.get("confirm"):
                        nemo_result = None
                    result = tools.call(request['name'], args)
                if request['name'] == 'strata_status' and nemo_result:
                    result['install'] = nemo_result['install']
                if request['name'] == 'strata_models':
                    families = s.tables()[1]
                    for family in result['families']:
                        spec = families.get(family['family'], {})
                        # Gamma can pair the Poly engine with Control's CPU reader on HIP.
                        cpu_images = (family['family'] in ('thinkingcap-qwen4', 'qwen4-gsq')
                                      and spec.get('vision') and s.hardware().get('engine_vendor') == 'amd')
                        if cpu_images:
                            family['images'] = True
                        for size in family['sizes']:
                            if cpu_images:
                                size.update(images=True, images_reader='cpu')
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
                    result['families'].extend(nemochonk.catalog(root, install, s.hardware()))
            answer = {'id': request['id'], 'result': result}
        except Exception as error:
            answer = {'id': request.get('id'), 'error': str(error)}
        print(json.dumps(answer), flush=True)
finally:
    for child in s.children:
        if child.poll() is None:
            child.terminate()
