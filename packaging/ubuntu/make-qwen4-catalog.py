"""Create a pinned Qwen4 extension from official Hugging Face file metadata."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
metadata = ROOT / 'latest-metadata'
out = {'schema': 1, 'native': {}, 'gguf': {}, 'files': {}}

def files(repo_key):
    obj = json.loads((metadata / (repo_key + '.json')).read_text())
    return obj, {f['rfilename']: f for f in obj['siblings']}

def record(obj, f):
    sha = f.get('lfs', {}).get('sha256')
    assert sha and len(sha) == 64 and f['size'] > 0, f['rfilename']
    return {'name': f['rfilename'].rsplit('/', 1)[-1], 'bytes': f['size'], 'sha256': sha,
            'url': f"https://huggingface.co/{obj['id']}/resolve/{obj['sha']}/{f['rfilename']}"}

official, official_files = files('unsloth-model')
sc, sc_files = files('sc117-model')
sc_ud, sc_ud_files = files('sc117-ud-model')
out['repositories'] = {obj['id']: obj['sha'] for obj in (official, sc, sc_ud)}
for build in ('Compact', 'Balanced', 'Ultra'):
    r = record(sc, sc_files[f'Qwen4-35B-A3B-{build}-abliterated.strata'])
    key = 'SC117-' + build
    out['native'][key] = {'base': build, 'title': f'SC117 abliterated · {build}', 'file': r}
    out['files'][r['name']] = r

for obj, listing, prefix in [(official, official_files, ''), (sc_ud, sc_ud_files, 'SC117-')]:
    groups = sorted({name.split('/')[0] for name in listing if name.startswith('UD-') and name.endswith('.gguf')})
    for quant in groups:
        shards = sorted(f for f in listing if f.startswith(quant + '/') and f.endswith('.gguf'))
        assert len(shards) == 2, (quant, shards)
        first, second = [record(obj, listing[name]) for name in shards]
        key = prefix + quant
        out['gguf'][key] = {'quant': quant, 'provider': 'SC117 abliterated' if prefix else 'Unsloth Dynamic GGUF',
                           'title': f'SC117 abliterated · {quant} (Dynamic GGUF)' if prefix else f'{quant} (Unsloth Dynamic GGUF)',
                           'shard1': first, 'shard2': second}
        for r in (first, second):
            out['files'][r['name']] = r
out['counts'] = {'native_sc117': len(out['native']), 'official_dynamic_gguf': sum(not n.startswith('SC117-') for n in out['gguf']),
                 'sc117_dynamic_gguf': sum(n.startswith('SC117-') for n in out['gguf'])}
dest = ROOT / 'qwen4-extra-variants.json'
dest.write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out['counts']))
