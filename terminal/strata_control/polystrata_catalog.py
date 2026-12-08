"""Optional, checksum-pinned Qwen4 variants for the local PolyStrata package.

Upstream defaults stay unchanged unless POLYSTRATA_CATALOG=1. Native SC117
packs have the same layout and size as their base tier. New GGUF preparation
space is conservatively estimated from published sizes; no benchmark or
quality measurements are invented for community variants.
"""
import functools
import inspect
import json
from pathlib import Path


def extend(family):
    if getattr(family, '_polystrata_catalog_loaded', False):
        return
    family._polystrata_catalog_loaded = True
    data = json.loads((Path(__file__).resolve().parents[1] / 'data/polystrata-qwen4-variants.json').read_text())
    family.POLYSTRATA_PINNED_FILES = data['files']
    aliases = {name: row['base'] for name, row in data['native'].items()}
    for name, row in data['native'].items():
        file = row['file']
        family.MODEL_FILES[name] = file['name']
        family.FILES[file['name']] = (file['bytes'], file['sha256'])
        family.BUILD_ABOUT[name] = row['title'] + '; community fine-tune, same native container layout as ' + row['base']
    family.BUILDS = (*family.BUILDS, *aliases)

    for name, row in data['gguf'].items():
        if name in family.GGUF_QUANTS:
            # Published upstream pins must agree; preserve upstream measured metadata.
            assert family.GGUF_QUANTS[name]['shard1'][1:] == (row['shard1']['bytes'], row['shard1']['sha256'])
            continue
        first, second = row['shard1'], row['shard2']
        base = family.GGUF_QUANTS.get(row['quant'])
        # Estimates only. Existing measured preparation sizes may be reused for
        # a byte-identical layout, without copying quality/speed measurements.
        trunk = base['trunk_view'] if base else first['bytes']
        pack = base['pack'] if base else max(820_000_000, int(first['bytes'] * .04))
        ple = 'poly-' + name
        family.GGUF_PLE_SHARDS[ple] = (second['name'], second['bytes'], second['sha256'], second['url'])
        family.GGUF_QUANTS[name] = {'title': row['title'], 'hint': 'community variant; preparation space estimated from file sizes',
            'top1': None, 'kl': None, 'vram_min_gib': first['bytes'] / (1 << 30) + 1,
            'extra_gb': (trunk + pack + 2_000_000_000) / 1e9, 'trunk_view': trunk, 'pack': pack, 'ple': ple,
            'shard1': (first['name'], first['bytes'], first['sha256'])}
        family.BUILD_ABOUT[name] = row['title'] + '; prepared locally from pinned files; not benchmarked by this package'
    family.GGUF_BUILDS = tuple(family.GGUF_QUANTS)
    family.ALL_BUILDS = family.BUILDS + family.GGUF_BUILDS

    original_sources = family.sources
    @functools.wraps(original_sources)
    def sources(*args, **kwargs):
        exact = {name: row['url'] for name, row in data['files'].items()}
        return [{'kind': 'http', 'base': '', 'files': exact}, *original_sources(*args, **kwargs)]
    family.sources = sources

    # The upstream filename helpers recognize arbitrary names through MODEL_FILES
    # and GGUF_QUANTS. Keep fit recommendations on the three original tiers;
    # normalize only an explicit SC117 native choice for the upstream fit rule.
    fit = family.qwen4_fit
    fit.GGUF_QUANT_NAMES = family.GGUF_BUILDS
    for table_name in ('BUILD_BYTES', 'METAL_DENSE_BYTES', 'METAL_STRATA_DISK_EXTRA_GB'):
        table = getattr(fit, table_name)
        for alias, base in aliases.items():
            table[alias] = table[base]
    original_coda = family.loop_coda
    family.loop_coda = lambda build: original_coda(aliases.get(build, build))
    for name, function in list(vars(fit).items()):
        if not inspect.isfunction(function) or function.__module__ != fit.__name__:
            continue
        signature = inspect.signature(function)
        if 'build' not in signature.parameters:
            continue
        def wrap(function=function, signature=signature):
            @functools.wraps(function)
            def call(*args, **kwargs):
                bound = signature.bind_partial(*args, **kwargs)
                build = bound.arguments.get('build')
                if build in aliases:
                    bound.arguments['build'] = aliases[build]
                result = function(*bound.args, **bound.kwargs)
                if build in aliases:
                    original = family.MODEL_FILES[aliases[build]]
                    target = family.MODEL_FILES[build]
                    if isinstance(result, list):
                        result = [target if value == original else value for value in result]
                    elif isinstance(result, str) and result == original:
                        result = target
                    elif isinstance(result, dict) and 'files' in result:
                        result = {**result, 'build': build, 'files': [target if value == original else value for value in result['files']]}
                return result
            return call
        setattr(fit, name, wrap())

