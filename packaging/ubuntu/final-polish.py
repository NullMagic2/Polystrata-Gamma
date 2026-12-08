from pathlib import Path
r=Path(__file__).resolve().parent
p=r/'polystrata_catalog.py';s=p.read_text().replace('    for alias, base in aliases.items():\n        fit.BUILD_BYTES[alias] = fit.BUILD_BYTES[base]','''    for table_name in ('BUILD_BYTES', 'METAL_DENSE_BYTES', 'METAL_STRATA_DISK_EXTRA_GB'):
        table = getattr(fit, table_name)
        for alias, base in aliases.items():
            table[alias] = table[base]
    original_coda = family.loop_coda
    family.loop_coda = lambda build: original_coda(aliases.get(build, build))''');p.write_text(s)
for control in (r/'latest-control',r/'Strata-latest/terminal'):
 (control/'strata_control/polystrata_catalog.py').write_text(s)
for path in ('server/qwen4.mjs',):
 p=r/'Strata-latest/app/host'/path;s=p.read_text().replace('Compact\\.strata','Compact(?:-abliterated)?\\.strata').replace('(Compact|Balanced|Ultra)\\.strata','(Compact|Balanced|Ultra)(?:-abliterated)?\\.strata')
 # Recognize prepared trunk views for all added GGUF variants too.
 s=s.replace('trunk40-(UD-IQ4_XS|UD-IQ3_XXS|UD-Q5_K_XL|UD-Q6_K_XL|UD-Q8_K_XL)', 'trunk40-((?:SC117-)?UD-[a-z0-9_]+)')
 p.write_text(s)
p=r/'Strata-latest/app/host/src/lib/qwen4.ts';s=p.read_text();a=s.index('  const rank = (s: T) =>');b=s.index('\n  return sizes.map',a);s=s[:a]+'''  const ordered: readonly string[] = [...QWEN4_BUILDS, 'SC117-Compact', 'SC117-Balanced', 'SC117-Ultra', ...new Set([...QWEN4_GGUF_BUILDS, ...EXTRA_QWEN4_GGUF])];
  const rank = (s: T) => s.custom ? 1000 : ordered.indexOf(s.model) < 0 ? 999 : ordered.indexOf(s.model);'''+s[b:];p.write_text(s)
