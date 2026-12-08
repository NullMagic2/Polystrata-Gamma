"""Apply local branding, runtime policy and Qwen4 catalog integration to Strata 0.2.28."""
import json
from pathlib import Path
import re
import shutil

W = Path(__file__).resolve().parent
ROOT = W / 'Strata-latest'
APP = ROOT / 'app'
VERSION = '0.2.28-poly.12.1'
data = json.loads((W / 'qwen4-extra-variants.json').read_text())

for top in ['host/src', 'host/server', 'host/tests', 'host/scripts']:
    for p in (APP / top).rglob('*'):
        if p.is_file() and p.suffix in ('.ts', '.tsx', '.mjs', '.json'):
            s = p.read_text()
            t = re.sub(r'(?<![\w/])Strata(?!\w)', 'PolyStrata', s)
            if s != t:
                p.write_text(t)
for p in [APP / 'host/index.html', *(APP / 'desktop/src-tauri/src').glob('*.rs')]:
    p.write_text(re.sub(r'(?<![\w/])Strata(?!\w)', 'PolyStrata', p.read_text()))
for name in ['host/package.json', 'desktop/package.json']:
    p = APP / name
    obj = json.loads(p.read_text())
    obj['version'] = VERSION
    p.write_text(json.dumps(obj, indent=2) + '\n')
p = APP / 'desktop/src-tauri/Cargo.toml'
p.write_text(p.read_text().replace('version = "0.2.28"', f'version = "{VERSION}"', 1))
p = APP / 'desktop/src-tauri/Cargo.lock'
p.write_text(re.sub(r'(name = "strata-desktop"\nversion = )"0.2.28"', r'\g<1>"' + VERSION + '"', p.read_text()))
p = APP / 'desktop/src-tauri/tauri.conf.json'
obj = json.loads(p.read_text())
obj['productName'] = 'PolyStrata'
obj['identifier'] = 'ai.polystrata.desktop'
p.write_text(json.dumps(obj, indent=2) + '\n')
p = APP / 'desktop/src-tauri/src/main.rs'
s = p.read_text().replace('candidates.push(up.join("lib").join("strata-desktop"));',
                         'candidates.push(up.join("lib").join("strata-desktop"));\n        candidates.push(up.join("lib").join("polystrata"));')
s = s.replace('"usr/lib/Strata"', '"usr/lib/polystrata"')
p.write_text(s)
p = APP / 'desktop/src-tauri/src/updater.rs'
s = p.read_text().replace('async fn check(app: &AppHandle) -> Result<serde_json::Value, String> {', '''async fn check(app: &AppHandle) -> Result<serde_json::Value, String> {
    if std::env::var_os("POLYSTRATA_LOCAL_PACKAGE").is_some() {
        return Ok(serde_json::json!({"available":false,"current":"0.2.28-poly.12.1","notes":"Managed by the PolyStrata Ubuntu package."}));
    }''')
s = s.replace('    let updater = match updater_for(&app) {', '''    if std::env::var_os("POLYSTRATA_LOCAL_PACKAGE").is_some() {
        return fail("Install an updated PolyStrata Ubuntu package to update this desktop.".into());
    }
    let updater = match updater_for(&app) {''')
p.write_text(s)
p = APP / 'host/server/control-runtime.mjs'
s = p.read_text().replace('const updated = updatedControlDirectory({ env, platform, components });',
                         'const updated = env.POLYSTRATA_LOCAL_PACKAGE ? null : updatedControlDirectory({ env, platform, components });')
s = s.replace("...(withControl ? [] : ['--no-control'])", "...(withControl && !env.POLYSTRATA_LOCAL_PACKAGE ? [] : ['--no-control'])")
p.write_text(s)

ggufs = list(data['gguf'])
titles = {key: row['title'] for key, row in {**data['native'], **data['gguf']}.items()}
for dest, suffix in [(APP / 'host/src/lib/qwen4-extra.ts', ' as const'), (APP / 'host/server/qwen4-extra.mjs', '')]:
    dest.write_text('/* Pinned catalog extensions; no weights are bundled. */\nexport const EXTRA_QWEN4_GGUF = ' + json.dumps(ggufs) + suffix + ';\nexport const EXTRA_QWEN4_TITLES = ' + json.dumps(titles) + ';\n')
for p, imp in [(APP / 'host/src/lib/qwen4.ts', './qwen4-extra'), (APP / 'host/server/qwen4.mjs', './qwen4-extra.mjs')]:
    s = p.read_text()
    s = f"import {{ EXTRA_QWEN4_GGUF }} from '{imp}';\n" + s
    s = s.replace('return QWEN4_GGUF_BUILDS.find(b => b.toLowerCase() === w)', 'return [...QWEN4_GGUF_BUILDS, ...EXTRA_QWEN4_GGUF].find(b => b.toLowerCase() === w)')
    s = s.replace("String(build ?? '').toLowerCase()", "String(build ?? '').replace(/^SC117-/i, '').toLowerCase()")
    s = s.replace("String(build || '').toLowerCase()", "String(build || '').replace(/^SC117-/i, '').toLowerCase()")
    p.write_text(s)
p = APP / 'host/src/lib/native-catalog.ts'
s = p.read_text()
s = "import {EXTRA_QWEN4_TITLES} from './qwen4-extra';\n" + s
s = s.replace('if(version.custom&&version.displayName)return version.displayName;', 'if(version.displayName)return version.displayName;if(version.sourceFamily===QWEN4_FAMILY&&version.model in EXTRA_QWEN4_TITLES)return EXTRA_QWEN4_TITLES[version.model as keyof typeof EXTRA_QWEN4_TITLES];')
p.write_text(s)
# Make all GGUF builds correctly identifiable after a restart, not just the six
# quant names hard-coded by upstream's original filename regular expression.
p = APP / 'host/server/qwen4.mjs'
s = p.read_text().replace('export function qwen4BuildOfConfig(config) {', '''export function qwen4BuildOfConfig(config) {
  const localName = String(config?.model_name ?? '').replace(/^qwen4-35b-a3b-/i, '');
  const extra = qwen4GgufBuildOf(localName);
  if (extra) return extra;
  const native = /^sc117-(compact|balanced|ultra)$/i.exec(localName);
  if (native) return native[1][0].toUpperCase() + native[1].slice(1).toLowerCase();''')
p.write_text(s)

resources = APP / 'desktop/src-tauri/resources'
(resources / 'node').mkdir(exist_ok=True)
(resources / 'harness').mkdir(exist_ok=True)
shutil.copy2(W / 'toolchain/node-v24.12.0-linux-x64/bin/node', resources / 'node/node')
print('Prepared PolyStrata desktop with Strata 0.2.28 UI and pinned Qwen4 variations.')
