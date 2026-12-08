#!/usr/bin/env python3
"""Build a local amd64 Ubuntu package from verified upstream inputs."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'work/PolyStrata'
STAGE = ROOT / 'work/deb-root'
APP = STAGE / 'usr/lib/polystrata'
VERSION = '0.2.20+poly.12-2'
if STAGE.exists():
    shutil.rmtree(STAGE)
APP.mkdir(parents=True)

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

engine_archive = ROOT / 'work/polystrata-hip-rdna3.tar.gz'
assert digest(engine_archive) == 'dc780659aea70e0a72c57cd6a4fa0f23ea6f9359337ea18bea489ec976e8637f'
ignore = shutil.ignore_patterns('__pycache__', '*.pyc', '.git')
for folder in ('terminal', 'engine', 'docs'):
    shutil.copytree(SRC / folder, APP / folder, symlinks=True, ignore=ignore)
for name in ('setup.sh', 'polystrata.py', 'README.md', 'LICENSE', 'AGENTS.md'):
    shutil.copy2(SRC / name, APP / name)

bundle = ROOT / 'work/bundle/strata-terminal-0.1.66-linux-x86_64.tar.gz'
meta = json.loads(bundle.with_name(bundle.name.replace('.tar.gz', '.manifest.json')).read_text())
assert digest(bundle) == meta['sha256']
unpack = ROOT / 'work/unpacked-terminal'
unpack.mkdir(exist_ok=True)
with tarfile.open(bundle) as tf:
    tf.extractall(unpack, filter='data')
runtime_root = unpack / meta['name']
shutil.copytree(runtime_root / 'python', APP / 'terminal/python', symlinks=True)

# The upstream read-only Terminal archive strips pip. Setup's writable user tree
# needs it for optional tooling, so restore only the pinned interpreter's pip.
pbs = Path('/tmp/strata-packaging-cache/cpython-3.12.15_20261009-x86_64-unknown-linux-gnu-install_only.tar.gz')
assert digest(pbs) == meta['python']['sha256']
with tarfile.open(pbs) as tf:
    members = [m for m in tf.getmembers() if m.name.startswith(('python/lib/python3.12/ensurepip', 'python/lib/python3.12/site-packages/pip'))]
    tf.extractall(APP / 'terminal', members=members, filter='data')

engine = APP / 'terminal/engine-poly'
engine.mkdir()
with tarfile.open(engine_archive) as tf:
    tf.extractall(engine, filter='data')
sys.path.insert(0, str(SRC / 'terminal'))
import setup
engine_meta = json.loads((engine / 'BUILD.json').read_text())
assert setup.source_hash(setup.ENGINE_SOURCES) == engine_meta['src'], (setup.source_hash(setup.ENGINE_SOURCES), engine_meta['src'])
# Avoid reinstalling the same bundled, hash-locked runtime wheels on setup.
(APP / 'terminal/python/.strata-pip.json').write_text(json.dumps(setup.runtime_packages()))
(APP / 'terminal/python/.strata-pip.json.os').write_text('linux\n')
(APP / 'PACKAGE_VERSION').write_text(VERSION + '\n')
commit = subprocess.check_output(['git', '-C', str(SRC), 'rev-parse', 'HEAD'], text=True).strip()
(APP / 'COMMIT').write_text(commit + '\n')
(APP / 'terminal/COMMIT').write_text(commit + '\n')
(APP / 'terminal/VERSION').write_text('0.1.66\n')
desktop_src = ROOT / 'work/PolyStrata-desktop'
desktop_commit = subprocess.check_output(['git', '-C', str(desktop_src), 'rev-parse', 'HEAD'], text=True).strip()
desktop = desktop_src / 'app'
shutil.copytree(desktop / 'host/dist', APP / 'host/dist', symlinks=True)
shutil.copytree(desktop / 'host/server', APP / 'host/server', symlinks=True)
shutil.copy2(desktop / 'host/package.json', APP / 'host/package.json')
shutil.copy2(desktop / 'desktop/src-tauri/target/release/strata-desktop', APP / 'polystrata-desktop')
(APP / 'polystrata-desktop').chmod(0o755)
(APP / 'node').mkdir()
shutil.copy2(ROOT / 'work/toolchain/node-v24.12.0-linux-x64/bin/node', APP / 'node/node')
shutil.copytree(ROOT / 'work/original-runtime/usr/lib/Strata/harness', APP / 'harness', symlinks=True)
(APP / 'control').symlink_to('terminal', target_is_directory=True)
(APP / 'terminal/BUNDLE.json').write_text(json.dumps({'version': '0.1.66', 'target': 'linux-x86_64', 'source_commit': commit}))
provenance = {'package': 'polystrata', 'version': VERSION, 'source': 'https://github.com/simplexai-labs/PolyStrata', 'tag': 'v0.2.20-poly.12', 'commit': commit, 'desktop_tag': 'v0.2.19-poly.1', 'desktop_commit': desktop_commit, 'chat_runtime_source': 'https://github.com/Niko1221/Strata/releases/tag/v0.2.19', 'chat_runtime_archive_sha256': 'aac1935c8f2ee179c21e52249fbb8bd0ef9b45141a8054094abaa6dfbdb34d32', 'engine_sha256': digest(engine_archive), 'runtime_bundle': meta, 'local_changes': ['Restore original upstream Tauri desktop and Node host', 'PolyStrata branding and package resource lookup', 'Use current PolyStrata Control and AMD engine', 'Manage desktop updates through Ubuntu package', 'Ubuntu launcher and desktop entry', 'Restore pinned pip for per-user setup', 'Seed setup runtime dependency stamp'], 'models_bundled': False}
(APP / 'PROVENANCE.json').write_text(json.dumps(provenance, indent=2) + '\n')
bin_dir = STAGE / 'usr/bin'
bin_dir.mkdir(parents=True)
shutil.copy2(ROOT / 'work/polystrata-launcher.py', bin_dir / 'polystrata')
(bin_dir / 'polystrata').chmod(0o755)
desktop_entry = STAGE / 'usr/share/applications/polystrata.desktop'
desktop_entry.parent.mkdir(parents=True)
desktop_entry.write_text('''[Desktop Entry]
Type=Application
Name=PolyStrata
Comment=Local AI models, chat, and model controls
Exec=polystrata gui
Icon=polystrata
Terminal=false
Categories=Development;
Keywords=AI;LLM;local;PolyStrata;
''')
icon = STAGE / 'usr/share/icons/hicolor/512x512/apps/polystrata.png'
icon.parent.mkdir(parents=True)
shutil.copy2(desktop / 'desktop/src-tauri/icons/icon.png', icon)
doc = STAGE / 'usr/share/doc/polystrata'
doc.mkdir(parents=True)
shutil.copy2(SRC / 'LICENSE', doc / 'copyright')
shutil.copy2(APP / 'PROVENANCE.json', doc / 'provenance.json')
diff = subprocess.check_output(['git', '-C', str(desktop_src), 'diff', '--', 'app'])
(doc / 'desktop-restoration.patch').write_bytes(diff)
(doc / 'README.Ubuntu').write_text('''PolyStrata local Ubuntu package, AMD RDNA3 (gfx1100/gfx1101/gfx1102/gfx1151).
Run polystrata to open the restored upstream graphical desktop.
The original desktop is from PolyStrata v0.2.19-poly.1; Control and the
AMD engine are from v0.2.20-poly.12. The interface was not redesigned.
Run polystrata terminal for the terminal interface, or polystrata --help.
Includes Python, runtime dependencies, source, and official AMD engine.
Model weights are not bundled or downloaded during installation.
First use prepares a writable copy under ~/.local/share/polystrata/app.
Keep servers on 127.0.0.1 unless configuring authentication for remote access.
Existing Strata model files, chats, profiles and components are preserved.
The upstream terminal's internal commands and component names still use strata.
''')
control = STAGE / 'DEBIAN'
control.mkdir()
size = sum(p.lstat().st_size for p in STAGE.rglob('*') if p.is_file()) // 1024
(control / 'control').write_text(f'''Package: polystrata
Version: {VERSION}
Section: science
Priority: optional
Architecture: amd64
Maintainer: Local package builder <local@localhost>
Installed-Size: {size}
Depends: python3, libc6 (>= 2.39), libstdc++6 (>= 12), libgcc-s1, libnuma1, libdrm2, libelf1t64 | libelf1, zlib1g, libwebkit2gtk-4.1-0, libgtk-3-0t64 | libgtk-3-0, libsoup-3.0-0, libjavascriptcoregtk-4.1-0, libdbus-1-3, libglib2.0-0t64 | libglib2.0-0, libcairo2, libgdk-pixbuf-2.0-0, libayatana-appindicator3-1
Recommends: x-terminal-emulator, xdg-utils
Conflicts: strata-desktop
Homepage: https://github.com/simplexai-labs/PolyStrata
Description: PolyStrata desktop and local AI server with AMD RDNA3 engine
 Self-contained local build of PolyStrata v0.2.20-poly.12 with its official
 HIP RDNA3 engine, pinned Python runtime and verified dependencies.
 Restores the original upstream graphical desktop, chat and model controls.
 Includes the terminal interface, local API, web monitor and model setup.
 Model weights are installed separately by the user.
''')
for script in ('postinst', 'postrm'):
    p = control / script
    p.write_text('#!/bin/sh\nset -e\nif command -v update-desktop-database >/dev/null 2>&1; then update-desktop-database -q /usr/share/applications || true; fi\n')
    p.chmod(0o755)
out = ROOT / 'outputs' / f'polystrata_{VERSION}_amd64.deb'
subprocess.run(['dpkg-deb', '--root-owner-group', '-Zzstd', '-z6', '--build', str(STAGE), str(out)], check=True)
(ROOT / 'outputs/SHA256SUMS').write_text(digest(out) + '  ' + out.name + '\n')
print(out)
