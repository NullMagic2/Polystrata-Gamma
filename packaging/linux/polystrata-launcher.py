#!/usr/bin/python3
"""Linux launcher: keep setup's writable tree in the current user's data directory."""
import os
import shutil
from pathlib import Path
import subprocess
import sys


def build_tool_path(current: str, package: Path, *, home: Path | None = None) -> str:
    """Keep user ~/.local/bin first, then PolyStrata's bundled media tools (yt-dlp, deno) ahead of /usr/bin."""
    preferred: list[str] = []
    local_bin = (home or Path.home()) / '.local/bin'
    if local_bin.is_dir():
        preferred.append(str(local_bin))
    bundled_bin = package / 'tools/bin'
    if bundled_bin.is_dir():
        preferred.append(str(bundled_bin))
    parts = [p for p in current.split(os.pathsep) if p] if current else []
    ordered: list[str] = []
    for entry in (*preferred, *parts):
        if entry not in ordered:
            ordered.append(entry)
    return os.pathsep.join(ordered)


PACKAGE = Path(os.environ.get('POLYSTRATA_PACKAGE_ROOT', '/usr/lib/polystrata'))
os.environ['PATH'] = build_tool_path(os.environ.get('PATH', ''), PACKAGE)
VERSION = (PACKAGE / 'PACKAGE_VERSION').read_text().strip()
sys.path.insert(0, str(PACKAGE / 'integrations'))
from gamma_model_resources import prepare_lock, resource_home

os.environ.setdefault('POLYSTRATA_PACKAGE_ROOT', str(PACKAGE))
os.environ.setdefault('POLYSTRATA_GPU_RUNTIME_DIR', str(Path(os.environ.get('XDG_DATA_HOME', Path.home() / '.local/share')) / 'polystrata/model-resources/rocm/lib'))

args = sys.argv[1:]
if args == ['--version']:
    print('PolyStrata ' + VERSION)
    print('Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya')
    raise SystemExit(0)
if args and args[0] in ('--help', '-h'):
    print('''PolyStrata — local AI models
Qwen4 engine by Peasant Smith / Project Maya - https://github.com/mw00/project-maya

  polystrata                     Open the graphical desktop
  polystrata gui [options]       Open the restored upstream desktop
  polystrata terminal            Open the terminal interface
  polystrata setup [options]     Set up a model (asks before downloads)
  polystrata check               Check hardware without installing models
  polystrata catalog             List available models
  polystrata chat [options]      Chat or list installed models (--list-models)
  polystrata benchmark [options] Benchmark an installed model
  polystrata server [options]    Run the local API and web monitor
  polystrata <command>           Other upstream terminal commands
  polystrata --version           Print the package version

State: $XDG_DATA_HOME/polystrata/app (default ~/.local/share/polystrata/app).
Models and settings from Strata are preserved separately.
Server default: http://127.0.0.1:8080. No server starts on installation.
''')
    raise SystemExit(0)

if not args or args[0] == 'gui':
    data = Path(os.environ.get('XDG_DATA_HOME', str(Path.home() / '.local/share')))
    # Retain the model library, chats and presets from the removed desktop.
    shared = data / 'strata'
    env = {
        'POLYSTRATA_LOCAL_PACKAGE': '1',
        'POLYSTRATA_CATALOG': '1',
        'POLYSTRATA_QWEN4_DFLASH2_DIR': str(resource_home(PACKAGE)),
        'POLYSTRATA_MEMORY_GUARD_LIBRARY': str(PACKAGE / 'integrations/libpolystrata-memory-guard.so'),
        'POLYSTRATA_ROOT': str(PACKAGE / 'terminal'),
        'POLYSTRATA_GPU_RUNTIME_DIR': str(resource_home(PACKAGE) / 'rocm/lib'),
        'STRATA_NO_HANDOVER': '1',
        'STRATA_HOME': str(Path.home() / '.strata'),
        'STRATA_COMPONENTS_DIR': str(shared / 'components'),
        'STRATA_INSTALL_DIR': str(shared / 'install'),
        'STRATA_SETTINGS_FILE': str(shared / 'app-settings.json'),
        'STRATA_CONTROL_DIR': str(PACKAGE / 'control'),
        'STRATA_HARNESS_DIR': str(PACKAGE / 'harness'),
        'STRATA_APP_SESSION_FILE': str(data / 'polystrata/app-session.json'),
        'STRATA_DESKTOP_DATA_DIR': str(data / 'ai.polystrata.desktop'),
        'STRATA_RUNTIME_DIR': str(data / 'polystrata/runtime'),
    }
    for key, value in env.items():
        os.environ.setdefault(key, value)
    binary = str(PACKAGE / 'polystrata-desktop')
    os.execv(binary, [binary, *(args[1:] if args else [])])

base = Path(os.environ.get('XDG_DATA_HOME', str(Path.home() / '.local/share'))) / 'polystrata'
app = base / 'app'
with prepare_lock(base):
    marker = app / 'PACKAGE_VERSION'
    if not marker.exists() or marker.read_text().strip() != VERSION:
        print('Preparing PolyStrata for your account…', flush=True)
        # On upgrades copy packaged paths only, preserving generated configs and models.
        if (app / 'control').is_symlink() and not (PACKAGE / 'control').is_symlink():
            (app / 'control').unlink()
        cached_python = app / 'control/python'
        if (PACKAGE / 'control/python').is_symlink() and cached_python.is_dir() and not cached_python.is_symlink():
            shutil.rmtree(cached_python)
        resource_home(PACKAGE)
        try:
            subprocess.run(['cp', '-r', '--reflink=auto', '--no-preserve=ownership', str(PACKAGE) + '/.', str(app)], check=True)
        except BaseException:
            marker.unlink(missing_ok=True)
            raise
        marker.write_text(VERSION + '\n')

terminal = app / 'terminal'
if args == ['prepare']:
    print(terminal)
    raise SystemExit(0)
py = terminal / 'python/bin/python3'
os.environ['PYTHONNOUSERSITE'] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for key in ('PYTHONHOME', 'PYTHONPATH'):
    os.environ.pop(key, None)
if args and args[0] == 'setup':
    cmd = [str(py), str(terminal / 'setup.py'), *args[1:]]
elif args and args[0] in ('check', 'catalog'):
    cmd = [str(py), str(terminal / 'setup.py'), '--check' if args[0] == 'check' else '--list-models', *args[1:]]
elif args and args[0] in ('chat', 'benchmark'):
    cmd = [str(py), str(terminal / 'polystrata.py'), *args]
elif args and args[0] == 'server':
    cmd = [str(py), str(terminal / 'serve/server.py'), *args[1:]]
else:
    cmd = [str(py), str(terminal / 'strata.py'), *(['launch', *args[1:]] if args and args[0] == 'terminal' else args)]
os.chdir(terminal)
os.execv(str(py), cmd)
