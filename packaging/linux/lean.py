"""Keep application code and one copy of the runtimes needed by the desktop."""
from pathlib import Path
import json
import shutil
import os
import subprocess


def compact(lib, repo):
    engines = lib / 'engines/qwen4-dflash2'
    keep = {'strata', 'strata-flash-next', 'strata-poly', 'BUILD.json', 'loop-supported.json'}
    for item in engines.iterdir():
        if item.name in keep:
            continue
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()
    (engines / 'strata-poly').unlink()
    os.link(lib / 'terminal/engine-poly/strata-poly', engines / 'strata-poly')
    flash = engines / 'flash-next-loop'
    flash.mkdir()
    shutil.copy2(repo / 'packaging/ubuntu/flash-next-loop-supported.json', flash)
    # The GPU runtime is a hardware component fetched on first use.
    shutil.rmtree(lib / 'terminal/engine-poly/rocm')
    python = lib / 'terminal/python'
    shutil.rmtree(lib / 'control/python')
    (lib / 'control/python').symlink_to('../terminal/python')
    for name in ('share', 'include'):
        shutil.rmtree(python / name, ignore_errors=True)
    for item in (python / 'bin').iterdir():
        if not item.name.startswith('python'):
            item.unlink()
    # LLVM preserves the BOLT layout of the portable Python executable.
    # GNU strip rewrites that binary incorrectly, so keep the original when
    # LLVM's tool is unavailable.
    strip = shutil.which('llvm-strip-21') or shutil.which('llvm-strip')
    if strip:
        for file in python.rglob('*'):
            if file.is_file() and not file.is_symlink():
                with file.open('rb') as stream:
                    elf = stream.read(4) == b'\x7fELF'
                if elf:
                    subprocess.run([strip, '--strip-debug', str(file)], check=True)
    for runtime_dir in (lib / 'control', lib / 'terminal'):
        for name in ('tests', 'bench', 'ref', 'crates'):
            shutil.rmtree(runtime_dir / name, ignore_errors=True)
        for item in runtime_dir.rglob('__pycache__'):
            if python not in item.parents:
                shutil.rmtree(item, ignore_errors=True)
    # The app uses its help files. Research figures, benchmark captures and
    # source-only test reports are available in the repository.
    shutil.rmtree(lib / 'docs')
    (lib / 'docs').mkdir()
    for name in ('INSTALL.md', 'TERMINAL.md', 'SOURCE_INSTALL.md'):
        source = repo / 'upstream/polystrata/docs' / name
        if source.exists():
            shutil.copy2(source, lib / 'docs' / name)
    shutil.copy2(repo / 'docs/GAMMA_RENDERING.md', lib / 'docs/GAMMA_RENDERING.md')
    for name in ('gamma_model_resources.py', 'model-resources.json'):
        shutil.copy2(repo / 'packaging/ubuntu' / name, lib / 'integrations' / name)
    # The native Qwen4 converter is used only after MTP is selected.
    shutil.copy2(repo / 'terminal/tools/qwen4_mtp_rt.py', lib / 'control/tools/qwen4_mtp_rt.py')
    shutil.copy2(repo / 'packaging/ubuntu/polystrata-launcher.py', lib.parent.parent / 'bin/polystrata')
    (lib.parent.parent / 'bin/polystrata').chmod(0o755)
    build_file = engines / 'BUILD.json'
    info = json.loads(build_file.read_text())
    info['model_resources_bundled'] = False
    build_file.write_text(json.dumps(info, indent=2) + '\n')
