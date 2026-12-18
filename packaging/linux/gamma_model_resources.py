"""Download checksum-pinned model resources when the selected feature needs them."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import tarfile
import urllib.request


@contextlib.contextmanager
def prepare_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.prepare.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def resource_home(package):
    data = Path(os.environ.get('XDG_DATA_HOME', Path.home() / '.local/share'))
    root = data / 'polystrata/model-resources'
    root.mkdir(parents=True, exist_ok=True)
    legacy = data / 'polystrata/app/terminal/engine-poly/rocm'
    if legacy.is_dir() and not legacy.is_symlink() and not (root / 'rocm').exists():
        legacy.rename(root / 'rocm')
    engines = package / 'engines/qwen4-dflash2'
    if engines.is_dir():
        for item in engines.iterdir():
            if item.name.startswith('strata') or item.name.endswith('.json'):
                dest = root / item.name
                if dest.is_symlink():
                    if dest.resolve() == item.resolve():
                        continue
                    dest.unlink()
                if not dest.exists():
                    dest.symlink_to(item)
    return root


def fetch(row, dest):
    print(json.dumps({'file': row['name'], 'bytes': row['bytes'], 'done': 0}), flush=True)
    digest = hashlib.sha256() if "sha256" in row else hashlib.sha1()
    if "git_sha1" in row:
        digest.update(f"blob {row['bytes']}\0".encode())
    done = 0
    reported = 0
    step = 8 * 1024 * 1024
    with urllib.request.urlopen(row['url'], timeout=60) as response, dest.open('wb') as output:
        for chunk in iter(lambda: response.read(1024 * 1024), b''):
            digest.update(chunk)
            output.write(chunk)
            done += len(chunk)
            if done - reported >= step or done == row['bytes']:
                reported = done
                print(json.dumps({'file': row['name'], 'bytes': row['bytes'], 'done': done}), flush=True)
    if dest.stat().st_size != row['bytes'] or digest.hexdigest() != row.get('sha256', row.get('git_sha1')):
        raise ValueError('Downloaded resource checksum mismatch: ' + row['name'])


def run_converter(argv):
    proc = subprocess.Popen(argv, stdout=sys.stderr, stderr=sys.stderr)
    try:
        if proc.wait() != 0:
            raise RuntimeError('Model resource conversion failed')
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def ensure(package, root, kind):
    if kind == "nemoMtp":
        import nemo_mtp
        return nemo_mtp.ensure(root)
    manifest = json.loads((package / 'integrations/model-resources.json').read_text())
    recipe = manifest[kind]
    marker = root / ('.' + kind + '.json')
    try:
        stamp = json.loads(marker.read_text())
        # The host calls for a projector only after the SHA-256 check failed
        # or the file went missing. A size-only marker cannot repair corruption.
        if not kind.endswith('Vision') and stamp['recipe'] == recipe and all((root / n).stat().st_size == size for n, size in stamp['files'].items()):
            return
    except (OSError, KeyError, ValueError):
        pass
    ready = recipe.get('ready_files')
    if recipe['mode'] == 'copy':
        ready = {str(Path(recipe.get('prefix', '')) / row['name']): row for row in recipe['files']}
    if ready:
        valid = True
        for name, row in ready.items():
            file = root / name
            if not file.is_file() or file.stat().st_size != row['bytes']:
                valid = False
                break
            with file.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != row['sha256']:
                    valid = False
                    break
        if valid:
            if recipe['mode'] == 'mtp':
                (root / 'mtp-20261207/source.json').write_text(json.dumps(recipe))
            marker.write_text(json.dumps({'recipe': recipe, 'files': {name: row['bytes'] for name, row in ready.items()}}))
            return
    if os.environ.get('STRATA_OFFLINE') == '1':
        raise RuntimeError('The selected feature needs model resources. Disable offline mode to download them.')
    marker.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix='.prepare-', dir=root) as folder:
        work = Path(folder)
        raw = work / 'raw'
        out = work / 'out'
        raw.mkdir()
        out.mkdir()
        for row in recipe['files']:
            fetch(row, raw / row['name'])
        if recipe['mode'] == 'gpu':
            with tarfile.open(raw / recipe['files'][0]['name']) as archive:
                archive.extractall(out, members=[m for m in archive.getmembers() if m.name.removeprefix('./').startswith('rocm/')], filter='data')
            if not (out / 'rocm/lib/libamdhip64.so.7').exists():
                raise ValueError('The hardware runtime archive has an unexpected layout')
        elif recipe['mode'] == 'draft':
            tools_dir = str(package / 'terminal/tools')
            if tools_dir not in sys.path:
                sys.path.insert(0, tools_dir)
            from dflash2_pack import pack
            (out / recipe['output']).parent.mkdir(parents=True, exist_ok=True)
            pack(str(raw / 'model.safetensors'), str(raw / 'config.json'), str(out / recipe['output']), say=lambda line: print(line, file=sys.stderr), source=recipe.get('source'), q4=recipe.get('q4', False), q4_selector=recipe.get('q4_selector', False))
        elif recipe['mode'] == 'mtp':
            run_converter([sys.executable, str(package / 'control/tools/qwen4_mtp_rt.py'), '--gguf', str(raw / recipe['files'][0]['name']), '--out', str(out / 'mtp-20261207'), '--experts', 'native'])
            (out / 'mtp-20261207/source.json').write_text(json.dumps(recipe))
        if recipe['mode'] == 'copy':
            for row in recipe['files']:
                dest = out / recipe.get('prefix', '') / row['name']
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    shutil.move(raw / row['name'], dest)
        files = {}
        for src in sorted(out.rglob('*')):
            if src.is_file() or src.is_symlink():
                relative = src.relative_to(out)
                dest = root / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(src, dest)
                files[str(relative)] = 0
        files = {name: (root / name).stat().st_size for name in files}
        pending = marker.with_suffix('.tmp')
        pending.write_text(json.dumps({'recipe': recipe, 'files': files}))
        pending.replace(marker)


def gpu_environment(config, env):
    package = env.get('POLYSTRATA_PACKAGE_ROOT')
    shared = env.get('POLYSTRATA_GPU_RUNTIME_DIR')
    if config.get('backend') != 'hip' or not package or not shared:
        return
    package = Path(package)
    root = Path(shared).parent.parent
    with prepare_lock(root):
        ensure(package, root, 'gpu')
    parts = [p for p in (env.get('LD_LIBRARY_PATH') or '').split(':') if p]
    if shared not in parts:
        env['LD_LIBRARY_PATH'] = ':'.join([shared, *parts])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('kinds', nargs='+')
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(130))
    with prepare_lock(args.root):
        for kind in args.kinds:
            ensure(args.package, args.root, kind)


if __name__ == '__main__':
    main()
