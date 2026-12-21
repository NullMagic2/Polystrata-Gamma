"""Download checksum-pinned model resources when the selected feature needs them."""
import argparse
import contextlib
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import tempfile
import tarfile
import time
import urllib.error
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


RETRYABLE_HTTP = {408, 429, 500, 502, 503, 504}
FETCH_ATTEMPTS = 6
FETCH_BACKOFF_S = (1, 2, 4, 8, 12)


@contextlib.contextmanager
def _prefer_ipv4(enabled):
    """Avoid broken IPv6 TLS routes on dual-stack hosts after a handshake/connect timeout."""
    if not enabled:
        yield
        return
    orig = socket.getaddrinfo

    def ipv4_first(host, port, family=0, type=0, proto=0, flags=0):
        if family in (0, socket.AF_UNSPEC):
            try:
                rows = orig(host, port, socket.AF_INET, type, proto, flags)
                if rows:
                    return rows
            except OSError:
                pass
        return orig(host, port, family, type, proto, flags)

    socket.getaddrinfo = ipv4_first
    try:
        yield
    finally:
        socket.getaddrinfo = orig


def _file_digest(path, row):
    digest = hashlib.sha256() if "sha256" in row else hashlib.sha1()
    if "git_sha1" in row:
        digest.update(f"blob {row['bytes']}\0".encode())
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _is_retryable(exc):
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in RETRYABLE_HTTP
    if isinstance(exc, urllib.error.URLError):
        reason = exc.reason
        if isinstance(reason, (FileNotFoundError, IsADirectoryError, PermissionError)):
            return False
        return True
    return isinstance(exc, (TimeoutError, socket.timeout, ssl.SSLError, ConnectionError, http.client.HTTPException))


def _is_timeout(exc):
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return True
    if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, (TimeoutError, socket.timeout)):
        return True
    return 'timed out' in str(exc).lower()


def fetch(row, dest):
    expected_bytes = row['bytes']
    expected_hash = row.get('sha256', row.get('git_sha1'))
    is_http = str(row['url']).lower().startswith(('http://', 'https://'))
    step = 8 * 1024 * 1024

    if dest.is_file():
        size = dest.stat().st_size
        if size == expected_bytes and _file_digest(dest, row) == expected_hash:
            print(json.dumps({'file': row['name'], 'bytes': expected_bytes, 'done': expected_bytes}), flush=True)
            return
        if size > expected_bytes or not is_http:
            dest.unlink(missing_ok=True)

    done = dest.stat().st_size if dest.is_file() else 0
    print(json.dumps({'file': row['name'], 'bytes': expected_bytes, 'done': done}), flush=True)
    use_ipv4 = False
    last_err = None
    for attempt in range(FETCH_ATTEMPTS):
        done = dest.stat().st_size if dest.is_file() else 0
        if done >= expected_bytes:
            break
        headers = {'User-Agent': 'Polystrata-Gamma/1.0'}
        if is_http and done > 0:
            headers['Range'] = f'bytes={done}-'
        req = urllib.request.Request(row['url'], headers=headers)
        timeout = 30 if attempt == 0 else 60
        try:
            with _prefer_ipv4(use_ipv4), urllib.request.urlopen(req, timeout=timeout) as response:
                status = getattr(response, 'status', 200)
                if is_http and done > 0:
                    cr = response.headers.get('Content-Range', '') if hasattr(response, 'headers') else ''
                    if status == 206 and cr.startswith(f'bytes {done}-'):
                        mode = 'ab'
                    else:
                        done = 0
                        mode = 'wb'
                else:
                    done = 0
                    mode = 'wb'
                reported = done
                with dest.open(mode) as output:
                    for chunk in iter(lambda: response.read(1024 * 1024), b''):
                        output.write(chunk)
                        done += len(chunk)
                        if done - reported >= step or done >= expected_bytes:
                            reported = done
                            print(json.dumps({'file': row['name'], 'bytes': expected_bytes, 'done': min(done, expected_bytes)}), flush=True)
            if done == expected_bytes:
                break
            raise http.client.IncompleteRead(b'', max(0, expected_bytes - done))
        except Exception as exc:
            last_err = exc
            if not _is_retryable(exc) or attempt + 1 >= FETCH_ATTEMPTS:
                raise
            if _is_timeout(exc):
                use_ipv4 = True
            wait = FETCH_BACKOFF_S[min(attempt, len(FETCH_BACKOFF_S) - 1)]
            print(f"[gamma_model_resources] retry {attempt + 1}/{FETCH_ATTEMPTS - 1} for {row['name']} after {exc} (ipv4={use_ipv4}, wait={wait}s)", file=sys.stderr, flush=True)
            time.sleep(wait)

    if not dest.is_file() or dest.stat().st_size != expected_bytes or _file_digest(dest, row) != expected_hash:
        dest.unlink(missing_ok=True)
        if last_err is not None and not dest.exists():
            raise ValueError('Downloaded resource checksum mismatch: ' + row['name']) from last_err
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
    raw = root / ('.partial-' + kind)
    raw.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.prepare-', dir=root) as folder:
        out = Path(folder) / 'out'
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
    shutil.rmtree(raw, ignore_errors=True)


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
