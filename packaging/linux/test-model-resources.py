"""Exercise tiny model-resource transactions and cancellation without weights."""
import hashlib
import importlib.util
import os
from unittest.mock import patch
import json
from pathlib import Path
import subprocess
import struct
import sys
import tempfile
import time
import unittest

spec = importlib.util.spec_from_file_location('resources', Path(__file__).with_name('gamma_model_resources.py'))
resources = importlib.util.module_from_spec(spec)
spec.loader.exec_module(resources)


class ResourceTests(unittest.TestCase):
    def test_repair_same_size_corrupt_projector(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'integrations').mkdir()
            cache = root / 'cache'
            cache.mkdir()
            source = root / 'mmproj.gguf'
            source.write_bytes(b'projector')
            recipe = dict(mode='copy', prefix='example', files=[dict(
                name=source.name, url=source.as_uri(), bytes=source.stat().st_size,
                sha256=hashlib.sha256(source.read_bytes()).hexdigest())])
            (root / 'integrations/model-resources.json').write_text(json.dumps({'testVision': recipe}))
            resources.ensure(root, cache, 'testVision')
            dest = cache / 'example' / source.name
            dest.write_bytes(b'corrupted')
            resources.ensure(root, cache, 'testVision')
            self.assertEqual(dest.read_bytes(), source.read_bytes())

    def test_verified_download_is_cached_and_incomplete_files_are_repaired(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / 'package'
            (package / 'integrations').mkdir(parents=True)
            cache = root / 'cache'
            cache.mkdir()
            source = root / 'tiny.bin'
            source.write_bytes(b'example weights')
            recipe = {'mode': 'copy', 'prefix': 'model', 'files': [{'name': 'tiny.bin', 'url': source.as_uri(),
                'bytes': source.stat().st_size, 'sha256': hashlib.sha256(source.read_bytes()).hexdigest()}]}
            (package / 'integrations/model-resources.json').write_text(json.dumps({'tiny': recipe}))
            resources.ensure(package, cache, 'tiny')
            self.assertEqual((cache / 'model/tiny.bin').read_bytes(), source.read_bytes())
            source.unlink()
            resources.ensure(package, cache, 'tiny')
            (cache / 'model/tiny.bin').write_bytes(b'broken')
            with self.assertRaises(Exception):
                resources.ensure(package, cache, 'tiny')
            self.assertFalse((cache / '.tiny.json').exists())

    def test_separately_downloaded_adapter_can_be_used_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'integrations').mkdir()
            cache = root / 'cache'
            cache.mkdir()
            (cache / 'adapter.bin').write_bytes(b'adapter')
            recipe = {'mode': 'copy', 'files': [{'name': 'adapter.bin', 'url': 'https://invalid.example/adapter',
                'bytes': 7, 'sha256': hashlib.sha256(b'adapter').hexdigest()}]}
            (root / 'integrations/model-resources.json').write_text(json.dumps({'loop': recipe}))
            with patch.dict(os.environ, {'STRATA_OFFLINE': '1'}):
                resources.ensure(root, cache, 'loop')
            self.assertTrue((cache / '.loop.json').exists())

    def test_each_drafter_uses_its_validated_runtime_format(self):
        tools = Path(__file__).resolve().parents[2] / 'upstream/polystrata/terminal/tools'
        sys.path.insert(0, str(tools))
        import test_dflash2_pack as fixture
        catalog = json.loads(Path(__file__).with_name('model-resources.json').read_text())
        for kind, matrix_type, selector_type in [('q4draft', 'q8_0', 'bf16'), ('flashdraft', 'q4_0', 'q4_0')]:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / 'integrations').mkdir()
                (root / 'terminal').mkdir()
                (root / 'terminal/tools').symlink_to(tools)
                cache = root / 'cache'
                cache.mkdir()
                fixture.write_safetensors(root / 'model.safetensors', fixture.tensors())
                (root / 'config.json').write_text(json.dumps(fixture.CFG))
                recipe = dict(catalog[kind])
                recipe['files'] = []
                for name in ['model.safetensors', 'config.json']:
                    file = root / name
                    recipe['files'].append({'name': name, 'bytes': file.stat().st_size,
                        'sha256': hashlib.sha256(file.read_bytes()).hexdigest(), 'url': file.as_uri()})
                (root / 'integrations/model-resources.json').write_text(json.dumps({kind: recipe}))
                resources.ensure(root, cache, kind)
                data = (cache / recipe['output']).read_bytes()
                length = struct.unpack('<I', data[8:12])[0]
                index = data[12:12 + length].decode()
                self.assertIn('t fc.weight ' + matrix_type + ' ', index)
                self.assertIn('t candidate_selector.predecessor_codebook ' + selector_type + ' ', index)
                self.assertIn('cfg source ' + recipe['source'], index)

    def test_stopping_conversion_reaps_its_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            pidfile = Path(tmp) / 'pid'
            command = [sys.executable, '-c', f'import os,time;open({str(pidfile)!r},"w").write(str(os.getpid()));time.sleep(60)']
            script = f'import sys;sys.path.insert(0,{str(Path(__file__).parent)!r});import gamma_model_resources as r;import signal;signal.signal(signal.SIGTERM,lambda *_:sys.exit(130));r.run_converter({command!r})'
            proc = subprocess.Popen([sys.executable, '-c', script])
            try:
                for _ in range(100):
                    if pidfile.exists():
                        break
                    time.sleep(.02)
                self.assertTrue(pidfile.exists())
                child = int(pidfile.read_text())
                proc.terminate()
                proc.wait(timeout=10)
                self.assertFalse(Path(f'/proc/{child}').exists())
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()

    def test_fetch_retries_ssl_handshake_timeout_and_resumes_range(self):
        import io
        import urllib.error

        payload = b'0123456789abcdef' * 4
        calls = []

        class FakeResp:
            def __init__(self, data, status=200, content_range=''):
                self._buf = io.BytesIO(data)
                self.status = status
                self.headers = {'Content-Range': content_range} if content_range else {}

            def read(self, n=-1):
                return self._buf.read(n)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=60):
            calls.append((req.get_header('Range'), timeout))
            if len(calls) == 1:
                raise urllib.error.URLError(TimeoutError('_ssl.c:993: The handshake operation timed out'))
            if len(calls) == 2:
                # Truncated mid-stream transfer
                return FakeResp(payload[:20], status=200)
            # Resumed via Range: bytes=20-
            self.assertEqual(req.get_header('Range'), 'bytes=20-')
            return FakeResp(payload[20:], status=206, content_range=f'bytes 20-{len(payload)-1}/{len(payload)}')

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / 'model.safetensors'
            row = {
                'name': 'model.safetensors',
                'url': 'https://huggingface.co/example/model.safetensors',
                'bytes': len(payload),
                'sha256': hashlib.sha256(payload).hexdigest(),
            }
            with patch.object(resources.urllib.request, 'urlopen', side_effect=fake_urlopen), \
                 patch.object(resources.time, 'sleep'):
                resources.fetch(row, dest)
            self.assertEqual(len(calls), 3)
            self.assertEqual(dest.read_bytes(), payload)


if __name__ == '__main__':
    unittest.main()
