"""Exercise tiny model-resource transactions and cancellation without weights."""
import hashlib
import importlib.util
import os
from unittest.mock import patch
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

spec = importlib.util.spec_from_file_location('resources', Path(__file__).with_name('gamma_model_resources.py'))
resources = importlib.util.module_from_spec(spec)
spec.loader.exec_module(resources)


class ResourceTests(unittest.TestCase):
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


if __name__ == '__main__':
    unittest.main()
