"""Exercise the same --gguf-dir entry point as the desktop installer."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'upstream/polystrata/terminal'))
import setup


class PolyVerificationTest(unittest.TestCase):
    def test_poly_own_cache(self):
        with tempfile.TemporaryDirectory() as root, patch.multiple(
            setup, CONTROL=True, _CONTROL_HOME=Path(root), _OWN_DIRS=[]
        ):
            folder = Path(root) / "models"
            folder.mkdir()
            setup.own_files_in(folder)
            shard = folder / 'model.gguf'
            data = b'GGUF fake test'
            shard.write_bytes(data)
            st = shard.stat()
            sha = hashlib.sha256(data).hexdigest()
            args = shard, len(data), sha
            with patch.object(setup, '_hash_file', wraps=setup._hash_file) as hashed:
                setup.verify_poly_own(*args, 'thinkingcap-qwen4')
                self.assertEqual(setup.mark_text(shard), 'sha256 ' + sha)
                self.assertEqual(hashed.call_count, 1)
                setup.verify_poly_own(*args, 'thinkingcap-qwen4')
                self.assertEqual(hashed.call_count, 1)
                self.assertEqual(list(folder.iterdir()), [shard])
                shard.write_bytes(data[:-1] + b'!')
                os.utime(shard, ns=(st.st_atime_ns, st.st_mtime_ns))
                # An old sidecar must not override the changed file identity.
                shard.with_suffix('.gguf.done').write_text('sha256 ' + sha)
                self.assertFalse(setup.sha256_matches(*args))
                self.assertEqual(hashed.call_count, 2)


if __name__ == '__main__':
    unittest.main()
