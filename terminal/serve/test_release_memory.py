"""Exercise cancellation with real child processes and an isolated AMD queue directory."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from strata_control import procs, release_memory
from strata_control.profiles import ProfileError
from serve.global_sampling import drain_loading_engine


@unittest.skipUnless(sys.platform == "linux", "Linux process and KFD lifecycle")
class ReleaseTests(unittest.TestCase):
    def test_cancel_and_retry(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(procs.paths, "state_base", return_value=Path(tmp)), \
                patch.object(release_memory, "KFD", Path(tmp)):
            marker = Path(tmp) / "app-1.releasing"
            script = """
import sys
allocated = bytearray(64 * 1024 * 1024)
print('loading', flush=True)
assert sys.stdin.readline().strip() == 'STOP'
assert sys.stdin.readline().strip() == 'QUIT'
"""
            for _ in range(2):
                with subprocess.Popen([sys.executable, "-c", script], text=True,
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE) as engine:
                    try:
                        self.assertEqual(engine.stdout.readline().strip(), "loading")
                        self.assertTrue(procs.write_record(engine.pid, 'engine', profile='app-1'))
                        release_memory.remember("app-1", marker)
                        queue = Path(tmp) / str(engine.pid)
                        queue.mkdir()
                        with self.assertRaises(ProfileError):
                            release_memory.wait("app-1", marker, timeout=0)
                        drain_loading_engine(engine)
                        self.assertEqual(engine.returncode, 0)
                        self.assertFalse(Path(f"/proc/{engine.pid}").exists())
                        with self.assertRaises(ProfileError):
                            release_memory.wait("app-1", marker, timeout=0)
                        timer = threading.Timer(0.1, queue.rmdir)
                        timer.start()
                        release_memory.wait("app-1", marker, timeout=3)
                        timer.join()
                        self.assertFalse(marker.exists())
                    finally:
                        if engine.poll() is None:
                            engine.kill()


if __name__ == "__main__":
    unittest.main()
