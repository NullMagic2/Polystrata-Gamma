import tempfile
import unittest
from pathlib import Path

from serve.slate_memory import launch_args, main_uses_slate


class SlateReservationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        topology = self.root / "class/kfd/kfd/topology/nodes"
        for index, driver in enumerate(("amdgpu", "slate_xtx_7900")):
            node = topology / str(index)
            node.mkdir(parents=True)
            minor = 133 - index
            (node / "properties").write_text(f"simd_count 192\ngfx_target_version 110000\ndrm_render_minor {minor}\n")
            device = self.root / f"class/drm/renderD{minor}/device"
            device.mkdir(parents=True)
            (self.root / driver).mkdir()
            (device / "driver").symlink_to(self.root / driver)

    def test_only_the_main_driver_owns_the_reservation(self):
        cfg = {"backend": "hip"}
        for mask, expected in [("0,1", True), ("1,0", False), ("0", False),
                               ("1", True), ("", False), ("2", False), ("bad", False)]:
            with self.subTest(mask=mask):
                self.assertEqual(main_uses_slate(cfg, {"HIP_VISIBLE_DEVICES": mask}, self.root), expected)
        self.assertFalse(main_uses_slate(cfg, {}, self.root))
        self.assertFalse(main_uses_slate({"backend": "cuda"}, {"HIP_VISIBLE_DEVICES": "1"}, self.root))
        self.assertFalse(main_uses_slate({**cfg, "gpu_none": True}, {"HIP_VISIBLE_DEVICES": "1"}, self.root))

    def test_clear_discretionary_flags_only_in_child_arguments(self):
        saved = ["--vram-reserve-mib", "5120", "--ram-reserve-mib=24576", "--ctx", "131072"]
        want = ["--vram-reserve-mib", "0", "--ram-reserve-mib=0", "--ctx", "131072"]
        self.assertEqual(launch_args("strata", saved), want)
        self.assertEqual(launch_args("strata", want), want)
        self.assertEqual(saved[1:3], ["5120", "--ram-reserve-mib=24576"])
        self.assertEqual(launch_args("strata-poly", []), ["--vram-reserve-mib", "4096"])
        self.assertEqual(launch_args("other-engine", []), [])

    def test_poly_slate_prefill_margin_only_limits_the_gpu_cache(self):
        for before, expected in [
            (["--vram-reserve-mib", "0"], ["--vram-reserve-mib", "4096"]),
            (["--vram-reserve-mib=0"], ["--vram-reserve-mib=4096"]),
        ]:
            rest = ["--max-context", "393216", "--draft-model", "draft", "--kv-whole", "--ple-direct"]
            saved = before + rest + ["--ram-keep-gib", "24"]
            launch = launch_args("/engine/strata-poly", saved)
            self.assertEqual(launch, expected + rest + ["--ram-keep-gib", "0"])
            self.assertEqual(launch_args("strata-poly", launch), launch)
            self.assertEqual(saved, before + rest + ["--ram-keep-gib", "24"])
