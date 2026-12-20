import tempfile
import unittest
from pathlib import Path

from serve.slate_memory import apply_env, launch_args, main_uses_slate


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
        want = ["--vram-reserve-mib", "0", "--ram-reserve-mib=24576", "--ctx", "131072"]
        self.assertEqual(launch_args("strata", saved), want)
        self.assertEqual(launch_args("strata", want), want)
        self.assertEqual(saved[1:3], ["5120", "--ram-reserve-mib=24576"])
        self.assertEqual(launch_args("strata-poly", []), ["--vram-reserve-mib", "0"])
        self.assertEqual(launch_args("other-engine", []), [])

    def test_flash_next_preserves_expert_cache_headroom(self):
        for reserve in (["--vram-reserve-mib", "4915"], ["--vram-reserve-mib=2048"],
                        ["--vram-reserve-mib", "0"], []):
            with self.subTest(reserve=reserve):
                args = ["--expert-cache", "auto", "--ple-io", "direct", "--kv-resident", "32768", *reserve]
                self.assertEqual(launch_args("/engine/strata-flash-next", list(args)), args)

    def test_poly_slate_uses_full_vram_and_preserves_system_ram_reserves(self):
        for before, expected in [
            (["--vram-reserve-mib", "4096"], ["--vram-reserve-mib", "0"]),
            (["--vram-reserve-mib=4096"], ["--vram-reserve-mib=0"]),
        ]:
            rest = ["--max-context", "393216", "--draft-model", "draft", "--kv-whole", "--ple-direct"]
            saved = before + rest + ["--ram-keep-gib", "24"]
            launch = launch_args("/engine/strata-poly", saved)
            self.assertEqual(launch, expected + rest + ["--ram-keep-gib", "24"])
            self.assertEqual(launch_args("strata-poly", launch), launch)
            self.assertEqual(saved, before + rest + ["--ram-keep-gib", "24"])

    def test_apply_env_stages_hip_transfers_and_respects_user_overrides(self):
        cfg = {"backend": "hip"}
        non_slate = {"HIP_VISIBLE_DEVICES": "0", "POLYSTRATA_DRIVER_RESERVE": "1"}
        self.assertFalse(apply_env(cfg, non_slate, self.root))
        self.assertNotIn("POLYSTRATA_DRIVER_RESERVE", non_slate)
        self.assertNotIn("STRATA_ARENA_PIN_GIB", non_slate)

        slate_env = {"HIP_VISIBLE_DEVICES": "1", "STRATA_ARENA_PIN_GIB": "2", "STRATA_RAM_KEEP_GIB": "24"}
        self.assertTrue(apply_env(cfg, slate_env, self.root))
        self.assertEqual(slate_env["POLYSTRATA_DRIVER_RESERVE"], "1")
        self.assertEqual(slate_env["STRATA_RAM_KEEP_GIB"], "24")
        self.assertNotIn("STRATA_RESIDENT_HEADROOM_GIB", slate_env)
        self.assertEqual(slate_env["STRATA_ARENA_PIN_GIB"], "2")
        self.assertEqual(slate_env["STRATA_ARENA_LOCK"], "0")
        self.assertEqual(slate_env["STRATA_NO_ARENA_THP"], "1")
        self.assertEqual(slate_env["GPU_PINNED_MIN_XFER_SIZE"], "1000000")
