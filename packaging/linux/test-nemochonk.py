"""Offline tests. No weights, HIP device or Hub credentials required."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import nemochonk
import nemo_mtp
from io import BytesIO

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "upstream/polystrata/terminal"))
from serve.frontend import ChatTemplate, parser_for_template, images_of
from serve.nemochonk_vision import for_text_template
from tools.strata_tokenizer import TEKKEN_NUM3_PATTERN
import regex


class NemoChonkTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.hw = dict(gpus=[dict(index=1, arch="gfx1100:sramecc-")])

    def test_catalog(self):
        def catalog():
            return list(nemochonk.catalog(self.root, self.root, self.hw))
        self.assertEqual(catalog(), [])
        (self.root / "engine-poly").mkdir()
        (self.root / "engine-poly/maya-nemochonk").touch()
        rows = catalog()
        self.assertEqual([[len(v["polyHub"]["siblings"]) for v in f["sizes"]] for f in rows],
                         [[1, 1, 5, 6, 9], [1, 2]])
        self.assertTrue(all(not v["images"] for f in rows for v in f["sizes"]))
        release = self.root / "engine-poly/maya-l/maya-nemochonk"
        release.parent.mkdir()
        release.touch()
        for row in catalog():
            if row["family"] != "nemochonk-maya":
                for size in row["sizes"]:
                    self.assertEqual(size["images"], size["model"] in ("Q4_K_M", "Q6_K"))
                    self.assertEqual(size["polyDraft"], "mtp" if size["model"] in ("Q4_K_M", "Q6_K") else "none")
        maya = next(row for row in catalog() if row["family"] == "nemochonk-maya")
        size, = maya["sizes"]
        self.assertEqual(size["polyDraft"], "mtp")
        self.assertTrue(size["images"] and size["polyHub"]["projector"])
        self.assertEqual(len(size["polyHub"]["siblings"]), 2)
        self.hw["gpus"][0]["usable"] = False
        self.assertEqual(catalog(), [])
        self.hw = dict(gpus=[dict(index=0, arch="gfx1151")])
        self.assertEqual(catalog(), [])

    def test_text_template_image_order(self):
        messages = [{"role": "user", "content": [{"type": "image", "source": "first"},
                                                 {"type": "text", "text": "Compare with "},
                                                 {"type": "image", "source": "second"}]}]
        self.assertEqual(for_text_template(messages)[0]["content"], "[IMG]Compare with [IMG]")
        self.assertEqual(images_of(messages), ["first", "second"])

    def test_mtp_range_and_cache(self):
        data = b"head" * 32
        class Response(BytesIO):
            status = 206
            headers = {"Content-Range": f"bytes {nemo_mtp.START}-{nemo_mtp.START+127}/{nemo_mtp.START+128}"}
        spec = json.loads((Path(nemochonk.__file__).with_suffix(".json")).read_text())
        spec["nemochonk-maya"]["builds"]["MXFP4"][1][1] = nemo_mtp.START+128
        with patch.object(nemo_mtp, "LENGTH", len(data)), patch.object(Path, "read_text", return_value=json.dumps(spec)), \
             patch("urllib.request.urlopen") as get, patch("hashlib.sha256") as digest:
            digest.return_value.hexdigest.return_value = "05ba40a211d010bef922d9127323dc6e432e04cb3a23f47e546e82a077c68874"
            out = self.root / nemo_mtp.NAME
            for status, payload in [(200, data), (206, data[:64])]:
                get.return_value = Response(payload)
                get.return_value.status = status
                with self.assertRaises(ValueError):
                    nemo_mtp.ensure(self.root)
                self.assertFalse(out.exists())
            get.reset_mock()
            get.return_value = Response(data)
            nemo_mtp.ensure(self.root)
            nemo_mtp.ensure(self.root)
            get.assert_called_once()
            self.assertEqual(get.call_args.args[0].get_header("Range"), f"bytes={nemo_mtp.START}-{nemo_mtp.START+127}")
            self.assertEqual(out.read_bytes(), nemo_mtp.header()+data)
            self.assertEqual(len(nemo_mtp.header()) % 32, 0)

    def test_missing_part_and_context(self):
        args = dict(family="nemochonk", model="Q4_K_M", confirm=True, gguf_dir=str(self.root))
        with patch("nemochonk.subprocess.run") as run:
            with self.assertRaisesRegex(ValueError, "incomplete"):
                nemochonk.prepare(self.root, self.root, self.hw, args, "")
            with self.assertRaisesRegex(ValueError, "context"):
                nemochonk.prepare(self.root, self.root, self.hw, dict(args, context=1048577), "")
            run.assert_not_called()

    def test_maya_l_handoff(self):
        spec = dict(title="Maya-L", builds={"MXFP4": [["part.gguf", 4, ""]]},
                    projector=["vision/mmproj.gguf", 4, ""])
        args = dict(family="nemochonk-maya", model="MXFP4", confirm=True, gguf_dir=str(self.root))
        for name in ("part.gguf", "mmproj.gguf"):
            (self.root / name).write_bytes(b"GGUF")
        pack = self.root / "packs/nemochonk-maya-mxfp4/tokenizer"
        pack.mkdir(parents=True)
        for name in ("tokenizer.json", "chat_template.jinja", "merges.txt", "token_type.json", "vocab.json"):
            (pack / name).touch()
        with patch.dict(nemochonk.FAMILIES, {"nemochonk-maya": spec}), patch("nemochonk.subprocess.run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = "mtp usable: MTP block built into model"
            nemochonk.prepare(self.root, self.root, self.hw, args, "")
            cfg = json.loads((self.root / "strata-nemochonk-maya-mxfp4.json").read_text())
            self.assertEqual(Path(cfg["exe"]), self.root / "engine-poly/maya-l/maya-nemochonk")
            self.assertEqual(cfg["drafting"], "auto")
            self.assertTrue(cfg["vision"]["embedded"])
            self.assertIn("--info", run.call_args.args[0])
            run.return_value.stdout = "mtp missing"
            with self.assertRaisesRegex(ValueError, "MTP"):
                nemochonk.prepare(self.root, self.root, self.hw, args, "")

    def test_unsloth_mxfp4_shards_use_maya_l(self):
        model = "hf-0123456789abcdef"
        tag = "nemochonk-" + model
        pack = self.root / "packs" / tag / "tokenizer"
        pack.mkdir(parents=True)
        for name in ("tokenizer.json", "chat_template.jinja", "merges.txt", "token_type.json", "vocab.json"):
            (pack / name).touch()
        for i in (1, 2):
            (self.root / f"NemoChonk-UD-Q4_K_XL-{i:05}-of-00002.gguf").touch()
        args = dict(family="nemochonk", model=model, confirm=True, gguf_dir=str(self.root), mtp="on")
        with patch("nemochonk.subprocess.run") as run:
            run.return_value.returncode = 0
            nemochonk.prepare(self.root, self.root, self.hw, args, "")
        cfg = json.loads((self.root / f"strata-{tag}.json").read_text())
        self.assertEqual(Path(cfg["exe"]), self.root / "engine-poly/maya-l/maya-nemochonk")
        self.assertTrue(cfg["nemo_k"])
        self.assertEqual(cfg["drafting"], "mtp")
        self.assertIn("--info", run.call_args.args[0])

    def test_custom_named_mxfp4_gguf_uses_maya_l_and_persists_low_ram(self):
        import struct

        def pack_str(s):
            raw = s.encode("utf-8")
            return struct.pack("<Q", len(raw)) + raw

        gguf = self.root / "NemoChonk-Nano-95B-A7B-Abliterated-APEX-Quality.gguf"
        tensors = [
            ("token_embd.weight", 14, 256),
            ("blk.0.attn_q.weight", 8, 256),
            ("blk.2.ffn_up_exps.weight", 39, 256),
            ("blk.2.ffn_down_exps.weight", 39, 256),
        ]
        buf = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 1))
        buf += pack_str("general.architecture") + struct.pack("<I", 8) + pack_str("nemochonk")
        for tname, ttype, width in tensors:
            buf += pack_str(tname) + struct.pack("<IQIQ", 1, width, ttype, 0)
        buf += bytes((-len(buf)) % 32) + bytes(512)
        gguf.write_bytes(buf)

        model = "hf-69644f1782c53fcc"
        tag = "nemochonk-" + model
        pack = self.root / "packs" / tag / "tokenizer"
        pack.mkdir(parents=True)
        for name in ("tokenizer.json", "chat_template.jinja", "merges.txt", "token_type.json", "vocab.json"):
            (pack / name).touch()
        args = dict(family="nemochonk", model=model, confirm=True, gguf_dir=str(self.root), low_ram="mmap")
        with patch("nemochonk.subprocess.run") as run:
            run.return_value.returncode = 0
            nemochonk.prepare(self.root, self.root, self.hw, args, "")
        cfg = json.loads((self.root / f"strata-{tag}.json").read_text())
        self.assertEqual(Path(cfg["exe"]), self.root / "engine-poly/maya-l/maya-nemochonk")
        self.assertTrue(cfg["nemo_k"])
        self.assertTrue(cfg["mtp"])
        self.assertEqual(cfg["drafting"], "auto")
        self.assertEqual(cfg["ui_low_ram_mode"], "mmap")
        self.assertIn("--info", run.call_args.args[0])

        # Generalized IQ4_XS local GGUF import also routes to Maya-L with custom_label and drafting="auto".
        iq_gguf = self.root / "NemoChonk-Custom-IQ4_XS.gguf"
        iq_tensors = [
            ("token_embd.weight", 12, 256),
            ("blk.0.attn_q.weight", 23, 256),
            ("blk.2.ffn_up_exps.weight", 23, 256),
            ("blk.2.ffn_down_exps.weight", 21, 256),
        ]
        iq_buf = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(iq_tensors), 1))
        iq_buf += pack_str("general.architecture") + struct.pack("<I", 8) + pack_str("nemochonk")
        for tname, ttype, width in iq_tensors:
            iq_buf += pack_str(tname) + struct.pack("<IQIQ", 1, width, ttype, 0)
        iq_buf += bytes((-len(iq_buf)) % 32) + bytes(512)
        iq_gguf.write_bytes(iq_buf)

        local_model = "local-abcdef0123456789"
        local_tag = "nemochonk-" + local_model
        local_pack = self.root / "packs" / local_tag / "tokenizer"
        local_pack.mkdir(parents=True)
        for name in ("tokenizer.json", "chat_template.jinja", "merges.txt", "token_type.json", "vocab.json"):
            (local_pack / name).touch()
        local_args = dict(family="nemochonk", model=local_model, confirm=True, gguf_dir=str(iq_gguf), custom_label="My Local NemoChonk IQ4")
        with patch("nemochonk.subprocess.run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = "ok"
            nemochonk.prepare(self.root, self.root, self.hw, local_args, "")
        local_cfg = json.loads((self.root / f"strata-{local_tag}.json").read_text())
        self.assertEqual(Path(local_cfg["exe"]), self.root / "engine-poly/maya-l/maya-nemochonk")
        self.assertTrue(local_cfg["nemo_k"])
        self.assertEqual(local_cfg["drafting"], "auto")
        self.assertEqual(local_cfg["display_name"], "My Local NemoChonk IQ4")

        # 4D trailing-1 padded tensor shapes (e.g. Abiray quantizer) classify 1D norms as scalars and 2D/3D weights accurately.
        padded_gguf = self.root / "NemoChonk-Padded4D-IQ4_XS.gguf"
        padded_buf = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 5, 1))
        padded_buf += pack_str("general.architecture") + struct.pack("<I", 8) + pack_str("nemochonk")
        for tname, dims, ttype in (
            ("token_embd.weight", (256, 512, 1, 1), 8),
            ("output_norm.weight", (256, 1, 1, 1), 0),
            ("blk.0.attn_q.weight", (256, 256, 1, 1), 23),
            ("blk.40.nextn.eh_proj.weight", (512, 256, 1, 1), 8),
            ("blk.2.ffn_up_exps.weight", (256, 256, 64, 1), 23),
        ):
            padded_buf += pack_str(tname) + struct.pack("<I4QIQ", 4, *dims, ttype, 0)
        padded_buf += bytes((-len(padded_buf)) % 32) + bytes(512)
        padded_gguf.write_bytes(padded_buf)
        self.assertEqual(nemochonk.inspect_maya_l_gguf([padded_gguf]), (True, True))

    def test_tekken(self):
        self.assertEqual(regex.findall(TEKKEN_NUM3_PATTERN, "1234567"), ["1", "234", "567"])
        path = self.root / "chat_template.jinja"
        path.write_text("[MODEL_SETTINGS]{{ reasoning_effort }}[/MODEL_SETTINGS][INST]{{ messages[0].content }}[/INST]")
        template = ChatTemplate(path)
        self.assertIn("]low[", template.render([dict(role="user", content="Hello")], reasoning_effort="medium"))
        self.assertIn("]high[", template.render([dict(role="user", content="Hello")], reasoning_effort="high"))
        for chunks, expected in [(["[TH","INK]x[/TH","INK]y"], [("reasoning","x"),("content","y")]),
                                 (["hello"], [("content","hello")])]:
            parser = parser_for_template(template.source)()
            events = [event for chunk in chunks for event in parser.feed(chunk)] + parser.finish()
            self.assertEqual([(e.kind,e.text) for e in events], expected)


if __name__ == "__main__":
    unittest.main()
