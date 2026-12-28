"""Tests for Muse Glimmer 1.5 GGUF preparation and llama4 tokenizer extraction."""
import json
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
POLY_TERM = REPO / "upstream/polystrata/terminal"
for p in (str(ROOT), str(POLY_TERM / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

import muse_glimmer  # noqa: E402
import poly_gguf  # noqa: E402
import strata_tokenizer  # noqa: E402


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _make_muse_gguf(path: Path, pre: str = "llama4", arch: str = "muse-glimmer", context_length: int | None = None) -> None:
    # Build minimal valid GGUF v3 with full GPT-2 byte alphabet + 1 merge + chat_template
    byte_tokens = [strata_tokenizer.BYTE_TO_UNICODE[i] for i in range(256)]
    tokens = byte_tokens + ["ab", "<|begin_of_text|>", "<|eot|>"]
    token_types = [1] * 256 + [1, 3, 3]
    merges = ["a b"]
    chat_tpl = "<|begin_of_text|>{% for m in messages %}{{ m.content }}{% endfor %}"
    kv_count = 8 + (1 if context_length is not None else 0)

    parts = [
        b"GGUF",
        struct.pack("<I", 3),  # version
        struct.pack("<Q", 0),  # tensors
        struct.pack("<Q", kv_count),  # kv count
    ]
    # 1. general.architecture
    parts.extend([_gguf_str("general.architecture"), struct.pack("<I", 8), _gguf_str(arch)])
    if context_length is not None:
        parts.extend([_gguf_str(f"{arch}.context_length"), struct.pack("<I", 4), struct.pack("<I", context_length)])
    # 2. tokenizer.ggml.model
    parts.extend([_gguf_str("tokenizer.ggml.model"), struct.pack("<I", 8), _gguf_str("gpt2")])
    # 3. tokenizer.ggml.pre
    parts.extend([_gguf_str("tokenizer.ggml.pre"), struct.pack("<I", 8), _gguf_str(pre)])
    # 4. tokenizer.ggml.tokens
    parts.extend([_gguf_str("tokenizer.ggml.tokens"), struct.pack("<I", 9), struct.pack("<I", 8), struct.pack("<Q", len(tokens))])
    for t in tokens:
        parts.append(_gguf_str(t))
    # 5. tokenizer.ggml.merges
    parts.extend([_gguf_str("tokenizer.ggml.merges"), struct.pack("<I", 9), struct.pack("<I", 8), struct.pack("<Q", len(merges))])
    for m in merges:
        parts.append(_gguf_str(m))
    # 6. tokenizer.ggml.token_type
    parts.extend([_gguf_str("tokenizer.ggml.token_type"), struct.pack("<I", 9), struct.pack("<I", 5), struct.pack("<Q", len(token_types))])
    parts.append(struct.pack(f"<{len(token_types)}i", *token_types))
    # 7. tokenizer.ggml.bos_token_id
    parts.extend([_gguf_str("tokenizer.ggml.bos_token_id"), struct.pack("<I", 4), struct.pack("<I", 257)])
    # 8. tokenizer.chat_template
    parts.extend([_gguf_str("tokenizer.chat_template"), struct.pack("<I", 8), _gguf_str(chat_tpl)])

    blob = b"".join(parts)
    pad = (32 - (len(blob) % 32)) % 32
    path.write_bytes(blob + b"\x00" * pad)


class MuseGlimmerPackagingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="muse-glimmer-pkg-"))
        self.root = self.tmp / "terminal"
        self.install = self.tmp / "install"
        (self.root / "engine-poly").mkdir(parents=True)
        (self.root / "engine-poly/strata-poly").write_text("#!/bin/sh\n")
        (self.root / "tools").mkdir(parents=True)
        shutil.copy2(POLY_TERM / "tools/strata_tokenizer.py", self.root / "tools/strata_tokenizer.py")
        shutil.copy2(POLY_TERM / "tools/gguf_reader.py", self.root / "tools/gguf_reader.py")
        self.install.mkdir(parents=True)
        self.hw = {"engine_vendor": "amd", "gpus": [{"index": 0, "vendor": "amd", "arch": "gfx1100", "usable": True}]}

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_llama4_pre_tokenizer_supported(self):
        self.assertEqual(strata_tokenizer.pre_tokenizer_kind("llama4"), "poly")
        self.assertEqual(strata_tokenizer.pre_tokenizer_kind("gpt-4o"), "poly")

    def test_prepare_hub_download_writes_config_and_tokenizer(self):
        hf_dir = self.tmp / "hf-123456"
        hf_dir.mkdir()
        gguf = hf_dir / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"
        _make_muse_gguf(gguf, pre="llama4")

        res = muse_glimmer.prepare(
            self.root,
            self.install,
            self.hw,
            dict(
                family="muse-glimmer",
                model="hf-0123456789abcdef",
                confirm=True,
                gguf_dir=str(hf_dir),
                context=32768,
                kv="int8",
                custom_label="Muse-Glimmer-1.5-30B-UD-Q4_K_XL",
            ),
            "/usr/lib/polystrata/runtime",
        )
        self.assertEqual(res["install"]["exit_code"], 0)
        self.assertFalse(res["install"]["running"])
        run_id = res["install"]["run_id"]
        self.assertEqual(run_id, "muse-glimmer-hf-0123456789abcdef")

        cfg = json.loads((self.install / f"strata-{run_id}.json").read_text())
        self.assertEqual(cfg["arch"], "muse-glimmer")
        self.assertEqual(cfg["backend"], "hip")
        self.assertEqual(cfg["drafting"], "auto")
        self.assertEqual(cfg["display_name"], "Muse-Glimmer-1.5-30B-UD-Q4_K_XL")
        self.assertIn("--kv", cfg["args"])
        self.assertIn("q8_0", cfg["args"])

        tok_dir = Path(cfg["tokenizer"])
        for fname in ("tokenizer.json", "vocab.json", "merges.txt", "token_type.json", "chat_template.jinja"):
            self.assertTrue((tok_dir / fname).is_file(), fname)
        tk = strata_tokenizer.Tokenizer.from_dir(tok_dir)
        self.assertEqual(tk.pre, "llama4")
        self.assertEqual(tk.decode(tk.encode("ab 12345")), "ab 12345")

    def test_generalized_poly_families_prepare_from_metadata_regardless_of_filename(self):
        cases = [
            ("inkling-2-mini", "inkling2_loop", "qwen35", 4_194_304, "q8_0", "subquadratic", "arbitrary-weights-file.gguf"),
            ("glm", "glm5next", "qwen2", 131_072, None, "standard", "completely-renamed-build.gguf"),
            ("gemma4", "gemma4", "qwen2", 65_536, "int8", "auto", "my-custom-gemma.gguf"),
        ]
        nvidia_hw = {"engine_vendor": "nvidia", "gpus": [{"index": 0, "vendor": "nvidia", "usable": True}]}
        for idx, (family, arch, pre, ctx, expected_kv, attn, filename) in enumerate(cases):
            folder = self.tmp / f"case-{idx}"
            folder.mkdir()
            gguf = folder / filename
            _make_muse_gguf(gguf, pre=pre, arch=arch, context_length=ctx)
            res = poly_gguf.prepare(
                self.root,
                self.install,
                nvidia_hw,
                dict(
                    family=family,
                    model=f"local-{idx:016x}",
                    confirm=True,
                    gguf_dir=str(folder),
                    context=ctx,
                    kv="int8",
                    attention_mode=attn,
                ),
                "",
            )
            run_id = res["install"]["run_id"]
            cfg = json.loads((self.install / f"strata-{run_id}.json").read_text())
            self.assertEqual(cfg["arch"], arch)
            self.assertEqual(cfg["backend"], "cuda")
            self.assertEqual(cfg["base_family"], family)
            if expected_kv:
                self.assertIn("--kv", cfg["args"])
                self.assertIn(expected_kv, cfg["args"])
            else:
                self.assertNotIn("--kv", cfg["args"])
            if attn == "auto":
                self.assertNotIn("attention_mode", cfg)
            else:
                self.assertEqual(cfg["attention_mode"], attn)


if __name__ == "__main__":
    unittest.main()
