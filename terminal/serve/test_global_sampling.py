"""Regression checks for shared defaults and the three engine sampler paths."""
import json
import os
from pathlib import Path
import random
import tempfile
import threading
import unittest
from unittest.mock import patch

from serve import global_sampling as sampling


class Tokenizer:
    def encode(self, text):
        return [ord(text)]


class Engine:
    def __init__(self, info):
        self.info = info
        self.calls = []

    def generate(self, prompt, count, params, cancel):
        self.calls.append((prompt[:], params))
        bias = params.get("logit_bias", {})
        for _ in range(count):
            yield 4 if bias.get(3, 0) < -0.5 else 3


class SamplingTests(unittest.TestCase):
    def test_defaults_and_edits(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, XDG_CONFIG_HOME=directory):
            self.assertNotIn("temperature", sampling.read_defaults())
            self.assertEqual(sampling.read_defaults()["dry_multiplier"], 0)
            path = Path(directory) / "polystrata/sampling.json"
            path.parent.mkdir()
            path.write_text(json.dumps(dict(sampling.DEFAULTS, dry_allowed_length=4, temperature=0)))
            self.assertEqual(sampling.read_defaults()["temperature"], 0)
            self.assertEqual(sampling.read_defaults()["dry_allowed_length"], 4)
            path.write_text(json.dumps(dict(sampling.DEFAULTS, dry_allowed_length=2.5, dry_penalty_last_n=-0.9)))
            self.assertEqual(sampling.read_defaults()["dry_allowed_length"], 3)
            self.assertEqual(sampling.read_defaults()["dry_penalty_last_n"], -1)
            with self.assertRaises(ValueError):
                sampling.validate({"dry_allowed_length": 2.5})
        for key, invalid in (("dry_multiplier", -1), ("dry_base", 0.5), ("dry_allowed_length", True),
                             ("dry_penalty_last_n", -2), ("temperature", float("nan"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                sampling.validate({key: invalid})

    def test_index_matches_brute_force(self):
        rng = random.Random(12)
        for window in (0, 1, 4, -1):
            for allowed in (0, 1, 2, 3):
                values = dict(sampling.DEFAULTS, dry_penalty_last_n=window, dry_allowed_length=allowed)
                sequence = []
                history = sampling.DryHistory([], values, {0})
                for token in rng.choices(range(4), k=120):
                    sequence.append(token)
                    history.append(token)
                    recent = sequence if window < 0 else sequence[max(0, len(sequence)-window):]
                    expected = {}
                    for length in range(max(allowed, 1), len(recent)):
                        suffix = recent[-length:]
                        if 0 in suffix:
                            break
                        for start in range(len(recent)-length):
                            following = recent[start+length]
                            if recent[start:start+length] == suffix and following:
                                expected[following] = .8 * 1.75 ** (length-allowed)
                    actual = history.penalties()
                    self.assertEqual(actual.keys(), expected.keys(), (window, allowed, recent))
                    for token, penalty in actual.items():
                        self.assertAlmostEqual(penalty, min(200, expected[token]))

    def run_engine(self, engine, **overrides):
        return list(sampling.generate(engine, Tokenizer(), [1,2,3,1,2], 1,
                                      dict(sampling.DEFAULTS, **overrides), threading.Event()))

    def test_native_keys_and_disable(self):
        engine = Engine({"dry_sampling": 1})
        self.run_engine(engine)
        wire = sampling.wire_keys(engine.calls[0][1])
        for key, value in sampling.DEFAULTS.items():
            if key.startswith("dry_"):
                self.assertIn(f" {key}={value}", wire)
        self.assertEqual(sampling.wire_keys({"_gamma_dry_keys": " unsafe"}), "")
        self.run_engine(engine, dry_multiplier=0)
        self.assertEqual(sampling.wire_keys(engine.calls[-1][1]), "")

    def test_older_bias_engine_changes_token(self):
        engine = Engine({"logit_bias": 1})
        self.assertEqual(self.run_engine(engine), [4])
        self.assertAlmostEqual(engine.calls[0][1]["logit_bias"][3], -0.8)
        self.assertEqual(self.run_engine(engine, dry_penalty_last_n=0), [3])
        self.assertEqual(self.run_engine(engine, logit_bias={"3": 1}), [3])

    def test_token_only_engine_rejects_without_leaking_history(self):
        class TokenOnly(Engine):
            def generate(self, prompt, count, params, cancel):
                self.calls.append((prompt[:], params))
                yield 3 if len(self.calls) == 1 else 4

        engine = TokenOnly({})
        self.assertEqual(self.run_engine(engine, dry_multiplier=100, seed=5), [4])
        self.assertEqual(engine.calls[0][0], engine.calls[1][0])
        self.assertNotEqual(engine.calls[0][1]["seed"], engine.calls[1][1]["seed"])

if __name__ == "__main__":
    unittest.main()
