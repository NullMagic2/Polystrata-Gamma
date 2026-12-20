"""Exercise the native watchdog failure without a real GPU or an actual stall."""
from pathlib import Path
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server as S
from serve.frontend import ChatTemplate

STAGE = "reading the prompt (batched): waiting for the GPU (attention, router) at layer 0 of the prompt chunk from token 38208"
REPORT = f"""strata serve: no progress for 60 s during a request ({STAGE}) - stopping the engine so the server starts it again (issue #29)
strata serve: stall report (engine 0.1.75.0)
memory: 57303 MiB resident, 0 MiB in swap, 49638 MiB RAM available
GPU work paused by the graphics driver: 0 ms in this request
strata: released the verify window's GPU waits (#267): the GPU finished in 0 ms
"""


class Stalled(S.MockEngine):
    def __init__(self, tok, failure, *, partial=False, repeat=False):
        super().__init__(tok, "ok")
        self.failure, self.partial, self.repeat = failure, partial, repeat
        self.calls, self.restarts, self.up = [], 0, True

    def alive(self):
        return self.up

    def restart(self):
        self.restarts += 1
        self.up = True

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls.append(list(ids))
        if self.repeat or len(self.calls) == 1:
            yield None
            if self.partial:
                yield self.tok.encode("a")[0]
            self.up = False
            raise self.failure
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class PromptStall(unittest.TestCase):
    def error(self, report=REPORT, offset=0):
        eng = S.StrataEngine.__new__(S.StrataEngine)
        eng.proc = None
        with tempfile.TemporaryDirectory() as d:
            eng.log_path = Path(d) / "engine.log"
            eng.log_start = offset
            eng.log_path.write_text(report)
            return eng._engine_died()

    def reply(self, failure, **kwargs):
        tok = S.ByteTokenizer()
        self.engine = Stalled(tok, failure, **kwargs)
        svc = S.Service(self.engine, tok, ChatTemplate(Path(S.__file__).with_name("chat_template.jinja")))
        self.ids = tok.encode("earlier conversation and the new question")
        return list(svc.run(self.ids, False, None, 100, {}, threading.Event()))

    def test_prefill_restarts_once(self):
        error = self.error()
        self.assertIn("60 seconds", str(error))
        self.assertIn(STAGE, str(error))
        events = self.reply(error)
        self.assertEqual(self.engine.calls, [self.ids, self.ids])
        self.assertEqual(self.engine.restarts, 1)
        self.assertEqual("".join(e.text for k, e in events if k == "event" and e.kind == "content"), "ok")

    def test_no_loop_or_partial_replay(self):
        for options, count in [({"repeat": True}, 2), ({"partial": True}, 1)]:
            with self.assertRaises(S.EngineDied):
                self.reply(self.error(), **options)
            self.assertEqual(len(self.engine.calls), count)

    def test_no_replay_on_other_failures(self):
        for error in [self.error(REPORT.replace("finished in 0 ms", "did not finish within 5 s")),
                      self.error(REPORT.replace(STAGE, "generating a token")),
                      self.error(REPORT + "other failure", len(REPORT)), S.EngineDied("GPU fault")]:
            with self.assertRaises(S.EngineDied):
                self.reply(error)
            self.assertEqual(len(self.engine.calls), 1)


if __name__ == "__main__":
    unittest.main()
