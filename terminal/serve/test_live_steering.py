"""Exercise real HTTP and SSE routes with a deterministic CPU-only decoder."""
import json
from pathlib import Path
from urllib import request, error
import unittest
from serve.server import ByteTokenizer, MockEngine, Service, serve
from serve.frontend import ChatTemplate, OutputParser
from serve import live_steering


class Steering(unittest.TestCase):
    def test_isolation_and_expiry(self):
        key, server = "b"*48, object()
        req = {"id":key, "text":"one more thing"}
        with live_steering.listen(server, key) as turn:
            self.assertFalse(live_steering.submit(object(), req, 0))
            self.assertFalse(live_steering.submit(server, req, 0))
            self.assertIsNone(turn.take(ByteTokenizer(), OutputParser(), 8192))
        self.assertFalse(live_steering.submit(server, req, 0))

    def test_reasoning(self):
        self.exercise(True)

    def test_answer(self):
        self.exercise(False)

    def exercise(self, thinking):
        tok = ByteTokenizer()
        scripts = ["starting "*100, "continued</think>\n\nDone" if thinking else "Done"]
        eng = MockEngine(tok, scripts, max_context=8192, delay_s=.002)
        svc = Service(eng, tok, ChatTemplate(Path(__file__).with_name("chat_template.jinja")), model_name="qwen4-35b-a3b")
        server = serve(svc,port=0)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        def post(path, body):
            url = f"http://127.0.0.1:{server.server_port}/v1/{path}"
            return request.urlopen(request.Request(url,json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=12)

        key = "c"*48
        note = {"id":key, "text":"Please use Portuguese"}
        body = {"messages":[{"role":"user","content":"Say hello"}], "stream":True,
                "reasoning_effort":"high" if thinking else "none","gamma_live_id":key,
                "max_tokens":1500,"dry_multiplier":0}
        before, after, messages, sent, done = "", "", [], False, False
        with post("chat/completions",body) as response:
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                if line.strip()==b"data: [DONE]":
                    done = True
                    break
                event=json.loads(line[6:])
                self.assertNotIn("error",event)
                if "gamma_follow_up" in event:
                    messages.append(event["gamma_follow_up"]["text"])
                    continue
                if not event.get("choices"):
                    continue
                delta=event["choices"][0]["delta"]
                if messages:
                    after += (delta.get("reasoning_content") or "")+(delta.get("content") or "")
                else:
                    before += delta.get("reasoning_content" if thinking else "content") or ""
                if len(before)>=10 and not sent:
                    first=list(eng.last_prompt)
                    with post("gamma/steer", note) as receipt:
                        self.assertTrue(json.load(receipt)["delivered"])
                    sent=True
        self.assertTrue(done)
        self.assertEqual(messages,[note["text"]])
        self.assertEqual(eng.turns,2)
        prefix=first+tok.encode(before)
        self.assertEqual(eng.last_prompt[:len(prefix)],prefix)
        self.assertIn(note["text"].encode(),bytes(t for t in eng.last_prompt if t<256))
        self.assertIn("Done",after)
        if thinking:
            self.assertIn("continued",after)
        with self.assertRaises(error.HTTPError) as stale:
            post("gamma/steer",note)
        self.assertEqual(stale.exception.code,409)
        stale.exception.close()
