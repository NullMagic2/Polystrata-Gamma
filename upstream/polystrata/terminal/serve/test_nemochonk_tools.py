"""NemoChonk native tool protocol. No model weights or GPU needed."""
import http.client
import json
from pathlib import Path
import tempfile
import unittest

from serve.frontend import ChatTemplate, NemoChonkOutputParser, openai_to_messages
from serve.server import ByteTokenizer, MockEngine, Service, serve
from serve.toolformat import tool_format

TEXT_ONLY = """{{ bos_token }}[MODEL_SETTINGS]{}[/MODEL_SETTINGS]{% for m in messages %}{% if m.role == 'user' %}[INST]{{ m.content }}[/INST]{% else %}{{ raise_exception("expected text") }}{% endif %}{% endfor %}"""
LOOKUP = {"name": "lookup", "description": "Look up a color", "parameters": {"type": "object",
          "properties": {"key": {"type": "string"}}}}
TOOLS = [{"type": "function", "function": LOOKUP}]
CALL = '[TOOL_CALLS]lookup[ARGS]{"key":"apple"}'


class NemoTools(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "chat_template.jinja"
        path.write_text(TEXT_ONLY)
        self.template = ChatTemplate(path)

    def parse(self, text, step=1):
        parser = NemoChonkOutputParser(tools=[LOOKUP], declared_only=True, stream_tools=True)
        events = []
        for i in range(0, len(text), step):
            events.extend(parser.feed(text[i:i + step]))
        return events + parser.finish()

    def test_stream(self):
        obj = {"key": 'x"}[ARGS]', "nested": [False, {"n": 3, "text": "<a>"}]}
        text = "[THINK]test[/THINK]Hi [TOOL_CALLS]lookup[ARGS]" + json.dumps(obj) + CALL + "tail"
        for step in (1, 3, 7, len(text)):
            with self.subTest(step=step):
                events = self.parse(text, step)
                self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "test")
                self.assertEqual("".join(e.text for e in events if e.kind == "content"), "Hi tail")
                calls = [e.call for e in events if e.kind == "tool_call"]
                self.assertEqual([(c.name, c.arguments) for c in calls], [("lookup", obj), ("lookup", {"key": "apple"})])
                self.assertNotEqual(calls[0].id, calls[1].id)
                for kind in ("tool_start", "tool_args"):
                    self.assertEqual([e.call.id for e in events if e.kind == kind], [c.id for c in calls])

    def test_non_calls(self):
        for text in ("markdown `" + CALL + "`", "```text\n" + CALL + "\n```", CALL[:-1],
                     CALL.replace("lookup", "unknown"), "[TOOL_CALLS]lookup[ARGS]{bad}"):
            for step in (1, len(text)):
                with self.subTest(text=text, step=step):
                    events = self.parse(text, step)
                    self.assertFalse(any(e.call for e in events))
                    self.assertEqual("".join(e.text for e in events), text)
        events = self.parse("[THINK]" + CALL + "[/THINK]ok")
        self.assertFalse(any(e.call for e in events))
        self.assertEqual("".join(e.text for e in events if e.kind == "content"), "ok")

    def test_template(self):
        self.assertTrue(self.template.caps["supports_parallel_tool_calls"])
        self.assertEqual(tool_format("[TOOL_CALLS]x[ARGS]{}"), "nemochonk")
        user = {"role": "user", "content": "hello"}
        self.assertEqual(self.template.render([user]), "[MODEL_SETTINGS]{}[/MODEL_SETTINGS][INST]hello[/INST]")
        calls = [{"id": k, "type": "function", "function": {"name": "lookup", "arguments": {"key": k}}}
                 for k in ("a", "b")]
        messages, tools, kw = openai_to_messages({"tools": TOOLS, "messages": [
            {"role": "system", "content": "rule"}, user, {"role": "assistant", "tool_calls": calls},
            {"role": "tool", "tool_call_id": "b", "content": "second"},
            {"role": "tool", "tool_call_id": "a", "content": "first"}]})
        prompt = self.template.render(messages, tools=tools, **kw)
        self.assertIn("[SYSTEM_PROMPT]rule[/SYSTEM_PROMPT]", prompt)
        self.assertIn("[AVAILABLE_TOOLS]", prompt)
        self.assertEqual(prompt.count("[TOOL_CALLS]"), 2)
        self.assertTrue(prompt.endswith("[TOOL_RESULTS]first[/TOOL_RESULTS][TOOL_RESULTS]second[/TOOL_RESULTS]"))

    def test_chat_api(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, [CALL, "Answer received", CALL, '{"key":"apple"}', CALL])
        svc = Service(engine, tok, self.template)
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        user = {"role": "user", "content": "lookup apple"}

        def post(history=(), stream=False, choice="auto"):
            conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=15)
            try:
                body = dict(model="test", messages=[user, *history], tools=TOOLS,
                            max_tokens=160, stream=stream, tool_choice=choice)
                conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
                response = conn.getresponse()
                raw = response.read().decode()
                self.assertEqual(response.status, 200, raw)
                if stream:
                    return [json.loads(line[6:])["choices"][0] for line in raw.splitlines() if line.startswith("data: {")]
                return json.loads(raw)["choices"][0]
            finally:
                conn.close()

        first = post()
        self.assertEqual(first["finish_reason"], "tool_calls")
        call, = first["message"]["tool_calls"]
        self.assertEqual(call["function"]["name"], "lookup")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"key": "apple"})
        follow = post([first["message"], {"role": "tool", "tool_call_id": call["id"], "content": "green"}])
        self.assertIn("[TOOL_RESULTS]green[/TOOL_RESULTS]", tok.decode(engine.last_prompt))
        self.assertEqual(follow["message"]["content"], "Answer received")
        chunks = post(stream=True)
        self.assertEqual(chunks[-1]["finish_reason"], "tool_calls")
        functions = [item["function"] for ch in chunks for item in ch["delta"].get("tool_calls", [])]
        self.assertEqual(functions[0]["name"], "lookup")
        self.assertEqual(json.loads("".join(f["arguments"] for f in functions)), {"key": "apple"})
        forced = post(choice={"type": "function", "function": {"name": "lookup"}})
        self.assertTrue(tok.decode(engine.last_prompt).endswith("[TOOL_CALLS]lookup[ARGS]"))
        self.assertEqual(forced["finish_reason"], "tool_calls")
        disabled = post(choice="none")
        self.assertFalse(disabled["message"].get("tool_calls"))
        self.assertNotIn("[AVAILABLE_TOOLS]", tok.decode(engine.last_prompt))
