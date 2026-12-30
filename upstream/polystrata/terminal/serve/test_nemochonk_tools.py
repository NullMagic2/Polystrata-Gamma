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

    def test_unclosed_array_repair_and_broken_call_recovery_11230(self):
        todo_tool = {
            "name": "todo",
            "description": "Manage todo list",
            "parameters": {"type": "object", "properties": {"op": {"type": "string"}, "list": {"type": "array"}}},
        }
        todo = '[TOOL_CALLS]todo[ARGS]{"op": "init", "list": [{"phase": "Fix ]}", "items": ["Read", "Edit [x"}, {"phase": "Test", "items": ["Run"}]}'
        expected_todo = {
            "op": "init",
            "list": [{"phase": "Fix ]}", "items": ["Read", "Edit [x"]}, {"phase": "Test", "items": ["Run"]}],
        }
        for after, extra_calls in (
            ("", []),
            ("\n", []),
            ("[THINK]ok[/THINK]", []),
            (CALL, [("lookup", {"key": "apple"})]),
        ):
            full = todo + after
            for step in (1, 3, 7, len(full)):
                parser = NemoChonkOutputParser(tools=[LOOKUP, todo_tool], declared_only=True, stream_tools=True)
                evs = []
                for i in range(0, len(full), step):
                    evs.extend(parser.feed(full[i:i + step]))
                evs.extend(parser.finish("stop"))
                calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
                self.assertEqual(calls, [("todo", expected_todo), *extra_calls], (after, step))

        # Broken / ambiguous calls must NOT be guessed and must NOT swallow valid calls after them.
        for bad in (
            '{"list": ["a", "b"}, "op": "init"}',
            '{"list": [[1, 2]}',
            '{"list": ["a", {"b": 1',
            '{"list": ["a"}, "text": "[TOOL_CALLS]rm[ARGS]{}"]',
            '{"op": "init"]\nNow the 5" case. ',
        ):
            full = "[TOOL_CALLS]todo[ARGS]" + bad + CALL + " done"
            for step in (1, 5, len(full)):
                parser = NemoChonkOutputParser(tools=[LOOKUP, todo_tool], declared_only=True, stream_tools=True)
                evs = []
                for i in range(0, len(full), step):
                    evs.extend(parser.feed(full[i:i + step]))
                evs.extend(parser.finish("stop"))
                calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
                content = "".join(e.text for e in evs if e.kind == "content")
                self.assertEqual(calls, [("lookup", {"key": "apple"})], (bad, step))
                self.assertEqual(content, "[TOOL_CALLS]todo[ARGS]" + bad + " done", (bad, step))

        # Cut-off replies ("length", "cancel") must never auto-close open lists.
        for reason in ("length", "cancel"):
            parser = NemoChonkOutputParser(tools=[LOOKUP, todo_tool], declared_only=True, stream_tools=True)
            evs = parser.feed('[TOOL_CALLS]todo[ARGS]{"list": ["a", "b"}') + parser.finish(reason)
            self.assertEqual([e.call for e in evs if e.kind == "tool_call"], [])

    def test_unbracketed_list_and_trailing_comma_repair(self):
        search_tool = {
            "name": "web_search",
            "description": "Search the web",
            "parameters": {
                "type": "object",
                "properties": {"queries": {"type": "array", "items": {"type": "string"}}, "limit": {"type": "integer"}},
            },
        }
        cases = (
            (
                r'[TOOL_CALLS]web_search[ARGS]{"queries": "\"if the lion is brave\" \"communicative\" Aristotle", "\"large extremities\" \"lion\" Aristotle"}',
                {"queries": ['"if the lion is brave" "communicative" Aristotle', '"large extremities" "lion" Aristotle']},
            ),
            (
                '[TOOL_CALLS]web_search[ARGS]{"queries": "first", "second", "limit": 5}',
                {"queries": ["first", "second"], "limit": 5},
            ),
            (
                '[TOOL_CALLS]web_search[ARGS]{"queries": ["first", "second"], "third"}',
                {"queries": ["first", "second", "third"]},
            ),
            (
                '[TOOL_CALLS]web_search[ARGS]{"queries": ["first", "second"],}',
                {"queries": ["first", "second"]},
            ),
        )
        for text, expected in cases:
            for after, extra_calls in (("", []), (CALL, [("lookup", {"key": "apple"})])):
                full = text + after
                for step in (1, 3, 7, len(full)):
                    with self.subTest(text=text, after=after, step=step):
                        parser = NemoChonkOutputParser(tools=[LOOKUP, search_tool], declared_only=True, stream_tools=True)
                        evs = []
                        for i in range(0, len(full), step):
                            evs.extend(parser.feed(full[i:i + step]))
                        evs.extend(parser.finish("stop"))
                        calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
                        content = "".join(e.text for e in evs if e.kind == "content")
                        self.assertEqual(calls, [("web_search", expected), *extra_calls])
                        self.assertEqual(content, "")

        # Broken outer object or missing key must NOT be repaired and must NOT swallow a following valid call.
        for bad in (
            '{"queries": "a", "b"}, "limit": 5}',
            '{"a", "b"}',
            '{"queries": "a", NaN}',
        ):
            full = "[TOOL_CALLS]web_search[ARGS]" + bad + CALL + " done"
            for step in (1, 5, len(full)):
                with self.subTest(bad=bad, step=step):
                    parser = NemoChonkOutputParser(tools=[LOOKUP, search_tool], declared_only=True, stream_tools=True)
                    evs = []
                    for i in range(0, len(full), step):
                        evs.extend(parser.feed(full[i:i + step]))
                    evs.extend(parser.finish("stop"))
                    calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
                    content = "".join(e.text for e in evs if e.kind == "content")
                    self.assertEqual(calls, [("lookup", {"key": "apple"})])
                    self.assertEqual(content, "[TOOL_CALLS]web_search[ARGS]" + bad + " done")

        # Truncated replies must not guess a repair.
        for reason in ("length", "cancel"):
            parser = NemoChonkOutputParser(tools=[LOOKUP, search_tool], declared_only=True, stream_tools=True)
            evs = parser.feed('[TOOL_CALLS]web_search[ARGS]{"queries": "a", "b"}') + parser.finish(reason)
            self.assertEqual([e.call for e in evs if e.kind == "tool_call"], [])

    def test_stray_scalar_quote_and_call_id_repair(self):
        recall_tool = {
            "name": "context_recall",
            "description": "Recall archived context chunk",
            "parameters": {"type": "object", "properties": {"chunk_id": {"type": "integer"}}},
        }
        # Exact real-world failure: stray `"` after `290` previously flipped in_str=True and swallowed
        # both following parallel calls into leaked text.
        parallel = (
            '[TOOL_CALLS]context_recall[ARGS]{"chunk_id": 290"}'
            '[TOOL_CALLS]context_recall[ARGS]{"chunk_id": 291}'
            '[TOOL_CALLS]context_recall[ARGS]{"chunk_id": 223}'
        )
        for step in (1, 3, 7, len(parallel)):
            with self.subTest(parallel_step=step):
                parser = NemoChonkOutputParser(tools=[LOOKUP, recall_tool], declared_only=True, stream_tools=True)
                evs = []
                for i in range(0, len(parallel), step):
                    evs.extend(parser.feed(parallel[i:i + step]))
                evs.extend(parser.finish("stop"))
                calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
                content = "".join(e.text for e in evs if e.kind == "content")
                self.assertEqual(calls, [
                    ("context_recall", {"chunk_id": 290}),
                    ("context_recall", {"chunk_id": 291}),
                    ("context_recall", {"chunk_id": 223}),
                ])
                self.assertEqual(content, "")

        # Standalone scalar stray quotes (int, float, bool, null) and optional [CALL_ID] token.
        singles = (
            ('[TOOL_CALLS]context_recall[ARGS]{"chunk_id": 223"}', ("context_recall", {"chunk_id": 223})),
            ('[TOOL_CALLS]context_recall[ARGS]{"chunk_id": -1.5", "ok": true", "none": null"}',
             ("context_recall", {"chunk_id": -1.5, "ok": True, "none": None})),
            ('[TOOL_CALLS]lookup[CALL_ID]abc123456[ARGS]{"key": "apple"}', ("lookup", {"key": "apple"})),
        )
        for text, expected in singles:
            for step in (1, 5, len(text)):
                with self.subTest(text=text, step=step):
                    parser = NemoChonkOutputParser(tools=[LOOKUP, recall_tool], declared_only=True, stream_tools=True)
                    evs = []
                    for i in range(0, len(text), step):
                        evs.extend(parser.feed(text[i:i + step]))
                    evs.extend(parser.finish("stop"))
                    calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
                    content = "".join(e.text for e in evs if e.kind == "content")
                    self.assertEqual(calls, [expected])
                    self.assertEqual(content, "")

        # Truncated replies must not drop stray quotes; broken outer objects must not swallow next calls.
        for reason in ("length", "cancel"):
            parser = NemoChonkOutputParser(tools=[LOOKUP, recall_tool], declared_only=True, stream_tools=True)
            evs = parser.feed('[TOOL_CALLS]context_recall[ARGS]{"chunk_id": 223"}') + parser.finish(reason)
            self.assertEqual([e.call for e in evs if e.kind == "tool_call"], [])

        broken = '[TOOL_CALLS]context_recall[ARGS]{"chunk_id": 223"}, "extra": 1}' + CALL + " done"
        for step in (1, 5, len(broken)):
            parser = NemoChonkOutputParser(tools=[LOOKUP, recall_tool], declared_only=True, stream_tools=True)
            evs = []
            for i in range(0, len(broken), step):
                evs.extend(parser.feed(broken[i:i + step]))
            evs.extend(parser.finish("stop"))
            calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
            self.assertEqual(calls, [("lookup", {"key": "apple"})])

    def test_nemochonk_effort_preserve_thinking_hold_and_loop_wrap(self):
        import threading
        from serve.frontend import effort_kwargs, use_family
        from serve.server import HOLD_KEY, model_settings

        full_tpl = (
            "{{ bos_token }}"
            "[MODEL_SETTINGS]{\"reasoning_effort\": \"{{ reasoning_effort | default('high', true) }}\"}[/MODEL_SETTINGS]"
            "{% for m in messages %}"
            "{% if m.role == 'user' %}[INST]{{ m.content }}[/INST]"
            "{% elif m.role == 'assistant' %}"
            "{% set r = m.reasoning_content or m.reasoning %}"
            "{% if r %}[THINK]{{ r }}[/THINK]{% endif %}"
            "{{ m.content }}{{ eos_token }}"
            "{% endif %}{% endfor %}"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "chat_template.jinja"
            p.write_text(full_tpl, encoding="utf-8")
            tpl = ChatTemplate(p)

            class NemoHoldTok(ByteTokenizer):
                SPECIALS = ["<s>", "</s>", "[INST]", "[/INST]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[THINK]", "[/THINK]"]
                special_ids = {"tokenizer.ggml.bos_token_id": 256, "tokenizer.ggml.eos_token_id": 257}

            tok = NemoHoldTok()
            think_end_id = tok.encode("[/THINK]", parse_special=True)
            self.assertEqual(len(think_end_id), 1)

            seen_samplings = []

            class HoldEngine:
                batch = 0
                can_hold = True
                can_hold_batch = False
                max_context = 16384
                last = {}

                def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                    seen_samplings.append(dict(sampling or {}))
                    if len(seen_samplings) == 1:
                        out = tok.encode("[THINK]" + ("a" * 30) + "[/THINK]unused</s>", parse_special=True)
                    else:
                        out = tok.encode("Concise answer.</s>", parse_special=True)
                    hold = (sampling or {}).get(HOLD_KEY)
                    limit = hold[0] if isinstance(hold, tuple) else max_new
                    emitted = out[:min(max_new, limit)]
                    for t in emitted:
                        yield t
                    self.last = {"finish": "hold" if isinstance(hold, tuple) else "stop", "generated": len(emitted)}

            svc = Service(HoldEngine(), tok, tpl, model_name="nemochonk-test")
            svc.apply_settings(model_settings({"arch": "nemochonk", "preserve_thinking": False}, {}))
            self.assertEqual(svc.think_end, "[/THINK]")
            use_family("nemochonk")
            self.assertEqual(effort_kwargs("medium"), {"reasoning_effort": "low"})
            self.assertEqual(effort_kwargs("high"), {"reasoning_effort": "high"})
            self.assertEqual(effort_kwargs("xhigh"), {"reasoning_effort": "max"})

            history = [
                {"role": "user", "content": "q1"},
                {"role": "assistant", "reasoning_content": "PRIOR_TURN_THINK_BLOCK", "content": "a1"},
                {"role": "user", "content": "q2"},
                {"role": "assistant", "reasoning_content": "ACTIVE_STEP_THINK_BLOCK", "content": "step1"},
            ]
            rendered = svc.render_prompt(history, None, {"reasoning_effort": "medium"})
            self.assertIn('"reasoning_effort": "low"', rendered)
            self.assertNotIn("PRIOR_TURN_THINK_BLOCK", rendered)
            self.assertIn("ACTIVE_STEP_THINK_BLOCK", rendered)

            ids, thinking, max_new = svc.prepare([{"role": "user", "content": "solve"}], None, {"reasoning_effort": "medium"}, 128)
            evs = [
                payload
                for kind, payload in svc.run(ids, thinking, None, max_new, {"reasoning_budget_tokens": 8}, threading.Event())
                if kind == "event"
            ]
            self.assertEqual(seen_samplings[0].get(HOLD_KEY), (8, think_end_id[0]))
            self.assertIn("Concise answer.", "".join(e.text for e in evs if e.kind == "content" and e.text))

            # Periodic CJK/token reasoning loop wraps cleanly via reasoning_token_loop_period + [/THINK]
            unit = "让我再仔细核对一次刚才的中间步骤是否有遗漏或者偏差，确认逻辑链路完整无误。"
            loop_eng = MockEngine(tok, ["[THINK]" + (unit * 15), "42.</s>"], max_context=16384)
            loop_svc = Service(loop_eng, tok, tpl, model_name="nemochonk-loop")
            loop_svc.apply_settings(model_settings({"arch": "nemochonk", "reasoning_loop_recovery": "wrap", "answer_room": False}, {}))
            l_ids, l_think, l_max = loop_svc.prepare([{"role": "user", "content": "21+21"}], None, {}, 4096)
            l_out = list(loop_svc.run(l_ids, l_think, None, l_max, {}, threading.Event()))
            self.assertEqual(l_out[-1][1]["reasoning_recoveries"], 1)
            self.assertEqual(l_out[-1][1]["finish"], "stop")
            l_content = "".join(p.text for k, p in l_out if k == "event" and p.kind == "content" and p.text)
            self.assertEqual(l_content, "42.")


if __name__ == "__main__":
    unittest.main()
