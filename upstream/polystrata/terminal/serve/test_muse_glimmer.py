"""Unit tests for Meta Muse Glimmer 1.5 recipient-channel + ATEM output parsing and model registry."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

SERVE = Path(__file__).resolve().parent
ROOT = SERVE.parent
REPO = ROOT.parent.parent.parent
for p in (str(ROOT / "tools"), str(ROOT), str(SERVE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import serve
_repo_serve = str(REPO / "terminal/serve")
if _repo_serve not in serve.__path__:
    serve.__path__.append(_repo_serve)
from serve.frontend import MuseOutputParser
from serve import models


TOOLS = [
    {
        "name": "search_tickets",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer"},
            },
        },
    },
    {
        "name": "get_weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
        },
    },
]


def _collect(parser: MuseOutputParser, text: str, chunk: int = 0):
    events = []
    if chunk <= 0:
        events.extend(parser.feed(text))
    else:
        for i in range(0, len(text), chunk):
            events.extend(parser.feed(text[i : i + chunk]))
    events.extend(parser.finish())
    return events


class MuseGlimmerParserTests(unittest.TestCase):
    def test_models_registry_accepts_muse_glimmer(self):
        self.assertEqual(models.BACKENDS.get("muse-glimmer"), "muse-glimmer")
        self.assertEqual(models.BACKENDS.get("muse_glimmer"), "muse-glimmer")

    def test_reasoning_and_user_answer(self):
        # Covers both full `<|start|>assistant` turns and the real Muse Glimmer 1.5
        # generation prompt where `<|start|>assistant` is already in the prompt and
        # the model starts directly with ` to=self<|message|>` or `to=self<|message|>`.
        for sample in (
            "<|start|>assistant to=self<|message|>Let me check the math first.<|eom|>"
            "<|start|>assistant to=user<|message|>The answer is 42.<|eot|>",
            " to=self<|message|>Let me check the math first.<|eom|>"
            "<|start|>assistant to=user<|message|>The answer is 42.<|eot|>",
            "to=self<|message|>Let me check the math first.<|eom|>"
            "<|start|>assistant to=user<|message|>The answer is 42.<|eot|>",
        ):
            for step in (0, 1, 5, 13):
                p = MuseOutputParser(thinking=True, tools=TOOLS)
                ev = _collect(p, sample, chunk=step)
                reasoning = "".join(e.text for e in ev if e.kind == "reasoning")
                content = "".join(e.text for e in ev if e.kind == "content")
                self.assertEqual(reasoning, "Let me check the math first.", f"chunk={step}")
                self.assertEqual(content, "The answer is 42.", f"chunk={step}")

    def test_commentary_and_plain_prose_fallback(self):
        p = MuseOutputParser(thinking=True, tools=TOOLS)
        ev = _collect(p, " to=commentary<|message|>Checking files...<|eom|>to=user<|message|>Done.<|eot|>", chunk=4)
        self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "Checking files...Done.")
        self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"), "")

        p2 = MuseOutputParser(thinking=True, tools=TOOLS)
        ev2 = _collect(p2, "Hello! Plain answer.", chunk=3)
        self.assertEqual("".join(e.text for e in ev2 if e.kind == "content"), "Hello! Plain answer.")
        self.assertEqual("".join(e.text for e in ev2 if e.kind == "reasoning"), "")

    def test_atem_tool_call_with_namespace_and_typed_params(self):
        sample = (
            "<|start|>assistant to=self<|message|>Need billing tickets.<|eom|>"
            "<|start|>assistant to=workspace.search_tickets<|message|>"
            "<atem:function_calls>\n"
            '<atem:invoke name="workspace.search_tickets">\n'
            '<atem:parameter name="query">billing</atem:parameter>\n'
            '<atem:parameter name="limit">20</atem:parameter>\n'
            "</atem:invoke>\n"
            "</atem:function_calls><|eot|>"
        )
        for step in (0, 3, 11):
            p = MuseOutputParser(thinking=True, tools=TOOLS, stream_tools=True)
            ev = _collect(p, sample, chunk=step)
            reasoning = "".join(e.text for e in ev if e.kind == "reasoning")
            calls = [e.call for e in ev if e.kind == "tool_call"]
            starts = [e.call for e in ev if e.kind == "tool_start"]
            self.assertEqual(reasoning, "Need billing tickets.", f"chunk={step}")
            self.assertEqual(len(calls), 1, f"chunk={step}")
            self.assertEqual(calls[0].name, "search_tickets")
            self.assertEqual(calls[0].arguments, {"query": "billing", "limit": 20})
            self.assertEqual(len(starts), 1)
            self.assertEqual(starts[0].id, calls[0].id)

    def test_multiple_atem_invokes_in_one_turn(self):
        sample = (
            "<|start|>assistant to=tools<|message|><atem:function_calls>"
            '<atem:invoke name="get_weather"><atem:parameter name="city">Tokyo</atem:parameter></atem:invoke>'
            '<atem:invoke name="search_tickets"><atem:parameter name="query">outage</atem:parameter>'
            '<atem:parameter name="limit">5</atem:parameter></atem:invoke>'
            "</atem:function_calls><|eot|>"
        )
        p = MuseOutputParser(thinking=True, tools=TOOLS)
        ev = _collect(p, sample, chunk=7)
        calls = [e.call for e in ev if e.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls], [
            ("get_weather", {"city": "Tokyo"}),
            ("search_tickets", {"query": "outage", "limit": 5}),
        ])

    def test_prose_xml_function_element_is_not_rewritten_as_tool_call_11237(self):
        for body in (
            'The XML is <function name="add">adds two numbers</function> in the docs.',
            'In the XML, <function name="get_weather">returns the forecast</function> is the entry.',
        ):
            for header in (" to=user<|message|>", " to=get_weather<|message|>"):
                raw = header + body + "<|eot|>"
                for step in (0, 1, 7):
                    p = MuseOutputParser(thinking=True, declared_only=True, tools=TOOLS)
                    ev = _collect(p, raw, chunk=step)
                    self.assertEqual("".join(e.text for e in ev if e.kind == "content"), body)
                    self.assertEqual([e.call for e in ev if e.kind == "tool_call"], [])

        zero_arg = [{"name": "get_time", "parameters": {"type": "object", "properties": {}}}]
        p = MuseOutputParser(thinking=True, declared_only=True, tools=zero_arg)
        ev = _collect(p, ' to=get_time<|message|><function name="get_time"></function><|eot|>', chunk=3)
        self.assertEqual([(e.call.name, e.call.arguments) for e in ev if e.kind == "tool_call"], [("get_time", {})])

    def test_muse_preserve_thinking_false_and_budget_wrap_up(self):
        import tempfile
        import threading
        from serve.frontend import ChatTemplate, use_family
        from serve.server import ByteTokenizer, MockEngine, Service, model_settings
        from serve.server_parts.http_api import model_card_sampling

        self.addCleanup(use_family, None)
        self.assertEqual(
            model_card_sampling("muse-glimmer", True),
            {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
        )
        muse_tpl = (
            "<|start|>system<|message|>Reasoning strength: {{ reasoning_effort | default('xhigh') }}.<|eot|>"
            "{% for m in messages %}"
            "{% if m.role == 'user' %}<|start|>user<|message|>{{ m.content }}<|eot|>"
            "{% elif m.role == 'assistant' %}"
            "{% set r = m.get('reasoning_content') or m.get('reasoning') %}"
            "{% if r %}<|start|>assistant to=self<|message|>{{ r }}<|eom|>{% endif %}"
            "<|start|>assistant to=user<|message|>{{ m.content }}<|eot|>"
            "{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}<|start|>assistant{% endif %}"
            "<!-- <atem:function_calls> -->"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tpl_path = Path(tmp) / "chat_template.jinja"
            tpl_path.write_text(muse_tpl, encoding="utf-8")

            class MuseTok(ByteTokenizer):
                SPECIALS = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>"]
                special_ids = {"eos": 259}

            tok = MuseTok()
            eng = MockEngine(
                tok,
                [" to=self<|message|>" + ("a" * 40) + "<|eom|> to=user<|message|>unused<|eot|>", "42.<|eot|>"],
                max_context=8192,
            )
            svc = Service(eng, tok, ChatTemplate(tpl_path), model_name="muse-glimmer")
            svc.apply_settings(model_settings({"arch": "muse-glimmer", "preserve_thinking": False}, {}))
            self.assertEqual(svc.supported_reasoning_efforts(), ["low", "medium", "high", "xhigh"])

            history = [
                {"role": "user", "content": "q1"},
                {"role": "assistant", "reasoning_content": "OLD_TURN_SELF_THOUGHT", "content": "a1"},
                {"role": "user", "content": "q2"},
                {"role": "assistant", "reasoning_content": "CURRENT_TURN_STEP_THOUGHT", "content": "step1"},
            ]
            rendered = svc.render_prompt(history, None, {"reasoning_effort": "medium"})
            self.assertNotIn("OLD_TURN_SELF_THOUGHT", rendered)
            self.assertIn("CURRENT_TURN_STEP_THOUGHT", rendered)

            ids, thinking, max_new = svc.prepare([{"role": "user", "content": "2+2?"}], None, {"reasoning_effort": "medium"}, 128)
            events = [
                payload
                for kind, payload in svc.run(
                    ids, thinking, None, max_new, {"reasoning_budget_tokens": 12}, threading.Event()
                )
                if kind == "event"
            ]
            content = "".join(e.text for e in events if e.kind == "content" and e.text)
            self.assertEqual(content, "42.")

    def test_schema_aware_atem_coercion_and_number_precision(self):
        schema_tools = [
            {
                "name": "write_record",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "raw_str": {"type": "string"},
                        "opt_str": {"type": ["string", "null"]},
                        "anyof_str": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        "big_num": {"type": "number"},
                        "bad_num": {"type": "number"},
                        "union_val": {"type": ["integer", "boolean", "string"]},
                    },
                },
            }
        ]
        sample = (
            "<|start|>assistant to=write_record<|message|><atem:function_calls>"
            '<atem:invoke name="write_record">'
            '<atem:parameter name="raw_str">  {"keep": true}  </atem:parameter>'
            '<atem:parameter name="opt_str">null</atem:parameter>'
            '<atem:parameter name="anyof_str">true</atem:parameter>'
            '<atem:parameter name="big_num">9007199254740993</atem:parameter>'
            '<atem:parameter name="bad_num">1e999</atem:parameter>'
            '<atem:parameter name="union_val">false</atem:parameter>'
            "</atem:invoke></atem:function_calls><|eot|>"
        )
        for step in (0, 5, 19):
            p = MuseOutputParser(thinking=True, tools=schema_tools)
            ev = _collect(p, sample, chunk=step)
            calls = [e.call for e in ev if e.kind == "tool_call"]
            self.assertEqual(len(calls), 1, f"chunk={step}")
            args = calls[0].arguments
            self.assertEqual(args["raw_str"], '  {"keep": true}  ')
            self.assertIsNone(args["opt_str"])
            self.assertEqual(args["anyof_str"], "true")
            self.assertIsInstance(args["big_num"], int)
            self.assertEqual(args["big_num"], 9007199254740993)
            self.assertEqual(args["bad_num"], "1e999")
            self.assertIs(args["union_val"], False)

    def test_literal_closing_tags_inside_code_parameter_do_not_truncate_call(self):
        code_tools = [
            {
                "name": "edit_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "code": {"type": "string"},
                    },
                },
            }
        ]
        embedded_code = 'const tag = "</atem:parameter></atem:invoke><|eom|>";\nreturn tag;'
        sample = (
            "<|start|>assistant to=edit_file<|message|><atem:function_calls>"
            '<atem:invoke name="edit_file">'
            '<atem:parameter name="path">parser.ts</atem:parameter>'
            f'<atem:parameter name="code">{embedded_code}</atem:parameter>'
            "</atem:invoke></atem:function_calls><|eot|>"
        )
        for step in (0, 4, 17):
            p = MuseOutputParser(thinking=True, tools=code_tools)
            ev = _collect(p, sample, chunk=step)
            calls = [e.call for e in ev if e.kind == "tool_call"]
            self.assertEqual(len(calls), 1, f"chunk={step}")
            self.assertEqual(calls[0].arguments, {"path": "parser.ts", "code": embedded_code})

    def test_unicode_cf_and_fumbled_message_token_in_tool_name(self):
        p = MuseOutputParser(thinking=True, declared_only=True, tools=TOOLS)
        ev = _collect(
            p,
            ' to=get_\u200bweather<|message|><atem:function_calls>'
            '<atem:invoke name="get_\ufeffweather<|message|>">'
            '<atem:parameter name="city">Lisbon</atem:parameter>'
            "</atem:invoke></atem:function_calls><|eot|>",
            chunk=6,
        )
        calls = [e.call for e in ev if e.kind == "tool_call"]
        self.assertEqual([(c.name, c.arguments) for c in calls], [("get_weather", {"city": "Lisbon"})])

        # Ambiguous Cf collision between `ab` and `a_b` for `a\u200bb` must not pick arbitrarily.
        ambiguous_tools = [
            {"name": "ab", "parameters": {"type": "object", "properties": {}}},
            {"name": "a_b", "parameters": {"type": "object", "properties": {}}},
        ]
        p_amb = MuseOutputParser(thinking=True, declared_only=True, tools=ambiguous_tools)
        ev_amb = _collect(
            p_amb,
            ' to=a\u200bb<|message|><atem:function_calls><atem:invoke name="a\u200bb"></atem:invoke></atem:function_calls><|eot|>',
        )
        self.assertEqual([e.call for e in ev_amb if e.kind == "tool_call"], [])

    def test_user_channel_atem_parsed_outside_quotes_and_fences_only_10978(self):
        # Unquoted/unfenced ATEM inside `to=user` is parsed as a real tool call:
        raw_live = (
            " to=user<|message|>Let me check Tokyo weather.\n"
            "<atem:function_calls>"
            '<atem:invoke name="get_weather"><atem:parameter name="city">Tokyo</atem:parameter></atem:invoke>'
            "</atem:function_calls><|eot|>"
        )
        for step in (0, 3, 11):
            p = MuseOutputParser(thinking=True, declared_only=True, tools=TOOLS)
            ev = _collect(p, raw_live, chunk=step)
            self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "Let me check Tokyo weather.\n")
            self.assertEqual([(e.call.name, e.call.arguments) for e in ev if e.kind == "tool_call"], [("get_weather", {"city": "Tokyo"})])

        # Fenced, inline-backticked, quoted, and blockquoted examples stay literal prose:
        literal_examples = [
            '```xml\n<atem:function_calls><atem:invoke name="get_weather"><atem:parameter name="city">Tokyo</atem:parameter></atem:invoke></atem:function_calls>\n```',
            'Inline `<atem:function_calls><atem:invoke name="get_weather"><atem:parameter name="city">Tokyo</atem:parameter></atem:invoke></atem:function_calls>` example.',
            'Quoted "<atem:function_calls><atem:invoke name=\'get_weather\'><atem:parameter name=\'city\'>Tokyo</atem:parameter></atem:invoke></atem:function_calls>" text.',
            '> <atem:function_calls><atem:invoke name="get_weather"><atem:parameter name="city">Tokyo</atem:parameter></atem:invoke></atem:function_calls>\nNext line.',
        ]
        for body in literal_examples:
            for step in (0, 4):
                p = MuseOutputParser(thinking=True, declared_only=True, tools=TOOLS)
                ev = _collect(p, " to=user<|message|>" + body + "<|eot|>", chunk=step)
                self.assertEqual([e.call for e in ev if e.kind == "tool_call"], [], body)
                self.assertEqual("".join(e.text for e in ev if e.kind == "content"), body)

    def test_flat_tool_template_forced_call_response_format_and_poly_engine_args(self):
        import tempfile
        from serve import muse_dialect
        from serve.frontend import ChatTemplate, forced_call, muse_forced_call, openai_to_messages, use_family
        from serve.server import engine_args
        from strata_control import drafting

        self.addCleanup(use_family, None)
        use_family("muse")

        # 1. Forced tool choice translation into Muse Glimmer recipient-channel + ATEM syntax
        self.assertEqual(muse_forced_call(forced_call("required", TOOLS)), " to=")
        self.assertEqual(
            muse_forced_call(forced_call({"type": "function", "function": {"name": "get_weather"}}, TOOLS)),
            ' to=get_weather<|message|><atem:function_calls>\n<atem:invoke name="get_weather">\n',
        )

        # 2. Flat-tool template adaptation + json_schema response_format + enable_thinking=False -> low
        tpl_src = (
            "<|start|>system<|message|>Effort={{ reasoning_effort | default('xhigh') }}.\n"
            "(If the tool namespace is not specified, invoke the function directly as "
            "`example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n"
            'to=example_tool_name_1.example_function_name_1<|message|><atem:function_calls><atem:invoke name="example_tool_name_1.example_function_name_1"></atem:invoke></atem:function_calls>\n'
            'to=example_tool_name_2.example_function_name_2<|message|><atem:function_calls><atem:invoke name="example_tool_name_2.example_function_name_2"></atem:invoke></atem:function_calls>\n'
            "{% if response_format is defined and response_format.type == 'json_schema' %}"
            "SCHEMA={{ response_format.json_schema.name }}"
            "{% endif %}<|eot|>"
            "{% for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{% endfor %}"
            "{% if add_generation_prompt %}<|start|>assistant{% endif %}"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "chat_template.jinja"
            p.write_text(tpl_src, encoding="utf-8")
            ct = ChatTemplate(p)
            self.assertIsNotNone(ct._muse_flat_template)

            msgs, req_tools, kw = openai_to_messages(
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [{"type": "function", "function": t} for t in TOOLS],
                    "enable_thinking": False,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "TicketReply", "schema": {"type": "object"}},
                    },
                }
            )
            rendered_flat = ct.render(msgs, tools=[{"type": "function", "function": t} for t in req_tools], **kw)
            self.assertIn("Effort=low.", rendered_flat)
            self.assertIn("SCHEMA=TicketReply", rendered_flat)
            self.assertNotIn("example_tool_name_1.example_function_name_1", rendered_flat)
            self.assertIn('to=example_function_name_1<|message|><atem:function_calls><atem:invoke name="example_function_name_1">', rendered_flat)

            # Namespaced tools keep the original namespaced template examples
            ns_tools = [{"type": "function", "function": {"name": "workspace.search_tickets", "parameters": {"type": "object"}}}]
            self.assertFalse(muse_dialect.flat_tools(ns_tools))
            rendered_ns = ct.render(msgs, tools=ns_tools, **kw)
            self.assertIn("example_tool_name_1.example_function_name_1", rendered_ns)

        # 3. strata-poly engine_args strips --prompt-cache-spread (#10921) and preserves --draft-model on auto (#10828)
        poly_cfg = {
            "exe": "/usr/lib/polystrata/terminal/engine-poly/strata-poly",
            "arch": "muse-glimmer",
            "backend": "hip",
            "drafting": "auto",
            "args": ["--model", "/tmp/glimmer.gguf", "--draft-model", "/tmp/dflash2/model.safetensors", "--prompt-cache-spread"],
        }
        built = engine_args(poly_cfg, announce=False)
        self.assertNotIn("--prompt-cache-spread", built)
        self.assertIn("--draft-model", built)
        self.assertNotIn("--no-draft", built)

        poly_off = {**poly_cfg, "drafting": "off"}
        built_off = engine_args(poly_off, announce=False)
        self.assertNotIn("--prompt-cache-spread", built_off)
        self.assertNotIn("--draft-model", built_off)
        self.assertIn("--no-draft", built_off)


if __name__ == "__main__":
    unittest.main()
