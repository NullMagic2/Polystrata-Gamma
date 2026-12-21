"""Unit tests for Meta Muse Glimmer 1.5 recipient-channel + ATEM output parsing and model registry."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

SERVE = Path(__file__).resolve().parent
ROOT = SERVE.parent
for p in (str(ROOT), str(SERVE)):
    if p not in sys.path:
        sys.path.insert(0, p)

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


if __name__ == "__main__":
    unittest.main()
