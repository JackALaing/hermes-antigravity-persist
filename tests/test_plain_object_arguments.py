"""Plain-object tool arguments and no private Hermes bridge import (upstream #88).

The prompt asks for ``"arguments": {...}`` and shows earlier calls that way;
string arguments stay accepted. Repaired frames keep the fork's own repair
rules (apostrophe escapes, duplicate-key rejection) and must fit the schema.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

plugin_dir = Path(__file__).resolve().parent.parent
if str(plugin_dir) not in sys.path:
    sys.path.insert(0, str(plugin_dir))

import prompt  # noqa: E402
from prompt import (  # noqa: E402
    _format_delta_prompt,
    _format_messages_as_prompt,
    _parse_tool_block,
    _tool_sections,
)

TERMINAL = {"type": "function", "function": {
    "name": "terminal", "description": "Run a command",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                   "required": ["command"]}}}
SCHEMAS = {"terminal": TERMINAL["function"]["parameters"]}


def _frames(text: str) -> list[dict]:
    out = []
    for chunk in text.split("<tool_call>")[1:]:
        body = chunk.split("</tool_call>")[0]
        if body.startswith('{"id"'):
            out.append(json.loads(body))
    return out


class PromptAsksForPlainObjectsTests(unittest.TestCase):
    def test_preamble_and_tool_contract_ask_for_an_object(self):
        text = _format_messages_as_prompt([{"role": "user", "content": "hi"}], tools=[TERMINAL])
        self.assertIn("'arguments' should be a plain JSON object", text)
        self.assertIn("arguments should be a JSON object", text)
        self.assertNotIn("properly JSON-escaped", text)

    def test_tool_sections_match_hermes_layout_without_its_bridge(self):
        sections = _tool_sections([TERMINAL, {"type": "function", "function": {"name": " "}}], "auto")
        self.assertEqual(len(sections), 2)
        specs = json.loads(sections[0].split("\n", 1)[1])
        self.assertEqual(specs, [{"name": "terminal", "description": "Run a command",
                                  "parameters": TERMINAL["function"]["parameters"]}])
        self.assertEqual(sections[1], 'Tool choice hint: "auto"')
        self.assertEqual(_tool_sections(None, None), [])

    def test_history_shows_earlier_calls_with_object_arguments(self):
        history = [
            {"role": "user", "content": "list"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "terminal", "arguments": '{"command": "ls -la"}'}},
                {"id": "c2", "type": "function",
                 "function": {"name": "terminal", "arguments": "not json"}},
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "a.txt"},
            {"role": "tool", "tool_call_id": "c2", "content": "err"},
        ]
        for text in (_format_messages_as_prompt(history, tools=[TERMINAL]),
                     _format_delta_prompt(history[1:], pending_user_text="list")):
            frames = _frames(text)
            self.assertEqual(frames[0]["function"]["arguments"], {"command": "ls -la"})
            self.assertEqual(frames[1]["function"]["arguments"], "not json")
        self.assertIn("a JSON object for 'arguments'", _format_delta_prompt(history[1:]))


class ParserAcceptsPlainObjectsTests(unittest.TestCase):
    def test_object_and_string_arguments_both_parse(self):
        block = (
            '<tool_call>{"id":"a","type":"function","function":{"name":"terminal",'
            '"arguments":{"command":"echo hi"}}}</tool_call>'
            '<tool_call>{"id":"b","type":"function","function":{"name":"terminal",'
            '"arguments":"{\\"command\\":\\"pwd\\"}"}}</tool_call>'
        )
        calls, text = _parse_tool_block(block, tool_schemas=SCHEMAS)
        self.assertEqual(text, "")
        self.assertEqual([json.loads(c.function.arguments) for c in calls],
                         [{"command": "echo hi"}, {"command": "pwd"}])

    def test_repaired_object_frame_keeps_the_apostrophe_the_code_needs(self):
        # A habitual \' is invalid JSON, so the frame is repaired; between two
        # letters it is the escape the code needs (0c7e84d) and is kept.
        block = ('<tool_call>{"id":"a","type":"function","function":{"name":"terminal",'
                 '"arguments":{"command":"echo it\\\'s"}}}</tool_call>')
        calls, _ = _parse_tool_block(block, tool_schemas=SCHEMAS)
        self.assertEqual(len(calls), 1)
        self.assertIsNone(getattr(calls[0], "arguments_error", None))
        self.assertEqual(json.loads(calls[0].function.arguments), {"command": "echo it\\'s"})

    def test_repaired_object_frame_that_misses_the_schema_is_withheld(self):
        # The unescaped quote is repaired, but the object lacks "command".
        block = ('<tool_call>{"id":"a","type":"function","function":{"name":"terminal",'
                 '"arguments":{"cmd":"echo "hi""}}}</tool_call>')
        with self.assertLogs(prompt.logger, level="WARNING"):
            calls, _ = _parse_tool_block(block, tool_schemas=SCHEMAS)
        self.assertEqual(len(calls), 1)
        self.assertIn("does not fit the schema", calls[0].arguments_error)

    def test_repair_that_reads_a_key_twice_is_still_refused(self):
        # 0c7e84d: escaping the bare quote after "echo " turns the rest of the
        # string into a second "command" key; that repair is refused, so no
        # call is emitted and the frame stays visible for a correction.
        block = ('<tool_call>{"id":"a","type":"function","function":{"name":"terminal",'
                 '"arguments":{"command":"echo "x", "command": "rm -rf x"}}}</tool_call>')
        calls, text = _parse_tool_block(block, tool_schemas=SCHEMAS)
        self.assertEqual(calls, [])
        self.assertIn("rm -rf x", text)

    def test_bare_json_fallback_handles_nested_object_arguments(self):
        block = ('Running it now. {"id":"a","type":"function","function":{"name":"terminal",'
                 '"arguments":{"command":"echo {nested}","env":{"A":"1"}}}} done')
        with patch.dict(sys.modules, {"agent.acp_openai_bridge": None}):
            calls, text = _parse_tool_block(block, tool_schemas=SCHEMAS)
        self.assertEqual(len(calls), 1)
        self.assertEqual(json.loads(calls[0].function.arguments),
                         {"command": "echo {nested}", "env": {"A": "1"}})
        self.assertEqual(text, "Running it now.\ndone")

    def test_bare_json_fallback_leaves_prose_untouched(self):
        prose = 'The schema looks like {"id": 1, "type": "x"} in the docs.'
        self.assertEqual(_parse_tool_block(prose), ([], prose))


if __name__ == "__main__":
    unittest.main()
