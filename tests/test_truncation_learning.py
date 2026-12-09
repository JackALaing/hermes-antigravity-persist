"""agy's explicit truncation notices tighten the stdin byte limit (upstream #89).

The fork keeps its own 180,000-byte guard and split-send chunking; a notice
only lowers that limit, and only when it comes from transport metadata.
"""

from __future__ import annotations

import io
import json
import os
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

plugin_dir = Path(__file__).resolve().parent.parent
if str(plugin_dir) not in sys.path:
    sys.path.insert(0, str(plugin_dir))

import agy_context  # noqa: E402
import persist  # noqa: E402
import stream as agy_stream  # noqa: E402


class TruncationNoticeTests(unittest.TestCase):
    def setUp(self):
        agy_context.reset_learned_cap()
        self.addCleanup(agy_context.reset_learned_cap)

    def test_parses_backtick_and_angle_bracket_notices(self):
        n1 = agy_context.parse_truncation_notice(
            "Your message was truncated after `Record 00405: T` (`228,961 bytes` truncated)"
        )
        self.assertEqual(n1.dropped_bytes, 228_961)
        n2 = agy_context.parse_truncation_notice("... <truncated 296125 bytes>")
        self.assertEqual(n2.dropped_bytes, 296_125)
        self.assertIsNone(agy_context.parse_truncation_notice("All good, no cut here."))
        self.assertIsNone(agy_context.parse_truncation_notice(None))

    def test_learned_cap_only_goes_down(self):
        with self.assertLogs(agy_context.logger, level="WARNING"):
            first = agy_context.note_truncation("<truncated 100000 bytes>", 250_000, learn=True)
        self.assertEqual(first.observed_cap, 150_000)
        self.assertEqual(agy_context.learned_single_turn_bytes(), 150_000)
        with self.assertLogs(agy_context.logger, level="WARNING"):
            agy_context.note_truncation("<truncated 20000 bytes>", 190_000, learn=True)
        self.assertEqual(agy_context.learned_single_turn_bytes(), 150_000)
        with self.assertLogs(agy_context.logger, level="WARNING"):
            agy_context.note_truncation("<truncated 80000 bytes>", 200_000, learn=True)
        self.assertEqual(agy_context.learned_single_turn_bytes(), 120_000)

    def test_untrusted_and_implausible_notices_teach_nothing(self):
        with self.assertLogs(agy_context.logger, level="WARNING"):
            agy_context.note_truncation("<truncated 100000 bytes>", 250_000, learn=False)
            agy_context.note_truncation("<truncated 9999 bytes>", 10_000, learn=True)
            agy_context.note_truncation("<truncated 180000 bytes>", 200_000, learn=True)
            agy_context.note_truncation("<truncated 1000 bytes>", 195_000, learn=True)
        self.assertIsNone(agy_context.learned_single_turn_bytes())


class StdinLimitTests(unittest.TestCase):
    def setUp(self):
        agy_context.reset_learned_cap()
        self.addCleanup(agy_context.reset_learned_cap)

    def test_default_limit_is_the_forks_180kb_guard(self):
        self.assertEqual(persist.stdin_byte_limit(), persist.MAX_STDIN_BYTES)
        self.assertEqual(persist.MAX_STDIN_BYTES, 180_000)
        self.assertEqual(persist.prefix_byte_limit(), persist.PREFIX_MAX_BYTES)

    def test_a_learned_cap_lowers_the_guard_and_the_split_size(self):
        with self.assertLogs(agy_context.logger, level="WARNING"):
            agy_context.note_truncation("<truncated 100000 bytes>", 200_000, learn=True)
        limit = persist.stdin_byte_limit()
        self.assertEqual(limit, int(100_000 * agy_context.BUDGET_FRACTION))
        self.assertEqual(persist.prefix_byte_limit(), limit - 10_000)
        with self.assertRaises(persist.StdinPayloadTooLarge):
            persist.check_stdin_bytes("x" * limit)
        persist.check_stdin_bytes("x" * (limit - 1))
        # A delta under the old guard but over the learned one is split.
        delta = [{"role": "user", "content": "PASTE " + "q" * 150_000},
                 {"role": "assistant", "content": "ok"}, {"role": "user", "content": "now answer"}]
        out = persist.split_delta(delta)
        self.assertGreater(len(out), 1)
        for payload in out:
            self.assertLess(persist.utf8_len(payload), limit)

    def test_a_learned_cap_keeps_the_guards_margin_and_never_raises_it(self):
        # 180,000 is about 94% of the measured 191,583-byte cap; a learned cap
        # keeps that margin, and the result is never above the guard.
        with self.assertLogs(agy_context.logger, level="WARNING"):
            agy_context.note_truncation("<truncated 5000 bytes>", 195_000, learn=True)
        self.assertEqual(agy_context.learned_single_turn_bytes(), 190_000)
        self.assertEqual(persist.stdin_byte_limit(), int(190_000 * agy_context.BUDGET_FRACTION))
        self.assertEqual(agy_context.learned_byte_limit(100_000), 100_000)


def _ndjson(result: dict) -> str:
    return "".join(json.dumps(e) + "\n" for e in (
        {"event": "init", "init": {"conversation_id": "conv-trunc"}},
        {"event": "step_update", "step_update": {"step_type": "agent_response", "text_delta": "partial"}},
        {"event": "result", "result": {"conversation_id": "conv-trunc", **result}},
    ))


class StreamLearnsFromResultTests(unittest.TestCase):
    def setUp(self):
        agy_context.reset_learned_cap()
        self.addCleanup(agy_context.reset_learned_cap)

    def _run(self, result: dict, prompt_bytes: int) -> None:
        proc = SimpleNamespace(pid=os.getpid(), stdout=io.StringIO(_ndjson(result)), stdin=io.StringIO(),
                               stderr=io.StringIO(""), poll=lambda: None, wait=lambda timeout=None: 0)
        client = SimpleNamespace(
            _cancelled=False, _isolated_gemini_dir=None, _lock=threading.RLock(), _worker_proc=proc,
            _active_processes=set(), _terminate_process=lambda p: None,
            _terminate_worker=lambda keep_conversation=False: None, _update_worker_history=lambda m: None,
            _set_worker_conversation_id=lambda cid: None, _note_worker_activity=lambda p: None,
            _custom_agent_named=False,
        )
        lock = threading.Lock()
        lock.acquire()
        st = agy_stream.AntigravityStream(
            proc=proc, client=client, model="gemini-3.8-flash-low", timeout=10.0, is_worker=True,
            worker_lock=lock, worker_lock_held=True, messages=[{"role": "user", "content": "hi"}],
            usage_baseline={}, prompt_chars=prompt_bytes, prompt_bytes=prompt_bytes,
        )
        try:
            list(st)
        except Exception:
            pass

    def test_result_error_notice_teaches_the_cap(self):
        with self.assertLogs(agy_context.logger, level="WARNING"):
            self._run({"status": "SUCCESS", "error": "<truncated 40000 bytes>",
                       "usage": {"input_tokens": 1, "output_tokens": 1}}, 170_000)
        self.assertEqual(agy_context.learned_single_turn_bytes(), 130_000)

    def test_reply_notice_is_logged_but_not_learned(self):
        with self.assertLogs(agy_context.logger, level="WARNING"):
            self._run({"status": "SUCCESS", "response": "<truncated 40000 bytes>",
                       "usage": {"input_tokens": 1, "output_tokens": 1}}, 170_000)
        self.assertIsNone(agy_context.learned_single_turn_bytes())


if __name__ == "__main__":
    unittest.main()
