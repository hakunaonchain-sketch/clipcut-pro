"""Empty/invalid fallback answers must not silently skip transcript chunks.

Also: when parts of a video were not analysed by the AI, the no-clip message says so.
Normal operation (valid {"moments": [...]} answers, no failures) is unchanged.
"""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from unittest import mock

from clipengine import llm
from clipengine.moments import detect_moments, detection_response_is_valid, get_last_detection_stats
from clipengine.transcribe import Segment, TranscriptResult, WordToken


def _load(path: str) -> TranscriptResult:
    d = json.loads(Path(path).read_text())
    return TranscriptResult(
        words=[WordToken(**w) for w in d["words"]],
        segments=[Segment(**s) for s in d["segments"]],
        engine=d.get("engine", "test"),
        language="en",
        full_text=d.get("full_text", ""),
    )


MFM = "/workspace/bob116/mfm/tx.json"


class _Resp:
    def __init__(self, status, content=None, text=None, headers=None):
        self.status_code = status
        self._content = content
        self.text = text if text is not None else json.dumps({"choices": [{"message": {"content": content}}]})
        self.headers = headers or {}

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


class TestResponseValidation(unittest.TestCase):
    def test_validator(self):
        self.assertTrue(detection_response_is_valid({"moments": []}))
        self.assertTrue(detection_response_is_valid({"moments": [{"segment_start_id": 1}]}))
        self.assertTrue(detection_response_is_valid([{"segment_start_id": 1}]))
        self.assertFalse(detection_response_is_valid({}))
        self.assertFalse(detection_response_is_valid({"moments": "x"}))
        self.assertFalse(detection_response_is_valid({"moments": [1, 2, 3]}))

    def test_bare_array_is_wrapped(self):
        parsed = llm._parse_json_object('[{"segment_start_id": 3, "segment_end_id": 5}]')
        self.assertEqual(parsed, {"moments": [{"segment_start_id": 3, "segment_end_id": 5}]})

    def test_empty_object_moves_to_next_model(self):
        calls = []

        def fake_post(url, headers=None, json=None, timeout=None, params=None):
            model = json["model"]
            calls.append(model)
            if model == "openai/gpt-oss-120b":
                return _Resp(429, text='{"error":{"message":"Rate limit reached on tokens per day (TPD)"}}', headers={"retry-after": "600"})
            if model == "qwen/qwen3.8-27b":
                return _Resp(200, content="{}")
            return _Resp(200, content='{"moments": [{"segment_start_id": 1, "segment_end_id": 2}]}')

        llm.reset_cooldowns()
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "x", "GEMINI_API_KEY": ""}), mock.patch.object(llm.requests, "post", side_effect=fake_post):
            res = llm.call_llm_json("s", "u", validator=detection_response_is_valid)
        llm.reset_cooldowns()
        self.assertEqual(res["moments"][0]["segment_start_id"], 1)
        self.assertIn("openai/gpt-oss-20b", calls)

    def test_without_validator_empty_object_is_returned_as_before(self):
        def fake_post(url, headers=None, json=None, timeout=None, params=None):
            return _Resp(200, content="{}")

        llm.reset_cooldowns()
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "x", "GEMINI_API_KEY": ""}), mock.patch.object(llm.requests, "post", side_effect=fake_post):
            res = llm.call_llm_json("s", "u")
        self.assertEqual(res, {})


@unittest.skipUnless(Path(MFM).exists(), "episode transcript not on this box")
class TestPartialChunkRecovery(unittest.TestCase):
    def _run(self, caller):
        tx = _load(MFM)
        return detect_moments(tx, title="I just made $55M cash", channel="My First Million", max_moments=10, llm_caller=caller), tx

    def test_valid_answers_do_not_use_heuristic(self):
        seen = []

        def ok(s, u):
            seen.append(1)
            return {"moments": []}

        moments, _ = self._run(ok)
        stats = get_last_detection_stats()
        self.assertEqual(stats["chunks_failed"], 0)
        self.assertFalse(stats["heuristic_used"])
        self.assertEqual(moments, [])
        self.assertGreater(len(seen), 1)

    def test_empty_object_chunks_are_recovered_by_heuristic(self):
        # First chunk answers normally with nothing; every later chunk returns {} (qwen fallback behaviour).
        state = {"n": 0}

        def caller(s, u):
            state["n"] += 1
            if "[0]" in u.split("Numbered transcript segments:")[1][:20]:
                return {"moments": []}
            return {}

        moments, _ = self._run(caller)
        stats = get_last_detection_stats()
        self.assertGreater(stats["chunks_failed"], 0)
        self.assertLess(stats["chunks_failed"], stats["chunks_total"])
        self.assertTrue(stats["heuristic_used"])
        # The skipped middle of the episode is now scored, including the $55M / $4,000-a-day section.
        self.assertTrue(moments)
        self.assertTrue(any(m.start_s >= 18 * 60 for m in moments), [m.start_ts for m in moments])

    def test_rate_limit_errors_on_some_chunks_are_recovered(self):
        def caller(s, u):
            seg_part = u.split("Numbered transcript segments:")[1]
            if "[0]" in seg_part[:20]:
                return {"moments": []}
            raise RuntimeError("All LLM models failed or hit rate limits: Groq HTTP 429 (openai/gpt-oss-20b)")

        moments, _ = self._run(caller)
        stats = get_last_detection_stats()
        self.assertTrue(stats["rate_limited"])
        self.assertGreater(stats["chunks_failed"], 0)
        self.assertTrue(moments)


class TestNoClipMessage(unittest.TestCase):
    def test_message_mentions_ai_limit(self):
        from clipengine import moments as M
        from clipengine.ranking import format_no_qualifying_message
        M._set_detection_stats(chunks_total=12, chunks_failed=8, rate_limited=True, heuristic_used=True)
        stats = M.get_last_detection_stats()
        self.assertEqual(stats["chunks_failed"], 8)
        self.assertIn("80/100", format_no_qualifying_message(80, None, 0))


if __name__ == "__main__":
    unittest.main()
