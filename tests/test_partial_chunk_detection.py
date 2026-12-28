"""Empty/invalid fallback answers must not silently skip transcript chunks.

Also: when parts of a video were not analysed by the AI, the no-clip message says so.
Partially failed parts are retried through the full model chain; if they still fail they are
skipped and counted, and are never scored by the local heuristic (which can push banter over the bar).
Normal operation (valid {"moments": [...]} answers, no failures) is unchanged.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from clipengine import llm
from clipengine import moments as M
from clipengine.moments import detect_moments, detection_response_is_valid, get_last_detection_stats
from clipengine.transcribe import Segment, TranscriptResult, WordToken

REPO = Path(__file__).resolve().parents[1]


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


def _first_seg(u: str) -> int:
    return int(u.split("Numbered transcript segments:")[1].split("]")[0].strip().lstrip("[").strip())


class _Resp:
    def __init__(self, status, content=None, text=None, headers=None):
        self.status_code = status
        self._content = content
        self.text = text if text is not None else json.dumps({"choices": [{"message": {"content": content}}]})
        self.headers = headers or {}

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


class _GemResp:
    def __init__(self, content):
        self.status_code = 200
        self.text = content
        self.headers = {}
        self._content = content

    def json(self):
        return {"candidates": [{"content": {"parts": [{"text": self._content}]}}]}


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

    def test_empty_object_from_every_groq_model_falls_through_to_gemini(self):
        calls = []

        def fake_post(url, headers=None, json=None, timeout=None, params=None):
            if "generativelanguage" in url:
                calls.append("gemini")
                return _GemResp('{"moments": [{"segment_start_id": 4, "segment_end_id": 6}]}')
            calls.append(json["model"])
            return _Resp(200, content="{}")

        llm.reset_cooldowns()
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "x", "GEMINI_API_KEY": "y"}), mock.patch.object(llm.requests, "post", side_effect=fake_post):
            res = llm.call_llm_json("s", "u", validator=detection_response_is_valid)
        llm.reset_cooldowns()
        self.assertEqual(res["moments"][0]["segment_start_id"], 4)
        self.assertEqual(calls[-1], "gemini")
        self.assertGreaterEqual(len(calls), 3)

    def test_without_validator_empty_object_is_returned_as_before(self):
        def fake_post(url, headers=None, json=None, timeout=None, params=None):
            return _Resp(200, content="{}")

        llm.reset_cooldowns()
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "x", "GEMINI_API_KEY": ""}), mock.patch.object(llm.requests, "post", side_effect=fake_post):
            res = llm.call_llm_json("s", "u")
        self.assertEqual(res, {})


def _det_answer(u: str) -> dict:
    segs = [int(l.split("]")[0].strip(" [")) for l in u.split("Numbered transcript segments:")[1].strip().split("\n")]
    fid = segs[0]
    if fid % 3 == 0:
        return {"moments": []}
    a = segs[min(3, len(segs) - 1)]
    b = segs[min(12, len(segs) - 1)]
    return {"moments": [{"segment_start_id": a, "segment_end_id": b, "speaker": "Speaker 1", "why_interesting": "x",
                         "standalone_score": 8.5, "hook_score": 8.5, "shareability_score": 8.5,
                         "matched_criteria": ["Personal stories"]}]}


@unittest.skipUnless(Path(MFM).exists(), "episode transcript not on this box")
class TestPartialChunkRecovery(unittest.TestCase):
    def _run(self, caller):
        tx = _load(MFM)
        with mock.patch.dict(os.environ, {"MOMENT_WORKERS": "1"}):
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

    def test_failed_chunk_is_retried_and_recovered_by_ai(self):
        attempts = {}

        def caller(s, u):
            fid = _first_seg(u)
            attempts[fid] = attempts.get(fid, 0) + 1
            if fid != 0 and attempts[fid] == 1:
                return {}  # malformed fallback answer on the first try
            return _det_answer(u)

        moments, _ = self._run(caller)
        stats = get_last_detection_stats()
        self.assertEqual(stats["chunks_failed"], 0)
        self.assertGreater(stats["chunks_recovered"], 0)
        self.assertFalse(stats["heuristic_used"])
        # Every part was analysed by the AI, so the result equals an all-AI run.
        ref, _ = self._run(lambda s, u: _det_answer(u))
        self.assertEqual([m.to_dict() for m in moments], [m.to_dict() for m in ref])

    def test_empty_object_chunks_that_keep_failing_are_skipped_not_heuristic_scored(self):
        def caller(s, u):
            if _first_seg(u) == 0:
                return {"moments": []}
            return {}

        with mock.patch.object(M, "_heuristic_detect_moments", side_effect=AssertionError("heuristic must not run")) as h:
            moments, _ = self._run(caller)
        stats = get_last_detection_stats()
        h.assert_not_called()
        self.assertGreater(stats["chunks_failed"], 0)
        self.assertLess(stats["chunks_failed"], stats["chunks_total"])
        self.assertFalse(stats["heuristic_used"])
        self.assertEqual(moments, [])

    def test_rate_limit_errors_on_some_chunks_are_skipped_and_counted(self):
        def caller(s, u):
            if _first_seg(u) == 0:
                return {"moments": []}
            raise RuntimeError("All LLM models failed or hit rate limits: Groq HTTP 429 (openai/gpt-oss-20b)")

        with mock.patch.object(M, "_heuristic_detect_moments", side_effect=AssertionError("heuristic must not run")):
            moments, _ = self._run(caller)
        stats = get_last_detection_stats()
        self.assertTrue(stats["rate_limited"])
        self.assertGreater(stats["chunks_failed"], 0)
        self.assertFalse(stats["heuristic_used"])

    def test_all_chunks_failed_still_uses_existing_heuristic_fallback(self):
        def caller(s, u):
            raise RuntimeError("All LLM models failed or hit rate limits: Groq HTTP 429")

        moments, _ = self._run(caller)
        stats = get_last_detection_stats()
        self.assertEqual(stats["chunks_failed"], stats["chunks_total"])
        self.assertTrue(stats["heuristic_used"])

    def test_logs_show_scores_and_failure_reasons_without_secrets(self):
        def caller(s, u):
            if _first_seg(u) == 0:
                return _det_answer(u)
            raise RuntimeError("Gemini network error: https://x/v1?key=AIzaSyFAKESECRET123456 failed")

        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            self._run(caller)
        out = buf.getvalue()
        self.assertIn("[moments] detection:", out)
        self.assertIn("not analysed by the AI", out)
        self.assertIn("[moments] candidate scores", out)
        self.assertNotIn("AIzaSyFAKESECRET123456", out)


@unittest.skipUnless(Path(MFM).exists(), "episode transcript not on this box")
class TestNormalOperationUnchanged(unittest.TestCase):
    """With no failures, the moments returned must be identical to the live commit 15193d3."""

    def test_identical_to_live_commit(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tar = subprocess.run(["git", "archive", "15193d3", "clipengine"], cwd=REPO, capture_output=True)
            if tar.returncode != 0:
                self.skipTest("live commit 15193d3 not available")
            subprocess.run(["tar", "-x", "-C", td], input=tar.stdout, check=True)
            script = (
                "import sys, json, os\n"
                "sys.path.insert(0, sys.argv[1])\n"
                "os.environ['MOMENT_WORKERS'] = '1'\n"
                "from clipengine.transcribe import TranscriptResult, WordToken, Segment\n"
                "from clipengine.moments import detect_moments\n"
                "t = json.load(open(sys.argv[2]))\n"
                "tx = TranscriptResult(words=[WordToken(**w) for w in t['words']], segments=[Segment(**s) for s in t['segments']], engine='x', language='en', full_text='')\n"
                "def caller(s, u):\n"
                "    segs = [int(l.split(']')[0].strip(' [')) for l in u.split('Numbered transcript segments:')[1].strip().split('\\n')]\n"
                "    if segs[0] % 3 == 0:\n"
                "        return {'moments': []}\n"
                "    a = segs[min(3, len(segs) - 1)]; b = segs[min(12, len(segs) - 1)]\n"
                "    return {'moments': [{'segment_start_id': a, 'segment_end_id': b, 'speaker': 'Speaker 1', 'why_interesting': 'x', 'standalone_score': 8.5, 'hook_score': 8.5, 'shareability_score': 8.5, 'matched_criteria': ['Personal stories']}]}\n"
                "ms = detect_moments(tx, title='I just made $55M cash', channel='My First Million', max_moments=10, llm_caller=caller)\n"
                "print(json.dumps([m.to_dict() for m in ms], sort_keys=True))\n"
            )
            outs = []
            for root in (td, str(REPO)):
                p = subprocess.run([sys.executable, "-c", script, root, MFM], capture_output=True, text=True, cwd=root)
                self.assertEqual(p.returncode, 0, p.stderr[-2000:])
                outs.append(p.stdout.strip().splitlines()[-1])
            self.assertEqual(outs[0], outs[1])
            self.assertNotEqual(json.loads(outs[0]), [])


class TestNoClipMessage(unittest.TestCase):
    def test_message_mentions_ai_limit(self):
        from clipengine.ranking import format_no_qualifying_message
        M._set_detection_stats(chunks_total=12, chunks_failed=8, rate_limited=True, heuristic_used=False)
        stats = M.get_last_detection_stats()
        self.assertEqual(stats["chunks_failed"], 8)
        self.assertIn("80/100", format_no_qualifying_message(80, None, 0))


if __name__ == "__main__":
    unittest.main()
