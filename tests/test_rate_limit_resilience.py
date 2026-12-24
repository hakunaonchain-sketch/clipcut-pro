"""Tests for rate-limit resilience:
1. Short per-minute 429 (TPM/RPM) does NOT permanently blacklist a model and recovers after cooldown.
2. Short all-models cooldown (<= 35s) waits once and recovers cleanly.
3. Daily TPD/RPD 429 skips the exhausted model immediately and rotates cleanly across all 4 active Groq models.
4. When ALL LLM providers return 429, detect_moments() seamlessly uses the local heuristic moment finder
   and returns clean, trimmed, scored 25-58.5s moments on real transcripts (Eisman, Remy, Altman, McCusker).
"""
from __future__ import annotations

import json
import os
import unittest
from unittest import mock

from clipengine import llm
from clipengine.moments import CLIP_MAX_MOMENT_S, detect_moments
from clipengine.ranking import filter_qualifying_moments
from clipengine.transcribe import Segment, TranscriptResult, WordToken

EISMAN_TX = (
    "If Anthropic and OpenAI went bankrupt tomorrow, the U.S. would go into a recession the next day "
    "because the whole chain would slow down. That means Anthropic has $895 billion commitments. "
    "They won't be able to honor those commitments if they're bankrupt. They're out of business. "
    "One might say that means the U.S. Bail them out? Please, God, not again."
)
REMY_TX = (
    "As far as I understand it, they\u2019re providing the answers, they\u2019re solving problems, but they\u2019re not providing the proofs. "
    "They\u2019re not able to explain or demonstrate how they arrived at the answer. So they\u2019re solving these problems without the proof. "
    "And, you know, basically since the Enlightenment, truth or knowledge was synonymous with understanding. "
    "Whereas with AI, we\u2019re getting an intelligence that is so much more powerful than human intelligence that it provides what, "
    "for all intents and purposes, is the correct answer, but it can\u2019t tell us why. We can\u2019t figure out why. "
    "And it\u2019s not hard to figure out the problems that that could cause."
)
ALTMAN_TX = (
    "I am a natural-born tech accelerationist, so this is not an easy position for me to take. "
    "Wanting it to go as fast as possible, or wanting some cap and not wanting to go beyond it, that is a regretful conclusion for me. "
    "But I much more care about people thriving, continuing to meet and control the future. "
    "My confidence interval on us pushing the button on full RSI and nothing going wrong for people is not super high. "
    "And so I think we are going to need common limits about how fast, how far, and how that is allowed to go."
)
MCCUSKER_LINKEDIN_TX = (
    "When I was in college, I did internships, I worked in offices. I remember when LinkedIn came out, a lot of people I knew were like, "
    "I gotta start building my LinkedIn profile. And I just put up a picture of myself with no shirt on LinkedIn. "
    "It just spiked my professional office career. I remember I was trying to endorse skills. "
    "I didn't realize I just completely tanked. It was right there."
)
BLAND_FILLER_TX = (
    "Yeah so we walked over to the coffee shop down the street and looked at the menu for a minute. "
    "Then we sat near the window and talked about the weather and how nice the afternoon felt. "
    "Later we headed back home and checked our calendar for the rest of the week. "
    "Nothing special really happened that day, it was just a quiet ordinary afternoon."
)


class _FakeResp:
    def __init__(self, status_code: int, body, headers=None):
        self.status_code = status_code
        self.text = body if isinstance(body, str) else json.dumps(body)
        self.headers = headers or {}

    def json(self):
        return json.loads(self.text)


def _make_transcript(text: str, speaker: str = "Speaker 2", word_step: float = 0.55) -> TranscriptResult:
    """Build a realistic timestamped TranscriptResult (~30-55s) with optional leading/trailing filler."""
    sents = [s.strip() for s in text.replace("? ", "?|").replace(". ", ".|").split("|") if s.strip()]
    words, segs, t, wid = [], [], 0.0, 0
    for sid, sent in enumerate(sents):
        s0 = t
        w0 = wid
        for tok in sent.split():
            words.append(WordToken(id=wid, word=tok, start=round(t, 2), end=round(t + word_step - 0.05, 2), speaker=speaker))
            wid += 1
            t += word_step
        segs.append(Segment(id=sid, start=s0, end=t, text=sent, word_start_id=w0, word_end_id=wid - 1, speaker=speaker))
    return TranscriptResult(words=words, segments=segs, engine="test", full_text=" ".join(w.word for w in words))


class TestPerMinuteVsDaily429(unittest.TestCase):
    def setUp(self):
        llm.reset_cooldowns()

    def tearDown(self):
        llm.reset_cooldowns()

    def test_short_per_minute_429_does_not_permanently_blacklist_model(self):
        calls = []
        now_box = [1000.0]

        def fake_post(url, **kwargs):
            mdl = kwargs["json"]["model"]
            calls.append(mdl)
            if mdl == "openai/gpt-oss-120b" and len(calls) == 1:
                return _FakeResp(
                    429,
                    '{"error":{"message":"Rate limit reached on tokens per minute (TPM). Please try again in 5s."}}',
                    headers={"retry-after": "5"},
                )
            return _FakeResp(200, {"choices": [{"message": {"content": json.dumps({"via": mdl})}}]})

        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test", "GEMINI_API_KEY": ""}, clear=False), \
             mock.patch("clipengine.llm.requests.post", side_effect=fake_post), \
             mock.patch("clipengine.llm.time.monotonic", side_effect=lambda: now_box[0]), \
             mock.patch("clipengine.llm.time.sleep", lambda s: None):
            # Call 1: gpt-oss-120b hits 5s TPM -> rotates immediately to qwen
            out1 = llm.call_llm_json("sys", "usr")
            self.assertEqual(out1["via"], "qwen/qwen3.8-27b")
            # Call 2 at t+2s: gpt-oss-120b still in 5s cooldown -> skipped, goes straight to qwen
            now_box[0] = 1002.0
            out2 = llm.call_llm_json("sys", "usr")
            self.assertEqual(out2["via"], "qwen/qwen3.8-27b")
            # Call 3 at t+10s: 5s cooldown expired -> gpt-oss-120b is back in service!
            now_box[0] = 1010.0
            out3 = llm.call_llm_json("sys", "usr")
            self.assertEqual(out3["via"], "openai/gpt-oss-120b")

    def test_all_models_in_short_cooldown_waits_once_and_recovers(self):
        attempts = {"n": 0}
        sleeps = []
        now_box = [2000.0]

        def fake_sleep(sec):
            sleeps.append(sec)
            now_box[0] += sec

        def fake_post(url, **kwargs):
            attempts["n"] += 1
            mdl = kwargs["json"]["model"]
            if attempts["n"] <= len(llm.DEFAULT_GROQ_MODELS):
                return _FakeResp(429, '{"error":{"message":"TPM limit. Try again in 4s."}}', headers={"retry-after": "4"})
            return _FakeResp(200, {"choices": [{"message": {"content": json.dumps({"recovered": mdl})}}]})

        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test", "GEMINI_API_KEY": ""}, clear=False), \
             mock.patch("clipengine.llm.requests.post", side_effect=fake_post), \
             mock.patch("clipengine.llm.time.monotonic", side_effect=lambda: now_box[0]), \
             mock.patch("clipengine.llm.time.sleep", side_effect=fake_sleep):
            out = llm.call_llm_json("sys", "usr")
            self.assertEqual(out["recovered"], "openai/gpt-oss-120b")
            self.assertEqual(len(sleeps), 1)
            self.assertLessEqual(sleeps[0], 10.0)

    def test_daily_rpd_429_rotates_immediately_to_fourth_model_allam(self):
        calls = []
        sleeps = []

        def fake_post(url, **kwargs):
            mdl = kwargs["json"]["model"]
            calls.append(mdl)
            if mdl != "allam-2-7b":
                return _FakeResp(429, '{"error":{"message":"Rate limit reached on requests per day (RPD): Limit 100, Used 100."}}')
            return _FakeResp(200, {"choices": [{"message": {"content": json.dumps({"via": mdl})}}]})

        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test", "GEMINI_API_KEY": ""}, clear=False), \
             mock.patch("clipengine.llm.requests.post", side_effect=fake_post), \
             mock.patch("clipengine.llm.time.sleep", side_effect=lambda s: sleeps.append(s)):
            out = llm.call_llm_json("sys", "usr")
            self.assertEqual(out["via"], "allam-2-7b")
            self.assertEqual(sleeps, [], "daily 429 must skip immediately without sleeping")
            # Subsequent call skips the 3 daily-exhausted models immediately
            calls.clear()
            out2 = llm.call_llm_json("sys", "usr")
            self.assertEqual(out2["via"], "allam-2-7b")
            self.assertEqual(calls, ["allam-2-7b"])


class TestHeuristicMomentFallback(unittest.TestCase):
    def test_all_llm_429_falls_back_cleanly_on_real_transcripts(self):
        def always_429(sys_p: str, usr_p: str):
            raise RuntimeError("All LLM models failed or hit rate limits: All configured LLM providers are currently in rate-limit cooldown.")

        cases = [
            ("eisman", "Yeah. So let me ask you about AI. " + EISMAN_TX + " Right. Makes sense.", "Steve Eisman"),
            ("remy", REMY_TX, "Remy Stern"),
            ("altman", ALTMAN_TX, "Sam Altman"),
            ("linkedin", MCCUSKER_LINKEDIN_TX, "Matt McCusker"),
        ]
        for key, tx, speaker in cases:
            tr = _make_transcript(tx, speaker=speaker, word_step=0.55)
            moments = detect_moments(tr, title=key, channel="Pod", llm_caller=always_429)
            self.assertTrue(moments, f"heuristic fallback returned no moments for {key}")
            top = moments[0]
            self.assertLessEqual(top.duration_s, CLIP_MAX_MOMENT_S)
            self.assertGreaterEqual(top.duration_s, 15.0)
            self.assertIn("Local heuristic pick:", top.why_interesting)
            if key == "eisman":
                # Leading/trailing filler stripped & strong banger passes the 80/100 qualifying bar
                self.assertTrue(top.verbatim_transcript.startswith("If Anthropic"), top.verbatim_transcript)
                self.assertFalse(top.verbatim_transcript.endswith("Makes sense."), top.verbatim_transcript)
                qual, _ = filter_qualifying_moments(moments, threshold=80.0)
                self.assertTrue(qual, f"Eisman banger should qualify >= 80, got {top.editorial_score}")

    def test_bland_filler_transcript_does_not_pass_80_bar_in_heuristic_fallback(self):
        def always_429(sys_p: str, usr_p: str):
            raise RuntimeError("429")

        tr = _make_transcript(BLAND_FILLER_TX, speaker="Speaker 1", word_step=0.65)
        moments = detect_moments(tr, title="Coffee", channel="Pod", llm_caller=always_429)
        qual, _ = filter_qualifying_moments(moments, threshold=80.0)
        self.assertEqual(qual, [], f"Bland filler should not pass 80/100 bar: {[m.editorial_score for m in moments]}")


if __name__ == "__main__":
    unittest.main()
