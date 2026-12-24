"""Tests for qualifying-score filtering, Groq 429 model skipping, and fallback regeneration quality."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from clipengine import llm, telegram_flow
from clipengine.caption_hybrid import generate_hybrid_caption
from clipengine.caption_katsuxbt import generate_katsuxbt_caption
from clipengine.caption_yonann import generate_yonann_caption
from clipengine.caption_x_premium import (
    _fallback_is_vague,
    generate_premium_x_caption,
    regenerate_premium_x_hook,
    verify_exact_transcript_preservation,
)
from clipengine.moments import Moment
from clipengine.transcribe import Segment, TranscriptResult, WordToken
from clipengine.ranking import (
    DEFAULT_MIN_QUALIFYING_SCORE,
    filter_qualifying_moments,
    min_qualifying_score,
    score_moment_editorial,
)

MCCUSKER_RESENT_TX = (
    "There's no greater resentment than the resentment a child has where a parent dictated their whole life and told them what to do. "
    "You don't want that. A lot of that is security because I've heard that happening to people where the parents grew up with not a lot of money, "
    "and they're like, you need to do something. You need to do this. You're not studying f*cking birds. "
    "You know how that band turns out to be Blink-182 or something? Yeah, I hate you forever."
)
ALTMAN_TX = (
    "I am a natural-born tech accelerationist, so this is not an easy position for me to take. "
    "Wanting it to go as fast as possible, or wanting some cap and not wanting to go beyond it, that is a regretful conclusion for me. "
    "But I much more care about people thriving, continuing to meet and control the future. "
    "My confidence interval on us pushing the button on full RSI and nothing going wrong for people is not super high. "
    "And so I think we are going to need common limits about how fast, how far, and how that is allowed to go."
)
REMY_TX = (
    "As far as I understand it, they\u2019re providing the answers, they\u2019re solving problems, but they\u2019re not providing the proofs. "
    "They\u2019re not able to explain or demonstrate how they arrived at the answer. So they\u2019re solving these problems without the proof. "
    "And, you know, basically since the Enlightenment, truth or knowledge was synonymous with understanding. "
    "Whereas with AI, we\u2019re getting an intelligence that is so much more powerful than human intelligence that it provides what, "
    "for all intents and purposes, is the correct answer, but it can\u2019t tell us why. We can\u2019t figure out why. "
    "And it\u2019s not hard to figure out the problems that that could cause."
)
LINKEDIN_TX = (
    "When I was in college, I did internships, I worked in offices. I remember when LinkedIn came out, a lot of people I knew were like, "
    "I gotta start building my LinkedIn profile. And I just put up a picture of myself with no shirt on LinkedIn. "
    "It just spiked my professional office career. I didn't realize I just completely tanked. It was right there."
)


def make_moment(tx: str, score: float, rank: int = 1, speaker: str = "Speaker 1", why: str = "a strong claim") -> Moment:
    return Moment(
        start_ts="00:01:00", end_ts="00:01:40", start_s=60.0, end_s=100.0, duration_s=40.0,
        verbatim_transcript=tx, speaker=speaker, opening_sentence=tx.split(".")[0], why_interesting=why,
        standalone_score=8.5, hook_score=8.5, shareability_score=8.0, overall_ranking=rank,
        composite_score=8.4, editorial_score=score,
    )


def _transcript(texts):
    words, segs, t = [], [], 0.0
    for sid, text in enumerate(texts):
        toks = text.split()
        ws = len(words)
        for tok in toks:
            words.append(WordToken(id=len(words), word=tok, start=t, end=t + 0.5))
            t += 0.5
        segs.append(Segment(id=sid, start=words[ws].start, end=words[-1].end, text=text,
                            word_start_id=ws, word_end_id=len(words) - 1))
        t += 1.0
    return TranscriptResult(words=words, segments=segs, engine="test", full_text=" ".join(texts))


class FakeTg:
    def __init__(self):
        self.messages = []
        self.markups = []
        self.answered = []

    def send_message(self, chat_id, text, reply_markup=None):
        self.messages.append(text)
        self.markups.append(reply_markup)
        return {"message_id": len(self.messages)}

    def answer_callback_query(self, cb_id, text=None):
        self.answered.append(cb_id)


class FakeInfo:
    title = "Test Podcast"
    channel = "Test Channel"
    channel_handle = ""
    source_path = "/nonexistent.mp4"

    def to_dict(self):
        return {"title": self.title, "source_path": self.source_path}


class FakeJob:
    def __init__(self, workdir, payload=None):
        self.job_id = "jobqual1"
        self.chat_id = 1
        self.workdir = workdir
        self.source = "https://www.youtube.com/watch?v=abcdefghijk"
        self.source_type = "youtube"
        self.payload = payload or {}


def offline_styles(m, **kw):
    return {
        "yonann": generate_yonann_caption(m, hook_generator=lambda *_: []).to_dict(),
        "katsuxbt": generate_katsuxbt_caption(m, framing_generator=lambda *_: ("", "")).to_dict(),
        "hybrid": generate_hybrid_caption(m, framing_generator=lambda *_: ("", "")).to_dict(),
    }


class TestThresholdConfig(unittest.TestCase):
    def test_default_threshold_is_80(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MIN_QUALIFYING_SCORE", None)
            self.assertEqual(DEFAULT_MIN_QUALIFYING_SCORE, 80.0)
            self.assertEqual(min_qualifying_score(), 80.0)

    def test_env_override_and_invalid_values(self):
        with mock.patch.dict(os.environ, {"MIN_QUALIFYING_SCORE": "85"}):
            self.assertEqual(min_qualifying_score(), 85.0)
        with mock.patch.dict(os.environ, {"MIN_QUALIFYING_SCORE": "abc"}):
            self.assertEqual(min_qualifying_score(), 80.0)
        with mock.patch.dict(os.environ, {"MIN_QUALIFYING_SCORE": "150"}):
            self.assertEqual(min_qualifying_score(), 100.0)

    def test_scale_on_real_transcripts(self):
        # 0-100 editorial scale: bare-minimum 7/7/7 candidates land ~69-71, 8/8/8 ~78, 8.5/8.5/8 ~81, 9/9/9 ~86.
        for tx in (MCCUSKER_RESENT_TX, ALTMAN_TX, REMY_TX, LINKEDIN_TX):
            low = score_moment_editorial(tx, tx.split(".")[0], 7, 7, 7).editorial_score
            mid = score_moment_editorial(tx, tx.split(".")[0], 8, 8, 8).editorial_score
            good = score_moment_editorial(tx, tx.split(".")[0], 8.5, 8.5, 8).editorial_score
            strong = score_moment_editorial(tx, tx.split(".")[0], 9, 9, 9).editorial_score
            self.assertLess(low, 80.0)
            self.assertLess(mid, 80.0)
            self.assertGreaterEqual(good, 80.0)
            self.assertGreater(strong, good)


class TestQualifyingFilter(unittest.TestCase):
    def test_zero_qualifying(self):
        ms = [make_moment(ALTMAN_TX, 71.0), make_moment(REMY_TX, 64.5)]
        q, d = filter_qualifying_moments(ms, threshold=80)
        self.assertEqual(q, [])
        self.assertEqual(len(d), 2)

    def test_one_qualifying(self):
        ms = [make_moment(ALTMAN_TX, 71.0), make_moment(REMY_TX, 83.2)]
        q, d = filter_qualifying_moments(ms, threshold=80)
        self.assertEqual([m.editorial_score for m in q], [83.2])
        self.assertEqual(q[0].overall_ranking, 1)

    def test_multiple_qualifying_sorted_highest_first(self):
        ms = [make_moment(ALTMAN_TX, 81.0), make_moment(REMY_TX, 79.9), make_moment(LINKEDIN_TX, 90.5),
              make_moment(MCCUSKER_RESENT_TX, 85.0)]
        q, d = filter_qualifying_moments(ms, threshold=80)
        self.assertEqual([m.editorial_score for m in q], [90.5, 85.0, 81.0])
        self.assertEqual([m.overall_ranking for m in q], [1, 2, 3])
        self.assertEqual([m.editorial_score for m in d], [79.9])

    def test_threshold_is_inclusive(self):
        q, _ = filter_qualifying_moments([make_moment(ALTMAN_TX, 80.0)], threshold=80)
        self.assertEqual(len(q), 1)

    def test_existing_cap_of_10(self):
        ms = [make_moment(ALTMAN_TX, 81.0 + i) for i in range(12)]
        q, d = filter_qualifying_moments(ms, threshold=80)
        self.assertEqual(len(q), 10)
        self.assertEqual(len(d), 2)
        self.assertEqual(q[0].editorial_score, 92.0)


class JobHarness(unittest.TestCase):
    def run_job(self, moments, payload=None, env=None):
        tmp = tempfile.mkdtemp()
        tg = FakeTg()
        captioned = []

        def styles(m, **kw):
            captioned.append(m.editorial_score)
            return offline_styles(m)

        envd = {"CAPTION_WORKERS": "1"}
        if env:
            envd.update(env)
        with mock.patch.dict(os.environ, envd), \
             mock.patch.object(telegram_flow, "ingest_source", return_value=FakeInfo()), \
             mock.patch.object(telegram_flow, "transcribe_media", return_value=_transcript(["hello world."] * 3)), \
             mock.patch.object(telegram_flow, "detect_moments", return_value=list(moments)), \
             mock.patch.object(telegram_flow, "generate_all_caption_styles", side_effect=styles), \
             mock.patch.object(telegram_flow.ClipJobQueue, "start_workers", lambda *a, **k: None):
            os.environ.pop("MIN_QUALIFYING_SCORE", None) if not (env and "MIN_QUALIFYING_SCORE" in env) else None
            ctl = telegram_flow.ClipEngineTelegramController(tg, db_path=Path(tmp) / "db.sqlite")
            ctl.queue.update_job = lambda *a, **k: None
            try:
                res = ctl._process_clip_job(FakeJob(tmp, payload))
            finally:
                ctl.shutdown(wait=False)
        return res, tg, captioned


class TestJobLevelFiltering(JobHarness):
    def test_dropped_clips_skip_captioning(self):
        ms = [make_moment(LINKEDIN_TX, 88.0, speaker="Matt McCusker"), make_moment(ALTMAN_TX, 72.0, speaker="Sam Altman"),
              make_moment(REMY_TX, 84.0, speaker="Remy Stern")]
        res, tg, captioned = self.run_job(ms)
        self.assertEqual(sorted(captioned), [84.0, 88.0])
        scores = [e["moment"]["editorial_score"] for e in res["moments"]]
        self.assertEqual(scores, [88.0, 84.0])
        cards = [m for m in tg.messages if m.startswith("Moment #")]
        self.assertEqual(len(cards), 2)
        self.assertIn("Score 88.0/100", cards[0])
        self.assertIn("Score 84.0/100", cards[1])

    def test_one_qualifying_sends_one(self):
        res, tg, captioned = self.run_job([make_moment(ALTMAN_TX, 70.0), make_moment(LINKEDIN_TX, 86.0)])
        self.assertEqual(len(res["moments"]), 1)
        self.assertEqual(captioned, [86.0])

    def test_zero_qualifying_sends_message_and_override_button_without_captioning(self):
        res, tg, captioned = self.run_job([make_moment(ALTMAN_TX, 71.3), make_moment(REMY_TX, 66.0)])
        self.assertEqual(res["moments"], [])
        self.assertEqual(captioned, [])
        msg = [m for m in tg.messages if "No clips passed" in m]
        self.assertTrue(msg, tg.messages)
        self.assertIn("No clips passed the 80/100 bar (best found: 71/100).", msg[0])
        markup = tg.markups[tg.messages.index(msg[0])]
        self.assertEqual(markup["inline_keyboard"][0][0]["callback_data"], "ce:sendtop:jobqual1")

    def test_env_threshold_changes_filter(self):
        res, tg, captioned = self.run_job([make_moment(ALTMAN_TX, 82.0), make_moment(REMY_TX, 86.0)],
                                          env={"MIN_QUALIFYING_SCORE": "85"})
        self.assertEqual([e["moment"]["editorial_score"] for e in res["moments"]], [86.0])

    def test_override_sends_only_top_clip(self):
        res, tg, captioned = self.run_job([make_moment(ALTMAN_TX, 71.0), make_moment(REMY_TX, 66.0)],
                                          payload={"qualifying_override": True})
        self.assertEqual(len(res["moments"]), 1)
        self.assertEqual(res["moments"][0]["moment"]["editorial_score"], 71.0)


class _FakeResp:
    def __init__(self, status_code, body, headers=None):
        self.status_code = status_code
        self.text = body if isinstance(body, str) else json.dumps(body)
        self.headers = headers or {}

    def json(self):
        return json.loads(self.text)


class TestGroq429Skipping(unittest.TestCase):
    def setUp(self):
        llm.reset_cooldowns()

    def tearDown(self):
        llm.reset_cooldowns()

    def test_rate_limited_model_is_not_retried_later_in_process(self):
        calls = []

        def fake_post(url, **kwargs):
            mdl = kwargs["json"]["model"]
            calls.append(mdl)
            if mdl == "openai/gpt-oss-120b":
                return _FakeResp(429, '{"error":{"message":"Rate limit reached. Please try again in 1s."}}')
            return _FakeResp(200, {"choices": [{"message": {"content": '{"ok": true}'}}]})

        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test", "GEMINI_API_KEY": ""}, clear=False), \
             mock.patch("clipengine.llm.requests.post", side_effect=fake_post), \
             mock.patch("clipengine.llm.time.sleep", lambda s: None):
            llm.call_llm_json("s", "u")
            self.assertEqual(calls.count("openai/gpt-oss-120b"), 1, "no same-model retry after 429")
            # Pretend the cooldown already expired: the model must still be skipped for this process.
            llm._COOLDOWN_UNTIL.clear()
            calls.clear()
            llm.call_llm_json("s", "u")
            llm.call_llm_json("s", "u")
            self.assertNotIn("openai/gpt-oss-120b", calls)
            self.assertEqual(len(calls), 2)

    def test_all_models_429_raises_and_caption_falls_back_to_deterministic(self):
        calls = []

        def all_429(url, **kwargs):
            calls.append(kwargs["json"].get("model"))
            return _FakeResp(429, '{"error":{"message":"Rate limit reached on requests per day"}}')

        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test", "GEMINI_API_KEY": ""}, clear=False), \
             mock.patch("clipengine.llm.requests.post", side_effect=all_429), \
             mock.patch("clipengine.llm.time.sleep", lambda s: None):
            with self.assertRaises(RuntimeError):
                llm.call_llm_json("s", "u")
            first = len(calls)
            self.assertEqual(first, 3)
            with self.assertRaises(RuntimeError):
                llm.call_llm_json("s", "u")
            self.assertEqual(len(calls), first, "exhausted models are not probed again")

            m = make_moment(ALTMAN_TX, 86.0, speaker="Sam Altman", why="accepting limits on AI development")
            res = generate_premium_x_caption(m, use_llm=True)
            self.assertEqual(res.engine, "deterministic")
            self.assertTrue(res.qc.passed, res.qc.issues)
            ok, err = verify_exact_transcript_preservation(ALTMAN_TX, res.original_captions)
            self.assertTrue(ok, err)


class TestFallbackRegenerationQuality(unittest.TestCase):
    def test_vague_fragments_detected(self):
        for h in [
            "Matt McCusker warns you need to do this.",
            "Jeff Teague warns he can tell you the moment.",
            "Matt McCusker warns a lot of that is security because he has heard that happening to people where the parents grew up.",
            "Someone says that's why it was crazy.",
        ]:
            self.assertTrue(_fallback_is_vague(h), h)
        for h in [
            "Matt McCusker says there's no greater resentment than a child whose parents dictated their entire life.",
            "Mark Minervini says every trade he held for seven or more days made him $1.1 million in net profit.",
            "Ansem warns the market makers don't even need to move spot price more than 5 percent to wipe out $300 million in leveraged longs.",
        ]:
            self.assertFalse(_fallback_is_vague(h), h)

    def test_mccusker_second_regeneration_is_concrete(self):
        m = make_moment(MCCUSKER_RESENT_TX, 86.0, speaker="Matt McCusker",
                        why="no greater resentment than a child whose parents dictated their entire life")
        first = generate_premium_x_caption(m, use_llm=False)
        r1 = regenerate_premium_x_hook(first.to_dict(), m, use_llm=False)
        r2 = regenerate_premium_x_hook(r1.to_dict(), m, use_llm=False)
        self.assertNotIn("you need to do this", r2.hook.lower())
        self.assertFalse(_fallback_is_vague(r2.hook), r2.hook)
        self.assertTrue(r2.qc.passed, (r2.hook, r2.qc.issues))
        self.assertNotEqual(r2.hook, r1.hook)
        self.assertEqual(first.original_captions, r2.original_captions)
        ok, err = verify_exact_transcript_preservation(MCCUSKER_RESENT_TX, r2.original_captions)
        self.assertTrue(ok, err)

    def test_first_two_fallback_regenerations_on_real_clips_are_not_vague(self):
        clips = [
            (ALTMAN_TX, "Sam Altman", "accepting limits on AI development"),
            (REMY_TX, "Remy Stern", "AI solving mathematical problems without proofs"),
            (LINKEDIN_TX, "Matt McCusker", "he completely ruined his professional career on LinkedIn before it even started"),
        ]
        for tx, sp, why in clips:
            m = make_moment(tx, 86.0, speaker=sp, why=why)
            res = generate_premium_x_caption(m, use_llm=False)
            for _ in range(2):
                res = regenerate_premium_x_hook(res.to_dict(), m, use_llm=False)
                self.assertFalse(_fallback_is_vague(res.hook), res.hook)
                self.assertTrue(res.qc.passed, (res.hook, res.qc.issues))
                ok, err = verify_exact_transcript_preservation(tx, res.original_captions)
                self.assertTrue(ok, err)


if __name__ == "__main__":
    unittest.main()
