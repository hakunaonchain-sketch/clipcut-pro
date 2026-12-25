"""Comprehensive tests for the 4-pillar ClipCut Pro upgrade:
1. Elite moment finding, X-native viral trigger scoring, trailing filler trimming, leading audio pad safety
2. Elite X hook (hedge-word ban, concrete trigger surfacing, Steve Eisman real transcript, 1st/2nd/3rd regen QC pass)
   + mobile-readable 1-2 sentence verbatim quote paragraphs
3. Clean 1-tap copy-paste Telegram delivery (video with metadata caption + reply with pure copyable X caption)
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from clipengine import telegram_flow
from clipengine.caption_hybrid import generate_hybrid_caption
from clipengine.caption_katsuxbt import generate_katsuxbt_caption
from clipengine.caption_x_premium import (
    evaluate_caption_quality,
    generate_premium_x_caption,
    regenerate_premium_x_hook,
    segment_original_transcript,
    verify_exact_transcript_preservation,
)
from clipengine.caption_yonann import generate_yonann_caption
from clipengine.cutter import ClipArtifact, compute_safe_boundaries
from clipengine.moments import CLIP_MAX_MOMENT_S, Moment, _build_detection_prompts, tighten_moment_opening
from clipengine.ranking import score_moment_editorial
from clipengine.transcribe import Segment, TranscriptResult, WordToken

EISMAN_TX = (
    "If Anthropic and OpenAI went bankrupt tomorrow, the U.S. would go into a recession the next day "
    "because the whole chain would slow down. That means Anthropic has $895 billion commitments. "
    "They won't be able to honor those commitments if they're bankrupt. They're out of business. "
    "One might say that means the U.S. Bail them out? Please, God, not again."
)
EISMAN_WEAK_HOOK = (
    "Steve Eisman says the U.S. could go into a recession if Anthropic and OpenAI went bankrupt."
)
EISMAN_WINNING_HOOK = (
    "Steve Eisman says an OpenAI and Anthropic collapse would trigger a U.S. recession overnight, "
    "and begs the government not to bail them out."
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
MCCUSKER_RESENT_TX = (
    "There's no greater resentment than the resentment a child has where a parent dictated their whole life and told them what to do. "
    "You don't want that. A lot of that is security because I've heard that happening to people where the parents grew up with not a lot of money, "
    "and they're like, you need to do something. You need to do this. You're not studying f*cking birds. "
    "You know how that band turns out to be Blink-182 or something? Yeah, I hate you forever."
)
MCCUSKER_LINKEDIN_TX = (
    "When I was in college, I did internships, I worked in offices. I remember when LinkedIn came out, a lot of people I knew were like, "
    "I gotta start building my LinkedIn profile. And I just put up a picture of myself with no shirt on LinkedIn. "
    "It just spiked my professional office career. I didn't realize I just completely tanked. It was right there."
)


def _moment(tx: str, speaker: str = "Steve Eisman", why: str = "", score: float = 88.0, duration_s: float = 40.0) -> Moment:
    return Moment(
        start_ts="00:01:00", end_ts="00:01:40", start_s=60.0, end_s=60.0 + duration_s, duration_s=duration_s,
        verbatim_transcript=tx, speaker=speaker, opening_sentence=tx.split(".")[0], why_interesting=why,
        standalone_score=9.0, hook_score=9.0, shareability_score=9.0, overall_ranking=1,
        composite_score=9.0, editorial_score=score,
    )


def _build_transcript(lines, word_step: float = 0.4):
    words, segments, t, wid = [], [], 0.0, 0
    for sid, (spk, sent) in enumerate(lines):
        toks = sent.split()
        start_id = wid
        s0 = t
        for tok in toks:
            words.append(WordToken(id=wid, word=tok, start=round(t, 2), end=round(t + word_step - 0.05, 2), speaker=spk))
            wid += 1
            t += word_step
        segments.append(Segment(id=sid, start=s0, end=t, text=sent, word_start_id=start_id, word_end_id=wid - 1, speaker=spk))
    return TranscriptResult(words=words, segments=segments, engine="test", full_text=" ".join(w.word for w in words))


def _moment_for(tr: TranscriptResult) -> Moment:
    w0, w1 = tr.words[0], tr.words[-1]
    m = _moment(tr.full_text, speaker="Speaker 2", duration_s=round(w1.end - w0.start, 3))
    m.start_s, m.end_s = w0.start, w1.end
    m.word_start_id, m.word_end_id = w0.id, w1.id
    m.segment_start_id, m.segment_end_id = 0, len(tr.segments) - 1
    return m


class TestPillar1MomentFindingAndBoundaries(unittest.TestCase):
    def test_detection_prompt_rewards_x_viral_triggers_and_under_60s(self):
        tr = _build_transcript([("Speaker 1", "Anthropic has $895 billion in commitments.")])
        sys_p, _ = _build_detection_prompts(tr.segments, title="AI", channel="Pod")
        self.assertIn("X-native viral triggers", sys_p)
        self.assertIn("25 to 58 seconds", sys_p)
        self.assertIn("Clean punchline/payoff ending", sys_p)

    def test_trailing_host_filler_and_transitions_are_trimmed_cleanly(self):
        core = [
            ("Speaker 2", "If Anthropic and OpenAI went bankrupt tomorrow, the U.S. would go into a recession the next day."),
            ("Speaker 2", "That means Anthropic has $895 billion commitments."),
            ("Speaker 2", "They won't be able to honor those commitments if they're bankrupt."),
            ("Speaker 2", "One might say that means the U.S. Bail them out?"),
            ("Speaker 2", "Please, God, not again."),
        ]
        tr = _build_transcript(
            [("Speaker 1", "Yeah."), ("Speaker 1", "So let me ask you about AI.")]
            + core
            + [("Speaker 1", "Right."), ("Speaker 1", "Makes sense."), ("Speaker 1", "Interesting, so let's move on to the next topic.")]
        )
        out = tighten_moment_opening(_moment_for(tr), tr)
        self.assertTrue(out.verbatim_transcript.startswith("If Anthropic and OpenAI"), out.verbatim_transcript)
        self.assertTrue(out.verbatim_transcript.endswith("Please, God, not again."), out.verbatim_transcript)
        self.assertLessEqual(out.duration_s, CLIP_MAX_MOMENT_S)

    def test_ranking_penalizes_trailing_host_transition(self):
        clean = score_moment_editorial(EISMAN_TX, EISMAN_TX.split(".")[0], 9.0, 9.0, 9.0)
        dirty_tx = EISMAN_TX + " Interesting, so let's move on."
        dirty = score_moment_editorial(dirty_tx, dirty_tx.split(".")[0], 9.0, 9.0, 9.0)
        pen_names = {p.name for p in dirty.penalties_applied}
        self.assertIn("trailing_host_transition", pen_names)
        self.assertLess(dirty.editorial_score, clean.editorial_score)

    def test_leading_audio_pad_safety_without_crossing_prev_word(self):
        # Gap before moment start is 0.16s: pad should be >= 0.12s and strictly > prev_word.end
        words = [
            WordToken(id=0, word="Okay.", start=0.0, end=0.84, speaker="Speaker 1"),
            WordToken(id=1, word="If", start=1.00, end=1.20, speaker="Speaker 2"),
            WordToken(id=2, word="Anthropic", start=1.25, end=1.80, speaker="Speaker 2"),
            WordToken(id=3, word="fails.", start=1.85, end=2.30, speaker="Speaker 2"),
            WordToken(id=4, word="Right.", start=2.60, end=2.90, speaker="Speaker 1"),
        ]
        m = _moment("If Anthropic fails.", duration_s=1.30)
        m.start_s, m.end_s = 1.00, 2.30
        m.word_start_id, m.word_end_id = 1, 3
        cs, ce = compute_safe_boundaries(m, words, media_duration=10.0)
        self.assertGreater(cs, words[0].end)
        self.assertGreaterEqual(round(m.start_s - cs, 3), 0.12)
        self.assertLess(ce, words[4].start)


class TestPillar2EismanHookAndVerbatimParagraphs(unittest.TestCase):
    def test_qc_rejects_weak_hedged_eisman_hook_and_passes_winning_hook(self):
        segs = segment_original_transcript(EISMAN_TX)
        weak_qc = evaluate_caption_quality(EISMAN_WEAK_HOOK, segs, EISMAN_TX, speaker="Steve Eisman")
        self.assertFalse(weak_qc.passed)
        self.assertFalse(weak_qc.checks["tension_first"])
        self.assertTrue(any("hedge" in i.lower() and "could" in i.lower() for i in weak_qc.issues), weak_qc.issues)

        win_qc = evaluate_caption_quality(EISMAN_WINNING_HOOK, segs, EISMAN_TX, speaker="Steve Eisman")
        self.assertTrue(win_qc.passed, win_qc.issues)

    def test_eisman_fallback_surfaces_recession_and_bailout_and_passes_qc(self):
        m = _moment(EISMAN_TX, speaker="Steve Eisman", why="Anthropic and OpenAI bankruptcy would trigger a US recession")
        res = generate_premium_x_caption(m, source_title="Steve Eisman on AI", use_llm=False)
        self.assertTrue(res.qc.passed, (res.hook, res.qc.issues))
        self.assertNotIn("could", res.hook.lower())
        self.assertIn("recession", res.hook.lower())
        self.assertTrue("bail" in res.hook.lower() or "$895" in res.hook, res.hook)
        ok, err = verify_exact_transcript_preservation(EISMAN_TX, res.original_captions)
        self.assertTrue(ok, err)

    def test_verbatim_paragraph_formatting_is_scannable_and_100_percent_exact(self):
        segs = segment_original_transcript(EISMAN_TX)
        ok, err = verify_exact_transcript_preservation(EISMAN_TX, segs)
        self.assertTrue(ok, err)
        # Grouped into clean 1-2 sentence mobile paragraphs (fewer blocks than 6 raw sentences, never 1 giant wall)
        self.assertGreaterEqual(len(segs), 3)
        self.assertLess(len(segs), 6)
        # Every paragraph ends cleanly on a sentence boundary (never split mid-sentence)
        for seg in segs:
            self.assertTrue(seg.endswith((".", "?", "!")), f"mid-sentence split: {seg!r}")

    def test_first_second_and_third_fallback_regenerations_all_pass_qc(self):
        clips = [
            ("eisman", EISMAN_TX, "Steve Eisman", "Anthropic and OpenAI bankruptcy would trigger a US recession"),
            ("remy", REMY_TX, "Remy Stern", "AI solving mathematical problems without proofs"),
            ("altman", ALTMAN_TX, "Sam Altman", "accepting limits on AI development"),
            ("resent", MCCUSKER_RESENT_TX, "Matt McCusker", "no greater resentment than a child whose parents dictated their entire life"),
            ("linkedin", MCCUSKER_LINKEDIN_TX, "Matt McCusker", "he completely ruined his professional career on LinkedIn before it even started"),
        ]
        for key, tx, speaker, why in clips:
            m = _moment(tx, speaker=speaker, why=why)
            cur = generate_premium_x_caption(m, use_llm=False)
            self.assertTrue(cur.qc.passed, f"{key} H0 failed: {cur.hook!r} {cur.qc.issues}")
            seen = {cur.hook}
            for step in (1, 2, 3):
                cur = regenerate_premium_x_hook(cur.to_dict(), m, use_llm=False)
                self.assertTrue(cur.qc.passed, f"{key} R{step} failed: {cur.hook!r} {cur.qc.issues}")
                self.assertNotIn(cur.hook, seen, f"{key} R{step} repeated hook")
                seen.add(cur.hook)
                ok, err = verify_exact_transcript_preservation(tx, cur.original_captions)
                self.assertTrue(ok, err)


class TestPillar3TelegramPairedDelivery(unittest.TestCase):
    def test_video_delivered_with_metadata_and_reply_has_pure_copyable_x_caption(self):
        class RichFakeTg:
            def __init__(self):
                self.videos = []
                self.messages = []
                self.answered = []
                self._next_id = 100

            def send_video(self, chat_id, path, caption=None, width=None, height=None):
                self._next_id += 1
                mid = self._next_id
                self.videos.append({"chat_id": chat_id, "path": path, "caption": caption, "message_id": mid})
                return {"ok": True, "result": {"message_id": mid}}

            def send_message(self, chat_id, text, reply_markup=None, reply_to_message_id=None):
                self._next_id += 1
                self.messages.append({
                    "chat_id": chat_id,
                    "text": text,
                    "reply_markup": reply_markup,
                    "reply_to_message_id": reply_to_message_id,
                    "message_id": self._next_id,
                })
                return {"ok": True, "result": {"message_id": self._next_id}}

            def answer_callback_query(self, cb_id, text=None):
                self.answered.append(cb_id)

        with tempfile.TemporaryDirectory() as tmp:
            src_video = Path(tmp) / "source.mp4"
            src_video.write_bytes(b"fake-mp4")

            class FakeInfo:
                title = "Steve Eisman Interview"
                channel = "Finance Pod"
                channel_handle = "@financepod"
                source_path = str(src_video)

                def to_dict(self):
                    return {"title": self.title, "channel": self.channel, "channel_handle": self.channel_handle, "source_path": self.source_path}

            def fake_render(src_path, m_obj, out_file, **kw):
                Path(out_file).write_bytes(b"rendered-mp4")
                return ClipArtifact(
                    video_path=Path(out_file), width=1920, height=1080,
                    duration_s=m_obj.duration_s, clip_start_s=m_obj.start_s, clip_end_s=m_obj.end_s,
                    is_preview=False, has_subtitles=False,
                )

            def offline_styles(m, **kw):
                return {
                    "yonann": generate_yonann_caption(m, hook_generator=lambda *_: []).to_dict(),
                    "katsuxbt": generate_katsuxbt_caption(m, framing_generator=lambda *_: ("", "")).to_dict(),
                    "hybrid": generate_hybrid_caption(m, framing_generator=lambda *_: ("", "")).to_dict(),
                }

            tg = RichFakeTg()
            m1 = _moment(EISMAN_TX, speaker="Steve Eisman", why="AI bankruptcy would trigger a U.S. recession overnight", score=88.5, duration_s=44.0)
            tr = _build_transcript([("Steve Eisman", EISMAN_TX)])

            with mock.patch.dict(os.environ, {"GROQ_API_KEY": "", "GEMINI_API_KEY": "", "CAPTION_WORKERS": "1", "CUT_WORKERS": "1"}), \
                 mock.patch.object(telegram_flow, "ingest_source", return_value=FakeInfo()), \
                 mock.patch.object(telegram_flow, "transcribe_media", return_value=tr), \
                 mock.patch.object(telegram_flow, "detect_moments", return_value=[m1]), \
                 mock.patch.object(telegram_flow, "generate_all_caption_styles", side_effect=offline_styles), \
                 mock.patch.object(telegram_flow, "render_final_export", side_effect=fake_render), \
                 mock.patch.object(telegram_flow.ClipJobQueue, "start_workers", lambda *a, **k: None):
                ctrl = telegram_flow.ClipEngineTelegramController(tg, db_path=Path(tmp) / "db.sqlite")
                try:
                    job = ctrl.queue.enqueue(555, "https://www.youtube.com/watch?v=eisman12345", source_type="youtube")
                    res = ctrl._process_clip_job(job)

                    # 1. Video sent first with compact metadata caption
                    self.assertEqual(len(tg.videos), 1)
                    vid = tg.videos[0]
                    self.assertIn("Clip 1/1 · 44s · Score 88.5/100", vid["caption"])
                    self.assertIn("AI bankruptcy would trigger a U.S. recession overnight", vid["caption"])

                    # 2. Immediately followed by a reply to that exact video message containing ONLY pure copyable X caption
                    reply_msgs = [m for m in tg.messages if m["reply_to_message_id"] == vid["message_id"]]
                    self.assertEqual(len(reply_msgs), 1)
                    cap_msg = reply_msgs[0]
                    cap_text = cap_msg["text"]
                    self.assertNotIn("CLIP 1", cap_text)
                    self.assertNotIn("Clip 1", cap_text)
                    self.assertNotIn("Score", cap_text)
                    self.assertNotIn("Moment #", cap_text)
                    self.assertIn("\n\n", cap_text)
                    self.assertNotIn("HOOK:", cap_text)
                    self.assertNotIn("SUB-HOOK:", cap_text)
                    # EXACTLY ONE inline button attached (no Katsu, no Yonann, no Caption Pack)
                    btn_texts = [b["text"] for row in cap_msg["reply_markup"]["inline_keyboard"] for b in row]
                    self.assertEqual(btn_texts, ["🔄 Regenerate caption"])

                    # 3. Tapping Regenerate hook replies to the same video message with a fresh pure copyable caption
                    ctrl.handle_callback({
                        "id": "cb_regen_vid",
                        "data": f"ce:reghook:{job.job_id}:0",
                        "message": {"chat": {"id": 555}},
                    })
                    reply_msgs2 = [m for m in tg.messages if m["reply_to_message_id"] == vid["message_id"]]
                    self.assertEqual(len(reply_msgs2), 2)
                    regen_text = reply_msgs2[1]["text"]
                    self.assertNotEqual(regen_text, cap_text)
                    self.assertNotIn("CLIP 1", regen_text)
                    self.assertNotIn("Score", regen_text)
                finally:
                    ctrl.shutdown(wait=False)


if __name__ == "__main__":
    unittest.main()
