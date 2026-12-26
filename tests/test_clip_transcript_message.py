"""Tests for the separate per-clip transcript message delivered after each X caption."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from clipengine import telegram_flow
from clipengine.caption_hybrid import generate_hybrid_caption
from clipengine.caption_katsuxbt import generate_katsuxbt_caption
from clipengine.caption_yonann import generate_yonann_caption
from clipengine.cutter import ClipArtifact
from clipengine.moments import Moment
from clipengine.telegram_flow import (
    clip_transcript_text,
    format_clip_transcript_messages,
    send_clip_transcript,
)
from clipengine.transcribe import Segment, TranscriptResult, WordToken

CLIP_TX = (
    "If Anthropic and OpenAI went bankrupt tomorrow, the U.S. would go into a recession the next day "
    "because the whole chain would slow down. That means Anthropic has $895 billion commitments. "
    "They won't be able to honor those commitments if they're bankrupt."
)
CLIP2_TX = (
    "When I was in college, I did internships, I worked in offices. I remember when LinkedIn came out, a lot of people I knew were like, "
    "I gotta start building my LinkedIn profile. And I just put up a picture of myself with no shirt on LinkedIn. "
    "I didn't realize I just completely tanked. It was right there."
)
BEFORE = "Welcome back everyone, today we have a special guest."
AFTER = "Interesting, so let's move on to the next topic."


def _transcript(blocks):
    words, segs, t = [], [], 0.0
    for sid, text in enumerate(blocks):
        toks = text.split()
        ws = len(words)
        for tok in toks:
            words.append(WordToken(id=len(words), word=tok, start=round(t, 2), end=round(t + 0.35, 2)))
            t += 0.4
        segs.append(Segment(id=sid, start=words[ws].start, end=words[-1].end, text=text,
                            word_start_id=ws, word_end_id=len(words) - 1))
        t += 1.0
    return TranscriptResult(words=words, segments=segs, engine="test", full_text=" ".join(blocks))


def _moment_for_segment(tr, seg_id, score=88.5):
    seg = tr.segments[seg_id]
    text = " ".join(w.word for w in tr.words if seg.word_start_id <= w.id <= seg.word_end_id)
    return Moment(
        start_ts="00:00:00", end_ts="00:00:40", start_s=seg.start, end_s=seg.end,
        duration_s=round(seg.end - seg.start, 3), verbatim_transcript=text, speaker="Speaker 1",
        opening_sentence=text.split(".")[0], why_interesting="Strong story moment",
        standalone_score=9.0, hook_score=9.0, shareability_score=9.0, overall_ranking=1,
        composite_score=9.0, editorial_score=score,
        word_start_id=seg.word_start_id, word_end_id=seg.word_end_id,
        segment_start_id=seg_id, segment_end_id=seg_id,
    )


class FakeTg:
    def __init__(self, with_video=True):
        self.events = []  # ordered (kind, payload)
        self.with_video = with_video
        self._id = 100

    def send_video(self, chat_id, path, caption=None, width=None, height=None):
        self._id += 1
        self.events.append(("video", {"caption": caption, "message_id": self._id}))
        return {"ok": True, "result": {"message_id": self._id}}

    def send_message(self, chat_id, text, reply_markup=None, reply_to_message_id=None):
        self._id += 1
        self.events.append(("message", {"text": text, "reply_markup": reply_markup,
                                        "reply_to_message_id": reply_to_message_id, "message_id": self._id}))
        return {"ok": True, "result": {"message_id": self._id}}

    def answer_callback_query(self, cb_id, text=None):
        pass

    @property
    def messages(self):
        return [p for k, p in self.events if k == "message"]

    @property
    def transcripts(self):
        return [p for p in self.messages if p["text"].startswith("\U0001f4dd Transcript (Clip")]


def offline_styles(m, **kw):
    return {
        "yonann": generate_yonann_caption(m, hook_generator=lambda *_: []).to_dict(),
        "katsuxbt": generate_katsuxbt_caption(m, framing_generator=lambda *_: ("", "")).to_dict(),
        "hybrid": generate_hybrid_caption(m, framing_generator=lambda *_: ("", "")).to_dict(),
    }


class _DeliveryBase(unittest.TestCase):
    def run_job(self, tmp, tr, moments, with_video=True, payload=None, render_fails=False):
        src = Path(tmp) / "source.mp4"
        src.write_bytes(b"fake")

        class Info:
            title = "Podcast"
            channel = "Chan"
            channel_handle = ""
            source_path = str(src) if with_video else "/nonexistent/source.mp4"

            def to_dict(self):
                return {"title": self.title, "channel": self.channel, "source_path": self.source_path}

        def fake_render(src_path, m_obj, out_file, **kw):
            if render_fails:
                raise RuntimeError("render failed")
            Path(out_file).write_bytes(b"mp4")
            return ClipArtifact(video_path=Path(out_file), width=1280, height=720, duration_s=m_obj.duration_s,
                                clip_start_s=m_obj.start_s, clip_end_s=m_obj.end_s, is_preview=False, has_subtitles=True)

        tg = FakeTg(with_video)
        patches = [
            mock.patch.dict(os.environ, {"GROQ_API_KEY": "", "GEMINI_API_KEY": "", "CAPTION_WORKERS": "1", "CUT_WORKERS": "1"}),
            mock.patch.object(telegram_flow, "ingest_source", return_value=Info()),
            mock.patch.object(telegram_flow, "transcribe_media", return_value=tr),
            mock.patch.object(telegram_flow, "detect_moments", return_value=list(moments)),
            mock.patch.object(telegram_flow, "generate_all_caption_styles", side_effect=offline_styles),
            mock.patch.object(telegram_flow, "render_final_export", side_effect=fake_render),
            mock.patch.object(telegram_flow.ClipJobQueue, "start_workers", lambda *a, **k: None),
        ]
        for p in patches:
            p.start()
        ctrl = telegram_flow.ClipEngineTelegramController(tg, db_path=Path(tmp) / "db.sqlite")
        try:
            job = ctrl.queue.enqueue(42, "https://www.youtube.com/watch?v=abcdefghijk", source_type="youtube", payload=payload)
            ctrl._process_clip_job(job)
        finally:
            for p in patches:
                p.stop()
        return tg, ctrl, job


class TestTranscriptDelivery(_DeliveryBase):
    def test_transcript_sent_after_each_x_caption_and_matches_trimmed_segment(self):
        tr = _transcript([BEFORE, CLIP_TX, AFTER, CLIP2_TX, AFTER])
        m1 = _moment_for_segment(tr, 1, 90.0)
        m2 = _moment_for_segment(tr, 3, 86.0)
        with tempfile.TemporaryDirectory() as tmp:
            tg, ctrl, job = self.run_job(tmp, tr, [m1, m2])
            try:
                kinds = [k if k == "video" else ("transcript" if p["text"].startswith("\U0001f4dd Transcript") else "text")
                         for k, p in tg.events]
                # summary, then for each clip: video, X caption reply, transcript
                self.assertEqual(kinds, ["text", "video", "text", "transcript", "video", "text", "transcript"], kinds)

                transcripts = tg.transcripts
                self.assertEqual(len(transcripts), 2)
                self.assertTrue(transcripts[0]["text"].startswith("\U0001f4dd Transcript (Clip 1)\n\n"))
                self.assertTrue(transcripts[1]["text"].startswith("\U0001f4dd Transcript (Clip 2)\n\n"))
                body1 = transcripts[0]["text"].split("\n\n", 1)[1]
                body2 = transcripts[1]["text"].split("\n\n", 1)[1]
                self.assertEqual(body1, CLIP_TX)
                self.assertEqual(body2, CLIP2_TX)
                for t in transcripts:
                    self.assertNotIn("Welcome back", t["text"])
                    self.assertNotIn("move on", t["text"])
                    self.assertIsNone(t["reply_markup"])
                    self.assertNotRegex(t["text"], r"\d{2}:\d{2}")

                # X caption messages keep exactly one button
                caps = [p for k, p in tg.events if k == "message" and p["reply_to_message_id"]]
                self.assertEqual(len(caps), 2)
                for c in caps:
                    btns = [b["text"] for row in c["reply_markup"]["inline_keyboard"] for b in row]
                    self.assertEqual(btns, ["\U0001f504 Regenerate caption"])
            finally:
                ctrl.shutdown(wait=False)

    def test_regenerating_caption_does_not_resend_transcript(self):
        tr = _transcript([BEFORE, CLIP_TX, AFTER])
        m1 = _moment_for_segment(tr, 1)
        with tempfile.TemporaryDirectory() as tmp:
            tg, ctrl, job = self.run_job(tmp, tr, [m1])
            try:
                self.assertEqual(len(tg.transcripts), 1)
                ctrl.handle_callback({"id": "cb1", "data": f"ce:reghook:{job.job_id}:0", "message": {"chat": {"id": 42}}})
                ctrl.handle_callback({"id": "cb2", "data": f"ce:reghook:{job.job_id}:0", "message": {"chat": {"id": 42}}})
                self.assertEqual(len(tg.transcripts), 1)
            finally:
                ctrl.shutdown(wait=False)

    def test_send_top_clip_anyway_override_also_sends_transcript(self):
        tr = _transcript([BEFORE, CLIP_TX, AFTER])
        m1 = _moment_for_segment(tr, 1, 62.0)  # below the 80 bar, delivered only via override
        with tempfile.TemporaryDirectory() as tmp:
            tg, ctrl, job = self.run_job(tmp, tr, [m1], payload={"qualifying_override": True})
            try:
                self.assertEqual(len(tg.transcripts), 1)
                self.assertIn(CLIP_TX, tg.transcripts[0]["text"])
            finally:
                ctrl.shutdown(wait=False)

    def test_card_fallback_paths_also_send_transcript(self):
        tr = _transcript([BEFORE, CLIP_TX, AFTER])
        m1 = _moment_for_segment(tr, 1)
        for kwargs in ({"with_video": False}, {"render_fails": True}):
            with tempfile.TemporaryDirectory() as tmp:
                tg, ctrl, job = self.run_job(tmp, tr, [m1], **kwargs)
                try:
                    self.assertEqual(len(tg.transcripts), 1, kwargs)
                    texts = [p["text"] for p in tg.messages]
                    idx = next(i for i, t in enumerate(texts) if t.startswith("\U0001f4dd Transcript"))
                    self.assertIn("Verbatim transcript:", texts[idx - 1])
                finally:
                    ctrl.shutdown(wait=False)


class TestTranscriptFormatting(unittest.TestCase):
    def test_long_transcript_chunks_under_telegram_limit(self):
        sentence = "Robin Williams walked into the hospital room and made Christopher laugh for the first time. "
        body = (sentence * 120).strip()
        self.assertGreater(len(body), 4096)
        msgs = format_clip_transcript_messages(3, body)
        self.assertGreater(len(msgs), 1)
        for i, m in enumerate(msgs, start=1):
            self.assertLessEqual(len(m), 4096)
            self.assertTrue(m.startswith(f"\U0001f4dd Transcript (Clip 3) ({i}/{len(msgs)})\n\n"))
        rejoined = " ".join(m.split("\n\n", 1)[1] for m in msgs)
        self.assertEqual(rejoined.split(), body.split())

    def test_single_giant_sentence_without_punctuation_still_chunks(self):
        body = "word " * 2000
        msgs = format_clip_transcript_messages(1, body)
        self.assertGreater(len(msgs), 1)
        self.assertTrue(all(len(m) <= 4096 for m in msgs))
        self.assertEqual(" ".join(m.split("\n\n", 1)[1] for m in msgs).split(), body.split())

    def test_empty_transcript_is_graceful(self):
        msgs = format_clip_transcript_messages(2, "   ")
        self.assertEqual(len(msgs), 1)
        self.assertIn("Transcript (Clip 2)", msgs[0])
        self.assertIn("No transcript text was available", msgs[0])

        class Boom:
            def send_message(self, *a, **k):
                raise RuntimeError("telegram down")

        send_clip_transcript(Boom(), 1, 1, {"moment": {"verbatim_transcript": "Hello there."}})  # must not raise

    def test_transcript_prefers_exact_word_range_and_falls_back_to_verbatim(self):
        words = [{"id": i, "word": w} for i, w in enumerate(["Before.", "Robin", "made", "him", "laugh.", "After."])]
        entry = {"moment": {"word_start_id": 1, "word_end_id": 4, "verbatim_transcript": "something else"}}
        self.assertEqual(clip_transcript_text(entry, words), "Robin made him laugh.")
        entry2 = {"moment": {"verbatim_transcript": "  robin   made him laugh. "}}
        self.assertEqual(clip_transcript_text(entry2, None), "Robin made him laugh.")
        self.assertEqual(clip_transcript_text({"moment": {}}, None), "")


if __name__ == "__main__":
    unittest.main()
