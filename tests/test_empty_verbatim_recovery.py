"""Regression: 'Moment has an empty verbatim transcript.' killed whole Drive jobs (c44a8827, f3ae6657).

Root cause: the X caption upgrade (81fcae3) skips any sentence containing a slur/profanity. Whisper
leaves long stretches unpunctuated, so a moment like
  "it's a retarded thing what you do is you create a picture ... build them into one story ..."
was one single 'sentence', every sentence was unsafe, no excerpt was selectable, and the caption
engines raised, failing the entire job even though other moments were fine.
"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from clipengine import telegram_flow
from clipengine.caption_hybrid import generate_hybrid_caption
from clipengine.caption_katsuxbt import generate_katsuxbt_caption
from clipengine.caption_rules import (
    CaptionValidationError,
    contains_unsafe_language,
    extract_quoted_strings,
    normalize_for_verbatim_match,
    salvage_safe_spans,
    select_verbatim_excerpts,
)
from clipengine.caption_yonann import generate_yonann_caption
from clipengine.captions import generate_all_caption_styles
from clipengine.moments import Moment, detect_moments, validate_and_build_moment, MomentValidationError
from clipengine.transcribe import Segment, TranscriptResult, WordToken

# Exact Whisper output (segments 84-88) from the Drive video "Daily Bias - 10 Weeks of Teaching Day Trading".
DRIVE_MOMENT_TX = (
    "it's a retarded thing what you do is you create a picture of all of the different directions that things are going and then "
    "build them into one story that's the lesson any questions on that "
    "the lessons are very good on stream you're you're welcome welcome Thank you."
)
CLEAN_TX = (
    "Well, the easy answer is this is not how you should look at the chart. A lot of people like to predict the whole day, "
    "but the only thing that matters is the next move."
)


def make_moment(tx: str, rank: int = 1) -> Moment:
    return Moment(
        start_ts="00:11:06.000", end_ts="00:11:50.000", start_s=666.0, end_s=710.0, duration_s=44.0,
        verbatim_transcript=tx, speaker="Speaker 1", opening_sentence=tx[:40],
        why_interesting="daily bias is the wrong way to read the chart", standalone_score=9.0, hook_score=8.0,
        shareability_score=8.0, overall_ranking=rank, composite_score=8.4,
        editorial_score=86.0,
    )


def offline_styles(m: Moment):
    return {
        "yonann": generate_yonann_caption(m, hook_generator=lambda *_: []).to_dict(),
        "katsuxbt": generate_katsuxbt_caption(m, framing_generator=lambda *_: ("", "")).to_dict(),
        "hybrid": generate_hybrid_caption(m, framing_generator=lambda *_: ("", "")).to_dict(),
    }


class TestUnpunctuatedUnsafeMomentRecovery(unittest.TestCase):
    def test_drive_moment_is_one_unsafe_sentence(self):
        # Precondition that triggered the bug: no safe sentence exists at sentence granularity.
        self.assertTrue(contains_unsafe_language(DRIVE_MOMENT_TX))

    def test_excerpts_recovered_from_clean_span(self):
        ex = select_verbatim_excerpts(DRIVE_MOMENT_TX)
        self.assertTrue(ex)
        norm_tx = normalize_for_verbatim_match(DRIVE_MOMENT_TX)
        for e in ex:
            self.assertFalse(contains_unsafe_language(e), e)
            self.assertIn(normalize_for_verbatim_match(e), norm_tx)
        self.assertTrue(any("you create a picture of all of the different directions" in e for e in ex), ex)
        self.assertFalse(any(e.lower().startswith("thing") for e in ex), ex)

    def test_all_three_styles_caption_the_drive_moment(self):
        m = make_moment(DRIVE_MOMENT_TX)
        styles = offline_styles(m)
        norm_tx = normalize_for_verbatim_match(DRIVE_MOMENT_TX)
        for name, payload in styles.items():
            cap = payload["caption"]
            self.assertTrue(cap.strip(), name)
            self.assertNotIn("retard", cap.lower(), name)
            for q in extract_quoted_strings(cap):
                self.assertIn(normalize_for_verbatim_match(q), norm_tx)

    def test_moment_with_only_profanity_still_has_no_excerpts(self):
        self.assertEqual(select_verbatim_excerpts("Fuck yeah dog. Oh shit. Holy shit."), [])
        self.assertEqual(salvage_safe_spans("Fuck yeah dog"), [])

    def test_punctuated_transcripts_unchanged(self):
        tx = (
            "That's the whole lesson. That's how you determine the bias. The bias does not exist. "
            "It's a retarded thing. What you do is you create a picture of all of the different directions "
            "that things are going and then build them into one story. That's the lesson. Any questions on that?"
        )
        self.assertEqual(
            select_verbatim_excerpts(tx),
            [
                "The bias does not exist.",
                "What you do is you create a picture of all of the different directions that things are going and then build them into one story.",
            ],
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


class TestMomentsDropBlankText(unittest.TestCase):
    def test_blank_word_span_rejected(self):
        tx = _transcript(["one two three four five six seven eight nine ten"] * 6)
        for w in tx.words:
            w.word = "  "
        with self.assertRaises(MomentValidationError):
            validate_and_build_moment(
                {"segment_start_id": 0, "segment_end_id": 5, "why_interesting": "x",
                 "standalone_score": 9, "hook_score": 9, "shareability_score": 9},
                tx,
            )

    def test_detect_moments_never_returns_blank_verbatim(self):
        tx = _transcript(["Markets never move the way most traders expect them to move."] * 8)
        cands = {"moments": [{"segment_start_id": 0, "segment_end_id": 7, "why_interesting": "contrarian",
                              "standalone_score": 9, "hook_score": 9, "shareability_score": 9}]}
        out = detect_moments(tx, llm_caller=lambda s, u: cands, min_duration_s=5.0)
        self.assertTrue(out)
        self.assertTrue(all(m.verbatim_transcript.strip() for m in out))


class FakeTg:
    def __init__(self):
        self.messages = []

    def send_message(self, chat_id, text, reply_markup=None):
        self.messages.append(text)


class FakeInfo:
    title = "Daily Bias"
    channel = "DMH"
    channel_handle = ""
    source_path = "/nonexistent.mp4"

    def to_dict(self):
        return {"title": self.title, "duration": 6231.5}


class FakeJob:
    def __init__(self, workdir):
        self.job_id = "f3ae6657"
        self.chat_id = 1
        self.workdir = workdir
        self.source = "https://drive.google.com/file/d/x/view"
        self.source_type = "drive"
        self.payload = {}


class TestJobSurvivesBadMoment(unittest.TestCase):
    def _run(self, moments, styles_fn):
        tmp = tempfile.mkdtemp()
        tg = FakeTg()
        with mock.patch.object(telegram_flow, "ingest_source", return_value=FakeInfo()), \
             mock.patch.object(telegram_flow, "transcribe_media", return_value=_transcript(["hello world."] * 3)), \
             mock.patch.object(telegram_flow, "detect_moments", return_value=moments), \
             mock.patch.object(telegram_flow, "generate_all_caption_styles", side_effect=styles_fn), \
             mock.patch.object(telegram_flow.ClipJobQueue, "start_workers", lambda *a, **k: None):
            ctl = telegram_flow.ClipEngineTelegramController(tg, db_path=Path(tmp) / "db.sqlite")
            ctl.queue.update_job = lambda *a, **k: None
            try:
                res = ctl._process_clip_job(FakeJob(tmp))
            finally:
                ctl.shutdown(wait=False)
        return res, tg.messages

    def test_one_failing_moment_does_not_fail_job(self):
        bad = make_moment("Fuck yeah dog. Oh shit.", rank=1)
        good = make_moment(CLEAN_TX, rank=2)

        def styles(m, **kw):
            if m is bad:
                raise CaptionValidationError("Moment has an empty verbatim transcript.")
            return offline_styles(m)

        res, msgs = self._run([bad, good], styles)
        self.assertEqual(len(res["moments"]), 1)
        self.assertEqual(res["moments"][0]["moment"]["verbatim_transcript"], CLEAN_TX)
        self.assertTrue(any("found 1 ranked" in m for m in msgs), msgs)

    def test_blank_moment_skipped(self):
        blank = make_moment("   ", rank=1)
        good = make_moment(CLEAN_TX, rank=2)
        res, _ = self._run([blank, good], lambda m, **kw: offline_styles(m))
        self.assertEqual(len(res["moments"]), 1)

    def test_all_moments_uncaptionable_reports_plain_english(self):
        bad = make_moment("Fuck yeah dog. Oh shit.", rank=1)

        def styles(m, **kw):
            raise CaptionValidationError("Moment has an empty verbatim transcript.")

        res, msgs = self._run([bad], styles)
        self.assertEqual(res["moments"], [])
        self.assertTrue(any("none had usable spoken" in m for m in msgs), msgs)

    def test_drive_moment_end_to_end_with_real_caption_engines(self):
        res, msgs = self._run([make_moment(DRIVE_MOMENT_TX)], lambda m, **kw: offline_styles(m))
        self.assertEqual(len(res["moments"]), 1)


if __name__ == "__main__":
    unittest.main()
