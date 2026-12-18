"""Comprehensive test suite for ClipCut Pro's clipengine package."""
from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from clipengine.caption_hybrid import generate_hybrid_caption
from clipengine.caption_katsuxbt import generate_katsuxbt_caption
from clipengine.caption_rules import (
    CaptionValidationError,
    validate_x_caption,
    verify_verbatim_quotes,
)
from clipengine.caption_shortform import generate_shortform_copy
from clipengine.caption_yonann import generate_yonann_caption
from clipengine.captions import (
    apply_manual_caption_edit,
    select_yonann_hook,
)
from clipengine.cutter import (
    CutterError,
    compute_safe_boundaries,
    render_final_export,
    render_preview,
)
from clipengine.digest import (
    DigestSettingsStore,
    run_daily_digest,
)
from clipengine.ingest import probe_media
from clipengine.moments import (
    CRITERIA,
    Moment,
    MomentValidationError,
    validate_and_build_moment,
)
from clipengine.monitor import (
    MonitoredSource,
    SourceMonitor,
    is_likely_longform,
    parse_atom_feed,
)
from clipengine.queue_manager import ClipJobQueue, JobStatus
from clipengine.ranking import (
    EDITORIAL_DISCLAIMER,
    rank_top_moments,
    score_moment_editorial,
)
from clipengine.subtitles import (
    build_clip_words,
    edit_subtitles,
    generate_srt,
    group_words_into_cues,
    parse_srt,
)
from clipengine.transcribe import (
    TranscriptResult,
    WordToken,
    build_segments_from_words,
)


def _make_sample_transcript() -> TranscriptResult:
    sentences = [
        "We turned down a two million dollar acquisition offer in our second year.",
        "Every single advisor in the room told us we were crazy to walk away.",
        "Six months later our annual recurring revenue crossed twelve million dollars.",
        "Keeping full ownership of the distribution channel changed everything for our team.",
    ]
    words: list[WordToken] = []
    t = 5.0
    wid = 0
    for sent in sentences:
        for tok in sent.split():
            words.append(WordToken(id=wid, word=tok, start=round(t, 3), end=round(t + 0.38, 3), speaker="Alex Rivera"))
            wid += 1
            t += 0.45
        t += 0.40
    segs = build_segments_from_words(words)
    return TranscriptResult(
        words=words,
        segments=segs,
        engine="test-whisper",
        language="en",
        full_text=" ".join(w.word for w in words),
    )


def _generate_test_video(path: Path, width: int = 1280, height: int = 720, duration: int = 26) -> Path:
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate=30:duration={duration}",
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={duration}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-shortest",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"ffmpeg test video failed: {proc.stderr[-300:]}"
    return path


class TestMomentsAndRanking(unittest.TestCase):
    def test_zero_hallucination_validator_rejects_arbitrary_timestamps(self):
        tx = _make_sample_transcript()
        with self.assertRaises(MomentValidationError):
            validate_and_build_moment(
                {
                    "start_s": 5.0,
                    "end_s": 22.0,
                    "why_interesting": "Arbitrary timestamps should be rejected",
                    "standalone_score": 9.0,
                    "hook_score": 9.0,
                    "shareability_score": 9.0,
                },
                tx,
            )

    def test_zero_hallucination_validator_rebuilds_exact_verbatim_transcript(self):
        tx = _make_sample_transcript()
        m = validate_and_build_moment(
            {
                "segment_start_id": 0,
                "segment_end_id": len(tx.segments) - 1,
                "speaker": "Alex Rivera",
                "matched_criteria": ["Business lessons", "Financial insights"],
                "why_interesting": "Turning down $2M led to $12M ARR by keeping distribution ownership",
                "standalone_score": 9.2,
                "hook_score": 8.8,
                "shareability_score": 8.5,
                "verbatim_transcript": "FAKE INVENTED QUOTE",
            },
            tx,
            min_duration_s=10.0,
        )
        self.assertEqual(m.verbatim_transcript, tx.full_text)
        self.assertEqual(m.opening_sentence, "We turned down a two million dollar acquisition offer in our second year.")
        self.assertEqual(m.start_s, tx.words[0].start)
        self.assertEqual(m.end_s, tx.words[-1].end)
        self.assertGreater(m.editorial_score, 0.0)
        self.assertLessEqual(m.editorial_score, 100.0)
        self.assertEqual(m.score_disclaimer, EDITORIAL_DISCLAIMER)
        self.assertEqual(len(CRITERIA), 12)

    def test_standalone_context_gate_rejects_low_standalone(self):
        tx = _make_sample_transcript()
        with self.assertRaises(MomentValidationError):
            validate_and_build_moment(
                {
                    "segment_start_id": 0,
                    "segment_end_id": len(tx.segments) - 1,
                    "why_interesting": "Needs earlier context",
                    "standalone_score": 5.5,
                    "hook_score": 9.5,
                    "shareability_score": 9.0,
                },
                tx,
                min_duration_s=10.0,
            )

    def test_editorial_ranking_deterministic_penalties_and_top10(self):
        bad_words = [
            WordToken(0, "um", 0.0, 0.2),
            WordToken(1, "so", 0.25, 0.4),
            WordToken(2, "as", 3.5, 3.7),
            WordToken(3, "I", 3.8, 3.9),
            WordToken(4, "said", 4.0, 4.2),
            WordToken(5, "earlier", 4.3, 4.6),
        ]
        bad_text = (
            "um so as I said earlier we built this fast we built this fast we built this fast "
            "we built this fast we built this fast and then we"
        )
        res = score_moment_editorial(
            verbatim_transcript=bad_text,
            opening_sentence="um so as I said earlier",
            standalone_score=6.0,
            hook_score=6.0,
            shareability_score=6.0,
            clip_words=bad_words,
        )
        pen_names = {p.name for p in res.penalties_applied}
        self.assertIn("long_pauses", pen_names)
        self.assertIn("weak_openings", pen_names)
        self.assertIn("incomplete_sentences", pen_names)
        self.assertIn("repetitive_statements", pen_names)
        self.assertIn("depends_on_previous_footage", pen_names)
        self.assertGreaterEqual(res.editorial_score, 0.0)
        self.assertLessEqual(res.editorial_score, 100.0)
        self.assertIn("editorial potential", res.score_disclaimer.lower())
        self.assertIn("Deductions:", res.score_explanation)

        tx = _make_sample_transcript()
        dummy_moments = []
        for i in range(12):
            m = validate_and_build_moment(
                {
                    "segment_start_id": 0,
                    "segment_end_id": len(tx.segments) - 1,
                    "why_interesting": f"Candidate {i}",
                    "standalone_score": 7.0 + (i % 3),
                    "hook_score": 7.0 + (i % 3),
                    "shareability_score": 7.0 + (i % 3),
                },
                tx,
                min_duration_s=10.0,
            )
            m.editorial_score = float(50 + i * 4)
            dummy_moments.append(m)
        top10 = rank_top_moments(dummy_moments, top_n=10)
        self.assertEqual(len(top10), 10)
        self.assertEqual([m.overall_ranking for m in top10], list(range(1, 11)))
        self.assertTrue(all(top10[i].editorial_score >= top10[i + 1].editorial_score for i in range(9)))


class TestFFmpegCutterAndSubtitles(unittest.TestCase):
    def test_word_safe_boundaries_never_clip_first_or_last_word(self):
        tx = _make_sample_transcript()
        m = validate_and_build_moment(
            {
                "segment_start_id": 1,
                "segment_end_id": 2,
                "why_interesting": "Clean inner slice",
                "standalone_score": 8.5,
                "hook_score": 8.5,
                "shareability_score": 8.5,
            },
            tx,
            min_duration_s=5.0,
        )
        cs, ce = compute_safe_boundaries(m, tx.words, media_duration=40.0)
        self.assertLessEqual(cs, m.start_s)
        self.assertGreaterEqual(ce, m.end_s)
        prev_w = tx.words[m.word_start_id - 1]
        next_w = tx.words[m.word_end_id + 1]
        self.assertGreater(cs, prev_w.end)
        self.assertLess(ce, next_w.start)

    def test_real_ffmpeg_16_9_preview_final_and_subtitle_edit_remove(self):
        tx = _make_sample_transcript()
        m = validate_and_build_moment(
            {
                "segment_start_id": 0,
                "segment_end_id": 1,
                "why_interesting": "Turning down $2M acquisition",
                "standalone_score": 9.0,
                "hook_score": 8.8,
                "shareability_score": 8.6,
            },
            tx,
            min_duration_s=5.0,
        )
        with tempfile.TemporaryDirectory(prefix="test-clipcut-") as tmp:
            tdir = Path(tmp)
            src = _generate_test_video(tdir / "src_720p.mp4", width=1280, height=720, duration=26)

            prev = render_preview(src, m, tdir / "preview.mp4", all_words=tx.words, burn_subtitles=False)
            self.assertTrue(prev.video_path.exists())
            self.assertEqual((prev.width, prev.height), (1280, 720))
            self.assertAlmostEqual(prev.width / prev.height, 16 / 9, places=2)
            self.assertTrue(prev.is_preview)
            self.assertFalse(prev.has_subtitles)
            self.assertGreaterEqual(prev.duration_s, m.duration_s - 0.1)

            clip_words = build_clip_words(tx.words, prev.clip_start_s, prev.clip_end_s, m.word_start_id, m.word_end_id)
            orig_cues = group_words_into_cues(clip_words)
            srt_str = generate_srt(clip_words, cues=orig_cues)
            self.assertEqual(len(parse_srt(srt_str)), len(orig_cues))

            edited_cues = edit_subtitles(orig_cues, "1: We rejected a $2M offer in year two.")
            self.assertEqual(edited_cues[0].text, "We rejected a $2M offer in year two.")

            final_sub = render_final_export(
                src, m, tdir / "final_sub.mp4", all_words=tx.words, burn_subtitles=True, custom_cues=edited_cues
            )
            self.assertTrue(final_sub.video_path.exists())
            self.assertTrue(final_sub.has_subtitles)
            self.assertTrue(final_sub.srt_path and final_sub.srt_path.exists())
            self.assertIn("We rejected a $2M offer in year two.", final_sub.srt_path.read_text(encoding="utf-8"))

            final_raw = render_final_export(src, m, tdir / "final_raw.mp4", all_words=tx.words, burn_subtitles=False)
            self.assertTrue(final_raw.video_path.exists())
            self.assertFalse(final_raw.has_subtitles)
            self.assertIsNone(final_raw.srt_path)
            info_raw = probe_media(final_raw.video_path)
            self.assertTrue(info_raw.has_video and info_raw.has_audio)
            self.assertEqual((info_raw.width, info_raw.height), (1280, 720))

            with self.assertRaises(CutterError):
                compute_safe_boundaries({"start_s": 1.0, "end_s": 5.0}, tx.words, 26.0)  # type: ignore[arg-type]


class TestCaptionEnginesAndShortform(unittest.TestCase):
    def _sample_moment(self) -> Moment:
        tx = _make_sample_transcript()
        return validate_and_build_moment(
            {
                "segment_start_id": 0,
                "segment_end_id": len(tx.segments) - 1,
                "speaker": "Alex Rivera",
                "matched_criteria": ["Business lessons", "Financial insights"],
                "why_interesting": "turning down a $2M offer led to $12M ARR in six months",
                "standalone_score": 9.2,
                "hook_score": 8.9,
                "shareability_score": 8.7,
            },
            tx,
            min_duration_s=10.0,
        )

    def test_three_independent_x_caption_engines_and_verbatim_enforcement(self):
        m = self._sample_moment()
        yon = generate_yonann_caption(m, source_channel="Founders Pod", source_handle="@founderspod", hook_generator=lambda *_: [])
        kat = generate_katsuxbt_caption(m, source_channel="Founders Pod", source_handle="@founderspod", framing_generator=lambda *_: ("", ""))
        hyb = generate_hybrid_caption(m, source_channel="Founders Pod", source_handle="@founderspod", framing_generator=lambda *_: ("", ""))

        self.assertEqual(len({yon.caption, kat.caption, hyb.caption}), 3)

        self.assertEqual(len(yon.hooks), 3)
        self.assertEqual(len(set(yon.hooks)), 3)
        h0 = select_yonann_hook(yon.to_dict(), 0)
        h1 = select_yonann_hook(yon.to_dict(), 1)
        h2 = select_yonann_hook(yon.to_dict(), 2)
        self.assertNotEqual(h0["caption"], h1["caption"])
        self.assertEqual(h0["verbatim_excerpts"], h1["verbatim_excerpts"])
        self.assertEqual(h1["verbatim_excerpts"], h2["verbatim_excerpts"])

        self.assertIn("Source: Founders Pod", kat.caption)
        self.assertIn("Context:", hyb.caption)

        bad_quote_cap = "Alex Rivera explains the decision\n\n“We turned down a TEN million dollar offer.”"
        ok, errs = verify_verbatim_quotes(bad_quote_cap, m.verbatim_transcript)
        self.assertFalse(ok)
        self.assertTrue(errs)
        with self.assertRaises(CaptionValidationError):
            validate_x_caption(bad_quote_cap, m.verbatim_transcript)

        with self.assertRaises(CaptionValidationError):
            validate_x_caption(f"You won't believe this\n\n“{m.opening_sentence}”", m.verbatim_transcript)
        with self.assertRaises(CaptionValidationError):
            validate_x_caption(f"Alex Rivera shares why 🔥\n\n“{m.opening_sentence}”", m.verbatim_transcript)
        with self.assertRaises(CaptionValidationError):
            validate_x_caption(f"Alex Rivera shares why #finance\n\n“{m.opening_sentence}”", m.verbatim_transcript)

        edited = apply_manual_caption_edit(
            yon.to_dict(),
            f"Alex Rivera explains why walking away from $2M paid off\n\n“{m.opening_sentence}”",
            verbatim_transcript=m.verbatim_transcript,
            enforce_verbatim=True,
        )
        self.assertTrue(edited["edited_by_user"])

    def test_shortform_tiktok_and_youtube_shorts_copy_no_x_leakage(self):
        m = self._sample_moment()
        pkg = generate_shortform_copy(m, niche="Business", source_channel="Founders Pod", llm_generator=lambda *_: None)
        self.assertTrue(pkg.tiktok.opening_display_text)
        self.assertTrue(pkg.tiktok.short_caption)
        self.assertTrue(pkg.tiktok.searchable_keywords)
        self.assertTrue(pkg.tiktok.optional_hashtags)
        self.assertTrue(pkg.youtube_shorts.searchable_title)
        self.assertLessEqual(len(pkg.youtube_shorts.searchable_title), 100)
        self.assertTrue(pkg.youtube_shorts.short_description)
        self.assertIn("#shorts", [h.lower() for h in pkg.youtube_shorts.optional_hashtags])
        self.assertEqual(len(pkg.alternative_opening_hooks), 3)
        self.assertEqual(len(set(pkg.alternative_opening_hooks)), 3)
        self.assertTrue(pkg.suggested_video_title)
        self.assertLessEqual(len(pkg.suggested_thumbnail_text.split()), 5)

        combined = " ".join([
            pkg.tiktok.opening_display_text,
            pkg.tiktok.short_caption,
            pkg.youtube_shorts.searchable_title,
            pkg.youtube_shorts.short_description,
            *pkg.alternative_opening_hooks,
        ])
        self.assertNotIn("“", combined)
        self.assertNotIn("”", combined)
        self.assertNotIn("Alex Rivera says", combined)


class TestMonitorDigestAndQueue(unittest.TestCase):
    SAMPLE_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns:yt="http://www.youtube.com/xml/schemas/2015" xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <yt:videoId>vid_long_001</yt:videoId>
    <title>Full Podcast Interview: How We Scaled Past $100M</title>
    <link rel="alternate" href="https://www.youtube.com/watch?v=vid_long_001"/>
    <published>2026-12-18T10:00:00+00:00</published>
  </entry>
  <entry>
    <yt:videoId>vid_short_002</yt:videoId>
    <title>Quick tip #shorts</title>
    <link rel="alternate" href="https://www.youtube.com/shorts/vid_short_002"/>
    <published>2026-12-18T11:00:00+00:00</published>
  </entry>
</feed>"""

    def test_monitor_seed_atom_dedupe_crud_and_guardrails(self):
        with tempfile.TemporaryDirectory(prefix="test-mon-") as tmp:
            db = Path(tmp) / "mon.sqlite"
            mon = SourceMonitor(db)
            self.assertEqual(mon.count_sources(), 51)

            mon.add_source("UC_TEST_123", "Test Finance Pod", "https://www.youtube.com/channel/UC_TEST_123", "Finance and investing", priority=5)
            self.assertEqual(mon.count_sources(), 52)
            self.assertTrue(mon.set_priority("UC_TEST_123", 4))
            self.assertTrue(mon.remove_source("UC_TEST_123"))
            self.assertEqual(mon.count_sources(), 51)

            src = MonitoredSource("UC_TEST", "Test Pod", "https://youtube.com", "Finance and investing", priority=5)
            entries = parse_atom_feed(self.SAMPLE_ATOM, src)
            self.assertEqual(len(entries), 2)
            self.assertTrue(is_likely_longform(entries[0]["url"], entries[0]["title"], duration_seconds=2400))
            self.assertFalse(is_likely_longform(entries[1]["url"], entries[1]["title"], duration_seconds=45))

            first_run = mon.check_sources(
                max_alerts_per_run=5,
                feed_fetcher=lambda cid: self.SAMPLE_ATOM if cid == mon.list_sources()[0].channel_id else "<feed xmlns='http://www.w3.org/2005/Atom'/>",
            )
            self.assertEqual(len(first_run), 1)
            self.assertEqual(first_run[0].video_id, "vid_long_001")

            second_run = mon.check_sources(
                max_alerts_per_run=5,
                feed_fetcher=lambda cid: self.SAMPLE_ATOM if cid == mon.list_sources()[0].channel_id else "<feed xmlns='http://www.w3.org/2005/Atom'/>",
            )
            self.assertEqual(len(second_run), 0)

    def test_daily_digest_fields_settings_and_no_autopublish(self):
        with tempfile.TemporaryDirectory(prefix="test-digest-") as tmp:
            db = Path(tmp) / "digest.sqlite"
            settings = DigestSettingsStore(db)
            cfg = settings.set_setting("daily_recommendation_limit", 2)
            self.assertEqual(cfg["daily_recommendation_limit"], 2)
            cfg = settings.set_setting("monitor_frequency_hours", 12)
            self.assertEqual(cfg["monitor_frequency_hours"], 12)
            cfg = settings.set_setting("max_videos_per_digest", 1)
            self.assertEqual(cfg["max_videos_per_digest"], 1)

            tx = _make_sample_transcript()
            sample_m = validate_and_build_moment(
                {
                    "segment_start_id": 0,
                    "segment_end_id": len(tx.segments) - 1,
                    "speaker": "Alex Rivera",
                    "why_interesting": "Rejecting a $2M offer unlocked $12M ARR",
                    "standalone_score": 9.2,
                    "hook_score": 9.0,
                    "shareability_score": 8.8,
                },
                tx,
                min_duration_s=10.0,
            )

            mon = SourceMonitor(db)
            first_cid = mon.list_sources()[0].channel_id

            recs, msgs = run_daily_digest(
                db,
                feed_fetcher=lambda cid: self.SAMPLE_ATOM if cid == first_cid else "<feed xmlns='http://www.w3.org/2005/Atom'/>",
                video_analyzer=lambda _v: [sample_m],
            )
            self.assertEqual(len(recs), 1)
            self.assertTrue(msgs)
            full_msg = "\n".join(msgs)
            for expected in ("Channel:", "Video:", "URL:", "Published:", "Moment:", "Timestamps:", "Score:", "Suggested Headline:"):
                self.assertIn(expected, full_msg)
            self.assertIn("Human approval required", full_msg)

    def test_sqlite_queue_multi_job_and_error_isolation(self):
        with tempfile.TemporaryDirectory(prefix="test-q-") as tmp:
            db = Path(tmp) / "queue.sqlite"
            q = ClipJobQueue(db, work_root=Path(tmp) / "work", max_workers=2, max_retries=0)
            j1 = q.enqueue(101, "https://youtube.com/watch?v=good1")
            j2 = q.enqueue(101, "https://youtube.com/watch?v=bad_one")
            j3 = q.enqueue(101, "https://youtube.com/watch?v=good2")

            errors = []

            def handler(job):
                if "bad_one" in job.source:
                    raise RuntimeError("Simulated crash on bad video")
                return {"ok": True, "source": job.source}

            q.start_workers(handler, on_error=lambda j, e: errors.append((j.job_id, str(e))))
            self.assertTrue(q.wait_until_idle(timeout_s=10.0))
            q.stop_workers()

            self.assertEqual(q.get_job(j1.job_id).status, JobStatus.DONE.value)
            self.assertEqual(q.get_job(j2.job_id).status, JobStatus.FAILED.value)
            self.assertEqual(q.get_job(j3.job_id).status, JobStatus.DONE.value)
            self.assertEqual(len(errors), 1)
            self.assertTrue(q.cleanup_job_workdir(j1.job_id))


if __name__ == "__main__":
    unittest.main()
